import BasaltCore
import Foundation

extension ChatRequest {
    package var isSculta: Bool {
        guard includesCurrentTurn, let last = messages.last, last.role == .user else { return false }
        let words = last.content.split(maxSplits: 1, whereSeparator: \.isWhitespace)
        return words.count == 2 && words[0] == "/sculta"
    }

    package func chatBody() throws -> Data {
        guard isSculta, let user = messages.last else { return try JSONEncoder().encode(self) }
        var copy = self
        let payload = user.content.split(maxSplits: 1, whereSeparator: \.isWhitespace).last ?? ""
        guard payload.utf8.count <= 4096 else { throw EngineError.malformed("Sculta prompt exceeds 4096 bytes") }
        let lines = payload.split(maxSplits: 1, whereSeparator: \.isNewline)
        if let source = lines.first, let plan = try? ScultaScene.parse(Data(source.utf8)) {
            guard lines.count == 2 else { throw EngineError.malformed("Add a Sculta edit request") }
            let edit = lines[1].trimmingCharacters(in: .whitespacesAndNewlines)
            guard !edit.isEmpty else { throw EngineError.malformed("Add a Sculta edit request") }
            copy.messages = messages.dropLast().filter { $0.role == .system } + [user]
            let parts = plan.parts.enumerated().map { index, part in
                let size = part.size
                let c = part.center
                return "Part \(index + 1): \(part.kind), width \(size.x), depth \(size.y), height \(size.z), centre x=\(c.x) y=\(c.y) z=\(c.z)."
            }
            let task = """
                \(ScultaScene.formatInstruction)
                Existing assembly of \(parts.count) part(s). Return just the revised assembly, preserving every field unless changed by the request.
                \(parts.joined(separator: "\n"))
                \(edit)
                """
            copy.messages[copy.messages.count - 1].content = task
        } else {
            copy.messages[copy.messages.count - 1].content = ScultaScene.instruction + "\n" + payload
        }
        let last = copy.messages.count - 1
        let encoded = try JSONEncoder().encode(copy)
        guard var body = try JSONSerialization.jsonObject(with: encoded) as? [String: Any] else {
            throw EngineError.malformed("Sculta request")
        }
        let schema = try JSONSerialization.jsonObject(with: Data(ScultaScene.schema.utf8))
        if needsScultaImage {
            guard var wire = body["messages"] as? [[String: Any]], wire.indices.contains(last) else {
                throw EngineError.malformed("Sculta reference")
            }
            wire[last]["content"] = try reference(text: copy.messages[last].content)
            body["messages"] = wire
        }
        body["response_format"] = [
            "type": "json_schema",
            "json_schema": ["name": "sculta", "strict": true, "schema": schema] as [String: Any]
        ] as [String: Any]
        body["enable_thinking"] = false
        body["max_tokens"] = 1024
        body["temperature"] = 0
        return try JSONSerialization.data(withJSONObject: body)
    }

    private func reference(text: String) throws -> [[String: Any]] {
        guard scultaAttachments.count == 1, let file = scultaAttachments.first,
              ["png", "jpg", "jpeg"].contains(file.format) else {
            throw EngineError.malformed("Attach one PNG or JPEG to a new Sculta request")
        }
        let mime = file.format == "png" ? "image/png" : "image/jpeg"
        let image = try ImageInput(data: file.data, mime: mime)
        let url = "data:\(mime);base64," + image.data.base64EncodedString()
        return [["type": "text", "text": text], ["type": "image_url", "image_url": ["url": url]]]
    }
}

package struct ScultaArtifact: Identifiable, Sendable {
    package let id: MessageID
    package let plan: ScultaPlan
    package let receipt: Receipt

    package init?(_ message: MessageSnapshot) {
        guard message.role == .assistant, message.state == .complete,
              let receipt = message.receipt, receipt.sculta == true, receipt.finishReason == "stop",
              message.parts.count == 1, case .text(let json) = message.parts[0],
              json.utf8.count <= ScultaScene.planLimit,
              let plan = try? ScultaScene.parse(Data(json.utf8)) else { return nil }
        id = message.id
        self.receipt = receipt
        self.plan = plan
    }
}

extension ChatState {
    package var canDraftSculta: Bool {
        if case .streaming = run { return false }
        return !imageMode && draft.isEmpty && attachments.isEmpty
    }

    package func scultaDraft(editing artifact: ScultaArtifact?) -> String? {
        guard canDraftSculta else { return nil }
        guard let artifact else { return "/sculta " }
        guard conversation.messages.contains(where: { $0.id == artifact.id }) else { return nil }
        return "/sculta " + artifact.plan.json + "\n"
    }
}
