import Foundation

public enum SecretRedactor {
    typealias Pattern = (label: String, regex: NSRegularExpression)

    private static let credentialName =
        #"(?:\w+_)?(?:api[-_]?key|x-(?:goog-)?api-key|client[-_]?secret|password|"#
        + #"(?:access|refresh|id|auth|oauth|session|subscription|hf|api|hub|bearer|github|gitlab|gitea|playstrategy)[-_]?token|"#
        + #"session[-_]?(?:key|cookie)|(?:auth|subscription)[._-]?session(?:[-_]?(?:id|key|token|cookie|data))?|"#
        + #"(?:__Secure-)?(?:next-auth|authjs)\.session-token(?:\.\d+)?)"#

    private static let credentialValue = #""(?:[^"\\\r\n]|\\[^\r\n])*+"?|'(?:[^'\\\r\n]|\\[^\r\n])*+'?|[^&;\s,]+"#

    static let patterns = compile([
        ("auth_field", #"(?i)("(?:\#(credentialName)|(?:set-)?cookie|(?:proxy-)?authorization)"\s*:\s*")(?:[^"\\]|\\.)++"#),
        ("cookie", #"(?i)\b(?:set-)?cookie\h*[:=][^\r\n]+"#),
        ("api_key_header", #"(?i)\bx-(?:goog-)?api-key\h*:[^\r\n]+"#),
        ("auth_parameter", #"(?i)\b\#(credentialName)\h*[:=]\h*(?:\#(credentialValue))"#),
        ("basic_auth", #"(?i)\bauthorization\h*:\h*basic\h+[A-Za-z0-9+/=]+"#),
        ("basalt_key", #"\bbasalt_[0-9a-fA-F]{64}\b"#),
        ("huggingface_token", #"\bhf_[A-Za-z0-9]{20,}\b"#),
        ("anthropic_key", #"sk-ant-[A-Za-z0-9_\-]{20,}"#),
        ("openai_key", #"sk-[A-Za-z0-9_\-]{20,}"#),
        ("gitlab_token", #"glpat-[A-Za-z0-9_\-]{20,}"#),
        ("github_token", #"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})"#),
        ("aws_access_key", #"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"#),
        ("slack_token", #"xox[bpas]-[A-Za-z0-9\-]{10,}"#),
        ("bearer", #"(?i)\bbearer\s+[A-Za-z0-9._~+/=\-]{16,}"#),
        ("authorization", #"(?i)\b(?:proxy-)?authorization\h*[:=]\h*(?!\h*\[REDACTED:bearer\])[^\r\n]+"#),
        ("google_api_key", #"\bAIza[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])"#),
        ("jwt", #"(?<![A-Za-z0-9_-])ey[A-Za-z0-9_-]{17,}+\.ey[A-Za-z0-9_-]++\.[A-Za-z0-9_-]*+={0,2}"#),
    ])

    static func compile(_ patterns: [(String, String)]) -> [Pattern]? {
        try? patterns.map { ($0.0, try NSRegularExpression(pattern: $0.1)) }
    }

    static let pemBegin = "-----BEGIN "
    static let pemPrivate = "PRIVATE KEY-----"
    static let pemEnd = "-----END "

    public static func redact(_ text: String) -> String {
        redact(text, using: patterns)
    }

    static func redact(_ text: String, using patterns: [Pattern]?) -> String {
        guard !text.isEmpty else { return "" }
        guard let patterns, !patterns.isEmpty else { return "[REDACTED]" }
        var out = redactingPEM(text)
        for (label, regex) in patterns {
            let range = NSRange(out.startIndex..., in: out)
            guard regex.firstMatch(in: out, range: range) != nil else { continue }
            let prefix = label == "auth_field" ? "$1" : ""
            out = regex.stringByReplacingMatches(in: out, range: range, withTemplate: "\(prefix)[REDACTED:\(label)]")
        }
        return out
    }

    static func redactingPEM(_ text: String) -> String {
        guard text.contains(pemPrivate) else { return text }
        var out = ""
        var cursor = text.startIndex
        while let begin = text.range(of: pemBegin, range: cursor..<text.endIndex) {
            let lineEnd = text[begin.upperBound...].firstIndex(where: \.isNewline) ?? text.endIndex
            guard let headerEnd = text.range(of: pemPrivate, range: begin.upperBound..<lineEnd) else {
                out += text[cursor..<begin.upperBound]
                cursor = begin.upperBound
                continue
            }
            out += text[cursor..<begin.lowerBound] + "[REDACTED:private_key]"
            guard let end = text.range(of: pemEnd, range: headerEnd.upperBound..<text.endIndex) else {
                return out
            }
            let afterEnd = text[end.upperBound...].range(of: "-----")?.upperBound ?? text.endIndex
            cursor = afterEnd
        }
        return out + text[cursor...]
    }

    static func identifier(_ value: String) -> String {
        redact(value) == value ? value : "redacted-" + SessionLogRecord.Digest(value).sha256
    }

    static func redact(_ tool: ToolDefinition) -> ToolDefinition {
        ToolDefinition(
            name: identifier(tool.name), description: tool.description.map(redact),
            parametersJSON: tool.parametersJSON.flatMap { redact($0) == $0 ? $0 : nil })
    }

    public static func redact(_ messages: [ChatMessageInput]) -> [ChatMessageInput] {
        messages.map { message in
            ChatMessageInput(
                role: message.role, text: redact(message.text),
                toolCalls: message.toolCalls.map(redact), toolCallId: message.toolCallId.map(identifier),
                toolName: message.toolName.map(identifier),
                images: message.images)
        }
    }

    public static func redact(_ calls: [ToolCallOutput]) -> [ToolCallOutput] {
        calls.map { ToolCallOutput(id: identifier($0.id), name: identifier($0.name), arguments: redact($0.arguments)) }
    }
}
