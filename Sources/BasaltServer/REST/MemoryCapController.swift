import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

struct MemoryCapRequestBody: Decodable {
    var capBytes: Int64?
    var capGB: Double?
    var clear: Bool?
    var candidates: [CacheYieldCandidate]?

    enum CodingKeys: String, CodingKey {
        case capBytes = "cap_bytes"
        case capGB = "cap_gb"
        case clear, candidates
    }
}

struct MemoryCapController: Sendable {
    static let bodyLimit = 256 * 1024

    let orchestrator: any ModelOrchestrating

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/memory/cap") { try await self.getMemoryCap(request: $0, context: $1) }
        group.post("/memory/cap") { try await self.setMemoryCap(request: $0, context: $1) }
        group.post("/vram") { try await self.setElasticVRAM(request: $0, context: $1) }
        group.post("/memory/elastic") { try await self.setElasticVRAM(request: $0, context: $1) }
        group.post("/models/sleep") { try await self.sleepModel(request: $0, context: $1) }
        group.post("/models/wake") { try await self.wakeModel(request: $0, context: $1) }
    }

    func getMemoryCap(request: Request, context: BasicRequestContext) async throws -> Response {
        let status = await orchestrator.memoryCapStatus()
        return encodeJSON(status)
    }

    func setMemoryCap(request: Request, context: BasicRequestContext) async throws -> Response {
        let buffer = try await request.body.collect(upTo: Self.bodyLimit)
        let data = Data(buffer.readableBytesView)
        guard let dto = try? JSONDecoder().decode(MemoryCapRequestBody.self, from: data) else {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Request body must be valid JSON for /v1/memory/cap.",
                shape: .openAI
            )
        }
        let resolvedCap: Int64?
        do {
            resolvedCap = try Self.validateCapRequest(dto)
        } catch {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: error.localizedDescription,
                shape: .openAI
            )
        }
        do {
            let status = try await orchestrator.applyMemoryCap(
                bytes: resolvedCap,
                candidates: dto.candidates ?? []
            )
            return encodeJSON(status)
        } catch {
            return ProviderErrorResponse.response(
                status: HTTPResponse.Status(code: error.httpStatus),
                message: ModelsController.publicMessage(for: error),
                shape: .openAI
            )
        }
    }

    func sleepModel(request: Request, context: BasicRequestContext) async throws -> Response {
        do {
            let status = try await orchestrator.sleepModel()
            return encodeJSON(status)
        } catch {
            return ProviderErrorResponse.response(
                status: HTTPResponse.Status(code: error.httpStatus),
                message: ModelsController.publicMessage(for: error),
                shape: .openAI
            )
        }
    }

    func wakeModel(request: Request, context: BasicRequestContext) async throws -> Response {
        do {
            let status = try await orchestrator.wakeModel()
            return encodeJSON(status)
        } catch {
            return ProviderErrorResponse.response(
                status: HTTPResponse.Status(code: error.httpStatus),
                message: ModelsController.publicMessage(for: error),
                shape: .openAI
            )
        }
    }

    static func validateCapRequest(_ dto: MemoryCapRequestBody) throws(BasaltError) -> Int64? {
        if dto.clear == true {
            guard dto.capBytes == nil, dto.capGB == nil else {
                throw .invalidRequestStructure(details: "clear cannot be combined with cap_bytes or cap_gb")
            }
            return nil
        }
        if let capBytes = dto.capBytes {
            guard dto.capGB == nil else {
                throw .invalidRequestStructure(details: "specify either cap_bytes or cap_gb, not both")
            }
            guard capBytes >= 0 else {
                throw .invalidRequestStructure(details: "cap_bytes must be non-negative")
            }
            return capBytes
        }
        if let capGB = dto.capGB {
            guard capGB.isFinite, capGB >= 0 else {
                throw .invalidRequestStructure(details: "cap_gb must be finite and non-negative")
            }
            let scaled = (capGB * Double(ExpertArenaPlanner.gib)).rounded(.towardZero)
            guard scaled < Double(Int64.max) else {
                throw .invalidRequestStructure(details: "cap_gb exceeds supported byte range")
            }
            return Int64(scaled)
        }
        throw .invalidRequestStructure(details: "request must provide cap_bytes, cap_gb, or clear: true")
    }

    private func encodeJSON<T: Encodable>(_ value: T, status: HTTPResponse.Status = .ok) -> Response {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        let data: Data
        do {
            data = try encoder.encode(value)
        } catch {
            return ProviderErrorResponse.response(
                status: .internalServerError,
                message: "Failed to serialize memory control response.",
                shape: .openAI
            )
        }
        var buf = ByteBuffer()
        buf.writeBytes(data)
        return Response(
            status: status,
            headers: [.contentType: "application/json"],
            body: ResponseBody(byteBuffer: buf)
        )
    }
}
