import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

struct ElasticVRAMRequest: Sendable, Equatable {
    let reserveMiB: Int?
    let device: Int?
}

extension MemoryCapController {
    func setElasticVRAM(request: Request, context: BasicRequestContext) async throws -> Response {
        let buffer = try await request.body.collect(upTo: Self.bodyLimit)
        let data = Data(buffer.readableBytesView)
        let parsed: ElasticVRAMRequest
        do {
            parsed = try Self.validateElasticVRAMRequest(data)
        } catch {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: error.localizedDescription,
                shape: .openAI
            )
        }
        do {
            let status = try await orchestrator.setElasticVRAM(reserveMiB: parsed.reserveMiB, device: parsed.device)
            return encodeElasticJSON(status)
        } catch {
            return ProviderErrorResponse.response(
                status: HTTPResponse.Status(code: error.httpStatus),
                message: ModelsController.publicMessage(for: error),
                shape: .openAI
            )
        }
    }

    static func validateElasticVRAMRequest(_ data: Data) throws(BasaltError) -> ElasticVRAMRequest {
        let rawObj: Any
        do {
            rawObj = try JSONSerialization.jsonObject(with: data)
        } catch {
            throw .invalidRequestStructure(details: "Request body must be valid JSON for /v1/vram")
        }
        guard let dict = rawObj as? [String: Any] else {
            throw .invalidRequestStructure(details: "Request body must be a JSON object for /v1/vram")
        }
        guard dict.keys.contains("reserve_mib") else {
            throw .invalidRequestStructure(details: "request must specify reserve_mib (integer >= 0 or null)")
        }
        let reserveMiB = try parseOptionalWholeInt(dict["reserve_mib"], field: "reserve_mib")
        let device = dict.keys.contains("device") ? try parseOptionalWholeInt(dict["device"], field: "device") : nil
        if let device {
            guard reserveMiB != nil else {
                throw .invalidRequestStructure(details: "device cannot be combined with null reserve_mib")
            }
            guard device >= 0 else {
                throw .invalidRequestStructure(details: "device must be >= 0")
            }
        }
        if let reserveMiB, reserveMiB < 0 {
            throw .invalidRequestStructure(details: "reserve_mib must be >= 0")
        }
        return ElasticVRAMRequest(reserveMiB: reserveMiB, device: device)
    }

    private static func parseOptionalWholeInt(_ raw: Any?, field: String) throws(BasaltError) -> Int? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard let number = raw as? NSNumber else {
            throw .invalidRequestStructure(details: "\(field) must be a whole integer or null")
        }
        if CFGetTypeID(number) == CFBooleanGetTypeID() {
            throw .invalidRequestStructure(details: "\(field) must be a whole integer, not a boolean")
        }
        let doubleValue = number.doubleValue
        guard doubleValue.isFinite, doubleValue.rounded(.towardZero) == doubleValue,
              doubleValue >= Double(Int.min), doubleValue <= Double(Int.max)
        else {
            throw .invalidRequestStructure(details: "\(field) must be a whole integer")
        }
        return number.intValue
    }

    private func encodeElasticJSON<T: Encodable>(_ value: T, status: HTTPResponse.Status = .ok) -> Response {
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
                message: "Failed to serialize elastic VRAM response.",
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
