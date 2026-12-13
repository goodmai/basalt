import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import NIOCore

package struct TokenizeOperations: Sendable {
    package var tokenize: @Sendable (String) async throws -> [Int]
    package var detokenize: @Sendable ([Int]) async throws -> String

    package init(
        tokenize: @escaping @Sendable (String) async throws -> [Int],
        detokenize: @escaping @Sendable ([Int]) async throws -> String
    ) {
        self.tokenize = tokenize
        self.detokenize = detokenize
    }

    package static func utf8ScalarFallback() -> TokenizeOperations {
        TokenizeOperations(
            tokenize: { text in text.unicodeScalars.map { Int($0.value) } },
            detokenize: { ids in
                var result = String.UnicodeScalarView()
                for id in ids {
                    if let scalar = UnicodeScalar(id) {
                        result.append(scalar)
                    }
                }
                return String(result)
            }
        )
    }
}

struct TokenizeController: Sendable {
    static let maxBodyBytes = 2 * 1024 * 1024
    static let maxInputTokens = 131_072

    struct TokenizeRequest: Decodable {
        let prompt: String?
        let content: String?
        let model: String?
    }

    struct DetokenizeRequest: Decodable {
        let tokens: [Int]
        let model: String?
    }

    let operations: TokenizeOperations
    let defaultModelId: String

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/tokenize", use: tokenize)
        group.post("/detokenize", use: detokenize)
    }

    @Sendable
    func tokenize(request: Request, context: BasicRequestContext) async throws -> Response {
        let buffer = try await request.body.collect(upTo: Self.maxBodyBytes)
        let data = Data(buffer.readableBytesView)
        guard let dto = try? JSONDecoder().decode(TokenizeRequest.self, from: data),
              let text = dto.prompt ?? dto.content else {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Request body must be JSON with a \"prompt\" or \"content\" string.",
                shape: .openAI
            )
        }
        do {
            let tokens = try await operations.tokenize(text)
            let payload: [String: Any] = [
                "tokens": tokens,
                "count": tokens.count,
                "model": dto.model ?? defaultModelId,
            ]
            return Self.json(payload)
        } catch {
            return ProviderErrorResponse.response(status: .internalServerError, message: error.localizedDescription, shape: .openAI)
        }
    }

    @Sendable
    func detokenize(request: Request, context: BasicRequestContext) async throws -> Response {
        let buffer = try await request.body.collect(upTo: Self.maxBodyBytes)
        let data = Data(buffer.readableBytesView)
        guard let dto = try? JSONDecoder().decode(DetokenizeRequest.self, from: data) else {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Request body must be JSON with a \"tokens\" integer array.",
                shape: .openAI
            )
        }
        guard dto.tokens.count <= Self.maxInputTokens else {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "tokens length \(dto.tokens.count) exceeds maximum \(Self.maxInputTokens)",
                shape: .openAI
            )
        }
        do {
            let text = try await operations.detokenize(dto.tokens)
            let payload: [String: Any] = [
                "content": text,
                "prompt": text,
                "model": dto.model ?? defaultModelId,
            ]
            return Self.json(payload)
        } catch {
            return ProviderErrorResponse.response(status: .internalServerError, message: error.localizedDescription, shape: .openAI)
        }
    }

    private static func json(_ body: [String: Any]) -> Response {
        let data = (try? JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])) ?? Data()
        return Response(
            status: .ok,
            headers: [.contentType: "application/json"],
            body: ResponseBody(byteBuffer: ByteBuffer(bytes: data))
        )
    }
}
