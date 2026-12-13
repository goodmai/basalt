import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

struct SolverChessController: Sendable {
    static let enginesPath = "/v1/solver/chess/engines"
    static let analyzePath = "/v1/solver/chess/analyze"
    static let gauntletPath = "/v1/solver/chess/gauntlet"
    static let bodyLimit = 256 * 1024

    let provider: (any SolverChessServiceProvider)?

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/solver/chess/engines", use: listEngines)
        group.post("/solver/chess/analyze", use: analyze)
        group.post("/solver/chess/gauntlet", use: runGauntlet)
    }

    @Sendable
    func listEngines(request: Request, context: BasicRequestContext) async throws -> Response {
        guard let provider else {
            return Self.providerUnavailableResponse(path: Self.enginesPath)
        }
        do {
            let engines = try await provider.listEngines()
            return try Self.jsonResponse(SolverChessEnginesResponse(engines: engines))
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.enginesPath)
        }
    }

    @Sendable
    func analyze(request: Request, context: BasicRequestContext) async throws -> Response {
        switch await decodeBody(SolverChessAnalyzeRequest.self, from: request, path: Self.analyzePath) {
        case .failure(let response):
            return response
        case .success(let dto):
            do {
                try dto.validate()
            } catch {
                return ProviderErrorResponse.response(for: error, path: Self.analyzePath)
            }
            guard let provider else {
                return Self.providerUnavailableResponse(path: Self.analyzePath)
            }
            do {
                let result = try await provider.analyze(dto)
                try result.validateLines(maxMultiPV: dto.multiPV)
                return try Self.jsonResponse(result)
            } catch {
                return ProviderErrorResponse.response(for: error, path: Self.analyzePath)
            }
        }
    }

    @Sendable
    func runGauntlet(request: Request, context: BasicRequestContext) async throws -> Response {
        switch await decodeBody(SolverChessGauntletRequest.self, from: request, path: Self.gauntletPath) {
        case .failure(let response):
            return response
        case .success(let dto):
            do {
                try dto.validate()
            } catch {
                return ProviderErrorResponse.response(for: error, path: Self.gauntletPath)
            }
            guard let provider else {
                return Self.providerUnavailableResponse(path: Self.gauntletPath)
            }
            do {
                let result = try await provider.runGauntlet(dto)
                return try Self.jsonResponse(result)
            } catch {
                return ProviderErrorResponse.response(for: error, path: Self.gauntletPath)
            }
        }
    }
}

private extension SolverChessController {
    enum DecodeOutcome<T: Sendable>: Sendable {
        case success(T)
        case failure(Response)
    }

    func decodeBody<T: Decodable & Sendable>(
        _ type: T.Type,
        from request: Request,
        path: String
    ) async -> DecodeOutcome<T> {
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.bodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return .failure(ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "Request body exceeds \(Self.bodyLimit >> 10) KB limit.",
                path: path
            ))
        } catch {
            return .failure(ProviderErrorResponse.response(
                status: .badRequest,
                message: "Unable to read request body for \(path).",
                path: path
            ))
        }
        let data = Data(buffer.readableBytesView)
        do {
            return .success(try JSONDecoder().decode(T.self, from: data))
        } catch {
            return .failure(ProviderErrorResponse.response(
                status: .badRequest,
                message: "Invalid JSON body for \(path): \(error.localizedDescription)",
                error: error,
                shape: .openAI
            ))
        }
    }

    static func providerUnavailableResponse(path: String) -> Response {
        ProviderErrorResponse.response(
            status: .serviceUnavailable,
            message: "Solver chess service provider is not configured on this server.",
            shape: .openAI
        )
    }

    static func jsonResponse<T: Encodable>(_ value: T) throws -> Response {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        let data = try encoder.encode(value)
        var buffer = ByteBuffer()
        buffer.writeBytes(data)
        return Response(
            status: .ok,
            headers: [.contentType: "application/json; charset=utf-8"],
            body: ResponseBody(byteBuffer: buffer)
        )
    }
}
