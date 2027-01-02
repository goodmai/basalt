import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

public struct CaleCartridgeSwapRESTRequest: Sendable, Codable, Equatable {
    public let alias: String
    public let expectedGenerationID: UInt64?
    public let availableUMABytes: Int64?
    public let forceCacheClear: Bool

    enum CodingKeys: String, CodingKey {
        case alias
        case expectedGenerationID = "expected_generation_id"
        case expectedEpoch = "expected_epoch"
        case availableUMABytes = "available_uma_bytes"
        case forceCacheClear = "force_cache_clear"
    }

    public init(
        alias: String, expectedGenerationID: UInt64? = nil,
        availableUMABytes: Int64? = nil, forceCacheClear: Bool = true
    ) {
        (self.alias, self.expectedGenerationID, self.availableUMABytes, self.forceCacheClear) =
            (alias, expectedGenerationID, availableUMABytes, forceCacheClear)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        alias = try c.decode(String.self, forKey: .alias)
        expectedGenerationID = try c.decodeIfPresent(UInt64.self, forKey: .expectedGenerationID)
            ?? c.decodeIfPresent(UInt64.self, forKey: .expectedEpoch)
        availableUMABytes = try c.decodeIfPresent(Int64.self, forKey: .availableUMABytes)
        forceCacheClear = try c.decodeIfPresent(Bool.self, forKey: .forceCacheClear) ?? true
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(alias, forKey: .alias)
        try c.encodeIfPresent(expectedGenerationID, forKey: .expectedGenerationID)
        try c.encodeIfPresent(availableUMABytes, forKey: .availableUMABytes)
        try c.encode(forceCacheClear, forKey: .forceCacheClear)
    }

    public func validate() throws(BasaltError) {
        try CaleCartridgeCatalog.validateAlias(alias)
        if let availableUMABytes, availableUMABytes < 0 {
            throw .invalidRequestStructure(details: "cale: available_uma_bytes must be non-negative")
        }
    }
}

public struct CaleCartridgeComposeRESTRequest: Sendable, Codable, Equatable {
    public static let supportedOperations: Set<String> = [
        "add", "subtract", "average", "ties", "slerp", "orthogonal", "dare-ties", "dare_ties",
    ]

    public let lhsAlias, rhsAlias, operation, outputDirectory: String
    public var outputAlias: String?
    public var lhsWeight, rhsWeight, tiesDensity, dareDropRate, slerpT, scalingLambda: Float?
    public var seed: UInt64?

    enum CodingKeys: String, CodingKey {
        case lhsAlias = "lhs_alias", rhsAlias = "rhs_alias", operation, outputDirectory = "output_directory"
        case outputAlias = "output_alias", lhsWeight = "lhs_weight", rhsWeight = "rhs_weight"
        case tiesDensity = "ties_density", dareDropRate = "dare_drop_rate", slerpT = "slerp_t"
        case scalingLambda = "scaling_lambda", seed
    }

    public init(lhsAlias: String, rhsAlias: String, operation: String, outputDirectory: String, outputAlias: String? = nil) {
        (self.lhsAlias, self.rhsAlias, self.operation, self.outputDirectory, self.outputAlias) =
            (lhsAlias, rhsAlias, operation, outputDirectory, outputAlias)
    }

    public func validate() throws(BasaltError) {
        try CaleCartridgeCatalog.validateAlias(lhsAlias)
        try CaleCartridgeCatalog.validateAlias(rhsAlias)
        if let outputAlias { try CaleCartridgeCatalog.validateAlias(outputAlias) }
        let normalizedOp = operation.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard Self.supportedOperations.contains(normalizedOp) else {
            throw .invalidRequestStructure(details: "cale: unsupported compose operation '\(operation)'")
        }
        let trimmedDir = outputDirectory.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedDir.isEmpty, !trimmedDir.contains("\0"), !trimmedDir.contains("\\"),
              !trimmedDir.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F }),
              !trimmedDir.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .invalidRequestStructure(details: "cale: invalid output_directory")
        }
        try validateNumericOptions()
    }

    private func validateNumericOptions() throws(BasaltError) {
        if let lhsWeight, !lhsWeight.isFinite { throw .invalidRequestStructure(details: "cale: lhs_weight must be finite") }
        if let rhsWeight, !rhsWeight.isFinite { throw .invalidRequestStructure(details: "cale: rhs_weight must be finite") }
        if let scalingLambda, !scalingLambda.isFinite { throw .invalidRequestStructure(details: "cale: scaling_lambda must be finite") }
        if let tiesDensity, !(tiesDensity.isFinite && tiesDensity > 0 && tiesDensity <= 1) {
            throw .invalidRequestStructure(details: "cale: ties_density must be in (0, 1]")
        }
        if let dareDropRate, !(dareDropRate.isFinite && dareDropRate >= 0 && dareDropRate < 1) {
            throw .invalidRequestStructure(details: "cale: dare_drop_rate must be in [0, 1)")
        }
        if let slerpT, !(slerpT.isFinite && slerpT >= 0 && slerpT <= 1) {
            throw .invalidRequestStructure(details: "cale: slerp_t must be in [0, 1]")
        }
    }
}

public struct CaleCartridgeEpochMetadata: Sendable, Codable, Equatable {
    public let generationID, swapEpoch, promptCacheEpoch: UInt64
    public let kvCacheFenceKey: String
    public let isSwapping: Bool

    public init(generationID: UInt64, swapEpoch: UInt64, promptCacheEpoch: UInt64, kvCacheFenceKey: String, isSwapping: Bool = false) {
        (self.generationID, self.swapEpoch, self.promptCacheEpoch, self.kvCacheFenceKey, self.isSwapping) =
            (generationID, swapEpoch, promptCacheEpoch, kvCacheFenceKey, isSwapping)
    }
}

public struct CaleCartridgeListRESTResponse: Sendable, Codable, Equatable {
    public let backbone: CaleBackboneSpec
    public let cartridges: [CaleCartridgeEntry]
    public let activeAlias, defaultAlias: String?
    public let generationID, swapEpoch, promptCacheEpoch: UInt64
    public let kvCacheFenceKey: String
    public let isSwapping: Bool

    enum CodingKeys: String, CodingKey {
        case backbone, cartridges, activeAlias = "active_alias", defaultAlias = "default_alias"
        case generationID = "generation_id", swapEpoch = "swap_epoch", promptCacheEpoch = "prompt_cache_epoch"
        case kvCacheFenceKey = "kv_cache_fence_key", isSwapping = "is_swapping"
    }

    public init(
        backbone: CaleBackboneSpec, cartridges: [CaleCartridgeEntry],
        activeAlias: String?, defaultAlias: String?, epochs: CaleCartridgeEpochMetadata
    ) {
        (self.backbone, self.cartridges, self.activeAlias, self.defaultAlias) = (backbone, cartridges, activeAlias, defaultAlias)
        (self.generationID, self.swapEpoch, self.promptCacheEpoch) = (epochs.generationID, epochs.swapEpoch, epochs.promptCacheEpoch)
        (self.kvCacheFenceKey, self.isSwapping) = (epochs.kvCacheFenceKey, epochs.isSwapping)
    }
}

public struct CaleCartridgeSwapMetrics: Sendable, Codable, Equatable {
    public let durationMs: Double
    public let traceInvalidated, memoryCacheCleared: Bool

    public init(durationMs: Double, traceInvalidated: Bool, memoryCacheCleared: Bool) {
        (self.durationMs, self.traceInvalidated, self.memoryCacheCleared) = (durationMs, traceInvalidated, memoryCacheCleared)
    }
}

public struct CaleCartridgeSwapRESTResponse: Sendable, Codable, Equatable {
    public let previousAlias: String?
    public let activeAlias, kvCacheFenceKey, sha256: String
    public let generationID, swapEpoch, promptCacheEpoch: UInt64
    public let budgetCheck: CaleMemoryBudgetCheck
    public let durationMs: Double
    public let traceInvalidated, memoryCacheCleared: Bool

    enum CodingKeys: String, CodingKey {
        case previousAlias = "previous_alias", activeAlias = "active_alias", generationID = "generation_id"
        case swapEpoch = "swap_epoch", promptCacheEpoch = "prompt_cache_epoch", kvCacheFenceKey = "kv_cache_fence_key"
        case sha256, budgetCheck = "budget_check", durationMs = "duration_ms"
        case traceInvalidated = "trace_invalidated", memoryCacheCleared = "memory_cache_cleared"
    }

    public init(
        previousAlias: String?, activeAlias: String, sha256: String,
        budgetCheck: CaleMemoryBudgetCheck, epochs: CaleCartridgeEpochMetadata, metrics: CaleCartridgeSwapMetrics
    ) {
        (self.previousAlias, self.activeAlias, self.sha256, self.budgetCheck) = (previousAlias, activeAlias, sha256, budgetCheck)
        (self.generationID, self.swapEpoch, self.promptCacheEpoch, self.kvCacheFenceKey) =
            (epochs.generationID, epochs.swapEpoch, epochs.promptCacheEpoch, epochs.kvCacheFenceKey)
        (self.durationMs, self.traceInvalidated, self.memoryCacheCleared) =
            (metrics.durationMs, metrics.traceInvalidated, metrics.memoryCacheCleared)
    }
}

public struct CaleCartridgeArtifactSummary: Sendable, Codable, Equatable {
    public let weightsPath, weightsSHA256, manifestPath, manifestSHA256: String
    public let weightsBytes: Int64
    public let tensorCount, elementCount: Int

    public init(
        weightsPath: String, weightsSHA256: String, weightsBytes: Int64,
        manifestPath: String, manifestSHA256: String, counts: CaleCartridgeTensorCounts
    ) {
        (self.weightsPath, self.weightsSHA256, self.weightsBytes, self.manifestPath, self.manifestSHA256) =
            (weightsPath, weightsSHA256, weightsBytes, manifestPath, manifestSHA256)
        (self.tensorCount, self.elementCount) = (counts.tensors, counts.elements)
    }
}

public struct CaleCartridgeTensorCounts: Sendable, Codable, Equatable {
    public let tensors, elements: Int

    public init(tensors: Int, elements: Int) {
        (self.tensors, self.elements) = (tensors, elements)
    }
}

public struct CaleCartridgeComposeRESTResponse: Sendable, Codable, Equatable {
    public let lhsAlias, rhsAlias, composedAlias, operation: String
    public let weightsPath, weightsSHA256, manifestPath, manifestSHA256: String
    public let weightsBytes: Int64
    public let tensorCount, elementCount: Int

    enum CodingKeys: String, CodingKey {
        case lhsAlias = "lhs_alias", rhsAlias = "rhs_alias", composedAlias = "composed_alias", operation
        case weightsPath = "weights_path", weightsSHA256 = "weights_sha256", weightsBytes = "weights_bytes"
        case manifestPath = "manifest_path", manifestSHA256 = "manifest_sha256"
        case tensorCount = "tensor_count", elementCount = "element_count"
    }

    public init(
        lhsAlias: String, rhsAlias: String, composedAlias: String, operation: String,
        artifact: CaleCartridgeArtifactSummary
    ) {
        (self.lhsAlias, self.rhsAlias, self.composedAlias, self.operation) = (lhsAlias, rhsAlias, composedAlias, operation)
        (self.weightsPath, self.weightsSHA256, self.weightsBytes) = (artifact.weightsPath, artifact.weightsSHA256, artifact.weightsBytes)
        (self.manifestPath, self.manifestSHA256) = (artifact.manifestPath, artifact.manifestSHA256)
        (self.tensorCount, self.elementCount) = (artifact.tensorCount, artifact.elementCount)
    }
}

public struct CaleCartridgesControl: Sendable {
    public let list: @Sendable () async throws(BasaltError) -> CaleCartridgeListRESTResponse
    public let swap: @Sendable (CaleCartridgeSwapRESTRequest) async throws(BasaltError) -> CaleCartridgeSwapRESTResponse
    public let compose: @Sendable (CaleCartridgeComposeRESTRequest) async throws(BasaltError) -> CaleCartridgeComposeRESTResponse

    public init(
        list: @escaping @Sendable () async throws(BasaltError) -> CaleCartridgeListRESTResponse,
        swap: @escaping @Sendable (CaleCartridgeSwapRESTRequest) async throws(BasaltError) -> CaleCartridgeSwapRESTResponse,
        compose: @escaping @Sendable (CaleCartridgeComposeRESTRequest) async throws(BasaltError) -> CaleCartridgeComposeRESTResponse
    ) {
        (self.list, self.swap, self.compose) = (list, swap, compose)
    }
}

public struct CaleCartridgesController: Sendable {
    public static let bodyLimit = 256 << 10
    public static let listPath = "/v1/cale/cartridges"
    public static let swapPath = "/v1/cale/cartridges/swap"
    public static let composePath = "/v1/cale/cartridges/compose"

    public let control: CaleCartridgesControl?
    public let allowedOrigins: Set<String>
    let listener: RESTListenerPort?

    public init(control: CaleCartridgesControl?, allowedOrigins: [String] = []) {
        self.init(control: control, allowedOrigins: allowedOrigins, listener: nil)
    }

    init(control: CaleCartridgesControl?, allowedOrigins: [String] = [], listener: RESTListenerPort?) {
        self.control = control
        self.allowedOrigins = Set(allowedOrigins.compactMap { RequestGuardMiddleware.parseOrigin($0)?.origin })
        self.listener = listener
    }

    package func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/cale/cartridges", use: listCartridges)
        group.post("/cale/cartridges/swap", use: swapCartridge)
        group.post("/cale/cartridges/compose", use: composeCartridges)
        group.get("/cartridges", use: listCartridges)
        group.post("/cartridges/activate", use: swapCartridge)
    }

    @Sendable
    func listCartridges(request: Request, context _: BasicRequestContext) async -> Response {
        guard let control else { return Self.unavailableResponse(path: Self.listPath) }
        do {
            return Self.json(try await control.list(), path: Self.listPath)
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.listPath)
        }
    }

    @Sendable
    func swapCartridge(request: Request, context _: BasicRequestContext) async -> Response {
        if let rejected = validateOrigin(request, path: Self.swapPath) { return rejected }
        switch await Self.decodeBody(CaleCartridgeSwapRESTRequest.self, from: request, path: Self.swapPath) {
        case .failure(let response):
            return response
        case .success(let payload):
            do { try payload.validate() } catch { return ProviderErrorResponse.response(for: error, path: Self.swapPath) }
            guard let control else { return Self.unavailableResponse(path: Self.swapPath) }
            do { return Self.json(try await control.swap(payload), path: Self.swapPath) }
            catch { return ProviderErrorResponse.response(for: error, path: Self.swapPath) }
        }
    }

    @Sendable
    func composeCartridges(request: Request, context _: BasicRequestContext) async -> Response {
        if let rejected = validateOrigin(request, path: Self.composePath) { return rejected }
        switch await Self.decodeBody(CaleCartridgeComposeRESTRequest.self, from: request, path: Self.composePath) {
        case .failure(let response):
            return response
        case .success(let payload):
            do { try payload.validate() } catch { return ProviderErrorResponse.response(for: error, path: Self.composePath) }
            guard let control else { return Self.unavailableResponse(path: Self.composePath) }
            do { return Self.json(try await control.compose(payload), path: Self.composePath) }
            catch { return ProviderErrorResponse.response(for: error, path: Self.composePath) }
        }
    }
}

private extension CaleCartridgesController {
    enum DecodeOutcome<T: Sendable>: Sendable {
        case success(T)
        case failure(Response)
    }

    func validateOrigin(_ request: Request, path: String) -> Response? {
        if let fetchField = HTTPField.Name("Sec-Fetch-Site"),
           request.headers[values: fetchField].contains(where: {
               $0.trimmingCharacters(in: .whitespaces).lowercased() == "cross-site"
           }) {
            return ProviderErrorResponse.response(
                for: BasaltError.authenticationFailed(details: "cale: cross-site request rejected for cartridge mutation"),
                path: path
            )
        }
        let origins = request.headers[values: .origin]
        guard !origins.isEmpty else { return nil }
        guard origins.count == 1, let parsed = RequestGuardMiddleware.parseOrigin(origins[0]) else {
            return ProviderErrorResponse.response(
                for: BasaltError.authenticationFailed(details: "cale: request origin rejected for cartridge mutation"),
                path: path
            )
        }
        let loopbackAllowed = RequestGuardMiddleware.loopbackHosts.contains(parsed.host)
            && (listener?.matches(parsed.port) ?? true)
        guard loopbackAllowed || allowedOrigins.contains(parsed.origin) else {
            return ProviderErrorResponse.response(
                for: BasaltError.authenticationFailed(details: "cale: request origin rejected for cartridge mutation"),
                path: path
            )
        }
        return nil
    }

    static func decodeBody<T: Decodable & Sendable>(_ type: T.Type, from request: Request, path: String) async -> DecodeOutcome<T> {
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.bodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return .failure(ProviderErrorResponse.response(
                status: .contentTooLarge, message: "Request body exceeds \(Self.bodyLimit >> 10) KB limit.", path: path
            ))
        } catch {
            return .failure(ProviderErrorResponse.response(
                for: BasaltError.invalidRequestStructure(details: "Unable to read request body for \(path)."), path: path
            ))
        }
        do {
            return .success(try JSONDecoder().decode(T.self, from: Data(buffer.readableBytesView)))
        } catch {
            return .failure(ProviderErrorResponse.response(
                for: BasaltError.invalidRequestStructure(details: "Invalid JSON body for \(path): \(error.localizedDescription)"),
                path: path
            ))
        }
    }

    static func unavailableResponse(path: String) -> Response {
        ProviderErrorResponse.response(
            status: .serviceUnavailable,
            message: "CALE cartridge runtime is not configured on this server.",
            path: path
        )
    }

    static func json(_ value: some Encodable, path: String) -> Response {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        do {
            var buffer = ByteBuffer()
            buffer.writeBytes(try encoder.encode(value))
            return Response(status: .ok, headers: [.contentType: "application/json; charset=utf-8"], body: ResponseBody(byteBuffer: buffer))
        } catch {
            return ProviderErrorResponse.response(
                status: .internalServerError, message: "Failed to encode CALE cartridge JSON response.", path: path
            )
        }
    }
}
