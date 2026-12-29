import BasaltCore
import CryptoKit
import Darwin
import Foundation
import MLX

public enum CaleTensorComposeOperation: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case add, subtract, average, ties, slerp, orthogonal
    case dareTies = "dare-ties"

    public static func parse(_ raw: String) -> CaleTensorComposeOperation? {
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return Self(rawValue: normalized) ?? ((normalized == "dare_ties" || normalized == "dareties") ? .dareTies : nil)
    }

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        guard let parsed = Self.parse(raw) else {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "Unsupported CALE op '\(raw)'"))
        }
        self = parsed
    }
}

public struct CaleTensorBuffer: Sendable, Codable, Equatable {
    public let dtype: String
    public let shape: [Int]
    public let values: [Float]
    public init(shape: [Int], values: [Float], dtype: String = "F32") { (self.dtype, self.shape, self.values) = (dtype.uppercased(), shape, values) }
    public var elementCount: Int { shape.isEmpty ? 0 : shape.reduce(1, *) }

    public func validate(name: String, path: String = "<tensor>") throws(BasaltError) {
        guard ["F32", "F16", "BF16"].contains(dtype), !shape.isEmpty else { throw .weightsCorrupted(path: path, reason: "cale: invalid dtype/shape for '\(name)'") }
        var total = 1
        for dim in shape {
            guard dim > 0 else { throw .weightsCorrupted(path: path, reason: "cale: non-positive dim in '\(name)'") }
            let (prod, overflow) = total.multipliedReportingOverflow(by: dim)
            guard !overflow, prod <= CaleSafetensorsIO.maxElementsPerTensor else { throw .weightsCorrupted(path: path, reason: "cale: tensor '\(name)' exceeds cap") }
            total = prod
        }
        guard values.count == total, values.allSatisfy(\.isFinite) else { throw .weightsCorrupted(path: path, reason: "cale: tensor '\(name)' count/finite mismatch") }
    }
}

public struct CaleCartridgeComposeOptions: Sendable, Codable, Equatable {
    public var lhsWeight: Float = 1.0, rhsWeight: Float = 1.0, tiesDensity: Float = 0.2
    public var dareDropRate: Float = 0.5, slerpT: Float = 0.5, scalingLambda: Float = 1.0
    public var seed: UInt64 = 42
    public var outputAlias: String?
    public var kind: CaleCartridgeKind = .specialist
    enum CodingKeys: String, CodingKey {
        case lhsWeight = "lhs_weight", rhsWeight = "rhs_weight", tiesDensity = "ties_density", dareDropRate = "dare_drop_rate"
        case slerpT = "slerp_t", scalingLambda = "scaling_lambda", seed, outputAlias = "output_alias", kind
    }

    public init(
        tiesDensity: Float = 0.2, dareDropRate: Float = 0.5, slerpT: Float = 0.5,
        seed: UInt64 = 42, outputAlias: String? = nil, kind: CaleCartridgeKind = .specialist
    ) {
        (self.tiesDensity, self.dareDropRate, self.slerpT) = (tiesDensity, dareDropRate, slerpT)
        (self.seed, self.outputAlias, self.kind) = (seed, outputAlias, kind)
    }

    public func validate() throws(BasaltError) {
        guard lhsWeight.isFinite, rhsWeight.isFinite, scalingLambda.isFinite,
              tiesDensity.isFinite, tiesDensity > 0, tiesDensity <= 1,
              dareDropRate.isFinite, dareDropRate >= 0, dareDropRate < 1,
              slerpT.isFinite, slerpT >= 0, slerpT <= 1 else {
            throw .invalidRequestStructure(details: "cale: compose numeric options out of bounds or non-finite")
        }
        if let outputAlias { try CaleCartridgeCatalog.validateAlias(outputAlias) }
    }
}

public struct CaleCartridgeTelemetry: Sendable, Codable, Equatable {
    public var totalSwaps = 0, successfulSwaps = 0, failedSwaps = 0, budgetRefusals = 0, rollbacks = 0, compositions = 0
    public var lastSwapDurationMs: Double?
    public var lastSwappedAlias, lastRollbackReason: String?
    enum CodingKeys: String, CodingKey {
        case totalSwaps = "total_swaps", successfulSwaps = "successful_swaps", failedSwaps = "failed_swaps", budgetRefusals = "budget_refusals"
        case rollbacks, compositions, lastSwapDurationMs = "last_swap_duration_ms", lastSwappedAlias = "last_swapped_alias", lastRollbackReason = "last_rollback_reason"
    }
    public init() {}
}

public struct CaleCartridgeInventorySnapshot: Sendable, Codable, Equatable {
    public let backbone: CaleBackboneSpec
    public let cartridges: [CaleCartridgeEntry]
    public let activeAlias, defaultAlias: String?
    public let generationID, swapEpoch, promptCacheEpoch: UInt64
    public let kvCacheFenceKey: String
    public let isSwapping: Bool
    public let telemetry: CaleCartridgeTelemetry
    enum CodingKeys: String, CodingKey {
        case backbone, cartridges, activeAlias = "active_alias", defaultAlias = "default_alias", generationID = "generation_id"
        case swapEpoch = "swap_epoch", promptCacheEpoch = "prompt_cache_epoch", kvCacheFenceKey = "kv_cache_fence_key", isSwapping = "is_swapping", telemetry
    }
}

public struct CaleCartridgeSwapReceipt: Sendable, Codable, Equatable {
    public let previousAlias: String?
    public let activeAlias, kvCacheFenceKey, sha256: String
    public let generationID, swapEpoch, promptCacheEpoch: UInt64
    public let budgetCheck: CaleMemoryBudgetCheck
    public let durationMs: Double
    public let traceInvalidated, memoryCacheCleared: Bool
    enum CodingKeys: String, CodingKey {
        case previousAlias = "previous_alias", activeAlias = "active_alias", generationID = "generation_id", swapEpoch = "swap_epoch"
        case promptCacheEpoch = "prompt_cache_epoch", kvCacheFenceKey = "kv_cache_fence_key", sha256, budgetCheck = "budget_check"
        case durationMs = "duration_ms", traceInvalidated = "trace_invalidated", memoryCacheCleared = "memory_cache_cleared"
    }
}

public struct CaleCartridgeComposeReceipt: Sendable, Codable, Equatable {
    public let lhsAlias, rhsAlias, composedAlias: String
    public let operation: CaleTensorComposeOperation
    public let weightsPath, weightsSHA256, manifestPath, manifestSHA256: String
    public let weightsBytes: Int64
    public let tensorCount, elementCount: Int
    enum CodingKeys: String, CodingKey {
        case lhsAlias = "lhs_alias", rhsAlias = "rhs_alias", composedAlias = "composed_alias", operation
        case weightsPath = "weights_path", weightsSHA256 = "weights_sha256", weightsBytes = "weights_bytes"
        case manifestPath = "manifest_path", manifestSHA256 = "manifest_sha256", tensorCount = "tensor_count", elementCount = "element_count"
    }
}

public struct CaleCartridgeMaintenanceHooks: Sendable {
    public let invalidateTraces, clearMemoryCache: @Sendable () async -> Void
    public init(invalidateTraces: @escaping @Sendable () async -> Void, clearMemoryCache: @escaping @Sendable () async -> Void) { (self.invalidateTraces, self.clearMemoryCache) = (invalidateTraces, clearMemoryCache) }
    public static let noop = CaleCartridgeMaintenanceHooks(invalidateTraces: {}, clearMemoryCache: {})
    public static func mlx(invalidateTraces: @escaping @Sendable () async -> Void = {}) -> CaleCartridgeMaintenanceHooks { CaleCartridgeMaintenanceHooks(invalidateTraces: invalidateTraces, clearMemoryCache: { Memory.clearCache() }) }
}

public actor CaleCartridgeManager {
    public typealias Loader = @Sendable (CaleCartridgeEntry, URL?) async throws -> Void
    public typealias TensorLoader = @Sendable (CaleCartridgeEntry, URL?) async throws -> [String: CaleTensorBuffer]

    private var reducer: CaleCartridgeSwapReducer
    private var swapTarget: String?
    private var generationID: UInt64 = 0, telemetry = CaleCartridgeTelemetry()
    private let cartridgeRoot: URL?, maintenance: CaleCartridgeMaintenanceHooks, tensorLoader: TensorLoader?

    public init(
        catalog: CaleCartridgeCatalog, initialAlias: String? = nil, cartridgeRoot: URL? = nil,
        maintenance: CaleCartridgeMaintenanceHooks = .noop, tensorLoader: TensorLoader? = nil
    ) throws(BasaltError) {
        self.reducer = try CaleCartridgeSwapReducer(catalog: catalog, initialAlias: initialAlias)
        (self.cartridgeRoot, self.maintenance, self.tensorLoader) = (cartridgeRoot, maintenance, tensorLoader)
    }

    public func currentGenerationID() -> UInt64 { generationID }

    public func listCartridges() -> CaleCartridgeInventorySnapshot {
        let s = reducer.state
        return CaleCartridgeInventorySnapshot(
            backbone: reducer.catalog.backbone, cartridges: reducer.catalog.cartridges, activeAlias: s.activeAlias,
            defaultAlias: reducer.catalog.defaultAlias, generationID: generationID, swapEpoch: s.swapEpoch,
            promptCacheEpoch: s.promptCacheEpoch, kvCacheFenceKey: s.kvCacheFenceKey, isSwapping: swapTarget != nil, telemetry: telemetry
        )
    }

    public func swap(
        alias: String, availableUMABytes: Int64, reservedOverheadBytes: Int64 = 0,
        expectedGenerationID: UInt64? = nil, loader: @escaping Loader
    ) async throws(BasaltError) -> CaleCartridgeSwapReceipt {
        if let swapTarget {
            throw .modelSwitching(from: reducer.state.activeAlias ?? "backbone", to: swapTarget)
        }
        swapTarget = alias
        defer { swapTarget = nil }
        let prepared = try prepareSwap(alias: alias, availableUMABytes: availableUMABytes, reservedOverheadBytes: reservedOverheadBytes, expectedGenerationID: expectedGenerationID)
        let begun = try reducer.beginSwap(alias: alias, expectedEpoch: reducer.state.swapEpoch, availableUMABytes: availableUMABytes, reservedOverheadBytes: reservedOverheadBytes)
        let capturedGen = generationID, start = ContinuousClock.now
        telemetry.totalSwaps += 1
        do { try await loader(prepared.entry, prepared.verifiedURL) }
        catch let err as BasaltError { await rollbackSwapFailure(token: begun.token, capturedGeneration: capturedGen, reason: err.localizedDescription); throw err }
        catch is CancellationError { await rollbackSwapFailure(token: begun.token, capturedGeneration: capturedGen, reason: "swap cancelled"); throw BasaltError.cancelled }
        catch {
            await rollbackSwapFailure(token: begun.token, capturedGeneration: capturedGen, reason: error.localizedDescription)
            throw BasaltError.inferenceError("cale: cartridge loader failed for '\(alias)': \(error.localizedDescription)")
        }
        return try await finalizeSwap(entry: prepared.entry, budget: prepared.budget, begun: begun, capturedGeneration: capturedGen, start: start)
    }

    public func compose(
        lhsAlias: String, rhsAlias: String, operation: CaleTensorComposeOperation,
        outputDirectory: URL, allowedRoots: [URL], options: CaleCartridgeComposeOptions = CaleCartridgeComposeOptions()
    ) async throws(BasaltError) -> CaleCartridgeComposeReceipt {
        try CaleCartridgeCatalog.validateAlias(lhsAlias); try CaleCartridgeCatalog.validateAlias(rhsAlias); try options.validate()
        guard let lhsEntry = reducer.catalog.entry(forAlias: lhsAlias) else { throw .modelNotFound(identifier: lhsAlias) }
        guard let rhsEntry = reducer.catalog.entry(forAlias: rhsAlias) else { throw .modelNotFound(identifier: rhsAlias) }
        let safeOutDir = try Self.resolveValidatedOutputDirectory(outputDirectory, allowedRoots: allowedRoots)
        let composed = try CaleCartridgeAlgebraCore.composeTensors(
            lhs: try await loadTensors(for: lhsEntry), rhs: try await loadTensors(for: rhsEntry), operation: operation, options: options
        )
        let spec = ComposePublishSpec(catalog: reducer.catalog, lhsAlias: lhsAlias, rhsAlias: rhsAlias, operation: operation, options: options)
        let receipt = try Self.publishComposedCartridge(spec, tensors: composed, outputDirectory: safeOutDir)
        telemetry.compositions += 1
        return receipt
    }

    private func prepareSwap(
        alias: String, availableUMABytes: Int64, reservedOverheadBytes: Int64, expectedGenerationID: UInt64?
    ) throws(BasaltError) -> (entry: CaleCartridgeEntry, budget: CaleMemoryBudgetCheck, verifiedURL: URL?) {
        try CaleCartridgeCatalog.validateAlias(alias)
        if let expectedGenerationID, expectedGenerationID != generationID {
            throw .invalidRequestStructure(details: "cale: expected generation \(expectedGenerationID) mismatches \(generationID)")
        }
        guard generationID < UInt64.max else { throw .invalidRequestStructure(details: "cale: generation_id overflow") }
        guard let entry = reducer.catalog.entry(forAlias: alias) else { throw .modelNotFound(identifier: alias) }
        let budget = try reducer.catalog.checkMemoryBudget(forAlias: alias, availableUMABytes: availableUMABytes, reservedOverheadBytes: reservedOverheadBytes)
        guard budget.admitted else {
            telemetry.budgetRefusals += 1
            let reqMB = budget.requiredBytes <= 0 ? 0 : Int(clamping: (budget.requiredBytes - 1) / 1_048_576 + 1)
            let availMB = budget.availableUMABytes <= 0 ? 0 : Int(clamping: budget.availableUMABytes / 1_048_576)
            throw .outOfMemory(requestedMB: reqMB, availableMB: availMB)
        }
        let verifiedURL: URL?
        if let root = cartridgeRoot { verifiedURL = try reducer.catalog.verifyCartridgeFile(forAlias: alias, under: root) } else { verifiedURL = nil }
        return (entry, budget, verifiedURL)
    }

    private func finalizeSwap(
        entry: CaleCartridgeEntry, budget: CaleMemoryBudgetCheck, begun: CaleSwapTransition,
        capturedGeneration: UInt64, start: ContinuousClock.Instant
    ) async throws(BasaltError) -> CaleCartridgeSwapReceipt {
        if Task.isCancelled { await rollbackSwapFailure(token: begun.token, capturedGeneration: capturedGeneration, reason: "swap cancelled before commit"); throw BasaltError.cancelled }
        guard generationID == capturedGeneration, reducer.state.pendingToken == begun.token else {
            await rollbackSwapFailure(token: begun.token, capturedGeneration: capturedGeneration, reason: "stale generation across await")
            throw .invalidRequestStructure(details: "cale: swap generation changed across await boundary")
        }
        let committed = try reducer.commitSwap(token: begun.token)
        generationID += 1
        await runMaintenance(for: committed.state)
        let elapsed = start.duration(to: ContinuousClock.now)
        let durationMs = max(0.0, Double(elapsed.components.seconds) * 1_000.0 + Double(elapsed.components.attoseconds) / 1e15)
        telemetry.successfulSwaps += 1
        (telemetry.lastSwapDurationMs, telemetry.lastSwappedAlias, telemetry.lastRollbackReason) = (durationMs, entry.alias, nil)
        return CaleCartridgeSwapReceipt(
            previousAlias: begun.token.previousAlias, activeAlias: entry.alias, kvCacheFenceKey: committed.state.kvCacheFenceKey,
            sha256: entry.sha256, generationID: generationID, swapEpoch: committed.state.swapEpoch,
            promptCacheEpoch: committed.state.promptCacheEpoch, budgetCheck: budget, durationMs: durationMs,
            traceInvalidated: true, memoryCacheCleared: true
        )
    }

    private func rollbackSwapFailure(token: CaleSwapToken, capturedGeneration: UInt64, reason: String) async {
        await withTaskCancellationShield {
            guard generationID == capturedGeneration, reducer.state.pendingToken == token else { return }
            if let rolled = try? reducer.rollbackSwap(token: token, reason: reason) { await runMaintenance(for: rolled.state) }
            telemetry.failedSwaps += 1; telemetry.rollbacks += 1; telemetry.lastRollbackReason = reason
        }
    }

    private func runMaintenance(for completed: CaleSwapState) async {
        await withTaskCancellationShield {
            await maintenance.invalidateTraces(); await maintenance.clearMemoryCache()
            try? reducer.acknowledgeRuntimeMaintenance(for: completed, traceInvalidated: true, memoryCacheCleared: true)
        }
    }

    private func loadTensors(for entry: CaleCartridgeEntry) async throws(BasaltError) -> [String: CaleTensorBuffer] {
        let verifiedURL: URL?
        if let root = cartridgeRoot { verifiedURL = try reducer.catalog.verifyCartridgeFile(forAlias: entry.alias, under: root) } else { verifiedURL = nil }
        if let tensorLoader {
            do { return try await tensorLoader(entry, verifiedURL) }
            catch let err as BasaltError { throw err }
            catch { throw .weightsCorrupted(path: entry.relativePath, reason: "cale: tensor load failed: \(error.localizedDescription)") }
        }
        guard let verifiedURL else { throw .modelConfigurationInvalid(path: entry.relativePath, reason: "cale: cartridgeRoot or tensorLoader required") }
        return try CaleSafetensorsIO.readFile(at: verifiedURL)
    }
}

extension CaleCartridgeManager {
    private struct ComposePublishSpec: Sendable {
        let catalog: CaleCartridgeCatalog?; let lhsAlias, rhsAlias: String
        let operation: CaleTensorComposeOperation; let options: CaleCartridgeComposeOptions
    }

    public static func composeFiles(
        lhsPath: String, rhsPath: String, operation: CaleTensorComposeOperation,
        outputDirectory: URL, allowedRoots: [URL], options: CaleCartridgeComposeOptions = CaleCartridgeComposeOptions()
    ) throws(BasaltError) -> CaleCartridgeComposeReceipt {
        try options.validate()
        let safeOutDir = try resolveValidatedOutputDirectory(outputDirectory, allowedRoots: allowedRoots)
        let lhsFile = try resolveInputFile(lhsPath, allowedRoots: allowedRoots), rhsFile = try resolveInputFile(rhsPath, allowedRoots: allowedRoots)
        let composed = try CaleCartridgeAlgebraCore.composeTensors(
            lhs: try CaleSafetensorsIO.readFile(at: lhsFile.url), rhs: try CaleSafetensorsIO.readFile(at: rhsFile.url),
            operation: operation, options: options
        )
        let spec = ComposePublishSpec(catalog: lhsFile.catalog ?? rhsFile.catalog, lhsAlias: lhsFile.alias, rhsAlias: rhsFile.alias, operation: operation, options: options)
        return try publishComposedCartridge(spec, tensors: composed, outputDirectory: safeOutDir)
    }

    private static func resolveInputFile(
        _ rawPath: String, allowedRoots: [URL]
    ) throws(BasaltError) -> (url: URL, alias: String, catalog: CaleCartridgeCatalog?) {
        if let dirPath = try? VerifyPathPolicy.validateCheckpointDirectory(rawPath, allowedRoots: allowedRoots) {
            let dirURL = URL(fileURLWithPath: dirPath, isDirectory: true), manifestURL = dirURL.appending(component: CaleCartridgeCatalog.manifestFileName)
            let data = try HubPathContainment.readContainedFile(manifestURL, under: dirURL, maxBytes: CaleCartridgeCatalog.maxManifestBytes)
            let catalog = try CaleCartridgeCatalog.parse(manifestData: data, path: manifestURL.path)
            let alias = catalog.defaultAlias ?? catalog.cartridges[0].alias
            return (try catalog.verifyCartridgeFile(forAlias: alias, under: dirURL), alias, catalog)
        }
        let url = URL(fileURLWithPath: try VerifyPathPolicy.validateRegularFilePath(rawPath, allowedRoots: allowedRoots, maxBytes: CaleSafetensorsIO.maxShardBytes))
        let stem = url.deletingPathExtension().lastPathComponent
        return (url, try sanitizedAlias(stem.isEmpty ? "cartridge" : stem), nil)
    }

    private static func publishComposedCartridge(
        _ spec: ComposePublishSpec, tensors: [String: CaleTensorBuffer], outputDirectory: URL
    ) throws(BasaltError) -> CaleCartridgeComposeReceipt {
        let composedAlias = try sanitizedAlias(spec.options.outputAlias ?? "\(spec.lhsAlias)_\(spec.operation.rawValue)_\(spec.rhsAlias)")
        let weightsName = "\(composedAlias).safetensors", weightsURL = outputDirectory.appending(component: weightsName)
        let written = try CaleSafetensorsIO.writeAtomic(tensors, to: weightsURL, metadata: [
            "cale_operation": spec.operation.rawValue, "cale_lhs": spec.lhsAlias, "cale_rhs": spec.rhsAlias, "cale_alias": composedAlias,
        ])
        let entry = CaleCartridgeEntry(
            alias: composedAlias, kind: spec.options.kind, relativePath: weightsName, sha256: written.sha256,
            sizeBytes: written.sizeBytes, description: "Composed via \(spec.operation.rawValue)(\(spec.lhsAlias), \(spec.rhsAlias))"
        )
        let backbone = spec.catalog?.backbone ?? CaleBackboneSpec(
            modelID: "cale-composed-standalone", residentBytes: max(1, written.sizeBytes), relativePath: weightsName, sha256: written.sha256
        )
        let manifestData = try CaleCartridgeCatalog(backbone: backbone, cartridges: [entry], defaultAlias: composedAlias).encodeCanonical()
        let manifestSHA = CanonicalManifestDigest.sha256Hex(of: manifestData)
        let manifestURL = outputDirectory.appending(component: CaleCartridgeCatalog.manifestFileName)
        try ensureRegularOrMissing(manifestURL); try PosixIO.writeAtomic(data: manifestData, to: manifestURL)
        let readBack = try PosixIO.readRegularFile(path: manifestURL.path, maxBytes: CaleCartridgeCatalog.maxManifestBytes)
        guard CanonicalManifestDigest.sha256Hex(of: readBack) == manifestSHA else { throw .weightsCorrupted(path: manifestURL.path, reason: "cale: manifest SHA-256 mismatch") }
        return CaleCartridgeComposeReceipt(
            lhsAlias: spec.lhsAlias, rhsAlias: spec.rhsAlias, composedAlias: composedAlias, operation: spec.operation,
            weightsPath: weightsURL.path, weightsSHA256: written.sha256, manifestPath: manifestURL.path, manifestSHA256: manifestSHA,
            weightsBytes: written.sizeBytes, tensorCount: tensors.count, elementCount: tensors.values.reduce(0) { $0 + $1.values.count }
        )
    }

    private static func sanitizedAlias(_ raw: String) throws(BasaltError) -> String {
        var candidate = String(raw.map { ($0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" || $0 == ".")) ? $0 : "_" })
        candidate = candidate.replacingOccurrences(of: "..", with: "_")
        if let first = candidate.first, !(first.isASCII && (first.isLetter || first.isNumber)) { candidate = "c" + candidate }
        let bounded = String((candidate.isEmpty ? "composed" : candidate).prefix(64))
        try CaleCartridgeCatalog.validateAlias(bounded)
        return bounded
    }

    private static func ensureRegularOrMissing(_ url: URL) throws(BasaltError) {
        var st = Darwin.stat()
        if Darwin.lstat(url.path, &st) == 0, (st.st_mode & S_IFMT) != S_IFREG { throw .invalidRequestStructure(details: "cale: destination '\(url.lastPathComponent)' is not regular") }
    }
}

extension CaleCartridgeManager {
    package static func resolveValidatedOutputDirectory(_ directory: URL, allowedRoots: [URL]) throws(BasaltError) -> URL {
        let raw = directory.path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty, !raw.contains("\0"), !raw.contains("\\"), !allowedRoots.isEmpty,
              !raw.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F }),
              !raw.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .invalidRequestStructure(details: "cale: unsafe output_directory or empty allowedRoots")
        }
        let standardized = URL(fileURLWithPath: (raw as NSString).expandingTildeInPath).standardizedFileURL.path
        let canonicalRoots = allowedRoots.map { HubPathContainment.canonicalPath($0.standardizedFileURL.path) ?? $0.resolvingSymlinksInPath().standardizedFileURL.path }
        let rootMatch = try matchRootPrefix(standardized: standardized, allowedRoots: allowedRoots, canonicalRoots: canonicalRoots)
        try ensureSafeDirectoryChain(rootCanonical: rootMatch.root, components: rootMatch.components)
        guard let canonicalFinal = HubPathContainment.canonicalPath(standardized), PosixIO.isDirectoryNoFollow(path: canonicalFinal),
              VerifyPathPolicy.isContained(canonicalFinal, under: canonicalRoots) else {
            throw .invalidRequestStructure(details: "cale: output_directory escapes allowedRoots")
        }
        return URL(fileURLWithPath: canonicalFinal, isDirectory: true)
    }

    private static func matchRootPrefix(standardized: String, allowedRoots: [URL], canonicalRoots: [String]) throws(BasaltError) -> (root: String, components: [String]) {
        for (idx, rootURL) in allowedRoots.enumerated() {
            let rootCan = canonicalRoots[idx]
            for base in [rootURL.standardizedFileURL.path, rootCan] {
                if standardized == base { return (rootCan, []) }
                let prefix = base.hasSuffix("/") ? base : base + "/"
                if standardized.hasPrefix(prefix) {
                    let parts = standardized.dropFirst(prefix.count).split(separator: "/").map(String.init)
                    if !parts.contains("..") { return (rootCan, parts) }
                }
            }
        }
        throw .invalidRequestStructure(details: "cale: output_directory '\(standardized)' is outside allowedRoots")
    }

    private static func ensureSafeDirectoryChain(rootCanonical: String, components: [String]) throws(BasaltError) {
        var cursor = rootCanonical
        for part in components {
            cursor = cursor == "/" ? "/\(part)" : "\(cursor)/\(part)"
            var st = Darwin.stat()
            if Darwin.lstat(cursor, &st) == 0 {
                let kind = st.st_mode & S_IFMT
                guard kind != S_IFLNK, kind == S_IFDIR else { throw .invalidRequestStructure(details: "cale: symlink or non-dir in output_directory") }
            } else if errno == ENOENT {
                guard Darwin.mkdir(cursor, 0o755) == 0 || errno == EEXIST else { throw .invalidRequestStructure(details: "cale: mkdir failed") }
            } else { throw .invalidRequestStructure(details: "cale: lstat failed: \(PosixIO.errnoMessage())") }
        }
    }
}

extension CaleCartridgeAlgebraCore {
    public static func composeTensors(
        lhs: [String: CaleTensorBuffer], rhs: [String: CaleTensorBuffer],
        operation: CaleTensorComposeOperation, options: CaleCartridgeComposeOptions = CaleCartridgeComposeOptions()
    ) throws(BasaltError) -> [String: CaleTensorBuffer] {
        try options.validate()
        guard !lhs.isEmpty, lhs.count == rhs.count, Set(lhs.keys) == Set(rhs.keys) else {
            throw .invalidRequestStructure(details: "cale: compose requires non-empty tensor dicts with identical keys")
        }
        var out: [String: CaleTensorBuffer] = [:]
        out.reserveCapacity(lhs.count)
        for (idx, key) in lhs.keys.sorted().enumerated() {
            guard let a = lhs[key], let b = rhs[key] else { continue }
            try a.validate(name: key); try b.validate(name: key)
            guard a.shape == b.shape else { throw .invalidRequestStructure(details: "cale: shape mismatch for '\(key)'") }
            let vals = try applyTensorOp(lhs: a.values, rhs: b.values, operation: operation, options: options, salt: UInt64(idx + 1), name: key)
            out[key] = CaleTensorBuffer(shape: a.shape, values: vals, dtype: a.dtype)
        }
        return out
    }

    private static func applyTensorOp(
        lhs: [Float], rhs: [Float], operation: CaleTensorComposeOperation,
        options: CaleCartridgeComposeOptions, salt: UInt64, name: String
    ) throws(BasaltError) -> [Float] {
        let result: [Float]
        switch operation {
        case .add: result = zip(lhs, rhs).map { options.scalingLambda * (options.lhsWeight * $0 + options.rhsWeight * $1) }
        case .subtract: result = zip(lhs, rhs).map { options.scalingLambda * (options.lhsWeight * $0 - options.rhsWeight * $1) }
        case .average:
            let wSum = Double(options.lhsWeight) + Double(options.rhsWeight), wOk = wSum > 0 && options.lhsWeight >= 0 && options.rhsWeight >= 0
            result = zip(lhs, rhs).map { a, b in
                Float(Double(options.scalingLambda) * (wOk ? (Double(options.lhsWeight) * Double(a) + Double(options.rhsWeight) * Double(b)) / wSum : 0.5 * (Double(a) + Double(b))))
            }
        case .ties: result = tiesMerge(lhs: lhs, rhs: rhs, options: options)
        case .slerp: result = slerpMerge(lhs: lhs, rhs: rhs, t: Double(options.slerpT), scale: Double(options.scalingLambda))
        case .orthogonal: result = orthogonalMerge(lhs: lhs, rhs: rhs, options: options)
        case .dareTies:
            let a = applyDARE(lhs, dropRate: Double(options.dareDropRate), seed: options.seed ^ (salt &* 0x9E37_79B9_7F4A_7C15))
            let b = applyDARE(rhs, dropRate: Double(options.dareDropRate), seed: options.seed ^ ((salt &+ 1) &* 0xBF58_476D_1CE4_E5B9))
            result = tiesMerge(lhs: a, rhs: b, options: options)
        }
        guard result.allSatisfy(\.isFinite) else { throw .invalidRequestStructure(details: "cale: non-finite composed tensor '\(name)'") }
        return result
    }

    private static func trimTopK(_ values: [Float], density: Float, weight: Float) -> [Double] {
        guard !values.isEmpty else { return [] }
        let threshold = density < 1.0 ? values.map { abs($0) }.sorted(by: >)[max(1, min(values.count, Int(Float(values.count) * density))) - 1] : Float(0)
        return values.map { abs($0) >= threshold ? Double(weight) * Double($0) : 0.0 }
    }

    private static func tiesMerge(lhs: [Float], rhs: [Float], options: CaleCartridgeComposeOptions) -> [Float] {
        let ta = trimTopK(lhs, density: options.tiesDensity, weight: options.lhsWeight)
        let tb = trimTopK(rhs, density: options.tiesDensity, weight: options.rhsWeight)
        var out = Array(repeating: Float(0), count: ta.count)
        for i in 0 ..< ta.count {
            let sum = ta[i] + tb[i], elected: Double = sum > 0 ? 1 : (sum < 0 ? -1 : 0)
            guard elected != 0 else { continue }
            var (acc, cnt) = (0.0, 0.0)
            if ta[i] != 0 && (ta[i] > 0 ? 1.0 : -1.0) == elected { acc += ta[i]; cnt += 1 }
            if tb[i] != 0 && (tb[i] > 0 ? 1.0 : -1.0) == elected { acc += tb[i]; cnt += 1 }
            out[i] = cnt > 0 ? Float(Double(options.scalingLambda) * (acc / cnt)) : 0
        }
        return out
    }

    private static func slerpMerge(lhs: [Float], rhs: [Float], t: Double, scale: Double) -> [Float] {
        var (normASq, normBSq, dot) = (0.0, 0.0, 0.0)
        for i in 0 ..< lhs.count { let (a, b) = (Double(lhs[i]), Double(rhs[i])); normASq += a * a; normBSq += b * b; dot += a * b }
        let (normA, normB) = (normASq.squareRoot(), normBSq.squareRoot())
        guard normA > 1e-12, normB > 1e-12 else { return zip(lhs, rhs).map { Float(scale * ((1 - t) * Double($0) + t * Double($1))) } }
        let cosTheta = min(1.0, max(-1.0, dot / (normA * normB)))
        guard abs(cosTheta) <= 0.9995 else { return zip(lhs, rhs).map { Float(scale * ((1 - t) * Double($0) + t * Double($1))) } }
        let theta = acos(cosTheta), sinTheta = sin(theta)
        let (cA, cB, mag) = (sin((1 - t) * theta) / sinTheta, sin(t * theta) / sinTheta, (1 - t) * normA + t * normB)
        return zip(lhs, rhs).map { Float(scale * mag * (cA * (Double($0) / normA) + cB * (Double($1) / normB))) }
    }

    private static func orthogonalMerge(lhs: [Float], rhs: [Float], options: CaleCartridgeComposeOptions) -> [Float] {
        var (dot, normASq) = (0.0, 0.0)
        for i in 0 ..< lhs.count { let a = Double(lhs[i]); dot += a * Double(rhs[i]); normASq += a * a }
        let proj = normASq > 1e-12 ? dot / normASq : 0.0
        return zip(lhs, rhs).map { a, b in
            Float(Double(options.scalingLambda) * (Double(options.lhsWeight) * Double(a) + Double(options.rhsWeight) * (Double(b) - proj * Double(a))))
        }
    }

    private static func applyDARE(_ values: [Float], dropRate: Double, seed: UInt64) -> [Float] {
        guard dropRate > 0 else { return values }
        let keepProb = 1.0 - dropRate
        var rng = SplitMix64(seed: seed)
        return values.map { (Double(rng.next() >> 11) / Double(1 << 53)) < keepProb ? Float(Double($0) / keepProb) : 0 }
    }
}

public enum CaleSafetensorsIO: Sendable {
    public static let maxShardBytes = 512 * 1024 * 1024, maxElementsPerTensor = 64 * 1024 * 1024

    public static func encode(_ tensors: [String: CaleTensorBuffer], metadata: [String: String] = [:]) throws(BasaltError) -> Data {
        guard !tensors.isEmpty else { throw .invalidRequestStructure(details: "cale: cannot encode empty safetensors") }
        var headerObject: [String: Any] = metadata.isEmpty ? [:] : ["__metadata__": metadata], payload = Data()
        for key in tensors.keys.sorted() {
            guard let tensor = tensors[key] else { continue }
            try tensor.validate(name: key)
            let start = payload.count; appendValues(tensor, to: &payload)
            headerObject[key] = ["dtype": tensor.dtype, "shape": tensor.shape, "data_offsets": [start, payload.count]]
        }
        let headerData: Data
        do { headerData = try JSONSerialization.data(withJSONObject: headerObject, options: [.sortedKeys]) }
        catch { throw .weightsCorrupted(path: "<memory>", reason: "cale: header encode failed: \(error.localizedDescription)") }
        var headerLen = UInt64(headerData.count).littleEndian, out = Data(capacity: 8 + headerData.count + payload.count)
        withUnsafeBytes(of: &headerLen) { out.append(contentsOf: $0) }
        out.append(headerData); out.append(payload)
        return out
    }

    public static func decode(_ data: Data, path: String = "<memory>") throws(BasaltError) -> [String: CaleTensorBuffer] {
        guard data.count >= 8, data.count <= maxShardBytes,
              let headerLen = ModelInspector.safetensorsHeaderLength(data.prefix(8), fileSize: Int64(data.count)) else {
            throw .weightsCorrupted(path: path, reason: "cale: invalid safetensors byte length or header")
        }
        let headerEnd = 8 + headerLen, header: ModelInspector.SafetensorsHeader
        switch ModelInspector.parseSafetensorsHeader(data[data.startIndex + 8 ..< data.startIndex + headerEnd], fileSize: Int64(data.count)) {
        case .success(let parsed): header = parsed
        case .failure(let problem): throw .weightsCorrupted(path: path, reason: "cale: \(problem.message)")
        }
        let raw = data.bytes
        var tensors: [String: CaleTensorBuffer] = [:]
        tensors.reserveCapacity(header.tensors.count)
        for key in header.tensors.keys.sorted() {
            if let entry = header.tensors[key] { tensors[key] = try decodeTensor(raw, baseOffset: headerEnd, entry: entry, name: key, path: path) }
        }
        return tensors
    }

    public static func readFile(at url: URL) throws(BasaltError) -> [String: CaleTensorBuffer] {
        let fd = try PosixIO.openRegularReadOnly(path: url.path, allowSymlinks: false)
        let before = try fd.stat(), data = try fd.readAll(maxBytes: maxShardBytes, path: url.path), after = try fd.stat()
        guard after.st_size == before.st_size, after.st_ino == before.st_ino, after.st_dev == before.st_dev,
              after.st_mtimespec.tv_sec == before.st_mtimespec.tv_sec, after.st_mtimespec.tv_nsec == before.st_mtimespec.tv_nsec else {
            throw .weightsCorrupted(path: url.path, reason: "cale: safetensors file modified during read")
        }
        return try decode(data, path: url.path)
    }

    public static func writeAtomic(
        _ tensors: [String: CaleTensorBuffer], to url: URL, metadata: [String: String] = [:]
    ) throws(BasaltError) -> (sha256: String, sizeBytes: Int64) {
        var st = Darwin.stat()
        if Darwin.lstat(url.path, &st) == 0, (st.st_mode & S_IFMT) != S_IFREG {
            throw .invalidRequestStructure(details: "cale: refusing to overwrite non-regular '\(url.lastPathComponent)'")
        }
        let encoded = try encode(tensors, metadata: metadata), expectedSHA = CanonicalManifestDigest.sha256Hex(of: encoded)
        try PosixIO.writeAtomic(data: encoded, to: url)
        let verified = try PosixIO.readRegularFile(path: url.path, maxBytes: maxShardBytes, allowSymlinks: false)
        guard verified.count == encoded.count, CanonicalManifestDigest.sha256Hex(of: verified) == expectedSHA else { throw .weightsCorrupted(path: url.path, reason: "cale: safetensors SHA-256 verification failed") }
        return (expectedSHA, Int64(encoded.count))
    }

    private static func appendValues(_ tensor: CaleTensorBuffer, to payload: inout Data) {
        for v in tensor.values {
            if tensor.dtype == "F16" { var b = Float16(v).bitPattern.littleEndian; withUnsafeBytes(of: &b) { payload.append(contentsOf: $0) } }
            else if tensor.dtype == "BF16" { var b = UInt16(truncatingIfNeeded: v.bitPattern >> 16).littleEndian; withUnsafeBytes(of: &b) { payload.append(contentsOf: $0) } }
            else { var b = v.bitPattern.littleEndian; withUnsafeBytes(of: &b) { payload.append(contentsOf: $0) } }
        }
    }

    private static func decodeTensor(
        _ raw: RawSpan, baseOffset: Int, entry: ModelInspector.Tensor, name: String, path: String
    ) throws(BasaltError) -> CaleTensorBuffer {
        let dtype = entry.dtype.uppercased(), width = dtype == "F32" ? 4 : ((dtype == "F16" || dtype == "BF16") ? 2 : 0)
        guard width > 0, entry.byteSpan.isMultiple(of: width) else { throw .weightsCorrupted(path: path, reason: "cale: unsupported dtype '\(entry.dtype)'") }
        let count = entry.byteSpan / width, start = baseOffset + entry.begin
        guard count <= maxElementsPerTensor, start >= 0, start + entry.byteSpan <= raw.byteCount else {
            throw .weightsCorrupted(path: path, reason: "cale: tensor '\(name)' out of bounds")
        }
        var values = Array(repeating: Float(0), count: count)
        for i in 0 ..< count {
            if dtype == "F32" { values[i] = Float(bitPattern: UInt32(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: start + i * 4, as: UInt32.self))) }
            else if dtype == "F16" { values[i] = Float(Float16(bitPattern: UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: start + i * 2, as: UInt16.self)))) }
            else { values[i] = Float(bitPattern: UInt32(UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: start + i * 2, as: UInt16.self))) << 16) }
        }
        let buffer = CaleTensorBuffer(shape: entry.shape, values: values, dtype: dtype)
        try buffer.validate(name: name, path: path)
        return buffer
    }
}
