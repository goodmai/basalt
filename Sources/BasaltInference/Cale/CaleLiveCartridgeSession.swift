import BasaltCore
import Darwin
import Foundation
import MLX

public struct CaleCartridgeMaintenanceHooks: Sendable {
    public let invalidateTraces, clearMemoryCache: @Sendable () async -> Void
    var didRollBack: (@Sendable (CaleSwapState) async -> Void)?
    public init(invalidateTraces: @escaping @Sendable () async -> Void, clearMemoryCache: @escaping @Sendable () async -> Void) { (self.invalidateTraces, self.clearMemoryCache) = (invalidateTraces, clearMemoryCache) }
    public static let noop = CaleCartridgeMaintenanceHooks(invalidateTraces: {}, clearMemoryCache: {})
    public static func mlx(invalidateTraces: @escaping @Sendable () async -> Void = {}) -> CaleCartridgeMaintenanceHooks { CaleCartridgeMaintenanceHooks(invalidateTraces: invalidateTraces, clearMemoryCache: { Memory.clearCache() }) }
}

public actor CaleLiveCartridgeSession {
    public let checkpointRoot: URL
    public let manager: CaleCartridgeManager
    private let engine: MLXInferenceEngine
    private let orchestrator: any ModelOrchestrating
    private var pendingRollbackToken: UInt64?

    public init(
        catalog: CaleCartridgeCatalog,
        checkpointRoot: URL,
        engine: MLXInferenceEngine,
        orchestrator: any ModelOrchestrating,
        initialAlias: String? = nil
    ) throws(BasaltError) {
        self.checkpointRoot = checkpointRoot
        self.engine = engine
        self.orchestrator = orchestrator
        var maintenance = CaleCartridgeMaintenanceHooks(
            invalidateTraces: { await engine.invalidateCaleRuntimeCaches() },
            clearMemoryCache: { await engine.releaseCaches() }
        )
        maintenance.didRollBack = { state in await engine.finishCaleRollback(state) }
        self.manager = try CaleCartridgeManager(
            catalog: catalog,
            initialAlias: initialAlias,
            cartridgeRoot: checkpointRoot,
            maintenance: maintenance
        )
    }

    public static func discover(
        checkpointDirectory: URL,
        initialAlias: String? = nil,
        engine: MLXInferenceEngine,
        orchestrator: any ModelOrchestrating,
        availableUMABytes: Int64? = nil
    ) async throws(BasaltError) -> CaleLiveCartridgeSession? {
        guard PosixIO.isDirectoryNoFollow(path: checkpointDirectory.path),
              let canonicalRoot = HubPathContainment.canonicalPath(checkpointDirectory.path) else {
            if initialAlias != nil {
                throw .modelConfigurationInvalid(path: checkpointDirectory.path, reason: "cale: cartridge directory does not exist")
            }
            return nil
        }
        let rootURL = URL(fileURLWithPath: canonicalRoot, isDirectory: true)
        let manifestURL = rootURL.appending(component: CaleCartridgeCatalog.manifestFileName)
        var st = Darwin.stat()
        if Darwin.lstat(manifestURL.path, &st) != 0 {
            if errno == ENOENT, initialAlias == nil { return nil }
            throw .modelConfigurationInvalid(
                path: manifestURL.path,
                reason: "cale: missing \(CaleCartridgeCatalog.manifestFileName) for requested cartridge '\(initialAlias ?? "")'"
            )
        }
        let data = try HubPathContainment.readContainedFile(manifestURL, under: rootURL, maxBytes: CaleCartridgeCatalog.maxManifestBytes)
        let catalog = try CaleCartridgeCatalog.parse(manifestData: data, path: manifestURL.path)
        let session = try CaleLiveCartridgeSession(
            catalog: catalog, checkpointRoot: rootURL, engine: engine, orchestrator: orchestrator, initialAlias: nil
        )
        if let target = initialAlias ?? catalog.defaultAlias, await engine.isLoaded {
            _ = try await session.swap(alias: target, availableUMABytes: availableUMABytes ?? IOGPUMemoryGuard.live().hardCeilingBytes)
        }
        return session
    }

    public func listCartridges() async -> CaleCartridgeInventorySnapshot {
        await manager.listCartridges()
    }

    public func swap(
        alias: String,
        availableUMABytes: Int64,
        reservedOverheadBytes: Int64 = 0,
        expectedGenerationID: UInt64? = nil
    ) async throws(BasaltError) -> CaleCartridgeSwapReceipt {
        let engine = self.engine
        let manager = self.manager
        let root = self.checkpointRoot
        let (receipt, _) = try await orchestrator.exclusively(unloadingModel: false) { () async throws(BasaltError) -> CaleCartridgeSwapReceipt in
            let receipt = try await manager.swap(
                alias: alias,
                availableUMABytes: availableUMABytes,
                reservedOverheadBytes: reservedOverheadBytes,
                expectedGenerationID: expectedGenerationID,
                onRollback: { _ in
                    if let token = await self.takePendingToken() {
                        await engine.rollbackCaleCartridgeSwap(token: token)
                    } else {
                        await engine.invalidateCaleRuntimeCaches()
                    }
                },
                loader: { entry, verifiedURL in
                    guard let verifiedURL else {
                        throw BasaltError.modelConfigurationInvalid(path: entry.relativePath, reason: "cale: missing verified cartridge file URL")
                    }
                    let applied = try await engine.applyCaleCartridge(entry: entry, fileURL: verifiedURL, checkpointRoot: root)
                    await self.storePendingToken(applied.rollbackToken)
                }
            )
            if let token = await self.takePendingToken() {
                await engine.commitCaleCartridgeSwap(token: token, fence: receipt.kvCacheFenceKey)
            }
            return receipt
        }
        return receipt
    }

    public func compose(
        lhsAlias: String,
        rhsAlias: String,
        operation: CaleTensorComposeOperation,
        outputDirectory: URL,
        allowedRoots: [URL],
        options: CaleCartridgeComposeOptions = CaleCartridgeComposeOptions()
    ) async throws(BasaltError) -> CaleCartridgeComposeReceipt {
        try await manager.compose(
            lhsAlias: lhsAlias,
            rhsAlias: rhsAlias,
            operation: operation,
            outputDirectory: outputDirectory,
            allowedRoots: allowedRoots,
            options: options
        )
    }

    private func storePendingToken(_ token: UInt64) {
        pendingRollbackToken = token
    }

    private func takePendingToken() -> UInt64? {
        let current = pendingRollbackToken
        pendingRollbackToken = nil
        return current
    }
}
