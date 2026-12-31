import ArgumentParser
import BasaltCore
import BasaltInference
import BasaltServer
import Foundation

struct CaleRuntimeWiring: Sendable {
    let cartridges: CaleCartridgesControl?
    let activeAlias: String?
    let microJevHeadLoaded: Bool
}

actor DeferredCaleCartridgesSlot {
    private var control: CaleCartridgesControl?

    func attach(_ control: CaleCartridgesControl?) {
        self.control = control
    }

    private func currentControl() -> CaleCartridgesControl? {
        control
    }

    nonisolated func makeControl() -> CaleCartridgesControl {
        CaleCartridgesControl(
            list: { () async throws(BasaltError) in
                guard let control = await self.currentControl() else { throw .modelNotLoaded }
                return try await control.list()
            },
            swap: { req throws(BasaltError) in
                guard let control = await self.currentControl() else { throw .modelNotLoaded }
                return try await control.swap(req)
            },
            compose: { req throws(BasaltError) in
                guard let control = await self.currentControl() else { throw .modelNotLoaded }
                return try await control.compose(req)
            }
        )
    }
}

struct DirectServeRuntimeBundle: Sendable {
    let embeddings: (any EmbeddingEngine)?
    let decisions: (any DecisionEngine)?
    let stages: PipelineStages
    let pipelines: PipelineRegistry?
    let compose: ComposeControl?
    let caleCartridges: CaleCartridgesControl?
    var aldersonGuardrail: AldersonGuardrailControl? = nil
}

struct DirectServeMediaBundle: Sendable {
    let speech: (any SpeechSynthesizer)?
    let duplex: (any DuplexSpeechProvider)?
    let image: (any ImageSynthesizer)?
    let video: (any VideoSynthesizer)?
}

extension ServeCommand {
    func configureCaleRuntime(
        engine: MLXInferenceEngine,
        orchestrator: any ModelOrchestrating,
        modelPath: String
    ) async throws -> CaleRuntimeWiring {
        let modelDir = URL(fileURLWithPath: modelPath, isDirectory: true)
        var roots = CaleCommandCore.defaultAllowedRoots() + [modelDir]
        let cartridgeDirURL: URL
        if let customDir = wave9.cale.cartridgeDir {
            let expanded = (customDir as NSString).expandingTildeInPath
            cartridgeDirURL = URL(fileURLWithPath: expanded, isDirectory: true)
            roots.append(cartridgeDirURL)
        } else {
            cartridgeDirURL = modelDir
        }
        let headLoaded = try await attachMicroJevHeadIfPresent(engine: engine, modelDir: modelDir, allowedRoots: roots)
        let session = try await CaleLiveCartridgeSession.discover(
            checkpointDirectory: cartridgeDirURL,
            initialAlias: wave9.cale.cartridge,
            engine: engine,
            orchestrator: orchestrator
        )
        if let session {
            let snapshot = await session.listCartridges()
            let control = CaleCartridgesRESTBridge.makeLiveControl(session: session, allowedRoots: roots)
            log("CALE cartridges: \(snapshot.cartridges.count) registered, active=\(snapshot.activeAlias ?? "none")")
            return CaleRuntimeWiring(
                cartridges: control,
                activeAlias: snapshot.activeAlias,
                microJevHeadLoaded: headLoaded
            )
        }
        if wave9.cale.cartridgeDir != nil {
            throw ValidationError("No \(CaleCartridgeCatalog.manifestFileName) found in --cartridge-dir \(cartridgeDirURL.path)")
        }
        return CaleRuntimeWiring(cartridges: nil, activeAlias: nil, microJevHeadLoaded: headLoaded)
    }

    func makeDeferredCaleSlot(for modelPath: String) -> DeferredCaleCartridgesSlot? {
        guard wave9.cale.cartridge != nil || wave9.cale.cartridgeDir != nil || hasCaleManifest(in: modelPath) else {
            return nil
        }
        return DeferredCaleCartridgesSlot()
    }

    func makeCaleSurgeryCarver(
        engine: MLXInferenceEngine
    ) -> @Sendable (CaleSurgeryCarveRequest, [URL]) async throws(BasaltError) -> CaleSurgeryCarveResponse {
        { request, allowedRoots throws(BasaltError) in
            try await engine.runCaleSurgeryCarve(request, allowedRoots: allowedRoots)
        }
    }

    func buildDirectLaunch<Orchestrator: ModelOrchestrating>(
        boot: DirectServeBoot<Orchestrator>,
        startREST: Bool,
        startMCP: Bool,
        runtime: DirectServeRuntimeBundle,
        media: DirectServeMediaBundle
    ) throws -> ServerLaunch {
        let mcpServer = startMCP ? try makeMCPServer(
            orchestrator: boot.orchestrator, resolvedPath: boot.resolvedPath, decisions: runtime.decisions,
            stages: runtime.stages, pipelines: runtime.pipelines, imageSynthesizer: media.image
        )
        .withVideoSynthesizer(media.video)
        .withEmbeddings(runtime.embeddings)
        .withCaleCartridges(runtime.caleCartridges)
        .withCaleSurgeryCarver(makeCaleSurgeryCarver(engine: boot.engine)) : nil
        var launch = ServerLaunch(
            config: boot.config, startREST: startREST, mcpServer: mcpServer, embeddings: runtime.embeddings,
            decisions: runtime.decisions, pipeline: runtime.stages, pipelines: runtime.pipelines,
            compose: runtime.compose, statsInterval: stats ? min(max(1, statsInterval), 86_400) : nil,
            canaryInterval: canaryMinutes.map { .seconds($0 * 60) }, announceReady: network.announceReady,
            speechSynthesizer: media.speech, duplexSpeech: media.duplex, imageSynthesizer: media.image,
            videoSynthesizer: media.video, researchTools: researchTools, toolFilter: try mcpOptions.toolFilter(),
            postizBaseURL: mcpOptions.resolvedPostizBaseURL()
        )
        launch.caleCartridges = runtime.caleCartridges
        launch.aldersonGuardrail = runtime.aldersonGuardrail
        return launch
    }
}

private extension ServeCommand {
    func hasCaleManifest(in modelPath: String) -> Bool {
        let manifest = URL(fileURLWithPath: modelPath, isDirectory: true)
            .appending(component: CaleCartridgeCatalog.manifestFileName)
        return PosixIO.isRegularFile(path: manifest.path)
    }

    func attachMicroJevHeadIfPresent(
        engine: MLXInferenceEngine,
        modelDir: URL,
        allowedRoots: [URL]
    ) async throws -> Bool {
        if let rawHead = wave9.cale.microJevHead {
            let expanded = (rawHead as NSString).expandingTildeInPath
            let url = URL(fileURLWithPath: expanded)
            let roots = allowedRoots + [url.deletingLastPathComponent()]
            let head = try await engine.loadMicroJevHead(from: url, allowedRoots: roots)
            log("Micro-Jev linear head loaded from \(url.lastPathComponent) (\(head.inputDim) -> \(head.outputDim))")
            return true
        }
        let discovered = modelDir.appending(component: "micro_jev_head.json")
        guard PosixIO.isRegularFile(path: discovered.path) else { return false }
        let head = try await engine.loadMicroJevHead(from: discovered, allowedRoots: allowedRoots)
        log("Micro-Jev linear head auto-discovered from \(discovered.lastPathComponent) (\(head.inputDim) -> \(head.outputDim))")
        return true
    }
}
