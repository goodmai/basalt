import Foundation
import ArgumentParser
import BasaltCore
import BasaltInference

extension ServeCommand {
    mutating func prepareGGUF(_ path: String) throws -> GGUFServeCheckpoint? {
        let staged = try GGUFServeCheckpoint.stageIfNeeded(path)
        stagedGGUF = staged != nil
        if experimental.dflash, experimental.dflashPack == nil, speculative.mtpModel == nil {
            experimental.dflashPack = staged?.glimmerDraftDirectory?.path
        }
        return staged
    }

    func load(_ orchestrator: some ModelOrchestrating, from path: String) async throws {
        let modelDirectory = URL(fileURLWithPath: path)
        try validateResidualAdapter(at: modelDirectory)
        let probeSchedule = try startupProbeSchedule(at: modelDirectory)
        if let banner = clusteredHead.startupBanner { log(banner) }
        log("Loading model from \(bold(path))…")
        var loadedModel = false
        do {
            try await orchestrator.loadModel(path: path, deferProbe: probeSchedule.defersBaseProbe)
            await orchestrator.setModelId(targetModel)
            loadedModel = true
            if !probeSchedule.defersBaseProbe { log("Model ready.") }
        } catch {
            if stagedGGUF || targetModel.lowercased().hasSuffix(".gguf") || kvCache.lastKVRetention.budget != nil { throw error }
            switch error {
            case .modelConfigurationInvalid, .modelProbeFailed:
                log("\(red("[error]")) \(error.localizedDescription)")
                throw ExitCode.failure
            case .modelNotFound, .weightsCorrupted, .outOfMemory, .inferenceHardwareFailure, .invalidRequestStructure,
                 .contextLengthExceeded, .rateLimitExceeded, .authenticationFailed, .modelInferenceError, .nonFiniteLogits,
                 .inferenceError, .modelNotCached, .modelNotLoaded, .modelSwitching, .serverBusy, .memoryPressure:
                log("\(yellow("[warn]")) \(error.localizedDescription) — running in stub mode.")
            }
        }
        try await loadAdapters(into: orchestrator)
        if loadedModel, let adapterName = probeSchedule.postMountAdapterName {
            try await runDeferredAdapterProbe(into: orchestrator, adapterName: adapterName)
            log("Model ready.")
        }
        try await loadOverlays(into: orchestrator)
        try await loadDKEOverlays(into: orchestrator)
    }

    func startupProbeSchedule(at directory: URL) throws -> AdapterProbeOrderPolicy.Schedule {
        let adapterNames = try Self.adapterSources(adapters).keys.sorted()
        let method = PEFTBaseContext.detect(fromModelDirectory: directory).quantAlignedInitMethod
        return AdapterProbeOrderPolicy.schedule(
            probesModel: modelProbe,
            quantAlignedInitMethod: method,
            startupAdapterNames: adapterNames,
            defaultAdapter: defaultAdapter
        )
    }

    private func runDeferredAdapterProbe(
        into orchestrator: some ModelOrchestrating,
        adapterName: String
    ) async throws {
        log("Running ModelProbe post-adapter mount with '\(adapterName)'…")
        do {
            try await orchestrator.probeModel(adapterName: adapterName)
        } catch {
            await withTaskCancellationShield {
                await orchestrator.unloadModel()
            }
            if stagedGGUF || targetModel.lowercased().hasSuffix(".gguf") { throw error }
            log("\(red("[error]")) \(error.localizedDescription)")
            throw ExitCode.failure
        }
    }

    func validateResidualAdapter(at directory: URL) throws {
        let method = PEFTBaseContext.detect(fromModelDirectory: directory).quantAlignedInitMethod
        guard method?.lowercased() == QuantizationRecipe.qpissa.rawValue else { return }
        guard !adapters.isEmpty else {
            throw ValidationError(
                "QPiSSA stores residual weights. Supply the matching adapter with --adapter init=<model>/initial_adapter --default-adapter init or specify your trained adapter."
            )
        }
        if defaultAdapter == nil {
            log("\(yellow("[warn]")) QPiSSA requests without an adapter route use residual weights. Set --default-adapter or send X-Basalt-Adapter.")
        }
    }

    func loadAdapters(into orchestrator: some ModelOrchestrating) async throws {
        guard !adapters.isEmpty else { return }
        do {
            try await orchestrator.loadAdapters(try await adapterDirectories())
            let names = await orchestrator.adapterNames
            log("Adapters: \(names.joined(separator: ", "))")
        } catch let error as BasaltError {
            log("\(red("[error]")) \(error.localizedDescription)")
            throw ExitCode.failure
        }
    }

    static func adapterSources(_ specs: [String]) throws -> [String: ServedAdapterSource] {
        do throws(ServedAdapterSource.Invalid) {
            return try ServedAdapterSource.parse(specs)
        } catch {
            throw ValidationError(error.description)
        }
    }

    func adapterDirectories() async throws -> [String: URL] {
        var directories: [String: URL] = [:]
        for (name, source) in try Self.adapterSources(adapters) {
            switch source {
            case .directory(let url): directories[name] = url
            case .repository(let repo): directories[name] = try await adapterDirectory(repo, name: name)
            }
        }
        return directories
    }

    func adapterDirectory(_ repo: String, name: String) async throws -> URL {
        let cached = ModelCache.cacheDir(for: repo)
        if ServedAdapterSource.isAdapterDirectory(cached) { return cached }
        log("Adapter \(bold(name)): \(repo) is not in the local cache. Downloading…")
        let hub = HuggingFaceHub(requireVerified: requireVerified)
        do {
            let files = try await hub.modelDetails(repoId: repo).siblings?.map(\.rfilename) ?? []
            guard ServedAdapterSource.hasAdapterFiles(files) else {
                log("\(red("Adapter refused:")) \(repo) has no adapter_config.json beside adapter_model.safetensors or adapters.safetensors at its top level; nothing was downloaded")
                throw ExitCode.failure
            }
            let directory = try await hub.download(
                repoId: repo, subfolder: nil, token: nil, onFile: DownloadProgressReporter(useStderr: true).callAsFunction)
            fputs("\n", stderr)
            return directory
        } catch let exit as ExitCode {
            throw exit
        } catch {
            log("\(red("Adapter download failed:")) \(error.localizedDescription)")
            throw ExitCode.failure
        }
    }
}

extension ServeCommand {
    func loadEmbeddings() async throws -> (any EmbeddingEngine)? {
        guard embeddingModel != nil || rerankModel != nil else { return nil }
        func source(_ id: String?) async throws -> (id: String, directory: URL)? {
            guard let id else { return nil }
            return (id, URL(fileURLWithPath: try await resolvedPath(id, quant: nil)))
        }
        let adapterURL = embeddingAdapter.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        do {
            if let embedding = try await source(embeddingModel), CoreAIEmbeddingService.isBundle(embedding.directory) {
                guard rerankModel == nil, adapterURL == nil else {
                    throw BasaltError.invalidRequestStructure(details: "a Core AI embedding bundle serves /v1/embeddings alone; --rerank-model and --embedding-adapter need an MLX embedding model")
                }
                log("Specializing the Core AI embedding bundle for the Neural Engine (first start only; cached afterwards)…")
                let service = try await CoreAIEmbeddingService(directory: embedding.directory)
                log("Serving \(service.models.map(\.id).joined(separator: ", ")) (embedding, Core AI on the Neural Engine)")
                return service
            }
            let service = try await EmbeddingService(
                embeddingModel: try await source(embeddingModel),
                rerankModel: try await source(rerankModel),
                embeddingAdapter: adapterURL
            )
            log("Serving \(service.models.map { "\($0.id) (\($0.task.rawValue))" }.joined(separator: ", "))")
            return service
        } catch let error as BasaltError {
            log("\(red("[error]")) \(error.localizedDescription)")
            throw ExitCode.failure
        }
    }

    func cachedSelection(in root: URL = ModelCache.root, read: () -> String? = { readLine() }) async throws -> String? {
        try await modelFilter.cachedSelection(
            model: model ?? target, path: modelPath, in: root, mcp: mcp, read: read, log: log
        )
    }

    func resolveModelPath(cachedSelection: String? = nil) async throws -> String {
        let path = try await requestedModelPath(cachedSelection: cachedSelection)
        if requireVerified { try await refuseUnverified(verificationTarget(path)) }
        return path
    }

    func refuseUnverified(_ path: String) async throws {
        log("Verifying every file of \(bold(path)) (--require-verified)…")
        do throws(HFError) {
            try await HubSnapshot(directory: URL(fileURLWithPath: path)).requireVerified(hub: HuggingFaceHub())
        } catch {
            log("\(red("[error]")) \(error.localizedDescription)")
            throw ExitCode.failure
        }
    }

    private func requestedModelPath(cachedSelection: String?) async throws -> String {
        if let explicit = modelPath { return explicit }
        if let cachedSelection {
            let path = try ModelFilterPicker.cachedPath(for: cachedSelection)
            if let pack = try await importedModelOpt(cachedSelection) { return pack.path }
            return path
        }
        guard let spec = model ?? target else {
            log("No model specified — using default: \(dim(Self.defaultModel))")
            return try await resolvedPath(Self.defaultModel, quant: quant)
        }
        return try await resolvedPath(spec, quant: quant)
    }

    func resolvedPath(_ modelId: String, quant: String?) async throws -> String {
        let expanded = (modelId as NSString).expandingTildeInPath
        if modelId.hasPrefix("/") || modelId.hasPrefix(".") || modelId.hasPrefix("~")
            || FileManager.default.fileExists(atPath: expanded) {
            return expanded
        }
        guard modelId.contains("/") else { return modelId }
        if ContainerImageRef.isHuggingFaceReference(modelId) {
            return try await resolvedContainerPath(modelId)
        }
        if quant == nil, let pack = try await importedModelOpt(modelId) { return pack.path }

        let snapshot = ModelCache.cacheDir(for: modelId)

        if let resolved = ModelCache.resolve(repoId: modelId, quant: quant) {
            if quant == nil, resolved != snapshot {
                log("Auto-detected quantization: \(dim(resolved.lastPathComponent))")
            }
            return resolved.path
        }

        log("Model not in local cache: \(bold(modelId))\(quant.map { " [\($0)]" } ?? ""). Downloading…")
        let hub = HuggingFaceHub(requireVerified: requireVerified)
        do {
            let dest = try await hub.download(repoId: modelId, subfolder: quant, token: nil,
                                              onFile: DownloadProgressReporter(useStderr: true).callAsFunction)
            fputs("\n", stderr)
            fflush(stderr)
            if quant == nil, let pack = try await importedModelOpt(modelId) { return pack.path }
            return dest.path
        } catch let exit as ExitCode {
            throw exit
        } catch {
            log("\(red("Download failed:")) \(error.localizedDescription)")
            throw ExitCode.failure
        }
    }

    func resolvedContainerPath(_ modelId: String) async throws -> String {
        let ref = try ContainerImageRef.parse(modelId)
        if let resolved = ModelCache.resolveContainerSnapshot(repoId: modelId, root: ModelCache.containerCacheRoot()) {
            if requireVerified {
                try ModelCache.verifyContainerSnapshot(at: resolved)
            }
            return resolved.path
        }
        log("Container checkpoint not in local cache: \(bold(modelId)). Pulling…")
        let outcome = try await ContainerTransferService.pull(
            client: HFContainerRegistryClient(),
            ref: ref,
            options: ContainerTransferOptions(requireVerified: requireVerified)
        )
        return outcome.snapshotURL.path
    }

    func log(_ msg: String) {
        fputs("[serve] \(SecretRedactor.redact(msg))\n", stderr)
    }
}
