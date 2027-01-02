import Foundation
import MLX
import MLXLMCommon
import BasaltCore

package enum CoResidentExpertBudget {
    package static let minCoResidentBytes = ByteCount(256 << 20)

    package static func clamped(
        streaming: ExpertStreaming,
        directory: URL,
        kvBytes: ByteCount,
        coResidentBytes: ByteCount,
        host: ExpertArenaHost = .current()
    ) -> (streaming: ExpertStreaming, clampedFrom: ByteCount?) {
        let coResident = max(.zero, coResidentBytes)
        guard coResident >= minCoResidentBytes,
              let stacked = ModelFitAnalyzer.stackedExperts(in: directory) else {
            return (streaming, nil)
        }
        return clamped(
            streaming: streaming,
            denseWeights: stacked.residentWeights,
            expertBytes: stacked.expertBytes,
            kvBytes: kvBytes,
            coResidentBytes: coResident,
            host: host
        )
    }

    package static func clamped(
        streaming: ExpertStreaming,
        denseWeights: ByteCount,
        expertBytes: ByteCount,
        kvBytes: ByteCount,
        coResidentBytes: ByteCount,
        host: ExpertArenaHost
    ) -> (streaming: ExpertStreaming, clampedFrom: ByteCount?) {
        let coResident = max(.zero, coResidentBytes)
        guard coResident >= minCoResidentBytes, expertBytes > .zero else {
            return (streaming, nil)
        }
        let scratch = streaming.aliasesPromptScratch
            ? .zero
            : ExpertStreaming.derivedScratchBytes(
                denseWeights: denseWeights,
                expertBytes: expertBytes,
                host: host
            )
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: saturatingAdd(max(.zero, denseWeights), coResident),
            kvCacheBytes: max(.zero, kvBytes),
            scratchOverheadBytes: scratch,
            expertBytesTotal: expertBytes
        )
        let base = ExpertArenaPlanner.plan(
            ExpertArenaInput(host: ExpertCacheBudget.deterministicHost(from: host), workload: workload)
        )
        let ceiling = base.workingSetCapBytes > base.fixedFootprintBytes
            ? base.workingSetCapBytes - base.fixedFootprintBytes
            : .zero
        let share = streaming.residentFraction ?? ExpertStreamingFootprint.expertCacheShare
        let defaultRequested = min(
            expertBytes,
            ByteCount(Int64((Double(expertBytes.rawValue) * share).rounded(.towardZero)))
        )
        let requested = streaming.cacheBytes ?? defaultRequested
        guard requested > ceiling else {
            return (streaming, nil)
        }
        var adjusted = streaming
        adjusted.cacheBytes = ceiling
        adjusted.residentFraction = nil
        return (adjusted, requested)
    }

    package static func saturatingAdd(_ lhs: ByteCount, _ rhs: ByteCount) -> ByteCount {
        let (sum, overflow) = lhs.rawValue.addingReportingOverflow(rhs.rawValue)
        return overflow ? ByteCount(Int64.max) : ByteCount(max(0, sum))
    }
}

extension MLXInferenceEngine {
    public func expertCacheStats() async -> (stats: ExpertCacheStats, capacity: ByteCount)? {
        guard let container else { return nil }
        return await container.performEvaluating(nonSendable: ()) { context, _ in
            ExpertStreamingLoader.store(in: context.model).map { ($0.stats, $0.capacity) }
        }
    }

    public var activeWeightBytes: UInt64 { loadedWeightBytes.active }

    public var drafterWeightBytes: UInt64 { loadedWeightBytes.drafter }

    public var expertTelemetry: ExpertTelemetry? {
        get async {
            let epoch = modelEpoch
            let keeperSaved = await expertProfiles.keeper?.hasSaved ?? false
            guard epoch == modelEpoch, let container else { return nil }
            let profileSaved = expertProfiles.saved || keeperSaved
            return await container.performEvaluating(nonSendable: ()) { context, _ in
                if let store = ExpertStreamingLoader.store(in: context.model) {
                    var report = ExpertTelemetry(
                        cache: store.stats,
                        capacityBytes: store.capacity.rawValue,
                        layers: store.routing.layers(expertCounts: store.expertCountsByLayer),
                        placement: store.placementStats(profileSaved: profileSaved),
                        budget: store.budgetPlan
                    )
                    report.evictionPolicy = store.evictionPolicy
                    report.routingSteering = store.routingSteering.isActive || store.routingSteering.prefetchDepth > 1 ? store.routingSteering : nil
                    report.routingSteeredSteps = store.routingSteeredSteps > 0 ? store.routingSteeredSteps : nil
                    report.ramTierBytes = store.allocatedRAMTierBytes > .zero ? store.allocatedRAMTierBytes : nil
                    report.reqBytesHidden = store.stats.reqBytesHidden > .zero ? store.stats.reqBytesHidden : nil
                    report.reqBytesExposed = store.stats.reqBytesExposed > .zero ? store.stats.reqBytesExposed : nil
                    report.reqCarryoverWasted = store.stats.reqCarryoverWasted > .zero ? store.stats.reqCarryoverWasted : nil
                    return report
                }
                return ResidentExpertRoutingTap.store(in: context.model)?.snapshot()
            }
        }
    }

    func loadContainer(from directory: URL, reserving drafter: ByteCount = .zero) async throws -> ModelContainer {
        if NemotronDecisionConfig.isBundle(at: directory) {
            throw BasaltError.modelConfigurationInvalid(
                path: directory.path,
                reason: "Nemotron Decision bundle cannot be loaded as a chat LLM; use 'basalt decide' or 'basalt serve --decision-model'"
            )
        }
        let kvBytes = ModelFitAnalyzer.estimatedKVBytes(
            directory: directory,
            kvPrecision: configuration.kvPrecision,
            kvZones: configuration.kvZones
        )
        let coResident = ByteCount(Int64(clamping: Memory.activeMemory))
        let reserved = coResident >= CoResidentExpertBudget.minCoResidentBytes
            ? CoResidentExpertBudget.saturatingAdd(drafter, coResident)
            : drafter
        let budget = Self.fitBudget(PromptCacheBudget.gpuWorkingSet(), reserving: reserved)
        let autoPLE = !configuration.pleOnDisk && ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(
            directory: directory, workingSetBudget: budget, kvBytes: kvBytes
        )
        if let cale = try await CaleNativeLoader.loadCheckpointContainer(from: directory, initialAlias: configuration.initialCaleCartridge) { return cale }
        if let special = try await loadNativeQuantizedContainer(
            from: directory, autoPLEOnDisk: autoPLE, workingSetBudget: budget, kvBytes: kvBytes,
            coResidentBytes: coResident
        ) {
            return special
        }
        let resolvedStreaming = resolveCoResidentExpertStreaming(
            directory: directory, workingSetBudget: budget, kvBytes: kvBytes, coResidentBytes: coResident
        )
        guard let expertStreaming = resolvedStreaming else {
            return try await residentContainer(directory, autoPLEOnDisk: autoPLE)
        }
        guard let loaded = try await ExpertStreamingLoader.loadContainer(
            from: directory, streaming: expertStreaming, kvBytes: kvBytes, tokenizerLoader: DefaultTokenizerLoader()
        ) else {
            logger.warn("--expert-streaming: \(directory.lastPathComponent) has no routed experts to stream; it loads resident")
            return try await residentContainer(directory, autoPLEOnDisk: autoPLE)
        }
        if configuration.pleOnDisk {
            let streamsPLE = await loaded.perform { NGramRowStore.attachedTable($0.model) != nil }
            if streamsPLE {
                logger.info("Per-layer n-gram row store: \(directory.lastPathComponent) streams PLE rows via NGramRowStore")
            } else {
                logger.warn("--experimental-ple-on-disk: \(directory.lastPathComponent) streams its routed experts, and an expert-streaming load keeps any per-layer token table resident")
            }
        }
        if let details = await loaded.perform({ context -> (ByteCount, String?, PostFillCapAudit?)? in
            ExpertStreamingLoader.store(in: context.model).map { ($0.capacity, $0.budgetPlan?.summary, $0.lastPostFillCapAudit) }
        }) {
            let suffix = details.1.map { " (\($0))" } ?? ""
            logger.info("Expert streaming: routed experts stay in the safetensors shards and load on demand into \(formatRAMBytes(details.0.rawValue)) of expert slots\(suffix)")
            if let audit = details.2, audit.overCap {
                logger.warn("Expert streaming post-fill footprint \(formatRAMBytes(audit.physFootprintBytes.rawValue)) exceeded cap \(formatRAMBytes(audit.workingSetCapBytes.rawValue))")
            }
        }
        return loaded
    }
}

extension MLXInferenceEngine {
    private func loadSpecializedNativeContainer(from directory: URL, diskPLE: Bool, budget: ByteCount, kvBytes: ByteCount) async throws -> ModelContainer? {
        let streaming = configuration.disableExpertStreaming ? nil : configuration.expertStreaming
        if diskPLE || streaming != nil, let hy = try await HYV4FlashMixedLoader.loadIfPresent(
            from: directory, budget: budget, kvBytes: kvBytes, tokenizerLoader: DefaultTokenizerLoader(), streaming: streaming
        ) {
            let mode = streaming == nil ? "resident" : "streamed"
            logger.info("Hy4.1 mixed weights: \(mode) INT4 experts, BF16-expanded FP8 projections, disk-backed Engram, text only")
            return hy
        }
        if let media = try await loadSpecializedMediaContainer(from: directory) {
            return media
        }
        if let parakeet = try await ParakeetLoader.loadContainer(from: directory) {
            logger.info("Parakeet TDT speech recognition: \(directory.lastPathComponent) (NeMo config without model_type) serves /v1/audio/transcriptions only")
            return parakeet
        }
        if let magenta = try await MagentaRealtime3Loader.loadContainer(from: directory) {
            logger.info("Magenta RealTime 3: \(directory.lastPathComponent) loaded for real-time audio-to-audio music generation")
            return magenta
        }
        if let sam3 = try await SAM3Loader.loadContainer(from: directory) {
            logger.info("SAM3 / SAM-3D-Body vision model: \(directory.lastPathComponent) loaded resident")
            return sam3
        }
        if let mirage = try await MirageLoader.loadContainer(from: directory) {
            logger.info("Mirage multimodal model: \(directory.lastPathComponent) loaded resident")
            return mirage
        }
        if let brain = try await UniversalBrainBaseLoader.loadContainer(from: directory) {
            logger.info("Universal Brain Base encoder: \(directory.lastPathComponent) loaded for EEG/MEG/iEEG/fMRI/fNIRS encoding")
            return brain
        }
        if let alderson = try await AldersonLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("Alderson security telemetry classifier: \(directory.lastPathComponent) loaded resident")
            return alderson
        }
        if let audio = try await GigaChatAudioLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("GigaChat audio: \(directory.lastPathComponent) wraps its deepseek_v3 decoder with the GigaAM conformer named by gigachat_audio_mlx and loads resident")
            return audio
        }
        if let frontier = try await Self.loadFrontier2027OverrideContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("Frontier 2027 architecture override: \(directory.lastPathComponent) loaded resident via auto-detected model type")
            return frontier
        }
        return nil
    }
}

extension MLXInferenceEngine {
    private func loadNativeQuantizedContainer(
        from directory: URL, autoPLEOnDisk: Bool, workingSetBudget: ByteCount, kvBytes: ByteCount,
        coResidentBytes: ByteCount
    ) async throws -> ModelContainer? {
        if let specialized = try await loadSpecializedNativeContainer(
            from: directory, diskPLE: configuration.pleOnDisk || autoPLEOnDisk, budget: workingSetBudget, kvBytes: kvBytes
        ) { return specialized }
        if let macaq = try await loadMACaQContainer(
            from: directory, autoPLEOnDisk: autoPLEOnDisk, workingSetBudget: workingSetBudget, kvBytes: kvBytes,
            coResidentBytes: coResidentBytes
        ) {
            return macaq
        }
        if let basis = try await BasisTransformNativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("Experimental FlatQuant/LIRQuant native weights: \(directory.lastPathComponent) runs Kronecker/Givens prologue decode on basalt's Metal kernels")
            return basis
        }
        if let tucker3d = try await Tucker3DNativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("Tucker-3D + GaugeRoPE surgery weights: \(directory.lastPathComponent) runs latent 3D-head KV compression")
            return tucker3d
        }
        if let native = try await loadNativeQuantizedTrellis(from: directory) {
            return native
        }
        if let nf4 = try await NF4NativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("Experimental NF4 native weights: \(directory.lastPathComponent) runs NormalFloat 4-bit blocks on basalt's Metal kernels")
            return nf4
        }
        if let native = try await loadGGUFNativeContainer(
            from: directory, workingSetBudget: workingSetBudget, kvBytes: kvBytes, coResidentBytes: coResidentBytes
        ) {
            return native
        }
        if let edge0 = try await Edge0PackReader.loadContainer(
            from: directory,
            streaming: shouldStreamEdge0Pack(in: directory),
            tokenizerLoader: DefaultTokenizerLoader()
        ) {
            logger.info("Edge0 pack: \(directory.lastPathComponent) runs group-latent MoE experts with SSD-resident PLE")
            return edge0
        }
        if let packed = try await NativePackedLoader.loadContainer(from: directory) {
            logger.info("Native packed weights: \(directory.lastPathComponent) loaded natively")
            return packed
        }
        if let turbo4 = try await LAMQTurbo4NativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("LAMQ Turbo4 weights: \(directory.lastPathComponent) runs RHT+4bit Metal quantizedMatmul kernels")
            return turbo4
        }
        if let opGraph = try await LAMQOpGraphNativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("LAMQ OpGraph weights: \(directory.lastPathComponent) runs trellis SRAM Metal kernels")
            return opGraph
        }
        if let w4a8 = try await StaticW4A8NativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("Static W4A8 weights: \(directory.lastPathComponent) runs static FP8 activation + affine weight Metal kernels")
            return w4a8
        }
        return try await loadHFExternalQuantizedContainer(from: directory)
    }

    private func loadNativeQuantizedTrellis(from directory: URL) async throws -> ModelContainer? {
        if let qtip = try await QTIPNativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("Experimental QTIP native weights: \(directory.lastPathComponent) runs bitshift trellis blocks on basalt's Metal decode kernel")
            return qtip
        }
        if let tfq6 = try await TFQ6NativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("TFQ (TFP6) native weights: \(directory.lastPathComponent) runs zero-LUT pure-ALU int8 trellis on basalt's Metal kernels")
            return tfq6
        }
        return nil
    }

    private func loadGGUFNativeContainer(
        from directory: URL, workingSetBudget: ByteCount, kvBytes: ByteCount, coResidentBytes: ByteCount
    ) async throws -> ModelContainer? {
        guard GGUFNativeLoader.entries(in: directory) != nil else { return nil }
        let resolvedStreaming = resolveCoResidentExpertStreaming(
            directory: directory, workingSetBudget: workingSetBudget, kvBytes: kvBytes, coResidentBytes: coResidentBytes
        )
        if let expertStreaming = resolvedStreaming {
            if let streamed = try await ExpertStreamingLoader.loadContainer(
                from: directory, streaming: expertStreaming, kvBytes: kvBytes, tokenizerLoader: DefaultTokenizerLoader()
            ) {
                logger.info("Experimental GGUF native weights: \(directory.lastPathComponent) streams routed experts with i-quant/k-quant Metal kernels")
                return streamed
            }
            if configuration.expertStreaming != nil {
                logger.warn("--expert-streaming: \(directory.lastPathComponent) has no routed experts to stream; it loads resident")
            }
        }
        guard let native = try await GGUFNativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) else {
            return nil
        }
        logger.info("Experimental GGUF native weights: \(directory.lastPathComponent) runs its i-quant and k-quant blocks on basalt's Metal kernels")
        return native
    }

    private func loadMACaQContainer(
        from directory: URL, autoPLEOnDisk: Bool, workingSetBudget: ByteCount, kvBytes: ByteCount,
        coResidentBytes: ByteCount
    ) async throws -> ModelContainer? {
        guard try MACaQNativeLoader.manifest(in: directory) != nil else { return nil }
        let resolvedStreaming = resolveCoResidentExpertStreaming(
            directory: directory, workingSetBudget: workingSetBudget, kvBytes: kvBytes, coResidentBytes: coResidentBytes
        )
        if let expertStreaming = resolvedStreaming {
            if let streamed = try await ExpertStreamingLoader.loadContainer(
                from: directory, streaming: expertStreaming, kvBytes: kvBytes, tokenizerLoader: DefaultTokenizerLoader()
            ) {
                logger.info("Experimental MACaQ native weights: \(directory.lastPathComponent) runs fused Hadamard + channel-balanced low-bit decode on basalt's Metal kernels")
                if let details = await streamed.perform({ context -> (ByteCount, String?)? in
                    ExpertStreamingLoader.store(in: context.model).map { ($0.capacity, $0.budgetPlan?.summary) }
                }) {
                    let suffix = details.1.map { " (\($0))" } ?? ""
                    logger.info("Expert streaming: routed experts stay in the safetensors shards and load on demand into \(formatRAMBytes(details.0.rawValue)) of expert slots\(suffix)")
                }
                if configuration.pleOnDisk || autoPLEOnDisk {
                    await logPerLayerDiskStatus(in: streamed, directory: directory, automatic: !configuration.pleOnDisk)
                }
                return streamed
            }
            if configuration.expertStreaming != nil {
                logger.warn("--expert-streaming: \(directory.lastPathComponent) has no routed experts to stream; it loads resident")
            }
        }
        let loaded: (container: ModelContainer, usedPLE: Bool)?
        if !configuration.pleOnDisk && autoPLEOnDisk {
            do {
                loaded = try await MACaQNativeLoader.loadContainer(
                    from: directory, tokenizerLoader: DefaultTokenizerLoader(), pleOnDisk: true
                ).map { ($0, true) }
            } catch {
                try handleAutomaticPLEFailure(error, in: directory)
                loaded = try await MACaQNativeLoader.loadContainer(
                    from: directory, tokenizerLoader: DefaultTokenizerLoader(), pleOnDisk: false
                ).map { ($0, false) }
            }
        } else {
            let usePLE = configuration.pleOnDisk
            loaded = try await MACaQNativeLoader.loadContainer(
                from: directory, tokenizerLoader: DefaultTokenizerLoader(), pleOnDisk: usePLE
            ).map { ($0, usePLE) }
        }
        guard let loaded else { return nil }
        logger.info("Experimental MACaQ native weights: \(directory.lastPathComponent) runs fused Hadamard + channel-balanced low-bit decode on basalt's Metal kernels")
        if loaded.usedPLE {
            await logPerLayerDiskStatus(in: loaded.container, directory: directory, automatic: !configuration.pleOnDisk)
        }
        return loaded.container
    }
}

extension MLXInferenceEngine {
    private func handleAutomaticPLEFailure(_ error: any Error, in directory: URL) throws {
        if NGramRowStore.requiresDiskEngram(in: directory) { throw error }
        logger.warn("Loading \(directory.lastPathComponent) in memory after disk table setup failed with \(error.localizedDescription)")
    }

    private func logPerLayerDiskStatus(in container: ModelContainer, directory: URL, automatic: Bool = false) async {
        let table = await container.perform { context -> String? in
            if DiskEmbeddingLoader.isInstalled(in: context.model) { return DiskEmbeddingLoader.tableName }
            return NGramRowStore.attachedTable(context.model)
        }
        if let table {
            let tag = automatic ? "Per-layer table on disk (auto)" : "Experimental per-layer table on disk"
            logger.info("\(tag): \(directory.lastPathComponent) keeps \(table) in its safetensors shards and reads only each forward's token rows")
        } else if !automatic {
            logger.warn("--experimental-ple-on-disk: \(directory.lastPathComponent) has no per-layer token table (\(DiskEmbeddingLoader.tableName) or ngram_embedding); it loads as usual")
        }
    }

    private func shouldStreamEdge0Pack(in directory: URL) -> Bool {
        if configuration.expertStreaming != nil { return true }
        if configuration.disableExpertStreaming { return false }
        guard let summary = ModelFitAnalyzer.edge0PackSummary(in: directory) else { return true }
        let total = summary.residentWeights + summary.expertBytes
        return total > PromptCacheBudget.gpuWorkingSet()
    }

    private func residentContainer(_ directory: URL, autoPLEOnDisk: Bool = false) async throws -> ModelContainer {
        if configuration.pleOnDisk {
            if let loaded = try await DiskEmbeddingLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
                logger.info("Experimental per-layer table on disk: \(directory.lastPathComponent) keeps \(DiskEmbeddingLoader.tableName) in its safetensors shards and reads only each forward's token rows")
                return loaded
            }
            if let loaded = try await NGramRowStore.loadDiskPLEContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
                await logPerLayerDiskStatus(in: loaded, directory: directory)
                return loaded
            }
            logger.warn("--experimental-ple-on-disk: \(directory.lastPathComponent) has no per-layer token table (\(DiskEmbeddingLoader.tableName) or ngram_embedding); it loads as usual")
        } else if autoPLEOnDisk {
            do {
                if let loaded = try await DiskEmbeddingLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
                    logger.info("Per-layer table on disk (auto): \(directory.lastPathComponent) exceeds the resident working set, so \(DiskEmbeddingLoader.tableName) stays in its safetensors shards")
                    return loaded
                }
                if let loaded = try await NGramRowStore.loadDiskPLEContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
                    await logPerLayerDiskStatus(in: loaded, directory: directory, automatic: true)
                    return loaded
                }
            } catch {
                try handleAutomaticPLEFailure(error, in: directory)
            }
        }
        if let injected = try await InjectedBiasLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            return injected
        } else if let unfused = try await Qwen35MoEUnfusedLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            return unfused
        } else {
            let preferTextLLM = configuration.dflashPackPath != nil
            return try await ModelContainerLoadRequest.loadResidentContainer(
                from: directory,
                tokenizerLoader: DefaultTokenizerLoader(),
                preferTextLLM: preferTextLLM
            )
        }
    }

    static func expertStreamingSnapshot(_ model: any LanguageModel) -> (
        reserve: ByteCount, shield: ByteCount, prefetch: ContiguousPrefetchHandle?
    ) {
        let store = ExpertStreamingLoader.store(in: model)
        return (store?.unclaimedReserve ?? .zero, store?.moESlabShieldBytes ?? .zero, store?.contiguousPrefetchHandle)
    }

    private func resolveCoResidentExpertStreaming(
        directory: URL,
        workingSetBudget: ByteCount,
        kvBytes: ByteCount,
        coResidentBytes: ByteCount
    ) -> ExpertStreaming? {
        guard let resolved = ModelFitAnalyzer.autoExpertStreaming(
            directory: directory,
            workingSetBudget: workingSetBudget,
            kvBytes: kvBytes,
            explicit: configuration.expertStreaming,
            disabled: configuration.disableExpertStreaming
        ) else {
            return nil
        }
        let (adjusted, previous) = CoResidentExpertBudget.clamped(
            streaming: resolved,
            directory: directory,
            kvBytes: kvBytes,
            coResidentBytes: coResidentBytes
        )
        if let previous, let next = adjusted.cacheBytes {
            logger.info(
                "Expert streaming: clamped expert cache from \(formatRAMBytes(previous.rawValue)) to \(formatRAMBytes(next.rawValue)) for co-resident memory (\(formatRAMBytes(coResidentBytes.rawValue)))"
            )
        }
        return adjusted
    }
}

extension MLXInferenceEngine {
    private func loadSpecializedMediaContainer(from directory: URL) async throws -> ModelContainer? {
        if let parakeet = try await ParakeetLoader.loadContainer(from: directory) {
            logger.info("Parakeet TDT speech recognition: \(directory.lastPathComponent) (NeMo config without model_type) serves /v1/audio/transcriptions only")
            return parakeet
        }
        if let theta = try await ThetaLoader.loadContainer(from: directory) {
            logger.info("Theta weight-space autoencoder: \(directory.lastPathComponent) loaded for encode/decode weight-space inference")
            return theta
        }
        if let flux3 = try await Flux3KleinLoader.loadContainer(from: directory) {
            logger.info("FLUX.3-Klein flow-map transformer: \(directory.lastPathComponent) loaded")
            return flux3
        }
        if let kandinsky = try await KandinskyImageSR2Loader.loadContainer(from: directory) {
            logger.info("Kandinsky-ImageSR-2.0 super-resolution transformer: \(directory.lastPathComponent) loaded")
            return kandinsky
        }
        if let ideogram46 = try await Ideogram46Loader.loadContainer(from: directory) {
            logger.info("Ideogram-4.6-dev image transformer: \(directory.lastPathComponent) loaded")
            return ideogram46
        }
        return nil
    }

    private func loadHFExternalQuantizedContainer(from directory: URL) async throws -> ModelContainer? {
        if let fp8 = try await HFBlockFP8NativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("HF block FP8 weights: \(directory.lastPathComponent) loaded natively")
            return fp8
        }
        if let gptq = try await HFGPTQNativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("HF GPTQ/AWQ weights: \(directory.lastPathComponent) dequantized on load")
            return gptq
        }
        return nil
    }
}
