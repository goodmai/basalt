import BasaltCore
import Foundation
import MLXLMCommon
import MLXVLM

enum Gemma4AssistantAdmission: Equatable, Sendable {
    case admit(reserving: ByteCount)
    case admitMoEExplicit(reserving: ByteCount)
    case skipTargetStreamsExperts
    case skipPushesIntoExpertStreaming(drafterBytes: ByteCount, workingSet: ByteCount)
    case skipExceedsWorkingSet(drafterBytes: ByteCount, workingSet: ByteCount)
    case skipMoEAuto

    struct Request: Sendable {
        let directory: URL
        let isMoE: Bool
        let drafterBytes: ByteCount
        let explicitModel: Bool
        let workingSet: ByteCount
        let kvBytes: ByteCount
        let explicitStreaming: ExpertStreaming?
        let disableStreaming: Bool
        let environment: [String: String]
        var perLayerTableOnDisk: Bool = false
        var allowsFrontPassPrefetch: Bool = false
    }

    var admitsDrafter: Bool {
        switch self {
        case .admit, .admitMoEExplicit: true
        case .skipTargetStreamsExperts, .skipPushesIntoExpertStreaming, .skipExceedsWorkingSet, .skipMoEAuto: false
        }
    }

    var reserveBytes: ByteCount {
        switch self {
        case .admit(let bytes), .admitMoEExplicit(let bytes): bytes
        case .skipTargetStreamsExperts, .skipPushesIntoExpertStreaming, .skipExceedsWorkingSet, .skipMoEAuto: .zero
        }
    }

    static func evaluate(_ request: Request) -> Gemma4AssistantAdmission {
        let streamingWithout = ModelFitAnalyzer.autoExpertStreaming(
            directory: request.directory,
            workingSetBudget: request.workingSet,
            kvBytes: request.kvBytes,
            explicit: request.explicitStreaming,
            disabled: request.disableStreaming,
            environment: request.environment
        )
        if streamingWithout != nil {
            if request.allowsFrontPassPrefetch {
                let plan = FrontPassPlan.plan(FrontPassBudgetInput(
                    acceptanceRate: 0.55,
                    ssdBandwidthBytesPerSecond: 4_000_000_000,
                    expertBytesPerStep: max(1, Int(request.drafterBytes.rawValue / 16)),
                    stepComputeSeconds: 0.015,
                    maxDraftDepth: 3,
                    availableSlotHeadroom: 8
                ))
                if plan.admitSpeculativeStreaming {
                    return request.isMoE ? .admitMoEExplicit(reserving: request.drafterBytes) : .admit(reserving: request.drafterBytes)
                }
            }
            return .skipTargetStreamsExperts
        }
        let reservedBudget = MLXInferenceEngine.fitBudget(request.workingSet, reserving: request.drafterBytes)
        let streamingWith = ModelFitAnalyzer.autoExpertStreaming(
            directory: request.directory,
            workingSetBudget: reservedBudget,
            kvBytes: request.kvBytes,
            explicit: request.explicitStreaming,
            disabled: request.disableStreaming,
            environment: request.environment
        )
        if streamingWith != nil {
            return .skipPushesIntoExpertStreaming(drafterBytes: request.drafterBytes, workingSet: request.workingSet)
        }
        if request.drafterBytes > .zero {
            let withoutFit = ModelFitAnalyzer.classifyDirectory(
                request.directory, workingSetBudget: request.workingSet, kvBytes: request.kvBytes,
                perLayerTableOnDisk: request.perLayerTableOnDisk
            ).fitLevel
            let withFit = ModelFitAnalyzer.classifyDirectory(
                request.directory, workingSetBudget: reservedBudget, kvBytes: request.kvBytes,
                perLayerTableOnDisk: request.perLayerTableOnDisk
            ).fitLevel
            if withoutFit.fitsResident, !withFit.fitsResident {
                return .skipExceedsWorkingSet(drafterBytes: request.drafterBytes, workingSet: request.workingSet)
            }
        }
        if request.isMoE {
            return request.explicitModel ? .admitMoEExplicit(reserving: request.drafterBytes) : .skipMoEAuto
        }
        return .admit(reserving: request.drafterBytes)
    }

    func warning(modelPath: String) -> String? {
        switch self {
        case .admit:
            nil
        case .admitMoEExplicit:
            "--mtp: \(modelPath) is a Gemma 4 MoE target; multi-token verification activates extra experts per drafted token, so assistant drafting can raise TTFT and memory with little or no decode gain (#967)"
        case .skipTargetStreamsExperts:
            "--mtp: \(modelPath) streams routed experts from SSD, where multi-token speculative verification disables single-token expert prefetch and multiplies SSD reads; skipping the Gemma 4 assistant drafter and decoding plainly (#967)"
        case .skipPushesIntoExpertStreaming(let drafter, let workingSet):
            "--mtp: reserving \(formatRAMBytes(drafter.rawValue)) for the Gemma 4 assistant drafter would push \(modelPath) from resident RAM into SSD expert streaming (working set \(formatRAMBytes(workingSet.rawValue))); keeping the target resident and decoding plainly (#967)"
        case .skipExceedsWorkingSet(let drafter, let workingSet):
            "--mtp: adding \(formatRAMBytes(drafter.rawValue)) for the Gemma 4 assistant drafter would exceed the \(formatRAMBytes(workingSet.rawValue)) resident working set of \(modelPath); keeping the target resident and decoding plainly (#967)"
        case .skipMoEAuto:
            "--mtp: skipping automatic Gemma 4 assistant drafting on MoE target \(modelPath) because multi-token verification activates extra experts per step with no measured decode gain (#967); pass --mtp-model <repo id or path> to force it"
        }
    }
}

struct MTPAssistantPlan: Equatable, Sendable {
    let assistants: [URL]
    let reserveBytes: ByteCount
    let skipDrafterLoad: Bool
    var glimmer: GlimmerDraftAdmission?

    static let plain = MTPAssistantPlan(assistants: [], reserveBytes: .zero, skipDrafterLoad: false)
}

extension MLXInferenceEngine {
    static func loadedDrafterBytes(drafts: Bool, _ plan: MTPAssistantPlan) -> UInt64 {
        drafts ? UInt64(max(0, (plan.glimmer?.weights ?? plan.reserveBytes).rawValue)) : 0
    }

    static func fitBudget(_ workingSet: ByteCount, reserving drafter: ByteCount) -> ByteCount {
        max(.zero, workingSet - drafter)
    }

    static func drafterBytes(_ assistants: [URL]) -> ByteCount {
        ByteCount(assistants.map { Gemma4AssistantDrafter.estimatedResidentBytes(for: $0).rawValue }.max() ?? 0)
    }

    func mtpAssistants(target directory: URL, modelPath: String, root: URL = ModelCache.root) -> [URL] {
        guard configuration.mtpRequested else { return [] }
        let named = configuration.mtpModel
        guard let text = Gemma4AssistantDrafter.textConfiguration(at: directory) else {
            if let named, !Self.isGlimmerTargetDirectory(directory) {
                logger.warn("--mtp-model \(named) is ignored: \(modelPath) is not a Gemma 4 target (gemma4, gemma4_unified), the only models that draft with a separate assistant checkpoint")
            }
            return []
        }
        let found = Gemma4AssistantDrafter.candidates(named: named, targetPath: modelPath, root: root)
        return named == nil ? found.filter { Gemma4AssistantDrafter.fits($0, text: text) } : found
    }

    func mtpAssistantPlan(
        target directory: URL, source: URL, modelPath: String, root: URL = ModelCache.root, workingSet: ByteCount? = nil
    ) -> MTPAssistantPlan {
        guard configuration.mtpRequested else { return .plain }
        if Self.isGlimmerTargetDirectory(directory) {
            return glimmerAssistantPlan(source: source, root: root, workingSet: workingSet)
        }
        let candidates = mtpAssistants(target: directory, modelPath: modelPath, root: root)
        guard let text = Gemma4AssistantDrafter.textConfiguration(at: directory) else { return .plain }
        let explicitModel = configuration.mtpModel != nil
        if candidates.isEmpty, explicitModel || !text.enableMoEBlock { return .plain }
        let kvBytes = ModelFitAnalyzer.estimatedKVBytes(
            directory: source, kvPrecision: configuration.kvPrecision, kvZones: configuration.kvZones)
        let budget = workingSet ?? PromptCacheBudget.gpuWorkingSet()
        let perLayerTableOnDisk = configuration.pleOnDisk || ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(
            directory: source, workingSetBudget: budget, kvBytes: kvBytes)
        let admission = Gemma4AssistantAdmission.evaluate(Gemma4AssistantAdmission.Request(
            directory: source,
            isMoE: text.enableMoEBlock,
            drafterBytes: Self.drafterBytes(candidates),
            explicitModel: explicitModel,
            workingSet: budget,
            kvBytes: kvBytes,
            explicitStreaming: configuration.expertStreaming,
            disableStreaming: configuration.disableExpertStreaming,
            environment: ProcessInfo.processInfo.environment,
            perLayerTableOnDisk: perLayerTableOnDisk,
            allowsFrontPassPrefetch: (explicitModel || !text.enableMoEBlock)
                && (configuration.expertStreaming?.routingSteering.prefetchDepth ?? 2) >= 2
                && budget >= ByteCount(24 << 30)
        ))
        if let warning = admission.warning(modelPath: modelPath) {
            if configuration.mtp || configuration.dflash || explicitModel {
                logger.warn(warning)
            } else {
                logger.debug(warning)
            }
        }
        return MTPAssistantPlan(
            assistants: admission.admitsDrafter ? candidates : [],
            reserveBytes: admission.reserveBytes,
            skipDrafterLoad: !admission.admitsDrafter
        )
    }

    func loadMTPDrafterIfEnabled(
        for loaded: ModelContainer, directory: URL, modelPath: String, capabilities: ModelCapabilities?, plan: MTPAssistantPlan
    ) async -> Bool {
        guard configuration.mtpRequested, !plan.skipDrafterLoad else {
            if configuration.clusteredHead.enabled, !configuration.mtpRequested {
                recordSkippedClusteredHead(
                    reason: "--clustered-head-* requires --mtp speculative drafting at serve time; decoding stays dense",
                    epoch: modelEpoch
                )
            }
            return false
        }
        return await loadMTPDrafter(
            for: loaded, directory: directory, modelPath: modelPath, capabilities: capabilities, plan: plan)
    }

    func loadMTPDrafter(
        for loaded: ModelContainer, directory: URL, modelPath: String, capabilities: ModelCapabilities?, plan: MTPAssistantPlan
    ) async -> Bool {
        let spec = configuration, logger = self.logger, epoch = modelEpoch
        let explicitMTP = spec.mtp || spec.dflash || spec.speculativePolicy == .always || spec.mtpModel != nil
        guard capabilities?.allows(.mtp) == true else {
            let msg = "--mtp: \(modelPath) is not a model family with a verified MTP path; decoding stays plain"
            if explicitMTP { logger.warn(msg) } else { logger.debug(msg) }
            return false
        }
        let attached = await useMTPDrafter(in: loaded) { context in
            Self.attachMTPDrafter(
                context: context, directory: directory, modelPath: modelPath, plan: plan,
                spec: spec, logger: logger)
        }
        await recordClusteredHeadOutcome(from: loaded, epoch: epoch)
        return attached
    }

    static func attachMTPDrafter(
        context: ModelContext, directory: URL, modelPath: String, plan: MTPAssistantPlan,
        spec: EngineConfiguration, logger: BasaltLogger
    ) -> (any MTPDrafterModel)? {
        switch resolveGlimmerDFlashDrafter(
            spec: spec, directory: directory, target: context.model, logger: logger, planned: plan.glimmer?.source
        ) {
        case .loaded(let drafter):
            logLookupOverride(spec: spec, logger: logger)
            return ClusteredOutputHeadRuntime.attachIfEnabled(
                to: drafter, target: context.model, spec: spec.clusteredHead, logger: logger)
        case .stop:
            return nil
        case .fallback:
            break
        }
        switch DFlash2PackLoader.resolveAndLoadPackDrafter(spec: spec, target: context.model, logger: logger) {
        case .loaded(let drafter):
            logLookupOverride(spec: spec, logger: logger)
            return ClusteredOutputHeadRuntime.attachIfEnabled(
                to: drafter, target: context.model, spec: spec.clusteredHead, logger: logger)
        case .stop:
            return nil
        case .fallback:
            return attachStandardMTPDrafter(
                context: context, directory: directory, modelPath: modelPath,
                assistants: plan.assistants, spec: spec, logger: logger)
        }
    }
}

private extension MLXInferenceEngine {
    static func isGlimmerTargetDirectory(_ directory: URL) -> Bool {
        guard let config = ModelCache.config(at: directory) else { return false }
        let types: Set<String> = [MuseGlimmerTextModel.modelType, MuseGlimmerTextModel.multimodalModelType, "muse-glimmer"]
        let top = (config["model_type"] as? String)?.lowercased()
        let nested = ((config["text_config"] as? [String: Any])?["model_type"] as? String)?.lowercased()
        return top.map(types.contains) == true || nested.map(types.contains) == true
    }

    static func resolveGlimmerDFlashDrafter(
        spec: EngineConfiguration, directory: URL, target: any LanguageModel, logger: BasaltLogger, planned: GlimmerDraftSource?
    ) -> DFlash2PackAttachResult {
        let base = (target as? DFlashAuxTargetModel)?.inner ?? target
        if !(base is MuseGlimmerTextModel) {
            guard let raw = spec.dflashPackPath?.trimmingCharacters(in: .whitespacesAndNewlines),
                  raw.lowercased().hasSuffix(".gguf") else { return .fallback }
            return runGlimmerLoad("explicit draft '\(raw)'", logger: logger) {
                try DFlash2GlimmerLoader.loadExplicitDrafter(path: raw, target: target, useSmallM: spec.smallMKernel)
            }
        }
        do {
            guard let source = try planned ?? GlimmerDraftSource.resolve(spec, in: directory, cacheRoot: ModelCache.root) else { return .stop }
            return runGlimmerLoad("draft", logger: logger) {
                try source.load(target: target, useSmallM: spec.smallMKernel)
            }
        } catch {
            logger.warn("Muse Glimmer draft unavailable: \(error.localizedDescription)")
            return .stop
        }
    }

    static func runGlimmerLoad(
        _ label: String, logger: BasaltLogger, body: () throws -> (drafter: any MTPDrafterModel, source: URL)
    ) -> DFlash2PackAttachResult {
        do {
            let loaded = try body()
            logger.info("Muse Glimmer DFlash-2 \(label) loaded from \(loaded.source.path)")
            return .loaded(loaded.drafter)
        } catch {
            logger.warn("--dflash-pack / --mtp-model: failed to load \(label) (\(error.localizedDescription)); refusing fallback")
            return .stop
        }
    }
}

private extension MLXInferenceEngine {
    static func attachStandardMTPDrafter(
        context: ModelContext, directory: URL, modelPath: String, assistants: [URL],
        spec: EngineConfiguration, logger: BasaltLogger
    ) -> (any MTPDrafterModel)? {
        let explicitMTP = spec.mtp || spec.dflash || spec.speculativePolicy == .always || spec.mtpModel != nil
        let logSkip: @Sendable (String) -> Void = { message in
            if explicitMTP { logger.warn(message) } else { logger.debug(message) }
        }
        if context.model is Qwen4ExpModel, ExpertStreamingLoader.isStreamingModel(context.model),
           ProcessInfo.processInfo.physicalMemory < 96 * 1_073_741_824 {
            logSkip("--mtp is off while streaming \(modelPath) below 96 GB so RAM goes to the expert arena; decoding stays plain")
            return nil
        }
        if Gemma4AssistantDrafter.drafts(for: context.model), ExpertStreamingLoader.store(in: context.model) != nil {
            if let warning = Gemma4AssistantAdmission.skipTargetStreamsExperts.warning(modelPath: modelPath) { logSkip(warning) }
            return nil
        }
        do {
            guard let found = try MTPSidecar.drafter(
                directory: directory, assistants: assistants, strict: spec.mtpModel != nil, target: context.model,
                draftHead: spec.mtpDraftHead, draftExperts: spec.mtpDraftExperts) else {
                logSkip(Gemma4AssistantDrafter.drafts(for: context.model)
                    ? Gemma4AssistantDrafter.refusal(named: spec.mtpModel, targetPath: modelPath, target: context.model)
                    : "--mtp: \(modelPath) has no MTP head this build can use (a Qwen3.5-family, Qwen4Exp, AliceAI, Nemotron Lightning, Muse Glimmer or Inkling 2 target plus a matching sidecar); decoding stays plain")
                return nil
            }
            let effective: any MTPDrafterModel = (context.model is Qwen4ExpModel && ExpertStreamingLoader.isStreamingModel(context.model))
                ? MTPSidecar.capped(found.drafter, maximumBlockSize: 3) : found.drafter
            logger.info("MTP head loaded from \(found.source.path); requests without constraints, lookup or --kv-bits and prompts up to \(Self.mtpPromptLimit) tokens draft with it")
            logLookupOverride(spec: spec, logger: logger)
            return ClusteredOutputHeadRuntime.attachIfEnabled(to: effective, target: context.model, spec: spec.clusteredHead, logger: logger)
        } catch {
            logger.warn("--mtp: the MTP head of \(modelPath) did not load (\(error.localizedDescription)); decoding stays plain")
            return nil
        }
    }

    static func logLookupOverride(spec: EngineConfiguration, logger: BasaltLogger) {
        if spec.speculativeLookup && !spec.lookupChain {
            logger.warn("--mtp with --speculative-lookup: lookup wins, so the MTP head drafts only for requests that set speculative_lookup to false")
        } else if spec.lookupChain {
            logger.info("MTP+suffix lookup chaining enabled (margin=\(spec.draftPolicyMargin))")
        }
    }
}

public struct MTPLookupChainSession: Sendable, Equatable {
    public private(set) var suffixIndex: TrigramSuffixIndex
    public private(set) var costPolicy: SpeculativeCostPolicy
    public let costsURL: URL?
    public let costKey: String

    public init(
        margin: Double = 0.05,
        costsPath: String? = nil,
        costKey: String = "default",
        seedTokens: [Int] = [],
        capacityTokens: Int = 16_384
    ) {
        self.suffixIndex = TrigramSuffixIndex(capacityTokens: max(seedTokens.count * 2, capacityTokens))
        self.costPolicy = SpeculativeCostPolicy.loadConfigured(path: costsPath, margin: margin, key: costKey)
        self.costPolicy.learning = true
        self.costsURL = costsPath.flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0) }
        self.costKey = costKey
        if !seedTokens.isEmpty {
            self.suffixIndex.append(seedTokens)
        }
    }

    public mutating func observeHistory(_ tokens: [Int]) {
        suffixIndex.append(tokens)
    }

    public mutating func proposeChainedSuffix(
        after neuralTokens: [Int],
        mtpJointProb: Double,
        contextPosition: Int,
        maxTotalDraft: Int = SpeculativeCostPolicy.maxT
    ) -> (chained: [Int], matchLength: Int) {
        guard !neuralTokens.isEmpty, maxTotalDraft > neuralTokens.count else {
            return ([], 0)
        }
        costPolicy.setContext(position: contextPosition)
        let maxSuffix = maxTotalDraft - neuralTokens.count
        let proposal = suffixIndex.proposeAfter(neuralTokens, maxCount: maxSuffix)
        guard !proposal.tokens.isEmpty else {
            return ([], proposal.matchLength)
        }
        let suffixCount = costPolicy.chain(
            mtpWidth: neuralTokens.count,
            mtpJointProb: mtpJointProb,
            suffixAvailable: proposal.tokens.count,
            matchLength: proposal.matchLength
        )
        return (Array(proposal.tokens.prefix(suffixCount)), proposal.matchLength)
    }

    public mutating func observeRound(
        mtpWidth: Int,
        suffixCount: Int,
        accepted: Int,
        matchLength: Int,
        roundMs: Double,
        contextPosition: Int
    ) {
        costPolicy.setContext(position: contextPosition)
        costPolicy.observeChain(
            mtpWidth: mtpWidth,
            suffixCount: suffixCount,
            accepted: accepted,
            matchLength: matchLength,
            roundMs: roundMs
        )
        if let url = costsURL, let file = costPolicy.learner.toCostFile(key: costKey, minN: 3) {
            try? file.write(to: url)
        }
    }
}
