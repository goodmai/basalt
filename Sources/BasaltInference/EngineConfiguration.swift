import BasaltCore
import BasaltWSC

public struct EngineConfiguration: Sendable {
    public var reasoningEffort: String? = nil
    public var gpuCacheLimit: Int? = 512 << 20
    public var promptCacheBytes: Int? = nil
    public var kvPrecision: KVPrecision? = nil
    public var quantizedKVStart = KVCacheGeometry.defaultQuantizedKVStart
    public var kvZones: KVZones? = nil
    public var kvHeadSplit: Double? = nil
    public var questTopK: Int? = nil
    public var attentionBackend: AttentionBackend = .standard
    public var mobaTopK = 8
    public var nsaWindow = 256
    public var repetitionPenalty: Float? = nil
    public var topK: Int? = nil
    public var minP: Float? = nil
    public var seed: UInt64? = nil
    public var cacheBlendRatio: Float? = nil
    public var speculativePolicy: SpeculativePolicy = .off
    public var disableSpeculativeLookup = false
    public var disableMTP = false
    public var speculativeLookup = false
    public var speculativeRecycling = false
    public var mtp = false
    public var dflash = false
    public var mtpBlockSize: Int?
    public var mtpDraftHead = false
    public var mtpDraftExperts: Int? = nil
    public var mtpModel: String?
    public var clusteredHead: ClusteredHeadRuntimeSpec = .disabled
    public var experimentalSamplers = false
    public var grammarJumpForward = false
    public var hybridAnchors = 8
    public var batchSlots = 1
    public var wiresWorkingSet = false
    public var expertStreaming: ExpertStreaming? = nil
    public var disableExpertStreaming = false
    public var expertPlacement: ExpertPlacementSettings? = nil
    public var probesModel = false
    public var recordConfidence = false
    public var visionTowerBundle: String? = nil
    public var imageTokenBudget: Int? = nil
    public var smallMKernel = false
    public var q3Kernel = false
    public var learnedLevelsKernel = false
    public var vectorCodebookKernel = false
    public var pleOnDisk = false
    package var initialCaleCartridge: String?
    public var kvSharedRow = false
    public var kvUnrotatedKey = false
    public var pagedKV = false
    public var ringShards: Int? = nil
    public var ringHostfile: String? = nil
    public var dllm = false
    public var expertRoutingTelemetry = false
    public var ropeYarn: Double?
    public var reasoningLoopThreshold: Double? = nil
    public var reasoningRepetitionPenalty: Double? = nil
    public var peftKVCoDesign = PEFTKVCoDesignConfig()
    public var wscFusion: WSCFusionConfig? = nil
    public var wscArchiveLookup: (any WSCArchiveLookup)? = nil
    public var experimentalWSCAdapter = false
    public var prefixPinPolicy: PrefixPinPolicy = .disabled
    public var controlTokenPolicy: ControlTokenPolicy = ControlTokenPolicy()
    public var photonDecodeBoost: PHOTONDecodeBoostOptions = .disabled
    public var prefillHeadAlias = false
    public var promptCacheTail = false
    public var promptCacheSpread = false
    public var promptCacheRewindKeepTokens = 0
    public var cacheMessageBoundary = false
    public var cacheMessageTurnToken: Int? = nil
    public var kvPrefetch = false
    public var kvaConfig = KVAPrefillConfig()
    public var inklingKVMode: Inkling2KVMode = .auto
    public var inklingTailSkip: Inkling2TailSkipConfig = .off
    public var draftCostsPath: String? = nil
    public var draftPolicyMargin: Double = 0.05
    public var lookupChain = false
    public var loopDirectT1 = false
    public var loopRequest: LoopedRequestConfig? = nil
    public var determinismMode: DeterminismMode = .disabled
    public var batchMTP: BatchMTPConfig = BatchMTPConfig()
    public var splitServe: SplitServeConfig = SplitServeConfig()
    public var mtpDraftVocabPath: String? = nil
    public var dflashPackPath: String? = nil
    public var mtpDraftMinP: Float = 0.0
    public var fwem: FWEMRuntimeOptions? = nil
    public var lastKVRetention = LastKVRetentionRuntimeOptions()
    public var marlinMemory: MarlinLoopedMemoryConfig? = nil
}

public enum SpeculativePolicy: String, Sendable, CaseIterable, Codable {
    case auto
    case always
    case off
}

extension EngineConfiguration {
    public static let standard = EngineConfiguration()

    public static let served = EngineConfiguration(speculativePolicy: .auto)

    static let conversion = EngineConfiguration(promptCacheBytes: 0, disableExpertStreaming: true)

    var allowsAutoSpeculative: Bool {
        speculativePolicy != .off && batchSlots <= 1 && !dllm && !pagedKV && ringShards == nil && fwem == nil && !lastKVRetention.isEnabled && marlinMemory?.isActive != true
    }

    var allowsAutoMTP: Bool {
        allowsAutoSpeculative && !disableMTP && kvPrecision == nil && kvZones == nil && !kvSharedRow && !kvUnrotatedKey
    }

    var mtpRequested: Bool {
        mtp || dflash || allowsAutoMTP
    }

    var dflashRequested: Bool {
        dflash || allowsAutoMTP
    }

    var effectiveSpeculativeRecycling: Bool {
        speculativeRecycling || (allowsAutoSpeculative && !disableSpeculativeLookup)
    }

    var normalized: EngineConfiguration {
        var configuration = self
        configuration.batchSlots = max(1, batchSlots)
        configuration.gpuCacheLimit = gpuCacheLimit.map { max(0, $0) }
        configuration.promptCacheBytes = promptCacheBytes.map { max(0, $0) }
        configuration.mtpBlockSize = mtpBlockSize.map { max(2, $0) }
        configuration.mtpDraftExperts = mtpDraftExperts.map { max(1, $0) }
        configuration.clusteredHead = clusteredHead.normalized()
        configuration.mobaTopK = max(1, mobaTopK)
        configuration.nsaWindow = max(1, nsaWindow)
        configuration.questTopK = questTopK.map { max(1, $0) }
        configuration.ringShards = ringShards.map { max(1, $0) }
        configuration.draftPolicyMargin = max(0.0, min(2.0, draftPolicyMargin))
        return configuration
    }

    var loopCacheTag: String? {
        loopCacheTag(for: nil)
    }

    func mergedLoopRequest(_ request: LoopedRequestConfig?) -> LoopedRequestConfig? {
        guard request != nil || loopRequest != nil || loopDirectT1 else { return nil }
        var req = loopRequest ?? LoopedRequestConfig()
        if let passes = request?.loopPasses { req.loopPasses = passes }
        if let omega = request?.loopCDOmega { req.loopCDOmega = omega }
        if let thinking = request?.loopCDThinking { req.loopCDThinking = thinking }
        if let direct = request?.loopDirectT1 { req.loopDirectT1 = direct } else if loopDirectT1 { req.loopDirectT1 = true }
        if req.reasoningEffort == nil { req.reasoningEffort = request?.reasoningEffort ?? reasoningEffort }
        return req
    }

    func mergedMarlinMemory(_ request: MarlinLoopedMemoryConfig?) -> MarlinLoopedMemoryConfig? {
        request ?? marlinMemory
    }

    func marlinExecutionModeState(requestSpeculativeLookup: Bool? = nil) -> MarlinExecutionModeState {
        var state = MarlinExecutionModeState()
        state.fwemEnabled = fwem != nil
        state.explicitMTP = mtp || mtpModel != nil
        state.explicitDFlash = dflash || dflashPackPath != nil
        state.explicitBatchSlots = batchSlots
        state.explicitSpeculativeLookup = speculativeLookup || requestSpeculativeLookup == true
        state.dllmEnabled = dllm
        state.ringShards = ringShards
        state.pagedKVEnabled = pagedKV
        state.lastKVRetentionEnabled = lastKVRetention.isEnabled
        return state
    }

    func loopCacheTag(for request: LoopedRequestConfig?) -> String? {
        guard let req = mergedLoopRequest(request) else { return nil }
        return req.resolved(
            defaultPasses: req.loopPasses ?? 3,
            maxPasses: 8,
            defaultCDOmega: req.loopCDOmega ?? 0,
            defaultCDThinking: req.loopCDThinking ?? false
        ).cacheTag
    }

    var attentionBackendLogDetail: String {
        switch attentionBackend {
        case .standard, .sagemx: ""
        case .moba: " (mobaTopK=\(mobaTopK))"
        case .nsa: " (topBlocks=\(mobaTopK), nsaWindow=\(nsaWindow))"
        }
    }
}
