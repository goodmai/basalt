import Foundation

private func saturatingSum(_ values: [Int64]) -> (value: Int64, overflowed: Bool) {
    var total: Int64 = 0
    var overflowed = false
    for item in values {
        let (next, ov) = total.addingReportingOverflow(item)
        if ov { total = .max; overflowed = true } else { total = next }
    }
    return (total, overflowed)
}

private func deduplicated<T: Hashable>(_ raw: [T]) -> [T] {
    var seen: Set<T> = []
    return raw.filter { seen.insert($0).inserted }
}

public enum GlimmerBackboneSpec: Sendable {
    public static let modelName = "Muse-Glimmer-1.5-30B"
    public static let textParameters: Int64 = projectionParameters + normParameters + 2 * embedTokenParameters
    public static let layerCount = 52, hiddenSize = 6_656, vocabSize = 202_048, intermediateSize = 19_968
    public static let attentionHeads = 32, kvHeads = 2, headDim = 128, gqaGroupRatio = 16
    public static let slidingWindowSize = 2_048
    public static let usesFullNoPE = true
    public static let dflash2DrafterBytes: Int64 = 1_870_000_000
    public static let denseBF16TextBytes: Int64 = textParameters * 2
    package static let embeddingBits = 4, outputHeadBits = 6, vocabularyGroupSize = 64
    static let projectionParameters = Int64(layerCount * hiddenSize) * Int64(
        (3 * attentionHeads + 2 * kvHeads) * headDim + 3 * intermediateSize)
    static let normParameters = Int64(hiddenSize * (4 * layerCount + 1))
    static let preScaleParameters = Int64(layerCount * (6 * hiddenSize + attentionHeads * headDim + intermediateSize))
    public static let embedTokenParameters: Int64 = Int64(vocabSize) * Int64(hiddenSize)
}

public enum GlimmerConversionTrack: String, Sendable, Codable, Equatable, CaseIterable, Hashable {
    case pvMacaq3BitGroup64 = "pv_macaq_3bit_g64"
    case pvMacaq4BitGroup64 = "pv_macaq_4bit_g64"
    case pvMacaqMXFP4 = "pv_macaq_mxfp4"
    case nativeGGUFQ4K = "native_gguf_q4_k"
    case nativeGGUFIQ4XS = "native_gguf_iq4_xs"

    public var isThreeBit: Bool { self == .pvMacaq3BitGroup64 }
    public var isNativeGGUF: Bool { self == .nativeGGUFQ4K || self == .nativeGGUFIQ4XS }
    public var maxAllowedPPLDeltaFraction: Double { isThreeBit ? 0.08 : 0.03 }

    public var streamedWeightBytes: Int64 {
        typealias Spec = GlimmerBackboneSpec
        let denseBytes = Spec.normParameters * 2
        let matrixElements = Spec.projectionParameters + Spec.embedTokenParameters
        switch self {
        case .nativeGGUFQ4K: return matrixElements / 256 * 144 + denseBytes
        case .nativeGGUFIQ4XS: return matrixElements / 256 * 136 + denseBytes
        case .pvMacaq3BitGroup64, .pvMacaq4BitGroup64, .pvMacaqMXFP4:
            let groupBytes: Int64 = self == .pvMacaqMXFP4 ? 34 : (isThreeBit ? 28 : 36)
            let projections = Spec.projectionParameters / 64 * groupBytes
            return projections + 2 * Spec.preScaleParameters + denseBytes + vocabularyBytes(bits: Spec.outputHeadBits)
        }
    }

    public var estimatedOutputBytes: Int64 { streamedWeightBytes + embedTokensBytes }

    public var embedTokensBytes: Int64 {
        switch self {
        case .nativeGGUFQ4K: GlimmerBackboneSpec.embedTokenParameters / 256 * 144
        case .nativeGGUFIQ4XS: GlimmerBackboneSpec.embedTokenParameters / 256 * 136
        default: vocabularyBytes(bits: GlimmerBackboneSpec.embeddingBits)
        }
    }

    private func vocabularyBytes(bits: Int) -> Int64 {
        let group = Int64(GlimmerBackboneSpec.vocabularyGroupSize)
        return GlimmerBackboneSpec.embedTokenParameters / group * (group * Int64(bits) / 8 + 4)
    }

    public var defaultSourceDiskBytes: Int64 { isNativeGGUF ? 0 : GlimmerBackboneSpec.denseBF16TextBytes }
    public var defaultScratchDiskBytes: Int64 { isNativeGGUF ? 500_000_000 : 2_500_000_000 }
}

public struct GlimmerHardwareProfile: Sendable, Codable, Equatable {
    public static let apple9M4Pro24GB = GlimmerHardwareProfile(
        name: "Apple9 M4 Pro 24 GB", unifiedMemoryBytes: 24_000_000_000,
        metalWorkingSetLimitBytes: 18_180_000_000, pressureWarningBytes: 16_800_000_000,
        memoryBandwidthBytesPerSecond: 273_000_000_000
    )

    public let name: String
    public let unifiedMemoryBytes, metalWorkingSetLimitBytes, pressureWarningBytes: Int64
    public let memoryBandwidthBytesPerSecond: Double

    public init(
        name: String, unifiedMemoryBytes: Int64, metalWorkingSetLimitBytes: Int64,
        pressureWarningBytes: Int64, memoryBandwidthBytesPerSecond: Double
    ) {
        self.name = name; self.unifiedMemoryBytes = unifiedMemoryBytes
        self.metalWorkingSetLimitBytes = metalWorkingSetLimitBytes
        self.pressureWarningBytes = pressureWarningBytes
        self.memoryBandwidthBytesPerSecond = memoryBandwidthBytesPerSecond
    }
}

public struct GlimmerDiskBudget: Sendable, Codable, Equatable {
    public var freeDiskBytes, sourceBytes, outputBytes, scratchBytes, safetyMarginBytes: Int64

    public init(
        freeDiskBytes: Int64, sourceBytes: Int64, outputBytes: Int64,
        scratchBytes: Int64, safetyMarginBytes: Int64 = 5_000_000_000
    ) {
        self.freeDiskBytes = freeDiskBytes; self.sourceBytes = sourceBytes
        self.outputBytes = outputBytes; self.scratchBytes = scratchBytes
        self.safetyMarginBytes = safetyMarginBytes
    }

    public static func forTrack(
        _ track: GlimmerConversionTrack, freeDiskBytes: Int64,
        sourceAlreadyPresent: Bool = false, safetyMarginBytes: Int64 = 5_000_000_000
    ) -> GlimmerDiskBudget {
        let noDownload = track.isNativeGGUF && sourceAlreadyPresent
        return GlimmerDiskBudget(
            freeDiskBytes: freeDiskBytes,
            sourceBytes: sourceAlreadyPresent ? 0 : track.defaultSourceDiskBytes,
            outputBytes: noDownload ? 0 : track.estimatedOutputBytes,
            scratchBytes: noDownload ? 0 : track.defaultScratchDiskBytes,
            safetyMarginBytes: safetyMarginBytes
        )
    }

    public var hasNegativeInput: Bool {
        [freeDiskBytes, sourceBytes, outputBytes, scratchBytes, safetyMarginBytes].contains { $0 < 0 }
    }

    public var requiredBytes: Int64 {
        hasNegativeInput ? 0 : saturatingSum([sourceBytes, outputBytes, scratchBytes]).value
    }

    public var requiredWithMarginBytes: Int64 {
        hasNegativeInput ? 0 : saturatingSum([sourceBytes, outputBytes, scratchBytes, safetyMarginBytes]).value
    }

    public var passed: Bool {
        guard !hasNegativeInput else { return false }
        let total = saturatingSum([sourceBytes, outputBytes, scratchBytes, safetyMarginBytes])
        return !total.overflowed && freeDiskBytes >= total.value
    }

    public var deficitBytes: Int64 {
        guard !hasNegativeInput else { return 0 }
        let total = saturatingSum([sourceBytes, outputBytes, scratchBytes, safetyMarginBytes])
        if total.overflowed { return .max }
        return freeDiskBytes >= total.value ? 0 : total.value - freeDiskBytes
    }
}

public struct GlimmerRuntimeMemoryOptions: Sendable, Codable, Equatable {
    public var includeDFlash2, offloadEmbedTokensToCPU: Bool
    public var kvAndScratchBytes, dflash2DrafterBytes: Int64
    public var embedTokensBytesOverride: Int64?

    public init(
        includeDFlash2: Bool = true, offloadEmbedTokensToCPU: Bool = false,
        kvAndScratchBytes: Int64 = 600_000_000,
        dflash2DrafterBytes: Int64 = GlimmerBackboneSpec.dflash2DrafterBytes,
        embedTokensBytesOverride: Int64? = nil
    ) {
        self.includeDFlash2 = includeDFlash2; self.offloadEmbedTokensToCPU = offloadEmbedTokensToCPU
        self.kvAndScratchBytes = kvAndScratchBytes; self.dflash2DrafterBytes = dflash2DrafterBytes
        self.embedTokensBytesOverride = embedTokensBytesOverride
    }
}

public enum GlimmerMemoryPressureStatus: String, Sendable, Codable, Equatable {
    case clean
    case pressureWarning = "pressure_warning"
    case exceedsWorkingSet = "exceeds_working_set"
}

public enum GlimmerPreflightIssue: String, Sendable, Codable, Equatable, Hashable {
    case invalidNegativeBytes = "invalid_negative_bytes"
    case invalidBandwidth = "invalid_bandwidth"
    case invalidStreamedBytes = "invalid_streamed_bytes"
    case insufficientDiskSpace = "insufficient_disk_space"
    case exceedsMetalWorkingSet = "exceeds_metal_working_set"
    case metalPressureWarning = "metal_pressure_warning"

    public var isBlocking: Bool {
        switch self {
        case .metalPressureWarning: false
        case .invalidNegativeBytes, .invalidBandwidth, .invalidStreamedBytes,
             .insufficientDiskSpace, .exceedsMetalWorkingSet: true
        }
    }
}

public struct GlimmerMemoryFootprint: Sendable, Codable, Equatable {
    public let activeWeightsGPUBytes, dflash2GPUBytes, kvAndScratchBytes, offloadedEmbedBytes, residentGPUBytes: Int64
    public let status: GlimmerMemoryPressureStatus

    public init(
        activeWeightsGPUBytes: Int64, dflash2GPUBytes: Int64, kvAndScratchBytes: Int64,
        offloadedEmbedBytes: Int64, residentGPUBytes: Int64, status: GlimmerMemoryPressureStatus
    ) {
        self.activeWeightsGPUBytes = activeWeightsGPUBytes; self.dflash2GPUBytes = dflash2GPUBytes
        self.kvAndScratchBytes = kvAndScratchBytes; self.offloadedEmbedBytes = offloadedEmbedBytes
        self.residentGPUBytes = residentGPUBytes; self.status = status
    }

    public var fitsWorkingSet: Bool { status != .exceedsWorkingSet }
    public var hasPressureWarning: Bool { status != .clean }
}

public struct GlimmerDiskAndMemoryPreflight: Sendable, Equatable, Codable {
    public let track: GlimmerConversionTrack
    public let hardware: GlimmerHardwareProfile
    public let disk: GlimmerDiskBudget
    public let memory: GlimmerMemoryFootprint
    public let streamedWeightBytes: Int64
    public let issues: [GlimmerPreflightIssue]

    public init(
        track: GlimmerConversionTrack, hardware: GlimmerHardwareProfile, disk: GlimmerDiskBudget,
        memory: GlimmerMemoryFootprint, streamedWeightBytes: Int64, issues: [GlimmerPreflightIssue]
    ) {
        self.track = track; self.hardware = hardware; self.disk = disk
        self.memory = memory; self.streamedWeightBytes = streamedWeightBytes; self.issues = issues
    }

    public var canProceed: Bool { issues.allSatisfy { !$0.isBlocking } }
    public var isClean: Bool { canProceed && memory.status == .clean }
    public var pressureWarning: Bool { memory.hasPressureWarning }

    public var workingSetHeadroomBytes: Int64 {
        let (diff, ov) = hardware.metalWorkingSetLimitBytes.subtractingReportingOverflow(memory.residentGPUBytes)
        return ov ? .min : diff
    }

    public var memoryOnlyDecodeCeilingTokPerSec: Double {
        let bw = hardware.memoryBandwidthBytesPerSecond
        guard bw.isFinite, bw > 0, streamedWeightBytes > 0 else { return 0 }
        return bw / Double(streamedWeightBytes)
    }
}

extension GlimmerDiskAndMemoryPreflight {
    public static func evaluate(
        track: GlimmerConversionTrack, disk: GlimmerDiskBudget,
        memory: GlimmerRuntimeMemoryOptions = GlimmerRuntimeMemoryOptions(),
        hardware: GlimmerHardwareProfile = .apple9M4Pro24GB,
        streamedWeightBytesOverride: Int64? = nil
    ) -> GlimmerDiskAndMemoryPreflight {
        var issues: [GlimmerPreflightIssue] = []
        if disk.hasNegativeInput { issues.append(.invalidNegativeBytes) } else if !disk.passed { issues.append(.insufficientDiskSpace) }
        let streamedBytes = streamedWeightBytesOverride ?? track.streamedWeightBytes
        let footprint = evaluateMemory(track: track, streamedBytes: streamedBytes, options: memory, hardware: hardware, issues: &issues)
        if !hardware.memoryBandwidthBytesPerSecond.isFinite || hardware.memoryBandwidthBytesPerSecond <= 0 { issues.append(.invalidBandwidth) }
        if streamedBytes <= 0 { issues.append(.invalidStreamedBytes) }
        return GlimmerDiskAndMemoryPreflight(
            track: track, hardware: hardware, disk: disk, memory: footprint,
            streamedWeightBytes: streamedBytes, issues: deduplicated(issues)
        )
    }

    private static func evaluateMemory(
        track: GlimmerConversionTrack, streamedBytes: Int64, options: GlimmerRuntimeMemoryOptions,
        hardware: GlimmerHardwareProfile, issues: inout [GlimmerPreflightIssue]
    ) -> GlimmerMemoryFootprint {
        let embedBytes = options.embedTokensBytesOverride ?? track.embedTokensBytes
        let values = [
            streamedBytes, options.kvAndScratchBytes, options.dflash2DrafterBytes,
            embedBytes, hardware.metalWorkingSetLimitBytes, hardware.pressureWarningBytes,
        ]
        if values.contains(where: { $0 < 0 }) {
            issues.append(.invalidNegativeBytes)
            return GlimmerMemoryFootprint(
                activeWeightsGPUBytes: 0, dflash2GPUBytes: 0, kvAndScratchBytes: 0,
                offloadedEmbedBytes: 0, residentGPUBytes: 0, status: .exceedsWorkingSet
            )
        }
        let offloaded = options.offloadEmbedTokensToCPU ? embedBytes : 0
        let activeWeights = saturatingSum([streamedBytes, embedBytes - offloaded])
        let drafterBytes: Int64 = options.includeDFlash2 ? options.dflash2DrafterBytes : 0
        let resident = saturatingSum([activeWeights.value, drafterBytes, options.kvAndScratchBytes])
        let status: GlimmerMemoryPressureStatus
        if activeWeights.overflowed || resident.overflowed || resident.value > hardware.metalWorkingSetLimitBytes {
            issues.append(.exceedsMetalWorkingSet); status = .exceedsWorkingSet
        } else if resident.value > hardware.pressureWarningBytes {
            issues.append(.metalPressureWarning); status = .pressureWarning
        } else {
            status = .clean
        }
        return GlimmerMemoryFootprint(
            activeWeightsGPUBytes: activeWeights.value, dflash2GPUBytes: drafterBytes,
            kvAndScratchBytes: options.kvAndScratchBytes, offloadedEmbedBytes: offloaded,
            residentGPUBytes: resident.value, status: status
        )
    }
}

public struct GlimmerPerplexityCheck: Sendable, Codable, Equatable {
    public let baselinePPL, candidatePPL: Double

    public init(baselinePPL: Double, candidatePPL: Double) {
        self.baselinePPL = baselinePPL; self.candidatePPL = candidatePPL
    }

    public var relativeDeltaFraction: Double {
        guard baselinePPL.isFinite, candidatePPL.isFinite, baselinePPL > 0, candidatePPL > 0 else { return .nan }
        return (candidatePPL - baselinePPL) / baselinePPL
    }

    public func passes(for track: GlimmerConversionTrack) -> Bool {
        let delta = relativeDeltaFraction
        return delta.isFinite && delta <= track.maxAllowedPPLDeltaFraction + 1e-12
    }
}

public struct Gemma4NonRegressionEvidence: Sendable, Codable, Equatable {
    public static let minimumParameterBillions: Double = 12.0
    public static let defaultRatioFloor: Double = 0.98
    public let modelId: String
    public let parameterBillions, decodeRatioVsMain, prefillRatioVsMain: Double
    public let nonFiniteCount: Int
    public let silentFallback: Bool

    public init(
        modelId: String, parameterBillions: Double, decodeRatioVsMain: Double,
        prefillRatioVsMain: Double, nonFiniteCount: Int = 0, silentFallback: Bool = false
    ) {
        self.modelId = modelId; self.parameterBillions = parameterBillions
        self.decodeRatioVsMain = decodeRatioVsMain; self.prefillRatioVsMain = prefillRatioVsMain
        self.nonFiniteCount = nonFiniteCount; self.silentFallback = silentFallback
    }

    public var identifiesGemma4: Bool {
        guard let name = modelId.split(separator: "/", omittingEmptySubsequences: false).last else { return false }
        let parts = name.lowercased().split { !$0.isLetter && !$0.isNumber }
        return parts.contains("gemma4") || zip(parts, parts.dropFirst()).contains { $0 == "gemma" && $1 == "4" }
    }

    public func meetsSpeedFloor(_ floor: Double) -> Bool {
        decodeRatioVsMain.isFinite && prefillRatioVsMain.isFinite
            && decodeRatioVsMain + 1e-12 >= floor && prefillRatioVsMain + 1e-12 >= floor
    }
}

public struct GlimmerEngineComparisonInput: Sendable, Codable, Equatable {
    public let competitor: GlimmerBenchmarkEngine
    public let rounds: [GlimmerPairedABRound]
    public init(competitor: GlimmerBenchmarkEngine, rounds: [GlimmerPairedABRound]) {
        self.competitor = competitor; self.rounds = rounds
    }
}

public enum GlimmerVerdictFailureReason: Sendable, Codable, Equatable, Hashable {
    case missingCompetitorEngine(GlimmerBenchmarkEngine), duplicateCompetitorEngine(GlimmerBenchmarkEngine)
    case invalidCompetitorSelfComparison, invalidBootstrapConfig
    case insufficientPairedRounds(GlimmerBenchmarkEngine), notInterleaved(GlimmerBenchmarkEngine)
    case invalidTelemetrySeparation(GlimmerBenchmarkEngine), decodeCILowerBoundNotAboveOne(GlimmerBenchmarkEngine)
    case prefillRatioBelowFloor(GlimmerBenchmarkEngine), nonFiniteDetected(GlimmerBenchmarkEngine)
    case silentFallbackDetected(GlimmerBenchmarkEngine)
    case perplexityDeltaExceeded, missingGemma4NonRegression, invalidGemma4Model
    case gemma4BelowMinimumSize, gemma4PerformanceRegression, gemma4NonFiniteDetected, gemma4SilentFallbackDetected
}

public struct GlimmerEngineComparisonVerdict: Sendable, Codable, Equatable {
    public let competitor: GlimmerBenchmarkEngine
    public let decodeRatioCI: GlimmerBootstrapRatioCI?
    public let prefillRatio, ttftRatio: Double
    public let failureReasons: [GlimmerVerdictFailureReason]

    public init(
        competitor: GlimmerBenchmarkEngine, decodeRatioCI: GlimmerBootstrapRatioCI?,
        prefillRatio: Double, ttftRatio: Double, failureReasons: [GlimmerVerdictFailureReason]
    ) {
        self.competitor = competitor; self.decodeRatioCI = decodeRatioCI
        self.prefillRatio = prefillRatio; self.ttftRatio = ttftRatio; self.failureReasons = failureReasons
    }

    public var passed: Bool { failureReasons.isEmpty }
}

public struct GlimmerFourEngineGateConfig: Sendable, Codable, Equatable {
    public var minimumPairedRounds, bootstrapDraws: Int
    public var prefillRatioFloor, gemma4RatioFloor: Double
    public var bootstrapSeed: UInt64

    public init(
        minimumPairedRounds: Int = 2, prefillRatioFloor: Double = 0.98,
        bootstrapDraws: Int = 2_000, bootstrapSeed: UInt64 = 42,
        gemma4RatioFloor: Double = Gemma4NonRegressionEvidence.defaultRatioFloor
    ) {
        self.minimumPairedRounds = minimumPairedRounds; self.prefillRatioFloor = prefillRatioFloor
        self.bootstrapDraws = bootstrapDraws; self.bootstrapSeed = bootstrapSeed; self.gemma4RatioFloor = gemma4RatioFloor
    }

    public var isValid: Bool {
        minimumPairedRounds >= 2 && (100 ... 20_000).contains(bootstrapDraws)
            && prefillRatioFloor.isFinite && prefillRatioFloor > 0
            && gemma4RatioFloor.isFinite && gemma4RatioFloor > 0
    }
}

public struct GlimmerFourEngineVerdict: Sendable, Equatable, Codable {
    public let track: GlimmerConversionTrack
    public let comparisons: [GlimmerEngineComparisonVerdict]
    public let perplexity: GlimmerPerplexityCheck
    public let gemma4NonRegression: Gemma4NonRegressionEvidence?
    public let failureReasons: [GlimmerVerdictFailureReason]

    public init(
        track: GlimmerConversionTrack, comparisons: [GlimmerEngineComparisonVerdict],
        perplexity: GlimmerPerplexityCheck, gemma4NonRegression: Gemma4NonRegressionEvidence?,
        failureReasons: [GlimmerVerdictFailureReason]
    ) {
        self.track = track; self.comparisons = comparisons; self.perplexity = perplexity
        self.gemma4NonRegression = gemma4NonRegression; self.failureReasons = failureReasons
    }

    public var passed: Bool { failureReasons.isEmpty }
}

extension GlimmerFourEngineVerdict {
    public static func evaluate(
        track: GlimmerConversionTrack, comparisons: [GlimmerEngineComparisonInput],
        perplexity: GlimmerPerplexityCheck, gemma4NonRegression: Gemma4NonRegressionEvidence?,
        config: GlimmerFourEngineGateConfig = GlimmerFourEngineGateConfig()
    ) -> GlimmerFourEngineVerdict {
        var failures: [GlimmerVerdictFailureReason] = config.isValid ? [] : [.invalidBootstrapConfig]
        var seen: Set<GlimmerBenchmarkEngine> = []
        var verdicts: [GlimmerEngineComparisonVerdict] = []
        for entry in comparisons {
            if entry.competitor == .basalt { failures.append(.invalidCompetitorSelfComparison); continue }
            if !seen.insert(entry.competitor).inserted { failures.append(.duplicateCompetitorEngine(entry.competitor)); continue }
            let verdict = evaluateComparison(entry, config: config)
            verdicts.append(verdict)
            failures.append(contentsOf: verdict.failureReasons)
        }
        for required in GlimmerBenchmarkEngine.requiredCompetitors where !seen.contains(required) {
            failures.append(.missingCompetitorEngine(required))
        }
        if !perplexity.passes(for: track) { failures.append(.perplexityDeltaExceeded) }
        failures.append(contentsOf: evaluateGemma4(gemma4NonRegression, config: config))
        return GlimmerFourEngineVerdict(
            track: track, comparisons: verdicts, perplexity: perplexity,
            gemma4NonRegression: gemma4NonRegression, failureReasons: deduplicated(failures)
        )
    }

    private static func evaluateComparison(
        _ entry: GlimmerEngineComparisonInput, config: GlimmerFourEngineGateConfig
    ) -> GlimmerEngineComparisonVerdict {
        let engine = entry.competitor
        var reasons = checkRoundIntegrity(entry, config: config)
        let telemetryOK = !entry.rounds.isEmpty && entry.rounds.allSatisfy {
            $0.basalt.hasValidTelemetrySeparation && $0.competitor.hasValidTelemetrySeparation
        }
        if !telemetryOK {
            reasons.append(.invalidTelemetrySeparation(engine))
            return GlimmerEngineComparisonVerdict(
                competitor: engine, decodeRatioCI: nil, prefillRatio: 0, ttftRatio: 0, failureReasons: deduplicated(reasons)
            )
        }
        let decodeRatios = entry.rounds.map { $0.basalt.decodeTokPerSec / $0.competitor.decodeTokPerSec }
        let prefillRatio = geometricMean(entry.rounds.map { $0.basalt.prefillTokPerSec / $0.competitor.prefillTokPerSec })
        let ttftRatio = geometricMean(entry.rounds.map { $0.basalt.ttftMs / $0.competitor.ttftMs })
        if ttftRatio <= 0 { reasons.append(.invalidTelemetrySeparation(engine)) }
        let ci = GlimmerBootstrapRatioCI.pairedRatioCI(ratios: decodeRatios, draws: config.bootstrapDraws, seed: config.bootstrapSeed)
        if let ci {
            if !ci.strictlyExceedsUnity { reasons.append(.decodeCILowerBoundNotAboveOne(engine)) }
        } else if config.isValid {
            reasons.append(.decodeCILowerBoundNotAboveOne(engine))
        }
        if !prefillRatio.isFinite || prefillRatio + 1e-12 < config.prefillRatioFloor { reasons.append(.prefillRatioBelowFloor(engine)) }
        return GlimmerEngineComparisonVerdict(
            competitor: engine, decodeRatioCI: ci, prefillRatio: prefillRatio, ttftRatio: ttftRatio, failureReasons: deduplicated(reasons)
        )
    }

    private static func checkRoundIntegrity(
        _ entry: GlimmerEngineComparisonInput, config: GlimmerFourEngineGateConfig
    ) -> [GlimmerVerdictFailureReason] {
        let engine = entry.competitor
        var reasons: [GlimmerVerdictFailureReason] = []
        if entry.rounds.count < max(2, config.minimumPairedRounds) { reasons.append(.insufficientPairedRounds(engine)) }
        let rounds = entry.rounds.sorted { $0.roundIndex < $1.roundIndex }
        let interleaved = zip(rounds, rounds.dropFirst()).allSatisfy {
            $0.roundIndex < $1.roundIndex && $0.order != $1.order
        }
        if rounds.count < 2 || (rounds.first?.roundIndex ?? -1) < 0 || !interleaved {
            reasons.append(.notInterleaved(engine))
        }
        if entry.rounds.contains(where: { $0.basalt.nonFiniteCount > 0 || $0.competitor.nonFiniteCount > 0 }) {
            reasons.append(.nonFiniteDetected(engine))
        }
        if entry.rounds.contains(where: { $0.basalt.silentFallback || $0.competitor.silentFallback }) {
            reasons.append(.silentFallbackDetected(engine))
        }
        return reasons
    }

    private static func evaluateGemma4(
        _ evidence: Gemma4NonRegressionEvidence?, config: GlimmerFourEngineGateConfig
    ) -> [GlimmerVerdictFailureReason] {
        guard let evidence else { return [.missingGemma4NonRegression] }
        var reasons: [GlimmerVerdictFailureReason] = []
        if !evidence.identifiesGemma4 { reasons.append(.invalidGemma4Model) }
        if !evidence.parameterBillions.isFinite || evidence.parameterBillions < Gemma4NonRegressionEvidence.minimumParameterBillions {
            reasons.append(.gemma4BelowMinimumSize)
        }
        if !evidence.meetsSpeedFloor(config.gemma4RatioFloor) { reasons.append(.gemma4PerformanceRegression) }
        if evidence.nonFiniteCount != 0 { reasons.append(.gemma4NonFiniteDetected) }
        if evidence.silentFallback { reasons.append(.gemma4SilentFallbackDetected) }
        return reasons
    }

    private static func geometricMean(_ values: [Double]) -> Double {
        guard !values.isEmpty, values.allSatisfy({ $0.isFinite && $0 > 0 }) else { return 0 }
        let mean = Foundation.exp(values.reduce(0.0) { $0 + Foundation.log($1) } / Double(values.count))
        return mean.isFinite ? mean : 0
    }
}
