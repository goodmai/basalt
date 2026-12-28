import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct PHOTONSCBRuntimeTelemetry: Sendable, Codable, Equatable {
    public struct DecodeCounts: Sendable, Codable, Equatable {
        public let totalSteps: Int
        public let clampedSteps: Int
        public let unclampedSteps: Int
        public let requestsCompleted: Int
        public let period4LoopDetections: Int

        public init(
            totalSteps: Int = 0,
            clampedSteps: Int = 0,
            unclampedSteps: Int = 0,
            requestsCompleted: Int = 0,
            period4LoopDetections: Int = 0
        ) {
            self.totalSteps = totalSteps
            self.clampedSteps = clampedSteps
            self.unclampedSteps = unclampedSteps
            self.requestsCompleted = requestsCompleted
            self.period4LoopDetections = period4LoopDetections
        }
    }

    public struct LiveLag4: Sendable, Codable, Equatable {
        public let tokenCount: Int
        public let seqRep3: Double
        public let period4MatchCount: Int
        public let period4MatchRate: Double
        public let periodChunkMatchRate: Double
        public let hasPeriod4Loop: Bool

        public init(
            tokenCount: Int = 0,
            seqRep3: Double = 0.0,
            period4MatchCount: Int = 0,
            period4MatchRate: Double = 0.0,
            periodChunkMatchRate: Double = 0.0,
            hasPeriod4Loop: Bool = false
        ) {
            self.tokenCount = tokenCount
            self.seqRep3 = seqRep3
            self.period4MatchCount = period4MatchCount
            self.period4MatchRate = period4MatchRate
            self.periodChunkMatchRate = periodChunkMatchRate
            self.hasPeriod4Loop = hasPeriod4Loop
        }
    }

    public struct Peaks: Sendable, Codable, Equatable {
        public let maxPeriod4MatchRate: Double
        public let maxSeqRep3: Double

        public init(maxPeriod4MatchRate: Double = 0.0, maxSeqRep3: Double = 0.0) {
            self.maxPeriod4MatchRate = maxPeriod4MatchRate
            self.maxSeqRep3 = maxSeqRep3
        }
    }

    public let visibilityMode: PHOTONSCBKeyVisibilityMode
    public let counts: DecodeCounts
    public let live: LiveLag4
    public let peaks: Peaks
    public let lastRequestDiagnostics: PHOTONRepetitionDiagnostics?
    public let lastAttentionMass: PHOTONSCBAttentionMassReport?

    public init(
        visibilityMode: PHOTONSCBKeyVisibilityMode = .unrestrictedStock,
        counts: DecodeCounts = DecodeCounts(),
        live: LiveLag4 = LiveLag4(),
        peaks: Peaks = Peaks(),
        lastRequestDiagnostics: PHOTONRepetitionDiagnostics? = nil,
        lastAttentionMass: PHOTONSCBAttentionMassReport? = nil
    ) {
        self.visibilityMode = visibilityMode
        self.counts = counts
        self.live = live
        self.peaks = peaks
        self.lastRequestDiagnostics = lastRequestDiagnostics
        self.lastAttentionMass = lastAttentionMass
    }

    public var totalDecodeSteps: Int { counts.totalSteps }
    public var clampedDecodeSteps: Int { counts.clampedSteps }
    public var unclampedDecodeSteps: Int { counts.unclampedSteps }
    public var requestsCompleted: Int { counts.requestsCompleted }
    public var period4LoopDetections: Int { counts.period4LoopDetections }
    public var liveTokenCount: Int { live.tokenCount }
    public var liveSeqRep3: Double { live.seqRep3 }
    public var livePeriod4MatchCount: Int { live.period4MatchCount }
    public var livePeriod4MatchRate: Double { live.period4MatchRate }
    public var livePeriodChunkMatchRate: Double { live.periodChunkMatchRate }
    public var liveHasPeriod4Loop: Bool { live.hasPeriod4Loop }
    public var maxObservedPeriod4MatchRate: Double { peaks.maxPeriod4MatchRate }
    public var maxObservedSeqRep3: Double { peaks.maxSeqRep3 }

    public var clampHitRate: Double {
        guard counts.totalSteps > 0 else { return 0.0 }
        let bounded = Swift.max(0, Swift.min(counts.clampedSteps, counts.totalSteps))
        return Double(bounded) / Double(counts.totalSteps)
    }

    public var isLoopCollapseRisk: Bool {
        live.hasPeriod4Loop || (lastAttentionMass?.isLoopCollapseRisk ?? false)
    }
}

package struct PHOTONSCBLag4Monitor: Sendable, Equatable {
    private struct Trigram: Hashable, Sendable {
        let first: Int
        let second: Int
        let third: Int
    }

    package let chunkStride: Int
    package private(set) var recordedTokens: [Int] = []
    package private(set) var totalTrigrams = 0
    package private(set) var lagHistogram: [Int: Int] = [:]
    package private(set) var hasTruePeriod4Run = false
    private var lastSeen: [Trigram: Int] = [:]
    private var period4Run = 0

    package init(chunkStride: Int = 4) {
        self.chunkStride = Swift.max(1, chunkStride)
    }

    package var tokenCount: Int { recordedTokens.count }
    package var uniqueTrigrams: Int { lastSeen.count }
    package var repeatedTrigrams: Int { Swift.max(0, totalTrigrams - uniqueTrigrams) }
    package var seqRep3: Double { totalTrigrams > 0 ? 1.0 - (Double(uniqueTrigrams) / Double(totalTrigrams)) : 0.0 }
    package var period4MatchCount: Int { lagHistogram[4, default: 0] }
    package var periodChunkMatchCount: Int { lagHistogram[chunkStride, default: 0] }
    package var period4MatchRate: Double { totalTrigrams > 0 ? Double(period4MatchCount) / Double(totalTrigrams) : 0.0 }
    package var periodChunkMatchRate: Double { totalTrigrams > 0 ? Double(periodChunkMatchCount) / Double(totalTrigrams) : 0.0 }

    package func hasPeriod4Loop(minMatches: Int = 2) -> Bool {
        hasTruePeriod4Run && period4MatchCount >= Swift.max(1, minMatches)
    }

    package mutating func record(token: Int) {
        let index = recordedTokens.count
        recordedTokens.append(token)
        if index >= 2 {
            let offset = index - 2
            let trigram = Trigram(first: recordedTokens[index - 2], second: recordedTokens[index - 1], third: token)
            if let previous = lastSeen.updateValue(offset, forKey: trigram) {
                lagHistogram[offset - previous, default: 0] += 1
            }
            totalTrigrams += 1
        }
        if index >= 4 {
            period4Run = token == recordedTokens[index - 4] ? period4Run + 1 : 0
            if period4Run >= 8 && (token != recordedTokens[index - 2] || recordedTokens[index - 1] != recordedTokens[index - 3]) {
                hasTruePeriod4Run = true
            }
        }
    }

    package mutating func rewind(toTokenCount count: Int) {
        let clamped = Swift.max(0, Swift.min(count, recordedTokens.count))
        guard clamped < recordedTokens.count else { return }
        let kept = Array(recordedTokens.prefix(clamped))
        self = PHOTONSCBLag4Monitor(chunkStride: chunkStride)
        for token in kept { record(token: token) }
    }

    package func liveSnapshot() -> PHOTONSCBRuntimeTelemetry.LiveLag4 {
        PHOTONSCBRuntimeTelemetry.LiveLag4(
            tokenCount: tokenCount,
            seqRep3: seqRep3,
            period4MatchCount: period4MatchCount,
            period4MatchRate: period4MatchRate,
            periodChunkMatchRate: periodChunkMatchRate,
            hasPeriod4Loop: hasPeriod4Loop()
        )
    }

    package func diagnostics(scbAttentionMass: PHOTONSCBAttentionMassReport? = nil) -> PHOTONRepetitionDiagnostics {
        PHOTONRepetitionDiagnostics.analyze(
            tokens: recordedTokens,
            chunkStride: chunkStride,
            scbAttentionMass: scbAttentionMass
        )
    }
}

package struct PHOTONSCBCachePolicyState: Sendable, Equatable {
    package var promptLength: Int?
    package var visibilityMode: PHOTONSCBKeyVisibilityMode?
    package var lag4Monitor: PHOTONSCBLag4Monitor?
    package var lastAttentionMass: PHOTONSCBAttentionMassReport?
    package var didCountLoopForRequest = false

    package init() {}

    package var observedLagMetric: Double {
        let lag4 = lag4Monitor?.period4MatchRate ?? 0.0
        let lagChunk = lag4Monitor?.periodChunkMatchRate ?? 0.0
        let mass = lastAttentionMass?.generatedKeyMassRatio ?? 0.0
        guard lag4.isFinite, lagChunk.isFinite, mass.isFinite else { return .nan }
        return Swift.max(Swift.max(lag4, lagChunk), mass)
    }

    package mutating func clampForTrim(to targetOffset: Int) {
        let clampedTarget = Swift.max(0, targetOffset)
        if let promptLen = promptLength, promptLen > clampedTarget {
            promptLength = clampedTarget
        }
        let generatedKept = Swift.max(0, clampedTarget - (promptLength ?? clampedTarget))
        lag4Monitor?.rewind(toTokenCount: generatedKept)
        if generatedKept == 0 {
            lastAttentionMass = nil
            didCountLoopForRequest = false
        }
    }

    package var isValidForRestore: Bool {
        if let promptLength, promptLength < 0 { return false }
        if case .adaptiveLoopClamped(let threshold) = visibilityMode {
            if !threshold.isFinite || !(0.0 ... 1.0).contains(threshold) { return false }
        }
        return true
    }
}

package struct PHOTONSCBRuntimeState: Sendable, Equatable {
    package var visibilityMode: PHOTONSCBKeyVisibilityMode = .unrestrictedStock
    package var totalDecodeSteps = 0
    package var clampedDecodeSteps = 0
    package var unclampedDecodeSteps = 0
    package var requestsCompleted = 0
    package var period4LoopDetections = 0
    package var live = PHOTONSCBRuntimeTelemetry.LiveLag4()
    package var maxObservedPeriod4MatchRate = 0.0
    package var maxObservedSeqRep3 = 0.0
    package var lastRequestDiagnostics: PHOTONRepetitionDiagnostics?
    package var lastAttentionMass: PHOTONSCBAttentionMassReport?

    package init() {}

    package mutating func recordDecodeStep(clamped: Bool, mode: PHOTONSCBKeyVisibilityMode) {
        visibilityMode = mode
        if totalDecodeSteps < Int.max { totalDecodeSteps += 1 }
        if clamped {
            if clampedDecodeSteps < Int.max { clampedDecodeSteps += 1 }
        } else {
            if unclampedDecodeSteps < Int.max { unclampedDecodeSteps += 1 }
        }
    }

    package mutating func recordLive(
        _ snapshot: PHOTONSCBRuntimeTelemetry.LiveLag4,
        mode: PHOTONSCBKeyVisibilityMode,
        attentionMass: PHOTONSCBAttentionMassReport?,
        newlyDetectedLoop: Bool
    ) {
        visibilityMode = mode
        live = snapshot
        if snapshot.period4MatchRate.isFinite {
            maxObservedPeriod4MatchRate = Swift.max(maxObservedPeriod4MatchRate, snapshot.period4MatchRate)
        }
        if snapshot.seqRep3.isFinite {
            maxObservedSeqRep3 = Swift.max(maxObservedSeqRep3, snapshot.seqRep3)
        }
        if newlyDetectedLoop {
            period4LoopDetections += 1
        }
        if let attentionMass {
            lastAttentionMass = attentionMass
        }
    }

    package mutating func recordRequestCompletion(
        _ diagnostics: PHOTONRepetitionDiagnostics,
        mode: PHOTONSCBKeyVisibilityMode,
        attentionMass: PHOTONSCBAttentionMassReport?
    ) {
        visibilityMode = mode
        requestsCompleted += 1
        lastRequestDiagnostics = diagnostics
        if let attentionMass {
            lastAttentionMass = attentionMass
        }
    }

    package func snapshot(
        overrideMode: PHOTONSCBKeyVisibilityMode? = nil,
        liveDiagnostics: PHOTONRepetitionDiagnostics? = nil
    ) -> PHOTONSCBRuntimeTelemetry {
        PHOTONSCBRuntimeTelemetry(
            visibilityMode: overrideMode ?? visibilityMode,
            counts: .init(
                totalSteps: totalDecodeSteps,
                clampedSteps: clampedDecodeSteps,
                unclampedSteps: unclampedDecodeSteps,
                requestsCompleted: requestsCompleted,
                period4LoopDetections: period4LoopDetections
            ),
            live: live,
            peaks: .init(
                maxPeriod4MatchRate: maxObservedPeriod4MatchRate,
                maxSeqRep3: maxObservedSeqRep3
            ),
            lastRequestDiagnostics: liveDiagnostics ?? lastRequestDiagnostics,
            lastAttentionMass: lastAttentionMass
        )
    }
}

extension PHOTONModel {
    package func sanitizeCheckpointWeights(
        _ weights: [String: MLXArray],
        metadata _: [String: String]
    ) -> [String: MLXArray] {
        do {
            _ = try PHOTONSCBCheckpointValidator.validate(weights: weights, configuration: configuration)
            lastSCBValidationError = nil
            return weights
        } catch {
            lastSCBValidationError = error
            var poisoned = weights
            poisoned[PHOTONSCBCheckpointValidator.validationFailureSentinelKey] = MLXArray(Float.nan)
            return poisoned
        }
    }

    public func validateAndSanitizeWeights(
        _ weights: [String: MLXArray],
        metadata _: [String: String] = [:],
        path: String = PHOTONConfiguration.modelType
    ) throws(BasaltError) -> [String: MLXArray] {
        do {
            _ = try PHOTONSCBCheckpointValidator.validate(
                weights: weights,
                configuration: configuration,
                path: path
            )
            lastSCBValidationError = nil
            return weights
        } catch {
            lastSCBValidationError = error
            throw error
        }
    }

    public func applyValidatedWeights(
        _ weights: [String: MLXArray],
        metadata: [String: String] = [:],
        path: String = PHOTONConfiguration.modelType
    ) throws(BasaltError) {
        let sanitized = try validateAndSanitizeWeights(weights, metadata: metadata, path: path)
        do {
            try update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        } catch {
            let failure = BasaltError.weightsCorrupted(
                path: path,
                reason: "PHOTON weight update failed: \(error.localizedDescription)"
            )
            lastSCBValidationError = failure
            throw failure
        }
        invalidateCompiledTraces()
        _ = try PHOTONSCBCheckpointValidator.validateInstalledModule(in: self, path: path)
    }

    package func validatePreparedSCBState() throws(BasaltError) {
        if let priorError = lastSCBValidationError {
            throw priorError
        }
        _ = try PHOTONSCBCheckpointValidator.validateInstalledModule(in: self)
    }

    var requiresPHOTONIterator: Bool {
        decodeBoostRuntime?.options.requiresCustomIterator == true || needsSCBTokenFeedback(in: nil)
    }

    func needsSCBTokenFeedback(in cache: PHOTONLevelCache?) -> Bool {
        guard sparseCopyBypass != nil else { return false }
        let mode = cache?.scbPolicyState.visibilityMode ?? scbKeyVisibilityMode
        if case .adaptiveLoopClamped = mode { return true }
        return false
    }

    public func configureSCBKeyVisibilityMode(_ mode: PHOTONSCBKeyVisibilityMode) throws(BasaltError) {
        let validated = try mode.validated()
        scbKeyVisibilityMode = validated
        scbRuntimeState.visibilityMode = validated
        decodeBoostRuntime?.scbState.visibilityMode = validated
    }
}

extension PHOTONModel {
    public func markSparseCopyPromptBoundary(
        in caches: [KVCache],
        promptLength: Int? = nil,
        mode: PHOTONSCBKeyVisibilityMode? = nil
    ) throws(BasaltError) {
        guard let first = caches.first as? PHOTONLevelCache else { return }
        let resolvedLength = promptLength ?? first.offset
        guard resolvedLength >= 0 else {
            throw .modelConfigurationInvalid(
                path: "photon_scb_policy",
                reason: "SCB promptLength must be non-negative, got \(resolvedLength)"
            )
        }
        let resolvedMode = try (mode ?? scbKeyVisibilityMode).validated()
        configureSCBRequest(in: first, promptLength: resolvedLength, mode: resolvedMode)
    }

    package func configureSCBRequest(
        in levelCache: PHOTONLevelCache,
        promptLength: Int,
        mode: PHOTONSCBKeyVisibilityMode
    ) {
        let stride = Swift.max(1, configuration.chunkFactors.first ?? 4)
        levelCache.scbPolicyState.promptLength = Swift.max(0, promptLength)
        levelCache.scbPolicyState.visibilityMode = mode
        levelCache.scbPolicyState.lag4Monitor = PHOTONSCBLag4Monitor(chunkStride: stride)
        levelCache.scbPolicyState.lastAttentionMass = nil
        levelCache.scbPolicyState.didCountLoopForRequest = false
        scbRuntimeState.visibilityMode = mode
        decodeBoostRuntime?.scbState.visibilityMode = mode
    }

    package func resolvedSCBKeyBound(
        historyLength: Int,
        cache: PHOTONLevelCache?
    ) -> (upperBound: Int?, clamped: Bool, isDecodeStep: Bool, mode: PHOTONSCBKeyVisibilityMode) {
        let mode = cache?.scbPolicyState.visibilityMode ?? scbKeyVisibilityMode
        guard let rawPromptLength = cache?.scbPolicyState.promptLength else {
            return (nil, false, false, mode)
        }
        let promptLength = Swift.max(0, rawPromptLength)
        guard historyLength > promptLength else {
            return (nil, false, false, mode)
        }
        guard let spec = sparseCopyBypass?.spec else {
            return (nil, false, true, mode)
        }
        if mode == .unrestrictedStock {
            return (nil, false, true, mode)
        }
        let observedLag = cache?.scbPolicyState.observedLagMetric ?? 0.0
        let stride = Swift.max(1, configuration.chunkFactors.first ?? 4)
        do {
            let window = try PHOTONSCBKeyWindow.resolve(
                mode: mode,
                spec: spec,
                promptLength: promptLength,
                totalLength: historyLength,
                chunkStride: stride,
                observedLagMetric: observedLag
            )
            return (window.clampsToPrompt ? window.allowedKeyUpperBound : nil, window.clampsToPrompt, true, mode)
        } catch {
            let clamps = mode.clampsGeneratedKeys(observedLagMetric: observedLag)
            return (clamps ? promptLength : nil, clamps, true, mode)
        }
    }

    package func recordSCBDecodeStep(clamped: Bool, mode: PHOTONSCBKeyVisibilityMode) {
        scbRuntimeState.recordDecodeStep(clamped: clamped, mode: mode)
        decodeBoostRuntime?.scbState.recordDecodeStep(clamped: clamped, mode: mode)
    }

    public func recordDecodedSCBToken(
        _ token: Int,
        in caches: [KVCache]?,
        attentionMass: PHOTONSCBAttentionMassReport? = nil
    ) {
        guard let first = caches?.first as? PHOTONLevelCache else { return }
        let stride = Swift.max(1, configuration.chunkFactors.first ?? 4)
        if first.scbPolicyState.lag4Monitor == nil {
            first.scbPolicyState.lag4Monitor = PHOTONSCBLag4Monitor(chunkStride: stride)
        }
        first.scbPolicyState.lag4Monitor?.record(token: token)
        guard let liveSnap = first.scbPolicyState.lag4Monitor?.liveSnapshot() else { return }
        let newlyDetected = liveSnap.hasPeriod4Loop && !first.scbPolicyState.didCountLoopForRequest
        if newlyDetected {
            first.scbPolicyState.didCountLoopForRequest = true
        }
        if let attentionMass {
            first.scbPolicyState.lastAttentionMass = attentionMass
        }
        let mode = first.scbPolicyState.visibilityMode ?? scbKeyVisibilityMode
        scbRuntimeState.recordLive(liveSnap, mode: mode, attentionMass: attentionMass, newlyDetectedLoop: newlyDetected)
        decodeBoostRuntime?.scbState.recordLive(
            liveSnap, mode: mode, attentionMass: attentionMass, newlyDetectedLoop: newlyDetected
        )
    }

    public func recordDecodedSCBTokens(
        _ tokens: [Int],
        in caches: [KVCache]?,
        attentionMass: PHOTONSCBAttentionMassReport? = nil
    ) {
        for (idx, token) in tokens.enumerated() {
            let mass = idx + 1 == tokens.count ? attentionMass : nil
            recordDecodedSCBToken(token, in: caches, attentionMass: mass)
        }
    }

    @discardableResult
    public func finishSCBRequestDiagnostics(
        in caches: [KVCache]?,
        attentionMass: PHOTONSCBAttentionMassReport? = nil
    ) -> PHOTONRepetitionDiagnostics? {
        guard let first = caches?.first as? PHOTONLevelCache,
              let monitor = first.scbPolicyState.lag4Monitor
        else { return nil }
        let resolvedMass = attentionMass ?? first.scbPolicyState.lastAttentionMass
        if let attentionMass {
            first.scbPolicyState.lastAttentionMass = attentionMass
        }
        let mode = first.scbPolicyState.visibilityMode ?? scbKeyVisibilityMode
        let report = monitor.diagnostics(scbAttentionMass: resolvedMass)
        scbRuntimeState.recordRequestCompletion(report, mode: mode, attentionMass: resolvedMass)
        decodeBoostRuntime?.scbState.recordRequestCompletion(report, mode: mode, attentionMass: resolvedMass)
        return report
    }

    public func scbTelemetrySnapshot(activeCaches: [KVCache]? = nil) -> PHOTONSCBRuntimeTelemetry {
        let first = activeCaches?.first as? PHOTONLevelCache
        let liveDiag = first?.scbPolicyState.lag4Monitor?.diagnostics(
            scbAttentionMass: first?.scbPolicyState.lastAttentionMass
        )
        return scbRuntimeState.snapshot(
            overrideMode: first?.scbPolicyState.visibilityMode ?? scbKeyVisibilityMode,
            liveDiagnostics: liveDiag
        )
    }
}
