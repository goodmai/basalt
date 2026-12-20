import BasaltCore
import MLX
import MLXLMCommon

extension PHOTONSpeculativeDecodeCore {
    package static func derivedStochasticSeed(baseSeed: UInt64, emittedOffset: Int) -> UInt64 {
        let step = UInt64(truncatingIfNeeded: max(0, emittedOffset))
        guard step > 0 else { return baseSeed }
        var mixer = SplitMix64(seed: baseSeed ^ (step &* 0x9E37_79B9_7F4A_7C15))
        return mixer.next()
    }

    package static func advanceVerificationMode(
        _ mode: HybridTreeVerificationMode,
        emittedOffset: Int
    ) -> HybridTreeVerificationMode {
        let clampedOffset = max(0, emittedOffset)
        switch mode {
        case .greedy:
            return .greedy
        case .stochastic(let temperature, let seed, let draftProbs):
            return .stochastic(
                temperature: temperature,
                seed: derivedStochasticSeed(baseSeed: seed, emittedOffset: clampedOffset),
                draftProbs: draftProbs
            )
        case .stochasticChildProbs(let temperature, let seed, let childDraftProbs):
            return .stochasticChildProbs(
                temperature: temperature,
                seed: derivedStochasticSeed(baseSeed: seed, emittedOffset: clampedOffset),
                childDraftProbs: childDraftProbs
            )
        case .philoxStochastic(let temperature, let seed, let basePosition):
            return .philoxStochastic(
                temperature: temperature,
                seed: seed,
                basePosition: basePosition &+ UInt32(truncatingIfNeeded: clampedOffset)
            )
        }
    }
}

extension PHOTONSpeculativeDrafter {
    func validateRoundMode(_ mode: HybridTreeVerificationMode, hasDrafts: Bool) throws(BasaltError) {
        if hasDrafts {
            try HybridTreeVerifier.validateVerificationMode(mode)
        } else {
            try HybridTreeVerifier.validateSingleTokenMode(mode)
        }
    }

    func sampleSessionToken(
        logits: MLXArray,
        emittedOffset: Int,
        mode: HybridTreeVerificationMode
    ) throws(BasaltError) -> Int {
        let resolvedMode = PHOTONSpeculativeDecodeCore.advanceVerificationMode(mode, emittedOffset: emittedOffset)
        return try HybridTreeVerifier.sampleSingleToken(logits: logits, mode: resolvedMode, useMetal: config.useMetal)
    }

    func stepFinalSingleToken(
        session: inout PHOTONSpeculativeSession,
        mode: HybridTreeVerificationMode
    ) throws(BasaltError) {
        try HybridTreeVerifier.validateSingleTokenMode(mode)
        let tokenTensor = MLXArray([Int32(session.anchor)]).reshaped(1, 1)
        let out = target(LMInput.Text(tokens: tokenTensor), cache: session.targetCache, state: session.targetState)
        let nextToken = try sampleSessionToken(
            logits: out.logits[0, -1, 0...],
            emittedOffset: session.totalEmittedTokens,
            mode: mode
        )
        session.targetState = out.state
        _ = drafter.forwardSingleStepHidden(token: session.anchor, caches: session.drafterCaches, mode: session.decodingMode)
        eval(session.targetCache.flatMap { $0.innerState() } + session.drafterCaches.flatMap { $0.innerState() })
        session.generatedTokens.append(nextToken)
        session.allTokens.append(nextToken)
        session.totalEmittedTokens += 1
        session.anchor = nextToken
    }
}
