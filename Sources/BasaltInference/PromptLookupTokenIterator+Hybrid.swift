import MLX
import MLXLMCommon

extension PromptLookupTokenIterator {
    static let hybridMoeMinNGram = 4

    static func supportsNativeRewind(_ cache: [KVCache]) -> Bool {
        NemotronLightningModel.supportsSpeculativeRewind(in: cache)
    }

    static func nativeRewindLimit(model: any LanguageModel, cache: [KVCache]) -> Int {
        guard let rewindModel = model as? any SpeculativeCacheRewindModel,
              rewindModel.maximumNativeTargetCacheRewind > 0,
              supportsNativeRewind(cache)
        else {
            return 0
        }
        return rewindModel.maximumNativeTargetCacheRewind
    }

    static func effectiveMinNGram(replaysRejections: Bool, routesExperts: Bool) -> Int {
        replaysRejections && routesExperts ? hybridMoeMinNGram : (ngramSizes.last ?? 3)
    }

    static func routesExperts(_ model: any LanguageModel) -> Bool {
        model.modules().contains {
            $0 is SwitchLinear || $0 is QTIPSwitchLinear || $0 is SharedBasisSwitchLinear
        }
    }

    var nativeRewindDraftCap: Int? {
        nativeRewindLimit > 0 ? Swift.max(0, nativeRewindLimit - 1) : nil
    }

    func beginNativeRewindIfSupported(draftCount: Int) -> Bool {
        guard nativeRewindLimit > 0,
              draftCount + 1 <= nativeRewindLimit,
              Self.supportsNativeRewind(cache)
        else {
            return false
        }
        NemotronLightningModel.armRewind(in: cache)
        return true
    }

    func disarmNativeRewind() {
        NemotronLightningModel.disarmRewind(in: cache)
    }

    func canLookAhead() -> Bool {
        !grammarJumpForward && !DecodeHookPipeline.hasHooks(processor)
    }

    func shouldKeepInFlight(for draft: [Int]) -> Bool {
        draft.count < Swift.min(2, lookupOptions.maxDraftTokens ?? 2)
    }

    mutating func step(_ token: MLXArray) -> DecodedStep {
        verifyCalls += 1
        verified += 1
        let logits = forward(LMInput.Text(tokens: token)).logits[0..., -1, 0...]
        return DecodedStep(token: sample(logits), successor: recyclesTokens ? argMax(logits, axis: -1) : nil)
    }

    mutating func scheduleAsyncEval(for next: DecodedStep) {
        evalTargets.removeAll(keepingCapacity: true)
        evalTargets.append(next.token)
        if let successor = next.successor { evalTargets.append(successor) }
        for layer in cache {
            for state in layer.innerState() {
                evalTargets.append(state)
            }
        }
        asyncEval(evalTargets)
    }

    mutating func launchLookAhead(after current: DecodedStep) {
        let next = step(current.token)
        scheduleAsyncEval(for: next)
        inFlight = next
    }

    static func draft(after history: [Int], limit: Int, minNGram: Int = 3) -> [Int] {
        guard limit > 0 else { return [] }
        let span = history.span
        let count = span.count
        for n in ngramSizes where n >= minNGram && count > n {
            let suffixStart = count - n
            let firstSuffix = span[suffixStart]
            let lastSuffix = span[count - 1]
            var match: Int?
            for start in stride(from: suffixStart - 1, through: 0, by: -1) {
                if span[start] != firstSuffix || span[start + n - 1] != lastSuffix {
                    continue
                }
                var matched = true
                for offset in 1 ..< n - 1 {
                    if span[start + offset] != span[suffixStart + offset] {
                        matched = false
                        break
                    }
                }
                if matched {
                    match = start
                    if start + n + limit <= count { break }
                }
            }
            if let match {
                let draftStart = match + n
                let draftEnd = Swift.min(draftStart + limit, count)
                return Array(history[draftStart ..< draftEnd])
            }
        }
        return []
    }
}
