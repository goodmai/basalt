import BasaltCore
import Foundation
import MLX
import MLXLMCommon

struct FLUNGFlowTokenIterator: TokenIteratorProtocol {
    private let model: FLUNGModel
    private let promptTokens: [Int]
    private let stopTokenIds: Set<Int>
    private let cache: [any KVCache]
    private let stateDType: DType
    private let ropePad: Int
    private let temperature: Float
    private let topP: Float
    let maxTokens: Int?
    private var noiseKey: MLXArray
    private var remainingTokens: Int
    private var pendingBlock: [Int] = []
    private var pendingCursor = 0
    private var startedPrefill = false
    private var finished = false
    private(set) var tokenCount = 0
    private(set) var promptPrefillTime: TimeInterval = 0

    init(
        model: FLUNGModel,
        input: LMInput,
        parameters: GenerateParameters,
        stopTokenIds: Set<Int>
    ) throws {
        self.model = model
        let prompt = input.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
        self.promptTokens = prompt
        self.stopTokenIds = stopTokenIds.union(model.configuration.eosTokenId.map { [$0] } ?? [])
        self.cache = try model.newFlowCache()
        let dtype = Self.inferActivationDType(model: model)
        self.stateDType = dtype
        model.evaluating { model.prepareFlowSchedule(dtype: dtype) }
        let blockSize = Swift.max(1, model.configuration.blockSize)
        self.ropePad = (blockSize - (prompt.count % blockSize)) % blockSize
        let profile = model.configuration.samplingProfile
        self.temperature = parameters.temperature > 0 ? parameters.temperature : profile.temperature
        self.topP = parameters.topP > 0 && parameters.topP <= 1.0 ? parameters.topP : profile.topP
        let budget = Swift.min(
            parameters.maxTokens ?? DiffusionTokenIterator.defaultMaxTokens,
            Swift.max(1, model.configuration.maxPositionEmbeddings - prompt.count))
        self.maxTokens = budget
        self.remainingTokens = budget
        self.finished = budget <= 0
        self.noiseKey = MLXRandom.key(profile.seed ?? 1973)
    }

    var state: LMOutput.State? { nil }
    var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? { nil }
    var evaluatedModel: (any LanguageModel)? { model }

    mutating func next() -> Int? {
        guard !finished else { return nil }
        if !startedPrefill {
            startedPrefill = true
            let started = ContinuousClock.now
            model.evaluating { prefillPromptChunks() }
            promptPrefillTime = (ContinuousClock.now - started).inSeconds
        }
        while pendingCursor >= pendingBlock.count {
            guard remainingTokens > 0 else {
                finished = true
                return nil
            }
            let blockLen = Swift.min(model.configuration.blockSize, remainingTokens)
            let startOffset = ropePad + promptTokens.count + tokenCount
            let (block, committedCount) = model.evaluating { sampleBlock(length: blockLen, startOffset: startOffset) }
            pendingBlock = block
            pendingCursor = 0
            remainingTokens = Swift.max(0, remainingTokens - block.count)
            let hitStop = block.contains { stopTokenIds.contains($0) }
            if !hitStop, remainingTokens > 0, committedCount < block.count {
                let tail = Array(block[committedCount...])
                let ids = MLXArray(tail.map(Int32.init))[.newAxis, 0...]
                model.evaluating {
                    model.commitAlignedBlock(tokens: ids, cache: cache, positionOffset: startOffset + committedCount)
                }
            }
            if block.isEmpty {
                finished = true
                return nil
            }
        }
        let token = pendingBlock[pendingCursor]
        pendingCursor += 1
        if stopTokenIds.contains(token) {
            finished = true
            return nil
        }
        tokenCount += 1
        return token
    }

    mutating func discardGeneratedToken() {}
}

extension FLUNGFlowTokenIterator {
    private static let confidenceThreshold: Float = 0.90
    private static let prefixCommitConfidence: Float = 0.95
    private static let confidenceMaxT: Float = 0.80
    private static let minPrefixCommitChunk = 16
    private static let minRemainingAfterCommit = 8
    private static let flowMapMaxSteps = 16

    static func effectiveFlowSteps(for configuration: FLUNGConfiguration) -> Int {
        configuration.flowMap ? Swift.min(configuration.flowSteps, flowMapMaxSteps) : configuration.flowSteps
    }

    static func descentGrid(steps: Int, tMin: Float) -> [Float] {
        let count = Swift.max(2, steps)
        return (0 ... count).map { idx in
            1.0 + (tMin - 1.0) * Float(idx) / Float(count)
        }
    }

    static func topPMaskedProbabilities(_ logits: MLXArray, temperature: Float, topP: Float) -> MLXArray {
        let safeTemp = Swift.max(temperature, Float(1e-4))
        let probs = softmax(logits.asType(.float32) / safeTemp, axis: -1)
        return topPMaskedProbabilities(fromProbs: probs, topP: topP)
    }

    static func topPMaskedProbabilities(fromProbs probs: MLXArray, topP: Float) -> MLXArray {
        guard topP > 0, topP < 1.0 else { return probs }
        let sortedProbs = MLX.sorted(probs, axis: -1)
        let cumulative = cumsum(sortedProbs, axis: -1)
        let kept = cumulative .> MLXArray(Float(1.0) - topP)
        let maxProb = MLX.max(probs, axis: -1, keepDims: true)
        let threshold = MLX.min(MLX.where(kept, sortedProbs, maxProb), axis: -1, keepDims: true)
        let masked = MLX.where(probs .>= threshold, probs, MLXArray(Float(0)))
        return masked / maximum(sum(masked, axis: -1, keepDims: true), MLXArray(Float(1e-12)))
    }

    static func effectiveObservedPrefix(_ tokens: [Int], stopTokenIds: Set<Int>, stepIndex: Int) -> [Int] {
        guard !stopTokenIds.isEmpty,
              let stopIndex = tokens.firstIndex(where: { stopTokenIds.contains($0) })
        else { return tokens }
        if stopIndex == 0 && stepIndex < 4 { return tokens }
        return Array(tokens[...stopIndex])
    }

    static func convergedPrefixLength(
        ids: [Int],
        probs: [Float],
        posStable: [Int],
        minStable: Int = 2,
        minConfidence: Float = prefixCommitConfidence
    ) -> Int {
        var count = 0
        while count < ids.count, count < probs.count, count < posStable.count,
              posStable[count] >= minStable, probs[count] >= minConfidence
        {
            count += 1
        }
        return count
    }
}

extension FLUNGFlowTokenIterator {
    private mutating func nextNoise(shape: [Int]) -> MLXArray {
        let (k0, k1) = MLXRandom.split(key: noiseKey)
        noiseKey = k0
        return MLXRandom.normal(shape, dtype: .float32, key: k1)
    }

    private mutating func prefillPromptChunks() {
        let chunkSize = Swift.max(model.configuration.blockSize, 512)
        var start = 0
        while start < promptTokens.count {
            let end = Swift.min(promptTokens.count, start + chunkSize)
            let chunk = MLXArray(promptTokens[start ..< end].map(Int32.init))[.newAxis, 0...]
            model.prefillAlignedPrefix(tokens: chunk, cache: cache, positionOffset: ropePad + start)
            start = end
        }
    }

    private mutating func sampleBlock(length: Int, startOffset: Int) -> ([Int], Int) {
        let cfg = model.configuration
        let ts = Self.descentGrid(steps: Self.effectiveFlowSteps(for: cfg), tMin: cfg.samplingProfile.tMin)
        var x = nextNoise(shape: [1, length, cfg.inputDim])
        var hint = MLXArray.zeros(like: x)
        var tracker = FLUNGStableStopTracker(patience: cfg.stableStop)
        var committed: [Int] = []
        var activeOffset = startOffset
        var prevIds: [Int] = []
        var posStable = Array(repeating: 0, count: length)

        for i in 0 ..< (ts.count - 1) {
            let isLast = i == ts.count - 2
            let tNext = ts[i + 1]
            let (ids, probs) = stepDenoising(
                x: &x, hint: &hint, tStart: ts[i], tNext: tNext,
                isLast: isLast, startOffset: activeOffset)
            Self.updateStability(ids: ids, probs: probs, prevIds: &prevIds, posStable: &posStable)
            let observed = Self.effectiveObservedPrefix(ids, stopTokenIds: stopTokenIds, stepIndex: i)
            if isLast || tracker.observe(observed) {
                return (committed + ids, committed.count)
            }
            if tNext <= Self.confidenceMaxT && !observed.isEmpty
                && Self.allStable(posStable, count: observed.count, minStable: 2)
            {
                return (committed + ids, committed.count)
            }
            if tNext <= Self.confidenceMaxT && ids.count >= Self.minPrefixCommitChunk + Self.minRemainingAfterCommit {
                let converged = Self.convergedPrefixLength(ids: ids, probs: probs, posStable: posStable)
                if converged > 0 && ids[0 ..< converged].contains(where: { stopTokenIds.contains($0) }) {
                    return (committed + ids, committed.count)
                }
                if converged >= Self.minPrefixCommitChunk && ids.count - converged >= Self.minRemainingAfterCommit {
                    let prefix = Array(ids[0 ..< converged])
                    let prefixArr = MLXArray(prefix.map(Int32.init))[.newAxis, 0...]
                    model.commitAlignedBlock(tokens: prefixArr, cache: cache, positionOffset: activeOffset)
                    committed.append(contentsOf: prefix)
                    x = x[0..., converged..., 0...]
                    hint = hint[0..., converged..., 0...]
                    activeOffset += converged
                    prevIds = Array(ids[converged...])
                    posStable = Array(posStable[converged...])
                    tracker = FLUNGStableStopTracker(patience: cfg.stableStop)
                }
            }
        }
        return (committed, committed.count)
    }

    private static func updateStability(
        ids: [Int], probs: [Float], prevIds: inout [Int], posStable: inout [Int]
    ) {
        if posStable.count != ids.count {
            posStable = Array(repeating: 0, count: ids.count)
        }
        for p in 0 ..< ids.count {
            let confOK = p < probs.count && probs[p] >= confidenceThreshold
            if prevIds.count == ids.count && prevIds[p] == ids[p] && confOK {
                posStable[p] += 1
            } else {
                posStable[p] = confOK ? 1 : 0
            }
        }
        prevIds = ids
    }

    private static func allStable(_ posStable: [Int], count: Int, minStable: Int) -> Bool {
        for p in 0 ..< count where posStable[p] < minStable {
            return false
        }
        return true
    }
}

extension FLUNGFlowTokenIterator {
    private mutating func stepDenoising(
        x: inout MLXArray, hint: inout MLXArray, tStart: Float, tNext: Float, isLast: Bool, startOffset: Int
    ) -> ([Int], [Float]) {
        let profile = model.configuration.samplingProfile
        var t = tStart
        if t > profile.epsMin {
            let a = Swift.min(Float(1), Swift.max(Float(0), Float(1) - profile.sdeGamma * Swift.max(Float(0), t - tNext)))
            let s = Float(1) - a * (Float(1) - t)
            let variance = Swift.max(Float(0), s * s - (a * t) * (a * t))
            x = a * x + Foundation.sqrt(variance) * nextNoise(shape: x.shape)
            t = s
        }
        let cond = FLUNGForwardCondition(
            timestep: t, tRef: tNext,
            selfCond: model.configuration.selfConditioning ? hint.asType(stateDType) : nil)
        let (logits, flowResidual) = model.predictBlockFlow(
            states: x.asType(stateDType), condition: cond,
            cache: cache, positionOffset: startOffset,
            computeFlowResidual: !isLast && tNext <= profile.epsMin)
        if isLast {
            let candidateIds = argMax(logits, axis: -1)[0]
            eval(candidateIds)
            let ids = candidateIds.asArray(Int32.self).map(Int.init)
            return (ids, Array(repeating: Float(1.0), count: ids.count))
        }
        return finishNonFinalStep(
            logits: logits, flowResidual: flowResidual, x: &x, hint: &hint, t: t, tNext: tNext)
    }

    private mutating func finishNonFinalStep(
        logits: MLXArray, flowResidual: MLXArray?, x: inout MLXArray, hint: inout MLXArray, t: Float, tNext: Float
    ) -> ([Int], [Float]) {
        let stepNoise = tNext > model.configuration.samplingProfile.epsMin ? nextNoise(shape: x.shape) : nil
        if model.configuration.repMode == "embedding",
           model.embedTable != nil,
           FLUNGTopPKernel.canUse(logits: logits)
        {
            let top = FLUNGTopPKernel.run(logits: logits, temperature: temperature, topP: topP)
            let gathered = model.cleanStateFromIds(top.topIndices)
            let baseX0 = sum(
                top.topWeights.asType(gathered.dtype).expandedDimensions(axis: -1) * gathered,
                axis: -2
            ).asType(.float32)
            let baseNextX = advanceFlowState(
                x: x, x0: baseX0, flowResidual: flowResidual, t: t, tNext: tNext, stepNoise: stepNoise)
            eval(baseNextX, baseX0, top.argmaxIds, top.top1Probs, top.overflow)
            let ids = top.argmaxIds.asArray(UInt32.self).map(Int.init)
            let top1 = top.top1Probs.asArray(Float.self)
            if let mergedX0 = Self.mergeOverflowExpectedState(
                model: model, logits: logits, baseX0: baseX0,
                overflowFlags: top.overflow.asArray(UInt32.self), temperature: temperature, topP: topP
            ) {
                let mergedNextX = advanceFlowState(
                    x: x, x0: mergedX0, flowResidual: flowResidual, t: t, tNext: tNext, stepNoise: stepNoise)
                eval(mergedNextX, mergedX0)
                hint = mergedX0
                x = mergedNextX
                return (ids, top1)
            }
            hint = baseX0
            x = baseNextX
            return (ids, top1)
        }
        let safeTemp = Swift.max(temperature, Float(1e-4))
        let probs = softmax(logits.asType(.float32) / safeTemp, axis: -1)
        let candidateIds = argMax(logits, axis: -1)[0]
        let top1Probs = MLX.max(probs, axis: -1)[0]
        let filtered = Self.topPMaskedProbabilities(fromProbs: probs, topP: topP)
        let x0 = model.expectedStateFromProbabilities(filtered)
        let nextX = advanceFlowState(x: x, x0: x0, flowResidual: flowResidual, t: t, tNext: tNext, stepNoise: stepNoise)
        eval(nextX, x0, candidateIds, top1Probs)
        hint = x0
        x = nextX
        return (candidateIds.asArray(Int32.self).map(Int.init), top1Probs.asArray(Float.self))
    }

    package static func mergeOverflowExpectedState(
        model: FLUNGModel,
        logits: MLXArray,
        baseX0: MLXArray,
        overflowFlags: [UInt32],
        temperature: Float,
        topP: Float
    ) -> MLXArray? {
        let overflowRows = overflowFlags.indices.filter { overflowFlags[$0] != 0 }
        guard !overflowRows.isEmpty else { return nil }
        if overflowRows.count == logits.dim(1) {
            let filtered = topPMaskedProbabilities(logits, temperature: temperature, topP: topP)
            return model.expectedStateFromProbabilities(filtered)
        }
        let idxArr = MLXArray(overflowRows.map(Int32.init))
        let subLogits = logits[0..., idxArr, 0...]
        let subFiltered = topPMaskedProbabilities(subLogits, temperature: temperature, topP: topP)
        let subX0 = model.expectedStateFromProbabilities(subFiltered)
        let merged = baseX0 + MLXArray(Float(0), dtype: baseX0.dtype)
        merged[0..., idxArr, 0...] = subX0
        return merged
    }

    private func advanceFlowState(
        x: MLXArray, x0: MLXArray, flowResidual: MLXArray?, t: Float, tNext: Float, stepNoise: MLXArray?
    ) -> MLXArray {
        let profile = model.configuration.samplingProfile
        if let stepNoise {
            return (Float(1) - tNext) * x0 + tNext * stepNoise
        }
        let r = (flowResidual ?? MLXArray.zeros(like: x)).asType(.float32)
        let denom = Swift.max(t, profile.epsMin)
        return x + ((x - x0) / denom + profile.flowResidualScale * r) * (tNext - t)
    }

    private static func inferActivationDType(model: FLUNGModel) -> DType {
        for (_, param) in model.parameters().flattened() where param.dtype.isFloatingPoint {
            return param.dtype
        }
        return .bfloat16
    }
}
