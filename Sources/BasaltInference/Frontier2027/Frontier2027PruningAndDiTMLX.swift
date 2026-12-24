import BasaltCore
import Foundation
import MLX

public struct HypernetTernaryMLXResult {
    public let codes: MLXArray
    public let threshold: Double
    public let scale: Double
    public let dequantized: MLXArray
}

public enum HypernetTernaryMLX {
    public static func quantize(
        _ weight: MLXArray,
        hypernet: HypernetTernaryWeights = .init()
    ) throws(TernaryAndDiTError) -> HypernetTernaryMLXResult {
        guard weight.size > 0 else { throw .emptyInput(label: "weight") }
        guard isSupportedFloat(weight.dtype) else {
            throw .unsupportedDType(detail: "\(weight.dtype)")
        }
        let wf = weight.asType(.float32)
        eval(wf)
        let host = wf.asArray(Float.self).map(Double.init)
        let res = try HypernetTernaryCore.quantize(weights: host, hypernet: hypernet)
        let codes = MLXArray(res.codes, weight.shape)
        let deq = MLXArray(res.dequantized.map(Float.init), weight.shape).asType(weight.dtype)
        eval(codes, deq)
        return HypernetTernaryMLXResult(
            codes: codes,
            threshold: res.threshold,
            scale: res.scale,
            dequantized: deq
        )
    }

    public static func steBackward(
        upstreamGrad: MLXArray,
        weight: MLXArray,
        clipThreshold: Double = 1.0
    ) throws(TernaryAndDiTError) -> MLXArray {
        guard weight.size > 0 else { throw .emptyInput(label: "weight") }
        guard isSupportedFloat(weight.dtype), isSupportedFloat(upstreamGrad.dtype) else {
            throw .unsupportedDType(detail: "\(weight.dtype)/\(upstreamGrad.dtype)")
        }
        guard upstreamGrad.shape == weight.shape else {
            throw .countMismatch(label: "upstreamGrad", expected: weight.size, actual: upstreamGrad.size)
        }
        let wf = weight.asType(.float32)
        let gf = upstreamGrad.asType(.float32)
        eval(wf, gf)
        let out = try HypernetTernaryCore.steBackward(
            upstreamGrad: gf.asArray(Float.self).map(Double.init),
            weights: wf.asArray(Float.self).map(Double.init),
            clipThreshold: clipThreshold
        )
        let arr = MLXArray(out.map(Float.init), upstreamGrad.shape).asType(upstreamGrad.dtype)
        eval(arr)
        return arr
    }

    fileprivate static func isSupportedFloat(_ dtype: DType) -> Bool {
        dtype == .float16 || dtype == .bfloat16 || dtype == .float32
    }
}

public struct TangentVDiTQuantFormat: Sendable, Equatable {
    public var bits: Int
    public var groupSize: Int
    public var mode: QuantizationMode
    public var saveDType: DType

    public init(
        bits: Int = 4,
        groupSize: Int = 64,
        mode: QuantizationMode = .affine,
        saveDType: DType = .bfloat16
    ) {
        self.bits = bits
        self.groupSize = groupSize
        self.mode = mode
        self.saveDType = saveDType
    }
}

public struct TangentVDiTTransform: Sendable, Equatable {
    public var hadamardBlock: Int
    public var balanceAlpha: Float

    public init(hadamardBlock: Int = 32, balanceAlpha: Float = 0.75) {
        self.hadamardBlock = hadamardBlock
        self.balanceAlpha = balanceAlpha
    }
}

public struct TangentVDiTQuantRequest: Sendable, Equatable {
    public static let defaultCandidateScales: [Double] = [0.85, 0.95, 1.0, 1.05, 1.15]

    public var format: TangentVDiTQuantFormat
    public var transform: TangentVDiTTransform
    public var candidateScales: [Double]
    public var tangentConfig: TangentVDiTConfig

    public init(
        format: TangentVDiTQuantFormat = .init(),
        transform: TangentVDiTTransform = .init(),
        candidateScales: [Double] = Self.defaultCandidateScales,
        tangentConfig: TangentVDiTConfig = .init()
    ) {
        self.format = format
        self.transform = transform
        self.candidateScales = candidateScales
        self.tangentConfig = tangentConfig
    }
}

public struct TangentActivationPair {
    public let current: MLXArray
    public let next: MLXArray

    public init(current: MLXArray, next: MLXArray) {
        self.current = current
        self.next = next
    }
}

public struct TangentVDiTQuantizedResult {
    public let weight: MLXArray
    public let scales: MLXArray
    public let biases: MLXArray?
    public let globalScale: MLXArray?
    public let dequantizedWeight: MLXArray
    public let preScale: MLXArray
    public let choice: TangentVDiTScaleChoice
}

public enum TangentVDiTPTQMLX {
    public static func quantizeLinear(
        weight: MLXArray,
        activations: TangentActivationPair,
        request: TangentVDiTQuantRequest = .init()
    ) throws(TernaryAndDiTError) -> TangentVDiTQuantizedResult {
        try validateRequest(weight: weight, activations: activations, request: request)
        let frame = try TangentVDiTQuantEngine.prepareFrame(weight: weight, activations: activations, request: request)
        var candidates: [(scale: Double, score: TangentVDiTScore)] = []
        var payloads: [TangentVDiTQuantEngine.EncodedPayload] = []
        candidates.reserveCapacity(request.candidateScales.count)
        payloads.reserveCapacity(request.candidateScales.count)
        for scale in request.candidateScales {
            let evaluated = try TangentVDiTQuantEngine.evaluateCandidate(scale: scale, frame: frame, request: request)
            candidates.append((scale: scale, score: evaluated.score))
            payloads.append(evaluated.payload)
        }
        let choice = try TangentVDiTCore.selectOptimalScale(candidates: candidates)
        let best = payloads[choice.candidateIndex]
        let restored = best.dequantized.asType(weight.dtype)
        eval(best.weight, best.scales, restored, frame.preScaleSaved)
        if let biases = best.biases { eval(biases) }
        if let globalScale = best.globalScale { eval(globalScale) }
        return TangentVDiTQuantizedResult(
            weight: best.weight, scales: best.scales, biases: best.biases,
            globalScale: best.globalScale, dequantizedWeight: restored,
            preScale: frame.preScaleSaved, choice: choice
        )
    }
}

private enum TangentVDiTQuantEngine {
    struct BalancedFrame {
        let rotatedW: MLXArray
        let preScaleSaved: MLXArray
        let safePreScale: MLXArray
        let refPair: TangentTrajectoryPair
        let ones: MLXArray
        let currF: MLXArray
        let nextF: MLXArray
        let block: Int
    }

    struct EncodedPayload {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray?
        let globalScale: MLXArray?
        let dequantized: MLXArray
    }

    static func prepareFrame(
        weight: MLXArray, activations: TangentActivationPair, request: TangentVDiTQuantRequest
    ) throws(TernaryAndDiTError) -> BalancedFrame {
        let (wf, currF, nextF) = (weight.asType(.float32), activations.current.asType(.float32), activations.next.asType(.float32))
        try ensureFinite(wf, label: "weight")
        try ensureFinite(currF, label: "activations.current")
        try ensureFinite(nextF, label: "activations.next")
        let meanSqAct = MLX.mean(MLX.square(currF), axis: 0)
        let rawPreScale = MACaQMath.balancePreScale(weight: wf, meanSquareActivation: meanSqAct, alpha: request.transform.balanceAlpha)
        let preScaleSaved = rawPreScale.asType(request.format.saveDType)
        let preScaleF32 = preScaleSaved.asType(.float32)
        let safePreScale = MLX.where(MLX.abs(preScaleF32) .> Float(0.0), preScaleF32, MLXArray(Float(1.0), dtype: .float32))
        let scaledW = wf / safePreScale.expandedDimensions(axis: 0)
        try ensureFinite(scaledW, label: "scaledWeight")
        let block = request.transform.hadamardBlock
        let rotatedW = block > 1 ? MACaQMath.rotateBlocks(scaledW, blockSize: block) : scaledW
        return BalancedFrame(
            rotatedW: rotatedW, preScaleSaved: preScaleSaved, safePreScale: safePreScale,
            refPair: makeReferencePair(curr: currF, next: nextF, weight: wf),
            ones: MLXArray.ones([weight.dim(1)], dtype: .float32), currF: currF, nextF: nextF, block: block
        )
    }

    static func evaluateCandidate(
        scale: Double, frame: BalancedFrame, request: TangentVDiTQuantRequest
    ) throws(TernaryAndDiTError) -> (score: TangentVDiTScore, payload: EncodedPayload) {
        let enc = encodeQuantized(frame.rotatedW * Float(scale), format: request.format)
        let deqScaled = enc.dequantized / Float(scale)
        let unrotated = frame.block > 1
            ? MACaQFusedKernels.blockHadamard(deqScaled, scaleVector: frame.ones, blockSize: frame.block, isInverse: true)
            : deqScaled
        let deqOrig = unrotated * frame.safePreScale.expandedDimensions(axis: 0)
        let qPair = makeReferencePair(curr: frame.currF, next: frame.nextF, weight: deqOrig)
        let score = try TangentVDiTCore.evaluate(reference: frame.refPair, quantized: qPair, config: request.tangentConfig)
        return (score, EncodedPayload(weight: enc.weight, scales: enc.scales, biases: enc.biases, globalScale: enc.globalScale, dequantized: deqOrig))
    }

    static func encodeQuantized(_ weight: MLXArray, format: TangentVDiTQuantFormat) -> EncodedPayload {
        let src = weight.asType(format.mode == .affine ? .float32 : .bfloat16)
        let (wq, sc, bi, gs): (MLXArray, MLXArray, MLXArray?, MLXArray?)
        if format.mode == .nvfp4 {
            let encoded = WeightConverter.quantizedNVFP4(src)
            (wq, sc, bi, gs) = (encoded.0, encoded.1, nil, encoded.2)
        } else {
            let encoded = MLX.quantized(src, groupSize: format.groupSize, bits: format.bits, mode: format.mode, globalScale: nil)
            (wq, sc, bi, gs) = (encoded.wq, encoded.scales, encoded.biases, nil)
        }
        let deq = MLX.dequantized(
            wq, scales: sc, biases: bi, groupSize: format.groupSize,
            bits: format.bits, mode: format.mode, globalScale: gs, dtype: .float32
        )
        return EncodedPayload(weight: wq, scales: sc, biases: bi, globalScale: gs, dequantized: deq)
    }

    static func makeReferencePair(curr: MLXArray, next: MLXArray, weight: MLXArray) -> TangentTrajectoryPair {
        let (yCurr, yNext) = (matmul(curr, weight.T), matmul(next, weight.T))
        eval(yCurr, yNext)
        return TangentTrajectoryPair(
            current: yCurr.asArray(Float.self).map(Double.init),
            next: yNext.asArray(Float.self).map(Double.init)
        )
    }

    static func ensureFinite(_ array: MLXArray, label: String) throws(TernaryAndDiTError) {
        let ok = MLX.all(MLX.isFinite(array))
        eval(ok)
        guard ok.item(Bool.self) else { throw .nonFiniteValue(label: label, index: 0) }
    }
}

extension TangentVDiTPTQMLX {
    private static func validateRequest(
        weight: MLXArray, activations: TangentActivationPair, request: TangentVDiTQuantRequest
    ) throws(TernaryAndDiTError) {
        guard weight.ndim == 2, weight.dim(0) > 0, weight.dim(1) > 0 else {
            throw .invalidConfig(reason: "weight must be a non-empty 2D matrix")
        }
        guard HypernetTernaryMLX.isSupportedFloat(weight.dtype),
              HypernetTernaryMLX.isSupportedFloat(activations.current.dtype),
              HypernetTernaryMLX.isSupportedFloat(activations.next.dtype),
              HypernetTernaryMLX.isSupportedFloat(request.format.saveDType) else {
            throw .unsupportedDType(detail: "weights, activations, and saveDType must be float16/bfloat16/float32")
        }
        let inF = weight.dim(1)
        guard activations.current.ndim == 2, activations.current.dim(0) > 0,
              activations.current.dim(1) == inF, activations.next.shape == activations.current.shape else {
            throw .invalidConfig(reason: "activation pair shapes must match [samples, inFeatures]")
        }
        try request.tangentConfig.validate()
        guard request.transform.balanceAlpha.isFinite, (0.0 ... 1.0).contains(request.transform.balanceAlpha) else {
            throw .invalidConfig(reason: "balanceAlpha must be finite and in [0, 1]")
        }
        guard !request.candidateScales.isEmpty else { throw .invalidScaleCandidates }
        for s in request.candidateScales {
            let sf = Float(s)
            guard s.isFinite, s > 0.0, sf.isFinite, sf > 0.0 else { throw .invalidScaleCandidates }
        }
        try validateFormatAndBlock(inF: inF, format: request.format, block: request.transform.hadamardBlock)
    }

    private static func validateFormatAndBlock(
        inF: Int, format: TangentVDiTQuantFormat, block: Int
    ) throws(TernaryAndDiTError) {
        guard block >= 1 else { throw .invalidConfig(reason: "hadamardBlock must be >= 1") }
        if block > 1 {
            guard (block & (block - 1)) == 0, inF.isMultiple(of: block) else {
                throw .invalidConfig(reason: "inFeatures \(inF) must be a multiple of power-of-two hadamardBlock \(block)")
            }
        }
        switch format.mode {
        case .affine:
            guard [2, 3, 4, 6, 8].contains(format.bits), [32, 64, 128].contains(format.groupSize) else {
                throw .invalidConfig(reason: "unsupported affine bits/groupSize")
            }
        case .mxfp4:
            guard format.bits == 4, format.groupSize == 32 else {
                throw .invalidConfig(reason: "mxfp4 requires bits=4 and groupSize=32")
            }
        case .nvfp4:
            guard format.bits == 4, format.groupSize == 16 else {
                throw .invalidConfig(reason: "nvfp4 requires bits=4 and groupSize=16")
            }
        case .mxfp8:
            guard format.bits == 8, format.groupSize == 32 else {
                throw .invalidConfig(reason: "mxfp8 requires bits=8 and groupSize=32")
            }
        }
        guard inF.isMultiple(of: format.groupSize) else {
            throw .invalidConfig(reason: "inFeatures \(inF) must be divisible by groupSize \(format.groupSize)")
        }
    }
}

public struct BlockPermuted24MLXResult {
    public let plan: BlockPermutationPlan
    public let permutedResult: Wanda24PruneResult
    public let prunedWeight: MLXArray
    public let mask: MLXArray
}

public enum BlockPermuted24MLX {
    public static func pruneDense(
        weight: MLXArray,
        activations: MLXArray,
        blockSize: Int
    ) throws(PruningFrontierError) -> BlockPermuted24MLXResult {
        try validateInputs(weight: weight, activations: activations)
        let cols = weight.dim(1)
        try BlockPermuted24Core.validateShape(cols: cols, blockSize: blockSize)
        let wf = weight.asType(.float32)
        let xf = activations.asType(.float32)
        try ensureFinite(wf, label: "weight")
        try ensureFinite(xf, label: "activations")
        let colNorms = MLX.sqrt(MLX.sum(MLX.square(xf), axis: 0))
        let colImportance = MLX.mean(MLX.abs(wf), axis: 0) * colNorms
        eval(colImportance)
        let hostImp = colImportance.asArray(Float.self)
        let plan = try BlockPermuted24Core.computeBalancedPermutation(colImportance: hostImp, blockSize: blockSize)
        return try pruneValidated(weight: weight, activations: activations, plan: plan)
    }

    public static func pruneDense(
        weight: MLXArray,
        activations: MLXArray,
        plan: BlockPermutationPlan
    ) throws(PruningFrontierError) -> BlockPermuted24MLXResult {
        try validateInputs(weight: weight, activations: activations)
        let cols = weight.dim(1)
        guard plan.cols == cols else {
            throw .invalidPermutation(reason: "plan cols \(plan.cols) does not match \(cols)")
        }
        try BlockPermuted24Core.validatePermutation(plan)
        try ensureFinite(weight.asType(.float32), label: "weight")
        try ensureFinite(activations.asType(.float32), label: "activations")
        return try pruneValidated(weight: weight, activations: activations, plan: plan)
    }

    private static func pruneValidated(
        weight: MLXArray,
        activations: MLXArray,
        plan: BlockPermutationPlan
    ) throws(PruningFrontierError) -> BlockPermuted24MLXResult {
        var perm32: [Int32] = []
        var inv32: [Int32] = []
        perm32.reserveCapacity(plan.perm.count)
        inv32.reserveCapacity(plan.invPerm.count)
        for p in plan.perm {
            guard let v = Int32(exactly: p) else { throw .invalidPermutation(reason: "perm index overflow") }
            perm32.append(v)
        }
        for p in plan.invPerm {
            guard let v = Int32(exactly: p) else { throw .invalidPermutation(reason: "invPerm index overflow") }
            inv32.append(v)
        }
        let permIdx = MLXArray(perm32)
        let invIdx = MLXArray(inv32)
        let permW = MLX.take(weight, permIdx, axis: 1)
        let permX = MLX.take(activations, permIdx, axis: 1)
        let permuted: Wanda24PruneResult
        do {
            permuted = try Wanda24Pruner.pruneDense(weight: permW, activations: permX)
        } catch {
            throw .invalidConfig(reason: "\(error)")
        }
        let origPruned = MLX.take(permuted.prunedWeight, invIdx, axis: 1)
        let origMask = MLX.take(permuted.mask, invIdx, axis: 1)
        eval(origPruned, origMask)
        return BlockPermuted24MLXResult(
            plan: plan,
            permutedResult: permuted,
            prunedWeight: origPruned,
            mask: origMask
        )
    }

    private static func validateInputs(weight: MLXArray, activations: MLXArray) throws(PruningFrontierError) {
        guard weight.ndim == 2, weight.dim(0) > 0, weight.dim(1) > 0 else {
            throw .invalidMatrixShape(rows: weight.ndim > 0 ? weight.dim(0) : 0, cols: weight.ndim > 1 ? weight.dim(1) : 0)
        }
        guard HypernetTernaryMLX.isSupportedFloat(weight.dtype), HypernetTernaryMLX.isSupportedFloat(activations.dtype) else {
            throw .unsupportedDType(detail: "\(weight.dtype)/\(activations.dtype)")
        }
        guard activations.ndim == 2, activations.dim(0) > 0, activations.dim(1) == weight.dim(1) else {
            throw .countMismatch(
                label: "activations.cols",
                expected: weight.dim(1),
                actual: activations.ndim == 2 ? activations.dim(1) : 0
            )
        }
    }

    private static func ensureFinite(_ array: MLXArray, label: String) throws(PruningFrontierError) {
        let ok = MLX.all(MLX.isFinite(array))
        eval(ok)
        guard ok.item(Bool.self) else {
            throw .nonFiniteValue(label: label, index: 0)
        }
    }
}

public struct CrossModalBatch {
    public let visualTokens: MLXArray
    public let textTokens: MLXArray
    public let visualScores: MLXArray

    public init(visualTokens: MLXArray, textTokens: MLXArray, visualScores: MLXArray) {
        self.visualTokens = visualTokens
        self.textTokens = textTokens
        self.visualScores = visualScores
    }
}

public struct CrossModalPruneResult {
    public let visualTokens: MLXArray
    public let textTokens: MLXArray
    public let keptVisualIndices: [Int]
    public let didPrune: Bool
}

public enum TokenPruningMLX {
    public static func selectProgPrune(
        tokens: MLXArray,
        scores: MLXArray,
        progress: Double,
        config: ProgPruneConfig = .init()
    ) throws(PruningFrontierError) -> (prunedTokens: MLXArray, selection: TokenPruneSelection) {
        guard tokens.ndim == 2 || tokens.ndim == 3 else {
            throw .invalidConfig(reason: "tokens must have rank 2 or 3")
        }
        let tokenAxis = tokens.ndim == 2 ? 0 : 1
        let tokenCount = tokens.dim(tokenAxis)
        guard scores.ndim == 1, scores.dim(0) == tokenCount else {
            throw .countMismatch(label: "scores", expected: tokenCount, actual: scores.ndim == 1 ? scores.dim(0) : -1)
        }
        guard tokenCount == 0 || HypernetTernaryMLX.isSupportedFloat(scores.dtype) else {
            throw .unsupportedDType(detail: "\(scores.dtype)")
        }
        let sf = scores.asType(.float32)
        if tokenCount > 0 { eval(sf) }
        let hostScores = tokenCount > 0 ? sf.asArray(Float.self) : []
        let selection = try ProgPruneCore.selectTokens(scores: hostScores, progress: progress, config: config)
        let gathered = gatherAlongTokenAxis(tokens, kept: selection.keptIndices, axis: tokenAxis)
        eval(gathered)
        return (gathered, selection)
    }

    public static func applyEncodeMixRead(
        batch: CrossModalBatch,
        layer: Int,
        progress: Double,
        config: EncodeMixReadConfig
    ) throws(PruningFrontierError) -> CrossModalPruneResult {
        guard batch.visualTokens.ndim == batch.textTokens.ndim,
              batch.visualTokens.ndim == 2 || batch.visualTokens.ndim == 3 else {
            throw .invalidConfig(reason: "visualTokens and textTokens must share rank 2 or 3")
        }
        let tokenAxis = batch.visualTokens.ndim == 2 ? 0 : 1
        if batch.visualTokens.ndim == 3, batch.visualTokens.dim(0) != batch.textTokens.dim(0) {
            throw .countMismatch(label: "batch", expected: batch.visualTokens.dim(0), actual: batch.textTokens.dim(0))
        }
        guard batch.visualTokens.dim(-1) == batch.textTokens.dim(-1) else {
            throw .countMismatch(label: "hidden", expected: batch.visualTokens.dim(-1), actual: batch.textTokens.dim(-1))
        }
        let visualCount = batch.visualTokens.dim(tokenAxis)
        let textCount = batch.textTokens.dim(tokenAxis)
        guard batch.visualScores.ndim == 1, batch.visualScores.dim(0) == visualCount else {
            throw .countMismatch(
                label: "visualScores",
                expected: visualCount,
                actual: batch.visualScores.ndim == 1 ? batch.visualScores.dim(0) : -1
            )
        }
        if visualCount > 0 {
            guard HypernetTernaryMLX.isSupportedFloat(batch.visualScores.dtype) else {
                throw .unsupportedDType(detail: "\(batch.visualScores.dtype)")
            }
        }
        let sf = batch.visualScores.asType(.float32)
        if visualCount > 0 { eval(sf) }
        let hostScores = visualCount > 0 ? sf.asArray(Float.self) : []
        let plan = try EncodeMixReadCore.planCrossModal(
            visualScores: hostScores,
            textCount: textCount,
            layer: layer,
            progress: progress,
            config: config
        )
        let prunedVisual = plan.didPrune
            ? gatherAlongTokenAxis(batch.visualTokens, kept: plan.keptVisualIndices, axis: tokenAxis)
            : batch.visualTokens
        eval(prunedVisual)
        return CrossModalPruneResult(
            visualTokens: prunedVisual,
            textTokens: batch.textTokens,
            keptVisualIndices: plan.keptVisualIndices,
            didPrune: plan.didPrune
        )
    }

    private static func gatherAlongTokenAxis(_ tokens: MLXArray, kept: [Int], axis: Int) -> MLXArray {
        if kept.isEmpty {
            return axis == 0 ? tokens[0 ..< 0, 0...] : tokens[0..., 0 ..< 0, 0...]
        }
        return MLX.take(tokens, MLXArray(kept.map(Int32.init)), axis: axis)
    }
}

public enum SCOUTStepMLX {
    public static func computeKL(
        teacherLogits: MLXArray,
        studentLogits: MLXArray
    ) throws(PruningFrontierError) -> Double {
        guard teacherLogits.ndim == 1, studentLogits.ndim == 1 else {
            throw .invalidConfig(reason: "logits must be 1D vectors")
        }
        guard HypernetTernaryMLX.isSupportedFloat(teacherLogits.dtype),
              HypernetTernaryMLX.isSupportedFloat(studentLogits.dtype) else {
            throw .unsupportedDType(detail: "\(teacherLogits.dtype)/\(studentLogits.dtype)")
        }
        let tf = teacherLogits.asType(.float32)
        let sf = studentLogits.asType(.float32)
        eval(tf, sf)
        return try SCOUTCore.computeKL(
            teacherLogits: tf.asArray(Float.self).map(Double.init),
            studentLogits: sf.asArray(Float.self).map(Double.init)
        )
    }

    public static func evaluateAndStep(
        teacherLogits: MLXArray,
        studentLogits: MLXArray,
        gradient: MLXArray,
        currentRadius: Double,
        config: SCOUTConfig = .init()
    ) throws(PruningFrontierError) -> (step: MLXArray, decision: SCOUTStepDecision) {
        guard HypernetTernaryMLX.isSupportedFloat(gradient.dtype) else {
            throw .unsupportedDType(detail: "\(gradient.dtype)")
        }
        let kl = try computeKL(teacherLogits: teacherLogits, studentLogits: studentLogits)
        let gf = gradient.asType(.float32)
        eval(gf)
        let decision = try SCOUTCore.trustRegionStep(
            gradient: gf.asArray(Float.self).map(Double.init),
            klDivergence: kl,
            currentRadius: currentRadius,
            config: config
        )
        let stepArr = MLXArray(decision.appliedStep.map(Float.init), gradient.shape).asType(gradient.dtype)
        eval(stepArr)
        return (stepArr, decision)
    }
}
