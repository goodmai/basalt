import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public final class NSACompressionMLP: Module {
    public let blockSize: Int
    public let blockStride: Int
    public let headDim: Int
    public let hiddenDim: Int

    @ParameterInfo(key: "intra_block_pos") public var intraBlockPos: MLXArray
    @ModuleInfo(key: "key_fc1") public var keyFC1: Linear
    @ModuleInfo(key: "key_fc2") public var keyFC2: Linear
    @ModuleInfo(key: "value_fc1") public var valueFC1: Linear
    @ModuleInfo(key: "value_fc2") public var valueFC2: Linear

    public init(
        blockSize: Int,
        blockStride: Int? = nil,
        headDim: Int,
        hiddenDim: Int? = nil
    ) throws(BasaltError) {
        let resolvedStride = blockStride ?? blockSize
        let resolvedHidden = hiddenDim ?? headDim
        guard blockSize > 0, resolvedStride > 0, resolvedStride <= blockSize else {
            throw BasaltError.invalidRequestStructure(
                details: "NSACompressionMLP requires 0 < blockStride <= blockSize"
            )
        }
        guard headDim > 0, resolvedHidden > 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "NSACompressionMLP requires positive headDim and hiddenDim"
            )
        }
        let (inputWidth, overflow) = blockSize.multipliedReportingOverflow(by: headDim)
        guard !overflow else {
            throw BasaltError.invalidRequestStructure(
                details: "NSACompressionMLP blockSize * headDim overflowed Int"
            )
        }
        self.blockSize = blockSize
        self.blockStride = resolvedStride
        self.headDim = headDim
        self.hiddenDim = resolvedHidden
        let scale = Float(0.05) / Float(headDim).squareRoot()
        self._intraBlockPos.wrappedValue = MLXRandom.normal([blockSize, headDim]) * scale
        self._keyFC1.wrappedValue = Linear(inputWidth, resolvedHidden, bias: true)
        self._keyFC2.wrappedValue = Linear(resolvedHidden, headDim, bias: true)
        self._valueFC1.wrappedValue = Linear(inputWidth, resolvedHidden, bias: true)
        self._valueFC2.wrappedValue = Linear(resolvedHidden, headDim, bias: true)
        super.init()
    }

    public func extractBlocks(_ tensor: MLXArray) throws(BasaltError) -> MLXArray {
        guard tensor.ndim == 3 || tensor.ndim == 4 else {
            throw BasaltError.invalidRequestStructure(
                details: "NSACompressionMLP expects 3D [KVH, L, D] or 4D [B, KVH, L, D], got ndim=\(tensor.ndim)"
            )
        }
        guard tensor.dim(-1) == headDim else {
            throw BasaltError.invalidRequestStructure(
                details: "NSACompressionMLP expected headDim \(headDim), got \(tensor.dim(-1))"
            )
        }
        return extractBlocksUnchecked(tensor)
    }

    public func compressKeyBlocks(_ blocks: MLXArray) -> MLXArray {
        compressBlocks(blocks, fc1: keyFC1, fc2: keyFC2)
    }

    public func compressValueBlocks(_ blocks: MLXArray) -> MLXArray {
        compressBlocks(blocks, fc1: valueFC1, fc2: valueFC2)
    }

    public func compressKeys(_ keys: MLXArray) throws(BasaltError) -> MLXArray {
        compressKeyBlocks(try extractBlocks(keys))
    }

    public func compressValues(_ values: MLXArray) throws(BasaltError) -> MLXArray {
        compressValueBlocks(try extractBlocks(values))
    }

    public func compress(keys: MLXArray, values: MLXArray) throws(BasaltError) -> (keys: MLXArray, values: MLXArray) {
        let kBlocks = try extractBlocks(keys)
        let vBlocks = try extractBlocks(values)
        guard kBlocks.shape == vBlocks.shape else {
            throw BasaltError.invalidRequestStructure(
                details: "NSACompressionMLP keys shape \(keys.shape) does not match values shape \(values.shape)"
            )
        }
        return (compressKeyBlocks(kBlocks), compressValueBlocks(vBlocks))
    }

    public func callAsFunction(
        keys: MLXArray,
        values: MLXArray
    ) throws(BasaltError) -> (keys: MLXArray, values: MLXArray) {
        try compress(keys: keys, values: values)
    }

    func compressUnchecked(keys: MLXArray, values: MLXArray) -> (keys: MLXArray, values: MLXArray) {
        let kBlocks = extractBlocksUnchecked(keys)
        let vBlocks = extractBlocksUnchecked(values)
        return (compressKeyBlocks(kBlocks), compressValueBlocks(vBlocks))
    }

    private func extractBlocksUnchecked(_ tensor: MLXArray) -> MLXArray {
        let is4D = tensor.ndim == 4
        let batch = is4D ? tensor.dim(0) : 1
        let kvHeads = is4D ? tensor.dim(1) : tensor.dim(0)
        let seqLen = tensor.dim(-2)
        let x4D = is4D ? tensor : tensor.reshaped(1, kvHeads, seqLen, headDim)
        guard seqLen > 0 else {
            return MLXArray.zeros([batch, kvHeads, 0, blockSize, headDim], dtype: tensor.dtype)
        }
        let numBlocks: Int
        if seqLen <= blockSize {
            numBlocks = 1
        } else {
            let tail = seqLen - blockSize
            let (q, r) = tail.quotientAndRemainder(dividingBy: blockStride)
            numBlocks = 1 + q + (r > 0 ? 1 : 0)
        }
        let paddedLen = (numBlocks - 1) * blockStride + blockSize
        let padRight = paddedLen - seqLen
        let padded = padRight > 0
            ? MLX.padded(x4D, widths: [0, 0, IntOrPair((0, padRight)), 0])
            : x4D
        if blockStride == blockSize {
            return padded.reshaped(batch, kvHeads, numBlocks, blockSize, headDim)
        }
        let starts = MLXArray(Int32(0) ..< Int32(numBlocks)).reshaped(numBlocks, 1) * Int32(blockStride)
        let offsets = MLXArray(Int32(0) ..< Int32(blockSize)).reshaped(1, blockSize)
        let indices = (starts + offsets).reshaped(-1)
        return padded.take(indices, axis: 2).reshaped(batch, kvHeads, numBlocks, blockSize, headDim)
    }

    private func compressBlocks(_ blocks: MLXArray, fc1: Linear, fc2: Linear) -> MLXArray {
        let batch = blocks.dim(0)
        let kvHeads = blocks.dim(1)
        let numBlocks = blocks.dim(2)
        let origType = blocks.dtype
        guard numBlocks > 0 else {
            return MLXArray.zeros([batch, kvHeads, 0, headDim], dtype: origType)
        }
        let paramType = intraBlockPos.dtype
        let work = origType == paramType ? blocks : blocks.asType(paramType)
        let withPos = work + intraBlockPos.reshaped(1, 1, 1, blockSize, headDim)
        let flat = withPos.reshaped(batch, kvHeads, numBlocks, blockSize * headDim)
        let out = fc2(MLXNN.silu(fc1(flat)))
        return origType == paramType ? out : out.asType(origType)
    }
}

public final class NSAGateProjection: Module {
    public let hiddenSize: Int
    public let numHeads: Int

    @ModuleInfo(key: "proj") public var proj: Linear

    public init(hiddenSize: Int, numHeads: Int) throws(BasaltError) {
        guard hiddenSize > 0, numHeads > 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "NSAGateProjection requires positive hiddenSize and numHeads"
            )
        }
        let (outDim, overflow) = numHeads.multipliedReportingOverflow(by: 3)
        guard !overflow else {
            throw BasaltError.invalidRequestStructure(
                details: "NSAGateProjection numHeads * 3 overflowed Int"
            )
        }
        self.hiddenSize = hiddenSize
        self.numHeads = numHeads
        self._proj.wrappedValue = Linear(hiddenSize, outDim, bias: true)
        super.init()
    }

    public func logits(_ hiddenStates: MLXArray) throws(BasaltError) -> MLXArray {
        guard hiddenStates.ndim == 3, hiddenStates.dim(2) == hiddenSize else {
            throw BasaltError.invalidRequestStructure(
                details: "NSAGateProjection expects [B, L, \(hiddenSize)], got \(hiddenStates.shape)"
            )
        }
        return logitsUnchecked(hiddenStates)
    }

    public func callAsFunction(_ hiddenStates: MLXArray) throws(BasaltError) -> MLXArray {
        MLX.sigmoid(try logits(hiddenStates))
    }

    public func splitGates(_ gateTensor: MLXArray) -> (gCmp: MLXArray, gSlc: MLXArray, gWin: MLXArray) {
        (
            gateTensor[0..., 0..., 0..., 0 ..< 1],
            gateTensor[0..., 0..., 0..., 1 ..< 2],
            gateTensor[0..., 0..., 0..., 2 ..< 3]
        )
    }

    func logitsUnchecked(_ hiddenStates: MLXArray) -> MLXArray {
        let batch = hiddenStates.dim(0)
        let seqLen = hiddenStates.dim(1)
        let paramType = proj.weight.dtype
        let work = hiddenStates.dtype == paramType ? hiddenStates : hiddenStates.asType(paramType)
        guard batch > 0, seqLen > 0 else {
            return MLXArray.zeros([batch, numHeads, seqLen, 3], dtype: paramType)
        }
        return proj(work).reshaped(batch, seqLen, numHeads, 3).swappedAxes(1, 2)
    }

    func callAsFunctionUnchecked(_ hiddenStates: MLXArray) -> MLXArray {
        MLX.sigmoid(logitsUnchecked(hiddenStates))
    }
}

public struct NSALearnedBranchOutputs {
    public let output: MLXArray
    public let preProjection: MLXArray
    public let compressed: MLXArray
    public let selected: MLXArray
    public let window: MLXArray
    public let compressionWeights: MLXArray
    public let selectedBlocks: MLXArray
    public let gates: MLXArray
}

public final class NSALearnedAttention: Module {
    public let config: NSALearnedConfig

    @ModuleInfo(key: "q_proj") public var qProj: Linear
    @ModuleInfo(key: "k_proj") public var kProj: Linear
    @ModuleInfo(key: "v_proj") public var vProj: Linear
    @ModuleInfo(key: "o_proj") public var oProj: Linear
    @ModuleInfo(key: "compression_mlp") public var compressionMLP: NSACompressionMLP
    @ModuleInfo(key: "gate_proj") public var gateProj: NSAGateProjection

    public init(config: NSALearnedConfig) throws(BasaltError) {
        try config.validate()
        self.config = config
        let kvDim = config.numKVHeads * config.headDim
        self._qProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: false)
        self._kProj.wrappedValue = Linear(config.hiddenSize, kvDim, bias: false)
        self._vProj.wrappedValue = Linear(config.hiddenSize, kvDim, bias: false)
        self._oProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: false)
        self._compressionMLP.wrappedValue = try NSACompressionMLP(
            blockSize: config.blockSize,
            blockStride: config.blockStride,
            headDim: config.headDim
        )
        self._gateProj.wrappedValue = try NSAGateProjection(
            hiddenSize: config.hiddenSize,
            numHeads: config.numHeads
        )
        super.init()
    }

    public func callAsFunction(_ hiddenStates: MLXArray, useMetal: Bool? = nil) throws(BasaltError) -> MLXArray {
        try forwardDetailed(hiddenStates, useMetal: useMetal).output
    }

    public func forwardDetailed(
        _ hiddenStates: MLXArray,
        useMetal: Bool? = nil
    ) throws(BasaltError) -> NSALearnedBranchOutputs {
        guard hiddenStates.ndim == 3, hiddenStates.dim(2) == config.hiddenSize else {
            throw BasaltError.invalidRequestStructure(
                details: "NSALearnedAttention expects [B, L, \(config.hiddenSize)], got \(hiddenStates.shape)"
            )
        }
        return forwardDetailedUnchecked(hiddenStates, useMetal: useMetal ?? !training)
    }

    func forwardUnchecked(_ hiddenStates: MLXArray, useMetal: Bool) -> MLXArray {
        forwardDetailedUnchecked(hiddenStates, useMetal: useMetal).output
    }
}

extension NSALearnedAttention {
    func forwardDetailedUnchecked(_ hiddenStates: MLXArray, useMetal: Bool) -> NSALearnedBranchOutputs {
        let batch = hiddenStates.dim(0)
        let seqLen = hiddenStates.dim(1)
        let origType = hiddenStates.dtype
        guard batch > 0, seqLen > 0 else {
            return emptyOutputs(batch: batch, seqLen: seqLen, dtype: origType)
        }
        let paramType = qProj.weight.dtype
        let x = origType == paramType ? hiddenStates : hiddenStates.asType(paramType)
        let q = qProj(x).reshaped(batch, seqLen, config.numHeads, config.headDim).swappedAxes(1, 2).asType(.float32)
        let k = kProj(x).reshaped(batch, seqLen, config.numKVHeads, config.headDim).swappedAxes(1, 2).asType(.float32)
        let v = vProj(x).reshaped(batch, seqLen, config.numKVHeads, config.headDim).swappedAxes(1, 2).asType(.float32)

        let totalKVHeads = batch * config.numKVHeads
        let qGrouped = q.reshaped(totalKVHeads, config.gqaGroupSize, seqLen, config.headDim)
        let (kComp, vComp) = compressionMLP.compressUnchecked(keys: k, values: v)
        let (oCmp, pCmp) = computeCompressedBranch(qGrouped: qGrouped, kComp: kComp, vComp: vComp, seqLen: seqLen)
        let selWeights = mapSelectionWeights(compWeights: pCmp, seqLen: seqLen)
        let selectedBlocks = stopGradient(BlockSparseRoutingMetal.selectNSABlocks(
            compWeights: selWeights,
            blockSize: config.blockSize,
            topBlocks: config.topBlocks,
            lK: seqLen,
            causal: config.causal,
            qOffset: 0
        ))
        let oSlc = BlockSparseRoutingMetal.sparseSelectedAttention(
            q: q,
            k: k,
            v: v,
            selectedBlocks: selectedBlocks,
            options: BlockSparseRoutingMetal.SparseOptions(
                blockSize: config.blockSize,
                scale: config.attentionScale,
                causal: config.causal,
                qOffset: 0,
                useMetal: useMetal
            )
        ).asType(.float32)
        let oWin = computeWindowBranch(qGrouped: qGrouped, k: k, v: v, seqLen: seqLen)

        let gates = gateProj.callAsFunctionUnchecked(x).asType(.float32)
        let (gCmp, gSlc, gWin) = gateProj.splitGates(gates)
        let preProjection = gCmp * oCmp + gSlc * oSlc + gWin * oWin
        let merged = preProjection.swappedAxes(1, 2).reshaped(batch, seqLen, config.hiddenSize)
        let projIn = merged.dtype == oProj.weight.dtype ? merged : merged.asType(oProj.weight.dtype)
        let projected = oProj(projIn)
        let output = projected.dtype == origType ? projected : projected.asType(origType)
        return NSALearnedBranchOutputs(
            output: output,
            preProjection: preProjection,
            compressed: oCmp,
            selected: oSlc,
            window: oWin,
            compressionWeights: pCmp,
            selectedBlocks: selectedBlocks,
            gates: gates
        )
    }

    private func emptyOutputs(batch: Int, seqLen: Int, dtype: DType) -> NSALearnedBranchOutputs {
        let zeroOut = MLXArray.zeros([batch, seqLen, config.hiddenSize], dtype: dtype)
        let zeroHeads = MLXArray.zeros([batch, config.numHeads, seqLen, config.headDim], dtype: .float32)
        return NSALearnedBranchOutputs(
            output: zeroOut,
            preProjection: zeroHeads,
            compressed: zeroHeads,
            selected: zeroHeads,
            window: zeroHeads,
            compressionWeights: MLXArray.zeros([batch * config.numKVHeads, config.gqaGroupSize, seqLen, 0], dtype: .float32),
            selectedBlocks: MLXArray.zeros([batch * config.numKVHeads, seqLen, 0], type: Int32.self),
            gates: MLXArray.zeros([batch, config.numHeads, seqLen, 3], dtype: .float32)
        )
    }
}

extension NSALearnedAttention {
    private func computeCompressedBranch(
        qGrouped: MLXArray,
        kComp: MLXArray,
        vComp: MLXArray,
        seqLen: Int
    ) -> (output: MLXArray, weights: MLXArray) {
        let totalKVHeads = qGrouped.dim(0)
        let batch = totalKVHeads / config.numKVHeads
        let numCompBlocks = kComp.dim(2)
        let k3D = kComp.asType(.float32).reshaped(totalKVHeads, numCompBlocks, config.headDim)
        let v3D = vComp.asType(.float32).reshaped(totalKVHeads, numCompBlocks, config.headDim)
        let logits = matmul(qGrouped, k3D.expandedDimensions(axis: 1).swappedAxes(-1, -2)) * config.attentionScale
        let weights: MLXArray
        if config.causal {
            let qPos = MLXArray(Int32(0) ..< Int32(seqLen)).reshaped(1, 1, seqLen, 1)
            let blockIds = MLXArray(Int32(0) ..< Int32(numCompBlocks)).reshaped(1, 1, 1, numCompBlocks)
            let blockEnd = MLX.minimum(
                blockIds * Int32(config.blockStride) + Int32(config.blockSize),
                MLXArray(Int32(seqLen))
            ) - Int32(1)
            weights = Self.maskedSoftmax(logits, valid: blockEnd .<= qPos)
        } else {
            weights = Self.maskedSoftmax(logits, valid: logits .!= MLXArray(-Float.infinity))
        }
        let output = matmul(weights, v3D.expandedDimensions(axis: 1))
            .reshaped(batch, config.numHeads, seqLen, config.headDim)
        return (output, weights)
    }

    private func mapSelectionWeights(compWeights: MLXArray, seqLen: Int) -> MLXArray {
        guard config.blockStride < config.blockSize else {
            return compWeights
        }
        let numComp = compWeights.dim(3)
        let numSel = (seqLen + config.blockSize - 1) / config.blockSize
        guard let overlapHost = try? NSALearnedCore.blockOverlapWeights(
            seqLen: seqLen,
            blockSize: config.blockSize,
            stride: config.blockStride
        ), overlapHost.count == numComp * numSel else {
            return compWeights
        }
        let overlap = MLXArray(overlapHost, [numComp, numSel])
        return matmul(stopGradient(compWeights), overlap)
    }

    private func computeWindowBranch(
        qGrouped: MLXArray,
        k: MLXArray,
        v: MLXArray,
        seqLen: Int
    ) -> MLXArray {
        let totalKVHeads = qGrouped.dim(0)
        let batch = totalKVHeads / config.numKVHeads
        let k4D = k.reshaped(totalKVHeads, 1, seqLen, config.headDim)
        let v4D = v.reshaped(totalKVHeads, 1, seqLen, config.headDim)
        let scores = matmul(qGrouped, k4D.swappedAxes(-1, -2)) * config.attentionScale
        let qPos = MLXArray(Int32(0) ..< Int32(seqLen)).reshaped(1, 1, seqLen, 1)
        let kPos = MLXArray(Int32(0) ..< Int32(seqLen)).reshaped(1, 1, 1, seqLen)
        let valid: MLXArray
        if config.causal {
            valid = (kPos .<= qPos) .&& (kPos .> (qPos - Int32(clamping: config.slidingWindow)))
        } else {
            let left = Int32(clamping: (config.slidingWindow - 1) / 2)
            let right = Int32(clamping: config.slidingWindow - 1) - left
            valid = (kPos .>= (qPos - left)) .&& (kPos .<= (qPos + right))
        }
        let weights = Self.maskedSoftmax(scores, valid: valid)
        return matmul(weights, v4D).reshaped(batch, config.numHeads, seqLen, config.headDim)
    }

    static func maskedSoftmax(_ scores: MLXArray, valid: MLXArray) -> MLXArray {
        let active = valid .&& (scores .!= MLXArray(-Float.infinity))
        let hasValid = active.any(axis: -1, keepDims: true)
        let masked = MLX.where(active, scores, MLXArray(-Float.infinity))
        let safe = MLX.where(hasValid, masked, MLXArray(Float(0)))
        return MLX.where(hasValid, softmax(safe, axis: -1), MLXArray(Float(0)))
    }
}

public struct NSALearnedStepReport: Sendable, Equatable {
    public let loss: Float
    public let compressionGradNorm: Float
    public let gateGradNorm: Float

    public init(loss: Float, compressionGradNorm: Float, gateGradNorm: Float) {
        self.loss = loss
        self.compressionGradNorm = compressionGradNorm
        self.gateGradNorm = gateGradNorm
    }
}

public enum NSALearnedTrainer {
    public static func trainingStep(
        model: NSALearnedAttention,
        hiddenStates: MLXArray,
        targets: MLXArray,
        optimizer: some Optimizer
    ) throws(BasaltError) -> NSALearnedStepReport {
        guard hiddenStates.ndim == 3,
              hiddenStates.dim(0) > 0,
              hiddenStates.dim(1) > 0,
              hiddenStates.dim(2) == model.config.hiddenSize
        else {
            throw BasaltError.invalidRequestStructure(
                details: "NSALearnedTrainer expects non-empty [B, L, \(model.config.hiddenSize)] hiddenStates"
            )
        }
        guard targets.shape == hiddenStates.shape else {
            throw BasaltError.invalidRequestStructure(
                details: "NSALearnedTrainer targets shape \(targets.shape) must match hiddenStates \(hiddenStates.shape)"
            )
        }
        eval(model, hiddenStates, targets)
        let stepFn = valueAndGrad(model: model) { (layer: NSALearnedAttention, arrays: [MLXArray]) -> [MLXArray] in
            let pred = layer.forwardUnchecked(arrays[0], useMetal: false)
            let diff = pred.asType(.float32) - arrays[1].asType(.float32)
            return [MLX.square(diff).mean()]
        }
        let (values, grads) = stepFn(model, [hiddenStates, targets])
        eval(values, grads)
        let lossValue = values[0].item(Float.self)
        let (compNorm, gateNorm, gradsFinite) = gradientDiagnostics(grads)
        guard lossValue.isFinite, gradsFinite else {
            throw BasaltError.nonFiniteLogits
        }
        optimizer.update(model: model, gradients: grads)
        eval(model, optimizer)
        return NSALearnedStepReport(
            loss: lossValue,
            compressionGradNorm: compNorm,
            gateGradNorm: gateNorm
        )
    }

    private static func gradientDiagnostics(_ grads: ModuleParameters) -> (Float, Float, Bool) {
        var compSq: Float = 0
        var gateSq: Float = 0
        var allFinite = true
        for (key, grad) in grads.flattened() {
            if !isFinite(grad).all().item(Bool.self) {
                allFinite = false
                continue
            }
            let normSq = sum(square(grad.asType(.float32))).item(Float.self)
            if !normSq.isFinite {
                allFinite = false
                continue
            }
            if key.hasPrefix("compression_mlp.") {
                compSq += normSq
            } else if key.hasPrefix("gate_proj.") {
                gateSq += normSq
            }
        }
        return (compSq.squareRoot(), gateSq.squareRoot(), allFinite)
    }
}
