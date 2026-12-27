import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class DFlashResidualProbe: ForwardProbe {
    private(set) var lastResidual: MLXArray?

    func residual(layer _: Int, _ hidden: MLXArray) -> MLXArray {
        lastResidual = hidden
        return hidden
    }

    func attentionWeights(layer _: Int, _: MLXArray) {}
    func wantsAttention(layer _: Int) -> Bool { false }
    func headMask(layer _: Int) -> MLXArray? { nil }
    func routerLogits(layer _: Int, _: MLXArray) {}
    func expertMask(layer _: Int) -> MLXArray? { nil }
}

public struct LanguageModelDFlashTarget: DFlashTargetModel {
    public let model: any LanguageModel
    public let hiddenSize: Int

    public init(_ model: any LanguageModel, hiddenSize: Int) {
        self.model = model
        self.hiddenSize = max(1, hiddenSize)
    }

    public func newCache() throws -> [any KVCache] { try model.newCache(parameters: nil) }

    public func forwardWithHidden(tokens: MLXArray, cache: [any KVCache]?) -> (logits: MLXArray, hiddenStates: MLXArray) {
        let probe = DFlashResidualProbe()
        let output = withBasaltForwardProbe(probe) { model(LMInput.Text(tokens: tokens), cache: cache, state: nil) }
        if let residual = probe.lastResidual {
            return (output.logits, residual)
        }
        return (output.logits, MLXArray.zeros([tokens.dim(0), tokens.dim(-1), hiddenSize], type: Float.self))
    }

    public func trimCache(_ cache: [any KVCache], count: Int) {
        guard count > 0 else { return }
        _ = trimPromptCache(cache, numTokens: count)
    }
}

extension DFlashAttention {
    struct BlockMaskSpec {
        let blockLen: Int
        let ctxLen: Int
        let queryOffset: Int
        let floorPos: Int
        let window: Int
        let causalWithinBlock: Bool
        var isFullAttention: Bool = false
        let dtype: DType
    }

    struct CachedAttentionMask {
        let ctxLen: Int
        let dtype: DType
        let mask: MLXFast.ScaledDotProductAttentionMaskMode
    }

    struct RingAttendInputs {
        let q: MLXArray
        let kBlk: MLXArray
        let vBlk: MLXArray
        let ringCache: DFlashRingKVCache
        let layerIndex: Int
        let queryOffset: Int
        let outDType: DType
        let useMetalAttention: Bool
        let sharedMask: CachedAttentionMask?
    }

    static func blockAttentionMask(_ spec: BlockMaskSpec) -> MLXFast.ScaledDotProductAttentionMaskMode {
        let totalLen = spec.ctxLen + spec.blockLen
        guard totalLen > 0, spec.blockLen > 0, totalLen <= Int(Int32.max / 2) else { return .none }
        let s = max(0, spec.queryOffset)
        let lo = max(0, s - spec.ctxLen)
        let ctxAllAllowed = spec.ctxLen == 0 || (
            lo >= spec.floorPos && (spec.isFullAttention || lo > (s + spec.blockLen - 1 - spec.window))
        )
        if !spec.causalWithinBlock && ctxAllAllowed {
            return .none
        }
        let rows = MLXArray(Int32(0) ..< Int32(spec.blockLen)).reshaped(1, 1, spec.blockLen, 1)
        let cols = MLXArray(Int32(0) ..< Int32(totalLen)).reshaped(1, 1, 1, totalLen)
        let isCtx = cols .< Int32(spec.ctxLen)
        let absPos = Int32(lo) + cols
        let ctxOk: MLXArray
        if spec.isFullAttention {
            ctxOk = absPos .>= Int32(spec.floorPos)
        } else {
            let minAllowed = Int32(s - spec.window) + rows
            ctxOk = (absPos .>= Int32(spec.floorPos)) .&& (absPos .> minAllowed)
        }
        let blkOk: MLXArray = spec.causalWithinBlock
            ? ((cols - Int32(spec.ctxLen)) .<= rows)
            : MLXArray(true)
        let allowed = MLX.where(isCtx, ctxOk, blkOk)
        return .array(MLX.where(
            allowed,
            MLXArray(Float(0), dtype: spec.dtype),
            MLXArray(-Float.infinity, dtype: spec.dtype)
        ))
    }

    func projectContextKV(
        _ context: MLXArray,
        startPos: Int,
        ringCache: DFlashRingKVCache,
        layerIndex: Int
    ) {
        let count = context.dim(1)
        guard count > 0 else { return }
        let rawK = kNorm(wk(context).reshaped(1, count, numKVHeads, headDim)).transposed(0, 2, 1, 3)
        let kRoped = rope(rawK, offset: startPos)
        let projV = wv(context).reshaped(1, count, numKVHeads, headDim).transposed(0, 2, 1, 3)
        ringCache.writeLinearRows(layer: layerIndex, keys: kRoped, values: projV, startPos: startPos)
    }
}

extension DFlashAttention {
    package func usesMetalRingAttention(q: MLXArray, useMetalAttention: Bool) -> Bool {
        guard useMetalAttention, !isFullAttention, Device.defaultDevice() == .gpu,
              q.ndim == 4, q.dim(0) == 1, q.dim(2) > 0, q.dim(2) <= 8,
              headDim > 0, headDim <= 128
        else { return false }
        return q.dtype == .float16 || q.dtype == .bfloat16 || q.dtype == .float32
    }

    private static func metalAttentionOperand(_ array: MLXArray) -> MLXArray {
        array.dtype == .bfloat16 ? array.asType(.float16) : array
    }

    private func tryMetalRingAttention(_ inp: RingAttendInputs) -> MLXArray? {
        guard usesMetalRingAttention(q: inp.q, useMetalAttention: inp.useMetalAttention) else { return nil }
        let blockLen = inp.q.dim(2)
        let (kCtxRaw, vCtxRaw) = inp.ringCache.readWindowedKV(layer: inp.layerIndex, anchorPos: inp.queryOffset)
        let window = min(attentionWindow, inp.ringCache.window)
        let lo = max(max(0, inp.queryOffset - (window - 1)), inp.ringCache.floor)
        let expectedCtx = max(0, inp.queryOffset - lo)
        let rawCtxLen = kCtxRaw.dim(2)
        guard rawCtxLen >= expectedCtx else { return nil }
        let kCtx = rawCtxLen > expectedCtx ? kCtxRaw[0..., 0..., (rawCtxLen - expectedCtx)..., 0...] : kCtxRaw
        let vCtx = rawCtxLen > expectedCtx ? vCtxRaw[0..., 0..., (rawCtxLen - expectedCtx)..., 0...] : vCtxRaw
        guard let gpuOut = DFlash2MetalKernels.windowedAttentionDual(
            DFlash2MetalKernels.WindowedAttentionRequest(
                q: Self.metalAttentionOperand(inp.q[0].transposed(1, 0, 2)),
                kCtx: Self.metalAttentionOperand(kCtx[0].transposed(1, 0, 2)),
                vCtx: Self.metalAttentionOperand(vCtx[0].transposed(1, 0, 2)),
                kBlk: Self.metalAttentionOperand(inp.kBlk[0].transposed(1, 0, 2)),
                vBlk: Self.metalAttentionOperand(inp.vBlk[0].transposed(1, 0, 2)),
                anchorPos: inp.queryOffset,
                floorPos: inp.ringCache.floor,
                window: window,
                causalWithinBlock: causalWithinBlock
            )
        ) else { return nil }
        return gpuOut.f32.reshaped(1, blockLen, -1).asType(inp.outDType)
    }

    func attendWithRing(_ inp: RingAttendInputs) -> MLXArray {
        let batch = inp.q.dim(0)
        let blockLen = inp.q.dim(2)
        if let metalOut = tryMetalRingAttention(inp) {
            return metalOut
        }
        let combined = inp.ringCache.readWindowedKVWithBlock(
            layer: inp.layerIndex,
            anchorPos: inp.queryOffset,
            kBlk: inp.kBlk,
            vBlk: inp.vBlk
        )
        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode
        if let cached = inp.sharedMask, cached.ctxLen == combined.ctxLen, cached.dtype == inp.q.dtype {
            maskMode = cached.mask
        } else {
            maskMode = Self.blockAttentionMask(
                BlockMaskSpec(
                    blockLen: blockLen,
                    ctxLen: combined.ctxLen,
                    queryOffset: inp.queryOffset,
                    floorPos: inp.ringCache.floor,
                    window: min(attentionWindow, inp.ringCache.window),
                    causalWithinBlock: causalWithinBlock,
                    isFullAttention: isFullAttention,
                    dtype: inp.q.dtype
                )
            )
        }
        let attended = MLXFast.scaledDotProductAttention(
            queries: inp.q, keys: combined.keys, values: combined.values, scale: scale, mask: maskMode
        )
        return attended.transposed(0, 2, 1, 3).reshaped(batch, blockLen, -1)
    }

    func forwardWithRing(
        _ x: MLXArray,
        ringCache: DFlashRingKVCache,
        layerIndex: Int,
        queryOffset: Int,
        useMetalAttention: Bool = true,
        sharedMask: CachedAttentionMask? = nil
    ) -> MLXArray {
        let (batch, blockLen) = (x.dim(0), x.dim(1))
        let rawQ = qNorm(wq(x).reshaped(batch, blockLen, numHeads, headDim)).transposed(0, 2, 1, 3)
        let q = rope(rawQ, offset: max(0, queryOffset))
        let rawKBlk = kNorm(wk(x).reshaped(batch, blockLen, numKVHeads, headDim)).transposed(0, 2, 1, 3)
        let kBlk = rope(rawKBlk, offset: max(0, queryOffset))
        let vBlk = wv(x).reshaped(batch, blockLen, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let attended = attendWithRing(RingAttendInputs(
            q: q, kBlk: kBlk, vBlk: vBlk,
            ringCache: ringCache, layerIndex: layerIndex, queryOffset: queryOffset,
            outDType: x.dtype, useMetalAttention: useMetalAttention, sharedMask: sharedMask
        ))
        return wo(attended)
    }
}

extension DFlashLayer {
    func forwardAttentionBranch(_ x: MLXArray, context: MLXArray, queryOffset: Int) -> MLXArray {
        let xn = inputLayerNorm(x)
        guard let attentionConv else {
            return x + attention(xn, context: context, queryOffset: queryOffset)
        }
        let dyn = attentionConv.projectDynamicKernels(xn)
        let xc = attentionConv.applyBranch(xn, branch: 0, dyn: dyn)
        let attnOut = attention(xc, context: context, queryOffset: queryOffset)
        return attentionConv.applyBranch(attnOut, branch: 1, dyn: dyn, residual: x)
    }

    func forwardMLPBranch(_ h: MLXArray) -> MLXArray {
        let xn = postAttentionLayerNorm(h)
        guard let mlpConv else {
            return h + mlp(xn)
        }
        let dyn = mlpConv.projectDynamicKernels(xn)
        let xc = mlpConv.applyBranch(xn, branch: 0, dyn: dyn)
        let mlpOut = mlp(xc)
        return mlpConv.applyBranch(mlpOut, branch: 1, dyn: dyn, residual: h)
    }

    func forwardWithRing(
        _ x: MLXArray,
        ringCache: DFlashRingKVCache,
        layerIndex: Int,
        queryOffset: Int,
        useMetalAttention: Bool = true,
        sharedMask: DFlashAttention.CachedAttentionMask? = nil
    ) -> MLXArray {
        let xn = inputLayerNorm(x)
        let h: MLXArray
        if let attentionConv {
            let dyn = attentionConv.projectDynamicKernels(xn)
            let xc = attentionConv.applyBranch(xn, branch: 0, dyn: dyn)
            let attnOut = attention.forwardWithRing(
                xc, ringCache: ringCache, layerIndex: layerIndex, queryOffset: queryOffset,
                useMetalAttention: useMetalAttention, sharedMask: sharedMask
            )
            h = attentionConv.applyBranch(attnOut, branch: 1, dyn: dyn, residual: x)
        } else {
            h = x + attention.forwardWithRing(
                xn, ringCache: ringCache, layerIndex: layerIndex, queryOffset: queryOffset,
                useMetalAttention: useMetalAttention, sharedMask: sharedMask
            )
        }
        return forwardMLPBranch(h)
    }
}

package final class DFlash2MMALinear: QuantizedLinear, UntracedModule {
    private var fragment: DFlash2FragmentMatrix?

    package init(replacing layer: QuantizedLinear, fragment: DFlash2FragmentMatrix) {
        self.fragment = fragment
        super.init(
            weight: layer.weight, bias: layer.bias, scales: layer.scales, biases: layer.biases,
            groupSize: layer.groupSize, bits: layer.bits
        )
        freeze()
        train(false)
    }

    package var hasActiveFragment: Bool { fragment != nil }

    package static func repackEntryIfEligible(
        slice: Data,
        entry: DF2PTensorEntry,
        into matrices: inout [String: DFlash2FragmentMatrix]
    ) throws(BasaltError) {
        guard entry.dtype == "q4_0",
              entry.rows > 0, entry.rows.isMultiple(of: 8),
              entry.cols > 0, entry.cols.isMultiple(of: 32)
        else { return }
        let prefix = entry.name.hasSuffix(".weight")
            ? String(entry.name.dropLast(".weight".count))
            : entry.name
        matrices[prefix] = try DFlash2FragmentRepacker.repackQ4_0(Data(slice), rows: entry.rows, k: entry.cols)
    }

    @discardableResult
    package override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        fragment = nil
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard !training,
              let fragment,
              Device.defaultDevice() == .gpu,
              x.ndim >= 2, x.size > 0,
              x.dtype == .float16 || x.dtype == .bfloat16 || x.dtype == .float32
        else {
            return super.callAsFunction(x)
        }
        let k = x.dim(-1)
        let totalRows = k > 0 ? x.size / k : 0
        guard k == fragment.k, totalRows >= 1, totalRows <= 8,
              let out = DFlash2MMAKernels.matmul(matrix: fragment, xHalf: x.reshaped(totalRows, k))
        else {
            return super.callAsFunction(x)
        }
        let outShape = Array(x.shape.dropLast()) + [fragment.rows]
        let typed = out.reshaped(outShape).asType(x.dtype)
        return bias.map { typed + $0 } ?? typed
    }
}

extension DFlash2DraftModel {
    @discardableResult
    package func installMMAPack(_ pack: DFlash2MMAPack) -> Int {
        guard !pack.layerMatrices.isEmpty else {
            mmaPack = pack
            return 0
        }
        let updates = leafModules().flattened().compactMap { path, module -> (String, Module)? in
            guard let layer = module as? QuantizedLinear,
                  type(of: layer) == QuantizedLinear.self,
                  layer.mode == .affine, layer.globalScale == nil,
                  let fragment = pack.layerMatrices[path],
                  layer.shape.0 == fragment.rows,
                  layer.shape.1 == fragment.k
            else { return nil }
            return (path, DFlash2MMALinear(replacing: layer, fragment: fragment))
        }
        if !updates.isEmpty {
            update(modules: ModuleChildren.unflattened(updates))
            invalidateCompiledTraces()
        }
        mmaPack = pack
        return updates.count
    }
}
