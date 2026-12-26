import Foundation
import MLX
import MLXLMCommon
import MLXNN

private final class BailingDenseWeightHolder: Module {
    @ParameterInfo(key: "weight_t") var weightT: MLXArray

    init(_ weightT: MLXArray) {
        self._weightT.wrappedValue = weightT
        super.init()
        freeze()
    }
}

package final class BailingFusedLinearGroup: CompiledTraceInvalidating {
    private var prepared = false
    private var quantizedModule: QuantizedLinear?
    private var denseHolder: BailingDenseWeightHolder?
    private var splitIndices: [Int] = []

    package init() {}

    package var traceState: [Module] {
        if let quantizedModule { return [quantizedModule] }
        if let denseHolder { return [denseHolder] }
        return []
    }

    package func invalidate() {
        prepared = false
        quantizedModule = nil
        denseHolder = nil
        splitIndices = []
    }

    package func prepare(_ linears: [Linear], training: Bool) {
        guard !training, !BailingHybridMoERouterKernel.isDisabled, !prepared else { return }
        build(linears)
        prepared = true
    }

    package func project(_ x: MLXArray, linears: [Linear], training: Bool, maxRows: Int = 4) -> [MLXArray]? {
        guard !training, !BailingHybridMoERouterKernel.isDisabled else { return nil }
        if !prepared {
            build(linears)
            prepared = true
        }
        if let denseHolder {
            return split(matmul(x, denseHolder.weightT), indices: splitIndices, axis: -1)
        }
        guard let quantizedModule, x.ndim > 0, x.dim(-1) > 0 else { return nil }
        let rows = x.size / x.dim(-1)
        guard rows >= 1, rows <= maxRows else { return nil }
        return split(quantizedModule(x), indices: splitIndices, axis: -1)
    }

    private func build(_ linears: [Linear]) {
        guard linears.count >= 2, linears.allSatisfy({ $0.bias == nil }) else { return }
        if let fused = buildQuantized(linears) {
            quantizedModule = fused.module
            splitIndices = fused.splits
            return
        }
        if let dense = buildDense(linears) {
            denseHolder = dense.holder
            splitIndices = dense.splits
        }
    }

    private func buildQuantized(_ linears: [Linear]) -> (module: QuantizedLinear, splits: [Int])? {
        let qlID = ObjectIdentifier(QuantizedLinear.self)
        guard linears.allSatisfy({ ObjectIdentifier(type(of: $0)) == qlID }) else { return nil }
        let items = linears.compactMap { $0 as? QuantizedLinear }
        guard items.count == linears.count else { return nil }
        let first = items[0]
        let hasBiases = first.biases != nil
        guard first.globalScale == nil,
              items.allSatisfy({
                  $0.globalScale == nil
                      && $0.groupSize == first.groupSize
                      && $0.bits == first.bits
                      && $0.mode == first.mode
                      && $0.weight.dim(1) == first.weight.dim(1)
                      && $0.scales.dtype == first.scales.dtype
                      && ($0.biases != nil) == hasBiases
                      && $0.biases?.dtype == first.biases?.dtype
              })
        else { return nil }
        let weight = concatenated(items.map(\.weight), axis: 0)
        let scales = concatenated(items.map(\.scales), axis: 0)
        let biases = hasBiases ? concatenated(items.compactMap(\.biases), axis: 0) : nil
        if let biases { eval(weight, scales, biases) } else { eval(weight, scales) }
        let fused = QuantizedLinear(
            weight: weight, bias: nil, scales: scales, biases: biases,
            groupSize: first.groupSize, bits: first.bits, mode: first.mode
        )
        fused.freeze()
        return (fused, Self.cumulativeSplits(items.map { $0.weight.dim(0) }))
    }

    private func buildDense(_ linears: [Linear]) -> (holder: BailingDenseWeightHolder, splits: [Int])? {
        let linID = ObjectIdentifier(Linear.self)
        guard linears.allSatisfy({ ObjectIdentifier(type(of: $0)) == linID }) else { return nil }
        let first = linears[0]
        guard linears.allSatisfy({
            $0.weight.dtype == first.weight.dtype && $0.weight.dim(1) == first.weight.dim(1)
        }) else { return nil }
        let weightT = contiguous(concatenated(linears.map(\.weight), axis: 0).transposed())
        eval(weightT)
        return (BailingDenseWeightHolder(weightT), Self.cumulativeSplits(linears.map { $0.weight.dim(0) }))
    }

    private static func cumulativeSplits(_ widths: [Int]) -> [Int] {
        var splits: [Int] = []
        splits.reserveCapacity(max(0, widths.count - 1))
        var running = 0
        for width in widths.dropLast() {
            running += width
            splits.append(running)
        }
        return splits
    }
}

private final class BailingDenseMLASlices: Module {
    @ParameterInfo(key: "w_nope") var wNope: MLXArray?
    @ParameterInfo(key: "w_v_t") var wVT: MLXArray

    init(wNope: MLXArray?, wVT: MLXArray) {
        self._wNope.wrappedValue = wNope
        self._wVT.wrappedValue = wVT
        super.init()
        freeze()
    }
}

package final class BailingHybridMLAAbsorptionCache: CompiledTraceInvalidating {
    private var prepared = false
    private var qEmbed: BasaltQuantizedMultiLinear?
    private var qUnembed: BasaltQuantizedMultiLinear?
    private var denseSlices: BailingDenseMLASlices?
    private var globalScale: MLXArray?

    package init() {}

    package var traceState: [Module] {
        var list: [Module] = []
        if let qEmbed { list.append(qEmbed) }
        if let qUnembed { list.append(qUnembed) }
        if let denseSlices { list.append(denseSlices) }
        return list
    }

    package func invalidate() {
        prepared = false
        qEmbed = nil
        qUnembed = nil
        denseSlices = nil
        globalScale = nil
    }

    package func prepare(kvBProj: Linear, heads: Int, nopeDim: Int, vDim: Int, training: Bool) {
        guard !training, !BailingHybridMoERouterKernel.isDisabled, !prepared else { return }
        prepared = true
        guard BailingHybridMLAAbsorption.canAbsorb(kvBProj) else { return }
        let rowsPerHead = nopeDim + vDim
        if let q = kvBProj as? QuantizedLinear {
            guard q.globalScale == nil else { return }
            func slice(_ array: MLXArray, range: Range<Int>) -> MLXArray {
                contiguous(array.reshaped(heads, rowsPerHead, -1)[0..., range, 0...])
            }
            var toEval: [MLXArray] = []
            if nopeDim > 0 {
                let wQ = slice(q.weight, range: 0 ..< nopeDim)
                let sQ = slice(q.scales, range: 0 ..< nopeDim)
                let bQ = q.biases.map { slice($0, range: 0 ..< nopeDim) }
                toEval += [wQ, sQ] + (bQ.map { [$0] } ?? [])
                qEmbed = BasaltQuantizedMultiLinear(weight: wQ, scales: sQ, biases: bQ, groupSize: q.groupSize, bits: q.bits, mode: q.mode)
            }
            let wV = slice(q.weight, range: nopeDim ..< rowsPerHead)
            let sV = slice(q.scales, range: nopeDim ..< rowsPerHead)
            let bV = q.biases.map { slice($0, range: nopeDim ..< rowsPerHead) }
            toEval += [wV, sV] + (bV.map { [$0] } ?? [])
            eval(toEval)
            qUnembed = BasaltQuantizedMultiLinear(weight: wV, scales: sV, biases: bV, groupSize: q.groupSize, bits: q.bits, mode: q.mode)
            globalScale = q.globalScale
            return
        }
        let shaped = kvBProj.weight.reshaped(heads, rowsPerHead, -1)
        let wNope = nopeDim > 0 ? contiguous(shaped[0..., 0 ..< nopeDim, 0...]) : nil
        let wVT = contiguous(shaped[0..., nopeDim ..< rowsPerHead, 0...].swappedAxes(-1, -2))
        if let wNope { eval(wNope, wVT) } else { eval(wVT) }
        denseSlices = BailingDenseMLASlices(wNope: wNope, wVT: wVT)
    }

    package func embedQuery(_ qNope: MLXArray) -> MLXArray? {
        if let qEmbed {
            let projected = qEmbed(qNope, transpose: false)
            return applyGlobalScale(projected)
        }
        if let wNope = denseSlices?.wNope {
            return matmul(qNope, wNope)
        }
        return nil
    }

    package func unembedOutput(_ latent: MLXArray) -> MLXArray? {
        if let qUnembed {
            let projected = qUnembed(latent, transpose: true)
            return applyGlobalScale(projected)
        }
        if let denseSlices {
            return matmul(latent, denseSlices.wVT)
        }
        return nil
    }

    private func applyGlobalScale(_ value: MLXArray) -> MLXArray {
        guard let globalScale else { return value }
        return (value * (globalScale / BailingHybridMLAAbsorption.nvfp4ScaleDivisor)).asType(value.dtype)
    }
}

package final class BailingHybridGateWeightCache: CompiledTraceInvalidating {
    private var prepared = false
    private var holder: BailingDenseWeightHolder?

    package init() {}

    package var traceState: [Module] {
        holder.map { [$0] } ?? []
    }

    package func invalidate() {
        prepared = false
        holder = nil
    }

    package func prepare(weight: MLXArray, training: Bool) {
        guard !training, !BailingHybridMoERouterKernel.isDisabled, !prepared else { return }
        prepared = true
        guard weight.ndim == 2 else { return }
        let weightF32T = contiguous(weight.asType(.float32).T)
        eval(weightF32T)
        holder = BailingDenseWeightHolder(weightF32T)
    }

    package func project(_ x: MLXArray, weight: MLXArray, training: Bool) -> MLXArray {
        if !training, !BailingHybridMoERouterKernel.isDisabled {
            if !prepared {
                prepare(weight: weight, training: training)
            }
            if let holder {
                return matmul(x.asType(.float32), holder.weightT)
            }
        }
        return matmul(x.asType(.float32), weight.asType(.float32).T)
    }
}
