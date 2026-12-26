import Foundation
import MLX
import MLXLMCommon
import MLXNN

let deepseekCompiledClippedSiluProduct: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { gate, up in
    clip(gate * sigmoid(gate), min: -100, max: 100) * up
}

let deepseekCompiledWeightedSumWithShared: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { outputs, weights, shared in
    (outputs * MLX.expandedDimensions(weights, axis: -1)).sum(axis: -2).asType(outputs.dtype) + shared
}

private final class DenseTransposedWeightHolder: Module {
    @ParameterInfo(key: "weight_t") var weightT: MLXArray

    init(_ weightT: MLXArray) {
        self._weightT.wrappedValue = weightT
        super.init()
        freeze()
    }
}

final class DeepseekFusedLinearPair: CompiledTraceInvalidating {
    private var prepared = false
    private var quantizedModule: QuantizedLinear?
    private var denseHolder: DenseTransposedWeightHolder?
    private var splitDim = 0

    var traceState: [Module] {
        if let quantizedModule { return [quantizedModule] }
        if let denseHolder { return [denseHolder] }
        return []
    }

    func invalidate() {
        prepared = false
        quantizedModule = nil
        denseHolder = nil
        splitDim = 0
    }

    func prepare(first: Linear, second: Linear, training: Bool) {
        guard !training, !DeepseekV3MoEGateKernel.isDisabled, !prepared else { return }
        build(first: first, second: second)
        prepared = true
    }

    func project(_ x: MLXArray, first: Linear, second: Linear, training: Bool) -> (MLXArray, MLXArray)? {
        guard !training, !DeepseekV3MoEGateKernel.isDisabled else { return nil }
        if !prepared {
            build(first: first, second: second)
            prepared = true
        }
        if let denseHolder {
            let parts = split(matmul(x, denseHolder.weightT), indices: [splitDim], axis: -1)
            return (parts[0], parts[1])
        }
        guard let quantizedModule, x.ndim > 0, x.dim(-1) > 0 else { return nil }
        let rows = x.size / x.dim(-1)
        guard rows >= 1, rows <= 4 else { return nil }
        let combined = quantizedModule(x)
        let parts = split(combined, indices: [splitDim], axis: -1)
        return (parts[0], parts[1])
    }

    private func build(first: Linear, second: Linear) {
        guard first.bias == nil, second.bias == nil else { return }
        if ObjectIdentifier(type(of: first)) == ObjectIdentifier(QuantizedLinear.self),
           ObjectIdentifier(type(of: second)) == ObjectIdentifier(QuantizedLinear.self),
           let q1 = first as? QuantizedLinear,
           let q2 = second as? QuantizedLinear,
           q1.globalScale == nil, q2.globalScale == nil,
           q1.groupSize == q2.groupSize, q1.bits == q2.bits, q1.mode == q2.mode,
           q1.weight.dim(1) == q2.weight.dim(1),
           q1.scales.dtype == q2.scales.dtype, q1.biases?.dtype == q2.biases?.dtype
        {
            let weight = concatenated([q1.weight, q2.weight], axis: 0)
            let scales = concatenated([q1.scales, q2.scales], axis: 0)
            let biases: MLXArray? = if let b1 = q1.biases, let b2 = q2.biases {
                concatenated([b1, b2], axis: 0)
            } else {
                nil
            }
            if let biases { eval(weight, scales, biases) } else { eval(weight, scales) }
            let fused = QuantizedLinear(
                weight: weight, bias: nil, scales: scales, biases: biases,
                groupSize: q1.groupSize, bits: q1.bits, mode: q1.mode
            )
            fused.freeze()
            quantizedModule = fused
            splitDim = q1.weight.dim(0)
            return
        }
        if ObjectIdentifier(type(of: first)) == ObjectIdentifier(Linear.self),
           ObjectIdentifier(type(of: second)) == ObjectIdentifier(Linear.self),
           first.weight.dtype == second.weight.dtype, first.weight.dim(1) == second.weight.dim(1)
        {
            let weightT = contiguous(concatenated([first.weight, second.weight], axis: 0).transposed())
            eval(weightT)
            denseHolder = DenseTransposedWeightHolder(weightT)
            splitDim = first.weight.dim(0)
        }
    }
}

package struct SwitchGateUpGeometry: Sendable {
    package let inputDims: Int
    package let hiddenDims: Int
    package let numExperts: Int

    package init(inputDims: Int, hiddenDims: Int, numExperts: Int) {
        self.inputDims = inputDims
        self.hiddenDims = hiddenDims
        self.numExperts = numExperts
    }
}

package final class BasaltFusedSwitchGateUp: CompiledTraceInvalidating {
    private enum State { case unprepared, preparing, ready, ineligible }

    private var state: State = .unprepared
    private(set) var fused: QuantizedSwitchLinear?
    private var splitDim = 0

    package init() {}

    package var traceState: [Module] {
        fused.map { [$0] } ?? []
    }

    package func invalidate() {
        guard state != .preparing else { return }
        state = .unprepared
        fused = nil
        splitDim = 0
    }

    @discardableResult
    package func prepare(
        gate: SwitchLinear,
        up: SwitchLinear,
        geometry: SwitchGateUpGeometry,
        training: Bool,
        installViews: (QuantizedSwitchLinear, QuantizedSwitchLinear) -> Void
    ) -> Bool {
        guard !training else { return false }
        switch state {
        case .ready: return fused != nil
        case .preparing, .ineligible: return false
        case .unprepared: break
        }
        guard let pair = extractQuantizedPair(gate: gate, up: up, geometry: geometry) else {
            state = .ineligible
            return false
        }
        state = .preparing
        let n = geometry.hiddenDims
        let fusedW = concatenated([pair.gw, pair.uw], axis: 1)
        let fusedS = concatenated([pair.gs, pair.us], axis: 1)
        let fusedB: MLXArray? = if let bg = pair.gb, let bu = pair.ub {
            concatenated([bg, bu], axis: 1)
        } else {
            nil
        }
        if let fusedB { eval(fusedW, fusedS, fusedB) } else { eval(fusedW, fusedS) }
        let combined = QuantizedSwitchLinear(
            weight: fusedW, scales: fusedS, biases: fusedB, bias: nil,
            inputDims: geometry.inputDims, outputDims: 2 * n, numExperts: geometry.numExperts,
            groupSize: pair.groupSize, bits: pair.bits, mode: pair.mode
        )
        let gateView = QuantizedSwitchLinear(
            weight: fusedW[0..., 0 ..< n, 0...], scales: fusedS[0..., 0 ..< n, 0...],
            biases: fusedB.map { $0[0..., 0 ..< n, 0...] }, bias: nil,
            inputDims: geometry.inputDims, outputDims: n, numExperts: geometry.numExperts,
            groupSize: pair.groupSize, bits: pair.bits, mode: pair.mode
        )
        let upView = QuantizedSwitchLinear(
            weight: fusedW[0..., n ..< (2 * n), 0...], scales: fusedS[0..., n ..< (2 * n), 0...],
            biases: fusedB.map { $0[0..., n ..< (2 * n), 0...] }, bias: nil,
            inputDims: geometry.inputDims, outputDims: n, numExperts: geometry.numExperts,
            groupSize: pair.groupSize, bits: pair.bits, mode: pair.mode
        )
        installViews(gateView, upView)
        fused = combined
        splitDim = n
        state = .ready
        return true
    }

    package func project(_ x: MLXArray, indices: MLXArray, sortedIndices: Bool) -> (MLXArray, MLXArray)? {
        guard state == .ready, let fused else { return nil }
        let gateUp = fused(x, indices, sortedIndices: sortedIndices)
        let parts = split(gateUp, indices: [splitDim], axis: -1)
        return (parts[0], parts[1])
    }

    private struct ExtractedPair {
        let gw, uw, gs, us: MLXArray
        let gb, ub: MLXArray?
        let groupSize, bits: Int
        let mode: QuantizationMode
    }

    private func extractQuantizedPair(
        gate: SwitchLinear,
        up: SwitchLinear,
        geometry: SwitchGateUpGeometry
    ) -> ExtractedPair? {
        guard ObjectIdentifier(type(of: gate)) == ObjectIdentifier(QuantizedSwitchLinear.self),
              ObjectIdentifier(type(of: up)) == ObjectIdentifier(QuantizedSwitchLinear.self),
              let qg = gate as? QuantizedSwitchLinear,
              let qu = up as? QuantizedSwitchLinear,
              qg.globalScale == nil, qu.globalScale == nil,
              qg.groupSize == qu.groupSize, qg.bits == qu.bits, qg.mode == qu.mode
        else { return nil }
        let gp = Dictionary(qg.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let upP = Dictionary(qu.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        guard gp["bias"] == nil, upP["bias"] == nil,
              let gw = gp["weight"], let uw = upP["weight"],
              let gs = gp["scales"], let us = upP["scales"],
              gw.ndim == 3, uw.ndim == 3,
              gw.dim(0) == geometry.numExperts, gw.dim(1) == geometry.hiddenDims,
              gw.shape == uw.shape, gs.shape == us.shape, gs.dtype == us.dtype
        else { return nil }
        let gb = gp["biases"]
        let ub = upP["biases"]
        guard (gb != nil) == (ub != nil), gb?.dtype == ub?.dtype, gb?.shape == ub?.shape else {
            return nil
        }
        return ExtractedPair(
            gw: gw, uw: uw, gs: gs, us: us, gb: gb, ub: ub,
            groupSize: qg.groupSize, bits: qg.bits, mode: qg.mode
        )
    }
}

private final class ContiguousDenseMLASlices: Module {
    @ParameterInfo(key: "w_nope") var wNope: MLXArray
    @ParameterInfo(key: "w_v_t") var wVT: MLXArray

    init(wNope: MLXArray, wVT: MLXArray) {
        self._wNope.wrappedValue = wNope
        self._wVT.wrappedValue = wVT
        super.init()
        freeze()
    }
}

final class DeepseekCombinedKvBCache: CompiledTraceInvalidating {
    private var prepared = false
    private var qEmbed: BasaltQuantizedMultiLinear?
    private var qUnembed: BasaltQuantizedMultiLinear?
    private var denseSlices: ContiguousDenseMLASlices?

    var traceState: [Module] {
        if let qEmbed, let qUnembed { return [qEmbed, qUnembed] }
        if let denseSlices { return [denseSlices] }
        return []
    }

    func invalidate() {
        prepared = false
        qEmbed = nil
        qUnembed = nil
        denseSlices = nil
    }

    func prepare(kvBProj: Linear?, mla: BasaltMLAConfig, training: Bool) {
        guard !training, !DeepseekV3MoEGateKernel.isDisabled, !prepared, let kvBProj else { return }
        prepared = true
        guard kvBProj.bias == nil else { return }
        let nope = mla.qkNopeHeadDim
        let rowsPerHead = nope + mla.vHeadDim
        if ObjectIdentifier(type(of: kvBProj)) == ObjectIdentifier(QuantizedLinear.self),
           let q = kvBProj as? QuantizedLinear, q.globalScale == nil
        {
            func slice(_ array: MLXArray, range: Range<Int>) -> MLXArray {
                contiguous(array.reshaped(mla.heads, rowsPerHead, -1)[0..., range, 0...])
            }
            let wQ = slice(q.weight, range: 0 ..< nope)
            let sQ = slice(q.scales, range: 0 ..< nope)
            let bQ = q.biases.map { slice($0, range: 0 ..< nope) }
            let wV = slice(q.weight, range: nope ..< rowsPerHead)
            let sV = slice(q.scales, range: nope ..< rowsPerHead)
            let bV = q.biases.map { slice($0, range: nope ..< rowsPerHead) }
            eval([wQ, sQ, wV, sV] + [bQ, bV].compactMap { $0 })
            qEmbed = BasaltQuantizedMultiLinear(weight: wQ, scales: sQ, biases: bQ, groupSize: q.groupSize, bits: q.bits, mode: q.mode)
            qUnembed = BasaltQuantizedMultiLinear(weight: wV, scales: sV, biases: bV, groupSize: q.groupSize, bits: q.bits, mode: q.mode)
            return
        }
        if ObjectIdentifier(type(of: kvBProj)) == ObjectIdentifier(Linear.self) {
            let shaped = kvBProj.weight.reshaped(mla.heads, rowsPerHead, -1)
            let wNope = contiguous(shaped[0..., 0 ..< nope, 0...])
            let wVT = contiguous(shaped[0..., nope ..< rowsPerHead, 0...].swappedAxes(-1, -2))
            eval(wNope, wVT)
            denseSlices = ContiguousDenseMLASlices(wNope: wNope, wVT: wVT)
        }
    }

    func absorbQuery(_ qNope: MLXArray) -> MLXArray? {
        if let qEmbed { return qEmbed(qNope, transpose: false) }
        if let denseSlices { return matmul(qNope, denseSlices.wNope) }
        return nil
    }

    func unembed(_ latentOut: MLXArray) -> MLXArray? {
        if let qUnembed { return qUnembed(latentOut, transpose: true) }
        if let denseSlices { return matmul(latentOut, denseSlices.wVT) }
        return nil
    }
}

final class BasaltDeepseekV3SwitchGLU: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear
    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    private let fusedGateUp = BasaltFusedSwitchGateUp()
    let inputDims: Int
    let hiddenDims: Int
    let numExperts: Int

    init(inputDims: Int, hiddenDims: Int, numExperts: Int) {
        self.inputDims = inputDims
        self.hiddenDims = hiddenDims
        self.numExperts = numExperts
        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: false
        )
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: false
        )
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: false
        )
    }

    var fusedTraceState: [Module] {
        fusedGateUp.traceState
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    override func updateModule(key: String, _ value: Any) throws {
        invalidateCompiledTraces()
        try super.updateModule(key: key, value)
    }

    @discardableResult
    func prepareFusedPacks() -> Bool {
        guard !DeepseekV3MoEGateKernel.isDisabled else { return false }
        let geometry = SwitchGateUpGeometry(inputDims: inputDims, hiddenDims: hiddenDims, numExperts: numExperts)
        return fusedGateUp.prepare(gate: gateProj, up: upProj, geometry: geometry, training: training) { gateView, upView in
            update(modules: ModuleChildren(values: ["gate_proj": .value(gateView), "up_proj": .value(upView)]))
            invalidateCompiledTraces()
        }
    }

    func inlineForward(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        forwardBody(x, indices, inlineActivation: true)
    }

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        forwardBody(x, indices, inlineActivation: false)
    }

    private func forwardBody(_ x: MLXArray, _ indices: MLXArray, inlineActivation: Bool) -> MLXArray {
        var expanded = MLX.expandedDimensions(x, axes: [-2, -3])
        let doSort = indices.size >= 64
        var idx = indices
        var inverseOrder = MLXArray()
        if doSort {
            (expanded, idx, inverseOrder) = gatherSort(x: expanded, indices: indices)
        }
        let xGate: MLXArray
        let xUp: MLXArray
        if !training, let pair = fusedGateUp.project(expanded, indices: idx, sortedIndices: doSort) {
            (xGate, xUp) = pair
        } else {
            xUp = upProj(expanded, idx, sortedIndices: doSort)
            xGate = gateProj(expanded, idx, sortedIndices: doSort)
        }
        let activated = inlineActivation
            ? clip(xGate * sigmoid(xGate), min: -100, max: 100) * xUp
            : deepseekCompiledClippedSiluProduct(xGate, xUp)
        var projected = downProj(activated, idx, sortedIndices: doSort)
        if doSort {
            projected = scatterUnsort(x: projected, invOrder: inverseOrder, shape: indices.shape)
        }
        return MLX.squeezed(projected, axis: -2)
    }
}
