import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum BailingHybridRouter {
    package struct Config: Sendable, Equatable {
        package let topK: Int
        package let nGroup: Int
        package let topkGroup: Int
        package let normTopkProb: Bool
        package let routedScalingFactor: Float
        package let enableExpertBias: Bool

        package init(
            topK: Int,
            nGroup: Int,
            topkGroup: Int,
            normTopkProb: Bool,
            routedScalingFactor: Float,
            enableExpertBias: Bool
        ) {
            self.topK = topK
            self.nGroup = nGroup
            self.topkGroup = topkGroup
            self.normTopkProb = normTopkProb
            self.routedScalingFactor = routedScalingFactor
            self.enableExpertBias = enableExpertBias
        }

        package init(_ config: BailingHybridConfiguration) {
            self.init(
                topK: config.numExpertsPerTok,
                nGroup: config.nGroup,
                topkGroup: config.topkGroup,
                normTopkProb: config.normTopkProb,
                routedScalingFactor: config.routedScalingFactor,
                enableExpertBias: config.moeRouterEnableExpertBias
            )
        }
    }

    package static func route(
        logits: MLXArray,
        expertBias: MLXArray?,
        config: Config,
        expertMask: MLXArray? = nil,
        params: MLXArray? = nil
    ) -> (indices: MLXArray, weights: MLXArray) {
        if BailingHybridMoERouterKernel.canUse(
            logits: logits, expertBias: expertBias, config: config, expertMask: expertMask
        ) {
            return BailingHybridMoERouterKernel.run(
                logits: logits, expertBias: expertBias, config: config, params: params
            )
        }
        return routeOps(logits: logits, expertBias: expertBias, config: config, expertMask: expertMask)
    }

    package static func routeOps(
        logits: MLXArray,
        expertBias: MLXArray?,
        config: Config,
        expertMask: MLXArray? = nil
    ) -> (indices: MLXArray, weights: MLXArray) {
        var scores = sigmoid(logits.asType(.float32))
        var selection = config.enableExpertBias
            ? (expertBias.map { scores + $0.asType(.float32) } ?? scores)
            : scores
        if let expertMask {
            let keep = expertMask .> 0
            scores = MLX.where(keep, scores, MLXArray(Float(0), dtype: scores.dtype))
            selection = MLX.where(keep, selection, MLXArray(-Float.infinity, dtype: selection.dtype))
        }

        let dropGroups = config.nGroup - config.topkGroup
        if dropGroups > 0 {
            let numExperts = selection.dim(-1)
            let expertsPerGroup = numExperts / config.nGroup
            let prefixShape = Array(selection.shape.dropLast())
            let grouped = selection.reshaped(prefixShape + [config.nGroup, expertsPerGroup])
            let groupScores = MLX.top(grouped, k: min(2, expertsPerGroup), axis: -1).sum(axis: -1, keepDims: true)
            let dropIdx = stopGradient(
                argPartition(groupScores, kth: dropGroups - 1, axis: -2)[.ellipsis, ..<dropGroups, 0...]
            )
            let expandedDrop = broadcast(dropIdx, to: prefixShape + [dropGroups, expertsPerGroup])
            let masked = putAlong(
                grouped,
                expandedDrop,
                values: MLXArray(-Float.infinity, dtype: grouped.dtype),
                axis: -2
            )
            selection = masked.reshaped(selection.shape)
        }

        let indices = stopGradient(argSort(-selection, axis: -1)[.ellipsis, ..<config.topK]).asType(.int32)
        var weights = takeAlong(scores, indices, axis: -1)
        if config.topK > 1, config.normTopkProb {
            let denominator = weights.sum(axis: -1, keepDims: true) + MLXArray(Float(1e-20))
            weights = weights / denominator
        }
        weights = weights * config.routedScalingFactor
        return (indices, weights)
    }
}

package final class BailingHybridMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    private let fusedGateUp = BailingFusedLinearGroup()

    package init(hiddenSize: Int, intermediateSize: Int, bias: Bool = false) {
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: bias)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: bias)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: bias)
    }

    package var fusedTraceState: [Module] {
        fusedGateUp.traceState
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        invalidateCompiledTraces()
        try super.updateModule(key: key, value)
    }

    package func prepareFusedPacks() {
        fusedGateUp.prepare([gateProj, upProj], training: training)
    }

    package func inlineForward(_ x: MLXArray) -> MLXArray {
        if let parts = fusedGateUp.project(x, linears: [gateProj, upProj], training: training) {
            return downProj(silu(parts[0]) * parts[1])
        }
        return downProj(silu(gateProj(x)) * upProj(x))
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let parts = fusedGateUp.project(x, linears: [gateProj, upProj], training: training) {
            return downProj(compiledSiluProduct(parts[0], parts[1]))
        }
        return downProj(compiledSiluProduct(gateProj(x), upProj(x)))
    }
}

private final class BailingGateParamsHolder {
    let array: MLXArray

    init(_ config: BailingHybridRouter.Config, hasBias: Bool) {
        self.array = BailingHybridMoERouterKernel.makeParams(config, hasBias: hasBias)
    }
}

package final class BailingHybridGate: Module {
    let routerConfig: BailingHybridRouter.Config
    private let gateParams: BailingGateParamsHolder
    private let weightCache = BailingHybridGateWeightCache()

    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "expert_bias") var expertBias: MLXArray?

    package init(_ config: BailingHybridConfiguration) {
        let routerCfg = BailingHybridRouter.Config(config)
        self.routerConfig = routerCfg
        self.gateParams = BailingGateParamsHolder(routerCfg, hasBias: config.moeRouterEnableExpertBias)
        self._weight.wrappedValue = MLXArray.zeros([config.numExperts, config.hiddenSize], dtype: .float32)
        if config.moeRouterEnableExpertBias {
            self._expertBias.wrappedValue = MLXArray.zeros([config.numExperts], dtype: .float32)
        }
    }

    package var fusedTraceState: [Module] {
        weightCache.traceState
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        invalidateCompiledTraces()
        try super.updateModule(key: key, value)
    }

    package func prepareFusedPacks() {
        weightCache.prepare(weight: weight, training: training)
    }

    package func callAsFunction(
        _ x: MLXArray,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> (indices: MLXArray, weights: MLXArray) {
        let logits = weightCache.project(x, weight: weight, training: training)
        probe?.routerLogits(layer: layerIdx, logits)
        let routed = if training {
            BailingHybridRouter.routeOps(
                logits: logits,
                expertBias: expertBias,
                config: routerConfig,
                expertMask: probe?.expertMask(layer: layerIdx)
            )
        } else {
            BailingHybridRouter.route(
                logits: logits,
                expertBias: expertBias,
                config: routerConfig,
                expertMask: probe?.expertMask(layer: layerIdx),
                params: gateParams.array
            )
        }
        probe?.routerTopK(layer: layerIdx, indices: routed.indices, gates: routed.weights)
        return routed
    }
}

package final class BailingHybridSwitchGLU: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear
    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    private let fusedGateUp = BasaltFusedSwitchGateUp()
    let inputDims: Int
    let hiddenDims: Int
    let numExperts: Int

    package init(inputDims: Int, hiddenDims: Int, numExperts: Int, bias: Bool = false) {
        self.inputDims = inputDims
        self.hiddenDims = hiddenDims
        self.numExperts = numExperts
        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias
        )
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias
        )
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: bias
        )
    }

    package var fusedTraceState: [Module] {
        fusedGateUp.traceState
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        invalidateCompiledTraces()
        try super.updateModule(key: key, value)
    }

    @discardableResult
    package func prepareFusedPacks() -> Bool {
        guard !BailingHybridMoERouterKernel.isDisabled else { return false }
        let geometry = SwitchGateUpGeometry(inputDims: inputDims, hiddenDims: hiddenDims, numExperts: numExperts)
        return fusedGateUp.prepare(gate: gateProj, up: upProj, geometry: geometry, training: training) { gateView, upView in
            update(modules: ModuleChildren(values: ["gate_proj": .value(gateView), "up_proj": .value(upView)]))
            invalidateCompiledTraces()
        }
    }

    package func inlineForward(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        forwardBody(x, indices, inlineActivation: true)
    }

    package func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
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
        let activated = inlineActivation ? (silu(xGate) * xUp) : compiledSiluProduct(xGate, xUp)
        var projected = downProj(activated, idx, sortedIndices: doSort)
        if doSort {
            projected = scatterUnsort(x: projected, invOrder: inverseOrder, shape: indices.shape)
        }
        return MLX.squeezed(projected, axis: -2)
    }
}

package final class BailingHybridSparseMoE: Module, UnaryLayer {
    let layerIdx: Int

    @ModuleInfo(key: "gate") var gate: BailingHybridGate
    @ModuleInfo(key: "experts") var experts: BailingHybridSwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: BailingHybridMLP?

    package init(_ config: BailingHybridConfiguration, layerIdx: Int = 0) {
        self.layerIdx = layerIdx
        self._gate.wrappedValue = BailingHybridGate(config)
        self._experts.wrappedValue = BailingHybridSwitchGLU(
            inputDims: config.hiddenSize,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.numExperts,
            bias: config.useBias
        )
        if config.numSharedExperts > 0 {
            self._sharedExperts.wrappedValue = BailingHybridMLP(
                hiddenSize: config.hiddenSize,
                intermediateSize: config.sharedExpertIntermediateSize,
                bias: config.useBias
            )
        }
    }

    package var fusedTraceState: [Module] {
        gate.fusedTraceState + experts.fusedTraceState + (sharedExperts?.fusedTraceState ?? [])
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        invalidateCompiledTraces()
        try super.updateModule(key: key, value)
    }

    @discardableResult
    package func prepareFusedPacks() -> Bool {
        gate.prepareFusedPacks()
        let fusedSwitch = experts.prepareFusedPacks()
        sharedExperts?.prepareFusedPacks()
        return fusedSwitch
    }

    package func inlineForward(_ x: MLXArray) -> MLXArray {
        let (indices, weights) = gate(x, layerIdx: layerIdx, probe: nil)
        let routed = experts.inlineForward(x, indices)
        var out = (routed.asType(.float32) * weights.expandedDimensions(axis: -1))
            .sum(axis: -2)
            .asType(x.dtype)
        if let sharedExperts {
            out = out + sharedExperts.inlineForward(x)
        }
        return out
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        callAsFunction(x, probe: nil)
    }

    package func callAsFunction(_ x: MLXArray, probe: (any ForwardProbe)?) -> MLXArray {
        let (indices, weights) = gate(x, layerIdx: layerIdx, probe: probe)
        let routed = experts(x, indices)
        var out = (routed.asType(.float32) * weights.expandedDimensions(axis: -1))
            .sum(axis: -2)
            .asType(x.dtype)
        if let sharedExperts {
            out = out + sharedExperts(x)
        }
        return out
    }
}
