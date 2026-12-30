import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import BasaltCore

package final class MuseGlimmerScalelessRMSNorm: Module, UnaryLayer {
    let eps: Float

    package init(eps: Float) {
        self.eps = eps
        super.init()
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: MLXArray.mlxNone, eps: eps)
    }
}

package final class MuseGlimmerCenteredRMSNorm: Module, UnaryLayer {
    @ModuleInfo var weight: MLXArray
    let eps: Float

    package init(dimensions: Int, eps: Float) {
        self._weight.wrappedValue = MLXArray.zeros([dimensions])
        self.eps = eps
        super.init()
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        if !training {
            return MuseGlimmerMetalKernels.centeredRMSNorm(x, weight: weight, eps: eps)
        }
        let dtype = x.dtype
        let f = x.asType(.float32)
        let variance = mean(f * f, axis: -1, keepDims: true)
        let normalized = f * rsqrt(variance + eps)
        return (normalized * (1.0 + weight.asType(.float32))).asType(dtype)
    }
}

package final class MuseGlimmerTextMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    let fusedGateUp = MuseGlimmerFusedLinearGroup()
    package var pulsarDecodeEnabled: Bool = true

    package init(_ config: MuseGlimmerTextConfiguration) {
        self._gateProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
        super.init()
    }

    package var fusedTraceState: [Module] { fusedGateUp.traceState }
    package func invalidateFusedCache() { fusedGateUp.invalidateFusedCache() }

    package func setPulsarDecodeEnabled(_ enabled: Bool) {
        guard pulsarDecodeEnabled != enabled else { return }
        pulsarDecodeEnabled = enabled
        invalidateCompiledTraces()
    }

    @discardableResult
    package func prepareFusedPacks(installViews: Bool) -> Bool {
        guard installViews else { return fusedGateUp.prepare([gateProj, upProj]) }
        return fusedGateUp.prepare([gateProj, upProj]) { [weak self] views in
            guard let self, views.count == 2 else { return }
            self.update(modules: ModuleChildren(values: ["gate_proj": .value(views[0]), "up_proj": .value(views[1])]))
            self.invalidateCompiledTraces()
        }
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        do {
            let updated = try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
            updated.invalidateFusedCache()
            updated.invalidateCompiledTraces()
            return updated
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    @discardableResult
    public override func update(
        modules: ModuleChildren, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        do {
            let updated = try super.update(modules: modules, verify: verify, path: path, modulePath: modulePath)
            updated.invalidateFusedCache()
            updated.invalidateCompiledTraces()
            return updated
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    public override func updateModule(key: String, _ value: Any) throws {
        do {
            try super.updateModule(key: key, value)
            invalidateFusedCache()
            invalidateCompiledTraces()
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let hidden = projectGateUpSwiGLU(x)
        if let macaq = MuseGlimmerMACaQSupport.projectSingle(hidden, using: downProj) { return macaq }
        if pulsarDecodeEnabled, !training, let fast = PulsarDecodeDispatch.projectIfEligible(hidden, layer: downProj) {
            return fast
        }
        return downProj(hidden)
    }

    private func projectGateUpSwiGLU(_ x: MLXArray) -> MLXArray {
        guard pulsarDecodeEnabled, !training, x.ndim > 0, x.dim(-1) > 0, x.size > 0 else {
            return MuseGlimmerFusedProjections.projectGateUpSwiGLU(x, gate: gateProj, up: upProj, cache: fusedGateUp, training: training)
        }
        _ = fusedGateUp.prepare([gateProj, upProj])
        let rows = x.size / x.dim(-1)
        if rows <= MuseGlimmerFusedLinearGroup.defaultMaxFusedRows,
           let fused = fusedGateUp.traceState.first as? QuantizedLinear,
           gateProj.weight.dim(0) + upProj.weight.dim(0) == fused.weight.dim(0),
           let combined = PulsarDecodeDispatch.projectIfEligible(x, layer: fused) {
            let parts = split(combined, indices: [gateProj.weight.dim(0)], axis: -1)
            return silu(parts[0]) * parts[1]
        }
        let canUseFused = rows <= MuseGlimmerFusedLinearGroup.defaultMaxFusedRows && !fusedGateUp.traceState.isEmpty
        if !canUseFused, rows <= PulsarDecodeDispatch.maxDispatchRows,
           gateProj is QuantizedLinear || upProj is QuantizedLinear,
           !(gateProj is MACaQQuantizedLinear), !(upProj is MACaQQuantizedLinear) {
            let g = PulsarDecodeDispatch.projectIfEligible(x, layer: gateProj) ?? gateProj(x)
            let u = PulsarDecodeDispatch.projectIfEligible(x, layer: upProj) ?? upProj(x)
            return silu(g) * u
        }
        return MuseGlimmerFusedProjections.projectGateUpSwiGLU(x, gate: gateProj, up: upProj, cache: fusedGateUp, training: training)
    }
}

package struct MuseGlimmerLayerStepContext {
    package let mask: MLXFast.ScaledDotProductAttentionMaskMode
    package let cache: KVCache?
    package let positions: MLXArray
    package let probe: (any ForwardProbe)?
    package let useCompiled: Bool
    package var standardCausalMask: Bool = false
}

package final class MuseGlimmerTextAttention: Module {
    @ModuleInfo(key: "q_proj") var queryProj: Linear
    @ModuleInfo(key: "k_proj") var keyProj: Linear
    @ModuleInfo(key: "v_proj") var valueProj: Linear
    @ModuleInfo(key: "o_proj") var outputProj: Linear
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "qk_norm") var qkNorm: MuseGlimmerScalelessRMSNorm

    let layerIndex: Int
    let heads: Int
    let kvHeads: Int
    let headDimensions: Int
    let scale: Float
    let qkScaleFactor: Float
    let isSliding: Bool
    let slidingWindow: Int
    let ropeBase: Float
    let qkNormRoPEConfig: MuseGlimmerQKNormRoPEConfig
    let rope: RoPE?
    let fusedQKVGate = MuseGlimmerFusedLinearGroup()
    package var pulsarDecodeEnabled: Bool = true

    package init(_ config: MuseGlimmerTextConfiguration, layerIndex: Int) {
        self.layerIndex = layerIndex
        self.heads = config.attentionHeads
        self.kvHeads = config.kvHeads
        self.headDimensions = config.headDimensions
        self.scale = pow(Float(config.headDimensions), -0.5)
        self.qkScaleFactor = config.qkScaleFactor
        let theta = config.layerRopeTheta[layerIndex]
        self.ropeBase = theta
        self.isSliding = config.layerTypes[layerIndex] == "sliding_attention"
        self.slidingWindow = config.slidingWindow
        self.qkNormRoPEConfig = MuseGlimmerQKNormRoPEConfig(eps: config.rmsNormEps, qkScaleFactor: config.qkScaleFactor, ropeBase: theta)

        let dim = config.hiddenSize
        let queryDim = config.attentionHeads * config.headDimensions
        let kvDim = config.kvHeads * config.headDimensions
        self._queryProj.wrappedValue = Linear(dim, queryDim, bias: config.attentionBias)
        self._keyProj.wrappedValue = Linear(dim, kvDim, bias: config.attentionBias)
        self._valueProj.wrappedValue = Linear(dim, kvDim, bias: config.attentionBias)
        self._gateProj.wrappedValue = Linear(dim, queryDim, bias: false)
        self._outputProj.wrappedValue = Linear(queryDim, dim, bias: config.attentionBias)
        self._qkNorm.wrappedValue = MuseGlimmerScalelessRMSNorm(eps: config.rmsNormEps)
        self.rope = theta != 0 ? RoPE(dimensions: config.headDimensions, traditional: false, base: theta) : nil
        super.init()
    }

    package var fusedTraceState: [Module] { fusedQKVGate.traceState }
    package func invalidateFusedCache() { fusedQKVGate.invalidateFusedCache() }

    package func setPulsarDecodeEnabled(_ enabled: Bool) {
        guard pulsarDecodeEnabled != enabled else { return }
        pulsarDecodeEnabled = enabled
        invalidateCompiledTraces()
    }

    @discardableResult
    package func prepareFusedPacks(installViews: Bool) -> Bool {
        let linears = [queryProj, keyProj, valueProj, gateProj]
        guard installViews else { return fusedQKVGate.prepare(linears) }
        return fusedQKVGate.prepare(linears) { [weak self] views in
            guard let self, views.count == 4 else { return }
            self.update(modules: ModuleChildren(values: [
                "q_proj": .value(views[0]), "k_proj": .value(views[1]),
                "v_proj": .value(views[2]), "gate_proj": .value(views[3]),
            ]))
            self.invalidateCompiledTraces()
        }
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        do {
            let updated = try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
            updated.invalidateFusedCache()
            updated.invalidateCompiledTraces()
            return updated
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    @discardableResult
    public override func update(
        modules: ModuleChildren, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        do {
            let updated = try super.update(modules: modules, verify: verify, path: path, modulePath: modulePath)
            updated.invalidateFusedCache()
            updated.invalidateCompiledTraces()
            return updated
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    public override func updateModule(key: String, _ value: Any) throws {
        do {
            try super.updateModule(key: key, value)
            invalidateFusedCache()
            invalidateCompiledTraces()
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        positions: MLXArray? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        guard length > 0 else {
            return outputProj(MLXArray.zeros([batch, 0, heads * headDimensions], dtype: x.dtype))
        }
        if training { return forwardTraining(x, mask: mask, cache: cache, probe: probe) }
        let pos = positions ?? Self.resolvePositions(batch: batch, length: length, ropeOffset: cache?.ropeOffset)
        let prepared = prepareQKVAndGate(x, positions: pos)
        let attended = attend(queries: prepared.queries, keys: prepared.keys, values: prepared.values, mask: mask, cache: cache, probe: probe)
        return finishGatedOutput(attended, gate: prepared.gate)
    }
}

extension MuseGlimmerTextAttention {
    private static func scalarPositions(_ base: Int, length: Int) -> MLXArray {
        if length == 1 { return MLXArray([Int32(clamping: base)]) }
        if base >= Int(Int32.min), base <= Int(Int32.max) - length {
            return MLXArray(Int32(base) ..< Int32(base + length))
        }
        return MLXArray((0 ..< length).map { Int32(clamping: Int128(base) + Int128($0)) })
    }

    package static func resolvePositions(batch: Int, length: Int, ropeOffset: RoPEOffset?) -> MLXArray {
        guard length > 0, length <= Int(Int32.max) else { return MLXArray.zeros([batch, 0], type: Int32.self) }
        switch ropeOffset {
        case nil:
            let steps = scalarPositions(0, length: length).reshaped(1, length)
            return batch == 1 ? steps : broadcast(steps, to: [batch, length])
        case .scalar(let base):
            let steps = scalarPositions(base, length: length).reshaped(1, length)
            return batch == 1 ? steps : broadcast(steps, to: [batch, length])
        case .batch(let values):
            let base = values.asType(.int32)
            if base.ndim == 2 && base.dim(0) == batch && base.dim(1) == length { return base }
            let perBatch = base.ndim == 1 ? base.reshaped(batch, 1) : base.reshaped(-1, 1)
            let combined = perBatch + MLXArray(Int32(0) ..< Int32(length)).reshaped(1, length)
            return combined.shape == [batch, length] ? combined : broadcast(combined, to: [batch, length])
        }
    }

    package func prepareQKVAndGate(
        _ x: MLXArray,
        positions: MLXArray
    ) -> (queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray) {
        let (batch, length) = (x.dim(0), x.dim(1))
        let linears = MuseGlimmerQKVGateLinears(query: queryProj, key: keyProj, value: valueProj, gate: gateProj)
        let projected = projectQKVAndGate(x, linears: linears)
        let q4 = projected.q.reshaped(batch, length, heads, headDimensions)
        let k4 = projected.k.reshaped(batch, length, kvHeads, headDimensions)
        let values = projected.v.reshaped(batch, length, kvHeads, headDimensions).transposed(0, 2, 1, 3)
        let rotated = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(queries: q4, keys: k4, positions: positions, config: qkNormRoPEConfig)
        return (rotated.queries, rotated.keys, values, projected.gate)
    }

    private func projectQKVAndGate(
        _ x: MLXArray,
        linears: MuseGlimmerQKVGateLinears
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray, gate: MLXArray) {
        guard pulsarDecodeEnabled, !training, x.ndim > 0, x.dim(-1) > 0, x.size > 0 else {
            return MuseGlimmerFusedProjections.projectQKVAndGate(x, linears: linears, cache: fusedQKVGate, training: training)
        }
        let all = linears.asArray
        _ = fusedQKVGate.prepare(all)
        let rows = x.size / x.dim(-1)
        if let fusedOut = projectFusedQKVAndGateWithPulsar(x, rows: rows) {
            return fusedOut
        }
        let canUseFused = rows <= MuseGlimmerFusedLinearGroup.defaultMaxFusedRows && !fusedQKVGate.traceState.isEmpty
        if !canUseFused, rows <= PulsarDecodeDispatch.maxDispatchRows,
           all.contains(where: { $0 is QuantizedLinear }),
           !all.contains(where: { $0 is MACaQQuantizedLinear }) {
            return (
                PulsarDecodeDispatch.projectIfEligible(x, layer: queryProj) ?? queryProj(x),
                PulsarDecodeDispatch.projectIfEligible(x, layer: keyProj) ?? keyProj(x),
                PulsarDecodeDispatch.projectIfEligible(x, layer: valueProj) ?? valueProj(x),
                PulsarDecodeDispatch.projectIfEligible(x, layer: gateProj) ?? gateProj(x)
            )
        }
        return MuseGlimmerFusedProjections.projectQKVAndGate(x, linears: linears, cache: fusedQKVGate, training: training)
    }

    private func projectFusedQKVAndGateWithPulsar(
        _ x: MLXArray,
        rows: Int
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray, gate: MLXArray)? {
        guard rows <= MuseGlimmerFusedLinearGroup.defaultMaxFusedRows,
              let fused = fusedQKVGate.traceState.first as? QuantizedLinear
        else { return nil }
        let qEnd = queryProj.weight.dim(0)
        let kEnd = qEnd + keyProj.weight.dim(0)
        let vEnd = kEnd + valueProj.weight.dim(0)
        guard vEnd + gateProj.weight.dim(0) == fused.weight.dim(0),
              let combined = PulsarDecodeDispatch.projectIfEligible(x, layer: fused)
        else { return nil }
        let parts = split(combined, indices: [qEnd, kEnd, vEnd], axis: -1)
        return (parts[0], parts[1], parts[2], parts[3])
    }

    package func finishGatedOutput(_ attended: MLXArray, gate: MLXArray) -> MLXArray {
        let gated = MuseGlimmerMetalKernels.gatedOutput(attended, gate: gate)
        if let macaq = MuseGlimmerMACaQSupport.projectSingle(gated, using: outputProj) { return macaq }
        if pulsarDecodeEnabled, !training, let fast = PulsarDecodeDispatch.projectIfEligible(gated, layer: outputProj) { return fast }
        return outputProj(gated)
    }

    package func attend(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let spec = MuseGlimmerGQAAttentionSpec(scale: scale, windowSize: isSliding ? slidingWindow : nil)
        guard let probe else {
            return MuseGlimmerGQAAttentionKernel.attendWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: cache, spec: spec, mask: mask
            )
        }
        let plainCache = cache.map {
            !($0 is any QuantizedKVCacheProtocol) && !($0 is TurboQuantKVCache) && !($0 is any KVCacheAttentionProtocol)
        }
        let rawOut: MLXArray
        if probe.wantsAttention(layer: layerIndex), plainCache ?? true {
            let (k, v) = cache?.update(keys: keys, values: values) ?? (keys, values)
            let attnInputs = Qwen4ForwardProbe.AttentionInputs(queries: queries, keys: k, values: v, scale: scale, mask: mask)
            rawOut = Qwen4ForwardProbe.explicitAttention(attnInputs, layerIdx: layerIndex, probe: probe)
        } else {
            rawOut = MuseGlimmerGQAAttentionKernel.attendWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: cache, spec: spec, mask: mask
            )
        }
        return Qwen4ForwardProbe.applyHeadMask(rawOut, layerIdx: layerIndex, probe: probe)
    }

    private func forwardTraining(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        var queries = (qkNorm(queryProj(x).reshaped(batch, length, heads, headDimensions)) * qkScaleFactor).transposed(0, 2, 1, 3)
        var keys = qkNorm(keyProj(x).reshaped(batch, length, kvHeads, headDimensions)).transposed(0, 2, 1, 3)
        let values = valueProj(x).reshaped(batch, length, kvHeads, headDimensions).transposed(0, 2, 1, 3)
        if let rope {
            let offset = cache?.ropeOffset
            queries = applyRotaryPosition(rope, to: queries, offset: offset)
            keys = applyRotaryPosition(rope, to: keys, offset: offset)
        }
        let attended = probe != nil
            ? attend(queries: queries, keys: keys, values: values, mask: mask, cache: cache, probe: probe)
            : attentionWithCacheUpdate(queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: mask)
        let merged = attended.transposed(0, 2, 1, 3).reshaped(batch, length, -1)
        return outputProj(merged * sigmoid(gateProj(x)))
    }
}

package final class MuseGlimmerTextDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttention: MuseGlimmerTextAttention
    @ModuleInfo var mlp: MuseGlimmerTextMLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: MuseGlimmerCenteredRMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: MuseGlimmerCenteredRMSNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedforwardLayerNorm: MuseGlimmerCenteredRMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardLayerNorm: MuseGlimmerCenteredRMSNorm

    let isSliding: Bool

    private let preAttnTrace = CompiledTrace<MuseGlimmerTextDecoderLayer>(
        state: { [$0.inputLayerNorm, $0.selfAttention] + $0.selfAttention.fusedTraceState }
    ) { layer, args in
        let prepared = layer.selfAttention.prepareQKVAndGate(layer.inputLayerNorm(args[0]), positions: args[1])
        return [prepared.queries, prepared.keys, prepared.values, prepared.gate]
    }

    private let postAttnTrace = CompiledTrace<MuseGlimmerTextDecoderLayer>(
        state: { [$0] + $0.postAttnFusedTraceState }
    ) { layer, args in
        let attnOut = layer.selfAttention.finishGatedOutput(args[1], gate: args[2])
        let (afterAttn, mlpInput) = MuseGlimmerMetalKernels.residualAddPostAndPreNorm(
            args[0], sublayerOutput: attnOut,
            postWeight: layer.postAttentionLayerNorm.weight, postEps: layer.postAttentionLayerNorm.eps,
            preWeight: layer.preFeedforwardLayerNorm.weight, preEps: layer.preFeedforwardLayerNorm.eps
        )
        return [
            MuseGlimmerMetalKernels.residualAddPostNorm(
                afterAttn, sublayerOutput: layer.mlp(mlpInput),
                postWeight: layer.postFeedforwardLayerNorm.weight, postEps: layer.postFeedforwardLayerNorm.eps
            )
        ]
    }

    package init(_ config: MuseGlimmerTextConfiguration, layerIndex: Int) {
        self._selfAttention.wrappedValue = MuseGlimmerTextAttention(config, layerIndex: layerIndex)
        self._mlp.wrappedValue = MuseGlimmerTextMLP(config)
        self._inputLayerNorm.wrappedValue = MuseGlimmerCenteredRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = MuseGlimmerCenteredRMSNorm(dimensions: config.hiddenSize, eps: config.postNormEps)
        self._preFeedforwardLayerNorm.wrappedValue = MuseGlimmerCenteredRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postFeedforwardLayerNorm.wrappedValue = MuseGlimmerCenteredRMSNorm(dimensions: config.hiddenSize, eps: config.postNormEps)
        self.isSliding = config.layerTypes[layerIndex] == "sliding_attention"
        super.init()
    }

    var postAttnFusedTraceState: [Module] { selfAttention.fusedTraceState + mlp.fusedTraceState }
    package var isPulsarDecodeEnabled: Bool { selfAttention.pulsarDecodeEnabled && mlp.pulsarDecodeEnabled }

    package func setPulsarDecodeEnabled(_ enabled: Bool) {
        selfAttention.setPulsarDecodeEnabled(enabled)
        mlp.setPulsarDecodeEnabled(enabled)
        invalidateCompiledTraces()
    }

    package func invalidateFusedCache() {
        selfAttention.invalidateFusedCache()
        mlp.invalidateFusedCache()
    }

    @discardableResult
    package func prepareFusedPacks(installViews: Bool) -> Bool {
        let attnChanged = autoreleasepool { selfAttention.prepareFusedPacks(installViews: installViews) }
        if installViews && attnChanged { Memory.clearCache() }
        let mlpChanged = autoreleasepool { mlp.prepareFusedPacks(installViews: installViews) }
        if installViews && mlpChanged { Memory.clearCache() }
        if attnChanged || mlpChanged {
            preAttnTrace.invalidate()
            postAttnTrace.invalidate()
        }
        return attnChanged || mlpChanged
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        do {
            let updated = try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
            updated.invalidateFusedCache()
            updated.invalidateCompiledTraces()
            return updated
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    @discardableResult
    public override func update(
        modules: ModuleChildren, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        do {
            let updated = try super.update(modules: modules, verify: verify, path: path, modulePath: modulePath)
            updated.invalidateFusedCache()
            updated.invalidateCompiledTraces()
            return updated
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    public override func updateModule(key: String, _ value: Any) throws {
        do {
            try super.updateModule(key: key, value)
            invalidateFusedCache()
            invalidateCompiledTraces()
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    package func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let pos = MuseGlimmerTextAttention.resolvePositions(batch: x.dim(0), length: x.dim(1), ropeOffset: cache?.ropeOffset)
        let useCompiled = Device.defaultDevice() == .gpu && !training
            && (1 ... MuseGlimmerFusedLinearGroup.defaultMaxFusedRows).contains(x.dim(1))
        return forward(x, context: MuseGlimmerLayerStepContext(mask: mask, cache: cache, positions: pos, probe: nil, useCompiled: useCompiled))
    }

    package func forward(_ x: MLXArray, context: MuseGlimmerLayerStepContext) -> MLXArray {
        if context.useCompiled && !training && context.probe == nil {
            _ = prepareFusedPacks(installViews: false)
            MuseGlimmerKernelTelemetry.recordCompiledDecodeLayerHit()
            let pre = preAttnTrace(self, [x, context.positions])
            let attended = MuseGlimmerParityAttention.attendCompiledStep(
                attention: selfAttention, queries: pre[0], keys: pre[1], values: pre[2], context: context
            )
            return postAttnTrace(self, [x, attended, pre[3]])[0]
        }
        let attnOut = selfAttention(inputLayerNorm(x), mask: context.mask, cache: context.cache, positions: context.positions, probe: context.probe)
        if training {
            let afterAttn = x + postAttentionLayerNorm(attnOut)
            return afterAttn + postFeedforwardLayerNorm(mlp(preFeedforwardLayerNorm(afterAttn)))
        }
        let (afterAttn, mlpInput) = MuseGlimmerMetalKernels.residualAddPostAndPreNorm(
            x, sublayerOutput: attnOut,
            postWeight: postAttentionLayerNorm.weight, postEps: postAttentionLayerNorm.eps,
            preWeight: preFeedforwardLayerNorm.weight, preEps: preFeedforwardLayerNorm.eps
        )
        return MuseGlimmerMetalKernels.residualAddPostNorm(
            afterAttn, sublayerOutput: mlp(mlpInput),
            postWeight: postFeedforwardLayerNorm.weight, postEps: postFeedforwardLayerNorm.eps
        )
    }
}
