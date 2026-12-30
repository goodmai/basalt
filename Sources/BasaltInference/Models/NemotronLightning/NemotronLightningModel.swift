import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import BasaltCore

package final class RecordingRMSNorm: RMSNorm {
    var shouldRecord = false
    var keepLastRowOnly = false
    var lastOutput: MLXArray?

    override public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let input = (keepLastRowOnly && x.ndim >= 2 && x.dim(-2) > 1)
            ? x[.ellipsis, (-1)..., 0...]
            : x
        let y = super.callAsFunction(input)
        if shouldRecord {
            lastOutput = y
        }
        return y
    }
}

package final class NemotronReLU2SwitchMLP: Module {
    @ModuleInfo(key: "fc1") var fc1: SwitchLinear
    @ModuleInfo(key: "fc2") var fc2: SwitchLinear
    package var allowFusedKernels = true

    package init(inputDims: Int, hiddenDims: Int, numExperts: Int, bias: Bool = false) {
        self._fc1.wrappedValue = SwitchLinear(inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias)
        self._fc2.wrappedValue = SwitchLinear(inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: bias)
    }

    package func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        var expanded = MLX.expandedDimensions(x, axes: [-2, -3])
        let sorted = indices.size >= 64
        var idx = indices
        var invOrder = MLXArray()
        if sorted {
            (expanded, idx, invOrder) = gatherSort(x: expanded, indices: indices)
        }
        let activated: MLXArray
        if !training, allowFusedKernels, !sorted,
           let extracted = Self.extractAffineSwitch(fc1),
           let fused = Self.dispatchFusedFC1ReLU2(extracted, x: expanded, indices: idx)
        {
            activated = fused
        } else {
            let h1 = fc1(expanded, idx, sortedIndices: sorted)
            activated = square(maximum(h1, MLXArray(0, dtype: h1.dtype)))
        }
        var out = fc2(activated, idx, sortedIndices: sorted)
        if sorted {
            out = scatterUnsort(x: out, invOrder: invOrder, shape: indices.shape)
        }
        return out.squeezed(axis: -2)
    }

    package func fusedDownReduce(_ x: MLXArray, indices: MLXArray, routerWeights: MLXArray) -> MLXArray? {
        guard !training, allowFusedKernels, indices.size < 64,
              let extracted = Self.extractAffineSwitch(fc2)
        else { return nil }
        let expanded = MLX.expandedDimensions(x, axes: [-2, -3])
        let h1 = fc1(expanded, indices, sortedIndices: false).squeezed(axis: -2)
        let req = MoEReLU2DownReduceRequest(
            hidden: h1,
            indices: indices,
            routerWeights: routerWeights,
            weights: extracted.weights,
            transform: extracted.transform
        )
        guard FusedMoEReLU2Kernel.supportsDownReduce(req) else { return nil }
        return FusedMoEReLU2Kernel.relu2DownReduce(req)
    }

    package static func fusedFC1ReLU2(_ layer: SwitchLinear, x: MLXArray, indices: MLXArray) -> MLXArray? {
        guard let extracted = extractAffineSwitch(layer) else { return nil }
        return dispatchFusedFC1ReLU2(extracted, x: x, indices: indices)
    }

    private static func dispatchFusedFC1ReLU2(
        _ extracted: (weights: MoEReLU2QuantWeights, transform: MoEReLU2PreTransform),
        x: MLXArray,
        indices: MLXArray
    ) -> MLXArray? {
        let req = MoEReLU2FC1Request(
            x: x,
            weights: extracted.weights,
            indices: indices,
            transform: extracted.transform
        )
        guard FusedMoEReLU2Kernel.supportsFC1(req) else { return nil }
        return FusedMoEReLU2Kernel.fc1ReLU2(req)
    }

    package static func extractAffineSwitch(
        _ layer: SwitchLinear
    ) -> (weights: MoEReLU2QuantWeights, transform: MoEReLU2PreTransform)? {
        if let mac = layer as? MACaQSwitchLinear {
            return extractMACaQSwitch(mac)
        }
        guard let quant = layer as? QuantizedSwitchLinear, quant.mode == .affine else { return nil }
        return extractQuantizedSwitch(quant)
    }

    private static func extractMACaQSwitch(
        _ mac: MACaQSwitchLinear
    ) -> (weights: MoEReLU2QuantWeights, transform: MoEReLU2PreTransform)? {
        guard mac.mode == .affine, mac.levels == nil, mac.codebook == nil,
              let biases = mac.biases
        else { return nil }
        let params = mac.parameters()
        guard case .value(let weight)? = params["weight"] else { return nil }
        let bias: MLXArray? = if case .value(let b)? = params["bias"] { b } else { nil }
        let preScale = mac.preScale.size > 0 ? mac.preScale : nil
        return (
            MoEReLU2QuantWeights(
                weight: weight,
                scales: mac.scales,
                biases: biases,
                bias: bias,
                groupSize: mac.groupSize,
                bits: mac.bits
            ),
            MoEReLU2PreTransform(preScale: preScale, hadamardBlock: mac.hadamardBlock)
        )
    }

    private static func extractQuantizedSwitch(
        _ quant: QuantizedSwitchLinear
    ) -> (weights: MoEReLU2QuantWeights, transform: MoEReLU2PreTransform)? {
        let params = quant.parameters()
        guard case .value(let weight)? = params["weight"],
              case .value(let scales)? = params["scales"],
              case .value(let biases)? = params["biases"]
        else { return nil }
        let bias: MLXArray? = if case .value(let b)? = params["bias"] { b } else { nil }
        return (
            MoEReLU2QuantWeights(
                weight: weight,
                scales: scales,
                biases: biases,
                bias: bias,
                groupSize: quant.groupSize,
                bits: quant.bits
            ),
            .identity
        )
    }
}

package final class NemotronSimpleMLP: Module, UnaryLayer {
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    package init(hiddenSize: Int, intermediateSize: Int, bias: Bool = false) {
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: bias)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: bias)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let u = upProj(x)
        return downProj(square(maximum(u, MLXArray(0, dtype: u.dtype))))
    }
}

package final class NemotronMoEGateModule: Module {
    let topK: Int
    let nGroup: Int
    let topkGroup: Int
    let normTopkProb: Bool
    let routedScalingFactor: Float

    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var correctionBias: MLXArray

    package init(_ config: NemotronHConfiguration) {
        self.topK = config.numExpertsPerTok
        self.nGroup = config.nGroup
        self.topkGroup = config.topkGroup
        self.normTopkProb = config.normTopkProb
        self.routedScalingFactor = config.routedScalingFactor
        self._weight.wrappedValue = MLXArray.zeros([config.nRoutedExperts, config.hiddenSize])
        self._correctionBias.wrappedValue = MLXArray.zeros([config.nRoutedExperts])
    }

    package func callAsFunction(_ x: MLXArray) -> FusedMoERouterOutput {
        let logits = matmul(x.asType(.float32), weight.asType(.float32).T)
        return NemotronFastRouter.route(
            logits,
            expertBias: correctionBias,
            config: NemotronFastRouter.Config(
                topK: topK,
                nGroup: nGroup,
                topkGroup: topkGroup,
                normTopkProb: normTopkProb,
                routedScalingFactor: routedScalingFactor
            ),
            training: training
        )
    }
}

package final class NemotronLatentMoEMixer: Module, UnaryLayer {
    let moeLatentSize: Int?
    @ModuleInfo(key: "gate") var gate: NemotronMoEGateModule
    @ModuleInfo(key: "fc1_latent_proj") var fc1LatentProj: Linear?
    @ModuleInfo(key: "fc2_latent_proj") var fc2LatentProj: Linear?
    @ModuleInfo(key: "switch_mlp") var switchMLP: NemotronReLU2SwitchMLP
    @ModuleInfo(key: "shared_experts") var sharedExperts: NemotronSimpleMLP?

    package init(_ config: NemotronHConfiguration, moeLatentSize: Int?) {
        self.moeLatentSize = moeLatentSize
        self._gate.wrappedValue = NemotronMoEGateModule(config)
        let expertDim = moeLatentSize ?? config.hiddenSize
        if let moeLatentSize {
            self._fc1LatentProj.wrappedValue = Linear(config.hiddenSize, moeLatentSize, bias: config.mlpBias)
            self._fc2LatentProj.wrappedValue = Linear(moeLatentSize, config.hiddenSize, bias: config.mlpBias)
        }
        self._switchMLP.wrappedValue = NemotronReLU2SwitchMLP(
            inputDims: expertDim,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.nRoutedExperts,
            bias: config.useBias
        )
        if let shared = config.nSharedExperts, shared > 0, config.moeSharedExpertIntermediateSize > 0 {
            self._sharedExperts.wrappedValue = NemotronSimpleMLP(
                hiddenSize: config.hiddenSize,
                intermediateSize: config.moeSharedExpertIntermediateSize,
                bias: config.mlpBias
            )
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let residuals = x
        let routed = gate(x)
        let latentIn = fc1LatentProj.map { $0(x) } ?? x
        var y: MLXArray
        if let fused = switchMLP.fusedDownReduce(latentIn, indices: routed.indices, routerWeights: routed.weights) {
            y = fc2LatentProj.map { $0(fused) } ?? fused
        } else {
            let expertOut = switchMLP(latentIn, routed.indices)
            if let fc2LatentProj, fc2LatentProj.bias == nil, !(fc2LatentProj is any Quantized) {
                y = LatentMoEReduction.combineAndProjectUp(
                    expertOut: expertOut,
                    weights: routed.weights,
                    groupIndices: nil,
                    numGroups: 1,
                    upProjGroups: fc2LatentProj.weight.expandedDimensions(axis: 0),
                    outputDType: expertOut.dtype
                )
            } else {
                y = LatentMoEReduction.combineGroupLatents(
                    expertOut: expertOut,
                    weights: routed.weights,
                    groupIndices: nil,
                    numGroups: 1
                ).asType(expertOut.dtype)
                if let fc2LatentProj {
                    y = fc2LatentProj(y)
                }
            }
        }
        if let sharedExperts {
            y = y + sharedExperts(residuals)
        }
        return y
    }
}

public final class NemotronLightningModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    public static let modelType = "nemotron_h"
    public static let aliasModelType = "nemotron_lightning"

    struct Backing {
        let model: NemotronHModel
        let recorder: RecordingRMSNorm
    }

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: NemotronHConfiguration
    package let metadata: NemotronLightningMetadata
    package let moeLatentSize: Int?
    package var dflashTargetLayerIds: [Int]?
    package var dflashTapStyle: DFlashTapStyle = .output
    package var eagle3TapConfig: EAGLE3LayerTapConfig?

    let backing: Backing
    let compiledDecode = NemotronCompiledDecodeCache()

    @ModuleInfo(key: "backbone") var backbone: Module
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(configurationData data: Data) throws {
        let normalized = try Self.normalizeConfigurationData(data)
        let decoded = try JSONDecoder.json5().decode(NemotronHConfiguration.self, from: normalized.data)
        self.configuration = decoded
        self.metadata = normalized.metadata
        self.moeLatentSize = normalized.metadata.moeLatentSize
        self.vocabularySize = decoded.vocabSize

        let base = NemotronHModel(decoded)
        self.kvHeads = base.kvHeads

        let topChildren = base.children()
        guard let backboneMod = topChildren[unwrapping: "backbone"] else {
            throw BasaltError.modelConfigurationInvalid(path: decoded.modelType, reason: "NemotronHModel missing backbone module")
        }
        let recorder = RecordingRMSNorm(dimensions: decoded.hiddenSize, eps: decoded.layerNormEpsilon)
        backboneMod.update(modules: ModuleChildren.unflattened([("norm_f", recorder)]))
        self.backing = Backing(model: base, recorder: recorder)
        self._backbone.wrappedValue = backboneMod
        if let head = topChildren[unwrapping: "lm_head"] as? Linear {
            self._lmHead.wrappedValue = head
        }
    }

    public var loraLayers: [Module] {
        backing.model.loraLayers
    }

    public var toolCallFormat: ToolCallFormat? {
        backing.model.toolCallFormat
    }

    public var castPredicate: ((String) -> Bool)? {
        backing.model.castPredicate
    }

    package func embedTokens(_ inputs: MLXArray) -> MLXArray {
        backing.model.embedTokens(inputs)
    }

    package var targetEmbeddingAndHead: (Embedding, Linear?)? {
        guard let emb = backbone.children()[unwrapping: "embeddings"] as? Embedding else { return nil }
        return (emb, lmHead)
    }

    private func syncBackingTopModules() {
        let current = backing.model.children()
        var updates: [(String, Module)] = []
        if current[unwrapping: "backbone"] !== backbone {
            updates.append(("backbone", backbone))
        }
        if (current[unwrapping: "lm_head"] as? Linear) !== lmHead {
            if let lmHead {
                updates.append(("lm_head", lmHead))
            }
        }
        if !updates.isEmpty {
            backing.model.update(modules: ModuleChildren.unflattened(updates))
            compiledDecode.invalidate()
            backing.model.invalidateCompiledTraces()
        }
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    @discardableResult
    public override func update(
        modules: ModuleChildren, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        invalidateCompiledTraces()
        return try super.update(modules: modules, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        invalidateCompiledTraces()
        try super.updateModule(key: key, value)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        syncBackingTopModules()
        let was1D = inputs.ndim == 1
        let ids = was1D ? inputs[.newAxis] : inputs
        let seqLen = ids.dim(1)
        if let cache, Self.hasArmedMamba(in: cache) {
            guard Self.canAcceptArmedWrite(in: cache, seqLen: seqLen) else {
                return was1D
                    ? MLXArray.zeros([0, vocabularySize], dtype: .float32)
                    : MLXArray.zeros([ids.dim(0), 0, vocabularySize], dtype: .float32)
            }
            let logits = forwardArmedWithRewind(
                ids: ids,
                cache: cache,
                state: nil,
                auxConfig: nil,
                emitHidden: false
            ).logits
            return was1D ? logits.squeezed(axis: 0) : logits
        }
        if let cache,
           let compiled = forwardCompiledSingleToken(ids: ids, cache: cache, emitHidden: false, auxConfig: nil)
        {
            Self.advanceMambaOffsets(in: cache, by: 1)
            return was1D ? compiled.logits.squeezed(axis: 0) : compiled.logits
        }
        if let fused = forwardFusedPrefillLogits(ids: ids, was1D: was1D, cache: cache) {
            return fused
        }
        let innerCache = Self.backingCache(for: cache)
        let logits = backing.model(ids, cache: innerCache)
        if let cache {
            Self.advanceMambaOffsets(in: cache, by: seqLen)
        }
        return was1D ? logits.squeezed(axis: 0) : logits
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        syncBackingTopModules()
        let emit = state?[mtpEmitFlagKey] ?? false
        guard emit else {
            return LMOutput(logits: callAsFunction(input.tokens, cache: cache), state: state)
        }
        let ids = input.tokens.ndim == 1 ? input.tokens[.newAxis] : input.tokens
        let auxConfig = resolveAuxCaptureConfig()
        if let cache, Self.hasArmedMamba(in: cache) {
            guard Self.canAcceptArmedWrite(in: cache, seqLen: ids.dim(1)) else {
                return LMOutput(logits: MLXArray.zeros([ids.dim(0), 0, vocabularySize], dtype: .float32), state: nil)
            }
            return forwardArmedWithRewind(
                ids: ids,
                cache: cache,
                state: state,
                auxConfig: auxConfig,
                emitHidden: true
            )
        }
        let out = forwardEmittingSinglePass(ids: ids, cache: cache, state: state, auxConfig: auxConfig)
        if let cache {
            Self.advanceMambaOffsets(in: cache, by: ids.dim(1))
        }
        return out
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try backing.model.newCache(parameters: parameters).map { layer in
            if let mamba = layer as? MambaCache {
                return NemotronMambaCache(wrapping: mamba)
            }
            return layer
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let stripped = weights.filter { !$0.key.hasPrefix("mtp.") }
        return backing.model.sanitize(weights: stripped)
    }

    static func normalizeConfigurationData(_ data: Data) throws -> (data: Data, metadata: NemotronLightningMetadata) {
        guard var json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            return (data, NemotronLightningMetadata.empty)
        }
        let metadata = NemotronLightningMetadata.parse(from: json)
        var mutated = false
        if let effectiveDType = metadata.effectiveDType {
            let rawDType = (json["dtype"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            let rawTorch = (json["torch_dtype"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if rawDType != effectiveDType {
                json["dtype"] = effectiveDType
                mutated = true
            }
            if rawTorch != effectiveDType {
                json["torch_dtype"] = effectiveDType
                mutated = true
            }
        }
        if json["hybrid_override_pattern"] == nil,
           let blocks = (json["layers_block_type"] as? [String]) ?? (json["layer_types"] as? [String])
        {
            json["hybrid_override_pattern"] = try Self.encodeBlockPattern(blocks)
            if json["num_hidden_layers"] == nil {
                json["num_hidden_layers"] = blocks.count
            }
            mutated = true
        }
        guard mutated else {
            return (data, metadata)
        }
        let rewritten = try JSONSerialization.data(withJSONObject: json)
        return (rewritten, metadata)
    }
}

extension NemotronLightningModel {
    private static func normalizeSingleRowInput(_ input: LMInput) -> LMInput {
        let text = input.text
        guard text.tokens.ndim == 2, text.tokens.dim(0) == 1 else { return input }
        let flatMask = text.mask.map { $0.ndim >= 2 && $0.dim(0) == 1 ? $0[0] : $0 }
        return LMInput(
            text: LMInput.Text(tokens: text.tokens[0], mask: flatMask),
            image: input.image,
            video: input.video,
            audio: input.audio
        )
    }

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let normalized = Self.normalizeSingleRowInput(input)
        let singleSequence = (normalized.text.tokens.ndim < 2 || normalized.text.tokens.dim(0) == 1)
            && normalized.text.sequenceLengths == nil
        let pruneHead = !training
            && singleSequence
            && prefill.lastRowLogitsOnly
            && state?[mtpEmitFlagKey] != true
            && currentBasaltForwardProbe == nil
            && !Self.hasArmedMamba(in: cache)
        guard pruneHead else {
            return .tokens(try prefillAllButTail(normalized, cache: cache, state: state, prefill: prefill))
        }
        backing.recorder.keepLastRowOnly = true
        defer { backing.recorder.keepLastRowOnly = false }
        let tail = try prefillAllButTail(normalized, cache: cache, state: state, prefill: prefill)
        let tailLength = tail.tokens.ndim == 0 ? 0 : tail.tokens.dim(-1)
        guard tailLength > 1 else { return .tokens(tail) }
        let ids = tail.tokens.ndim == 1 ? tail.tokens[.newAxis] : tail.tokens
        let logits = withPreparedCache(cache, lengths: tail.sequenceLengths) {
            callAsFunction(ids, cache: cache.isEmpty ? nil : cache)
        }
        let total = normalized.text.tokens.size
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: logits, state: state))
    }
}
