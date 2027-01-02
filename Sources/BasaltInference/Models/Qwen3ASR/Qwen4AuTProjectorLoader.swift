import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class Qwen4LoadedAudioProjector {
    public let kind: Qwen4AudioProjectorFormat
    public let config: Qwen3ASRAudioConfig
    public let tower: Qwen3ASRAudioTower
    public let dtype: DType

    public var outputDim: Int { config.outputDim }

    public init(
        kind: Qwen4AudioProjectorFormat,
        config: Qwen3ASRAudioConfig,
        tower: Qwen3ASRAudioTower,
        dtype: DType
    ) {
        self.kind = kind
        self.config = config
        self.tower = tower
        self.dtype = dtype
    }

    public func encodeMelFeatures(_ melFeatures: MLXArray) throws(BasaltError) -> MLXArray {
        let (batch, timeFrames) = try validateMelShape(melFeatures)
        try Qwen4AuTProjectorLoader.requireFinite(melFeatures, label: "melFeatures")
        let encoded = tower(melFeatures)
        let expectedTokens = config.outputTokenCount(forMelFrames: timeFrames)
        guard encoded.ndim == 3,
              encoded.dim(0) == batch,
              encoded.dim(1) == expectedTokens,
              encoded.dim(2) == config.outputDim else {
            throw .modelInferenceError(
                details: "AuT audio tower output shape \(encoded.shape) != [\(batch), \(expectedTokens), \(config.outputDim)]"
            )
        }
        try Qwen4AuTProjectorLoader.requireFinite(encoded, label: "audioEmbeddings")
        return encoded
    }

    private func validateMelShape(_ mel: MLXArray) throws(BasaltError) -> (batch: Int, timeFrames: Int) {
        let bins = config.numMelBins
        if mel.ndim == 2 {
            guard mel.dim(0) > 0, mel.dim(1) > 0 else {
                throw .invalidRequestStructure(details: "AuT mel features must have positive dimensions, got \(mel.shape)")
            }
            if mel.dim(0) == bins { return (1, mel.dim(1)) }
            if mel.dim(1) == bins { return (1, mel.dim(0)) }
            throw .invalidRequestStructure(details: "AuT mel features shape \(mel.shape) does not match num_mel_bins \(bins)")
        }
        if mel.ndim == 3 {
            guard mel.dim(0) > 0, mel.dim(1) > 0, mel.dim(2) > 0 else {
                throw .invalidRequestStructure(details: "AuT mel features must have positive dimensions, got \(mel.shape)")
            }
            if mel.dim(1) == bins { return (mel.dim(0), mel.dim(2)) }
            if mel.dim(2) == bins { return (mel.dim(0), mel.dim(1)) }
            throw .invalidRequestStructure(details: "AuT mel features shape \(mel.shape) does not match num_mel_bins \(bins)")
        }
        throw .invalidRequestStructure(details: "AuT mel features must be 2D or 3D, got rank \(mel.ndim)")
    }
}

public struct Qwen4AudioSpliceRequest {
    public let inputIds: MLXArray
    public let audioEmbeddings: MLXArray
    public let audioTokenId: Int
    public let injectionLayer: Int
    public let cache: [KVCache]?

    public init(
        inputIds: MLXArray,
        audioEmbeddings: MLXArray,
        audioTokenId: Int,
        injectionLayer: Int = 0,
        cache: [KVCache]? = nil
    ) {
        self.inputIds = inputIds
        self.audioEmbeddings = audioEmbeddings
        self.audioTokenId = audioTokenId
        self.injectionLayer = injectionLayer
        self.cache = cache
    }
}

public enum Qwen4AuTProjectorLoader {
    static let firstConvWeight = "conv2d1.weight"

    public static func loadAudioTower(
        from url: URL,
        targetHiddenSize: Int? = nil,
        dtype: DType? = nil
    ) throws(BasaltError) -> Qwen4LoadedAudioProjector {
        let safeURL = try validateAndResolveGGUFURL(url)
        let gguf = try GGUFFile(url: safeURL)
        return try loadAudioTower(from: gguf, targetHiddenSize: targetHiddenSize, dtype: dtype)
    }

    public static func loadAudioTower(
        from gguf: GGUFFile,
        targetHiddenSize: Int? = nil,
        dtype: DType? = nil
    ) throws(BasaltError) -> Qwen4LoadedAudioProjector {
        let path = gguf.url.path
        let names = gguf.tensors.map(\.name)
        guard let kind = Qwen4AuTGGUFKeyMapper.detectProjectorKind(metadata: gguf.metadata, tensorNames: names),
              kind != .o4NativeSVE3 else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF file does not contain an AuT or Omni-Input audio encoder")
        }
        var dimsByName: [String: [Int]] = [:]
        dimsByName.reserveCapacity(gguf.tensors.count)
        for tensor in gguf.tensors { dimsByName[tensor.name] = tensor.dims }
        let config = try Qwen4AuTGGUFKeyMapper.inferAudioConfig(from: gguf.metadata, tensorDims: dimsByName, path: path)
        try validateTargetHiddenSize(config.outputDim, targetHiddenSize: targetHiddenSize, path: path)
        var audioTensors: [(localKey: String, tensor: GGUFTensor)] = []
        audioTensors.reserveCapacity(gguf.tensors.count)
        for tensor in gguf.tensors {
            if let localKey = Qwen4AuTGGUFKeyMapper.mapToQwen3ASRTowerKey(tensor.name) {
                audioTensors.append((localKey, tensor))
            }
        }
        guard !audioTensors.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF file contains no mappable AuT audio tower tensors")
        }
        try validateGGUFLayerCoverage(
            localKeys: audioTensors.map(\.localKey),
            expectedLayers: config.encoderLayers,
            path: path
        )
        let resolvedDType = dtype ?? preferredDType(for: audioTensors.map { $0.tensor })
        let mapped = try decodeGGUFAudioTensors(audioTensors, from: gguf, config: config, dtype: resolvedDType)
        return try installTower(mappedWeights: mapped, config: config, kind: kind, dtype: resolvedDType, path: path)
    }

    public static func loadAudioTower(
        weights: [String: MLXArray],
        config: Qwen3ASRAudioConfig,
        kind: Qwen4AudioProjectorFormat = .autGGUF,
        targetHiddenSize: Int? = nil
    ) throws(BasaltError) -> Qwen4LoadedAudioProjector {
        guard kind != .o4NativeSVE3 else {
            throw .modelConfigurationInvalid(path: "<qwen4-aut>", reason: "o4_native_sve3 is a binary embedding format, not an AuT audio tower")
        }
        let validConfig = try config.validated(path: "<qwen4-aut>")
        try validateTargetHiddenSize(validConfig.outputDim, targetHiddenSize: targetHiddenSize, path: "<qwen4-aut>")
        var localEntries: [(String, String, MLXArray)] = []
        localEntries.reserveCapacity(weights.count)
        var convShapes: [String: [Int]] = [:]
        for (rawKey, rawValue) in weights {
            guard let localKey = Qwen4AuTGGUFKeyMapper.mapToQwen3ASRTowerKey(rawKey) else { continue }
            if Qwen4AuTGGUFKeyMapper.isConv2dWeightKey(localKey) {
                convShapes["audio_tower." + localKey] = rawValue.shape
            }
            localEntries.append((rawKey, localKey, rawValue))
        }
        let checkpointIsOIHW = Qwen3ASRWeightKeyMapper.inferConv2dOIHWLayout(
            shapesByCanonicalKey: convShapes,
            audioConfig: validConfig
        )
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(localEntries.count)
        for (rawKey, localKey, rawValue) in localEntries {
            guard mapped[localKey] == nil else {
                throw .weightsCorrupted(path: "<qwen4-aut>", reason: "duplicate mapped audio tensor key '\(localKey)'")
            }
            try requireFinite(rawValue, label: rawKey)
            var value = rawValue
            if Qwen4AuTGGUFKeyMapper.needsConv2dOIHWToOHWITranspose(
                localKey: localKey,
                tensorShape: value.shape,
                audioConfig: validConfig,
                checkpointIsOIHW: checkpointIsOIHW
            ) {
                value = value.transposed(0, 2, 3, 1)
            } else if Qwen4AuTGGUFKeyMapper.isConv2dBiasKey(localKey) {
                value = normalizeConv2dBias(value, channels: validConfig.downsampleHiddenSize)
            }
            mapped[localKey] = value
        }
        guard !mapped.isEmpty else {
            throw .modelConfigurationInvalid(path: "<qwen4-aut>", reason: "no mappable AuT audio tower weights supplied")
        }
        let resolvedDType = mapped[firstConvWeight]?.dtype ?? .float32
        return try installTower(mappedWeights: mapped, config: validConfig, kind: kind, dtype: resolvedDType, path: "<qwen4-aut>")
    }

    public static func decodeSVE3(
        from data: Data,
        target: Qwen4SVE3ValidationTarget,
        path: String = "<sve3>"
    ) throws(BasaltError) -> (header: Qwen4SVE3EmbeddingHeader, embeddings: MLXArray) {
        let decoded = try Qwen4SVE3BinaryCodec.decode(from: data, target: target, path: path)
        var tensor = MLXArray(decoded.values, [1, decoded.header.tokenCount, decoded.header.hiddenDim])
        if decoded.header.dtype == .bfloat16 { tensor = tensor.asType(.bfloat16) }
        return (decoded.header, tensor)
    }

    public static func forwardWithAudio(
        model: Qwen4Model,
        request: Qwen4AudioSpliceRequest
    ) throws(BasaltError) -> MLXArray {
        let plan = try prepareSplicePlan(config: model.configuration, request: request)
        let textEmbeds = model.model.embedTokens(plan.safeIds)
        if request.injectionLayer == 0 {
            let merged = plan.applyToEmbeddings(textEmbeds)
            return model.projectLogits(model.model(inputsEmbeds: merged, cache: request.cache))
        }
        guard let probe = plan.makeResidualProbe(hcCount: model.configuration.hcCount) else {
            return model.projectLogits(model.model(inputsEmbeds: textEmbeds, cache: request.cache))
        }
        let hidden = model.model(inputsEmbeds: textEmbeds, cache: request.cache, probe: probe)
        guard probe.didSplice else {
            throw .modelInferenceError(details: "Qwen4 SVE3 residual splice did not execute at layer \(request.injectionLayer)")
        }
        return model.projectLogits(hidden)
    }

    public static func forwardWithAudio(
        model: Qwen4ExpModel,
        request: Qwen4AudioSpliceRequest
    ) throws(BasaltError) -> MLXArray {
        let plan = try prepareSplicePlan(config: model.configuration.base, request: request)
        let textEmbeds = model.model.embedTokens(plan.safeIds)
        if request.injectionLayer == 0 {
            let merged = plan.applyToEmbeddings(textEmbeds)
            return model.projectLogits(model.model(inputsEmbeds: merged, pleInputIds: plan.safeIds, cache: request.cache))
        }
        guard let probe = plan.makeResidualProbe(hcCount: model.configuration.base.hcCount) else {
            return model.projectLogits(model.model(inputsEmbeds: textEmbeds, pleInputIds: plan.safeIds, cache: request.cache))
        }
        let hidden = model.model(inputsEmbeds: textEmbeds, pleInputIds: plan.safeIds, cache: request.cache, probe: probe)
        guard probe.didSplice else {
            throw .modelInferenceError(details: "Qwen4Exp SVE3 residual splice did not execute at layer \(request.injectionLayer)")
        }
        return model.projectLogits(hidden)
    }
}

extension Qwen4AuTProjectorLoader {
    public static func forwardWithMel(
        model: Qwen4Model,
        projector: Qwen4LoadedAudioProjector,
        inputIds: MLXArray,
        melFeatures: MLXArray,
        audioTokenId: Int,
        cache: [KVCache]? = nil
    ) throws(BasaltError) -> MLXArray {
        let audioEmbeddings = try projector.encodeMelFeatures(melFeatures)
        return try forwardWithAudio(
            model: model,
            request: Qwen4AudioSpliceRequest(
                inputIds: inputIds,
                audioEmbeddings: audioEmbeddings,
                audioTokenId: audioTokenId,
                injectionLayer: 0,
                cache: cache
            )
        )
    }

    public static func forwardWithMel(
        model: Qwen4ExpModel,
        projector: Qwen4LoadedAudioProjector,
        inputIds: MLXArray,
        melFeatures: MLXArray,
        audioTokenId: Int,
        cache: [KVCache]? = nil
    ) throws(BasaltError) -> MLXArray {
        let audioEmbeddings = try projector.encodeMelFeatures(melFeatures)
        return try forwardWithAudio(
            model: model,
            request: Qwen4AudioSpliceRequest(
                inputIds: inputIds,
                audioEmbeddings: audioEmbeddings,
                audioTokenId: audioTokenId,
                injectionLayer: 0,
                cache: cache
            )
        )
    }

    public static func forwardWithSVE3(
        model: Qwen4Model,
        sve3Data: Data,
        inputIds: MLXArray,
        audioTokenId: Int,
        cache: [KVCache]? = nil
    ) throws(BasaltError) -> MLXArray {
        let target = Qwen4SVE3ValidationTarget(
            expectedHiddenDim: model.configuration.hiddenSize,
            numLayers: model.configuration.numHiddenLayers,
            hcCount: model.configuration.hcCount
        )
        let (header, embeddings) = try decodeSVE3(from: sve3Data, target: target)
        return try forwardWithAudio(
            model: model,
            request: Qwen4AudioSpliceRequest(
                inputIds: inputIds,
                audioEmbeddings: embeddings,
                audioTokenId: audioTokenId,
                injectionLayer: header.injectionLayer,
                cache: cache
            )
        )
    }

    public static func forwardWithSVE3(
        model: Qwen4ExpModel,
        sve3Data: Data,
        inputIds: MLXArray,
        audioTokenId: Int,
        cache: [KVCache]? = nil
    ) throws(BasaltError) -> MLXArray {
        let base = model.configuration.base
        let target = Qwen4SVE3ValidationTarget(
            expectedHiddenDim: base.hiddenSize,
            numLayers: base.numHiddenLayers,
            hcCount: base.hcCount
        )
        let (header, embeddings) = try decodeSVE3(from: sve3Data, target: target)
        return try forwardWithAudio(
            model: model,
            request: Qwen4AudioSpliceRequest(
                inputIds: inputIds,
                audioEmbeddings: embeddings,
                audioTokenId: audioTokenId,
                injectionLayer: header.injectionLayer,
                cache: cache
            )
        )
    }

    static func requireFinite(_ array: MLXArray, label: String) throws(BasaltError) {
        guard array.size > 0 else { return }
        let fp = array.asType(.float32)
        let bad = (MLX.isNaN(fp).asType(.int32).sum() + MLX.isInf(fp).asType(.int32).sum()).item(Int.self)
        guard bad == 0 else {
            throw .weightsCorrupted(path: label, reason: "\(label) contains \(bad) non-finite value(s)")
        }
    }
}

private extension Qwen4AuTProjectorLoader {
    static func validateTargetHiddenSize(
        _ outputDim: Int,
        targetHiddenSize: Int?,
        path: String
    ) throws(BasaltError) {
        guard let targetHiddenSize else { return }
        guard targetHiddenSize > 0, outputDim == targetHiddenSize else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "AuT audio output_dim (\(outputDim)) != target Qwen4 hidden_size (\(targetHiddenSize))"
            )
        }
    }

    static func preferredDType(for tensors: [GGUFTensor]) -> DType {
        if tensors.allSatisfy({ $0.type == .f32 }) { return .float32 }
        if tensors.allSatisfy({ $0.type == .f32 || $0.type == .f16 }) { return .float16 }
        return .bfloat16
    }

    static func decodeGGUFAudioTensors(
        _ audioTensors: [(localKey: String, tensor: GGUFTensor)],
        from gguf: GGUFFile,
        config: Qwen3ASRAudioConfig,
        dtype: DType
    ) throws(BasaltError) -> [String: MLXArray] {
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(audioTensors.count)
        let path = gguf.url.path
        let hasPostNorm = audioTensors.contains { $0.localKey == "ln_post.weight" || $0.localKey == "ln_post.bias" }
        let expectedShapes = try expectedGGUFAudioShapes(config: config, hasPostNorm: hasPostNorm, path: path)
        for (localKey, tensor) in audioTensors {
            guard mapped[localKey] == nil else {
                throw .weightsCorrupted(path: path, reason: "duplicate mapped audio tensor key '\(localKey)'")
            }
            let shape = try validatePreDecodeGGUFTensor(
                localKey: localKey,
                tensor: tensor,
                expectedShapes: expectedShapes,
                channels: config.downsampleHiddenSize,
                path: path
            )
            let floats = gguf.floats(tensor)
            guard floats.allSatisfy(\.isFinite) else {
                throw .weightsCorrupted(path: path, reason: "GGUF tensor '\(tensor.name)' contains non-finite values")
            }
            var array = MLXArray(floats, shape).asType(dtype)
            if Qwen4AuTGGUFKeyMapper.isConv2dWeightKey(localKey) {
                array = array.transposed(0, 2, 3, 1)
            } else if Qwen4AuTGGUFKeyMapper.isConv2dBiasKey(localKey) {
                array = normalizeConv2dBias(array, channels: config.downsampleHiddenSize)
            }
            mapped[localKey] = array
        }
        return mapped
    }

    static func normalizeConv2dBias(_ bias: MLXArray, channels: Int) -> MLXArray {
        guard bias.ndim > 1, bias.size == channels, bias.shape.filter({ $0 != 1 }) == [channels] else {
            return bias
        }
        return bias.reshaped(channels)
    }

    static func installTower(
        mappedWeights: [String: MLXArray],
        config: Qwen3ASRAudioConfig,
        kind: Qwen4AudioProjectorFormat,
        dtype: DType,
        path: String
    ) throws(BasaltError) -> Qwen4LoadedAudioProjector {
        let validConfig = try config.validated(path: path)
        let tower = Qwen3ASRAudioTower(validConfig)
        let hasPostNorm = mappedWeights["ln_post.weight"] != nil || mappedWeights["ln_post.bias"] != nil
        if hasPostNorm {
            tower.enablePostLayerNormIfNeeded()
        } else {
            tower.disablePostLayerNorm()
        }
        do {
            try tower.update(parameters: ModuleParameters.unflattened(mappedWeights), verify: [.all])
        } catch {
            throw .weightsCorrupted(path: path, reason: "AuT audio tower strict load failed: \(error.localizedDescription)")
        }
        tower.invalidateCompiledTraces()
        eval(tower)
        return Qwen4LoadedAudioProjector(kind: kind, config: config, tower: tower, dtype: dtype)
    }
}

private extension Qwen4AuTProjectorLoader {
    struct SplicePlan {
        let safeIds: MLXArray
        let mask: MLXArray
        let gathered: MLXArray?
        let featureWidth: Int
        let hiddenSize: Int
        let injectionLayer: Int

        func applyToEmbeddings(_ textEmbeds: MLXArray) -> MLXArray {
            guard let gathered else { return textEmbeds }
            return MLX.where(mask[.ellipsis, .newAxis], gathered.asType(textEmbeds.dtype), textEmbeds)
        }

        func makeResidualProbe(hcCount: Int) -> Qwen4SVE3ResidualSpliceProbe? {
            guard let gathered else { return nil }
            let replacement = (featureWidth == hiddenSize && hcCount > 1)
                ? MLX.tiled(gathered, repetitions: [1, 1, hcCount])
                : gathered
            return Qwen4SVE3ResidualSpliceProbe(
                triggerAfterLayer: injectionLayer - 1,
                mask: mask[.ellipsis, .newAxis],
                replacement: replacement
            )
        }
    }

    static func prepareSplicePlan(
        config: Qwen4Configuration,
        request: Qwen4AudioSpliceRequest
    ) throws(BasaltError) -> SplicePlan {
        let ids: MLXArray
        if request.inputIds.ndim == 1 {
            ids = request.inputIds.expandedDimensions(axis: 0)
        } else if request.inputIds.ndim == 2 {
            ids = request.inputIds
        } else {
            throw .invalidRequestStructure(details: "qwen4 audio inputIds must be 1D or 2D, got rank \(request.inputIds.ndim)")
        }
        guard ids.dim(0) > 0, ids.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "qwen4 audio inputIds must be non-empty")
        }
        guard request.injectionLayer >= 0, request.injectionLayer < config.numHiddenLayers else {
            throw .invalidRequestStructure(
                details: "qwen4 audio injectionLayer \(request.injectionLayer) outside 0..<\(config.numHiddenLayers)"
            )
        }
        guard let audioToken32 = Int32(exactly: request.audioTokenId),
              let vocabSize32 = Int32(exactly: config.vocabSize),
              vocabSize32 > 0 else {
            throw .invalidRequestStructure(details: "qwen4 audioTokenId or vocabSize exceeds int32 range")
        }
        let flatFeatures = try flattenAudioEmbeddings(request.audioEmbeddings, config: config, injectionLayer: request.injectionLayer)
        let mask = ids .== audioToken32
        let placeholderCount = mask.asType(.int32).sum().item(Int.self)
        let featureCount = flatFeatures.dim(0)
        guard placeholderCount == featureCount else {
            throw .invalidRequestStructure(
                details: "qwen4 audio placeholder count (\(placeholderCount)) != embedding count (\(featureCount))"
            )
        }
        let inBounds = (ids .>= Int32(0)) .&& (ids .< vocabSize32)
        let safeIds = MLX.where(inBounds .&& (.!mask), ids, Int32(0))
        let gathered: MLXArray?
        if featureCount > 0 {
            let rawIndex = cumsum(mask.reshaped(-1).asType(.int32), axis: 0) - Int32(1)
            let clipped = MLX.clip(rawIndex, min: Int32(0), max: Int32(featureCount - 1)).reshaped(mask.shape)
            gathered = flatFeatures.take(clipped, axis: 0)
        } else {
            gathered = nil
        }
        return SplicePlan(
            safeIds: safeIds,
            mask: mask,
            gathered: gathered,
            featureWidth: flatFeatures.dim(1),
            hiddenSize: config.hiddenSize,
            injectionLayer: request.injectionLayer
        )
    }

    static func flattenAudioEmbeddings(
        _ audioEmbeddings: MLXArray,
        config: Qwen4Configuration,
        injectionLayer: Int
    ) throws(BasaltError) -> MLXArray {
        let flat: MLXArray
        if audioEmbeddings.ndim == 2 {
            flat = audioEmbeddings
        } else if audioEmbeddings.ndim == 3 {
            flat = audioEmbeddings.reshaped(-1, audioEmbeddings.dim(2))
        } else {
            throw .invalidRequestStructure(details: "qwen4 audioEmbeddings must be 2D or 3D, got rank \(audioEmbeddings.ndim)")
        }
        try requireFinite(flat, label: "audioEmbeddings")
        let width = flat.dim(1)
        let (hyperWidth, overflow) = config.hiddenSize.multipliedReportingOverflow(by: config.hcCount)
        guard !overflow, hyperWidth > 0 else {
            throw .modelConfigurationInvalid(path: "qwen4", reason: "qwen4 hyper-connection width overflowed")
        }
        if injectionLayer == 0 {
            guard width == config.hiddenSize else {
                throw .invalidRequestStructure(details: "qwen4 layer-0 audio width (\(width)) != hidden_size (\(config.hiddenSize))")
            }
        } else {
            let validWidth = width == config.hiddenSize || (config.hcCount > 1 && width == hyperWidth)
            guard validWidth else {
                throw .invalidRequestStructure(
                    details: "qwen4 SVE3 layer-\(injectionLayer) width (\(width)) != hidden_size (\(config.hiddenSize)) or hyper width (\(hyperWidth))"
                )
            }
        }
        return flat
    }
}

private final class Qwen4SVE3ResidualSpliceProbe: ForwardProbe {
    let triggerAfterLayer: Int
    let mask: MLXArray
    let replacement: MLXArray
    private(set) var didSplice = false

    init(triggerAfterLayer: Int, mask: MLXArray, replacement: MLXArray) {
        self.triggerAfterLayer = triggerAfterLayer
        self.mask = mask
        self.replacement = replacement
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        guard !didSplice, layer == triggerAfterLayer else { return hidden }
        didSplice = true
        return MLX.where(mask, replacement.asType(hidden.dtype), hidden)
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
}
