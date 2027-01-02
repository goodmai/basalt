import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct Qwen4AuTAudioProjectorConfig: Sendable, Codable, Equatable {
    public var contract: Qwen4AudioProjectorContract
    public var audioConfig: Qwen3ASRAudioConfig

    public init(contract: Qwen4AudioProjectorContract, audioConfig: Qwen3ASRAudioConfig) {
        self.contract = contract
        self.audioConfig = audioConfig
    }

    public static func qwen4_35B_A3B(
        layout: Qwen4AudioProjectorModalityLayout = .visionAndAudio,
        precision: Qwen4AudioProjectorPrecision = .f16,
        targetHiddenSize: Int = 2048
    ) -> Qwen4AuTAudioProjectorConfig {
        let contract = Qwen4AudioProjectorContract.celsusQwen435BAuT(
            layout: layout,
            precision: precision,
            targetHiddenSize: targetHiddenSize
        )
        let audio = Qwen3ASRAudioConfig {
            $0.modelType = "qwen4_aut_audio_projector"
            $0.numMelBins = 128
            $0.downsampleHiddenSize = 480
            $0.dModel = 1280
            $0.encoderLayers = 32
            $0.encoderAttentionHeads = 20
            $0.encoderFfnDim = 5120
            $0.outputDim = targetHiddenSize
            $0.nWindow = 50
            $0.nWindowInfer = 800
            $0.convChunksize = 500
            $0.activationFunction = "gelu"
        }
        return Qwen4AuTAudioProjectorConfig(contract: contract, audioConfig: audio)
    }

    public static func o4NativeLayer2Bridge(
        precision: Qwen4AudioProjectorPrecision = .bf16,
        targetHiddenSize: Int = 2048
    ) -> Qwen4AuTAudioProjectorConfig {
        let contract = Qwen4AudioProjectorContract.o4NativeSVE3Layer2(
            precision: precision,
            targetHiddenSize: targetHiddenSize
        )
        let audio = Qwen3ASRAudioConfig {
            $0.modelType = "o4_native"
            $0.numMelBins = 128
            $0.downsampleHiddenSize = 480
            $0.dModel = 1280
            $0.encoderLayers = 32
            $0.encoderAttentionHeads = 20
            $0.encoderFfnDim = 5120
            $0.outputDim = targetHiddenSize
            $0.nWindow = 50
            $0.nWindowInfer = 800
            $0.convChunksize = 500
            $0.activationFunction = "gelu"
        }
        return Qwen4AuTAudioProjectorConfig(contract: contract, audioConfig: audio)
    }

    public static func tiny(
        targetHiddenSize: Int = 64,
        kind: Qwen4AudioProjectorKind = .autMMProj
    ) -> Qwen4AuTAudioProjectorConfig {
        let contract: Qwen4AudioProjectorContract
        switch kind {
        case .autMMProj:
            contract = Qwen4AudioProjectorContract(kind: .autMMProj, sourceRepoID: Qwen4AudioProjectorContract.celsusOmniInputRepoID) {
                $0.modalityLayout = .visionAndAudio
                $0.precision = .f16
                $0.encoderDim = 32
                $0.targetQwen4HiddenSize = targetHiddenSize
                $0.graftLayerIndex = 0
                $0.sve3ResidualDim = nil
                $0.targetNumLayers = 4
            }
        case .o4NativeSVE3:
            contract = Qwen4AudioProjectorContract(kind: .o4NativeSVE3, sourceRepoID: Qwen4AudioProjectorContract.o4NativePrepreviewRepoID) {
                $0.modalityLayout = .audioOnly
                $0.precision = .bf16
                $0.encoderDim = 32
                $0.targetQwen4HiddenSize = targetHiddenSize
                $0.graftLayerIndex = Qwen4AudioProjectorContract.o4NativeGraftLayerIndex
                $0.sve3ResidualDim = targetHiddenSize
                $0.targetNumLayers = 4
            }
        }
        let audio = Qwen3ASRAudioConfig {
            $0.modelType = kind == .autMMProj ? "qwen4_audio" : "o4_native"
            $0.numMelBins = 16
            $0.downsampleHiddenSize = 8
            $0.dModel = 32
            $0.encoderLayers = 2
            $0.encoderAttentionHeads = 4
            $0.encoderFfnDim = 64
            $0.outputDim = targetHiddenSize
            $0.nWindow = 4
            $0.nWindowInfer = 16
            $0.convChunksize = 2
            $0.maxSourcePositions = 64
            $0.activationFunction = "gelu"
        }
        return Qwen4AuTAudioProjectorConfig(contract: contract, audioConfig: audio)
    }

    public func validated(
        againstQwen4HiddenSize expectedHiddenSize: Int? = nil,
        qwen4LayerCount: Int? = nil,
        path: String = "qwen4_aut_audio_projector"
    ) throws(BasaltError) -> Qwen4AuTAudioProjectorConfig {
        let validContract = try contract.validated(
            againstTargetHiddenSize: expectedHiddenSize,
            targetLayerCount: qwen4LayerCount,
            path: path
        )
        let validAudio = try audioConfig.validated(path: path)
        guard validAudio.dModel == validContract.encoderDim else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "qwen4 AuT audio d_model (\(validAudio.dModel)) != contract encoderDim (\(validContract.encoderDim))"
            )
        }
        guard validAudio.outputDim == validContract.targetQwen4HiddenSize else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "qwen4 AuT audio output_dim (\(validAudio.outputDim)) != target Qwen4 hidden_size (\(validContract.targetQwen4HiddenSize))"
            )
        }
        return Qwen4AuTAudioProjectorConfig(contract: validContract, audioConfig: validAudio)
    }

    public func validated(
        for geometry: Qwen4ModelGeometry,
        path: String = "qwen4_aut_audio_projector"
    ) throws(BasaltError) -> Qwen4AuTAudioProjectorConfig {
        try validated(
            againstQwen4HiddenSize: geometry.hiddenSize,
            qwen4LayerCount: geometry.numHiddenLayers,
            path: path
        )
    }

    public func makeAudioTower(
        againstQwen4HiddenSize expectedHiddenSize: Int? = nil,
        qwen4LayerCount: Int? = nil
    ) throws(BasaltError) -> Qwen3ASRAudioTower {
        let valid = try validated(
            againstQwen4HiddenSize: expectedHiddenSize,
            qwen4LayerCount: qwen4LayerCount
        )
        return Qwen3ASRAudioTower(valid.audioConfig)
    }
}

public enum QwenAudio4Bridge {
    public static func makeHotwordLogitBiasVector(
        vocabSize: Int,
        plan: QwenAudio4ASRContextBiasPlan,
        dtype: DType = .float32
    ) throws(BasaltError) -> MLXArray {
        guard vocabSize > 0 else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr: vocabSize must be positive")
        }
        var bias = Array(repeating: Float(0), count: vocabSize)
        for (tokenId, boost) in plan.tokenLogitBoosts {
            guard (0 ..< vocabSize).contains(tokenId) else {
                throw .invalidRequestStructure(details: "qwen_audio_4_asr: hotword tokenId \(tokenId) outside vocabSize \(vocabSize)")
            }
            guard boost.isFinite, boost >= 0, boost <= QwenAudio4ASRContextAndDiarizationCore.maxHotwordBoost else {
                throw .invalidRequestStructure(details: "qwen_audio_4_asr: hotword boost \(boost) outside valid bounds")
            }
            bias[tokenId] = boost
        }
        return MLXArray(bias, [vocabSize]).asType(dtype)
    }

    public static func applyHotwordLogitBias(
        logits: MLXArray,
        plan: QwenAudio4ASRContextBiasPlan
    ) throws(BasaltError) -> MLXArray {
        guard logits.ndim >= 1, logits.size > 0, logits.dim(-1) > 0 else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr: logits tensor must have positive trailing vocab dimension")
        }
        guard isFinite(logits).all().item(Bool.self) else {
            throw .nonFiniteLogits
        }
        let bias = try makeHotwordLogitBiasVector(vocabSize: logits.dim(-1), plan: plan, dtype: .float32)
        let biased = (logits.asType(.float32) + bias).asType(logits.dtype)
        guard isFinite(biased).all().item(Bool.self) else {
            throw .nonFiniteLogits
        }
        return biased
    }

    public static func forwardBiasedLogits(
        model: Qwen3ASRModel,
        inputIds: MLXArray,
        melFeatures: MLXArray? = nil,
        biasPlan: QwenAudio4ASRContextBiasPlan,
        cache: [KVCache]? = nil
    ) throws(BasaltError) -> MLXArray {
        let logits = try model.forwardLogits(inputIds: inputIds, melFeatures: melFeatures, cache: cache)
        return try applyHotwordLogitBias(logits: logits, plan: biasPlan)
    }

    public static func extractSpeakerEmbedding(
        audioTower: Qwen3ASRAudioTower,
        melFeatures: MLXArray
    ) throws(BasaltError) -> [Float] {
        try validateMelShape(melFeatures, expectedBins: audioTower.config.numMelBins, context: "qwen_audio_4_asr")
        guard isFinite(melFeatures).all().item(Bool.self) else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr: melFeatures contains non-finite values")
        }
        let encoded = audioTower(melFeatures)
        guard encoded.ndim == 3, encoded.dim(0) == 1, encoded.dim(1) > 0, encoded.dim(2) > 0 else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr: speaker embedding pooling requires batch=1 with positive frame and feature dims")
        }
        let pooled = encoded.asType(.float32).mean(axis: 1).squeezed(axis: 0)
        eval(pooled)
        guard isFinite(pooled).all().item(Bool.self) else {
            throw .nonFiniteLogits
        }
        return pooled.asArray(Float.self)
    }

    public static func encodeForQwen4(
        tower: Qwen3ASRAudioTower,
        config: Qwen4AuTAudioProjectorConfig,
        melFeatures: MLXArray,
        expectedQwen4HiddenSize: Int? = nil
    ) throws(BasaltError) -> MLXArray {
        let valid = try config.validated(againstQwen4HiddenSize: expectedQwen4HiddenSize)
        guard tower.config == valid.audioConfig else {
            throw .modelConfigurationInvalid(
                path: valid.contract.sourceRepoID,
                reason: "qwen4 AuT tower config does not match validated Qwen4AuTAudioProjectorConfig"
            )
        }
        try validateMelShape(melFeatures, expectedBins: valid.audioConfig.numMelBins, context: "qwen4 AuT projector")
        guard isFinite(melFeatures).all().item(Bool.self) else {
            throw .invalidRequestStructure(details: "qwen4 AuT projector melFeatures contains non-finite values")
        }
        let projected = tower(melFeatures)
        eval(projected)
        guard projected.ndim == 3, projected.dim(2) == valid.contract.targetQwen4HiddenSize else {
            throw .modelConfigurationInvalid(
                path: valid.contract.sourceRepoID,
                reason: "qwen4 AuT projector output dim mismatch: got shape \(projected.shape), expected trailing \(valid.contract.targetQwen4HiddenSize)"
            )
        }
        guard isFinite(projected).all().item(Bool.self) else {
            throw .nonFiniteLogits
        }
        return projected
    }

    public static func sanitizeProjectorWeights(
        _ weights: [String: MLXArray],
        config: Qwen4AuTAudioProjectorConfig
    ) throws(BasaltError) -> [String: MLXArray] {
        let valid = try config.validated()
        var remapped: [String: MLXArray] = [:]
        remapped.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            let normalizedKey: String
            if rawKey.hasPrefix("model.audio_encoder.") {
                normalizedKey = "model.audio_tower." + rawKey.dropFirst("model.audio_encoder.".count)
            } else if rawKey.hasPrefix("audio_encoder.") {
                normalizedKey = "audio_tower." + rawKey.dropFirst("audio_encoder.".count)
            } else if rawKey.hasPrefix("audio_projector.proj1.") || rawKey.hasPrefix("audio_projector.proj2.") {
                normalizedKey = "audio_tower." + rawKey.dropFirst("audio_projector.".count)
            } else if rawKey.hasPrefix("audio_projector.") {
                normalizedKey = "multi_modal_projector." + rawKey.dropFirst("audio_projector.".count)
            } else {
                normalizedKey = rawKey
            }
            remapped[normalizedKey] = value
        }
        return Qwen3ASRAudioTower.sanitizeAudioTowerWeights(remapped, config: valid.audioConfig)
    }

    private static func validateMelShape(
        _ mel: MLXArray,
        expectedBins: Int,
        context: String
    ) throws(BasaltError) {
        if mel.ndim == 2 {
            guard mel.dim(0) > 0, mel.dim(1) > 0, mel.dim(0) == expectedBins || mel.dim(1) == expectedBins else {
                throw .invalidRequestStructure(details: "\(context): melFeatures shape \(mel.shape) does not match num_mel_bins \(expectedBins)")
            }
            return
        }
        if mel.ndim == 3 {
            guard mel.dim(0) > 0, mel.dim(1) > 0, mel.dim(2) > 0, mel.dim(1) == expectedBins || mel.dim(2) == expectedBins else {
                throw .invalidRequestStructure(details: "\(context): melFeatures shape \(mel.shape) does not match num_mel_bins \(expectedBins)")
            }
            return
        }
        throw .invalidRequestStructure(details: "\(context): melFeatures must be non-empty 2D or 3D, got rank \(mel.ndim)")
    }
}
