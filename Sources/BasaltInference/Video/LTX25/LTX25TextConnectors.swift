import BasaltCore
import Foundation
import MLX
import MLXNN

package struct LTX25ConnectorStreamConfig: Sendable, Equatable {
    package var numAttentionHeads: Int
    package var attentionHeadDim: Int
    package var numLayers: Int
    package var numLearnableRegisters: Int?
    package var gatedAttention: Bool
    package var ropeBaseSeqLen: Int
    package var ropeTheta: Float
    package var ropeDoublePrecision: Bool
    package var ropeType: String
    package var normEps: Float

    package var innerDim: Int { numAttentionHeads * attentionHeadDim }
    package var isInterleavedRoPE: Bool { ropeType == "interleaved" }
}

package struct LTX25TextConnectorsConfig: Sendable, Equatable {
    package var captionChannels: Int = 3840
    package var textProjInFactor: Int = 49
    package var videoConnectorNumAttentionHeads: Int = 32
    package var videoConnectorAttentionHeadDim: Int = 128
    package var videoConnectorNumLayers: Int = 8
    package var videoConnectorNumLearnableRegisters: Int? = 128
    package var videoGatedAttn: Bool = true
    package var audioConnectorNumAttentionHeads: Int = 32
    package var audioConnectorAttentionHeadDim: Int = 64
    package var audioConnectorNumLayers: Int = 8
    package var audioConnectorNumLearnableRegisters: Int? = 128
    package var audioGatedAttn: Bool = true
    package var connectorRoPEBaseSeqLen: Int = 4096
    package var ropeTheta: Float = 10_000.0
    package var ropeDoublePrecision: Bool = true
    package var ropeType: String = "split"
    package var perModalityProjections: Bool = true
    package var videoHiddenDim: Int = 4096
    package var audioHiddenDim: Int = 2048
    package var projBias: Bool = true
    package var normEps: Float = 1e-6

    package var textEncoderDim: Int { captionChannels * textProjInFactor }

    package var videoStreamConfig: LTX25ConnectorStreamConfig {
        LTX25ConnectorStreamConfig(
            numAttentionHeads: videoConnectorNumAttentionHeads,
            attentionHeadDim: videoConnectorAttentionHeadDim,
            numLayers: videoConnectorNumLayers,
            numLearnableRegisters: videoConnectorNumLearnableRegisters,
            gatedAttention: videoGatedAttn,
            ropeBaseSeqLen: connectorRoPEBaseSeqLen,
            ropeTheta: ropeTheta,
            ropeDoublePrecision: ropeDoublePrecision,
            ropeType: ropeType,
            normEps: normEps
        )
    }

    package var audioStreamConfig: LTX25ConnectorStreamConfig {
        LTX25ConnectorStreamConfig(
            numAttentionHeads: audioConnectorNumAttentionHeads,
            attentionHeadDim: audioConnectorAttentionHeadDim,
            numLayers: audioConnectorNumLayers,
            numLearnableRegisters: audioConnectorNumLearnableRegisters,
            gatedAttention: audioGatedAttn,
            ropeBaseSeqLen: connectorRoPEBaseSeqLen,
            ropeTheta: ropeTheta,
            ropeDoublePrecision: ropeDoublePrecision,
            ropeType: ropeType,
            normEps: normEps
        )
    }

    package var requiredSequenceMultiple: Int {
        let vReg = videoConnectorNumLearnableRegisters ?? 1
        let aReg = audioConnectorNumLearnableRegisters ?? 1
        return max(1, max(vReg, aReg))
    }

    package static func tiny(
        perModality: Bool = true,
        registers: Int? = 8,
        captionChannels: Int = 32,
        factor: Int = 3
    ) -> LTX25TextConnectorsConfig {
        var c = LTX25TextConnectorsConfig()
        c.captionChannels = captionChannels
        c.textProjInFactor = factor
        c.perModalityProjections = perModality
        c.projBias = perModality
        c.videoConnectorNumAttentionHeads = 4
        c.videoConnectorAttentionHeadDim = perModality ? 16 : (captionChannels / 4)
        c.videoConnectorNumLayers = 2
        c.videoConnectorNumLearnableRegisters = registers
        c.videoGatedAttn = perModality
        c.audioConnectorNumAttentionHeads = 4
        c.audioConnectorAttentionHeadDim = perModality ? 8 : (captionChannels / 4)
        c.audioConnectorNumLayers = 2
        c.audioConnectorNumLearnableRegisters = registers
        c.audioGatedAttn = perModality
        c.videoHiddenDim = c.videoConnectorNumAttentionHeads * c.videoConnectorAttentionHeadDim
        c.audioHiddenDim = c.audioConnectorNumAttentionHeads * c.audioConnectorAttentionHeadDim
        c.connectorRoPEBaseSeqLen = 64
        c.ropeDoublePrecision = true
        c.ropeType = "split"
        return c
    }

    package static func parse(_ json: [String: Any], path: String = "connectors/config.json") throws(BasaltError) -> LTX25TextConnectorsConfig {
        var c = LTX25TextConnectorsConfig()
        applyProjectionFields(json, into: &c)
        applyStreamFields(json, into: &c)
        applyRoPEFields(json, into: &c)
        try c.validate(path: path)
        return c
    }

    package func validate(path: String) throws(BasaltError) {
        guard (4 ... 32_768).contains(captionChannels), (1 ... 256).contains(textProjInFactor) else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid LTX2TextConnectors caption_channels or text_proj_in_factor")
        }
        guard (1 ... 64).contains(videoConnectorNumLayers), (1 ... 64).contains(audioConnectorNumLayers) else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid LTX2TextConnectors layer count")
        }
        guard (1 ... 256).contains(videoConnectorNumAttentionHeads),
              (4 ... 1024).contains(videoConnectorAttentionHeadDim),
              (1 ... 256).contains(audioConnectorNumAttentionHeads),
              (4 ... 1024).contains(audioConnectorAttentionHeadDim) else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid LTX2TextConnectors head geometry")
        }
        if let vReg = videoConnectorNumLearnableRegisters, !(1 ... 4096).contains(vReg) {
            throw .modelConfigurationInvalid(path: path, reason: "invalid video_connector_num_learnable_registers")
        }
        if let aReg = audioConnectorNumLearnableRegisters, !(1 ... 4096).contains(aReg) {
            throw .modelConfigurationInvalid(path: path, reason: "invalid audio_connector_num_learnable_registers")
        }
        guard ropeType == "split" || ropeType == "interleaved" else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported LTX2TextConnectors rope_type '\(ropeType)'")
        }
    }

    private static func applyProjectionFields(_ json: [String: Any], into c: inout LTX25TextConnectorsConfig) {
        if let v = intField(json, "caption_channels") { c.captionChannels = v }
        if let v = intField(json, "text_proj_in_factor") { c.textProjInFactor = v }
        let hasPerModality = json["per_modality_projections"] as? Bool
        c.perModalityProjections = hasPerModality ?? (json["video_hidden_dim"] != nil)
        c.projBias = (json["proj_bias"] as? Bool) ?? c.perModalityProjections
        if let v = intField(json, "video_hidden_dim") { c.videoHiddenDim = v }
        if let v = intField(json, "audio_hidden_dim") { c.audioHiddenDim = v }
    }

    private static func applyStreamFields(_ json: [String: Any], into c: inout LTX25TextConnectorsConfig) {
        if let v = intField(json, "video_connector_num_attention_heads") { c.videoConnectorNumAttentionHeads = v }
        if let v = intField(json, "video_connector_attention_head_dim") { c.videoConnectorAttentionHeadDim = v }
        if let v = intField(json, "video_connector_num_layers") { c.videoConnectorNumLayers = v }
        if json.keys.contains("video_connector_num_learnable_registers") {
            c.videoConnectorNumLearnableRegisters = intField(json, "video_connector_num_learnable_registers")
        }
        c.videoGatedAttn = (json["video_gated_attn"] as? Bool) ?? c.perModalityProjections
        if let v = intField(json, "audio_connector_num_attention_heads") { c.audioConnectorNumAttentionHeads = v }
        if let v = intField(json, "audio_connector_attention_head_dim") { c.audioConnectorAttentionHeadDim = v }
        if let v = intField(json, "audio_connector_num_layers") { c.audioConnectorNumLayers = v }
        if json.keys.contains("audio_connector_num_learnable_registers") {
            c.audioConnectorNumLearnableRegisters = intField(json, "audio_connector_num_learnable_registers")
        }
        c.audioGatedAttn = (json["audio_gated_attn"] as? Bool) ?? c.perModalityProjections
    }

    private static func applyRoPEFields(_ json: [String: Any], into c: inout LTX25TextConnectorsConfig) {
        if let v = intField(json, "connector_rope_base_seq_len"), v > 0 { c.connectorRoPEBaseSeqLen = v }
        if let v = floatField(json, "rope_theta"), v > 1 { c.ropeTheta = v }
        if let v = json["rope_double_precision"] as? Bool { c.ropeDoublePrecision = v }
        if let v = json["rope_type"] as? String { c.ropeType = v }
        if let v = floatField(json, "norm_eps"), v > 0 { c.normEps = v }
    }

    private static func intField(_ dict: [String: Any], _ key: String) -> Int? {
        guard let raw = dict[key], !(raw is NSNull) else { return nil }
        if let n = raw as? Int { return n }
        if let num = raw as? NSNumber { return num.intValue }
        return nil
    }

    private static func floatField(_ dict: [String: Any], _ key: String) -> Float? {
        guard let raw = dict[key], !(raw is NSNull) else { return nil }
        if let d = raw as? Double { return Float(d) }
        if let num = raw as? NSNumber { return num.floatValue }
        return nil
    }
}

package enum LTX25TextFeatureNorm {
    package static func perTokenRMSNorm(_ hiddenStates: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let xf = hiddenStates.asType(.float32)
        let variance = mean(xf * xf, axis: 2, keepDims: true)
        return (xf * rsqrt(variance + eps)).asType(hiddenStates.dtype)
    }

    package static func perLayerMaskedMeanNorm(
        _ hiddenStates: MLXArray,
        attentionMask: MLXArray,
        scaleFactor: Float = 8.0,
        eps: Float = 1e-6
    ) -> MLXArray {
        let b = hiddenStates.dim(0)
        let l = hiddenStates.dim(1)
        let d = hiddenStates.dim(2)
        let k = hiddenStates.dim(3)
        let xf = hiddenStates.asType(.float32)
        let boolMask = (attentionMask .> Int32(0)).reshaped(b, l, 1, 1)
        let zeros = MLXArray.zeros(xf.shape, dtype: .float32)
        let masked = MLX.which(boolMask, xf, zeros)
        let seqLens = sum(boolMask.asType(.float32), axes: [1, 2], keepDims: true)
        let validCount = maximum(seqLens * Float(d), MLXArray(Float(1.0)))
        let maskedMean = sum(masked, axes: [1, 2], keepDims: true) / (validCount + eps)
        let posInf = MLXArray.full(xf.shape, values: MLXArray(Float.greatestFiniteMagnitude))
        let negInf = MLXArray.full(xf.shape, values: MLXArray(-Float.greatestFiniteMagnitude))
        let xMin = MLX.which(boolMask, xf, posInf).min(axes: [1, 2], keepDims: true)
        let xMax = MLX.which(boolMask, xf, negInf).max(axes: [1, 2], keepDims: true)
        let normed = ((xf - maskedMean) / (xMax - xMin + eps)) * scaleFactor
        let flat = normed.reshaped(b, l, d * k)
        let flatMask = boolMask.reshaped(b, l, 1)
        return MLX.which(flatMask, flat, MLXArray.zeros([b, l, d * k], dtype: .float32)).asType(hiddenStates.dtype)
    }

    package static func connectorRoPE1D(
        length: Int,
        dim: Int,
        baseSeqLen: Int,
        theta: Float,
        doublePrecision: Bool
    ) -> (cos: MLXArray, sin: MLXArray) {
        let len = max(1, length)
        let halfDim = max(1, dim / 2)
        if doublePrecision {
            let freqs = logspaceFreqsDouble(count: halfDim, theta: Double(max(2.0, theta)))
            let invBase = Double(max(1, baseSeqLen))
            var cosVals = [Float](repeating: 0, count: len * halfDim)
            var sinVals = [Float](repeating: 0, count: len * halfDim)
            for t in 0 ..< len {
                let pos = (Double(t) / invBase) * 2.0 - 1.0
                let row = t * halfDim
                for i in 0 ..< halfDim {
                    let angle = pos * freqs[i]
                    cosVals[row + i] = Float(Darwin.cos(angle))
                    sinVals[row + i] = Float(Darwin.sin(angle))
                }
            }
            return (MLXArray(cosVals, [len, halfDim]), MLXArray(sinVals, [len, halfDim]))
        }
        let freqs = logspaceFreqsFloat(count: halfDim, theta: max(Float(2.0), theta))
        let invBase = Float(max(1, baseSeqLen))
        let pos = (0 ..< len).map { (Float($0) / invBase) * 2.0 - 1.0 }
        let angles = MLXArray(pos).reshaped(len, 1) * MLXArray(freqs).reshaped(1, halfDim)
        return (MLX.cos(angles), MLX.sin(angles))
    }

    package static func replacePaddedWithRegisters(
        _ hiddenStates: MLXArray,
        binaryMask: MLXArray,
        registers: MLXArray
    ) throws(BasaltError) -> MLXArray {
        let b = hiddenStates.dim(0)
        let l = hiddenStates.dim(1)
        let numRegisters = registers.dim(0)
        guard numRegisters > 0, l.isMultiple(of: numRegisters) else {
            throw .invalidRequestStructure(
                details: "ltx_2_5.connectors: sequence length \(l) must be divisible by learnable_registers \(numRegisters)"
            )
        }
        let repeats = l / numRegisters
        let tiled = tiledRegisters(registers, repeats: repeats, length: l).asType(hiddenStates.dtype)
        let maskInt = binaryMask.reshaped(b, l).asType(.int32)
        eval(maskInt)
        let maskFlat = maskInt.asArray(Int32.self)
        var rows: [MLXArray] = []
        rows.reserveCapacity(b)
        for batchIdx in 0 ..< b {
            let start = batchIdx * l
            let rowMask = maskFlat[start ..< (start + l)]
            var valid: [Int32] = []
            var invalid: [Int32] = []
            valid.reserveCapacity(l)
            for (pos, flag) in rowMask.enumerated() {
                if flag != 0 { valid.append(Int32(pos)) } else { invalid.append(Int32(pos)) }
            }
            let order = MLXArray(valid + invalid)
            let aligned = hiddenStates[batchIdx].take(order, axis: 0)
            let numValid = valid.count
            let keepMask = MLXArray((0 ..< l).map { $0 < numValid }).reshaped(l, 1)
            rows.append(MLX.which(keepMask, aligned, tiled))
        }
        return stacked(rows, axis: 0)
    }

    private static func tiledRegisters(_ registers: MLXArray, repeats: Int, length: Int) -> MLXArray {
        let d = registers.dim(1)
        if repeats == 1 { return registers }
        return broadcast(registers.expandedDimensions(axis: 0), to: [repeats, registers.dim(0), d]).reshaped(length, d)
    }

    private static func logspaceFreqsDouble(count: Int, theta: Double) -> [Double] {
        guard count > 1 else { return [Double.pi * 0.5] }
        return (0 ..< count).map { i in
            pow(theta, Double(i) / Double(count - 1)) * Double.pi * 0.5
        }
    }

    private static func logspaceFreqsFloat(count: Int, theta: Float) -> [Float] {
        guard count > 1 else { return [Float.pi * 0.5] }
        return (0 ..< count).map { i in
            powf(theta, Float(i) / Float(count - 1)) * Float.pi * 0.5
        }
    }
}

final class LTX25ConnectorBlock1D: Module {
    let normEps: Float
    let interleavedRoPE: Bool

    @ModuleInfo(key: "attn1") var attn1: LTX25Attention
    @ModuleInfo(key: "ff") var ff: LTX25FeedForward

    init(_ cfg: LTX25ConnectorStreamConfig) {
        self.normEps = cfg.normEps
        self.interleavedRoPE = cfg.isInterleavedRoPE
        self._attn1.wrappedValue = LTX25Attention(
            queryDim: cfg.innerDim,
            contextDim: cfg.innerDim,
            heads: cfg.numAttentionHeads,
            headDim: cfg.attentionHeadDim,
            normEps: cfg.normEps,
            gated: cfg.gatedAttention
        )
        self._ff.wrappedValue = LTX25FeedForward(dim: cfg.innerDim, innerDim: cfg.innerDim * 4, bias: true)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        rope: (cos: MLXArray, sin: MLXArray),
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let h1 = x + attn1(
            rmsNorm(x),
            qRoPE: rope,
            kRoPE: rope,
            attentionMask: attentionMask,
            interleavedRoPE: interleavedRoPE
        )
        return h1 + ff(rmsNorm(h1))
    }

    private func rmsNorm(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        return (xf * rsqrt(mean(xf * xf, axis: -1, keepDims: true) + normEps)).asType(x.dtype)
    }
}

package final class LTX25ConnectorTransformer1D: Module {
    package let config: LTX25ConnectorStreamConfig

    @ParameterInfo(key: "learnable_registers") var learnableRegisters: MLXArray?
    @ModuleInfo(key: "transformer_blocks") var transformerBlocks: [LTX25ConnectorBlock1D]

    package init(_ config: LTX25ConnectorStreamConfig) {
        self.config = config
        if let count = config.numLearnableRegisters {
            self._learnableRegisters.wrappedValue = MLXArray.zeros([count, config.innerDim], dtype: .bfloat16)
        } else {
            self._learnableRegisters.wrappedValue = nil
        }
        self._transformerBlocks.wrappedValue = (0 ..< config.numLayers).map { _ in LTX25ConnectorBlock1D(config) }
        super.init()
        train(false)
    }

    package func callAsFunction(
        _ hiddenStates: MLXArray,
        binaryMask: MLXArray
    ) throws(BasaltError) -> (hiddenStates: MLXArray, outputMask: MLXArray) {
        let b = hiddenStates.dim(0)
        let l = hiddenStates.dim(1)
        var x = hiddenStates
        let attnMask: MLXFast.ScaledDotProductAttentionMaskMode
        let outMask: MLXArray
        if let registers = learnableRegisters {
            x = try LTX25TextFeatureNorm.replacePaddedWithRegisters(x, binaryMask: binaryMask, registers: registers)
            attnMask = .none
            outMask = MLXArray.ones([b, l], dtype: .int32)
        } else {
            let maskFloat = (binaryMask.reshaped(b, 1, 1, l).asType(.float32) - Float(1.0)) * Float(1e4)
            attnMask = .array(maskFloat.asType(x.dtype))
            outMask = binaryMask.reshaped(b, l).asType(.int32)
        }
        let rope = LTX25TextFeatureNorm.connectorRoPE1D(
            length: l,
            dim: config.innerDim,
            baseSeqLen: config.ropeBaseSeqLen,
            theta: config.ropeTheta,
            doublePrecision: config.ropeDoublePrecision
        )
        for (idx, block) in transformerBlocks.enumerated() {
            x = block(x, rope: rope, attentionMask: attnMask)
            if (idx + 1).isMultiple(of: 4) { eval(x) }
        }
        let xf = x.asType(.float32)
        let normed = (xf * rsqrt(mean(xf * xf, axis: -1, keepDims: true) + config.normEps)).asType(x.dtype)
        return (normed, outMask)
    }
}

package final class LTX25TextConnectors: Module {
    package let config: LTX25TextConnectorsConfig

    @ModuleInfo(key: "text_proj_in") var textProjIn: Linear?
    @ModuleInfo(key: "video_text_proj_in") var videoTextProjIn: Linear?
    @ModuleInfo(key: "audio_text_proj_in") var audioTextProjIn: Linear?
    @ModuleInfo(key: "video_connector") var videoConnector: LTX25ConnectorTransformer1D
    @ModuleInfo(key: "audio_connector") var audioConnector: LTX25ConnectorTransformer1D

    package init(_ config: LTX25TextConnectorsConfig) {
        self.config = config
        let inDim = config.textEncoderDim
        if config.perModalityProjections {
            self._textProjIn.wrappedValue = nil
            self._videoTextProjIn.wrappedValue = Linear(inDim, config.videoHiddenDim, bias: config.projBias)
            self._audioTextProjIn.wrappedValue = Linear(inDim, config.audioHiddenDim, bias: config.projBias)
        } else {
            self._textProjIn.wrappedValue = Linear(inDim, config.captionChannels, bias: config.projBias)
            self._videoTextProjIn.wrappedValue = nil
            self._audioTextProjIn.wrappedValue = nil
        }
        self._videoConnector.wrappedValue = LTX25ConnectorTransformer1D(config.videoStreamConfig)
        self._audioConnector.wrappedValue = LTX25ConnectorTransformer1D(config.audioStreamConfig)
        super.init()
        train(false)
    }
}
