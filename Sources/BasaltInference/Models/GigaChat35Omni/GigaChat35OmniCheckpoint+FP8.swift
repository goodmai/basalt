import BasaltCore
import Foundation
import MLX

extension GigaChat35OmniCheckpoint {
    private static let scaleInvSuffix = ".weight_scale_inv"

    static func dequantizeFP8Blocks(_ out: inout [String: MLXArray], config: GigaChat35OmniConfiguration) {
        let scaleKeys = out.keys.filter { $0.hasSuffix(scaleInvSuffix) }.sorted()
        guard !scaleKeys.isEmpty else { return }
        let targetDType = preferredFloatDType(in: out)
        let configured = config.weightBlockSize ?? config.textConfig.weightBlockSize
        for scaleKey in scaleKeys {
            guard let rawScale = out.removeValue(forKey: scaleKey),
                  let weightKey = resolveFP8TargetKey(scaleKey: scaleKey, in: out, config: config),
                  let weight = out[weightKey] else { continue }
            let (scaleInv, blockSize) = prepareScaleAndBlock(weight: weight, scaleInv: rawScale, configured: configured)
            if let decoded = try? UniversalSourceReader.dequantizeHFMXFP8(
                weight, scaleInv: scaleInv, blockSize: blockSize, dtype: targetDType
            ) {
                out[weightKey] = decoded
            }
        }
    }

    static func resolvedBlockSize(for weight: MLXArray, scaleInv: MLXArray, configured: [Int]?) -> (Int, Int) {
        let fallback = configured.flatMap { $0.count >= 2 ? (max(1, $0[0]), max(1, $0[1])) : nil } ?? (128, 128)
        guard weight.ndim >= 2, scaleInv.ndim >= 2 else { return fallback }
        let (m, n) = (weight.dim(-2), weight.dim(-1))
        let (sm, sn) = (scaleInv.dim(-2), scaleInv.dim(-1))
        guard sm > 0, sn > 0 else { return fallback }
        let matches = ((m + fallback.0 - 1) / fallback.0 == sm) && ((n + fallback.1 - 1) / fallback.1 == sn)
        let covers = sm * fallback.0 >= m && sn * fallback.1 >= n
        if matches || (configured != nil && covers) { return fallback }
        return (max(1, (m + sm - 1) / sm), max(1, (n + sn - 1) / sn))
    }

    private static func prepareScaleAndBlock(
        weight: MLXArray,
        scaleInv: MLXArray,
        configured: [Int]?
    ) -> (MLXArray, (Int, Int)) {
        guard weight.ndim >= 2 else { return (scaleInv, (128, 128)) }
        let (m, n) = (weight.dim(-2), weight.dim(-1))
        if scaleInv.ndim < 2 && scaleInv.size == 1 {
            let shape = Array(weight.shape.dropLast(2)) + [1, 1]
            let expanded = broadcast(scaleInv.reshaped([]), to: shape)
            return (expanded, (max(1, m), max(1, n)))
        }
        if weight.ndim == 3 && scaleInv.ndim == 1 && scaleInv.dim(0) == weight.dim(0) {
            return (scaleInv.reshaped(weight.dim(0), 1, 1), (max(1, m), max(1, n)))
        }
        return (scaleInv, resolvedBlockSize(for: weight, scaleInv: scaleInv, configured: configured))
    }

    private static func resolveFP8TargetKey(
        scaleKey: String,
        in out: [String: MLXArray],
        config: GigaChat35OmniConfiguration
    ) -> String? {
        let stem = String(scaleKey.dropLast(scaleInvSuffix.count))
        if out["\(stem).weight"] != nil { return "\(stem).weight" }
        if out[stem] != nil { return stem }
        guard let canonical = GigaChat35OmniKeyMap.canonicalize(scaleKey, config: config),
              canonical != scaleKey, canonical.hasSuffix(scaleInvSuffix) else { return nil }
        let cStem = String(canonical.dropLast(scaleInvSuffix.count))
        if out["\(cStem).weight"] != nil { return "\(cStem).weight" }
        return out[cStem] != nil ? cStem : nil
    }

    private static func preferredFloatDType(in weights: [String: MLXArray]) -> DType {
        let priorityKeys = [
            "language_model.model.embed_tokens.weight",
            "model.embed_tokens.weight",
            "language_model.embed_tokens.weight",
            "embed_tokens.weight",
            "language_model.model.word_embeddings.weight",
            "model.word_embeddings.weight",
            "vision_tower.embeddings.class_embedding",
            "vision_model.embeddings.class_embedding",
            "audio_tower.pre_encode.conv_layers.0.weight",
        ]
        for key in priorityKeys {
            if let tensor = weights[key], tensor.dtype.isFloatingPoint { return tensor.dtype }
        }
        for (key, tensor) in weights where !key.hasSuffix(scaleInvSuffix) && tensor.dtype.isFloatingPoint {
            return tensor.dtype
        }
        return .bfloat16
    }
}

extension GigaChat35OmniCheckpoint {
    private static let quantParts = ["weight", "scales", "biases", "bias", "global_scale"]
    private static let expertAliases: [(raw: String, target: String)] = [
        ("gate_proj", "gate_proj"), ("up_proj", "up_proj"), ("down_proj", "down_proj"),
        ("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj"),
    ]

    static func normalizeLinearLayer(_ out: inout [String: MLXArray], layerIdx: Int, config: GigaChat35TextConfiguration) {
        let prefix = "language_model.model.layers.\(layerIdx).linear_attn"
        let convKey = "\(prefix).conv1d.weight"
        if let w = out[convKey] {
            if w.ndim == 2 {
                out[convKey] = w.expandedDimensions(axis: -1)
            } else if w.ndim == 3, w.dim(1) == 1, w.dim(2) == config.linearConvKernelDim, config.linearConvKernelDim != 1 {
                out[convKey] = w.swappedAxes(1, 2)
            }
        }
        guard out["\(prefix).in_proj_qkvz.weight"] == nil,
              let qkv = out.removeValue(forKey: "\(prefix).in_proj_qkv.weight"),
              let z = out.removeValue(forKey: "\(prefix).in_proj_z.weight"),
              let b = out.removeValue(forKey: "\(prefix).in_proj_b.weight"),
              let a = out.removeValue(forKey: "\(prefix).in_proj_a.weight") else { return }
        let hidden = config.hiddenSize
        let nk = config.linearNumKeyHeads
        let dk = config.linearKeyHeadDim
        let vPerK = config.linearNumValueHeads / max(1, nk)
        let dv = config.linearValueHeadDim
        let qk = MLX.split(qkv, indices: [nk * dk, 2 * nk * dk], axis: 0)
        out["\(prefix).in_proj_qkvz.weight"] = concatenated([
            qk[0].reshaped(nk, dk, hidden),
            qk[1].reshaped(nk, dk, hidden),
            qk[2].reshaped(nk, vPerK * dv, hidden),
            z.reshaped(nk, vPerK * dv, hidden),
        ], axis: 1).reshaped(-1, hidden)
        out["\(prefix).in_proj_ba.weight"] = concatenated([
            b.reshaped(nk, vPerK, hidden),
            a.reshaped(nk, vPerK, hidden),
        ], axis: 1).reshaped(-1, hidden)
    }

    static func canonicalizeMoELayer(_ out: inout [String: MLXArray], layerIdx: Int, config: GigaChat35TextConfiguration) {
        let mlpPrefix = "language_model.model.layers.\(layerIdx).mlp"
        let expertsPrefix = "\(mlpPrefix).experts"
        let switchPrefix = "\(mlpPrefix).switch_mlp"
        splitStackedExperts(&out, expertsPrefix: expertsPrefix, switchPrefix: switchPrefix)
        stackUnfusedExperts(&out, expertsPrefix: expertsPrefix, switchPrefix: switchPrefix, count: config.nRoutedExperts)
        if config.usesExpertBias,
           out["\(mlpPrefix).gate.weight"] != nil,
           out["\(mlpPrefix).gate.e_score_correction_bias"] == nil {
            out["\(mlpPrefix).gate.e_score_correction_bias"] = MLXArray.zeros([config.nRoutedExperts], dtype: .float32)
        }
    }

    private static func splitStackedExperts(_ out: inout [String: MLXArray], expertsPrefix: String, switchPrefix: String) {
        for part in quantParts {
            var gateUp = out.removeValue(forKey: "\(expertsPrefix).gate_up_proj.\(part)")
            if gateUp == nil, part == "weight" { gateUp = out.removeValue(forKey: "\(expertsPrefix).gate_up_proj") }
            if let gateUp {
                let mid = gateUp.dim(-2) / 2
                out["\(switchPrefix).gate_proj.\(part)"] = gateUp[.ellipsis, ..<mid, 0...]
                out["\(switchPrefix).up_proj.\(part)"] = gateUp[.ellipsis, mid..., 0...]
            }
            var down = out.removeValue(forKey: "\(expertsPrefix).down_proj.\(part)")
            if down == nil, part == "weight" { down = out.removeValue(forKey: "\(expertsPrefix).down_proj") }
            if let down { out["\(switchPrefix).down_proj.\(part)"] = down }
            for alias in expertAliases {
                if let bank = out.removeValue(forKey: "\(expertsPrefix).\(alias.raw).\(part)") {
                    out["\(switchPrefix).\(alias.target).\(part)"] = bank
                }
            }
        }
    }

    private static func stackUnfusedExperts(
        _ out: inout [String: MLXArray],
        expertsPrefix: String,
        switchPrefix: String,
        count: Int
    ) {
        guard count > 0 else { return }
        for alias in expertAliases where out["\(expertsPrefix).0.\(alias.raw).weight"] != nil {
            for part in quantParts where out["\(expertsPrefix).0.\(alias.raw).\(part)"] != nil {
                let slices = (0 ..< count).compactMap { out.removeValue(forKey: "\(expertsPrefix).\($0).\(alias.raw).\(part)") }
                if slices.count == count { out["\(switchPrefix).\(alias.target).\(part)"] = stacked(slices, axis: 0) }
            }
        }
    }
}

public struct GigaChat35OmniFootprint: Sendable, Equatable {
    public let textResidentParameters: Int64
    public let routedExpertParameters: Int64
    public let activeTextParameters: Int64
    public let visionParameters: Int64
    public let audioParameters: Int64
    public let textResidentBytes: ByteCount
    public let routedExpertBytes: ByteCount
    public let visionBytes: ByteCount
    public let audioBytes: ByteCount
    public let kvBytes: ByteCount
    public let arenaPlan: ExpertArenaPlan

    public var totalParameters: Int64 {
        textResidentParameters + routedExpertParameters + visionParameters + audioParameters
    }
    public var encoderBytes: ByteCount { visionBytes + audioBytes }
    public var nonExpertResidentBytes: ByteCount { textResidentBytes + visionBytes + audioBytes }
    public var totalWeightBytes: ByteCount { nonExpertResidentBytes + routedExpertBytes }
    public var totalBytes: ByteCount { totalWeightBytes + kvBytes }
    public var fitsResident: Bool { arenaPlan.mode == .resident && arenaPlan.fitsBudget }
    public var requiresExpertStreaming: Bool { arenaPlan.mode == .streaming && arenaPlan.fitsBudget }
}

public enum GigaChat35OmniFootprintEstimator {
    public struct PrecisionProfile: Sendable, Equatable {
        public let textLinearBytesPerWeight: Double
        public let routedExpertBytesPerWeight: Double
        public let protectedBytesPerWeight: Double
        public let visionBytesPerWeight: Double
        public let audioBytesPerWeight: Double

        public init(
            textLinearBytesPerWeight: Double,
            routedExpertBytesPerWeight: Double,
            protectedBytesPerWeight: Double = 2.0,
            visionBytesPerWeight: Double = 2.0,
            audioBytesPerWeight: Double = 2.0
        ) {
            self.textLinearBytesPerWeight = textLinearBytesPerWeight
            self.routedExpertBytesPerWeight = routedExpertBytesPerWeight
            self.protectedBytesPerWeight = protectedBytesPerWeight
            self.visionBytesPerWeight = visionBytesPerWeight
            self.audioBytesPerWeight = audioBytesPerWeight
        }

        public static let bf16 = PrecisionProfile(
            textLinearBytesPerWeight: 2.0,
            routedExpertBytesPerWeight: 2.0,
            protectedBytesPerWeight: 2.0,
            visionBytesPerWeight: 2.0,
            audioBytesPerWeight: 2.0
        )

        public static let fp8Block128 = PrecisionProfile(
            textLinearBytesPerWeight: 1.0 + 4.0 / (128.0 * 128.0),
            routedExpertBytesPerWeight: 1.0 + 4.0 / (128.0 * 128.0),
            protectedBytesPerWeight: 2.0,
            visionBytesPerWeight: 2.0,
            audioBytesPerWeight: 2.0
        )

        public static let q4AffineG64 = PrecisionProfile(
            textLinearBytesPerWeight: GigaChat4QuantizationConfig(bits: 4, groupSize: 64, mode: "affine").bytesPerWeight,
            routedExpertBytesPerWeight: GigaChat4QuantizationConfig(bits: 4, groupSize: 64, mode: "affine").bytesPerWeight,
            protectedBytesPerWeight: 2.0,
            visionBytesPerWeight: 2.0,
            audioBytesPerWeight: 2.0
        )

        public static func fromConfig(_ config: GigaChat35OmniConfiguration) -> PrecisionProfile {
            let sync = config.synchronized()
            guard let q = sync.quantization ?? sync.textConfig.quantization else { return .bf16 }
            if q.mode == "fp8" || q.mode == "mxfp8" {
                let block = sync.resolvedFP8BlockSize
                let bpw = 1.0 + 4.0 / Double(max(1, block.0 * block.1))
                return PrecisionProfile(textLinearBytesPerWeight: bpw, routedExpertBytesPerWeight: bpw)
            }
            let bpw = q.bytesPerWeight
            return PrecisionProfile(textLinearBytesPerWeight: bpw, routedExpertBytesPerWeight: bpw)
        }
    }

    public static func host(ramGB: Int) -> ExpertArenaHost {
        let clamped = max(1, ramGB)
        let total = ByteCount(Int64(clamped) * ExpertArenaPlanner.gib)
        let workingSet = ByteCount(Int64((Double(total.rawValue) * 0.75).rounded(.towardZero)))
        return ExpertArenaHost(totalRAMBytes: total, availableMemoryBytes: workingSet, metalWorkingSetBytes: workingSet)
    }

    public static func estimate(
        _ config: GigaChat35OmniConfiguration,
        precision: PrecisionProfile? = nil,
        contextTokens: Int = 8_192,
        host: ExpertArenaHost = .current()
    ) -> GigaChat35OmniFootprint {
        let cfg = config.synchronized()
        let profile = precision ?? .fromConfig(cfg)
        let textCounts = countTextParameters(cfg.textConfig)
        let visionParams = countVisionParameters(cfg.visionConfig, textHiddenSize: cfg.textConfig.hiddenSize)
        let audioParams = countAudioParameters(cfg.audioConfig, textHiddenSize: cfg.textConfig.hiddenSize, stackFactor: cfg.audioStackFactor)
        let textResBytes = bytes(textCounts.quantizable, bpw: profile.textLinearBytesPerWeight)
            + bytes(textCounts.protected, bpw: profile.protectedBytesPerWeight)
        let expertBytes = bytes(textCounts.routedExperts, bpw: profile.routedExpertBytesPerWeight)
        let visionBytes = bytes(visionParams, bpw: profile.visionBytesPerWeight)
        let audioBytes = bytes(audioParams, bpw: profile.audioBytesPerWeight)
        let nonExpertResident = textResBytes + visionBytes + audioBytes
        let kvBytes = estimateKVBytes(cfg.textConfig, fullLayers: textCounts.fullLayers, linearLayers: textCounts.linearLayers, tokens: contextTokens)
        let maxLayerExperts = textCounts.moeLayers > 0 ? ByteCount(expertBytes.rawValue / Int64(textCounts.moeLayers)) : .zero
        let scratch = ExpertStreaming.derivedScratchBytes(
            denseWeights: nonExpertResident, expertBytes: expertBytes, host: host, maxLayerExpertBytes: maxLayerExperts
        )
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: nonExpertResident, kvCacheBytes: kvBytes,
            scratchOverheadBytes: scratch, expertBytesTotal: expertBytes
        )
        let arenaPlan = ExpertArenaPlanner.plan(ExpertArenaInput(host: host, workload: workload))
        let activeExperts = cfg.textConfig.nRoutedExperts > 0
            ? (textCounts.routedExperts / Int64(cfg.textConfig.nRoutedExperts)) * Int64(cfg.textConfig.numExpertsPerTok)
            : 0
        let textResidentParams = textCounts.quantizable + textCounts.protected
        return GigaChat35OmniFootprint(
            textResidentParameters: textResidentParams,
            routedExpertParameters: textCounts.routedExperts,
            activeTextParameters: textResidentParams + activeExperts,
            visionParameters: visionParams,
            audioParameters: audioParams,
            textResidentBytes: textResBytes,
            routedExpertBytes: expertBytes,
            visionBytes: visionBytes,
            audioBytes: audioBytes,
            kvBytes: kvBytes,
            arenaPlan: arenaPlan
        )
    }
}

extension GigaChat35OmniFootprintEstimator {
    private struct TextCounts {
        var quantizable: Int64 = 0
        var protected: Int64 = 0
        var routedExperts: Int64 = 0
        var fullLayers: Int = 0
        var linearLayers: Int = 0
        var moeLayers: Int = 0
    }

    private static func bytes(_ parameters: Int64, bpw: Double) -> ByteCount {
        guard parameters > 0, bpw.isFinite, bpw > 0 else { return .zero }
        return ByteCount(Int64((Double(parameters) * bpw).rounded()))
    }

    private static func normParams(_ dim: Int, config: GigaChat35TextConfiguration) -> Int64 {
        let isGated = config.normType == "ZeroCenteredGatedNorm" || config.normType == "GatedNorm"
        return Int64(dim) * Int64(isGated ? (1 + 2 * config.normLowRank) : 1)
    }

    private static func countTextParameters(_ cfg: GigaChat35TextConfiguration) -> TextCounts {
        var counts = TextCounts()
        let h = Int64(cfg.hiddenSize)
        counts.protected += Int64(cfg.vocabSize) * h * Int64(cfg.tieWordEmbeddings ? 1 : 2) + normParams(cfg.hiddenSize, config: cfg)
        let layerNormsPerBlock = (cfg.layernormType == "post" || cfg.layernormType == "pre_post") ? 4 : 2
        for idx in 0 ..< cfg.numHiddenLayers {
            counts.protected += Int64(layerNormsPerBlock) * normParams(cfg.hiddenSize, config: cfg)
            if cfg.layerKind(at: idx) == .fullAttention {
                counts.fullLayers += 1
                addMLAParameters(cfg, into: &counts)
            } else {
                counts.linearLayers += 1
                addLinearAttentionParameters(cfg, into: &counts)
            }
            if cfg.isMoELayer(idx) {
                counts.moeLayers += 1
                counts.protected += Int64(cfg.nRoutedExperts) * h + Int64(cfg.usesExpertBias ? cfg.nRoutedExperts : 0)
                if cfg.nSharedExperts > 0 {
                    counts.quantizable += Int64(3) * h * Int64(cfg.resolvedSharedExpertIntermediateSize)
                }
                counts.routedExperts += Int64(3) * Int64(cfg.nRoutedExperts) * h * Int64(cfg.moeIntermediateSize)
            } else {
                counts.quantizable += Int64(3) * h * Int64(cfg.intermediateSize)
            }
        }
        return counts
    }

    private static func addMLAParameters(_ cfg: GigaChat35TextConfiguration, into counts: inout TextCounts) {
        let h = Int64(cfg.hiddenSize)
        let heads = Int64(cfg.numAttentionHeads)
        let bias = cfg.attentionBias
        if let qRank = cfg.qLoraRank {
            counts.quantizable += h * Int64(qRank) + Int64(qRank) * heads * Int64(cfg.qkHeadDim)
            counts.protected += normParams(qRank, config: cfg) + (bias ? Int64(qRank) : 0)
        } else {
            counts.quantizable += h * heads * Int64(cfg.qkHeadDim)
            if bias { counts.protected += heads * Int64(cfg.qkHeadDim) }
        }
        let kvIn = Int64(cfg.kvLoraRank + cfg.qkRopeHeadDim)
        counts.quantizable += h * kvIn + Int64(cfg.kvLoraRank) * heads * Int64(cfg.qkNopeHeadDim + cfg.vHeadDim)
        counts.protected += normParams(cfg.kvLoraRank, config: cfg) + (bias ? kvIn : 0)
        if cfg.gatedAttention { counts.quantizable += h * heads * Int64(cfg.vHeadDim) }
        counts.quantizable += heads * Int64(cfg.vHeadDim) * h
        if bias { counts.protected += h }
        if cfg.indexTopK != nil {
            let iHeads = Int64(cfg.resolvedIndexHeads)
            let iDim = Int64(cfg.resolvedIndexHeadDim)
            let qDim = Int64(cfg.qLoraRank ?? cfg.hiddenSize)
            counts.quantizable += qDim * iHeads * iDim + h * iDim + h * iHeads
            counts.protected += Int64(2) * iDim
        }
    }

    private static func addLinearAttentionParameters(_ cfg: GigaChat35TextConfiguration, into counts: inout TextCounts) {
        let h = Int64(cfg.hiddenSize)
        let keyDim = Int64(cfg.linearNumKeyHeads * cfg.linearKeyHeadDim)
        let valDim = Int64(cfg.linearNumValueHeads * cfg.linearValueHeadDim)
        let convDim = Int64(2) * keyDim + valDim
        counts.quantizable += h * (convDim + valDim + Int64(2 * cfg.linearNumValueHeads)) + valDim * h
        counts.protected += convDim * Int64(cfg.linearConvKernelDim) + Int64(2 * cfg.linearNumValueHeads + cfg.linearValueHeadDim)
    }

    private static func countVisionParameters(_ cfg: InternViTVisionConfiguration, textHiddenSize: Int) -> Int64 {
        let d = Int64(cfg.hiddenSize)
        let inter = Int64(cfg.intermediateSize)
        let normLower = cfg.normType.lowercased()
        let normSize: Int64 = (normLower == "rms_norm" || normLower == "rmsnorm") ? d : 2 * d
        var total = d + d * Int64(cfg.numChannels * cfg.patchSize * cfg.patchSize) + d
        total += Int64(cfg.gridSide * cfg.gridSide + 1) * d
        var perLayer = 2 * normSize + 3 * d * d + (cfg.qkvBias ? 3 * d : 0) + d * d + d + 2 * d
        perLayer += d * inter + inter + inter * d + d
        if cfg.qkNormalization { perLayer += 2 * normSize }
        total += Int64(cfg.numHiddenLayers) * perLayer
        let factor = Int64(cfg.pixelUnshuffleFactor ?? 2)
        let projIn = d * factor * factor
        let projMid = Int64(cfg.projectorHiddenSize ?? textHiddenSize)
        let projOut = Int64(textHiddenSize)
        total += 2 * projIn + projIn * projMid + projMid + projMid * projOut + projOut
        return total
    }

    private static func countAudioParameters(_ cfg: GigaChat35AudioEncoderConfiguration, textHiddenSize: Int, stackFactor: Int) -> Int64 {
        let d = Int64(cfg.hiddenSize)
        let inter = Int64(cfg.intermediateSize)
        let kernel = Int64(cfg.convKernelSize)
        var total: Int64 = 0
        var inCh = Int64(cfg.numMelBins)
        for stage in 0 ..< cfg.subsamplingStages {
            let outCh = Int64(stage == cfg.subsamplingStages - 1 ? cfg.hiddenSize : cfg.subsamplingConvChannels)
            total += outCh * kernel * inCh + outCh
            inCh = outCh
        }
        let ff = 2 * (d * inter + inter + inter * d + d)
        let attn = 4 * (d * d + d)
        let conv = (2 * d * d + 2 * d) + (d * kernel + d) + (2 * d) + (d * d + d)
        let norms = 10 * d
        total += Int64(cfg.numHiddenLayers) * (ff + attn + conv + norms)
        let inDim = d * Int64(stackFactor)
        let outDim = Int64(textHiddenSize)
        if let mid = cfg.projectorHiddenSize {
            let m = Int64(mid)
            total += inDim * m + m + m * outDim + outDim
        } else {
            total += inDim * outDim + outDim
        }
        return total
    }

    private static func estimateKVBytes(
        _ cfg: GigaChat35TextConfiguration,
        fullLayers: Int,
        linearLayers: Int,
        tokens: Int
    ) -> ByteCount {
        let latent = Int64(fullLayers) * Int64(max(0, tokens)) * Int64(cfg.kvLoraRank + cfg.qkRopeHeadDim) * 2
        let convDim = Int64(2 * cfg.linearNumKeyHeads * cfg.linearKeyHeadDim + cfg.linearNumValueHeads * cfg.linearValueHeadDim)
        let convState = Int64(max(0, cfg.linearConvKernelDim - 1)) * convDim * 2
        let recState = Int64(cfg.linearNumValueHeads) * Int64(cfg.linearValueHeadDim) * Int64(cfg.linearKeyHeadDim) * 4
        return ByteCount(latent + Int64(linearLayers) * (convState + recState))
    }
}
