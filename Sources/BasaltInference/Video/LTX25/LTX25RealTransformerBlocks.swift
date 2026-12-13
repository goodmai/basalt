import BasaltCore
import Foundation
import MLX
import MLXNN

package struct LTX25RealConfig: Sendable, Equatable {
    package var numLayers: Int = 48
    package var numAttentionHeads: Int = 32
    package var attentionHeadDim: Int = 128
    package var inChannels: Int = 128
    package var outChannels: Int = 128
    package var crossAttentionDim: Int = 4096
    package var ffBias: Bool = false
    package var audioNumAttentionHeads: Int = 32
    package var audioAttentionHeadDim: Int = 64
    package var audioInChannels: Int = 128
    package var audioOutChannels: Int = 128
    package var audioCrossAttentionDim: Int = 2048
    package var audioFFBias: Bool = true
    package var normEps: Float = 1e-6
    package var ropeTheta: Float = 10_000.0
    package var ropeType: String = "split"
    package var ropeDoublePrecision: Bool = true
    package var posEmbedMaxPos: Int = 20
    package var audioPosEmbedMaxPos: Int = 20
    package var causalOffset: Int = 1
    package var audioScaleFactor: Int = 4
    package var audioSamplingRate: Int = 16_000
    package var audioHopLength: Int = 160
    package var timestepScaleMultiplier: Float = 1000.0
    package var crossAttnTimestepScaleMultiplier: Float = 1000.0
    package var vaeScaleFactors: [Int] = [8, 32, 32]
    package var baseHeight: Int = 2048
    package var baseWidth: Int = 2048
    package var gatedAttn: Bool = true
    package var audioGatedAttn: Bool = true
    package var crossAttnMod: Bool = true
    package var audioCrossAttnMod: Bool = true
    package var usePromptAdaLNSingle: Bool = true

    package var videoDim: Int { numAttentionHeads * attentionHeadDim }
    package var audioDim: Int { audioNumAttentionHeads * audioAttentionHeadDim }
    package var videoFFDim: Int { videoDim * 4 }
    package var audioFFDim: Int { audioDim * 4 }
    package var isInterleavedRoPE: Bool { ropeType == "interleaved" }
    package var crossAttnPosEmbedMaxPos: Int { max(posEmbedMaxPos, audioPosEmbedMaxPos) }
    package var audioLatentsPerSecond: Double {
        Double(max(1, audioSamplingRate)) / Double(max(1, audioHopLength)) / Double(max(1, audioScaleFactor))
    }

    package static func tiny() -> LTX25RealConfig {
        var c = LTX25RealConfig()
        c.numLayers = 2
        c.numAttentionHeads = 4
        c.attentionHeadDim = 16
        c.inChannels = 16
        c.outChannels = 16
        c.crossAttentionDim = 64
        c.audioNumAttentionHeads = 4
        c.audioAttentionHeadDim = 8
        c.audioInChannels = 16
        c.audioOutChannels = 16
        c.audioCrossAttentionDim = 32
        return c
    }

    package static func load(from directory: URL) throws(BasaltError) -> LTX25RealConfig {
        let candidates = [
            directory.appending(path: "transformer/config.json"),
            directory.appending(component: "config.json"),
        ]
        guard let cfgURL = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "missing LTX-2.5 config.json")
        }
        let data: Data
        do {
            data = try Data(contentsOf: cfgURL.resolvingSymlinksInPath())
        } catch {
            throw .modelConfigurationInvalid(path: cfgURL.path, reason: error.localizedDescription)
        }
        guard let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: cfgURL.path, reason: "invalid JSON in LTX-2.5 config.json")
        }
        return parse(json)
    }

    package static func parse(_ json: [String: Any]) -> LTX25RealConfig {
        var c = LTX25RealConfig()
        applyVideoFields(json, into: &c)
        applyAudioFields(json, into: &c)
        applySharedFields(json, into: &c)
        return c
    }

    private static func applyVideoFields(_ json: [String: Any], into c: inout LTX25RealConfig) {
        if let v = intVal(json, "num_layers") { c.numLayers = max(1, v) }
        if let v = intVal(json, "num_attention_heads") { c.numAttentionHeads = max(1, v) }
        if let v = intVal(json, "attention_head_dim") { c.attentionHeadDim = max(4, v) }
        if let v = intVal(json, "in_channels") { c.inChannels = max(4, v) }
        if let v = intVal(json, "out_channels") { c.outChannels = max(4, v) }
        if let v = intVal(json, "cross_attention_dim") { c.crossAttentionDim = max(4, v) }
        if let v = json["ff_bias"] as? Bool { c.ffBias = v }
        if let v = intVal(json, "pos_embed_max_pos") { c.posEmbedMaxPos = max(1, v) }
        if let v = intVal(json, "base_height") { c.baseHeight = max(32, v) }
        if let v = intVal(json, "base_width") { c.baseWidth = max(32, v) }
    }

    private static func applyAudioFields(_ json: [String: Any], into c: inout LTX25RealConfig) {
        if let v = intVal(json, "audio_num_attention_heads") { c.audioNumAttentionHeads = max(1, v) }
        if let v = intVal(json, "audio_attention_head_dim") { c.audioAttentionHeadDim = max(4, v) }
        if let v = intVal(json, "audio_in_channels") { c.audioInChannels = max(4, v) }
        if let v = intVal(json, "audio_out_channels") { c.audioOutChannels = max(4, v) }
        if let v = intVal(json, "audio_cross_attention_dim") { c.audioCrossAttentionDim = max(4, v) }
        if let v = json["audio_ff_bias"] as? Bool { c.audioFFBias = v }
        if let v = intVal(json, "audio_pos_embed_max_pos") { c.audioPosEmbedMaxPos = max(1, v) }
        if let v = intVal(json, "audio_scale_factor") { c.audioScaleFactor = max(1, v) }
        if let v = intVal(json, "audio_sampling_rate") { c.audioSamplingRate = max(1, v) }
        if let v = intVal(json, "audio_hop_length") { c.audioHopLength = max(1, v) }
    }

    private static func applySharedFields(_ json: [String: Any], into c: inout LTX25RealConfig) {
        if let v = floatVal(json, "norm_eps"), v > 0 { c.normEps = v }
        if let v = floatVal(json, "rope_theta"), v > 1 { c.ropeTheta = v }
        if let v = json["rope_type"] as? String { c.ropeType = v }
        if let v = json["rope_double_precision"] as? Bool { c.ropeDoublePrecision = v }
        if let v = intVal(json, "causal_offset") { c.causalOffset = max(0, v) }
        if let v = floatVal(json, "timestep_scale_multiplier"), v > 0 { c.timestepScaleMultiplier = v }
        if let v = floatVal(json, "cross_attn_timestep_scale_multiplier"), v > 0 {
            c.crossAttnTimestepScaleMultiplier = v
        }
        if let arr = json["vae_scale_factors"] as? [Int], arr.count == 3 { c.vaeScaleFactors = arr }
        if let v = json["gated_attn"] as? Bool { c.gatedAttn = v }
        if let v = json["audio_gated_attn"] as? Bool { c.audioGatedAttn = v }
        if let v = json["cross_attn_mod"] as? Bool { c.crossAttnMod = v }
        if let v = json["audio_cross_attn_mod"] as? Bool { c.audioCrossAttnMod = v }
        if let v = json["use_prompt_adaln_single"] as? Bool { c.usePromptAdaLNSingle = v }
    }

    private static func intVal(_ dict: [String: Any], _ key: String) -> Int? {
        (dict[key] as? NSNumber)?.intValue
    }

    private static func floatVal(_ dict: [String: Any], _ key: String) -> Float? {
        (dict[key] as? NSNumber)?.floatValue
    }
}

package enum LTX25RoPE {
    package static func sinusoidalTimestep(_ t: MLXArray, dim: Int = 256) -> MLXArray {
        let half = max(1, dim / 2)
        let logPeriod = log(Double(10_000.0))
        var freqs: [Float] = []
        freqs.reserveCapacity(half)
        for i in 0 ..< half {
            freqs.append(Float(exp(-logPeriod * Double(i) / Double(half))))
        }
        let args = t.asType(.float32).reshaped(-1, 1) * MLXArray(freqs).reshaped(1, half)
        return concatenated([MLX.cos(args), MLX.sin(args)], axis: -1)
    }

    package static func video3D(
        frames: Int,
        height: Int,
        width: Int,
        fps: Float = 24.0,
        config: LTX25RealConfig
    ) -> (cos: MLXArray, sin: MLXArray) {
        let halfDim = max(1, config.videoDim / 2)
        let perAxis = max(1, config.videoDim / 6)
        let freqs = logspaceFreqs(count: perAxis, theta: config.ropeTheta, doublePrecision: config.ropeDoublePrecision)
        let (tCoords, hCoords, wCoords) = videoMidpointCoords(
            frames: frames,
            height: height,
            width: width,
            fps: Double(max(Float(1.0), fps)),
            config: config
        )
        let total = frames * height * width
        let fArr = MLXArray(freqs).reshaped(1, perAxis)
        let angT = MLXArray(tCoords).reshaped(total, 1) * fArr
        let angH = MLXArray(hCoords).reshaped(total, 1) * fArr
        let angW = MLXArray(wCoords).reshaped(total, 1) * fArr
        let interleaved = stacked([angT, angH, angW], axis: -1).reshaped(total, perAxis * 3)
        let padded = frontPadAngles(interleaved, targetCols: halfDim)
        return (MLX.cos(padded), MLX.sin(padded))
    }

    package static func videoCrossAttn1D(
        frames: Int,
        height: Int,
        width: Int,
        fps: Float = 24.0,
        config: LTX25RealConfig
    ) -> (cos: MLXArray, sin: MLXArray) {
        let dim = config.audioCrossAttentionDim
        let halfDim = max(1, dim / 2)
        let freqs = logspaceFreqs(count: halfDim, theta: config.ropeTheta, doublePrecision: config.ropeDoublePrecision)
        let sT = max(1, config.vaeScaleFactors.first ?? 8)
        let causal = config.causalOffset
        let fpsD = Double(max(Float(1.0), fps))
        let maxT = Double(max(1, config.crossAttnPosEmbedMaxPos))
        let spatial = max(1, height * width)
        let total = max(1, frames) * spatial
        var pos = [Float](repeating: 0, count: total)
        for f in 0 ..< max(1, frames) {
            let tMid = videoTemporalMidpointSeconds(frame: f, scaleT: sT, causalOffset: causal, fps: fpsD)
            let normT = Float(2.0 * (tMid / maxT) - 1.0)
            let base = f * spatial
            for s in 0 ..< spatial { pos[base + s] = normT }
        }
        let angles = MLXArray(pos).reshaped(total, 1) * MLXArray(freqs).reshaped(1, halfDim)
        return (MLX.cos(angles), MLX.sin(angles))
    }

    package static func audio1D(
        length: Int,
        dim: Int,
        config: LTX25RealConfig,
        maxPos: Int
    ) -> (cos: MLXArray, sin: MLXArray) {
        let halfDim = max(1, dim / 2)
        let freqs = logspaceFreqs(count: halfDim, theta: config.ropeTheta, doublePrecision: config.ropeDoublePrecision)
        let sA = max(1, config.audioScaleFactor)
        let causal = config.causalOffset
        let hopOverSR = Double(max(1, config.audioHopLength)) / Double(max(1, config.audioSamplingRate))
        let maxSec = Double(max(1, maxPos))
        let count = max(1, length)
        var pos = [Float](repeating: 0, count: count)
        for f in 0 ..< count {
            let startMel = max(0.0, Double(f * sA + causal - sA))
            let endMel = max(0.0, Double((f + 1) * sA + causal - sA))
            let midSec = 0.5 * (startMel + endMel) * hopOverSR
            pos[f] = Float(2.0 * (midSec / maxSec) - 1.0)
        }
        let angles = MLXArray(pos).reshaped(count, 1) * MLXArray(freqs).reshaped(1, halfDim)
        return (MLX.cos(angles), MLX.sin(angles))
    }

    package static func applySplit(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let h = x.dim(1)
        let l = x.dim(2)
        let d = x.dim(3)
        let half = d / 2
        let xf = x.asType(.float32)
        let x1 = xf[0..., 0..., 0..., ..<half]
        let x2 = xf[0..., 0..., 0..., half...]
        let c = cos.asType(.float32).reshaped(1, l, h, half).transposed(0, 2, 1, 3)
        let s = sin.asType(.float32).reshaped(1, l, h, half).transposed(0, 2, 1, 3)
        return concatenated([x1 * c - x2 * s, x2 * c + x1 * s], axis: -1).asType(x.dtype)
    }

    package static func applyInterleaved(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let h = x.dim(1)
        let l = x.dim(2)
        let d = x.dim(3)
        let half = d / 2
        let pairs = x.asType(.float32).reshaped(b, h, l, half, 2)
        let xEven = pairs[0..., 0..., 0..., 0..., 0]
        let xOdd = pairs[0..., 0..., 0..., 0..., 1]
        let c = cos.asType(.float32).reshaped(1, l, h, half).transposed(0, 2, 1, 3)
        let s = sin.asType(.float32).reshaped(1, l, h, half).transposed(0, 2, 1, 3)
        return stacked([xEven * c - xOdd * s, xOdd * c + xEven * s], axis: -1)
            .reshaped(b, h, l, d)
            .asType(x.dtype)
    }

    package static func apply(
        _ x: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        interleaved: Bool
    ) -> MLXArray {
        interleaved ? applyInterleaved(x, cos: cos, sin: sin) : applySplit(x, cos: cos, sin: sin)
    }

    private static func videoTemporalMidpointSeconds(
        frame: Int,
        scaleT: Int,
        causalOffset: Int,
        fps: Double
    ) -> Double {
        let start = max(0.0, Double(frame * scaleT + causalOffset - scaleT))
        let end = max(0.0, Double((frame + 1) * scaleT + causalOffset - scaleT))
        return 0.5 * (start + end) / fps
    }

    private static func videoMidpointCoords(
        frames: Int,
        height: Int,
        width: Int,
        fps: Double,
        config: LTX25RealConfig
    ) -> (t: [Float], h: [Float], w: [Float]) {
        let sT = max(1, config.vaeScaleFactors.first ?? 8)
        let sH = max(1, config.vaeScaleFactors.count > 1 ? config.vaeScaleFactors[1] : 32)
        let sW = max(1, config.vaeScaleFactors.last ?? 32)
        let maxT = Double(max(1, config.posEmbedMaxPos))
        let maxH = Double(max(32, config.baseHeight))
        let maxW = Double(max(32, config.baseWidth))
        let total = frames * height * width
        var tCoords = [Float](repeating: 0, count: total)
        var hCoords = [Float](repeating: 0, count: total)
        var wCoords = [Float](repeating: 0, count: total)
        var idx = 0
        for f in 0 ..< frames {
            let tMid = videoTemporalMidpointSeconds(frame: f, scaleT: sT, causalOffset: config.causalOffset, fps: fps)
            let fv = Float(2.0 * (tMid / maxT) - 1.0)
            for r in 0 ..< height {
                let rv = Float(2.0 * ((Double(r) + 0.5) * Double(sH) / maxH) - 1.0)
                for c in 0 ..< width {
                    tCoords[idx] = fv
                    hCoords[idx] = rv
                    wCoords[idx] = Float(2.0 * ((Double(c) + 0.5) * Double(sW) / maxW) - 1.0)
                    idx += 1
                }
            }
        }
        return (tCoords, hCoords, wCoords)
    }

    private static func frontPadAngles(_ angles: MLXArray, targetCols: Int) -> MLXArray {
        let cur = angles.dim(-1)
        if cur < targetCols {
            let pad = MLXArray.zeros([angles.dim(0), targetCols - cur], dtype: .float32)
            return concatenated([pad, angles], axis: -1)
        }
        return cur > targetCols ? angles[0..., ..<targetCols] : angles
    }

    private static func logspaceFreqs(count: Int, theta: Float, doublePrecision: Bool) -> [Float] {
        guard count > 1 else { return [Float.pi * 0.5] }
        if doublePrecision {
            let base = Double(max(2.0, theta))
            return (0 ..< count).map { i in
                Float(pow(base, Double(i) / Double(count - 1)) * Double.pi * 0.5)
            }
        }
        let base = max(Float(2.0), theta)
        return (0 ..< count).map { i in
            powf(base, Float(i) / Float(count - 1)) * Float.pi * 0.5
        }
    }
}

final class LTX25TimestepEmbedder: Module {
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear

    init(inDim: Int = 256, outDim: Int) {
        self._linear1.wrappedValue = Linear(inDim, outDim, bias: true)
        self._linear2.wrappedValue = Linear(outDim, outDim, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        linear2(MLXNN.silu(linear1(x)))
    }
}

final class LTX25TimestepEmbContainer: Module {
    @ModuleInfo(key: "timestep_embedder") var timestepEmbedder: LTX25TimestepEmbedder

    init(outDim: Int) {
        self._timestepEmbedder.wrappedValue = LTX25TimestepEmbedder(inDim: 256, outDim: outDim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        timestepEmbedder(x)
    }
}

final class LTX25AdaLNSingle: Module {
    @ModuleInfo(key: "emb") var emb: LTX25TimestepEmbContainer
    @ModuleInfo(key: "linear") var linear: Linear

    init(dim: Int, coefficientCount: Int) {
        self._emb.wrappedValue = LTX25TimestepEmbContainer(outDim: dim)
        self._linear.wrappedValue = Linear(dim, dim * coefficientCount, bias: true)
        super.init()
    }

    func callAsFunction(_ sinT: MLXArray) -> (mod: MLXArray, embedded: MLXArray) {
        let embedded = emb(sinT)
        let mod = linear(MLXNN.silu(embedded))
        return (mod, embedded)
    }
}

final class LTX25Attention: Module {
    let heads: Int
    let headDim: Int
    let innerDim: Int
    let scale: Float

    @ModuleInfo(key: "norm_q") var normQ: RMSNorm
    @ModuleInfo(key: "norm_k") var normK: RMSNorm
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: [Linear]
    @ModuleInfo(key: "to_gate_logits") var toGateLogits: Linear?

    init(
        queryDim: Int,
        contextDim: Int,
        heads: Int,
        headDim: Int,
        normEps: Float,
        gated: Bool
    ) {
        let inner = heads * headDim
        self.heads = heads
        self.headDim = headDim
        self.innerDim = inner
        self.scale = 1.0 / Float(headDim).squareRoot()
        self._normQ.wrappedValue = RMSNorm(dimensions: inner, eps: normEps)
        self._normK.wrappedValue = RMSNorm(dimensions: inner, eps: normEps)
        self._toQ.wrappedValue = Linear(queryDim, inner, bias: true)
        self._toK.wrappedValue = Linear(contextDim, inner, bias: true)
        self._toV.wrappedValue = Linear(contextDim, inner, bias: true)
        self._toOut.wrappedValue = [Linear(inner, queryDim, bias: true)]
        self._toGateLogits.wrappedValue = gated ? Linear(queryDim, heads, bias: true) : nil
        super.init()
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        context: MLXArray? = nil,
        qRoPE: (cos: MLXArray, sin: MLXArray)? = nil,
        kRoPE: (cos: MLXArray, sin: MLXArray)? = nil,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode = .none,
        interleavedRoPE: Bool = false
    ) -> MLXArray {
        let kvSrc = context ?? hiddenStates
        let b = hiddenStates.dim(0)
        let qLen = hiddenStates.dim(1)
        let kLen = kvSrc.dim(1)
        var q = normQ(toQ(hiddenStates)).reshaped(b, qLen, heads, headDim).transposed(0, 2, 1, 3)
        var k = normK(toK(kvSrc)).reshaped(b, kLen, heads, headDim).transposed(0, 2, 1, 3)
        let v = toV(kvSrc).reshaped(b, kLen, heads, headDim).transposed(0, 2, 1, 3)
        if let qRoPE { q = LTX25RoPE.apply(q, cos: qRoPE.cos, sin: qRoPE.sin, interleaved: interleavedRoPE) }
        if let kRoPE { k = LTX25RoPE.apply(k, cos: kRoPE.cos, sin: kRoPE.sin, interleaved: interleavedRoPE) }
        var attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: attentionMask)
        if let gateProj = toGateLogits {
            let gates = (Float(2.0) * sigmoid(gateProj(hiddenStates).asType(.float32)))
                .asType(attended.dtype)
                .transposed(0, 2, 1)
                .expandedDimensions(axis: -1)
            attended = attended * gates
        }
        return toOut[0](attended.transposed(0, 2, 1, 3).reshaped(b, qLen, innerDim))
    }
}

final class LTX25GELUProj: Module {
    @ModuleInfo(key: "proj") var proj: Linear

    init(inDim: Int, outDim: Int, bias: Bool) {
        self._proj.wrappedValue = Linear(inDim, outDim, bias: bias)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        geluApproximate(proj(x))
    }
}

final class LTX25FeedForward: Module {
    @ModuleInfo(key: "net") var net: [Module]

    init(dim: Int, innerDim: Int, bias: Bool) {
        self._net.wrappedValue = [
            LTX25GELUProj(inDim: dim, outDim: innerDim, bias: bias),
            Identity(),
            Linear(innerDim, dim, bias: bias),
        ]
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let first = net[0] as? LTX25GELUProj, let second = net[2] as? Linear else { return x }
        return second(first(x))
    }
}
