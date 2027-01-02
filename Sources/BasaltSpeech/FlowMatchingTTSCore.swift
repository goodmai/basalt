import Foundation
import BasaltCore

public enum FlowMatchingIntegrator: String, Sendable, Codable, Equatable, CaseIterable {
    case euler
    case midpoint
    case rk4
}

public enum FlowMatchingSchedule: String, Sendable, Codable, Equatable, CaseIterable {
    case uniform
    case sway
    case cosine
}

public enum FlowMatchingTTSFamily: String, Sendable, Codable, Equatable, CaseIterable {
    case f5TTS = "f5_tts"
    case cosyVoice3 = "cosyvoice3"
}

public struct FlowMatchingSamplingConfig: Sendable, Codable, Equatable {
    public var steps: Int
    public var solver: FlowMatchingIntegrator
    public var schedule: FlowMatchingSchedule
    public var swayCoef: Float
    public var cfgStrength: Float
    public var seed: UInt64
    public var sampleRate: Int

    public init(
        steps: Int = 8,
        solver: FlowMatchingIntegrator = .midpoint,
        schedule: FlowMatchingSchedule = .sway,
        swayCoef: Float = -1.0,
        cfgStrength: Float = 2.0,
        seed: UInt64 = 42
    ) {
        self.steps = max(1, steps)
        self.solver = solver
        self.schedule = schedule
        self.swayCoef = swayCoef.isFinite ? swayCoef : -1.0
        self.cfgStrength = cfgStrength.isFinite ? max(0, cfgStrength) : 0
        self.seed = seed
        self.sampleRate = SpeechRequest.defaultSampleRate
    }
}

public enum FlowMatchingSampler {
    public static func timeGrid(
        steps: Int,
        schedule: FlowMatchingSchedule,
        swayCoef: Float = -1.0
    ) -> [Float] {
        let count = max(1, steps)
        return (0 ... count).map { idx in
            let u = Double(idx) / Double(count)
            switch schedule {
            case .uniform:
                return Float(u)
            case .sway:
                return Float(u + Double(swayCoef) * (cos(0.5 * .pi * u) - 1.0 + u))
            case .cosine:
                return Float(1.0 - cos(0.5 * .pi * u))
            }
        }
    }

    public static func integrate(
        initial: [Float],
        config: FlowMatchingSamplingConfig,
        velocity: (_ state: [Float], _ t: Float, _ conditional: Bool) -> [Float]
    ) -> [Float] {
        guard !initial.isEmpty else { return [] }
        let times = timeGrid(steps: config.steps, schedule: config.schedule, swayCoef: config.swayCoef)
        var state = initial
        let cfg = config.cfgStrength
        func guided(_ x: [Float], _ t: Float) -> [Float] {
            let vCond = velocity(x, t, true)
            guard cfg > 0 else { return vCond }
            let vUncond = velocity(x, t, false)
            return zip(vCond, vUncond).map { c, u in c + cfg * (c - u) }
        }
        for i in 0 ..< (times.count - 1) {
            let t0 = times[i]
            let dt = times[i + 1] - t0
            switch config.solver {
            case .euler:
                let k1 = guided(state, t0)
                state = axpy(state, scale: dt, delta: k1)
            case .midpoint:
                let k1 = guided(state, t0)
                let mid = axpy(state, scale: 0.5 * dt, delta: k1)
                let k2 = guided(mid, t0 + 0.5 * dt)
                state = axpy(state, scale: dt, delta: k2)
            case .rk4:
                let k1 = guided(state, t0)
                let k2 = guided(axpy(state, scale: 0.5 * dt, delta: k1), t0 + 0.5 * dt)
                let k3 = guided(axpy(state, scale: 0.5 * dt, delta: k2), t0 + 0.5 * dt)
                let k4 = guided(axpy(state, scale: dt, delta: k3), t0 + dt)
                state = rk4Combine(state, dt: dt, k1: k1, k2: k2, k3: k3, k4: k4)
            }
        }
        return state
    }

    private static func axpy(_ base: [Float], scale: Float, delta: [Float]) -> [Float] {
        let count = min(base.count, delta.count)
        var out = base
        for i in 0 ..< count {
            out[i] += scale * delta[i]
        }
        return out
    }

    private static func rk4Combine(
        _ base: [Float],
        dt: Float,
        k1: [Float],
        k2: [Float],
        k3: [Float],
        k4: [Float]
    ) -> [Float] {
        let factor = dt / 6.0
        var out = base
        for i in 0 ..< base.count {
            out[i] += factor * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
        }
        return out
    }
}

public struct WAVQualityBounds: Sendable, Codable, Equatable {
    public var minRMS: Float
    public var maxRMS: Float
    public var minPeak: Float
    public var maxPeak: Float
    public var maxDCOffset: Float
    public var minSamples: Int

    public init(
        minRMS: Float = 1e-4,
        maxRMS: Float = 0.98,
        minPeak: Float = 1e-3,
        maxPeak: Float = 1.0,
        maxDCOffset: Float = 0.35,
        minSamples: Int = 64
    ) {
        self.minRMS = minRMS
        self.maxRMS = maxRMS
        self.minPeak = minPeak
        self.maxPeak = maxPeak
        self.maxDCOffset = maxDCOffset
        self.minSamples = max(1, minSamples)
    }
}

public struct WAVValidationReport: Sendable, Codable, Equatable {
    public let sampleCount: Int
    public let sampleRate: Int
    public let rms: Float
    public let peak: Float
    public let dcOffset: Float
    public let wavByteCount: Int
}

public enum SpeechWAVValidator {
    public static func validate(
        samples: [Float],
        sampleRate: Int,
        bounds: WAVQualityBounds = WAVQualityBounds(),
        family: String = "tts"
    ) throws(BasaltError) -> WAVValidationReport {
        guard AudioChunk.validSampleRateRange.contains(sampleRate) else {
            throw .modelProbeFailed(
                path: family,
                check: "wav_sample_rate",
                reason: "sample rate \(sampleRate) outside valid range \(AudioChunk.validSampleRateRange)"
            )
        }
        guard samples.count >= bounds.minSamples else {
            throw .modelProbeFailed(
                path: family,
                check: "wav_length",
                reason: "produced \(samples.count) samples, below minimum \(bounds.minSamples)"
            )
        }
        let stats = try computeStats(samples, family: family)
        guard stats.rms >= bounds.minRMS, stats.rms <= bounds.maxRMS else {
            throw .modelProbeFailed(
                path: family,
                check: "wav_rms",
                reason: "waveform RMS \(stats.rms) outside [\(bounds.minRMS), \(bounds.maxRMS)]"
            )
        }
        guard stats.peak >= bounds.minPeak, stats.peak <= bounds.maxPeak else {
            throw .modelProbeFailed(
                path: family,
                check: "wav_peak",
                reason: "waveform peak \(stats.peak) outside [\(bounds.minPeak), \(bounds.maxPeak)]"
            )
        }
        guard stats.dcOffset <= bounds.maxDCOffset else {
            throw .modelProbeFailed(path: family, check: "wav_dc", reason: "DC offset \(stats.dcOffset) exceeds \(bounds.maxDCOffset)")
        }
        let wavData = try WAVEncoder.encodeChecked(samples: samples, sampleRate: sampleRate)
        return WAVValidationReport(
            sampleCount: samples.count,
            sampleRate: sampleRate,
            rms: stats.rms,
            peak: stats.peak,
            dcOffset: stats.dcOffset,
            wavByteCount: wavData.count
        )
    }

    private static func computeStats(
        _ samples: [Float],
        family: String
    ) throws(BasaltError) -> (rms: Float, peak: Float, dcOffset: Float) {
        var sumSq = 0.0
        var sum = 0.0
        var peak: Float = 0
        for sample in samples {
            guard sample.isFinite else {
                throw .modelProbeFailed(path: family, check: "wav_finite", reason: "waveform contains NaN or Inf")
            }
            let d = Double(sample)
            sumSq += d * d
            sum += d
            peak = max(peak, abs(sample))
        }
        let rms = Float((sumSq / Double(samples.count)).squareRoot())
        let dc = Float(abs(sum / Double(samples.count)))
        return (rms, peak, dc)
    }
}

public enum F5TTSKeyMapper {
    public static func isMetadataKey(_ key: String) -> Bool {
        key == "initted" || key == "step" || key.contains("mel_spec.")
    }

    public static func remapDiT(_ key: String) -> String {
        var trimmed = key
        if trimmed.hasPrefix("ema_model.") { trimmed = String(trimmed.dropFirst("ema_model.".count)) }
        if trimmed.hasPrefix("transformer.") { trimmed = String(trimmed.dropFirst("transformer.".count)) }
        if trimmed == "rotary_embed.inv_freq" { return "rotary_inv_freq" }
        if trimmed.hasPrefix("norm_out.linear.") { return "norm_out." + trimmed.dropFirst("norm_out.linear.".count) }
        if let mapped = remapPrefixPair(trimmed) { return mapped }
        if trimmed.hasPrefix("text_embed.text_blocks.") {
            return trimmed
                .replacingOccurrences(of: "text_embed.text_blocks.layers.", with: "text_embed.text_blocks.")
                .replacingOccurrences(of: ".grn.gamma", with: ".grn_gamma")
                .replacingOccurrences(of: ".grn.beta", with: ".grn_beta")
        }
        if trimmed.hasPrefix("transformer_blocks.") {
            let suffix = trimmed.dropFirst("transformer_blocks.".count)
            return "blocks." + suffix
                .replacingOccurrences(of: ".attn_norm.linear.", with: ".attn_norm.")
                .replacingOccurrences(of: ".attn.to_out.layers.0.", with: ".to_out.")
                .replacingOccurrences(of: ".attn.to_out.0.", with: ".to_out.")
                .replacingOccurrences(of: ".attn.", with: ".")
                .replacingOccurrences(of: ".ff.ff.layers.0.layers.0.", with: ".ff_in.")
                .replacingOccurrences(of: ".ff.ff.layers.2.", with: ".ff_out.")
                .replacingOccurrences(of: ".ff.ff.0.0.", with: ".ff_in.")
                .replacingOccurrences(of: ".ff.ff.2.", with: ".ff_out.")
        }
        return trimmed
    }

    public static func remapVocos(_ key: String) -> String? {
        if key == "feature_extractor.mel_spec.spectrogram.window" || key == "head.istft.window" {
            return nil
        }
        if key == "feature_extractor.mel_spec.mel_scale.fb" {
            return "mel_fb"
        }
        return key
    }

    private static func remapPrefixPair(_ trimmed: String) -> String? {
        let pairs: [(from: String, to: String)] = [
            ("time_embed.time_mlp.layers.0.", "time_embed.fc1."),
            ("time_embed.time_mlp.layers.2.", "time_embed.fc2."),
            ("time_embed.time_mlp.0.", "time_embed.fc1."),
            ("time_embed.time_mlp.2.", "time_embed.fc2."),
            ("input_embed.conv_pos_embed.conv1d.layers.0.", "input_embed.conv0."),
            ("input_embed.conv_pos_embed.conv1d.layers.2.", "input_embed.conv2."),
            ("input_embed.conv_pos_embed.conv1d.0.", "input_embed.conv0."),
            ("input_embed.conv_pos_embed.conv1d.2.", "input_embed.conv2."),
        ]
        for pair in pairs where trimmed.hasPrefix(pair.from) {
            return pair.to + trimmed.dropFirst(pair.from.count)
        }
        return nil
    }
}

public enum CosyVoice3KeyMapper {
    public static func isMetadataKey(_ key: String) -> Bool {
        key == "initted" || key == "step" || key == "stft_window"
    }

    public static func remap(_ key: String) -> String {
        let prefixes: [(from: String, to: String)] = [
            ("llm.", "talker."),
            ("flow.decoder.estimator.", "dit."),
            ("flow.", "dit."),
            ("vocoder.", "hift."),
            ("generator.", "hift."),
        ]
        for mapping in prefixes where key.hasPrefix(mapping.from) {
            return mapping.to + key.dropFirst(mapping.from.count)
        }
        return key
    }
}

public struct FlowMatchingTTSSpec: Sendable, Codable, Equatable {
    public var family: FlowMatchingTTSFamily
    public var vocabSize: Int
    public var hiddenDim: Int
    public var melBins: Int
    public var sampleRate: Int
    public var hopSamples: Int

    public init(
        family: FlowMatchingTTSFamily,
        vocabSize: Int = 256,
        hiddenDim: Int = 32,
        melBins: Int = 16,
        sampleRate: Int = SpeechRequest.defaultSampleRate,
        hopSamples: Int = 64
    ) {
        self.family = family
        self.vocabSize = max(8, vocabSize)
        self.hiddenDim = max(4, hiddenDim)
        self.melBins = max(4, melBins)
        self.sampleRate = min(
            max(AudioChunk.validSampleRateRange.lowerBound, sampleRate),
            AudioChunk.validSampleRateRange.upperBound
        )
        self.hopSamples = max(8, hopSamples)
    }

    public var expectedShapes: [String: [Int]] {
        switch family {
        case .f5TTS:
            [
                "text_embed.weight": [vocabSize, hiddenDim],
                "time_embed.fc1.weight": [hiddenDim, 2],
                "input_embed.proj.weight": [hiddenDim, melBins * 2 + hiddenDim],
                "proj_out.weight": [melBins, hiddenDim],
                "proj_out.bias": [melBins],
                "vocos.head.out.weight": [hopSamples, melBins],
                "vocos.head.out.bias": [hopSamples],
            ]
        case .cosyVoice3:
            [
                "talker.text_embedding.weight": [vocabSize, hiddenDim],
                "dit.time_cond.weight": [hiddenDim, 2],
                "dit.mel_in.weight": [hiddenDim, melBins * 2 + hiddenDim],
                "dit.vel_out.weight": [melBins, hiddenDim],
                "dit.vel_out.bias": [melBins],
                "hift.stft_proj.weight": [hopSamples, melBins],
                "hift.stft_proj.bias": [hopSamples],
            ]
        }
    }
}

public struct FlowMatchingTTSModel: Sendable {
    public let spec: FlowMatchingTTSSpec
    public let loadReport: StrictWeightLoadReport
    private let weights: [String: SpeechTensor]

    public init(
        f5Directory: URL,
        vocosDirectory: URL,
        spec: FlowMatchingTTSSpec
    ) throws(BasaltError) {
        guard spec.family == .f5TTS else {
            throw .modelConfigurationInvalid(path: f5Directory.path, reason: "f5-tts loader requires .f5TTS spec")
        }
        let (ditRaw, ditPath) = try SpeechSafetensorsStore.readDirectory(
            at: f5Directory,
            preferredFiles: ["model_v1.safetensors", "model_last_inference.safetensors", "model.safetensors"],
            allowMultiShardFallback: true,
            family: "f5-tts"
        )
        let (vocosRaw, vocosPath) = try SpeechSafetensorsStore.readDirectory(
            at: vocosDirectory,
            preferredFiles: ["model.safetensors", "vocos.safetensors"],
            allowMultiShardFallback: false,
            family: "vocos"
        )
        var mapped: [String: SpeechTensor] = [:]
        for (rawKey, tensor) in ditRaw where !F5TTSKeyMapper.isMetadataKey(rawKey) {
            let key = F5TTSKeyMapper.remapDiT(rawKey)
            guard mapped[key] == nil else {
                throw .weightsCorrupted(path: ditPath, reason: "f5-tts: duplicate mapped key '\(key)'")
            }
            mapped[key] = tensor
        }
        for (rawKey, tensor) in vocosRaw {
            guard let vocosKey = F5TTSKeyMapper.remapVocos(rawKey) else { continue }
            let prefixed = vocosKey.hasPrefix("vocos.") ? vocosKey : "vocos." + vocosKey
            guard mapped[prefixed] == nil else {
                throw .weightsCorrupted(path: vocosPath, reason: "vocos: duplicate mapped key '\(prefixed)'")
            }
            mapped[prefixed] = tensor
        }
        try SpeechSafetensorsStore.verifyStrict(
            expectedShapes: spec.expectedShapes,
            mapped: mapped,
            family: "f5-tts",
            path: ditPath
        )
        self.spec = spec
        self.weights = mapped
        self.loadReport = StrictWeightLoadReport(
            family: "f5-tts",
            sourcePath: ditPath,
            checkpointKeyCount: ditRaw.count + vocosRaw.count,
            loadedParameterCount: mapped.count
        )
    }

    public init(
        cosyVoice3Directory: URL,
        spec: FlowMatchingTTSSpec
    ) throws(BasaltError) {
        guard spec.family == .cosyVoice3 else {
            throw .modelConfigurationInvalid(path: cosyVoice3Directory.path, reason: "cosyvoice3 loader requires .cosyVoice3 spec")
        }
        let (raw, sourcePath) = try SpeechSafetensorsStore.readDirectory(
            at: cosyVoice3Directory,
            preferredFiles: ["cosyvoice3.safetensors", "model.safetensors"],
            allowMultiShardFallback: true,
            family: "cosyvoice3"
        )
        let (mapped, fusedCount) = try Self.mapCosyVoice3Tensors(raw, path: sourcePath)
        try SpeechSafetensorsStore.verifyStrict(
            expectedShapes: spec.expectedShapes,
            mapped: mapped,
            family: "cosyvoice3",
            path: sourcePath
        )
        self.spec = spec
        self.weights = mapped
        self.loadReport = StrictWeightLoadReport(
            family: "cosyvoice3",
            sourcePath: sourcePath,
            checkpointKeyCount: raw.count,
            loadedParameterCount: mapped.count,
            fusedWeightNormCount: fusedCount
        )
    }
}

extension FlowMatchingTTSModel {
    public func synthesize(
        textTokens: [Int32],
        referenceMel: [Float],
        frameCount: Int,
        sampling: FlowMatchingSamplingConfig = FlowMatchingSamplingConfig(),
        bounds: WAVQualityBounds = WAVQualityBounds()
    ) throws(BasaltError) -> (samples: [Float], report: WAVValidationReport) {
        guard !textTokens.isEmpty, frameCount > 0, AudioChunk.validSampleRateRange.contains(sampling.sampleRate) else { throw .invalidRequestStructure(details: "\(spec.family.rawValue): invalid textTokens, frameCount, or sampleRate") }
        let (totalSamples, overflow) = frameCount.multipliedReportingOverflow(by: spec.hopSamples)
        guard !overflow, totalSamples <= AudioChunk.maxResampledSamples else { throw .invalidRequestStructure(details: "\(spec.family.rawValue): requested waveform length exceeds sample cap") }
        let melDim = spec.melBins
        let condMel = normalizedReferenceMel(referenceMel, melDim: melDim)
        let textVec = pooledTextEmbedding(textTokens)
        let keys = parameterKeys
        guard let timeW = weights[keys.time],
              let inW = weights[keys.input],
              let outW = weights[keys.outWeight],
              let outB = weights[keys.outBias],
              let vocW = weights[keys.vocWeight],
              let vocB = weights[keys.vocBias] else {
            throw .modelNotLoaded
        }
        var waveform: [Float] = []
        waveform.reserveCapacity(totalSamples)
        let zeroCond = Array(repeating: Float(0), count: melDim)
        let zeroText = Array(repeating: Float(0), count: spec.hiddenDim)
        for frame in 0 ..< frameCount {
            let initMel = Self.deterministicInitialLatent(seed: sampling.seed &+ UInt64(frame * 131), count: melDim)
            let solvedMel = FlowMatchingSampler.integrate(initial: initMel, config: sampling) { state, t, isCond in
                let tFeat = [sin(t * Float.pi), cos(t * Float.pi)]
                let tEmb = SpeechDenseMath.linear(tFeat, weight: timeW)
                let cMel = isCond ? condMel : zeroCond
                let cTxt = isCond ? textVec : zeroText
                let joined = state + cMel + cTxt
                let h = zip(SpeechDenseMath.linear(joined, weight: inW), tEmb).map { SpeechDenseMath.silu($0 + $1) }
                return SpeechDenseMath.linear(h, weight: outW, bias: outB)
            }
            let frameWave = SpeechDenseMath.linear(solvedMel, weight: vocW, bias: vocB).map { Float(tanh(Double($0))) }
            waveform.append(contentsOf: frameWave)
        }
        let report = try SpeechWAVValidator.validate(
            samples: waveform,
            sampleRate: sampling.sampleRate,
            bounds: bounds,
            family: spec.family.rawValue
        )
        return (waveform, report)
    }

    private var parameterKeys: (text: String, time: String, input: String, outWeight: String, outBias: String, vocWeight: String, vocBias: String) {
        switch spec.family {
        case .f5TTS:
            ("text_embed.weight", "time_embed.fc1.weight", "input_embed.proj.weight", "proj_out.weight", "proj_out.bias", "vocos.head.out.weight", "vocos.head.out.bias")
        case .cosyVoice3:
            ("talker.text_embedding.weight", "dit.time_cond.weight", "dit.mel_in.weight", "dit.vel_out.weight", "dit.vel_out.bias", "hift.stft_proj.weight", "hift.stft_proj.bias")
        }
    }

    private func pooledTextEmbedding(_ tokens: [Int32]) -> [Float] {
        guard let table = weights[parameterKeys.text] else {
            return Array(repeating: 0, count: spec.hiddenDim)
        }
        var accum = Array(repeating: Double(0), count: spec.hiddenDim)
        for token in tokens {
            let row = SpeechDenseMath.embeddingRow(table, index: token)
            for i in 0 ..< min(accum.count, row.count) {
                accum[i] += Double(row[i])
            }
        }
        let inv = 1.0 / Double(max(1, tokens.count))
        return accum.map { Float($0 * inv) }
    }

    private func normalizedReferenceMel(_ mel: [Float], melDim: Int) -> [Float] {
        var out = Array(repeating: Float(0), count: melDim)
        for i in 0 ..< min(melDim, mel.count) where mel[i].isFinite {
            out[i] = mel[i]
        }
        return out
    }
}

private extension FlowMatchingTTSModel {
    static func deterministicInitialLatent(seed: UInt64, count: Int) -> [Float] {
        var state = seed == 0 ? 0x9e3779b97f4a7c15 : seed
        return (0 ..< count).map { _ in
            state &+= 0x9e3779b97f4a7c15
            var z = state
            z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
            z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
            z = z ^ (z >> 31)
            let u = Double(z & 0xffffff) / Double(0x1000000)
            return Float((u * 2.0 - 1.0) * 0.5)
        }
    }

    static func mapCosyVoice3Tensors(
        _ raw: [String: SpeechTensor],
        path: String
    ) throws(BasaltError) -> (mapped: [String: SpeechTensor], fusedCount: Int) {
        var consumed = Set<String>()
        var mapped: [String: SpeechTensor] = [:]
        var fusedCount = 0
        for key in raw.keys.sorted() where !consumed.contains(key) {
            if CosyVoice3KeyMapper.isMetadataKey(key) {
                consumed.insert(key)
                continue
            }
            if key.hasSuffix(".weight_g") {
                let prefix = String(key.dropLast(9))
                let vKey = prefix + ".weight_v"
                guard let g = raw[key], let v = raw[vKey] else {
                    throw .weightsCorrupted(path: path, reason: "cosyvoice3: missing weight_v for '\(key)'")
                }
                consumed.insert(key)
                consumed.insert(vKey)
                let targetKey = CosyVoice3KeyMapper.remap(prefix + ".weight")
                mapped[targetKey] = try SpeechSafetensorsStore.fuseWeightNorm(g: g, v: v, key: prefix, family: "cosyvoice3", path: path)
                fusedCount += 1
            } else if key.hasSuffix(".weight_v") {
                let prefix = String(key.dropLast(9))
                guard raw[prefix + ".weight_g"] != nil else {
                    throw .weightsCorrupted(path: path, reason: "cosyvoice3: missing weight_g for '\(key)'")
                }
            } else if let tensor = raw[key] {
                consumed.insert(key)
                let targetKey = CosyVoice3KeyMapper.remap(key)
                guard mapped[targetKey] == nil else {
                    throw .weightsCorrupted(path: path, reason: "cosyvoice3: duplicate mapped key '\(targetKey)'")
                }
                mapped[targetKey] = tensor
            }
        }
        return (mapped, fusedCount)
    }
}
