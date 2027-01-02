import Foundation
import BasaltCore

public struct MimiRVQSpec: Sendable, Codable, Equatable {
    public var sampleRate: Int
    public var frameSamples: Int
    public var latentDim: Int
    public var codebookDim: Int
    public var codebookSize: Int
    public var semanticCodebooks: Int
    public var acousticCodebooks: Int
    public var transformerLayers: Int

    public var totalCodebooks: Int { semanticCodebooks + acousticCodebooks }
    public var frameStrideMs: Double { Double(frameSamples) / Double(max(1, sampleRate)) * 1_000.0 }

    public init(
        sampleRate: Int = SpeechRequest.defaultSampleRate,
        frameSamples: Int = 1_920,
        latentDim: Int = 32,
        codebookDim: Int = 16,
        codebookSize: Int = 64,
        acousticCodebooks: Int = 7
    ) {
        self.sampleRate = sampleRate
        self.frameSamples = frameSamples
        self.latentDim = latentDim
        self.codebookDim = codebookDim
        self.codebookSize = codebookSize
        self.semanticCodebooks = 1
        self.acousticCodebooks = acousticCodebooks
        self.transformerLayers = 1
    }

    public func validated(path: String) throws(BasaltError) -> MimiRVQSpec {
        guard AudioChunk.validSampleRateRange.contains(sampleRate) else {
            throw .modelConfigurationInvalid(path: path, reason: "mimi: sample_rate \(sampleRate) outside valid range")
        }
        guard frameSamples > 0, latentDim > 0, codebookDim > 0, codebookSize >= 2 else {
            throw .modelConfigurationInvalid(path: path, reason: "mimi: dimensions and codebook_size must be positive")
        }
        guard semanticCodebooks >= 1, acousticCodebooks >= 1, transformerLayers >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "mimi: split RVQ requires >= 1 semantic and >= 1 acoustic codebook")
        }
        return self
    }

    public var expectedShapes: [String: [Int]] {
        var shapes: [String: [Int]] = [
            "encoder.init_conv.weight": [latentDim, frameSamples],
            "encoder.init_conv.bias": [latentDim],
            "encoder.final_conv.weight": [latentDim, latentDim],
            "encoder.final_conv.bias": [latentDim],
            "decoder.init_conv.weight": [latentDim, latentDim],
            "decoder.init_conv.bias": [latentDim],
            "decoder.final_conv.weight": [frameSamples, latentDim],
            "decoder.final_conv.bias": [frameSamples],
            "quantizer.semantic.input_proj.weight": [codebookDim, latentDim],
            "quantizer.semantic.output_proj.weight": [latentDim, codebookDim],
            "quantizer.acoustic.input_proj.weight": [codebookDim, latentDim],
            "quantizer.acoustic.output_proj.weight": [latentDim, codebookDim],
        ]
        for s in 0 ..< semanticCodebooks {
            shapes["quantizer.semantic.codebooks.\(s).weight"] = [codebookSize, codebookDim]
        }
        for a in 0 ..< acousticCodebooks {
            shapes["quantizer.acoustic.codebooks.\(a).weight"] = [codebookSize, codebookDim]
        }
        for layer in 0 ..< transformerLayers {
            addTransformerShapes(prefix: "encoder_transformer.layers.\(layer).", into: &shapes)
            addTransformerShapes(prefix: "decoder_transformer.layers.\(layer).", into: &shapes)
        }
        return shapes
    }

    private func addTransformerShapes(prefix: String, into shapes: inout [String: [Int]]) {
        shapes[prefix + "input_layernorm.weight"] = [latentDim]
        shapes[prefix + "self_attn.q_proj.weight"] = [latentDim, latentDim]
        shapes[prefix + "self_attn.k_proj.weight"] = [latentDim, latentDim]
        shapes[prefix + "self_attn.v_proj.weight"] = [latentDim, latentDim]
        shapes[prefix + "self_attn.o_proj.weight"] = [latentDim, latentDim]
        shapes[prefix + "fc1.weight"] = [latentDim * 2, latentDim]
        shapes[prefix + "fc2.weight"] = [latentDim, latentDim * 2]
    }
}

public struct MimiRVQEncodeResult: Sendable, Equatable {
    public let semanticCodes: [[Int32]]
    public let acousticCodes: [[Int32]]
    public let allCodes: [[Int32]]
    public let semanticResidualEnergies: [Double]
    public let acousticResidualEnergies: [Double]
}

public enum MimiKeyMapper {
    public static func isolateScope(_ raw: [String: SpeechTensor]) -> [String: SpeechTensor] {
        let prefixed = raw.filter { $0.key.hasPrefix("mimi.") }
        guard !prefixed.isEmpty else { return raw }
        var out: [String: SpeechTensor] = [:]
        out.reserveCapacity(prefixed.count)
        for (key, value) in prefixed {
            out[String(key.dropFirst("mimi.".count))] = value
        }
        return out
    }

    public static func isIgnoredMetadata(_ key: String) -> Bool {
        key.hasSuffix(".initialized")
            || key.hasSuffix(".codebook.initialized")
            || key.hasSuffix(".inited")
            || key == "initted"
            || key == "step"
    }

    public static func remapKey(_ raw: String) -> String {
        var key = raw.hasPrefix("mimi.") ? String(raw.dropFirst("mimi.".count)) : raw
        key = key
            .replacingOccurrences(of: "encoder_transformer.transformer.", with: "encoder_transformer.")
            .replacingOccurrences(of: "decoder_transformer.transformer.", with: "decoder_transformer.")
            .replacingOccurrences(of: ".self_attn.out_proj.", with: ".self_attn.o_proj.")
            .replacingOccurrences(of: ".mlp.fc1.", with: ".fc1.")
            .replacingOccurrences(of: ".mlp.fc2.", with: ".fc2.")
            .replacingOccurrences(of: ".linear1.", with: ".fc1.")
            .replacingOccurrences(of: ".linear2.", with: ".fc2.")
            .replacingOccurrences(of: ".norm1.", with: ".input_layernorm.")
        if key.hasPrefix("quantizer.") {
            key = key
                .replacingOccurrences(of: "quantizer.rvq_first.vq.layers.", with: "quantizer.semantic.codebooks.")
                .replacingOccurrences(of: "quantizer.rvq_rest.vq.layers.", with: "quantizer.acoustic.codebooks.")
                .replacingOccurrences(of: "quantizer.semantic_residual_vector_quantizer.layers.", with: "quantizer.semantic.codebooks.")
                .replacingOccurrences(of: "quantizer.acoustic_residual_vector_quantizer.layers.", with: "quantizer.acoustic.codebooks.")
                .replacingOccurrences(of: "quantizer.rvq_first.", with: "quantizer.semantic.")
                .replacingOccurrences(of: "quantizer.rvq_rest.", with: "quantizer.acoustic.")
                .replacingOccurrences(of: "._codebook.weight", with: ".weight")
                .replacingOccurrences(of: ".codebook.weight", with: ".weight")
        }
        return key
    }
}

public struct MimiStrictCodec: Sendable {
    public let spec: MimiRVQSpec
    public let loadReport: StrictWeightLoadReport
    private let weights: [String: SpeechTensor]

    public init(directory: URL, spec: MimiRVQSpec) throws(BasaltError) {
        let validated = try spec.validated(path: directory.path)
        let (raw, sourcePath) = try Self.loadRawTensors(from: directory)
        let scoped = MimiKeyMapper.isolateScope(raw)
        let expected = validated.expectedShapes
        let (mapped, fusedCount, emaCount) = try Self.mapStrictTensors(scoped, expected: expected, path: sourcePath)
        try SpeechSafetensorsStore.verifyStrict(
            expectedShapes: expected,
            mapped: mapped,
            family: "mimi",
            path: sourcePath
        )
        self.spec = validated
        self.weights = mapped
        self.loadReport = StrictWeightLoadReport(
            family: "mimi",
            sourcePath: sourcePath,
            checkpointKeyCount: scoped.count,
            loadedParameterCount: mapped.count,
            fusedWeightNormCount: fusedCount,
            emaCodebookCount: emaCount
        )
    }
}

extension MimiStrictCodec {
    public func encode(_ samples: [Float]) throws(BasaltError) -> MimiRVQEncodeResult {
        guard !samples.isEmpty, samples.count <= AudioChunk.maxResampledSamples else {
            throw .invalidRequestStructure(details: "mimi: waveform must be non-empty and within sample bounds")
        }
        let frames = splitFrames(samples)
        var latents: [[Float]] = []
        latents.reserveCapacity(frames.count)
        for frame in frames {
            latents.append(try runEncoderSEANet(frame))
        }
        latents = try runTransformer(latents, prefix: "encoder_transformer")

        let sem = try quantizeSplit(
            latents: latents,
            branch: "semantic",
            count: spec.semanticCodebooks
        )
        let ac = try quantizeSplit(
            latents: latents,
            branch: "acoustic",
            count: spec.acousticCodebooks
        )
        let combined = zip(sem.codes, ac.codes).map { $0 + $1 }
        return MimiRVQEncodeResult(
            semanticCodes: sem.codes,
            acousticCodes: ac.codes,
            allCodes: combined,
            semanticResidualEnergies: sem.energies,
            acousticResidualEnergies: ac.energies
        )
    }

    public func decode(
        _ frameCodes: [[Int32]],
        expectedSamples: Int? = nil
    ) throws(BasaltError) -> [Float] {
        guard !frameCodes.isEmpty else { return [] }
        let (totalSamples, overflow) = frameCodes.count.multipliedReportingOverflow(by: spec.frameSamples)
        guard !overflow, totalSamples <= AudioChunk.maxResampledSamples else {
            throw .invalidRequestStructure(details: "mimi: decoded waveform length exceeds sample cap")
        }
        var latents: [[Float]] = []
        latents.reserveCapacity(frameCodes.count)
        for row in frameCodes {
            guard row.count == spec.totalCodebooks else {
                throw .invalidRequestStructure(
                    details: "mimi: expected \(spec.totalCodebooks) RVQ codebooks per frame, got \(row.count)"
                )
            }
            let semCodes = Array(row[..<spec.semanticCodebooks])
            let acCodes = Array(row[spec.semanticCodebooks...])
            let semLat = try dequantizeSplit(codes: semCodes, branch: "semantic")
            let acLat = try dequantizeSplit(codes: acCodes, branch: "acoustic")
            latents.append(zip(semLat, acLat).map(+))
        }
        latents = try runTransformer(latents, prefix: "decoder_transformer")
        var waveform: [Float] = []
        waveform.reserveCapacity(totalSamples)
        for latent in latents {
            let decoded = try runDecoderSEANet(latent)
            waveform.append(contentsOf: decoded)
        }
        if let expectedSamples, expectedSamples >= 0, expectedSamples <= waveform.count {
            return Array(waveform.prefix(expectedSamples))
        }
        return waveform
    }
}

private extension MimiStrictCodec {
    static func loadRawTensors(from directory: URL) throws(BasaltError) -> ([String: SpeechTensor], String) {
        if let standalone = resolveStandaloneFile(in: directory) {
            let tensors = try SpeechSafetensorsStore.readFile(at: standalone, family: "mimi")
            return (tensors, standalone.path)
        }
        return try SpeechSafetensorsStore.readDirectory(
            at: directory,
            preferredFiles: ["mimi.safetensors", "model.safetensors"],
            allowMultiShardFallback: true,
            family: "mimi"
        )
    }

    static func resolveStandaloneFile(in directory: URL) -> URL? {
        for name in ["mimi.safetensors", "tokenizer-e351c8d8-checkpoint125.safetensors"] {
            let candidate = directory.appending(component: name)
            if SpeechSafetensorsStore.isRegularFile(candidate) {
                return candidate
            }
        }
        let entries = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return entries
            .filter {
                $0.lastPathComponent.hasPrefix("tokenizer-")
                    && $0.pathExtension.lowercased() == "safetensors"
                    && SpeechSafetensorsStore.isRegularFile($0)
            }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .first
    }

    static func mapStrictTensors(
        _ raw: [String: SpeechTensor],
        expected: [String: [Int]],
        path: String
    ) throws(BasaltError) -> (mapped: [String: SpeechTensor], fused: Int, ema: Int) {
        var consumed = Set<String>()
        var mapped: [String: SpeechTensor] = [:]
        var fusedCount = 0
        var emaCount = 0
        for key in raw.keys.sorted() where !consumed.contains(key) {
            if MimiKeyMapper.isIgnoredMetadata(key) {
                consumed.insert(key)
                continue
            }
            if key.hasSuffix(".weight_g") {
                try consumeWeightNorm(gKey: key, raw: raw, consumed: &consumed, mapped: &mapped, path: path)
                fusedCount += 1
            } else if key.hasSuffix(".weight_v") {
                let prefix = String(key.dropLast(9))
                guard raw[prefix + ".weight_g"] != nil else {
                    throw .weightsCorrupted(path: path, reason: "mimi: missing weight_g for '\(key)'")
                }
            } else if key.hasSuffix(".embed_sum") {
                try consumeEMACodebook(sumKey: key, raw: raw, consumed: &consumed, mapped: &mapped, path: path)
                emaCount += 1
            } else if key.hasSuffix(".cluster_usage") {
                consumed.insert(key)
            } else if let tensor = raw[key] {
                consumed.insert(key)
                try consumeStandard(key: key, tensor: tensor, expected: expected, mapped: &mapped, path: path)
            }
        }
        let unconsumed = Set(raw.keys).subtracting(consumed)
        guard unconsumed.isEmpty else {
            let sample = unconsumed.sorted().prefix(5).joined(separator: ", ")
            throw .weightsCorrupted(path: path, reason: "mimi: \(unconsumed.count) unconsumed tensors [\(sample)]")
        }
        return (mapped, fusedCount, emaCount)
    }
}

private extension MimiStrictCodec {
    static func consumeWeightNorm(
        gKey: String,
        raw: [String: SpeechTensor],
        consumed: inout Set<String>,
        mapped: inout [String: SpeechTensor],
        path: String
    ) throws(BasaltError) {
        let prefix = String(gKey.dropLast(9))
        let vKey = prefix + ".weight_v"
        guard let g = raw[gKey], let v = raw[vKey] else {
            throw .weightsCorrupted(path: path, reason: "mimi: missing weight_v for '\(gKey)'")
        }
        consumed.insert(gKey)
        consumed.insert(vKey)
        let fused = try SpeechSafetensorsStore.fuseWeightNorm(g: g, v: v, key: prefix, family: "mimi", path: path)
        let targetKey = MimiKeyMapper.remapKey(prefix + ".weight")
        guard mapped[targetKey] == nil else {
            throw .weightsCorrupted(path: path, reason: "mimi: duplicate mapped key '\(targetKey)'")
        }
        mapped[targetKey] = fused
    }

    static func consumeEMACodebook(
        sumKey: String,
        raw: [String: SpeechTensor],
        consumed: inout Set<String>,
        mapped: inout [String: SpeechTensor],
        path: String
    ) throws(BasaltError) {
        let prefix = String(sumKey.dropLast(".embed_sum".count))
        let usageKey = prefix + ".cluster_usage"
        guard let sum = raw[sumKey], let usage = raw[usageKey], sum.shape.count == 2 else {
            throw .weightsCorrupted(path: path, reason: "mimi: missing cluster_usage for '\(sumKey)'")
        }
        consumed.insert(sumKey)
        consumed.insert(usageKey)
        let rows = sum.shape[0]
        let cols = sum.shape[1]
        let (expectedValues, overflow) = rows.multipliedReportingOverflow(by: cols)
        guard rows > 0, cols > 0, !overflow,
              sum.values.count == expectedValues, usage.values.count == rows,
              sum.values.allSatisfy(\.isFinite), usage.values.allSatisfy(\.isFinite) else {
            throw .weightsCorrupted(path: path, reason: "mimi: invalid EMA codebook dimensions or non-finite values for '\(sumKey)'")
        }
        var values = Array(repeating: Float(0), count: expectedValues)
        for r in 0 ..< rows {
            let denom = max(Double(usage.values[r]), 1e-5)
            let base = r * cols
            for c in 0 ..< cols {
                values[base + c] = Float(Double(sum.values[base + c]) / denom)
            }
        }
        let targetKey = MimiKeyMapper.remapKey(prefix + ".weight")
        guard mapped[targetKey] == nil else {
            throw .weightsCorrupted(path: path, reason: "mimi: duplicate mapped codebook '\(targetKey)'")
        }
        mapped[targetKey] = SpeechTensor(shape: sum.shape, values: values, dtype: .f32)
    }

    static func consumeStandard(
        key: String,
        tensor: SpeechTensor,
        expected: [String: [Int]],
        mapped: inout [String: SpeechTensor],
        path: String
    ) throws(BasaltError) {
        let targetKey = MimiKeyMapper.remapKey(key)
        if targetKey.hasSuffix(".self_attn.in_proj_weight") {
            guard tensor.shape.count == 2, tensor.shape[0].isMultiple(of: 3) else {
                throw .weightsCorrupted(path: path, reason: "mimi: invalid in_proj_weight shape \(tensor.shape)")
            }
            let chunkRows = tensor.shape[0] / 3
            let cols = tensor.shape[1]
            let stride = chunkRows * cols
            let base = String(targetKey.dropLast("in_proj_weight".count))
            let slices: [(String, Int)] = [("q_proj.weight", 0), ("k_proj.weight", 1), ("v_proj.weight", 2)]
            for (suffix, part) in slices {
                let k = base + suffix
                guard mapped[k] == nil else {
                    throw .weightsCorrupted(path: path, reason: "mimi: duplicate mapped key '\(k)'")
                }
                let start = part * stride
                mapped[k] = SpeechTensor(shape: [chunkRows, cols], values: Array(tensor.values[start ..< (start + stride)]))
            }
            return
        }
        var aligned = tensor
        if tensor.shape.count == 3, let want = expected[targetKey], want.count == 2, tensor.shape[2] == 1 {
            aligned = SpeechTensor(shape: [tensor.shape[0], tensor.shape[1]], values: tensor.values, dtype: tensor.dtype)
        }
        guard mapped[targetKey] == nil else {
            throw .weightsCorrupted(path: path, reason: "mimi: duplicate mapped key '\(targetKey)'")
        }
        mapped[targetKey] = aligned
    }
}

private extension MimiStrictCodec {
    func requireWeight(_ key: String) throws(BasaltError) -> SpeechTensor {
        guard let tensor = weights[key] else {
            throw .weightsCorrupted(path: loadReport.sourcePath, reason: "mimi: missing runtime tensor '\(key)'")
        }
        return tensor
    }

    func splitFrames(_ samples: [Float]) -> [[Float]] {
        let clean = samples.map { $0.isFinite ? min(1, max(-1, $0)) : 0 }
        let unit = spec.frameSamples
        let frameCount = max(1, (clean.count + unit - 1) / unit)
        return (0 ..< frameCount).map { idx in
            let start = idx * unit
            let end = min(clean.count, start + unit)
            var frame = start < end ? Array(clean[start ..< end]) : []
            if frame.count < unit {
                frame.append(contentsOf: Array(repeating: Float(0), count: unit - frame.count))
            }
            return frame
        }
    }

    func runEncoderSEANet(_ frame: [Float]) throws(BasaltError) -> [Float] {
        let h0 = SpeechDenseMath.linear(
            frame,
            weight: try requireWeight("encoder.init_conv.weight"),
            bias: try requireWeight("encoder.init_conv.bias")
        ).map { $0 >= 0 ? $0 : Float(exp(Double($0)) - 1.0) }
        return SpeechDenseMath.linear(
            h0,
            weight: try requireWeight("encoder.final_conv.weight"),
            bias: try requireWeight("encoder.final_conv.bias")
        )
    }

    func runDecoderSEANet(_ latent: [Float]) throws(BasaltError) -> [Float] {
        let h0 = SpeechDenseMath.linear(
            latent,
            weight: try requireWeight("decoder.init_conv.weight"),
            bias: try requireWeight("decoder.init_conv.bias")
        ).map { $0 >= 0 ? $0 : Float(exp(Double($0)) - 1.0) }
        return SpeechDenseMath.linear(
            h0,
            weight: try requireWeight("decoder.final_conv.weight"),
            bias: try requireWeight("decoder.final_conv.bias")
        ).map { Float(tanh(Double($0))) }
    }

    func runTransformer(_ latents: [[Float]], prefix: String) throws(BasaltError) -> [[Float]] {
        var states = latents
        for layer in 0 ..< spec.transformerLayers {
            let p = "\(prefix).layers.\(layer)."
            let lnW = try requireWeight(p + "input_layernorm.weight").values
            let qW = try requireWeight(p + "self_attn.q_proj.weight")
            let kW = try requireWeight(p + "self_attn.k_proj.weight")
            let vW = try requireWeight(p + "self_attn.v_proj.weight")
            let oW = try requireWeight(p + "self_attn.o_proj.weight")
            let fc1 = try requireWeight(p + "fc1.weight")
            let fc2 = try requireWeight(p + "fc2.weight")
            let normed = states.map { SpeechDenseMath.rmsNorm($0, weight: lnW) }
            let qs = normed.map { SpeechDenseMath.linear($0, weight: qW) }
            let ks = normed.map { SpeechDenseMath.linear($0, weight: kW) }
            let vs = normed.map { SpeechDenseMath.linear($0, weight: vW) }
            let scale = 1.0 / Double(spec.latentDim).squareRoot()
            var next: [[Float]] = []
            next.reserveCapacity(states.count)
            for t in 0 ..< states.count {
                let attnOut = causalAttentionStep(q: qs[t], keys: ks[0 ... t], values: vs[0 ... t], scale: scale)
                let mid = zip(states[t], SpeechDenseMath.linear(attnOut, weight: oW)).map(+)
                let mlpHidden = SpeechDenseMath.linear(mid, weight: fc1).map { SpeechDenseMath.silu($0) }
                let mlpOut = SpeechDenseMath.linear(mlpHidden, weight: fc2)
                next.append(zip(mid, mlpOut).map(+))
            }
            states = next
        }
        return states
    }

    func causalAttentionStep(
        q: [Float],
        keys: ArraySlice<[Float]>,
        values: ArraySlice<[Float]>,
        scale: Double
    ) -> [Float] {
        var logits: [Double] = []
        logits.reserveCapacity(keys.count)
        var maxLogit = -Double.infinity
        for k in keys {
            var dot = 0.0
            for i in 0 ..< min(q.count, k.count) {
                dot += Double(q[i]) * Double(k[i])
            }
            let s = dot * scale
            logits.append(s)
            maxLogit = max(maxLogit, s)
        }
        var expSum = 0.0
        let weights = logits.map { val -> Double in
            let w = exp(val - maxLogit)
            expSum += w
            return w
        }
        var out = Array(repeating: Double(0), count: q.count)
        for (w, v) in zip(weights, values) {
            let prob = w / max(expSum, 1e-12)
            for i in 0 ..< min(out.count, v.count) {
                out[i] += prob * Double(v[i])
            }
        }
        return out.map(Float.init)
    }
}

private extension MimiStrictCodec {
    func quantizeSplit(
        latents: [[Float]],
        branch: String,
        count: Int
    ) throws(BasaltError) -> (codes: [[Int32]], energies: [Double]) {
        let inProj = try requireWeight("quantizer.\(branch).input_proj.weight")
        var residuals = latents.map { SpeechDenseMath.linear($0, weight: inProj) }
        var energies: [Double] = [Self.meanEnergy(residuals)]
        var perFrame = Array(repeating: [Int32](), count: latents.count)
        for q in 0 ..< count {
            let cb = try requireWeight("quantizer.\(branch).codebooks.\(q).weight")
            for f in 0 ..< residuals.count {
                let (idx, vec) = Self.nearestCode(residuals[f], codebook: cb)
                perFrame[f].append(idx)
                for d in 0 ..< residuals[f].count {
                    residuals[f][d] -= vec[d]
                }
            }
            energies.append(Self.meanEnergy(residuals))
        }
        return (perFrame, energies)
    }

    func dequantizeSplit(codes: [Int32], branch: String) throws(BasaltError) -> [Float] {
        var sum = Array(repeating: Float(0), count: spec.codebookDim)
        for (q, code) in codes.enumerated() {
            let cb = try requireWeight("quantizer.\(branch).codebooks.\(q).weight")
            let vec = SpeechDenseMath.embeddingRow(cb, index: code)
            for d in 0 ..< min(sum.count, vec.count) {
                sum[d] += vec[d]
            }
        }
        let outProj = try requireWeight("quantizer.\(branch).output_proj.weight")
        return SpeechDenseMath.linear(sum, weight: outProj)
    }

    static func nearestCode(_ vector: [Float], codebook: SpeechTensor) -> (Int32, [Float]) {
        let rows = codebook.shape[0]
        let cols = codebook.shape[1]
        var bestIdx = 0
        var bestDist = Double.infinity
        for r in 0 ..< rows {
            let base = r * cols
            var dist = 0.0
            for c in 0 ..< min(cols, vector.count) {
                let diff = Double(vector[c]) - Double(codebook.values[base + c])
                dist += diff * diff
            }
            if dist < bestDist {
                bestDist = dist
                bestIdx = r
            }
        }
        let start = bestIdx * cols
        return (Int32(bestIdx), Array(codebook.values[start ..< (start + cols)]))
    }

    static func meanEnergy(_ vectors: [[Float]]) -> Double {
        guard !vectors.isEmpty else { return 0 }
        var total = 0.0
        for v in vectors {
            for x in v { total += Double(x) * Double(x) }
        }
        return total / Double(vectors.count)
    }
}
