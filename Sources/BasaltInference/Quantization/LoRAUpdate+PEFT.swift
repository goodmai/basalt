import BasaltCore
import Foundation
import MLX
import MLXLMCommon

struct LoRAUpdate {
    struct Pair {
        let a: MLXArray
        let b: MLXArray
        let m: MLXArray?
        let e: MLXArray?
        let moeConfig: MoELoRAConfig?

        init(a: MLXArray, b: MLXArray, m: MLXArray? = nil, e: MLXArray? = nil, moeConfig: MoELoRAConfig? = nil) {
            self.a = a
            self.b = b
            self.m = m
            self.e = e
            self.moeConfig = moeConfig
        }
    }

    let scale: Float
    let pairs: [String: Pair]
    let extras: [String: MLXArray]

    init(scale: Float, pairs: [String: Pair], extras: [String: MLXArray] = [:]) {
        self.scale = scale
        self.pairs = pairs
        self.extras = extras
    }

    init(directory: URL, keys: [String: URL], moeFuseMean: Bool = false) throws {
        if PEFTLoRAReader.isPEFT(directory) {
            self = try LoRAUpdate(peftDirectory: directory, keys: keys)
            return
        }
        let configURL = directory.appending(component: "adapter_config.json")
        let configData = try Data(contentsOf: configURL)
        let probed = MLXInferenceEngine.probeFineTuneType(directory)
        if probed == "adalora" {
            self = try LoRAUpdate(adaLoRAData: configData, directory: directory, keys: keys)
            return
        }
        if probed == "moe_lora" {
            guard moeFuseMean else {
                throw WeightConverter.Failure.refused(
                    "adapter '\(directory.lastPathComponent)' is a dynamic token-routed MoE-LoRA adapter and cannot be statically folded without collapsing routing; pass --moe-fuse-mean (or moe_fuse_mean: true) to fold the uniform mean expert delta"
                )
            }
            self = try LoRAUpdate(moeLoRAData: configData, directory: directory, keys: keys)
            return
        }
        self = try LoRAUpdate(mlxLoRAData: configData, directory: directory, keys: keys)
    }

    private init(mlxLoRAData: Data, directory: URL, keys: [String: URL]) throws {
        let configuration = try JSONDecoder().decode(LoRAConfiguration.self, from: mlxLoRAData)
        let arrays = try loadArrays(url: directory.appending(component: "adapters.safetensors"))
        let isDoRA = configuration.fineTuneType == .dora
        var pairs: [String: Pair] = [:]
        for (key, a) in arrays where key.hasSuffix(".lora_a") {
            let base = String(key.dropLast(".lora_a".count))
            guard let b = arrays[base + ".lora_b"], keys[base + ".weight"] != nil else {
                throw WeightConverter.Failure.malformed("adapter layer \(base) has no lora_b or is not in the model")
            }
            let mag = try Self.resolveMagnitude(in: arrays, base: base, isDoRA: isDoRA)
            pairs[base] = Pair(a: a, b: b, m: mag)
        }
        guard !pairs.isEmpty else { throw WeightConverter.Failure.malformed("\(directory.path) holds no lora_a/lora_b pairs") }
        if let orphanM = arrays.keys.first(where: { $0.hasSuffix(".m") && pairs[String($0.dropLast(2))] == nil }) {
            throw WeightConverter.Failure.malformed("adapter layer \(orphanM) has magnitude m without matching lora_a/lora_b")
        }
        self.scale = configuration.loraParameters.scale
        self.pairs = pairs
        self.extras = try Self.loadLongLoRAExtras(in: directory, modelKeys: keys)
    }

    private static func resolveMagnitude(in arrays: [String: MLXArray], base: String, isDoRA: Bool) throws -> MLXArray? {
        if isDoRA {
            guard let rawM = arrays[base + ".m"], let normM = PEFTLoRAReader.normalizedMagnitude(rawM) else {
                throw WeightConverter.Failure.malformed("DoRA adapter layer \(base) has missing or invalid magnitude m")
            }
            return normM
        }
        guard arrays[base + ".m"] == nil else {
            throw WeightConverter.Failure.malformed("adapter layer \(base) has magnitude m without fine_tune_type dora")
        }
        return nil
    }

    private init(adaLoRAData: Data, directory: URL, keys: [String: URL]) throws {
        let configuration = try JSONDecoder().decode(AdaLoRAAdapterConfiguration.self, from: adaLoRAData)
        let arrays = try loadArrays(url: directory.appending(component: "adapters.safetensors"))
        var pairs: [String: Pair] = [:]
        for (key, a) in arrays where key.hasSuffix(".lora_a") {
            let base = String(key.dropLast(".lora_a".count))
            guard let b = arrays[base + ".lora_b"], let e = arrays[base + ".lora_e"], keys[base + ".weight"] != nil else {
                throw WeightConverter.Failure.malformed("AdaLoRA layer \(base) is missing lora_b, lora_e, or matching base weight")
            }
            pairs[base] = Pair(a: a, b: b, e: e)
        }
        guard !pairs.isEmpty else { throw WeightConverter.Failure.malformed("\(directory.path) holds no AdaLoRA weights") }
        self.scale = configuration.adaloraParameters.scale
        self.pairs = pairs
        self.extras = try Self.loadLongLoRAExtras(in: directory, modelKeys: keys)
    }

    private init(moeLoRAData: Data, directory: URL, keys: [String: URL]) throws {
        let configuration = try JSONDecoder().decode(MoELoRAConfiguration.self, from: moeLoRAData)
        let cfg = configuration.moeParameters
        try cfg.validate(prefix: "moe_lora")
        let arrays = try loadArrays(url: directory.appending(component: "adapters.safetensors"))
        let expectedARows = cfg.sharedA ? 1 : cfg.numExperts
        var pairs: [String: Pair] = [:]
        for (key, b) in arrays where key.hasSuffix(".moe_b") {
            let base = String(key.dropLast(".moe_b".count))
            guard let a = arrays[base + ".moe_a"], keys[base + ".weight"] != nil else {
                throw WeightConverter.Failure.malformed("MoE-LoRA layer \(base) is missing moe_a or matching base weight")
            }
            guard a.ndim == 3, b.ndim == 3, a.dim(0) == expectedARows, b.dim(0) == cfg.numExperts, a.dim(2) == b.dim(1) else {
                throw WeightConverter.Failure.malformed("MoE-LoRA \(base): incompatible moe_a \(a.shape) and moe_b \(b.shape)")
            }
            pairs[base] = Pair(a: a, b: b, moeConfig: cfg)
        }
        for key in arrays.keys where key.hasSuffix(".moe_a") {
            let base = String(key.dropLast(".moe_a".count))
            guard pairs[base] != nil else {
                throw WeightConverter.Failure.malformed("MoE-LoRA layer \(base) has moe_a without matching moe_b")
            }
        }
        guard !pairs.isEmpty else { throw WeightConverter.Failure.malformed("\(directory.path) holds no MoE-LoRA weights") }
        self.scale = 1.0
        self.pairs = pairs
        self.extras = try Self.loadLongLoRAExtras(in: directory, modelKeys: keys)
    }

    static func merged(_ weight: MLXArray, _ pair: Pair, scale: Float, layer: String) throws -> MLXArray {
        if let moeConfig = pair.moeConfig {
            let denseDelta = MoELoRAMath.materializeMeanDelta(loraA: pair.a, loraB: pair.b, config: moeConfig)
            guard denseDelta.shape == weight.shape else {
                throw WeightConverter.Failure.malformed("adapter \(layer): update \(denseDelta.shape) does not fit weight \(weight.shape)")
            }
            return (weight.asType(.float32) + MLXArray(scale) * denseDelta.asType(.float32)).asType(weight.dtype)
        }
        let a = pair.a.asType(.float32)
        let b = pair.b.asType(.float32)
        let delta: MLXArray
        if let e = pair.e {
            let e32 = e.asType(.float32)
            guard a.ndim == 2, b.ndim == 2, e32.ndim == 1, a.dim(1) == e32.dim(0), b.dim(0) == e32.dim(0) else {
                throw WeightConverter.Failure.malformed("AdaLoRA \(layer): incompatible triplet shapes \(a.shape), \(e32.shape), \(b.shape)")
            }
            delta = matmul(a * e32.reshaped([1, -1]), b).T
        } else {
            delta = a.ndim == 3 ? matmul(b, a) : matmul(a, b).T
        }
        guard delta.shape == weight.shape else {
            throw WeightConverter.Failure.malformed("adapter \(layer): update \(delta.shape) does not fit weight \(weight.shape)")
        }
        let adapted = weight.asType(.float32) + scale * delta
        guard let m = pair.m else {
            return adapted.asType(weight.dtype)
        }
        let m32 = m.asType(.float32)
        guard adapted.ndim == 2, m32.ndim == 1, m32.dim(0) == adapted.dim(0) else {
            throw WeightConverter.Failure.malformed("DoRA \(layer): magnitude \(m32.shape) does not fit weight \(adapted.shape)")
        }
        let denom = MLX.maximum(MLXLinalg.norm(adapted, axis: 1), MLXArray(Float(1e-8)))
        return (adapted * (m32 / denom).reshaped([-1, 1])).asType(weight.dtype)
    }
}

extension LoRAUpdate {
    init(peftDirectory directory: URL, keys: [String: URL]) throws {
        let configuration = try Self.loadPEFTConfig(at: directory)
        if let refusal = configuration.refusal {
            throw WeightConverter.Failure.malformed(refusal)
        }
        let raw = try Self.loadPEFTWeights(at: directory)
        let resolved = try Self.collectPEFTPairs(raw: raw, dora: configuration.dora, keys: keys, directory: directory)
        self.scale = configuration.scale
        self.pairs = resolved
        self.extras = try Self.loadLongLoRAExtras(in: directory, modelKeys: keys)
    }

    private static func loadPEFTConfig(at directory: URL) throws -> PEFTLoRAConfiguration {
        let configURL = directory.appending(component: "adapter_config.json")
        do {
            return try JSONDecoder().decode(PEFTLoRAConfiguration.self, from: Data(contentsOf: configURL))
        } catch {
            throw WeightConverter.Failure.malformed("adapter_config.json is not a PEFT LoRA config: \(error.localizedDescription)")
        }
    }

    private static func loadPEFTWeights(at directory: URL) throws -> [String: MLXArray] {
        do {
            return try loadArrays(url: directory.appending(component: PEFTLoRAReader.weightsFile))
        } catch {
            throw WeightConverter.Failure.malformed("\(PEFTLoRAReader.weightsFile) is unreadable: \(error.localizedDescription)")
        }
    }

    private static func collectPEFTPairs(
        raw: [String: MLXArray],
        dora: Bool,
        keys: [String: URL],
        directory: URL
    ) throws -> [String: Pair] {
        var aByLayer: [String: MLXArray] = [:]
        var bByLayer: [String: MLXArray] = [:]
        var mByLayer: [String: MLXArray] = [:]
        for (key, tensor) in raw {
            guard let parsed = PEFTLoRAReader.parseWeightKey(key) else {
                throw WeightConverter.Failure.malformed("\(key) is not a lora_A, lora_B, or lora_magnitude_vector weight")
            }
            if parsed.kind == .doraMagnitude && !dora {
                throw WeightConverter.Failure.malformed("\(key) requires use_dora: true")
            }
            guard let matched = matchedWeightBase(parsed.peftPath, in: keys) else {
                throw WeightConverter.Failure.malformed("\(key) belongs to no linear weight in the source model")
            }
            switch parsed.kind {
            case .loraA:
                aByLayer[matched] = tensor.transposed()
            case .loraB:
                bByLayer[matched] = tensor.transposed()
            case .doraMagnitude:
                guard let normalized = PEFTLoRAReader.normalizedMagnitude(tensor) else {
                    throw WeightConverter.Failure.malformed("PEFT DoRA magnitude \(key) has unsupported shape \(tensor.shape)")
                }
                mByLayer[matched] = normalized
            }
        }
        return try buildPEFTPairs(aByLayer: aByLayer, bByLayer: bByLayer, mByLayer: mByLayer, dora: dora, directory: directory)
    }

    private static func buildPEFTPairs(
        aByLayer: [String: MLXArray],
        bByLayer: [String: MLXArray],
        mByLayer: [String: MLXArray],
        dora: Bool,
        directory: URL
    ) throws -> [String: Pair] {
        let allLayers = Set(aByLayer.keys).union(bByLayer.keys).union(mByLayer.keys)
        guard !allLayers.isEmpty else {
            throw WeightConverter.Failure.malformed("\(directory.path) holds no PEFT lora_A/lora_B pairs")
        }
        var resolved: [String: Pair] = [:]
        for layer in allLayers {
            guard let a = aByLayer[layer], let b = bByLayer[layer] else {
                throw WeightConverter.Failure.malformed("PEFT adapter layer \(layer) has only one of lora_A and lora_B")
            }
            if dora && mByLayer[layer] == nil {
                throw WeightConverter.Failure.malformed("PEFT DoRA layer \(layer) is missing lora_magnitude_vector")
            }
            resolved[layer] = Pair(a: a, b: b, m: dora ? mByLayer[layer] : nil)
        }
        return resolved
    }

    static func matchedWeightBase(_ peftPath: String, in keys: [String: URL]) -> String? {
        PEFTLoRAReader.prefixRewrites.lazy.compactMap { rewrite -> String? in
            guard peftPath.hasPrefix(rewrite.from) else { return nil }
            let candidate = rewrite.to + peftPath.dropFirst(rewrite.from.count)
            return keys[candidate + ".weight"] == nil ? nil : candidate
        }.first
    }
}
