import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class LAMQTurbo4Linear: Linear, Quantized {
    public let groupSize: Int
    public let bits: Int
    public let mode: QuantizationMode = .affine
    private let rhtScale: Float

    @ParameterInfo(key: "scales") package var scales: MLXArray
    @ParameterInfo(key: "biases") package var biases: MLXArray
    @ParameterInfo(key: "signs") package var signs: MLXArray

    public override var shape: (Int, Int) {
        (scales.dim(0), scales.dim(1) * groupSize)
    }

    package init(qBytes: MLXArray, scales: MLXArray, signs: MLXArray, groupSize: Int = 128, bits: Int = 4) {
        let qU32 = MLX.contiguous(qBytes).view(dtype: .uint32)
        let scF16 = scales.asType(.float16)
        let biF16 = (MLXArray(Float16(-8.0)) * scF16).asType(.float16)
        let sgF32 = signs.asType(.float32).reshaped(-1)
        self.groupSize = groupSize
        self.bits = bits
        self.rhtScale = 1.0 / Float(groupSize).squareRoot()
        self._scales.wrappedValue = scF16
        self._biases.wrappedValue = biF16
        self._signs.wrappedValue = sgF32
        super.init(weight: qU32, bias: nil)
        eval(weight, self.scales, self.biases, self.signs)
        freeze()
        train(false)
    }

    override package func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard x.size > 0 else {
            return MLXArray.zeros(x.shape.dropLast() + [scales.dim(0)], dtype: x.dtype)
        }
        let origShape = x.shape
        let signed = (x.asType(.float32) * signs).reshaped(-1, groupSize)
        let rotated = hadamardTransform(signed, scale: rhtScale).reshaped(origShape).asType(.float16)
        return MLX.quantizedMM(
            rotated,
            weight,
            scales: scales,
            biases: biases,
            transpose: true,
            groupSize: groupSize,
            bits: bits,
            mode: .affine
        ).asType(x.dtype)
    }
}

private struct Turbo4InstallContext {
    let groupSize: Int
    let named: [String: Module]
    let weights: [String: MLXArray]
    var dense: [String: MLXArray] = [:]
    var modules: [(String, Module)] = []
}

package enum LAMQTurbo4NativeLoader {
    private static let logger = BasaltLogger(module: "LAMQTurbo4")

    package static func loadContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader = DefaultTokenizerLoader()
    ) async throws -> ModelContainer? {
        guard case .turbo4Packed1(let manifest) = try LAMQFormatDetector.detectFormat(in: directory) else {
            return nil
        }
        let weightsName = manifest.weightsFile ?? "weights.safetensors"
        let embedName = manifest.embedFile ?? "embed_tokens.safetensors"
        let weightsURL = try resolveContained(weightsName, in: directory)
        let embedURL = try resolveContained(embedName, in: directory)
        let (weights, _) = try loadArraysAndMetadata(url: weightsURL)
        let (embeds, _) = try loadArraysAndMetadata(url: embedURL)
        let (configData, config) = try loadQwen35Configuration(from: directory, untieHead: weights["lm_head.q"] != nil)
        let model = Qwen35Model(config)
        try installAll(into: model, manifest: manifest, weights: weights, embeds: embeds)
        eval(model)
        Memory.clearCache()
        logger.info("Loaded turbo4-packed-1 weights from \(directory.lastPathComponent)")
        return try await buildQwen35Container(directory: directory, configData: configData, model: model, tokenizerLoader: tokenizerLoader)
    }

    private static func resolveContained(_ filename: String, in directory: URL) throws(BasaltError) -> URL {
        let url = directory.appending(component: filename)
        guard FileManager.default.fileExists(atPath: url.path),
              HubPathContainment.isContainedOrHubBlob(url, under: directory)
        else {
            throw .weightsCorrupted(path: url.path, reason: "turbo4 artifact missing or outside bundle directory")
        }
        return url.resolvingSymlinksInPath()
    }

    package static func loadQwen35Configuration(
        from directory: URL,
        untieHead: Bool
    ) throws(BasaltError) -> (Data, Qwen35Configuration) {
        let configURL = directory.appending(component: "config.json")
        guard let raw = try? Data(contentsOf: configURL) else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "missing config.json")
        }
        var data = raw
        if untieHead,
           var json = (try? JSONSerialization.jsonObject(with: raw)) as? [String: Any] {
            json["tie_word_embeddings"] = false
            if var textConfig = json["text_config"] as? [String: Any] {
                textConfig["tie_word_embeddings"] = false
                json["text_config"] = textConfig
            }
            if let rewritten = try? JSONSerialization.data(withJSONObject: json) {
                data = rewritten
            }
        }
        do {
            let decoded = try JSONDecoder.json5().decode(Qwen35Configuration.self, from: data)
            return (data, decoded)
        } catch {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "invalid Qwen3.5 config: \(error.localizedDescription)")
        }
    }

    private static func installAll(
        into model: Qwen35Model,
        manifest: Turbo4PackedManifest,
        weights: [String: MLXArray],
        embeds: [String: MLXArray]
    ) throws(BasaltError) {
        let groupSize = manifest.groupSize ?? 128
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        var ctx = Turbo4InstallContext(groupSize: groupSize, named: named, weights: weights)

        let embedTensor = embeds["embed_tokens"] ?? embeds["model.embed_tokens.weight"]
        guard let embedTensor else {
            throw .weightsCorrupted(path: "embed_tokens", reason: "missing embed_tokens tensor in turbo4 pack")
        }
        ctx.dense["language_model.model.embed_tokens.weight"] = embedTensor
        ctx.dense["language_model.model.norm.weight"] = addOne(try requireTensor(weights, "final_norm_w"))

        let layerCount = manifest.numHiddenLayers ?? manifest.layers?.count ?? model.loraLayers.count
        for idx in 0 ..< layerCount {
            let isFA = manifest.layers?.first(where: { $0.idx == idx })?.isFA ?? (weights["L\(idx).q_norm_w"] != nil)
            try collectLayer(idx: idx, isFA: isFA, ctx: &ctx)
        }

        if let headQ = weights["lm_head.q"], let headS = weights["lm_head.s"], let headR = weights["rht.lm_head"] {
            ctx.modules.append(("language_model.lm_head", LAMQTurbo4Linear(qBytes: headQ, scales: headS, signs: headR, groupSize: groupSize)))
        }
        model.update(modules: ModuleChildren.unflattened(ctx.modules))
        model.invalidateCompiledTraces()
        do {
            try model.update(parameters: ModuleParameters.unflattened(ctx.dense), verify: .noUnusedKeys)
        } catch {
            throw .weightsCorrupted(path: "turbo4", reason: "parameter update failed: \(error.localizedDescription)")
        }
    }

    private static func collectLayer(idx: Int, isFA: Bool, ctx: inout Turbo4InstallContext) throws(BasaltError) {
        let lp = "language_model.model.layers.\(idx)"
        let w = ctx.weights
        ctx.dense["\(lp).input_layernorm.weight"] = addOne(try requireTensor(w, "L\(idx).in_norm_w"))
        ctx.dense["\(lp).post_attention_layernorm.weight"] = addOne(try requireTensor(w, "L\(idx).post_norm_w"))
        let attnInSigns = try requireTensor(w, "rht.L\(idx).attn_in")
        let attnOutSigns = try requireTensor(w, "rht.L\(idx).attn_out")
        if isFA {
            ctx.dense["\(lp).self_attn.q_norm.weight"] = addOne(try requireTensor(w, "L\(idx).q_norm_w"))
            ctx.dense["\(lp).self_attn.k_norm.weight"] = addOne(try requireTensor(w, "L\(idx).k_norm_w"))
            try sliceLinearGroup(
                q: try requireTensor(w, "L\(idx).W_qkv.q"), s: try requireTensor(w, "L\(idx).W_qkv.s"),
                signs: attnInSigns, paths: ["\(lp).self_attn.q_proj", "\(lp).self_attn.k_proj", "\(lp).self_attn.v_proj"],
                ctx: &ctx
            )
            ctx.modules.append((
                "\(lp).self_attn.o_proj",
                LAMQTurbo4Linear(qBytes: try requireTensor(w, "L\(idx).W_o.q"), scales: try requireTensor(w, "L\(idx).W_o.s"), signs: attnOutSigns, groupSize: ctx.groupSize)
            ))
        } else {
            let conv = try requireTensor(w, "L\(idx).conv1d_w").asType(.bfloat16)
            ctx.dense["\(lp).linear_attn.conv1d.weight"] = conv.ndim == 2 ? conv.expandedDimensions(axis: -1) : conv
            ctx.dense["\(lp).linear_attn.A_log"] = MLX.log(-(try requireTensor(w, "L\(idx).A_exp_neg")))
            ctx.dense["\(lp).linear_attn.dt_bias"] = try requireTensor(w, "L\(idx).dt_bias")
            ctx.dense["\(lp).linear_attn.norm.weight"] = try requireTensor(w, "L\(idx).dn_norm_w")
            try sliceLinearGroup(
                q: try requireTensor(w, "L\(idx).W_qkvzba.q"), s: try requireTensor(w, "L\(idx).W_qkvzba.s"),
                signs: attnInSigns, paths: ["\(lp).linear_attn.in_proj_qkv", "\(lp).linear_attn.in_proj_z", "\(lp).linear_attn.in_proj_b", "\(lp).linear_attn.in_proj_a"],
                ctx: &ctx
            )
            ctx.modules.append((
                "\(lp).linear_attn.out_proj",
                LAMQTurbo4Linear(qBytes: try requireTensor(w, "L\(idx).W_out.q"), scales: try requireTensor(w, "L\(idx).W_out.s"), signs: attnOutSigns, groupSize: ctx.groupSize)
            ))
        }
        try sliceLinearGroup(
            q: try requireTensor(w, "L\(idx).W_gate_up.q"), s: try requireTensor(w, "L\(idx).W_gate_up.s"),
            signs: try requireTensor(w, "rht.L\(idx).mlp_in"),
            paths: ["\(lp).mlp.gate_proj", "\(lp).mlp.up_proj"],
            ctx: &ctx
        )
        ctx.modules.append((
            "\(lp).mlp.down_proj",
            LAMQTurbo4Linear(qBytes: try requireTensor(w, "L\(idx).W_down.q"), scales: try requireTensor(w, "L\(idx).W_down.s"), signs: try requireTensor(w, "rht.L\(idx).mlp_down"), groupSize: ctx.groupSize)
        ))
    }

    private static func sliceLinearGroup(
        q: MLXArray,
        s: MLXArray,
        signs: MLXArray,
        paths: [String],
        ctx: inout Turbo4InstallContext
    ) throws(BasaltError) {
        var rowOffset = 0
        for path in paths {
            guard let linear = ctx.named[path] as? Linear else {
                throw .modelConfigurationInvalid(path: path, reason: "expected Linear module for turbo4 slice")
            }
            let outRows = linear.shape.0
            guard rowOffset + outRows <= q.dim(0), rowOffset + outRows <= s.dim(0) else {
                throw .weightsCorrupted(path: path, reason: "turbo4 fused tensor slice exceeds source rows")
            }
            let qSlice = q[rowOffset ..< (rowOffset + outRows), 0...]
            let sSlice = s[rowOffset ..< (rowOffset + outRows), 0...]
            ctx.modules.append((path, LAMQTurbo4Linear(qBytes: qSlice, scales: sSlice, signs: signs, groupSize: ctx.groupSize)))
            rowOffset += outRows
        }
        guard rowOffset == q.dim(0) else {
            throw .weightsCorrupted(path: paths.first ?? "turbo4", reason: "turbo4 fused row count \(q.dim(0)) != expected \(rowOffset)")
        }
    }

    private static func requireTensor(_ weights: [String: MLXArray], _ key: String) throws(BasaltError) -> MLXArray {
        guard let tensor = weights[key] else {
            throw .weightsCorrupted(path: key, reason: "missing tensor in turbo4 weights")
        }
        return tensor
    }

    private static func addOne(_ weight: MLXArray) -> MLXArray {
        weight + MLXArray(1, dtype: weight.dtype)
    }

    package static func buildQwen35Container(
        directory: URL,
        configData: Data,
        model: Qwen35Model,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer {
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
        let tokenizer = try await tokenizerLoader.load(from: directory)
        let modelConfig = Qwen35MoEUnfusedLoader.buildModelConfiguration(directory: directory, base: base, model: model)
        let processor = try await Qwen35MoEUnfusedLoader.buildProcessor(
            directory: directory, model: model, configuration: modelConfig, tokenizer: tokenizer)
        return ModelContainer(context: ModelContext(configuration: modelConfig, model: model, processor: processor, tokenizer: tokenizer))
    }
}
