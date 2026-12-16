import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package struct Turbo4ProjectionSpec: Sendable, Equatable {
    package let groupSize: Int
    package let bits: Int
    package let sliceCount: Int
    package let activationDType: DType?

    package init(groupSize: Int = 128, bits: Int = 4, sliceCount: Int = 1, activationDType: DType? = nil) {
        self.groupSize = groupSize
        self.bits = bits
        self.sliceCount = max(1, sliceCount)
        self.activationDType = activationDType
    }
}

package final class SharedTurbo4InputProjection {
    package let groupSize: Int
    package let bits: Int
    package let weight: MLXArray
    package let scales: MLXArray
    package let biases: MLXArray
    package let signs: MLXArray
    package let sliceCount: Int

    private weak var lastInput: MLXArray?
    private var cachedOutput: MLXArray?
    private var activeSliceMask: Int
    private var unconsumedMask = 0

    package var hasCachedOutput: Bool { cachedOutput != nil }

    package static func rotateInput(_ x: MLXArray, signs: MLXArray, groupSize: Int) -> MLXArray {
        let signed = (x * signs).reshaped(-1, groupSize)
        return hadamardTransform(signed, scale: 1.0).reshaped(x.shape)
    }

    package init(
        qBytes: MLXArray,
        scales: MLXArray,
        signs: MLXArray,
        spec: Turbo4ProjectionSpec = .init()
    ) {
        precondition(
            qBytes.ndim == 2 && qBytes.dim(1).isMultiple(of: 4),
            "LAMQTurbo4Linear invalid packed weight shape \(qBytes.shape)"
        )
        precondition(
            scales.ndim == 2 && scales.dim(0) == qBytes.dim(0) && scales.dim(1) * spec.groupSize == qBytes.dim(1) * 2,
            "LAMQTurbo4Linear scales \(scales.shape) incompatible with weights \(qBytes.shape) and groupSize \(spec.groupSize)"
        )
        let dtype = Self.resolvedDType(spec.activationDType ?? scales.dtype)
        let qU32 = MLX.contiguous(qBytes).view(dtype: .uint32)
        let sc = scales.dtype == dtype ? scales : scales.asType(dtype)
        let bi = (MLXArray(Float(-8.0)).asType(dtype) * sc).asType(dtype)
        let rhtScale = 1.0 / Float(spec.groupSize).squareRoot()
        let sg = (signs.asType(.float32).reshaped(-1) * MLXArray(rhtScale)).asType(dtype)
        self.groupSize = spec.groupSize
        self.bits = spec.bits
        self.weight = qU32
        self.scales = sc
        self.biases = bi
        self.signs = sg
        self.sliceCount = spec.sliceCount
        self.activeSliceMask = (spec.sliceCount > 1 && spec.sliceCount <= 30) ? ((1 << spec.sliceCount) - 1) : 0
        eval(self.weight, self.scales, self.biases, self.signs)
    }

    package func invalidate() {
        lastInput = nil
        cachedOutput = nil
        unconsumedMask = 0
    }

    package func deactivate(sliceIndex: Int) {
        if sliceIndex >= 0 && sliceIndex < 30 {
            activeSliceMask &= ~(1 << sliceIndex)
        }
        invalidate()
    }

    package func project(x: MLXArray, sliceIndex: Int, rowOffset: Int, outRows: Int) -> MLXArray {
        let fullOut: MLXArray
        if let cached = cachedOutput, lastInput === x {
            fullOut = cached
            unconsumedMask &= ~(1 << sliceIndex)
            if unconsumedMask == 0 {
                invalidate()
            }
        } else {
            let targetDType = scales.dtype
            let xNative = x.dtype == targetDType ? x : x.asType(targetDType)
            let signed = (xNative * signs).reshaped(-1, groupSize)
            let rotated = hadamardTransform(signed, scale: 1.0).reshaped(x.shape)
            fullOut = MLX.quantizedMM(
                rotated, weight, scales: scales, biases: biases,
                transpose: true, groupSize: groupSize, bits: bits, mode: .affine
            )
            let eligibleMask = (sliceIndex >= 0 && sliceIndex < sliceCount) ? (activeSliceMask & ~(1 << sliceIndex)) : 0
            if eligibleMask != 0 {
                lastInput = x
                cachedOutput = fullOut
                unconsumedMask = eligibleMask
            } else {
                invalidate()
            }
        }
        let sliced = sliceCount == 1 ? fullOut : fullOut[.ellipsis, rowOffset ..< (rowOffset + outRows)]
        return sliced.dtype == x.dtype ? sliced : sliced.asType(x.dtype)
    }

    private static func resolvedDType(_ dtype: DType) -> DType {
        (dtype == .bfloat16 || dtype == .float16) ? dtype : .float16
    }
}

package final class LAMQTurbo4Linear: Linear, Quantized {
    public let groupSize: Int
    public let bits: Int
    public let mode: QuantizationMode = .affine
    private let shared: SharedTurbo4InputProjection
    private let sliceIndex: Int
    private let rowOffset: Int
    private let outRows: Int
    private let inCols: Int
    private var hasLocalOverride = false

    @ParameterInfo(key: "scales") package var scales: MLXArray
    @ParameterInfo(key: "biases") package var biases: MLXArray
    @ParameterInfo(key: "signs") package var signs: MLXArray

    public override var shape: (Int, Int) {
        (outRows, inCols)
    }

    package convenience init(
        qBytes: MLXArray,
        scales: MLXArray,
        signs: MLXArray,
        groupSize: Int = 128,
        bits: Int = 4,
        activationDType: DType? = nil
    ) {
        let proj = SharedTurbo4InputProjection(
            qBytes: qBytes, scales: scales, signs: signs,
            spec: Turbo4ProjectionSpec(groupSize: groupSize, bits: bits, sliceCount: 1, activationDType: activationDType)
        )
        self.init(
            shared: proj,
            sliceIndex: 0,
            rowOffset: 0,
            outRows: proj.scales.dim(0),
            inCols: proj.scales.dim(1) * groupSize
        )
    }

    package init(
        shared: SharedTurbo4InputProjection,
        sliceIndex: Int,
        rowOffset: Int,
        outRows: Int,
        inCols: Int
    ) {
        self.groupSize = shared.groupSize
        self.bits = shared.bits
        self.shared = shared
        self.sliceIndex = sliceIndex
        self.rowOffset = rowOffset
        self.outRows = outRows
        self.inCols = inCols
        let wSlice = shared.sliceCount == 1 ? shared.weight : shared.weight[rowOffset ..< (rowOffset + outRows), 0...]
        let sSlice = shared.sliceCount == 1 ? shared.scales : shared.scales[rowOffset ..< (rowOffset + outRows), 0...]
        let bSlice = shared.sliceCount == 1 ? shared.biases : shared.biases[rowOffset ..< (rowOffset + outRows), 0...]
        self._scales.wrappedValue = sSlice
        self._biases.wrappedValue = bSlice
        self._signs.wrappedValue = shared.sliceCount == 1
            ? shared.signs
            : shared.signs + MLXArray(Float(0), dtype: shared.signs.dtype)
        super.init(weight: wSlice, bias: nil)
        freeze()
        train(false)
    }

    @discardableResult
    override package func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        hasLocalOverride = true
        shared.deactivate(sliceIndex: sliceIndex)
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    override package func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard x.size > 0 else {
            return MLXArray.zeros(x.shape.dropLast() + [outRows], dtype: x.dtype)
        }
        if hasLocalOverride {
            let targetDType = scales.dtype
            let xNative = x.dtype == targetDType ? x : x.asType(targetDType)
            let rotated = SharedTurbo4InputProjection.rotateInput(xNative, signs: signs, groupSize: groupSize)
            let out = MLX.quantizedMM(
                rotated, weight, scales: scales, biases: biases,
                transpose: true, groupSize: groupSize, bits: bits, mode: .affine
            )
            return out.dtype == x.dtype ? out : out.asType(x.dtype)
        }
        return shared.project(x: x, sliceIndex: sliceIndex, rowOffset: rowOffset, outRows: outRows)
    }
}

private struct Turbo4InstallContext {
    let groupSize: Int
    let activationDType: DType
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
        return url
    }

    package static func loadQwen35Configuration(
        from directory: URL,
        untieHead: Bool
    ) throws(BasaltError) -> (Data, Qwen35Configuration) {
        let configURL = directory.appending(component: "config.json")
        guard let raw = try? HubPathContainment.readContainedFile(configURL, under: directory) else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "missing or escaped config.json")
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
        let embedTensor = embeds["embed_tokens"] ?? embeds["model.embed_tokens.weight"]
        guard let embedTensor else {
            throw .weightsCorrupted(path: "embed_tokens", reason: "missing embed_tokens tensor in turbo4 pack")
        }
        let actDType: DType = embedTensor.dtype == .bfloat16 ? .bfloat16 : .float16
        var ctx = Turbo4InstallContext(groupSize: groupSize, activationDType: actDType, named: named, weights: weights)

        ctx.dense["language_model.model.embed_tokens.weight"] = embedTensor
        ctx.dense["language_model.model.norm.weight"] = addOne(try requireTensor(weights, "final_norm_w"))

        let layerCount = manifest.numHiddenLayers ?? manifest.layers?.count ?? model.loraLayers.count
        for idx in 0 ..< layerCount {
            let isFA = manifest.layers?.first(where: { $0.idx == idx })?.isFA ?? (weights["L\(idx).q_norm_w"] != nil)
            try collectLayer(idx: idx, isFA: isFA, ctx: &ctx)
        }

        if let headQ = weights["lm_head.q"], let headS = weights["lm_head.s"], let headR = weights["rht.lm_head"] {
            ctx.modules.append((
                "language_model.lm_head",
                LAMQTurbo4Linear(qBytes: headQ, scales: headS, signs: headR, groupSize: groupSize, activationDType: actDType)
            ))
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
                LAMQTurbo4Linear(
                    qBytes: try requireTensor(w, "L\(idx).W_o.q"), scales: try requireTensor(w, "L\(idx).W_o.s"),
                    signs: attnOutSigns, groupSize: ctx.groupSize, activationDType: ctx.activationDType)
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
                LAMQTurbo4Linear(
                    qBytes: try requireTensor(w, "L\(idx).W_out.q"), scales: try requireTensor(w, "L\(idx).W_out.s"),
                    signs: attnOutSigns, groupSize: ctx.groupSize, activationDType: ctx.activationDType)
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
            LAMQTurbo4Linear(
                qBytes: try requireTensor(w, "L\(idx).W_down.q"), scales: try requireTensor(w, "L\(idx).W_down.s"),
                signs: try requireTensor(w, "rht.L\(idx).mlp_down"), groupSize: ctx.groupSize, activationDType: ctx.activationDType)
        ))
    }

    private static func sliceLinearGroup(
        q: MLXArray,
        s: MLXArray,
        signs: MLXArray,
        paths: [String],
        ctx: inout Turbo4InstallContext
    ) throws(BasaltError) {
        var rowOffsets: [(path: String, offset: Int, rows: Int, inCols: Int)] = []
        rowOffsets.reserveCapacity(paths.count)
        var rowOffset = 0
        for path in paths {
            guard let linear = ctx.named[path] as? Linear else {
                throw .modelConfigurationInvalid(path: path, reason: "expected Linear module for turbo4 slice")
            }
            let outRows = linear.shape.0
            let inCols = linear.shape.1
            guard rowOffset + outRows <= q.dim(0), rowOffset + outRows <= s.dim(0) else {
                throw .weightsCorrupted(path: path, reason: "turbo4 fused tensor slice exceeds source rows")
            }
            rowOffsets.append((path, rowOffset, outRows, inCols))
            rowOffset += outRows
        }
        guard rowOffset == q.dim(0) else {
            throw .weightsCorrupted(path: paths.first ?? "turbo4", reason: "turbo4 fused row count \(q.dim(0)) != expected \(rowOffset)")
        }
        let shared = SharedTurbo4InputProjection(
            qBytes: q, scales: s, signs: signs,
            spec: Turbo4ProjectionSpec(groupSize: ctx.groupSize, bits: 4, sliceCount: paths.count, activationDType: ctx.activationDType)
        )
        for (idx, item) in rowOffsets.enumerated() {
            let slice = LAMQTurbo4Linear(
                shared: shared,
                sliceIndex: idx,
                rowOffset: item.offset,
                outRows: item.rows,
                inCols: item.inCols
            )
            ctx.modules.append((item.path, slice))
        }
    }
}

extension LAMQTurbo4NativeLoader {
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
