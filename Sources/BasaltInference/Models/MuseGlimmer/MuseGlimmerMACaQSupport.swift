import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

package enum MuseGlimmerMACaQSupport {
    package static func canShareWHT(_ lhs: Linear, _ rhs: Linear) -> Bool {
        guard let a = lhs as? MACaQQuantizedLinear,
              let b = rhs as? MACaQQuantizedLinear
        else {
            return false
        }
        guard a.hadamardBlock == b.hadamardBlock,
              isValidHadamardBlock(a.hadamardBlock),
              a.training == b.training,
              a.activationMode == .fp16,
              b.activationMode == .fp16
        else {
            return false
        }
        guard let aIn = packedInputWidth(a),
              let bIn = packedInputWidth(b),
              aIn == bIn,
              aIn.isMultiple(of: a.hadamardBlock),
              a.preScale.shape == [aIn],
              b.preScale.shape == [bIn],
              a.preScale.dtype == b.preScale.dtype
        else {
            return false
        }
        return samePreScale(a.preScale, b.preScale)
    }

    package static func sharedWHTInput(_ x: MLXArray, like layer: Linear) -> MLXArray? {
        guard let macaq = layer as? MACaQQuantizedLinear,
              macaq.activationMode == .fp16,
              isValidHadamardBlock(macaq.hadamardBlock),
              let inWidth = packedInputWidth(macaq),
              inWidth.isMultiple(of: macaq.hadamardBlock),
              macaq.preScale.shape == [inWidth],
              x.ndim >= 1,
              x.dim(-1) == inWidth
        else {
            return nil
        }
        return macaq.training
            ? MACaQFusedKernels.differentiableBlockHadamard(x, scaleVector: macaq.preScale, blockSize: macaq.hadamardBlock)
            : MACaQFusedKernels.blockHadamard(x, scaleVector: macaq.preScale, blockSize: macaq.hadamardBlock, isInverse: false)
    }

    package static func projectSingle(_ x: MLXArray, using layer: Linear) -> MLXArray? {
        guard let macaq = layer as? MACaQQuantizedLinear,
              !macaq.training,
              let rotated = sharedWHTInput(x, like: macaq)
        else { return nil }
        return projectRotated(rotated, using: macaq)
    }

    package static func projectRotated(_ rotated: MLXArray, using layer: Linear) -> MLXArray {
        guard let macaq = layer as? MACaQQuantizedLinear else {
            return layer(rotated)
        }
        let inputDType = rotated.dtype
        if let levels = macaq.levels {
            let weights = LearnedLevelsWeights(
                codes: macaq.weight, scales: macaq.scales, biases: macaq.biases,
                levels: levels, groupSize: macaq.groupSize)
            let raw = LearnedLevelsMetal.matmul(
                rotated, weights: weights, training: macaq.training || !macaq.useLearnedLevelsKernel)
            return applyOutputPostProcess(raw, layer: macaq, inputDType: inputDType)
        }
        if let codebook = macaq.codebook {
            let weights = VectorCodebookWeights(
                codes: macaq.weight, scales: macaq.scales, codebook: codebook, groupSize: macaq.groupSize)
            let raw = VectorCodebookMetal.matmul(
                rotated, weights: weights, training: macaq.training || !macaq.useVectorCodebookKernel)
            return applyOutputPostProcess(raw, layer: macaq, inputDType: inputDType)
        }
        if !macaq.training, let raw = customKernelMatmul(rotated, layer: macaq) {
            return applyOutputPostProcess(raw, layer: macaq, inputDType: inputDType)
        }
        if macaq.globalScale == nil, let raw = macaq.prefillDequantizedMatmul(rotated) {
            return applyOutputPostProcess(raw, layer: macaq, inputDType: inputDType)
        }
        var raw = quantizedMM(
            rotated, macaq.weight, scales: macaq.scales, biases: macaq.biases,
            transpose: true, groupSize: macaq.groupSize, bits: macaq.bits, mode: macaq.mode)
        if let gs = macaq.globalScale {
            let factor = macaq.mode == .nvfp4 ? (gs.asType(.float32) / Float(448 * 6)) : gs.asType(.float32)
            raw = (raw.asType(.float32) * factor).asType(inputDType)
        }
        return applyOutputPostProcess(raw, layer: macaq, inputDType: inputDType)
    }
}

private extension MuseGlimmerMACaQSupport {
    static func isValidHadamardBlock(_ block: Int) -> Bool {
        block > 1 && (block & (block - 1)) == 0
    }

    static func packedInputWidth(_ layer: MACaQQuantizedLinear) -> Int? {
        guard layer.weight.ndim == 2, layer.bits > 0, (layer.weight.dim(1) * 32).isMultiple(of: layer.bits) else {
            return nil
        }
        let width = (layer.weight.dim(1) * 32) / layer.bits
        return width > 0 ? width : nil
    }

    static func samePreScale(_ lhs: MLXArray, _ rhs: MLXArray) -> Bool {
        if UInt(bitPattern: lhs.ctx.ctx) == UInt(bitPattern: rhs.ctx.ctx) {
            return true
        }
        let af = lhs.asType(.float32)
        let bf = rhs.asType(.float32)
        let eq = isFinite(af).all() .&& isFinite(bf).all() .&& (af .== bf).all()
        eval(eq)
        return eq.item(Bool.self)
    }

    static func customKernelMatmul(_ rotated: MLXArray, layer: MACaQQuantizedLinear) -> MLXArray? {
        guard layer.globalScale == nil, let biases = layer.biases else { return nil }
        if layer.mode == .affine,
           let parity = MuseGlimmerParityAffineKernel.matmulIfEligible(
               rotated, weight: layer.weight, scales: layer.scales, biases: biases,
               bits: layer.bits, groupSize: layer.groupSize) {
            return parity
        }
        if layer.useQ3Kernel, ThreeBitQMV.handlesSingleRow(rotated, scales: layer.scales, biases: biases) {
            return ThreeBitQMV.matmul(
                rotated, indices: nil, weight: layer.weight,
                scales: layer.scales, biases: biases, groupSize: layer.groupSize)
        }
        if layer.useSmallMKernel, SmallMQuantizedMatmul.handles(rotated, layer: layer) {
            return SmallMQuantizedMatmul.matmul(
                rotated, weight: layer.weight, scales: layer.scales,
                biases: biases, groupSize: layer.groupSize)
        }
        return nil
    }

    static func applyOutputPostProcess(
        _ raw: MLXArray,
        layer: MACaQQuantizedLinear,
        inputDType: DType
    ) -> MLXArray {
        let scaled = layer.rowScale.map { (raw.asType(.float32) * $0.asType(.float32)).asType(inputDType) } ?? raw
        return layer.bias.map { scaled + $0 } ?? scaled
    }
}

package enum MuseGlimmerSourceKind: Sendable {
    case safetensorsDense(DType)
    case safetensorsAffine(bits: Int, groupSize: Int)
    case ggufNative(entries: [String: GGUFNativeLoader.Entry])
    case ggufFile(header: GGUFHeaderInfo, fileSize: Int64)
}

package enum MuseGlimmerConversionGuard {
    static let maxConfigBytes = 16_777_216
    static let maxIndexBytes = 67_108_864
    static let maxSidecarBytes = 134_217_728
    static let maxSingleTensorBytes: Int64 = 8 << 30
    static let maxVocabSize = 2_000_000
    static let maxHiddenSize = 65_536
    static let maxIntermediateSize = 262_144
    static let maxHiddenLayers = 512
    static let maxHeads = 512
    static let maxHeadDim = 1_024
    static let admittedGGUFTypes: Set<GGMLType> = [.q8_0, .q4K, .q6K, .iq4XS]
    static let denseGGUFTypes: Set<GGMLType> = [.f32, .f16, .bf16]
    static let glimmerModelTypes: Set<String> = [
        MuseGlimmerTextModel.multimodalModelType,
        MuseGlimmerTextModel.modelType,
        "muse-glimmer",
    ]

    static func isGlimmerConfig(_ json: [String: Any]) -> Bool {
        if let root = (json["model_type"] as? String)?.lowercased(), glimmerModelTypes.contains(root) {
            return true
        }
        if let text = (json["text_config"] as? [String: Any])?["model_type"] as? String,
           glimmerModelTypes.contains(text.lowercased()) {
            return true
        }
        return false
    }

    static func validateConfigGeometry(
        data: Data,
        json: [String: Any],
        path: String
    ) throws(BasaltError) -> (MuseGlimmerTextConfiguration, Bool) {
        let textConfig: MuseGlimmerTextConfiguration
        do {
            textConfig = try MuseGlimmerTextConfiguration.decodeFlexible(from: data)
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid muse_glimmer config: \(error.localizedDescription)")
        }
        let hasVision = json["vision_config"] != nil && !(json["vision_config"] is NSNull)
        if hasVision {
            do {
                let vlm = try JSONDecoder.json5().decode(MuseGlimmerConfiguration.self, from: data)
                try vlm.visionConfiguration.validateMuseGlimmer()
                _ = try MuseGlimmerVisionMetadata.decodeFlexible(from: data)
            } catch let err as BasaltError {
                throw err
            } catch {
                throw .modelConfigurationInvalid(path: path, reason: "invalid muse_glimmer vision_config: \(error.localizedDescription)")
            }
        }
        return (textConfig, hasVision)
    }

    static func validateTextGeometryBounds(
        _ cfg: MuseGlimmerTextConfiguration,
        path: String
    ) throws(BasaltError) {
        guard cfg.vocabularySize <= maxVocabSize, cfg.hiddenSize <= maxHiddenSize,
              cfg.intermediateSize <= maxIntermediateSize, cfg.hiddenLayers <= maxHiddenLayers,
              cfg.attentionHeads <= maxHeads, cfg.kvHeads <= maxHeads,
              cfg.headDimensions >= 2, cfg.headDimensions <= maxHeadDim, cfg.headDimensions.isMultiple(of: 2)
        else {
            throw .modelConfigurationInvalid(path: path, reason: "muse_glimmer geometry exceeds admitted bounds")
        }
        guard cfg.qkScaleFactor.isFinite, cfg.qkScaleFactor > 0,
              cfg.outputMultiplier.isFinite, cfg.outputMultiplier > 0,
              cfg.finalLogitSoftcapping.isFinite, cfg.finalLogitSoftcapping >= 0,
              cfg.rmsNormEps.isFinite, cfg.rmsNormEps > 0,
              cfg.postNormEps.isFinite, cfg.postNormEps > 0
        else {
            throw .modelConfigurationInvalid(path: path, reason: "muse_glimmer metadata contains non-finite or non-positive scalars")
        }
        let products = [
            cfg.attentionHeads.multipliedReportingOverflow(by: cfg.headDimensions),
            cfg.kvHeads.multipliedReportingOverflow(by: cfg.headDimensions),
            cfg.hiddenSize.multipliedReportingOverflow(by: cfg.intermediateSize),
            cfg.vocabularySize.multipliedReportingOverflow(by: cfg.hiddenSize),
        ]
        guard products.allSatisfy({ !$0.overflow && $0.partialValue > 0 }) else {
            throw .modelConfigurationInvalid(path: path, reason: "muse_glimmer geometry product overflow")
        }
    }

    static func validateDeclaredByteSpan(
        _ entry: ModelInspector.Tensor,
        name: String,
        path: String
    ) throws(BasaltError) {
        let isScalarGlobalScale = entry.shape.isEmpty && name.hasSuffix(".global_scale")
        guard isScalarGlobalScale || ((1 ... 4).contains(entry.shape.count) && entry.shape.allSatisfy({ $0 > 0 })) else {
            throw .weightsCorrupted(path: path, reason: "invalid rank or shape \(entry.shape) on '\(name)'")
        }
        guard let elemBytes = safetensorsDTypeBytes(entry.dtype) else {
            throw .weightsCorrupted(path: path, reason: "unsupported dtype '\(entry.dtype)' on '\(name)'")
        }
        var count: Int64 = 1
        for dim in entry.shape {
            let (prod, ov) = count.multipliedReportingOverflow(by: Int64(dim))
            guard !ov else { throw .weightsCorrupted(path: path, reason: "dimension product overflow on '\(name)'") }
            count = prod
        }
        let (expectedBytes, byteOv) = count.multipliedReportingOverflow(by: Int64(elemBytes))
        guard !byteOv, expectedBytes <= maxSingleTensorBytes, Int64(entry.byteSpan) == expectedBytes else {
            throw .weightsCorrupted(path: path, reason: "declared byte size mismatch or cap exceeded on '\(name)'")
        }
    }

    private static func safetensorsDTypeBytes(_ dtype: String) -> Int? {
        switch dtype.uppercased() {
        case "U8", "I8", "BOOL", "F8_E4M3", "F8_E5M2": 1
        case "F16", "BF16", "I16", "U16": 2
        case "F32", "I32", "U32": 4
        case "F64", "I64", "U64": 8
        default: nil
        }
    }
}

extension MuseGlimmerConversionGuard {
    static func inspectGGUF(
        header: GGUFHeaderInfo,
        fileSize: Int64,
        path: String,
        textConfig: MuseGlimmerTextConfiguration
    ) throws(BasaltError) {
        let layout = GGUFMuseGlimmerLayout(prefix: "model.")
        var seenRaw: Set<String> = []
        var mappedShapes: [String: [Int]] = [:]
        for info in header.tensors {
            guard seenRaw.insert(info.name).inserted else {
                throw .weightsCorrupted(path: path, reason: "duplicate GGUF tensor '\(info.name)'")
            }
            guard let ggml = info.ggmlType,
                  admittedGGUFTypes.contains(ggml) || denseGGUFTypes.contains(ggml) else {
                throw .invalidRequestStructure(details: "convert(muse_glimmer): unsupported GGUF type \(info.rawType) on '\(info.name)'")
            }
            guard (1 ... 2).contains(info.dims.count), info.dims.allSatisfy({ $0 > 0 }) else {
                throw .weightsCorrupted(path: path, reason: "invalid GGUF rank/dims on '\(info.name)'")
            }
            guard let byteCount = validatedGGUFByteCount(dims: info.dims, offset: info.byteOffset, block: ggml.block, fileSize: fileSize),
                  byteCount <= maxSingleTensorBytes else {
                throw .weightsCorrupted(path: path, reason: "GGUF tensor '\(info.name)' exceeds file or size cap")
            }
            let tensor = GGUFTensor(name: info.name, type: ggml, dims: info.dims, offset: Int(clamping: info.byteOffset))
            guard let planned = layout.plan(tensor) else { continue }
            let targetShape = info.dims.count == 1 ? info.dims : Array(info.dims.reversed())
            guard mappedShapes[planned.target] == nil else {
                throw .weightsCorrupted(path: path, reason: "aliased GGUF tensor '\(info.name)' -> '\(planned.target)'")
            }
            mappedShapes[planned.target] = targetShape
        }
        for (reqKey, reqShape) in expectedTextTensorShapes(for: textConfig) {
            guard let actual = mappedShapes[reqKey] else {
                throw .weightsCorrupted(path: path, reason: "missing required GGUF tensor '\(reqKey)'")
            }
            guard actual == reqShape else {
                throw .weightsCorrupted(path: path, reason: "GGUF shape mismatch on '\(reqKey)': expected \(reqShape), got \(actual)")
            }
        }
    }

    private static func validatedGGUFByteCount(
        dims: [Int],
        offset: Int64,
        block: (elements: Int, bytes: Int),
        fileSize: Int64
    ) -> Int64? {
        guard !dims.isEmpty, offset >= 0, block.elements > 0, block.bytes > 0 else { return nil }
        var total: Int64 = 1
        for dim in dims {
            guard dim > 0 else { return nil }
            let (prod, ov) = total.multipliedReportingOverflow(by: Int64(dim))
            guard !ov else { return nil }
            total = prod
        }
        guard dims[0].isMultiple(of: block.elements), total % Int64(block.elements) == 0 else { return nil }
        let (byteCount, bytesOv) = (total / Int64(block.elements)).multipliedReportingOverflow(by: Int64(block.bytes))
        guard !bytesOv else { return nil }
        let (end, endOv) = offset.addingReportingOverflow(byteCount)
        guard !endOv, end <= fileSize else { return nil }
        return byteCount
    }

    static func expectedTextTensorShapes(for config: MuseGlimmerTextConfiguration) -> [String: [Int]] {
        let h = config.hiddenSize
        let qDim = config.attentionHeads * config.headDimensions
        let kvDim = config.kvHeads * config.headDimensions
        let inter = config.intermediateSize
        var out: [String: [Int]] = ["model.embed_tokens.weight": [config.vocabularySize, h], "model.norm.weight": [h]]
        if !config.tieWordEmbeddings { out["lm_head.weight"] = [config.vocabularySize, h] }
        for layer in 0 ..< config.hiddenLayers {
            let p = "model.layers.\(layer)."
            out[p + "input_layernorm.weight"] = [h]
            out[p + "post_attention_layernorm.weight"] = [h]
            out[p + "pre_feedforward_layernorm.weight"] = [h]
            out[p + "post_feedforward_layernorm.weight"] = [h]
            out[p + "self_attn.q_proj.weight"] = [qDim, h]
            out[p + "self_attn.k_proj.weight"] = [kvDim, h]
            out[p + "self_attn.v_proj.weight"] = [kvDim, h]
            out[p + "self_attn.gate_proj.weight"] = [qDim, h]
            out[p + "self_attn.o_proj.weight"] = [h, qDim]
            if config.attentionBias {
                out[p + "self_attn.q_proj.bias"] = [qDim]
                out[p + "self_attn.k_proj.bias"] = [kvDim]
                out[p + "self_attn.v_proj.bias"] = [kvDim]
                out[p + "self_attn.o_proj.bias"] = [h]
            }
            out[p + "mlp.gate_proj.weight"] = [inter, h]
            out[p + "mlp.up_proj.weight"] = [inter, h]
            out[p + "mlp.down_proj.weight"] = [h, inter]
        }
        return out
    }

    static func canonicalKey(_ rawKey: String) -> String {
        if rawKey.hasPrefix("language_model.model.") { return "model." + rawKey.dropFirst("language_model.model.".count) }
        if rawKey.hasPrefix("model.language_model.") { return "model." + rawKey.dropFirst("model.language_model.".count) }
        if rawKey.hasPrefix("language_model.lm_head.") { return "lm_head." + rawKey.dropFirst("language_model.lm_head.".count) }
        if rawKey.hasPrefix("model.lm_head.") { return "lm_head." + rawKey.dropFirst("model.lm_head.".count) }
        if rawKey.hasPrefix("model.vision_") || rawKey.hasPrefix("model.perception_emb_norm.") {
            return String(rawKey.dropFirst("model.".count))
        }
        return rawKey
    }

    static func isVisionKey(_ key: String) -> Bool {
        let canon = canonicalKey(key)
        return canon.hasPrefix("vision_tower.") || canon.hasPrefix("vision_adapter.")
            || canon.hasPrefix("vision_projection.") || canon == "vision_projection"
            || canon.hasPrefix("vision_model.") || canon.hasPrefix("perception_emb_norm.")
    }

    static func validateChildName(_ name: String, directoryPath: String) throws(BasaltError) {
        guard !name.isEmpty, !name.contains("\0"), !name.contains("/"), !name.contains("\\"),
              !name.hasPrefix("~"), name != ".", name != ".." else {
            throw .modelConfigurationInvalid(path: directoryPath, reason: "unsafe filename '\(name)'")
        }
    }
}

package enum MuseGlimmerSafetensorsInspector {
    package struct Inspection: Sendable {
        let kind: MuseGlimmerSourceKind
        let shards: [URL]
        let bytesBefore: Int64
    }

    static func inspect(
        in directory: URL,
        configData: Data,
        configJSON: [String: Any],
        textConfig: MuseGlimmerTextConfiguration
    ) throws(BasaltError) -> Inspection {
        let kind = try resolveSourceKind(configData: configData, configJSON: configJSON, path: directory.path)
        let shardNames = try resolveShardNames(in: directory)
        var resolvedShards: [URL] = []
        var totalBytes: Int64 = 0
        var seenRaw: Set<String> = []
        var canonical: [String: ModelInspector.Tensor] = [:]
        for name in shardNames {
            let shardURL = directory.appending(component: name)
            let (resolved, fileSize) = try openVerifiedShard(shardURL, under: directory)
            let header = try readHeader(at: resolved, fileSize: fileSize, displayPath: shardURL.path)
            resolvedShards.append(shardURL)
            totalBytes += fileSize
            for (key, entry) in header.tensors {
                guard seenRaw.insert(key).inserted else {
                    throw .weightsCorrupted(path: shardURL.path, reason: "duplicate tensor '\(key)' across shards")
                }
                let canon = MuseGlimmerConversionGuard.canonicalKey(key)
                guard canonical[canon] == nil else {
                    throw .weightsCorrupted(path: shardURL.path, reason: "aliased tensor '\(key)' duplicates '\(canon)'")
                }
                try MuseGlimmerConversionGuard.validateDeclaredByteSpan(entry, name: key, path: shardURL.path)
                canonical[canon] = entry
            }
        }
        let perLayer = (try? JSONDecoder.json5().decode(BaseConfiguration.self, from: configData))?.perLayerQuantization
        let input = GlimmerPackedInput(entries: canonical, kind: kind, perLayer: perLayer)
        try verifyRequiredTextTensors(input, textConfig: textConfig, path: directory.path)
        return Inspection(kind: kind, shards: resolvedShards, bytesBefore: totalBytes)
    }

    private static func resolveSourceKind(
        configData: Data,
        configJSON: [String: Any],
        path: String
    ) throws(BasaltError) -> MuseGlimmerSourceKind {
        let blocked = [
            "macaq_quantization", "flatquant_quantization", "lirquant_quantization", "qtip_quantization",
            "prism_hadamard", StaticW4A8NativeLoader.configKey, Tucker3DGaugeConfig.configKey, LAMQUniversalConverter.configKey,
        ]
        for key in blocked where configJSON[key] != nil {
            throw .invalidRequestStructure(details: "convert(muse_glimmer): unsupported source layout '\(key)'")
        }
        if configJSON["gguf_quantization"] != nil {
            guard let decoded = try? JSONDecoder().decode(GGUFNativeLoader.Configuration.self, from: configData),
                  let entries = decoded.ggufQuantization, !entries.isEmpty else {
                throw .modelConfigurationInvalid(path: path, reason: "malformed gguf_quantization metadata")
            }
            for (name, entry) in entries {
                guard let ggml = GGMLType(name: entry.type), MuseGlimmerConversionGuard.admittedGGUFTypes.contains(ggml) else {
                    throw .invalidRequestStructure(details: "convert(muse_glimmer): unsupported GGUF tensor type '\(entry.type)' on '\(name)'")
                }
            }
            return .ggufNative(entries: entries)
        }
        if let quant = (configJSON["quantization"] as? [String: Any]) ?? (configJSON["quantization_config"] as? [String: Any]) {
            let mode = ((quant["mode"] as? String) ?? "affine").lowercased()
            let bits = (quant["bits"] as? Int) ?? 0
            let group = (quant["group_size"] as? Int) ?? 0
            guard mode == "affine", [4, 6, 8].contains(bits), [32, 64, 128].contains(group) else {
                throw .invalidRequestStructure(details: "convert(muse_glimmer): unsupported source quantization mode=\(mode) bits=\(bits) group=\(group)")
            }
            return .safetensorsAffine(bits: bits, groupSize: group)
        }
        let dtype: DType = UniversalSourceReader.detectDenseDType(configJSON) == "dense:f16" ? .float16 : .bfloat16
        return .safetensorsDense(dtype)
    }

    private static func resolveShardNames(in directory: URL) throws(BasaltError) -> [String] {
        let indexURL = directory.appending(component: "model.safetensors.index.json")
        var idxStat = Darwin.stat()
        if Darwin.lstat(indexURL.path, &idxStat) == 0 {
            let data = try HubPathContainment.readContainedFile(
                indexURL, under: directory, maxBytes: MuseGlimmerConversionGuard.maxIndexBytes)
            guard let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  let weightMap = obj["weight_map"] as? [String: String], !weightMap.isEmpty else {
                throw .modelConfigurationInvalid(path: indexURL.path, reason: "invalid model.safetensors.index.json")
            }
            let names = Set(weightMap.values).sorted()
            for name in names { try MuseGlimmerConversionGuard.validateChildName(name, directoryPath: directory.path) }
            return names
        }
        let entries: [String]
        do { entries = try FileManager.default.contentsOfDirectory(atPath: directory.path) }
        catch { throw .modelNotFound(identifier: directory.path) }
        let shards = entries.filter { !$0.hasPrefix(".") && $0.hasSuffix(".safetensors") }.sorted()
        guard !shards.isEmpty else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "no .safetensors shards found")
        }
        for name in shards { try MuseGlimmerConversionGuard.validateChildName(name, directoryPath: directory.path) }
        return shards
    }

    private static func openVerifiedShard(_ shardURL: URL, under directory: URL) throws(BasaltError) -> (URL, Int64) {
        guard HubPathContainment.isContainedOrHubBlob(shardURL, under: directory),
              let resolved = HubPathContainment.canonicalPath(shardURL.path) else {
            throw .modelConfigurationInvalid(path: shardURL.path, reason: "shard escapes checkpoint snapshot directory")
        }
        let fd = try PosixIO.openRegularReadOnly(path: resolved, allowSymlinks: false)
        let fileSize = Int64(try fd.stat().st_size)
        fd.close()
        guard fileSize >= 8 else { throw .weightsCorrupted(path: shardURL.path, reason: "safetensors shard is empty or truncated") }
        return (URL(fileURLWithPath: resolved), fileSize)
    }

    private static func readHeader(at url: URL, fileSize: Int64, displayPath: String) throws(BasaltError) -> ModelInspector.SafetensorsHeader {
        switch ModelInspector.readSafetensors(at: url, fileSize: fileSize) {
        case .success(let header): return header
        case .failure(let problem): throw .weightsCorrupted(path: displayPath, reason: problem.message)
        }
    }

    private static func verifyRequiredTextTensors(
        _ input: GlimmerPackedInput, textConfig: MuseGlimmerTextConfiguration, path: String
    ) throws(BasaltError) {
        for (key, shape) in MuseGlimmerConversionGuard.expectedTextTensorShapes(for: textConfig) {
            guard input.matches(key, shape: shape) else {
                throw .weightsCorrupted(path: path, reason: "missing or invalid Glimmer tensor layout '\(key)' for \(shape)")
            }
        }
    }
}
