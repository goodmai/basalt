import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

extension UniversalModelConverter {
    static func preflightAndConvertGlimmerIfApplicable(
        request: ModelConversionRequest,
        sourceURL: URL,
        outputURL: URL,
        cacheRoot: URL,
        onProgress: @escaping @Sendable (BasaltCore::ModelConversionProgress) -> Void
    ) async throws -> BasaltCore::ModelConversionResult? {
        guard let detected = try GlimmerConversionGate.detect(sourceURL: sourceURL) else {
            if request.textOnly {
                throw BasaltError.invalidRequestStructure(
                    details: "convert: --text-only is currently supported for muse_glimmer checkpoints only")
            }
            return nil
        }
        let plan = try GlimmerConversionGate.admit(request: request, detected: detected, outputURL: outputURL)
        let teacher = try request.pvTeacher.map { try resolveDirectory($0, cacheRoot: cacheRoot) } ?? sourceURL
        if request.pvTune, request.target.supportsPVTune,
           let estimatedStudent = detected.estimatedTextBytes(target: request.target), estimatedStudent > 0 {
            let teacherBytes = teacher == sourceURL
                ? UInt64(max(0, plan.bytesBefore))
                : PVTuneMemoryGuard.checkpointWeightBytes(at: teacher)
            try PVTuneMemoryGuard.enforce(
                teacherWeightBytes: teacherBytes,
                studentWeightBytes: UInt64(estimatedStudent))
        }
        return try await executePackagedConversion(request: request, outputURL: outputURL) { effectiveOut in
            let inner = try await GlimmerConversionPipeline.execute(
                plan: plan, outputURL: effectiveOut, teacher: teacher, onProgress: onProgress)
            return try finalizePackagedOutputIfNeeded(
                stagedDir: effectiveOut, sourceURL: plan.sidecarDirectory, to: outputURL,
                request: request, innerResult: inner, onProgress: onProgress)
        }
    }
}

private enum GlimmerConversionPipeline {
    static let maxShardBytes = 1 << 30

    static func execute(
        plan: GlimmerConversionGate.AdmittedPlan,
        outputURL: URL,
        teacher: URL,
        onProgress: @escaping @Sendable (BasaltCore::ModelConversionProgress) -> Void
    ) async throws -> BasaltCore::ModelConversionResult {
        onProgress(.init(phase: "decoding", completed: 1, total: 4, message: "Validating and reading Muse Glimmer tensors"))
        let emitVLM = plan.isSourceVLM && !plan.textOnly
        let saveDType: DType = if case .safetensorsDense(let dt) = plan.sourceKind { dt } else {
            plan.geometry.prefersFP16 ? .float16 : .bfloat16
        }
        let stagingDir = try GlimmerConfigBuilder.createPrivateStagingDirectory(nextTo: outputURL)
        var published = false
        defer { if !published { try? FileManager.default.removeItem(at: stagingDir) } }
        onProgress(.init(phase: "quantizing", completed: 2, total: 4, message: "Encoding Muse Glimmer to \(plan.request.target.specString)"))
        let (shards, encodedBytes, manifest) = try autoreleasepool {
            try writeTargetShards(
                plan: plan, emitVLM: emitVLM, saveDType: saveDType, stagingDir: stagingDir)
        }
        MLX.Memory.clearCache()
        let configData = try GlimmerConfigBuilder.buildOutputConfig(
            plan: plan, emitVLM: emitVLM, manifest: manifest, saveDType: saveDType)
        try PosixIO.writeAtomic(data: configData, to: stagingDir.appending(component: "config.json"), mode: 0o600)
        try GlimmerConfigBuilder.copySidecars(from: plan.sidecarDirectory, to: stagingDir, textOnly: !emitVLM)
        let post = try await UniversalModelConverter.applyPostRefinements(
            request: plan.request, outputURL: stagingDir, teacherURL: teacher, onProgress: onProgress)
        guard (!plan.request.pvTune || post.pv != nil), (!plan.request.qatRefine || post.qat != nil) else {
            throw BasaltError.invalidRequestStructure(details: "convert(muse_glimmer): requested refinement did not run")
        }
        let measured = UniversalSourceReader.directoryWeightBytes(stagingDir)
        let bytesAfter = measured > 0 ? measured : encodedBytes
        try Task.checkCancellation()
        try GlimmerConfigBuilder.publishStaging(stagingDir, to: outputURL)
        published = true
        onProgress(.init(phase: "writing", completed: 4, total: 4, message: "Finished \(plan.request.outputId)"))
        var result = BasaltCore::ModelConversionResult(
            outputId: plan.request.outputId, bytesBefore: plan.bytesBefore, bytesAfter: bytesAfter, shards: shards, pvTune: post.pv)
        result.qat = post.qat
        return result
    }

    private static func emitGGUFGroups(plan: GlimmerConversionGate.AdmittedPlan, emit: ([String: MLXArray]) throws -> Void) throws {
        let file = try GGUFFile(url: plan.resolvedSourceURL)
        let layout = GGUFMuseGlimmerLayout(
            attentionHeads: plan.geometry.attentionHeads, kvHeads: plan.geometry.kvHeads,
            headDim: plan.geometry.headDimensions, qkScaleFactor: plan.geometry.qkScale)
        try GGUFImporter(file: file, layout: layout).validateMuseGlimmerTensors(layout: layout)
        var inputs: [String: (GGUFTensor, GGUFTensorPlan)] = [:]
        for tensor in file.tensors {
            guard let planned = layout.plan(tensor) else { continue }
            inputs[planned.target] = (tensor, planned)
        }
        try GlimmerProjectionGroups.forEach(keys: Array(inputs.keys), decode: { key in
            guard let (tensor, planned) = inputs[key] else {
                throw BasaltError.weightsCorrupted(path: file.url.path, reason: "missing GGUF tensor '\(key)'")
            }
            var array = decodeGGUFTensor(file: file, tensor: tensor, planned: planned, geometry: plan.geometry)
            if planned.transform == .subtractOne { array = array - Float(1) }
            try assertFinite(array, name: key, path: file.url.path)
            return array
        }, emit: emit)
    }

    private static func decodeGGUFTensor(
        file: GGUFFile, tensor: GGUFTensor, planned: GGUFTensorPlan, geometry: GlimmerConversionGate.TextGeometry
    ) -> MLXArray {
        let qkInfo = qkPermutationInfo(for: planned.target, geometry: geometry)
        if tensor.dims.count == 2, tensor.type.block.elements > 1 {
            let rows = tensor.count / tensor.rowLength
            var packed = MLXArray([UInt8](file.payload(tensor)), [rows, tensor.byteCount / rows])
            if let qkInfo { packed = GGUFGlimmerRowPermutation.inverseInterleavedQKRows(packed, heads: qkInfo.heads, headDim: qkInfo.headDim) }
            return GGUFKernels.dequantize(packed, type: tensor.type, columns: tensor.rowLength, dtype: .float32)
        }
        let shape = tensor.dims.count == 1 ? [tensor.count] : Array(tensor.dims.reversed())
        var dense = MLXArray(file.floats(tensor), shape)
        if let qkInfo { dense = GGUFGlimmerRowPermutation.inverseInterleavedQKRows(dense, heads: qkInfo.heads, headDim: qkInfo.headDim) }
        return dense
    }

    private static func qkPermutationInfo(for key: String, geometry: GlimmerConversionGate.TextGeometry) -> (heads: Int, headDim: Int)? {
        let isQ = key.hasSuffix(".self_attn.q_proj.weight")
        let isK = key.hasSuffix(".self_attn.k_proj.weight")
        guard isQ || isK else { return nil }
        let parts = key.split(separator: ".")
        guard let idx = parts.firstIndex(of: "layers"), idx + 1 < parts.count,
              let layer = Int(parts[idx + 1]),
              layer >= 0, layer < geometry.layerRopeTheta.count, geometry.layerRopeTheta[layer] > 0 else { return nil }
        return (isQ ? geometry.attentionHeads : geometry.kvHeads, geometry.headDimensions)
    }

    private static func emitSafetensorsGroups(
        plan: GlimmerConversionGate.AdmittedPlan, saveDType: DType, emit: ([String: MLXArray]) throws -> Void
    ) throws {
        let perLayer = (try? JSONDecoder.json5().decode(BaseConfiguration.self, from: plan.configData))?.perLayerQuantization
        var raw: [String: MLXArray] = [:]
        for shard in plan.shards {
            for (name, tensor) in try loadArrays(url: shard) {
                let key = MuseGlimmerConversionGuard.canonicalKey(name)
                if plan.textOnly && MuseGlimmerConversionGuard.isVisionKey(key) { continue }
                raw[key] = tensor
            }
        }
        try plan.geometry.vocabulary?.takeMatchingAffine(
            from: &raw, plan: plan, perLayer: perLayer, saveDType: saveDType, emit: emit)
        let keys = raw.keys.filter {
            !$0.hasSuffix(".scales") && !$0.hasSuffix(".biases") && !$0.hasSuffix(".global_scale") && !$0.contains("rotary_emb.inv_freq")
        }
        try GlimmerProjectionGroups.forEach(keys: keys, decode: { key in
            guard let tensor = raw.removeValue(forKey: key) else {
                throw BasaltError.weightsCorrupted(path: plan.sourceURL.path, reason: "missing tensor '\(key)'")
            }
            let decoded = try decodeSafetensorsEntry(key: key, tensor: tensor, all: raw, plan: plan, perLayer: perLayer)
            if key.hasSuffix(".weight") {
                let base = String(key.dropLast(".weight".count))
                for suffix in [".scales", ".biases", ".global_scale"] { raw.removeValue(forKey: base + suffix) }
            }
            try assertFinite(decoded, name: key, path: plan.sourceURL.path)
            return decoded
        }, emit: emit)
    }

    private static func decodeSafetensorsEntry(
        key: String, tensor: MLXArray, all: [String: MLXArray],
        plan: GlimmerConversionGate.AdmittedPlan, perLayer: BaseConfiguration.PerLayerQuantization?
    ) throws -> MLXArray {
        guard key.hasSuffix(".weight") else { return tensor }
        let base = String(key.dropLast(".weight".count))
        if case .ggufNative(let entries) = plan.sourceKind,
           let entry = entries[base] ?? entries["language_model." + base],
           let ggml = GGMLType(name: entry.type), tensor.dtype == .uint8, tensor.ndim == 2 {
            let cols = (tensor.dim(1) / ggml.block.bytes) * ggml.block.elements
            return GGUFKernels.dequantize(tensor, type: ggml, columns: cols, dtype: .float32)
        }
        guard case .safetensorsAffine(let bits, let groupSize) = plan.sourceKind,
              let scales = all[base + ".scales"] else { return tensor }
        let (biases, globalScale) = (all[base + ".biases"], all[base + ".global_scale"])
        try assertFinite(scales, name: base + ".scales", path: plan.sourceURL.path)
        if let biases { try assertFinite(biases, name: base + ".biases", path: plan.sourceURL.path) }
        if let globalScale { try assertFinite(globalScale, name: base + ".global_scale", path: plan.sourceURL.path) }
        let qSpec = perLayer?.resolvedQuantization(layer: base, extraCandidates: ["language_model." + base])
            ?? BaseConfiguration.Quantization(groupSize: groupSize, bits: bits, mode: .affine)
        return qSpec.mode == .affine
            ? UniversalSourceReader.dequantizeDirectGlobalScale(
                tensor, scales: scales, biases: biases, globalScale: globalScale, quantization: qSpec, dtype: .float32)
            : UniversalSourceReader.dequantizeWithGlobalScale(
                tensor, scales: scales, biases: biases, globalScale: globalScale, quantization: qSpec, dtype: .float32)
    }

    private static func assertFinite(_ array: MLXArray, name: String, path: String) throws(BasaltError) {
        guard array.dtype.isFloatingPoint else { return }
        let ok = isFinite(array.asType(.float32)).all()
        eval(ok)
        guard ok.item(Bool.self) else {
            throw .weightsCorrupted(path: path, reason: "non-finite value detected in tensor '\(name)'")
        }
    }

    private static func writeTargetShards(
        plan: GlimmerConversionGate.AdmittedPlan, emitVLM: Bool, saveDType: DType, stagingDir: URL
    ) throws -> (shards: Int, bytesAfter: Int64, manifest: [String: MACaQLayerSpec]?) {
        var writer = ShardWriter(directory: stagingDir, maxBytes: maxShardBytes, metadata: ["format": "mlx"])
        var bytesAfter: Int64 = 0
        var manifest: [String: MACaQLayerSpec] = [:]
        let spec: MACaQLayerSpec? = switch plan.targetKind {
        case .affine4g64: nil
        case .macaqAffine(let bits, let groupSize, let block):
            MACaQLayerSpec(bits: bits, groupSize: groupSize, mode: .affine, hadamardBlock: block)
        case .macaqMXFP4(let block):
            MACaQLayerSpec(bits: 4, groupSize: 32, mode: .mxfp4, hadamardBlock: block)
        }
        func emit(_ tensors: [String: MLXArray]) throws {
            defer { MLX.Memory.clearCache() }
            if let spec {
                let group = try writeMACaQShards(
                    tensors: tensors, emitVLM: emitVLM, saveDType: saveDType, spec: spec, plan: plan, writer: &writer)
                bytesAfter += group.bytesAfter
                manifest.merge(group.manifest) { _, rhs in rhs }
                return
            }
            for key in tensors.keys.sorted() {
                guard let arr = tensors[key] else { continue }
                let emitted = encodeAffineEntry(outKey: outputKey(for: key, emitVLM: emitVLM), array: arr, saveDType: saveDType)
                try writer.add(emitted)
                for item in emitted.values { bytesAfter += Int64(item.nbytes) }
            }
        }
        switch plan.sourceKind {
        case .ggufFile: try emitGGUFGroups(plan: plan, emit: emit)
        default: try emitSafetensorsGroups(plan: plan, saveDType: saveDType, emit: emit)
        }
        guard spec == nil || !manifest.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "convert(muse_glimmer): no decoder linear layers aligned with MACaQ block/group geometry")
        }
        return (try writer.finish(), bytesAfter, spec == nil ? nil : manifest)
    }
}

private extension GlimmerConversionPipeline {
    static func encodeAffineEntry(
        outKey: String, array: MLXArray, saveDType: DType, vocabularyBits: Int? = nil
    ) -> [String: MLXArray] {
        let group = GlimmerBackboneSpec.vocabularyGroupSize
        if vocabularyBits != nil || WeightConverter.isLinearLike(outKey, array), array.dim(-1).isMultiple(of: group) {
            let (wq, sc, bi) = MLX.quantized(array.asType(saveDType), groupSize: group, bits: vocabularyBits ?? 4, mode: .affine)
            let base = String(outKey.dropLast(".weight".count))
            var dict: [String: MLXArray] = [outKey: wq, base + ".scales": sc]
            if let bi { dict[base + ".biases"] = bi }
            return dict
        }
        return [outKey: array.dtype.isFloatingPoint ? array.asType(saveDType) : array]
    }

    static func writeMACaQShards(
        tensors: [String: MLXArray], emitVLM: Bool, saveDType: DType,
        spec: MACaQLayerSpec, plan: GlimmerConversionGate.AdmittedPlan, writer: inout ShardWriter
    ) throws -> (bytesAfter: Int64, manifest: [String: MACaQLayerSpec]) {
        let align = max(spec.hadamardBlock, spec.groupSize)
        var groups: [String: [String]] = [:]
        for key in tensors.keys.sorted() where isMACaQTextLinear(key, tensor: tensors[key], align: align) {
            groups[GlimmerProjectionGroups.sharedPreScaleGroupKey(for: key), default: []].append(key)
        }
        var preScales: [String: MLXArray] = [:]
        for (gKey, keys) in groups {
            preScales[gKey] = computeSharedPreScale(weights: keys.compactMap { tensors[$0] }, alpha: plan.alpha, saveDType: saveDType)
        }
        var manifest: [String: MACaQLayerSpec] = [:]
        var bytesAfter: Int64 = 0
        for key in tensors.keys.sorted() {
            guard let arr = tensors[key] else { continue }
            let outKey = outputKey(for: key, emitVLM: emitVLM)
            let emitted: [String: MLXArray]
            if isMACaQTextLinear(key, tensor: arr, align: align),
               let preSaved = preScales[GlimmerProjectionGroups.sharedPreScaleGroupKey(for: key)] {
                let base = String(key.dropLast(".weight".count))
                let outBase = String(outKey.dropLast(".weight".count))
                let (dict, layerSpec) = encodeMACaQWeight(
                    weight: arr, outBase: outBase, preSaved: preSaved,
                    hasBias: tensors[base + ".bias"] != nil, template: spec, saveDType: saveDType)
                manifest[outBase] = layerSpec
                emitted = dict
            } else if arr.dtype.isFloatingPoint, arr.ndim == 2, let bits = plan.geometry.vocabulary?.bits(for: key) {
                emitted = encodeAffineEntry(outKey: outKey, array: arr, saveDType: saveDType, vocabularyBits: bits)
            } else {
                emitted = [outKey: arr.dtype.isFloatingPoint ? arr.asType(saveDType) : arr]
            }
            for (_, item) in emitted { eval(item); bytesAfter += Int64(item.nbytes) }
            try writer.add(emitted)
        }
        return (bytesAfter, manifest)
    }

    static func isMACaQTextLinear(_ key: String, tensor: MLXArray?, align: Int) -> Bool {
        guard let tensor, tensor.ndim == 2, tensor.dim(-1).isMultiple(of: align),
              key.hasPrefix("model.layers."), key.hasSuffix(".weight"),
              !MuseGlimmerConversionGuard.isVisionKey(key) else { return false }
        return WeightConverter.isLinearPath(key)
    }

    static func computeSharedPreScale(weights: [MLXArray], alpha: Float, saveDType: DType) -> MLXArray {
        let joined = weights.count == 1 ? weights[0] : concatenated(weights, axis: 0)
        let wf = joined.asType(.float32)
        let wStd = maximum(std(wf, axis: 0, ddof: wf.dim(0) > 1 ? 1 : 0), Float(1e-8))
        let saved = clip(pow(wStd, MLXArray(alpha)), min: Float(1e-4), max: Float(1e4)).asType(saveDType)
        eval(saved)
        return saved
    }

    static func encodeMACaQWeight(
        weight: MLXArray, outBase: String, preSaved: MLXArray,
        hasBias: Bool, template: MACaQLayerSpec, saveDType: DType
    ) -> ([String: MLXArray], MACaQLayerSpec) {
        let rotated = MACaQMath.rotateBlocks(
            weight.asType(.float32) / preSaved.asType(.float32).expandedDimensions(axis: 0),
            blockSize: template.hadamardBlock)
        var spec = template
        spec.hasBias = hasBias
        if template.quantizationMode == .mxfp4 {
            let q = MACaQMath.mxfp4RTNSignedIndex(weight: rotated, exponentOffset: 0)
            let packed = MACaQMath.packMXFP4(sidx: q.sidx, e8m0: q.e8m0)
            spec.scaleDType = "uint8"
            return ([outBase + ".weight": packed.weight, outBase + ".scales": packed.scales, outBase + ".pre_scale": preSaved], spec)
        }
        let (wq, sc, bi) = MLX.quantized(rotated.asType(saveDType), groupSize: template.groupSize, bits: template.bits, mode: .affine)
        spec.scaleDType = "\(sc.dtype)"
        var out: [String: MLXArray] = [outBase + ".weight": wq, outBase + ".scales": sc, outBase + ".pre_scale": preSaved]
        if let bi { out[outBase + ".biases"] = bi }
        return (out, spec)
    }

    static func outputKey(for canonical: String, emitVLM: Bool) -> String {
        guard emitVLM else { return canonical }
        return (canonical.hasPrefix("model.") || canonical.hasPrefix("lm_head.")) ? ("language_model." + canonical) : canonical
    }
}

private enum GlimmerConfigBuilder {
    static let visionOnlyConfigKeys = [
        "text_config", "vision_config", "image_token_id", "video_token_id",
        "out_hidden_size", "projector_hidden_size", "projector_hidden_act",
        "vision_feature_layer", "vision_feature_select_strategy",
    ]
    static let visionOnlySidecars: Set<String> = [
        "preprocessor_config.json", "image_processor_config.json", "video_preprocessor_config.json",
    ]

    static func createPrivateStagingDirectory(nextTo outputURL: URL) throws -> URL {
        let parent = outputURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        let stage = parent.appending(component: ".basalt-glimmer-stage-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: stage, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        guard Darwin.chmod(stage.path, 0o700) == 0 else {
            try? FileManager.default.removeItem(at: stage)
            throw BasaltError.invalidRequestStructure(details: "convert(muse_glimmer): chmod 0700 failed on staging directory")
        }
        return stage
    }

    static func buildOutputConfig(
        plan: GlimmerConversionGate.AdmittedPlan, emitVLM: Bool,
        manifest: [String: MACaQLayerSpec]?, saveDType: DType
    ) throws -> Data {
        guard var cfg = (try? JSONSerialization.jsonObject(with: plan.configData)) as? [String: Any] else {
            throw BasaltError.modelConfigurationInvalid(path: "config.json", reason: "invalid source Glimmer config")
        }
        for key in UniversalSourceReader.customConfigKeys { cfg[key] = nil }
        if var textCfg = cfg["text_config"] as? [String: Any] {
            for key in UniversalSourceReader.customConfigKeys { textCfg[key] = nil }
            cfg["text_config"] = textCfg
            if !emitVLM { cfg.merge(textCfg) { _, value in value } }
        }
        if !emitVLM {
            for key in visionOnlyConfigKeys { cfg[key] = nil }
            cfg["model_type"] = MuseGlimmerTextModel.modelType
            cfg["architectures"] = ["MuseGlimmerForCausalLM"]
        }
        cfg["torch_dtype"] = saveDType == .float16 ? "float16" : "bfloat16"
        var block = plan.geometry.vocabulary?.configuration(emitVLM: emitVLM)
        if let manifest {
            let obj = MACaQNativeLoader.Manifest(version: 1, alpha: plan.alpha, modules: manifest)
            cfg[MACaQNativeLoader.configKey] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(obj))
        } else {
            block = ["bits": 4, "group_size": 64, "mode": "affine"]
        }
        cfg["quantization"] = block
        cfg["quantization_config"] = block
        guard JSONSerialization.isValidJSONObject(cfg) else {
            throw BasaltError.modelConfigurationInvalid(path: "config.json", reason: "invalid serialized Glimmer config")
        }
        return try JSONSerialization.data(withJSONObject: cfg, options: [.prettyPrinted, .sortedKeys])
    }

    static func copySidecars(from sourceDir: URL, to stagingDir: URL, textOnly: Bool) throws {
        let names = try FileManager.default.contentsOfDirectory(atPath: sourceDir.path)
        for name in names.sorted() where !name.hasPrefix(".") {
            let lower = name.lowercased()
            guard lower != "config.json", !lower.hasSuffix(".safetensors"), !lower.hasSuffix(".safetensors.index.json"),
                  !lower.hasSuffix(".gguf"), !lower.hasSuffix(".bslt"), !lower.hasSuffix(".strata"),
                  !(textOnly && visionOnlySidecars.contains(lower)) else { continue }
            try MuseGlimmerConversionGuard.validateChildName(name, directoryPath: sourceDir.path)
            let src = sourceDir.appending(component: name)
            var st = Darwin.stat()
            guard Darwin.lstat(src.path, &st) == 0, (st.st_mode & S_IFMT) != S_IFDIR else { continue }
            guard HubPathContainment.isContainedOrHubBlob(src, under: sourceDir),
                  let resolved = HubPathContainment.canonicalPath(src.path) else {
                throw BasaltError.modelConfigurationInvalid(path: src.path, reason: "sidecar file escapes checkpoint root")
            }
            let data = try PosixIO.readRegularFile(path: resolved, maxBytes: MuseGlimmerConversionGuard.maxSidecarBytes)
            try PosixIO.writeAtomic(data: data, to: stagingDir.appending(component: name), mode: 0o600)
        }
    }

    static func publishStaging(_ stagingDir: URL, to outputURL: URL) throws {
        if FileManager.default.fileExists(atPath: outputURL.path) {
            _ = try FileManager.default.replaceItemAt(outputURL, withItemAt: stagingDir)
            return
        }
        guard Darwin.rename(stagingDir.path, outputURL.path) == 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "convert(muse_glimmer): atomic publish failed (\(PosixIO.errnoMessage()))")
        }
    }
}
