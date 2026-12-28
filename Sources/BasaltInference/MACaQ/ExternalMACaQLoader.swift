import BasaltCore
import Foundation
import MLX
import MLXNN

package struct MACaQDiffusersSVDResidual {
    package var down: MLXArray
    package var up: MLXArray

    package init(down: MLXArray, up: MLXArray) {
        self.down = down
        self.up = up
    }
}

package struct MACaQDiffusersLayerWeights {
    package var packed: MACaQPackedWeights
    package var preScale: MLXArray
    package var bInvT: MLXArray
    package var svd: MACaQDiffusersSVDResidual?
    package var bias: MLXArray?

    package init(
        packed: MACaQPackedWeights,
        preScale: MLXArray,
        bInvT: MLXArray,
        svd: MACaQDiffusersSVDResidual? = nil,
        bias: MLXArray? = nil
    ) {
        self.packed = packed
        self.preScale = preScale
        self.bInvT = bInvT
        self.svd = svd
        self.bias = bias
    }
}

package final class MACaQDiffusersLinear: QuantizedLinear {
    package let inFeatures: Int
    package let outFeatures: Int
    package let blockSize: Int
    package let svdRank: Int
    @ParameterInfo(key: "pre_scale") package var preScale: MLXArray
    @ParameterInfo(key: "B_inv_T") package var bInvT: MLXArray
    @ParameterInfo(key: "svd_down") package var svdDown: MLXArray?
    @ParameterInfo(key: "svd_up") package var svdUp: MLXArray?

    package static func make(
        spec: HuaweiDiffusersLayerSpec,
        weights: MACaQDiffusersLayerWeights,
        layerPath: String = "layer"
    ) throws(BasaltError) -> MACaQDiffusersLinear {
        try validateGeometry(spec: spec, weights: weights, layerPath: layerPath)
        return MACaQDiffusersLinear(validatedSpec: spec, weights: weights)
    }

    private init(validatedSpec spec: HuaweiDiffusersLayerSpec, weights: MACaQDiffusersLayerWeights) {
        self.inFeatures = spec.inFeatures
        self.outFeatures = spec.outFeatures
        self.blockSize = spec.blockSize
        self.svdRank = spec.svdRank
        self._preScale.wrappedValue = weights.preScale
        self._bInvT.wrappedValue = weights.bInvT
        self._svdDown.wrappedValue = weights.svd?.down
        self._svdUp.wrappedValue = weights.svd?.up
        let group = ExternalMACaQManifestParser.mxfp4GroupSize
        if let bias = weights.bias {
            let stub = MLXArray.zeros([1, group], dtype: .float16)
            super.init(weight: stub, bias: bias, groupSize: group, bits: 4, mode: .mxfp4)
            update(parameters: ModuleParameters.unflattened([
                ("weight", weights.packed.weight),
                ("scales", weights.packed.scales),
            ]))
        } else {
            super.init(
                weight: weights.packed.weight, scales: weights.packed.scales, biases: nil,
                groupSize: group, bits: 4, mode: .mxfp4)
        }
        freeze()
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let origType = x.dtype
        let leading = Array(x.shape.dropLast())
        guard x.size > 0 else {
            return MLXArray.zeros(leading + [outFeatures], dtype: origType)
        }
        let blocks = inFeatures / blockSize
        let scaled = x.asType(.float32) * preScale.asType(.float32)
        let grouped = scaled.reshaped(leading + [blocks, blockSize])
        let rotated = matmul(grouped, bInvT.asType(.float32)).reshaped(x.shape).asType(origType)
        var out = quantizedMM(
            rotated, weight, scales: scales, biases: nil,
            transpose: true, groupSize: groupSize, bits: bits, mode: mode)
        if let down = svdDown, let up = svdUp {
            let hidden = matmul(x.asType(.float32), down.asType(.float32).T)
            let residual = matmul(hidden, up.asType(.float32).T)
            out = (out.asType(.float32) + residual).asType(origType)
        }
        if let bias {
            out = (out.asType(.float32) + bias.asType(.float32)).asType(origType)
        }
        return out
    }
}

extension MACaQDiffusersLinear {

    package func unrotatedDenseWeight() -> MLXArray {
        let wQ = dequantized(
            weight, scales: scales, biases: nil,
            groupSize: groupSize, bits: bits, mode: mode).asType(.float32)
        let blocks = inFeatures / blockSize
        let wRot = matmul(wQ.reshaped(outFeatures, blocks, blockSize), bInvT.asType(.float32).T)
            .reshaped(outFeatures, inFeatures)
        var dense = wRot * preScale.asType(.float32).expandedDimensions(axis: 0)
        if let down = svdDown, let up = svdUp {
            dense = dense + matmul(up.asType(.float32), down.asType(.float32))
        }
        return dense
    }

    private static func validateGeometry(
        spec: HuaweiDiffusersLayerSpec,
        weights: MACaQDiffusersLayerWeights,
        layerPath: String
    ) throws(BasaltError) {
        let group = ExternalMACaQManifestParser.mxfp4GroupSize
        guard spec.inFeatures > 0, spec.outFeatures > 0, spec.blockSize >= 2,
              spec.inFeatures.isMultiple(of: group), spec.inFeatures.isMultiple(of: spec.blockSize) else {
            throw .modelConfigurationInvalid(path: layerPath, reason: "invalid diffusers MACaQ layer spec")
        }
        guard weights.packed.weight.dtype == .uint32,
              weights.packed.weight.shape == [spec.outFeatures, spec.inFeatures / 8],
              weights.packed.scales.dtype == .uint8,
              weights.packed.scales.shape == [spec.outFeatures, spec.inFeatures / group],
              weights.preScale.shape == [spec.inFeatures],
              weights.bInvT.shape == [spec.blockSize, spec.blockSize] else {
            throw .modelConfigurationInvalid(path: layerPath, reason: "mismatched core tensor shapes or dtypes")
        }
        if spec.svdRank > 0 {
            guard let svd = weights.svd,
                  svd.down.shape == [spec.svdRank, spec.inFeatures],
                  svd.up.shape == [spec.outFeatures, spec.svdRank] else {
                throw .modelConfigurationInvalid(path: layerPath, reason: "mismatched SVD residual shapes")
            }
        } else if weights.svd != nil {
            throw .modelConfigurationInvalid(path: layerPath, reason: "unexpected SVD residual for svd_rank=0")
        }
        if spec.bias {
            guard let bias = weights.bias, bias.shape == [spec.outFeatures] else {
                throw .modelConfigurationInvalid(path: layerPath, reason: "missing or mismatched bias shape")
            }
        } else if weights.bias != nil {
            throw .modelConfigurationInvalid(path: layerPath, reason: "unexpected bias for bias=false")
        }
    }
}

package enum ExternalMACaQLoader {
    package static func detectFormat(in directory: URL) throws(BasaltError) -> MACaQExternalFormat {
        try rejectExternalVQMetadata(in: directory)
        return try ExternalMACaQManifestParser.detectFormat(in: directory)
    }

    package static func nativeLayerSpecs(
        from manifest: HermitdaveMACaQManifest,
        biasKeys: Set<String> = []
    ) -> [String: MACaQLayerSpec] {
        var specs: [String: MACaQLayerSpec] = [:]
        specs.reserveCapacity(manifest.modules.count)
        for (path, mod) in manifest.modules {
            var spec = MACaQLayerSpec(
                bits: 4,
                groupSize: ExternalMACaQManifestParser.mxfp4GroupSize,
                mode: .mxfp4,
                hadamardBlock: mod.effectiveHadamardBlock)
            spec.scaleDType = "uint8"
            let hasBias = LayerPathCandidates.candidates(for: path).contains { biasKeys.contains("\($0).bias") }
            if hasBias { spec.hasBias = true }
            specs[path] = spec
        }
        return specs
    }

    package static func remapHermitdaveTensors(
        _ tensors: [String: MLXArray],
        manifest: HermitdaveMACaQManifest,
        path: String = "model.safetensors"
    ) throws(BasaltError) -> [String: MLXArray] {
        try rejectCodebookTensors(Array(tensors.keys), path: path)
        let shapeMap = tensors.mapValues { ExternalMACaQTensorShape(shape: $0.shape, dtype: "\($0.dtype)") }
        try ExternalMACaQKeyRemapper.validateHermitdaveTensors(shapeMap, manifest: manifest, path: path)
        let keyMap = try ExternalMACaQKeyRemapper.remapHermitdaveKeys(Array(tensors.keys), manifest: manifest, path: path)
        var remapped: [String: MLXArray] = [:]
        remapped.reserveCapacity(tensors.count + manifest.modules.count)
        for (src, dst) in keyMap {
            if let value = tensors[src] { remapped[dst] = value }
        }
        for (modulePath, spec) in manifest.modules.sorted(by: { $0.key < $1.key }) where !spec.hasT {
            let base = LayerPathCandidates.candidates(for: modulePath).first { remapped["\($0).weight"] != nil } ?? modulePath
            if remapped["\(base).pre_scale"] == nil, let weight = remapped["\(base).weight"] {
                remapped["\(base).pre_scale"] = MLXArray.ones([weight.dim(1) * 8], dtype: .bfloat16)
            }
        }
        return remapped
    }

    package static func makeHermitdaveLinear(
        modulePath: String,
        spec: HermitdaveMACaQModuleSpec,
        tensors: [String: MLXArray]
    ) throws(BasaltError) -> MACaQQuantizedLinear {
        let base = LayerPathCandidates.candidates(for: modulePath).first { tensors["\($0).weight"] != nil } ?? modulePath
        guard tensors["\(base).codebook"] == nil else {
            throw .modelConfigurationInvalid(
                path: modulePath,
                reason: "external MACaQ loader does not support VQ codebook tensors")
        }
        guard let weight = tensors["\(base).weight"], let scales = tensors["\(base).scales"] else {
            throw .modelConfigurationInvalid(path: modulePath, reason: "missing weight or scales tensor")
        }
        let group = ExternalMACaQManifestParser.mxfp4GroupSize
        guard weight.dtype == .uint32, scales.dtype == .uint8,
              weight.ndim == 2, scales.ndim == 2 else {
            throw .modelConfigurationInvalid(path: modulePath, reason: "invalid MXFP4 weight/scales dtype or rank")
        }
        let outDim = weight.dim(0)
        let inDim = weight.dim(1) * 8
        let block = spec.effectiveHadamardBlock
        guard outDim > 0, inDim > 0, inDim.isMultiple(of: group), inDim.isMultiple(of: block),
              scales.shape == [outDim, inDim / group] else {
            throw .modelConfigurationInvalid(path: modulePath, reason: "incompatible MXFP4 weight/scales geometry")
        }
        let preScale: MLXArray
        if spec.hasT {
            guard let loaded = tensors["\(base).pre_scale"] ?? tensors["\(base).t"], loaded.shape == [inDim] else {
                throw .modelConfigurationInvalid(path: modulePath, reason: "missing or invalid pre-scale '\(modulePath).t'")
            }
            preScale = loaded
        } else {
            guard tensors["\(base).t"] == nil else {
                throw .modelConfigurationInvalid(path: modulePath, reason: "unexpected '\(modulePath).t' when has_t=false")
            }
            preScale = tensors["\(base).pre_scale"] ?? MLXArray.ones([inDim], dtype: .bfloat16)
        }
        let bias = tensors["\(base).bias"]
        if let bias, bias.shape != [outDim] {
            throw .modelConfigurationInvalid(path: modulePath, reason: "mismatched bias shape \(bias.shape)")
        }
        var layerSpec = MACaQLayerSpec(bits: 4, groupSize: group, mode: .mxfp4, hadamardBlock: block)
        layerSpec.scaleDType = "uint8"
        layerSpec.hasBias = bias != nil
        return MACaQQuantizedLinear(
            packed: MACaQPackedWeights(weight: weight, scales: scales),
            bias: bias, preScale: preScale, spec: layerSpec)
    }

    package static func installHermitdave(
        _ manifest: HermitdaveMACaQManifest,
        in model: Module,
        biasKeys: Set<String> = []
    ) throws(BasaltError) {
        let specs = nativeLayerSpecs(from: manifest, biasKeys: biasKeys)
        try MACaQNativeLoader.install(specs, in: model)
    }
}

extension ExternalMACaQLoader {
    package static func repackPackedBytesToUInt32(
        _ wPacked: MLXArray,
        outFeatures: Int,
        inFeatures: Int,
        path: String = "W_packed"
    ) throws(BasaltError) -> MLXArray {
        guard wPacked.dtype == .uint8,
              outFeatures > 0, inFeatures > 0, inFeatures.isMultiple(of: 8),
              wPacked.shape == [outFeatures, inFeatures / 2] else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "W_packed must be U8 [\(outFeatures), \(inFeatures / 2)], got \(wPacked.dtype) \(wPacked.shape)")
        }
        let words = inFeatures / 8
        let grouped = wPacked.reshaped(outFeatures, words, 4).asType(.uint32)
        return grouped[0..., 0..., 0]
            | (grouped[0..., 0..., 1] << UInt32(8))
            | (grouped[0..., 0..., 2] << UInt32(16))
            | (grouped[0..., 0..., 3] << UInt32(24))
    }

    package static func makeDiffusersLinear(
        layerPath: String,
        spec: HuaweiDiffusersLayerSpec,
        tensors: [String: MLXArray]
    ) throws(BasaltError) -> MACaQDiffusersLinear {
        guard tensors["\(layerPath).codebook"] == nil else {
            throw .modelConfigurationInvalid(
                path: layerPath,
                reason: "external diffusers MACaQ loader does not support VQ codebook tensors")
        }
        guard let rawPacked = tensors["\(layerPath).W_packed"],
              let rawScales = tensors["\(layerPath).W_scales"],
              let preScale = tensors["\(layerPath).pre_scale"],
              let bInvT = tensors["\(layerPath).B_inv_T"] else {
            throw .modelConfigurationInvalid(path: layerPath, reason: "missing required diffusers MACaQ tensors")
        }
        let weight = try repackPackedBytesToUInt32(
            rawPacked, outFeatures: spec.outFeatures, inFeatures: spec.inFeatures, path: "\(layerPath).W_packed")
        let svd: MACaQDiffusersSVDResidual?
        let down = tensors["\(layerPath).svd_down"]
        let up = tensors["\(layerPath).svd_up"]
        if spec.svdRank > 0 {
            guard let down, let up else {
                throw .modelConfigurationInvalid(path: layerPath, reason: "missing svd_down or svd_up for svd_rank=\(spec.svdRank)")
            }
            svd = MACaQDiffusersSVDResidual(down: down, up: up)
        } else {
            guard down == nil, up == nil else {
                throw .modelConfigurationInvalid(path: layerPath, reason: "unexpected svd_down/svd_up for svd_rank=0")
            }
            svd = nil
        }
        let weights = MACaQDiffusersLayerWeights(
            packed: MACaQPackedWeights(weight: weight, scales: rawScales),
            preScale: preScale,
            bInvT: bInvT,
            svd: svd,
            bias: tensors["\(layerPath).bias"])
        return try MACaQDiffusersLinear.make(spec: spec, weights: weights, layerPath: layerPath)
    }

    package static func loadDiffusersLayers(
        from directory: URL
    ) throws(BasaltError) -> (manifest: HuaweiDiffusersMACaQManifest, layers: [String: MACaQDiffusersLinear]) {
        let manifestURL = directory.appending(component: HuaweiDiffusersMACaQManifest.manifestFileName)
        let manifestData: Data
        do { manifestData = try Data(contentsOf: manifestURL) }
        catch { throw .modelConfigurationInvalid(path: manifestURL.path, reason: "missing macaq.json: \(error.localizedDescription)") }
        try rejectVQTags(inJSONData: manifestData, path: manifestURL.path)
        let manifest = try ExternalMACaQManifestParser.parseHuaweiDiffusers(data: manifestData, path: manifestURL.path)
        let tensors = try loadSafetensorsTensors(in: directory)
        try rejectCodebookTensors(Array(tensors.keys), path: directory.path)
        var layers: [String: MACaQDiffusersLinear] = [:]
        layers.reserveCapacity(manifest.layers.count)
        for (layerPath, spec) in manifest.layers.sorted(by: { $0.key < $1.key }) {
            layers[layerPath] = try makeDiffusersLinear(layerPath: layerPath, spec: spec, tensors: tensors)
        }
        return (manifest, layers)
    }

    package static func installDiffusers(
        _ layers: [String: MACaQDiffusersLinear],
        in model: Module
    ) throws(BasaltError) {
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        var updates: [(String, Module)] = []
        updates.reserveCapacity(layers.count)
        for (path, replacement) in layers.sorted(by: { $0.key < $1.key }) {
            guard let resolved = LayerPathCandidates.candidates(for: path).first(where: { named[$0] != nil }),
                  let target = named[resolved] as? Linear, !(target is any Quantized) else {
                throw .modelConfigurationInvalid(path: path, reason: "not a replaceable Linear module")
            }
            guard target.shape == (replacement.outFeatures, replacement.inFeatures) else {
                throw .modelConfigurationInvalid(
                    path: resolved,
                    reason: "target shape \(target.shape) != diffusers MACaQ shape (\(replacement.outFeatures), \(replacement.inFeatures))")
            }
            updates.append((resolved, replacement))
        }
        try FlintModel.applyLeafModuleUpdatesChecked(updates, in: model)
    }

    private static func loadSafetensorsTensors(in directory: URL) throws(BasaltError) -> [String: MLXArray] {
        let fm = FileManager.default
        let names: [String]
        do { names = try fm.contentsOfDirectory(atPath: directory.path) }
        catch { throw .modelConfigurationInvalid(path: directory.path, reason: "cannot list directory: \(error.localizedDescription)") }
        let shards = names.filter { !$0.hasPrefix(".") && $0.lowercased().hasSuffix(".safetensors") }.sorted()
        guard !shards.isEmpty else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "no .safetensors weight files found")
        }
        var merged: [String: MLXArray] = [:]
        for shard in shards {
            let url = directory.appending(component: shard)
            let loaded: [String: MLXArray]
            do { loaded = try loadArrays(url: url) }
            catch { throw .modelConfigurationInvalid(path: url.path, reason: "failed to load safetensors: \(error.localizedDescription)") }
            for (k, v) in loaded {
                guard merged[k] == nil else {
                    throw .modelConfigurationInvalid(path: url.path, reason: "duplicate tensor key '\(k)' across shards")
                }
                merged[k] = v
            }
        }
        return merged
    }
}

private extension ExternalMACaQLoader {
    static func rejectExternalVQMetadata(in directory: URL) throws(BasaltError) {
        let fm = FileManager.default
        let configURL = directory.appending(component: "config.json")
        if fm.fileExists(atPath: configURL.path),
           let data = try? Data(contentsOf: configURL),
           let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let macaq = root[HermitdaveMACaQManifest.configKey] as? [String: Any] {
            try rejectVQTags(inObject: macaq, path: configURL.path)
        }
        let macaqURL = directory.appending(component: HuaweiDiffusersMACaQManifest.manifestFileName)
        if fm.fileExists(atPath: macaqURL.path), let data = try? Data(contentsOf: macaqURL) {
            try rejectVQTags(inJSONData: data, path: macaqURL.path)
        }
    }

    static func rejectVQTags(inJSONData data: Data, path: String) throws(BasaltError) {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
        try rejectVQTags(inObject: root, path: path)
    }

    static func rejectVQTags(inObject dict: [String: Any], path: String) throws(BasaltError) {
        for (key, value) in dict {
            if MACaQV1Codebook.isVQTag(key) {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "external MACaQ format does not support VQ tag '\(key)'; use native macaq_quantization")
            }
            if let nested = value as? [String: Any] {
                try rejectVQTags(inObject: nested, path: "\(path).\(key)")
            }
        }
    }

    static func rejectCodebookTensors(_ keys: [String], path: String) throws(BasaltError) {
        if let bad = keys.first(where: { $0.hasSuffix(".codebook") }) {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "external MACaQ loader does not support VQ codebook tensor '\(bad)'")
        }
    }
}
