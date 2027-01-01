import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum HYV4FlashINT4BindingMode: String, Sendable, Equatable {
    case quantizedPreferred
    case denseDecompressed
}

public struct HYV4FlashINT4LoadReport: Sendable, Equatable {
    public let quantizedSwitchModulesBound: Int
    public let denseSwitchModulesBound: Int
    public let quantizedDFlyModulesBound: Int
    public let denseDFlyModulesBound: Int
    public let boundPaths: [String]
    public let peakDenseMaterializationBytes: Int64

    public init(
        quantizedSwitchModulesBound: Int,
        denseSwitchModulesBound: Int,
        quantizedDFlyModulesBound: Int,
        denseDFlyModulesBound: Int,
        boundPaths: [String],
        peakDenseMaterializationBytes: Int64
    ) {
        self.quantizedSwitchModulesBound = quantizedSwitchModulesBound
        self.denseSwitchModulesBound = denseSwitchModulesBound
        self.quantizedDFlyModulesBound = quantizedDFlyModulesBound
        self.denseDFlyModulesBound = denseDFlyModulesBound
        self.boundPaths = boundPaths
        self.peakDenseMaterializationBytes = peakDenseMaterializationBytes
    }
}

package struct HYV4FlashStackedExpertTensors {
    package let packed: MLXArray
    package let scales: MLXArray
    package let zeroPoints: MLXArray?

    package init(packed: MLXArray, scales: MLXArray, zeroPoints: MLXArray? = nil) {
        self.packed = packed
        self.scales = scales
        self.zeroPoints = zeroPoints
    }
}

package struct HYV4FlashDFlyINT4Tensors {
    package let packed: MLXArray
    package let scales: MLXArray
    package let shapeTensor: MLXArray?
    package let zeroPoints: MLXArray?

    package init(packed: MLXArray, scales: MLXArray, shapeTensor: MLXArray? = nil, zeroPoints: MLXArray? = nil) {
        self.packed = packed
        self.scales = scales
        self.shapeTensor = shapeTensor
        self.zeroPoints = zeroPoints
    }
}

public enum HYV4FlashINT4Loader {
    private static let signedNibbleFlipMask: UInt32 = 0x8888_8888

    package static func dtypeTag(_ dtype: DType) -> String {
        switch dtype {
        case .int8: "I8"
        case .uint8: "U8"
        case .int16: "I16"
        case .uint16: "U16"
        case .int32: "I32"
        case .uint32: "U32"
        case .int64: "I64"
        case .uint64: "U64"
        case .float16: "F16"
        case .bfloat16: "BF16"
        case .float32: "F32"
        case .float64: "F64"
        case .complex64: "C64"
        case .bool: "BOOL"
        }
    }

    package static func descriptor(name: String, array: MLXArray) -> HYV4FlashTensorDescriptor {
        HYV4FlashTensorDescriptor(name: name, shape: array.shape, dtype: dtypeTag(array.dtype))
    }

    package static func repackToMLXAffine(
        packed: MLXArray,
        scales: MLXArray,
        zeroPoints: MLXArray? = nil,
        spec: HYV4FlashINT4PackingSpec = HYV4FlashINT4PackingSpec(),
        path: String = "hy_v4_flash"
    ) throws(BasaltError) -> (weight: MLXArray, scales: MLXArray, biases: MLXArray) {
        guard HYV4FlashINT4LayoutCore.packedWordDTypes.contains(dtypeTag(packed.dtype)) else {
            throw .modelConfigurationInvalid(path: path, reason: "packed INT4 tensor requires I32/U32, got \(packed.dtype)")
        }
        guard HYV4FlashINT4LayoutCore.realFloatDTypes.contains(dtypeTag(scales.dtype)) else {
            throw .modelConfigurationInvalid(path: path + ".scale", reason: "scale requires BF16/F16/F32, got \(scales.dtype)")
        }
        try requireFinite(scales, path: path + ".scale")
        let rawWords = asUInt32Words(packed)
        let words = spec.signedNibbles ? MLX.bitwiseXOr(rawWords, MLXArray(signedNibbleFlipMask)) : rawWords
        let zpF32 = try resolveEffectiveAffineZeroPoint(zeroPoints, scaleShape: scales.shape, spec: spec, path: path + ".zero_point")
        let biases = MLX.broadcast((-zpF32 * scales.asType(.float32)).asType(scales.dtype), to: scales.shape)
        try requireFinite(biases, path: path + ".biases")
        return (words, scales, biases)
    }

    package static func dequantizeStackedExperts(
        _ tensors: HYV4FlashStackedExpertTensors,
        geometry: HYV4FlashStackedINT4Geometry,
        spec: HYV4FlashINT4PackingSpec = HYV4FlashINT4PackingSpec(),
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        try HYV4FlashINT4LayoutCore.validateStackedExpertContract(
            packed: descriptor(name: geometry.role.packedKeySuffix, array: tensors.packed),
            scale: descriptor(name: geometry.role.scaleKeySuffix, array: tensors.scales),
            zeroPoint: tensors.zeroPoints.map { descriptor(name: geometry.role.zeroPointKeySuffix, array: $0) },
            expected: geometry, spec: spec
        )
        try requireFinite(tensors.scales, path: geometry.role.scaleKeySuffix)
        var experts: [MLXArray] = []
        experts.reserveCapacity(geometry.numExperts)
        for expert in 0 ..< geometry.numExperts {
            let zpSlice = tensors.zeroPoints.map { $0.size == 1 ? $0 : $0[expert] }
            experts.append(try dequantizeMatrix2D(
                packed: tensors.packed[expert], scales: tensors.scales[expert],
                zeroPoints: zpSlice, groupSize: geometry.groupSize, spec: spec, dtype: dtype
            ))
        }
        return MLX.stacked(experts, axis: 0)
    }

    package static func buildStackedExpertModules(
        _ tensors: HYV4FlashStackedExpertTensors,
        geometry: HYV4FlashStackedINT4Geometry,
        spec: HYV4FlashINT4PackingSpec = HYV4FlashINT4PackingSpec(),
        mode: HYV4FlashINT4BindingMode = .quantizedPreferred,
        denseDType: DType = .bfloat16
    ) throws(BasaltError) -> (modules: [(suffix: String, module: SwitchLinear)], denseBytes: Int64) {
        try HYV4FlashINT4LayoutCore.validateStackedExpertContract(
            packed: descriptor(name: geometry.role.packedKeySuffix, array: tensors.packed),
            scale: descriptor(name: geometry.role.scaleKeySuffix, array: tensors.scales),
            zeroPoint: tensors.zeroPoints.map { descriptor(name: geometry.role.zeroPointKeySuffix, array: $0) },
            expected: geometry, spec: spec
        )
        if mode == .quantizedPreferred && geometry.supportsNativeMLXAffine {
            let repacked = try repackToMLXAffine(
                packed: tensors.packed, scales: tensors.scales, zeroPoints: tensors.zeroPoints,
                spec: spec, path: geometry.role.packedKeySuffix
            )
            return (buildQuantizedSwitchModules(repacked, geometry: geometry), 0)
        }
        let dense = try dequantizeStackedExperts(tensors, geometry: geometry, spec: spec, dtype: denseDType)
        return (buildDenseSwitchModules(dense, geometry: geometry), Int64(dense.nbytes))
    }
}

extension HYV4FlashINT4Loader {
    package static func buildDFlyLogitCorrectionModule(
        _ tensors: HYV4FlashDFlyINT4Tensors,
        geometry: HYV4FlashDFlyINT4Geometry,
        spec: HYV4FlashINT4PackingSpec = HYV4FlashINT4PackingSpec(),
        mode: HYV4FlashINT4BindingMode = .quantizedPreferred,
        denseDType: DType = .bfloat16
    ) throws(BasaltError) -> (module: Linear, isQuantized: Bool, denseBytes: Int64) {
        let stem = "dfly.logit_correction.\(geometry.role.rawValue)"
        let descriptors = HYV4FlashDFlyINT4Descriptors(
            packed: descriptor(name: stem + ".weight_packed", array: tensors.packed),
            scale: descriptor(name: stem + ".weight_scale", array: tensors.scales),
            shapeTensor: tensors.shapeTensor.map { descriptor(name: stem + ".weight_shape", array: $0) },
            shapeValues: extractWeightShapeValues(tensors.shapeTensor),
            zeroPoint: tensors.zeroPoints.map { descriptor(name: stem + ".weight_zero_point", array: $0) }
        )
        try HYV4FlashINT4LayoutCore.validateDFlyLogitCorrectionContract(descriptors, expected: geometry, spec: spec)
        if mode == .quantizedPreferred && geometry.supportsNativeMLXAffine {
            let repacked = try repackToMLXAffine(
                packed: tensors.packed, scales: tensors.scales, zeroPoints: tensors.zeroPoints, spec: spec, path: stem
            )
            let layer = QuantizedLinear(
                weight: repacked.weight, bias: nil, scales: repacked.scales, biases: repacked.biases,
                groupSize: geometry.groupSize, bits: 4, mode: .affine
            )
            layer.freeze()
            return (layer, true, 0)
        }
        try requireFinite(tensors.scales, path: stem + ".weight_scale")
        let dense = try dequantizeMatrix2D(
            packed: tensors.packed, scales: tensors.scales, zeroPoints: tensors.zeroPoints,
            groupSize: geometry.groupSize, spec: spec, dtype: denseDType
        )
        return (Linear(weight: dense, bias: nil), false, Int64(dense.nbytes))
    }

    package static func buildDFlyPrivateHeadModule(
        weight: MLXArray,
        scale: MLXArray?,
        config: HYV4FlashConfiguration,
        blockSize: HFWeightBlockSize = HFWeightBlockSize(rows: 128, cols: 128),
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> Linear {
        let geometry = try HYV4FlashINT4LayoutCore.dflyPrivateHeadGeometry(config: config, blockSize: blockSize)
        try HYV4FlashINT4LayoutCore.validateDFlyPrivateHeadContract(
            weight: descriptor(name: "dfly.lm_head.weight", array: weight),
            scale: scale.map { descriptor(name: "dfly.lm_head.weight_scale", array: $0) },
            expected: geometry
        )
        if let scale {
            try requireFinite(scale, path: "dfly.lm_head.weight_scale")
            let dense = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
                weight, scaleInv: scale, blockSize: blockSize, fmt: "e4m3", dtype: dtype
            )
            try requireFinite(dense, path: "dfly.lm_head.weight")
            return Linear(weight: dense, bias: nil)
        }
        try requireFinite(weight, path: "dfly.lm_head.weight")
        return Linear(weight: weight.asType(dtype), bias: nil)
    }
}

extension HYV4FlashINT4Loader {
    private struct LoadPlanOptions {
        let spec: HYV4FlashINT4PackingSpec
        let mode: HYV4FlashINT4BindingMode
        let denseDType: DType
    }

    private struct BindingAccum {
        var updates: [(String, Module)] = []
        var quantizedSwitch = 0
        var denseSwitch = 0
        var quantizedDFly = 0
        var denseDFly = 0
        var peakDenseBytes: Int64 = 0
    }

    package static func applyINT4Weights(
        _ rawWeights: [String: MLXArray],
        to model: HYV4FlashModel,
        spec: HYV4FlashINT4PackingSpec = HYV4FlashINT4PackingSpec(),
        mode: HYV4FlashINT4BindingMode = .quantizedPreferred,
        denseDType: DType = .bfloat16,
        materialize: Bool = true
    ) throws(BasaltError) -> HYV4FlashINT4LoadReport {
        var canonical: [String: MLXArray] = [:]
        canonical.reserveCapacity(rawWeights.count)
        for (rawKey, array) in rawWeights {
            let key = HYV4FlashCheckpoint.canonicalizeKey(rawKey)
            guard canonical[key] == nil else {
                throw .modelConfigurationInvalid(path: key, reason: "duplicate canonical INT4 tensor key '\(key)'")
            }
            canonical[key] = array
        }
        let options = LoadPlanOptions(spec: spec, mode: mode, denseDType: denseDType)
        var accum = BindingAccum()
        try planStackedExperts(from: canonical, config: model.config, options: options, into: &accum)
        try planDFlyLogitCorrection(from: canonical, model: model, options: options, into: &accum)
        try planDFlyPrivateHead(from: canonical, model: model, options: options, into: &accum)
        let leafPaths = Set(model.leafModules().flattened().map(\.0))
        for (path, _) in accum.updates where !leafPaths.contains(path) {
            throw .modelConfigurationInvalid(path: path, reason: "target module '\(path)' not found in HYV4FlashModel")
        }
        if !accum.updates.isEmpty {
            try FlintModel.applyLeafModuleUpdatesChecked(accum.updates, in: model)
            if materialize { eval(accum.updates.flatMap { $0.1.parameters().flattened().map(\.1) }) }
        }
        return HYV4FlashINT4LoadReport(
            quantizedSwitchModulesBound: accum.quantizedSwitch, denseSwitchModulesBound: accum.denseSwitch,
            quantizedDFlyModulesBound: accum.quantizedDFly, denseDFlyModulesBound: accum.denseDFly,
            boundPaths: accum.updates.map(\.0), peakDenseMaterializationBytes: accum.peakDenseBytes
        )
    }

    private static func planStackedExperts(
        from weights: [String: MLXArray],
        config: HYV4FlashConfiguration,
        options: LoadPlanOptions,
        into accum: inout BindingAccum
    ) throws(BasaltError) {
        for layerIdx in try collectStackedExpertLayerIndices(in: weights, config: config) {
            let prefix = "model.layers.\(layerIdx).mlp"
            for role in HYV4FlashStackedExpertRole.allCases {
                let packedKey = "\(prefix).\(role.packedKeySuffix)"
                let scaleKey = "\(prefix).\(role.scaleKeySuffix)"
                let (packed, scale, zp) = (weights[packedKey], weights[scaleKey], weights["\(prefix).\(role.zeroPointKeySuffix)"])
                if packed == nil && scale == nil && zp == nil { continue }
                guard let packed, let scale else {
                    throw .modelConfigurationInvalid(path: packed == nil ? scaleKey : packedKey, reason: "stacked INT4 expert requires packed and scale")
                }
                let geom = try HYV4FlashINT4LayoutCore.stackedExpertGeometry(config: config, role: role, groupSize: options.spec.groupSize, path: packedKey)
                let built = try buildStackedExpertModules(
                    HYV4FlashStackedExpertTensors(packed: packed, scales: scale, zeroPoints: zp),
                    geometry: geom, spec: options.spec, mode: options.mode, denseDType: options.denseDType
                )
                accum.peakDenseBytes = max(accum.peakDenseBytes, built.denseBytes)
                for (suffix, module) in built.modules {
                    accum.updates.append(("\(prefix).\(suffix)", module))
                    if module is QuantizedSwitchLinear { accum.quantizedSwitch += 1 } else { accum.denseSwitch += 1 }
                }
            }
        }
    }

    private static func collectStackedExpertLayerIndices(
        in weights: [String: MLXArray],
        config: HYV4FlashConfiguration
    ) throws(BasaltError) -> [Int] {
        var found: Set<Int> = []
        let suffixes = HYV4FlashStackedExpertRole.allCases.flatMap { [$0.packedKeySuffix, $0.scaleKeySuffix, $0.zeroPointKeySuffix] }
        for key in weights.keys.sorted() where suffixes.contains(where: { key.hasSuffix(".\($0)") }) {
            let parts = key.split(separator: ".")
            guard parts.count >= 4, parts[0] == "model", parts[1] == "layers", let idx = Int(parts[2]) else {
                throw .modelConfigurationInvalid(path: key, reason: "malformed stacked INT4 expert key path")
            }
            guard idx >= 0, idx < config.numHiddenLayers, config.isMoELayer(idx) else {
                throw .modelConfigurationInvalid(path: key, reason: "stacked INT4 experts target non-MoE layer \(idx)")
            }
            found.insert(idx)
        }
        return found.sorted()
    }

    private static func planDFlyLogitCorrection(
        from weights: [String: MLXArray],
        model: HYV4FlashModel,
        options: LoadPlanOptions,
        into accum: inout BindingAccum
    ) throws(BasaltError) {
        for role in HYV4FlashDFlyLogitCorrectionRole.allCases {
            let stem = "dfly.logit_correction.\(role.rawValue)"
            let packed = weights[stem + ".weight_packed"]
            let scale = weights[stem + ".weight_scale"]
            let shapeTensor = weights[stem + ".weight_shape"]
            let zp = weights[stem + ".weight_zero_point"]
            if packed == nil && scale == nil && shapeTensor == nil && zp == nil { continue }
            guard model.dfly?.logitCorrection != nil else {
                throw .modelConfigurationInvalid(path: stem, reason: "HYV4FlashModel has no dfly.logit_correction module")
            }
            guard let packed, let scale else {
                throw .modelConfigurationInvalid(path: stem, reason: "DFly INT4 projection requires weight_packed and weight_scale")
            }
            let geom = try HYV4FlashINT4LayoutCore.dflyLogitCorrectionGeometry(config: model.config, role: role, groupSize: options.spec.groupSize, path: stem)
            let built = try buildDFlyLogitCorrectionModule(
                HYV4FlashDFlyINT4Tensors(packed: packed, scales: scale, shapeTensor: shapeTensor, zeroPoints: zp),
                geometry: geom, spec: options.spec, mode: options.mode, denseDType: options.denseDType
            )
            accum.updates.append((stem, built.module))
            accum.peakDenseBytes = max(accum.peakDenseBytes, built.denseBytes)
            if built.isQuantized { accum.quantizedDFly += 1 } else { accum.denseDFly += 1 }
        }
    }

    private static func planDFlyPrivateHead(
        from weights: [String: MLXArray],
        model: HYV4FlashModel,
        options: LoadPlanOptions,
        into accum: inout BindingAccum
    ) throws(BasaltError) {
        let (headWeight, headScale) = (weights["dfly.lm_head.weight"], weights["dfly.lm_head.weight_scale"])
        guard headWeight != nil || headScale != nil else { return }
        guard model.dfly?.lmHead != nil, let headWeight else {
            throw .modelConfigurationInvalid(path: "dfly.lm_head.weight", reason: "dfly private lm_head weights without dfly.lmHead module")
        }
        let module = try buildDFlyPrivateHeadModule(weight: headWeight, scale: headScale, config: model.config, dtype: options.denseDType)
        accum.updates.append(("dfly.lm_head", module))
        accum.denseDFly += 1
        accum.peakDenseBytes = max(accum.peakDenseBytes, Int64(module.weight.nbytes))
    }
}

private extension HYV4FlashINT4Loader {
    static func makeQuantizedSwitch(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, geometry: HYV4FlashStackedINT4Geometry, outputDims: Int
    ) -> QuantizedSwitchLinear {
        QuantizedSwitchLinear(
            weight: weight, scales: scales, biases: biases, bias: nil,
            inputDims: geometry.inDim, outputDims: outputDims, numExperts: geometry.numExperts,
            groupSize: geometry.groupSize, bits: 4, mode: .affine
        )
    }

    static func buildQuantizedSwitchModules(
        _ repacked: (weight: MLXArray, scales: MLXArray, biases: MLXArray),
        geometry: HYV4FlashStackedINT4Geometry
    ) -> [(suffix: String, module: SwitchLinear)] {
        if geometry.role.splitsGateAndUp {
            let mid = geometry.splitOutDim
            let gate = makeQuantizedSwitch(
                weight: repacked.weight[0..., ..<mid, 0...], scales: repacked.scales[0..., ..<mid, 0...],
                biases: repacked.biases[0..., ..<mid, 0...], geometry: geometry, outputDims: mid
            )
            let up = makeQuantizedSwitch(
                weight: repacked.weight[0..., mid..., 0...], scales: repacked.scales[0..., mid..., 0...],
                biases: repacked.biases[0..., mid..., 0...], geometry: geometry, outputDims: mid
            )
            return [("experts_gate_proj", gate), ("experts_up_proj", up)]
        }
        let down = makeQuantizedSwitch(
            weight: repacked.weight, scales: repacked.scales, biases: repacked.biases, geometry: geometry, outputDims: geometry.outDim
        )
        return [("experts_down_proj", down)]
    }

    static func buildDenseSwitchModules(
        _ dense: MLXArray,
        geometry: HYV4FlashStackedINT4Geometry
    ) -> [(suffix: String, module: SwitchLinear)] {
        if geometry.role.splitsGateAndUp {
            let mid = geometry.splitOutDim
            return [
                ("experts_gate_proj", SwitchLinear(inputDims: geometry.inDim, outputDims: mid, numExperts: geometry.numExperts, weight: dense[0..., ..<mid, 0...], bias: nil)),
                ("experts_up_proj", SwitchLinear(inputDims: geometry.inDim, outputDims: mid, numExperts: geometry.numExperts, weight: dense[0..., mid..., 0...], bias: nil)),
            ]
        }
        return [("experts_down_proj", SwitchLinear(inputDims: geometry.inDim, outputDims: geometry.outDim, numExperts: geometry.numExperts, weight: dense, bias: nil))]
    }

    static func dequantizeMatrix2D(
        packed: MLXArray, scales: MLXArray, zeroPoints: MLXArray?, groupSize: Int, spec: HYV4FlashINT4PackingSpec, dtype: DType
    ) throws(BasaltError) -> MLXArray {
        if !spec.signedNibbles {
            if let zeroPoints { try requireFinite(zeroPoints, path: "zero_point") }
            return try HFExternalQuantImporter.dequantizePackedMultiBit(
                qweight: packed, scales: scales, qzeros: zeroPoints,
                config: spec.asMultiBitConfig(effectiveGroupSize: groupSize), dtype: dtype
            )
        }
        let flipped = MLX.bitwiseXOr(asUInt32Words(packed), MLXArray(signedNibbleFlipMask))
        let adjustedZP: MLXArray?
        if let zeroPoints {
            adjustedZP = try decodeZeroPointsMLX(zeroPoints, scaleShape: scales.shape, spec: spec, path: "zero_point") + Float(8)
        } else {
            adjustedZP = nil
        }
        let unsignedCfg = HFMultiBitConfig(
            method: .compressedTensors, bits: 4, groupSize: groupSize, symmetric: adjustedZP == nil
        ).withZeroPointSigned(false)
        return try HFExternalQuantImporter.dequantizePackedMultiBit(
            qweight: flipped, scales: scales, qzeros: adjustedZP, config: unsignedCfg, dtype: dtype
        )
    }
}

private extension HYV4FlashINT4Loader {
    static func asUInt32Words(_ array: MLXArray) -> MLXArray {
        if array.dtype == .uint32 { return array }
        return array.dtype == .int32 ? array.view(dtype: .uint32) : array.asType(.uint32)
    }

    static func requireFinite(_ array: MLXArray, path: String) throws(BasaltError) {
        let ok = MLX.all(MLX.isFinite(array.asType(.float32)))
        eval(ok)
        guard ok.item(Bool.self) else {
            throw .modelConfigurationInvalid(path: path, reason: "non-finite values in tensor '\(path)'")
        }
    }

    static func resolveEffectiveAffineZeroPoint(
        _ zeroPoints: MLXArray?, scaleShape: [Int], spec: HYV4FlashINT4PackingSpec, path: String
    ) throws(BasaltError) -> MLXArray {
        guard let zeroPoints else {
            let offset: Float = (spec.signedNibbles || !spec.zeroPointSigned)
                ? Float(HFMultiBitUnpackCore.defaultUnsignedZeroPoint(for: 4))
                : 0
            return MLXArray(offset, dtype: .float32)
        }
        var zp = try decodeZeroPointsMLX(zeroPoints, scaleShape: scaleShape, spec: spec, path: path)
        if spec.signedNibbles { zp = zp + Float(HFMultiBitUnpackCore.defaultUnsignedZeroPoint(for: 4)) }
        return zp
    }

    static func decodeZeroPointsMLX(
        _ zeroPoints: MLXArray, scaleShape: [Int], spec: HYV4FlashINT4PackingSpec, path: String
    ) throws(BasaltError) -> MLXArray {
        let rank = scaleShape.count
        var zp: MLXArray
        if zeroPoints.size == 1 {
            zp = zeroPoints.asType(.float32).reshaped(Array(repeating: 1, count: rank))
        } else {
            let (outDim, numGroups) = (scaleShape[rank - 2], scaleShape[rank - 1])
            let (rows, cols) = (zeroPoints.dim(rank - 2), zeroPoints.dim(rank - 1))
            if rows == outDim && (cols == numGroups || cols == 1) {
                zp = zeroPoints.asType(.float32)
            } else if outDim.isMultiple(of: 8), rows == outDim / 8, cols == numGroups {
                zp = unpackInt4Axis(zeroPoints, axis: rank - 2, outShape: scaleShape)
            } else if numGroups.isMultiple(of: 8), rows == outDim, cols == numGroups / 8 {
                zp = unpackInt4Axis(zeroPoints, axis: rank - 1, outShape: scaleShape)
            } else {
                throw .modelConfigurationInvalid(path: path, reason: "unexpected zero-point shape \(zeroPoints.shape)")
            }
        }
        if spec.zeroPointSigned { zp = MLX.where(zp .>= Float(8), zp - Float(16), zp) }
        try requireFinite(zp, path: path)
        return MLX.broadcast(zp, to: scaleShape)
    }

    static func unpackInt4Axis(_ packed: MLXArray, axis: Int, outShape: [Int]) -> MLXArray {
        let words = asUInt32Words(packed)
        let shifts = MLXArray([0, 4, 8, 12, 16, 20, 24, 28] as [UInt32])
        var shiftShape = Array(repeating: 1, count: words.ndim + 1)
        shiftShape[axis + 1] = 8
        return ((words.expandedDimensions(axis: axis + 1) >> shifts.reshaped(shiftShape)) & UInt32(0x0F))
            .reshaped(outShape).asType(.float32)
    }

    static func extractWeightShapeValues(_ tensor: MLXArray?) -> [Int]? {
        guard let tensor, HYV4FlashINT4LayoutCore.shapeTensorDTypes.contains(dtypeTag(tensor.dtype)),
              tensor.ndim == 1, tensor.dim(0) == 2 else { return nil }
        if tensor.dtype == .uint64 {
            eval(tensor)
            var out: [Int] = []
            for value in tensor.asArray(UInt64.self) {
                guard let converted = Int(exactly: value) else { return [-1, -1] }
                out.append(converted)
            }
            return out
        }
        let ints = tensor.asType(.int64)
        eval(ints)
        return ints.asArray(Int64.self).map { Int($0) }
    }
}
