import BasaltCore
import Foundation
import MLX

package struct FP6SplitPlaneTensors {
    package let highPlane: MLXArray
    package let midPlane: MLXArray?
    package let lowPlane: MLXArray

    package init(highPlane: MLXArray, midPlane: MLXArray? = nil, lowPlane: MLXArray) {
        self.highPlane = highPlane
        self.midPlane = midPlane
        self.lowPlane = lowPlane
    }
}

extension HFExternalQuantImporter {
    package static func dequantizeFP6LLMPacked(
        weight: MLXArray,
        scales: MLXArray,
        outFeatures: Int,
        inFeatures: Int,
        format: FP6Format = .e3m2,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard weight.dtype == .uint8, weight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "packed FP6 weight must be 2D uint8, got \(weight.dtype) \(weight.shape)")
        }
        guard inFeatures > 0, inFeatures.isMultiple(of: 4) else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "FP6 inFeatures \(inFeatures) must be a positive multiple of 4")
        }
        let expectedCols = (inFeatures / 4) * 3
        guard weight.dim(0) == outFeatures, weight.dim(1) == expectedCols else {
            throw .modelConfigurationInvalid(
                path: "fp6_llm",
                reason: "packed FP6 shape \(weight.shape) does not match [\(outFeatures), \(expectedCols)]"
            )
        }
        let codes = try FP6LLMCodec.unpackCodes(weight.asArray(UInt8.self))
        return try dequantizeFP6Codes(
            codes: codes, scales: scales, rows: outFeatures, cols: inFeatures, format: format, dtype: dtype
        )
    }

    package static func dequantizeFP6LLMSplitPlanes(
        planes: FP6SplitPlaneTensors,
        scales: MLXArray,
        shape: (rows: Int, cols: Int),
        format: FP6Format = .e3m2,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard planes.highPlane.dtype == .uint8, planes.lowPlane.dtype == .uint8 else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "TC-FPx bit-plane tensors must be uint8")
        }
        let (elementCount, overflow) = shape.rows.multipliedReportingOverflow(by: shape.cols)
        guard !overflow, shape.rows > 0, shape.cols > 0 else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "invalid TC-FPx shape \(shape.rows)x\(shape.cols)")
        }
        let high = planes.highPlane.asArray(UInt8.self)
        let low = planes.lowPlane.asArray(UInt8.self)
        let codes: [UInt8]
        if let midPlane = planes.midPlane {
            guard midPlane.dtype == .uint8 else {
                throw .modelConfigurationInvalid(path: "fp6_llm", reason: "TC-FPx mid bit-plane tensor must be uint8")
            }
            codes = try FP6LLMCodec.decodeThreePlane(
                high: high, mid: midPlane.asArray(UInt8.self), low: low, elementCount: elementCount
            )
        } else {
            codes = try FP6LLMCodec.decodeTwoPlane(high: high, low: low, elementCount: elementCount)
        }
        return try dequantizeFP6Codes(
            codes: codes, scales: scales, rows: shape.rows, cols: shape.cols, format: format, dtype: dtype
        )
    }

    package static func dequantizeEETQ(
        weight: MLXArray,
        weightScales: MLXArray,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard weight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "eetq", reason: "EETQ weight must be 2D, got \(weight.shape)")
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        let scales = try extractPerRowFloatScales(weightScales, rows: rows, path: "eetq")
        let values: [Float]
        switch weight.dtype {
        case .int8:
            values = try EETQCodec.dequantizeSignedInt8(weights: weight.asArray(Int8.self), scales: scales, rows: rows, cols: cols)
        case .uint8:
            values = try EETQCodec.dequantizeOffset128UInt8(weights: weight.asArray(UInt8.self), scales: scales, rows: rows, cols: cols)
        default:
            throw .modelConfigurationInvalid(path: "eetq", reason: "EETQ weight dtype must be int8 or uint8, got \(weight.dtype)")
        }
        return MLXArray(values, [rows, cols]).asType(dtype)
    }

    private static func dequantizeFP6Codes(
        codes: [UInt8],
        scales: MLXArray,
        rows: Int,
        cols: Int,
        format: FP6Format,
        dtype: DType
    ) throws(BasaltError) -> MLXArray {
        guard scales.dtype.isFloatingPoint else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "FP6 scales must be floating point, got \(scales.dtype)")
        }
        guard (scales.ndim == 1 && scales.dim(0) == rows) || (scales.ndim == 2 && scales.dim(0) == rows && scales.dim(1) == 1) else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "FP6 scales shape \(scales.shape) incompatible with \(rows) rows")
        }
        let values: [Float]
        if scales.dtype == .float16 {
            let bits = scales.view(dtype: .uint16).asArray(UInt16.self)
            values = try FP6LLMCodec.dequantizePerRowFP16(
                codes: codes, scalesFP16Bits: bits, rows: rows, cols: cols, format: format
            )
        } else {
            let floatScales = scales.asType(.float32).asArray(Float.self)
            values = try FP6LLMCodec.dequantizePerRow(
                codes: codes, scales: floatScales, rows: rows, cols: cols, format: format
            )
        }
        return MLXArray(values, [rows, cols]).asType(dtype)
    }

    private static func extractPerRowFloatScales(
        _ scales: MLXArray,
        rows: Int,
        path: String
    ) throws(BasaltError) -> [Float] {
        guard scales.dtype.isFloatingPoint else {
            throw .modelConfigurationInvalid(path: path, reason: "scales must be floating point, got \(scales.dtype)")
        }
        let matches1D = scales.ndim == 1 && scales.dim(0) == rows
        let matches2D = scales.ndim == 2 && scales.dim(0) == rows && scales.dim(1) == 1
        guard matches1D || matches2D else {
            throw .modelConfigurationInvalid(path: path, reason: "scales shape \(scales.shape) incompatible with \(rows) rows")
        }
        if scales.dtype == .float16 {
            return scales.view(dtype: .uint16).asArray(UInt16.self).map { Float(Float16(bitPattern: $0)) }
        }
        return scales.asType(.float32).asArray(Float.self)
    }
}

extension HFExternalQuantImporter {
    package static func exportFP6LLMDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let cfgURL = source.appending(component: "config.json")
        guard let cfgData = try? Data(contentsOf: cfgURL),
              let config = try FP6LLMParser.parse(configData: cfgData, path: cfgURL.path) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing fp6_llm quantization_config")
        }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shardNames = UniversalSourceReader.shardNames(in: source)
        var state = FP6EETQExportState(
            companions: ShardCompanions(shards: shardNames.map { source.appending(component: $0) }),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]),
            summary: WeightConverter.Summary(),
            dtype: dtype
        )
        state.summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        for name in shardNames {
            let shard = source.appending(component: name)
            try exportFP6Shard(arrays: try loadArrays(url: shard), shard: shard, config: config, state: &state)
        }
        state.summary.shards = try state.writer.finish()
        onStep?("canonical \(config.detectedFormatLabel) decode wrote \(state.summary.outputTensors) tensor(s) in \(state.summary.shards) shard(s)")
        return state.summary
    }

    package static func exportEETQDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let cfgURL = source.appending(component: "config.json")
        guard let cfgData = try? Data(contentsOf: cfgURL),
              let config = try EETQParser.parse(configData: cfgData, path: cfgURL.path) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing eetq quantization_config")
        }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shardNames = UniversalSourceReader.shardNames(in: source)
        var state = FP6EETQExportState(
            companions: ShardCompanions(shards: shardNames.map { source.appending(component: $0) }),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]),
            summary: WeightConverter.Summary(),
            dtype: dtype
        )
        state.summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        for name in shardNames {
            let shard = source.appending(component: name)
            try exportEETQShard(arrays: try loadArrays(url: shard), shard: shard, config: config, state: &state)
        }
        state.summary.shards = try state.writer.finish()
        onStep?("canonical \(config.detectedFormatLabel) decode wrote \(state.summary.outputTensors) tensor(s) in \(state.summary.shards) shard(s)")
        return state.summary
    }
}

private struct FP6EETQExportState {
    static let ignoredSuffixes = [
        ".scales", ".weight_scales", ".weight_scale",
        ".weight_high", ".weight_mid", ".weight_low",
    ]

    var companions: ShardCompanions
    var writer: ShardWriter
    var summary: WeightConverter.Summary
    let dtype: DType
    var emittedKeys: Set<String> = []

    mutating func emit(key: String, tensor: MLXArray, consumed: Int) throws {
        guard emittedKeys.insert(key).inserted else {
            throw BasaltError.modelConfigurationInvalid(path: key, reason: "duplicate output tensor \(key) across shards or representations")
        }
        eval(tensor)
        summary.tensors += consumed
        summary.outputTensors += 1
        summary.bytesAfter += tensor.nbytes
        try writer.add([key: tensor])
    }

    mutating func findScale(stem: String, in arrays: [String: MLXArray], shard: URL) throws -> MLXArray? {
        for suffix in [".weight_scales", ".scales", ".weight_scale"] {
            if let found = try companions.tensor(stem + suffix, in: arrays, shard: shard) {
                return found
            }
        }
        return nil
    }
}

private func exportFP6Shard(
    arrays: [String: MLXArray],
    shard: URL,
    config: FP6LLMConfig,
    state: inout FP6EETQExportState
) throws {
    for key in arrays.keys.sorted() where !FP6EETQExportState.ignoredSuffixes.contains(where: { key.hasSuffix($0) }) {
        guard let tensor = arrays[key] else { continue }
        let stem = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
        if key.hasSuffix(".weight"), tensor.dtype == .uint8, !config.isIgnored(stem) {
            guard config.layout == .packed4To3 else {
                throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "unexpected packed uint8 tensor \(key) for \(config.layout.rawValue) layout")
            }
            guard let scales = try state.findScale(stem: stem, in: arrays, shard: shard) else {
                throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing scale for packed FP6 tensor \(key)")
            }
            guard tensor.ndim == 2, tensor.dim(1).isMultiple(of: 3) else {
                throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "packed FP6 tensor \(key) has invalid shape \(tensor.shape)")
            }
            let out = try HFExternalQuantImporter.dequantizeFP6LLMPacked(
                weight: tensor, scales: scales, outFeatures: tensor.dim(0), inFeatures: (tensor.dim(1) / 3) * 4,
                format: config.format, dtype: state.dtype
            )
            try state.emit(key: key, tensor: out, consumed: 2)
        } else {
            let out = tensor.dtype.isFloatingPoint ? tensor.asType(state.dtype) : tensor
            try state.emit(key: key, tensor: out, consumed: 1)
        }
    }
    try exportFP6SplitPlaneStems(arrays: arrays, shard: shard, config: config, state: &state)
}

private func validateFP6SplitLayout(
    arrays: [String: MLXArray],
    shard: URL,
    config: FP6LLMConfig
) throws {
    let forbidden: [String] = switch config.layout {
    case .packed4To3: [".weight_low", ".weight_high", ".weight_mid"]
    case .split2_4: [".weight_mid"]
    case .split1_1_4: []
    }
    for suffix in forbidden {
        if let key = arrays.keys.sorted().first(where: { $0.hasSuffix(suffix) && !config.isIgnored(String($0.dropLast(suffix.count))) }) {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "unexpected split plane \(key) for \(config.layout.rawValue) layout")
        }
    }
}

private func exportFP6SplitPlaneStems(
    arrays: [String: MLXArray],
    shard: URL,
    config: FP6LLMConfig,
    state: inout FP6EETQExportState
) throws {
    try validateFP6SplitLayout(arrays: arrays, shard: shard, config: config)
    guard config.layout != .packed4To3 else { return }
    for suffix in [".weight_high", ".weight_mid"] {
        for key in arrays.keys.sorted() where key.hasSuffix(suffix) {
            let stem = String(key.dropLast(suffix.count))
            guard !config.isIgnored(stem) else { continue }
            guard try state.companions.tensor(stem + ".weight_low", in: arrays, shard: shard) != nil else {
                throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "orphan FP6 split plane \(key) missing .weight_low")
            }
        }
    }
    for key in arrays.keys.sorted() where key.hasSuffix(".weight_low") {
        let stem = String(key.dropLast(".weight_low".count))
        guard !config.isIgnored(stem), let low = arrays[key] else { continue }
        guard let high = try state.companions.tensor(stem + ".weight_high", in: arrays, shard: shard),
              let scales = try state.findScale(stem: stem, in: arrays, shard: shard) else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing split-plane companions for \(stem)")
        }
        let mid = config.layout == .split1_1_4
            ? try state.companions.tensor(stem + ".weight_mid", in: arrays, shard: shard)
            : nil
        if config.layout == .split1_1_4 && mid == nil {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing .weight_mid for 1b+1b+4b tensor \(stem)")
        }
        guard low.ndim == 2 else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "TC-FPx low plane \(key) must be 2D, got \(low.shape)")
        }
        let out = try HFExternalQuantImporter.dequantizeFP6LLMSplitPlanes(
            planes: FP6SplitPlaneTensors(highPlane: high, midPlane: mid, lowPlane: low),
            scales: scales, shape: (rows: low.dim(0), cols: low.dim(1) * 2),
            format: config.format, dtype: state.dtype
        )
        try state.emit(key: stem + ".weight", tensor: out, consumed: mid == nil ? 3 : 4)
    }
}

private func exportEETQShard(
    arrays: [String: MLXArray],
    shard: URL,
    config: EETQConfig,
    state: inout FP6EETQExportState
) throws {
    for key in arrays.keys.sorted() where !FP6EETQExportState.ignoredSuffixes.contains(where: { key.hasSuffix($0) }) {
        guard let tensor = arrays[key] else { continue }
        let stem = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
        if key.hasSuffix(".weight"), (tensor.dtype == .int8 || tensor.dtype == .uint8), !config.isIgnored(stem) {
            guard let scales = try state.findScale(stem: stem, in: arrays, shard: shard) else {
                throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing scale for EETQ tensor \(key)")
            }
            let out = try HFExternalQuantImporter.dequantizeEETQ(weight: tensor, weightScales: scales, dtype: state.dtype)
            try state.emit(key: key, tensor: out, consumed: 2)
        } else {
            let out = tensor.dtype.isFloatingPoint ? tensor.asType(state.dtype) : tensor
            try state.emit(key: key, tensor: out, consumed: 1)
        }
    }
}
