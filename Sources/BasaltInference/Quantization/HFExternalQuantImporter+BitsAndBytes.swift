import BasaltCore
import Foundation
import MLX

package struct BitsAndBytesNestedTensors {
    package let absmax: MLXArray?
    package let offset: MLXArray?
    package let quantMap: MLXArray?

    package init(absmax: MLXArray? = nil, offset: MLXArray? = nil, quantMap: MLXArray? = nil) {
        self.absmax = absmax
        self.offset = offset
        self.quantMap = quantMap
    }
}

package struct BitsAndBytesFourBitTensors {
    package let weight: MLXArray
    package let absmax: MLXArray
    package let state: BitsAndBytesQuantState
    package let nested: BitsAndBytesNestedTensors
    package let quantMap: MLXArray?

    package init(
        weight: MLXArray,
        absmax: MLXArray,
        state: BitsAndBytesQuantState,
        nested: BitsAndBytesNestedTensors = BitsAndBytesNestedTensors(),
        quantMap: MLXArray? = nil
    ) {
        self.weight = weight
        self.absmax = absmax
        self.state = state
        self.nested = nested
        self.quantMap = quantMap
    }
}

extension HFExternalQuantImporter {
    package static func dequantizeBitsAndBytes4Bit(
        _ payload: BitsAndBytesFourBitTensors,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard payload.weight.dtype == .uint8 else {
            throw .modelConfigurationInvalid(path: "weight", reason: "bitsandbytes 4-bit weight must be uint8, got \(payload.weight.dtype)")
        }
        let packed = payload.weight.asArray(UInt8.self)
        let absmaxValues = try resolveBitsAndBytesAbsmax(payload)
        let mapValues = try optionalFloatArray(payload.quantMap, expectedCount: 16, name: "quant_map")
        let dense = try BitsAndBytesDecoder.dequantize4Bit(
            packed: packed,
            absmax: absmaxValues,
            shape: payload.state.shape,
            blockSize: payload.state.blockSize,
            quantType: payload.state.quantType,
            quantMap: mapValues
        )
        let result = MLXArray(dense, payload.state.shape)
        return dtype == .float32 ? result : result.asType(dtype)
    }

    package static func dequantizeBitsAndBytesInt8(
        weight: MLXArray,
        scb: MLXArray,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard weight.dtype == .int8, weight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "weight", reason: "bitsandbytes LLM.int8 weight must be 2D int8, got \(weight.dtype) \(weight.shape)")
        }
        guard scb.ndim == 1, scb.dim(0) == weight.dim(0), scb.dtype.isFloatingPoint else {
            throw .modelConfigurationInvalid(path: "SCB", reason: "bitsandbytes SCB must be 1D float matching outFeatures \(weight.dim(0)), got \(scb.dtype) \(scb.shape)")
        }
        let outFeatures = weight.dim(0)
        let inFeatures = weight.dim(1)
        let dense = try BitsAndBytesDecoder.dequantizeInt8SCB(
            weight: weight.asArray(Int8.self),
            scb: scb.asType(.float32).asArray(Float.self),
            outFeatures: outFeatures,
            inFeatures: inFeatures
        )
        let result = MLXArray(dense, [outFeatures, inFeatures])
        return dtype == .float32 ? result : result.asType(dtype)
    }

    private static func resolveBitsAndBytesAbsmax(_ payload: BitsAndBytesFourBitTensors) throws(BasaltError) -> [Float] {
        if payload.absmax.dtype == .uint8 {
            guard let nestedArray = payload.nested.absmax, nestedArray.dtype.isFloatingPoint else {
                throw .modelConfigurationInvalid(path: "nested_absmax", reason: "double-quantized bitsandbytes weight requires floating-point nested_absmax")
            }
            let offset = try resolveNestedOffset(payload.nested.offset, fallback: payload.state.nestedOffset)
            let nestedMap = try optionalFloatArray(payload.nested.quantMap, expectedCount: 256, name: "nested_quant_map")
            let nested = BitsAndBytesNestedAbsmax(
                quantized: payload.absmax.asArray(UInt8.self),
                nestedAbsmax: nestedArray.asType(.float32).asArray(Float.self),
                nestedOffset: offset,
                nestedBlockSize: payload.state.nestedBlockSize,
                nestedQuantMap: nestedMap
            )
            return try BitsAndBytesDecoder.decodeDoubleQuantAbsmax(nested)
        }
        guard payload.absmax.dtype.isFloatingPoint else {
            throw .modelConfigurationInvalid(path: "absmax", reason: "bitsandbytes absmax must be float or uint8, got \(payload.absmax.dtype)")
        }
        return payload.absmax.asType(.float32).asArray(Float.self)
    }

    private static func resolveNestedOffset(_ tensor: MLXArray?, fallback: Float?) throws(BasaltError) -> Float {
        if let tensor {
            guard tensor.size == 1, tensor.dtype.isFloatingPoint else {
                throw .modelConfigurationInvalid(path: "nested_offset", reason: "bitsandbytes nested_offset must be scalar float, got \(tensor.dtype) \(tensor.shape)")
            }
            let value = tensor.asType(.float32).asArray(Float.self)[0]
            guard value.isFinite else {
                throw .modelConfigurationInvalid(path: "nested_offset", reason: "bitsandbytes nested_offset must be finite")
            }
            return value
        }
        guard let fallback, fallback.isFinite else {
            throw .modelConfigurationInvalid(path: "nested_offset", reason: "double-quantized bitsandbytes weight missing nested_offset")
        }
        return fallback
    }

    private static func optionalFloatArray(
        _ array: MLXArray?,
        expectedCount: Int,
        name: String
    ) throws(BasaltError) -> [Float]? {
        guard let array else { return nil }
        guard array.dtype.isFloatingPoint, array.size == expectedCount else {
            throw .modelConfigurationInvalid(path: name, reason: "bitsandbytes \(name) must be \(expectedCount) floats, got \(array.dtype) \(array.shape)")
        }
        let values = array.asType(.float32).asArray(Float.self)
        for value in values where !value.isFinite {
            throw .modelConfigurationInvalid(path: name, reason: "bitsandbytes \(name) contains non-finite value")
        }
        return values
    }
}

extension HFExternalQuantImporter {
    private struct BitsAndBytesShardInput {
        let arrays: [String: MLXArray]
        let shard: URL
        let config: BitsAndBytesConfig
    }

    private struct BitsAndBytesExportContext {
        var companions: ShardCompanions
        var writer: ShardWriter
        var summary: WeightConverter.Summary
        var emittedKeys: Set<String> = []
        let dtype: DType
    }

    private static let bnbCompanionSuffixes = [
        ".absmax", ".nested_absmax", ".nested_offset", ".nested_quant_map",
        ".quant_map", ".quant_state", ".quant_state.bitsandbytes__nf4",
        ".quant_state.bitsandbytes__fp4", ".SCB", ".weight_format",
    ]

    package static func exportBitsAndBytesCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let cfgURL = source.appending(component: "config.json")
        guard let cfgData = try? Data(contentsOf: cfgURL),
              let config = try BitsAndBytesParser.parse(configData: cfgData, path: cfgURL.path) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing bitsandbytes quantization_config")
        }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shardNames = UniversalSourceReader.shardNames(in: source)
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        var ctx = BitsAndBytesExportContext(
            companions: ShardCompanions(shards: shardNames.map { source.appending(component: $0) }),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]),
            summary: summary,
            dtype: dtype
        )
        for name in shardNames {
            let shard = source.appending(component: name)
            let arrays = try loadArrays(url: shard)
            try exportBitsAndBytesShard(
                input: BitsAndBytesShardInput(arrays: arrays, shard: shard, config: config),
                ctx: &ctx
            )
        }
        ctx.summary.shards = try ctx.writer.finish()
        onStep?("canonical \(config.detectedFormatLabel) decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }

    private static func exportBitsAndBytesShard(
        input: BitsAndBytesShardInput,
        ctx: inout BitsAndBytesExportContext
    ) throws {
        for key in input.arrays.keys.sorted() where !isBitsAndBytesCompanion(key) {
            guard let tensor = input.arrays[key] else { continue }
            guard ctx.emittedKeys.insert(key).inserted else {
                throw BasaltError.modelConfigurationInvalid(path: input.shard.path, reason: "duplicate output tensor key '\(key)'")
            }
            let (outTensor, consumed) = try decodeBitsAndBytesEntry(
                key: key, tensor: tensor, input: input, ctx: &ctx
            )
            eval(outTensor)
            ctx.summary.tensors += consumed
            ctx.summary.outputTensors += 1
            ctx.summary.bytesAfter += outTensor.nbytes
            try ctx.writer.add([key: outTensor])
        }
    }

    private static func isBitsAndBytesCompanion(_ key: String) -> Bool {
        bnbCompanionSuffixes.contains { key.hasSuffix($0) } || key.contains(".quant_state.")
    }

    private static func decodeBitsAndBytesEntry(
        key: String,
        tensor: MLXArray,
        input: BitsAndBytesShardInput,
        ctx: inout BitsAndBytesExportContext
    ) throws -> (MLXArray, Int) {
        let stem = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
        if key.hasSuffix(".weight"), !input.config.isIgnored(stem) {
            if tensor.dtype == .uint8 {
                guard let absmax = try ctx.companions.tensor(key + ".absmax", in: input.arrays, shard: input.shard) else {
                    throw BasaltError.modelConfigurationInvalid(path: input.shard.path, reason: "missing .absmax companion for bitsandbytes 4-bit tensor \(key)")
                }
                return try decodeFourBitEntry(
                    key: key, weight: tensor, absmax: absmax, input: input, ctx: &ctx
                )
            }
            if tensor.dtype == .int8 {
                guard let scb = try (ctx.companions.tensor(stem + ".SCB", in: input.arrays, shard: input.shard)
                    ?? ctx.companions.tensor(key + ".SCB", in: input.arrays, shard: input.shard)) else {
                    throw BasaltError.modelConfigurationInvalid(path: input.shard.path, reason: "missing .SCB companion for bitsandbytes int8 tensor \(key)")
                }
                return (try dequantizeBitsAndBytesInt8(weight: tensor, scb: scb, dtype: ctx.dtype), 2)
            }
        }
        return (tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor, 1)
    }

    private static func decodeFourBitEntry(
        key: String,
        weight: MLXArray,
        absmax: MLXArray,
        input: BitsAndBytesShardInput,
        ctx: inout BitsAndBytesExportContext
    ) throws -> (MLXArray, Int) {
        let stateTensor = try (ctx.companions.tensor(key + ".quant_state.bitsandbytes__nf4", in: input.arrays, shard: input.shard)
            ?? ctx.companions.tensor(key + ".quant_state.bitsandbytes__fp4", in: input.arrays, shard: input.shard)
            ?? ctx.companions.tensor(key + ".quant_state", in: input.arrays, shard: input.shard))
        let state: BitsAndBytesQuantState
        if let stateTensor {
            guard stateTensor.dtype == .uint8 else {
                throw BasaltError.modelConfigurationInvalid(path: key + ".quant_state", reason: "expected uint8 quant_state payload, got \(stateTensor.dtype)")
            }
            state = try BitsAndBytesQuantState.parse(bytes: stateTensor.asArray(UInt8.self), path: key + ".quant_state")
        } else if weight.ndim == 2 {
            state = BitsAndBytesQuantState(
                quantType: input.config.quantType,
                shape: [weight.dim(0), weight.dim(1) * 2],
                blockSize: input.config.blockSize,
                nestedBlockSize: input.config.nestedBlockSize
            )
        } else {
            throw BasaltError.modelConfigurationInvalid(path: key, reason: "bitsandbytes 4-bit tensor missing quant_state for shape \(weight.shape)")
        }
        let nestedAbsmax = try ctx.companions.tensor(key + ".nested_absmax", in: input.arrays, shard: input.shard)
        let nestedOffset = try ctx.companions.tensor(key + ".nested_offset", in: input.arrays, shard: input.shard)
        let nestedMap = try ctx.companions.tensor(key + ".nested_quant_map", in: input.arrays, shard: input.shard)
        let quantMap = try ctx.companions.tensor(key + ".quant_map", in: input.arrays, shard: input.shard)
        let consumed = 2 + (stateTensor == nil ? 0 : 1) + (nestedAbsmax == nil ? 0 : 1)
            + (nestedOffset == nil ? 0 : 1) + (nestedMap == nil ? 0 : 1) + (quantMap == nil ? 0 : 1)
        let payload = BitsAndBytesFourBitTensors(
            weight: weight,
            absmax: absmax,
            state: state,
            nested: BitsAndBytesNestedTensors(absmax: nestedAbsmax, offset: nestedOffset, quantMap: nestedMap),
            quantMap: quantMap
        )
        return (try dequantizeBitsAndBytes4Bit(payload, dtype: ctx.dtype), consumed)
    }
}
