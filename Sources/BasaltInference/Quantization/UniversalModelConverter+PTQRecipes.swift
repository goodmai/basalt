import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package enum PTQWeightPreprocessor {
    package static let defaultIterations = 24
    package static let maxSpinQuantBlockDim = 64

    package static func apply(
        weight: MLXArray,
        recipe: QuantizationRecipe,
        bits: Int,
        groupSize: Int
    ) async throws -> MLXArray {
        guard recipe.isPTQRecipe, weight.ndim == 2, weight.dtype.isFloatingPoint else { return weight }
        try Task.checkCancellation()
        let rows = weight.dim(0)
        let cols = weight.dim(1)
        let host = contiguous(weight.asType(.float32)).asArray(Float.self)
        let params = PTQGroupParams(bits: bits, groupSize: groupSize, iterations: defaultIterations)
        let tiles = try PTQHostTiles(weights: host, rows: rows, cols: cols, recipe: recipe, params: params)
        let processed = try await tiles.run()
        if recipe == .spinQuant, weight.dtype == .float16 || weight.dtype == .bfloat16 {
            let limit = weight.dtype == .float16 ? Float(Float16.greatestFiniteMagnitude) : Float(bitPattern: 0x7F7F_0000)
            try requireFinite(processed, limit: limit)
        }
        return MLXArray(processed, [rows, cols]).asType(weight.dtype)
    }

    static func process(
        _ host: [Float], rows: Int, cols: Int, recipe: QuantizationRecipe, params: PTQGroupParams
    ) throws(BasaltError) -> [Float] {
        switch recipe {
        case .autoRound:
            return try AutoRoundRecipeCore.optimize(weights: host, rows: rows, cols: cols, params: params).quantized
        case .omniQuant:
            return try OmniQuantRecipeCore.optimizeLWC(weights: host, rows: rows, cols: cols, params: params).quantized
        case .spinQuant:
            return try applySpinQuant(weights: host, rows: rows, cols: cols, bits: params.bits, groupSize: params.groupSize)
        default:
            throw .modelConfigurationInvalid(path: "ptq", reason: "Expected a PTQ recipe")
        }
    }

    static func spinQuantBlockDim(cols: Int) -> Int {
        if cols <= maxSpinQuantBlockDim { return cols }
        for candidate in [64, 32, 16, 8] where cols.isMultiple(of: candidate) {
            return candidate
        }
        return 1
    }

    private static func transpose(_ matrix: [Float], dim: Int) -> [Float] {
        var out = [Float](repeating: 0, count: dim * dim)
        for r in 0 ..< dim {
            for c in 0 ..< dim {
                out[c * dim + r] = matrix[r * dim + c]
            }
        }
        return out
    }

    private static func requireFinite(_ values: [Float], limit: Float = .greatestFiniteMagnitude) throws(BasaltError) {
        guard values.allSatisfy({ $0.magnitude <= limit }) else {
            throw .modelConfigurationInvalid(path: "spinquant", reason: "Non-finite or out-of-range SpinQuant weights")
        }
    }

    private static func rtnQuantizeGroup(
        _ weights: [Float],
        range: Range<Int>,
        qMax: Float,
        into quantized: inout [Float]
    ) {
        var lo = weights[range.lowerBound]
        var hi = lo
        for idx in (range.lowerBound + 1) ..< range.upperBound {
            let v = weights[idx]
            if v < lo { lo = v }
            if v > hi { hi = v }
        }
        let mid = 0.5 * (lo + hi)
        let loEval = mid + (lo - mid)
        let hiEval = mid + (hi - mid)
        let scale = (hiEval - loEval) > 1e-12 ? (hiEval - loEval) / qMax : 0
        if scale > 0 {
            for idx in range {
                let q = min(max(((weights[idx] - loEval) / scale).rounded(), 0), qMax)
                quantized[idx] = loEval + q * scale
            }
        } else {
            for idx in range { quantized[idx] = loEval }
        }
    }

    private static func rtnQuantize(
        _ weights: [Float],
        rows: Int,
        cols: Int,
        bits: Int,
        groupSize: Int
    ) throws(BasaltError) -> [Float] {
        try requireFinite(weights)
        let qMax = Float((1 << bits) - 1)
        let gSize = min(groupSize, cols)
        var quantized = [Float](repeating: 0, count: weights.count)
        for r in 0 ..< rows {
            let rowStart = r * cols
            var cStart = 0
            while cStart < cols {
                let cEnd = min(cStart + gSize, cols)
                rtnQuantizeGroup(weights, range: (rowStart + cStart) ..< (rowStart + cEnd), qMax: qMax, into: &quantized)
                cStart = cEnd
            }
        }
        try requireFinite(quantized)
        return quantized
    }

    private static func applySpinQuantBlock(
        _ block: [Float],
        rows: Int,
        blockDim: Int,
        bits: Int,
        groupSize: Int
    ) throws(BasaltError) -> [Float] {
        try requireFinite(block)
        let rot = try SpinQuantRecipeCore.optimizeCayleyRotation(
            weights: block, rows: rows, cols: blockDim, steps: 8, learningRate: 0.25)
        let rotated = try SpinQuantRecipeCore.rotateWeights(weights: block, rows: rows, cols: blockDim, rotation: rot)
        let quantized = try rtnQuantize(rotated, rows: rows, cols: blockDim, bits: bits, groupSize: min(groupSize, blockDim))
        let restored = try SpinQuantRecipeCore.rotateWeights(
            weights: quantized, rows: rows, cols: blockDim, rotation: transpose(rot, dim: blockDim))
        try requireFinite(restored)
        return restored
    }

    private static func applySpinQuant(
        weights: [Float],
        rows: Int,
        cols: Int,
        bits: Int,
        groupSize: Int
    ) throws(BasaltError) -> [Float] {
        let (expected, overflow) = rows.multipliedReportingOverflow(by: cols)
        guard rows > 0, cols > 0, !overflow, weights.count == expected else {
            throw .modelConfigurationInvalid(path: "ptq", reason: "Weight count \(weights.count) does not match \(rows)x\(cols)")
        }
        guard (2 ... 8).contains(bits), groupSize > 0 else {
            throw .modelConfigurationInvalid(path: "ptq", reason: "Invalid SpinQuant bits or group size")
        }
        let blockDim = spinQuantBlockDim(cols: cols)
        guard blockDim > 1 else {
            return try rtnQuantize(weights, rows: rows, cols: cols, bits: bits, groupSize: groupSize)
        }
        if cols == blockDim {
            return try applySpinQuantBlock(weights, rows: rows, blockDim: blockDim, bits: bits, groupSize: groupSize)
        }
        var out = [Float](repeating: 0, count: weights.count)
        var block = [Float](repeating: 0, count: rows * blockDim)
        var c0 = 0
        while c0 < cols {
            for r in 0 ..< rows {
                let srcBase = r * cols + c0
                let dstBase = r * blockDim
                for k in 0 ..< blockDim { block[dstBase + k] = weights[srcBase + k] }
            }
            let restored = try applySpinQuantBlock(block, rows: rows, blockDim: blockDim, bits: bits, groupSize: groupSize)
            for r in 0 ..< rows {
                let dstBase = r * cols + c0
                let srcBase = r * blockDim
                for k in 0 ..< blockDim { out[dstBase + k] = restored[srcBase + k] }
            }
            c0 += blockDim
        }
        return out
    }
}

extension WeightConverter {
    package func runWithPTQRecipe(source: URL, output: URL, recipe: QuantizationRecipe) async throws -> Summary {
        try Self.checkOutput(output, source: source)
        let configURL = source.appending(component: "config.json")
        guard let sourceConfig = ModelCache.config(at: source) else {
            throw Failure.malformed("\(configURL.path) is missing or unreadable")
        }
        let layout = try SourceLayout(directory: source, config: sourceConfig, configData: Data(contentsOf: configURL))
        let config = resolvedPassthroughConfig(sourceConfig, layout: layout)
        try checkNF4Source(layout, source: source)
        let effectiveBase = PEFTBaseContext.detect(
            fromModelDirectory: source, assumeResidualBase: baseContext.assumeResidualBase)
        let lora = try adapter.map {
            try AdapterWeightMerger(
                directory: $0, keys: layout.shardOf, baseContext: effectiveBase,
                moeFuseMean: moeFuseMean, quantization: layout.quantization)
        }
        var converter = self
        converter.allowsBareStackedExperts = layout.allowsBareStackedExperts
        converter.requiresCanonicalDecode = Self.requiresCanonicalSourceDecode(config)
        if converter.adapterMergeMode == .zeroDequant && lora != nil {
            throw Failure.refused("zero-dequant merge cannot be combined with \(recipe.rawValue); use --quant-recipe rtn or --adapter-merge-mode dense-requant")
        }
        var bitPlan: BitPlan?
        if case .mixed(var mixed) = precision {
            let made = try converter.plan(layout, mixed)
            mixed.highLayers = made.highLayers
            converter.precision = .mixed(mixed)
            bitPlan = made
        }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        do {
            let injectedBiases = lora?.willInjectMissingBiases(existingKeys: layout.shardOf) ?? false
            try converter.copySidecars(from: source, to: output, config: config, hasInjectedBiases: injectedBiases)
            try Self.stampPTQRecipe(recipe, in: output)
            var summary = try await converter.streamWithPTQRecipe(layout, lora: lora, recipe: recipe, to: output)
            summary.plan = bitPlan
            return summary
        } catch {
            try? FileManager.default.removeItem(at: output)
            throw error
        }
    }

    private static func stampPTQRecipe(_ recipe: QuantizationRecipe, in output: URL) throws {
        let cfgURL = output.appending(component: "config.json")
        let data = try Data(contentsOf: cfgURL)
        var json = (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        json["basalt_ptq_recipe"] = recipe.rawValue
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys]).write(to: cfgURL)
    }

    private func streamWithPTQRecipe(
        _ layout: SourceLayout,
        lora: AdapterWeightMerger?,
        recipe: QuantizationRecipe,
        to output: URL
    ) async throws -> Summary {
        var writer = ShardWriter(directory: output, maxBytes: maxShardBytes, metadata: ["format": format == .hf ? "pt" : "mlx"])
        var summary = Summary()
        for shard in layout.shards {
            try Task.checkCancellation()
            var arrays = try loadArrays(url: shard)
            for key in arrays.keys.sorted() where !layout.isCompanion(key) {
                try Task.checkCancellation()
                guard let tensor = arrays.removeValue(forKey: key) else { continue }
                let packed = try layout.packed(key, taking: &arrays)
                let baseOutputs = try await convertPTQTensor(
                    key, tensor, packed: packed, lora: lora,
                    sourceQuantized: layout.quantization != nil, recipe: recipe)
                let outputs = try Self.appendingInjectedBias(
                    key: key, outputs: baseOutputs, lora: lora, layout: layout,
                    biasDType: biasFallbackDType(packed: packed, tensor: tensor))
                noteGroupChoice(key, tensor, packed: packed, sourceQuantized: layout.quantization != nil, into: &summary)
                let rawInputs = [tensor, packed?.scales, packed?.biases, packed?.globalScale].compactMap { $0 }
                summary.tensors += rawInputs.count
                summary.bytesBefore += rawInputs.reduce(0) { $0 + $1.nbytes }
                summary.outputTensors += outputs.count
                summary.bytesAfter += outputs.values.reduce(0) { $0 + $1.nbytes }
                try writer.add(outputs)
            }
        }
        try Task.checkCancellation()
        summary.shards = try writer.finish()
        try finishGroupChoices(summary, output: output)
        return summary
    }
}

extension WeightConverter {
    private func convertPTQTensor(
        _ key: String,
        _ tensor: MLXArray,
        packed: PackedWeight?,
        lora: AdapterWeightMerger?,
        sourceQuantized: Bool,
        recipe: QuantizationRecipe
    ) async throws -> [String: MLXArray] {
        let isWeight = key.hasSuffix(".weight")
        let base = isWeight ? String(key.dropLast(".weight".count)) : key
        let special = specialFormat(key, tensor, packed: packed, sourceQuantized: sourceQuantized)
        let target = targetQuantization(key, tensor, packed: packed, sourceQuantized: sourceQuantized)
        let isSpecialPrecision = specialPrecisionActive
        guard isWeight, special != nil || (!isSpecialPrecision && target != nil) else {
            return try convert(key, tensor, packed: packed, lora: lora, sourceQuantized: sourceQuantized)
        }
        var weight = Self.dense(tensor, packed)
        if let extra = lora?.extras[key] {
            guard extra.shape == weight.shape else {
                throw Failure.malformed("LongLoRA extra weight '\(key)' shape \(extra.shape) does not match source \(weight.shape)")
            }
            weight = extra.asType(weight.dtype)
        } else if let lora, lora.hasWeightTransform(for: base) {
            weight = try lora.mergedWeight(weight, base: base)
        }
        guard weight.dtype.isFloatingPoint, weight.ndim == 2 || weight.ndim == 3 else {
            throw BasaltError.modelConfigurationInvalid(
                path: key,
                reason: "PTQ recipe '\(recipe.rawValue)' requires floating-point rank-2 or rank-3 tensor, got \(weight.dtype) \(weight.shape)")
        }
        let (bits, groupSize) = ptqBitsAndGroup(special: special, target: target)
        let preprocessed: MLXArray
        if weight.ndim == 2 {
            preprocessed = try await PTQWeightPreprocessor.apply(
                weight: weight, recipe: recipe, bits: bits, groupSize: groupSize)
        } else {
            var slices: [MLXArray] = []
            slices.reserveCapacity(weight.dim(0))
            for expert in 0 ..< weight.dim(0) {
                slices.append(try await PTQWeightPreprocessor.apply(
                    weight: weight[expert], recipe: recipe, bits: bits, groupSize: groupSize))
            }
            preprocessed = stacked(slices, axis: 0)
        }
        if let special { return encodedSpecial(special, weight: preprocessed, base: base) }
        guard let target else { return [key: cast(preprocessed)] }
        return encodeQuantizedTarget(preprocessed, target: target, packed: packed, base: base)
    }

    private var specialPrecisionActive: Bool {
        switch precision {
        case .nf4, .mxfp4, .nvfp4, .source, .dense: true
        case .affine, .mixed: false
        }
    }

    private func ptqBitsAndGroup(special: SpecialFormat?, target: BaseConfiguration.Quantization?) -> (Int, Int) {
        if let special {
            switch special {
            case .nf4(let g): return (4, g)
            case .mxfp4: return (4, 32)
            case .nvfp4: return (4, 16)
            }
        }
        if let target { return (target.bits, target.groupSize) }
        return (4, 64)
    }
}
