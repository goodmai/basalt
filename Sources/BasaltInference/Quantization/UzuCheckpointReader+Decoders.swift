import BasaltCore
import Foundation
import MLX

package struct UzuMatrixDecodeRequest: Sendable {
    package let spec: UzuWeightMatrixSpec
    package let prefix: String
    package let expectedCols: Int?
    package let dtype: DType
    package let preserveInputOutputForEmbedding: Bool

    package init(
        spec: UzuWeightMatrixSpec,
        prefix: String,
        expectedCols: Int? = nil,
        dtype: DType = .bfloat16,
        preserveInputOutputForEmbedding: Bool = false
    ) {
        self.spec = spec
        self.prefix = prefix
        self.expectedCols = expectedCols
        self.dtype = dtype
        self.preserveInputOutputForEmbedding = preserveInputOutputForEmbedding
    }
}

extension UzuCheckpointReader {
    package static func decodeSpecMatrix(
        _ request: UzuMatrixDecodeRequest,
        arrays: [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) -> MLXArray {
        let outputInput = try decodeToOutputInput(
            spec: request.spec,
            prefix: request.prefix,
            expectedCols: request.expectedCols,
            arrays: arrays,
            consumed: &consumed)
        let arranged = request.preserveInputOutputForEmbedding
            ? outputInput.swappedAxes(-1, -2)
            : outputInput
        let result = arranged.dtype == request.dtype ? arranged : arranged.asType(request.dtype)
        if request.spec.isD4S4, !MLX.all(MLX.isFinite(result)).item(Bool.self) {
            throw .modelConfigurationInvalid(path: request.prefix, reason: "D4S4 output exceeds the requested precision")
        }
        return result
    }

    static func decodeToOutputInput(
        spec: UzuWeightMatrixSpec,
        prefix: String,
        expectedCols: Int?,
        arrays: [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) -> MLXArray {
        switch spec {
        case .fullPrecision(let layout):
            let w = try requireTensor(joinKey(prefix, "weights"), in: arrays, consumed: &consumed).asType(.float32)
            return applyOutputInputLayout(w, layout: layout)
        case .d4s4(let layout):
            return try decodeD4S4(prefix: prefix, layout: layout, hasImplicitHadamard: true, arrays: arrays, consumed: &consumed)
        case .lattice(let kind, let layout):
            guard kind == "d4" else {
                throw .modelConfigurationInvalid(path: prefix, reason: "Unsupported lattice kind")
            }
            return try decodeD4S4(prefix: prefix, layout: layout, hasImplicitHadamard: false, arrays: arrays, consumed: &consumed)
        case .qtipGaussian, .qtipGaussianExperts:
            return try decodeQtipSpec(spec: spec, prefix: prefix, arrays: arrays, consumed: &consumed)
        case .hybrid(let inner, let adapter, let incoherence):
            let hybrid = HybridDecodeSpec(
                quantizedSpec: inner, adapterSpec: adapter, incoherenceSpec: incoherence, expectedCols: expectedCols)
            return try decodeHybrid(hybrid, prefix: prefix, arrays: arrays, consumed: &consumed)
        case .int, .mlx, .microfloat, .interleavedRows, .outputStack:
            return try decodePackedOrComposite(
                spec: spec, prefix: prefix, expectedCols: expectedCols, arrays: arrays, consumed: &consumed)
        }
    }

    static func joinKey(_ prefix: String, _ name: String) -> String {
        prefix.isEmpty ? name : "\(prefix).\(name)"
    }

    static func requireTensor(
        _ key: String,
        in arrays: [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) -> MLXArray {
        guard let tensor = arrays[key] else {
            throw .modelConfigurationInvalid(path: key, reason: "Missing required tensor '\(key)'")
        }
        consumed.insert(key)
        return tensor
    }

    static func applyOutputInputLayout(_ tensor: MLXArray, layout: UzuMatrixLayout) -> MLXArray {
        switch layout {
        case .outputInput: tensor
        case .inputOutput: tensor.ndim >= 2 ? tensor.swappedAxes(-1, -2) : tensor
        }
    }
}

extension UzuCheckpointReader {
    private static func decodeD4S4(
        prefix: String,
        layout: UzuMatrixLayout,
        hasImplicitHadamard: Bool,
        arrays: [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) -> MLXArray {
        let codes = try requireTensor(joinKey(prefix, "codes"), in: arrays, consumed: &consumed)
        let rowScales = try requireTensor(joinKey(prefix, "row_scales"), in: arrays, consumed: &consumed)
        let ladderIndices = try requireTensor(joinKey(prefix, "ladder_indices"), in: arrays, consumed: &consumed)
        let ladder = try requireTensor(joinKey(prefix, "ladder"), in: arrays, consumed: &consumed)
        let table = try requireTensor(joinKey(prefix, "table"), in: arrays, consumed: &consumed)
        guard codes.ndim == 2, codes.dtype == .uint8, codes.dim(0) > 0, codes.dim(1) > 0,
              codes.dim(1) <= Int(Int32.max) / D4S4Constants.valuesPerCode,
              codes.dim(1).isMultiple(of: D4S4Constants.columnsPerLadderIndexByte / D4S4Constants.valuesPerCode) else {
            throw .modelConfigurationInvalid(path: prefix, reason: "Invalid D4S4 codes")
        }
        let rows = codes.dim(0)
        let columns = codes.dim(1) * D4S4Constants.valuesPerCode
        guard rowScales.shape == [rows], NF4Metal.dtypes.contains(rowScales.dtype),
              ladderIndices.shape == [rows, columns / D4S4Constants.columnsPerLadderIndexByte],
              ladderIndices.dtype == .uint8, ladder.shape == [D4S4Constants.ladderSize],
              NF4Metal.dtypes.contains(ladder.dtype), table.dtype == .int8,
              table.shape == [D4S4Constants.codebookSize, D4S4Constants.valuesPerCode] else {
            throw .modelConfigurationInvalid(path: prefix, reason: "Invalid D4S4 companions")
        }
        let factors = try loadD4S4Factors(
            prefix, columns: columns, rotated: hasImplicitHadamard, arrays: arrays, consumed: &consumed)
        eval(codes, rowScales, ladderIndices, ladder, table)
        let payload = D4S4Payload(
            codes: codes.asArray(UInt8.self),
            rowScales: rowScales.asType(.float32).asArray(Float.self),
            ladderIndices: ladderIndices.asArray(UInt8.self),
            ladder: ladder.asType(.float32).asArray(Float.self),
            table: table.asArray(Int8.self),
            shape: D4S4Shape(rows: rows, columns: columns))
        var decoded = MLXArray(try D4S4MathCore.dequantizeRows(payload), [rows, columns])
        if let factors {
            decoded = FusedKroneckerRHT.blockHadamardInverse(
                decoded, signs: factors, blockSize: D4S4Constants.hadamardBlockSize)
        }
        return applyOutputInputLayout(decoded, layout: layout)
    }

    private static func loadD4S4Factors(
        _ prefix: String,
        columns: Int,
        rotated: Bool,
        arrays: [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) -> MLXArray? {
        let key = joinKey(prefix, "output_hadamard_factors")
        guard rotated else {
            guard arrays[key] == nil else {
                throw .weightsCorrupted(path: key, reason: "Unexpected D4S4 Hadamard factors for unrotated lattice")
            }
            return nil
        }
        let factors = try requireTensor(key, in: arrays, consumed: &consumed)
        guard factors.shape == [columns] else {
            throw .weightsCorrupted(path: key, reason: "D4S4 Hadamard factors width mismatch")
        }
        try D4S4Storage.validateFactors(factors, path: key, headersOnly: false)
        return factors
    }

    private static func decodeQtipSpec(
        spec: UzuWeightMatrixSpec,
        prefix: String,
        arrays: [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) -> MLXArray {
        switch spec {
        case .qtipGaussian(let vw, let tb, let rc, let cb, let layout, let tape):
            return try decodeQtipGaussian(
                tapeLayout: QtipTapeLayout(vectorWidth: vw, transitionBits: tb, restartColumns: rc, tape: tape),
                codebook: cb, layout: layout, prefix: prefix, arrays: arrays, consumed: &consumed)
        case .qtipGaussianExperts(let vw, let tbs, let rc, let cb, let layout, let tape):
            let params = QtipExpertsSpecParams(
                vectorWidth: vw, transitionBits: tbs, restartColumns: rc, tape: tape, codebook: cb, layout: layout)
            return try decodeQtipGaussianExperts(params, prefix: prefix, arrays: arrays, consumed: &consumed)
        default:
            throw .modelConfigurationInvalid(path: prefix, reason: "Expected QtipGaussian spec")
        }
    }

    private static func decodeQtipGaussian(
        tapeLayout: QtipTapeLayout,
        codebook: UzuTrellisCodebook,
        layout: UzuMatrixLayout,
        prefix: String,
        arrays: [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) -> MLXArray {
        try QtipGaussianMathCore.validate(tapeLayout)
        let codes = try requireTensor(joinKey(prefix, "codes"), in: arrays, consumed: &consumed).asType(.uint8)
        let scales = try requireTensor(joinKey(prefix, "scales"), in: arrays, consumed: &consumed).asType(.float32)
        guard codes.ndim == 2, scales.ndim == 1 else {
            throw .modelConfigurationInvalid(path: prefix, reason: "QtipGaussian expects 2D codes and 1D scales")
        }
        let (rows, rowBytes) = (codes.dim(0), codes.dim(1))
        let columns = try inferQtipColumns(rowBytes: rowBytes, layout: tapeLayout)
        eval(codes, scales)
        let floats = try QtipGaussianMathCore.dequantizeRows(
            codes: codes.asArray(UInt8.self),
            rowScales: scales.asArray(Float.self),
            rows: rows,
            columns: columns,
            layout: tapeLayout,
            codebook: codebook)
        return applyOutputInputLayout(MLXArray(floats, [rows, columns]), layout: layout)
    }
}

extension UzuCheckpointReader {
    private struct QtipExpertsSpecParams {
        let vectorWidth: Int
        let transitionBits: [Int]
        let restartColumns: Int
        let tape: Int
        let codebook: UzuTrellisCodebook
        let layout: UzuMatrixLayout
    }

    private struct HybridDecodeSpec {
        let quantizedSpec: UzuWeightMatrixSpec
        let adapterSpec: UzuWeightMatrixSpec?
        let incoherenceSpec: UzuIncoherenceSpec?
        let expectedCols: Int?
    }

    private static func decodeQtipGaussianExperts(
        _ params: QtipExpertsSpecParams,
        prefix: String,
        arrays: [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) -> MLXArray {
        guard !params.transitionBits.isEmpty else {
            throw .modelConfigurationInvalid(path: prefix, reason: "QtipGaussianExperts requires non-empty transition_bits")
        }
        for tb in params.transitionBits {
            let layout = QtipTapeLayout(
                vectorWidth: params.vectorWidth, transitionBits: tb,
                restartColumns: params.restartColumns, tape: params.tape)
            try QtipGaussianMathCore.validate(layout, allowExpertRange: true)
        }
        let codes = try requireTensor(joinKey(prefix, "codes"), in: arrays, consumed: &consumed).asType(.uint8).reshaped(-1)
        let scales = try requireTensor(joinKey(prefix, "scales"), in: arrays, consumed: &consumed).asType(.float32)
        guard scales.ndim == 2, scales.dim(0) == params.transitionBits.count else {
            throw .modelConfigurationInvalid(path: prefix, reason: "QtipGaussianExperts scales shape mismatch")
        }
        let (experts, rows) = (scales.dim(0), scales.dim(1))
        eval(codes, scales)
        let allCodes = codes.asArray(UInt8.self)
        let allScales = scales.asArray(Float.self)
        let columns = try inferExpertColumns(
            totalBytes: allCodes.count, rows: rows, vectorWidth: params.vectorWidth, transitionBits: params.transitionBits)
        var offset = 0
        var expertSlices: [MLXArray] = []
        expertSlices.reserveCapacity(experts)
        for expert in 0 ..< experts {
            let tb = params.transitionBits[expert]
            let tapeLayout = QtipTapeLayout(
                vectorWidth: params.vectorWidth, transitionBits: tb,
                restartColumns: params.restartColumns, tape: params.tape)
            let byteCount = rows * (try QtipGaussianMathCore.codeRowBytes(tapeLayout, columns: columns))
            guard offset + byteCount <= allCodes.count else {
                throw .modelConfigurationInvalid(path: prefix, reason: "QtipGaussianExperts code slab truncated at expert \(expert)")
            }
            let sliceCodes = Array(allCodes[offset ..< (offset + byteCount)])
            let sliceScales = Array(allScales[(expert * rows) ..< ((expert + 1) * rows)])
            let floats = try QtipGaussianMathCore.dequantizeRows(
                codes: sliceCodes, rowScales: sliceScales, rows: rows, columns: columns,
                layout: tapeLayout, codebook: params.codebook)
            expertSlices.append(MLXArray(floats, [rows, columns]))
            offset += byteCount
        }
        guard offset == allCodes.count else {
            throw .modelConfigurationInvalid(path: prefix, reason: "QtipGaussianExperts code slab has trailing unused bytes")
        }
        return applyOutputInputLayout(stacked(expertSlices, axis: 0), layout: params.layout)
    }

    private static func inferQtipColumns(rowBytes: Int, layout: QtipTapeLayout) throws(BasaltError) -> Int {
        if layout.restartColumns == 0 {
            let totalBitsLower = max(0, (rowBytes - 1) * 8)
            let totalBitsUpper = rowBytes * 8
            let overhead = QtipGaussianMathCore.stateBits - layout.transitionBits
            let lo = max(1, (totalBitsLower - overhead) / layout.transitionBits)
            let hi = max(1, (totalBitsUpper - overhead) / layout.transitionBits + 1)
            for steps in lo ... hi {
                let cols = steps * layout.vectorWidth
                if let expected = try? QtipGaussianMathCore.codeRowBytes(layout, columns: cols), expected == rowBytes {
                    return cols
                }
            }
        } else {
            for blocks in 1 ... max(1, rowBytes) {
                let cols = blocks * layout.restartColumns
                if let expected = try? QtipGaussianMathCore.codeRowBytes(layout, columns: cols), expected == rowBytes {
                    return cols
                }
            }
        }
        throw .modelConfigurationInvalid(path: "qtip_gaussian", reason: "Could not infer column count from row_bytes=\(rowBytes)")
    }

    private static func inferExpertColumns(
        totalBytes: Int,
        rows: Int,
        vectorWidth: Int,
        transitionBits: [Int]
    ) throws(BasaltError) -> Int {
        guard rows > 0 else {
            throw .modelConfigurationInvalid(path: "qtip_gaussian_experts", reason: "rows must be positive")
        }
        let approx = (totalBytes * 8 * vectorWidth) / max(1, rows * transitionBits.reduce(0, +))
        let lower = max(vectorWidth, approx - 64)
        let upper = approx + 64
        for cols in lower ... upper where cols.isMultiple(of: vectorWidth) {
            var sum = 0
            for tb in transitionBits {
                let tapeLayout = QtipTapeLayout(vectorWidth: vectorWidth, transitionBits: tb, restartColumns: 0)
                let rb = try QtipGaussianMathCore.codeRowBytes(tapeLayout, columns: cols)
                sum += rows * rb
            }
            if sum == totalBytes { return cols }
        }
        throw .modelConfigurationInvalid(path: "qtip_gaussian_experts", reason: "Could not infer columns from slab size \(totalBytes)")
    }
}

extension UzuCheckpointReader {
    package static func toLAMQTrellisLinear(
        spec: UzuWeightMatrixSpec,
        prefix: String,
        arrays: [String: MLXArray],
        consumed: inout Set<String>,
        seed: UInt64 = 0
    ) throws(BasaltError) -> LAMQTrellisLinear {
        let dense = try decodeToOutputInput(
            spec: spec, prefix: prefix, expectedCols: nil, arrays: arrays, consumed: &consumed)
        let inFeatures = dense.dim(-1)
        guard dense.ndim == 2, SylvesterPaleyRHT.supports(inFeatures) else {
            throw .modelConfigurationInvalid(path: prefix, reason: "LAMQTrellisLinear requires 2D RHT-compatible input dim")
        }
        return LAMQTrellisLinear.quantize(weight: dense, format: .rtr2, seed: seed)
    }

    private static func decodeHybrid(
        _ spec: HybridDecodeSpec,
        prefix: String,
        arrays: [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) -> MLXArray {
        guard spec.adapterSpec == nil else {
            throw .modelConfigurationInvalid(path: prefix, reason: "HybridSpec adapter_spec is unsupported")
        }
        let quantizedSub = joinKey(prefix, "quantized")
        let hasQuantizedSub = arrays.keys.contains { $0.hasPrefix(quantizedSub + ".") }
        let subPrefix = (spec.incoherenceSpec != nil || hasQuantizedSub) ? quantizedSub : prefix
        var weight = try decodeToOutputInput(
            spec: spec.quantizedSpec, prefix: subPrefix, expectedCols: spec.expectedCols,
            arrays: arrays, consumed: &consumed).asType(.float32)
        guard let incoherenceSpec = spec.incoherenceSpec else { return weight }
        let signsPrefix = joinKey(prefix, "incoherence_signs")
        switch incoherenceSpec {
        case .hadamard(let blockSize, let mode):
            if mode == .output || mode == .inputOutput {
                let outSigns = try requireTensor(joinKey(signsPrefix, "output_signs"), in: arrays, consumed: &consumed)
                weight = applyOutputAxisHadamardInverse(weight, signs: outSigns, blockSize: blockSize)
            }
            if mode == .input || mode == .inputOutput {
                let inSigns = try requireTensor(joinKey(signsPrefix, "input_signs"), in: arrays, consumed: &consumed)
                weight = applyInputAxisHadamardInverse(weight, signs: inSigns, blockSize: blockSize)
            }
        case .kronecker(let mode):
            let signs = try requireTensor(joinKey(signsPrefix, "signs"), in: arrays, consumed: &consumed)
            let ortho = try requireTensor(joinKey(signsPrefix, "orthogonal_factor"), in: arrays, consumed: &consumed)
            weight = try unprocessKronecker(weight, signs: signs, orthogonalFactor: ortho, mode: mode, path: prefix)
        }
        return weight
    }

    private static func applyInputAxisHadamardInverse(_ weight: MLXArray, signs: MLXArray, blockSize: Int) -> MLXArray {
        if signs.ndim == 1, signs.size == weight.dim(-1) {
            return FusedKroneckerRHT.blockHadamardInverse(weight, signs: signs, blockSize: blockSize)
        }
        let scale = 1.0 / Float(blockSize).squareRoot()
        let h = hadamardTransform(weight.asType(.float32).reshaped(-1, blockSize), scale: scale).reshaped(weight.shape)
        let expandedSigns = signs.ndim == 2 && weight.ndim == 3 ? signs.expandedDimensions(axis: -2) : signs
        return h * expandedSigns.asType(.float32)
    }

    private static func applyOutputAxisHadamardInverse(_ weight: MLXArray, signs: MLXArray, blockSize: Int) -> MLXArray {
        let swapped = weight.swappedAxes(-1, -2)
        let restored = applyInputAxisHadamardInverse(swapped, signs: signs, blockSize: blockSize)
        return restored.swappedAxes(-1, -2)
    }

    private static func unprocessKronecker(
        _ weight: MLXArray,
        signs: MLXArray,
        orthogonalFactor: MLXArray,
        mode: UzuIncoherenceProcessingMode,
        path: String
    ) throws(BasaltError) -> MLXArray {
        guard mode != .inputOutput else {
            throw .modelConfigurationInvalid(path: path, reason: "KroneckerSpec acts on one axis only")
        }
        let working = mode == .output ? weight.swappedAxes(-1, -2) : weight
        let unrotated = try applyLalamoKroneckerUnrotate(working, signs: signs, orthogonalFactor: orthogonalFactor, path: path)
        return mode == .output ? unrotated.swappedAxes(-1, -2) : unrotated
    }

    private static func applyLalamoKroneckerUnrotate(
        _ values: MLXArray,
        signs: MLXArray,
        orthogonalFactor: MLXArray,
        path: String
    ) throws(BasaltError) -> MLXArray {
        guard orthogonalFactor.ndim == 2, orthogonalFactor.dim(0) == orthogonalFactor.dim(1) else {
            throw .modelConfigurationInvalid(path: path, reason: "Invalid Kronecker orthogonal_factor shape \(orthogonalFactor.shape)")
        }
        let order = orthogonalFactor.dim(0)
        let channels = values.dim(-1)
        guard order > 0, channels > 0, channels.isMultiple(of: order) else {
            throw .modelConfigurationInvalid(path: path, reason: "Kronecker channels \(channels) not divisible by order \(order)")
        }
        let width = channels / order
        guard (width & (width - 1)) == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "Kronecker width \(width) must be a power of 2")
        }
        let leadShape = Array(values.shape.dropLast())
        let rows = values.size / channels
        let reshaped = values.asType(.float32).reshaped(rows, width, order).transposed(0, 2, 1)
        let h = hadamardTransform(reshaped.reshaped(-1, width), scale: 1.0 / Float(width).squareRoot())
        let hBack = h.reshaped(rows, order, width).transposed(0, 2, 1)
        let transformed: MLXArray
        if order == 1 {
            let factor = orthogonalFactor.asType(.float32).reshaped(1, 1, 1)
            transformed = (hBack * factor).reshaped(leadShape + [channels])
        } else {
            transformed = matmul(hBack, orthogonalFactor.asType(.float32)).reshaped(leadShape + [channels])
        }
        return transformed * signs.asType(.float32)
    }
}
