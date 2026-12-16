import BasaltCore
import Foundation
import MLX

fileprivate struct PackedScalarDecodeSpec {
    let bits: Int
    let groupSize: Int
    let isSymmetric: Bool
    let layout: UzuMatrixLayout
    let path: String
}

fileprivate struct ParamPlaneQuery {
    let rows: Int
    let groups: Int
    let layout: UzuMatrixLayout
    let packedBits: Int?
    let path: String
}

fileprivate struct MicrofloatDecodeSpec {
    let bits: Int
    let groupSize: Int
    let scaleMode: UzuMicrofloatScaleMode
    let layout: UzuMatrixLayout
}

fileprivate struct InterleavedRecordRequest {
    let records: MLXArray
    let rows: Int
    let rowBytes: Int
    let quantSpec: UzuWeightMatrixSpec
    let floatDType: DType
    let floatByteWidth: Int
    let expectedCols: Int?
    let path: String
}

fileprivate struct InterleavedWidthQuery {
    let rowBytes: Int
    let bits: Int
    let groupSize: Int
    let floatByteWidth: Int
    let hasBiases: Bool
    let hasZeroPoints: Bool
    let expectedCols: Int?
    let path: String
}

extension UzuCheckpointReader {
    static func decodePackedOrComposite(
        spec: UzuWeightMatrixSpec,
        prefix: String,
        expectedCols: Int?,
        arrays: [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) -> MLXArray {
        switch spec {
        case .int(let bits, let groupSize, let isSymmetric, let layout):
            let w = try requireTensor(joinKey(prefix, "weights"), in: arrays, consumed: &consumed)
            let s = try requireTensor(joinKey(prefix, "scales"), in: arrays, consumed: &consumed)
            let zp = isSymmetric ? nil : try requireTensor(joinKey(prefix, "zero_points"), in: arrays, consumed: &consumed)
            let params = PackedScalarDecodeSpec(
                bits: bits, groupSize: groupSize, isSymmetric: isSymmetric, layout: layout, path: prefix)
            return try decodeIntFromTensors(weights: w, scales: s, zeroPoints: zp, spec: params)
        case .mlx(let bits, let groupSize, let layout):
            let w = try requireTensor(joinKey(prefix, "weights"), in: arrays, consumed: &consumed)
            let s = try requireTensor(joinKey(prefix, "scales"), in: arrays, consumed: &consumed)
            let b = try requireTensor(joinKey(prefix, "biases"), in: arrays, consumed: &consumed)
            let params = PackedScalarDecodeSpec(
                bits: bits, groupSize: groupSize, isSymmetric: false, layout: layout, path: prefix)
            return try decodeMLXFromTensors(weights: w, scales: s, biases: b, spec: params)
        case .microfloat(let bits, let groupSize, let scaleMode, let layout):
            let micro = MicrofloatDecodeSpec(bits: bits, groupSize: groupSize, scaleMode: scaleMode, layout: layout)
            return try decodeMicrofloat(micro, prefix: prefix, arrays: arrays, consumed: &consumed)
        case .interleavedRows(let quantSpec, let floatDType):
            return try decodeInterleavedRows(
                prefix: prefix, quantSpec: quantSpec, floatDType: floatDType,
                expectedCols: expectedCols, arrays: arrays, consumed: &consumed)
        case .outputStack(let parts, let hasRowPositions):
            return try decodeOutputStack(
                prefix: prefix, parts: parts, hasRowPositions: hasRowPositions,
                expectedCols: expectedCols, arrays: arrays, consumed: &consumed)
        default:
            throw .modelConfigurationInvalid(path: prefix, reason: "Unexpected matrix spec in packed decoder")
        }
    }

    private static func unpackUnsignedBits(
        _ packed: MLXArray,
        bits: Int,
        unpackedLastDim: Int,
        path: String
    ) throws(BasaltError) -> MLXArray {
        if packed.dtype == .int8 {
            return packed.asType(.float32)
        }
        guard [1, 2, 4, 8].contains(bits) else {
            throw .modelConfigurationInvalid(path: path, reason: "Unsupported packed bit width \(bits)")
        }
        if bits == 8 {
            return packed.asType(.uint8).asType(.float32)
        }
        let perByte = 8 / bits
        let lead = Array(packed.shape.dropLast())
        let shiftVals = (0 ..< perByte).map { UInt32($0 * bits) }
        let shifts = MLXArray(shiftVals)
        let expanded = packed.asType(.uint8).asType(.uint32).expandedDimensions(axis: -1)
        let mask = UInt32((1 << bits) - 1)
        let unpacked = ((expanded >> shifts) & mask).reshaped(lead + [packed.dim(-1) * perByte])
        return unpacked[.ellipsis, 0 ..< unpackedLastDim].asType(.float32)
    }

    private static func decodeQuantParamPlane(_ raw: MLXArray, query: ParamPlaneQuery) throws(BasaltError) -> MLXArray {
        let lead = Array(raw.shape.dropLast(2))
        switch query.layout {
        case .inputOutput:
            if let bits = query.packedBits {
                return try unpackUnsignedBits(raw, bits: bits, unpackedLastDim: query.groups, path: query.path)
            }
            return raw.asType(.float32)
        case .outputInput:
            let paddedRows = ((query.rows + 3) / 4) * 4
            let plane: MLXArray = if let bits = query.packedBits {
                try unpackUnsignedBits(raw, bits: bits, unpackedLastDim: paddedRows, path: query.path)
            } else {
                raw.asType(.float32)
            }
            guard plane.ndim >= 2, plane.dim(-2) == query.groups, plane.dim(-1) >= query.rows else {
                throw .modelConfigurationInvalid(
                    path: query.path,
                    reason: "Invalid GroupOutput param shape \(plane.shape) for rows=\(query.rows), groups=\(query.groups)")
            }
            let sliced = plane[.ellipsis, 0 ..< query.groups, 0 ..< query.rows]
            return sliced.swappedAxes(-1, -2).reshaped(lead + [query.rows, query.groups])
        }
    }
}

extension UzuCheckpointReader {
    private static func decodeIntFromTensors(
        weights: MLXArray,
        scales: MLXArray,
        zeroPoints: MLXArray?,
        spec: PackedScalarDecodeSpec
    ) throws(BasaltError) -> MLXArray {
        guard weights.ndim >= 2, spec.groupSize > 0, [2, 4, 8].contains(spec.bits) else {
            throw .modelConfigurationInvalid(
                path: spec.path, reason: "Invalid IntSpec bits=\(spec.bits) groupSize=\(spec.groupSize)")
        }
        let rows = weights.dim(-2)
        let columns = weights.dim(-1) * (8 / spec.bits)
        let groups = (columns + spec.groupSize - 1) / spec.groupSize
        let codes = try unpackUnsignedBits(weights, bits: spec.bits, unpackedLastDim: columns, path: spec.path)
        let scaleQuery = ParamPlaneQuery(
            rows: rows, groups: groups, layout: spec.layout, packedBits: nil, path: spec.path)
        let scalePlane = try decodeQuantParamPlane(scales, query: scaleQuery)
        let zpPlane: MLXArray
        if spec.isSymmetric {
            zpPlane = MLXArray(Float(1 << (spec.bits - 1)), dtype: .float32)
        } else if let zeroPoints {
            let zpQuery = ParamPlaneQuery(
                rows: rows, groups: groups, layout: spec.layout, packedBits: spec.bits, path: spec.path)
            zpPlane = try decodeQuantParamPlane(zeroPoints, query: zpQuery)
        } else {
            throw .modelConfigurationInvalid(path: spec.path, reason: "Asymmetric IntSpec requires zero_points")
        }
        let expandedScales = repeated(scalePlane, count: spec.groupSize, axis: -1)[.ellipsis, 0 ..< columns]
        let expandedZP = spec.isSymmetric
            ? zpPlane
            : repeated(zpPlane, count: spec.groupSize, axis: -1)[.ellipsis, 0 ..< columns]
        return applyOutputInputLayout((codes - expandedZP) * expandedScales, layout: spec.layout)
    }

    private static func decodeMLXFromTensors(
        weights: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        spec: PackedScalarDecodeSpec
    ) throws(BasaltError) -> MLXArray {
        guard weights.ndim >= 2, spec.groupSize > 0, [1, 2, 4, 8].contains(spec.bits) else {
            throw .modelConfigurationInvalid(
                path: spec.path, reason: "Invalid MLXSpec bits=\(spec.bits) groupSize=\(spec.groupSize)")
        }
        let rows = weights.dim(-2)
        let columns = weights.dim(-1) * (8 / spec.bits)
        let groups = (columns + spec.groupSize - 1) / spec.groupSize
        let codes = try unpackUnsignedBits(weights, bits: spec.bits, unpackedLastDim: columns, path: spec.path)
        let query = ParamPlaneQuery(rows: rows, groups: groups, layout: spec.layout, packedBits: nil, path: spec.path)
        let scalePlane = try decodeQuantParamPlane(scales, query: query)
        let biasPlane = try decodeQuantParamPlane(biases, query: query)
        let expandedScales = repeated(scalePlane, count: spec.groupSize, axis: -1)[.ellipsis, 0 ..< columns]
        let expandedBiases = repeated(biasPlane, count: spec.groupSize, axis: -1)[.ellipsis, 0 ..< columns]
        return applyOutputInputLayout(codes * expandedScales + expandedBiases, layout: spec.layout)
    }
}

extension UzuCheckpointReader {
    private static let e2m1Table: [Float] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]

    private static func decodeMicrofloat(
        _ spec: MicrofloatDecodeSpec,
        prefix: String,
        arrays: [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) -> MLXArray {
        guard spec.bits == 4, spec.groupSize > 0 else {
            throw .modelConfigurationInvalid(path: prefix, reason: "MicrofloatSpec requires 4 bits and positive group_size")
        }
        let weights = try requireTensor(joinKey(prefix, "weights"), in: arrays, consumed: &consumed)
        let rawScales = try requireTensor(joinKey(prefix, "scales"), in: arrays, consumed: &consumed)
        let gsKey = joinKey(prefix, "global_scale")
        let globalScale = arrays[gsKey]
        if globalScale != nil { consumed.insert(gsKey) }
        guard weights.ndim >= 2 else {
            throw .modelConfigurationInvalid(path: prefix, reason: "MicrofloatSpec requires >= 2D weights")
        }
        let columns = weights.dim(-1) * 2
        let indices = try unpackUnsignedBits(weights, bits: 4, unpackedLastDim: columns, path: prefix).asType(.int32)
        let values = MLXArray(e2m1Table).take(indices.reshaped(-1), axis: 0).reshaped(indices.shape)
        let scales: MLXArray
        switch spec.scaleMode {
        case .mxfp4:
            let rawExp = rawScales.asType(.uint8).asType(.float32)
            scales = MLX.where(rawExp .== Float(255), MLXArray(Float.nan), pow(Float(2.0), rawExp - Float(127.0)))
        case .nvfp4:
            scales = rawScales.dtype == .uint8 ? fromFP8(rawScales, dtype: .float32) : rawScales.asType(.float32)
        }
        var expandedScales = repeated(scales, count: spec.groupSize, axis: -1)[.ellipsis, 0 ..< columns]
        if let globalScale {
            let gs = globalScale.asType(.float32)
            let reshapedGS = gs.ndim == 0 ? gs.reshaped([]) : gs.reshaped(gs.shape + [1, 1])
            expandedScales = expandedScales * reshapedGS
        }
        return applyOutputInputLayout(values * expandedScales, layout: spec.layout)
    }

    private static func decodeInterleavedRows(
        prefix: String,
        quantSpec: UzuWeightMatrixSpec?,
        floatDType: UzuFloatDType,
        expectedCols: Int?,
        arrays: [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) -> MLXArray {
        let records = try requireTensor(joinKey(prefix, "records"), in: arrays, consumed: &consumed).asType(.uint8)
        guard records.ndim == 2 else {
            throw .modelConfigurationInvalid(path: prefix, reason: "InterleavedRowsSpec requires 2D records")
        }
        let (rows, rowBytes) = (records.dim(0), records.dim(1))
        let fType: DType = switch floatDType {
        case .float32: .float32
        case .float16: .float16
        case .bfloat16: .bfloat16
        }
        let fSize = floatDType.byteWidth
        guard let quantSpec else {
            guard rowBytes.isMultiple(of: fSize) else {
                throw .modelConfigurationInvalid(path: prefix, reason: "InterleavedRows full-precision record width mismatch")
            }
            let cols = rowBytes / fSize
            let matrix = contiguous(records).view(dtype: fType).reshaped([rows, cols]).asType(.float32)
            return applyOutputInputLayout(matrix, layout: .inputOutput)
        }
        let request = InterleavedRecordRequest(
            records: records, rows: rows, rowBytes: rowBytes, quantSpec: quantSpec,
            floatDType: fType, floatByteWidth: fSize, expectedCols: expectedCols, path: prefix)
        return try decodeQuantizedInterleavedRows(request)
    }
}

extension UzuCheckpointReader {
    private static func decodeQuantizedInterleavedRows(_ req: InterleavedRecordRequest) throws(BasaltError) -> MLXArray {
        switch req.quantSpec {
        case .int(let bits, let groupSize, let isSymmetric, .inputOutput):
            let widthQuery = InterleavedWidthQuery(
                rowBytes: req.rowBytes, bits: bits, groupSize: groupSize, floatByteWidth: req.floatByteWidth,
                hasBiases: false, hasZeroPoints: !isSymmetric, expectedCols: req.expectedCols, path: req.path)
            let cols = try resolveInterleavedCols(widthQuery)
            let groups = (cols + groupSize - 1) / groupSize
            let wBytes = (cols * bits + 7) / 8
            let sBytes = groups * req.floatByteWidth
            let w = contiguous(req.records[0..., 0 ..< wBytes])
            let s = contiguous(req.records[0..., wBytes ..< (wBytes + sBytes)]).view(dtype: req.floatDType).reshaped([req.rows, groups])
            let zp: MLXArray? = isSymmetric ? nil : contiguous(req.records[0..., (wBytes + sBytes)...])
            let spec = PackedScalarDecodeSpec(
                bits: bits, groupSize: groupSize, isSymmetric: isSymmetric, layout: .inputOutput, path: req.path)
            return try decodeIntFromTensors(weights: w, scales: s, zeroPoints: zp, spec: spec)
        case .mlx(let bits, let groupSize, .inputOutput):
            let widthQuery = InterleavedWidthQuery(
                rowBytes: req.rowBytes, bits: bits, groupSize: groupSize, floatByteWidth: req.floatByteWidth,
                hasBiases: true, hasZeroPoints: false, expectedCols: req.expectedCols, path: req.path)
            let cols = try resolveInterleavedCols(widthQuery)
            let groups = (cols + groupSize - 1) / groupSize
            let wBytes = (cols * bits + 7) / 8
            let sBytes = groups * req.floatByteWidth
            let w = contiguous(req.records[0..., 0 ..< wBytes])
            let s = contiguous(req.records[0..., wBytes ..< (wBytes + sBytes)]).view(dtype: req.floatDType).reshaped([req.rows, groups])
            let b = contiguous(req.records[0..., (wBytes + sBytes) ..< (wBytes + 2 * sBytes)]).view(dtype: req.floatDType).reshaped([req.rows, groups])
            let spec = PackedScalarDecodeSpec(
                bits: bits, groupSize: groupSize, isSymmetric: false, layout: .inputOutput, path: req.path)
            return try decodeMLXFromTensors(weights: w, scales: s, biases: b, spec: spec)
        default:
            throw .modelConfigurationInvalid(
                path: req.path,
                reason: "InterleavedRowsSpec requires input_output IntSpec or MLXSpec")
        }
    }

    private static func resolveInterleavedCols(_ q: InterleavedWidthQuery) throws(BasaltError) -> Int {
        func recordWidth(for cols: Int) -> Int {
            let groups = (cols + q.groupSize - 1) / q.groupSize
            let wBytes = (cols * q.bits + 7) / 8
            let sBytes = groups * q.floatByteWidth * (q.hasBiases ? 2 : 1)
            let zpBytes = q.hasZeroPoints ? (groups * q.bits + 7) / 8 : 0
            return wBytes + sBytes + zpBytes
        }
        if let expectedCols = q.expectedCols, expectedCols > 0, recordWidth(for: expectedCols) == q.rowBytes {
            return expectedCols
        }
        let step = max(1, 8 / q.bits)
        let upper = q.rowBytes * step
        for cols in stride(from: step, through: upper, by: step) where recordWidth(for: cols) == q.rowBytes {
            return cols
        }
        throw .modelConfigurationInvalid(path: q.path, reason: "Could not infer InterleavedRows column width for rowBytes=\(q.rowBytes)")
    }

    private static func decodeOutputStack(
        prefix: String,
        parts: [UzuOutputStackPart],
        hasRowPositions: Bool,
        expectedCols: Int?,
        arrays: [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) -> MLXArray {
        guard !parts.isEmpty, parts.allSatisfy({ $0.rows > 0 }) else {
            throw .modelConfigurationInvalid(path: prefix, reason: "OutputStackSpec requires non-empty parts with positive rows")
        }
        let totalRows = parts.reduce(0) { $0 + $1.rows }
        var decodedParts: [MLXArray] = []
        decodedParts.reserveCapacity(parts.count)
        for (index, part) in parts.enumerated() {
            let partPrefix = joinKey(prefix, "parts.\(index)")
            let decoded = try decodeToOutputInput(
                spec: part.spec, prefix: partPrefix, expectedCols: expectedCols, arrays: arrays, consumed: &consumed)
            if let firstCols = decodedParts.first?.dim(1), decoded.dim(1) != firstCols {
                throw .modelConfigurationInvalid(
                    path: partPrefix,
                    reason: "OutputStackSpec column width \(decoded.dim(1)) differs from \(firstCols)")
            }
            decodedParts.append(decoded)
        }
        let packed = decodedParts.count == 1 ? decodedParts[0] : concatenated(decodedParts, axis: 0)
        guard hasRowPositions else { return packed }
        let rowPos = try requireTensor(joinKey(prefix, "row_positions"), in: arrays, consumed: &consumed)
        guard rowPos.ndim == 1, rowPos.dim(0) == totalRows else {
            throw .modelConfigurationInvalid(path: prefix, reason: "row_positions must have shape [\(totalRows)]")
        }
        let indices = rowPos.asType(.int32)
        eval(indices)
        let host = indices.asArray(Int32.self)
        var seen = [Bool](repeating: false, count: totalRows)
        for val in host {
            let idx = Int(val)
            guard (0 ..< totalRows).contains(idx), !seen[idx] else {
                throw .modelConfigurationInvalid(path: prefix, reason: "row_positions must be a permutation of 0..<\(totalRows)")
            }
            seen[idx] = true
        }
        return packed.take(indices, axis: 0)
    }
}
