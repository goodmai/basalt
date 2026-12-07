import BasaltCore
import Foundation
import MLX

enum EditMergeOp {
    case rank1Damp(unitU: MLXArray, alpha: Float)
    case rank1(output: MLXArray, input: MLXArray, scale: Float)
    case shift(start: Int, count: Int, values: MLXArray)
    case clip(factor: Float)
    case rows(rowIndices: [Int], replacement: MLXArray)

    func apply(to array: MLXArray, key: String) throws(WeightConverter.Failure) -> MLXArray {
        var current = array.asType(.float32)
        switch self {
        case .rank1Damp(let unitU, let alpha):
            current = try applyRank1Damp(current, unitU: unitU, alpha: alpha, key: key)
        case .rank1(let output, let input, let scale):
            current = try applyRank1(current, output: output, input: input, scale: scale, key: key)
        case .shift(let start, let count, let values):
            current = try applyShift(current, start: start, count: count, values: values, key: key)
        case .clip(let factor):
            current = try applyClip(current, factor: factor, key: key)
        case .rows(let rowIndices, let replacement):
            current = try applyRows(current, rowIndices: rowIndices, replacement: replacement, key: key)
        }
        eval(current)
        return current.asType(array.dtype)
    }

    private func applyRank1Damp(
        _ matrix: MLXArray,
        unitU: MLXArray,
        alpha: Float,
        key: String
    ) throws(WeightConverter.Failure) -> MLXArray {
        guard matrix.ndim == 2 else {
            throw .malformed("edit adapter \(key): expected 2D weight matrix, got \(matrix.shape)")
        }
        let rows = matrix.dim(0)
        guard unitU.size == rows else {
            throw .malformed("edit adapter \(key): rank1_damp vector size \(unitU.size) != \(rows)")
        }
        let uCol = unitU.reshaped(rows, 1)
        let uRow = unitU.reshaped(1, rows)
        return matrix - MLXArray(alpha) * matmul(uCol, matmul(uRow, matrix))
    }

    private func applyRank1(
        _ matrix: MLXArray,
        output: MLXArray,
        input: MLXArray,
        scale: Float,
        key: String
    ) throws(WeightConverter.Failure) -> MLXArray {
        guard matrix.ndim == 2 else {
            throw .malformed("edit adapter \(key): expected 2D weight matrix, got \(matrix.shape)")
        }
        let (rows, cols) = (matrix.dim(0), matrix.dim(1))
        guard output.size == rows, input.size == cols else {
            throw .malformed("edit adapter \(key): rank1 shapes [\(output.size)], [\(input.size)] incompatible with [\(rows), \(cols)]")
        }
        return matrix + MLXArray(scale) * matmul(output.reshaped(rows, 1), input.reshaped(1, cols))
    }

    private func applyShift(
        _ target: MLXArray,
        start: Int,
        count: Int,
        values: MLXArray,
        key: String
    ) throws(WeightConverter.Failure) -> MLXArray {
        guard start >= 0, count > 0, start <= Int.max - count, start + count <= target.size else {
            throw .malformed("edit adapter \(key): invalid shift slice [\(start)..<\(start + count)) for size \(target.size)")
        }
        let flatVals = values.asType(.float32).flattened()
        guard flatVals.size == count || flatVals.size == 1 else {
            throw .malformed("edit adapter \(key): shift expects \(count) or 1 values, got \(flatVals.size)")
        }
        let flatTarget = target.flattened()
        let delta = flatVals.size == 1 ? MLXArray.full([count], values: flatVals[0]) : flatVals
        let end = start + count
        var segments: [MLXArray] = []
        if start > 0 { segments.append(flatTarget[0 ..< start]) }
        segments.append(flatTarget[start ..< end] + delta)
        if end < target.size { segments.append(flatTarget[end ..< target.size]) }
        return (segments.count == 1 ? segments[0] : concatenated(segments, axis: 0)).reshaped(target.shape)
    }

    private func applyClip(
        _ target: MLXArray,
        factor: Float,
        key: String
    ) throws(WeightConverter.Failure) -> MLXArray {
        guard target.size > 0 else {
            throw .malformed("edit adapter \(key): cannot clip empty tensor")
        }
        let absSorted = sorted(abs(target).flattened())
        let count = absSorted.size
        let median = count % 2 == 1
            ? absSorted[count / 2]
            : (absSorted[count / 2 - 1] + absSorted[count / 2]) * Float(0.5)
        let bound = maximum(median * factor, MLXArray(Float(0)))
        return MLX.clip(target, min: -bound, max: bound)
    }

    private func applyRows(
        _ matrix: MLXArray,
        rowIndices: [Int],
        replacement: MLXArray,
        key: String
    ) throws(WeightConverter.Failure) -> MLXArray {
        guard matrix.ndim == 2 else {
            throw .malformed("edit adapter \(key): rows requires 2D matrix, got \(matrix.shape)")
        }
        let (rows, cols) = (matrix.dim(0), matrix.dim(1))
        guard rowIndices.allSatisfy({ $0 >= 0 && $0 < rows }) else {
            throw .malformed("edit adapter \(key): row index out of bounds 0..<\(rows)")
        }
        guard replacement.size == rowIndices.count * cols else {
            throw .malformed("edit adapter \(key): rows values size \(replacement.size) != \(rowIndices.count * cols)")
        }
        let edited = contiguous(matrix) + MLXArray(Float(0))
        edited[MLXArray(rowIndices.map(Int32.init))] = replacement.asType(.float32).reshaped(rowIndices.count, cols)
        return edited
    }
}

struct EditAdapterMergePayload {
    let weightOps: [String: [EditMergeOp]]
    let tensorOps: [String: [EditMergeOp]]

    static func apply(_ ops: [EditMergeOp], to array: MLXArray, key: String) throws(WeightConverter.Failure) -> MLXArray {
        var current = array
        for op in ops {
            current = try op.apply(to: current, key: key)
        }
        return current
    }

    static func load(directory: URL, keys: [String: URL]) throws(WeightConverter.Failure) -> EditAdapterMergePayload {
        let adapter: EditAdapter
        do {
            adapter = try EditAdapter.from(directory: directory)
        } catch {
            throw .malformed("edit adapter at \(directory.path) is invalid: \(error.localizedDescription)")
        }
        guard adapter.program.approval == .approved else {
            throw .refused("edit adapter '\(directory.lastPathComponent)' has approval status '\(adapter.program.approval.rawValue)'; approve explicitly via `basalt selfedit --accept-edit \(directory.path)` before fusing")
        }
        var weightOps: [String: [EditMergeOp]] = [:]
        var tensorOps: [String: [EditMergeOp]] = [:]
        for op in adapter.program.ops {
            try collectOp(op, adapter: adapter, keys: keys, weightOps: &weightOps, tensorOps: &tensorOps)
        }
        return EditAdapterMergePayload(weightOps: weightOps, tensorOps: tensorOps)
    }

    private static func collectOp(
        _ op: EditOp,
        adapter: EditAdapter,
        keys: [String: URL],
        weightOps: inout [String: [EditMergeOp]],
        tensorOps: inout [String: [EditMergeOp]]
    ) throws(WeightConverter.Failure) {
        let scope = adapter.program.targetScope ?? .textBackboneOnly
        switch op {
        case .rank1Damp(let module, let vectorKey, let alpha):
            let base = try matchedBase(module, keys: keys)
            let unit = try normalizedUnitVector(key: vectorKey, in: adapter, target: module)
            weightOps[base, default: []].append(.rank1Damp(unitU: unit, alpha: alpha))
        case .rank1(let module, let outputKey, let inputKey, let scale):
            let base = try matchedBase(module, keys: keys)
            let outArr = try requireTensor(outputKey, in: adapter)
            let inArr = try requireTensor(inputKey, in: adapter)
            weightOps[base, default: []].append(.rank1(output: outArr, input: inArr, scale: scale))
        case .shift(let tensor, let start, let count, let valueKey):
            let matched = try matchedTensor(tensor, keys: keys)
            let vals = try requireTensor(valueKey, in: adapter)
            appendShift(matched: matched, start: start, count: count, vals: vals, weightOps: &weightOps, tensorOps: &tensorOps)
        case .shiftMatched(let pattern, let start, let count, let valueKey):
            let matchedKeys = keys.keys.filter { EditProgramValidator.matchesPattern($0, pattern: pattern) }.sorted()
            guard !matchedKeys.isEmpty else {
                throw .malformed("edit adapter shift_matched pattern '\(pattern)' matched no tensors in source model")
            }
            let vals = try requireTensor(valueKey, in: adapter)
            for matched in matchedKeys {
                if let forbidden = EditProgramValidator.forbiddenTargetKind(for: matched, scope: scope) {
                    throw .refused("edit adapter shift_matched target '\(matched)' is forbidden (\(forbidden.rawValue))")
                }
                appendShift(matched: matched, start: start, count: count, vals: vals, weightOps: &weightOps, tensorOps: &tensorOps)
            }
        case .clip(let tensor, let factor):
            guard tensor.hasSuffix(".weight") else {
                throw .malformed("edit adapter clip target '\(tensor)' must end with .weight")
            }
            let base = try matchedBase(String(tensor.dropLast(".weight".count)), keys: keys)
            weightOps[base, default: []].append(.clip(factor: factor))
        case .rows(let tensor, let rowIndices, let valuesKey):
            guard tensor.hasSuffix(".weight") else {
                throw .malformed("edit adapter rows target '\(tensor)' must end with .weight")
            }
            let base = try matchedBase(String(tensor.dropLast(".weight".count)), keys: keys)
            let repl = try requireTensor(valuesKey, in: adapter)
            weightOps[base, default: []].append(.rows(rowIndices: rowIndices, replacement: repl))
        }
    }

    private static func appendShift(
        matched: String,
        start: Int,
        count: Int,
        vals: MLXArray,
        weightOps: inout [String: [EditMergeOp]],
        tensorOps: inout [String: [EditMergeOp]]
    ) {
        let entry = EditMergeOp.shift(start: start, count: count, values: vals)
        if matched.hasSuffix(".weight") {
            let base = String(matched.dropLast(".weight".count))
            weightOps[base, default: []].append(entry)
        } else {
            tensorOps[matched, default: []].append(entry)
        }
    }

    private static func matchedBase(_ module: String, keys: [String: URL]) throws(WeightConverter.Failure) -> String {
        guard let base = LoRAUpdate.matchedWeightBase(module, in: keys) else {
            throw .malformed("edit adapter target '\(module)' matches no linear weight in source model")
        }
        return base
    }

    private static func matchedTensor(_ tensor: String, keys: [String: URL]) throws(WeightConverter.Failure) -> String {
        guard let matched = LoRAUpdate.matchedKey(tensor, in: keys) else {
            throw .malformed("edit adapter tensor '\(tensor)' matches no tensor in source model")
        }
        return matched
    }

    private static func requireTensor(_ key: String, in adapter: EditAdapter) throws(WeightConverter.Failure) -> MLXArray {
        guard let stored = adapter.tensors[key] else {
            throw .malformed("edit adapter missing operand tensor '\(key)'")
        }
        return stored.reshaped(stored.shape)
    }

    private static func normalizedUnitVector(
        key: String,
        in adapter: EditAdapter,
        target: String
    ) throws(WeightConverter.Failure) -> MLXArray {
        let raw = try requireTensor(key, in: adapter).flattened().asType(.float32)
        eval(raw)
        let floats = raw.asArray(Float.self)
        var normSq = 0.0
        for val in floats {
            let d = Double(val)
            normSq += d * d
        }
        let norm = normSq.squareRoot()
        guard norm.isFinite, norm > 0 else {
            throw .malformed("edit adapter \(target): rank1_damp vector '\(key)' has invalid norm \(norm)")
        }
        return raw / Float(norm)
    }
}
