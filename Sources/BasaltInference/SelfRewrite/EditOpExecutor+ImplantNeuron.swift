import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

struct MLPProjectionTriple {
    let mlpPath: String
    let gatePath: String
    let upPath: String
    let downPath: String
    let gate: Linear
    let up: Linear
    let down: Linear
    let activation: MLPActivationKind
    let hasPostFeedforwardNorm: Bool
}

struct ImplantNeuronSpec {
    let mlpModule: String
    let neuronIndex: Int
    let read: MLXArray
    let write: MLXArray
    let gateSharpness: Float
    let scale: Float
    let maxCollateralRelativeError: Float
    let index: Int
}

struct NeuronImplantExecutionReport: Sendable {
    let mlpPath: String
    let gatePath: String
    let upPath: String
    let downPath: String
    let neuronIndex: Int
    let activation: MLPActivationKind
    let collateral: NeuronImplantCollateralSummary
    let backups: [PackedLayer]
    let metrics: EditOpMetrics
}

extension EditOpExecutor {
    static func applyImplantNeuron(
        _ spec: ImplantNeuronSpec,
        on model: Module,
        context: inout ExecutionContext
    ) throws -> SingleOpOutcome {
        let report = try executeImplantNeuron(spec, on: model, loraScales: &context.loraScales)
        let undoEntries = report.backups.map(EditUndoEntry.replacedLayer)
        let editedLayers: Set<String> = [
            "\(report.gatePath).weight",
            "\(report.upPath).weight",
            "\(report.downPath).weight",
        ]
        return SingleOpOutcome(
            metrics: report.metrics,
            undoEntries: undoEntries,
            editedShifts: [],
            editedLayers: editedLayers,
            loraModules: []
        )
    }

    static func executeImplantNeuron(
        _ spec: ImplantNeuronSpec,
        on model: Module,
        loraScales: inout [String: Float]
    ) throws -> NeuronImplantExecutionReport {
        let triple = try resolveMLPProjectionTriple(at: spec.mlpModule, in: model)
        let (intermediate, hiddenIn) = triple.gate.shape
        let (hiddenOut, downIn) = triple.down.shape
        guard triple.up.shape == (intermediate, hiddenIn), downIn == intermediate else {
            throw WeightCopyError.invalidOperation(
                "MLP '\(triple.mlpPath)' has inconsistent projection shapes: gate \(triple.gate.shape), up \(triple.up.shape), down \(triple.down.shape)"
            )
        }
        guard (0 ..< intermediate).contains(spec.neuronIndex) else {
            throw EditValidationError.invalidRowIndices(
                tensor: triple.mlpPath,
                reason: "neuron \(spec.neuronIndex) out of bounds 0..<\(intermediate)"
            )
        }
        let readFlat = spec.read.asType(.float32).flattened()
        let writeFlat = spec.write.asType(.float32).flattened()
        eval(readFlat, writeFlat)
        guard readFlat.size == hiddenIn else {
            throw EditValidationError.shapeMismatch(target: triple.gatePath, expected: "[\(hiddenIn)]", actual: "\(spec.read.shape)")
        }
        guard writeFlat.size == hiddenOut else {
            throw EditValidationError.shapeMismatch(target: triple.downPath, expected: "[\(hiddenOut)]", actual: "\(spec.write.shape)")
        }
        let plan = try SwiGLUNeuronImplantCore.buildNeuronWeights(
            read: readFlat.asArray(Float.self),
            write: writeFlat.asArray(Float.self),
            gateSharpness: spec.gateSharpness,
            scale: spec.scale,
            activation: triple.activation
        )
        return try installImplantedTriple(triple, spec: spec, plan: plan, on: model, loraScales: &loraScales)
    }

    static func resolveMLPProjectionTriple(at mlpPath: String, in model: Module) throws -> MLPProjectionTriple {
        guard let mlpModule = MLXInferenceEngine.resolveModule(at: mlpPath, in: model) else {
            throw WeightCopyError.invalidOperation("module '\(mlpPath)' not found")
        }
        if let direct = extractTriple(from: mlpModule, basePath: mlpPath) {
            return makeTriple(direct, basePath: mlpPath, in: model)
        }
        for sharedKey in ["shared_expert", "shared_experts"] {
            if case .value(let shared) = mlpModule.children()[sharedKey] {
                let sharedPath = "\(mlpPath).\(sharedKey)"
                if let nested = extractTriple(from: shared, basePath: sharedPath) {
                    return makeTriple(nested, basePath: mlpPath, in: model)
                }
            }
        }
        let children = mlpModule.children()
        if children["switch_mlp"] != nil || children["experts"] != nil {
            throw WeightCopyError.invalidOperation(
                "implant_neuron does not support routed-only MoE module '\(mlpPath)' (no dense MLP or shared_expert)"
            )
        }
        throw WeightCopyError.invalidOperation(
            "module '\(mlpPath)' does not expose a supported gated MLP (gate_proj/up_proj/down_proj or w1/w3/w2)"
        )
    }

    private struct RawProjectionTriple {
        let gatePath: String
        let upPath: String
        let downPath: String
        let gate: Linear
        let up: Linear
        let down: Linear
    }

    private static func extractTriple(
        from module: Module,
        basePath: String
    ) -> RawProjectionTriple? {
        let triplets: [(String, String, String)] = [
            ("gate_proj", "up_proj", "down_proj"),
            ("w1", "w3", "w2"),
        ]
        for (gKey, uKey, dKey) in triplets {
            guard case .value(let gMod) = module.children()[gKey],
                  case .value(let uMod) = module.children()[uKey],
                  case .value(let dMod) = module.children()[dKey],
                  let gate = unwrapLinear(gMod),
                  let up = unwrapLinear(uMod),
                  let down = unwrapLinear(dMod) else { continue }
            return RawProjectionTriple(
                gatePath: "\(basePath).\(gKey)",
                upPath: "\(basePath).\(uKey)",
                downPath: "\(basePath).\(dKey)",
                gate: gate,
                up: up,
                down: down
            )
        }
        return nil
    }

    private static func makeTriple(
        _ extracted: RawProjectionTriple,
        basePath: String,
        in model: Module
    ) -> MLPProjectionTriple {
        let parentPath = parentModulePath(of: basePath)
        let parent = MLXInferenceEngine.resolveModule(at: parentPath, in: model)
        let isGeGLU = parent?.children()["pre_feedforward_layernorm"] != nil
        let hasPostFF = parent?.children()["post_feedforward_layernorm"] != nil
        return MLPProjectionTriple(
            mlpPath: basePath,
            gatePath: extracted.gatePath,
            upPath: extracted.upPath,
            downPath: extracted.downPath,
            gate: extracted.gate,
            up: extracted.up,
            down: extracted.down,
            activation: isGeGLU ? .geglu : .swiglu,
            hasPostFeedforwardNorm: hasPostFF
        )
    }

    private static func unwrapLinear(_ module: Module) -> Linear? {
        if let linear = module as? Linear, supportsRankOne(linear) { return linear }
        return nil
    }
}

extension EditOpExecutor {
    private struct MatrixPatchResult {
        let layer: Linear
        let collateral: NeuronImplantCollateralSummary
        let rmse: Float
        let maxAbsError: Float
        let relativeError: Float
    }

    private static func installImplantedTriple(
        _ triple: MLPProjectionTriple,
        spec: ImplantNeuronSpec,
        plan: NeuronImplantPlan,
        on model: Module,
        loraScales: inout [String: Float]
    ) throws -> NeuronImplantExecutionReport {
        let backups = [
            PackedLayer(path: triple.gatePath, layer: triple.gate),
            PackedLayer(path: triple.upPath, layer: triple.up),
            PackedLayer(path: triple.downPath, layer: triple.down),
        ]
        let patchedGate = patchRow(triple.gate, rowIndex: spec.neuronIndex, values: plan.gateRow)
        let patchedUp = patchRow(triple.up, rowIndex: spec.neuronIndex, values: plan.upRow)
        let patchedDown = try patchColumn(
            triple.down,
            columnIndex: spec.neuronIndex,
            values: plan.downColumn,
            path: triple.downPath,
            maxCollateralRelativeError: spec.maxCollateralRelativeError
        )
        var installed = 0
        do {
            try MLXInferenceEngine.replace(triple.gatePath, with: patchedGate.layer, in: model)
            installed = 1
            try MLXInferenceEngine.replace(triple.upPath, with: patchedUp.layer, in: model)
            installed = 2
            try MLXInferenceEngine.replace(triple.downPath, with: patchedDown.layer, in: model)
            installed = 3
        } catch {
            for idx in stride(from: installed - 1, through: 0, by: -1) {
                try? backups[idx].restore(in: model)
            }
            throw error
        }
        loraScales.removeValue(forKey: triple.gatePath)
        loraScales.removeValue(forKey: triple.upPath)
        loraScales.removeValue(forKey: triple.downPath)
        let maxRmse = max(patchedGate.rmse, max(patchedUp.rmse, patchedDown.rmse))
        let maxAbs = max(patchedGate.maxAbsError, max(patchedUp.maxAbsError, patchedDown.maxAbsError))
        let maxRel = max(patchedGate.relativeError, max(patchedUp.relativeError, patchedDown.relativeError))
        let metrics = EditOpMetrics(
            opIndex: spec.index,
            target: triple.mlpPath,
            rmse: maxRmse,
            maxAbsError: maxAbs,
            relativeError: maxRel
        )
        return NeuronImplantExecutionReport(
            mlpPath: triple.mlpPath,
            gatePath: triple.gatePath,
            upPath: triple.upPath,
            downPath: triple.downPath,
            neuronIndex: spec.neuronIndex,
            activation: triple.activation,
            collateral: patchedDown.collateral,
            backups: backups,
            metrics: metrics
        )
    }

    private static func patchRow(_ layer: Linear, rowIndex: Int, values: [Float]) -> MatrixPatchResult {
        if ObjectIdentifier(type(of: layer)) == ObjectIdentifier(Linear.self) {
            let dense = layer.weight.asType(.float32)
            let row2D = MLXArray(values).reshaped(1, values.count)
            let edited = spliceAxis0(dense, rowIndex: rowIndex, replacement: row2D).asType(layer.weight.dtype)
            let next = Linear(weight: edited, bias: layer.bias)
            next.train(layer.training)
            eval(next)
            return MatrixPatchResult(
                layer: next,
                collateral: NeuronImplantCollateralSummary(exactness: .exact),
                rmse: 0,
                maxAbsError: 0,
                relativeError: 0
            )
        }
        if let ql = layer as? QuantizedLinear, isStandardQuantized(ql) {
            return patchQuantizedRow(ql, rowIndex: rowIndex, values: values)
        }
        let dense = TensorPacker.dense(layer).asType(.float32)
        let row2D = MLXArray(values).reshaped(1, values.count)
        let edited = spliceAxis0(dense, rowIndex: rowIndex, replacement: row2D)
        let repacked = repackLinear(layer, editedFloat32: edited)
        let err = TensorPacker.measure(edited, repacked)
        let exactness = describeExactness(layer)
        return MatrixPatchResult(
            layer: repacked,
            collateral: NeuronImplantCollateralSummary(exactness: exactness),
            rmse: err.rmse,
            maxAbsError: err.maxAbsError,
            relativeError: err.relativeError
        )
    }

    private static func patchQuantizedRow(
        _ ql: QuantizedLinear,
        rowIndex: Int,
        values: [Float]
    ) -> MatrixPatchResult {
        let dtype = computeType(of: ql)
        let rowRef = MLXArray(values).reshaped(1, values.count)
        let (qW, qS, qB) = MLX.quantized(rowRef.asType(dtype), groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode)
        let newW = spliceAxis0(ql.weight, rowIndex: rowIndex, replacement: qW)
        let newS = spliceAxis0(ql.scales, rowIndex: rowIndex, replacement: qS)
        let newB = ql.biases.flatMap { origB in qB.map { spliceAxis0(origB, rowIndex: rowIndex, replacement: $0) } }
        let next = rebuildQuantized(from: ql, weight: newW, scales: newS, biases: newB)
        let deqRow = MLX.dequantized(qW, scales: qS, biases: qB, groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode).asType(.float32)
        let err = measureDiff(reference: rowRef, candidate: deqRow)
        eval(next)
        return MatrixPatchResult(
            layer: next,
            collateral: NeuronImplantCollateralSummary(
                exactness: .requantized(bits: ql.bits, groupSize: ql.groupSize)
            ),
            rmse: err.rmse,
            maxAbsError: err.maxAbsError,
            relativeError: err.relativeError
        )
    }
}

extension EditOpExecutor {
    private static func patchColumn(
        _ layer: Linear,
        columnIndex: Int,
        values: [Float],
        path: String,
        maxCollateralRelativeError: Float
    ) throws -> MatrixPatchResult {
        if ObjectIdentifier(type(of: layer)) == ObjectIdentifier(Linear.self) {
            let dense = layer.weight.asType(.float32)
            let col2D = MLXArray(values).reshaped(values.count, 1)
            let edited = spliceAxis1(dense, start: columnIndex, end: columnIndex + 1, replacement: col2D).asType(layer.weight.dtype)
            let next = Linear(weight: edited, bias: layer.bias)
            next.train(layer.training)
            eval(next)
            return MatrixPatchResult(
                layer: next,
                collateral: NeuronImplantCollateralSummary(exactness: .exact),
                rmse: 0,
                maxAbsError: 0,
                relativeError: 0
            )
        }
        if let ql = layer as? QuantizedLinear, isStandardQuantized(ql), (ql.groupSize * ql.bits) % 32 == 0 {
            return try patchQuantizedColumn(
                ql,
                columnIndex: columnIndex,
                values: values,
                path: path,
                maxCollateralRelativeError: maxCollateralRelativeError
            )
        }
        return try patchFallbackColumn(
            layer,
            columnIndex: columnIndex,
            values: values,
            path: path,
            maxCollateralRelativeError: maxCollateralRelativeError
        )
    }

    private static func patchQuantizedColumn(
        _ ql: QuantizedLinear,
        columnIndex: Int,
        values: [Float],
        path: String,
        maxCollateralRelativeError: Float
    ) throws -> MatrixPatchResult {
        let g = columnIndex / ql.groupSize
        let localCol = columnIndex % ql.groupSize
        let packedPerGroup = (ql.groupSize * ql.bits) / 32
        let (wStart, wEnd) = (g * packedPerGroup, (g + 1) * packedPerGroup)
        let origGroupDense = MLX.dequantized(
            ql.weight[0..., wStart ..< wEnd],
            scales: ql.scales[0..., g ..< (g + 1)],
            biases: ql.biases.map { $0[0..., g ..< (g + 1)] },
            groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode
        ).asType(.float32)
        let editedGroup = spliceAxis1(origGroupDense, start: localCol, end: localCol + 1, replacement: MLXArray(values).reshaped(values.count, 1))
        let (newGroupW, newGroupS, newGroupB) = MLX.quantized(
            editedGroup.asType(computeType(of: ql)), groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode
        )
        let requantGroup = MLX.dequantized(
            newGroupW, scales: newGroupS, biases: newGroupB, groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode
        ).asType(.float32)
        let colErr = measureCollateralError(original: origGroupDense, requantized: requantGroup, excludedColumn: localCol)
        guard colErr.relativeError <= maxCollateralRelativeError else {
            throw WeightCopyError.invalidOperation(
                "implant_neuron on '\(path)': quantized group \(g) collateral relative error \(colErr.relativeError) exceeds bound \(maxCollateralRelativeError)"
            )
        }
        let next = spliceQuantizedGroup(ql, groupIndex: g, wRange: wStart ..< wEnd, packed: (newGroupW, newGroupS, newGroupB))
        let groupErr = measureDiff(reference: editedGroup, candidate: requantGroup)
        eval(next)
        return MatrixPatchResult(
            layer: next,
            collateral: NeuronImplantCollateralSummary(
                exactness: .requantized(bits: ql.bits, groupSize: ql.groupSize),
                collateralRelativeError: colErr.relativeError,
                collateralMaxAbsError: colErr.maxAbsError,
                groupIndex: g,
                groupSize: ql.groupSize
            ),
            rmse: groupErr.rmse,
            maxAbsError: groupErr.maxAbsError,
            relativeError: groupErr.relativeError
        )
    }

    private static func spliceQuantizedGroup(
        _ ql: QuantizedLinear,
        groupIndex g: Int,
        wRange: Range<Int>,
        packed: (weight: MLXArray, scales: MLXArray, biases: MLXArray?)
    ) -> Linear {
        let newW = spliceAxis1(ql.weight, start: wRange.lowerBound, end: wRange.upperBound, replacement: packed.weight)
        let newS = spliceAxis1(ql.scales, start: g, end: g + 1, replacement: packed.scales)
        let newB = ql.biases.flatMap { origB in packed.biases.map { spliceAxis1(origB, start: g, end: g + 1, replacement: $0) } }
        return rebuildQuantized(from: ql, weight: newW, scales: newS, biases: newB)
    }

    private static func patchFallbackColumn(
        _ layer: Linear,
        columnIndex: Int,
        values: [Float],
        path: String,
        maxCollateralRelativeError: Float
    ) throws -> MatrixPatchResult {
        let origDense = TensorPacker.dense(layer).asType(.float32)
        let col2D = MLXArray(values).reshaped(values.count, 1)
        let edited = spliceAxis1(origDense, start: columnIndex, end: columnIndex + 1, replacement: col2D)
        let repacked = repackLinear(layer, editedFloat32: edited)
        let requantDense = TensorPacker.dense(repacked).asType(.float32)
        let colErr = measureCollateralError(original: origDense, requantized: requantDense, excludedColumn: columnIndex)
        guard colErr.relativeError <= maxCollateralRelativeError else {
            throw WeightCopyError.invalidOperation(
                "implant_neuron on '\(path)': requantized collateral relative error \(colErr.relativeError) exceeds bound \(maxCollateralRelativeError)"
            )
        }
        let totalErr = measureDiff(reference: edited, candidate: requantDense)
        return MatrixPatchResult(
            layer: repacked,
            collateral: NeuronImplantCollateralSummary(
                exactness: describeExactness(layer),
                collateralRelativeError: colErr.relativeError,
                collateralMaxAbsError: colErr.maxAbsError
            ),
            rmse: totalErr.rmse,
            maxAbsError: totalErr.maxAbsError,
            relativeError: totalErr.relativeError
        )
    }
}

extension EditOpExecutor {
    private static func isStandardQuantized(_ ql: QuantizedLinear) -> Bool {
        guard ql.globalScale == nil else { return false }
        let kind = ObjectIdentifier(type(of: ql))
        return kind == ObjectIdentifier(QuantizedLinear.self)
            || kind == ObjectIdentifier(SmallMQuantizedLinear.self)
    }

    private static func rebuildQuantized(
        from ql: QuantizedLinear,
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray?
    ) -> Linear {
        let base = QuantizedLinear(
            weight: weight,
            bias: ql.bias,
            scales: scales,
            biases: biases,
            groupSize: ql.groupSize,
            bits: ql.bits,
            mode: ql.mode,
            globalScale: ql.globalScale
        )
        let next: QuantizedLinear = ql is SmallMQuantizedLinear ? SmallMQuantizedLinear(replacing: base) : base
        next.train(ql.training)
        next.freeze()
        return next
    }

    private static func describeExactness(_ layer: Linear) -> NeuronImplantExactness {
        if let ql = layer as? QuantizedLinear {
            return .requantized(bits: ql.bits, groupSize: ql.groupSize)
        }
        if let nf4 = layer as? NF4Linear {
            return .requantized(bits: 4, groupSize: nf4.groupSize)
        }
        if let mac = layer as? MACaQQuantizedLinear {
            return .requantized(bits: mac.bits, groupSize: mac.groupSize)
        }
        return .exact
    }

    private static func spliceAxis0(_ matrix: MLXArray, rowIndex: Int, replacement: MLXArray) -> MLXArray {
        let rows = matrix.dim(0)
        var parts: [MLXArray] = []
        if rowIndex > 0 { parts.append(matrix[0 ..< rowIndex, 0...]) }
        parts.append(replacement)
        if rowIndex + 1 < rows { parts.append(matrix[(rowIndex + 1) ..< rows, 0...]) }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
    }

    private static func spliceAxis1(_ matrix: MLXArray, start: Int, end: Int, replacement: MLXArray) -> MLXArray {
        let cols = matrix.dim(1)
        var parts: [MLXArray] = []
        if start > 0 { parts.append(matrix[0..., 0 ..< start]) }
        parts.append(replacement)
        if end < cols { parts.append(matrix[0..., end ..< cols]) }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 1)
    }

    private static func measureCollateralError(
        original: MLXArray,
        requantized: MLXArray,
        excludedColumn: Int
    ) -> (relativeError: Float, maxAbsError: Float) {
        let cols = original.dim(1)
        guard cols > 1 else { return (0, 0) }
        var origParts: [MLXArray] = []
        var reqParts: [MLXArray] = []
        if excludedColumn > 0 {
            origParts.append(original[0..., 0 ..< excludedColumn])
            reqParts.append(requantized[0..., 0 ..< excludedColumn])
        }
        if excludedColumn + 1 < cols {
            origParts.append(original[0..., (excludedColumn + 1) ..< cols])
            reqParts.append(requantized[0..., (excludedColumn + 1) ..< cols])
        }
        let origOther = origParts.count == 1 ? origParts[0] : concatenated(origParts, axis: 1)
        let reqOther = reqParts.count == 1 ? reqParts[0] : concatenated(reqParts, axis: 1)
        let err = measureDiff(reference: origOther, candidate: reqOther)
        return (err.relativeError, err.maxAbsError)
    }

    private static func measureDiff(
        reference: MLXArray,
        candidate: MLXArray
    ) -> (rmse: Float, maxAbsError: Float, relativeError: Float) {
        let ref = reference.asType(.float32)
        let diff = ref - candidate.asType(.float32)
        let sq = (diff * diff).sum()
        let normSq = (ref * ref).sum()
        let rmse = sqrt(sq / Float(max(ref.size, 1)))
        let maxAbs = abs(diff).max()
        let rel = which(normSq .> Float(1e-24), sqrt(sq / maximum(normSq, MLXArray(Float(1e-24)))), MLXArray(Float(0)))
        eval(rmse, maxAbs, rel)
        return (rmse.item(Float.self), maxAbs.item(Float.self), rel.item(Float.self))
    }
}
