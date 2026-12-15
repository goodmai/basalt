import BasaltCore
import Foundation
import MLX
import MLXNN

package enum MACaQActivationMode: String, Sendable, Codable, Equatable, CaseIterable {
    case fp16 = "w4a16"
    case w4a8 = "w4a8"
    case w4a4 = "w4a4"

    package var kernelCode: Int {
        switch self {
        case .fp16: 0
        case .w4a8: 1
        case .w4a4: 2
        }
    }

    package static var environmentDefault: MACaQActivationMode {
        guard let raw = ProcessInfo.processInfo.environment["BASALT_MACAQ_ACTIVATIONS"]?.lowercased(),
              let parsed = MACaQActivationMode(rawValue: raw) else {
            return .fp16
        }
        return parsed
    }
}

package struct MACaQFusedLinearInputs {
    package var packed: MACaQPackedWeights
    package var preScale: MLXArray
    package var rowScale: MLXArray?
    package var bias: MLXArray?
    package var spec: MACaQLayerSpec
    package var activationMode: MACaQActivationMode

    package var groupSize: Int { spec.groupSize }
    package var bits: Int { spec.bits }
    package var mode: QuantizationMode { spec.quantizationMode }
    package var hadamardBlock: Int { spec.hadamardBlock }

    package init(
        packed: MACaQPackedWeights,
        preScale: MLXArray,
        spec: MACaQLayerSpec,
        rowScale: MLXArray? = nil,
        bias: MLXArray? = nil,
        activationMode: MACaQActivationMode = .fp16
    ) {
        self.packed = packed
        self.preScale = preScale
        self.spec = spec
        self.rowScale = rowScale
        self.bias = bias
        self.activationMode = activationMode
    }
}

package struct MACaQFusedGatherInputs {
    package var packed: MACaQPackedWeights
    package var preScale: MLXArray
    package var bias: MLXArray?
    package var preScaleIndices: MLXArray?
    package var spec: MACaQLayerSpec

    package var weight: MLXArray { packed.weight }
    package var scales: MLXArray { packed.scales }
    package var biases: MLXArray? { packed.biases }
    package var groupSize: Int { spec.groupSize }
    package var bits: Int { spec.bits }
    package var mode: QuantizationMode { spec.quantizationMode }
    package var hadamardBlock: Int { spec.hadamardBlock }

    package init(
        packed: MACaQPackedWeights,
        preScale: MLXArray,
        spec: MACaQLayerSpec,
        bias: MLXArray? = nil,
        preScaleIndices: MLXArray? = nil
    ) {
        self.packed = packed
        self.preScale = preScale
        self.spec = spec
        self.bias = bias
        self.preScaleIndices = preScaleIndices
    }
}

package enum MACaQFusedMatmul {
    package static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]
    package static let supportedBlocks: Set<Int> = [32, 64]
    package static let supportedBits: Set<Int> = [2, 3, 4, 8]
    package static let supportedGroups: Set<Int> = [32, 64, 128]
    package static let maxFP16LinearRows = 8
    static let rowsPerThreadgroup = 4
    static let outputsPerSimdgroup = 4

    package static func supportsLinear(_ x: MLXArray, inputs: MACaQFusedLinearInputs) -> Bool {
        guard Device.defaultDevice() == .gpu,
              x.ndim >= 1,
              supportedDTypes.contains(x.dtype),
              supportedBlocks.contains(inputs.hadamardBlock),
              supportedBits.contains(inputs.bits),
              supportedGroups.contains(inputs.groupSize),
              validQuantMode(mode: inputs.mode, bits: inputs.bits, groupSize: inputs.groupSize, hasBiases: inputs.packed.biases != nil)
        else { return false }
        return supportsLinearGeometry(x, inputs: inputs)
    }

    static func validQuantMode(mode: QuantizationMode, bits: Int, groupSize: Int, hasBiases: Bool) -> Bool {
        (mode == .affine && hasBiases) || (mode == .mxfp4 && bits == 4 && groupSize == 32)
    }

    private static func hasValidLinearPackedShapes(_ inputs: MACaQFusedLinearInputs, k: Int, nOut: Int) -> Bool {
        let expectedGroups = k / inputs.groupSize
        let expectedPacked = (k * inputs.bits) / 32
        guard inputs.packed.weight.ndim == 2,
              inputs.packed.weight.dtype == .uint32,
              inputs.packed.weight.dim(1) == expectedPacked,
              inputs.packed.scales.shape == [nOut, expectedGroups]
        else { return false }
        return inputs.mode != .affine || inputs.packed.biases?.shape == [nOut, expectedGroups]
    }

    private static func isLastAxisVector(_ array: MLXArray, dim: Int, maxRank: Int) -> Bool {
        array.ndim > 0 && array.ndim <= maxRank && array.size == dim && array.dim(-1) == dim
    }

    private static func supportsLinearGeometry(_ x: MLXArray, inputs: MACaQFusedLinearInputs) -> Bool {
        let k = x.dim(-1)
        let nOut = inputs.packed.weight.ndim >= 2 ? inputs.packed.weight.dim(0) : 0
        let rows = k > 0 ? (x.size / k) : 0
        guard rows > 0, k > 0, nOut > 0,
              k.isMultiple(of: inputs.hadamardBlock),
              k.isMultiple(of: inputs.groupSize),
              isLastAxisVector(inputs.preScale, dim: k, maxRank: x.ndim),
              inputs.rowScale.map({ isLastAxisVector($0, dim: nOut, maxRank: x.ndim) }) ?? true,
              inputs.bias.map({ isLastAxisVector($0, dim: nOut, maxRank: x.ndim) }) ?? true,
              hasValidLinearPackedShapes(inputs, k: k, nOut: nOut)
        else { return false }
        if inputs.activationMode == .fp16 && inputs.rowScale == nil && rows > maxFP16LinearRows {
            return false
        }
        return true
    }

    private static func canDispatchLinearKernel(_ x: MLXArray, inputs: MACaQFusedLinearInputs, k: Int, nOut: Int) -> Bool {
        guard Device.defaultDevice() == .gpu,
              supportedDTypes.contains(x.dtype),
              supportedBlocks.contains(inputs.hadamardBlock),
              supportedBits.contains(inputs.bits),
              supportedGroups.contains(inputs.groupSize),
              validQuantMode(mode: inputs.mode, bits: inputs.bits, groupSize: inputs.groupSize, hasBiases: inputs.packed.biases != nil),
              k.isMultiple(of: inputs.hadamardBlock),
              k.isMultiple(of: inputs.groupSize),
              isLastAxisVector(inputs.preScale, dim: k, maxRank: x.ndim),
              hasValidLinearPackedShapes(inputs, k: k, nOut: nOut)
        else { return false }
        let rowScaleOK = inputs.rowScale.map { isLastAxisVector($0, dim: nOut, maxRank: x.ndim) } ?? true
        let biasOK = inputs.bias.map { isLastAxisVector($0, dim: nOut, maxRank: x.ndim) } ?? true
        return rowScaleOK && biasOK
    }

    static func cleanDType(_ array: MLXArray) -> MLXArray {
        supportedDTypes.contains(array.dtype) ? array : array.asType(.float32, stream: array.dtype == .float64 ? .cpu : .default)
    }

    private static func hasFloat64(_ arrays: [MLXArray?]) -> Bool {
        Device.defaultDevice() == .gpu && arrays.contains(where: { $0?.dtype == .float64 })
    }

    package static func linear(_ x: MLXArray, inputs: MACaQFusedLinearInputs) -> MLXArray {
        if hasFloat64([x, inputs.packed.weight, inputs.packed.scales, inputs.packed.biases, inputs.preScale, inputs.rowScale, inputs.bias]) {
            return Device.withDefaultDevice(.cpu) { linear(x, inputs: inputs) }
        }
        let origType = x.dtype
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let nOut = inputs.packed.weight.ndim >= 2 ? inputs.packed.weight.dim(0) : 0
        let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [nOut]
        guard k > 0, nOut > 0, x.size > 0 else {
            let zero = MLXArray.zeros(outShape, dtype: origType)
            if k == 0, outShape.allSatisfy({ $0 > 0 }), let bias = inputs.bias {
                return (zero + bias.asType(origType)).asType(origType)
            }
            return zero
        }
        guard canDispatchLinearKernel(x, inputs: inputs, k: k, nOut: nOut) else {
            return linearFallback(x, inputs: inputs)
        }
        let rows = x.size / k
        let mTile = selectMTile(rows: rows)
        let mBlocks = (rows + mTile - 1) / mTile
        let sgPerTG = nOut <= 512 ? 2 : rowsPerThreadgroup
        let outputsPerThreadgroup = sgPerTG * outputsPerSimdgroup
        let nGroups = (nOut + outputsPerThreadgroup - 1) / outputsPerThreadgroup
        let dummy = MLXArray.zeros([2], dtype: origType)
        let preClean = cleanDType(inputs.preScale)
        let scalesClean = inputs.mode == .mxfp4 ? inputs.packed.scales.asType(.uint8) : cleanDType(inputs.packed.scales)
        let biasesClean = inputs.packed.biases.map(cleanDType) ?? dummy
        let rowScaleClean = inputs.rowScale.map(cleanDType) ?? dummy
        let biasClean = inputs.bias.map(cleanDType) ?? dummy
        let out = fusedLinearKernel(
            [x.reshaped(rows, k), inputs.packed.weight, scalesClean, biasesClean, preClean.reshaped(k), rowScaleClean.reshaped(rowScaleClean.size), biasClean.reshaped(biasClean.size)],
            template: [
                ("T", origType), ("TP", preClean.dtype), ("TS", scalesClean.dtype),
                ("TQB", biasesClean.dtype), ("TRS", rowScaleClean.dtype), ("TB", biasClean.dtype),
                ("B", inputs.hadamardBlock), ("BITS", inputs.bits), ("G", inputs.groupSize),
                ("IS_MXFP4", inputs.mode == .mxfp4), ("HAS_QBIASES", inputs.packed.biases != nil),
                ("ACT_MODE", inputs.activationMode.kernelCode),
                ("HAS_ROW_SCALE", inputs.rowScale != nil), ("HAS_BIAS", inputs.bias != nil),
                ("MTILE", mTile), ("SG_PER_TG", sgPerTG),
            ],
            grid: (32, nGroups * sgPerTG, mBlocks),
            threadGroup: (32, sgPerTG, 1),
            outputShapes: [[rows, nOut]],
            outputDTypes: [origType]
        )[0]
        return out.reshaped(outShape)
    }

    static func selectMTile(rows: Int) -> Int {
        if rows <= 1 { return 1 }
        if rows == 2 { return 2 }
        if rows <= 4 { return 4 }
        return 8
    }
}

private extension MACaQFusedMatmul {
    static func applyActivationQuantFallback(_ x: MLXArray, mode: MACaQActivationMode) -> MLXArray {
        guard mode != .fp16 else { return x }
        let host = x.asType(.float32).asArray(Float.self)
        let rowWidth = max(1, x.ndim > 0 ? x.dim(-1) : host.count)
        var quantized: [Float] = []
        quantized.reserveCapacity(host.count)
        for rowStart in stride(from: 0, to: host.count, by: rowWidth) {
            let rowEnd = min(rowStart + rowWidth, host.count)
            for base in stride(from: rowStart, to: rowEnd, by: 32) {
                let slice = Array(host[base ..< min(base + 32, rowEnd)])
                if slice.count == 32 {
                    quantized.append(contentsOf: mode == .w4a8
                        ? BasaltMetalSubstrate.cpuFP8E4M3QuantDequantBlock32(slice)
                        : BasaltMetalSubstrate.cpuMXFP4QuantDequantBlock32(slice))
                } else {
                    quantized.append(contentsOf: slice)
                }
            }
        }
        return MLXArray(quantized, x.shape).asType(x.dtype)
    }

    static func linearFallback(_ x: MLXArray, inputs: MACaQFusedLinearInputs) -> MLXArray {
        let origType = x.dtype
        let rotated = MACaQFusedKernels.blockHadamard(
            x, scaleVector: inputs.preScale, blockSize: inputs.hadamardBlock, isInverse: false)
        let xAct = applyActivationQuantFallback(rotated, mode: inputs.activationMode)
        let raw: MLXArray
        if inputs.mode != .affine {
            raw = MLX.quantizedMM(
                xAct.asType(.float32), inputs.packed.weight,
                scales: inputs.packed.scales.asType(.uint8), biases: nil,
                transpose: true, groupSize: inputs.groupSize, bits: inputs.bits, mode: inputs.mode)
        } else {
            let s = inputs.packed.scales.asType(.float32)
            let qb = inputs.packed.biases?.asType(.float32) ?? MLXArray.zeros(s.shape, dtype: .float32)
            raw = MLX.quantizedMM(
                xAct.asType(.float32), inputs.packed.weight,
                scales: s, biases: qb,
                transpose: true, groupSize: inputs.groupSize, bits: inputs.bits, mode: inputs.mode)
        }
        var out = raw.asType(.float32)
        if let rowScale = inputs.rowScale { out = out * rowScale.asType(.float32) }
        if let bias = inputs.bias { out = out + bias.asType(.float32) }
        return out.asType(origType)
    }
}

extension MACaQFusedMatmul {
    package static func supportsGather(
        _ x: MLXArray, indices: MLXArray, switchLayer: MACaQSwitchLinear, bias: MLXArray? = nil
    ) -> Bool {
        let weight: MLXArray = if case .value(let w)? = switchLayer.parameters()["weight"] { w } else { MLXArray.zeros([0]) }
        let spec = MACaQLayerSpec(bits: switchLayer.bits, groupSize: switchLayer.groupSize, mode: switchLayer.mode, hadamardBlock: switchLayer.hadamardBlock)
        let packed = MACaQPackedWeights(weight: weight, scales: switchLayer.scales, biases: switchLayer.biases)
        let inputs = MACaQFusedGatherInputs(packed: packed, preScale: switchLayer.preScale, spec: spec, bias: bias)
        return supportsGather(x, indices: indices, inputs: inputs)
    }

    package static func supportsGather(
        _ x: MLXArray, indices: MLXArray, inputs: MACaQFusedGatherInputs
    ) -> Bool {
        guard isSupportedGatherKernel(x, inputs: inputs) else { return false }
        let k = x.dim(-1)
        let rows = x.dim(-2)
        let numExperts = inputs.scales.ndim >= 1 ? inputs.scales.dim(0) : 0
        let nOut = inputs.scales.ndim >= 2 ? inputs.scales.dim(1) : 0
        guard let batchShape = BasaltMetalSubstrate.broadcastShape(Array(x.shape.dropLast(2)), indices.shape) else { return false }
        if let preIdx = inputs.preScaleIndices {
            guard preIdx.dtype.isInteger,
                  BasaltMetalSubstrate.broadcastShape(preIdx.shape, batchShape) == batchShape else { return false }
        }
        let flatTasks = batchShape.reduce(1, *) * max(0, rows)
        return x.size > 0 && indices.size > 0 && rows > 0 && flatTasks > 0 && flatTasks <= 64
            && k > 0 && hasGatherPreAndBias(inputs: inputs, k: k, numExperts: numExperts, nOut: nOut)
    }

    private static func isSupportedGatherKernel(_ x: MLXArray, inputs: MACaQFusedGatherInputs) -> Bool {
        Device.defaultDevice() == .gpu
            && x.ndim >= 2
            && supportedDTypes.contains(x.dtype)
            && supportedBlocks.contains(inputs.hadamardBlock)
            && supportedBits.contains(inputs.bits)
            && supportedGroups.contains(inputs.groupSize)
            && validQuantMode(mode: inputs.mode, bits: inputs.bits, groupSize: inputs.groupSize, hasBiases: inputs.biases != nil)
            && x.dim(-1).isMultiple(of: inputs.hadamardBlock)
            && x.dim(-1).isMultiple(of: inputs.groupSize)
    }

    private static func hasGatherPreAndBias(
        inputs: MACaQFusedGatherInputs, k: Int, numExperts: Int, nOut: Int
    ) -> Bool {
        guard numExperts > 0, nOut > 0 else { return false }
        let pre = inputs.preScale
        let preOK = (pre.ndim == 1 && pre.dim(0) == k)
            || (pre.ndim == 2 && pre.dim(1) == k && (inputs.preScaleIndices != nil ? pre.dim(0) > 0 : pre.dim(0) >= numExperts))
        let biasOK = inputs.bias.map { $0.ndim == 2 && $0.dim(0) >= numExperts && $0.dim(1) == nOut } ?? true
        return preOK && biasOK
    }

    private static func hasValidGatherShapes(
        inputs: MACaQFusedGatherInputs, k: Int
    ) -> Bool {
        guard inputs.weight.ndim == 3, inputs.weight.dtype == .uint32 else { return false }
        let (numExperts, nOut) = (inputs.weight.dim(0), inputs.weight.dim(1))
        let expectedGroups = k / inputs.groupSize
        let expectedPacked = (k * inputs.bits) / 32
        return inputs.weight.dim(2) == expectedPacked
            && inputs.scales.shape == [numExperts, nOut, expectedGroups]
            && (inputs.mode != .affine || inputs.biases?.shape == [numExperts, nOut, expectedGroups])
            && hasGatherPreAndBias(inputs: inputs, k: k, numExperts: numExperts, nOut: nOut)
    }

    private static func canDispatchGatherKernel(
        _ x: MLXArray, k: Int, batchShape: [Int], inputs: MACaQFusedGatherInputs
    ) -> Bool {
        if let preIdx = inputs.preScaleIndices {
            guard preIdx.dtype.isInteger,
                  BasaltMetalSubstrate.broadcastShape(preIdx.shape, batchShape) == batchShape else { return false }
        }
        return isSupportedGatherKernel(x, inputs: inputs) && hasValidGatherShapes(inputs: inputs, k: k)
    }

    private static func gatherFallback(
        _ x: MLXArray, indices: MLXArray, inputs: MACaQFusedGatherInputs
    ) -> MLXArray {
        let origType = x.dtype
        let numExperts = inputs.weight.dim(0)
        let separatePre = inputs.preScaleIndices != nil && inputs.preScale.ndim == 2
        let preIdx = separatePre ? inputs.preScaleIndices! : indices
        let preExperts = separatePre ? inputs.preScale.dim(0) : numExperts
        let rotated = MACaQFusedKernels.switchBlockHadamard(
            x, indices: preIdx, preScale: inputs.preScale,
            blockSize: inputs.hadamardBlock, numExperts: preExperts)
        let idx64 = indices.asType(.int64)
        var valid = (idx64 .>= Int64(0)) .&& (idx64 .< Int64(numExperts))
        if separatePre {
            let p64 = preIdx.asType(.int64)
            valid = valid .&& (p64 .>= Int64(0)) .&& (p64 .< Int64(preExperts))
        }
        let safeIdx = which(valid, idx64, Int64(0)).asType(.int32)
        let raw: MLXArray
        if inputs.mode != .affine {
            raw = MLX.gatherQuantizedMM(
                rotated.asType(.float32), inputs.weight, scales: inputs.scales.asType(.uint8), biases: nil,
                rhsIndices: safeIdx, transpose: true, groupSize: inputs.groupSize, bits: inputs.bits, mode: inputs.mode)
        } else {
            let s = inputs.scales.asType(.float32)
            let qb = inputs.biases?.asType(.float32) ?? MLXArray.zeros(s.shape, dtype: .float32)
            raw = MLX.gatherQuantizedMM(
                rotated.asType(.float32), inputs.weight, scales: s, biases: qb,
                rhsIndices: safeIdx, transpose: true, groupSize: inputs.groupSize, bits: inputs.bits, mode: inputs.mode)
        }
        var out = raw.asType(.float32)
        if let bias = inputs.bias {
            out = out + expandedDimensions(bias.asType(.float32).take(safeIdx, axis: 0), axis: -2)
        }
        let mask = valid.reshaped(indices.shape + [1, 1])
        return which(mask, out, MLXArray.zeros(out.shape, dtype: .float32)).asType(origType)
    }

    private static func emptyGatherOutput(
        outShape: [Int], batchShape: [Int], indices: MLXArray, numExperts: Int, bias: MLXArray?, dtype: DType
    ) -> MLXArray {
        let zero = MLXArray.zeros(outShape, dtype: dtype)
        guard outShape.allSatisfy({ $0 > 0 }), numExperts > 0, let bias else { return zero }
        let idxB = indices.shape == batchShape ? indices : broadcast(indices, to: batchShape)
        let idx64 = idxB.asType(.int64)
        let valid = (idx64 .>= Int64(0)) .&& (idx64 .< Int64(numExperts))
        let safeIdx = which(valid, idx64, Int64(0)).asType(.int32)
        let gathered = expandedDimensions(bias.asType(dtype).take(safeIdx, axis: 0), axis: -2)
        return which(valid.reshaped(batchShape + [1, 1]), zero + gathered, zero).asType(dtype)
    }
}

private struct GatherDispatchShape {
    let xBatch: [Int]
    let batchShape: [Int]
    let rows: Int
    let k: Int
    let nOut: Int
    let outShape: [Int]
}

extension MACaQFusedMatmul {
    package static func gather(
        _ x: MLXArray, indices: MLXArray, weight: MLXArray, switchLayer: MACaQSwitchLinear, bias: MLXArray?
    ) -> MLXArray {
        let spec = MACaQLayerSpec(bits: switchLayer.bits, groupSize: switchLayer.groupSize, mode: switchLayer.mode, hadamardBlock: switchLayer.hadamardBlock)
        let packed = MACaQPackedWeights(weight: weight, scales: switchLayer.scales, biases: switchLayer.biases)
        let inputs = MACaQFusedGatherInputs(packed: packed, preScale: switchLayer.preScale, spec: spec, bias: bias)
        return gather(x, indices: indices, inputs: inputs)
    }

    package static func gather(
        _ x: MLXArray, indices: MLXArray, inputs: MACaQFusedGatherInputs
    ) -> MLXArray {
        if hasFloat64([x, indices, inputs.weight, inputs.scales, inputs.biases, inputs.preScale, inputs.bias, inputs.preScaleIndices]) {
            return Device.withDefaultDevice(.cpu) { gather(x, indices: indices, inputs: inputs) }
        }
        let origType = x.dtype
        let xBatch = x.ndim >= 2 ? Array(x.shape.dropLast(2)) : []
        let validBroadcast = BasaltMetalSubstrate.broadcastShape(xBatch, indices.shape)
        let batchShape = validBroadcast ?? indices.shape
        let batch = batchShape.reduce(1, *)
        let (rows, k) = x.ndim >= 2 ? (x.dim(-2), x.dim(-1)) : (0, 0)
        let (numExperts, nOut) = (inputs.weight.ndim >= 1 ? inputs.weight.dim(0) : 0, inputs.weight.ndim >= 2 ? inputs.weight.dim(1) : 0)
        let outShape = batchShape + [max(0, rows), max(0, nOut)]
        guard k > 0, rows > 0, nOut > 0, numExperts > 0, x.size > 0, indices.size > 0, batch > 0,
              validBroadcast != nil else {
            return emptyGatherOutput(
                outShape: outShape, batchShape: batchShape, indices: indices,
                numExperts: k == 0 && validBroadcast != nil ? numExperts : 0, bias: inputs.bias, dtype: origType)
        }
        let idxB = indices.shape == batchShape ? indices : broadcast(indices, to: batchShape)
        guard canDispatchGatherKernel(x, k: k, batchShape: batchShape, inputs: inputs) else {
            let targetXShape = batchShape + [rows, k]
            let xExp = x.shape == targetXShape ? x : broadcast(x, to: targetXShape)
            return gatherFallback(xExp, indices: idxB, inputs: inputs)
        }
        let shape = GatherDispatchShape(
            xBatch: xBatch, batchShape: batchShape, rows: rows, k: k, nOut: nOut, outShape: outShape)
        return runGatherKernel(x: x, idxB: idxB, shape: shape, inputs: inputs)
    }

    private static func runGatherKernel(
        x: MLXArray,
        idxB: MLXArray,
        shape: GatherDispatchShape,
        inputs: MACaQFusedGatherInputs
    ) -> MLXArray {
        let origType = x.dtype
        let flatTasks = shape.batchShape.reduce(1, *) * shape.rows
        let xFlat = flattenGatherX(x, shape: shape, flatTasks: flatTasks)
        let idxFlat = expandGatherIndices(idxB, batchShape: shape.batchShape, rows: shape.rows, flatTasks: flatTasks)
        let separatePre = inputs.preScaleIndices != nil && inputs.preScale.ndim == 2
        let preIdxFlat: MLXArray
        if separatePre, let preIndices = inputs.preScaleIndices {
            let preB = preIndices.shape == shape.batchShape ? preIndices : broadcast(preIndices, to: shape.batchShape)
            preIdxFlat = expandGatherIndices(preB, batchShape: shape.batchShape, rows: shape.rows, flatTasks: flatTasks)
        } else {
            preIdxFlat = idxFlat
        }
        let outputsPerThreadgroup = rowsPerThreadgroup * outputsPerSimdgroup
        let nGroups = (shape.nOut + outputsPerThreadgroup - 1) / outputsPerThreadgroup
        let dummy = MLXArray.zeros([2], dtype: origType)
        let preClean = cleanDType(inputs.preScale)
        let scalesClean = inputs.mode == .mxfp4 ? inputs.scales.asType(.uint8) : cleanDType(inputs.scales)
        let biasesClean = inputs.biases.map(cleanDType) ?? dummy
        let biasClean = inputs.bias.map(cleanDType) ?? dummy
        let out = fusedGatherKernel(
            [xFlat, idxFlat, preIdxFlat, inputs.weight, scalesClean, biasesClean, preClean, biasClean],
            template: [
                ("T", origType), ("TP", preClean.dtype), ("TS", scalesClean.dtype),
                ("TQB", biasesClean.dtype), ("TB", biasClean.dtype),
                ("B", inputs.hadamardBlock), ("BITS", inputs.bits), ("G", inputs.groupSize),
                ("IS_MXFP4", inputs.mode == .mxfp4), ("HAS_QBIASES", inputs.biases != nil),
                ("PER_EXPERT_PRE", inputs.preScale.ndim == 2), ("SEPARATE_PRE_INDICES", separatePre),
                ("HAS_BIAS", inputs.bias != nil),
            ],
            grid: (32, nGroups * rowsPerThreadgroup, flatTasks),
            threadGroup: (32, rowsPerThreadgroup, 1),
            outputShapes: [[flatTasks, shape.nOut]],
            outputDTypes: [origType]
        )[0]
        return out.reshaped(shape.outShape)
    }

    private static func flattenGatherX(
        _ x: MLXArray, shape: GatherDispatchShape, flatTasks: Int
    ) -> MLXArray {
        let canDirectBroadcast = shape.rows == 1
            && !shape.xBatch.isEmpty
            && shape.xBatch.count == shape.batchShape.count
            && shape.xBatch.dropLast() == shape.batchShape.dropLast()
            && shape.xBatch.last == 1
            && (shape.batchShape.last ?? 1) > 1
        if canDirectBroadcast {
            let xRows = flatTasks / shape.batchShape.last!
            return x.reshaped(xRows, shape.k)
        }
        let targetXShape = shape.batchShape + [shape.rows, shape.k]
        let xExp = x.shape == targetXShape ? x : broadcast(x, to: targetXShape)
        return xExp.reshaped(flatTasks, shape.k)
    }

    private static func expandGatherIndices(
        _ idxB: MLXArray, batchShape: [Int], rows: Int, flatTasks: Int
    ) -> MLXArray {
        let expanded = rows == 1
            ? idxB.asType(.int64)
            : broadcast(idxB.asType(.int64).expandedDimensions(axis: -1), to: batchShape + [rows])
        return expanded.reshaped(flatTasks)
    }
}

private let fusedLinearKernel = MLXFast.metalKernel(
    name: "macaq_fused_linear_qmm",
    inputNames: ["x", "w", "scales", "qbiases", "pre_scale", "row_scale", "bias"],
    outputNames: ["out"],
    source: MACaQFusedMatmulMSL.linearSource,
    header: BasaltMetalSubstrate.combinedHeader + MACaQFusedMatmulMSL.helpers
)

private let fusedGatherKernel = MLXFast.metalKernel(
    name: "macaq_fused_gather_qmm",
    inputNames: ["x", "rhs_indices", "pre_indices", "w", "scales", "qbiases", "pre_scale", "bias"],
    outputNames: ["out"],
    source: MACaQFusedMatmulMSL.gatherSource,
    header: BasaltMetalSubstrate.combinedHeader + MACaQFusedMatmulMSL.helpers
)

extension MACaQQuantizedLinear {
    package static let densePrefillMinRows = 64

    func prefillDequantizedMatmul(_ rotated: MLXArray) -> MLXArray? {
        let allowedBits = mode == .affine ? (bits == 2 || bits == 3 || bits == 4) : (mode == .mxfp4 && bits == 4)
        guard !training, Device.defaultDevice() == .gpu, rotated.dtype == .bfloat16,
              allowedBits, rotated.ndim >= 2
        else { return nil }
        let k = rotated.dim(-1)
        guard k > 0, rotated.size / k >= Self.densePrefillMinRows else { return nil }
        let dense = dequantized(
            weight, scales: scales, biases: biases,
            groupSize: groupSize, bits: bits, mode: mode, dtype: .bfloat16)
        return MLX.matmul(rotated, dense.transposed())
    }
}
