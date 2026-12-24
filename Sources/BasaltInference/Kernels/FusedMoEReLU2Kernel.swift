import Foundation
import MLX

package struct MoEReLU2QuantWeights {
    package var weight: MLXArray
    package var scales: MLXArray
    package var biases: MLXArray
    package var bias: MLXArray?
    package var groupSize: Int
    package var bits: Int

    package init(
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        bias: MLXArray? = nil,
        groupSize: Int = 64,
        bits: Int = 4
    ) {
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.bias = bias
        self.groupSize = groupSize
        self.bits = bits
    }
}

package struct MoEReLU2PreTransform {
    package var preScale: MLXArray?
    package var preScaleIndices: MLXArray?
    package var hadamardBlock: Int

    package static var identity: MoEReLU2PreTransform { MoEReLU2PreTransform() }

    package init(
        preScale: MLXArray? = nil,
        preScaleIndices: MLXArray? = nil,
        hadamardBlock: Int = 0
    ) {
        self.preScale = preScale
        self.preScaleIndices = preScaleIndices
        self.hadamardBlock = hadamardBlock
    }
}

package struct MoEReLU2FC1Request {
    package var x: MLXArray
    package var weights: MoEReLU2QuantWeights
    package var indices: MLXArray?
    package var transform: MoEReLU2PreTransform

    package init(
        x: MLXArray,
        weights: MoEReLU2QuantWeights,
        indices: MLXArray? = nil,
        transform: MoEReLU2PreTransform = .identity
    ) {
        self.x = x
        self.weights = weights
        self.indices = indices
        self.transform = transform
    }
}

package struct MoEReLU2DownReduceRequest {
    package var hidden: MLXArray
    package var indices: MLXArray
    package var routerWeights: MLXArray
    package var weights: MoEReLU2QuantWeights
    package var transform: MoEReLU2PreTransform

    package init(
        hidden: MLXArray,
        indices: MLXArray,
        routerWeights: MLXArray,
        weights: MoEReLU2QuantWeights,
        transform: MoEReLU2PreTransform = .identity
    ) {
        self.hidden = hidden
        self.indices = indices
        self.routerWeights = routerWeights
        self.weights = weights
        self.transform = transform
    }
}

package enum FusedMoEReLU2Kernel {
    package static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    package static let supportedBits: Set<Int> = [2, 3, 4, 6, 8]
    package static let supportedGroupSizes: Set<Int> = [32, 64, 128]
    package static let supportedHadamardBlocks: Set<Int> = [0, 32, 64]
    package static let maxDownReduceK = 4_096
    package static let maxFC1TransformK = 4_096

    private static let fc1Kernel = MLXFast.metalKernel(
        name: "basalt_fused_moe_affine_relu2_fc1",
        inputNames: ["x", "rhs_indices", "pre_indices", "pre_scale", "w", "scales", "qbiases", "bias"],
        outputNames: ["out"],
        source: FusedMoEReLU2MSL.fc1Source,
        header: FusedMoEReLU2MSL.header,
        ensureRowContiguous: true
    )

    private static let downReduceKernel = MLXFast.metalKernel(
        name: "basalt_fused_moe_relu2_down_reduce",
        inputNames: ["h1", "rhs_indices", "pre_indices", "router_w", "pre_scale", "w", "scales", "qbiases", "bias"],
        outputNames: ["out"],
        source: FusedMoEReLU2MSL.downReduceSource,
        header: FusedMoEReLU2MSL.header,
        ensureRowContiguous: true
    )

    package static func supportsFC1(_ req: MoEReLU2FC1Request) -> Bool {
        let hadBlock = req.transform.hadamardBlock
        guard Device.defaultDevice() == .gpu,
              req.x.ndim >= 2,
              req.x.size > 0,
              supportedDTypes.contains(req.x.dtype),
              supportedBits.contains(req.weights.bits),
              supportedGroupSizes.contains(req.weights.groupSize),
              supportedHadamardBlocks.contains(hadBlock)
        else { return false }
        let k = req.x.dim(-1)
        let hasTransform = hadBlock != 0 || req.transform.preScale != nil
        guard k > 0, k.isMultiple(of: req.weights.groupSize), k.isMultiple(of: 32),
              hadBlock == 0 || k.isMultiple(of: hadBlock),
              !hasTransform || k <= maxFC1TransformK
        else { return false }
        if let indices = req.indices {
            return supportsSwitchFC1Geometry(req, indices: indices, k: k)
        }
        return supportsDenseFC1Geometry(req, k: k)
    }

    package static func fc1ReLU2(_ req: MoEReLU2FC1Request, useMetal: Bool = true) -> MLXArray {
        guard useMetal, supportsFC1(req) else {
            return referenceFC1ReLU2(req)
        }
        if let indices = req.indices {
            return dispatchSwitchFC1(req, indices: indices)
        }
        return dispatchDenseFC1(req)
    }

    package static func supportsDownReduce(_ req: MoEReLU2DownReduceRequest) -> Bool {
        let hadBlock = req.transform.hadamardBlock
        guard Device.defaultDevice() == .gpu,
              req.hidden.ndim >= 3,
              req.hidden.size > 0,
              req.indices.ndim == req.hidden.ndim - 1,
              req.routerWeights.shape == req.indices.shape,
              supportedDTypes.contains(req.hidden.dtype),
              supportedDTypes.contains(req.routerWeights.dtype),
              supportedBits.contains(req.weights.bits),
              supportedGroupSizes.contains(req.weights.groupSize),
              supportedHadamardBlocks.contains(hadBlock)
        else { return false }
        let k = req.hidden.dim(-1)
        let topK = req.hidden.dim(-2)
        guard k > 0, k <= maxDownReduceK, topK > 0,
              k.isMultiple(of: req.weights.groupSize),
              k.isMultiple(of: 32),
              hadBlock == 0 || k.isMultiple(of: hadBlock)
        else { return false }
        return supportsDownReduceWeights(req, k: k)
    }

    package static func relu2DownReduce(_ req: MoEReLU2DownReduceRequest, useMetal: Bool = true) -> MLXArray {
        guard useMetal, supportsDownReduce(req) else {
            return referenceReLU2DownReduce(req)
        }
        return dispatchDownReduce(req)
    }

    package static func referenceFC1ReLU2(_ req: MoEReLU2FC1Request) -> MLXArray {
        let origType = req.x.dtype
        let w = req.weights
        let (xIn, preValid) = applyReferenceFC1Transform(req)
        let s = w.scales.asType(.float32)
        let qb = w.biases.asType(.float32)
        var out: MLXArray
        if let indices = req.indices {
            let numExperts = w.weight.dim(0)
            let idx64 = indices.asType(.int64)
            let valid = preValid.map { (idx64 .>= Int64(0)) .&& (idx64 .< Int64(numExperts)) .&& $0 }
                ?? ((idx64 .>= Int64(0)) .&& (idx64 .< Int64(numExperts)))
            let safeIdx = which(valid, idx64, Int64(0)).asType(.int32)
            out = MLX.gatherQuantizedMM(
                xIn, w.weight, scales: s, biases: qb,
                rhsIndices: safeIdx, transpose: true, groupSize: w.groupSize, bits: w.bits, mode: .affine
            )
            if let bias = w.bias {
                out = out + expandedDimensions(bias.asType(.float32).take(safeIdx, axis: 0), axis: -2)
            }
            out = which(valid.reshaped(indices.shape + [1, 1]), out, MLXArray.zeros(out.shape, dtype: .float32))
        } else {
            out = MLX.quantizedMM(
                xIn, w.weight, scales: s, biases: qb,
                transpose: true, groupSize: w.groupSize, bits: w.bits, mode: .affine
            )
            if let bias = w.bias {
                out = out + bias.asType(.float32)
            }
        }
        let clamped = maximum(out, MLXArray(Float(0), dtype: .float32))
        return (clamped * clamped).asType(origType)
    }

    package static func referenceReLU2DownReduce(_ req: MoEReLU2DownReduceRequest) -> MLXArray {
        let origType = req.hidden.dtype
        let w = req.weights
        let numExperts = w.weight.dim(0)
        let idx64 = req.indices.asType(.int64)
        let valid = (idx64 .>= Int64(0)) .&& (idx64 .< Int64(numExperts))
        let safeIdx = which(valid, idx64, Int64(0)).asType(.int32)
        let clamped = maximum(req.hidden.asType(.float32), MLXArray(Float(0), dtype: .float32))
        var activated = clamped * clamped
        var validMask = valid
        if let preScale = req.transform.preScale {
            let ps = preScale.asType(.float32)
            if ps.ndim == 2 {
                let rawPreIdx = req.transform.preScaleIndices ?? req.indices
                let p64 = rawPreIdx.asType(.int64)
                let preValid = (p64 .>= Int64(0)) .&& (p64 .< Int64(ps.dim(0)))
                let safePreIdx = which(preValid, p64, Int64(0)).asType(.int32)
                activated = activated * ps.take(safePreIdx, axis: 0)
                validMask = validMask .&& preValid
            } else {
                activated = activated * ps
            }
        }
        if req.transform.hadamardBlock > 1 {
            let invSqrt = 1.0 / Float(req.transform.hadamardBlock).squareRoot()
            activated = hadamardTransform(activated.reshaped(-1, req.transform.hadamardBlock), scale: invSqrt)
                .reshaped(req.hidden.shape)
        }
        let expanded = expandedDimensions(activated, axis: -2)
        var projected = MLX.gatherQuantizedMM(
            expanded, w.weight, scales: w.scales.asType(.float32), biases: w.biases.asType(.float32),
            rhsIndices: safeIdx, transpose: true, groupSize: w.groupSize, bits: w.bits, mode: .affine
        ).squeezed(axis: -2)
        if let bias = w.bias {
            projected = projected + bias.asType(.float32).take(safeIdx, axis: 0)
        }
        let rw = req.routerWeights.asType(.float32)
        let finite = validMask .&& isFinite(projected.max(axis: -1)) .&& isFinite(rw)
        let masked = which(finite.expandedDimensions(axis: -1), projected * rw.expandedDimensions(axis: -1), MLXArray(Float(0)))
        return sum(masked, axis: -2).asType(origType)
    }
}

private extension FusedMoEReLU2Kernel {
    static func applyReferenceFC1Transform(_ req: MoEReLU2FC1Request) -> (MLXArray, MLXArray?) {
        var xIn = req.x.asType(.float32)
        var preValidMask: MLXArray?
        if let preScale = req.transform.preScale {
            let ps = preScale.asType(.float32)
            if ps.ndim == 2, let indices = req.indices {
                let rawPreIdx = req.transform.preScaleIndices ?? indices
                let p64 = rawPreIdx.asType(.int64)
                let preValid = (p64 .>= Int64(0)) .&& (p64 .< Int64(ps.dim(0)))
                let safePreIdx = which(preValid, p64, Int64(0)).asType(.int32)
                xIn = xIn * expandedDimensions(ps.take(safePreIdx, axis: 0), axis: -2)
                preValidMask = preValid
            } else {
                xIn = xIn * ps
            }
        }
        if req.transform.hadamardBlock > 1 {
            let shape = xIn.shape
            let invSqrt = 1.0 / Float(req.transform.hadamardBlock).squareRoot()
            xIn = hadamardTransform(xIn.reshaped(-1, req.transform.hadamardBlock), scale: invSqrt)
                .reshaped(shape)
        }
        return (xIn, preValidMask)
    }

    static func supportsPreTransform(_ transform: MoEReLU2PreTransform, k: Int, indices: MLXArray?) -> Bool {
        guard let preScale = transform.preScale else { return true }
        guard supportedDTypes.contains(preScale.dtype) else { return false }
        if preScale.ndim == 1 { return preScale.dim(0) == k }
        guard let indices, preScale.ndim == 2, preScale.dim(0) > 0, preScale.dim(1) == k else {
            return false
        }
        if let preIdx = transform.preScaleIndices {
            return preIdx.dtype.isInteger && preIdx.shape == indices.shape
        }
        return true
    }

    static func supportsDenseFC1Geometry(_ req: MoEReLU2FC1Request, k: Int) -> Bool {
        let w = req.weights
        let expectedPacked = (k * w.bits) / 32
        let expectedGroups = k / w.groupSize
        guard w.weight.ndim == 2, w.weight.dtype == .uint32,
              w.weight.dim(0) > 0, w.weight.dim(1) == expectedPacked,
              w.scales.shape == [w.weight.dim(0), expectedGroups],
              w.biases.shape == [w.weight.dim(0), expectedGroups],
              supportedDTypes.contains(w.scales.dtype),
              supportedDTypes.contains(w.biases.dtype),
              supportsPreTransform(req.transform, k: k, indices: nil)
        else { return false }
        return w.bias.map { $0.shape == [w.weight.dim(0)] && supportedDTypes.contains($0.dtype) } ?? true
    }

    static func supportsSwitchFC1Geometry(_ req: MoEReLU2FC1Request, indices: MLXArray, k: Int) -> Bool {
        let w = req.weights
        let expectedPacked = (k * w.bits) / 32
        let expectedGroups = k / w.groupSize
        guard indices.size > 0,
              indices.dtype.isInteger,
              w.weight.ndim == 3, w.weight.dtype == .uint32,
              w.weight.dim(0) > 0, w.weight.dim(1) > 0, w.weight.dim(2) == expectedPacked,
              w.scales.shape == [w.weight.dim(0), w.weight.dim(1), expectedGroups],
              w.biases.shape == [w.weight.dim(0), w.weight.dim(1), expectedGroups],
              supportedDTypes.contains(w.scales.dtype),
              supportedDTypes.contains(w.biases.dtype),
              let batchShape = BasaltMetalSubstrate.broadcastShape(Array(req.x.shape.dropLast(2)), indices.shape),
              batchShape.allSatisfy({ $0 > 0 }),
              supportsPreTransform(req.transform, k: k, indices: indices)
        else { return false }
        return w.bias.map { $0.shape == [w.weight.dim(0), w.weight.dim(1)] && supportedDTypes.contains($0.dtype) } ?? true
    }

    static func supportsDownReduceWeights(_ req: MoEReLU2DownReduceRequest, k: Int) -> Bool {
        let w = req.weights
        let expectedPacked = (k * w.bits) / 32
        let expectedGroups = k / w.groupSize
        guard req.indices.dtype.isInteger,
              w.weight.ndim == 3, w.weight.dtype == .uint32,
              w.weight.dim(0) > 0, w.weight.dim(1) > 0, w.weight.dim(2) == expectedPacked,
              w.scales.shape == [w.weight.dim(0), w.weight.dim(1), expectedGroups],
              w.biases.shape == [w.weight.dim(0), w.weight.dim(1), expectedGroups],
              supportedDTypes.contains(w.scales.dtype),
              supportedDTypes.contains(w.biases.dtype),
              supportsPreTransform(req.transform, k: k, indices: req.indices)
        else { return false }
        return w.bias.map { $0.shape == [w.weight.dim(0), w.weight.dim(1)] && supportedDTypes.contains($0.dtype) } ?? true
    }
}

private extension FusedMoEReLU2Kernel {
    static func fc1Template(
        xDType: DType,
        weights: MoEReLU2QuantWeights,
        transform: MoEReLU2PreTransform,
        biasDType: DType,
        preScaleDType: DType,
        isSwitch: Bool
    ) -> [(String, any KernelTemplateArg)] {
        let hasTransform = transform.hadamardBlock != 0 || transform.preScale != nil
        return [
            ("T", xDType), ("TS", weights.scales.dtype), ("TQB", weights.biases.dtype),
            ("TB", biasDType), ("TP", preScaleDType),
            ("BITS", weights.bits), ("G", weights.groupSize),
            ("IS_SWITCH", isSwitch), ("HAS_BIAS", weights.bias != nil),
            ("HAD_B", transform.hadamardBlock), ("HAS_PRE", transform.preScale != nil),
            ("PER_EXPERT_PRE", transform.preScale?.ndim == 2),
            ("HAS_TRANSFORM", hasTransform),
            ("TG_X_SIZE", hasTransform ? maxFC1TransformK : 1),
        ]
    }

    static func dispatchDenseFC1(_ req: MoEReLU2FC1Request) -> MLXArray {
        let x = req.x
        let w = req.weights
        let k = x.dim(-1)
        let nOut = w.weight.dim(0)
        let rows = x.size / k
        let outShape = Array(x.shape.dropLast()) + [nOut]
        let dummyIdx = MLXArray.zeros([rows], dtype: .int64)
        let preScale = req.transform.preScale ?? MLXArray.zeros([1], dtype: x.dtype)
        let biasArr = w.bias ?? MLXArray.zeros([1], dtype: x.dtype)
        let nGroups = (nOut + 15) / 16
        let template = fc1Template(
            xDType: x.dtype, weights: w, transform: req.transform,
            biasDType: biasArr.dtype, preScaleDType: preScale.dtype, isSwitch: false
        )
        let out = fc1Kernel(
            [x.reshaped(rows, k), dummyIdx, dummyIdx, preScale,
             w.weight.reshaped(1, nOut, w.weight.dim(1)),
             w.scales.reshaped(1, nOut, w.scales.dim(1)),
             w.biases.reshaped(1, nOut, w.biases.dim(1)), biasArr],
            template: template,
            grid: (32, nGroups * 4, rows),
            threadGroup: (32, 4, 1),
            outputShapes: [[rows, nOut]],
            outputDTypes: [x.dtype]
        )[0]
        return out.reshaped(outShape)
    }

    static func dispatchSwitchFC1(_ req: MoEReLU2FC1Request, indices: MLXArray) -> MLXArray {
        let x = req.x
        let w = req.weights
        let xBatch = Array(x.shape.dropLast(2))
        let batchShape = BasaltMetalSubstrate.broadcastShape(xBatch, indices.shape) ?? indices.shape
        let rows = x.dim(-2)
        let k = x.dim(-1)
        let nOut = w.weight.dim(1)
        let flatTasks = batchShape.reduce(1, *) * rows
        let targetXShape = batchShape + [rows, k]
        let xFlat = (x.shape == targetXShape ? x : broadcast(x, to: targetXShape)).reshaped(flatTasks, k)
        let idxB = indices.shape == batchShape ? indices : broadcast(indices, to: batchShape)
        let idxFlat = (rows == 1 ? idxB : broadcast(idxB.expandedDimensions(axis: -1), to: batchShape + [rows]))
            .asType(.int64).reshaped(flatTasks)
        let preIdxRaw = req.transform.preScaleIndices ?? indices
        let preIdxB = preIdxRaw.shape == batchShape ? preIdxRaw : broadcast(preIdxRaw, to: batchShape)
        let preIdxFlat = (rows == 1 ? preIdxB : broadcast(preIdxB.expandedDimensions(axis: -1), to: batchShape + [rows]))
            .asType(.int64).reshaped(flatTasks)
        let preScale = req.transform.preScale ?? MLXArray.zeros([1], dtype: x.dtype)
        let biasArr = w.bias ?? MLXArray.zeros([1], dtype: x.dtype)
        let nGroups = (nOut + 15) / 16
        let template = fc1Template(
            xDType: x.dtype, weights: w, transform: req.transform,
            biasDType: biasArr.dtype, preScaleDType: preScale.dtype, isSwitch: true
        )
        let out = fc1Kernel(
            [xFlat, idxFlat, preIdxFlat, preScale, w.weight, w.scales, w.biases, biasArr],
            template: template,
            grid: (32, nGroups * 4, flatTasks),
            threadGroup: (32, 4, 1),
            outputShapes: [[flatTasks, nOut]],
            outputDTypes: [x.dtype]
        )[0]
        return out.reshaped(batchShape + [rows, nOut])
    }

    static func dispatchDownReduce(_ req: MoEReLU2DownReduceRequest) -> MLXArray {
        let h1 = req.hidden
        let w = req.weights
        let k = h1.dim(-1)
        let topK = h1.dim(-2)
        let batch = h1.size / (topK * k)
        let nOut = w.weight.dim(1)
        let outShape = Array(h1.shape.dropLast(2)) + [nOut]
        let idxFlat = req.indices.asType(.int64).reshaped(batch, topK)
        let preIdxFlat = (req.transform.preScaleIndices ?? req.indices).asType(.int64).reshaped(batch, topK)
        let preScale = req.transform.preScale ?? MLXArray.zeros([1], dtype: h1.dtype)
        let biasArr = w.bias ?? MLXArray.zeros([1], dtype: h1.dtype)
        let nGroups = (nOut + 15) / 16
        let out = downReduceKernel(
            [h1.reshaped(batch, topK, k), idxFlat, preIdxFlat, req.routerWeights.reshaped(batch, topK),
             preScale, w.weight, w.scales, w.biases, biasArr],
            template: [
                ("T", h1.dtype), ("TW", req.routerWeights.dtype), ("TS", w.scales.dtype),
                ("TQB", w.biases.dtype), ("TP", preScale.dtype), ("TB", biasArr.dtype),
                ("BITS", w.bits), ("G", w.groupSize), ("HAD_B", req.transform.hadamardBlock),
                ("HAS_PRE", req.transform.preScale != nil), ("PER_EXPERT_PRE", req.transform.preScale?.ndim == 2),
                ("HAS_BIAS", w.bias != nil),
            ],
            grid: (128, nGroups, batch),
            threadGroup: (128, 1, 1),
            outputShapes: [[batch, nOut]],
            outputDTypes: [h1.dtype]
        )[0]
        return out.reshaped(outShape)
    }
}
