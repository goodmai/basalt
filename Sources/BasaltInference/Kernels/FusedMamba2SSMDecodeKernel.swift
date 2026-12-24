import Foundation
import MLX
import MLXNN

package struct Mamba2SSMDispatchGeometry: Sendable, Equatable {
    package let tile: Int
    package let threadgroupsX: Int
    package let threadgroupsY: Int
    package let threadgroupsZ: Int
    package let grid: (Int, Int, Int)
    package let threadGroup: (Int, Int, Int)

    package var totalThreadgroups: Int {
        threadgroupsX * threadgroupsY * threadgroupsZ
    }

    package static func == (lhs: Mamba2SSMDispatchGeometry, rhs: Mamba2SSMDispatchGeometry) -> Bool {
        lhs.tile == rhs.tile
            && lhs.threadgroupsX == rhs.threadgroupsX
            && lhs.threadgroupsY == rhs.threadgroupsY
            && lhs.threadgroupsZ == rhs.threadgroupsZ
            && lhs.grid == rhs.grid
            && lhs.threadGroup == rhs.threadGroup
    }
}

package struct Mamba2SSMGeometryConfig: Sendable, Equatable {
    package let numHeads: Int
    package let headDim: Int
    package let numGroups: Int
    package let ssmStateSize: Int

    package init(numHeads: Int, headDim: Int, numGroups: Int, ssmStateSize: Int) {
        self.numHeads = numHeads
        self.headDim = headDim
        self.numGroups = numGroups
        self.ssmStateSize = ssmStateSize
    }
}

package struct Mamba2SSMStep {
    package var hiddenStates: MLXArray
    package var b: MLXArray
    package var c: MLXArray
    package var dt: MLXArray
    package var state: MLXArray
    package var gate: MLXArray?

    package init(
        hiddenStates: MLXArray,
        b: MLXArray,
        c: MLXArray,
        dt: MLXArray,
        state: MLXArray,
        gate: MLXArray? = nil
    ) {
        self.hiddenStates = hiddenStates
        self.b = b
        self.c = c
        self.dt = dt
        self.state = state
        self.gate = gate
    }
}

package struct Mamba2SSMGroupNorm {
    package var weight: MLXArray
    package var eps: Float

    package init(weight: MLXArray, eps: Float = 1e-5) {
        self.weight = weight
        self.eps = eps
    }
}

package struct Mamba2SSMParameters {
    package var aLog: MLXArray
    package var d: MLXArray
    package var dtBias: MLXArray
    package var timeStepLimit: ClosedRange<Float>
    package var norm: Mamba2SSMGroupNorm?

    package init(
        aLog: MLXArray,
        d: MLXArray,
        dtBias: MLXArray,
        timeStepLimit: ClosedRange<Float> = 0.001 ... 100.0,
        norm: Mamba2SSMGroupNorm? = nil
    ) {
        self.aLog = aLog
        self.d = d
        self.dtBias = dtBias
        self.timeStepLimit = timeStepLimit
        self.norm = norm
    }
}

package struct Mamba2SSMDecodeRequest {
    package var step: Mamba2SSMStep
    package var parameters: Mamba2SSMParameters

    package init(step: Mamba2SSMStep, parameters: Mamba2SSMParameters) {
        self.step = step
        self.parameters = parameters
    }
}

package enum FusedMamba2SSMDecodeKernel {
    package static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    package static let minimumTargetThreadgroups = 64

    private static let ssmKernel = MLXFast.metalKernel(
        name: "basalt_fused_mamba2_ssm_decode",
        inputNames: ["x", "a_log", "b_in", "c_in", "d_in", "dt_in", "dt_bias", "state_in", "time_step_limit", "gate_in"],
        outputNames: ["out", "state_out"],
        source: FusedMamba2SSMDecodeMSL.ssmDecodeSource,
        header: FusedMamba2SSMDecodeMSL.header,
        ensureRowContiguous: true
    )

    private static let groupRMSNormKernel = MLXFast.metalKernel(
        name: "basalt_mamba2_group_rmsnorm",
        inputNames: ["y_in", "norm_w", "eps_buf"],
        outputNames: ["out"],
        source: FusedMamba2SSMDecodeMSL.groupRMSNormSource,
        header: FusedMamba2SSMDecodeMSL.header,
        ensureRowContiguous: true
    )

    package static func dispatchGeometry(batch: Int, numHeads: Int, headDim: Int) -> Mamba2SSMDispatchGeometry {
        let maxTile = max(1, min(8, headDim))
        var tile = maxTile
        while tile > 1 {
            let yGroups = (headDim + tile - 1) / tile
            if numHeads * yGroups * batch >= minimumTargetThreadgroups {
                break
            }
            tile /= 2
        }
        let yGroups = (headDim + tile - 1) / tile
        return Mamba2SSMDispatchGeometry(
            tile: tile,
            threadgroupsX: numHeads,
            threadgroupsY: yGroups,
            threadgroupsZ: batch,
            grid: (32 * numHeads, tile * yGroups, batch),
            threadGroup: (32, tile, 1)
        )
    }

    package static func supports(_ req: Mamba2SSMDecodeRequest) -> Bool {
        let step = req.step
        let params = req.parameters
        guard Device.defaultDevice() == .gpu,
              step.hiddenStates.ndim == 4,
              step.hiddenStates.dim(1) == 1,
              step.b.ndim == 4,
              step.c.shape == step.b.shape,
              params.timeStepLimit.lowerBound.isFinite,
              !params.timeStepLimit.upperBound.isNaN,
              params.timeStepLimit.lowerBound <= params.timeStepLimit.upperBound
        else { return false }
        let (batch, _, numHeads, headDim) = step.hiddenStates.shape4
        let numGroups = step.b.dim(2)
        let stateSize = step.b.dim(3)
        guard batch > 0, numHeads > 0, headDim > 0, numGroups > 0, stateSize > 0,
              step.b.dim(0) == batch, step.b.dim(1) == 1,
              numHeads.isMultiple(of: numGroups),
              supportsCoreShapesAndDTypes(req, batch: batch, numHeads: numHeads, headDim: headDim, stateSize: stateSize)
        else { return false }
        return supportsOptionalNormAndGate(req, batch: batch, numHeads: numHeads, headDim: headDim)
    }

    package static func decode(
        _ req: Mamba2SSMDecodeRequest,
        useMetal: Bool = true
    ) -> (output: MLXArray, nextState: MLXArray) {
        guard useMetal, supports(req) else {
            return referenceDecode(req)
        }
        return dispatchMetal(req)
    }

    package static func referenceDecode(_ req: Mamba2SSMDecodeRequest) -> (output: MLXArray, nextState: MLXArray) {
        let step = req.step
        let params = req.parameters
        let origType = step.hiddenStates.dtype
        let stateType = step.state.dtype
        let (batch, seqLen, numHeads, headDim) = step.hiddenStates.shape4
        let numGroups = step.b.dim(2)
        let stateSize = step.b.dim(3)
        let repeats = numHeads / numGroups
        let rawDt = step.dt.asType(.float32) + params.dtBias.asType(.float32).reshaped(1, 1, numHeads)
        let dt = clip(softplus(rawDt), min: params.timeStepLimit.lowerBound, max: params.timeStepLimit.upperBound)
        let aVal = -exp(minimum(params.aLog.asType(.float32), MLXArray(Float(88.0))))
        let dA = exp(clip(dt * aVal.reshaped(1, 1, numHeads), min: Float(-88.0), max: Float(88.0)))
        let xF32 = step.hiddenStates.asType(.float32)
        let bRep = repeated(step.b.asType(.float32), count: repeats, axis: 2)
        let cRep = repeated(step.c.asType(.float32), count: repeats, axis: 2)
        let dtX = dt.reshaped(batch, seqLen, numHeads, 1) * xF32
        let dB = dtX.reshaped(batch, seqLen, numHeads, headDim, 1) * bRep.reshaped(batch, seqLen, numHeads, 1, stateSize)
        var stateF32 = step.state.asType(.float32)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(seqLen)
        for idx in 0 ..< seqLen {
            let decay = dA[0..., idx, 0...].reshaped(batch, numHeads, 1, 1)
            stateF32 = decay * stateF32 + dB[0..., idx, 0..., 0..., 0...]
            let cStep = cRep[0..., idx, 0..., 0...].reshaped(batch, numHeads, 1, stateSize)
            outputs.append(sum(stateF32 * cStep, axis: -1).reshaped(batch, 1, numHeads, headDim))
        }
        var yF32 = (outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 1))
            + xF32 * params.d.asType(.float32).reshaped(1, 1, numHeads, 1)
        yF32 = applyReferenceGateAndNorm(yF32, req: req, batch: batch, numHeads: numHeads, headDim: headDim, numGroups: numGroups)
        return (yF32.asType(origType), stateF32.asType(stateType))
    }
}

private extension FusedMamba2SSMDecodeKernel {
    static func supportsCoreShapesAndDTypes(
        _ req: Mamba2SSMDecodeRequest,
        batch: Int,
        numHeads: Int,
        headDim: Int,
        stateSize: Int
    ) -> Bool {
        let step = req.step
        let params = req.parameters
        guard params.aLog.shape == [numHeads],
              params.d.shape == [numHeads],
              params.dtBias.shape == [numHeads],
              step.dt.shape == [batch, 1, numHeads],
              step.state.shape == [batch, numHeads, headDim, stateSize]
        else { return false }
        let tensors = [step.hiddenStates, params.aLog, step.b, step.c, params.d, step.dt, params.dtBias, step.state]
        return tensors.allSatisfy { supportedDTypes.contains($0.dtype) }
    }

    static func supportsOptionalNormAndGate(
        _ req: Mamba2SSMDecodeRequest,
        batch: Int,
        numHeads: Int,
        headDim: Int
    ) -> Bool {
        let intermediate = numHeads * headDim
        if let gate = req.step.gate {
            let validShape = gate.shape == [batch, 1, intermediate] || gate.shape == [batch, 1, numHeads, headDim]
            guard validShape, supportedDTypes.contains(gate.dtype) else { return false }
        }
        if let norm = req.parameters.norm {
            guard norm.weight.shape == [intermediate],
                  supportedDTypes.contains(norm.weight.dtype),
                  norm.eps > 0, norm.eps.isFinite
            else { return false }
        }
        return true
    }

    static func applyReferenceGateAndNorm(
        _ y: MLXArray,
        req: Mamba2SSMDecodeRequest,
        batch: Int,
        numHeads: Int,
        headDim: Int,
        numGroups: Int
    ) -> MLXArray {
        var result = y
        if let gate = req.step.gate {
            result = result * silu(gate.asType(.float32).reshaped(y.shape))
        }
        if let norm = req.parameters.norm {
            let groupSize = (numHeads / numGroups) * headDim
            let grouped = result.reshaped(batch, y.dim(1), numGroups, groupSize)
            let invRms = rsqrt(mean(grouped * grouped, axis: -1, keepDims: true) + norm.eps)
            let flat = (grouped * invRms).reshaped(batch, y.dim(1), numHeads * headDim)
            result = (flat * norm.weight.asType(.float32)).reshaped(y.shape)
        }
        return result
    }

    static func dispatchMetal(_ req: Mamba2SSMDecodeRequest) -> (output: MLXArray, nextState: MLXArray) {
        let step = req.step
        let params = req.parameters
        let (batch, _, numHeads, headDim) = step.hiddenStates.shape4
        let numGroups = step.b.dim(2)
        let stateSize = step.b.dim(3)
        let hasNorm = params.norm != nil
        let outDType: DType = hasNorm ? .float32 : step.hiddenStates.dtype
        let gateArr = step.gate?.reshaped(batch, 1, numHeads, headDim)
            ?? MLXArray.zeros([1], dtype: step.hiddenStates.dtype)
        let upperLimit = params.timeStepLimit.upperBound.isFinite ? params.timeStepLimit.upperBound : Float.greatestFiniteMagnitude
        let limitArr = MLXArray([params.timeStepLimit.lowerBound, upperLimit])
        let geo = dispatchGeometry(batch: batch, numHeads: numHeads, headDim: headDim)
        let outputs = ssmKernel(
            [step.hiddenStates, params.aLog, step.b, step.c, params.d, step.dt, params.dtBias, step.state, limitArr, gateArr],
            template: [
                ("T", step.hiddenStates.dtype), ("U", step.state.dtype), ("TOUT", outDType),
                ("TG", gateArr.dtype), ("TA", params.aLog.dtype), ("TB", step.b.dtype),
                ("TC", step.c.dtype), ("TD", params.d.dtype), ("TDT", step.dt.dtype),
                ("TBias", params.dtBias.dtype),
                ("H", numHeads), ("DH", headDim), ("DS", stateSize),
                ("HEADS_PER_GROUP", numHeads / numGroups), ("HAS_GATE", step.gate != nil),
            ],
            grid: geo.grid,
            threadGroup: geo.threadGroup,
            outputShapes: [step.hiddenStates.shape, step.state.shape],
            outputDTypes: [outDType, step.state.dtype]
        )
        guard let norm = params.norm else {
            return (outputs[0], outputs[1])
        }
        let groupSize = (numHeads / numGroups) * headDim
        let numSG = max(1, min(8, (groupSize + 31) / 32))
        let tg = numSG * 32
        let normed = groupRMSNormKernel(
            [outputs[0].reshaped(batch, numGroups, groupSize), norm.weight, MLXArray([norm.eps])],
            template: [
                ("T", step.hiddenStates.dtype), ("TW", norm.weight.dtype),
                ("NUM_GROUPS", numGroups), ("GROUP_SIZE", groupSize),
                ("NSG", numSG), ("TG", tg),
            ],
            grid: (tg, numGroups, batch),
            threadGroup: (tg, 1, 1),
            outputShapes: [[batch, numGroups, groupSize]],
            outputDTypes: [step.hiddenStates.dtype]
        )[0].reshaped(step.hiddenStates.shape)
        return (normed, outputs[1])
    }
}
