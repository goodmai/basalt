import Foundation
import MLX
import MLXNN

package struct Mamba2ConvSiluRequest {
    package let projected: MLXArray
    package let convState: MLXArray
    package let convWeight: MLXArray
    package let convBias: MLXArray?
    package let convOffset: Int

    package init(
        projected: MLXArray,
        convState: MLXArray,
        convWeight: MLXArray,
        convBias: MLXArray?,
        convOffset: Int
    ) {
        self.projected = projected
        self.convState = convState
        self.convWeight = convWeight
        self.convBias = convBias
        self.convOffset = convOffset
    }
}

package struct Mamba2SSMGeometry: Sendable, Equatable {
    package let numHeads: Int
    package let numGroups: Int
    package let headDim: Int
    package let ssmStateSize: Int
    package let dtOffset: Int

    package init(
        numHeads: Int,
        numGroups: Int,
        headDim: Int,
        ssmStateSize: Int,
        dtOffset: Int
    ) {
        self.numHeads = numHeads
        self.numGroups = numGroups
        self.headDim = headDim
        self.ssmStateSize = ssmStateSize
        self.dtOffset = dtOffset
    }
}

package struct Mamba2SSMParameters {
    package let aLog: MLXArray
    package let dtBias: MLXArray
    package let dParam: MLXArray
    package let dtLimits: MLXArray

    package init(aLog: MLXArray, dtBias: MLXArray, dParam: MLXArray, dtLimits: MLXArray) {
        self.aLog = aLog
        self.dtBias = dtBias
        self.dParam = dParam
        self.dtLimits = dtLimits
    }
}

package struct Mamba2SSMGatedRequest {
    package let convOut: MLXArray
    package let projected: MLXArray
    package let stateIn: MLXArray
    package let params: Mamba2SSMParameters
    package let geometry: Mamba2SSMGeometry

    package init(
        convOut: MLXArray,
        projected: MLXArray,
        stateIn: MLXArray,
        params: Mamba2SSMParameters,
        geometry: Mamba2SSMGeometry
    ) {
        self.convOut = convOut
        self.projected = projected
        self.stateIn = stateIn
        self.params = params
        self.geometry = geometry
    }
}

package enum FusedMamba2DecodeKernel {
    package static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    package static let minKernelSize = 2
    package static let maxKernelSize = 8

    private static let convSiluKernel = MLXFast.metalKernel(
        name: "basalt_mamba2_conv_silu_step",
        inputNames: ["projected", "conv_state", "conv_weight", "conv_bias"],
        outputNames: ["conv_out", "next_conv_state"],
        source: FusedMamba2DecodeMSL.convSiluSource,
        header: FusedMamba2DecodeMSL.header,
        ensureRowContiguous: true
    )

    private static let ssmGatedKernel = MLXFast.metalKernel(
        name: "basalt_mamba2_ssm_gated_step",
        inputNames: ["conv_out", "projected", "a_log", "dt_bias", "d_param", "state_in", "dt_limits"],
        outputNames: ["gated_y", "state_out"],
        source: FusedMamba2DecodeMSL.ssmGatedSource,
        header: FusedMamba2DecodeMSL.header,
        ensureRowContiguous: true
    )

    package static func makeDTLimits(min: Float, max: Float) -> MLXArray {
        let safeMin = min.isFinite ? min : 0.0
        let safeMax = max.isFinite ? max : Float.greatestFiniteMagnitude
        return MLXArray([safeMin, Swift.max(safeMin, safeMax)])
    }

    package static func ssmThreadGroupY(numHeads: Int, headDim: Int) -> Int {
        if headDim.isMultiple(of: 8), numHeads * (headDim / 8) >= 64 { return 8 }
        if headDim.isMultiple(of: 4), numHeads * (headDim / 4) >= 64 { return 4 }
        if headDim.isMultiple(of: 2), numHeads * (headDim / 2) >= 64 { return 2 }
        return 1
    }

    package static func supportsConvSilu(_ req: Mamba2ConvSiluRequest) -> Bool {
        guard Device.defaultDevice() == .gpu,
              hasConvShapes(req),
              hasConvDTypes(req)
        else { return false }
        let convDim = req.convWeight.dim(0)
        let k = req.convWeight.dim(1)
        return k >= minKernelSize && k <= maxKernelSize
            && req.convState.dim(1) == k - 1 && req.convState.dim(2) == convDim
            && req.convOffset >= 0 && req.convOffset + convDim <= req.projected.dim(2)
    }

    private static func hasConvShapes(_ req: Mamba2ConvSiluRequest) -> Bool {
        req.projected.ndim == 3 && req.projected.dim(0) == 1 && req.projected.dim(1) == 1
            && req.convState.ndim == 3 && req.convState.dim(0) == 1
            && req.convWeight.ndim == 3 && req.convWeight.dim(2) == 1
            && req.convWeight.dim(0) > 0
    }

    private static func hasConvDTypes(_ req: Mamba2ConvSiluRequest) -> Bool {
        let convDim = req.convWeight.dim(0)
        let biasOK = req.convBias.map { $0.shape == [convDim] && supportedDTypes.contains($0.dtype) } ?? true
        return supportedDTypes.contains(req.projected.dtype)
            && req.convState.dtype == req.projected.dtype
            && supportedDTypes.contains(req.convWeight.dtype)
            && biasOK
    }

    package static func convSiluStep(
        _ req: Mamba2ConvSiluRequest,
        useMetal: Bool = true
    ) -> (convOut: MLXArray, nextConvState: MLXArray) {
        guard useMetal, supportsConvSilu(req) else {
            return referenceConvSiluStep(req)
        }
        let convDim = req.convWeight.dim(0)
        let k = req.convWeight.dim(1)
        let dtype = req.projected.dtype
        let biasArr = req.convBias ?? MLXArray.zeros([1], dtype: dtype)
        let tg = min(256, max(32, ((convDim + 31) / 32) * 32))
        let gridX = ((convDim + tg - 1) / tg) * tg
        let out = convSiluKernel(
            [req.projected, req.convState, req.convWeight, biasArr],
            template: [
                ("T", dtype),
                ("CONV_OFF", req.convOffset),
                ("CONV_DIM", convDim),
                ("K", k),
                ("HAS_BIAS", req.convBias != nil),
                ("CLAMP_FP16", dtype == .float16),
            ],
            grid: (gridX, 1, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[1, 1, convDim], [1, k - 1, convDim]],
            outputDTypes: [dtype, dtype]
        )
        return (out[0], out[1])
    }

    package static func supportsSSMGated(_ req: Mamba2SSMGatedRequest) -> Bool {
        guard Device.defaultDevice() == .gpu,
              hasSSMGeometry(req),
              hasSSMDTypes(req)
        else { return false }
        let g = req.geometry
        let inter = g.numHeads * g.headDim
        let convDim = inter + 2 * g.numGroups * g.ssmStateSize
        return req.convOut.dim(2) == convDim
            && g.dtOffset >= inter && g.dtOffset + g.numHeads <= req.projected.dim(2)
    }

    private static func hasSSMGeometry(_ req: Mamba2SSMGatedRequest) -> Bool {
        let g = req.geometry
        let p = req.params
        guard g.numHeads > 0, g.numGroups > 0, g.headDim > 0, g.ssmStateSize > 0,
              g.numHeads.isMultiple(of: g.numGroups)
        else { return false }
        return req.convOut.ndim == 3 && req.convOut.dim(0) == 1 && req.convOut.dim(1) == 1
            && req.projected.ndim == 3 && req.projected.dim(0) == 1 && req.projected.dim(1) == 1
            && req.stateIn.shape == [1, g.numHeads, g.headDim, g.ssmStateSize]
            && p.dtLimits.shape == [2]
            && p.aLog.shape == [g.numHeads]
            && p.dtBias.shape == [g.numHeads]
            && p.dParam.shape == [g.numHeads]
    }

    private static func hasSSMDTypes(_ req: Mamba2SSMGatedRequest) -> Bool {
        let p = req.params
        return supportedDTypes.contains(req.convOut.dtype)
            && supportedDTypes.contains(req.projected.dtype)
            && supportedDTypes.contains(req.stateIn.dtype)
            && supportedDTypes.contains(p.dtLimits.dtype)
            && supportedDTypes.contains(p.aLog.dtype)
            && supportedDTypes.contains(p.dtBias.dtype)
            && supportedDTypes.contains(p.dParam.dtype)
    }

    package static func ssmGatedStep(
        _ req: Mamba2SSMGatedRequest,
        useMetal: Bool = true
    ) -> (gatedY: MLXArray, nextState: MLXArray) {
        guard useMetal, supportsSSMGated(req) else {
            return referenceSSMGatedStep(req)
        }
        let g = req.geometry
        let p = req.params
        let inter = g.numHeads * g.headDim
        let tgY = ssmThreadGroupY(numHeads: g.numHeads, headDim: g.headDim)
        let gridY = ((g.headDim + tgY - 1) / tgY) * tgY
        let out = ssmGatedKernel(
            [req.convOut, req.projected, p.aLog, p.dtBias, p.dParam, req.stateIn, p.dtLimits],
            template: [
                ("T", req.convOut.dtype),
                ("U", req.stateIn.dtype),
                ("H", g.numHeads),
                ("G", g.numGroups),
                ("DH", g.headDim),
                ("DS", g.ssmStateSize),
                ("INTER", inter),
                ("DT_OFF", g.dtOffset),
                ("CLAMP_FP16", req.convOut.dtype == .float16),
                ("CLAMP_STATE_FP16", req.stateIn.dtype == .float16),
            ],
            grid: (32, gridY, g.numHeads),
            threadGroup: (32, tgY, 1),
            outputShapes: [[1, 1, inter], req.stateIn.shape],
            outputDTypes: [.float32, req.stateIn.dtype]
        )
        return (out[0], out[1])
    }

    package static func referenceConvSiluStep(
        _ req: Mamba2ConvSiluRequest
    ) -> (convOut: MLXArray, nextConvState: MLXArray) {
        let convDim = req.convWeight.dim(0)
        let k = req.convWeight.dim(1)
        let xNew = req.projected[0..., 0..., req.convOffset ..< (req.convOffset + convDim)]
        let padded = concatenated([req.convState, xNew], axis: 1)
        let nextState = k > 1
            ? contiguous(padded[0..., (padded.dim(1) - (k - 1))..., 0...])
            : MLXArray.zeros([1, 0, convDim], dtype: req.projected.dtype)
        var y = MLX.conv1d(padded, req.convWeight, stride: 1, padding: 0, dilation: 1, groups: convDim)
        if let bias = req.convBias {
            y = y + bias
        }
        return (y * sigmoid(y), nextState)
    }

    package static func referenceSSMGatedStep(
        _ req: Mamba2SSMGatedRequest
    ) -> (gatedY: MLXArray, nextState: MLXArray) {
        let g = req.geometry
        let p = req.params
        let inter = g.numHeads * g.headDim
        let gd = g.numGroups * g.ssmStateSize
        let x = req.convOut[0..., 0..., 0 ..< inter].reshaped([1, g.numHeads, g.headDim]).asType(.float32)
        let b = req.convOut[0..., 0..., inter ..< (inter + gd)].reshaped([1, g.numGroups, g.ssmStateSize]).asType(.float32)
        let c = req.convOut[0..., 0..., (inter + gd) ..< (inter + 2 * gd)].reshaped([1, g.numGroups, g.ssmStateSize]).asType(.float32)
        let repeats = g.numHeads / g.numGroups
        let bRep = MLX.repeated(b, count: repeats, axis: 1)
        let cRep = MLX.repeated(c, count: repeats, axis: 1)
        let dtRaw = req.projected[0..., 0..., g.dtOffset ..< (g.dtOffset + g.numHeads)].reshaped([1, g.numHeads]).asType(.float32)
        let minDt = p.dtLimits[0].asType(.float32)
        let maxDt = p.dtLimits[1].asType(.float32)
        let dtVal = MLX.clip(softplus(dtRaw + p.dtBias.asType(.float32)), min: minDt, max: maxDt)
        let decay = MLX.exp(-MLX.exp(p.aLog.asType(.float32)) * dtVal).reshaped([1, g.numHeads, 1, 1])
        let dtx = (dtVal.reshaped([1, g.numHeads, 1]) * x).expandedDimensions(axis: -1)
        let nextStateF = decay * req.stateIn.asType(.float32) + dtx * bRep.expandedDimensions(axis: -2)
        let yRaw = (nextStateF * cRep.expandedDimensions(axis: -2)).sum(axis: -1)
            + x * p.dParam.asType(.float32).reshaped([1, g.numHeads, 1])
        let yRounded = yRaw.asType(req.convOut.dtype).asType(.float32).reshaped([1, 1, inter])
        let gate = req.projected[0..., 0..., 0 ..< inter].asType(.float32)
        return (yRounded * (gate * sigmoid(gate)), nextStateF.asType(req.stateIn.dtype))
    }
}
