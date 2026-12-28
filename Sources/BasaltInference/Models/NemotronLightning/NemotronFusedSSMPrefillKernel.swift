import BasaltCore
import MLX
import MLXNN
import Synchronization

package struct NemotronPrefillConvSiluRequest {
    package let x: MLXArray
    package let convState: MLXArray?
    package let convWeight: MLXArray
    package let convBias: MLXArray?
    package let inputOffset: Int

    package init(
        x: MLXArray,
        convState: MLXArray? = nil,
        convWeight: MLXArray,
        convBias: MLXArray? = nil,
        inputOffset: Int = 0
    ) {
        self.x = x
        self.convState = convState
        self.convWeight = convWeight
        self.convBias = convBias
        self.inputOffset = inputOffset
    }
}

package struct NemotronPrefillConvSiluOutput {
    package let convOut: MLXArray
    package let newConvState: MLXArray

    package init(convOut: MLXArray, newConvState: MLXArray) {
        self.convOut = convOut
        self.newConvState = newConvState
    }
}

package struct NemotronDTLimits: Sendable, Equatable {
    package let min: Float
    package let max: Float

    package static let unbounded = NemotronDTLimits(min: 0.0, max: .infinity)

    package init(min: Float = 0.0, max: Float = .infinity) {
        self.min = min
        self.max = max
    }

    package var sanitized: NemotronDTLimits {
        let safeMin: Float = min.isFinite ? min : 0.0
        let rawMax: Float
        if max.isNaN {
            rawMax = Float.greatestFiniteMagnitude
        } else if max.isFinite {
            rawMax = max
        } else {
            rawMax = max > 0 ? Float.greatestFiniteMagnitude : 0.0
        }
        return NemotronDTLimits(min: safeMin, max: Swift.max(safeMin, rawMax))
    }
}

package struct NemotronPrefillDTDecayRequest {
    package let dt: MLXArray
    package let dtBias: MLXArray
    package let aLog: MLXArray
    package let timeStepLimit: NemotronDTLimits
    package let dtOffset: Int

    package init(
        dt: MLXArray,
        dtBias: MLXArray,
        aLog: MLXArray,
        timeStepLimit: NemotronDTLimits = .unbounded,
        dtOffset: Int = 0
    ) {
        self.dt = dt
        self.dtBias = dtBias
        self.aLog = aLog
        self.timeStepLimit = timeStepLimit
        self.dtOffset = dtOffset
    }
}

package struct NemotronPrefillDTDecayOutput {
    package let dt: MLXArray
    package let dA: MLXArray

    package init(dt: MLXArray, dA: MLXArray) {
        self.dt = dt
        self.dA = dA
    }
}

package struct NemotronFusedSSMPrefillTelemetry: Sendable, Equatable {
    package let convSiluHits: Int
    package let convSiluFallbacks: Int
    package let dtDecayHits: Int
    package let dtDecayFallbacks: Int

    package var totalHits: Int { convSiluHits + dtDecayHits }
    package var totalFallbacks: Int { convSiluFallbacks + dtDecayFallbacks }

    package init(
        convSiluHits: Int,
        convSiluFallbacks: Int,
        dtDecayHits: Int,
        dtDecayFallbacks: Int
    ) {
        self.convSiluHits = convSiluHits
        self.convSiluFallbacks = convSiluFallbacks
        self.dtDecayHits = dtDecayHits
        self.dtDecayFallbacks = dtDecayFallbacks
    }
}

package enum NemotronFusedSSMPrefillKernel {
    package static let kernelStatusName = "nemotron_fused_ssm_prefill"
    package static let kernelStatusCategory = "nemotron_ssm"
    package static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    package static let minKernelSize = 2
    package static let maxKernelSize = 8

    private struct TelemetryCounts: Sendable {
        var convSiluHits = 0
        var convSiluFallbacks = 0
        var dtDecayHits = 0
        var dtDecayFallbacks = 0
    }

    private final class TelemetryBox: Sendable {
        let mutex = Synchronization::Mutex<TelemetryCounts>(TelemetryCounts())
        let registry: NativeKernelStatusRegistry

        init(registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry()) {
            self.registry = registry
        }
    }

    private static let globalTelemetry = TelemetryBox(registry: .shared)
    @TaskLocal private static var scopedTelemetry: TelemetryBox?

    private static let convSiluKernel = MLXFast.metalKernel(
        name: "basalt_nemotron_mamba2_conv_silu_prefill",
        inputNames: ["x_in", "conv_state", "conv_weight", "conv_bias", "dims"],
        outputNames: ["conv_out", "new_conv_state"],
        source: NemotronFusedSSMPrefillMSL.convSiluSource,
        header: NemotronFusedSSMPrefillMSL.header,
        ensureRowContiguous: true
    )

    private static let dtDecayKernel = MLXFast.metalKernel(
        name: "basalt_nemotron_mamba2_dt_decay_prefill",
        inputNames: ["dt_in", "dt_bias", "a_log", "dt_limits", "dims"],
        outputNames: ["dt_out", "da_out"],
        source: NemotronFusedSSMPrefillMSL.dtDecaySource,
        header: NemotronFusedSSMPrefillMSL.header,
        ensureRowContiguous: true
    )

    package static func telemetrySnapshot() -> NemotronFusedSSMPrefillTelemetry {
        (scopedTelemetry ?? globalTelemetry).mutex.withLock { c in
            NemotronFusedSSMPrefillTelemetry(
                convSiluHits: c.convSiluHits,
                convSiluFallbacks: c.convSiluFallbacks,
                dtDecayHits: c.dtDecayHits,
                dtDecayFallbacks: c.dtDecayFallbacks
            )
        }
    }

    package static func resetTelemetry() {
        (scopedTelemetry ?? globalTelemetry).mutex.withLock { $0 = TelemetryCounts() }
    }

    package static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () throws -> R
    ) rethrows -> (result: R, telemetry: NemotronFusedSSMPrefillTelemetry) {
        let local = TelemetryBox(registry: registry)
        let result = try $scopedTelemetry.withValue(local) { try body() }
        let snap = local.mutex.withLock { c in
            NemotronFusedSSMPrefillTelemetry(
                convSiluHits: c.convSiluHits,
                convSiluFallbacks: c.convSiluFallbacks,
                dtDecayHits: c.dtDecayHits,
                dtDecayFallbacks: c.dtDecayFallbacks
            )
        }
        return (result, snap)
    }

    package static func sanitizedDTLimits(_ limits: NemotronDTLimits) -> NemotronDTLimits {
        limits.sanitized
    }

    package static func threadGroupX(for width: Int) -> Int {
        guard width > 0 else { return 32 }
        if width >= 256 { return 256 }
        return ((width + 31) / 32) * 32
    }

    package static func convSiluPrefill(
        _ req: NemotronPrefillConvSiluRequest,
        useMetal: Bool = true
    ) -> NemotronPrefillConvSiluOutput {
        guard useMetal, supportsConvSilu(req) else {
            recordConvSiluFallback()
            return referenceConvSiluPrefill(req)
        }
        recordConvSiluHit()
        let batch = req.x.dim(0)
        let seqLen = req.x.dim(1)
        let inStride = req.x.dim(2)
        let convDim = req.convWeight.dim(0)
        let kernelSize = req.convWeight.dim(1)
        let dtype = req.x.dtype
        let stateInput = req.convState ?? MLXArray.zeros([8], dtype: dtype)
        let biasInput = req.convBias ?? MLXArray.zeros([8], dtype: dtype)
        let dims = MLXArray([
            UInt32(batch), UInt32(seqLen), UInt32(convDim), UInt32(kernelSize),
            UInt32(inStride), UInt32(req.inputOffset), UInt32(req.convState != nil ? 1 : 0), UInt32(0),
        ])
        let tgX = threadGroupX(for: convDim)
        let gridX = ((convDim + tgX - 1) / tgX) * tgX
        let out = convSiluKernel(
            [req.x, stateInput, req.convWeight, biasInput, dims],
            template: [
                ("T", dtype),
                ("HAS_BIAS", req.convBias != nil),
                ("CLAMP_FP16", dtype == .float16),
            ],
            grid: (gridX, seqLen, batch),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[batch, seqLen, convDim], [batch, kernelSize - 1, convDim]],
            outputDTypes: [dtype, dtype]
        )
        return NemotronPrefillConvSiluOutput(convOut: out[0], newConvState: out[1])
    }

    package static func dtDecayPrefill(
        _ req: NemotronPrefillDTDecayRequest,
        useMetal: Bool = true
    ) -> NemotronPrefillDTDecayOutput {
        guard useMetal, supportsDTDecay(req) else {
            recordDTDecayFallback()
            return referenceDTDecayPrefill(req)
        }
        recordDTDecayHit()
        let batch = req.dt.dim(0)
        let seqLen = req.dt.dim(1)
        let inStride = req.dt.dim(2)
        let numHeads = req.dtBias.dim(0)
        let limits = sanitizedDTLimits(req.timeStepLimit)
        let limitsBuf = MLXArray([
            limits.min, limits.max,
            Float(0), Float(0), Float(0), Float(0), Float(0), Float(0),
        ])
        let dims = MLXArray([
            UInt32(batch), UInt32(seqLen), UInt32(numHeads), UInt32(inStride),
            UInt32(req.dtOffset), UInt32(0), UInt32(0), UInt32(0),
        ])
        let tgX = threadGroupX(for: numHeads)
        let gridX = ((numHeads + tgX - 1) / tgX) * tgX
        let out = dtDecayKernel(
            [req.dt, req.dtBias, req.aLog, limitsBuf, dims],
            grid: (gridX, seqLen, batch),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[batch, seqLen, numHeads], [batch, seqLen, numHeads]],
            outputDTypes: [.float32, .float32]
        )
        return NemotronPrefillDTDecayOutput(dt: out[0], dA: out[1])
    }

    private static func recordConvSiluHit() {
        let box = scopedTelemetry ?? globalTelemetry
        box.mutex.withLock { $0.convSiluHits &+= 1 }
        box.registry.recordKernelHit(kernelStatusName, category: kernelStatusCategory, uses64BitOffsets: true)
    }

    private static func recordConvSiluFallback() {
        (scopedTelemetry ?? globalTelemetry).mutex.withLock { $0.convSiluFallbacks &+= 1 }
    }

    private static func recordDTDecayHit() {
        let box = scopedTelemetry ?? globalTelemetry
        box.mutex.withLock { $0.dtDecayHits &+= 1 }
        box.registry.recordKernelHit(kernelStatusName, category: kernelStatusCategory, uses64BitOffsets: true)
    }

    private static func recordDTDecayFallback() {
        (scopedTelemetry ?? globalTelemetry).mutex.withLock { $0.dtDecayFallbacks &+= 1 }
    }
}

extension NemotronFusedSSMPrefillKernel {
    package static func supportsConvSilu(_ req: NemotronPrefillConvSiluRequest) -> Bool {
        guard Device.defaultDevice() == .gpu,
              hasValidConvShapes(req),
              hasValidConvDTypes(req)
        else { return false }
        return hasSafeConvBounds(
            batch: req.x.dim(0),
            seqLen: req.x.dim(1),
            inStride: req.x.dim(2),
            convDim: req.convWeight.dim(0),
            kernelSize: req.convWeight.dim(1)
        )
    }

    package static func supportsDTDecay(_ req: NemotronPrefillDTDecayRequest) -> Bool {
        guard Device.defaultDevice() == .gpu,
              hasValidDTShapes(req),
              hasValidDTDTypes(req)
        else { return false }
        return hasSafeDTBounds(
            batch: req.dt.dim(0),
            seqLen: req.dt.dim(1),
            inStride: req.dt.dim(2),
            numHeads: req.dtBias.dim(0)
        )
    }

    package static func referenceConvSiluPrefill(
        _ req: NemotronPrefillConvSiluRequest
    ) -> NemotronPrefillConvSiluOutput {
        let batch = req.x.dim(0)
        let seqLen = req.x.dim(1)
        let convDim = req.convWeight.dim(0)
        let kernelSize = req.convWeight.dim(1)
        let xSlice = (req.inputOffset == 0 && req.x.dim(2) == convDim)
            ? req.x
            : req.x[0..., 0..., req.inputOffset ..< (req.inputOffset + convDim)]
        let historyWidth = Swift.max(0, kernelSize - 1)
        let priorState = req.convState ?? MLXArray.zeros([batch, historyWidth, convDim], dtype: xSlice.dtype)
        guard seqLen > 0 else {
            return NemotronPrefillConvSiluOutput(
                convOut: MLXArray.zeros([batch, 0, convDim], dtype: xSlice.dtype),
                newConvState: priorState
            )
        }
        let padded = historyWidth > 0 ? concatenated([priorState, xSlice], axis: 1) : xSlice
        let nextState: MLXArray
        if historyWidth > 0 {
            let total = padded.dim(1)
            let start = Swift.max(0, total - historyWidth)
            nextState = contiguous(padded[0..., start ..< total, 0...])
        } else {
            nextState = MLXArray.zeros([batch, 0, convDim], dtype: xSlice.dtype)
        }
        var y = MLX.conv1d(padded, req.convWeight, stride: 1, padding: 0, dilation: 1, groups: convDim)
        if let bias = req.convBias {
            y = y + bias
        }
        return NemotronPrefillConvSiluOutput(convOut: y * MLX.sigmoid(y), newConvState: nextState)
    }

    package static func referenceDTDecayPrefill(
        _ req: NemotronPrefillDTDecayRequest
    ) -> NemotronPrefillDTDecayOutput {
        let batch = req.dt.dim(0)
        let seqLen = req.dt.dim(1)
        let numHeads = req.dtBias.dim(0)
        guard seqLen > 0 else {
            let empty = MLXArray.zeros([batch, 0, numHeads], dtype: .float32)
            return NemotronPrefillDTDecayOutput(dt: empty, dA: empty)
        }
        let dtSlice = (req.dtOffset == 0 && req.dt.dim(2) == numHeads)
            ? req.dt.asType(.float32)
            : req.dt[0..., 0..., req.dtOffset ..< (req.dtOffset + numHeads)].asType(.float32)
        let limits = sanitizedDTLimits(req.timeStepLimit)
        let dtVal = MLX.clip(softplus(dtSlice + req.dtBias.asType(.float32)), min: limits.min, max: limits.max)
        let aVal = -MLX.exp(req.aLog.asType(.float32))
        let dA = MLX.exp(dtVal * aVal.reshaped(1, 1, numHeads))
        return NemotronPrefillDTDecayOutput(dt: dtVal, dA: dA)
    }

    private static func hasValidConvShapes(_ req: NemotronPrefillConvSiluRequest) -> Bool {
        guard req.x.ndim == 3,
              req.convWeight.ndim == 3,
              req.convWeight.dim(2) == 1
        else { return false }
        let batch = req.x.dim(0)
        let seqLen = req.x.dim(1)
        let inStride = req.x.dim(2)
        let convDim = req.convWeight.dim(0)
        let kernelSize = req.convWeight.dim(1)
        guard batch > 0, seqLen > 0, convDim > 0, inStride > 0,
              kernelSize >= minKernelSize, kernelSize <= maxKernelSize,
              req.inputOffset >= 0, convDim <= inStride, req.inputOffset <= inStride - convDim
        else { return false }
        if let state = req.convState, state.shape != [batch, kernelSize - 1, convDim] {
            return false
        }
        if let bias = req.convBias, bias.shape != [convDim] {
            return false
        }
        return true
    }
}

extension NemotronFusedSSMPrefillKernel {
    private static func hasValidConvDTypes(_ req: NemotronPrefillConvSiluRequest) -> Bool {
        let dtype = req.x.dtype
        guard supportedDTypes.contains(dtype), req.convWeight.dtype == dtype else { return false }
        let stateOK = req.convState.map { $0.dtype == dtype } ?? true
        let biasOK = req.convBias.map { $0.dtype == dtype } ?? true
        return stateOK && biasOK
    }

    private static func hasSafeConvBounds(
        batch: Int,
        seqLen: Int,
        inStride: Int,
        convDim: Int,
        kernelSize: Int
    ) -> Bool {
        let maxDim = Int(Int32.max)
        let tgX = threadGroupX(for: convDim)
        guard batch <= maxDim, seqLen <= maxDim, inStride <= maxDim, convDim <= maxDim - tgX else {
            return false
        }
        return fitsUInt64Product(batch, seqLen, inStride)
            && fitsUInt64Product(batch, seqLen, convDim)
            && fitsUInt64Product(batch, kernelSize - 1, convDim)
            && fitsUInt64Product(1, convDim, kernelSize)
    }

    private static func hasValidDTShapes(_ req: NemotronPrefillDTDecayRequest) -> Bool {
        guard req.dt.ndim == 3, req.dtBias.ndim == 1, req.aLog.ndim == 1 else { return false }
        let batch = req.dt.dim(0)
        let seqLen = req.dt.dim(1)
        let inStride = req.dt.dim(2)
        let numHeads = req.dtBias.dim(0)
        return batch > 0 && seqLen > 0 && numHeads > 0 && inStride > 0
            && req.aLog.dim(0) == numHeads
            && req.dtOffset >= 0 && numHeads <= inStride && req.dtOffset <= inStride - numHeads
    }

    private static func hasValidDTDTypes(_ req: NemotronPrefillDTDecayRequest) -> Bool {
        supportedDTypes.contains(req.dt.dtype)
            && supportedDTypes.contains(req.dtBias.dtype)
            && supportedDTypes.contains(req.aLog.dtype)
    }

    private static func hasSafeDTBounds(
        batch: Int,
        seqLen: Int,
        inStride: Int,
        numHeads: Int
    ) -> Bool {
        let maxDim = Int(Int32.max)
        let tgX = threadGroupX(for: numHeads)
        guard batch <= maxDim, seqLen <= maxDim, inStride <= maxDim, numHeads <= maxDim - tgX else {
            return false
        }
        return fitsUInt64Product(batch, seqLen, inStride)
            && fitsUInt64Product(batch, seqLen, numHeads)
    }

    private static func fitsUInt64Product(_ a: Int, _ b: Int, _ c: Int) -> Bool {
        guard a >= 0, b >= 0, c >= 0 else { return false }
        let (ab, o1) = UInt64(a).multipliedReportingOverflow(by: UInt64(b))
        guard !o1 else { return false }
        let (_, o2) = ab.multipliedReportingOverflow(by: UInt64(c))
        return !o2
    }
}
