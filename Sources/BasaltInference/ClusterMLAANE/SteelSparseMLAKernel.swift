import BasaltCore
import Foundation
import MLX
import MLXNN
import Synchronization

public struct SteelSparseMLAOptions: Sendable {
    public var scale: Float
    public var causal: Bool
    public var qOffset: Int?
    public var useMetal: Bool
    public var blockK: Int
    public var registry: NativeKernelStatusRegistry

    public init(
        scale: Float,
        causal: Bool = true,
        qOffset: Int? = nil,
        useMetal: Bool = true,
        blockK: Int = 32,
        registry: NativeKernelStatusRegistry = .shared
    ) {
        self.scale = scale
        self.causal = causal
        self.qOffset = qOffset
        self.useMetal = useMetal
        self.blockK = min(32, max(1, blockK))
        self.registry = registry
    }
}

public struct SteelSparseMLAInputs {
    public var qAbsorbed: MLXArray
    public var qPe: MLXArray?
    public var cKV: MLXArray
    public var kPe: MLXArray?
    public var topIndices: MLXArray
    public var valueHeadGate: MLXArray?

    public init(
        qAbsorbed: MLXArray,
        qPe: MLXArray? = nil,
        cKV: MLXArray,
        kPe: MLXArray? = nil,
        topIndices: MLXArray,
        valueHeadGate: MLXArray? = nil
    ) {
        self.qAbsorbed = qAbsorbed
        self.qPe = qPe
        self.cKV = cKV
        self.kPe = kPe
        self.topIndices = topIndices
        self.valueHeadGate = valueHeadGate
    }
}

public enum SteelSparseMLAKernel {
    public static let kernelName = "steel_sparse_mla_metal"
    public static let kernelCategory = "attention_mla"
    public static let uses64BitOffsets = true
    public static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]
    public static let maxLatentDim = 1024
    public static let maxRopeDim = 256

    private static let compiledOnce = Mutex<Bool>(false)

    private static let kernel = MLXFast.metalKernel(
        name: kernelName,
        inputNames: ["q_abs", "q_pe", "c_kv", "k_pe", "top_idx", "v_gate", "params", "shapes"],
        outputNames: ["out"],
        source: mslSource,
        header: mslHeader,
        ensureRowContiguous: true
    )

    public static func registerStatus(in registry: NativeKernelStatusRegistry = .shared) {
        registry.recordKernelCompile(kernelName, category: kernelCategory, uses64BitOffsets: uses64BitOffsets)
        registry.recordKernelLoad(kernelName, category: kernelCategory, uses64BitOffsets: uses64BitOffsets)
    }

    public static func attend(
        _ inputs: SteelSparseMLAInputs,
        options: SteelSparseMLAOptions
    ) -> MLXArray {
        let origType = inputs.qAbsorbed.dtype
        guard inputs.qAbsorbed.ndim == 4,
              inputs.topIndices.ndim == 3,
              inputs.cKV.ndim == 3 || inputs.cKV.ndim == 4
        else {
            options.registry.recordKernelFallback(kernelName, category: kernelCategory, reason: "invalid_input_rank")
            return MLXArray.zeros(inputs.qAbsorbed.shape, dtype: origType)
        }
        let batch = inputs.qAbsorbed.dim(0)
        let heads = inputs.qAbsorbed.dim(1)
        let lQ = inputs.qAbsorbed.dim(2)
        let dc = inputs.qAbsorbed.dim(3)
        let lK = inputs.cKV.dim(-2)
        let topK = inputs.topIndices.dim(-1)
        guard batch > 0, heads > 0, lQ > 0, dc > 0, lK > 0, topK > 0 else {
            return MLXArray.zeros(inputs.qAbsorbed.shape, dtype: origType)
        }
        if let reason = fallbackReason(inputs, options: options) {
            options.registry.recordKernelFallback(kernelName, category: kernelCategory, reason: reason)
            return referenceAttend(inputs, options: options)
        }
        ensureRegistered(in: options.registry)
        options.registry.recordKernelHit(kernelName, category: kernelCategory, uses64BitOffsets: uses64BitOffsets)
        return dispatchMetal(inputs, options: options)
    }

    public static func referenceAttend(
        _ inputs: SteelSparseMLAInputs,
        options: SteelSparseMLAOptions
    ) -> MLXArray {
        let origType = inputs.qAbsorbed.dtype
        let (batch, heads, lQ, dc) = (
            inputs.qAbsorbed.dim(0), inputs.qAbsorbed.dim(1),
            inputs.qAbsorbed.dim(2), inputs.qAbsorbed.dim(3)
        )
        let lK = inputs.cKV.dim(-2)
        let topK = inputs.topIndices.dim(-1)
        let effectiveOffset = options.qOffset ?? max(0, lK - lQ)

        let (valid, safeIdx) = buildValidSparseMask(
            topIndices: inputs.topIndices, lK: lK, lQ: lQ, causal: options.causal, qOffset: effectiveOffset
        )
        let flatIdx = stopGradient(safeIdx.reshaped(batch, lQ * topK, 1))
        let cKV3D = inputs.cKV.asType(.float32).reshaped(batch, lK, dc)
        let cGathered = takeAlong(cKV3D, flatIdx, axis: 1).reshaped(batch, 1, lQ, topK, dc)
        let cSel = MLX.where(valid.reshaped(batch, 1, lQ, topK, 1), cGathered, MLXArray(Float(0)))
        var logits = computeReferenceLogits(inputs, cSel: cSel, flatIdx: flatIdx, lK: lK) * options.scale

        let validMask = valid.expandedDimensions(axis: 1)
        let activeValid = validMask .&& (logits .!= MLXArray(-Float.infinity))
        let anyValid = activeValid.any(axis: -1).expandedDimensions(axis: -1)
        let maskedLogits = MLX.where(activeValid, logits, MLXArray(-Float.infinity))
        var probs = MLX.where(
            anyValid,
            softmax(MLX.where(anyValid, maskedLogits, MLXArray(Float(0))), axis: -1),
            MLXArray(Float(0))
        )
        if let vGate = inputs.valueHeadGate {
            let g3D = vGate.asType(.float32).reshaped(batch, heads, lK)
            let gIdx = stopGradient(safeIdx.reshaped(batch, 1, lQ * topK))
            let gSel = takeAlong(g3D, gIdx, axis: 2).reshaped(batch, heads, lQ, topK)
            probs = MLX.where(validMask, probs * gSel, MLXArray(Float(0)))
        }
        logits = matmul(probs.expandedDimensions(axis: -2), cSel).squeezed(axis: -2)
        return logits.asType(origType)
    }

    package struct AbsorbedMLARequest {
        package let qNope: MLXArray
        package let qPe: MLXArray?
        package let cKV: MLXArray
        package let kPe: MLXArray?
        package let topIndices: MLXArray

        package init(
            qNope: MLXArray,
            qPe: MLXArray? = nil,
            cKV: MLXArray,
            kPe: MLXArray? = nil,
            topIndices: MLXArray
        ) {
            self.qNope = qNope
            self.qPe = qPe
            self.cKV = cKV
            self.kPe = kPe
            self.topIndices = topIndices
        }
    }

    package static func attendAbsorbedMLA(
        _ request: AbsorbedMLARequest,
        kvBProj: Linear,
        config: GatedMLAConfiguration,
        options: SteelSparseMLAOptions
    ) -> MLXArray? {
        guard let qAbs = BailingHybridMLAAbsorption.embedQuery(
            request.qNope,
            kvBProj: kvBProj,
            heads: config.numHeads,
            nopeDim: config.qkNopeHeadDim,
            vDim: config.vHeadDim
        ) else {
            return nil
        }
        let latentOut = attend(
            SteelSparseMLAInputs(
                qAbsorbed: qAbs,
                qPe: request.qPe,
                cKV: request.cKV,
                kPe: request.kPe,
                topIndices: request.topIndices
            ),
            options: options
        )
        return BailingHybridMLAAbsorption.unembedOutput(
            latentOut,
            kvBProj: kvBProj,
            heads: config.numHeads,
            nopeDim: config.qkNopeHeadDim,
            vDim: config.vHeadDim
        )
    }
}

extension SteelSparseMLAKernel {
    private static func ensureRegistered(in registry: NativeKernelStatusRegistry) {
        let first = compiledOnce.withLock { done -> Bool in
            if done { return false }
            done = true
            return true
        }
        if first {
            registry.recordKernelCompile(kernelName, category: kernelCategory, uses64BitOffsets: uses64BitOffsets)
            registry.recordKernelLoad(kernelName, category: kernelCategory, uses64BitOffsets: uses64BitOffsets)
        }
    }

    private static func fallbackReason(
        _ inputs: SteelSparseMLAInputs,
        options: SteelSparseMLAOptions
    ) -> String? {
        guard options.useMetal else { return "metal_disabled_by_option" }
        guard Device.defaultDevice() == .gpu else { return "cpu_device_active" }
        let origType = inputs.qAbsorbed.dtype
        guard supportedDTypes.contains(origType), inputs.cKV.dtype == origType else {
            return "unsupported_dtype"
        }
        let dc = inputs.qAbsorbed.dim(3)
        let dr = inputs.qPe?.dim(-1) ?? 0
        guard dc > 0, dc <= maxLatentDim, dr <= maxRopeDim else {
            return "dimension_out_of_bounds"
        }
        if let qPe = inputs.qPe, qPe.dtype != origType { return "qpe_dtype_mismatch" }
        if let kPe = inputs.kPe, kPe.dtype != origType { return "kpe_dtype_mismatch" }
        if let gate = inputs.valueHeadGate, !supportedDTypes.contains(gate.dtype) {
            return "vgate_dtype_unsupported"
        }
        return nil
    }

    private static func dispatchMetal(
        _ inputs: SteelSparseMLAInputs,
        options: SteelSparseMLAOptions
    ) -> MLXArray {
        let origType = inputs.qAbsorbed.dtype
        let batch = inputs.qAbsorbed.dim(0)
        let heads = inputs.qAbsorbed.dim(1)
        let lQ = inputs.qAbsorbed.dim(2)
        let dc = inputs.qAbsorbed.dim(3)
        let lK = inputs.cKV.dim(-2)
        let topK = inputs.topIndices.dim(-1)
        let effectiveOffset = options.qOffset ?? max(0, lK - lQ)

        let (hasPe, dr, qPeArg, kPeArg) = preparePeInputs(
            inputs, batch: batch, heads: heads, lQ: lQ, lK: lK, origType: origType
        )
        let hasVGate = inputs.valueHeadGate != nil
        let vGateArg = inputs.valueHeadGate.map {
            contiguous($0.asType(.float32).reshaped(batch * heads, lK))
        } ?? MLXArray.zeros([1], dtype: .float32)

        let params = MLXArray([options.scale])
        let shapes = MLXArray([
            Int32(batch), Int32(heads), Int32(lQ), Int32(lK),
            Int32(dc), Int32(dr), Int32(topK),
            Int32(options.causal ? 1 : 0), Int32(effectiveOffset),
        ])
        let sanitizedIdx = contiguous(sanitizeIndices(inputs.topIndices, upperBound: lK).reshaped(batch, lQ, topK))
        let out = kernel(
            [
                contiguous(inputs.qAbsorbed.asType(origType).reshaped(batch * heads, lQ, dc)),
                qPeArg,
                contiguous(inputs.cKV.asType(origType).reshaped(batch, lK, dc)),
                kPeArg,
                sanitizedIdx,
                vGateArg,
                params,
                shapes,
            ],
            template: [
                ("T", origType),
                ("DC_BLOCKS", (dc + 31) / 32),
                ("DR_BLOCKS", hasPe ? (dr + 31) / 32 : 0),
                ("BLOCK_K", options.blockK),
                ("HAS_PE", hasPe),
                ("HAS_VGATE", hasVGate),
            ],
            grid: (32, lQ, batch * heads),
            threadGroup: (32, 1, 1),
            outputShapes: [[batch * heads, lQ, dc]],
            outputDTypes: [origType]
        )[0]
        return out.reshaped(batch, heads, lQ, dc)
    }
}

extension SteelSparseMLAKernel {
    private static func buildValidSparseMask(
        topIndices: MLXArray,
        lK: Int,
        lQ: Int,
        causal: Bool,
        qOffset: Int
    ) -> (valid: MLXArray, safeIdx: MLXArray) {
        let batch = topIndices.dim(0)
        let topK = topIndices.dim(-1)
        let idx = sanitizeIndices(topIndices, upperBound: lK).reshaped(batch, lQ, topK)
        var valid = (idx .>= Int32(0)) .&& (idx .< Int32(lK))
        if causal {
            let qPos = MLXArray(Int32(qOffset) ..< Int32(qOffset + lQ)).reshaped(1, lQ, 1)
            valid = valid .&& (idx .<= qPos)
        }
        let safeIdx = MLX.where(valid, idx, MLXArray(Int32(0)))
        return (valid, safeIdx)
    }

    private static func computeReferenceLogits(
        _ inputs: SteelSparseMLAInputs,
        cSel: MLXArray,
        flatIdx: MLXArray,
        lK: Int
    ) -> MLXArray {
        let batch = inputs.qAbsorbed.dim(0)
        let lQ = inputs.qAbsorbed.dim(2)
        let topK = inputs.topIndices.dim(-1)
        var logits = matmul(
            inputs.qAbsorbed.asType(.float32).expandedDimensions(axis: -2),
            cSel.swappedAxes(-1, -2)
        ).squeezed(axis: -2)
        if let qPe = inputs.qPe, let kPe = inputs.kPe, qPe.dim(-1) > 0 {
            let dr = qPe.dim(-1)
            let kPe3D = kPe.asType(.float32).reshaped(batch, lK, dr)
            let kPeSel = takeAlong(kPe3D, flatIdx, axis: 1).reshaped(batch, 1, lQ, topK, dr)
            logits = logits + matmul(
                qPe.asType(.float32).expandedDimensions(axis: -2),
                kPeSel.swappedAxes(-1, -2)
            ).squeezed(axis: -2)
        }
        return logits
    }

    private static func preparePeInputs(
        _ inputs: SteelSparseMLAInputs,
        batch: Int,
        heads: Int,
        lQ: Int,
        lK: Int,
        origType: DType
    ) -> (hasPe: Bool, dr: Int, qPe: MLXArray, kPe: MLXArray) {
        if let qPe = inputs.qPe, let kPe = inputs.kPe, qPe.dim(-1) > 0 {
            let dr = qPe.dim(-1)
            return (
                true,
                dr,
                contiguous(qPe.asType(origType).reshaped(batch * heads, lQ, dr)),
                contiguous(kPe.asType(origType).reshaped(batch, lK, dr))
            )
        }
        let dummy = MLXArray.zeros([1], dtype: origType)
        return (false, 0, dummy, dummy)
    }

    private static func sanitizeIndices(_ raw: MLXArray, upperBound: Int) -> MLXArray {
        let i32 = raw.asType(.int32)
        let inRange = (i32 .>= Int32(0)) .&& (i32 .< Int32(upperBound))
        return MLX.where(inRange, i32, MLXArray(Int32(-1)))
    }
}
