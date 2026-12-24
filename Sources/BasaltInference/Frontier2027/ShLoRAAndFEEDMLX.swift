import BasaltCore
import Foundation
import MLX

public struct ShLoRAWeights {
    public let a: MLXArray
    public let b: MLXArray
    public let alpha: Double
    public let scales: MLXArray?

    public init(a: MLXArray, b: MLXArray, alpha: Double = 1.0, scales: MLXArray? = nil) {
        self.a = a; self.b = b; self.alpha = alpha; self.scales = scales
    }
}

public struct ShLoRAForwardRequest {
    public let x: MLXArray
    public let weights: ShLoRAWeights
    public let tenantIndices: MLXArray
    public let base: MLXArray?
    public let useMetal: Bool
    public let requireMetal: Bool

    public init(x: MLXArray, weights: ShLoRAWeights, tenantIndices: MLXArray, base: MLXArray? = nil, useMetal: Bool = true, requireMetal: Bool = false) {
        self.x = x; self.weights = weights; self.tenantIndices = tenantIndices; self.base = base; self.useMetal = useMetal; self.requireMetal = requireMetal
    }
}

public struct ShLoRAPlannedForwardRequest {
    public let x: MLXArray
    public let weights: ShLoRAWeights
    public let tenantPlan: ShLoRATenantPlan
    public let base: MLXArray?
    public let useMetal: Bool
    public let requireMetal: Bool

    public init(x: MLXArray, weights: ShLoRAWeights, tenantPlan: ShLoRATenantPlan, base: MLXArray? = nil, useMetal: Bool = true, requireMetal: Bool = false) {
        self.x = x; self.weights = weights; self.tenantPlan = tenantPlan; self.base = base; self.useMetal = useMetal; self.requireMetal = requireMetal
    }
}

public struct ShLoRATenantPlan {
    fileprivate let tenantIndices: MLXArray
    public let tokenCount: Int
    public let numAdapters: Int

    fileprivate init(tenantIndices: MLXArray, tokenCount: Int, numAdapters: Int) {
        self.tenantIndices = tenantIndices
        self.tokenCount = tokenCount
        self.numAdapters = numAdapters
    }
}

private enum ShLoRAMSL {
    static let threadsPerToken = 64

    static let header = """
        #include <metal_math>

        template <typename P>
        inline float shl_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline int shl_load_i(P ptr, ulong idx) {
            return int(ptr[idx]);
        }
        """

    static let source = """
        constexpr int THREADS = 64;
        const int tid = int(thread_position_in_threadgroup.x);
        const ulong t = ulong(threadgroup_position_in_grid.y);

        const int num_tokens = shl_load_i(dims, 0ul);
        const int D_in = shl_load_i(dims, 1ul);
        const int D_out = shl_load_i(dims, 2ul);
        const int r = shl_load_i(dims, 3ul);
        const int M = shl_load_i(dims, 4ul);
        const int has_base = shl_load_i(dims, 5ul);
        if (t >= ulong(num_tokens)) { return; }

        const int m = shl_load_i(tenant_indices, t);
        const bool active = (m >= 0 && m < M && r > 0 && r <= 64);

        threadgroup float z[64];
        const ulong x_row = t * ulong(D_in);
        if (active) {
            const ulong a_adapter = ulong(m) * ulong(r) * ulong(D_in);
            for (int k = tid; k < r; k += THREADS) {
                const ulong a_row = a_adapter + ulong(k) * ulong(D_in);
                float acc = 0.0f;
                for (int i = 0; i < D_in; ++i) {
                    const ulong iu = ulong(i);
                    acc = fma(shl_load_f(x, x_row + iu), shl_load_f(a, a_row + iu), acc);
                }
                z[k] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float scale_m = active ? shl_load_f(scales, ulong(m)) : 0.0f;
        const ulong b_adapter = active ? (ulong(m) * ulong(D_out) * ulong(r)) : 0ul;
        const ulong out_row = t * ulong(D_out);
        for (int o = tid; o < D_out; o += THREADS) {
            float delta = 0.0f;
            if (active) {
                const ulong b_row = b_adapter + ulong(o) * ulong(r);
                float sum_k = 0.0f;
                for (int k = 0; k < r; ++k) {
                    sum_k = fma(z[k], shl_load_f(b, b_row + ulong(k)), sum_k);
                }
                delta = sum_k * scale_m;
            }
            const ulong out_idx = out_row + ulong(o);
            const float base_val = (has_base != 0) ? shl_load_f(base_buf, out_idx) : 0.0f;
            out[out_idx] = static_cast<T>(base_val + delta);
        }
        """
}

public enum ShLoRAMetalKernel {
    public static let maxFusedRank = 64
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    private struct ValidatedInput {
        let spec: ShLoRABufferSpec
        let outDType: DType
        let metalDTypesOK: Bool
        let scales: MLXArray
        let tenantIndices: MLXArray
    }

    private static let kernel = MLXFast.metalKernel(
        name: "basalt_shlora_fused_forward",
        inputNames: ["x", "a", "b", "base_buf", "scales", "tenant_indices", "dims"],
        outputNames: ["out"],
        source: ShLoRAMSL.source,
        header: ShLoRAMSL.header,
        ensureRowContiguous: true
    )

    public static func prepareTenantPlan(
        tenantIndices: MLXArray,
        numAdapters: Int
    ) throws(ShLoRAFEEDError) -> ShLoRATenantPlan {
        guard tenantIndices.ndim == 1 else {
            throw .invalidDimensions(label: "tenantIndices", values: tenantIndices.shape)
        }
        guard numAdapters >= 0, numAdapters <= Int(Int32.max) else {
            throw .invalidDimensions(label: "numAdapters", values: [numAdapters])
        }
        let validated = try validateTenantArray(tenantIndices, numAdapters: numAdapters)
        return ShLoRATenantPlan(tenantIndices: validated, tokenCount: validated.dim(0), numAdapters: numAdapters)
    }

    public static func forward(_ request: ShLoRAForwardRequest) throws(ShLoRAFEEDError) -> MLXArray {
        let valid = try validateRequest(request)
        return try dispatchForward(base: request.base, x: request.x, weights: request.weights, useMetal: request.useMetal, requireMetal: request.requireMetal, valid: valid)
    }

    public static func forward(_ request: ShLoRAPlannedForwardRequest) throws(ShLoRAFEEDError) -> MLXArray {
        let valid = try validatePlannedRequest(request)
        return try dispatchForward(base: request.base, x: request.x, weights: request.weights, useMetal: request.useMetal, requireMetal: request.requireMetal, valid: valid)
    }

    private static func emptyOutput(spec: ShLoRABufferSpec, base: MLXArray?, outDType: DType) -> MLXArray {
        base.map { $0.asType(outDType) } ?? MLXArray.zeros([spec.tokenCount, spec.outDim], dtype: outDType)
    }

    private static func dispatchForward(base: MLXArray?, x: MLXArray, weights: ShLoRAWeights, useMetal: Bool, requireMetal: Bool, valid: ValidatedInput) throws(ShLoRAFEEDError) -> MLXArray {
        let spec = valid.spec
        if spec.tokenCount == 0 || spec.numAdapters == 0 {
            return emptyOutput(spec: spec, base: base, outDType: valid.outDType)
        }
        let canUseMetal = useMetal && Device.defaultDevice() == .gpu
            && spec.rank <= maxFusedRank && valid.metalDTypesOK && fitsInt32(spec)
        guard canUseMetal else {
            if requireMetal {
                throw .invalidConfig(reason: "Metal ShLoRA dispatch required but unsupported for device/rank/dtype")
            }
            return stockForward(base: base, x: x, weights: weights, valid: valid)
        }
        let hasBase: Int32 = base != nil ? 1 : 0
        let baseBuf = base ?? MLXArray.zeros([1], dtype: valid.outDType)
        let dims = MLXArray([Int32(spec.tokenCount), Int32(spec.inDim), Int32(spec.outDim), Int32(spec.rank), Int32(spec.numAdapters), hasBase, 0, 0])
        return kernel(
            [x, weights.a, weights.b, baseBuf, valid.scales, valid.tenantIndices, dims],
            template: [("T", valid.outDType)],
            grid: (ShLoRAMSL.threadsPerToken, spec.tokenCount, 1),
            threadGroup: (ShLoRAMSL.threadsPerToken, 1, 1),
            outputShapes: [[spec.tokenCount, spec.outDim]],
            outputDTypes: [valid.outDType]
        )[0]
    }

    public static func referenceForward(_ request: ShLoRAForwardRequest) throws(ShLoRAFEEDError) -> MLXArray {
        let valid = try validateRequest(request)
        if valid.spec.tokenCount == 0 || valid.spec.numAdapters == 0 { return emptyOutput(spec: valid.spec, base: request.base, outDType: valid.outDType) }
        return stockForward(base: request.base, x: request.x, weights: request.weights, valid: valid)
    }

    public static func referenceForward(_ request: ShLoRAPlannedForwardRequest) throws(ShLoRAFEEDError) -> MLXArray {
        let valid = try validatePlannedRequest(request)
        if valid.spec.tokenCount == 0 || valid.spec.numAdapters == 0 { return emptyOutput(spec: valid.spec, base: request.base, outDType: valid.outDType) }
        return stockForward(base: request.base, x: request.x, weights: request.weights, valid: valid)
    }

    private static func stockForward(base: MLXArray?, x: MLXArray, weights: ShLoRAWeights, valid: ValidatedInput) -> MLXArray {
        let spec = valid.spec
        let safeIdx = maximum(valid.tenantIndices, MLXArray(Int32(0)))
        let active = (valid.tenantIndices .>= Int32(0)) .&& (valid.tenantIndices .< Int32(spec.numAdapters))
        let aSel = weights.a.take(safeIdx, axis: 0).asType(.float32)
        let bSel = weights.b.take(safeIdx, axis: 0).asType(.float32)
        let z = matmul(x.asType(.float32).expandedDimensions(axis: 1), aSel.swappedAxes(1, 2))
        let y = matmul(z, bSel.swappedAxes(1, 2)).squeezed(axis: 1)
        let sSel = valid.scales.take(safeIdx, axis: 0).asType(.float32).expandedDimensions(axis: 1)
        let delta = MLX.where(active.expandedDimensions(axis: 1), y * sSel, MLXArray.zeros([spec.tokenCount, spec.outDim], dtype: .float32))
        return (base.map { $0.asType(.float32) + delta } ?? delta).asType(valid.outDType)
    }

    private static func fitsInt32(_ spec: ShLoRABufferSpec) -> Bool {
        let maxVal = Int(Int32.max)
        return spec.tokenCount <= maxVal
            && spec.inDim <= maxVal
            && spec.outDim <= maxVal
            && spec.rank <= maxVal
            && spec.numAdapters <= maxVal
    }
}

extension ShLoRAMetalKernel {
    private static func makeValidatedInput(x: MLXArray, weights: ShLoRAWeights, base: MLXArray?, spec: ShLoRABufferSpec, tenantIndices: MLXArray) throws(ShLoRAFEEDError) -> ValidatedInput {
        let scales = try resolveScales(weights, spec: spec)
        let baseOK = base.map { supportedDTypes.contains($0.dtype) } ?? true
        let metalOK = supportedDTypes.contains(x.dtype) && supportedDTypes.contains(weights.a.dtype)
            && supportedDTypes.contains(weights.b.dtype) && baseOK && supportedDTypes.contains(scales.dtype)
        return ValidatedInput(spec: spec, outDType: x.dtype, metalDTypesOK: metalOK, scales: scales, tenantIndices: tenantIndices)
    }

    private static func validatePlannedRequest(_ request: ShLoRAPlannedForwardRequest) throws(ShLoRAFEEDError) -> ValidatedInput {
        let spec = try validateShapesAndDTypes(x: request.x, weights: request.weights, base: request.base)
        guard request.tenantPlan.tokenCount == spec.tokenCount else {
            throw .countMismatch(label: "tenantPlan.tokenCount", expected: spec.tokenCount, actual: request.tenantPlan.tokenCount)
        }
        guard request.tenantPlan.numAdapters == spec.numAdapters else {
            throw .countMismatch(label: "tenantPlan.numAdapters", expected: spec.numAdapters, actual: request.tenantPlan.numAdapters)
        }
        return try makeValidatedInput(x: request.x, weights: request.weights, base: request.base, spec: spec, tenantIndices: request.tenantPlan.tenantIndices)
    }

    private static func validateRequest(_ request: ShLoRAForwardRequest) throws(ShLoRAFEEDError) -> ValidatedInput {
        let spec = try validateShapesAndDTypes(x: request.x, weights: request.weights, base: request.base)
        guard request.tenantIndices.ndim == 1 else {
            throw .invalidDimensions(label: "tenantIndices", values: request.tenantIndices.shape)
        }
        guard request.tenantIndices.dim(0) == spec.tokenCount else {
            throw .countMismatch(label: "tenantIndices", expected: spec.tokenCount, actual: request.tenantIndices.dim(0))
        }
        let idxInt32 = try validateTenantArray(request.tenantIndices, numAdapters: spec.numAdapters)
        return try makeValidatedInput(x: request.x, weights: request.weights, base: request.base, spec: spec, tenantIndices: idxInt32)
    }

    private static func validateShapesAndDTypes(x: MLXArray, weights: ShLoRAWeights, base: MLXArray?) throws(ShLoRAFEEDError) -> ShLoRABufferSpec {
        let a = weights.a
        let b = weights.b
        guard x.ndim == 2 else { throw .invalidDimensions(label: "x", values: x.shape) }
        guard a.ndim == 3 else { throw .invalidDimensions(label: "a", values: a.shape) }
        guard b.ndim == 3 else { throw .invalidDimensions(label: "b", values: b.shape) }
        guard a.dim(0) == b.dim(0), a.dim(1) == b.dim(2), a.dim(2) == x.dim(1) else {
            throw .invalidDimensions(label: "ShLoRAWeights", values: a.shape + b.shape + x.shape)
        }
        let config = ShLoRAConfig(numAdapters: a.dim(0), rank: a.dim(1), inDim: x.dim(1), outDim: b.dim(1), alpha: weights.alpha)
        let spec = try ShLoRACore.resolveLayout(config: config, tokenCount: x.dim(0))
        try ensureFloatDType(x, label: "x")
        try ensureFloatDType(a, label: "a")
        try ensureFloatDType(b, label: "b")
        if let base {
            guard base.ndim == 2, base.shape == [spec.tokenCount, spec.outDim] else {
                throw .invalidDimensions(label: "base", values: base.shape)
            }
            try ensureFloatDType(base, label: "base")
        }
        return spec
    }

    private static func ensureFloatDType(_ array: MLXArray, label: String) throws(ShLoRAFEEDError) {
        guard array.dtype.isFloatingPoint else {
            throw .invalidDType(label: label, dtype: "\(array.dtype)")
        }
    }

    private static func validateTenantArray(_ indices: MLXArray, numAdapters: Int) throws(ShLoRAFEEDError) -> MLXArray {
        guard indices.dtype == .int32 || indices.dtype == .int64 else {
            throw .invalidDType(label: "tenantIndices", dtype: "\(indices.dtype)")
        }
        let count = indices.dim(0)
        if count == 0 {
            return MLXArray.zeros([0], dtype: .int32)
        }
        let flat = contiguous(indices)
        eval(flat)
        if flat.dtype == .int64 {
            let values = flat.asArray(Int64.self)
            var snapshot = [Int32]()
            snapshot.reserveCapacity(values.count)
            for pos in values.indices {
                let raw = values[pos]
                if raw == Int64(ShLoRACore.noAdapterIndex) { snapshot.append(ShLoRACore.noAdapterIndex); continue }
                guard raw >= 0, raw < Int64(numAdapters), let narrow = Int32(exactly: raw) else {
                    let clamped = Int(exactly: raw) ?? (raw < 0 ? Int.min : Int.max)
                    throw .invalidTenantIndex(position: pos, tenant: clamped, numAdapters: numAdapters)
                }
                snapshot.append(narrow)
            }
            return MLXArray(snapshot)
        }
        let values = flat.asArray(Int32.self)
        for pos in values.indices {
            let raw = Int(values[pos])
            if raw == Int(ShLoRACore.noAdapterIndex) { continue }
            guard raw >= 0, raw < numAdapters else {
                throw .invalidTenantIndex(position: pos, tenant: raw, numAdapters: numAdapters)
            }
        }
        return MLXArray(values)
    }

    private static func resolveScales(_ weights: ShLoRAWeights, spec: ShLoRABufferSpec) throws(ShLoRAFEEDError) -> MLXArray {
        if let rawScales = weights.scales {
            guard rawScales.ndim == 1, rawScales.dim(0) == spec.numAdapters else {
                throw .invalidDimensions(label: "scales", values: rawScales.shape)
            }
            guard rawScales.dtype.isFloatingPoint else {
                throw .invalidDType(label: "scales", dtype: "\(rawScales.dtype)")
            }
            if spec.numAdapters > 0 {
                try FEEDCalibratorMLX.ensureFinite(rawScales, label: "scales")
            }
            return rawScales.asType(.float32)
        }
        let defaultScale = try ShLoRACore.effectiveScale(alpha: weights.alpha, rank: spec.rank)
        let fScale = Float(defaultScale)
        guard fScale.isFinite else {
            throw .nonFiniteInput(label: "effectiveScale", index: 0)
        }
        if spec.numAdapters == 0 {
            return MLXArray.zeros([0], dtype: .float32)
        }
        return MLXArray([Float](repeating: fScale, count: spec.numAdapters))
    }
}

package struct FEEDObservedTokens {
    package let activations: MLXArray
    package let gatingWeights: MLXArray

    package init(activations: MLXArray, gatingWeights: MLXArray) {
        self.activations = activations
        self.gatingWeights = gatingWeights
    }
}

package struct FEEDRouterPrior {
    package let activations: MLXArray
    package let routerLogits: MLXArray
    package let usesSigmoid: Bool

    package init(activations: MLXArray, routerLogits: MLXArray, usesSigmoid: Bool = false) {
        self.activations = activations
        self.routerLogits = routerLogits
        self.usesSigmoid = usesSigmoid
    }
}

package struct FEEDExpertHessianRequest {
    package let expertIndex: Int
    package let observed: FEEDObservedTokens?
    package let prior: FEEDRouterPrior
    package let mode: GatingWeightMode
    package let config: FEEDCalibrationConfig

    package init(
        expertIndex: Int,
        observed: FEEDObservedTokens?,
        prior: FEEDRouterPrior,
        mode: GatingWeightMode = .quadratic,
        config: FEEDCalibrationConfig = .init()
    ) {
        self.expertIndex = expertIndex
        self.observed = observed
        self.prior = prior
        self.mode = mode
        self.config = config
    }
}

package struct FEEDQuantizedExpertResult {
    package let quantized: MoERouterWeightedHessian.ExpertQuantResult
    package let hessian: MLXArray
    package let blend: FEEDExpertBlend

    package var usedRouterFallback: Bool { blend.usedRouterFallback }
}

package enum FEEDCalibratorMLX {
    private struct PreparedFEEDInputs {
        let activations: MLXArray
        let gatingWeights: MLXArray
        let blend: FEEDExpertBlend
        let isEmpty: Bool
        let columns: Int
    }

    package static func computeHessian(
        _ request: FEEDExpertHessianRequest
    ) throws(ShLoRAFEEDError) -> (hessian: MLXArray, blend: FEEDExpertBlend) {
        try request.config.validate()
        let prepared = try prepareInputs(request)
        if prepared.isEmpty {
            let ident = eye(prepared.columns, dtype: .float32) * max(request.config.damping, Float(1e-6))
            eval(ident)
            return (ident, prepared.blend)
        }
        let hMat = MoERouterWeightedHessian.computeHessian(
            activations: prepared.activations,
            gatingWeights: prepared.gatingWeights,
            mode: request.mode,
            damping: request.config.damping
        )
        return (hMat, prepared.blend)
    }

    package static func quantizeExpert(
        weight: MLXArray,
        request: FEEDExpertHessianRequest
    ) throws(ShLoRAFEEDError) -> FEEDQuantizedExpertResult {
        guard weight.ndim == 2, weight.dim(0) > 0, weight.dim(1) > 0 else {
            throw .invalidDimensions(label: "weight", values: weight.shape)
        }
        guard weight.dtype.isFloatingPoint else {
            throw .invalidDType(label: "weight", dtype: "\(weight.dtype)")
        }
        let cols = weight.dim(1)
        try request.config.validate(columns: cols)
        try ensureFinite(weight, label: "weight")
        let prepared = try prepareInputs(request)
        guard prepared.columns == cols else {
            throw .invalidDimensions(label: "activations", values: [prepared.columns, cols])
        }
        let estimator = MoERouterWeightedHessian(
            mode: request.mode,
            damping: request.config.damping,
            minRoutedTokens: request.config.minRoutedTokens
        )
        let hMat = MoERouterWeightedHessian.computeHessian(
            activations: prepared.activations,
            gatingWeights: prepared.gatingWeights,
            mode: request.mode,
            damping: request.config.damping
        )
        let quantized = estimator.quantizeExpert(
            weight: weight,
            activations: prepared.activations,
            gatingWeights: prepared.gatingWeights,
            bits: request.config.bits,
            groupSize: request.config.groupSize,
            maxFlipIterations: request.config.maxFlipIterations
        )
        return FEEDQuantizedExpertResult(quantized: quantized, hessian: hMat, blend: prepared.blend)
    }
}

extension FEEDCalibratorMLX {
    private static func validatePrior(_ prior: FEEDRouterPrior, expertIndex: Int) throws(ShLoRAFEEDError) -> (rows: Int, cols: Int) {
        guard prior.activations.ndim == 2, prior.routerLogits.ndim == 2 else {
            throw .invalidDimensions(label: "prior", values: prior.activations.shape + prior.routerLogits.shape)
        }
        guard prior.activations.dtype.isFloatingPoint, prior.routerLogits.dtype.isFloatingPoint else {
            throw .invalidDType(label: "prior", dtype: "\(prior.activations.dtype)/\(prior.routerLogits.dtype)")
        }
        let priorRows = prior.activations.dim(0)
        let cols = prior.activations.dim(1)
        let numExperts = prior.routerLogits.dim(1)
        guard cols > 0, prior.routerLogits.dim(0) == priorRows else {
            throw .invalidDimensions(label: "prior", values: prior.activations.shape + prior.routerLogits.shape)
        }
        guard numExperts > 0, expertIndex >= 0, expertIndex < numExperts else {
            throw .invalidDimensions(label: "expertIndex", values: [expertIndex, numExperts])
        }
        try ensureFinite(prior.activations, label: "allActivations")
        try ensureFinite(prior.routerLogits, label: "routerLogits")
        return (priorRows, cols)
    }

    private static func prepareInputs(_ request: FEEDExpertHessianRequest) throws(ShLoRAFEEDError) -> PreparedFEEDInputs {
        let (priorRows, cols) = try validatePrior(request.prior, expertIndex: request.expertIndex)
        let obsRows = try validateObserved(request.observed, columns: cols)
        if priorRows == 0 && obsRows == 0 {
            let blend = FEEDExpertBlend(routedCount: 0, observedWeight: 0.0, priorWeight: 1.0, usedRouterFallback: true)
            return PreparedFEEDInputs(
                activations: MLXArray.zeros([0, cols], dtype: .float32),
                gatingWeights: MLXArray.zeros([0], dtype: .float32),
                blend: blend,
                isEmpty: true,
                columns: cols
            )
        }
        if priorRows == 0, let obs = request.observed {
            let blend = FEEDExpertBlend(routedCount: obsRows, observedWeight: 1.0, priorWeight: 0.0, usedRouterFallback: false)
            return PreparedFEEDInputs(
                activations: obs.activations.asType(.float32),
                gatingWeights: obs.gatingWeights.asType(.float32),
                blend: blend,
                isEmpty: false,
                columns: cols
            )
        }
        let blend = try FEEDCalibrationCore.blendRatio(routedCount: obsRows, config: request.config)
        let probs = MoERWPipeline.routerScores(request.prior.routerLogits, usesSigmoid: request.prior.usesSigmoid)
        let priorWeights = probs[0..., request.expertIndex]
        let priorX = request.prior.activations.asType(.float32)
        guard obsRows > 0, let obs = request.observed else {
            return PreparedFEEDInputs(activations: priorX, gatingWeights: priorWeights, blend: blend, isEmpty: false, columns: cols)
        }
        let obsX = obs.activations.asType(.float32)
        let obsW = obs.gatingWeights.asType(.float32)
        if blend.priorWeight == 0.0 {
            return PreparedFEEDInputs(activations: obsX, gatingWeights: obsW, blend: blend, isEmpty: false, columns: cols)
        }
        let scaledObs = obsX * Float(sqrt(blend.observedWeight))
        let scaledPrior = priorX * Float(sqrt(blend.priorWeight))
        return PreparedFEEDInputs(
            activations: concatenated([scaledObs, scaledPrior], axis: 0),
            gatingWeights: concatenated([obsW, priorWeights], axis: 0),
            blend: blend,
            isEmpty: false,
            columns: cols
        )
    }

    private static func validateObserved(_ observed: FEEDObservedTokens?, columns: Int) throws(ShLoRAFEEDError) -> Int {
        guard let observed else { return 0 }
        guard observed.activations.ndim == 2, observed.gatingWeights.ndim == 1 else {
            throw .invalidDimensions(label: "observed", values: observed.activations.shape + observed.gatingWeights.shape)
        }
        guard observed.activations.dtype.isFloatingPoint, observed.gatingWeights.dtype.isFloatingPoint else {
            throw .invalidDType(label: "observed", dtype: "\(observed.activations.dtype)/\(observed.gatingWeights.dtype)")
        }
        let rows = observed.activations.dim(0)
        guard observed.activations.dim(1) == columns, observed.gatingWeights.dim(0) == rows else {
            throw .invalidDimensions(label: "observed", values: observed.activations.shape + observed.gatingWeights.shape)
        }
        if rows > 0 {
            try ensureFinite(observed.activations, label: "observedActivations")
            try ensureFinite(observed.gatingWeights, label: "observedGatingWeights")
            let nonNeg = all(observed.gatingWeights.asType(.float32) .>= Float(0.0))
            eval(nonNeg)
            guard nonNeg.item(Bool.self) else {
                throw .negativeValue(label: "observedGatingWeights", index: -1)
            }
        }
        return rows
    }

    fileprivate static func ensureFinite(_ array: MLXArray, label: String) throws(ShLoRAFEEDError) {
        if array.size == 0 { return }
        let finite = all(isFinite(array.asType(.float32)))
        eval(finite)
        guard finite.item(Bool.self) else {
            throw .nonFiniteInput(label: label, index: -1)
        }
    }
}
