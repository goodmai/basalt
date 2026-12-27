import BasaltCore
import Foundation
import Metal
import MLX
import MLXNN

public struct CopyWideLaunchGeometry: Sendable, Equatable, Hashable {
    public let rowBlocks: Int
    public let simdGroups: Int
    public let columnParts: Int

    public init(rowBlocks: Int, simdGroups: Int, columnParts: Int) {
        self.rowBlocks = rowBlocks
        self.simdGroups = simdGroups
        self.columnParts = columnParts
    }

    public var tuple: (Int, Int, Int) { (rowBlocks, simdGroups, columnParts) }
    public var threadsPerThreadgroup: Int { simdGroups * 32 }
    public var rowsPerThreadgroup: Int { (simdGroups / max(1, columnParts)) * 8 * rowBlocks }
}

public enum CopyWideGeometryError: Error, Equatable, Sendable, LocalizedError {
    case invalidVerifyBatch(expected: Int, actual: Int)
    case incompatibleDownInputWidth(width: Int, requiredDivisor: Int)
    case incompatibleColumnParts(expected: Int, actual: Int)
    case unsupportedGeometry(stage: String, geometry: CopyWideLaunchGeometry)
    case invalidDimensions(detail: String)

    public var errorDescription: String? {
        switch self {
        case .invalidVerifyBatch(let expected, let actual):
            "CopyWide verify pass requires verifyBatch=\(expected), got \(actual)"
        case .incompatibleDownInputWidth(let width, let requiredDivisor):
            "CopyWide down input width \(width) must be positive and divisible by \(requiredDivisor)"
        case .incompatibleColumnParts(let expected, let actual):
            "CopyWide down launch requires \(expected) column parts, got \(actual)"
        case .unsupportedGeometry(let stage, let geometry):
            "Unsupported CopyWide geometry \(geometry.tuple) for stage \(stage)"
        case .invalidDimensions(let detail):
            "Invalid CopyWide MLP dimensions: \(detail)"
        }
    }
}

public struct CopyWideGeometryConfig: Sendable, Equatable {
    public static let verifyBatchSize = 16
    public static let decodeBatchSize = 1
    public static let columnTileWidth = 32
    public static let requiredColumnParts = 8
    public static let requiredDownWidthDivisor = columnTileWidth * requiredColumnParts
    public static let defaultGateUpGeometry = CopyWideLaunchGeometry(rowBlocks: 2, simdGroups: 16, columnParts: 1)
    public static let defaultDownGeometry = CopyWideLaunchGeometry(rowBlocks: 2, simdGroups: 32, columnParts: 8)

    static let deviceDownGeometry = downLaunchGeometry(apple9OrNewer: MTLCreateSystemDefaultDevice()?.supportsFamily(.apple9) ?? false)

    static func downLaunchGeometry(apple9OrNewer: Bool) -> CopyWideLaunchGeometry {
        apple9OrNewer ? defaultDownGeometry : CopyWideLaunchGeometry(rowBlocks: 2, simdGroups: 16, columnParts: requiredColumnParts)
    }

    public let hiddenSize: Int
    public let intermediateSize: Int
    public let outputSize: Int
    public let verifyBatch: Int
    public let gateUpGeometry: CopyWideLaunchGeometry
    public let downGeometry: CopyWideLaunchGeometry
    public let activation: GatedActivation

    public init(
        hiddenSize: Int, intermediateSize: Int, outputSize: Int, activation: GatedActivation = .silu,
        gateUpGeometry: CopyWideLaunchGeometry = CopyWideGeometryConfig.defaultGateUpGeometry,
        downGeometry: CopyWideLaunchGeometry = CopyWideGeometryConfig.defaultDownGeometry
    ) throws(CopyWideGeometryError) {
        guard hiddenSize > 0, outputSize > 0 else {
            throw .invalidDimensions(detail: "hiddenSize (\(hiddenSize)) and outputSize (\(outputSize)) must be positive")
        }
        try Self.validate(
            downInputWidth: intermediateSize, downColumnParts: downGeometry.columnParts,
            verifyBatch: Self.verifyBatchSize, gateUpGeometry: gateUpGeometry, downGeometry: downGeometry
        )
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.outputSize = outputSize
        self.verifyBatch = Self.verifyBatchSize
        self.gateUpGeometry = gateUpGeometry
        self.downGeometry = downGeometry
        self.activation = activation
    }

    public func isVerifySequenceLength(_ sequenceLength: Int) -> Bool { sequenceLength == verifyBatch }
    public func isDecodePassthrough(_ sequenceLength: Int) -> Bool { sequenceLength == Self.decodeBatchSize }
}

extension CopyWideGeometryConfig {
    public init(
        gateProj: Linear, upProj: Linear, downProj: Linear, activation: GatedActivation = .silu,
        gateUpGeometry: CopyWideLaunchGeometry = CopyWideGeometryConfig.defaultGateUpGeometry,
        downGeometry: CopyWideLaunchGeometry = CopyWideGeometryConfig.defaultDownGeometry
    ) throws(CopyWideGeometryError) {
        let (gateOut, gateIn) = gateProj.shape
        let (upOut, upIn) = upProj.shape
        let (downOut, downIn) = downProj.shape
        guard gateOut == upOut, gateIn == upIn, downIn == gateOut else {
            throw .invalidDimensions(detail: "gate \(gateProj.shape), up \(upProj.shape), down \(downProj.shape)")
        }
        try self.init(
            hiddenSize: gateIn, intermediateSize: downIn, outputSize: downOut,
            activation: activation, gateUpGeometry: gateUpGeometry, downGeometry: downGeometry
        )
    }

    public static func validate(
        downInputWidth: Int, downColumnParts: Int = requiredColumnParts, verifyBatch: Int = verifyBatchSize,
        gateUpGeometry: CopyWideLaunchGeometry = defaultGateUpGeometry,
        downGeometry: CopyWideLaunchGeometry = defaultDownGeometry
    ) throws(CopyWideGeometryError) {
        guard verifyBatch == verifyBatchSize else { throw .invalidVerifyBatch(expected: verifyBatchSize, actual: verifyBatch) }
        guard downColumnParts == requiredColumnParts else { throw .incompatibleColumnParts(expected: requiredColumnParts, actual: downColumnParts) }
        guard gateUpGeometry == defaultGateUpGeometry else { throw .unsupportedGeometry(stage: "gate_up", geometry: gateUpGeometry) }
        guard downGeometry.columnParts == requiredColumnParts else { throw .incompatibleColumnParts(expected: requiredColumnParts, actual: downGeometry.columnParts) }
        guard downGeometry == defaultDownGeometry else { throw .unsupportedGeometry(stage: "down", geometry: downGeometry) }
        guard downInputWidth >= requiredDownWidthDivisor, downInputWidth.isMultiple(of: requiredDownWidthDivisor) else {
            throw .incompatibleDownInputWidth(width: downInputWidth, requiredDivisor: requiredDownWidthDivisor)
        }
    }
}

public enum CopyWideVerifyMLPKernel {
    public static let supportedBits: Set<Int> = [4, 8]
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    private static let gateUpDenseKernel = MLXFast.metalKernel(
        name: "basalt_copy_wide_gate_up_dense",
        inputNames: ["x", "gate_w", "up_w", "gate_bias", "up_bias", "dims"], outputNames: ["act"],
        source: CopyWideVerifyMSL.gateUpDenseSource, header: CopyWideVerifyMSL.header, ensureRowContiguous: true
    )

    private static let gateUpQuantizedKernel = MLXFast.metalKernel(
        name: "basalt_copy_wide_gate_up_q",
        inputNames: ["x", "gate_w", "gate_scales", "gate_biases", "up_w", "up_scales", "up_biases", "gate_bias", "up_bias", "dims"],
        outputNames: ["act"],
        source: CopyWideVerifyMSL.gateUpQuantizedSource, header: CopyWideVerifyMSL.header, ensureRowContiguous: true
    )

    private static let downDenseKernel = MLXFast.metalKernel(
        name: "basalt_copy_wide_down_dense",
        inputNames: ["x", "w", "bias", "dims"], outputNames: ["out"],
        source: CopyWideVerifyMSL.downDenseSource, header: CopyWideVerifyMSL.header, ensureRowContiguous: true
    )

    private static let downQuantizedKernel = MLXFast.metalKernel(
        name: "basalt_copy_wide_down_q",
        inputNames: ["x", "w", "scales", "biases", "bias", "dims"], outputNames: ["out"],
        source: CopyWideVerifyMSL.downQuantizedSource, header: CopyWideVerifyMSL.header, ensureRowContiguous: true
    )

    public static func shouldUseVerifyKernel(
        sequenceLength: Int, verifyBatch: Int = CopyWideGeometryConfig.verifyBatchSize
    ) -> Bool {
        sequenceLength != CopyWideGeometryConfig.decodeBatchSize && sequenceLength == verifyBatch
    }

    public static func forward(
        _ x: MLXArray, gateProj: Linear, upProj: Linear, downProj: Linear,
        config: CopyWideGeometryConfig, useMetal: Bool = true
    ) -> MLXArray {
        let seqT = x.ndim >= 2 ? x.dim(-2) : 0
        guard useMetal, Device.defaultDevice() == .gpu,
              shouldUseVerifyKernel(sequenceLength: seqT, verifyBatch: config.verifyBatch),
              x.ndim >= 2, x.dim(-1) == config.hiddenSize,
              gateProj.shape == (config.intermediateSize, config.hiddenSize),
              upProj.shape == (config.intermediateSize, config.hiddenSize),
              downProj.shape == (config.outputSize, config.intermediateSize)
        else {
            NativeKernelStatus.recordFallback(.verifyGemm, reason: fallbackReason(seqT: seqT, verifyBatch: config.verifyBatch))
            return referenceForward(x, gateProj: gateProj, upProj: upProj, downProj: downProj, activation: config.activation)
        }
        let batchCount = x.size / (seqT * config.hiddenSize)
        guard batchCount > 0 else { return MLXArray.zeros(Array(x.shape.dropLast()) + [config.outputSize], dtype: x.dtype) }
        let act = runGateUpStage(x.reshaped(batchCount, seqT, config.hiddenSize), gateProj: gateProj, upProj: upProj, config: config)
        return runDownStage(act, downProj: downProj, geometry: CopyWideGeometryConfig.deviceDownGeometry)
            .reshaped(Array(x.shape.dropLast()) + [config.outputSize])
    }

    public static func forward(
        _ x: MLXArray, gateProj: Linear, upProj: Linear, downProj: Linear,
        activation: GatedActivation = .silu, useMetal: Bool = true
    ) throws(CopyWideGeometryError) -> MLXArray {
        let seqT = x.ndim >= 2 ? x.dim(-2) : 0
        if seqT == CopyWideGeometryConfig.decodeBatchSize {
            NativeKernelStatus.recordFallback(.verifyGemm, reason: "t1_decode_passthrough")
            return referenceForward(x, gateProj: gateProj, upProj: upProj, downProj: downProj, activation: activation)
        }
        let config = try CopyWideGeometryConfig(gateProj: gateProj, upProj: upProj, downProj: downProj, activation: activation)
        return forward(x, gateProj: gateProj, upProj: upProj, downProj: downProj, config: config, useMetal: useMetal)
    }

    public static func referenceForward(
        _ x: MLXArray, gateProj: Linear, upProj: Linear, downProj: Linear, activation: GatedActivation = .silu
    ) -> MLXArray {
        let run: () -> MLXArray = {
            let g = gateProj(x)
            let u = upProj(x)
            return downProj(activation == .silu ? MLXNN.silu(g) * u : MLXNN.geluApproximate(g) * u)
        }
        let needsCPU = Device.defaultDevice() == .gpu && (
            x.dtype == .float64 || gateProj.weight.dtype == .float64
                || upProj.weight.dtype == .float64 || downProj.weight.dtype == .float64
        )
        return needsCPU ? Device.withDefaultDevice(.cpu, run) : run()
    }
}

extension CopyWideVerifyMLPKernel {
    private static func fallbackReason(seqT: Int, verifyBatch: Int) -> String {
        if Device.defaultDevice() != .gpu { return "cpu_device" }
        if seqT == CopyWideGeometryConfig.decodeBatchSize { return "t1_decode_passthrough" }
        return seqT != verifyBatch ? "non_verify_sequence_length" : "ineligible_shape_or_dtype"
    }

    private static func executeLinearOnSafeDevice(_ linear: Linear, input: MLXArray) -> MLXArray {
        let needsCPU = Device.defaultDevice() == .gpu && (input.dtype == .float64 || linear.weight.dtype == .float64)
        return needsCPU ? Device.withDefaultDevice(.cpu) { linear(input) } : linear(input)
    }

    private static func supportsDense(_ linear: Linear, xDType: DType) -> Bool {
        type(of: linear) == Linear.self && linear.weight.ndim == 2
            && supportedDTypes.contains(xDType) && supportedDTypes.contains(linear.weight.dtype)
    }

    private static func supportsQuantized(_ linear: Linear, xDType: DType) -> AffineQuantizedWeights? {
        guard let q = linear as? QuantizedLinear, type(of: q) == QuantizedLinear.self,
              q.mode == .affine, q.globalScale == nil, q.weight.dtype == .uint32,
              supportedBits.contains(q.bits), supportedGroupSizes.contains(q.groupSize),
              supportedDTypes.contains(xDType), supportedDTypes.contains(q.scales.dtype),
              let biases = q.biases, biases.dtype == q.scales.dtype,
              q.shape.1 >= q.groupSize, q.shape.1.isMultiple(of: q.groupSize)
        else { return nil }
        return AffineQuantizedWeights(q)
    }

    private static func promotedOutDType(x: DType, weightA: DType, weightB: DType? = nil, biasA: DType? = nil, biasB: DType? = nil) -> DType {
        let base: DType = (x == weightA && (weightB == nil || x == weightB)) ? x : .float32
        if let biasA, biasA != base { return .float32 }
        if let biasB, biasB != base { return .float32 }
        return base
    }

    private static func makeDims(k: Int, n: Int, seqT: Int, batchCount: Int) -> MLXArray {
        MLXArray([Int32(k), Int32(n), Int32(seqT), Int32(batchCount), 0, 0, 0, 0])
    }

    private static func runGateUpStage(_ x: MLXArray, gateProj: Linear, upProj: Linear, config: CopyWideGeometryConfig) -> MLXArray {
        if let gq = supportsQuantized(gateProj, xDType: x.dtype), let uq = supportsQuantized(upProj, xDType: x.dtype),
           gq.bits == uq.bits, gq.groupSize == uq.groupSize {
            return dispatchGateUpQuantized(x, gate: gq, up: uq, config: config)
        }
        if supportsDense(gateProj, xDType: x.dtype), supportsDense(upProj, xDType: x.dtype) {
            return dispatchGateUpDense(x, gateProj: gateProj, upProj: upProj, config: config)
        }
        NativeKernelStatus.recordFallback(.verifyGemm, reason: "ineligible_gate_up_projection")
        let gateOut = executeLinearOnSafeDevice(gateProj, input: x)
        let upOut = executeLinearOnSafeDevice(upProj, input: x)
        return config.activation == .silu ? MLXNN.silu(gateOut) * upOut : MLXNN.geluApproximate(gateOut) * upOut
    }

    private static func dispatchGateUpQuantized(
        _ x: MLXArray, gate: AffineQuantizedWeights, up: AffineQuantizedWeights, config: CopyWideGeometryConfig
    ) -> MLXArray {
        let (batchCount, seqT, k, n) = (x.dim(0), x.dim(1), config.hiddenSize, config.intermediateSize)
        let g = config.gateUpGeometry
        let numTG = (n + g.rowsPerThreadgroup - 1) / g.rowsPerThreadgroup
        let outDType = promotedOutDType(x: x.dtype, weightA: gate.scales.dtype, weightB: up.scales.dtype, biasA: gate.bias?.dtype, biasB: up.bias?.dtype)
        let dummy = MLXArray.zeros([8], dtype: outDType)
        let out = gateUpQuantizedKernel(
            [x, gate.weight, gate.scales, gate.biases!, up.weight, up.scales, up.biases!, gate.bias ?? dummy, up.bias ?? dummy, makeDims(k: k, n: n, seqT: seqT, batchCount: batchCount)],
            template: [("T", outDType), ("RB", g.rowBlocks), ("SG", g.simdGroups), ("CS", g.columnParts), ("TB", 2), ("B", gate.bits), ("G", gate.groupSize), ("ACT", config.activation.rawValue), ("HAS_GATE_BIAS", gate.bias != nil ? 1 : 0), ("HAS_UP_BIAS", up.bias != nil ? 1 : 0)],
            grid: (32, g.simdGroups * numTG, batchCount), threadGroup: (32, g.simdGroups, 1),
            outputShapes: [[batchCount, seqT, n]], outputDTypes: [outDType]
        )[0]
        NativeKernelStatus.recordMetalHit(.verifyGemm)
        return out
    }

    private static func dispatchGateUpDense(_ x: MLXArray, gateProj: Linear, upProj: Linear, config: CopyWideGeometryConfig) -> MLXArray {
        let (batchCount, seqT, k, n) = (x.dim(0), x.dim(1), config.hiddenSize, config.intermediateSize)
        let g = config.gateUpGeometry
        let numTG = (n + g.rowsPerThreadgroup - 1) / g.rowsPerThreadgroup
        let outDType = promotedOutDType(x: x.dtype, weightA: gateProj.weight.dtype, weightB: upProj.weight.dtype, biasA: gateProj.bias?.dtype, biasB: upProj.bias?.dtype)
        let dummy = MLXArray.zeros([8], dtype: outDType)
        let out = gateUpDenseKernel(
            [x, gateProj.weight, upProj.weight, gateProj.bias ?? dummy, upProj.bias ?? dummy, makeDims(k: k, n: n, seqT: seqT, batchCount: batchCount)],
            template: [("T", outDType), ("RB", g.rowBlocks), ("SG", g.simdGroups), ("CS", g.columnParts), ("TB", 2), ("ACT", config.activation.rawValue), ("HAS_GATE_BIAS", gateProj.bias != nil ? 1 : 0), ("HAS_UP_BIAS", upProj.bias != nil ? 1 : 0)],
            grid: (32, g.simdGroups * numTG, batchCount), threadGroup: (32, g.simdGroups, 1),
            outputShapes: [[batchCount, seqT, n]], outputDTypes: [outDType]
        )[0]
        NativeKernelStatus.recordMetalHit(.verifyGemm)
        return out
    }

    private static func runDownStage(_ x: MLXArray, downProj: Linear, geometry g: CopyWideLaunchGeometry) -> MLXArray {
        let (batchCount, seqT) = (x.dim(0), x.dim(1))
        let (n, k) = downProj.shape
        let numTG = (n + g.rowsPerThreadgroup - 1) / g.rowsPerThreadgroup
        let dims = makeDims(k: k, n: n, seqT: seqT, batchCount: batchCount)
        if let dq = supportsQuantized(downProj, xDType: x.dtype) {
            let outDType = promotedOutDType(x: x.dtype, weightA: dq.scales.dtype, biasA: dq.bias?.dtype)
            let out = downQuantizedKernel(
                [x, dq.weight, dq.scales, dq.biases!, dq.bias ?? MLXArray.zeros([8], dtype: outDType), dims],
                template: [("T", outDType), ("RB", g.rowBlocks), ("SG", g.simdGroups), ("CS", g.columnParts), ("TB", 2), ("B", dq.bits), ("G", dq.groupSize), ("HAS_BIAS", dq.bias != nil ? 1 : 0)],
                grid: (32, g.simdGroups * numTG, batchCount), threadGroup: (32, g.simdGroups, 1),
                outputShapes: [[batchCount, seqT, n]], outputDTypes: [outDType]
            )[0]
            NativeKernelStatus.recordMetalHit(.verifyGemm)
            return out
        }
        if supportsDense(downProj, xDType: x.dtype) {
            let outDType = promotedOutDType(x: x.dtype, weightA: downProj.weight.dtype, biasA: downProj.bias?.dtype)
            let out = downDenseKernel(
                [x, downProj.weight, downProj.bias ?? MLXArray.zeros([8], dtype: outDType), dims],
                template: [("T", outDType), ("RB", g.rowBlocks), ("SG", g.simdGroups), ("CS", g.columnParts), ("TB", 2), ("HAS_BIAS", downProj.bias != nil ? 1 : 0)],
                grid: (32, g.simdGroups * numTG, batchCount), threadGroup: (32, g.simdGroups, 1),
                outputShapes: [[batchCount, seqT, n]], outputDTypes: [outDType]
            )[0]
            NativeKernelStatus.recordMetalHit(.verifyGemm)
            return out
        }
        NativeKernelStatus.recordFallback(.verifyGemm, reason: "ineligible_down_projection")
        return executeLinearOnSafeDevice(downProj, input: x)
    }
}

extension CopyWideVerifyMLPKernel {
    public static func downSplitK(
        _ x: MLXArray, downProj: Linear,
        geometry: CopyWideLaunchGeometry = CopyWideGeometryConfig.defaultDownGeometry,
        useMetal: Bool = true
    ) throws(CopyWideGeometryError) -> MLXArray {
        try downSplitK(x, downProj: downProj, geometry: geometry, useMetal: useMetal, allowWideGroup: true)
    }

    static func downSplitK(
        _ x: MLXArray, downProj: Linear, geometry: CopyWideLaunchGeometry, useMetal: Bool, allowWideGroup: Bool
    ) throws(CopyWideGeometryError) -> MLXArray {
        let (outDim, inDim) = downProj.shape
        try CopyWideGeometryConfig.validate(
            downInputWidth: inDim, downColumnParts: geometry.columnParts,
            verifyBatch: CopyWideGeometryConfig.verifyBatchSize,
            gateUpGeometry: CopyWideGeometryConfig.defaultGateUpGeometry, downGeometry: geometry
        )
        let seqT = x.ndim >= 2 ? x.dim(-2) : 0
        guard useMetal, Device.defaultDevice() == .gpu, shouldUseVerifyKernel(sequenceLength: seqT), x.ndim >= 2, x.dim(-1) == inDim else {
            NativeKernelStatus.recordFallback(.verifyGemm, reason: fallbackReason(seqT: seqT, verifyBatch: CopyWideGeometryConfig.verifyBatchSize))
            return executeLinearOnSafeDevice(downProj, input: x)
        }
        let batchCount = x.size / (seqT * inDim)
        guard batchCount > 0 else { return MLXArray.zeros(Array(x.shape.dropLast()) + [outDim], dtype: x.dtype) }
        let launch = allowWideGroup ? CopyWideGeometryConfig.deviceDownGeometry : CopyWideGeometryConfig.downLaunchGeometry(apple9OrNewer: false)
        return runDownStage(x.reshaped(batchCount, seqT, inDim), downProj: downProj, geometry: launch)
            .reshaped(Array(x.shape.dropLast()) + [outDim])
    }
}

public final class CopyWideVerifyMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") public var gateProj: Linear
    @ModuleInfo(key: "up_proj") public var upProj: Linear
    @ModuleInfo(key: "down_proj") public var downProj: Linear
    public let config: CopyWideGeometryConfig

    public init(gateProj: Linear, upProj: Linear, downProj: Linear, activation: GatedActivation = .silu) throws(CopyWideGeometryError) {
        self.config = try CopyWideGeometryConfig(gateProj: gateProj, upProj: upProj, downProj: downProj, activation: activation)
        self._gateProj.wrappedValue = gateProj
        self._upProj.wrappedValue = upProj
        self._downProj.wrappedValue = downProj
        super.init()
        train(false)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        if training {
            return CopyWideVerifyMLPKernel.referenceForward(x, gateProj: gateProj, upProj: upProj, downProj: downProj, activation: config.activation)
        }
        return CopyWideVerifyMLPKernel.forward(x, gateProj: gateProj, upProj: upProj, downProj: downProj, config: config)
    }
}

private enum CopyWideVerifyMSL {
    static let header = """
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        #include <metal_math>

        template <typename P> inline float cw_load_f(P ptr, ulong idx) { return float(ptr[idx]); }
        template <typename P> inline int cw_load_i(P ptr, ulong idx) { return int(ptr[idx]); }
        template <typename P> inline uint32_t cw_load_u32(P ptr, ulong idx) { return uint32_t(ptr[idx]); }

        template <typename PW, typename PS>
        inline float2 cw_dequant_pair(PW w, PS scales, PS biases, ulong row_u, ulong kw_u, ulong kg_u, int k_w, int bits, int group_size) {
            const ulong sb_off = row_u * kg_u + ulong(k_w / group_size);
            const float sc = cw_load_f(scales, sb_off);
            const float bi = cw_load_f(biases, sb_off);
            if (bits == 4) {
                const uint shift = uint((k_w & 7) * 4);
                const uint32_t word = cw_load_u32(w, row_u * kw_u + ulong(k_w / 8));
                return float2(fma(sc, float((word >> shift) & 0xFu), bi), fma(sc, float((word >> (shift + 4u)) & 0xFu), bi));
            }
            const uint shift = uint((k_w & 3) * 8);
            const uint32_t word = cw_load_u32(w, row_u * kw_u + ulong(k_w / 4));
            return float2(fma(sc, float((word >> shift) & 0xFFu), bi), fma(sc, float((word >> (shift + 8u)) & 0xFFu), bi));
        }

        inline float cw_silu(float g) {
            if (g >= 0.0f) { return g / (1.0f + metal::precise::exp(-g)); }
            if (g < -88.0f) { return 0.0f; }
            const float e = metal::precise::exp(g);
            return g * (e / (1.0f + e));
        }

        inline float cw_gelu_approx(float g) {
            if (g > 20.0f) { return g; }
            if (g < -20.0f) { return 0.0f; }
            const float inner = 0.7978845608028654f * fma(0.044715f, g * g * g, g);
            return 0.5f * g * (1.0f + metal::precise::tanh(inner));
        }

        inline float cw_activate(float g, int act) { return (act == 0) ? cw_silu(g) : cw_gelu_approx(g); }
        """ + "\n"

    static let commonSetup = """
        const int lane = int(thread_index_in_simdgroup), sg = int(simdgroup_index_in_threadgroup);
        const int tg_y = int(threadgroup_position_in_grid.y), batch_idx = int(threadgroup_position_in_grid.z);
        const int K = cw_load_i(dims, 0ul), N = cw_load_i(dims, 1ul), seqT = cw_load_i(dims, 2ul);
        const ulong k_u = ulong(K), n_u = ulong(N);
        const ulong x_batch_base = ulong(batch_idx) * ulong(seqT) * k_u;
        const ulong out_batch_base = ulong(batch_idx) * ulong(seqT) * n_u;
        const int qid = lane / 4, sm = (qid & 4) + ((lane / 2) % 4), sn = (qid & 2) * 2 + (lane % 2) * 2;
        """

    static let gateUpTail = """
        for (int i = 0; i < RB; ++i) {
            const int row = rbase + 8 * i + sm;
            if (row < N) {
                const float gb = (HAS_GATE_BIAS != 0) ? cw_load_f(gate_bias, ulong(row)) : 0.0f;
                const float ub = (HAS_UP_BIAS != 0) ? cw_load_f(up_bias, ulong(row)) : 0.0f;
                for (int t = 0; t < TB; ++t) {
                    const int tok0 = 8 * t + sn;
                    if (tok0 < seqT) { act[out_batch_base + ulong(tok0) * n_u + ulong(row)] = static_cast<T>(cw_activate(em_gate[i][t].thread_elements()[0] + gb, ACT) * (em_up[i][t].thread_elements()[0] + ub)); }
                    if ((tok0 + 1) < seqT) { act[out_batch_base + ulong(tok0 + 1) * n_u + ulong(row)] = static_cast<T>(cw_activate(em_gate[i][t].thread_elements()[1] + gb, ACT) * (em_up[i][t].thread_elements()[1] + ub)); }
                }
            }
        }
        """

    static let gateUpDenseSource = buildGateUpSource(quantized: false)
    static let gateUpQuantizedSource = buildGateUpSource(quantized: true)
    static let downDenseSource = buildDownSource(quantized: false)
    static let downQuantizedSource = buildDownSource(quantized: true)
}

extension CopyWideVerifyMSL {
    private static let downReduceAndStore = """
        threadgroup float red[(SG / CS) * (CS > 1 ? CS - 1 : 1) * RB * TB * 64];
        if (CS > 1 && cp > 0) {
            for (int i = 0; i < RB; ++i) {
                for (int t = 0; t < TB; ++t) {
                    const float2 d = total[i * TB + t] + part[i * TB + t];
                    const uint at = ((uint(rs * (CS - 1) + (cp - 1)) * uint(RB * TB) + uint(i * TB + t)) * 64u) + uint(sm * 8 + sn);
                    red[at] = d.x; red[at + 1u] = d.y;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live && cp == 0) {
            for (int i = 0; i < RB; ++i) {
                const int row = rbase + 8 * i + sm;
                if (row < N) {
                    const float bv = (HAS_BIAS != 0) ? cw_load_f(bias, ulong(row)) : 0.0f;
                    for (int t = 0; t < TB; ++t) {
                        float2 d = total[i * TB + t] + part[i * TB + t];
                        if (CS > 1) {
                            for (int c = 1; c < CS; ++c) {
                                const uint at = ((uint(rs * (CS - 1) + (c - 1)) * uint(RB * TB) + uint(i * TB + t)) * 64u) + uint(sm * 8 + sn);
                                d += float2(red[at], red[at + 1u]);
                            }
                        }
                        const int tok0 = 8 * t + sn;
                        if (tok0 < seqT) { out[out_batch_base + ulong(tok0) * n_u + ulong(row)] = static_cast<T>(d.x + bv); }
                        if ((tok0 + 1) < seqT) { out[out_batch_base + ulong(tok0 + 1) * n_u + ulong(row)] = static_cast<T>(d.y + bv); }
                    }
                }
            }
        }
        """

    private static func buildGateUpSource(quantized: Bool) -> String {
        let qDecls = quantized ? "constexpr int PACK = 32 / B;\nconst ulong kg_u = ulong(K / G);\nconst ulong kw_u = ulong(K / PACK);" : ""
        let wLoad = quantized ? """
            float2 gp = float2(0.0f), up_p = float2(0.0f);
            if (row_ok && kg_w < K) {
                gp = cw_dequant_pair(gate_w, gate_scales, gate_biases, ulong(row), kw_u, kg_u, kg_w, B, G);
                up_p = cw_dequant_pair(up_w, up_scales, up_biases, ulong(row), kw_u, kg_u, kg_w, B, G);
            }
            """ : """
            const ulong w_off = ulong(row) * k_u + ulong(kg_w);
            const float2 gp = float2((row_ok && kg_w < K) ? cw_load_f(gate_w, w_off) : 0.0f, (row_ok && (kg_w + 1) < K) ? cw_load_f(gate_w, w_off + 1ul) : 0.0f);
            const float2 up_p = float2((row_ok && kg_w < K) ? cw_load_f(up_w, w_off) : 0.0f, (row_ok && (kg_w + 1) < K) ? cw_load_f(up_w, w_off + 1ul) : 0.0f);
            """
        return """
            constexpr int THREADS = SG * 32, SEQ_SLOTS = 8 * TB, TILE_STRIDE = 33;
            \(commonSetup)
            \(qDecls)
            const int tid = sg * 32 + lane, rbase = (tg_y * (SG / CS) + sg) * (8 * RB);
            simdgroup_float8x8 em_gate[RB][TB], em_up[RB][TB];
            for (int i = 0; i < RB; ++i) { for (int t = 0; t < TB; ++t) { em_gate[i][t] = simdgroup_float8x8(0.0f); em_up[i][t] = simdgroup_float8x8(0.0f); } }
            threadgroup float x_tile[SEQ_SLOTS * TILE_STRIDE];
            for (int k_base = 0; k_base < K; k_base += 32) {
                for (int idx = tid; idx < SEQ_SLOTS * 32; idx += THREADS) {
                    const int tok = idx >> 5, k_loc = idx & 31, kg = k_base + k_loc;
                    x_tile[tok * TILE_STRIDE + k_loc] = (tok < seqT && kg < K) ? cw_load_f(x, x_batch_base + ulong(tok) * k_u + ulong(kg)) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int j = 0; j < 4; ++j) {
                    const int k_tile_off = 8 * j, kg_w = k_base + k_tile_off + sn;
                    simdgroup_float8x8 xm[TB];
                    for (int t = 0; t < TB; ++t) {
                        const int tok0 = 8 * t + sn;
                        xm[t].thread_elements()[0] = x_tile[tok0 * TILE_STRIDE + k_tile_off + sm];
                        xm[t].thread_elements()[1] = x_tile[(tok0 + 1) * TILE_STRIDE + k_tile_off + sm];
                    }
                    for (int i = 0; i < RB; ++i) {
                        const int row = rbase + 8 * i + sm;
                        const bool row_ok = (row < N);
                        \(wLoad)
                        simdgroup_float8x8 am_g, am_u;
                        am_g.thread_elements()[0] = gp.x; am_g.thread_elements()[1] = gp.y;
                        am_u.thread_elements()[0] = up_p.x; am_u.thread_elements()[1] = up_p.y;
                        for (int t = 0; t < TB; ++t) {
                            simdgroup_multiply_accumulate(em_gate[i][t], am_g, xm[t], em_gate[i][t]);
                            simdgroup_multiply_accumulate(em_up[i][t], am_u, xm[t], em_up[i][t]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            \(gateUpTail)
            """
    }

    private static func buildDownSource(quantized: Bool) -> String {
        let qDecls = quantized ? "constexpr int PACK = 32 / B;\nconst ulong kg_u = ulong(K / G);\nconst ulong kw_u = ulong(K / PACK);" : ""
        let wLoad = quantized ? "const float2 wp = (row < N) ? cw_dequant_pair(w, scales, biases, ulong(row), kw_u, kg_u, k_w, B, G) : float2(0.0f);" : """
            float2 wp = float2(0.0f);
            if (row < N) { const ulong w_off = ulong(row) * k_u + ulong(k_w); wp = float2(cw_load_f(w, w_off), cw_load_f(w, w_off + 1ul)); }
            """
        return """
            constexpr int FOLD = 8;
            \(commonSetup)
            \(qDecls)
            const int cp = sg % CS, rs = sg / CS, steps = (K / 32) / CS, rbase = (tg_y * (SG / CS) + rs) * (8 * RB);
            const bool live = (rbase < N);
            float2 part[RB * TB], total[RB * TB];
            for (int idx = 0; idx < RB * TB; ++idx) { part[idx] = float2(0.0f); total[idx] = float2(0.0f); }
            if (live) {
                const int s_start = cp * steps, s_end = s_start + steps;
                for (int s = s_start; s < s_end; ++s) {
                    simdgroup_float8x8 em[RB][TB];
                    for (int i = 0; i < RB; ++i) { for (int t = 0; t < TB; ++t) { em[i][t] = simdgroup_float8x8(0.0f); } }
                    for (int j = 0; j < 4; ++j) {
                        const int k_x = 32 * s + 8 * j + sm, k_w = 32 * s + 8 * j + sn;
                        simdgroup_float8x8 xm[TB];
                        for (int t = 0; t < TB; ++t) {
                            const int tok0 = 8 * t + sn;
                            xm[t].thread_elements()[0] = (tok0 < seqT) ? cw_load_f(x, x_batch_base + ulong(tok0) * k_u + ulong(k_x)) : 0.0f;
                            xm[t].thread_elements()[1] = ((tok0 + 1) < seqT) ? cw_load_f(x, x_batch_base + ulong(tok0 + 1) * k_u + ulong(k_x)) : 0.0f;
                        }
                        for (int i = 0; i < RB; ++i) {
                            const int row = rbase + 8 * i + sm;
                            \(wLoad)
                            simdgroup_float8x8 am;
                            am.thread_elements()[0] = wp.x; am.thread_elements()[1] = wp.y;
                            for (int t = 0; t < TB; ++t) { simdgroup_multiply_accumulate(em[i][t], am, xm[t], em[i][t]); }
                        }
                    }
                    for (int i = 0; i < RB; ++i) { for (int t = 0; t < TB; ++t) { part[i * TB + t] += float2(em[i][t].thread_elements()[0], em[i][t].thread_elements()[1]); } }
                    if (((s - s_start) & (FOLD - 1)) == (FOLD - 1)) { for (int idx = 0; idx < RB * TB; ++idx) { total[idx] += part[idx]; part[idx] = float2(0.0f); } }
                }
            }
            \(downReduceAndStore)
            """
    }
}
