import Foundation
import MLX

public struct UzuNormLayout: Sendable {
    public let residualAdd: Bool
    public let mixtureSize: Int
    public let hadamardSize: Int

    public init(residualAdd: Bool = false, mixtureSize: Int = 1, hadamardSize: Int = 0) {
        self.residualAdd = residualAdd
        self.mixtureSize = mixtureSize
        self.hadamardSize = hadamardSize
    }
}

public struct UzuNormConfig: Sendable {
    public let epsilon: Float
    public let scaleOffset: Float
    public let subtractMean: Bool
    public let fullLayer: Bool
    public let layout: UzuNormLayout
    public let useMetal: Bool

    public var residualAdd: Bool { layout.residualAdd }
    public var mixtureSize: Int { layout.mixtureSize }
    public var hadamardSize: Int { layout.hadamardSize }

    public init(
        epsilon: Float = 1e-5,
        scaleOffset: Float = 0.0,
        subtractMean: Bool = false,
        fullLayer: Bool = true,
        layout: UzuNormLayout = UzuNormLayout(),
        useMetal: Bool = true
    ) {
        self.epsilon = epsilon
        self.scaleOffset = scaleOffset
        self.subtractMean = subtractMean
        self.fullLayer = fullLayer
        self.layout = layout
        self.useMetal = useMetal
    }
}

public struct UzuNormOutput {
    public let normalized: MLXArray
    public let shortcut: MLXArray?

    public init(normalized: MLXArray, shortcut: MLXArray?) {
        self.normalized = normalized
        self.shortcut = shortcut
    }
}

public struct UzuLogitTransformConfig: Sendable {
    public let scale: Float
    public let softCap: Float?
    public let biasAfterScale: Bool
    public let useMetal: Bool

    public init(
        scale: Float = 1.0,
        softCap: Float? = nil,
        biasAfterScale: Bool = false,
        useMetal: Bool = true
    ) {
        self.scale = scale
        self.softCap = softCap
        self.biasAfterScale = biasAfterScale
        self.useMetal = useMetal
    }
}

public enum UzuFusedNormLogitKernel {
    public static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    private static let normKernel = MLXFast.metalKernel(
        name: "uzu_fused_normalization",
        inputNames: ["input", "scales", "biases", "shortcut", "hadamard_factors", "params", "dims"],
        outputNames: ["output", "shortcut_out"],
        source: UzuFusedNormLogitMSL.normSource,
        header: UzuFusedNormLogitMSL.header,
        ensureRowContiguous: true
    )

    private static let addBiasKernel = MLXFast.metalKernel(
        name: "uzu_tensor_add_bias",
        inputNames: ["input", "bias", "dims"],
        outputNames: ["output"],
        source: UzuFusedNormLogitMSL.addBiasSource,
        header: UzuFusedNormLogitMSL.header,
        ensureRowContiguous: true
    )

    private static let addScaleKernel = MLXFast.metalKernel(
        name: "uzu_tensor_add_scale",
        inputNames: ["input", "bias", "params", "dims"],
        outputNames: ["output"],
        source: UzuFusedNormLogitMSL.addScaleSource,
        header: UzuFusedNormLogitMSL.header,
        ensureRowContiguous: true
    )

    private static let logitTransformKernel = MLXFast.metalKernel(
        name: "uzu_logit_transform",
        inputNames: ["logits", "bias", "params", "dims"],
        outputNames: ["output"],
        source: UzuFusedNormLogitMSL.logitTransformSource,
        header: UzuFusedNormLogitMSL.header,
        ensureRowContiguous: true
    )

    public static func norm(
        _ input: MLXArray,
        scales: MLXArray? = nil,
        biases: MLXArray? = nil,
        shortcut: MLXArray? = nil,
        hadamardFactors: MLXArray? = nil,
        config: UzuNormConfig = UzuNormConfig()
    ) -> UzuNormOutput {
        guard let meta = validateNorm(
            input: input, scales: scales, biases: biases,
            shortcut: shortcut, hadamardFactors: hadamardFactors, config: config
        ) else {
            return referenceNorm(
                input, scales: scales, biases: biases,
                shortcut: shortcut, hadamardFactors: hadamardFactors, config: config
            )
        }
        let dummyT = MLXArray.zeros([1], dtype: input.dtype)
        let dummyH = MLXArray.zeros([1], dtype: hadamardFactors?.dtype ?? .int32)
        let params = MLXArray([config.epsilon, config.scaleOffset, 0, 0, 0, 0, 0, 0])
        let dims = MLXArray([Int32(meta.rows), Int32(meta.cols), Int32(config.mixtureSize), 0, 0, 0, 0, 0])
        let shortcutOutShape = shortcut != nil ? [meta.rows, meta.cols] : [1]
        let outputs = normKernel(
            [
                input.reshaped(meta.rows, meta.cols),
                scales?.reshaped(config.mixtureSize, meta.cols) ?? dummyT,
                biases?.reshaped(config.mixtureSize, meta.cols) ?? dummyT,
                shortcut?.reshaped(meta.rows, meta.cols) ?? dummyT,
                hadamardFactors ?? dummyH,
                params,
                dims,
            ],
            template: [
                ("T", input.dtype),
                ("HAS_SCALES", scales != nil),
                ("HAS_BIASES", biases != nil),
                ("HAS_SHORTCUT", shortcut != nil),
                ("RESIDUAL_ADD", config.residualAdd),
                ("SUBTRACT_MEAN", config.subtractMean),
                ("FULL_LAYER", config.fullLayer),
                ("HADAMARD_SIZE", config.hadamardSize),
            ],
            grid: (256, meta.rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[meta.rows, meta.cols], shortcutOutShape],
            outputDTypes: [input.dtype, input.dtype]
        )
        let finalNorm = outputs[0].reshaped(input.shape)
        let finalShortcut = shortcut != nil ? outputs[1].reshaped(input.shape) : nil
        return UzuNormOutput(normalized: finalNorm, shortcut: finalShortcut)
    }
}

extension UzuFusedNormLogitKernel {
    public static func addBias(_ input: MLXArray, bias: MLXArray, useMetal: Bool = true) -> MLXArray {
        guard useMetal,
              Device.defaultDevice() == .gpu,
              input.ndim >= 1, input.size > 0,
              bias.ndim == 1, bias.dim(0) == input.dim(-1),
              supportedDTypes.contains(input.dtype),
              supportedDTypes.contains(bias.dtype),
              input.size <= Int(Int32.max)
        else {
            return referenceAddBias(input, bias: bias)
        }
        let cols = input.dim(-1)
        let rows = input.size / cols
        let total = rows * cols
        let tgX = min(256, max(1, total))
        let gridX = ((total + tgX - 1) / tgX) * tgX
        let dims = MLXArray([Int32(rows), Int32(cols), 0, 0, 0, 0, 0, 0])
        let out = addBiasKernel(
            [input.reshaped(rows, cols), bias, dims],
            template: [("T", input.dtype)],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, cols]],
            outputDTypes: [input.dtype]
        )[0]
        return out.reshaped(input.shape)
    }

    public static func addBiasAndScale(
        _ input: MLXArray,
        bias: MLXArray? = nil,
        scale: Float,
        useMetal: Bool = true
    ) -> MLXArray {
        guard useMetal,
              Device.defaultDevice() == .gpu,
              input.ndim >= 1, input.size > 0,
              supportedDTypes.contains(input.dtype),
              bias.map({ $0.ndim == 1 && $0.dim(0) == input.dim(-1) && supportedDTypes.contains($0.dtype) }) ?? true,
              input.size <= Int(Int32.max)
        else {
            return referenceAddBiasAndScale(input, bias: bias, scale: scale)
        }
        let cols = input.dim(-1)
        let rows = input.size / cols
        let total = rows * cols
        let tgX = min(256, max(1, total))
        let gridX = ((total + tgX - 1) / tgX) * tgX
        let dummyBias = MLXArray.zeros([1], dtype: input.dtype)
        let params = MLXArray([scale, 0, 0, 0, 0, 0, 0, 0])
        let dims = MLXArray([Int32(rows), Int32(cols), 0, 0, 0, 0, 0, 0])
        let out = addScaleKernel(
            [input.reshaped(rows, cols), bias ?? dummyBias, params, dims],
            template: [("T", input.dtype), ("HAS_BIAS", bias != nil)],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, cols]],
            outputDTypes: [input.dtype]
        )[0]
        return out.reshaped(input.shape)
    }

    public static func transformLogits(
        _ logits: MLXArray,
        bias: MLXArray? = nil,
        config: UzuLogitTransformConfig = UzuLogitTransformConfig()
    ) -> MLXArray {
        let validSoftCap = config.softCap.map { $0.isFinite && $0 > 0 } ?? true
        guard config.useMetal,
              Device.defaultDevice() == .gpu,
              logits.ndim >= 1, logits.size > 0,
              validSoftCap,
              supportedDTypes.contains(logits.dtype),
              bias.map({ $0.ndim == 1 && $0.dim(0) == logits.dim(-1) && supportedDTypes.contains($0.dtype) }) ?? true,
              logits.size <= Int(Int32.max)
        else {
            return referenceTransformLogits(logits, bias: bias, config: config)
        }
        let cols = logits.dim(-1)
        let rows = logits.size / cols
        let total = rows * cols
        let tgX = min(256, max(1, total))
        let gridX = ((total + tgX - 1) / tgX) * tgX
        let hasSoftCap = config.softCap != nil
        let dummyBias = MLXArray.zeros([1], dtype: logits.dtype)
        let params = MLXArray([config.scale, config.softCap ?? 1.0, 0, 0, 0, 0, 0, 0])
        let dims = MLXArray([Int32(rows), Int32(cols), 0, 0, 0, 0, 0, 0])
        let out = logitTransformKernel(
            [logits.reshaped(rows, cols), bias ?? dummyBias, params, dims],
            template: [
                ("T", logits.dtype),
                ("HAS_BIAS", bias != nil),
                ("BIAS_AFTER_SCALE", config.biasAfterScale),
                ("HAS_SOFT_CAP", hasSoftCap),
            ],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, cols]],
            outputDTypes: [logits.dtype]
        )[0]
        return out.reshaped(logits.shape)
    }
}
