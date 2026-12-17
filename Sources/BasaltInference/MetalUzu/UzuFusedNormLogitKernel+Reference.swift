import Foundation
import MLX

extension UzuFusedNormLogitKernel {
    static func validateNorm(
        input: MLXArray,
        scales: MLXArray?,
        biases: MLXArray?,
        shortcut: MLXArray?,
        hadamardFactors: MLXArray?,
        config: UzuNormConfig
    ) -> (rows: Int, cols: Int)? {
        guard config.useMetal,
              Device.defaultDevice() == .gpu,
              input.ndim >= 1, input.size > 0,
              supportedDTypes.contains(input.dtype),
              config.epsilon.isFinite, config.epsilon >= 0,
              config.mixtureSize >= 1
        else { return nil }
        let cols = input.dim(-1)
        let rows = input.size / cols
        guard cols > 0, rows > 0, rows.isMultiple(of: config.mixtureSize) || config.mixtureSize == 1 else {
            return nil
        }
        guard checkAffine(scales, cols: cols, mixtureSize: config.mixtureSize),
              checkAffine(biases, cols: cols, mixtureSize: config.mixtureSize)
        else { return nil }
        if let shortcut {
            guard shortcut.shape == input.shape, shortcut.dtype == input.dtype else { return nil }
        }
        if config.hadamardSize != 0 {
            guard [32, 64, 128].contains(config.hadamardSize),
                  cols.isMultiple(of: config.hadamardSize),
                  let factors = hadamardFactors,
                  factors.ndim == 1, factors.dim(0) == cols,
                  factors.dtype == .int32 || supportedDTypes.contains(factors.dtype)
            else { return nil }
        }
        return (rows, cols)
    }

    private static func checkAffine(_ tensor: MLXArray?, cols: Int, mixtureSize: Int) -> Bool {
        guard let tensor else { return true }
        guard supportedDTypes.contains(tensor.dtype) else { return false }
        if mixtureSize == 1 && tensor.ndim == 1 {
            return tensor.dim(0) == cols
        }
        return tensor.ndim == 2 && tensor.dim(0) == mixtureSize && tensor.dim(1) == cols
    }

    public static func referenceNorm(
        _ input: MLXArray,
        scales: MLXArray? = nil,
        biases: MLXArray? = nil,
        shortcut: MLXArray? = nil,
        hadamardFactors: MLXArray? = nil,
        config: UzuNormConfig = UzuNormConfig()
    ) -> UzuNormOutput {
        let cols = input.dim(-1), rows = input.size / cols
        let x2D = input.reshaped(rows, cols).asType(.float32)
        let shortcutOut: MLXArray?
        let working: MLXArray
        if let shortcut {
            let s2D = shortcut.reshaped(rows, cols).asType(.float32)
            let updated = config.residualAdd ? (x2D + s2D) : x2D
            working = updated
            shortcutOut = updated.asType(input.dtype).reshaped(input.shape)
        } else {
            working = x2D
            shortcutOut = nil
        }
        let meanVal = config.subtractMean ? mean(working, axis: -1, keepDims: true) : MLXArray(Float(0))
        let centered = working - meanVal
        let varVal = maximum(mean(centered * centered, axis: -1, keepDims: true), MLXArray(Float(0)))
        var normalized = centered * rsqrt(varVal + config.epsilon)
        if let scales {
            let sc = broadcastAffine(scales, rows: rows, cols: cols, mixtureSize: config.mixtureSize) + config.scaleOffset
            if config.fullLayer {
                normalized = normalized * sc
            } else {
                normalized = (normalized.asType(input.dtype) * sc.asType(input.dtype)).asType(.float32)
            }
        }
        if config.hadamardSize == 0 {
            normalized = normalized.asType(input.dtype).asType(.float32)
        }
        if let biases {
            normalized = normalized + broadcastAffine(biases, rows: rows, cols: cols, mixtureSize: config.mixtureSize)
        }
        if config.hadamardSize != 0, let hadamardFactors {
            let factored = normalized * hadamardFactors.asType(.float32).reshaped(1, cols)
            normalized = referenceHadamard(factored, blockSize: config.hadamardSize)
        }
        return UzuNormOutput(normalized: normalized.asType(input.dtype).reshaped(input.shape), shortcut: shortcutOut)
    }

    private static func broadcastAffine(_ tensor: MLXArray, rows: Int, cols: Int, mixtureSize: Int) -> MLXArray {
        let f = tensor.asType(.float32)
        if mixtureSize == 1 || tensor.ndim == 1 {
            return f.reshaped(1, cols)
        }
        let repeats = (rows + mixtureSize - 1) / mixtureSize
        let tiled = concatenated([MLXArray](repeating: f, count: repeats), axis: 0)
        return tiled[0 ..< rows, 0...]
    }
}

extension UzuFusedNormLogitKernel {
    static func referenceHadamard(_ input: MLXArray, blockSize: Int) -> MLXArray {
        let rows = input.dim(0), cols = input.dim(1)
        let blocks = cols / blockSize
        var h = input.reshaped(rows * blocks, blockSize)
        var stride = 1
        while stride < blockSize {
            let pairs = h.reshaped(rows * blocks, blockSize / (2 * stride), 2, stride)
            let a = pairs[0..., 0..., 0, 0...]
            let b = pairs[0..., 0..., 1, 0...]
            let even = a + b
            let odd = a - b
            h = stacked([even, odd], axis: 2).reshaped(rows * blocks, blockSize)
            stride *= 2
        }
        return (h / sqrt(Float(blockSize))).reshaped(rows, cols)
    }

    public static func referenceAddBias(_ input: MLXArray, bias: MLXArray) -> MLXArray {
        (input.asType(.float32) + bias.asType(.float32)).asType(input.dtype)
    }

    public static func referenceAddBiasAndScale(_ input: MLXArray, bias: MLXArray? = nil, scale: Float) -> MLXArray {
        let sum = bias.map { input.asType(.float32) + $0.asType(.float32) } ?? input.asType(.float32)
        return (sum * scale).asType(input.dtype)
    }

    public static func referenceTransformLogits(
        _ logits: MLXArray,
        bias: MLXArray? = nil,
        config: UzuLogitTransformConfig = UzuLogitTransformConfig()
    ) -> MLXArray {
        var val = logits.asType(.float32)
        if let bias, !config.biasAfterScale {
            val = val + bias.asType(.float32)
        }
        val = val * config.scale
        if let bias, config.biasAfterScale {
            val = val + bias.asType(.float32)
        }
        if let cap = config.softCap, cap > 0 {
            val = cap * tanh(val / cap)
        }
        return val.asType(logits.dtype)
    }
}
