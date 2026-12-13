import BasaltCore
import Foundation
import MLX

public struct CHALICEMLXResult {
    public let reconstructedWeight: MLXArray
    public let bias: MLXArray?
    public let meanMSE: Double
    public let blockCount: Int

    public init(reconstructedWeight: MLXArray, bias: MLXArray?, meanMSE: Double, blockCount: Int) {
        self.reconstructedWeight = reconstructedWeight
        self.bias = bias
        self.meanMSE = meanMSE
        self.blockCount = blockCount
    }
}

public enum CHALICEQuantizerMLX {
    public static func applyGreedyHadamard(_ input: MLXArray, signs: [Float]) -> MLXArray {
        let dim = input.dim(-1)
        guard dim == signs.count, dim.nonzeroBitCount == 1 else { return input }
        let origShape = input.shape
        let origDType = input.dtype
        let flatRows = max(1, input.size / dim)
        let f32 = input.asType(.float32).reshaped([flatRows, dim])
        eval(f32)
        let raw = f32.asArray(Float.self)
        var out = Array(repeating: Float(0), count: raw.count)
        for r in 0 ..< flatRows {
            let base = r * dim
            var signed = Array(repeating: Float(0), count: dim)
            for c in 0 ..< dim {
                signed[c] = raw[base + c] * signs[c]
            }
            let transformed = CHALICEQuantizerCore.walshHadamardTransform(signed)
            for c in 0 ..< dim {
                out[base + c] = transformed[c]
            }
        }
        return MLXArray(out, origShape).asType(origDType)
    }

    public static func quantizeWeight(
        _ weight: MLXArray,
        bias: MLXArray? = nil,
        scale: Float = 1.0,
        config: CHALICEBlockConfig = CHALICEBlockConfig()
    ) -> CHALICEMLXResult {
        let origShape = weight.shape
        let origDType = weight.dtype
        let f32 = (scale == 1.0 ? weight : weight * scale).asType(.float32).reshaped([-1])
        eval(f32)
        let flat = f32.asArray(Float.self)
        let groupSize = config.groupSize
        var recon: [Float] = []
        recon.reserveCapacity(flat.count)
        var mseSum = 0.0
        var blocks = 0
        var start = 0
        while start < flat.count {
            let end = min(flat.count, start + groupSize)
            let slice = Array(flat[start ..< end])
            let quantized = CHALICEQuantizerCore.quantizeBlockCoupled(slice, config: config)
            recon.append(contentsOf: CHALICEQuantizerCore.dequantizeBlock(quantized))
            mseSum += quantized.mseError
            blocks += 1
            start = end
        }
        let invScale = scale != 0 ? (1.0 / scale) : 1.0
        let restored = scale == 1.0 ? recon : recon.map { $0 * invScale }
        let outWeight = MLXArray(restored, origShape).asType(origDType)
        let meanMSE = blocks > 0 ? mseSum / Double(blocks) : 0.0
        return CHALICEMLXResult(
            reconstructedWeight: outWeight,
            bias: bias,
            meanMSE: meanMSE,
            blockCount: blocks
        )
    }
}

public struct OADsMLXResult {
    public let regularizedWeights: MLXArray
    public let clampedDirectionCount: Int
    public let fisherBefore: Double
    public let fisherAfter: Double

    public init(
        regularizedWeights: MLXArray,
        clampedDirectionCount: Int,
        fisherBefore: Double,
        fisherAfter: Double
    ) {
        self.regularizedWeights = regularizedWeights
        self.clampedDirectionCount = clampedDirectionCount
        self.fisherBefore = fisherBefore
        self.fisherAfter = fisherAfter
    }
}

public enum OADsRegularizerMLX {
    public static func regularize(
        pretrained: MLXArray,
        fineTuned: MLXArray,
        anchorDirections: MLXArray,
        config: OADsConfig = OADsConfig()
    ) -> OADsMLXResult {
        guard pretrained.ndim == 2,
              fineTuned.shape == pretrained.shape,
              anchorDirections.ndim == 2,
              anchorDirections.dim(1) == pretrained.dim(1)
        else {
            return OADsMLXResult(
                regularizedWeights: fineTuned,
                clampedDirectionCount: 0,
                fisherBefore: 0,
                fisherAfter: 0
            )
        }
        let rows = pretrained.dim(0)
        let cols = pretrained.dim(1)
        let origDType = pretrained.dtype
        let w0 = toMatrix(pretrained, rows: rows, cols: cols)
        let w1 = toMatrix(fineTuned, rows: rows, cols: cols)
        let anchors = toMatrix(anchorDirections, rows: anchorDirections.dim(0), cols: cols)
        let result = OADsRegularizerCore.regularize(
            pretrained: w0,
            fineTuned: w1,
            anchorDirections: anchors,
            config: config
        )
        let flat = result.regularizedWeights.flatMap { $0.map(Float.init) }
        return OADsMLXResult(
            regularizedWeights: MLXArray(flat, [rows, cols]).asType(origDType),
            clampedDirectionCount: result.clampedDirectionCount,
            fisherBefore: result.fisherBefore,
            fisherAfter: result.fisherAfter
        )
    }

    private static func toMatrix(_ array: MLXArray, rows: Int, cols: Int) -> [[Double]] {
        let f32 = array.asType(.float32).reshaped([-1])
        eval(f32)
        let flat = f32.asArray(Float.self)
        var out: [[Double]] = []
        out.reserveCapacity(rows)
        for r in 0 ..< rows {
            let base = r * cols
            var row: [Double] = []
            row.reserveCapacity(cols)
            for c in 0 ..< cols {
                row.append(Double(flat[base + c]))
            }
            out.append(row)
        }
        return out
    }
}
