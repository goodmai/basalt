import Foundation

public enum CHALICEFormat: Sendable, Equatable {
    case mxfp4E8M0
    case nvfp4E4M3
}

public struct CHALICEBlockConfig: Sendable, Equatable {
    public let format: CHALICEFormat
    public let groupSize: Int
    public let maxSweepIterations: Int
    public let candidateRadius: Int

    public init(
        format: CHALICEFormat = .nvfp4E4M3,
        groupSize: Int = 16,
        maxSweepIterations: Int = 4,
        candidateRadius: Int = 2
    ) {
        self.format = format
        self.groupSize = max(1, groupSize)
        self.maxSweepIterations = max(1, min(maxSweepIterations, 16))
        self.candidateRadius = max(1, min(candidateRadius, 4))
    }
}

public struct CHALICEQuantizedBlock: Sendable, Equatable {
    public let codes: [UInt8]
    public let storedScale: Float
    public let globalScale: Float
    public let mseError: Double

    public init(codes: [UInt8], storedScale: Float, globalScale: Float, mseError: Double) {
        self.codes = codes
        self.storedScale = storedScale
        self.globalScale = globalScale
        self.mseError = mseError
    }
}

public enum CHALICEQuantizerCore {
    public static let e2m1Values: [Float] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    ]

    public static func quantizeE2M1Code(_ value: Float) -> UInt8 {
        guard value.isFinite else { return 0 }
        let signBit: UInt8 = value < 0 ? 8 : 0
        let mag = abs(value)
        let index: UInt8
        if mag <= 0.25 {
            index = 0
        } else if mag < 0.75 {
            index = 1
        } else if mag <= 1.25 {
            index = 2
        } else if mag < 1.75 {
            index = 3
        } else if mag <= 2.5 {
            index = 4
        } else if mag < 3.5 {
            index = 5
        } else if mag <= 5.0 {
            index = 6
        } else {
            index = 7
        }
        return signBit | index
    }

    public static func decodeE2M1Code(_ code: UInt8) -> Float {
        e2m1Values[Int(code & 0x0F)]
    }

    public static func quantizeScale(_ rawScale: Float, format: CHALICEFormat) -> Float {
        let clamped = max(rawScale.isFinite ? rawScale : 1e-6, 1e-6)
        switch format {
        case .mxfp4E8M0:
            let exponent = floor(log2(Double(clamped)))
            return Float(pow(2.0, min(max(exponent, -126.0), 127.0)))
        case .nvfp4E4M3:
            let exponent = floor(log2(Double(clamped)))
            let pow2 = pow(2.0, exponent)
            let mantissa = min(max(round((Double(clamped) / pow2 - 1.0) * 8.0), 0.0), 7.0)
            return Float(pow2 * (1.0 + mantissa / 8.0))
        }
    }

    public static func quantizeBlockCoupled(
        _ values: [Float],
        weights: [Float]? = nil,
        config: CHALICEBlockConfig = CHALICEBlockConfig()
    ) -> CHALICEQuantizedBlock {
        guard !values.isEmpty, validWeights(weights, count: values.count) else {
            return CHALICEQuantizedBlock(codes: [], storedScale: 1, globalScale: 1, mseError: 0)
        }
        let maxAbs = values.reduce(Float(0)) { max($0, $1.isFinite ? abs($1) : 0) }
        guard maxAbs > 0 else {
            return CHALICEQuantizedBlock(
                codes: Array(repeating: 0, count: values.count),
                storedScale: 1,
                globalScale: 1,
                mseError: 0
            )
        }
        let baseScale = quantizeScale(maxAbs / 6.0, format: config.format)
        let candidates = scaleCandidates(around: baseScale, config: config)
        var best = evaluateCandidate(values: values, weights: weights, storedScale: baseScale, format: config.format)
        for _ in 0 ..< config.maxSweepIterations {
            var improved = false
            for candidate in candidates {
                let eval = evaluateCandidate(values: values, weights: weights, storedScale: candidate, format: config.format)
                if eval.mseError + 1e-12 < best.mseError {
                    best = eval
                    improved = true
                }
            }
            if !improved { break }
        }
        return best
    }

    private static func validWeights(_ weights: [Float]?, count: Int) -> Bool {
        guard let weights else { return true }
        return weights.count == count && weights.allSatisfy { $0.isFinite && $0 >= 0 }
    }

    public static func dequantizeBlock(_ block: CHALICEQuantizedBlock) -> [Float] {
        let factor = block.storedScale * block.globalScale
        return block.codes.map { decodeE2M1Code($0) * factor }
    }

    public static func greedyHadamardSigns(calibrationRows: [[Float]]) -> [Float] {
        guard let first = calibrationRows.first, !first.isEmpty else { return [] }
        let dim = first.count
        guard dim.nonzeroBitCount == 1 else { return Array(repeating: 1.0, count: dim) }
        var signs = Array(repeating: Float(1.0), count: dim)
        var currentPeak = maxTransformedPeak(rows: calibrationRows, signs: signs)
        for index in 0 ..< dim {
            signs[index] = -signs[index]
            let candidatePeak = maxTransformedPeak(rows: calibrationRows, signs: signs)
            if candidatePeak < currentPeak {
                currentPeak = candidatePeak
            } else {
                signs[index] = -signs[index]
            }
        }
        return signs
    }

    public static func walshHadamardTransform(_ vector: [Float]) -> [Float] {
        let n = vector.count
        guard n > 1, n.nonzeroBitCount == 1 else { return vector }
        var out = vector
        var step = 1
        while step < n {
            let stride = step * 2
            var start = 0
            while start < n {
                for offset in 0 ..< step {
                    let a = out[start + offset]
                    let b = out[start + offset + step]
                    out[start + offset] = a + b
                    out[start + offset + step] = a - b
                }
                start += stride
            }
            step = stride
        }
        let invSqrt = Float(1.0 / sqrt(Double(n)))
        return out.map { $0 * invSqrt }
    }

    private static func scaleCandidates(around base: Float, config: CHALICEBlockConfig) -> [Float] {
        var result: [Float] = [base]
        let stepFactor: Double = config.format == .mxfp4E8M0 ? 2.0 : 1.125
        for delta in 1 ... config.candidateRadius {
            let up = quantizeScale(Float(Double(base) * pow(stepFactor, Double(delta))), format: config.format)
            let down = quantizeScale(Float(Double(base) / pow(stepFactor, Double(delta))), format: config.format)
            if !result.contains(up) { result.append(up) }
            if !result.contains(down) { result.append(down) }
        }
        return result
    }

    private static func evaluateCandidate(
        values: [Float],
        weights: [Float]?,
        storedScale: Float,
        format: CHALICEFormat
    ) -> CHALICEQuantizedBlock {
        var codes: [UInt8] = []
        codes.reserveCapacity(values.count)
        var dotXQ = 0.0
        var dotQQ = 0.0
        for index in values.indices {
            let x = values[index].isFinite ? values[index] : 0
            let w = Double(weights.map { $0[index] } ?? 1.0)
            let code = quantizeE2M1Code(x / storedScale)
            codes.append(code)
            let q = Double(decodeE2M1Code(code) * storedScale)
            dotXQ += w * Double(x) * q
            dotQQ += w * q * q
        }
        let globalScale: Float
        if format == .nvfp4E4M3, dotQQ > 1e-18 {
            let ratio = dotXQ / dotQQ
            globalScale = ratio.isFinite ? Float(max(ratio, 1e-6)) : 1.0
        } else {
            globalScale = 1.0
        }
        var mse = 0.0
        for index in values.indices {
            let x = Double(values[index].isFinite ? values[index] : 0)
            let w = Double(weights.map { $0[index] } ?? 1.0)
            let recon = Double(decodeE2M1Code(codes[index]) * storedScale * globalScale)
            let diff = x - recon
            mse += w * diff * diff
        }
        return CHALICEQuantizedBlock(
            codes: codes,
            storedScale: storedScale,
            globalScale: globalScale,
            mseError: mse / Double(values.count)
        )
    }

    private static func maxTransformedPeak(rows: [[Float]], signs: [Float]) -> Float {
        var peak: Float = 0
        for row in rows where row.count == signs.count {
            let signed = zip(row, signs).map { ($0.isFinite ? $0 : 0) * $1 }
            let transformed = walshHadamardTransform(signed)
            for value in transformed {
                peak = max(peak, abs(value))
            }
        }
        return peak
    }
}

extension CHALICEQuantizerCore {
    private static let scaleShift = Float.significandBitCount - 3
    private static let firstScale = Int(Float(1e-6).bitPattern >> scaleShift)
    private static let hiFloatGrids = (firstScale ... Int(Float(2).bitPattern >> scaleShift)).map { key in
        scaleCandidates(around: Float(bitPattern: UInt32(key) << scaleShift), config: .init())
    }

    private static func hiFloatScales(around base: Float) -> [Float] {
        let index = Int(base.bitPattern >> scaleShift) - firstScale
        guard hiFloatGrids.indices.contains(index) else { return scaleCandidates(around: base, config: .init()) }
        return hiFloatGrids[index]
    }

    static func hiFloat4Scale(_ values: SIMD16<Float>) -> Float {
        let positive = values.replacing(with: -values, where: values .< 0)
        let raw = Float(Double(positive.max()) / 6)
        guard raw >= 1e-6 else { return raw }
        let base = quantizeScale(raw, format: .nvfp4E4M3)
        var bestError = Double.infinity
        var best = raw
        for scale in hiFloatScales(around: base) {
            let q = e2m1Magnitude(positive / scale) * scale
            var dotXQ = 0.0
            var dotQQ = 0.0
            for lane in 0 ..< 16 {
                let v = Double(q[lane])
                dotXQ += v * Double(positive[lane])
                dotQQ += v * v
            }
            let factor = dotQQ > 1e-18 ? Float(max(dotXQ / dotQQ, 1e-6)) : 1
            let reconstruction = q * factor
            var error = 0.0
            for lane in 0 ..< 16 {
                let diff = Double(positive[lane]) - Double(reconstruction[lane])
                error += diff * diff
            }
            if error / 16 + 1e-12 < bestError {
                bestError = error / 16
                best = scale * factor
            }
        }
        return best
    }

    private static func e2m1Magnitude(_ x: SIMD16<Float>) -> SIMD16<Float> {
        var q = SIMD16<Float>(repeating: 0)
        q.replace(with: 0.5, where: x .> 0.25)
        q.replace(with: 1, where: x .>= 0.75)
        q.replace(with: 1.5, where: x .> 1.25)
        q.replace(with: 2, where: x .>= 1.75)
        q.replace(with: 3, where: x .> 2.5)
        q.replace(with: 4, where: x .>= 3.5)
        q.replace(with: 6, where: x .> 5)
        return q
    }
}
