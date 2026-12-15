import BasaltCore
import Foundation
import MLX

package struct LAMQNestedQuantConfig: Sendable, Equatable {
    package var topBits: Int
    package var rates: [Int]
    package var rateWeights: [Double]
    package var alpha: Double
    package var rhtSeed: UInt64?
    package var rhtBlock: Int?
    package var damp: Double = 0.01

    package init(
        topBits: Int = 4,
        rates: [Int] = LAMQNestedMultiRateWeights.defaultRates,
        rateWeights: [Double] = LAMQNestedMultiRateWeights.defaultRateWeights,
        alpha: Double = LAMQNestedMultiRateWeights.defaultAlpha,
        rhtSeed: UInt64? = nil,
        rhtBlock: Int? = nil
    ) {
        self.topBits = topBits
        self.rates = rates
        self.rateWeights = rateWeights
        self.alpha = alpha
        self.rhtSeed = rhtSeed
        self.rhtBlock = rhtBlock
    }
}

package struct LAMQNestedPackedWeight {
    package let bitPlanes: MLXArray
    package let scales: MLXArray
    package let columns: Int
    package let topBits: Int
    package let alpha: Double
    package let rhtSeed: UInt64?
    package let rhtBlock: Int
    package let bias: MLXArray?

    package init(
        bitPlanes: MLXArray,
        scales: MLXArray,
        columns: Int,
        bias: MLXArray? = nil,
        config: LAMQNestedQuantConfig = .init()
    ) {
        self.bitPlanes = bitPlanes
        self.scales = scales
        self.columns = columns
        self.topBits = config.topBits
        self.alpha = config.alpha
        self.rhtSeed = config.rhtSeed
        self.rhtBlock = config.rhtBlock ?? LAMQNestedMultiRateWeights.bestRHTBlock(for: columns)
        self.bias = bias
    }

    package func sliceTopPlanes(bits: Int) throws(BasaltError) -> MLXArray {
        guard bits >= 1 && bits <= topBits else {
            throw .invalidRequestStructure(details: "nested: bits \(bits) must be in 1...\(topBits)")
        }
        guard bitPlanes.ndim >= 3, bitPlanes.dim(-2) == topBits else {
            throw .invalidRequestStructure(details: "nested: invalid bit-plane tensor shape \(bitPlanes.shape)")
        }
        return bitPlanes[.ellipsis, 0 ..< bits, 0...]
    }

    package func readTop(bits: Int) throws(BasaltError) -> MLXArray {
        try LAMQNestedMultiRateWeights.unpackTopPlanes(
            bitPlanes, bits: bits, columns: columns, topBits: topBits)
    }

    package func dequantizeRotated(bits: Int = 4) throws(BasaltError) -> MLXArray {
        let idx = try readTop(bits: bits)
        let bytesPerRow = (columns + 7) / 8
        let flatRows = max(1, bitPlanes.size / (topBits * bytesPerRow))
        guard scales.size == flatRows else {
            throw .invalidRequestStructure(details: "nested: scales size \(scales.size) does not match rows \(flatRows)")
        }
        let levelFloats = LAMQNestedMultiRateWeights.companderLevels(bits: bits, alpha: alpha).map(Float.init)
        let levels = MLXArray(levelFloats, [1 << bits])
        let leadShape = Array(bitPlanes.shape.dropLast(2))
        let zHat = levels.take(idx.asType(.int32).reshaped([-1])).reshaped(leadShape + [columns])
        return zHat * scales.asType(.float32).reshaped(leadShape + [1])
    }

    package func dequantize(bits: Int = 4, dtype: DType = .float32) throws(BasaltError) -> MLXArray {
        if Device.defaultDevice() == .gpu && dtype == .float64 {
            return try runOnCPU { try dequantize(bits: bits, dtype: dtype) }
        }
        let rotated = try dequantizeRotated(bits: bits)
        guard let seed = rhtSeed else {
            return rotated.asType(dtype)
        }
        let signs = LAMQCodebooks.rhtSigns(length: columns, seed: seed)
        let dense = MACaQFusedKernels.blockHadamard(
            rotated, scaleVector: signs, blockSize: rhtBlock, isInverse: true)
        return dense.asType(dtype)
    }

    package func linearForward(x: MLXArray, bits: Int = 4) throws(BasaltError) -> MLXArray {
        if Device.defaultDevice() == .gpu && (x.dtype == .float64 || bias?.dtype == .float64) {
            return try runOnCPU { try linearForward(x: x, bits: bits) }
        }
        guard bitPlanes.ndim == 3, x.ndim >= 1, x.dim(-1) == columns else {
            throw .invalidRequestStructure(details: "nested: linearForward shape mismatch for x \(x.shape) and columns \(columns)")
        }
        let xf = x.asType(.float32)
        let xRot: MLXArray = if let seed = rhtSeed {
            MACaQFusedKernels.blockHadamard(
                xf,
                scaleVector: LAMQCodebooks.rhtSigns(length: columns, seed: seed),
                blockSize: rhtBlock,
                isInverse: false)
        } else {
            xf
        }
        let wRot = try dequantizeRotated(bits: bits)
        var y = matmul(xRot, wRot.T)
        if let bias {
            y = y + bias.asType(.float32)
        }
        return y.asType(x.dtype)
    }

    private func runOnCPU(_ body: () throws -> MLXArray) throws(BasaltError) -> MLXArray {
        let result = Device.withDefaultDevice(.cpu) { () -> Result<MLXArray, BasaltError> in
            do { return .success(try body()) } catch let err as BasaltError { return .failure(err) } catch { return .failure(.invalidRequestStructure(details: "\(error)")) }
        }
        return try result.get()
    }
}

package enum LAMQNestedMultiRateWeights {
    package static let defaultAlpha: Double = 1.0 / 3.0
    package static let defaultTopBits: Int = 4
    package static let defaultRates: [Int] = [4, 3, 2]
    package static let defaultRateWeights: [Double] = [0.5, 0.3, 0.2]
}

extension LAMQNestedMultiRateWeights {
    private static let invSqrt2Pi: Double = 1.0 / (2.0 * Double.pi).squareRoot()
    private static let invSqrt2: Double = 1.0 / 2.0.squareRoot()

    package static func phi(_ x: Double) -> Double {
        guard x.isFinite else { return 0.0 }
        return exp(-0.5 * x * x) * invSqrt2Pi
    }

    package static func normalCDF(_ x: Double) -> Double {
        if x == -.infinity { return 0.0 }
        if x == .infinity { return 1.0 }
        if x < 0.0 {
            return 0.5 * Foundation.erfc(-x * invSqrt2)
        }
        return 0.5 * (1.0 + Foundation.erf(x * invSqrt2))
    }

    package static func ndtri(_ p: Double) -> Double {
        if p <= 0.0 { return -.infinity }
        if p >= 1.0 { return .infinity }
        if p == 0.5 { return 0.0 }
        if p > 0.5 { return -ndtriLowerOrCenter(1.0 - p) }
        return ndtriLowerOrCenter(p)
    }

    private static func ndtriLowerOrCenter(_ p: Double) -> Double {
        let pLow = 0.02425
        var x: Double
        if p < pLow {
            let q = (-2.0 * log(p)).squareRoot()
            let num = (((((-7.784894002430293e-03 * q - 3.223964580411365e-01) * q - 2.400758277161838e+00) * q
                - 2.549732539343734e+00) * q + 4.374664141464968e+00) * q + 2.938163982698783e+00)
            let den = ((((7.784695709041462e-03 * q + 3.224671290700398e-01) * q + 2.445134137142996e+00) * q
                + 3.754408661907416e+00) * q + 1.0)
            x = num / den
        } else {
            let q = p - 0.5
            let r = q * q
            let num = (((((-3.969683028665376e+01 * r + 2.209460984245205e+02) * r - 2.759285104469687e+02) * r
                + 1.383577518672690e+02) * r - 3.066479806614716e+01) * r + 2.506628277459239e+00) * q
            let den = (((((-5.447609879822406e+01 * r + 1.615858368580409e+02) * r - 1.556989798598866e+02) * r
                + 6.680131188771972e+01) * r - 1.328068155288572e+01) * r + 1.0)
            x = num / den
        }
        let pdf = phi(x)
        if pdf > 0.0 {
            let err = 0.5 * Foundation.erfc(-x * invSqrt2) - p
            x -= err / pdf
        }
        return x
    }

    private static func cellProbability(_ a: Double, _ b: Double) -> Double {
        if b <= 0.0 {
            return 0.5 * (Foundation.erfc(-b * invSqrt2) - Foundation.erfc(-a * invSqrt2))
        }
        if a >= 0.0 {
            return 0.5 * (Foundation.erfc(a * invSqrt2) - Foundation.erfc(b * invSqrt2))
        }
        return 0.5 * (Foundation.erf(b * invSqrt2) - Foundation.erf(a * invSqrt2))
    }

    package static func companderBounds(bits: Int, alpha: Double = defaultAlpha) -> [Double] {
        precondition(bits >= 1 && bits <= 8 && alpha > 0.0 && alpha.isFinite)
        let count = 1 << bits
        let invSqrtAlpha = 1.0 / alpha.squareRoot()
        return (0 ... count).map { i in
            ndtri(Double(i) / Double(count)) * invSqrtAlpha
        }
    }

    package static func gaussianCentroids(bounds: [Double]) -> [Double] {
        precondition(bounds.count >= 2)
        var centroids = [Double](repeating: 0.0, count: bounds.count - 1)
        for j in 0 ..< centroids.count {
            let a = bounds[j]
            let b = bounds[j + 1]
            let prob = cellProbability(a, b)
            let pa = a.isFinite ? phi(a) : 0.0
            let pb = b.isFinite ? phi(b) : 0.0
            centroids[j] = prob > 0.0 ? (pa - pb) / prob : 0.5 * (a + b)
        }
        return centroids
    }

    package static func companderLevels(bits: Int, alpha: Double = defaultAlpha) -> [Double] {
        gaussianCentroids(bounds: companderBounds(bits: bits, alpha: alpha))
    }

    package static func gaussianMSE(bounds: [Double], levels: [Double]) -> Double {
        precondition(bounds.count == levels.count + 1)
        var total = 0.0
        for j in 0 ..< levels.count {
            let a = bounds[j]
            let b = bounds[j + 1]
            let p = cellProbability(a, b)
            let pa = a.isFinite ? phi(a) : 0.0
            let pb = b.isFinite ? phi(b) : 0.0
            let fa = a.isFinite ? a * pa : 0.0
            let fb = b.isFinite ? b * pb : 0.0
            let m1 = pa - pb
            let m2 = p + fa - fb
            let lv = levels[j]
            total += m2 - 2.0 * lv * m1 + lv * lv * p
        }
        return total
    }

    package static func nestedTables(
        top: Int = defaultTopBits,
        rates: [Int] = defaultRates,
        alpha: Double = defaultAlpha
    ) -> MLXArray {
        precondition(top >= 1 && top <= 8 && !rates.isEmpty && rates.allSatisfy { $0 >= 1 && $0 <= top })
        let k = 1 << top
        var flat: [Float] = []
        flat.reserveCapacity(rates.count * k)
        for b in rates {
            let lv = companderLevels(bits: b, alpha: alpha)
            let shift = top - b
            for i in 0 ..< k {
                flat.append(Float(lv[i >> shift]))
            }
        }
        return MLXArray(flat, [rates.count, k])
    }
}

extension LAMQNestedMultiRateWeights {
    package static func bestRHTBlock(for columns: Int) -> Int {
        for candidate in [64, 32, 16, 8, 4, 2, 1] where columns >= candidate && columns.isMultiple(of: candidate) {
            return candidate
        }
        return 1
    }

    package static func packBitPlanes(_ indices: MLXArray, topBits: Int = defaultTopBits) throws(BasaltError) -> MLXArray {
        guard indices.ndim >= 2, (1 ... 8).contains(topBits) else {
            throw .invalidRequestStructure(details: "nested: packBitPlanes requires >=2D indices and topBits in 1...8")
        }
        let cols = indices.dim(-1)
        guard cols > 0 else {
            throw .invalidRequestStructure(details: "nested: empty column dimension in packBitPlanes")
        }
        let leadShape = Array(indices.shape.dropLast())
        let flatRows = max(1, indices.size / cols)
        let bytesPerRow = (cols + 7) / 8
        let padWidth = bytesPerRow * 8 - cols
        let flat = indices.reshaped([flatRows, cols]).asType(.uint8)
        let padded = padWidth == 0
            ? flat
            : concatenated([flat, MLXArray.zeros([flatRows, padWidth], dtype: .uint8)], axis: 1)
        let grouped = padded.reshaped([flatRows, bytesPerRow, 8])
        var planes: [MLXArray] = []
        planes.reserveCapacity(topBits)
        for p in 0 ..< topBits {
            let shift = UInt8(topBits - 1 - p)
            var bytePlane = MLXArray.zeros([flatRows, bytesPerRow], dtype: .uint8)
            for b in 0 ..< 8 {
                let bit = ((grouped[0..., 0..., b] >> shift) & UInt8(1)) << UInt8(b)
                bytePlane = bytePlane | bit
            }
            planes.append(bytePlane)
        }
        return stacked(planes, axis: -2).reshaped(leadShape + [topBits, bytesPerRow])
    }

    package static func unpackTopPlanes(
        _ bitPlanes: MLXArray,
        bits: Int,
        columns: Int,
        topBits: Int = defaultTopBits
    ) throws(BasaltError) -> MLXArray {
        guard bits >= 1 && bits <= topBits else {
            throw .invalidRequestStructure(details: "nested: readTop bits \(bits) must be in 1...\(topBits)")
        }
        let bytesPerRow = (columns + 7) / 8
        guard columns > 0, bitPlanes.ndim >= 3, bitPlanes.dim(-2) == topBits, bitPlanes.dim(-1) == bytesPerRow else {
            throw .invalidRequestStructure(details: "nested: invalid bitPlanes shape \(bitPlanes.shape) for columns \(columns)")
        }
        let leadShape = Array(bitPlanes.shape.dropLast(2))
        let flatRows = max(1, bitPlanes.size / (topBits * bytesPerRow))
        let flatPlanes = bitPlanes.reshaped([flatRows, topBits, bytesPerRow]).asType(.uint8)
        let shifts = MLXArray((0 ..< 8).map(UInt8.init), [1, 1, 8])
        var acc = MLXArray.zeros([flatRows, bytesPerRow, 8], dtype: .uint8)
        for p in 0 ..< bits {
            let plane = flatPlanes[0..., p, 0...].expandedDimensions(axis: -1)
            let extracted = (plane >> shifts) & UInt8(1)
            acc = acc | (extracted << UInt8(bits - 1 - p))
        }
        let full = acc.reshaped([flatRows, bytesPerRow * 8])
        let trimmed = columns == bytesPerRow * 8 ? full : full[0..., 0 ..< columns]
        return trimmed.reshaped(leadShape + [columns])
    }

    package static func quantize(
        _ weight: MLXArray,
        hessian: MLXArray? = nil,
        bias: MLXArray? = nil,
        config: LAMQNestedQuantConfig = .init()
    ) throws(BasaltError) -> LAMQNestedPackedWeight {
        guard (2 ... 3).contains(weight.ndim), weight.dim(-1) > 0, weight.size > 0 else {
            throw .invalidRequestStructure(details: "nested: quantize requires 2D or 3D non-empty weight")
        }
        guard config.topBits == 4, !config.rates.isEmpty, config.rates.allSatisfy({ (1 ... 4).contains($0) }),
              config.rates.count == config.rateWeights.count, config.alpha > 0.0 && config.alpha.isFinite else {
            throw .invalidRequestStructure(details: "nested: invalid nested quantization config")
        }
        let cols = weight.dim(-1)
        let leadShape = Array(weight.shape.dropLast())
        let rows = weight.size / cols
        let block = config.rhtBlock ?? bestRHTBlock(for: cols)
        guard block >= 1, (block & (block - 1)) == 0, cols.isMultiple(of: block) else {
            throw .invalidRequestStructure(details: "nested: rhtBlock \(block) must be a power of 2 dividing \(cols)")
        }
        var wf = weight.asType(.float32, stream: weight.dtype == .float64 ? .cpu : .default)
        var rotH = hessian
        if let seed = config.rhtSeed {
            let signs = LAMQCodebooks.rhtSigns(length: cols, seed: seed)
            wf = MACaQFusedKernels.blockHadamard(wf, scaleVector: signs, blockSize: block, isInverse: false)
            if let hessian {
                rotH = rotateHessian(hessian, signs: signs, blockSize: block)
            }
        }
        let flat = wf.reshaped([rows, cols])
        let scalesF16 = clip(sqrt(mean(square(flat), axis: -1)), min: Float(1e-6), max: Float(Float16.greatestFiniteMagnitude)).asType(.float16)
        let normalized = flat / scalesF16.asType(.float32).reshaped([rows, 1])
        let tables = nestedTables(top: config.topBits, rates: config.rates, alpha: config.alpha)
        let idx = try multirateSweep(
            matrix: normalized, hessian: rotH, tables: tables, weights: config.rateWeights, damp: config.damp)
        let bitPlanes = try packBitPlanes(idx.reshaped(leadShape + [cols]), topBits: config.topBits)
        var resolvedConfig = config
        resolvedConfig.rhtBlock = block
        eval(bitPlanes, scalesF16)
        return LAMQNestedPackedWeight(
            bitPlanes: bitPlanes, scales: scalesF16.reshaped(leadShape),
            columns: cols, bias: bias, config: resolvedConfig)
    }

    private static func rotateHessian(_ hessian: MLXArray, signs: MLXArray, blockSize: Int) -> MLXArray {
        if Device.defaultDevice() == .gpu && hessian.dtype == .float64 {
            return Device.withDefaultDevice(.cpu) {
                rotateHessian(hessian, signs: signs, blockSize: blockSize)
            }
        }
        let hf = hessian.asType(.float32)
        let rightRot = MACaQFusedKernels.blockHadamard(hf, scaleVector: signs, blockSize: blockSize, isInverse: false)
        return MACaQFusedKernels.blockHadamard(rightRot.T, scaleVector: signs, blockSize: blockSize, isInverse: false)
    }
}

extension LAMQCodebooks {
    package static func encodeNestedLinear(
        base: String,
        weight: MLXArray,
        entry: LAMQLayerEntry
    ) throws(BasaltError) -> [String: MLXArray] {
        let cfg = LAMQNestedQuantConfig(
            topBits: 4,
            rates: LAMQNestedMultiRateWeights.defaultRates,
            rateWeights: LAMQNestedMultiRateWeights.defaultRateWeights,
            alpha: LAMQNestedMultiRateWeights.defaultAlpha,
            rhtSeed: entry.seed,
            rhtBlock: entry.rhtBlock)
        let packed = try LAMQNestedMultiRateWeights.quantize(weight, config: cfg)
        eval(packed.bitPlanes, packed.scales)
        return ["\(base).lamq_codes": packed.bitPlanes, "\(base).lamq_scales": packed.scales]
    }

    package static func decodeNestedLinear(
        codes: MLXArray,
        scales: MLXArray,
        entry: LAMQLayerEntry,
        dtype: DType
    ) throws(BasaltError) -> MLXArray {
        let inDim = entry.shape.last ?? 1
        let cfg = LAMQNestedQuantConfig(
            topBits: 4,
            rates: LAMQNestedMultiRateWeights.defaultRates,
            rateWeights: LAMQNestedMultiRateWeights.defaultRateWeights,
            alpha: LAMQNestedMultiRateWeights.defaultAlpha,
            rhtSeed: entry.seed,
            rhtBlock: entry.rhtBlock)
        let packed = LAMQNestedPackedWeight(bitPlanes: codes, scales: scales, columns: inDim, config: cfg)
        return try packed.dequantize(bits: entry.bits, dtype: dtype)
    }
}
