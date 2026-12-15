import BasaltCore
import Foundation
import MLX

package struct SylvesterPaleyRHTFactors {
    package let factorization: SylvesterPaleyFactorization
    package let a: MLXArray
    package let at: MLXArray
    package let b: MLXArray
    package let bt: MLXArray
    package let invSqrt: MLXArray
    package let signs: MLXArray
    package let scaledSignsF16: MLXArray
    package let scaledSignsBF16: MLXArray

    package var dimension: Int { factorization.dimension }
    package var aDim: Int { factorization.aDim }
    package var bDim: Int { factorization.bDim }

    package init(factorization: SylvesterPaleyFactorization, signs: MLXArray) {
        self.factorization = factorization
        self.a = MLXArray(factorization.aMatrix, [factorization.aDim, factorization.aDim])
        self.at = MLXArray(factorization.aTranspose, [factorization.aDim, factorization.aDim])
        self.b = MLXArray(factorization.bMatrix, [factorization.bDim, factorization.bDim])
        self.bt = MLXArray(factorization.bTranspose, [factorization.bDim, factorization.bDim])
        self.invSqrt = MLXArray(factorization.inverseSqrtDimension)
        let signsF32 = signs.asType(.float32).reshaped(factorization.dimension)
        self.signs = signsF32
        let scaled = signsF32 * MLXArray(factorization.inverseSqrtDimension)
        self.scaledSignsF16 = scaled.asType(.float16)
        self.scaledSignsBF16 = scaled.asType(.bfloat16)
        eval(a, at, b, bt, invSqrt, self.signs, self.scaledSignsF16, self.scaledSignsBF16)
    }
}

package enum SylvesterPaleyRHT {
    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    package static let maxFastHadamardDimension = 8192

    private static func cast(_ array: MLXArray, to dtype: DType) -> MLXArray {
        array.asType(dtype, stream: (array.dtype == .float64 || dtype == .float64) ? .cpu : .default)
    }

    private static func resolvedOutDType(_ x: MLXArray, requested: DType?) -> DType {
        let candidate = requested ?? x.dtype
        return supportedDTypes.contains(candidate) ? candidate : .float32
    }

    private static func onCPUIfFloat64(_ dtypes: [DType?], _ body: () -> MLXArray) -> MLXArray {
        if Device.defaultDevice() == .gpu, dtypes.contains(.float64) {
            return Device.withDefaultDevice(.cpu, body)
        }
        return body()
    }

    package static func supports(_ dimension: Int) -> Bool {
        SylvesterPaleyRHTCore.factorize(dimension) != nil
    }

    package static func factors(dimension: Int, seed: UInt64) -> SylvesterPaleyRHTFactors? {
        guard let factorization = SylvesterPaleyRHTCore.factorize(dimension) else { return nil }
        let signsArray = MLXArray(SylvesterPaleyRHTCore.generateSigns(dimension: dimension, seed: seed))
        return SylvesterPaleyRHTFactors(factorization: factorization, signs: signsArray)
    }

    package static func factors(dimension: Int, signs: MLXArray) -> SylvesterPaleyRHTFactors? {
        guard signs.size == dimension,
              let factorization = SylvesterPaleyRHTCore.factorize(dimension)
        else { return nil }
        return SylvesterPaleyRHTFactors(factorization: factorization, signs: signs)
    }

    package static func forward(
        _ x: MLXArray,
        factors: SylvesterPaleyRHTFactors,
        outputDType: DType? = nil
    ) -> MLXArray {
        let outType = resolvedOutDType(x, requested: outputDType)
        precondition(x.ndim > 0 && x.dim(-1) == factors.dimension, "SylvesterPaleyRHT.forward shape mismatch")
        guard x.size > 0 else { return cast(x, to: outType) }
        return onCPUIfFloat64([x.dtype, factors.signs.dtype, outType]) {
            let n = factors.dimension
            if (x.dtype == .float16 && outType == .float16) || (x.dtype == .bfloat16 && outType == .bfloat16),
               factors.factorization.isPowerOfTwo, n > 1, n <= maxFastHadamardDimension {
                let scaled = outType == .bfloat16 ? factors.scaledSignsBF16 : factors.scaledSignsF16
                return hadamardTransform(x * scaled, scale: 1.0)
            }
            let signed = cast(x, to: .float32) * factors.signs
            if n == 1 {
                return cast(signed, to: outType)
            }
            if factors.factorization.isPowerOfTwo, n <= maxFastHadamardDimension {
                let y = hadamardTransform(signed, scale: factors.factorization.inverseSqrtDimension)
                return cast(y, to: outType)
            }
            let mat = signed.reshaped(-1, factors.aDim, factors.bDim)
            let mixed = matmul(matmul(factors.a, mat), factors.bt) * factors.invSqrt
            return cast(mixed.reshaped(x.shape), to: outType)
        }
    }

    package static func inverse(
        _ y: MLXArray,
        factors: SylvesterPaleyRHTFactors,
        bias: MLXArray? = nil,
        outputDType: DType? = nil
    ) -> MLXArray {
        let outType = resolvedOutDType(y, requested: outputDType)
        precondition(y.ndim > 0 && y.dim(-1) == factors.dimension, "SylvesterPaleyRHT.inverse shape mismatch")
        if let bias {
            precondition(bias.size == factors.dimension, "SylvesterPaleyRHT.inverse bias size mismatch")
        }
        guard y.size > 0 else { return cast(y, to: outType) }
        return onCPUIfFloat64([y.dtype, factors.signs.dtype, bias?.dtype, outType]) {
            let n = factors.dimension
            let yf = cast(y, to: .float32)
            var out: MLXArray
            if n == 1 {
                out = yf * factors.signs
            } else if factors.factorization.isPowerOfTwo, n <= maxFastHadamardDimension {
                out = hadamardTransform(yf, scale: factors.factorization.inverseSqrtDimension) * factors.signs
            } else {
                let mat = yf.reshaped(-1, factors.aDim, factors.bDim)
                let mixed = matmul(matmul(factors.at, mat), factors.b).reshaped(y.shape)
                out = mixed * (factors.signs * factors.invSqrt)
            }
            if let bias {
                out = out + cast(bias, to: .float32).reshaped(n)
            }
            return cast(out, to: outType)
        }
    }

    package static func forward(
        _ x: MLXArray,
        signs: MLXArray,
        outputDType: DType? = nil
    ) -> MLXArray {
        precondition(x.ndim > 0, "SylvesterPaleyRHT.forward requires ndim > 0")
        let n = x.dim(-1)
        let built = factors(dimension: n, signs: signs)
        precondition(built != nil, "SylvesterPaleyRHT unsupported dimension \(n)")
        return forward(x, factors: built!, outputDType: outputDType)
    }

    package static func inverse(
        _ y: MLXArray,
        signs: MLXArray,
        bias: MLXArray? = nil,
        outputDType: DType? = nil
    ) -> MLXArray {
        precondition(y.ndim > 0, "SylvesterPaleyRHT.inverse requires ndim > 0")
        let n = y.dim(-1)
        let built = factors(dimension: n, signs: signs)
        precondition(built != nil, "SylvesterPaleyRHT unsupported dimension \(n)")
        return inverse(y, factors: built!, bias: bias, outputDType: outputDType)
    }

    package static func rotateWeight(
        _ weight: MLXArray,
        inFactors: SylvesterPaleyRHTFactors,
        outFactors: SylvesterPaleyRHTFactors? = nil
    ) -> MLXArray {
        precondition(weight.ndim == 2 && weight.dim(1) == inFactors.dimension)
        var rotated = forward(weight, factors: inFactors, outputDType: .float32)
        if let outFactors {
            precondition(weight.dim(0) == outFactors.dimension)
            rotated = forward(rotated.T, factors: outFactors, outputDType: .float32).T
        }
        return rotated
    }

    package static func unrotateWeight(
        _ rotatedWeight: MLXArray,
        inFactors: SylvesterPaleyRHTFactors,
        outFactors: SylvesterPaleyRHTFactors? = nil,
        dtype: DType = .float32
    ) -> MLXArray {
        precondition(rotatedWeight.ndim == 2 && rotatedWeight.dim(1) == inFactors.dimension)
        var unrotated = rotatedWeight.asType(.float32)
        if let outFactors {
            precondition(rotatedWeight.dim(0) == outFactors.dimension)
            unrotated = inverse(unrotated.T, factors: outFactors, outputDType: .float32).T
        }
        return inverse(unrotated, factors: inFactors, outputDType: dtype)
    }
}
