import Foundation
import Synchronization

public struct SylvesterPaleyFactorization: Sendable, Equatable {
    public let dimension: Int
    public let sylvesterOrder: Int
    public let paleyPrime: Int?
    public let aDim: Int
    public let bDim: Int
    public let aMatrix: [Float]
    public let aTranspose: [Float]
    public let bMatrix: [Float]
    public let bTranspose: [Float]
    public let inverseSqrtDimension: Float
    public let isPowerOfTwo: Bool
}

public enum SylvesterPaleyRHTCore {
    private static let cache = Mutex<[Int: SylvesterPaleyFactorization]>([:])

    public static func isPrime(_ value: Int) -> Bool {
        guard value > 1 else { return false }
        let limit = Int(Double(value).squareRoot())
        if limit >= 2 {
            for divisor in 2 ... limit where value % divisor == 0 {
                return false
            }
        }
        return true
    }

    public static func factorize(_ dimension: Int) -> SylvesterPaleyFactorization? {
        guard dimension >= 1 else { return nil }
        if let cached = cache.withLock({ $0[dimension] }) {
            return cached
        }
        let maxOrder = dimension.bitWidth - dimension.leadingZeroBitCount - 1
        let built = findPaleyIFactor(dimension: dimension, maxOrder: maxOrder)
            ?? findPaleyIIFactor(dimension: dimension, maxOrder: maxOrder)
        if let built {
            cache.withLock { $0[dimension] = built }
        }
        return built
    }

    public static func generateSigns(dimension: Int, seed: UInt64) -> [Float] {
        guard dimension > 0 else { return [] }
        var state = seed ^ (UInt64(dimension) &* 0x9E37_79B9_7F4A_7C15)
        var signs = [Float](repeating: 1.0, count: dimension)
        for index in 0 ..< dimension {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= (z >> 31)
            signs[index] = (z & 1) == 0 ? 1.0 : -1.0
        }
        return signs
    }

    public static func cpuForward(
        _ input: [Float],
        rows: Int,
        factorization: SylvesterPaleyFactorization,
        signs: [Float]
    ) -> [Float] {
        let n = factorization.dimension
        let aDim = factorization.aDim
        let bDim = factorization.bDim
        precondition(rows >= 0 && input.count == rows * n && signs.count == n)
        guard rows > 0 else { return [] }
        var output = [Float](repeating: 0, count: rows * n)
        var temp = [Float](repeating: 0, count: n)
        for row in 0 ..< rows {
            let base = row * n
            for i in 0 ..< aDim {
                for l in 0 ..< bDim {
                    var sum: Double = 0
                    for k in 0 ..< aDim {
                        let aVal = Double(factorization.aMatrix[i * aDim + k])
                        let xVal = Double(input[base + k * bDim + l]) * Double(signs[k * bDim + l])
                        sum += aVal * xVal
                    }
                    temp[i * bDim + l] = Float(sum)
                }
            }
            for i in 0 ..< aDim {
                for j in 0 ..< bDim {
                    var sum: Double = 0
                    for l in 0 ..< bDim {
                        sum += Double(temp[i * bDim + l]) * Double(factorization.bTranspose[l * bDim + j])
                    }
                    output[base + i * bDim + j] = Float(sum) * factorization.inverseSqrtDimension
                }
            }
        }
        return output
    }

    public static func cpuInverse(
        _ input: [Float],
        rows: Int,
        factorization: SylvesterPaleyFactorization,
        signs: [Float]
    ) -> [Float] {
        let n = factorization.dimension
        let aDim = factorization.aDim
        let bDim = factorization.bDim
        precondition(rows >= 0 && input.count == rows * n && signs.count == n)
        guard rows > 0 else { return [] }
        var output = [Float](repeating: 0, count: rows * n)
        var temp = [Float](repeating: 0, count: n)
        for row in 0 ..< rows {
            let base = row * n
            for k in 0 ..< aDim {
                for j in 0 ..< bDim {
                    var sum: Double = 0
                    for i in 0 ..< aDim {
                        let atVal = Double(factorization.aTranspose[k * aDim + i])
                        sum += atVal * Double(input[base + i * bDim + j])
                    }
                    temp[k * bDim + j] = Float(sum)
                }
            }
            for k in 0 ..< aDim {
                for l in 0 ..< bDim {
                    var sum: Double = 0
                    for j in 0 ..< bDim {
                        sum += Double(temp[k * bDim + j]) * Double(factorization.bMatrix[j * bDim + l])
                    }
                    let idx = k * bDim + l
                    output[base + idx] = Float(sum) * factorization.inverseSqrtDimension * signs[idx]
                }
            }
        }
        return output
    }
}

private extension SylvesterPaleyRHTCore {
    static func findPaleyIFactor(dimension: Int, maxOrder: Int) -> SylvesterPaleyFactorization? {
        for order in stride(from: maxOrder, through: 0, by: -1) {
            let twoPow = 1 << order
            guard dimension.isMultiple(of: twoPow) else { continue }
            let p = dimension / twoPow
            if p == 1 {
                let (matA, matB) = order > 1
                    ? (sylvesterMatrix(order: order / 2), sylvesterMatrix(order: order - order / 2))
                    : (sylvesterMatrix(order: order), (size: 1, values: [1.0]))
                return makeFactorization(
                    dimension: dimension, order: order, paleyPrime: nil,
                    matA: matA, matB: matB, isPowerOfTwo: true)
            }
            if p == 2 {
                return makeFactorization(
                    dimension: dimension, order: order, paleyPrime: nil,
                    matA: sylvesterMatrix(order: order), matB: (2, [1.0, 1.0, 1.0, -1.0]), isPowerOfTwo: true)
            }
            let q = p - 1
            if q > 1, isPrime(q), q % 4 == 3 {
                return makeFactorization(
                    dimension: dimension, order: order, paleyPrime: q,
                    matA: sylvesterMatrix(order: order), matB: paleyTypeIMatrix(prime: q), isPowerOfTwo: false)
            }
        }
        return nil
    }

    static func findPaleyIIFactor(dimension: Int, maxOrder: Int) -> SylvesterPaleyFactorization? {
        for order in stride(from: maxOrder, through: 0, by: -1) {
            let twoPow = 1 << order
            guard dimension.isMultiple(of: twoPow) else { continue }
            let p = dimension / twoPow
            guard p >= 4, p.isMultiple(of: 2) else { continue }
            let q = (p / 2) - 1
            if q > 1, isPrime(q), q % 4 == 1 {
                return makeFactorization(
                    dimension: dimension, order: order, paleyPrime: q,
                    matA: sylvesterMatrix(order: order), matB: paleyTypeIIMatrix(prime: q), isPowerOfTwo: false)
            }
        }
        return nil
    }

    static func makeFactorization(
        dimension: Int,
        order: Int,
        paleyPrime: Int?,
        matA: (size: Int, values: [Double]),
        matB: (size: Int, values: [Double]),
        isPowerOfTwo: Bool
    ) -> SylvesterPaleyFactorization {
        SylvesterPaleyFactorization(
            dimension: dimension,
            sylvesterOrder: order,
            paleyPrime: paleyPrime,
            aDim: matA.size,
            bDim: matB.size,
            aMatrix: matA.values.map(Float.init),
            aTranspose: transposedValues(matA),
            bMatrix: matB.values.map(Float.init),
            bTranspose: transposedValues(matB),
            inverseSqrtDimension: Float(1.0 / Double(dimension).squareRoot()),
            isPowerOfTwo: isPowerOfTwo
        )
    }
}

private extension SylvesterPaleyRHTCore {
    static func sylvesterMatrix(order: Int) -> (size: Int, values: [Double]) {
        var size = 1
        var values = [1.0]
        let target = 1 << order
        while size < target {
            let next = size * 2
            var out = [Double](repeating: 0, count: next * next)
            for r in 0 ..< size {
                for c in 0 ..< size {
                    let v = values[r * size + c]
                    out[r * next + c] = v
                    out[r * next + c + size] = v
                    out[(r + size) * next + c] = v
                    out[(r + size) * next + c + size] = -v
                }
            }
            values = out
            size = next
        }
        return (size, values)
    }

    static func legendreCharacters(prime q: Int) -> [Double] {
        var squares = Set<Int>()
        for x in 1 ..< q {
            squares.insert((x * x) % q)
        }
        var chi = [Double](repeating: 0, count: q)
        for a in 1 ..< q {
            chi[a] = squares.contains(a) ? 1.0 : -1.0
        }
        return chi
    }

    static func paleyTypeIMatrix(prime q: Int) -> (size: Int, values: [Double]) {
        let chi = legendreCharacters(prime: q)
        let n = q + 1
        var s = [Double](repeating: 0, count: n * n)
        for c in 1 ..< n { s[c] = 1.0 }
        for r in 1 ..< n { s[r * n] = -1.0 }
        for r in 0 ..< q {
            for c in 0 ..< q {
                let idx = ((c - r) % q + q) % q
                s[(r + 1) * n + (c + 1)] = chi[idx]
            }
        }
        for i in 0 ..< n { s[i * n + i] += 1.0 }
        return (n, s)
    }

    static func paleyTypeIIMatrix(prime q: Int) -> (size: Int, values: [Double]) {
        let chi = legendreCharacters(prime: q)
        let m = q + 1
        let n = 2 * m
        var out = [Double](repeating: 0, count: n * n)
        for r in 0 ..< m {
            for c in 0 ..< m {
                let entry: Double
                if r == c {
                    entry = 0
                } else if r == 0 || c == 0 {
                    entry = 1
                } else {
                    entry = chi[((c - r) % q + q) % q]
                }
                let r2 = 2 * r
                let c2 = 2 * c
                if entry == 0 {
                    out[r2 * n + c2] = 1
                    out[r2 * n + c2 + 1] = -1
                    out[(r2 + 1) * n + c2] = -1
                    out[(r2 + 1) * n + c2 + 1] = -1
                } else {
                    out[r2 * n + c2] = entry
                    out[r2 * n + c2 + 1] = entry
                    out[(r2 + 1) * n + c2] = entry
                    out[(r2 + 1) * n + c2 + 1] = -entry
                }
            }
        }
        return (n, out)
    }

    static func transposedValues(_ matrix: (size: Int, values: [Double])) -> [Float] {
        let d = matrix.size
        var out = [Float](repeating: 0, count: d * d)
        for r in 0 ..< d {
            for c in 0 ..< d {
                out[c * d + r] = Float(matrix.values[r * d + c])
            }
        }
        return out
    }
}
