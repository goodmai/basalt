import Foundation

public enum HiPPOMeasure: String, Sendable, Codable, CaseIterable {
    case legS
    case legT
    case lagT
}

public enum S4DiscretizationMethod: String, Sendable, Codable, CaseIterable {
    case zoh
    case bilinear
}

public struct S4Configuration: Sendable, Codable, Equatable {
    public let modelDim: Int
    public let stateDim: Int
    public let stepSize: Float
    public let measure: HiPPOMeasure

    public init(
        modelDim: Int,
        stateDim: Int,
        stepSize: Float = 0.05,
        measure: HiPPOMeasure = .legS
    ) {
        self.modelDim = modelDim
        self.stateDim = stateDim
        self.stepSize = stepSize
        self.measure = measure
    }

    public func validated() throws(BasaltError) -> S4Configuration {
        guard modelDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "s4",
                reason: "modelDim must be positive, got \(modelDim)"
            )
        }
        guard stateDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "s4",
                reason: "stateDim must be positive, got \(stateDim)"
            )
        }
        guard stepSize.isFinite, stepSize > 0 else {
            throw .modelConfigurationInvalid(
                path: "s4",
                reason: "stepSize must be finite and positive, got \(stepSize)"
            )
        }
        return self
    }
}

public enum HiPPOMatrixBuilder: Sendable {
    public static func make(
        measure: HiPPOMeasure,
        stateDim: Int
    ) -> (a: [Float], b: [Float]) {
        guard stateDim > 0 else { return ([], []) }
        switch measure {
        case .legS:
            return makeLegS(stateDim: stateDim)
        case .legT:
            return makeLegT(stateDim: stateDim)
        case .lagT:
            return makeLagT(stateDim: stateDim)
        }
    }

    public static func diagonal(
        measure: HiPPOMeasure,
        stateDim: Int
    ) -> (aDiag: [Float], b: [Float]) {
        guard stateDim > 0 else { return ([], []) }
        let (a, b) = make(measure: measure, stateDim: stateDim)
        var diag: [Float] = []
        diag.reserveCapacity(stateDim)
        for index in 0 ..< stateDim {
            diag.append(a[index * stateDim + index])
        }
        return (aDiag: diag, b: b)
    }

    private static func makeLegS(stateDim: Int) -> (a: [Float], b: [Float]) {
        let roots = (0 ..< stateDim).map { Foundation.sqrt(Double(2 * $0 + 1)) }
        var a = Array(repeating: Float(0), count: stateDim * stateDim)
        var b = Array(repeating: Float(0), count: stateDim)
        for n in 0 ..< stateDim {
            b[n] = Float(roots[n])
            for k in 0 ..< stateDim {
                let offset = n * stateDim + k
                if n > k {
                    a[offset] = Float(-(roots[n] * roots[k]))
                } else if n == k {
                    a[offset] = Float(-(n + 1))
                }
            }
        }
        return (a: a, b: b)
    }

    private static func makeLegT(stateDim: Int) -> (a: [Float], b: [Float]) {
        let roots = (0 ..< stateDim).map { Foundation.sqrt(Double(2 * $0 + 1)) }
        var a = Array(repeating: Float(0), count: stateDim * stateDim)
        var b = Array(repeating: Float(0), count: stateDim)
        for n in 0 ..< stateDim {
            b[n] = Float(roots[n])
            for k in 0 ..< stateDim {
                let prod = roots[n] * roots[k]
                let value: Double
                if n >= k {
                    value = -prod
                } else {
                    let sign = (k - n).isMultiple(of: 2) ? -1.0 : 1.0
                    value = sign * prod
                }
                a[n * stateDim + k] = Float(value)
            }
        }
        return (a: a, b: b)
    }

    private static func makeLagT(stateDim: Int) -> (a: [Float], b: [Float]) {
        var a = Array(repeating: Float(0), count: stateDim * stateDim)
        let b = Array(repeating: Float(1), count: stateDim)
        for n in 0 ..< stateDim {
            for k in 0 ... n {
                a[n * stateDim + k] = -1
            }
        }
        return (a: a, b: b)
    }
}

public enum HiPPOS4Reference: Sendable {
    public static func discretizeDiagonal(
        aDiag: [Float],
        b: [Float],
        stepSize: Float,
        method: S4DiscretizationMethod = .zoh
    ) -> (aBar: [Float], bBar: [Float]) {
        guard aDiag.count == b.count, !aDiag.isEmpty, stepSize.isFinite, stepSize > 0 else {
            return ([], [])
        }
        let dt = Double(stepSize)
        var aBar: [Float] = []
        var bBar: [Float] = []
        aBar.reserveCapacity(aDiag.count)
        bBar.reserveCapacity(b.count)
        for index in 0 ..< aDiag.count {
            let pair = discretizeEntry(
                a: Double(aDiag[index]),
                b: Double(b[index]),
                dt: dt,
                method: method
            )
            aBar.append(Float(pair.aBar))
            bBar.append(Float(pair.bBar))
        }
        return (aBar: aBar, bBar: bBar)
    }

    public static func causalKernel(
        aBar: [Float],
        bBar: [Float],
        c: [Float],
        length: Int
    ) -> [Float] {
        guard length > 0, aBar.count == bBar.count, aBar.count == c.count, !aBar.isEmpty else {
            return []
        }
        let stateDim = aBar.count
        let a64 = aBar.map(Double.init)
        var weighted = (0 ..< stateDim).map { Double(c[$0]) * Double(bBar[$0]) }
        var kernel: [Float] = []
        kernel.reserveCapacity(length)
        for _ in 0 ..< length {
            var sum = 0.0
            for n in 0 ..< stateDim {
                sum += weighted[n]
                weighted[n] *= a64[n]
            }
            kernel.append(Float(sum))
        }
        return kernel
    }

    public static func scalarRecurrence(
        input: [Float],
        aBar: [Float],
        bBar: [Float],
        c: [Float],
        dSkip: Float,
        initialState: [Float]? = nil
    ) -> (output: [Float], finalState: [Float]) {
        let stateDim = aBar.count
        guard stateDim > 0, bBar.count == stateDim, c.count == stateDim else {
            return ([], [])
        }
        var state = initialState.flatMap { $0.count == stateDim ? $0.map(Double.init) : nil }
            ?? Array(repeating: 0.0, count: stateDim)
        let a64 = aBar.map(Double.init)
        let b64 = bBar.map(Double.init)
        let c64 = c.map(Double.init)
        let d64 = Double(dSkip)
        var outputs: [Float] = []
        outputs.reserveCapacity(input.count)
        for sample in input {
            let u = Double(sample)
            var y = d64 * u
            for n in 0 ..< stateDim {
                let next = a64[n] * state[n] + b64[n] * u
                state[n] = next
                y += c64[n] * next
            }
            outputs.append(Float(y))
        }
        return (output: outputs, finalState: state.map(Float.init))
    }

    private static func discretizeEntry(
        a: Double,
        b: Double,
        dt: Double,
        method: S4DiscretizationMethod
    ) -> (aBar: Double, bBar: Double) {
        switch method {
        case .zoh:
            let z = dt * a
            let aBar = Foundation.exp(z)
            let factor: Double
            if abs(z) < 1e-7 {
                factor = dt * (1.0 + z * 0.5 + (z * z) / 6.0)
            } else {
                factor = Foundation.expm1(z) / a
            }
            return (aBar: aBar, bBar: factor * b)
        case .bilinear:
            let halfDtA = 0.5 * dt * a
            let denom = 1.0 - halfDtA
            return (aBar: (1.0 + halfDtA) / denom, bBar: (dt * b) / denom)
        }
    }
}
