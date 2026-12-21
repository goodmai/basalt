import Foundation

public struct WaveNetConfig: Sendable, Codable, Equatable {
    public var quantizationChannels: Int = 256
    public var residualChannels: Int = 32
    public var dilationChannels: Int = 32
    public var skipChannels: Int = 32
    public var kernelSize: Int = 2
    public var layersPerCycle: Int = 4
    public var numCycles: Int = 2
    public var conditionChannels: Int = 0

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public var totalLayers: Int {
        guard layersPerCycle > 0, numCycles > 0 else { return 0 }
        let (product, overflow) = layersPerCycle.multipliedReportingOverflow(by: numCycles)
        return overflow ? Int.max : product
    }

    public var receptiveField: Int {
        (try? checkedReceptiveField()) ?? Int.max
    }

    public func checkedReceptiveField() throws(BasaltError) -> Int {
        guard kernelSize >= 2 else {
            throw .invalidRequestStructure(
                details: "WaveNetConfig.kernelSize must be >= 2, got \(kernelSize)"
            )
        }
        guard layersPerCycle >= 1, numCycles >= 1 else {
            throw .invalidRequestStructure(
                details: "WaveNetConfig.layersPerCycle (\(layersPerCycle)) and numCycles (\(numCycles)) must be >= 1"
            )
        }
        guard layersPerCycle <= Int.bitWidth - 2 else {
            throw .invalidRequestStructure(
                details: "WaveNetConfig.layersPerCycle (\(layersPerCycle)) overflows receptive field"
            )
        }
        var cycleDilationSum = 0
        for layer in 0 ..< layersPerCycle {
            let dilation = 1 << layer
            let (nextSum, overflowed) = cycleDilationSum.addingReportingOverflow(dilation)
            if overflowed {
                throw .invalidRequestStructure(
                    details: "WaveNetConfig dilation sum overflowed at layer \(layer)"
                )
            }
            cycleDilationSum = nextSum
        }
        let (totalDilationSum, mulCycleOverflow) = cycleDilationSum.multipliedReportingOverflow(by: numCycles)
        if mulCycleOverflow {
            throw .invalidRequestStructure(
                details: "WaveNetConfig receptive field overflowed multiplying by numCycles (\(numCycles))"
            )
        }
        let (span, mulKernelOverflow) = totalDilationSum.multipliedReportingOverflow(by: kernelSize - 1)
        if mulKernelOverflow {
            throw .invalidRequestStructure(
                details: "WaveNetConfig receptive field overflowed multiplying by kernelSize - 1 (\(kernelSize - 1))"
            )
        }
        let (field, addOverflow) = span.addingReportingOverflow(1)
        if addOverflow {
            throw .invalidRequestStructure(
                details: "WaveNetConfig receptive field overflowed adding base sample"
            )
        }
        return field
    }

    @discardableResult
    public func validated() throws(BasaltError) -> Self {
        guard quantizationChannels >= 2 else {
            throw .invalidRequestStructure(
                details: "WaveNetConfig.quantizationChannels must be >= 2, got \(quantizationChannels)"
            )
        }
        guard residualChannels > 0, dilationChannels > 0, skipChannels > 0 else {
            throw .invalidRequestStructure(
                details: "WaveNetConfig channel widths must be positive, got residual=\(residualChannels) dilation=\(dilationChannels) skip=\(skipChannels)"
            )
        }
        guard conditionChannels >= 0 else {
            throw .invalidRequestStructure(
                details: "WaveNetConfig.conditionChannels must be >= 0, got \(conditionChannels)"
            )
        }
        _ = try checkedReceptiveField()
        return self
    }
}

public struct WaveGlowFlowConfig: Sendable, Codable, Equatable {
    public var groupSize: Int
    public var numFlows: Int
    public var wnLayers: Int
    public var wnChannels: Int
    public var conditionChannels: Int
    public var logScaleClamp: Float

    public init(
        groupSize: Int = 8,
        numFlows: Int = 4,
        wnLayers: Int = 2,
        wnChannels: Int = 32,
        conditionChannels: Int = 0,
        logScaleClamp: Float = 2.0
    ) {
        self.groupSize = groupSize
        self.numFlows = numFlows
        self.wnLayers = wnLayers
        self.wnChannels = wnChannels
        self.conditionChannels = conditionChannels
        self.logScaleClamp = logScaleClamp
    }

    @discardableResult
    public func validated() throws(BasaltError) -> Self {
        guard groupSize >= 2, groupSize.isMultiple(of: 2) else {
            throw .invalidRequestStructure(
                details: "WaveGlowFlowConfig.groupSize must be an even integer >= 2, got \(groupSize)"
            )
        }
        guard numFlows >= 1 else {
            throw .invalidRequestStructure(
                details: "WaveGlowFlowConfig.numFlows must be >= 1, got \(numFlows)"
            )
        }
        guard wnLayers >= 1, wnLayers <= 30 else {
            throw .invalidRequestStructure(
                details: "WaveGlowFlowConfig.wnLayers must be in 1...30, got \(wnLayers)"
            )
        }
        guard wnChannels > 0 else {
            throw .invalidRequestStructure(
                details: "WaveGlowFlowConfig.wnChannels must be positive, got \(wnChannels)"
            )
        }
        guard conditionChannels >= 0 else {
            throw .invalidRequestStructure(
                details: "WaveGlowFlowConfig.conditionChannels must be >= 0, got \(conditionChannels)"
            )
        }
        guard logScaleClamp.isFinite, logScaleClamp > 0 else {
            throw .invalidRequestStructure(
                details: "WaveGlowFlowConfig.logScaleClamp must be finite and positive, got \(logScaleClamp)"
            )
        }
        return self
    }
}

public struct WaveNetTrainingReport: Sendable, Codable, Equatable {
    public let loss: Float

    public init(loss: Float) {
        self.loss = loss
    }
}

public struct WaveFlowTrainingReport: Sendable, Codable, Equatable {
    public let nll: Float
    public let meanLogDet: Float

    public init(nll: Float, meanLogDet: Float) {
        self.nll = nll
        self.meanLogDet = meanLogDet
    }
}

public enum WaveNetFlowCore: Sendable {
    public static func muLawEncode(_ samples: [Float], channels: Int = 256) -> [Int32] {
        guard channels >= 2 else {
            return []
        }
        let mu = Double(channels - 1)
        let log1pMu = Foundation.log1p(mu)
        var codes: [Int32] = []
        codes.reserveCapacity(samples.count)
        for sample in samples {
            let finiteSample = sample.isFinite ? Double(sample) : 0.0
            let clamped = max(-1.0, min(1.0, finiteSample))
            let sign = clamped < 0.0 ? -1.0 : 1.0
            let companded = sign * Foundation.log1p(mu * abs(clamped)) / log1pMu
            let scaled = (companded + 1.0) * 0.5 * mu
            let bin = max(0, min(channels - 1, Int(scaled.rounded())))
            codes.append(Int32(bin))
        }
        return codes
    }

    public static func muLawDecode(_ codes: [Int32], channels: Int = 256) -> [Float] {
        guard channels >= 2 else {
            return []
        }
        let mu = Double(channels - 1)
        var samples: [Float] = []
        samples.reserveCapacity(codes.count)
        for code in codes {
            let bin = max(0, min(channels - 1, Int(code)))
            let y = (2.0 * Double(bin) / mu) - 1.0
            let sign = y < 0.0 ? -1.0 : 1.0
            let magnitude = (Foundation.pow(1.0 + mu, abs(y)) - 1.0) / mu
            samples.append(Float(sign * magnitude))
        }
        return samples
    }

    public static func affineCouplingForwardReference(
        xA: [Double],
        xB: [Double],
        logScale: [Double],
        shift: [Double]
    ) -> (yA: [Double], yB: [Double], logDet: Double) {
        guard xB.count == logScale.count, xB.count == shift.count else {
            return (yA: [], yB: [], logDet: .nan)
        }
        var yB: [Double] = []
        yB.reserveCapacity(xB.count)
        var logDet = 0.0
        for idx in 0 ..< xB.count {
            let s = logScale[idx]
            yB.append(xB[idx] * Foundation.exp(s) + shift[idx])
            logDet += s
        }
        return (yA: xA, yB: yB, logDet: logDet)
    }

    public static func affineCouplingInverseReference(
        yA: [Double],
        yB: [Double],
        logScale: [Double],
        shift: [Double]
    ) -> (xA: [Double], xB: [Double]) {
        guard yB.count == logScale.count, yB.count == shift.count else {
            return (xA: [], xB: [])
        }
        var xB: [Double] = []
        xB.reserveCapacity(yB.count)
        for idx in 0 ..< yB.count {
            xB.append((yB[idx] - shift[idx]) * Foundation.exp(-logScale[idx]))
        }
        return (xA: yA, xB: xB)
    }

    public static func gaussianFlowNLLReference(
        z: [[Double]],
        logDetJacobian: [Double],
        sigma: Double = 1.0
    ) -> Double {
        guard sigma.isFinite, sigma > 0.0, z.count == logDetJacobian.count else {
            return .nan
        }
        guard !z.isEmpty else {
            return 0.0
        }
        let dim = z[0].count
        guard dim > 0 else {
            return .nan
        }
        let invTwoSigmaSq = 0.5 / (sigma * sigma)
        let logConst = 0.5 * Foundation.log(2.0 * Double.pi * sigma * sigma)
        var batchTotal = 0.0
        for rowIndex in 0 ..< z.count {
            let row = z[rowIndex]
            guard row.count == dim else {
                return .nan
            }
            var sumSq = 0.0
            for value in row {
                sumSq += value * value
            }
            let sampleNLL = (sumSq * invTwoSigmaSq - logDetJacobian[rowIndex]) / Double(dim) + logConst
            batchTotal += sampleNLL
        }
        return batchTotal / Double(z.count)
    }
}
