import Foundation

public struct VisionJEPAConfiguration: Sendable, Codable, Equatable {
    public var inChannels: Int = 3
    public var frameCount: Int = 1
    public var imageHeight: Int = 224
    public var imageWidth: Int = 224
    public var patchSize: Int = 16
    public var tubeletSize: Int = 1
    public var embedDim: Int = 192
    public var predictorDim: Int = 96
    public var numHeads: Int = 3
    public var encoderLayers: Int = 4
    public var predictorLayers: Int = 2
    public var emaMomentum: Float = 0.996
    public var smoothL1Beta: Float = 1.0
    public var sigregWeight: Float = 0.0

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public var gridT: Int {
        tubeletSize > 0 ? frameCount / tubeletSize : 0
    }

    public var gridH: Int {
        patchSize > 0 ? imageHeight / patchSize : 0
    }

    public var gridW: Int {
        patchSize > 0 ? imageWidth / patchSize : 0
    }

    public var totalPatches: Int {
        Self.dimensionProduct(gridT, gridH, gridW)
    }

    public var patchInputDim: Int {
        Self.dimensionProduct(tubeletSize, patchSize, patchSize, inChannels)
    }

    private static func dimensionProduct(_ factors: Int...) -> Int {
        var result = 1
        for factor in factors {
            let (next, overflow) = result.multipliedReportingOverflow(by: factor)
            guard factor > 0, !overflow else { return 0 }
            result = next
        }
        return result
    }

    static func fitsFloatMatrix(_ rows: Int, _ columns: Int) -> Bool {
        let axis = 1 ... Int(Int32.max)
        return axis.contains(rows) && axis.contains(columns) && rows <= Int.max / MemoryLayout<Float>.stride / columns
    }

    public var isVideo: Bool {
        frameCount > 1
    }

    public func validated() throws(BasaltError) -> Self {
        try validateGeometry()
        try validateArchitecture()
        try validateShapes()
        try validateHyperparameters()
        return self
    }

    private func validateGeometry() throws(BasaltError) {
        guard inChannels > 0, frameCount > 0, imageHeight > 0, imageWidth > 0 else {
            throw .modelConfigurationInvalid(
                path: "VisionJEPAConfiguration",
                reason: "inChannels, frameCount, imageHeight, and imageWidth must be positive"
            )
        }
        guard patchSize > 0, tubeletSize > 0 else {
            throw .modelConfigurationInvalid(
                path: "VisionJEPAConfiguration",
                reason: "patchSize and tubeletSize must be positive"
            )
        }
        guard frameCount.isMultiple(of: tubeletSize),
              imageHeight.isMultiple(of: patchSize),
              imageWidth.isMultiple(of: patchSize) else {
            throw .modelConfigurationInvalid(
                path: "VisionJEPAConfiguration",
                reason: "frameCount must be divisible by tubeletSize and imageHeight/imageWidth by patchSize"
            )
        }
        guard totalPatches >= 2 else {
            throw .modelConfigurationInvalid(
                path: "VisionJEPAConfiguration",
                reason: "totalPatches must be at least 2 for disjoint context and target masks"
            )
        }
    }

    private func validateArchitecture() throws(BasaltError) {
        guard embedDim > 0, predictorDim > 0, numHeads > 0 else {
            throw .modelConfigurationInvalid(
                path: "VisionJEPAConfiguration",
                reason: "embedDim, predictorDim, and numHeads must be positive"
            )
        }
        guard embedDim.isMultiple(of: numHeads), predictorDim.isMultiple(of: numHeads) else {
            throw .modelConfigurationInvalid(
                path: "VisionJEPAConfiguration",
                reason: "embedDim and predictorDim must be divisible by numHeads"
            )
        }
        guard encoderLayers > 0, predictorLayers > 0 else {
            throw .modelConfigurationInvalid(
                path: "VisionJEPAConfiguration",
                reason: "encoderLayers and predictorLayers must be positive"
            )
        }
    }

    private func validateShapes() throws(BasaltError) {
        let largest = max(embedDim, predictorDim)
        guard largest <= Int(Int32.max) / 4, max(encoderLayers, predictorLayers) <= Int(Int32.max),
              Self.fitsFloatMatrix(totalPatches, patchInputDim),
              Self.fitsFloatMatrix(totalPatches, largest),
              Self.fitsFloatMatrix(patchInputDim, embedDim) else {
            throw .modelConfigurationInvalid(
                path: "VisionJEPAConfiguration", reason: "patch geometry or projection dimensions exceed tensor limits"
            )
        }
    }

    private func validateHyperparameters() throws(BasaltError) {
        guard emaMomentum.isFinite, emaMomentum >= 0.0, emaMomentum <= 1.0 else {
            throw .modelConfigurationInvalid(
                path: "VisionJEPAConfiguration",
                reason: "emaMomentum must be finite and within [0, 1]"
            )
        }
        guard smoothL1Beta.isFinite, smoothL1Beta > 0.0 else {
            throw .modelConfigurationInvalid(
                path: "VisionJEPAConfiguration",
                reason: "smoothL1Beta must be finite and strictly positive"
            )
        }
        guard sigregWeight.isFinite, sigregWeight >= 0.0 else {
            throw .modelConfigurationInvalid(
                path: "VisionJEPAConfiguration",
                reason: "sigregWeight must be finite and non-negative"
            )
        }
    }
}

public struct VisionJEPAMaskPlan: Sendable, Codable, Equatable {
    public let contextIndices: [Int]
    public let targetIndices: [Int]

    public init(contextIndices: [Int], targetIndices: [Int]) {
        self.contextIndices = contextIndices
        self.targetIndices = targetIndices
    }

    public func validated(totalPatches: Int) throws(BasaltError) -> Self {
        guard totalPatches >= 2 else {
            throw .invalidRequestStructure(details: "vision_jepa: totalPatches must be at least 2")
        }
        guard !contextIndices.isEmpty, !targetIndices.isEmpty else {
            throw .invalidRequestStructure(details: "vision_jepa: contextIndices and targetIndices must be non-empty")
        }
        try Self.validateStrictlyIncreasing(contextIndices, totalPatches: totalPatches, label: "contextIndices")
        try Self.validateStrictlyIncreasing(targetIndices, totalPatches: totalPatches, label: "targetIndices")
        let contextSet = Set(contextIndices)
        for index in targetIndices {
            if contextSet.contains(index) {
                throw .invalidRequestStructure(details: "vision_jepa: contextIndices and targetIndices must be disjoint")
            }
        }
        return self
    }

    private static func validateStrictlyIncreasing(
        _ indices: [Int],
        totalPatches: Int,
        label: String
    ) throws(BasaltError) {
        var previous = -1
        for idx in indices {
            guard idx >= 0, idx < totalPatches else {
                throw .invalidRequestStructure(details: "vision_jepa: \(label) index \(idx) out of bounds 0..<\(totalPatches)")
            }
            guard idx > previous else {
                throw .invalidRequestStructure(details: "vision_jepa: \(label) must be strictly sorted and unique")
            }
            previous = idx
        }
    }
}

public enum VisionJEPAMasker: Sendable {
    public static func sampleMask(
        config: VisionJEPAConfiguration,
        numTargetBlocks: Int = 4,
        minBlockFraction: Double = 0.15,
        maxBlockFraction: Double = 0.25,
        seed: UInt64 = 42
    ) throws(BasaltError) -> VisionJEPAMaskPlan {
        let cfg = try config.validated()
        guard numTargetBlocks >= 1 else {
            throw .invalidRequestStructure(details: "vision_jepa: numTargetBlocks must be at least 1")
        }
        guard minBlockFraction.isFinite, maxBlockFraction.isFinite,
              minBlockFraction > 0.0, maxBlockFraction <= 1.0,
              minBlockFraction <= maxBlockFraction else {
            throw .invalidRequestStructure(details: "vision_jepa: block fractions must satisfy 0 < min <= max <= 1")
        }

        let total = cfg.totalPatches
        var rng = SplitMix64(seed: seed)
        var isTarget = Array(repeating: false, count: total)

        for _ in 0 ..< numTargetBlocks {
            markBlock(
                into: &isTarget,
                config: cfg,
                minFraction: minBlockFraction,
                maxFraction: maxBlockFraction,
                rng: &rng
            )
        }

        enforceNonEmptySplit(isTarget: &isTarget, rng: &rng)
        var contextIndices: [Int] = []
        var targetIndices: [Int] = []
        contextIndices.reserveCapacity(total)
        targetIndices.reserveCapacity(total)
        for index in 0 ..< total {
            if isTarget[index] {
                targetIndices.append(index)
            } else {
                contextIndices.append(index)
            }
        }
        return VisionJEPAMaskPlan(contextIndices: contextIndices, targetIndices: targetIndices)
    }

    private static func markBlock(
        into isTarget: inout [Bool],
        config: VisionJEPAConfiguration,
        minFraction: Double,
        maxFraction: Double,
        rng: inout SplitMix64
    ) {
        let gT = config.gridT
        let gH = config.gridH
        let gW = config.gridW
        let frac = minFraction + (maxFraction - minFraction) * nextUnitDouble(&rng)
        let desiredVolume = max(1, Int((Double(config.totalPatches) * frac).rounded()))
        let blockT = gT == 1 ? 1 : (1 + nextInt(upperBound: gT, rng: &rng))
        let spatialArea = max(1, (desiredVolume + blockT - 1) / blockT)
        let aspect = 0.75 + 0.75 * nextUnitDouble(&rng)
        let blockH = max(1, min(gH, Int((Double(spatialArea) * aspect).squareRoot().rounded())))
        let blockW = max(1, min(gW, Int((Double(spatialArea) / Double(blockH)).rounded())))
        let t0 = nextInt(upperBound: gT - blockT + 1, rng: &rng)
        let h0 = nextInt(upperBound: gH - blockH + 1, rng: &rng)
        let w0 = nextInt(upperBound: gW - blockW + 1, rng: &rng)

        for t in t0 ..< (t0 + blockT) {
            for h in h0 ..< (h0 + blockH) {
                let rowBase = (t * gH + h) * gW
                for w in w0 ..< (w0 + blockW) {
                    isTarget[rowBase + w] = true
                }
            }
        }
    }

    private static func enforceNonEmptySplit(isTarget: inout [Bool], rng: inout SplitMix64) {
        let total = isTarget.count
        var targetCount = 0
        for flag in isTarget where flag {
            targetCount += 1
        }
        if targetCount == 0 {
            isTarget[nextInt(upperBound: total, rng: &rng)] = true
        } else if targetCount == total {
            isTarget[nextInt(upperBound: total, rng: &rng)] = false
        }
    }

    private static func nextUnitDouble(_ rng: inout SplitMix64) -> Double {
        let mantissa = rng.next() >> 11
        return Double(mantissa) * (1.0 / Double(UInt64(1) << 53))
    }

    private static func nextInt(upperBound: Int, rng: inout SplitMix64) -> Int {
        guard upperBound > 1 else { return 0 }
        return Int(rng.next() % UInt64(upperBound))
    }
}

public enum VisionJEPAReference: Sendable {
    public static func smoothL1Reference(
        predicted: [Double],
        target: [Double],
        beta: Double = 1.0
    ) throws(BasaltError) -> Double {
        guard predicted.count == target.count, !predicted.isEmpty else {
            throw .invalidRequestStructure(details: "vision_jepa: smoothL1Reference requires non-empty equal-length vectors")
        }
        guard beta.isFinite, beta > 0.0 else {
            throw .invalidRequestStructure(details: "vision_jepa: smoothL1Reference requires finite beta > 0")
        }
        var sum = 0.0
        for index in predicted.indices {
            let diff = abs(predicted[index] - target[index])
            if diff < beta {
                sum += 0.5 * diff * diff / beta
            } else {
                sum += diff - 0.5 * beta
            }
        }
        return sum / Double(predicted.count)
    }

    public static func emaUpdateReference(
        target: [Double],
        context: [Double],
        momentum: Double
    ) throws(BasaltError) -> [Double] {
        guard target.count == context.count else {
            throw .invalidRequestStructure(details: "vision_jepa: emaUpdateReference requires equal-length vectors")
        }
        guard momentum.isFinite, momentum >= 0.0, momentum <= 1.0 else {
            throw .invalidRequestStructure(details: "vision_jepa: emaUpdateReference requires finite momentum in [0, 1]")
        }
        let complement = 1.0 - momentum
        var updated: [Double] = []
        updated.reserveCapacity(target.count)
        for index in target.indices {
            updated.append(momentum * target[index] + complement * context[index])
        }
        return updated
    }
}
