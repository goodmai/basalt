import Foundation

public enum MLPActivationKind: String, Sendable, Codable, Equatable, CaseIterable {
    case swiglu
    case geglu

    public func activation(_ x: Double) -> Double {
        switch self {
        case .swiglu:
            return x * Self.sigmoid(x)
        case .geglu:
            let coeff = (2.0 / Double.pi).squareRoot()
            let inner = coeff * (x + 0.044715 * x * x * x)
            return 0.5 * x * (1.0 + Foundation.tanh(inner))
        }
    }

    public func gain(gateSharpness k: Double) -> Double {
        activation(k)
    }

    public func normalizedResponse(projection z: Double, gateSharpness k: Double) -> Double {
        let g = gain(gateSharpness: k)
        guard g.isFinite, abs(g) > 1e-18 else { return 0 }
        return (activation(k * z) * z) / g
    }

    private static func sigmoid(_ x: Double) -> Double {
        if x >= 0 {
            return 1.0 / (1.0 + Foundation.exp(-x))
        }
        let ex = Foundation.exp(x)
        return ex / (1.0 + ex)
    }
}

public enum NeuronImplantExactness: Sendable, Codable, Equatable {
    case exact
    case requantized(bits: Int, groupSize: Int)
}

public struct SwiGLUNeuronSpec: Sendable, Codable, Equatable {
    public static let gateSharpnessRange: ClosedRange<Float> = 1.0 ... 16.0
    public static let defaultGateSharpness: Float = 4.0
    public static let defaultMaxCollateralRelativeError: Float = 0.25
    public static let maxAutoScaleCandidates = 8

    public var donorIndex: Int?
    public var gateSharpness: Float
    public var autoScaleCandidates: [Float]?
    public var maxCollateralRelativeError: Float?

    public init(
        donorIndex: Int? = nil,
        gateSharpness: Float = Self.defaultGateSharpness,
        autoScaleCandidates: [Float]? = nil,
        maxCollateralRelativeError: Float? = nil
    ) {
        self.donorIndex = donorIndex
        self.gateSharpness = gateSharpness
        self.autoScaleCandidates = autoScaleCandidates
        self.maxCollateralRelativeError = maxCollateralRelativeError
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.donorIndex = try container.decodeIfPresent(Int.self, forKey: .donorIndex)
        self.gateSharpness = try container.decodeIfPresent(Float.self, forKey: .gateSharpness) ?? Self.defaultGateSharpness
        self.autoScaleCandidates = try container.decodeIfPresent([Float].self, forKey: .autoScaleCandidates)
        self.maxCollateralRelativeError = try container.decodeIfPresent(Float.self, forKey: .maxCollateralRelativeError)
    }

    public func validate() throws(BasaltError) {
        try SwiGLUNeuronImplantCore.validateGateSharpness(gateSharpness)
        if let donorIndex, donorIndex < 0 {
            throw .invalidRequestStructure(details: "swiglu_neuron: donorIndex must be non-negative")
        }
        if let candidates = autoScaleCandidates {
            guard (1 ... Self.maxAutoScaleCandidates).contains(candidates.count),
                  candidates.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(
                    details: "swiglu_neuron: autoScaleCandidates must hold 1...\(Self.maxAutoScaleCandidates) finite values"
                )
            }
        }
        if let maxErr = maxCollateralRelativeError, !maxErr.isFinite || maxErr < 0 {
            throw .invalidRequestStructure(details: "swiglu_neuron: maxCollateralRelativeError must be finite and non-negative")
        }
    }

    enum CodingKeys: String, CodingKey {
        case donorIndex, gateSharpness, autoScaleCandidates, maxCollateralRelativeError
    }
}

public enum SteeringCommitMode: Sendable, Codable, Equatable {
    case rankOne
    case swigluNeuron(SwiGLUNeuronSpec)

    private enum CodingKeys: String, CodingKey {
        case kind
        case spec
    }

    private enum Kind: String, Codable {
        case rankOne = "rank_one"
        case swigluNeuron = "swiglu_neuron"
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try container.decode(Kind.self, forKey: .kind)
        switch kind {
        case .rankOne:
            self = .rankOne
        case .swigluNeuron:
            let spec = try container.decodeIfPresent(SwiGLUNeuronSpec.self, forKey: .spec) ?? SwiGLUNeuronSpec()
            self = .swigluNeuron(spec)
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .rankOne:
            try container.encode(Kind.rankOne, forKey: .kind)
        case .swigluNeuron(let spec):
            try container.encode(Kind.swigluNeuron, forKey: .kind)
            try container.encode(spec, forKey: .spec)
        }
    }
}

public struct ReadGateCalibration: Sendable, Codable, Equatable {
    public var readVector: [Float]
    public var meanOnProjection: Float
    public var maxAbsOffProjection: Float
    public var selectivityRatio: Float

    public init(
        readVector: [Float],
        meanOnProjection: Float,
        maxAbsOffProjection: Float,
        selectivityRatio: Float
    ) {
        self.readVector = readVector
        self.meanOnProjection = meanOnProjection
        self.maxAbsOffProjection = maxAbsOffProjection
        self.selectivityRatio = selectivityRatio
    }
}

public struct NeuronImplantPlan: Sendable, Equatable {
    public struct Geometry: Sendable, Equatable {
        public var activationGain: Float
        public var gateSharpness: Float
        public var scale: Float
        public var activation: MLPActivationKind

        public init(
            activationGain: Float,
            gateSharpness: Float,
            scale: Float,
            activation: MLPActivationKind
        ) {
            self.activationGain = activationGain
            self.gateSharpness = gateSharpness
            self.scale = scale
            self.activation = activation
        }
    }

    public var gateRow: [Float]
    public var upRow: [Float]
    public var downColumn: [Float]
    public var readVector: [Float]
    public var unitWriteVector: [Float]
    public var geometry: Geometry

    public var activationGain: Float { geometry.activationGain }
    public var gateSharpness: Float { geometry.gateSharpness }
    public var scale: Float { geometry.scale }
    public var activation: MLPActivationKind { geometry.activation }

    public init(
        gateRow: [Float],
        upRow: [Float],
        downColumn: [Float],
        readVector: [Float],
        unitWriteVector: [Float],
        geometry: Geometry
    ) {
        self.gateRow = gateRow
        self.upRow = upRow
        self.downColumn = downColumn
        self.readVector = readVector
        self.unitWriteVector = unitWriteVector
        self.geometry = geometry
    }
}

public struct NeuronImplantCollateralSummary: Sendable, Codable, Equatable {
    public var exactness: NeuronImplantExactness
    public var collateralRelativeError: Float
    public var collateralMaxAbsError: Float
    public var groupIndex: Int?
    public var groupSize: Int?

    public init(
        exactness: NeuronImplantExactness,
        collateralRelativeError: Float = 0,
        collateralMaxAbsError: Float = 0,
        groupIndex: Int? = nil,
        groupSize: Int? = nil
    ) {
        self.exactness = exactness
        self.collateralRelativeError = collateralRelativeError
        self.collateralMaxAbsError = collateralMaxAbsError
        self.groupIndex = groupIndex
        self.groupSize = groupSize
    }
}

public struct AutoScaleTrial: Sendable, Equatable {
    public var scale: Float
    public var onShift: Float
    public var offMaxKL: Float

    public init(scale: Float, onShift: Float, offMaxKL: Float) {
        self.scale = scale
        self.onShift = onShift
        self.offMaxKL = offMaxKL
    }
}

public enum SwiGLUNeuronImplantCore: Sendable {
    public static let minReadOnDot: Double = 1e-6
    public static let selectivityEpsilon: Double = 1e-6

    public static func validateGateSharpness(_ gateSharpness: Float) throws(BasaltError) {
        guard gateSharpness.isFinite, SwiGLUNeuronSpec.gateSharpnessRange.contains(gateSharpness) else {
            throw .invalidRequestStructure(
                details: "gateSharpness must be finite and lie in \(SwiGLUNeuronSpec.gateSharpnessRange), got \(gateSharpness)"
            )
        }
    }

    public static func calibrateReadGate(
        on: [Float],
        off: [Float]
    ) throws(BasaltError) -> ReadGateCalibration {
        try validateVectorPair(on: on, off: off)
        var d = zip(on, off).map { Double($0) - Double($1) }
        let offNormSq = dotDouble(off, off)
        if offNormSq > 1e-18 {
            let proj = dotMixed(d, off) / offNormSq
            for i in d.indices {
                d[i] -= Double(off[i]) * proj
            }
        }
        return try finalizeReadGate(direction: d, on: on, offSamples: [off])
    }

    public static func calibrateReadGate(
        on: [Float],
        off: [Float],
        nullspace: CognitiveNullspace,
        offSamples: [[Float]] = []
    ) throws(BasaltError) -> ReadGateCalibration {
        try validateVectorPair(on: on, off: off)
        let rawDiff = zip(on, off).map { $0 - $1 }
        let projected = try nullspace.project(rawDiff)
        let d = projected.map(Double.init)
        let samples = offSamples.isEmpty ? [off] : offSamples
        return try finalizeReadGate(direction: d, on: on, offSamples: samples)
    }

    public static func evaluateSelectivity(
        readVector: [Float],
        onSamples: [[Float]],
        offSamples: [[Float]]
    ) -> ReadGateCalibration {
        let onDots = onSamples.map { dotFloat(readVector, $0) }
        let meanOn = onDots.isEmpty ? 0.0 : onDots.reduce(0.0, +) / Double(onDots.count)
        let maxAbsOff = offSamples.reduce(0.0) { acc, sample in
            max(acc, abs(dotFloat(readVector, sample)))
        }
        let ratio = meanOn / max(selectivityEpsilon, maxAbsOff)
        return ReadGateCalibration(
            readVector: readVector,
            meanOnProjection: Float(meanOn),
            maxAbsOffProjection: Float(maxAbsOff),
            selectivityRatio: Float(ratio.isFinite ? ratio : 0.0)
        )
    }

    public static func buildNeuronWeights(
        read: [Float],
        write: [Float],
        gateSharpness: Float = SwiGLUNeuronSpec.defaultGateSharpness,
        scale: Float,
        activation: MLPActivationKind = .swiglu
    ) throws(BasaltError) -> NeuronImplantPlan {
        try validateGateSharpness(gateSharpness)
        guard scale.isFinite else {
            throw .invalidRequestStructure(details: "neuron implant scale must be finite")
        }
        guard !read.isEmpty, read.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "neuron implant read vector must be non-empty and finite")
        }
        guard !write.isEmpty, write.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "neuron implant write vector must be non-empty and finite")
        }
        let writeNorm = dotDouble(write, write).squareRoot()
        guard writeNorm.isFinite, writeNorm > 1e-12 else {
            throw .invalidRequestStructure(details: "neuron implant write vector has zero norm")
        }
        let k = Double(gateSharpness)
        let alpha = activation.gain(gateSharpness: k)
        guard alpha.isFinite, alpha > 1e-12 else {
            throw .invalidRequestStructure(details: "activation gain is non-positive for gateSharpness \(gateSharpness)")
        }
        let unitWrite = write.map { Float(Double($0) / writeNorm) }
        let gateRow = read.map { Float(k * Double($0)) }
        let downFactor = Double(scale) / alpha
        let downColumn = unitWrite.map { Float(downFactor * Double($0)) }
        return NeuronImplantPlan(
            gateRow: gateRow,
            upRow: read,
            downColumn: downColumn,
            readVector: read,
            unitWriteVector: unitWrite,
            geometry: NeuronImplantPlan.Geometry(
                activationGain: Float(alpha),
                gateSharpness: gateSharpness,
                scale: scale,
                activation: activation
            )
        )
    }

    public static func rankDonorNeurons(
        maxAbsActivations: [Double],
        downColumnNorms: [Double],
        topK: Int
    ) -> [DonorNeuronCandidate] {
        let count = min(maxAbsActivations.count, downColumnNorms.count)
        guard count > 0, topK > 0 else { return [] }
        var entries: [(index: Int, score: Double, maxAct: Double, colNorm: Double)] = []
        entries.reserveCapacity(count)
        var finiteScores: [Double] = []
        finiteScores.reserveCapacity(count)
        for j in 0 ..< count {
            let act = maxAbsActivations[j]
            let norm = downColumnNorms[j]
            let valid = act.isFinite && norm.isFinite && act >= 0 && norm >= 0
            let score = valid ? act * norm : Double.greatestFiniteMagnitude
            if valid, score.isFinite {
                finiteScores.append(score)
            }
            entries.append((j, score, valid ? act : 0, valid ? norm : 0))
        }
        let median = computeMedian(finiteScores)
        entries.sort { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score < rhs.score }
            return lhs.index < rhs.index
        }
        return entries.prefix(topK).map { item in
            let safeScore = item.score.isFinite ? item.score : 0
            let relative = median > 1e-18 ? safeScore / median : 0.0
            return DonorNeuronCandidate(
                neuronIndex: item.index,
                weightedScore: safeScore,
                maxAbsActivation: item.maxAct,
                downColumnNorm: item.colNorm,
                layerMedianScore: median,
                relativeToMedian: relative.isFinite ? relative : 0.0
            )
        }
    }

    public static func selectAutoScale(
        trials: [AutoScaleTrial],
        maxOffKL: Float,
        fallback: Float
    ) -> Float {
        let eligible = trials.filter { $0.scale.isFinite && $0.onShift.isFinite && $0.offMaxKL.isFinite && $0.offMaxKL <= maxOffKL }
        let pool = eligible.isEmpty ? trials.filter { $0.scale.isFinite && $0.onShift.isFinite && $0.offMaxKL.isFinite } : eligible
        guard let best = pool.max(by: { lhs, rhs in
            if lhs.onShift != rhs.onShift { return lhs.onShift < rhs.onShift }
            return lhs.offMaxKL > rhs.offMaxKL
        }) else {
            return fallback
        }
        return best.scale
    }
}

extension SwiGLUNeuronImplantCore {
    private static func validateVectorPair(on: [Float], off: [Float]) throws(BasaltError) {
        guard !on.isEmpty, on.count == off.count else {
            throw .invalidRequestStructure(details: "read-gate calibration requires non-empty equal-length on and off vectors")
        }
        guard on.allSatisfy(\.isFinite), off.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "read-gate calibration vectors must be finite")
        }
    }

    private static func finalizeReadGate(
        direction: [Double],
        on: [Float],
        offSamples: [[Float]]
    ) throws(BasaltError) -> ReadGateCalibration {
        let denom = dotMixed(direction, on)
        guard denom.isFinite, denom > minReadOnDot else {
            throw .invalidRequestStructure(
                details: "degenerate or collinear on/off read-gate inputs (read · on = \(denom) <= \(minReadOnDot))"
            )
        }
        let read = direction.map { Float($0 / denom) }
        guard read.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "read-gate normalization produced non-finite values")
        }
        return evaluateSelectivity(readVector: read, onSamples: [on], offSamples: offSamples)
    }

    private static func dotDouble(_ a: [Float], _ b: [Float]) -> Double {
        var sum = 0.0
        for i in 0 ..< min(a.count, b.count) {
            sum += Double(a[i]) * Double(b[i])
        }
        return sum
    }

    private static func dotMixed(_ a: [Double], _ b: [Float]) -> Double {
        var sum = 0.0
        for i in 0 ..< min(a.count, b.count) {
            sum += a[i] * Double(b[i])
        }
        return sum
    }

    private static func dotFloat(_ a: [Float], _ b: [Float]) -> Double {
        dotDouble(a, b)
    }

    private static func computeMedian(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0.0 }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        return sorted.count % 2 == 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid])
    }
}
