import Foundation

public enum SoftDisableError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidLayer(Int)
    case invalidExpert(layer: Int, expert: Int, numExperts: Int)
    case insufficientSurvivingExperts(layer: Int, surviving: Int, required: Int)
    case nonFiniteParameter(String)
    case emptyCalibrationInput(String)
    case collapseGuardTriggered(String)
    case overlayAlreadyActive(path: String)
    case overlayNotFound(String)
    case liveModuleMismatch(path: String)
    case weightMutationDetected(String)
    case dimensionMismatch(expected: Int, actual: Int, context: String)
    case missingRouterModule(layer: Int)
    case overlappingSteerSets(layer: Int, overlap: [Int])

    public var description: String {
        switch self {
        case .invalidLayer(let layer):
            return "soft-disable: invalid layer index \(layer)"
        case .invalidExpert(let layer, let expert, let numExperts):
            return "soft-disable: expert \(expert) out of range 0..<\(numExperts) at layer \(layer)"
        case .insufficientSurvivingExperts(let layer, let surviving, let required):
            return "soft-disable: layer \(layer) has \(surviving) surviving experts, below required \(required)"
        case .nonFiniteParameter(let detail):
            return "soft-disable: non-finite parameter (\(detail))"
        case .emptyCalibrationInput(let detail):
            return "soft-disable: empty calibration input (\(detail))"
        case .collapseGuardTriggered(let reason):
            return "soft-disable: collapse guard triggered (\(reason))"
        case .overlayAlreadyActive(let path):
            return "soft-disable: router at \(path) already carries an active soft-disable overlay"
        case .overlayNotFound(let id):
            return "soft-disable: overlay \(id) is not active or was already undone"
        case .liveModuleMismatch(let path):
            return "soft-disable: live module at \(path) no longer matches installed overlay wrapper"
        case .weightMutationDetected(let detail):
            return "soft-disable: unexpected weight parameter mutation (\(detail))"
        case .dimensionMismatch(let expected, let actual, let context):
            return "soft-disable: dimension mismatch in \(context) (expected \(expected), got \(actual))"
        case .missingRouterModule(let layer):
            return "soft-disable: no MoE router module found at layer \(layer)"
        case .overlappingSteerSets(let layer, let overlap):
            return "soft-disable: overlapping activate/deactivate experts \(overlap) at layer \(layer)"
        }
    }
}

public enum MaskFloorMode: Sendable, Codable, Equatable {
    case negativeInfinity
    case fp16SafeFinite
    case finiteFloor(Float)

    public static let fp32SafeFloor: Float = -1e9
    public static let fp16SafeFloor: Float = -65_504.0

    public func resolvedFloor(isFP16: Bool) -> Float {
        switch self {
        case .negativeInfinity:
            return -Float.infinity
        case .fp16SafeFinite:
            return isFP16 ? Self.fp16SafeFloor : Self.fp32SafeFloor
        case .finiteFloor(let value):
            let bounded = -abs(value)
            return isFP16 ? max(bounded, Self.fp16SafeFloor) : bounded
        }
    }

    public func validate() throws(SoftDisableError) {
        if case .finiteFloor(let value) = self {
            guard value.isFinite, value < 0 else {
                throw .nonFiniteParameter("finiteFloor must be finite and negative, got \(value)")
            }
        }
    }
}

public enum TrainedScalePolicy: String, Sendable, Codable, Equatable {
    case preservePostTopKRenormalization
    case preserveUnnormalizedScale
}

public struct CollapseGuardPolicy: Sendable, Codable, Equatable {
    public var minSurvivingExperts: Int
    public var maxAllowedKL: Double
    public var maxPerplexityRatio: Double
    public var minSurvivingEntropyRatio: Double
    public var failClosedOnError: Bool

    public init(
        minSurvivingExperts: Int = 1,
        maxAllowedKL: Double = 10.0,
        maxPerplexityRatio: Double = 5.0,
        minSurvivingEntropyRatio: Double = 0.01,
        failClosedOnError: Bool = true
    ) {
        self.minSurvivingExperts = minSurvivingExperts
        self.maxAllowedKL = maxAllowedKL
        self.maxPerplexityRatio = maxPerplexityRatio
        self.minSurvivingEntropyRatio = minSurvivingEntropyRatio
        self.failClosedOnError = failClosedOnError
    }

    public func validate() throws(SoftDisableError) {
        guard minSurvivingExperts >= 1 else {
            throw .collapseGuardTriggered("minSurvivingExperts must be >= 1")
        }
        guard maxAllowedKL.isFinite, maxAllowedKL >= 0 else {
            throw .nonFiniteParameter("maxAllowedKL")
        }
        guard maxPerplexityRatio.isFinite, maxPerplexityRatio >= 1.0 else {
            throw .nonFiniteParameter("maxPerplexityRatio")
        }
        guard minSurvivingEntropyRatio.isFinite, minSurvivingEntropyRatio >= 0, minSurvivingEntropyRatio <= 1.0 else {
            throw .nonFiniteParameter("minSurvivingEntropyRatio")
        }
    }
}

public struct SoftDisableLayerOptions: Sendable, Codable, Equatable {
    public var trainedScalePolicy: TrainedScalePolicy
    public var collapsePolicy: CollapseGuardPolicy

    public init(
        trainedScalePolicy: TrainedScalePolicy = .preservePostTopKRenormalization,
        collapsePolicy: CollapseGuardPolicy = CollapseGuardPolicy()
    ) {
        self.trainedScalePolicy = trainedScalePolicy
        self.collapsePolicy = collapsePolicy
    }
}

public struct GRIPRouterOverlay: Sendable, Codable, Equatable {
    public var hiddenDim: Int
    public var projectedDirections: [Int: [Float]]
    public var expertBiases: [Int: Float]
    public var strength: Float
    public var hardMaskExperts: [Int]
    public var floor: MaskFloorMode

    public init(
        hiddenDim: Int,
        projectedDirections: [Int: [Float]],
        expertBiases: [Int: Float] = [:],
        strength: Float = 8.0,
        hardMaskExperts: [Int] = [],
        floor: MaskFloorMode = .fp16SafeFinite
    ) {
        self.hiddenDim = hiddenDim
        self.projectedDirections = projectedDirections
        self.expertBiases = expertBiases
        self.strength = strength
        self.hardMaskExperts = Array(Set(hardMaskExperts)).sorted()
        self.floor = floor
    }

    public func validate(layer: Int, numExperts: Int) throws(SoftDisableError) {
        guard hiddenDim > 0 else {
            throw .dimensionMismatch(expected: 1, actual: hiddenDim, context: "GRIP hiddenDim")
        }
        guard strength.isFinite, strength >= 0 else {
            throw .nonFiniteParameter("GRIP strength")
        }
        try floor.validate()
        for (expert, direction) in projectedDirections {
            guard (0 ..< numExperts).contains(expert) else {
                throw .invalidExpert(layer: layer, expert: expert, numExperts: numExperts)
            }
            guard direction.count == hiddenDim else {
                throw .dimensionMismatch(expected: hiddenDim, actual: direction.count, context: "GRIP direction[\(expert)]")
            }
            guard direction.allSatisfy(\.isFinite) else {
                throw .nonFiniteParameter("GRIP direction[\(expert)]")
            }
        }
        for (expert, bias) in expertBiases {
            guard (0 ..< numExperts).contains(expert) else {
                throw .invalidExpert(layer: layer, expert: expert, numExperts: numExperts)
            }
            guard bias.isFinite else {
                throw .nonFiniteParameter("GRIP bias[\(expert)]")
            }
        }
        for expert in hardMaskExperts {
            guard (0 ..< numExperts).contains(expert) else {
                throw .invalidExpert(layer: layer, expert: expert, numExperts: numExperts)
            }
        }
    }
}

public struct MoTEGateSpec: Sendable, Codable, Equatable {
    public var threshold: Float
    public var sharpness: Float
    public var suppressionStrength: Float
    public var hardMaskWhenTriggered: Bool
    public var floor: MaskFloorMode

    public init(
        threshold: Float = 0.0,
        sharpness: Float = 6.0,
        suppressionStrength: Float = 16.0,
        hardMaskWhenTriggered: Bool = false,
        floor: MaskFloorMode = .fp16SafeFinite
    ) {
        self.threshold = threshold
        self.sharpness = sharpness
        self.suppressionStrength = suppressionStrength
        self.hardMaskWhenTriggered = hardMaskWhenTriggered
        self.floor = floor
    }

    public func validate() throws(SoftDisableError) {
        guard threshold.isFinite, sharpness.isFinite, sharpness >= 0,
              suppressionStrength.isFinite, suppressionStrength >= 0
        else {
            throw .nonFiniteParameter("MoTE gate parameters")
        }
        try floor.validate()
    }
}

public struct MoTEConditionalRoutingMask: Sendable, Codable, Equatable {
    public var targetExperts: [Int]
    public var triggerDirection: [Float]
    public var gate: MoTEGateSpec

    public init(
        targetExperts: [Int],
        triggerDirection: [Float],
        gate: MoTEGateSpec = MoTEGateSpec()
    ) {
        self.targetExperts = Array(Set(targetExperts)).sorted()
        self.triggerDirection = triggerDirection
        self.gate = gate
    }

    public func validate(layer: Int, numExperts: Int) throws(SoftDisableError) {
        guard !triggerDirection.isEmpty, triggerDirection.allSatisfy(\.isFinite) else {
            throw .nonFiniteParameter("MoTE triggerDirection")
        }
        try gate.validate()
        for expert in targetExperts {
            guard (0 ..< numExperts).contains(expert) else {
                throw .invalidExpert(layer: layer, expert: expert, numExperts: numExperts)
            }
        }
    }
}

public enum RouterInterventionMode: Sendable, Codable, Equatable {
    case hardMask(floor: MaskFloorMode = .fp16SafeFinite)
    case softScale(scales: [Int: Float], floor: MaskFloorMode = .fp16SafeFinite)
    case steerMoE(deactivate: [Int], activate: [Int], marginEps: Float = 1.0)
    case expertForcing(targetExperts: [Int], forcePenalty: Float = 1e9)
    case gripGentle(GRIPRouterOverlay)
    case moteConditional(MoTEConditionalRoutingMask)

    public var modeLabel: String {
        switch self {
        case .hardMask: "hard_mask"
        case .softScale: "soft_scale"
        case .steerMoE: "steer_moe"
        case .expertForcing: "expert_forcing"
        case .gripGentle: "grip_gentle"
        case .moteConditional: "mote_conditional"
        }
    }
}

public struct SoftDisableLayerSpec: Sendable, Codable, Equatable {
    public var layerIndex: Int
    public var numExperts: Int
    public var topK: Int
    public var disabledExperts: [Int]
    public var mode: RouterInterventionMode
    public var options: SoftDisableLayerOptions

    public var trainedScalePolicy: TrainedScalePolicy { options.trainedScalePolicy }
    public var collapsePolicy: CollapseGuardPolicy { options.collapsePolicy }

    public init(
        layerIndex: Int,
        numExperts: Int,
        topK: Int,
        disabledExperts: [Int] = [],
        mode: RouterInterventionMode = .hardMask(),
        options: SoftDisableLayerOptions = SoftDisableLayerOptions()
    ) {
        self.layerIndex = layerIndex
        self.numExperts = numExperts
        self.topK = topK
        self.disabledExperts = Array(Set(disabledExperts)).sorted()
        self.mode = mode
        self.options = options
    }

    public var effectiveHardDisabledExperts: [Int] {
        var disabled = Set(disabledExperts)
        switch mode {
        case .hardMask:
            break
        case .softScale(let scales, _):
            for (expert, scale) in scales where scale == 0 { disabled.insert(expert) }
        case .steerMoE(let deactivate, _, _):
            disabled.formUnion(deactivate)
        case .expertForcing(let targets, _):
            disabled.formUnion(targets)
        case .gripGentle(let grip):
            disabled.formUnion(grip.hardMaskExperts)
        case .moteConditional(let rule):
            if rule.gate.hardMaskWhenTriggered { disabled.formUnion(rule.targetExperts) }
        }
        return disabled.sorted()
    }

    public func validate() throws(SoftDisableError) {
        guard layerIndex >= 0 else { throw .invalidLayer(layerIndex) }
        guard numExperts >= 1, topK >= 1, topK <= numExperts else {
            throw .insufficientSurvivingExperts(layer: layerIndex, surviving: numExperts, required: max(topK, 1))
        }
        try options.collapsePolicy.validate()
        try validateExpertIndices(disabledExperts)
        try validateMode()
        let requiredSurviving = max(topK, options.collapsePolicy.minSurvivingExperts)
        let surviving = numExperts - effectiveHardDisabledExperts.count
        guard surviving >= requiredSurviving else {
            throw .insufficientSurvivingExperts(layer: layerIndex, surviving: surviving, required: requiredSurviving)
        }
    }

    private func validateMode() throws(SoftDisableError) {
        switch mode {
        case .hardMask(let floor):
            try floor.validate()
        case .softScale(let scales, let floor):
            try validateSoftScale(scales, floor: floor)
        case .steerMoE(let deactivate, let activate, let marginEps):
            try validateSteerMoE(deactivate: deactivate, activate: activate, marginEps: marginEps)
        case .expertForcing(let targets, let penalty):
            try validateExpertForcing(targets: targets, penalty: penalty)
        case .gripGentle(let grip):
            try grip.validate(layer: layerIndex, numExperts: numExperts)
        case .moteConditional(let rule):
            try rule.validate(layer: layerIndex, numExperts: numExperts)
        }
    }

    private func validateSoftScale(_ scales: [Int: Float], floor: MaskFloorMode) throws(SoftDisableError) {
        try floor.validate()
        for (expert, scale) in scales {
            guard (0 ..< numExperts).contains(expert) else {
                throw .invalidExpert(layer: layerIndex, expert: expert, numExperts: numExperts)
            }
            guard scale.isFinite, scale >= 0 else {
                throw .nonFiniteParameter("softScale[\(expert)]=\(scale)")
            }
        }
    }

    private func validateSteerMoE(deactivate: [Int], activate: [Int], marginEps: Float) throws(SoftDisableError) {
        guard marginEps.isFinite, marginEps >= 0 else { throw .nonFiniteParameter("SteerMoE marginEps") }
        try validateExpertIndices(deactivate + activate)
        let overlap = Set(deactivate).intersection(Set(activate)).sorted()
        if !overlap.isEmpty {
            throw .overlappingSteerSets(layer: layerIndex, overlap: overlap)
        }
    }

    private func validateExpertForcing(targets: [Int], penalty: Float) throws(SoftDisableError) {
        guard penalty.isFinite, penalty > 0 else { throw .nonFiniteParameter("expertForcing penalty") }
        try validateExpertIndices(targets)
    }

    private func validateExpertIndices(_ experts: [Int]) throws(SoftDisableError) {
        for expert in experts {
            guard (0 ..< numExperts).contains(expert) else {
                throw .invalidExpert(layer: layerIndex, expert: expert, numExperts: numExperts)
            }
        }
    }
}

public struct SoftDisablePlan: Sendable, Codable, Equatable {
    public var overlayID: String
    public var layers: [SoftDisableLayerSpec]

    public init(overlayID: String = UUID().uuidString, layers: [SoftDisableLayerSpec]) {
        self.overlayID = overlayID
        self.layers = layers
    }

    public func validated() throws(SoftDisableError) -> SoftDisablePlan {
        guard !overlayID.isEmpty else {
            throw .overlayNotFound("empty overlayID")
        }
        guard !layers.isEmpty else {
            throw .emptyCalibrationInput("SoftDisablePlan must target at least one layer")
        }
        var seenLayers: Set<Int> = []
        for spec in layers {
            guard seenLayers.insert(spec.layerIndex).inserted else {
                throw .overlayAlreadyActive(path: "layer.\(spec.layerIndex)")
            }
            try spec.validate()
        }
        return self
    }
}
