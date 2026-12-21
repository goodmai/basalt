import Foundation

public enum Wan22NoiseExpert: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case highNoiseLayout = "high_noise_layout"
    case lowNoiseDetail = "low_noise_detail"
}

public struct Wan22SNRScheduleConfig: Sendable, Codable, Equatable, Hashable {
    public static let defaultBoundaryTimestep: Float = 0.875
    public static let defaultShift: Float = 5.0

    public var snrBoundaryTimestep: Float
    public var useLogSNRThreshold: Bool
    public var logSNRThreshold: Float
    public var shift: Float

    public init(
        snrBoundaryTimestep: Float = Self.defaultBoundaryTimestep,
        useLogSNRThreshold: Bool = false,
        logSNRThreshold: Float? = nil,
        shift: Float = Self.defaultShift
    ) {
        self.snrBoundaryTimestep = snrBoundaryTimestep
        self.useLogSNRThreshold = useLogSNRThreshold
        self.logSNRThreshold = logSNRThreshold ?? Wan22SNRRouterCore.flowMatchingLogSNR(timestep: snrBoundaryTimestep)
        self.shift = shift
    }

    public func validated() throws(BasaltError) -> Wan22SNRScheduleConfig {
        guard snrBoundaryTimestep.isFinite, snrBoundaryTimestep > 0, snrBoundaryTimestep < 1 else {
            throw .invalidRequestStructure(
                details: "Wan 2.2 snrBoundaryTimestep must be finite and in (0, 1), got \(snrBoundaryTimestep)"
            )
        }
        guard shift.isFinite, shift > 0 else {
            throw .invalidRequestStructure(
                details: "Wan 2.2 flow-matching shift must be finite and > 0, got \(shift)"
            )
        }
        guard logSNRThreshold.isFinite else {
            throw .invalidRequestStructure(
                details: "Wan 2.2 logSNRThreshold must be finite, got \(logSNRThreshold)"
            )
        }
        return self
    }
}

public struct Wan22DenoiseStepDecision: Sendable, Codable, Equatable, Hashable {
    public let stepIndex: Int
    public let timestep: Float
    public let nextTimestep: Float
    public let logSNR: Float
    public let expert: Wan22NoiseExpert
    public let isSwitchStep: Bool

    public var dt: Float {
        timestep - nextTimestep
    }

    public init(
        stepIndex: Int,
        timestep: Float,
        nextTimestep: Float,
        logSNR: Float,
        expert: Wan22NoiseExpert,
        isSwitchStep: Bool
    ) {
        self.stepIndex = stepIndex
        self.timestep = timestep
        self.nextTimestep = nextTimestep
        self.logSNR = logSNR
        self.expert = expert
        self.isSwitchStep = isSwitchStep
    }
}

public struct Wan22SNRSchedulePlan: Sendable, Codable, Equatable, Hashable {
    public let config: Wan22SNRScheduleConfig
    public let decisions: [Wan22DenoiseStepDecision]
    public let switchStepIndex: Int?
    public let highNoiseStepCount: Int
    public let lowNoiseStepCount: Int

    public init(config: Wan22SNRScheduleConfig, decisions: [Wan22DenoiseStepDecision]) {
        self.config = config
        self.decisions = decisions
        self.switchStepIndex = decisions.switchStepIndex
        self.highNoiseStepCount = decisions.highNoiseStepCount
        self.lowNoiseStepCount = decisions.lowNoiseStepCount
    }
}

public enum Wan22SNRRouterCore {
    public static func flowMatchingLogSNR(timestep: Float) -> Float {
        guard !timestep.isNaN else { return .nan }
        let eps = 1e-6
        let clamped = min(max(Double(timestep), eps), 1.0 - eps)
        return Float(2.0 * Foundation.log((1.0 - clamped) / clamped))
    }

    public static let maxDenoiseSteps = 4096

    public static func shiftedFlowTimesteps(
        numSteps: Int,
        shift: Float = Wan22SNRScheduleConfig.defaultShift
    ) throws(BasaltError) -> [Float] {
        guard numSteps > 0, numSteps <= maxDenoiseSteps else {
            throw .invalidRequestStructure(details: "Wan 2.2 numSteps must be in 1...\(maxDenoiseSteps), got \(numSteps)")
        }
        guard shift.isFinite, shift > 0 else {
            throw .invalidRequestStructure(details: "Wan 2.2 flow-matching shift must be finite and > 0, got \(shift)")
        }
        let s = Double(shift)
        let denom = Double(numSteps)
        var timesteps: [Float] = []
        timesteps.reserveCapacity(numSteps)
        for idx in 0 ..< numSteps {
            let u = 1.0 - Double(idx) / denom
            let denominator = (1.0 - u) + s * u
            guard denominator.isFinite, denominator > 0 else {
                throw .invalidRequestStructure(
                    details: "Wan 2.2 flow-matching shift denominator non-positive or non-finite for shift \(shift)"
                )
            }
            let shifted = (s * u) / denominator
            guard shifted.isFinite, shifted >= 0.0, shifted <= 1.0 else {
                throw .invalidRequestStructure(
                    details: "Wan 2.2 shifted timestep \(shifted) out of 0...1 range for shift \(shift)"
                )
            }
            timesteps.append(Float(shifted))
        }
        return timesteps
    }

    public static func selectExpert(
        timestep: Float,
        config: Wan22SNRScheduleConfig = Wan22SNRScheduleConfig()
    ) -> Wan22NoiseExpert {
        if config.useLogSNRThreshold {
            let logSNR = flowMatchingLogSNR(timestep: timestep)
            return logSNR <= config.logSNRThreshold ? .highNoiseLayout : .lowNoiseDetail
        }
        return timestep >= config.snrBoundaryTimestep ? .highNoiseLayout : .lowNoiseDetail
    }

    public static func planDenoisingSchedule(
        numSteps: Int,
        config: Wan22SNRScheduleConfig = Wan22SNRScheduleConfig()
    ) throws(BasaltError) -> [Wan22DenoiseStepDecision] {
        let validConfig = try config.validated()
        let timesteps = try shiftedFlowTimesteps(numSteps: numSteps, shift: validConfig.shift)
        var decisions: [Wan22DenoiseStepDecision] = []
        decisions.reserveCapacity(timesteps.count)
        var previousExpert: Wan22NoiseExpert?
        for idx in timesteps.indices {
            let t = timesteps[idx]
            let nextT: Float = idx + 1 < timesteps.count ? timesteps[idx + 1] : 0.0
            let expert = selectExpert(timestep: t, config: validConfig)
            let isSwitch = previousExpert == .highNoiseLayout && expert == .lowNoiseDetail
            decisions.append(
                Wan22DenoiseStepDecision(
                    stepIndex: idx,
                    timestep: t,
                    nextTimestep: nextT,
                    logSNR: flowMatchingLogSNR(timestep: t),
                    expert: expert,
                    isSwitchStep: isSwitch
                )
            )
            previousExpert = expert
        }
        return decisions
    }
}

extension Collection where Element == Wan22DenoiseStepDecision {
    public var switchStepIndex: Int? {
        first(where: \.isSwitchStep)?.stepIndex
    }

    public var highNoiseStepCount: Int {
        count(where: { $0.expert == .highNoiseLayout })
    }

    public var lowNoiseStepCount: Int {
        count(where: { $0.expert == .lowNoiseDetail })
    }
}

extension VideoModelDescriptor {
    public var isWan22DualExpert: Bool {
        family == .moeVideoDiT && (!supportsJointAudio || id.lowercased().contains("wan"))
    }
}
