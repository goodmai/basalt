import Foundation

public enum DrafterTailResidency: Sendable, Equatable {
    case deviceResident
    case hostResident
    case missing
}

public enum ContinuityCheckpointKind: Sendable, Equatable {
    case terminalPostGeneration
    case promptBoundary
    case none
}

public struct ContinuityCostModel: Sendable, Equatable {
    public let hostPrimingCostPerToken: Double
    public let devicePrefillCostPerToken: Double
    public let largeAppendedThreshold: Int

    public init(
        hostPrimingCostPerToken: Double = 14.0,
        devicePrefillCostPerToken: Double = 1.0,
        largeAppendedThreshold: Int = 1024
    ) {
        self.hostPrimingCostPerToken = hostPrimingCostPerToken
        self.devicePrefillCostPerToken = devicePrefillCostPerToken
        self.largeAppendedThreshold = max(1, largeAppendedThreshold)
    }

    public static let standard = ContinuityCostModel()
}

public struct DrafterContinuityInput: Sendable, Equatable {
    public let checkpointKind: ContinuityCheckpointKind
    public let tailResidency: DrafterTailResidency
    public let reusedTokens: Int
    public let appendedTokens: Int
    public let promptBoundaryTokens: Int
    public let costModel: ContinuityCostModel

    public init(
        checkpointKind: ContinuityCheckpointKind,
        tailResidency: DrafterTailResidency,
        reusedTokens: Int,
        appendedTokens: Int,
        promptBoundaryTokens: Int,
        costModel: ContinuityCostModel = .standard
    ) {
        self.checkpointKind = checkpointKind
        self.tailResidency = tailResidency
        self.reusedTokens = max(0, reusedTokens)
        self.appendedTokens = max(0, appendedTokens)
        self.promptBoundaryTokens = max(0, promptBoundaryTokens)
        self.costModel = costModel
    }
}

public enum DrafterContinuityDecision: Sendable, Equatable {
    case keepCheckpointDevicePrimed
    case fallbackToPromptBoundary(targetTokens: Int, reason: String)
    case rePrefillFromScratch(reason: String)

    public var shouldEvictTerminalCheckpoint: Bool {
        switch self {
        case .keepCheckpointDevicePrimed: false
        case .fallbackToPromptBoundary, .rePrefillFromScratch: true
        }
    }

    public var usesPromptBoundaryFallback: Bool {
        if case .fallbackToPromptBoundary = self { return true }
        return false
    }
}

public enum DrafterPrefillContinuityGuard {
    public static let defaultLargeAppendedThreshold = 1024

    public static func evaluate(_ input: DrafterContinuityInput) -> DrafterContinuityDecision {
        guard input.checkpointKind != .none, input.reusedTokens > 0 else {
            return .rePrefillFromScratch(reason: "no reusable checkpoint")
        }
        if input.tailResidency == .deviceResident {
            return .keepCheckpointDevicePrimed
        }
        let hasBoundary = input.promptBoundaryTokens > 0 && input.promptBoundaryTokens < input.reusedTokens
        if input.checkpointKind == .terminalPostGeneration,
           input.appendedTokens > input.costModel.largeAppendedThreshold {
            let hostCost = Double(input.appendedTokens) * input.costModel.hostPrimingCostPerToken
            if hasBoundary {
                let tailTokens = max(0, input.reusedTokens + input.appendedTokens - input.promptBoundaryTokens)
                let boundaryCost = Double(tailTokens) * input.costModel.devicePrefillCostPerToken
                if boundaryCost < hostCost {
                    return .fallbackToPromptBoundary(
                        targetTokens: input.promptBoundaryTokens,
                        reason: "preferring prompt-boundary snapshot over host-side drafter priming for \(input.appendedTokens) appended tokens (#586)"
                    )
                }
            }
            let fullCost = Double(input.reusedTokens + input.appendedTokens) * input.costModel.devicePrefillCostPerToken
            if fullCost < hostCost {
                return .rePrefillFromScratch(
                    reason: "preferring fresh device prefill over host-side drafter priming for \(input.appendedTokens) appended tokens (#586)"
                )
            }
        }
        if input.tailResidency == .missing, input.checkpointKind == .terminalPostGeneration {
            if hasBoundary {
                return .fallbackToPromptBoundary(
                    targetTokens: input.promptBoundaryTokens,
                    reason: "terminal checkpoint missing device-resident drafter tail (#586)"
                )
            }
            return .rePrefillFromScratch(reason: "terminal checkpoint missing device-resident drafter tail")
        }
        return .keepCheckpointDevicePrimed
    }
}
