import BasaltCore

package enum MicroJevReadout: Sendable {
    case cartridge(MicroJevCartridge)
    case providedLogits
    case letter
    case linear(labels: [String]?)

    var path: String {
        switch self {
        case .cartridge(let spec): spec.task.rawValue
        case .providedLogits: "provided_logits"
        case .letter: "letter_readout"
        case .linear: "linear_head"
        }
    }

    package func enforceBinding(on decision: inout MicroJevDecision) {
        if case .cartridge(let spec) = self, spec.supports(decision.profile) {
            let original = decision.profile.labels
            let candidate = decision.topCandidateLabel.flatMap { original.firstIndex(of: $0) }
            decision.readoutLabels = spec.choices
            decision.predictedLabel = decision.predictedIndex.flatMap { spec.choices.indices.contains($0) ? spec.choices[$0] : nil }
            decision.topCandidateLabel = candidate.map { spec.choices[$0] }
            return
        }
        guard !decision.isFailClosed else { return }
        let reason: MicroJevFailureReason
        switch self {
        case .cartridge:
            reason = .invalidLabels
        case .providedLogits:
            return
        case .linear(let labels?):
            guard labels != decision.profile.labels else { return }
            reason = .invalidLabels
        case .letter, .linear(nil):
            guard decision.profile == .shellGuard else { return }
            reason = .unverifiedShellReadout
        }
        decision.action = decision.profile.failClosedAction
        decision.predictedLabel = nil
        decision.predictedIndex = nil
        decision.isFailClosed = true
        decision.failureReason = reason
        decision.telemetry.decision = decision.action
    }
}
