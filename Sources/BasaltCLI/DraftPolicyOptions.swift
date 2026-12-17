import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct DraftPolicyOptions: ParsableArguments {
    @Option(
        name: .customLong("draft-costs"),
        help: "Path to persistent speculative draft cost table (strata-draft-costs 2)"
    )
    var draftCostsPath: String?

    @Option(
        name: .customLong("draft-policy-margin"),
        help: "Required throughput gain margin over T=1 to draft speculative tokens"
    )
    var draftPolicyMargin = 0.05

    @Flag(
        name: .customLong("lookup-chain"),
        help: "Chain O(1) trigram suffix lookup onto neural MTP drafts when cost-beneficial"
    )
    var lookupChain = false

    @Flag(
        name: .customLong("loop-direct-t1"),
        help: "Force T=1 direct bypass for non-thinking looped-v4 requests"
    )
    var loopDirectT1 = false

    func validate() throws {
        if !draftPolicyMargin.isFinite || draftPolicyMargin < 0.0 || draftPolicyMargin > 2.0 {
            throw ValidationError("--draft-policy-margin must be within 0.0...2.0, got \(draftPolicyMargin)")
        }
        if let path = draftCostsPath, path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ValidationError("--draft-costs must not be empty")
        }
    }

    func configure(_ configuration: inout EngineConfiguration) {
        configuration.draftCostsPath = draftCostsPath
        configuration.draftPolicyMargin = draftPolicyMargin
        configuration.lookupChain = lookupChain
        configuration.loopDirectT1 = loopDirectT1
    }
}
