import ArgumentParser
import BasaltCore
import Foundation

extension ReasoningMonitorVerdict.Action: ExpressibleByArgument {}

struct ReasoningMonitorOptions: ParsableArguments {
    @Flag(name: .customLong("reasoning-monitor"), help: "Enable the opt-in rule-based CoT reasoning monitor hook (#928)")
    var enabled = false

    @Option(name: .customLong("reasoning-monitor-policy"), help: "JSON ReasoningMonitorPolicy file for --reasoning-monitor")
    var policyPath: String?

    @Option(name: .customLong("reasoning-monitor-max-loop-rate"), help: "Flag/block when reasoning n-gram loop rate exceeds this fraction in [0, 1]")
    var maxLoopRate: Double?

    @Option(name: .customLong("reasoning-monitor-max-non-language"), help: "Flag/block when non-language reasoning share exceeds this fraction in [0, 1]")
    var maxNonLanguageShare: Double?

    @Option(name: .customLong("reasoning-monitor-action"), help: "Action on threshold breach: allow | flag | block (default: flag)")
    var thresholdAction: ReasoningMonitorVerdict.Action = .flag

    @Option(name: .customLong("reasoning-monitor-block-pattern"), help: "Substring pattern in reasoning that triggers a block verdict (repeatable)")
    var blockPatterns: [String] = []

    var hasOverrides: Bool {
        enabled || policyPath != nil || maxLoopRate != nil || maxNonLanguageShare != nil || !blockPatterns.isEmpty
    }

    mutating func validate() throws {
        if let rate = maxLoopRate, !(rate.isFinite && (0 ... 1).contains(rate)) {
            throw ValidationError("--reasoning-monitor-max-loop-rate must lie in [0, 1], got \(rate)")
        }
        if let share = maxNonLanguageShare, !(share.isFinite && (0 ... 1).contains(share)) {
            throw ValidationError("--reasoning-monitor-max-non-language must lie in [0, 1], got \(share)")
        }
        for pattern in blockPatterns where pattern.isEmpty {
            throw ValidationError("--reasoning-monitor-block-pattern must not be empty")
        }
        if policyPath != nil { _ = try resolvedPolicy() }
    }

    func resolvedPolicy(fallback compose: ReasoningMonitorPolicy? = nil) throws -> ReasoningMonitorPolicy {
        guard hasOverrides else { return compose ?? ReasoningMonitorPolicy() }
        var policy = try policyPath.map(Self.loadPolicy) ?? ReasoningMonitorPolicy(enabled: true)
        if enabled || maxLoopRate != nil || maxNonLanguageShare != nil || !blockPatterns.isEmpty {
            policy.enabled = true
        }
        if let maxLoopRate { policy.maxLoopRate = maxLoopRate }
        if let maxNonLanguageShare { policy.maxNonLanguageShare = maxNonLanguageShare }
        if maxLoopRate != nil || maxNonLanguageShare != nil { policy.thresholdAction = thresholdAction }
        if !blockPatterns.isEmpty {
            let cliRules = blockPatterns.enumerated().map { idx, pat in
                ReasoningMonitorRule(id: "cli_block_\(idx + 1)", pattern: pat, action: .block, severityScore: 1.0)
            }
            policy.rules.append(contentsOf: cliRules)
        }
        return policy
    }

    private static func loadPolicy(from path: String) throws -> ReasoningMonitorPolicy {
        let expanded = (path as NSString).expandingTildeInPath
        do {
            let data = try Data(contentsOf: URL(fileURLWithPath: expanded))
            return try JSONDecoder().decode(ReasoningMonitorPolicy.self, from: data)
        } catch {
            throw ValidationError("invalid --reasoning-monitor-policy '\(path)': \(error.localizedDescription)")
        }
    }
}
