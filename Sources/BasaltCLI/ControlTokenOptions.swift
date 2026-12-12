import ArgumentParser
import BasaltCore
import BasaltInference

struct ControlTokenOptions: ParsableArguments {
    @Option(
        name: .customLong("control-tokens"),
        help: "Action for control tokens in user and tool prompts: neutralize | strip | reject | allow (default: neutralize)"
    )
    var controlTokens: ControlTokenAction = .neutralize

    @Option(
        name: .customLong("system-control-tokens"),
        help: "Action for control tokens in system prompts: neutralize | strip | reject | allow (default: neutralize)"
    )
    var systemControlTokens: ControlTokenAction = .neutralize

    var policy: ControlTokenPolicy {
        ControlTokenPolicy(userAction: controlTokens, systemAction: systemControlTokens)
    }

    func configure(_ configuration: inout EngineConfiguration) {
        configuration.controlTokenPolicy = policy
    }
}

extension ControlTokenAction: ExpressibleByArgument {}
