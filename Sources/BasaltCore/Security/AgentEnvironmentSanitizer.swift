import Foundation

public enum AgentEnvironmentSanitizer: Sendable {
    public static let blockedSubstrings: [String] = [
        "KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH",
    ]

    public static func shouldStripVariable(
        _ name: String,
        allowlist: Set<String> = []
    ) -> Bool {
        if allowlist.contains(name) { return false }
        let upper = name.uppercased()
        return blockedSubstrings.contains { upper.contains($0) }
    }

    public static func scrubbedEnvironment(
        _ environment: [String: String] = ProcessInfo.processInfo.environment,
        allowlist: Set<String> = []
    ) -> [String: String] {
        var filtered: [String: String] = [:]
        filtered.reserveCapacity(environment.count)
        for (key, value) in environment {
            if !shouldStripVariable(key, allowlist: allowlist) {
                filtered[key] = value
            }
        }
        return filtered
    }
}

public enum EgressServingLock: Sendable {
    public static func isNoAcquireActive(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        environment["BASALT_NO_ACQUIRE"] == "1" || environment["STRATA_NO_ACQUIRE"] == "1"
    }

    public static func requireNetworkAcquisitionAllowed(
        operation: String,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws(BasaltError) {
        guard !isNoAcquireActive(environment: environment) else {
            throw .invalidRequestStructure(
                details: "Zero-egress serving lock (BASALT_NO_ACQUIRE=1) refused network acquisition for \(operation)"
            )
        }
    }
}
