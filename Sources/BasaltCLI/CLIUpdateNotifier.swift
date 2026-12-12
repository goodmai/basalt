import BasaltCore
import BasaltUI
import Foundation

public enum CLIUpdatePolicy {
    public struct PreparedArguments: Sendable, Equatable {
        public var arguments: [String]
        public var suppressUpdateCheck: Bool

        public init(arguments: [String], suppressUpdateCheck: Bool) {
            self.arguments = arguments
            self.suppressUpdateCheck = suppressUpdateCheck
        }
    }

    private static let suppressedFlags: Set<String> = [
        "--no-update-check",
        "--help",
        "-h",
        "--version",
        "--changelog",
        "--changelog-version",
        "--json",
        "--mcp",
        "--stdio",
        "--generate-completion-script",
        "--format=json",
        "--output=json",
    ]

    private static let suppressedSubcommands: Set<String> = [
        "changelog",
        "ring-worker",
    ]

    public static func preprocess(_ arguments: [String]) -> PreparedArguments {
        var filtered: [String] = []
        filtered.reserveCapacity(arguments.count)
        var suppressed = false
        var afterSeparator = false
        var previousTakesValue = false

        for arg in arguments {
            if !afterSeparator, arg == "--" {
                afterSeparator = true
                filtered.append(arg)
                previousTakesValue = false
                continue
            }
            if !afterSeparator, !previousTakesValue, arg == "--no-update-check" {
                suppressed = true
                continue
            }
            filtered.append(arg)
            previousTakesValue = !afterSeparator && (arg == "-p" || arg == "--prompt")
        }

        if let first = filtered.first, first == "--changelog" || first == "--changelog-version" {
            var rewritten = ["changelog"]
            if first == "--changelog-version" {
                rewritten.append("--version")
            }
            for token in filtered.dropFirst() {
                rewritten.append(token == "--changelog-version" ? "--version" : token)
            }
            return PreparedArguments(arguments: rewritten, suppressUpdateCheck: true)
        }
        return PreparedArguments(arguments: filtered, suppressUpdateCheck: suppressed)
    }

    public static func shouldCheck(
        arguments: [String],
        environment: [String: String] = ProcessInfo.processInfo.environment,
        isStderrTTY: Bool = TerminalUI.isStderrTTY
    ) -> Bool {
        guard isStderrTTY else { return false }
        if isTruthy(environment["BASALT_NO_UPDATE_CHECK"])
            || isTruthy(environment["CI"])
            || isTruthy(environment["GITHUB_ACTIONS"]) {
            return false
        }
        var index = 0
        var firstPositional: String?
        while index < arguments.count {
            let arg = arguments[index]
            if arg == "--" { break }
            let lowered = arg.lowercased()
            if suppressedFlags.contains(lowered) { return false }
            if (lowered == "--format" || lowered == "--output"), index + 1 < arguments.count,
               arguments[index + 1].lowercased() == "json" {
                return false
            }
            if firstPositional == nil, !arg.hasPrefix("-") {
                firstPositional = lowered
            }
            index += 1
        }
        if let firstPositional, suppressedSubcommands.contains(firstPositional) {
            return false
        }
        return true
    }

    private static func isTruthy(_ raw: String?) -> Bool {
        guard let value = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !value.isEmpty else {
            return false
        }
        return value != "0" && value != "false" && value != "no"
    }
}

public enum CLIUpdateNotifier {
    public struct Config: Sendable {
        public var arguments: [String]
        public var environment: [String: String]
        public var isStderrTTY: Bool
        public var currentVersion: String
        public var now: Date
        public var cacheURL: URL

        public init(
            arguments: [String],
            environment: [String: String] = ProcessInfo.processInfo.environment,
            isStderrTTY: Bool = TerminalUI.isStderrTTY,
            currentVersion: String = HealthResponse.version,
            now: Date = Date(),
            cacheURL: URL = ReleaseUpdateCheckCore.defaultCacheURL
        ) {
            self.arguments = arguments
            self.environment = environment
            self.isStderrTTY = isStderrTTY
            self.currentVersion = currentVersion
            self.now = now
            self.cacheURL = cacheURL
        }
    }

    public struct Session: Sendable {
        let task: Task<ReleaseUpdate?, Never>?
        public let alreadyNotified: Bool

        public init(task: Task<ReleaseUpdate?, Never>?, alreadyNotified: Bool) {
            self.task = task
            self.alreadyNotified = alreadyNotified
        }

        public static let inactive = Session(task: nil, alreadyNotified: false)
    }

    public static func defaultWriteStderr(_ text: String) {
        fputs(text, stderr)
        fflush(stderr)
    }

    public static func startIfEligible(
        _ config: Config,
        writeStderr: @Sendable (String) -> Void = defaultWriteStderr,
        fetch: @escaping @Sendable () async -> ReleaseFetchOutcome = {
            await ReleaseUpdateCheckCore.fetchOutcome(current: HealthResponse.version, timeout: 2.0)
        }
    ) -> Session {
        guard CLIUpdatePolicy.shouldCheck(
            arguments: config.arguments,
            environment: config.environment,
            isStderrTTY: config.isStderrTTY
        ) else {
            return .inactive
        }
        let cached = ReleaseUpdateCheckCore.cachedUpdateIfFresh(
            current: config.currentVersion,
            now: config.now,
            cacheURL: config.cacheURL
        )
        if cached.isFresh {
            if let update = cached.update {
                writeStderr(ChangelogParser.formatCLIUpdateNotice(update, currentVersion: config.currentVersion, ansi: config.isStderrTTY))
                return Session(task: nil, alreadyNotified: true)
            }
            return .inactive
        }
        let task = Task {
            await ReleaseUpdateCheckCore.checkCached(
                current: config.currentVersion,
                now: config.now,
                cacheURL: config.cacheURL,
                force: false,
                fetch: fetch
            )
        }
        return Session(task: task, alreadyNotified: false)
    }

    public static func finish(
        _ session: Session,
        currentVersion: String = HealthResponse.version,
        ansi: Bool = TerminalUI.isStderrTTY,
        grace: Duration? = .milliseconds(350),
        writeStderr: @Sendable (String) -> Void = defaultWriteStderr
    ) async {
        guard !session.alreadyNotified, let task = session.task else { return }
        let update: ReleaseUpdate? = if let grace {
            await awaitWithGrace(task, grace: grace)
        } else {
            await task.value
        }
        if let update {
            writeStderr(ChangelogParser.formatCLIUpdateNotice(update, currentVersion: currentVersion, ansi: ansi))
        }
    }

    private static func awaitWithGrace(_ task: Task<ReleaseUpdate?, Never>, grace: Duration) async -> ReleaseUpdate? {
        await withTaskGroup(of: ReleaseUpdate?.self) { group in
            group.addTask { await task.value }
            group.addTask {
                try? await ContinuousClock().sleep(for: grace)
                return nil
            }
            let first = await group.next() ?? nil
            group.cancelAll()
            task.cancel()
            return first
        }
    }
}
