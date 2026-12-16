import BasaltCore
import BasaltUI
import Foundation

public enum CLIUpdatePolicy {
    public struct PreparedArguments: Sendable, Equatable {
        public var arguments: [String]
        public var suppressUpdateCheck: Bool
        public var suppressAutoUpdate: Bool

        public init(
            arguments: [String],
            suppressUpdateCheck: Bool,
            suppressAutoUpdate: Bool = false
        ) {
            self.arguments = arguments
            self.suppressUpdateCheck = suppressUpdateCheck
            self.suppressAutoUpdate = suppressAutoUpdate || suppressUpdateCheck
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
        "update",
    ]

    public static func defaultInstallKind() -> BasaltInstallKind {
        let executable = Bundle.main.executableURL
            ?? URL(fileURLWithPath: CommandLine.arguments.first ?? "/usr/local/bin/basalt")
        let bundle = Bundle.main.bundleURL.pathExtension.lowercased() == "app" ? Bundle.main.bundleURL : nil
        return SelfUpdateCore.detectInstallKind(executableURL: executable, bundleURL: bundle)
    }

    public static func preprocess(_ arguments: [String]) -> PreparedArguments {
        var filtered: [String] = []
        filtered.reserveCapacity(arguments.count)
        var suppressedCheck = false
        var suppressedAuto = false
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
                suppressedCheck = true
                suppressedAuto = true
                continue
            }
            if !afterSeparator, !previousTakesValue, arg == "--no-auto-update" {
                suppressedAuto = true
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
            return PreparedArguments(arguments: rewritten, suppressUpdateCheck: true, suppressAutoUpdate: true)
        }
        return PreparedArguments(
            arguments: filtered,
            suppressUpdateCheck: suppressedCheck,
            suppressAutoUpdate: suppressedAuto
        )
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

    public static func shouldAutoUpdate(
        arguments: [String],
        environment: [String: String] = ProcessInfo.processInfo.environment,
        isStderrTTY: Bool = TerminalUI.isStderrTTY,
        installKind: BasaltInstallKind = defaultInstallKind()
    ) -> Bool {
        guard case .standaloneCLI = installKind else { return false }
        guard shouldCheck(arguments: arguments, environment: environment, isStderrTTY: isStderrTTY) else {
            return false
        }
        if isTruthy(environment["BASALT_NO_AUTO_UPDATE"]) {
            return false
        }
        var afterSeparator = false
        var previousTakesValue = false
        for arg in arguments {
            if !afterSeparator, arg == "--" {
                afterSeparator = true
                continue
            }
            if !afterSeparator, !previousTakesValue, arg.lowercased() == "--no-auto-update" {
                return false
            }
            previousTakesValue = !afterSeparator && (arg == "-p" || arg == "--prompt")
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
        public var installKind: BasaltInstallKind
        public var stateURL: URL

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
            self.installKind = CLIUpdatePolicy.defaultInstallKind()
            self.stateURL = SelfUpdateCore.defaultStateURL
        }
    }

    public enum Outcome: Sendable, Equatable {
        case none
        case notifyOnly(ReleaseUpdate)
        case updated(from: String, to: String)
    }

    public struct Session: Sendable {
        let task: Task<Outcome, Never>?
        public let alreadyNotified: Bool

        public init(task: Task<Outcome, Never>?, alreadyNotified: Bool) {
            self.task = task
            self.alreadyNotified = alreadyNotified
        }

        public static let inactive = Session(task: nil, alreadyNotified: false)
    }

    public static func defaultWriteStderr(_ text: String) {
        fputs(text, stderr)
        fflush(stderr)
    }

    public static func formatAutoUpdatedNotice(from: String, to: String, ansi: Bool) -> String {
        let current = ReleaseUpdateCheckCore.normalizeVersion(from)
        let next = ReleaseUpdateCheckCore.normalizeVersion(to)
        let message = "Updated Basalt v\(current) → v\(next) (active on next launch)"
        return ansi ? "\u{1B}[1;32m\(message)\u{1B}[0m\n" : "\(message)\n"
    }

    public static func startIfEligible(
        _ config: Config,
        writeStderr: @Sendable (String) -> Void = defaultWriteStderr,
        fetch: @escaping @Sendable () async -> ReleaseFetchOutcome = {
            await ReleaseUpdateCheckCore.fetchOutcome(current: HealthResponse.version, timeout: 2.0)
        },
        autoUpdate: (@Sendable (ReleaseUpdate) async -> SelfUpdateResult?)? = nil
    ) -> Session {
        guard CLIUpdatePolicy.shouldCheck(
            arguments: config.arguments,
            environment: config.environment,
            isStderrTTY: config.isStderrTTY
        ) else {
            return .inactive
        }
        let canAutoUpdate = CLIUpdatePolicy.shouldAutoUpdate(
            arguments: config.arguments,
            environment: config.environment,
            isStderrTTY: config.isStderrTTY,
            installKind: config.installKind
        )
        let cached = ReleaseUpdateCheckCore.cachedUpdateIfFresh(
            current: config.currentVersion,
            now: config.now,
            cacheURL: config.cacheURL
        )
        if cached.isFresh {
            guard let update = cached.update else { return .inactive }
            if canAutoUpdate && shouldAttemptBackgroundInstall(update, config: config, hasCustomHandler: autoUpdate != nil) {
                let task = Task { await runAutoUpdate(update, config: config, autoUpdate: autoUpdate) }
                return Session(task: task, alreadyNotified: false)
            }
            writeStderr(ChangelogParser.formatCLIUpdateNotice(update, currentVersion: config.currentVersion, ansi: config.isStderrTTY))
            return Session(task: nil, alreadyNotified: true)
        }
        let task = Task {
            guard let release = await ReleaseUpdateCheckCore.checkCached(
                current: config.currentVersion,
                now: config.now,
                cacheURL: config.cacheURL,
                force: false,
                fetch: fetch
            ) else {
                return Outcome.none
            }
            if canAutoUpdate && shouldAttemptBackgroundInstall(release, config: config, hasCustomHandler: autoUpdate != nil) {
                return await runAutoUpdate(release, config: config, autoUpdate: autoUpdate)
            }
            return .notifyOnly(release)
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
        let outcome: Outcome = if let grace {
            await awaitWithGrace(task, grace: grace)
        } else {
            await task.value
        }
        switch outcome {
        case .none:
            break
        case .notifyOnly(let update):
            writeStderr(ChangelogParser.formatCLIUpdateNotice(update, currentVersion: currentVersion, ansi: ansi))
        case .updated(let from, let to):
            writeStderr(formatAutoUpdatedNotice(from: from, to: to, ansi: ansi))
        }
    }

    private static func shouldAttemptBackgroundInstall(
        _ release: ReleaseUpdate,
        config: Config,
        hasCustomHandler: Bool
    ) -> Bool {
        let state = SelfUpdateCore.loadState(at: config.stateURL)
        guard SelfUpdateCore.shouldAttemptAutoUpdate(
            state: state,
            targetVersion: release.version,
            currentVersion: config.currentVersion,
            now: config.now
        ) else {
            return false
        }
        if hasCustomHandler { return true }
        guard let asset = SelfUpdateCore.selectCLIAsset(in: release) else { return false }
        return SelfUpdateCore.parseDigest(asset.digest) != nil
            || SelfUpdateCore.selectChecksumManifestAsset(in: release) != nil
    }

    private static func runAutoUpdate(
        _ release: ReleaseUpdate,
        config: Config,
        autoUpdate: (@Sendable (ReleaseUpdate) async -> SelfUpdateResult?)?
    ) async -> Outcome {
        if let autoUpdate {
            if case .updated(let from, let to) = await autoUpdate(release) {
                return .updated(from: from, to: to)
            }
            return .notifyOnly(release)
        }
        guard case .standaloneCLI(let directory, let binary) = config.installKind else {
            return .notifyOnly(release)
        }
        let env = SelfUpdateEnvironment(
            paths: SelfUpdatePaths(stateURL: config.stateURL),
            now: { config.now }
        )
        if case .updated(let from, let to) = try? await SelfUpdateInstaller.installCLI(
            release: release,
            currentVersion: config.currentVersion,
            directory: directory,
            binary: binary,
            environment: env
        ) {
            return .updated(from: from, to: to)
        }
        return .notifyOnly(release)
    }

    private static func awaitWithGrace(_ task: Task<Outcome, Never>, grace: Duration) async -> Outcome {
        await withTaskGroup(of: Outcome.self) { group in
            group.addTask { await task.value }
            group.addTask {
                try? await ContinuousClock().sleep(for: grace)
                return .none
            }
            let first = await group.next() ?? .none
            group.cancelAll()
            task.cancel()
            return first
        }
    }
}
