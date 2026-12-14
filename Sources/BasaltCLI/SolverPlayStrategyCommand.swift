import ArgumentParser
import BasaltCore
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation

extension SolverCommand {
    struct PlayStrategy: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "playstrategy",
            abstract: "Connect Basalt solver to PlayStrategy.org Bot API or local UCI/text stdio bridge (Draughts & Backgammon)"
        )

        @Option(name: .long, help: "Comma-separated PlayStrategy variants (default: international,backgammon).")
        var variants: String = "international,backgammon"

        @Flag(name: .long, inversion: .prefixedNo, help: "Only accept challenges from BOT accounts.")
        var botsOnly: Bool = true

        @Option(name: .long, help: "Optional comma-separated allowed time controls (e.g. 1+0,3+2,5+0).")
        var timeControls: String?

        @Option(name: .long, help: "Optional minimum challenger rating.")
        var minRating: Int?

        @Option(name: .long, help: "Optional maximum challenger rating.")
        var maxRating: Int?

        @Option(name: .long, help: "Challenge a specific PlayStrategy bot handle.")
        var challengeBot: String?

        @Option(name: .long, help: "Maximum concurrent games (1-16).")
        var maxConcurrent: Int = 1

        @Flag(name: .long, help: "Play rated games when issuing outgoing challenges (default casual).")
        var rated: Bool = false

        @Flag(name: .long, help: "Play casual games (mutually exclusive with --rated).")
        var casual: Bool = false

        @Option(name: .long, help: "JSONL scorecard output path.")
        var scorecard: String = ".basalt/playstrategy-games.jsonl"

        @Option(name: .long, help: "Maximum completed games before exiting.")
        var maxGames: Int?

        @Option(name: .long, help: "PlayStrategy API base URL.")
        var baseUrl: String = "https://playstrategy.org"

        @Flag(name: .long, help: "Upgrade the authenticated PlayStrategy account to a BOT account.")
        var upgrade: Bool = false

        @Flag(name: .long, help: "Verify PlayStrategy token and BOT account status without playing.")
        var dryRun: Bool = false

        @Flag(name: .long, help: "Run local UCI/text bridge over stdin/stdout for playstrategy-bot.")
        var uciStdio: Bool = false

        @Option(name: .long, help: "Maximum search depth for Draughts/Checkers (1-30).")
        var searchDepth: Int = 18

        @Option(name: .long, help: "Maximum per-move time budget in milliseconds for Draughts/Checkers (20-30000).")
        var draughtsTimeMs: Int = 1500

        @Option(name: .long, help: "Optional path to draughts_nnue.safetensors evaluator.")
        var nnue: String?

        @Option(name: .long, help: "Optional directory containing TS-22 Narde/Backgammon neural weights.")
        var nardeWeights: String?

        @Option(name: .long, help: "Expectiminimax ply depth for Backgammon (1 or 2).")
        var bgPlies: Int = 2

        mutating func validate() throws {
            if rated && casual {
                throw ValidationError("--rated and --casual are mutually exclusive")
            }
            if maxConcurrent < 1 || maxConcurrent > 16 {
                throw ValidationError("--max-concurrent must be between 1 and 16")
            }
            if let maxGames, maxGames < 1 {
                throw ValidationError("--max-games must be at least 1")
            }
            if let minRating, let maxRating, minRating > maxRating {
                throw ValidationError("--min-rating cannot exceed --max-rating")
            }
            if searchDepth < 1 || searchDepth > 30 {
                throw ValidationError("--search-depth must be between 1 and 30")
            }
            if draughtsTimeMs < 20 || draughtsTimeMs > 30_000 {
                throw ValidationError("--draughts-time-ms must be between 20 and 30000")
            }
            if bgPlies < 1 || bgPlies > 2 {
                throw ValidationError("--bg-plies must be 1 or 2")
            }
            _ = try parseVariants(variants)
            _ = try parseTimeControls(timeControls)
        }

        mutating func run() async throws {
            let parsedVariants = try parseVariants(variants)
            let loadedNNUE = try resolveDraughtsNNUE()
            let solverOptions = PlayStrategySolverOptions(
                draughtsMaxDepth: searchDepth,
                draughtsTimeLimitMs: draughtsTimeMs,
                backgammonPlies: bgPlies,
                draughtsNNUE: loadedNNUE
            )
            if uciStdio {
                let defaultVariant = parsedVariants.contains(.international)
                    ? PlayStrategyVariantKey.international
                    : (parsedVariants.first ?? .international)
                var bridge = PlayStrategyUCIBridge(variant: defaultVariant, options: solverOptions)
                bridge.runStdio()
                return
            }
            guard let token = BasaltEnvironment.live.playStrategyToken else {
                throw ValidationError(PlayStrategyTokenError.missingToken.description)
            }
            let sessionConfig = try buildSessionConfig(parsedVariants: parsedVariants)
            let client = try PlayStrategyBotClient(baseURLString: sessionConfig.baseURLString, token: token)
            if upgrade {
                try await client.upgradeToBotAccount()
                let profile = try await client.fetchAccountProfile()
                let msg = "PLAYSTRATEGY_UPGRADE ok=true bot=@\(profile.username) title=\(profile.title ?? "none")"
                print(PlayStrategySecretRedactor.redact(msg, token: token))
                return
            }
            if dryRun {
                try await runDryCheck(client: client, config: sessionConfig, token: token)
                return
            }
            let nativeSelector = PlayStrategyNativeMoveSelector(options: solverOptions)
            let selector: any PlayStrategyMoveSelector
            if let nardeActor = try resolveNardeNeuralActor(parsedVariants: parsedVariants) {
                selector = PlayStrategyNardeMoveSelector(
                    fallback: nativeSelector,
                    nardeActor: nardeActor,
                    backgammonPlies: bgPlies
                )
            } else {
                selector = nativeSelector
            }
            let runner = PlayStrategyBotRunner(
                client: client,
                moveSelector: selector,
                config: sessionConfig,
                tokenForRedaction: token
            )
            let report = try await runner.runSession()
            let summary = "PLAYSTRATEGY_SESSION bot=@\(report.account.username) games=\(report.games.count) accepted=\(report.acceptedChallenges) declined=\(report.declinedChallenges)"
            print(PlayStrategySecretRedactor.redact(summary, token: token))
        }
    }
}

extension SolverCommand.PlayStrategy {
    private func buildSessionConfig(
        parsedVariants: Set<PlayStrategyVariantKey>
    ) throws -> PlayStrategyMatchSessionConfig {
        let parsedTCs = try parseTimeControls(timeControls)
        var filter = PlayStrategyChallengeFilterConfig(
            botsOnly: botsOnly,
            allowedVariants: parsedVariants,
            allowedTimeControls: parsedTCs,
            maxConcurrentGames: maxConcurrent
        )
        filter.minChallengerRating = minRating
        filter.maxChallengerRating = maxRating
        let outgoingTC = parsedTCs.first ?? PlayStrategyTimeControlSpec(initialSeconds: 180, incrementSeconds: 2)
        let outgoingVariant: PlayStrategyVariantKey = parsedVariants.contains(.international)
            ? .international
            : (parsedVariants.contains(.backgammon) ? .backgammon : (parsedVariants.first ?? .international))
        var sessionConfig = PlayStrategyMatchSessionConfig(
            filter: filter,
            challengeBot: challengeBot,
            maxGames: maxGames,
            ratedChallenges: rated && !casual,
            scorecardPath: scorecard
        )
        sessionConfig.outgoingTimeControl = outgoingTC
        sessionConfig.outgoingVariant = outgoingVariant
        sessionConfig.baseURLString = baseUrl
        return sessionConfig
    }

    private func parseVariants(_ csv: String) throws -> Set<PlayStrategyVariantKey> {
        var out: Set<PlayStrategyVariantKey> = []
        for token in csv.split(separator: ",") {
            let key = token.trimmingCharacters(in: .whitespacesAndNewlines)
            guard let parsed = PlayStrategyVariantKey.parse(key) else {
                let valid = PlayStrategyVariantKey.allCases.map(\.rawValue).joined(separator: ",")
                throw ValidationError("Unsupported variant '\(key)'; expected one of: \(valid)")
            }
            out.insert(parsed)
        }
        guard !out.isEmpty else {
            throw ValidationError("--variants must specify at least one variant")
        }
        return out
    }

    private func parseTimeControls(_ csv: String?) throws -> [PlayStrategyTimeControlSpec] {
        guard let csv, !csv.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return [] }
        var specs: [PlayStrategyTimeControlSpec] = []
        for raw in csv.split(separator: ",") {
            specs.append(try PlayStrategyTimeControlSpec.parse(String(raw)))
        }
        return specs
    }

    private func runDryCheck(
        client: PlayStrategyBotClient,
        config: PlayStrategyMatchSessionConfig,
        token: String
    ) async throws {
        let profile = try await client.verifyBotAccount()
        let active = try await client.ongoingGames()
        let msg = "PLAYSTRATEGY_DRY_RUN ok=true bot=@\(profile.username) title=\(profile.title ?? "none") "
            + "variants=\(config.filter.allowedVariants.map(\.rawValue).sorted().joined(separator: ",")) "
            + "botsOnly=\(config.filter.botsOnly) ongoing=\(active.count) depth=\(searchDepth) bgPlies=\(bgPlies)"
        print(PlayStrategySecretRedactor.redact(msg, token: token))
    }

    private func resolveDraughtsNNUE() throws -> DraughtsNNUE? {
        if let explicit = nnue?.trimmingCharacters(in: .whitespacesAndNewlines), !explicit.isEmpty {
            let expanded = (explicit as NSString).expandingTildeInPath
            let url = URL(fileURLWithPath: expanded)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw ValidationError("Draughts NNUE file not found: \(url.path)")
            }
            let loaded = try DraughtsNNUE.load(from: url)
            print("Loaded Draughts NNUE from \(url.path)")
            return loaded
        }
        let defaultURL = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".cache/basalt/ts21/draughts_nnue.safetensors")
        guard FileManager.default.fileExists(atPath: defaultURL.path) else { return nil }
        let loaded = try DraughtsNNUE.load(from: defaultURL)
        print("Loaded Draughts NNUE from \(defaultURL.path)")
        return loaded
    }

    private func resolveNardeNeuralActor(
        parsedVariants: Set<PlayStrategyVariantKey>
    ) throws -> NardeNeuralBackgammonActor? {
        let wantsBackgammon = parsedVariants.contains(.backgammon) || parsedVariants.contains(.nackgammon)
        guard wantsBackgammon else { return nil }
        if let explicit = nardeWeights?.trimmingCharacters(in: .whitespacesAndNewlines), !explicit.isEmpty {
            let expanded = (explicit as NSString).expandingTildeInPath
            let url = URL(fileURLWithPath: expanded)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw ValidationError("Narde neural weights directory not found: \(url.path)")
            }
            let actor = try NardeNeuralBackgammonActor(checkpointDirectory: url, variant: .shortBackgammon)
            print("Loaded TS-22 Narde neural evaluator from \(url.path)")
            return actor
        }
        let defaultURL = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".cache/basalt/ts22/narde")
        guard FileManager.default.fileExists(atPath: defaultURL.appending(path: "stochastic_equity_head.safetensors").path) else {
            return nil
        }
        let actor = try NardeNeuralBackgammonActor(checkpointDirectory: defaultURL, variant: .shortBackgammon)
        print("Loaded TS-22 Narde neural evaluator from \(defaultURL.path)")
        return actor
    }
}
