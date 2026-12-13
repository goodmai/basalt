import Darwin
import Foundation

public struct PlayStrategyTimeControlSpec: Sendable, Equatable, Codable {
    public let initialSeconds: Int
    public let incrementSeconds: Int

    public init(initialSeconds: Int, incrementSeconds: Int) {
        self.initialSeconds = max(0, initialSeconds)
        self.incrementSeconds = max(0, incrementSeconds)
    }

    public var label: String {
        "\(initialSeconds)+\(incrementSeconds)"
    }

    public static func parse(_ raw: String) throws(PlayStrategyBotError) -> PlayStrategyTimeControlSpec {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch trimmed {
        case "bullet": return PlayStrategyTimeControlSpec(initialSeconds: 60, incrementSeconds: 0)
        case "blitz": return PlayStrategyTimeControlSpec(initialSeconds: 180, incrementSeconds: 0)
        case "rapid": return PlayStrategyTimeControlSpec(initialSeconds: 300, incrementSeconds: 0)
        default: break
        }
        let parts = trimmed.split(separator: "+", omittingEmptySubsequences: false)
        guard parts.count == 2 else {
            throw .invalidNotation("Invalid time control '\(raw)'; expected <init>+<inc> (e.g. 1+0, 3+2, 60s+0s)")
        }
        let initSec = try parseInitialComponent(String(parts[0]), fullRaw: raw)
        let incSec = try parseIncrementComponent(String(parts[1]), fullRaw: raw)
        guard initSec > 0 || incSec > 0 else {
            throw .invalidNotation("Time control '\(raw)' must have positive initial or increment time")
        }
        return PlayStrategyTimeControlSpec(initialSeconds: initSec, incrementSeconds: incSec)
    }

    private static func parseInitialComponent(_ part: String, fullRaw: String) throws(PlayStrategyBotError) -> Int {
        if part.hasSuffix("s"), let sec = Int(part.dropLast()), sec >= 0 { return sec }
        if part.hasSuffix("m"), let mins = Int(part.dropLast()), mins >= 0 { return mins * 60 }
        guard let val = Int(part), val >= 0 else {
            throw .invalidNotation("Invalid initial time in '\(fullRaw)'")
        }
        return val <= 20 ? val * 60 : val
    }

    private static func parseIncrementComponent(_ part: String, fullRaw: String) throws(PlayStrategyBotError) -> Int {
        if part.hasSuffix("s"), let sec = Int(part.dropLast()), sec >= 0 { return sec }
        if part.hasSuffix("m"), let mins = Int(part.dropLast()), mins >= 0 { return mins * 60 }
        guard let val = Int(part), val >= 0 else {
            throw .invalidNotation("Invalid increment time in '\(fullRaw)'")
        }
        return val
    }
}

public struct PlayStrategyChallengeFilterConfig: Sendable, Equatable {
    public var botsOnly: Bool
    public var allowedVariants: Set<PlayStrategyVariantKey>
    public var allowedTimeControls: [PlayStrategyTimeControlSpec]
    public var minInitialSeconds: Int = 15
    public var maxInitialSeconds: Int = 1800
    public var minIncrementSeconds: Int = 0
    public var maxIncrementSeconds: Int = 30
    public var minChallengerRating: Int?
    public var maxChallengerRating: Int?
    public var allowRated: Bool = true
    public var allowCasual: Bool = true
    public var maxConcurrentGames: Int

    public init(
        botsOnly: Bool = true,
        allowedVariants: Set<PlayStrategyVariantKey> = [.international, .backgammon],
        allowedTimeControls: [PlayStrategyTimeControlSpec] = [],
        maxConcurrentGames: Int = 1
    ) {
        self.botsOnly = botsOnly
        self.allowedVariants = allowedVariants
        self.allowedTimeControls = allowedTimeControls
        self.maxConcurrentGames = max(1, min(16, maxConcurrentGames))
    }

    public func allowsVariant(_ variant: PlayStrategyVariantKey) -> Bool {
        if allowedVariants.contains(variant) { return true }
        let canon = variant.canonical
        return allowedVariants.contains { $0.canonical == canon }
    }
}

public enum PlayStrategyChallengeDecision: Sendable, Equatable {
    case accept
    case decline(reason: String)
}

public enum PlayStrategyChallengePolicy {
    public static func evaluate(
        challenge: PlayStrategyChallenge,
        activeGameCount: Int,
        selfUsername: String? = nil,
        config: PlayStrategyChallengeFilterConfig
    ) -> PlayStrategyChallengeDecision {
        if let selfName = selfUsername?.lowercased(), challenge.challenger.id.lowercased() == selfName {
            return .decline(reason: "generic")
        }
        if activeGameCount >= max(1, config.maxConcurrentGames) {
            return .decline(reason: "later")
        }
        if config.botsOnly, !challenge.challenger.isBot {
            return .decline(reason: "onlyBot")
        }
        guard let variant = challenge.variant.variantKey, config.allowsVariant(variant) else {
            return .decline(reason: "variant")
        }
        if challenge.rated, !config.allowRated {
            return .decline(reason: "casual")
        }
        if !challenge.rated, !config.allowCasual {
            return .decline(reason: "rated")
        }
        if let timeDecline = evaluateTimeControl(challenge.timeControl, config: config) {
            return .decline(reason: timeDecline)
        }
        if let ratingDecline = evaluateRating(challenge.challenger.rating, config: config) {
            return .decline(reason: ratingDecline)
        }
        return .accept
    }

    private static func evaluateTimeControl(
        _ tc: PlayStrategyTimeControlInfo,
        config: PlayStrategyChallengeFilterConfig
    ) -> String? {
        guard tc.type == "clock", let limit = tc.limit, let inc = tc.increment else {
            return "timeControl"
        }
        if !config.allowedTimeControls.isEmpty {
            let matched = config.allowedTimeControls.contains {
                $0.initialSeconds == limit && $0.incrementSeconds == inc
            }
            return matched ? nil : "timeControl"
        }
        if limit < config.minInitialSeconds { return "tooFast" }
        if limit > config.maxInitialSeconds { return "tooSlow" }
        if inc < config.minIncrementSeconds || inc > config.maxIncrementSeconds {
            return "timeControl"
        }
        return nil
    }

    private static func evaluateRating(_ rating: Int?, config: PlayStrategyChallengeFilterConfig) -> String? {
        if let minRating = config.minChallengerRating {
            guard let rating, rating >= minRating else { return "generic" }
        }
        if let maxRating = config.maxChallengerRating {
            guard let rating, rating <= maxRating else { return "generic" }
        }
        return nil
    }
}

public struct PlayStrategyScorecardEntry: Sendable, Codable, Equatable {
    public var timestamp: String
    public var gameId: String
    public var url: String
    public var variant: String
    public var rated: Bool = false
    public var botColor: String
    public var opponent: String
    public var opponentIsBot: Bool = true
    public var result: String
    public var status: String
    public var plies: Int = 0
    public var avgMoveMs: Double = 0
    public var maxMoveMs: Double = 0

    public init(
        gameId: String,
        variant: String,
        botColor: String,
        opponent: String,
        result: String,
        status: String
    ) {
        self.timestamp = ISO8601DateFormatter().string(from: Date())
        self.gameId = gameId
        self.url = "https://playstrategy.org/\(gameId)"
        self.variant = variant
        self.botColor = botColor
        self.opponent = opponent
        self.result = result
        self.status = status
    }
}

public enum PlayStrategyScorecardWriter {
    public static func append(
        entry: PlayStrategyScorecardEntry,
        to path: String,
        redactToken: String? = nil
    ) throws {
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded)
        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(
            at: parent,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let encoded = try encoder.encode(entry)
        var line = String(decoding: encoded, as: UTF8.self)
        if let redactToken, !redactToken.isEmpty {
            line = PlayStrategySecretRedactor.redact(line, token: redactToken)
        }
        line.append("\n")
        let fd = Darwin.open(
            expanded,
            O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW | O_CLOEXEC,
            0o600
        )
        guard fd >= 0 else {
            throw PlayStrategyBotError.transportFailure("Unable to open scorecard '\(expanded)': errno \(errno)")
        }
        defer { _ = Darwin.close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else {
            throw PlayStrategyBotError.transportFailure("Refused non-regular scorecard '\(expanded)'")
        }
        let bytes = Array(line.utf8)
        let written = bytes.withUnsafeBytes { ptr in
            Darwin.write(fd, ptr.baseAddress, ptr.count)
        }
        guard written == bytes.count else {
            throw PlayStrategyBotError.transportFailure("Short write to scorecard '\(expanded)'")
        }
    }
}
