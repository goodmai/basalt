import Foundation

public enum PlayStrategyTokenError: Error, Sendable, Equatable, CustomStringConvertible {
    case missingToken
    case emptyToken

    public var description: String {
        switch self {
        case .missingToken:
            "Missing PlayStrategy Bot OAuth token: set ps_token, PS_TOKEN, or PLAYSTRATEGY_TOKEN."
        case .emptyToken:
            "Empty PlayStrategy Bot OAuth token in environment."
        }
    }
}

public enum PlayStrategyBotError: Error, Sendable, Equatable, CustomStringConvertible {
    case token(PlayStrategyTokenError)
    case invalidBaseURL(String)
    case notABotAccount(username: String, title: String?)
    case httpStatus(statusCode: Int, message: String)
    case rateLimited(retryAfterSeconds: Int)
    case malformedNDJSON(String)
    case invalidNotation(String)
    case invalidPosition(String)
    case illegalMove(move: String, detail: String)
    case unsupportedVariant(String)
    case transportFailure(String)

    public var description: String {
        switch self {
        case .token(let err):
            err.description
        case .invalidBaseURL(let url):
            "Invalid PlayStrategy base URL: \(url)"
        case .notABotAccount(let username, let title):
            "PlayStrategy account '\(username)' is not a BOT account (title: \(title ?? "none"))."
        case .httpStatus(let code, let message):
            "PlayStrategy API HTTP \(code): \(message)"
        case .rateLimited(let seconds):
            "PlayStrategy API rate limited (429); retry after \(seconds)s."
        case .malformedNDJSON(let detail):
            "Malformed PlayStrategy NDJSON payload: \(detail)"
        case .invalidNotation(let detail):
            "Invalid PlayStrategy notation: \(detail)"
        case .invalidPosition(let detail):
            "Invalid PlayStrategy position: \(detail)"
        case .illegalMove(let move, let detail):
            "Illegal PlayStrategy move '\(move)': \(detail)"
        case .unsupportedVariant(let variant):
            "Unsupported PlayStrategy variant '\(variant)'."
        case .transportFailure(let detail):
            "PlayStrategy transport failure: \(detail)"
        }
    }
}

public enum PlayStrategySecretRedactor {
    private static let tokenKeys = ["ps_token", "PS_TOKEN", "PLAYSTRATEGY_TOKEN"]

    public static func resolveToken(
        environment: [String: String]
    ) throws(PlayStrategyTokenError) -> String {
        for key in tokenKeys {
            if let raw = environment[key] {
                let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { throw .emptyToken }
                return trimmed
            }
        }
        throw .missingToken
    }

    public static func redact(_ text: String, token: String) -> String {
        let trimmed = token.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return text }
        var out = text.replacingOccurrences(of: "Bearer \(trimmed)", with: "Bearer [REDACTED]")
        out = out.replacingOccurrences(of: trimmed, with: "[REDACTED]")
        return out
    }
}

public enum PlayStrategyGameFamily: String, Sendable, Codable, Equatable, Hashable {
    case draughts100
    case draughts64
    case backgammon
}

public enum PlayStrategyVariantKey: String, Sendable, Codable, Equatable, CaseIterable, Hashable {
    case international
    case standard
    case frisian
    case frysk
    case antidraughts
    case breakthrough
    case english
    case russian
    case brazilian
    case dameo
    case backgammon
    case nackgammon
    case hyper

    public var family: PlayStrategyGameFamily {
        switch self {
        case .international, .standard, .frisian, .frysk, .antidraughts, .breakthrough:
            .draughts100
        case .english, .russian, .brazilian, .dameo:
            .draughts64
        case .backgammon, .nackgammon, .hyper:
            .backgammon
        }
    }

    public var canonical: PlayStrategyVariantKey {
        self == .standard ? .international : self
    }

    public var isNativelyPlayable: Bool {
        switch self {
        case .international, .standard, .english, .backgammon, .nackgammon:
            true
        case .frisian, .frysk, .antidraughts, .breakthrough, .russian, .brazilian, .dameo, .hyper:
            false
        }
    }

    public var boardSquareCount: Int {
        switch family {
        case .draughts100: 50
        case .draughts64: 32
        case .backgammon: 24
        }
    }

    public var apiVariantKey: String {
        self == .standard ? "international" : rawValue
    }

    public static func parse(_ raw: String) -> PlayStrategyVariantKey? {
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch normalized {
        case "international", "draughts", "draughts100":
            return .international
        case "standard":
            return .standard
        case "checkers", "american", "english":
            return .english
        default:
            return PlayStrategyVariantKey(rawValue: normalized)
        }
    }
}

public struct PlayStrategyPerfSummary: Sendable, Codable, Equatable {
    public let games: Int?
    public let rating: Int?
    public let rd: Int?
    public let prov: Bool?

    public init(games: Int? = nil, rating: Int? = nil, rd: Int? = nil, prov: Bool? = nil) {
        self.games = games
        self.rating = rating
        self.rd = rd
        self.prov = prov
    }
}

public struct PlayStrategyAccountProfile: Sendable, Codable, Equatable {
    public let id: String
    public let username: String
    public let title: String?
    public let disabled: Bool?
    public let perfs: [String: PlayStrategyPerfSummary]?

    public var isBot: Bool {
        title?.uppercased() == "BOT"
    }

    public init(
        id: String,
        username: String,
        title: String? = nil,
        disabled: Bool? = nil,
        perfs: [String: PlayStrategyPerfSummary]? = nil
    ) {
        self.id = id
        self.username = username
        self.title = title
        self.disabled = disabled
        self.perfs = perfs
    }
}

public struct PlayStrategyOnlineBotUser: Sendable, Codable, Equatable {
    public let id: String
    public let username: String
    public let title: String?
    public let disabled: Bool?
    public let perfs: [String: PlayStrategyPerfSummary]?

    public var isBot: Bool {
        title?.uppercased() == "BOT"
    }

    public init(
        id: String,
        username: String,
        title: String? = nil,
        disabled: Bool? = nil,
        perfs: [String: PlayStrategyPerfSummary]? = nil
    ) {
        self.id = id
        self.username = username
        self.title = title
        self.disabled = disabled
        self.perfs = perfs
    }
}

public struct PlayStrategyUserSummary: Sendable, Codable, Equatable {
    public let id: String
    public let name: String
    public let title: String?
    public let rating: Int?
    public let provisional: Bool?
    public let online: Bool?

    public var isBot: Bool {
        title?.uppercased() == "BOT"
    }

    public init(
        id: String,
        name: String,
        title: String? = nil,
        rating: Int? = nil,
        provisional: Bool? = nil,
        online: Bool? = nil
    ) {
        self.id = id
        self.name = name
        self.title = title
        self.rating = rating
        self.provisional = provisional
        self.online = online
    }
}

public struct PlayStrategyOpponentSummary: Sendable, Codable, Equatable {
    public let id: String?
    public let username: String?
    public let rating: Int?
    public let ai: Int?

    public init(id: String? = nil, username: String? = nil, rating: Int? = nil, ai: Int? = nil) {
        self.id = id
        self.username = username
        self.rating = rating
        self.ai = ai
    }
}

public struct PlayStrategyVariantInfo: Sendable, Codable, Equatable {
    public let key: String
    public let name: String?
    public let short: String?

    public var variantKey: PlayStrategyVariantKey? {
        PlayStrategyVariantKey.parse(key)
    }

    public init(key: String, name: String? = nil, short: String? = nil) {
        self.key = key
        self.name = name
        self.short = short
    }
}

public struct PlayStrategyTimeControlInfo: Sendable, Codable, Equatable {
    public let type: String
    public let limit: Int?
    public let increment: Int?
    public let daysPerTurn: Int?
    public let show: String?

    public init(
        type: String,
        limit: Int? = nil,
        increment: Int? = nil,
        daysPerTurn: Int? = nil,
        show: String? = nil
    ) {
        self.type = type
        self.limit = limit
        self.increment = increment
        self.daysPerTurn = daysPerTurn
        self.show = show
    }
}

public struct PlayStrategyChallenge: Sendable, Codable, Equatable {
    public var id: String
    public var url: String?
    public var status: String?
    public var challenger: PlayStrategyUserSummary
    public var destUser: PlayStrategyUserSummary?
    public var variant: PlayStrategyVariantInfo
    public var rated: Bool
    public var speed: String?
    public var timeControl: PlayStrategyTimeControlInfo
    public var color: String?
    public var finalColor: String?
    public var initialFen: String?

    public init(
        id: String,
        challenger: PlayStrategyUserSummary,
        variant: PlayStrategyVariantInfo,
        rated: Bool,
        timeControl: PlayStrategyTimeControlInfo
    ) {
        self.id = id
        self.challenger = challenger
        self.variant = variant
        self.rated = rated
        self.timeControl = timeControl
    }
}

public struct PlayStrategyGameSummary: Sendable, Codable, Equatable {
    public let gameId: String?
    public let id: String?
    public let fullId: String?
    public let color: String?
    public let fen: String?
    public let hasMoved: Bool?
    public let isMyTurn: Bool?
    public let lastMove: String?
    public let rated: Bool?
    public let variant: PlayStrategyVariantInfo?
    public let speed: String?
    public let opponent: PlayStrategyOpponentSummary?

    public var resolvedGameId: String {
        gameId ?? id ?? fullId ?? ""
    }

    public init(
        gameId: String? = nil,
        id: String? = nil,
        fullId: String? = nil,
        color: String? = nil,
        variant: PlayStrategyVariantInfo? = nil,
        opponent: PlayStrategyOpponentSummary? = nil
    ) {
        self.gameId = gameId
        self.id = id
        self.fullId = fullId
        self.color = color
        self.fen = nil
        self.hasMoved = nil
        self.isMyTurn = nil
        self.lastMove = nil
        self.rated = nil
        self.variant = variant
        self.speed = nil
        self.opponent = opponent
    }
}

public struct PlayStrategyNowPlayingResponse: Sendable, Codable, Equatable {
    public let nowPlaying: [PlayStrategyGameSummary]

    public init(nowPlaying: [PlayStrategyGameSummary]) {
        self.nowPlaying = nowPlaying
    }
}

public struct PlayStrategyGamePlayer: Sendable, Codable, Equatable {
    public let id: String?
    public let name: String?
    public let title: String?
    public let rating: Int?
    public let provisional: Bool?
    public let aiLevel: Int?

    public var isBot: Bool {
        title?.uppercased() == "BOT"
    }

    public init(
        id: String? = nil,
        name: String? = nil,
        title: String? = nil,
        rating: Int? = nil,
        provisional: Bool? = nil,
        aiLevel: Int? = nil
    ) {
        self.id = id
        self.name = name
        self.title = title
        self.rating = rating
        self.provisional = provisional
        self.aiLevel = aiLevel
    }
}

public struct PlayStrategyGameClock: Sendable, Codable, Equatable {
    public let initial: Int
    public let increment: Int

    public init(initial: Int, increment: Int) {
        self.initial = initial
        self.increment = increment
    }
}

public struct PlayStrategyGameStatePayload: Sendable, Codable, Equatable {
    public var moves: String
    public var wtime: Int?
    public var btime: Int?
    public var winc: Int?
    public var binc: Int?
    public var status: String
    public var winner: String?
    public var wdraw: Bool?
    public var bdraw: Bool?

    public var isOngoing: Bool {
        status == "created" || status == "started"
    }

    public var moveList: [String] {
        moves.split(whereSeparator: \.isWhitespace).map(String.init)
    }

    public var atomicMoveCount: Int {
        moveList.reduce(0) { total, token in
            let hops = token.split(separator: ",").count
            return total + max(1, hops)
        }
    }

    public var whiteTimeMs: Int { max(0, wtime ?? 180_000) }
    public var blackTimeMs: Int { max(0, btime ?? 180_000) }
    public var whiteIncMs: Int { max(0, winc ?? 0) }
    public var blackIncMs: Int { max(0, binc ?? 0) }

    public init(
        moves: String,
        wtime: Int? = nil,
        btime: Int? = nil,
        winc: Int? = nil,
        binc: Int? = nil,
        status: String
    ) {
        self.moves = moves
        self.wtime = wtime
        self.btime = btime
        self.winc = winc
        self.binc = binc
        self.status = status
    }
}

public struct PlayStrategyGameFullPayload: Sendable, Codable, Equatable {
    public var id: String
    public var variant: PlayStrategyVariantInfo
    public var clock: PlayStrategyGameClock?
    public var speed: String?
    public var rated: Bool?
    public var createdAt: Int64?
    public var white: PlayStrategyGamePlayer
    public var black: PlayStrategyGamePlayer
    public var initialFen: String?
    public var state: PlayStrategyGameStatePayload

    private enum CodingKeys: String, CodingKey {
        case id, variant, clock, speed, rated, createdAt, white, black, p1, p2, initialFen, state
    }

    public var resolvedInitialFen: String {
        let trimmed = initialFen?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return trimmed.isEmpty ? "startpos" : trimmed
    }

    public init(
        id: String,
        variant: PlayStrategyVariantInfo,
        white: PlayStrategyGamePlayer,
        black: PlayStrategyGamePlayer,
        initialFen: String? = "startpos",
        state: PlayStrategyGameStatePayload
    ) {
        self.id = id
        self.variant = variant
        self.white = white
        self.black = black
        self.initialFen = initialFen
        self.state = state
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(String.self, forKey: .id)
        variant = try container.decode(PlayStrategyVariantInfo.self, forKey: .variant)
        clock = try container.decodeIfPresent(PlayStrategyGameClock.self, forKey: .clock)
        speed = try container.decodeIfPresent(String.self, forKey: .speed)
        rated = try container.decodeIfPresent(Bool.self, forKey: .rated)
        createdAt = try container.decodeIfPresent(Int64.self, forKey: .createdAt)
        white = try container.decodeIfPresent(PlayStrategyGamePlayer.self, forKey: .white)
            ?? container.decode(PlayStrategyGamePlayer.self, forKey: .p1)
        black = try container.decodeIfPresent(PlayStrategyGamePlayer.self, forKey: .black)
            ?? container.decode(PlayStrategyGamePlayer.self, forKey: .p2)
        initialFen = try container.decodeIfPresent(String.self, forKey: .initialFen)
        state = try container.decode(PlayStrategyGameStatePayload.self, forKey: .state)
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encode(variant, forKey: .variant)
        try container.encodeIfPresent(clock, forKey: .clock)
        try container.encodeIfPresent(speed, forKey: .speed)
        try container.encodeIfPresent(rated, forKey: .rated)
        try container.encodeIfPresent(createdAt, forKey: .createdAt)
        try container.encode(white, forKey: .white)
        try container.encode(black, forKey: .black)
        try container.encodeIfPresent(initialFen, forKey: .initialFen)
        try container.encode(state, forKey: .state)
    }
}

public struct PlayStrategyCreatedChallenge: Sendable, Codable, Equatable {
    public let id: String
    public let url: String?
    public let status: String?

    private enum CodingKeys: String, CodingKey {
        case id, url, status, challenge
    }

    private struct Inner: Codable {
        let id: String
        let url: String?
        let status: String?
    }

    public init(id: String, url: String? = nil, status: String? = nil) {
        self.id = id
        self.url = url
        self.status = status
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        if let nested = try container.decodeIfPresent(Inner.self, forKey: .challenge) {
            id = nested.id
            url = nested.url
            status = nested.status
        } else {
            id = try container.decode(String.self, forKey: .id)
            url = try container.decodeIfPresent(String.self, forKey: .url)
            status = try container.decodeIfPresent(String.self, forKey: .status)
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encodeIfPresent(url, forKey: .url)
        try container.encodeIfPresent(status, forKey: .status)
    }
}
