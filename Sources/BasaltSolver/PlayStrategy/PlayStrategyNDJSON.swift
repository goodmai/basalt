import Foundation

public enum PlayStrategyStreamEvent: Sendable, Equatable {
    case challenge(PlayStrategyChallenge)
    case challengeCanceled(PlayStrategyChallenge)
    case challengeDeclined(PlayStrategyChallenge)
    case gameStart(PlayStrategyGameSummary)
    case gameFinish(PlayStrategyGameSummary)
    case unknown(String)
}

public enum PlayStrategyGameStreamEvent: Sendable, Equatable {
    case gameFull(PlayStrategyGameFullPayload)
    case gameState(PlayStrategyGameStatePayload)
    case chatLine(username: String, text: String, room: String)
    case opponentGone(gone: Bool, claimWinInSeconds: Int?)
    case unknown(String)
}

public enum PlayStrategyNDJSONParser {
    private struct EventEnvelope: Decodable {
        let type: String
        let challenge: PlayStrategyChallenge?
        let game: PlayStrategyGameSummary?
    }

    private struct GameEnvelope: Decodable {
        let type: String
        let username: String?
        let text: String?
        let room: String?
        let gone: Bool?
        let claimWinInSeconds: Int?
    }

    public static func decodeStreamEvent(line: String) throws(PlayStrategyBotError) -> PlayStrategyStreamEvent? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let data = Data(trimmed.utf8)
        let envelope: EventEnvelope
        do {
            envelope = try JSONDecoder().decode(EventEnvelope.self, from: data)
        } catch {
            throw .malformedNDJSON("event envelope: \(error.localizedDescription)")
        }
        return try mapStreamEnvelope(envelope)
    }

    public static func decodeGameEvent(line: String) throws(PlayStrategyBotError) -> PlayStrategyGameStreamEvent? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let data = Data(trimmed.utf8)
        let decoder = JSONDecoder()
        let envelope: GameEnvelope
        do {
            envelope = try decoder.decode(GameEnvelope.self, from: data)
        } catch {
            throw .malformedNDJSON("game envelope: \(error.localizedDescription)")
        }
        return try mapGameEnvelope(envelope, data: data, decoder: decoder)
    }

    public static func decodeOnlineBot(line: String) throws(PlayStrategyBotError) -> PlayStrategyOnlineBotUser? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        do {
            return try JSONDecoder().decode(PlayStrategyOnlineBotUser.self, from: Data(trimmed.utf8))
        } catch {
            throw .malformedNDJSON("online bot user: \(error.localizedDescription)")
        }
    }

    private static func mapStreamEnvelope(
        _ env: EventEnvelope
    ) throws(PlayStrategyBotError) -> PlayStrategyStreamEvent {
        switch env.type {
        case "challenge":
            guard let ch = env.challenge else { throw .malformedNDJSON("missing challenge payload") }
            return .challenge(ch)
        case "challengeCanceled":
            guard let ch = env.challenge else { throw .malformedNDJSON("missing challengeCanceled payload") }
            return .challengeCanceled(ch)
        case "challengeDeclined":
            guard let ch = env.challenge else { throw .malformedNDJSON("missing challengeDeclined payload") }
            return .challengeDeclined(ch)
        case "gameStart":
            guard let game = env.game else { throw .malformedNDJSON("missing gameStart payload") }
            return .gameStart(game)
        case "gameFinish":
            guard let game = env.game else { throw .malformedNDJSON("missing gameFinish payload") }
            return .gameFinish(game)
        default:
            return .unknown(env.type)
        }
    }

    private static func mapGameEnvelope(
        _ env: GameEnvelope,
        data: Data,
        decoder: JSONDecoder
    ) throws(PlayStrategyBotError) -> PlayStrategyGameStreamEvent {
        switch env.type {
        case "gameFull":
            do {
                return .gameFull(try decoder.decode(PlayStrategyGameFullPayload.self, from: data))
            } catch {
                throw .malformedNDJSON("gameFull: \(error.localizedDescription)")
            }
        case "gameState":
            do {
                return .gameState(try decoder.decode(PlayStrategyGameStatePayload.self, from: data))
            } catch {
                throw .malformedNDJSON("gameState: \(error.localizedDescription)")
            }
        case "chatLine":
            return .chatLine(username: env.username ?? "", text: env.text ?? "", room: env.room ?? "player")
        case "opponentGone":
            return .opponentGone(gone: env.gone ?? false, claimWinInSeconds: env.claimWinInSeconds)
        default:
            return .unknown(env.type)
        }
    }
}
