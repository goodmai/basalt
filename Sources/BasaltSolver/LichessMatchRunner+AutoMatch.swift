import Foundation

enum LichessAutoMatchFilter {
    static func candidates(
        from bots: [LichessOnlineBotUser],
        account: LichessAccountProfile,
        config: LichessMatchSessionConfig
    ) -> [String] {
        let speedKey = outgoingPerfKey(config: config)
        let minRating = config.filter.minChallengerRating
        let maxRating = config.filter.maxChallengerRating
        var seen: Set<String> = [account.id.lowercased(), account.username.lowercased()]
        var scored: [(rating: Int, username: String)] = []
        for bot in bots where bot.disabled != true && seen.insert(bot.id.lowercased()).inserted {
            let rating = botPerfRating(bot, speedKey: speedKey)
            if let minRating, (rating ?? Int.min) < minRating { continue }
            if let maxRating, (rating ?? Int.max) > maxRating { continue }
            scored.append((rating ?? 1500, bot.username))
        }
        if minRating != nil || maxRating != nil {
            scored.sort { lhs, rhs in
                if lhs.rating != rhs.rating { return lhs.rating < rhs.rating }
                return lhs.username.lowercased() < rhs.username.lowercased()
            }
        }
        return scored.map(\.username)
    }

    private static func outgoingPerfKey(config: LichessMatchSessionConfig) -> String {
        if config.outgoingVariant == .chess960 { return "chess960" }
        let totalSeconds = config.outgoingTimeControl.initialSeconds + 40 * config.outgoingTimeControl.incrementSeconds
        if totalSeconds < 180 { return "bullet" }
        if totalSeconds < 480 { return "blitz" }
        return "rapid"
    }

    private static func botPerfRating(_ bot: LichessOnlineBotUser, speedKey: String) -> Int? {
        guard let perfs = bot.perfs else { return nil }
        if let exact = perfs[speedKey]?.rating { return exact }
        return perfs["blitz"]?.rating ?? perfs["rapid"]?.rating ?? perfs["bullet"]?.rating
    }
}
