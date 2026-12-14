import BasaltEnvs
import Foundation

public struct PlayStrategyDraughtsUCIMove: Sendable, Equatable, Hashable {
    public let squares: [Int]
    public let maxSquare: Int

    public var orig: Int { squares[0] }
    public var dest: Int { squares[squares.count - 1] }
    public var isMultiJump: Bool { squares.count > 2 }

    public var uci: String {
        squares.map(Self.formatSquare).joined()
    }

    public var hopStrings: [String] {
        guard squares.count >= 2 else { return [] }
        var hops: [String] = []
        hops.reserveCapacity(squares.count - 1)
        for idx in 0 ..< (squares.count - 1) {
            hops.append(Self.formatSquare(squares[idx]) + Self.formatSquare(squares[idx + 1]))
        }
        return hops
    }

    public init(squares: [Int], maxSquare: Int = 50) throws(PlayStrategyBotError) {
        guard squares.count >= 2 else {
            throw .invalidNotation("Draughts UCI move requires at least 2 squares")
        }
        for idx in 0 ..< squares.count {
            let sq = squares[idx]
            guard (1 ... maxSquare).contains(sq) else {
                throw .invalidNotation("Draughts square \(sq) out of range 1...\(maxSquare)")
            }
            if idx > 0, squares[idx - 1] == sq {
                throw .invalidNotation("Draughts UCI move contains duplicate consecutive square \(sq)")
            }
        }
        self.squares = squares
        self.maxSquare = maxSquare
    }

    public static func formatSquare(_ square: Int) -> String {
        square < 10 ? "0\(square)" : "\(square)"
    }

    public static func parse(_ raw: String, maxSquare: Int = 50) throws(PlayStrategyBotError) -> PlayStrategyDraughtsUCIMove {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let bytes = Array(trimmed.utf8)
        guard bytes.count >= 4, bytes.count % 2 == 0 else {
            throw .invalidNotation("Draughts UCI '\(raw)' must have an even length >= 4")
        }
        var squares: [Int] = []
        squares.reserveCapacity(bytes.count / 2)
        var cursor = 0
        while cursor < bytes.count {
            let d1 = bytes[cursor]
            let d2 = bytes[cursor + 1]
            guard d1 >= 48 && d1 <= 57 && d2 >= 48 && d2 <= 57 else {
                throw .invalidNotation("Draughts UCI '\(raw)' must contain only ASCII digits")
            }
            squares.append(Int(d1 - 48) * 10 + Int(d2 - 48))
            cursor += 2
        }
        return try PlayStrategyDraughtsUCIMove(squares: squares, maxSquare: maxSquare)
    }
}

public enum PlayStrategyDraughtsCodec {
    public static func parseDraughts100InitialPosition(_ initialFen: String) throws(PlayStrategyBotError) -> Draughts100 {
        let trimmed = initialFen.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed.lowercased() == "startpos" {
            return Draughts100()
        }
        let pdn = normalizePDNFEN(trimmed)
        do {
            return try Draughts100(pdn: pdn)
        } catch {
            throw .invalidPosition("Draughts100 FEN '\(trimmed)': \(error)")
        }
    }

    public static func parseCheckersInitialPosition(
        _ initialFen: String,
        blackMovesFirst: Bool = false
    ) throws(PlayStrategyBotError) -> Checkers {
        let trimmed = initialFen.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed.lowercased() == "startpos" {
            guard blackMovesFirst else { return Checkers() }
            do {
                return try Checkers(pdn: "B:W21-32:B1-12")
            } catch {
                throw .invalidPosition("Checkers English startpos: \(error)")
            }
        }
        let pdn = normalizePDNFEN(trimmed)
        do {
            return try Checkers(pdn: pdn)
        } catch {
            throw .invalidPosition("Checkers FEN '\(trimmed)': \(error)")
        }
    }

    public static func applyMove(_ uci: String, to position: inout Draughts100) throws(PlayStrategyBotError) {
        if uci.contains(",") {
            for hop in uci.split(separator: ",", omittingEmptySubsequences: true) {
                try applyMove(String(hop), to: &position)
            }
            return
        }
        let parsed = try PlayStrategyDraughtsUCIMove.parse(uci, maxSquare: 50)
        if parsed.squares.count == 2 {
            if let direct = tryApplyDirectDraughts100(from: parsed.orig, to: parsed.dest, position: position) {
                position = direct
                return
            }
            if let chain = findDraughts100CaptureChain(from: parsed.orig, target: parsed.dest, position: position) {
                position = chain
                return
            }
            throw .illegalMove(move: uci, detail: "no legal Draughts100 move for \(position.pdn)")
        }
        var next = position
        var ended = false
        for idx in 0 ..< (parsed.squares.count - 1) {
            let hopFrom = parsed.squares[idx]
            let hopTo = parsed.squares[idx + 1]
            guard let action = matchingDraughts100Action(from: hopFrom, to: hopTo, in: next),
                  let step = try? next.step(action)
            else {
                throw .illegalMove(move: uci, detail: "illegal hop \(hopFrom)->\(hopTo) for \(position.pdn)")
            }
            ended = step.sideToMoveChanged
            if ended && idx != parsed.squares.count - 2 {
                throw .illegalMove(move: uci, detail: "extra hops after turn completed")
            }
        }
        guard ended else {
            throw .illegalMove(move: uci, detail: "incomplete multi-capture sequence")
        }
        position = next
    }

    public static func reconstructDraughts100(
        initialFen: String,
        moves: [String]
    ) throws(PlayStrategyBotError) -> (position: Draughts100, historyHashes: [UInt64]) {
        var pos = try parseDraughts100InitialPosition(initialFen)
        var hashes: [UInt64] = []
        hashes.reserveCapacity(moves.count + 1)
        hashes.append(DraughtsDeepSearch.repetitionHash(for: pos))
        for raw in moves {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            try applyMove(trimmed, to: &pos)
            hashes.append(DraughtsDeepSearch.repetitionHash(for: pos))
        }
        return (pos, hashes)
    }

    public static func encodeTurn(
        from position: Draughts100,
        actions: [Int]
    ) throws(PlayStrategyBotError) -> PlayStrategyDraughtsUCIMove {
        guard !actions.isEmpty else {
            throw .invalidNotation("Empty Draughts100 action sequence")
        }
        var copy = position
        var squares: [Int] = []
        var turnEnded = false
        for (idx, action) in actions.enumerated() {
            guard let hop = copy.pdnMove(forAction: action), let pair = parsePDNHopPair(hop) else {
                throw .illegalMove(move: "\(action)", detail: "action not legal in Draughts100")
            }
            if idx == 0 { squares.append(pair.from) }
            squares.append(pair.to)
            guard let step = try? copy.step(action) else {
                throw .illegalMove(move: hop, detail: "failed to step Draughts100 action")
            }
            turnEnded = step.sideToMoveChanged
        }
        guard turnEnded else {
            throw .illegalMove(move: "\(actions)", detail: "Draughts100 turn did not complete")
        }
        return try PlayStrategyDraughtsUCIMove(squares: squares, maxSquare: 50)
    }
}

extension PlayStrategyDraughtsCodec {
    public static func applyMove(_ uci: String, to position: inout Checkers) throws(PlayStrategyBotError) {
        if uci.contains(",") {
            for hop in uci.split(separator: ",", omittingEmptySubsequences: true) {
                try applyMove(String(hop), to: &position)
            }
            return
        }
        let parsed = try PlayStrategyDraughtsUCIMove.parse(uci, maxSquare: 32)
        if parsed.squares.count == 2 {
            if let direct = tryApplyDirectCheckers(from: parsed.orig, to: parsed.dest, position: position) {
                position = direct
                return
            }
            if let chain = findCheckersCaptureChain(from: parsed.orig, target: parsed.dest, position: position) {
                position = chain
                return
            }
            throw .illegalMove(move: uci, detail: "no legal Checkers move for \(position.pdn)")
        }
        var next = position
        var ended = false
        for idx in 0 ..< (parsed.squares.count - 1) {
            let hopFrom = parsed.squares[idx]
            let hopTo = parsed.squares[idx + 1]
            guard let action = matchingCheckersAction(from: hopFrom, to: hopTo, in: next),
                  let step = try? next.step(action)
            else {
                throw .illegalMove(move: uci, detail: "illegal Checkers hop \(hopFrom)->\(hopTo)")
            }
            ended = step.sideToMoveChanged
            if ended && idx != parsed.squares.count - 2 {
                throw .illegalMove(move: uci, detail: "extra Checkers hops after turn ended")
            }
        }
        guard ended else {
            throw .illegalMove(move: uci, detail: "incomplete Checkers multi-jump sequence")
        }
        position = next
    }

    public static func reconstructCheckers(
        initialFen: String,
        moves: [String],
        blackMovesFirst: Bool = false
    ) throws(PlayStrategyBotError) -> (position: Checkers, historyHashes: [UInt64]) {
        let inferredBlackFirst = inferCheckersBlackFirst(
            initialFen: initialFen, moves: moves, fallback: blackMovesFirst
        )
        var pos = try parseCheckersInitialPosition(initialFen, blackMovesFirst: inferredBlackFirst)
        var hashes: [UInt64] = []
        hashes.reserveCapacity(moves.count + 1)
        hashes.append(DraughtsDeepSearch.repetitionHash(for: pos))
        for raw in moves {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            try applyMove(trimmed, to: &pos)
            hashes.append(DraughtsDeepSearch.repetitionHash(for: pos))
        }
        return (pos, hashes)
    }

    public static func encodeTurn(
        from position: Checkers,
        actions: [Int]
    ) throws(PlayStrategyBotError) -> PlayStrategyDraughtsUCIMove {
        guard !actions.isEmpty else {
            throw .invalidNotation("Empty Checkers action sequence")
        }
        var copy = position
        var squares: [Int] = []
        var turnEnded = false
        for (idx, action) in actions.enumerated() {
            guard let hop = copy.pdnMove(forAction: action), let pair = parsePDNHopPair(hop) else {
                throw .illegalMove(move: "\(action)", detail: "action not legal in Checkers")
            }
            if idx == 0 { squares.append(pair.from) }
            squares.append(pair.to)
            guard let step = try? copy.step(action) else {
                throw .illegalMove(move: hop, detail: "failed to step Checkers action")
            }
            turnEnded = step.sideToMoveChanged
        }
        guard turnEnded else {
            throw .illegalMove(move: "\(actions)", detail: "Checkers turn did not complete")
        }
        return try PlayStrategyDraughtsUCIMove(squares: squares, maxSquare: 32)
    }
}

extension PlayStrategyDraughtsCodec {
    private static func inferCheckersBlackFirst(
        initialFen: String,
        moves: [String],
        fallback: Bool
    ) -> Bool {
        let trimmed = initialFen.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.isEmpty || trimmed.lowercased() == "startpos" else { return fallback }
        guard let firstMove = moves.first,
              let parsed = try? PlayStrategyDraughtsUCIMove.parse(firstMove, maxSquare: 32)
        else { return fallback }
        if (1 ... 12).contains(parsed.orig) { return true }
        if (21 ... 32).contains(parsed.orig) { return false }
        return fallback
    }

    private static func normalizePDNFEN(_ fen: String) -> String {
        let clean = fen.trimmingCharacters(in: CharacterSet(charactersIn: " \"'[]"))
        let parts = clean.split(separator: ":", omittingEmptySubsequences: false)
        guard parts.count >= 3 else { return clean }
        return "\(parts[0].uppercased()):\(parts[1]):\(parts[2])"
    }

    private static func parsePDNHopPair(_ notation: String) -> (from: Int, to: Int)? {
        let sep: Character = notation.contains("x") ? "x" : "-"
        let parts = notation.split(separator: sep, maxSplits: 1)
        guard parts.count == 2, let f = Int(parts[0]), let t = Int(parts[1]) else { return nil }
        return (f, t)
    }

    private static func matchingDraughts100Action(from: Int, to: Int, in pos: Draughts100) -> Int? {
        for item in pos.legalMovesPDN {
            if let pair = parsePDNHopPair(item.notation), pair.from == from && pair.to == to {
                return item.action
            }
        }
        return nil
    }

    private static func matchingCheckersAction(from: Int, to: Int, in pos: Checkers) -> Int? {
        for item in pos.legalMovesPDN {
            if let pair = parsePDNHopPair(item.notation), pair.from == from && pair.to == to {
                return item.action
            }
        }
        return nil
    }

    private static func tryApplyDirectDraughts100(from: Int, to: Int, position: Draughts100) -> Draughts100? {
        guard let action = matchingDraughts100Action(from: from, to: to, in: position) else { return nil }
        var copy = position
        guard (try? copy.step(action)) != nil else { return nil }
        return copy
    }

    private static func findDraughts100CaptureChain(
        from orig: Int,
        target: Int,
        position: Draughts100
    ) -> Draughts100? {
        for item in position.legalMovesPDN {
            guard let pair = parsePDNHopPair(item.notation), pair.from == orig else { continue }
            var next = position
            guard let step = try? next.step(item.action) else { continue }
            if step.sideToMoveChanged {
                if pair.to == target { return next }
            } else if let found = findDraughts100CaptureChain(from: pair.to, target: target, position: next) {
                return found
            }
        }
        return nil
    }

    private static func tryApplyDirectCheckers(from: Int, to: Int, position: Checkers) -> Checkers? {
        guard let action = matchingCheckersAction(from: from, to: to, in: position) else { return nil }
        var copy = position
        guard (try? copy.step(action)) != nil else { return nil }
        return copy
    }

    private static func findCheckersCaptureChain(
        from orig: Int,
        target: Int,
        position: Checkers
    ) -> Checkers? {
        for item in position.legalMovesPDN {
            guard let pair = parsePDNHopPair(item.notation), pair.from == orig else { continue }
            var next = position
            guard let step = try? next.step(item.action) else { continue }
            if step.sideToMoveChanged {
                if pair.to == target { return next }
            } else if let found = findCheckersCaptureChain(from: pair.to, target: target, position: next) {
                return found
            }
        }
        return nil
    }
}

public struct PlayStrategyBackgammonPoint: Sendable, Equatable, Hashable {
    public static let allKeys: [String] = [
        "l1", "k1", "j1", "i1", "h1", "g1", "f1", "e1", "d1", "c1", "b1", "a1",
        "a2", "b2", "c2", "d2", "e2", "f2", "g2", "h2", "i2", "j2", "k2", "l2",
    ]

    private static let keyToIndex: [String: Int] = {
        var map: [String: Int] = [:]
        map.reserveCapacity(24)
        for (idx, key) in allKeys.enumerated() {
            map[key] = idx
        }
        return map
    }()

    public let index: Int

    public var key: String {
        Self.allKeys[index]
    }

    public init?(index: Int) {
        guard (0 ..< 24).contains(index) else { return nil }
        self.index = index
    }

    public init?(key: String) {
        guard let idx = Self.keyToIndex[key.lowercased()] else { return nil }
        self.index = idx
    }

    public func relativePoint(for player: BackgammonPlayer) -> Int {
        switch player {
        case .white: index + 1
        case .black: 24 - index
        }
    }

    public static func fromRelativePoint(
        _ point: Int,
        for player: BackgammonPlayer
    ) -> PlayStrategyBackgammonPoint? {
        guard (1 ... 24).contains(point) else { return nil }
        let idx = player == .white ? (point - 1) : (24 - point)
        return PlayStrategyBackgammonPoint(index: idx)
    }
}

public enum PlayStrategyBackgammonAction: Sendable, Equatable, Hashable {
    case roll
    case diceRoll(die1: Int, die2: Int)
    case move(from: PlayStrategyBackgammonPoint, to: PlayStrategyBackgammonPoint, isHit: Bool)
    case drop(to: PlayStrategyBackgammonPoint, isHit: Bool)
    case lift(from: PlayStrategyBackgammonPoint, die: Int?)
    case endTurn
    case cubeOffer
    case cubeAccept
    case cubeReject

    public var uci: String {
        switch self {
        case .roll: "roll"
        case .diceRoll(let d1, let d2): "\(d1)/\(d2)"
        case .move(let from, let to, let isHit): "\(from.key)\(to.key)\(isHit ? "x" : "")"
        case .drop(let to, let isHit): "s@\(to.key)\(isHit ? "x" : "")"
        case .lift(let from, let die):
            if let die { "\(die)^\(from.key)" } else { "^\(from.key)" }
        case .endTurn: "endturn"
        case .cubeOffer: "cubeo"
        case .cubeAccept: "cubey"
        case .cubeReject: "cuben"
        }
    }

    public static func parse(_ raw: String) throws(PlayStrategyBotError) -> PlayStrategyBackgammonAction {
        let token = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch token {
        case "roll": return .roll
        case "endturn": return .endTurn
        case "cubeo": return .cubeOffer
        case "cubey": return .cubeAccept
        case "cuben": return .cubeReject
        default: break
        }
        if token.contains("/") { return try parseDiceRoll(token, raw: raw) }
        if token.hasPrefix("s@") { return try parseDrop(token, raw: raw) }
        if token.contains("^") { return try parseLift(token, raw: raw) }
        return try parseMove(token, raw: raw)
    }

    private static func parseDiceRoll(_ token: String, raw: String) throws(PlayStrategyBotError) -> PlayStrategyBackgammonAction {
        let parts = token.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2,
              let d1 = Int(parts[0]), let d2 = Int(parts[1]),
              (1 ... 6).contains(d1), (1 ... 6).contains(d2)
        else {
            throw .invalidNotation("Invalid Backgammon dice roll '\(raw)'")
        }
        return .diceRoll(die1: d1, die2: d2)
    }

    private static func parseDrop(_ token: String, raw: String) throws(PlayStrategyBotError) -> PlayStrategyBackgammonAction {
        var rest = Substring(token).dropFirst(2)
        let isHit = rest.hasSuffix("x")
        if isHit { rest = rest.dropLast() }
        guard let dest = PlayStrategyBackgammonPoint(key: String(rest)) else {
            throw .invalidNotation("Invalid Backgammon bar drop '\(raw)'")
        }
        return .drop(to: dest, isHit: isHit)
    }

    private static func parseLift(_ token: String, raw: String) throws(PlayStrategyBotError) -> PlayStrategyBackgammonAction {
        let parts = token.split(separator: "^", maxSplits: 1, omittingEmptySubsequences: false)
        guard parts.count == 2 else {
            throw .invalidNotation("Invalid Backgammon lift '\(raw)'")
        }
        let prefix = String(parts[0])
        let suffix = String(parts[1])
        if !prefix.isEmpty {
            guard let die = Int(prefix), (1 ... 6).contains(die),
                  let orig = PlayStrategyBackgammonPoint(key: suffix)
            else {
                throw .invalidNotation("Invalid Backgammon lift '\(raw)'")
            }
            return .lift(from: orig, die: die)
        }
        if suffix.count == 3,
           let firstChar = suffix.first,
           let die = Int(String(firstChar)),
           (1 ... 6).contains(die),
           let orig = PlayStrategyBackgammonPoint(key: String(suffix.dropFirst()))
        {
            return .lift(from: orig, die: die)
        }
        guard let orig = PlayStrategyBackgammonPoint(key: suffix) else {
            throw .invalidNotation("Invalid Backgammon lift '\(raw)'")
        }
        return .lift(from: orig, die: nil)
    }

    private static func parseMove(_ token: String, raw: String) throws(PlayStrategyBotError) -> PlayStrategyBackgammonAction {
        var body = Substring(token)
        let isHit = body.hasSuffix("x")
        if isHit { body = body.dropLast() }
        let bytes = Array(body.utf8)
        guard bytes.count == 4 else {
            throw .invalidNotation("Invalid Backgammon UCI action '\(raw)'")
        }
        let fromKey = String(decoding: bytes[0 ..< 2], as: UTF8.self)
        let toKey = String(decoding: bytes[2 ..< 4], as: UTF8.self)
        guard let orig = PlayStrategyBackgammonPoint(key: fromKey),
              let dest = PlayStrategyBackgammonPoint(key: toKey)
        else {
            throw .invalidNotation("Invalid Backgammon points in '\(raw)'")
        }
        return .move(from: orig, to: dest, isHit: isHit)
    }
}
