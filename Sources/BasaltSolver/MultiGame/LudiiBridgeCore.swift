import Foundation

public enum LudiiBoardShape: String, Sendable, Codable, Equatable {
    case square
    case rectangle
    case hex
}

public enum LudiiBridgeError: Error, Sendable, Equatable {
    case invalidLudHeader(String)
    case invalidBoardDimensions(width: Int, height: Int)
    case invalidPatternID(id: Int, maxPatternID: Int)
    case policyLengthMismatch(expected: Int, actual: Int)
    case nonFiniteOutput(String)
    case emptyMoves
    case duplicateMoveKey(String)
    case requestMismatch(String)
}

public struct LudiiGameDescriptor: Sendable, Codable, Equatable {
    public let gameName: String
    public let playerCount: Int
    public let boardShape: LudiiBoardShape
    public let geometry: BoardGeometry
    public let turnRule: String
    public let maxPatternID: Int

    public init(
        gameName: String,
        playerCount: Int,
        boardShape: LudiiBoardShape,
        geometry: BoardGeometry,
        turnRule: String = "alternating",
        maxPatternID: Int = 256
    ) {
        self.gameName = gameName
        self.playerCount = playerCount
        self.boardShape = boardShape
        self.geometry = geometry
        self.turnRule = turnRule
        self.maxPatternID = maxPatternID
    }
}

public struct LudiiMovePolicy: Sendable, Codable, Equatable {
    public let moveKey: String
    public let probability: Float

    public init(moveKey: String, probability: Float) {
        self.moveKey = moveKey
        self.probability = probability
    }
}

public struct LudiiParityRequest: Sendable, Codable, Equatable {
    public let gameName: String
    public let stateHash: String
    public let patternIDs: [Int]
    public let legalMoves: [String]

    public init(gameName: String, stateHash: String, patternIDs: [Int], legalMoves: [String]) {
        self.gameName = gameName
        self.stateHash = stateHash
        self.patternIDs = patternIDs
        self.legalMoves = legalMoves
    }
}

public struct LudiiParityResponse: Sendable, Codable, Equatable {
    public let policy: [LudiiMovePolicy]
    public let value: Float
    public let bestMove: String

    public init(policy: [LudiiMovePolicy], value: Float, bestMove: String) {
        self.policy = policy
        self.value = value
        self.bestMove = bestMove
    }
}

public struct LudiiParityVerdict: Sendable, Codable, Equatable {
    public let passed: Bool
    public let maxPolicyDiff: Float
    public let valueDiff: Float
    public let bestMoveMatches: Bool
    public let tolerance: Float
    public let referenceBestMove: String
    public let candidateBestMove: String
    public let reason: String?
}

public enum LudiiBridgeCore {
    public static func parseLudHeader(
        _ source: String,
        maxPatternID: Int = 256
    ) throws(LudiiBridgeError) -> LudiiGameDescriptor {
        guard maxPatternID > 0 else {
            throw .invalidLudHeader("maxPatternID must be positive")
        }
        let cleaned = stripLudComments(source)
        let gameName = try parseGameName(cleaned)
        let playerCount = try parsePlayerCount(cleaned)
        let (shape, width, height) = try parseBoardGeometry(cleaned)
        guard (1 ... 64).contains(width), (1 ... 64).contains(height) else {
            throw .invalidBoardDimensions(width: width, height: height)
        }
        let descriptor = LudiiGameDescriptor(
            gameName: gameName,
            playerCount: playerCount,
            boardShape: shape,
            geometry: BoardGeometry(width: width, height: height),
            turnRule: parseTurnRule(cleaned),
            maxPatternID: maxPatternID
        )
        try validateDescriptor(descriptor)
        return descriptor
    }

    public static func validateDescriptor(_ descriptor: LudiiGameDescriptor) throws(LudiiBridgeError) {
        let trimmed = descriptor.gameName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw .invalidLudHeader("Empty game name")
        }
        guard (1 ... 16).contains(descriptor.playerCount) else {
            throw .invalidLudHeader("Unsupported player count \(descriptor.playerCount)")
        }
        guard (1 ... 64).contains(descriptor.geometry.width), (1 ... 64).contains(descriptor.geometry.height) else {
            throw .invalidBoardDimensions(width: descriptor.geometry.width, height: descriptor.geometry.height)
        }
        guard descriptor.maxPatternID > 0 else {
            throw .invalidLudHeader("maxPatternID must be positive")
        }
    }

    public static func validatePatternIDs(
        _ patternIDs: [Int],
        maxPatternID: Int
    ) throws(LudiiBridgeError) {
        guard maxPatternID > 0 else {
            throw .invalidLudHeader("maxPatternID must be positive")
        }
        for id in patternIDs where id < 0 || id >= maxPatternID {
            throw .invalidPatternID(id: id, maxPatternID: maxPatternID)
        }
    }

    public static func validateRequest(
        _ request: LudiiParityRequest,
        descriptor: LudiiGameDescriptor
    ) throws(LudiiBridgeError) {
        try validateDescriptor(descriptor)
        guard request.gameName == descriptor.gameName else {
            throw .requestMismatch("Request game '\(request.gameName)' mismatches descriptor '\(descriptor.gameName)'")
        }
        guard !request.legalMoves.isEmpty else {
            throw .emptyMoves
        }
        var seen: Set<String> = []
        for key in request.legalMoves {
            guard seen.insert(key).inserted else {
                throw .duplicateMoveKey(key)
            }
        }
        try validatePatternIDs(request.patternIDs, maxPatternID: descriptor.maxPatternID)
    }

    public static func parityResponse(
        from evaluation: MultiGameEvaluation,
        legalMoves: [String]
    ) throws(LudiiBridgeError) -> LudiiParityResponse {
        guard !legalMoves.isEmpty else {
            throw .emptyMoves
        }
        var seenMoves: Set<String> = []
        for key in legalMoves {
            guard seenMoves.insert(key).inserted else {
                throw .duplicateMoveKey(key)
            }
        }
        guard evaluation.value.isFinite else {
            throw .nonFiniteOutput("Evaluation value is non-finite")
        }
        guard evaluation.policyLogits.count >= legalMoves.count else {
            throw .policyLengthMismatch(expected: legalMoves.count, actual: evaluation.policyLogits.count)
        }
        let slice = Array(evaluation.policyLogits.prefix(legalMoves.count))
        guard slice.allSatisfy(\.isFinite) else {
            throw .nonFiniteOutput("Evaluation policyLogits contain non-finite values")
        }
        let maxLogit = slice.max() ?? 0
        let exps = slice.map { Foundation.exp(Double($0 - maxLogit)) }
        let sumExp = max(1e-12, exps.reduce(0, +))
        var policy: [LudiiMovePolicy] = []
        policy.reserveCapacity(legalMoves.count)
        var bestIdx = 0
        for idx in 0 ..< legalMoves.count {
            let prob = Float(exps[idx] / sumExp)
            policy.append(LudiiMovePolicy(moveKey: legalMoves[idx], probability: prob))
            if slice[idx] > slice[bestIdx] { bestIdx = idx }
        }
        return LudiiParityResponse(policy: policy, value: evaluation.value, bestMove: legalMoves[bestIdx])
    }

    public static func verifyParity(
        reference: LudiiParityResponse,
        candidate: LudiiParityResponse,
        tolerance: Float = 1e-4
    ) throws(LudiiBridgeError) -> LudiiParityVerdict {
        guard tolerance.isFinite, tolerance >= 0 else {
            throw .nonFiniteOutput("Tolerance must be finite and non-negative")
        }
        guard !reference.policy.isEmpty else {
            throw .emptyMoves
        }
        guard reference.policy.count == candidate.policy.count else {
            throw .policyLengthMismatch(expected: reference.policy.count, actual: candidate.policy.count)
        }
        try validateFiniteResponse(reference, label: "reference")
        try validateFiniteResponse(candidate, label: "candidate")
        let maxPolicyDiff = try computeMaxPolicyDiff(reference: reference.policy, candidate: candidate.policy)
        let valueDiff = candidate.value - reference.value
        let bestMoveMatches = reference.bestMove == candidate.bestMove
        let passed = bestMoveMatches && maxPolicyDiff <= tolerance && abs(valueDiff) <= tolerance
        let reason = passed ? nil : parityFailureReason(
            reference: reference,
            candidate: candidate,
            maxPolicyDiff: maxPolicyDiff,
            tolerance: tolerance
        )
        return LudiiParityVerdict(
            passed: passed,
            maxPolicyDiff: maxPolicyDiff,
            valueDiff: valueDiff,
            bestMoveMatches: bestMoveMatches,
            tolerance: tolerance,
            referenceBestMove: reference.bestMove,
            candidateBestMove: candidate.bestMove,
            reason: reason
        )
    }
}

extension LudiiBridgeCore {
    private static func advanceQuotedLiteral(_ chars: [Character], index: Int, out: inout String) -> Int {
        var i = index + 1
        out.append("\"")
        while i < chars.count {
            let ch = chars[i]
            out.append(ch)
            if ch == "\\" && i + 1 < chars.count {
                i += 1
                out.append(chars[i])
            } else if ch == "\"" {
                return i + 1
            }
            i += 1
        }
        return i
    }

    private static func skipLineComment(_ chars: [Character], from index: Int) -> Int {
        var i = index
        while i < chars.count && chars[i] != "\n" { i += 1 }
        return i
    }

    private static func skipBlockComment(_ chars: [Character], from index: Int) -> Int {
        var i = index + 2
        while i + 1 < chars.count && !(chars[i] == "*" && chars[i + 1] == "/") { i += 1 }
        return min(chars.count, i + 2)
    }

    private static func stripLudComments(_ source: String) -> String {
        var out = ""
        out.reserveCapacity(source.count)
        let chars = Array(source)
        var i = 0
        while i < chars.count {
            let next: Character? = (i + 1 < chars.count) ? chars[i + 1] : nil
            if chars[i] == "\"" {
                i = advanceQuotedLiteral(chars, index: i, out: &out)
            } else if chars[i] == ";" || (chars[i] == "/" && next == "/") {
                i = skipLineComment(chars, from: i)
            } else if chars[i] == "/" && next == "*" {
                i = skipBlockComment(chars, from: i)
            } else {
                out.append(chars[i])
                i += 1
            }
        }
        return out
    }

    private static func firstCapture(_ source: String, pattern: String) -> [String]? {
        guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else { return nil }
        let nsRange = NSRange(source.startIndex ..< source.endIndex, in: source)
        guard let match = regex.firstMatch(in: source, options: [], range: nsRange) else { return nil }
        var captures: [String] = []
        captures.reserveCapacity(match.numberOfRanges)
        for idx in 1 ..< match.numberOfRanges {
            let r = match.range(at: idx)
            if r.location != NSNotFound, let swiftRange = Range(r, in: source) {
                captures.append(String(source[swiftRange]))
            }
        }
        return captures
    }

    private static func parseGameName(_ source: String) throws(LudiiBridgeError) -> String {
        guard let caps = firstCapture(source, pattern: "\\(\\s*game\\s+\"([^\"]+)\""), let raw = caps.first else {
            throw .invalidLudHeader("Missing (game \"...\") header")
        }
        let name = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else {
            throw .invalidLudHeader("Empty (game \"...\") header")
        }
        return name
    }

    private static func parsePlayerCount(_ source: String) throws(LudiiBridgeError) -> Int {
        guard let caps = firstCapture(source, pattern: "\\(\\s*players\\s+(-?\\d+)\\s*\\)"), let raw = caps.first else {
            return 2
        }
        guard let count = Int(raw), (1 ... 16).contains(count) else {
            throw .invalidLudHeader("Invalid (players \(raw)) header")
        }
        return count
    }

    private static func parseBoardGeometry(_ source: String) throws(LudiiBridgeError) -> (LudiiBoardShape, Int, Int) {
        if let caps = firstCapture(source, pattern: "\\(\\s*board\\s+\\(\\s*rectangle\\s+(-?\\d+)\\s+(-?\\d+)"),
           caps.count == 2, let w = Int(caps[0]), let h = Int(caps[1]) {
            return (.rectangle, w, h)
        }
        if let caps = firstCapture(source, pattern: "\\(\\s*board\\s+\\(\\s*square\\s+(-?\\d+)"),
           let raw = caps.first, let w = Int(raw) {
            return (.square, w, w)
        }
        if let caps = firstCapture(source, pattern: "\\(\\s*board\\s+\\(\\s*hex\\s+(-?\\d+)\\s+(-?\\d+)"),
           caps.count == 2, let w = Int(caps[0]), let h = Int(caps[1]) {
            return (.hex, w, h)
        }
        if let caps = firstCapture(source, pattern: "\\(\\s*board\\s+\\(\\s*hex(?:\\s+\\(\\s*square)?(?:\\s+lim:|\\s+)(-?\\d+)"),
           let raw = caps.first, let size = Int(raw) {
            return (.hex, size, size)
        }
        throw .invalidLudHeader("Missing or unsupported (board ...) shape in .lud header")
    }

    private static func parseTurnRule(_ source: String) -> String {
        if let caps = firstCapture(source, pattern: "\\(\\s*turnRule\\s+\"([^\"]+)\"\\s*\\)"), let raw = caps.first {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { return trimmed }
        }
        if firstCapture(source, pattern: "\\b(simultaneous)\\b") != nil { return "simultaneous" }
        if firstCapture(source, pattern: "\\b(pass)\\b") != nil { return "alternating_pass" }
        return "alternating"
    }
}

extension LudiiBridgeCore {
    private static func validateFiniteResponse(
        _ response: LudiiParityResponse,
        label: String
    ) throws(LudiiBridgeError) {
        guard response.value.isFinite else {
            throw .nonFiniteOutput("\(label).value is non-finite")
        }
        for item in response.policy where !item.probability.isFinite {
            throw .nonFiniteOutput("\(label).policy[\(item.moveKey)] is non-finite")
        }
    }

    private static func computeMaxPolicyDiff(
        reference: [LudiiMovePolicy],
        candidate: [LudiiMovePolicy]
    ) throws(LudiiBridgeError) -> Float {
        var refSeen: Set<String> = []
        refSeen.reserveCapacity(reference.count)
        for item in reference {
            guard refSeen.insert(item.moveKey).inserted else {
                throw .duplicateMoveKey(item.moveKey)
            }
        }
        var candMap: [String: Float] = [:]
        candMap.reserveCapacity(candidate.count)
        for item in candidate {
            guard candMap.updateValue(item.probability, forKey: item.moveKey) == nil else {
                throw .duplicateMoveKey(item.moveKey)
            }
        }
        guard candMap.count == reference.count else {
            throw .policyLengthMismatch(expected: reference.count, actual: candMap.count)
        }
        var maxDiff: Float = 0
        for refItem in reference {
            guard let candProb = candMap[refItem.moveKey] else {
                throw .policyLengthMismatch(expected: reference.count, actual: candMap.count)
            }
            maxDiff = max(maxDiff, abs(candProb - refItem.probability))
        }
        return maxDiff
    }

    private static func parityFailureReason(
        reference: LudiiParityResponse,
        candidate: LudiiParityResponse,
        maxPolicyDiff: Float,
        tolerance: Float
    ) -> String {
        var parts: [String] = []
        if reference.bestMove != candidate.bestMove {
            parts.append("bestMove mismatch (\(reference.bestMove) vs \(candidate.bestMove))")
        }
        if maxPolicyDiff > tolerance {
            parts.append("maxPolicyDiff \(maxPolicyDiff) > \(tolerance)")
        }
        let absValueDiff = abs(candidate.value - reference.value)
        if absValueDiff > tolerance {
            parts.append("abs(valueDiff) \(absValueDiff) > \(tolerance)")
        }
        return parts.joined(separator: "; ")
    }
}
