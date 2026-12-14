import BasaltEnvs

protocol DraughtsSearchBoard: Sendable {
    static var actionSpaceSize: Int { get }
    static var maskWordCount: Int { get }
    var outcome: EnvOutcome { get }
    var legalMask: ActionMask { get }
    var isMidCaptureChain: Bool { get }
    var hasQuietPromotionCandidate: Bool { get }
    var positionHash: UInt64 { get }
    var repetitionHash: UInt64 { get }
    var nnuePlanes: DraughtsBoardPlanes { get }
    func hasAnyCapture() -> Bool
    func isTactical(_ action: Int) -> Bool
    func isCaptureAction(_ action: Int) -> Bool
    func staticEvaluate() -> Int
    mutating func step(_ action: Int) throws(EnvError) -> StepResult
}

extension Draughts100: DraughtsSearchBoard {
    static var actionSpaceSize: Int { Draughts100Geometry.actionCount }
    static var maskWordCount: Int { Draughts100Geometry.maskWords }
    var isMidCaptureChain: Bool { activeCaptureSquare >= 0 }
    var hasQuietPromotionCandidate: Bool { (ownMen & (UInt64(0b11111) << 40)) != 0 }
    var positionHash: UInt64 { DraughtsPositionHash.hash(draughts100: self) }
    var repetitionHash: UInt64 { DraughtsPositionHash.repetitionHash(draughts100: self) }
    var nnuePlanes: DraughtsBoardPlanes { DraughtsBoardPlanes(self) }

    func hasAnyCapture() -> Bool {
        if activeCaptureSquare >= 0 { return true }
        let opp = opponentMen | opponentKings
        guard opp != 0 else { return false }
        let occ = ownMen | ownKings | opp
        if Self.menHaveCapture(men: ownMen, opp: opp, occ: occ) { return true }
        return ownKings != 0 && Self.kingsHaveCapture(kings: ownKings, opp: opp, occ: occ)
    }

    private static func menHaveCapture(men: UInt64, opp: UInt64, occ: UInt64) -> Bool {
        var bits = men
        while bits != 0 {
            let sq = bits.trailingZeroBitCount
            bits &= bits - 1
            for dir in 0 ..< 4 {
                let over = Int(Draughts100Geometry.raySquare(from: sq, direction: dir, step: 0))
                let land = Int(Draughts100Geometry.raySquare(from: sq, direction: dir, step: 1))
                if over >= 0, land >= 0,
                   (opp & (UInt64(1) << UInt64(over))) != 0,
                   (occ & (UInt64(1) << UInt64(land))) == 0 {
                    return true
                }
            }
        }
        return false
    }

    private static func kingsHaveCapture(kings: UInt64, opp: UInt64, occ: UInt64) -> Bool {
        var bits = kings
        while bits != 0 {
            let sq = bits.trailingZeroBitCount
            bits &= bits - 1
            for dir in 0 ..< 4 {
                for step in 0 ..< 8 {
                    let over = Int(Draughts100Geometry.raySquare(from: sq, direction: dir, step: step))
                    guard over >= 0 else { break }
                    let overBit = UInt64(1) << UInt64(over)
                    if (occ & overBit) == 0 { continue }
                    if (opp & overBit) != 0 {
                        let land = Int(Draughts100Geometry.raySquare(from: sq, direction: dir, step: step + 1))
                        if land >= 0, (occ & (UInt64(1) << UInt64(land))) == 0 { return true }
                    }
                    break
                }
            }
        }
        return false
    }

    func isCaptureAction(_ action: Int) -> Bool {
        guard action >= 0, action < Draughts100Geometry.actionCount else { return false }
        return (Draughts100Geometry.betweenMask[action] & (opponentMen | opponentKings)) != 0
    }

    func staticEvaluate() -> Int {
        Draughts100Evaluator.evaluate(self)
    }
}

extension Checkers: DraughtsSearchBoard {
    static var actionSpaceSize: Int { 128 }
    static var maskWordCount: Int { 2 }
    var isMidCaptureChain: Bool { activeJumpSquare >= 0 }
    var hasQuietPromotionCandidate: Bool { (ownMen & 0x0F00_0000) != 0 }
    var positionHash: UInt64 { DraughtsPositionHash.hash(checkers: self) }
    var repetitionHash: UInt64 { DraughtsPositionHash.repetitionHash(checkers: self) }
    var nnuePlanes: DraughtsBoardPlanes { DraughtsBoardPlanes(self) }

    func hasAnyCapture() -> Bool {
        if activeJumpSquare >= 0 { return true }
        let opp = opponentMen | opponentKings
        guard opp != 0 else { return false }
        let all = ownMen | ownKings
        let empty = ~(all | opp)
        let f0a = ((((all & 0x0E0E_0E0E) << 3) & opp) & 0x0FFF_FFFF) << 4
        let f0b = ((((all & 0x00F0_F0F0) << 4) & opp) & 0x0E0E_0E0E) << 3
        let f1a = ((((all & 0x000F_0F0F) << 4) & opp) & 0x0070_7070) << 5
        let f1b = ((((all & 0x0070_7070) << 5) & opp) & 0x0FFF_FFFF) << 4
        if ((f0a | f0b | f1a | f1b) & empty) != 0 { return true }
        guard ownKings != 0 else { return false }
        let k = ownKings
        let b0a = ((((k & 0x0E0E_0E00) >> 5) & opp) & 0xFFFF_FFF0) >> 4
        let b0b = ((((k & 0xF0F0_F000) >> 4) & opp) & 0x0E0E_0E00) >> 5
        let b1a = ((((k & 0x0F0F_0F00) >> 4) & opp) & 0x7070_7070) >> 3
        let b1b = ((((k & 0x7070_7000) >> 3) & opp) & 0xFFFF_FFF0) >> 4
        return ((b0a | b0b | b1a | b1b) & empty) != 0
    }

    func isCaptureAction(_ action: Int) -> Bool {
        guard action >= 0, action < 128 else { return false }
        let sq = action / 4
        let dir = action % 4
        let row = sq / 4
        let col = 2 * (sq % 4) + (row % 2)
        let stepRow = row + (dir < 2 ? 1 : -1)
        let stepCol = col + (dir % 2 == 0 ? -1 : 1)
        guard (0 ..< 8).contains(stepRow), (0 ..< 8).contains(stepCol) else { return false }
        let over = stepRow * 4 + stepCol / 2
        return ((opponentMen | opponentKings) & (1 << UInt32(over))) != 0
    }

    func staticEvaluate() -> Int {
        CheckersEvaluator.evaluate(self)
    }
}
