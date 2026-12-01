import BasaltEnvs
import Testing

@Suite("English checkers with forced captures, one jump per step and a mover-relative board")
struct CheckersTests {
    static func bits(_ squares: [Int]) -> UInt32 {
        squares.reduce(0) { $0 | 1 << UInt32($1) }
    }

    @Test("Perft from the opening counts 7, 49, 302, 1469, 7361, 36768 and 179740 turns")
    func perftMatchesReference() {
        let start = Checkers()
        #expect((1 ... 7).map(start.perft) == [7, 49, 302, 1469, 7361, 36768, 179_740])
    }

    @Test("A capture is forced when one exists")
    func captureIsMandatory() {
        let position = Checkers(ownMen: Self.bits([8, 0]), ownKings: 0, opponentMen: Self.bits([12, 30]), opponentKings: 0)
        let mask = position.legalMask
        #expect(mask.count == 1)
        #expect(mask.contains(8 * 4 + 0) || mask.contains(8 * 4 + 1))
    }

    @Test("A multi-jump keeps the same side to move, marks the jumping piece and restricts the mask to it")
    func multiJumpKeepsTheTurn() throws {
        var position = Checkers(
            ownMen: Self.bits([1, 3]), ownKings: 0, opponentMen: Self.bits([5, 13, 31]), opponentKings: 0)
        let first = try #require(position.legalMask.action(atRank: 0))
        #expect(position.legalMask.count == 1)
        #expect(first / 4 == 1)
        let result = try position.step(first)
        #expect(result == StepResult(outcome: .ongoing, sideToMoveChanged: false))
        #expect(position.activeJumpSquare >= 0)
        #expect(position.observation[32] == UInt8(5 + Int(position.activeJumpSquare)))
        var squares: Set<Int> = []
        position.legalMask.forEach { squares.insert($0 / 4) }
        #expect(squares == [Int(position.activeJumpSquare)])
        let second = try position.step(try #require(position.legalMask.action(atRank: 0)))
        #expect(second.sideToMoveChanged)
        #expect(position.activeJumpSquare == -1)
        #expect(position.observation[32] == 37)
        #expect((position.ownMen | position.ownKings).nonzeroBitCount == 1)
    }

    @Test("A man crowned by a jump ends the turn even when another capture is available")
    func crowningEndsTheTurn() throws {
        var position = Checkers(
            ownMen: Self.bits([21]), ownKings: 0, opponentMen: Self.bits([26, 27, 0]), opponentKings: 0)
        let jump = try #require(position.legalMask.action(atRank: 0))
        let result = try position.step(jump)
        #expect(result.sideToMoveChanged)
        #expect(position.opponentKings.nonzeroBitCount == 1)
        #expect((position.ownMen | position.ownKings).nonzeroBitCount == 2)
    }

    @Test("The side left without a move loses")
    func blockedSideLoses() throws {
        var position = Checkers(ownMen: Self.bits([8]), ownKings: 0, opponentMen: Self.bits([12]), opponentKings: 0)
        var last = StepResult(outcome: .ongoing, sideToMoveChanged: true)
        while last.outcome == .ongoing {
            last = try position.step(try #require(position.legalMask.action(atRank: 0)))
        }
        #expect(last.outcome == .won)
        #expect(position.legalMask.isEmpty)
        #expect(throws: EnvError.episodeOver) { try position.step(0) }
    }

    @Test("Eighty king moves in a row without a capture end the game in a draw")
    func quietKingMovesDraw() throws {
        var position = Checkers(ownMen: 0, ownKings: Self.bits([0]), opponentMen: 0, opponentKings: Self.bits([3]))
        var rng = EnvRNG(seed: 3)
        var plies = 0
        var last = EnvOutcome.ongoing
        while last == .ongoing, plies < 400 {
            last = try position.step(try #require(position.legalMask.randomAction(using: &rng))).outcome
            plies += 1
        }
        #expect(last != .ongoing)
        #expect(last == .draw ? plies == Checkers.drawAfterQuietPlies : plies < Checkers.drawAfterQuietPlies)
        #expect(Int(position.observation[33]) <= 46)
    }

    @Test("After a turn passes the board is seen from the new mover's side")
    func boardIsMoverRelative() throws {
        var position = Checkers()
        let before = position.observation
        _ = try position.step(try #require(position.legalMask.action(atRank: 0)))
        #expect(!position.firstPlayerToMove)
        #expect(position.ownMen.nonzeroBitCount == 12)
        #expect(position.ownMen & 0x0000_0FFF == 0x0000_0FFF)
        #expect(position.observation != before)
        #expect(position.legalMask.count == 7)
    }
}
