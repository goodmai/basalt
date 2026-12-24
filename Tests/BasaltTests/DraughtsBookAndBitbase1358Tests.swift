import BasaltEnvs
@testable import BasaltSolver
import Foundation
import Testing

@Suite("Draughts 10x10 and 8x8 opening book, retrograde endgame bitbase, and search wiring (#1358)")
struct DraughtsBookAndBitbase1358Tests {
    @Test("Draughts100 opening book covers 32-28, 34-30, 33-29, and 31-27 theory lines with strictly legal multi-ply lookups")
    func draughts100OpeningBookLegalityAndMultiPly() throws {
        let book = DraughtsOpeningBook.standard
        #expect(book.positionCount(for: .draughts100) >= 40)

        let root = Draughts100()
        let rootPick = try #require(book.lookup(position: root, ply: 0, seed: 0))
        #expect(rootPick.pdn == "32-28")
        #expect(root.legalMask.contains(rootPick.action))

        for opening in ["32-28", "34-30", "33-29", "31-27"] {
            var pos = Draughts100()
            let firstAction = try pos.action(pdnHop: Substring(opening))
            _ = try pos.step(firstAction)
            let reply = try #require(book.lookup(position: pos, ply: 1, seed: 0))
            #expect(pos.legalMask.contains(reply.action))
        }

        for line in DraughtsOpeningCatalog.draughts100Lines {
            var pos = Draughts100()
            var turnPly = 0
            for hop in line.moves where turnPly < book.maxBookPly {
                if !pos.isMidCaptureChain {
                    let hit = try #require(book.lookup(position: pos, ply: turnPly, seed: 0))
                    #expect(pos.legalMask.contains(hit.action))
                }
                let action = try pos.action(pdnHop: Substring(hop))
                let res = try pos.step(action)
                if res.sideToMoveChanged { turnPly += 1 }
            }
        }

        #expect(book.lookup(position: root, ply: book.maxBookPly, seed: 0) == nil)
        #expect(book.lookup(position: root, ply: -1, seed: 0) == nil)
    }

    @Test("Checkers opening book covers classic 3-move ballots, reuses CheckersBallots, and stays deterministic per seed")
    func checkersOpeningBookBallotsAndDeterminism() throws {
        let namedOnly = DraughtsOpeningBook(includeCheckersBallots: false)
        let withBallots = DraughtsOpeningBook.standard
        #expect(withBallots.positionCount(for: .checkers) >= namedOnly.positionCount(for: .checkers))
        #expect(withBallots.positionCount(for: .checkers) > 100)

        let root = Checkers()
        let first = try #require(withBallots.lookup(position: root, ply: 0, seed: 0))
        let second = try #require(withBallots.lookup(position: root, ply: 0, seed: 0))
        #expect(first == second)
        #expect(first.pdn == "22-18")
        #expect(root.legalMask.contains(first.action))

        let seededA = try #require(withBallots.lookup(position: root, ply: 0, seed: 42))
        let seededB = try #require(withBallots.lookup(position: root, ply: 0, seed: 42))
        #expect(seededA == seededB)

        for ballot in CheckersBallots.standard156().prefix(24) {
            var pos = Checkers()
            var turnPly = 0
            for action in ballot.actions {
                if !pos.isMidCaptureChain {
                    let hit = try #require(withBallots.lookup(position: pos, ply: turnPly, seed: 0))
                    #expect(pos.legalMask.contains(hit.action))
                }
                let res = try pos.step(action)
                if res.sideToMoveChanged { turnPly += 1 }
            }
        }
    }

    @Test("Opening book fails closed on hash collision or illegal injected action")
    func openingBookFailsClosedOnCollision() throws {
        let root = Draughts100()
        let wrongPos = try Draughts100(pdn: "W:WK28:BK13")
        let rootHash = DraughtsPositionHash.hash(draughts100: root)
        let fakeEntry = DraughtsBookEntry(
            key: wrongPos.key,
            action: 0,
            pdn: "1-6",
            weight: 99,
            openingName: "Collision"
        )
        let book = DraughtsOpeningBook(
            maxBookPly: 8,
            draughts100Table: [rootHash: [fakeEntry]],
            checkersTable: [:]
        )
        #expect(book.lookup(position: root, ply: 0, seed: 0) == nil)
    }

    @Test("2-piece bitbase solves king vs king draw, king vs trapped man win, mandatory capture, and flying vs single-step kings")
    func twoPieceBitbaseExactWDLAndVariantRules() throws {
        let d100 = try DraughtsEndgameBitbase.generate(variant: .draughts100, maxPieces: 2)
        let checkers = try DraughtsEndgameBitbase.generate(variant: .checkers, maxPieces: 2)
        #expect(d100.entryCount > 8_000)
        #expect(checkers.entryCount > 3_000)

        let d100KKDraw = try Draughts100(pdn: "W:WK28:BK13")
        #expect(d100.probe(d100KKDraw) == DraughtsEndgameProbe(wdl: .draw, dtc: 0))

        let d100Trapped = try Draughts100(pdn: "B:WK50:B45")
        #expect(d100.probe(d100Trapped) == DraughtsEndgameProbe(wdl: .loss, dtc: 0))

        let d100TrapInOne = try Draughts100(pdn: "W:WK44:B45")
        #expect(d100.probe(d100TrapInOne) == DraughtsEndgameProbe(wdl: .win, dtc: 1))

        let d100FlyingJump = try Draughts100(pdn: "W:WK46:B28")
        #expect(d100.probe(d100FlyingJump) == DraughtsEndgameProbe(wdl: .win, dtc: 1))

        let chkKKDraw = try Checkers(pdn: "W:WK3:BK28")
        #expect(checkers.probe(chkKKDraw) == DraughtsEndgameProbe(wdl: .draw, dtc: 0))

        let chkTrapped = try Checkers(pdn: "B:WK32:B28")
        #expect(checkers.probe(chkTrapped) == DraughtsEndgameProbe(wdl: .loss, dtc: 0))

        let chkTrapInOne = try Checkers(pdn: "W:WK27:B28")
        #expect(checkers.probe(chkTrapInOne) == DraughtsEndgameProbe(wdl: .win, dtc: 1))

        let chkForcedJump = try Checkers(pdn: "W:WK18:B14")
        #expect(checkers.probe(chkForcedJump) == DraughtsEndgameProbe(wdl: .win, dtc: 1))

        let chkNonFlying = try Checkers(pdn: "W:WK29:B15")
        #expect(checkers.probe(chkNonFlying) == DraughtsEndgameProbe(wdl: .draw, dtc: 0))
    }

    @Test("3-piece KK vs K bitbase solves Checkers forced win accurately and supports closed Draughts100 slices")
    func threePieceKKvsKBitbase() throws {
        let chk3 = try DraughtsEndgameBitbase.generate(
            variant: .checkers,
            maxPieces: 3,
            materialSlices: [.kkVsK]
        )
        #expect(chk3.entryCount > 30_000)

        let trap = Checkers(
            ownMen: 0,
            ownKings: (UInt32(1) << 1) | (UInt32(1) << 14),
            opponentMen: 0,
            opponentKings: UInt32(1) << 0
        )
        let probe = try #require(chk3.probe(trap))
        #expect(probe.wdl == .win)
        #expect(probe.dtc >= 1 && probe.dtc <= 9)

        let d1003 = try DraughtsEndgameBitbase.generate(
            variant: .draughts100,
            maxPieces: 3,
            materialSlices: [.kkVsK],
            maxPositions: 200_000
        )
        #expect(d1003.entryCount > 100_000)
        let d100FlyWin = try Draughts100(pdn: "W:WK46,K47:BK28")
        #expect(d1003.probe(d100FlyWin) == DraughtsEndgameProbe(wdl: .win, dtc: 1))
    }
}

extension DraughtsBookAndBitbase1358Tests {
    @Test("Bitbase binary and JSON round-trip identically and fail closed on corrupt, truncated, or mismatched data")
    func bitbaseSerializationAndFailClosedValidation() throws {
        let bb = try DraughtsEndgameBitbase.generate(variant: .checkers, maxPieces: 2)
        let binary = bb.encodeBinary()
        let decodedBin = try DraughtsEndgameBitbase.decodeBinary(binary, expectedVariant: .checkers)
        #expect(decodedBin == bb)

        let json = try bb.encodeJSON()
        let decodedJSON = try DraughtsEndgameBitbase.decodeJSON(json, expectedVariant: .checkers)
        #expect(decodedJSON == bb)

        #expect(throws: DraughtsBitbaseError.variantMismatch(expected: .draughts100, actual: .checkers)) {
            _ = try DraughtsEndgameBitbase.decodeBinary(binary, expectedVariant: .draughts100)
        }

        var badMagic = binary
        badMagic[0] ^= 0xFF
        #expect(throws: DraughtsBitbaseError.invalidMagic) {
            _ = try DraughtsEndgameBitbase.decodeBinary(badMagic)
        }

        var badVersion = binary
        badVersion[4] = 99
        #expect(throws: DraughtsBitbaseError.unsupportedVersion(99)) {
            _ = try DraughtsEndgameBitbase.decodeBinary(badVersion)
        }

        let truncated = binary.prefix(10)
        #expect(throws: DraughtsBitbaseError.truncatedData(expected: 20, actual: 10)) {
            _ = try DraughtsEndgameBitbase.decodeBinary(Data(truncated))
        }

        var trailing = binary
        trailing.append(0x00)
        #expect(throws: DraughtsBitbaseError.lengthMismatch(expected: binary.count, actual: binary.count + 1)) {
            _ = try DraughtsEndgameBitbase.decodeBinary(trailing)
        }

        var flippedPayload = binary
        flippedPayload[binary.count - 5] ^= 0x01
        do {
            _ = try DraughtsEndgameBitbase.decodeBinary(flippedPayload)
            Issue.record("Expected checksumMismatch on corrupted payload")
        } catch {
            if case .checksumMismatch = error {
            } else {
                Issue.record("Unexpected error: \(error)")
            }
        }

        #expect(throws: DraughtsBitbaseError.invalidMaxPieces(5)) {
            _ = try DraughtsEndgameBitbase.generate(variant: .checkers, maxPieces: 5)
        }
        let overflowing = DraughtsMaterialSignature(ownMen: Int.max, ownKings: 1, opponentMen: 1, opponentKings: 0)
        #expect(overflowing.checkedTotalPieces == nil)
        #expect(overflowing.totalPieces == Int.max)
        let filtered = try DraughtsEndgameBitbase.generate(
            variant: .checkers,
            maxPieces: 2,
            materialSlices: [overflowing]
        )
        #expect(filtered.entryCount == 0)
        #expect(throws: DraughtsBitbaseError.positionBudgetExceeded(limit: 10)) {
            _ = try DraughtsEndgameBitbase.generate(variant: .checkers, maxPieces: 2, maxPositions: 10)
        }
        #expect(throws: DraughtsBitbaseError.self) {
            _ = try DraughtsEndgameBitbase.decodeJSON(Data("not json".utf8))
        }
    }

    @Test("Search wiring uses opening book in 0 nodes and bitbase with exact score and fewer nodes than plain search")
    func searchWiringBookAndBitbase() throws {
        let cfg = DraughtsSearchConfig(maxDepth: 10, timeLimit: .milliseconds(150))
        let book = DraughtsOpeningBook.standard

        let d100Start = Draughts100()
        let d100BookRes = DraughtsDeepSearch.searchWithBookAndBitbase(
            d100Start,
            config: cfg,
            options: DraughtsBookBitbaseOptions(ply: 0, book: book)
        )
        #expect(d100BookRes.nodes == 0)
        #expect(d100BookRes.depth == 0)
        let d100Move = try #require(d100BookRes.bestAction)
        #expect(d100Start.legalMask.contains(d100Move))

        let chkStart = Checkers()
        let chkBookRes = DraughtsDeepSearch.searchWithBookAndBitbase(
            chkStart,
            config: cfg,
            options: DraughtsBookBitbaseOptions(ply: 0, book: book)
        )
        #expect(chkBookRes.nodes == 0)
        #expect(chkBookRes.bestAction == (try chkStart.action(pdnHop: "22-18")))

        let chkBitbase = try DraughtsEndgameBitbase.generate(
            variant: .checkers,
            maxPieces: 3,
            materialSlices: [.kkVsK]
        )
        let trap = Checkers(
            ownMen: 0,
            ownKings: (UInt32(1) << 1) | (UInt32(1) << 14),
            opponentMen: 0,
            opponentKings: UInt32(1) << 0
        )
        let plain = DraughtsDeepSearch.search(trap, config: cfg)
        let guided = DraughtsDeepSearch.searchWithBookAndBitbase(
            trap,
            config: cfg,
            options: DraughtsBookBitbaseOptions(bitbase: chkBitbase)
        )
        #expect(guided.score >= DraughtsTranspositionTable.winThreshold)
        #expect(guided.nodes < plain.nodes)
        let guidedMove = try #require(guided.bestAction)
        #expect(trap.legalMask.contains(guidedMove))

        let d100Bitbase = try DraughtsEndgameBitbase.generate(variant: .draughts100, maxPieces: 2)
        let d100Fly = try Draughts100(pdn: "W:WK46:B28")
        let d100Plain = DraughtsDeepSearch.search(d100Fly, config: cfg)
        let d100Guided = DraughtsDeepSearch.searchWithBookAndBitbase(
            d100Fly,
            config: cfg,
            options: DraughtsBookBitbaseOptions(bitbase: d100Bitbase)
        )
        #expect(d100Guided.score == DraughtsTranspositionTable.winScore - 1)
        #expect(d100Guided.nodes <= d100Plain.nodes)
        let flyMove = try #require(d100Guided.bestAction)
        var afterFly = d100Fly
        let step = try afterFly.step(flyMove)
        #expect(step.outcome == .sideToMoveLost)

        #expect(throws: DraughtsBitbaseError.self) {
            _ = try DraughtsEndgameBitbase.decodeJSON(Data(repeating: 0x20, count: 16 * 1024 * 1024 + 1))
        }
        #expect(throws: DraughtsBitbaseError.self) {
            _ = try DraughtsEndgameBitbase.decodeBinary(Data([0x42, 0x44, 0x42, 0x42, 0x01]))
        }
    }
}
