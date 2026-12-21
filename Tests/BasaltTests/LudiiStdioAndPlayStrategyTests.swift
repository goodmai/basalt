import BasaltSolver
import Foundation
import Testing

@Suite("Ludii Stdio RPC Bridge Session and PlayStrategy Variant Adapter (#1365)")
struct LudiiStdioAndPlayStrategyTests {
    private static func makeHexTransport() -> InMemoryLudiiTransport {
        let descriptor = LudiiGameDescriptor(
            gameName: "Hex9",
            playerCount: 2,
            boardShape: .hex,
            geometry: .hex(size: 9),
            turnRule: "alternating",
            maxPatternID: 64
        )
        return InMemoryLudiiTransport { command in
            switch command {
            case .loadGame:
                return .loaded(descriptor: descriptor, initialStateHash: "h0")
            case let .legalMoves(stateHash):
                let moves = stateHash == "h0" ? ["a1", "e5", "i9"] : ["b2", "f6"]
                return .legalMoves(stateHash: stateHash, moves: moves)
            case let .applyMove(_, moveKey):
                return .moveApplied(stateHash: "after_\(moveKey)", terminal: false, winner: nil)
            case let .evaluateState(request):
                let probs: [LudiiMovePolicy] = request.legalMoves.enumerated().map { idx, key in
                    LudiiMovePolicy(moveKey: key, probability: idx == 0 ? 0.70 : 0.30)
                }
                return .evaluated(response: LudiiParityResponse(policy: probs, value: 0.42, bestMove: request.legalMoves.first ?? "a1"))
            case .shutdown:
                return .acknowledged
            }
        }
    }

    @Test("LudiiBridgeSessionActor runs loadGame, legalMoves, applyMove, evaluateState, and parity check")
    func ludiiSessionLifecycleAndParity() async throws {
        let transport = Self.makeHexTransport()
        let session = LudiiBridgeSessionActor(transport: transport)
        let ludHeader = "(game \"Hex9\")\n(players 2)\n(board (hex 9))"
        let descriptor = try await session.loadGame(gameName: "Hex9", ludSource: ludHeader)
        #expect(descriptor.gameName == "Hex9")
        #expect(descriptor.geometry == .hex(size: 9))

        let initialMoves = try await session.legalMoves()
        #expect(initialMoves == ["a1", "e5", "i9"])

        let applied = try await session.applyMove("e5")
        #expect(applied.stateHash == "after_e5")
        #expect(!applied.terminal)
        #expect(applied.winner == nil)

        let nextMoves = try await session.legalMoves()
        #expect(nextMoves == ["b2", "f6"])

        let request = LudiiParityRequest(gameName: "Hex9", stateHash: applied.stateHash, patternIDs: [1, 7, 63], legalMoves: nextMoves)
        let evaluated = try await session.evaluateState(request)
        #expect(evaluated.bestMove == "b2")
        #expect(abs(evaluated.value - 0.42) < 1e-6)

        let logitDiff = Float(Foundation.log(0.70 / 0.30))
        let candidate = MultiGameEvaluation(policyLogits: [logitDiff, 0.0], value: 0.42, ecosystem: .ludii)
        let verdict = try await session.verifyParity(request: request, candidate: candidate, tolerance: 1e-4)
        #expect(verdict.passed)
        #expect(verdict.bestMoveMatches)
        #expect(verdict.maxPolicyDiff <= 1e-4)

        let snap = await session.snapshot()
        #expect(snap.epoch == 2)
        #expect(snap.moveHistory == ["e5"])
        #expect(!snap.isClosed)
        await session.shutdown()
    }

    @Test("LudiiBridgeSessionActor completes shielded shutdown, tracks epochs, and rejects post-close calls")
    func ludiiShieldedShutdownAndPostCloseRejection() async throws {
        let transport = Self.makeHexTransport()
        let session = LudiiBridgeSessionActor(transport: transport)
        _ = try await session.loadGame(gameName: "Hex9")

        let cancelledShutdown = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            await session.shutdown()
        }
        await cancelledShutdown.value

        let stats = await transport.stats()
        #expect(stats.isClosed)
        #expect(stats.closeCount == 1)
        #expect(stats.closedWhileShielded)

        let afterClose = await session.snapshot()
        #expect(afterClose.isClosed)
        #expect(afterClose.epoch == 2)

        await #expect(throws: LudiiRPCError.sessionClosed) {
            _ = try await session.legalMoves()
        }
        await #expect(throws: LudiiRPCError.sessionClosed) {
            _ = try await session.applyMove("a1")
        }

        var state = LudiiSessionState()
        let desc = LudiiGameDescriptor(gameName: "Hex9", playerCount: 2, boardShape: .hex, geometry: .hex(size: 9))
        try state.applyLoaded(descriptor: desc, initialStateHash: "h0", expectedEpoch: 0)
        #expect(throws: LudiiRPCError.staleEpoch(expected: 0, actual: 1)) {
            try state.applyMove(moveKey: "a1", nextStateHash: "h1", expectedEpoch: 0)
        }
    }

    @Test("LudiiBridgeSessionActor enforces bounded payload guards and withSession defer cleanup")
    func ludiiPayloadGuardsAndScopedSession() async throws {
        let oversizedTransport = InMemoryLudiiTransport { _ in Data(repeating: 0x20, count: 512) }
        let guardedSession = LudiiBridgeSessionActor(transport: oversizedTransport, maxPayloadBytes: 128)
        let hugeName = String(repeating: "X", count: 256)
        await #expect(throws: LudiiRPCError.self) {
            _ = try await guardedSession.loadGame(gameName: hugeName)
        }
        await #expect(throws: LudiiRPCError.payloadTooLarge(bytes: 512, limit: 128)) {
            _ = try await guardedSession.loadGame(gameName: "Tiny")
        }
        await guardedSession.shutdown()

        let scopedTransport = Self.makeHexTransport()
        let loadedName: String = try await LudiiBridgeSessionActor.withSession(transport: scopedTransport) { session in
            let desc = try await session.loadGame(gameName: "Hex9")
            return desc.gameName
        }
        #expect(loadedName == "Hex9")
        let scopedStats = await scopedTransport.stats()
        #expect(scopedStats.isClosed)
        #expect(scopedStats.closeCount == 1)
    }
}

extension LudiiStdioAndPlayStrategyTests {
    @Test("All 20 MultiGameVariantKey cases map to valid BoardGeometry, ecosystems, and NNUE specs")
    func allTwentyPlayStrategyVariantMappings() throws {
        let allVariants = MultiGameVariantKey.allCases
        #expect(allVariants.count == 20)
        var ecosystemsSeen: Set<MultiGameEcosystem> = []
        var fairyStockfishCount = 0

        for variant in allVariants {
            let route = PlayStrategyVariantSessionAdapter.route(for: variant)
            #expect(route.variant == variant)
            #expect(route.geometry.width >= 6)
            #expect(route.geometry.height >= 6)
            #expect(route.geometry.squareCount == route.geometry.width * route.geometry.height)
            ecosystemsSeen.insert(route.ecosystem)
            if let secondary = route.secondaryEcosystem { ecosystemsSeen.insert(secondary) }
            if route.ecosystem == .fairyStockfish {
                fairyStockfishCount += 1
                let spec = try #require(route.nnueSpec)
                #expect(spec.geometry == route.geometry)
                #expect(spec.totalFeatureCount > 0)
            } else {
                #expect(route.nnueSpec == nil)
            }
            let resolved = try PlayStrategyVariantSessionAdapter.resolveVariant(variant.rawValue)
            #expect(resolved == variant)
        }

        #expect(fairyStockfishCount == 12)
        let allEcosystemsCovered = ecosystemsSeen == Set(MultiGameEcosystem.allCases)
        #expect(allEcosystemsCovered)

        let crazyAraRoute = PlayStrategyVariantSessionAdapter.route(for: .crazyhouse, preferNeuralMCTS: true)
        #expect(crazyAraRoute.ecosystem == .crazyAra)
        #expect(crazyAraRoute.nnueSpec == nil)
        #expect(PlayStrategyVariantSessionAdapter.route(for: .surakarta).geometry == BoardGeometry(width: 6, height: 6))
        #expect(PlayStrategyVariantSessionAdapter.route(for: .connect4).geometry == BoardGeometry(width: 7, height: 6))
    }

    @Test("PlayStrategyVariantSessionAdapter parses game streams and emits validated move events")
    func playStrategyEventParsingAndMoveEmission() throws {
        let fullJSON = Data("""
        {"type":"gameFull","id":"ps_game_42","variant":{"key":"crazyhouse","name":"Crazyhouse"},"initialFen":"startpos","state":{"moves":"e2e4 e7e5 P@f7 e8f7","wtime":180000,"btime":175000,"status":"started"}}
        """.utf8)
        let fullEvent = try PlayStrategyVariantSessionAdapter.parseStreamEvent(fullJSON)
        #expect(fullEvent.eventType == "gameFull")
        #expect(fullEvent.gameID == "ps_game_42")
        #expect(fullEvent.variant == .crazyhouse)
        #expect(fullEvent.route.ecosystem == .fairyStockfish)
        #expect(fullEvent.moves == ["e2e4", "e7e5", "P@f7", "e8f7"])
        #expect(fullEvent.whiteTimeMs == 180000)

        let stateJSON = Data("""
        {"type":"gameState","moves":"d1d7/j10 a4a7b7","wtime":90000,"btime":88000,"status":"started"}
        """.utf8)
        let amazonsEvent = try PlayStrategyVariantSessionAdapter.parseStreamEvent(stateJSON, fallbackVariant: .amazons)
        #expect(amazonsEvent.variant == .amazons)
        #expect(amazonsEvent.moves == ["d1d7/j10", "a4a7b7"])

        try PlayStrategyVariantSessionAdapter.validateMove("7g7f+", for: .shogi)
        try PlayStrategyVariantSessionAdapter.validateMove("P*5e", for: .shogi)
        try PlayStrategyVariantSessionAdapter.validateMove("a10a9", for: .xiangqi)
        try PlayStrategyVariantSessionAdapter.validateMove("k11", for: .hex)
        try PlayStrategyVariantSessionAdapter.validateMove("pass", for: .othello)
        try PlayStrategyVariantSessionAdapter.validateMove("d", for: .connect4)
        try PlayStrategyVariantSessionAdapter.validateMove("a1b2", for: .surakarta)

        let emitted = try PlayStrategyVariantSessionAdapter.emitMoveEvent(gameID: "ps_game_42", variant: .crazyhouse, move: "N@g5")
        let decoded = try JSONDecoder().decode(PlayStrategyOutboundMove.self, from: emitted)
        #expect(decoded == PlayStrategyOutboundMove(type: "move", gameID: "ps_game_42", variant: .crazyhouse, move: "N@g5"))
    }

    @Test("PlayStrategyVariantSessionAdapter fails closed on unknown variants and out-of-bounds moves")
    func playStrategyFailClosedValidation() throws {
        #expect(throws: PlayStrategyAdapterError.unknownVariant("chess999")) {
            _ = try PlayStrategyVariantSessionAdapter.resolveVariant("chess999")
        }
        let unknownVariantJSON = Data("{\"type\":\"gameFull\",\"id\":\"bad1\",\"variant\":{\"key\":\"unknownBoard\"},\"state\":{\"moves\":\"\"}}".utf8)
        #expect(throws: PlayStrategyAdapterError.unknownVariant("unknownBoard")) {
            _ = try PlayStrategyVariantSessionAdapter.parseStreamEvent(unknownVariantJSON)
        }
        let missingVariantState = Data("{\"type\":\"gameState\",\"moves\":\"e2e4\"}".utf8)
        #expect(throws: PlayStrategyAdapterError.missingVariant) {
            _ = try PlayStrategyVariantSessionAdapter.parseStreamEvent(missingVariantState)
        }

        let illegalCases: [(MultiGameVariantKey, String)] = [
            (.crazyhouse, "i1i2"),
            (.atomic, "P@e4"),
            (.surakarta, "g1f2"),
            (.connect4, "h"),
            (.connect4, "a7"),
            (.hex, "l1"),
            (.amazons, "a1a11b2"),
            (.xiangqi, "j1j2"),
        ]
        for (variant, badMove) in illegalCases {
            #expect(throws: PlayStrategyAdapterError.illegalMoveCoordinate(variant: variant, move: badMove)) {
                try PlayStrategyVariantSessionAdapter.validateMove(badMove, for: variant)
            }
        }

        let badMoveStream = Data("{\"type\":\"gameState\",\"moves\":\"a1b2 g6f6\"}".utf8)
        #expect(throws: PlayStrategyAdapterError.illegalMoveCoordinate(variant: .surakarta, move: "g6f6")) {
            _ = try PlayStrategyVariantSessionAdapter.parseStreamEvent(badMoveStream, fallbackVariant: .surakarta)
        }
    }
}
