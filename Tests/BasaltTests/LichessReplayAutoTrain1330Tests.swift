import BasaltEnvs
import BasaltSolver
import Foundation
import Testing

@Suite("Issue #1330 TS-23 Lichess Replay Capture, NDJSON/PGN Ingestor, DAgger/OADs & 3-Tier SPRT Shadow-Gate")
struct LichessReplayAutoTrain1330Tests {
    @Test("LichessReplayCapture buffers concurrent games in memory and flushes atomically to JSONL on finishGame")
    func liveReplayCaptureBufferAndFlush() async throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-replay-cap-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let jsonlURL = tmpDir.appendingPathComponent("lichess-replay.jsonl")
        let capture = LichessReplayCapture(outputURL: jsonlURL)

        let pos = Chess()
        await withTaskGroup(of: Void.self) { group in
            for idx in 0 ..< 4 {
                group.addTask {
                    let gameId = "live_\(idx)"
                    for ply in 0 ..< 3 {
                        let rec = makeSampleRecord(gameId: gameId, chess: pos, ply: ply, scoreCp: Float(ply * 20))
                        await capture.recordPosition(rec)
                    }
                }
            }
        }
        #expect(await capture.activeGameCount == 4)
        #expect(await capture.bufferedCount(gameId: "live_0") == 3)

        var flushedAll: [SolverReplayRecord] = []
        for idx in 0 ..< 4 {
            let batch = try await capture.finishGame(gameId: "live_\(idx)")
            flushedAll.append(contentsOf: batch)
        }
        #expect(flushedAll.count == 12)
        #expect(await capture.activeGameCount == 0)
        #expect(await capture.totalFlushedCount == 12)

        let rawData = try Data(contentsOf: jsonlURL)
        let decoded = try SolverReplayJSONL.decode(rawData)
        #expect(decoded.count == 12)
    }

    @Test("NDJSONPGNIngestor parses Lichess NDJSON Standard and Chess960 games with filters and deduplication")
    func ndjsonIngestionFilteringAndDedup() throws {
        let ndjson = [
            #"{"id":"g_std_1","variant":"standard","perf":"blitz","speed":"blitz","clock":{"initial":180,"increment":2},"players":{"white":{"rating":2100},"black":{"rating":2050}},"winner":"white","moves":"e4 e5 Nf3 Nc6 Bb5 a6","analysis":[{"eval":25},{"eval":30},{"eval":35,"best":"g1f3"},{"eval":150,"best":"g8f6"},{"eval":140},{"eval":160}]}"#,
            #"{"id":"g_std_1","variant":"standard","perf":"blitz","speed":"blitz","players":{"white":{"rating":2100},"black":{"rating":2050}},"winner":"white","moves":"e4 e5"}"#,
            #"{"id":"g_low_elo","variant":"standard","perf":"blitz","speed":"blitz","players":{"white":{"rating":1200},"black":{"rating":1300}},"winner":"black","moves":"e4 e5"}"#,
            #"{"id":"g_wrong_tc","variant":"standard","perf":"classical","speed":"classical","players":{"white":{"rating":2200},"black":{"rating":2200}},"winner":"white","moves":"d4 d5"}"#,
            #"{"id":"g_960_1","variant":"chess960","perf":"bullet","speed":"bullet","players":{"white":{"rating":2050},"black":{"rating":2010}},"winner":"black","initialFen":"bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w HFhf - 0 1","moves":"d4 d5 Nc3"}"#,
        ].joined(separator: "\n")

        let filter = LichessReplayIngestFilter(
            minRating: 1800,
            allowedTimeControls: ["blitz", "bullet"],
            allowedDomains: [.chess, .chess960],
            minPly: 0,
            openingDedup: ReplayOpeningDedupConfig(maxPly: 12, maxFrequency: 2)
        )
        let batch = try NDJSONPGNIngestor.ingestNDJSON(ndjson, filter: filter)
        #expect(batch.stats.gamesParsed == 5)
        #expect(batch.stats.gamesDuplicateId == 1)
        #expect(batch.stats.gamesFilteredByRating == 1)
        #expect(batch.stats.gamesFilteredByTimeControl == 1)
        #expect(batch.stats.gamesAccepted == 2)
        #expect(batch.records.count == 9)

        let stdRecs = batch.records.filter { $0.gameId == "g_std_1" }
        #expect(stdRecs.count == 6)
        #expect(stdRecs[0].playedUCI == "e2e4")
        #expect(stdRecs[0].meta.needsRelabel == false)
        #expect(stdRecs[3].bestUCI == "g8f6")

        let c960Recs = batch.records.filter { $0.gameId == "g_960_1" }
        #expect(c960Recs.count == 3)
        #expect(c960Recs.allSatisfy { $0.domain == .chess960 })
        #expect(c960Recs.allSatisfy { $0.meta.needsRelabel == true })
    }

    @Test("NDJSONPGNIngestor parses multi-game PGN with comments, evals, variations, castling, and opening dedup")
    func pgnIngestionAndDedupCap() throws {
        let pgn = [
            "[Event \"Rated Blitz game\"]",
            "[Site \"https://lichess.org/Qxiq1li8\"]",
            "[WhiteElo \"2150\"]",
            "[BlackElo \"2100\"]",
            "[TimeControl \"180+0\"]",
            "[Result \"1-0\"]",
            "1. e4 { [%eval 0.20] } e5 { [%eval 0.25] } (1... c5 2. Nf3) 2. Nf3 $1 Nc6 3. Bc4 Bc5 4. O-O { [%eval 0.40] } Nf6 1-0",
            "",
            "[Event \"Rated Blitz game\"]",
            "[Site \"https://lichess.org/cOcfiaki\"]",
            "[WhiteElo \"2200\"]",
            "[BlackElo \"2180\"]",
            "[TimeControl \"180+0\"]",
            "[Result \"0-1\"]",
            "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 0-1",
        ].joined(separator: "\n")
        let filter = LichessReplayIngestFilter(
            minRating: 1900,
            allowedTimeControls: ["blitz"],
            openingDedup: ReplayOpeningDedupConfig(maxPly: 10, maxFrequency: 1)
        )
        let batch = try NDJSONPGNIngestor.ingestPGN(pgn, filter: filter)
        #expect(batch.stats.gamesAccepted == 2)
        #expect(batch.stats.positionsDeduplicated == 5)
        #expect(batch.records.contains { $0.gameId == "Qxiq1li8" && $0.playedUCI == "e1g1" })
        #expect(batch.records.contains { $0.gameId == "cOcfiaki" && $0.playedUCI == "a7a6" })

        let tinyFilter = LichessReplayIngestFilter(maxInputBytes: 1024)
        let oversized = String(repeating: "a", count: 2048)
        #expect(throws: SolverReplayError.inputTooLarge(2048, limit: 1024)) {
            _ = try NDJSONPGNIngestor.ingestPGN(oversized, filter: tinyFilter)
        }
    }
}

extension LichessReplayAutoTrain1330Tests {
    @Test("SurpriseDAggerRelabeler filters high-signal blunders, relabels with ChessDeepSearch, and builds 70/30 OADs mix")
    func surpriseFilterRelabelAndOADsMix() async throws {
        let mateInOneFen = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
        let matePos = try Chess(fen: mateInOneFen)
        let quietPos = Chess()
        let blunderRec = makeBlunderRecord(fen: mateInOneFen, hash: matePos.fastZobristHash)
        let boringRec = makeBoringRecord(chess: quietPos)

        let tagged = SurpriseDAggerRelabeler.filterHighSignal([boringRec, blunderRec])
        #expect(tagged.count == 1)
        #expect(tagged[0].record.gameId == "tactical_1")
        #expect(tagged[0].triggers.contains(.tacticalSwing))
        #expect(tagged[0].triggers.contains(.daggerPolicySurprise))
        #expect(tagged[0].triggers.contains(.valueError))

        let relabeled = await SurpriseDAggerRelabeler.relabelPositions(tagged, searchDepth: 4, timeLimitMs: 120)
        #expect(relabeled.count == 1)
        #expect(relabeled[0].bestUCI == "d1d8")
        #expect(relabeled[0].meta.needsRelabel == false)
        #expect(relabeled[0].eval.searchScoreCp > 1000)

        let anchors = (0 ..< 10).map { i in
            makeSampleRecord(gameId: "anchor_\(i)", chess: quietPos, ply: i, scoreCp: 0, source: .anchorCorpus)
        }
        let mixCfg = OADsAnchorMixConfig(anchorFraction: 0.70, totalSamples: 100, seed: 1330)
        let mix1 = SurpriseDAggerRelabeler.buildStratifiedMix(anchors: anchors, replay: tagged, config: mixCfg)
        let mix2 = SurpriseDAggerRelabeler.buildStratifiedMix(anchors: anchors, replay: tagged, config: mixCfg)
        #expect(mix1 == mix2)
        #expect(mix1.anchorCount == 70)
        #expect(mix1.replayCount == 30)
        #expect(abs(mix1.actualAnchorFraction - 0.70) < 1e-9)
    }

    @Test("OADsSpectralGuard clamps over-amplified singular directions while leaving bounded updates unchanged")
    func oadsSpectralClampInvariant() {
        let base: [Double] = [
            2.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.5,
        ]
        let amplifiedDelta: [Double] = [
            9.0, 0.0, 0.0, 0.0,
            0.0, 0.8, 0.0, 0.0,
            0.0, 0.0, 0.4, 0.0,
            0.0, 0.0, 0.0, 0.2,
        ]
        let cfg = OADsSpectralClampConfig(maxAmplification: 1.5, powerIterations: 24)
        let clamped = OADsSpectralGuard.clampOverAmplifiedDirections(
            baseWeights: base,
            deltaWeights: amplifiedDelta,
            shape: (rows: 4, cols: 4),
            config: cfg
        )
        #expect(clamped.wasClamped)
        #expect(abs(clamped.baseSpectralNorm - 2.0) < 1e-3)
        #expect(clamped.deltaSpectralNormBefore > 8.9)
        #expect(clamped.deltaSpectralNormAfter <= 3.0 + 1e-3)
        #expect(abs(clamped.clampedDelta[5] - 0.8) < 1e-3)

        let safeDelta: [Double] = [
            0.5, 0.0, 0.0, 0.0,
            0.0, 0.5, 0.0, 0.0,
            0.0, 0.0, 0.2, 0.0,
            0.0, 0.0, 0.0, 0.1,
        ]
        let untouched = OADsSpectralGuard.clampOverAmplifiedDirections(
            baseWeights: base,
            deltaWeights: safeDelta,
            shape: (rows: 4, cols: 4),
            config: cfg
        )
        #expect(!untouched.wasClamped)
        #expect(untouched.clampedDelta == safeDelta)
    }
}

extension LichessReplayAutoTrain1330Tests {
    @Test("SPRTShadowGate rejects tampered frozen artifacts, non-finite outputs, weak H2H candidates, and path escapes")
    func threeTierSPRTShadowGateRejections() async throws {
        let env = try await makeShadowGateFixture()
        defer { try? FileManager.default.removeItem(at: env.rootDir) }
        let weakCand = ShadowGateCandidate(relativePath: "adapter_chess_v2_weak.safetensors", parentSHA256: env.v1SHA)
        let winPair: @Sendable (PairedOpeningSeed) async -> PairedGameOutcome = {
            PairedGameOutcome(openingId: $0.id, asWhite: .win, asBlack: .win)
        }

        let badFrozen = try await SPRTShadowGate.evaluateAndPromote(
            ledger: env.ledger,
            request: ShadowGateEvaluationRequest(
                generationId: "gen-bad-frozen", domain: .chess, candidate: weakCand,
                frozenArtifactHashes: ["model.safetensors": "0000deadbeef"], replayPositions: 200
            ),
            puzzles: env.puzzles, openings: env.openings,
            predictor: { _ in TacticalPuzzlePrediction(uci: "e2e4", scoreCp: 30) }, playPair: winPair
        )
        #expect(!badFrozen.promoted && !badFrozen.tier1.passed && badFrozen.tier2 == nil)

        let nanDecision = try await SPRTShadowGate.evaluateAndPromote(
            ledger: env.ledger,
            request: ShadowGateEvaluationRequest(
                generationId: "gen-nan-output", domain: .chess, candidate: weakCand,
                frozenArtifactHashes: env.frozenHashes, replayPositions: 200
            ),
            puzzles: env.puzzles, openings: env.openings,
            predictor: { TacticalPuzzlePrediction(uci: "e2e4", scoreCp: $0.id == "pz_0" ? .nan : 25) },
            playPair: winPair
        )
        #expect(!nanDecision.promoted && nanDecision.tier1.nonFiniteOutputs == 1)

        let weakDecision = try await SPRTShadowGate.evaluateAndPromote(
            ledger: env.ledger,
            request: ShadowGateEvaluationRequest(
                generationId: "gen-002-weak", domain: .chess, candidate: weakCand,
                frozenArtifactHashes: env.frozenHashes, replayPositions: 500
            ),
            puzzles: env.puzzles, openings: env.openings,
            predictor: { _ in TacticalPuzzlePrediction(uci: "e2e4", scoreCp: 20) },
            playPair: { PairedGameOutcome(openingId: $0.id, asWhite: .loss, asBlack: .draw) }
        )
        #expect(!weakDecision.promoted && weakDecision.tier1.passed && weakDecision.tier2?.passed == false)
        #expect(try await env.ledger.activeArtifactSHA256(for: .chess) == env.v1SHA)

        let escapeReq = ShadowGateEvaluationRequest(
            generationId: "gen-escape", domain: .chess,
            candidate: ShadowGateCandidate(relativePath: "../escape.safetensors", parentSHA256: env.v1SHA)
        )
        await #expect(throws: ShadowGateError.pathOutsideRoot("../escape.safetensors")) {
            _ = try await SPRTShadowGate.evaluateAndPromote(
                ledger: env.ledger, request: escapeReq, puzzles: env.puzzles, openings: env.openings,
                predictor: { _ in TacticalPuzzlePrediction(uci: "e2e4", scoreCp: 0) }, playPair: winPair
            )
        }
    }

    @Test("SPRTShadowGate atomically promotes SPRT-passing candidate and rolls back to prior generation with bit-exact SHA-256")
    func threeTierSPRTShadowGatePromotionAndRollback() async throws {
        let env = try await makeShadowGateFixture()
        defer { try? FileManager.default.removeItem(at: env.rootDir) }

        let strongReq = ShadowGateEvaluationRequest(
            generationId: "gen-003-strong",
            domain: .chess,
            candidate: ShadowGateCandidate(relativePath: "adapter_chess_v3_strong.safetensors", parentSHA256: env.v1SHA),
            frozenArtifactHashes: env.frozenHashes,
            replayPositions: 640
        )
        let strongDecision = try await SPRTShadowGate.evaluateAndPromote(
            ledger: env.ledger,
            request: strongReq,
            puzzles: env.puzzles,
            openings: env.openings,
            predictor: { _ in TacticalPuzzlePrediction(uci: "e2e4", scoreCp: 45) },
            playPair: { seed in PairedGameOutcome(openingId: seed.id, asWhite: .win, asBlack: .draw) }
        )
        #expect(strongDecision.promoted)
        #expect(strongDecision.tier1.passed)
        #expect(strongDecision.tier2?.passed == true)
        #expect(strongDecision.tier2?.sprt.status == .acceptedH1)
        #expect(try await env.ledger.activeArtifactSHA256(for: .chess) == env.v3SHA)

        let rollback = try await env.ledger.rollback(domain: .chess, to: "gen-001")
        #expect(rollback.verifiedSHA256 == env.v1SHA)
        #expect(try await env.ledger.activeArtifactSHA256(for: .chess) == env.v1SHA)

        let history = try await env.ledger.readHistory()
        #expect(history.count == 2)
        #expect(history[0].generationId == "gen-001")
        #expect(history[1].generationId == "gen-003-strong")
    }
}

extension LichessReplayAutoTrain1330Tests {
    private struct ShadowGateFixture {
        let rootDir: URL
        let ledger: SPRTCheckpointLedger
        let frozenHashes: [String: String]
        let v1SHA: String
        let v3SHA: String
        let puzzles: [TacticalPuzzleCase]
        let openings: [PairedOpeningSeed]
    }

    private func makeShadowGateFixture() async throws -> ShadowGateFixture {
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-sprt-gate-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: rootDir, withIntermediateDirectories: true)
        let files: [(String, String)] = [
            ("model.safetensors", "frozen-trunk-v3"),
            ("adapter_rubik.safetensors", "frozen-rubik-adapter"),
            ("adapter_chess_v1.safetensors", "chess-incumbent-v1"),
            ("adapter_chess_v2_weak.safetensors", "chess-candidate-v2-weak"),
            ("adapter_chess_v3_strong.safetensors", "chess-candidate-v3-strong"),
        ]
        var hashes: [String: String] = [:]
        for (name, body) in files {
            let url = rootDir.appendingPathComponent(name)
            try Data(body.utf8).write(to: url)
            hashes[name] = try SPRTShadowGate.sha256Hex(ofFile: url)
        }
        let ledger = SPRTCheckpointLedger(rootDirectory: rootDir)
        _ = try await ledger.installInitialIncumbent(
            generationId: "gen-001",
            domain: .chess,
            artifactRelativePath: "adapter_chess_v1.safetensors"
        )
        let puzzles = (0 ..< 20).map {
            TacticalPuzzleCase(id: "pz_\($0)", domain: .chess, fen: Chess().fen, expectedBestUCIs: ["e2e4"])
        }
        let openings = (0 ..< 20).map {
            PairedOpeningSeed(id: "op_\($0)", domain: .chess, fen: Chess().fen)
        }
        return ShadowGateFixture(
            rootDir: rootDir,
            ledger: ledger,
            frozenHashes: [
                "model.safetensors": hashes["model.safetensors"] ?? "",
                "adapter_rubik.safetensors": hashes["adapter_rubik.safetensors"] ?? "",
            ],
            v1SHA: hashes["adapter_chess_v1.safetensors"] ?? "",
            v3SHA: hashes["adapter_chess_v3_strong.safetensors"] ?? "",
            puzzles: puzzles,
            openings: openings
        )
    }

    private func makeBlunderRecord(fen: String, hash: UInt64) -> SolverReplayRecord {
        SolverReplayRecord(
            gameId: "tactical_1",
            domain: .chess,
            position: SolverReplayPosition(
                fen: fen, zobristHash: hash, ply: 32,
                sideToMoveWhite: true, playedUCI: "g1f1", bestUCI: "g1f1"
            ),
            eval: SolverReplayEvalInfo(
                searchScoreCp: 10, prevScoreCp: 220, neuralPrior: 0.03,
                neuralWDL: SolverReplayWDL(win: 0.2, draw: 0.3, loss: 0.5),
                outcomeWDL: SolverReplayWDL(win: 1, draw: 0, loss: 0)
            ),
            meta: SolverReplayGameMeta(source: .liveLichess, needsRelabel: true)
        )
    }

    private func makeBoringRecord(chess: Chess) -> SolverReplayRecord {
        SolverReplayRecord(
            gameId: "boring_1",
            domain: .chess,
            position: SolverReplayPosition(
                fen: chess.fen, zobristHash: chess.fastZobristHash, ply: 16,
                sideToMoveWhite: true, playedUCI: "e2e4", bestUCI: "e2e4"
            ),
            eval: SolverReplayEvalInfo(
                searchScoreCp: 25, prevScoreCp: 20, neuralPrior: 0.55,
                neuralWDL: SolverReplayWDL(win: 0.5, draw: 0.4, loss: 0.1),
                outcomeWDL: SolverReplayWDL(win: 0.6, draw: 0.3, loss: 0.1)
            ),
            meta: SolverReplayGameMeta(source: .liveLichess, needsRelabel: false)
        )
    }

    private func makeSampleRecord(
        gameId: String,
        chess: Chess,
        ply: Int,
        scoreCp: Float,
        source: SolverReplaySource = .liveLichess
    ) -> SolverReplayRecord {
        SolverReplayRecord(
            gameId: gameId,
            domain: .chess,
            position: SolverReplayPosition(
                fen: chess.fen,
                zobristHash: chess.fastZobristHash ^ UInt64(ply),
                ply: ply,
                sideToMoveWhite: chess.whiteToMove,
                playedUCI: "e2e4",
                bestUCI: "e2e4"
            ),
            eval: SolverReplayEvalInfo(searchScoreCp: scoreCp),
            meta: SolverReplayGameMeta(source: source)
        )
    }
}
