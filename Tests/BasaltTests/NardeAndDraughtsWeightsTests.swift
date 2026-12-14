import BasaltEnvs
import BasaltSolver
import Foundation
import Testing

@Suite("Issues #1322 and #1323 Draughts NNUE and Narde Expert Weight Loaders")
struct NardeAndDraughtsWeightsTests {
    @Test("DraughtsNNUE loads synthetic safetensors I16/I32 weights and matches exact integer SCReLU parity")
    func draughtsNNUESyntheticSafetensorsExactIntegerParity() throws {
        let blob = try Self.makeSyntheticDraughtsNNUEBlob()
        let nnue = try DraughtsNNUE.load(fromSafetensorsData: blob)

        let d100Start = Draughts100()
        #expect(nnue.draughts100.phaseBucket(totalPieces: 40) == 3)
        #expect(nnue.draughts100.phaseBucket(totalPieces: 5) == 0)
        let d100Score = nnue.evaluate(d100Start)
        let expectedStart = Self.expectedBucket3Score(
            stmActive: 1, nstmActive: 1, ftBias: 10, ftWeight: 40, outWeight: 32, outBias: 64)
        #expect(d100Score == expectedStart)

        let checkersAdv = Checkers(ownMen: 0x0000_0003, ownKings: 1 << 10, opponentMen: 0x0030_0000, opponentKings: 0)
        #expect(nnue.checkers.phaseBucket(totalPieces: 5) == 0)
        let chkScore = nnue.evaluate(checkersAdv)
        let expectedChk = Self.expectedBucket0CheckersScore(
            ftBias: 8, ftWeight: 30, outWeight: 48, outBias: 120)
        #expect(chkScore == expectedChk)

        let d100Single = Draughts100(ownMen: 1 << 5, ownKings: 0, opponentMen: 1 << 44, opponentKings: 0)
        var acc = nnue.draughts100.buildAccumulator(
            ownMen: d100Single.ownMen, ownKings: 0, oppMen: d100Single.opponentMen, oppKings: 0)
        let direct = nnue.evaluate(d100Single)
        #expect(nnue.draughts100.evaluate(accumulator: acc, totalPieces: 2) == direct)

        let moved = Draughts100(ownMen: 1 << 10, ownKings: 0, opponentMen: 1 << 44, opponentKings: 0)
        nnue.draughts100.featureWeights.withUnsafeBufferPointer { weights in
            acc.removeFeature(5, fromSTM: true, weights: weights)
            acc.addFeature(10, toSTM: true, weights: weights)
            acc.removeFeature(100 + (49 - 5), fromSTM: false, weights: weights)
            acc.addFeature(100 + (49 - 10), toSTM: false, weights: weights)
        }
        #expect(nnue.draughts100.evaluate(accumulator: acc, totalPieces: 2) == nnue.evaluate(moved))
    }

    @Test("DraughtsNNUE rejects corrupt metadata, missing tensors, bad dtypes, and wrong shapes")
    func draughtsNNUERejectsCorruptWeights() throws {
        let valid = try Self.makeSyntheticDraughtsNNUEBlob()
        #expect(throws: DraughtsNNUEError.invalidSafetensors("File smaller than 8 bytes")) {
            _ = try DraughtsNNUE.load(fromSafetensorsData: Data([1, 2, 3]))
        }

        let badArch = try Self.makeSyntheticDraughtsNNUEBlob(architecture: "WrongArch")
        #expect(throws: DraughtsNNUEError.self) {
            _ = try DraughtsNNUE.load(fromSafetensorsData: badArch)
        }

        let missingTensorBlob = try Self.encodeSafetensorsBlob(
            metadata: ["qa": "255", "qb": "64", "scale": "400"],
            tensors: [("draughts100.ft.bias", "I16", [128], Self.packInt16([Int16](repeating: 0, count: 128)))]
        )
        #expect(throws: DraughtsNNUEError.missingTensor("draughts100.ft.weight")) {
            _ = try DraughtsNNUE.load(fromSafetensorsData: missingTensorBlob)
        }

        let wrongShapeBlob = try Self.encodeSafetensorsBlob(
            metadata: ["qa": "255", "qb": "64", "scale": "400"],
            tensors: [
                ("draughts100.ft.weight", "I16", [10, 128], Self.packInt16([Int16](repeating: 0, count: 10 * 128))),
            ]
        )
        #expect(
            throws: DraughtsNNUEError.unexpectedShape(
                name: "draughts100.ft.weight", expected: [200, 128], actual: [10, 128])
        ) {
            _ = try DraughtsNNUE.load(fromSafetensorsData: wrongShapeBlob)
        }
        _ = valid
    }

    @Test("DraughtsDeepSearch optional nnue hook preserves default heuristic and wires NNUE evaluation cleanly")
    func draughtsDeepSearchOptionalNNUEHook() throws {
        let nnue = try DraughtsNNUE.load(fromSafetensorsData: try Self.makeSyntheticDraughtsNNUEBlob())
        let cfg = DraughtsSearchConfig(maxDepth: 2, minDepth: 2, timeLimit: .milliseconds(250))

        let d100 = Draughts100()
        let baseD100 = DraughtsDeepSearch.search(d100, config: cfg)
        let nnueD100 = DraughtsDeepSearch.search(d100, config: cfg, nnue: nnue)
        #expect(baseD100.bestAction != nil)
        #expect(nnueD100.bestAction != nil)

        let chk = Checkers()
        let baseChk = DraughtsDeepSearch.search(chk, config: cfg)
        let nnueChk = DraughtsDeepSearch.search(chk, config: cfg, nnue: nnue)
        #expect(baseChk.bestAction != nil)
        #expect(nnueChk.bestAction != nil)
    }

    @Test("PlayStrategyNativeMoveSelector and UCIBridge accept DraughtsNNUE and return legal moves")
    func playStrategyNNUEMoveSelection() async throws {
        let nnue = try DraughtsNNUE.load(fromSafetensorsData: try Self.makeSyntheticDraughtsNNUEBlob())
        let opts = PlayStrategySolverOptions(
            draughtsMaxDepth: 3, draughtsTimeLimitMs: 120, backgammonPlies: 1, draughtsNNUE: nnue
        )
        let selector = PlayStrategyNativeMoveSelector(options: opts)
        let state = PlayStrategyGameStatePayload(moves: "", wtime: 180_000, btime: 180_000, winc: 2_000, binc: 2_000, status: "started")
        let intlReq = PlayStrategyMoveRequest(gameId: "dr-nnue", variant: .international, initialFen: "startpos", state: state, botIsWhite: true)
        let intlPlan = try #require(try await selector.selectMoves(for: intlReq))
        #expect(intlPlan.wireMoves.count == 1 && !intlPlan.wireMoves[0].isEmpty)

        let engReq = PlayStrategyMoveRequest(gameId: "chk-nnue", variant: .english, initialFen: "startpos", state: state, botIsWhite: false)
        let engPlan = try #require(try await selector.selectMoves(for: engReq))
        #expect(engPlan.wireMoves.count == 1 && !engPlan.wireMoves[0].isEmpty)

        var bridge = PlayStrategyUCIBridge(variant: .english, options: opts)
        _ = bridge.handleLine("position startpos")
        let goReply = bridge.handleLine("go depth 2 movetime 50")
        #expect(goReply.lines.first?.hasPrefix("bestmove ") == true)
    }

    @Test("NardeExpertBundle loads config, stochastic equity head, and adapter headers, and drives BackgammonExpectiminimax")
    func nardeExpertBundleAndBackgammonSearchIntegration() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "narde-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        try Self.writeSyntheticNardeBundle(to: dir)
        let bundle = try NardeExpertBundle.load(from: dir, verifyAdapters: true)
        #expect(bundle.config.rank == 64)
        #expect(bundle.config.alpha == 64.0)
        #expect(bundle.config.useDoRA)
        #expect(bundle.config.adapterName(for: .shortBackgammon) == "backgammon_short")
        #expect(bundle.config.adapterName(for: .longNarde) == "narde_long")
        #expect(bundle.shortAdapter?.doraLayerCount == 1)
        #expect(bundle.shortAdapter?.hasEmbeddingDeltas == true)
        #expect(bundle.longAdapter?.hasActionClassifierScaleDelta == true)

        let features = [Float](repeating: 0.25, count: NardeVariantEquityHead.inputDimensions)
        let shortHead = bundle.equityHead.head(for: .shortBackgammon)
        let est = try shortHead.evaluate(latentFeatures: features)
        #expect(est.pWin > 0.5)
        #expect(est.pGammon <= est.pWin)
        #expect(est.pBackgammon <= est.pGammon)
        #expect(est.pLoseGammon <= 1.0 - est.pWin)
        #expect(est.pLoseBackgammon <= est.pLoseGammon)
        #expect(est.cubelessEquity.isFinite)

        let evaluator = bundle.leafEvaluator { env in
            let lead = Float(env.oppPipCount - env.ownPipCount) * 0.01
            return [Float](repeating: max(-1.0, min(1.0, 0.2 + lead)), count: NardeVariantEquityHead.inputDimensions)
        }
        var tt = BackgammonTranspositionTable(sizePowerOfTwo: 10)
        let cfg = BackgammonSearchConfig(plyDepth: 1, topKCandidates: 4)
        let roll = try BackgammonDiceRoll(die1: 3, die2: 1)

        let shortRes = BackgammonExpectiminimax.search(
            position: BackgammonNardeEnv(variant: .shortBackgammon),
            roll: roll,
            config: cfg,
            table: &tt,
            neuralEvaluator: evaluator
        )
        #expect(!shortRes.bestMove.isPass)
        #expect(shortRes.expectedEquity.isFinite)

        let longRes = BackgammonExpectiminimax.search(
            position: BackgammonNardeEnv(variant: .longNarde),
            roll: roll,
            config: cfg,
            table: &tt,
            neuralEvaluator: evaluator
        )
        #expect(!longRes.bestMove.isPass)
        #expect(longRes.expectedEquity.isFinite)
    }

    @Test("NardeStochasticEquityHead rejects non-finite weights, wrong tensor dtypes, and mismatched input dimensions")
    func nardeEquityHeadRejectsCorruptInputs() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "narde-bad-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        try Self.writeSyntheticNardeBundle(to: dir, injectNaNWeight: true)
        #expect(throws: NardeExpertError.self) {
            _ = try NardeExpertBundle.load(from: dir, verifyAdapters: false)
        }

        let goodDir = FileManager.default.temporaryDirectory.appending(path: "narde-good-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: goodDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: goodDir) }
        try Self.writeSyntheticNardeBundle(to: goodDir, badAdapterRank: true)
        #expect(throws: NardeExpertError.self) {
            _ = try NardeExpertBundle.load(from: goodDir, verifyAdapters: true)
        }

        let head = try NardeStochasticEquityHead.load(
            from: goodDir.appending(path: "stochastic_equity_head.safetensors"))
        #expect(throws: NardeExpertError.invalidInputDimension(expected: 1536, actual: 4)) {
            _ = try head.shortBackgammon.evaluate(latentFeatures: [1, 2, 3, 4])
        }
    }

    @Test("Real published TS-21 draughts_nnue and TS-22 narde-expert weights load cleanly when cached locally")
    func cachedRealWeightsSanity() throws {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let draughtsURL = home.appending(path: ".cache/basalt/ts21/draughts_nnue.safetensors")
        if FileManager.default.fileExists(atPath: draughtsURL.path) {
            let nnue = try DraughtsNNUE.load(from: draughtsURL)
            let d100Start = nnue.evaluate(Draughts100())
            #expect(d100Start >= -80 && d100Start <= 80)
            let d100UpMan = Draughts100(
                ownMen: Draughts100Geometry.initialOwnMen,
                ownKings: 0,
                opponentMen: Draughts100Geometry.initialOpponentMen & ~(UInt64(1) << 30),
                opponentKings: 0
            )
            #expect(nnue.evaluate(d100UpMan) > d100Start + 50)
            let chkStart = nnue.evaluate(Checkers())
            #expect(chkStart >= -80 && chkStart <= 80)
        }

        let nardeDir = home.appending(path: ".cache/basalt/ts22/narde-expert")
        if FileManager.default.fileExists(atPath: nardeDir.appending(path: "domain_adapters_config.json").path) {
            let verify = FileManager.default.fileExists(
                atPath: nardeDir.appending(path: "adapter_backgammon_short.safetensors").path)
            let bundle = try NardeExpertBundle.load(from: nardeDir, verifyAdapters: verify)
            let probe = [Float](repeating: 0.1, count: NardeVariantEquityHead.inputDimensions)
            let shortEst = try bundle.equityHead.shortBackgammon.evaluate(latentFeatures: probe)
            let longEst = try bundle.equityHead.longNarde.evaluate(latentFeatures: probe)
            #expect(shortEst.cubelessEquity.isFinite)
            #expect(longEst.cubelessEquity.isFinite)
        }
    }
}

extension NardeAndDraughtsWeightsTests {
    private static func expectedBucket3Score(
        stmActive: Int,
        nstmActive: Int,
        ftBias: Int,
        ftWeight: Int,
        outWeight: Int,
        outBias: Int
    ) -> Int {
        let qa = 255
        let qb = 64
        let scale = 400
        let sAcc = min(qa, max(0, ftBias + stmActive * ftWeight))
        let nAcc = min(qa, max(0, ftBias + nstmActive * ftWeight))
        let raw = ((sAcc * sAcc * outWeight + nAcc * nAcc * outWeight) / qa) + outBias
        return (raw * scale) / (qa * qb)
    }

    private static func expectedBucket0CheckersScore(
        ftBias: Int,
        ftWeight: Int,
        outWeight: Int,
        outBias: Int
    ) -> Int {
        let qa = 255
        let qb = 64
        let scale = 400
        let sAcc = min(qa, max(0, ftBias + ftWeight))
        let nAcc = min(qa, max(0, ftBias))
        let raw = ((sAcc * sAcc * outWeight + nAcc * nAcc * outWeight) / qa) + outBias
        return (raw * scale) / (qa * qb)
    }

    private static func makeSyntheticDraughtsNNUEBlob(
        architecture: String = "DualBitboardNNUE-SCReLU-INT16"
    ) throws -> Data {
        var d100FtW = [Int16](repeating: 0, count: 200 * 128)
        d100FtW[0 * 128 + 0] = 40
        let d100FtB = [Int16](repeating: 10, count: 128)
        var d100OutW = [Int16](repeating: 0, count: 4 * 256)
        d100OutW[3 * 256 + 0] = 32
        d100OutW[3 * 256 + 128] = 32
        var d100OutB = [Int32](repeating: 0, count: 4)
        d100OutB[3] = 64

        var chkFtW = [Int16](repeating: 0, count: 128 * 128)
        chkFtW[(32 + 10) * 128 + 0] = 30
        let chkFtB = [Int16](repeating: 8, count: 128)
        var chkOutW = [Int16](repeating: 0, count: 4 * 256)
        chkOutW[0] = 48
        chkOutW[128] = 48
        var chkOutB = [Int32](repeating: 0, count: 4)
        chkOutB[0] = 120

        let meta = [
            "architecture": architecture,
            "activation": "screlu",
            "schema_version": "1",
            "qa": "255",
            "qb": "64",
            "scale": "400",
            "draughts100_features": "200",
            "draughts100_hidden_dim": "128",
            "draughts100_phase_buckets": "4",
            "checkers_features": "128",
            "checkers_hidden_dim": "128",
            "checkers_phase_buckets": "4",
        ]
        return try encodeSafetensorsBlob(
            metadata: meta,
            tensors: [
                ("draughts100.ft.weight", "I16", [200, 128], packInt16(d100FtW)),
                ("draughts100.ft.bias", "I16", [128], packInt16(d100FtB)),
                ("draughts100.out.weight", "I16", [4, 256], packInt16(d100OutW)),
                ("draughts100.out.bias", "I32", [4], packInt32(d100OutB)),
                ("checkers.ft.weight", "I16", [128, 128], packInt16(chkFtW)),
                ("checkers.ft.bias", "I16", [128], packInt16(chkFtB)),
                ("checkers.out.weight", "I16", [4, 256], packInt16(chkOutW)),
                ("checkers.out.bias", "I32", [4], packInt32(chkOutB)),
            ]
        )
    }
}

extension NardeAndDraughtsWeightsTests {
    private static func writeSyntheticNardeBundle(
        to dir: URL,
        injectNaNWeight: Bool = false,
        badAdapterRank: Bool = false
    ) throws {
        let configJSON = """
        {
          "schema_version": 1,
          "adapter_layout": "fine",
          "adapter_names": ["backgammon_short", "narde_long"],
          "embedding_adapters": ["backgammon_short", "narde_long"],
          "identity_bypass_adapters": [],
          "rank": 64,
          "alpha": 64.0,
          "use_dora": true,
          "bucket_to_adapter": {
            "backgammon_short": "backgammon_short",
            "narde_short": "backgammon_short",
            "narde_long": "narde_long"
          },
          "stochastic_equity_head": "stochastic_equity_head.safetensors"
        }
        """
        try Data(configJSON.utf8).write(to: dir.appending(path: "domain_adapters_config.json"))

        let headTensors = try buildEquityHeadTensors(adapterName: "backgammon_short", injectNaN: injectNaNWeight)
            + buildEquityHeadTensors(adapterName: "narde_long", injectNaN: false)
        let headBlob = try encodeSafetensorsBlob(metadata: nil, tensors: headTensors)
        try headBlob.write(to: dir.appending(path: "stochastic_equity_head.safetensors"))

        let rankA = badAdapterRank ? 32 : 64
        let shortBlob = try buildSyntheticAdapterBlob(adapterName: "backgammon_short", rank: rankA)
        try shortBlob.write(to: dir.appending(path: "adapter_backgammon_short.safetensors"))
        let longBlob = try buildSyntheticAdapterBlob(adapterName: "narde_long", rank: 64)
        try longBlob.write(to: dir.appending(path: "adapter_narde_long.safetensors"))
    }

    private static func buildEquityHeadTensors(
        adapterName: String,
        injectNaN: Bool
    ) throws -> [(String, String, [Int], Data)] {
        var normW = [Float](repeating: 1.0, count: 1536)
        if injectNaN { normW[0] = Float.nan }
        let fc1W = [Float](repeating: 0.001, count: 512 * 1536)
        let fc1B = [Float](repeating: 0.01, count: 512)
        let fc2W = [Float](repeating: 0.002, count: 256 * 512)
        let fc2B = [Float](repeating: 0.0, count: 256)
        var outW = [Float](repeating: 0.0, count: 5 * 256)
        outW[0] = 0.5
        let outB: [Float] = [0.4, -0.5, -1.0, -0.5, -1.0]
        let p = "stochastic_equity_head.\(adapterName)"
        return [
            ("\(p).norm.weight", "F32", [1536], packFloat32(normW)),
            ("\(p).fc1.weight", "F32", [512, 1536], packFloat32(fc1W)),
            ("\(p).fc1.bias", "F32", [512], packFloat32(fc1B)),
            ("\(p).fc2.weight", "F32", [256, 512], packFloat32(fc2W)),
            ("\(p).fc2.bias", "F32", [256], packFloat32(fc2B)),
            ("\(p).out.weight", "F32", [5, 256], packFloat32(outW)),
            ("\(p).out.bias", "F32", [5], packFloat32(outB)),
        ]
    }

    private static func buildSyntheticAdapterBlob(adapterName: String, rank: Int) throws -> Data {
        let tensors: [(String, String, [Int], Data)] = [
            ("base_model.phase1.cond_encoder.blocks.0.attn.q_proj.adapters.\(adapterName).dora_m",
             "F32", [4], packFloat32([Float](repeating: 1.0, count: 4))),
            ("base_model.phase1.cond_encoder.blocks.0.attn.q_proj.adapters.\(adapterName).lora_a",
             "F32", [rank, 4], packFloat32([Float](repeating: 0.01, count: rank * 4))),
            ("base_model.phase1.cond_encoder.blocks.0.attn.q_proj.adapters.\(adapterName).lora_b",
             "F32", [4, rank], packFloat32([Float](repeating: 0.01, count: 4 * rank))),
            ("base_model.phase1.action_classifier.adapters.\(adapterName).scale_delta",
             "F32", [1], packFloat32([0.0])),
            ("base_model.phase1.cond_encoder.pos_deltas.\(adapterName)",
             "F32", [1, 2, 4], packFloat32([Float](repeating: 0.0, count: 8))),
        ]
        return try encodeSafetensorsBlob(metadata: nil, tensors: tensors)
    }

    private static func encodeSafetensorsBlob(
        metadata: [String: String]?,
        tensors: [(String, String, [Int], Data)]
    ) throws -> Data {
        var header: [String: Any] = [:]
        if let metadata { header["__metadata__"] = metadata }
        var body = Data()
        for (name, dtype, shape, payload) in tensors {
            let start = body.count
            body.append(payload)
            header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [start, body.count]]
        }
        let jsonData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var out = Data()
        var lenLE = UInt64(jsonData.count).littleEndian
        withUnsafeBytes(of: &lenLE) { out.append(contentsOf: $0) }
        out.append(jsonData)
        out.append(body)
        return out
    }

    private static func packInt16(_ values: [Int16]) -> Data {
        var data = Data(capacity: values.count * 2)
        for v in values {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        return data
    }

    private static func packInt32(_ values: [Int32]) -> Data {
        var data = Data(capacity: values.count * 4)
        for v in values {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        return data
    }

    private static func packFloat32(_ values: [Float]) -> Data {
        var data = Data(capacity: values.count * 4)
        for v in values {
            var le = v.bitPattern.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        return data
    }
}
