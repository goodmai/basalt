@testable import BasaltCLI
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import Testing

@Suite("Draughts NNUE MLX Trainer (#1358)", .serialized)
struct DraughtsNNUETrainer1358Tests {
    @Test("MLX NNUE trainer converges and substantially reduces loss on both 10x10 draughts100 and 8x8 checkers synthetic batches")
    func monotonicLossDecreaseBothVariants() throws {
        var config = Draughts1358Fixtures.smallTrainConfig(epochs: 20, learningRate: 0.01)
        config.batchSize = 64
        config.weightDecay = 0.0
        let outcome = try DraughtsNNUETrainer.train(
            draughts100Samples: Draughts1358Fixtures.draughts100Samples(),
            checkersSamples: Draughts1358Fixtures.checkersSamples(),
            config: config
        )
        #expect(outcome.result.draughts100Metrics.count == 20)
        #expect(outcome.result.checkersMetrics.count == 20)
        #expect(outcome.result.architecture == "DualBitboardNNUE-v2-SCReLU-INT16")
        try Draughts1358Fixtures.expectConvergence(outcome.result.draughts100Metrics)
        try Draughts1358Fixtures.expectConvergence(outcome.result.checkersMetrics)
    }

    @Test("Exported safetensors reloads in DraughtsNNUELoader with exact schema and tight MLX-vs-INT16 inference parity")
    func safetensorsExportReloadAndParity() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt_draughts_nnue_1358_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let outURL = dir.appending(path: "draughts_nnue.safetensors")

        let config = Draughts1358Fixtures.smallTrainConfig(epochs: 8, learningRate: 0.01)
        let d100Samples = Draughts1358Fixtures.draughts100Samples()
        let chkSamples = Draughts1358Fixtures.checkersSamples()
        let d100Run = try DraughtsNNUETrainer.trainVariant(spec: config.draughts100Spec, samples: d100Samples, config: config, seedOffset: 0)
        let chkRun = try DraughtsNNUETrainer.trainVariant(spec: config.checkersSpec, samples: chkSamples, config: config, seedOffset: 1009)
        let quant = try config.quantization()
        let expected = try DraughtsNNUE(
            draughts100: try d100Run.model.quantize(quantization: quant),
            checkers: try chkRun.model.quantize(quantization: quant)
        )
        try DraughtsNNUETrainer.exportSafetensors(expected, to: outURL)

        let raw = try Data(contentsOf: outURL)
        let header = try SolverSafetensorsHeader.parseHeader(data: raw)
        #expect(header.metadata["architecture"] == "DualBitboardNNUE-v2-SCReLU-INT16")
        #expect(header.metadata["activation"] == "screlu")
        #expect(header.metadata["draughts100_hidden_dim"] == "16")
        #expect(header.metadata["checkers_hidden_dim"] == "16")
        #expect(header.tensors["draughts100.ft.weight"]?.dtype == "I16")
        #expect(header.tensors["draughts100.ft.weight"]?.shape == [200, 16])
        #expect(header.tensors["draughts100.out.bias"]?.dtype == "I32")
        #expect(header.tensors["checkers.ft.weight"]?.dtype == "I16")
        #expect(header.tensors["checkers.ft.weight"]?.shape == [128, 16])
        #expect(header.tensors["checkers.out.bias"]?.dtype == "I32")

        let reloaded = try DraughtsNNUE.load(from: outURL)
        #expect(reloaded == expected)
        #expect(try DraughtsNNUE.load(fromSafetensorsData: raw) == expected)

        let d100Trained = try d100Run.model.evaluateFloatCp(samples: d100Samples)
        let d100Dequant = try DraughtsVariantNNUEModel(dequantizedFrom: reloaded.draughts100).evaluateFloatCp(samples: d100Samples)
        for (idx, pos) in Draughts1358Fixtures.draughts100Positions().enumerated() {
            let intCp = Float(reloaded.evaluate(pos))
            #expect(abs(d100Dequant[idx] - intCp) <= 1.5)
            #expect(abs(d100Trained[idx] - intCp) <= 50.0)
        }
        let chkTrained = try chkRun.model.evaluateFloatCp(samples: chkSamples)
        let chkDequant = try DraughtsVariantNNUEModel(dequantizedFrom: reloaded.checkers).evaluateFloatCp(samples: chkSamples)
        for (idx, pos) in Draughts1358Fixtures.checkersPositions().enumerated() {
            let intCp = Float(reloaded.evaluate(pos))
            #expect(abs(chkDequant[idx] - intCp) <= 1.5)
            #expect(abs(chkTrained[idx] - intCp) <= 50.0)
        }
    }

    @Test("Trainer fails closed on empty datasets, mismatched features, and non-finite inputs")
    func failClosedDatasetValidation() throws {
        let config = Draughts1358Fixtures.smallTrainConfig(epochs: 2, learningRate: 0.01)
        let d100 = Draughts1358Fixtures.draughts100Samples()
        let chk = Draughts1358Fixtures.checkersSamples()
        #expect(throws: DraughtsNNUETrainerError.emptyDataset("draughts100")) {
            _ = try DraughtsNNUETrainer.train(draughts100Samples: [], checkersSamples: chk, config: config)
        }
        #expect(throws: DraughtsNNUETrainerError.emptyDataset("checkers")) {
            _ = try DraughtsNNUETrainer.train(draughts100Samples: d100, checkersSamples: [], config: config)
        }
        let badCount = DraughtsNNUETrainSample(
            features: DraughtsNNUEFeatures(variant: .checkers, featureCount: 200, stm: [0], nstm: [0], totalPieces: 1),
            target: DraughtsNNUETarget(teacherEvalCp: 100, outcomeZ: 0.6)
        )
        #expect(throws: DraughtsNNUETrainerError.featureMismatch(expected: 128, actual: 200)) {
            _ = try DraughtsNNUETrainer.trainVariant(spec: config.checkersSpec, samples: [badCount], config: config)
        }
        let badIndex = DraughtsNNUETrainSample(
            features: DraughtsNNUEFeatures(variant: .checkers, featureCount: 128, stm: [128], nstm: [0], totalPieces: 1),
            target: DraughtsNNUETarget(teacherEvalCp: 100, outcomeZ: 0.6)
        )
        #expect(throws: DraughtsNNUETrainerError.invalidSample("Feature index 128 out of bounds 0..<128")) {
            _ = try DraughtsNNUETrainer.trainVariant(spec: config.checkersSpec, samples: [badIndex], config: config)
        }
        let nanSample = DraughtsNNUETrainSample(features: chk[0].features, target: DraughtsNNUETarget(teacherEvalCp: .nan, outcomeZ: 0.5))
        #expect(throws: DraughtsNNUETrainerError.nonFiniteValue("sample target")) {
            _ = try DraughtsNNUETrainer.trainVariant(spec: config.checkersSpec, samples: [nanSample], config: config)
        }
    }

    @Test("Safetensors loader and exporter refuse truncated bytes, corrupt headers, and invalid export paths")
    func failClosedCorruptSafetensorsAndPaths() throws {
        let config = Draughts1358Fixtures.smallTrainConfig(epochs: 2, learningRate: 0.01)
        let bundle = try DraughtsNNUETrainer.train(
            draughts100Samples: Draughts1358Fixtures.draughts100Samples(),
            checkersSamples: Draughts1358Fixtures.checkersSamples(),
            config: config
        ).nnue
        let validBytes = try DraughtsNNUETrainer.encodeSafetensors(bundle)
        #expect(throws: DraughtsNNUEError.self) {
            _ = try DraughtsNNUE.load(fromSafetensorsData: Data(validBytes.prefix(4)))
        }
        #expect(throws: DraughtsNNUEError.self) {
            _ = try DraughtsNNUE.load(fromSafetensorsData: Data(validBytes.dropLast(16)))
        }
        var badHeader = validBytes
        badHeader[0] = 0xFF
        badHeader[1] = 0xFF
        #expect(throws: DraughtsNNUEError.self) {
            _ = try DraughtsNNUE.load(fromSafetensorsData: badHeader)
        }
        #expect(throws: DraughtsNNUETrainerError.self) {
            try DraughtsNNUETrainer.exportSafetensors(bundle, to: FileManager.default.temporaryDirectory)
        }
        #expect(throws: DraughtsNNUETrainerError.self) {
            try DraughtsNNUETrainer.exportSafetensors(bundle, to: URL(fileURLWithPath: "/nonexistent_basalt_1358_dir/model.safetensors"))
        }
        #expect(throws: DraughtsNNUETrainerError.self) {
            try DraughtsNNUETrainer.exportSafetensors(bundle, to: URL(fileURLWithPath: "/tmp/../tmp/model.safetensors"))
        }
    }

    @Test("Corpus conversion builds balanced train samples and rejects unannotated records")
    func corpusConversion() throws {
        let dRec = try DraughtsCorpusPipeline.makeRecord(
            DraughtsCorpusRecordInput(
                id: "d1", tier: .d2Teacher, variant: .draughts100, pdn: Draughts100().pdn, ply: 0,
                annotations: DraughtsCorpusAnnotations(teacherCP: 120, wdl: SolverReplayWDL(win: 0.6, draw: 0.3, loss: 0.1))
            )
        )
        let cRec = try DraughtsCorpusPipeline.makeRecord(
            DraughtsCorpusRecordInput(
                id: "c1", tier: .d4EndgameBitbase, variant: .checkers, pdn: Checkers().pdn, ply: 12,
                annotations: DraughtsCorpusAnnotations(wdl: SolverReplayWDL(win: 1, draw: 0, loss: 0))
            )
        )
        let converted = try DraughtsNNUETrainer.samplesFromCorpusRecords([dRec, cRec])
        #expect(converted.draughts100.count == 1)
        #expect(converted.checkers.count == 1)
        #expect(converted.draughts100[0].target.teacherEvalCp == 120)
        #expect(converted.checkers[0].target.outcomeZ == 1.0)
        let unannotated = try DraughtsCorpusPipeline.makeRecord(
            DraughtsCorpusRecordInput(id: "u1", tier: .d1MasterPDN, variant: .checkers, pdn: Checkers().pdn, ply: 0)
        )
        #expect(throws: DraughtsNNUETrainerError.self) {
            _ = try DraughtsNNUETrainer.samplesFromCorpusRecords([unannotated])
        }
    }

    @Test("Quantization config rejects Int32 extremes and non-positive scales without overflowing or trapping")
    func quantizationBoundsOverflowSafe() {
        let invalidCases: [(Int32, Int32, Int32)] = [
            (Int32.max, 64, 400),
            (Int32.min, 64, 400),
            (0, 64, 400),
            (255, Int32.max, 400),
            (255, Int32.min, 400),
            (255, 64, Int32.min),
            (257, 64, 400),
        ]
        for (qa, qb, scale) in invalidCases {
            var config = Draughts1358Fixtures.smallTrainConfig(epochs: 1, learningRate: 0.01)
            config.qa = qa
            config.qb = qb
            config.scale = scale
            #expect(throws: DraughtsNNUETrainerError.self) {
                try config.validate()
            }
        }
        var maxValidQa = Draughts1358Fixtures.smallTrainConfig(epochs: 1, learningRate: 0.01)
        maxValidQa.qa = 256
        #expect(throws: Never.self) {
            try maxValidQa.validate()
        }
    }
}

@Suite("Draughts Paired SPRT Match Runner and CLI (#1358)")
struct DraughtsSPRTAndCLI1358Tests {
    @Test("DraughtsSPRTMatchRunner is deterministic per seed, preserves pentanomial invariants, and integrates book and bitbase")
    func deterministicPairedMatchRunner() throws {
        let checkersBitbase = try DraughtsEndgameBitbase.generate(variant: .checkers, maxPieces: 2)
        let search = DraughtsSearchConfig(maxDepth: 2, minDepth: 2, timeLimit: .seconds(10), maxNodes: 5_000)
        let chkCandidate = DraughtsPlayerSpec(name: "chk_cand", searchConfig: search, book: .standard, bitbase: checkersBitbase)
        let chkBaseline = DraughtsPlayerSpec(name: "chk_base", searchConfig: search, book: .standard, bitbase: checkersBitbase)
        var chkConfig = DraughtsSPRTMatchConfig(variant: .checkers, tier: .tier1Smoke, maxPairs: 3, seed: 777)
        chkConfig.maxPlies = 12
        chkConfig.earlyStop = false

        let chkA = try DraughtsSPRTMatchRunner.run(config: chkConfig, candidate: chkCandidate, baseline: chkBaseline)
        let chkB = try DraughtsSPRTMatchRunner.run(config: chkConfig, candidate: chkCandidate, baseline: chkBaseline)
        #expect(chkA == chkB)
        #expect(chkA.pairsPlayed == 3)
        #expect(chkA.sprt.totalGames == 6)
        #expect(chkA.fairness.isFair)
        #expect(chkA.tierEvaluations.map(\.tier) == [.tier1Smoke, .tier2Standard, .tier3Promotion])
        let chkSum = chkA.pentanomial.ww + chkA.pentanomial.wd + chkA.pentanomial.ddOrWL + chkA.pentanomial.ld + chkA.pentanomial.ll
        #expect(chkSum == chkA.pairsPlayed)
        #expect(chkA.pairs.allSatisfy { $0.game1CandidateWhite != $0.game2CandidateWhite })

        let d100Player = DraughtsPlayerSpec(name: "d100_eval", searchConfig: search, book: .standard)
        var d100Config = DraughtsSPRTMatchConfig(variant: .draughts100, tier: .tier2Standard, maxPairs: 2, seed: 99)
        d100Config.maxPlies = 10
        let d100A = try DraughtsSPRTMatchRunner.run(config: d100Config, candidate: d100Player, baseline: d100Player)
        let d100B = try DraughtsSPRTMatchRunner.run(config: d100Config, candidate: d100Player, baseline: d100Player)
        #expect(d100A == d100B)
        #expect(d100A.pairsPlayed == 2)
        let d100Sum = d100A.pentanomial.ww + d100A.pentanomial.wd + d100A.pentanomial.ddOrWL + d100A.pentanomial.ld + d100A.pentanomial.ll
        #expect(d100Sum == d100A.pairsPlayed)
    }

    @Test("DraughtsSPRTMatchRunner stops early on acceptH1 and acceptH0 and honors earlyStop false")
    func earlyStoppingAcceptAndReject() throws {
        var config = DraughtsSPRTMatchConfig(variant: .checkers, tier: .tier1Smoke, maxPairs: 20, seed: 1)
        config.minPairs = 2
        config.earlyStop = true

        let h1Report = try DraughtsSPRTMatchRunner.runWithPairPlayer(config: config, candidateName: "cand", baselineName: "base") { idx in
            DraughtsOpeningBallotPair(
                ballotId: "h1-\(idx)", initialPDN: "W:W1:B32",
                game1CandidateWhite: true, game2CandidateWhite: false,
                game1ResultForCandidate: .win, game2ResultForCandidate: idx == 0 ? .draw : .win
            )
        }
        #expect(h1Report.stoppedEarly)
        #expect(h1Report.pairsPlayed < 20)
        #expect(h1Report.sprt.decision == .acceptH1)

        let h0Report = try DraughtsSPRTMatchRunner.runWithPairPlayer(config: config, candidateName: "cand", baselineName: "base") { idx in
            DraughtsOpeningBallotPair(
                ballotId: "h0-\(idx)", initialPDN: "W:W1:B32",
                game1CandidateWhite: true, game2CandidateWhite: false,
                game1ResultForCandidate: .loss, game2ResultForCandidate: idx == 0 ? .draw : .loss
            )
        }
        #expect(h0Report.stoppedEarly)
        #expect(h0Report.pairsPlayed < 20)
        #expect(h0Report.sprt.decision == .acceptH0)

        config.earlyStop = false
        let fullReport = try DraughtsSPRTMatchRunner.runWithPairPlayer(config: config, candidateName: "cand", baselineName: "base") { idx in
            DraughtsOpeningBallotPair(
                ballotId: "full-\(idx)", initialPDN: "W:W1:B32",
                game1CandidateWhite: true, game2CandidateWhite: false,
                game1ResultForCandidate: .win, game2ResultForCandidate: idx == 0 ? .draw : .win
            )
        }
        #expect(!fullReport.stoppedEarly)
        #expect(fullReport.pairsPlayed == 20)
    }

    @Test("CLI subcommands validate flags and reject invalid paths, variants, tiers, and conflicting corpus options")
    func cliValidationBoundaries() throws {
        let trainCmd = try SolverCommand.DraughtsTrainNNUESubcommand.parse([
            "--corpus", "/tmp/corpus.jsonl", "--output", "/tmp/out.safetensors", "--hidden-dim", "16", "--json",
        ])
        #expect(trainCmd.json)
        #expect(trainCmd.hiddenDim == 16)
        #expect(throws: Error.self) { _ = try SolverCommand.DraughtsTrainNNUESubcommand.parse(["--output", "/tmp/out.safetensors"]) }
        #expect(throws: Error.self) {
            _ = try SolverCommand.DraughtsTrainNNUESubcommand.parse([
                "--corpus", "/tmp/c.jsonl", "--draughts100-corpus", "/tmp/d.jsonl",
                "--checkers-corpus", "/tmp/k.jsonl", "--output", "/tmp/out.safetensors",
            ])
        }
        #expect(throws: Error.self) {
            _ = try SolverCommand.DraughtsTrainNNUESubcommand.parse(["--corpus", "/tmp/../etc/passwd", "--output", "/tmp/out.safetensors"])
        }
        let sprtCmd = try SolverCommand.DraughtsSPRTRunSubcommand.parse([
            "--variant", "checkers", "--tier", "tier2_standard", "--pairs", "4", "--use-book", "--json",
        ])
        #expect(sprtCmd.json)
        #expect(sprtCmd.useBook)
        #expect(throws: Error.self) { _ = try SolverCommand.DraughtsSPRTRunSubcommand.parse(["--variant", "chess", "--pairs", "4"]) }
        #expect(throws: Error.self) { _ = try SolverCommand.DraughtsSPRTRunSubcommand.parse(["--variant", "checkers", "--tier", "bogus"]) }
        #expect(throws: Error.self) { _ = try SolverCommand.DraughtsSPRTRunSubcommand.parse(["--variant", "checkers", "--pairs", "0"]) }
    }
}

private enum Draughts1358Fixtures {
    static func smallTrainConfig(epochs: Int, learningRate: Float) -> DraughtsNNUETrainConfig {
        var config = DraughtsNNUETrainConfig()
        config.epochs = epochs
        config.batchSize = 16
        config.learningRate = learningRate
        config.seed = 42
        config.draughts100Spec = DraughtsVariantSpec.draughts100.withArchitecture(hiddenDims: 16, phaseBucketCount: 4)
        config.checkersSpec = DraughtsVariantSpec.checkers.withArchitecture(hiddenDims: 16, phaseBucketCount: 4)
        return config
    }

    static func expectConvergence(_ metrics: [DraughtsNNUEEpochMetrics]) throws {
        let first = try #require(metrics.first)
        let last = try #require(metrics.last)
        #expect(last.totalLoss < first.totalLoss * 0.75)
        for epoch in metrics {
            #expect(epoch.totalLoss.isFinite && epoch.totalLoss >= 0)
            #expect(epoch.scoreLoss.isFinite && epoch.scoreLoss >= 0)
            #expect(epoch.wdlLoss.isFinite && epoch.wdlLoss >= 0)
            #expect(epoch.totalLoss <= first.totalLoss + 1e-4)
        }
    }

    static func draughts100Positions() -> [Draughts100] {
        [
            Draughts100(ownMen: (1 << 5) | (1 << 10) | (1 << 16), ownKings: 1 << 30, opponentMen: 1 << 40, opponentKings: 0),
            Draughts100(ownMen: (1 << 7) | (1 << 12), ownKings: 0, opponentMen: 1 << 36, opponentKings: 0),
            Draughts100(ownMen: 1 << 14, ownKings: 0, opponentMen: (1 << 35) | (1 << 42), opponentKings: 0),
            Draughts100(ownMen: 1 << 2, ownKings: 0, opponentMen: (1 << 30) | (1 << 38) | (1 << 44), opponentKings: 1 << 18),
        ]
    }

    static func draughts100Samples() -> [DraughtsNNUETrainSample] {
        let targets: [(Float, Float)] = [(650, 0.95), (250, 0.72), (-250, 0.28), (-650, 0.05)]
        let positions = draughts100Positions()
        return positions.indices.map { .from(position: positions[$0], teacherEvalCp: targets[$0].0, outcomeZ: targets[$0].1) }
    }

    static func checkersPositions() -> [Checkers] {
        [
            Checkers(ownMen: (1 << 4) | (1 << 9) | (1 << 14), ownKings: 1 << 20, opponentMen: 1 << 25, opponentKings: 0),
            Checkers(ownMen: (1 << 5) | (1 << 10), ownKings: 0, opponentMen: 1 << 22, opponentKings: 0),
            Checkers(ownMen: 1 << 8, ownKings: 0, opponentMen: (1 << 19) | (1 << 24), opponentKings: 0),
            Checkers(ownMen: 1 << 1, ownKings: 0, opponentMen: (1 << 17) | (1 << 21) | (1 << 26), opponentKings: 1 << 12),
        ]
    }

    static func checkersSamples() -> [DraughtsNNUETrainSample] {
        let targets: [(Float, Float)] = [(600, 0.92), (220, 0.70), (-220, 0.30), (-600, 0.08)]
        let positions = checkersPositions()
        return positions.indices.map { .from(position: positions[$0], teacherEvalCp: targets[$0].0, outcomeZ: targets[$0].1) }
    }
}
