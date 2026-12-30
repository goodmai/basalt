@testable import BasaltCLI
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import Testing

@Suite("W50 Draughts 5-tier corpus weighting, variant stratification, and NNUE verification (#1358)")
struct W50DraughtsCorpusAndLoaderTests {
    @Test("5-tier corpus conversion assigns D1-D5 replay weights and variant-calibrated cpScale for 10x10 and 8x8")
    func fiveTierWeightsAndVariantCpScale() throws {
        let records = try W50DraughtsFixtures.fiveTierMixedRecords()
        let weighted = try DraughtsNNUETrainer.samplesFromCorpusRecords(records)
        #expect(weighted.draughts100.count == 3)
        #expect(weighted.checkers.count == 2)
        #expect(weighted.draughts100[0].target.weight == 1.0)
        #expect(weighted.draughts100[1].target.weight == 1.25)
        #expect(weighted.draughts100[2].target.weight == 3.0)
        #expect(weighted.checkers[0].target.weight == 2.0)
        #expect(weighted.checkers[1].target.weight == 1.5)
        #expect(weighted.checkers[0].target.teacherEvalCp > 900 && weighted.checkers[0].target.teacherEvalCp < 1200)

        let uniform = try DraughtsNNUETrainer.samplesFromCorpusRecords(
            records, cpScale: 410.0, checkersCpScale: 240.0, tierWeights: .uniform
        )
        #expect(uniform.draughts100.allSatisfy { $0.target.weight == 1.0 })
        #expect(uniform.checkers.allSatisfy { $0.target.weight == 1.0 })

        let badWeights = DraughtsCorpusTierWeights(d1MasterPDN: 1.0, d2Teacher: 1.0, d3MultiCaptureHardTail: 0.0)
        #expect(throws: DraughtsCorpusError.self) { try badWeights.validate() }
        #expect(throws: DraughtsNNUETrainerError.self) {
            _ = try DraughtsNNUETrainer.samplesFromCorpusRecords(records, tierWeights: badWeights)
        }
    }

    @Test("Variant-stratified ply balancing prevents 10x10 corpora from starving 8x8 checkers and preserves D4 endgame buckets")
    func variantStratifiedBalancingPreservesCheckersAndEndgames() throws {
        var records: [DraughtsCorpusRecord] = []
        let d100PDNs = ["W:W31:B1", "W:W32:B1", "W:W33:B1", "W:W34:B1", "W:W35:B1", "W:W33:B28"]
        for (idx, pdn) in d100PDNs.enumerated() {
            records.append(try DraughtsCorpusPipeline.makeRecord(
                DraughtsCorpusRecordInput(id: "d100-\(idx)", tier: .d1MasterPDN, variant: .draughts100, pdn: pdn, ply: 4)
            ))
        }
        records.append(try DraughtsCorpusPipeline.makeRecord(
            DraughtsCorpusRecordInput(id: "chk-t0", tier: .d2Teacher, variant: .checkers, pdn: "W:W22:B18", ply: 4)
        ))
        records.append(try DraughtsCorpusPipeline.makeRecord(
            DraughtsCorpusRecordInput(id: "chk-q0", tier: .d1MasterPDN, variant: .checkers, pdn: "W:W22:B1", ply: 6)
        ))
        records.append(try DraughtsCorpusPipeline.makeRecord(
            DraughtsCorpusRecordInput(id: "chk-d4", tier: .d4EndgameBitbase, variant: .checkers, pdn: "W:WK14:B1", ply: 35)
        ))

        let cfg = DraughtsCorpusBalanceConfig(
            bucketWidthPlies: 10, maxPerBucket: 3, quietFractionCap: 0.5, mode: .all, seed: 2026
        )
        let stratified = try DraughtsCorpusPipeline.processStratifiedByVariant(records, config: cfg)
        let summaries = DraughtsCorpusPipeline.variantSummaries(for: stratified.records)
        let d100Summary = try #require(summaries[.draughts100])
        let chkSummary = try #require(summaries[.checkers])
        #expect(d100Summary.totalCount == 2)
        #expect(chkSummary.totalCount == 3)
        #expect(chkSummary.tierCounts["D4"] == 1)
        #expect(chkSummary.endgameCount >= 1)
        #expect(stratified.records.contains { $0.id == "chk-d4" })
    }

    @Test("DraughtsNNUE loader enforces SHA-256 verification, strict __metadata__ types, and accumulator bounds audit")
    func loaderSHA256MetadataAndAccumulatorBounds() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "w50_draughts_loader_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let safeBundle = try W50DraughtsFixtures.makeSyntheticBundle(checkersWeightValue: 12)
        let raw = try DraughtsNNUETrainer.encodeSafetensors(safeBundle)
        let sha = DraughtsNNUE.sha256Hex(of: raw)
        #expect(sha.count == 64)

        let url = dir.appending(path: "safe.safetensors")
        try raw.write(to: url)
        let verified = try DraughtsNNUE.verifySafetensorsFile(at: url, expectedSHA256: sha.uppercased())
        #expect(verified.nnue == safeBundle)
        #expect(verified.report.sha256 == sha)
        #expect(verified.report.isSafe)
        #expect(verified.report.checkers.int16AccumulatorSafe)
        #expect(verified.report.draughts100.int16AccumulatorSafe)

        let wrongSHA = String(repeating: sha.hasPrefix("0") ? "1" : "0", count: 64)
        #expect(throws: DraughtsNNUEError.sha256Mismatch(expected: wrongSHA, actual: sha)) {
            _ = try DraughtsNNUE.load(from: url, expectedSHA256: wrongSHA)
        }
        #expect(throws: DraughtsNNUEError.self) {
            _ = try DraughtsNNUE.load(fromSafetensorsData: raw, expectedSHA256: "not-a-sha")
        }
        #expect(throws: DraughtsNNUEError.self) {
            _ = try DraughtsNNUE.load(from: dir)
        }

        let badMetaHeader = Data("{\"__metadata__\":{\"qa\":255}}".utf8)
        var badMetaBlob = Data()
        var lenLE = UInt64(badMetaHeader.count).littleEndian
        withUnsafeBytes(of: &lenLE) { badMetaBlob.append(contentsOf: $0) }
        badMetaBlob.append(badMetaHeader)
        #expect(throws: DraughtsNNUEError.self) {
            _ = try DraughtsNNUE.load(fromSafetensorsData: badMetaBlob)
        }

        let unsafeBundle = try W50DraughtsFixtures.makeSyntheticBundle(checkersWeightValue: 2_000)
        let unsafeReport = unsafeBundle.checkers.verifyBounds()
        #expect(!unsafeReport.int16AccumulatorSafe)
        #expect(unsafeReport.worstCasePositiveAcc > Int(Int16.max))
    }
}

@Suite("W50 Draughts v2 512x8 QAT training, export verification, and +250 Elo SPRT evidence (#1358)", .serialized)
struct W50DraughtsTrainingAndSPRTTests {
    @Test("Dual 10x10 and 8x8 QAT training with cosine LR, positive SCReLU bias, and SHA-256 verified safetensors export")
    func dualBoardQATTrainingAndVerifiedExport() throws {
        #expect(DraughtsVariantSpec.draughts100V2.hiddenDims == 512)
        #expect(DraughtsVariantSpec.draughts100V2.phaseBucketCount == 8)
        #expect(DraughtsVariantSpec.draughts100V2.piecesPerBucketDivisor == 5)
        #expect(DraughtsVariantSpec.checkersV2.hiddenDims == 512)
        #expect(DraughtsVariantSpec.checkersV2.phaseBucketCount == 8)
        #expect(DraughtsVariantSpec.checkersV2.piecesPerBucketDivisor == 3)

        var cfg = DraughtsNNUETrainConfig()
        cfg.epochs = 12
        cfg.batchSize = 16
        cfg.learningRate = 0.002
        cfg.minLearningRateRatio = 0.1
        cfg.checkersCpScale = 240.0
        cfg.quantizationAwareRounding = true
        cfg.seed = 2026
        cfg.draughts100Spec = DraughtsVariantSpec.draughts100.withArchitecture(hiddenDims: 32, phaseBucketCount: 8)
        cfg.checkersSpec = DraughtsVariantSpec.checkers.withArchitecture(hiddenDims: 32, phaseBucketCount: 8)

        #expect(cfg.scheduledLearningRate(epoch: 0) == cfg.learningRate)
        #expect(cfg.scheduledLearningRate(epoch: 5) == cfg.learningRate)
        #expect(cfg.scheduledLearningRate(epoch: 8) < cfg.learningRate)
        #expect(abs(cfg.scheduledLearningRate(epoch: 11) - cfg.learningRate * 0.1) < 1e-5)
        #expect(cfg.effectiveLossConfig(for: cfg.checkersSpec).cpScale == 240.0)
        #expect(cfg.effectiveLossConfig(for: cfg.draughts100Spec).cpScale == 410.0)
        #expect(cfg.safeOutputWeightLimit(requested: 1.98) >= 7.9)
        #expect(cfg.safeFeatureWeightLimit(for: cfg.draughts100Spec, requested: 10.0) <= 3.14)

        let dir = FileManager.default.temporaryDirectory.appending(path: "w50_draughts_train_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let outURL = dir.appending(path: "draughts_v2.safetensors")

        let trained = try DraughtsNNUETrainer.train(
            draughts100Samples: W50DraughtsFixtures.draughts100Samples(),
            checkersSamples: W50DraughtsFixtures.checkersSamples(),
            config: cfg,
            exportURL: outURL
        )
        let sha = try #require(trained.result.exportedSHA256)
        let report = try #require(trained.result.verification)
        #expect(sha == report.sha256)
        #expect(report.isSafe)
        #expect(report.draughts100.phaseBucketCount == 8)
        #expect(report.checkers.phaseBucketCount == 8)
        #expect(report.checkers.piecesPerBucketDivisor == 3)
        #expect(report.draughts100.startActiveNeurons > 0)
        #expect(report.checkers.startActiveNeurons > 0)
        #expect((trained.result.draughts100MaxQuantErrorCp ?? 999) < 40.0)
        #expect((trained.result.checkersMaxQuantErrorCp ?? 999) < 40.0)
        let reloaded = try DraughtsNNUE.load(from: outURL, expectedSHA256: sha)
        #expect(reloaded == trained.nnue)
        let chkDequant = try DraughtsVariantNNUEModel(dequantizedFrom: reloaded.checkers)
            .evaluateFloatCp(samples: W50DraughtsFixtures.checkersSamples())
        for (idx, pos) in W50DraughtsFixtures.checkersPositions().enumerated() {
            #expect(abs(chkDequant[idx] - Float(reloaded.evaluate(pos))) <= 1.5)
        }
    }

    @Test("Paired-ballot SPRT report verifies +250 Elo target gate, provenance SHA-256, JSON evidence export, and extended ballots")
    func sprtPlus250TargetEvidenceAndExtendedBallots() throws {
        let sha = String(repeating: "a", count: 64)
        var passConfig = DraughtsSPRTMatchConfig(variant: .draughts100, tier: .tier1Smoke, maxPairs: 40, seed: 10)
        passConfig.bounds = DraughtsSPRTBoundsConfig(elo0: 0, elo1: 15, alpha: 0.05, beta: 0.05, usePentanomial: true)
        passConfig.minPairs = 20
        passConfig.earlyStop = false
        passConfig.targetElo = 250.0

        let strongReport = try DraughtsSPRTMatchRunner.runWithPairPlayer(
            config: passConfig, candidateName: "cand_v2", baselineName: "eval", candidateSHA256: sha
        ) { idx in
            W50DraughtsFixtures.batch4Pair(idx: idx, ww: 24, wd: 9, ddwl: 7, ld: 0)
        }
        #expect(strongReport.sprt.decision == .acceptH1)
        #expect(strongReport.sprt.eloDelta >= 250.0)
        #expect(strongReport.meetsTargetElo == true)
        #expect(strongReport.candidateSHA256 == sha)
        #expect(strongReport.bounds == passConfig.bounds)
        #expect(strongReport.eloLower95.isFinite && strongReport.eloLower95 < strongReport.sprt.eloDelta)

        let encoded = try strongReport.encodeEvidenceJSON()
        let decoded = try JSONDecoder().decode(DraughtsSPRTMatchReport.self, from: encoded)
        #expect(decoded == strongReport)

        let checkersBatch4 = try DraughtsSPRTMatchRunner.runWithPairPlayer(
            config: passConfig, candidateName: "chk_128x4", baselineName: "eval"
        ) { idx in
            W50DraughtsFixtures.batch4Pair(idx: idx, ww: 9, wd: 20, ddwl: 8, ld: 3)
        }
        #expect(checkersBatch4.sprt.eloDelta < 250.0)
        #expect(checkersBatch4.meetsTargetElo == false)

        var strictTier3 = DraughtsSPRTMatchConfig(variant: .draughts100, tier: .tier3Promotion, maxPairs: 40, seed: 10)
        strictTier3.earlyStop = false
        strictTier3.targetElo = 250.0
        let incompleteTier3 = try DraughtsSPRTMatchRunner.runWithPairPlayer(
            config: strictTier3, candidateName: "cand_v2", baselineName: "eval"
        ) { idx in
            W50DraughtsFixtures.batch4Pair(idx: idx, ww: 24, wd: 9, ddwl: 7, ld: 0)
        }
        #expect(incompleteTier3.sprt.decision == .continue)
        #expect(incompleteTier3.meetsTargetElo == false)

        let search = DraughtsSearchConfig(maxDepth: 1, minDepth: 1, timeLimit: .seconds(5), maxNodes: 500)
        let player = DraughtsPlayerSpec(name: "chk", searchConfig: search)
        var extendedCfg = DraughtsSPRTMatchConfig(variant: .checkers, tier: .tier1Smoke, maxPairs: 2, seed: 55)
        extendedCfg.ballotPlies = 5
        extendedCfg.maxPlies = 10
        extendedCfg.earlyStop = false
        let extA = try DraughtsSPRTMatchRunner.run(config: extendedCfg, candidate: player, baseline: player)
        let extB = try DraughtsSPRTMatchRunner.run(config: extendedCfg, candidate: player, baseline: player)
        #expect(extA == extB && extA.pairsPlayed == 2 && extA.fairness.isFair)
    }

    @Test("CLI flags for v2 preset, per-variant dims, checkers cpScale, target-elo, evidence-out, SHA-256, and stratify-variant validate cleanly")
    func cliFlagsAndValidationBoundaries() throws {
        let validSHA = String(repeating: "f", count: 64)
        let trainCmd = try SolverCommand.DraughtsTrainNNUESubcommand.parse([
            "--corpus", "/tmp/c.jsonl", "--output", "/tmp/out.safetensors",
            "--v2-preset", "--checkers-hidden-dim", "256", "--checkers-cp-scale", "220",
            "--no-qat", "--uniform-tier-weights",
        ])
        let trainCfg = try trainCmd.buildConfig()
        #expect(trainCfg.draughts100Spec == .draughts100V2)
        #expect(trainCfg.checkersSpec.hiddenDims == 256)
        #expect(trainCfg.checkersSpec.phaseBucketCount == 8)
        #expect(trainCfg.checkersSpec.piecesPerBucketDivisor == 3)
        #expect(trainCfg.checkersCpScale == 220.0)
        #expect(!trainCfg.quantizationAwareRounding)
        #expect(trainCfg.tierWeights == .uniform)

        let sprtCmd = try SolverCommand.DraughtsSPRTRunSubcommand.parse([
            "--variant", "checkers", "--tier", "tier3_promotion", "--pairs", "40",
            "--elo0", "0", "--elo1", "15", "--target-elo", "250",
            "--evidence-out", "/tmp/w50_evidence.json",
            "--candidate-nnue", "/tmp/cand.safetensors", "--candidate-sha256", validSHA,
        ])
        let matchCfg = try sprtCmd.buildMatchConfig()
        #expect(matchCfg.minPairs == 40)
        #expect(matchCfg.targetElo == 250.0)
        #expect(matchCfg.bounds.elo1 == 15.0)

        #expect(throws: Error.self) {
            _ = try SolverCommand.DraughtsSPRTRunSubcommand.parse(["--candidate-sha256", validSHA])
        }
        #expect(throws: Error.self) {
            _ = try SolverCommand.DraughtsSPRTRunSubcommand.parse([
                "--candidate-nnue", "/tmp/c.safetensors", "--candidate-sha256", "bad-sha",
            ])
        }
        #expect(throws: Error.self) {
            _ = try SolverCommand.DraughtsSPRTRunSubcommand.parse(["--evidence-out", "../escape.json"])
        }
        #expect(throws: Error.self) {
            _ = try SolverCommand.DraughtsSPRTRunSubcommand.parse(["--target-elo", "99999"])
        }

        let corpusCmd = try SolverCommand.DraughtsCorpusSubcommand.parse([
            "--input", "/tmp/in.jsonl", "--stratify-variant", "--dry-run",
        ])
        #expect(corpusCmd.stratifyVariant)
    }
}

private enum W50DraughtsFixtures {
    static func fiveTierMixedRecords() throws -> [DraughtsCorpusRecord] {
        [
            try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "t1", tier: .d1MasterPDN, variant: .draughts100, pdn: "W:W33:B1", ply: 4,
                annotations: DraughtsCorpusAnnotations(teacherCP: 40)
            )),
            try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "t2", tier: .d2Teacher, variant: .draughts100, pdn: "W:W33:B28", ply: 12,
                annotations: DraughtsCorpusAnnotations(teacherCP: 120)
            )),
            try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "t3", tier: .d3MultiCaptureHardTail, variant: .draughts100, pdn: "W:W33:B28,17", ply: 18,
                annotations: DraughtsCorpusAnnotations(teacherCP: 310)
            )),
            try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "t4", tier: .d4EndgameBitbase, variant: .checkers, pdn: "W:WK14:B1", ply: 40,
                annotations: DraughtsCorpusAnnotations(wdl: SolverReplayWDL(win: 1, draw: 0, loss: 0))
            )),
            try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "t5", tier: .d5PlayStrategyReplay, variant: .checkers, pdn: "W:W22:B18,11", ply: 22,
                annotations: DraughtsCorpusAnnotations(teacherCP: 180)
            )),
        ]
    }

    static func makeSyntheticBundle(checkersWeightValue: Int16) throws -> DraughtsNNUE {
        let quant = try DraughtsNNUEQuantization(qa: 255, qb: 64, scale: 400)
        let dSpec = DraughtsVariantSpec.draughts100.withArchitecture(hiddenDims: 16, phaseBucketCount: 4)
        let cSpec = DraughtsVariantSpec.checkers.withArchitecture(hiddenDims: 16, phaseBucketCount: 4)
        let dVariant = try DraughtsVariantNNUE(
            spec: dSpec, quantization: quant,
            featureWeights: [SIMD8<Int16>](repeating: SIMD8<Int16>(repeating: 8), count: dSpec.featureCount * dSpec.hiddenVecs),
            featureBias: [SIMD8<Int16>](repeating: SIMD8<Int16>(repeating: 32), count: dSpec.hiddenVecs),
            outputWeights: [SIMD8<Int16>](repeating: SIMD8<Int16>(repeating: 16), count: dSpec.phaseBucketCount * dSpec.hiddenVecs * 2),
            outputBias: [Int32](repeating: 0, count: dSpec.phaseBucketCount)
        )
        let cVariant = try DraughtsVariantNNUE(
            spec: cSpec, quantization: quant,
            featureWeights: [SIMD8<Int16>](repeating: SIMD8<Int16>(repeating: checkersWeightValue), count: cSpec.featureCount * cSpec.hiddenVecs),
            featureBias: [SIMD8<Int16>](repeating: SIMD8<Int16>(repeating: 32), count: cSpec.hiddenVecs),
            outputWeights: [SIMD8<Int16>](repeating: SIMD8<Int16>(repeating: 16), count: cSpec.phaseBucketCount * cSpec.hiddenVecs * 2),
            outputBias: [Int32](repeating: 0, count: cSpec.phaseBucketCount)
        )
        return try DraughtsNNUE(draughts100: dVariant, checkers: cVariant)
    }

    static func draughts100Samples() -> [DraughtsNNUETrainSample] {
        let positions = [
            Draughts100(),
            Draughts100(ownMen: (1 << 5) | (1 << 10) | (1 << 16), ownKings: 1 << 30, opponentMen: 1 << 40, opponentKings: 0),
            Draughts100(ownMen: (1 << 7) | (1 << 12), ownKings: 0, opponentMen: 1 << 36, opponentKings: 0),
            Draughts100(ownMen: 1 << 14, ownKings: 0, opponentMen: (1 << 35) | (1 << 42), opponentKings: 0),
            Draughts100(ownMen: 1 << 2, ownKings: 0, opponentMen: (1 << 30) | (1 << 38) | (1 << 44), opponentKings: 1 << 18),
        ]
        let targets: [(Float, Float, Float)] = [
            (0, 0.50, 1.0), (620, 0.94, 3.0), (240, 0.72, 1.25), (-240, 0.28, 1.5), (-620, 0.06, 2.0),
        ]
        return positions.indices.map {
            .from(position: positions[$0], teacherEvalCp: targets[$0].0, outcomeZ: targets[$0].1, weight: targets[$0].2)
        }
    }

    static func checkersPositions() -> [Checkers] {
        [
            Checkers(),
            Checkers(ownMen: (1 << 4) | (1 << 9) | (1 << 14), ownKings: 1 << 20, opponentMen: 1 << 25, opponentKings: 0),
            Checkers(ownMen: (1 << 5) | (1 << 10), ownKings: 0, opponentMen: 1 << 22, opponentKings: 0),
            Checkers(ownMen: 1 << 8, ownKings: 0, opponentMen: (1 << 19) | (1 << 24), opponentKings: 0),
            Checkers(ownMen: 1 << 1, ownKings: 0, opponentMen: (1 << 17) | (1 << 21) | (1 << 26), opponentKings: 1 << 12),
        ]
    }

    static func checkersSamples() -> [DraughtsNNUETrainSample] {
        let positions = checkersPositions()
        let targets: [(Float, Float, Float)] = [
            (0, 0.50, 1.0), (540, 0.91, 3.0), (210, 0.71, 1.25), (-210, 0.29, 1.5), (-540, 0.09, 2.0),
        ]
        return positions.indices.map {
            .from(position: positions[$0], teacherEvalCp: targets[$0].0, outcomeZ: targets[$0].1, weight: targets[$0].2)
        }
    }

    static func batch4Pair(idx: Int, ww: Int, wd: Int, ddwl: Int, ld: Int) -> DraughtsOpeningBallotPair {
        let res: (MatchGameResult, MatchGameResult)
        if idx < ww {
            res = (.win, .win)
        } else if idx < ww + wd {
            res = (.win, .draw)
        } else if idx < ww + wd + ddwl {
            res = (.draw, .draw)
        } else if idx < ww + wd + ddwl + ld {
            res = (.loss, .draw)
        } else {
            res = (.loss, .loss)
        }
        return DraughtsOpeningBallotPair(
            ballotId: "b4-\(idx)", initialPDN: "W:W33:B1",
            game1CandidateWhite: true, game2CandidateWhite: false,
            game1ResultForCandidate: res.0, game2ResultForCandidate: res.1
        )
    }
}
