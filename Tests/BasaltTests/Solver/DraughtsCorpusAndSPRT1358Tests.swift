@testable import BasaltCLI
import BasaltEnvs
import BasaltSolver
import Foundation
import Testing

@Suite("Draughts 5-tier corpus pipeline core (#1358)")
struct DraughtsCorpusPipeline1358Tests {
    @Test("Deterministic Zobrist keys separate variants, sides, and boards without randomness")
    func zobristDeterminismAndSeparation() throws {
        let d100W = try Draughts100(pdn: "W:W33:B28,17")
        let d100B = try Draughts100(pdn: "B:W33:B28,17")
        let d100Quiet = try Draughts100(pdn: "W:W33:B1")
        let checkersW = try Checkers(pdn: "W:W22:B18,11")

        let key1 = DraughtsCorpusPipeline.zobristKey(for: d100W)
        let key2 = try DraughtsCorpusPipeline.zobristKey(variant: .draughts100, pdn: "W:W33:B28,17")
        #expect(key1 == key2)
        #expect(key1 != DraughtsCorpusPipeline.zobristKey(for: d100B))
        #expect(key1 != DraughtsCorpusPipeline.zobristKey(for: d100Quiet))
        #expect(key1 != DraughtsCorpusPipeline.zobristKey(for: checkersW))

        let r1 = try DraughtsCorpusPipeline.makeRecord(
            DraughtsCorpusRecordInput(id: "a", tier: .d1MasterPDN, variant: .draughts100, pdn: "W:W33:B28,17", ply: 12)
        )
        let r2 = try DraughtsCorpusPipeline.makeRecord(
            DraughtsCorpusRecordInput(id: "b", tier: .d2Teacher, variant: .draughts100, pdn: "W:W33:B28,17", ply: 14)
        )
        let deduped = DraughtsCorpusPipeline.deduplicate([r1, r2])
        #expect(deduped.count == 1)
        #expect(deduped[0].id == "a")
    }

    @Test("Multi-capture detection and quiet-vs-tactical filtering cover both 10x10 and 8x8")
    func multiCaptureAndQuietFiltering() throws {
        let d100Multi = try DraughtsCorpusPipeline.analyze(variant: .draughts100, pdn: "W:W33:B28,17")
        #expect(d100Multi.isMultiCapture)
        #expect(d100Multi.maxCaptureCount == 2)
        #expect(!d100Multi.isQuiet)

        let d100Triple = try DraughtsCorpusPipeline.analyze(variant: .draughts100, pdn: "W:W33:B28,17,7")
        #expect(d100Triple.isMultiCapture)
        #expect(d100Triple.maxCaptureCount == 3)

        let d100Single = try DraughtsCorpusPipeline.analyze(variant: .draughts100, pdn: "W:W33:B28")
        #expect(!d100Single.isMultiCapture)
        #expect(d100Single.maxCaptureCount == 1)
        #expect(d100Single.hasCapture)
        #expect(!d100Single.isQuiet)

        let d100Quiet = try DraughtsCorpusPipeline.analyze(variant: .draughts100, pdn: "W:W33:B1")
        #expect(d100Quiet.isQuiet)
        #expect(!d100Quiet.hasCapture)

        let chkMulti = try DraughtsCorpusPipeline.analyze(variant: .checkers, pdn: "W:W22:B18,11")
        #expect(chkMulti.isMultiCapture)
        #expect(chkMulti.maxCaptureCount == 2)

        let chkSingle = try DraughtsCorpusPipeline.analyze(variant: .checkers, pdn: "W:W22:B18")
        #expect(!chkSingle.isMultiCapture)
        #expect(chkSingle.maxCaptureCount == 1)

        let chkQuiet = try DraughtsCorpusPipeline.analyze(variant: .checkers, pdn: "W:W22:B1")
        #expect(chkQuiet.isQuiet)

        let rMulti = try DraughtsCorpusPipeline.makeRecord(
            DraughtsCorpusRecordInput(id: "m1", tier: .d1MasterPDN, variant: .draughts100, pdn: "W:W33:B28,17", ply: 20)
        )
        let rSingle = try DraughtsCorpusPipeline.makeRecord(
            DraughtsCorpusRecordInput(id: "s1", tier: .d2Teacher, variant: .draughts100, pdn: "W:W33:B28", ply: 21)
        )
        let rQuiet = try DraughtsCorpusPipeline.makeRecord(
            DraughtsCorpusRecordInput(id: "q1", tier: .d5PlayStrategyReplay, variant: .checkers, pdn: "W:W22:B1", ply: 22)
        )
        let hardTail = DraughtsCorpusPipeline.extractMultiCaptureHardTail([rMulti, rSingle, rQuiet])
        #expect(hardTail.count == 1)
        #expect(hardTail[0].id == "m1")
        #expect(hardTail[0].tier == .d3MultiCaptureHardTail)
    }

    @Test("Ply-stratified balancing is deterministic and enforces quiet fraction caps")
    func plyBalancingAndQuietCap() throws {
        let quietPDNs = ["W:W31:B1", "W:W32:B1", "W:W33:B1", "W:W34:B1"]
        let tacPDNs = ["W:W33:B28", "W:W33:B28,17"]
        var records: [DraughtsCorpusRecord] = []
        for (idx, pdn) in quietPDNs.enumerated() {
            records.append(try DraughtsCorpusPipeline.makeRecord(
                DraughtsCorpusRecordInput(id: "q\(idx)", tier: .d1MasterPDN, variant: .draughts100, pdn: pdn, ply: 5)
            ))
        }
        for (idx, pdn) in tacPDNs.enumerated() {
            records.append(try DraughtsCorpusPipeline.makeRecord(
                DraughtsCorpusRecordInput(id: "t\(idx)", tier: .d2Teacher, variant: .draughts100, pdn: pdn, ply: 7)
            ))
        }
        records.append(try DraughtsCorpusPipeline.makeRecord(
            DraughtsCorpusRecordInput(id: "late", tier: .d4EndgameBitbase, variant: .checkers, pdn: "W:W22:B1", ply: 25)
        ))
        let cfg = DraughtsCorpusBalanceConfig(bucketWidthPlies: 10, maxPerBucket: 4, quietFractionCap: 0.5, mode: .all, seed: 99)
        let first = try DraughtsCorpusPipeline.process(records, config: cfg)
        let second = try DraughtsCorpusPipeline.process(records, config: cfg)
        #expect(first.records == second.records)
        let bucket0 = first.records.filter { $0.ply < 10 }
        let bucket0Quiet = bucket0.filter(\.isQuiet).count
        #expect(bucket0.count == 4)
        #expect(bucket0Quiet == 2)
        let bucket2 = first.records.filter { $0.ply >= 20 }
        #expect(bucket2.isEmpty)
    }

    @Test("NDJSON round-trips all five tiers and rejects corrupted records and bounds")
    func ndjsonRoundTripAndValidation() throws {
        let wdl = SolverReplayWDL(win: 0.6, draw: 0.3, loss: 0.1)
        let records = [
            try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "d1", tier: .d1MasterPDN, variant: .draughts100, pdn: "W:W33:B1", ply: 4
            )),
            try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "d2", tier: .d2Teacher, variant: .draughts100, pdn: "W:W33:B28", ply: 12,
                annotations: DraughtsCorpusAnnotations(teacherCP: 145, wdl: wdl, policy: ["33x22": 1.0], sourceGameId: "g1")
            )),
            try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "d3", tier: .d3MultiCaptureHardTail, variant: .draughts100, pdn: "W:W33:B28,17", ply: 18
            )),
            try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "d4", tier: .d4EndgameBitbase, variant: .checkers, pdn: "W:W22:B1", ply: 44
            )),
            try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "d5", tier: .d5PlayStrategyReplay, variant: .checkers, pdn: "W:W22:B18,11", ply: 28
            )),
        ]
        let encoded = try DraughtsCorpusPipeline.encodeNDJSON(records)
        let decoded = try DraughtsCorpusPipeline.decodeNDJSON(encoded)
        #expect(decoded == records)
        #expect(throws: DraughtsCorpusError.self) {
            _ = try DraughtsCorpusPipeline.decodeNDJSON(encoded, maxBytes: 10)
        }
        #expect(throws: DraughtsCorpusError.self) {
            _ = try DraughtsCorpusPipeline.decodeNDJSON(encoded, maxRecords: 2)
        }
        #expect(throws: DraughtsCorpusError.self) {
            _ = try DraughtsCorpusPipeline.decodeNDJSON(Data("{\"bad\":true}\n".utf8))
        }
        #expect(throws: DraughtsCorpusError.self) {
            _ = try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "bad-d3", tier: .d3MultiCaptureHardTail, variant: .draughts100, pdn: "W:W33:B1", ply: 10
            ))
        }
        #expect(throws: DraughtsCorpusError.self) {
            _ = try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "bad-policy", tier: .d2Teacher, variant: .draughts100, pdn: "W:W33:B1", ply: 10,
                annotations: DraughtsCorpusAnnotations(policy: ["33-29": 0.4])
            ))
        }
        let tampered = String(decoding: encoded, as: UTF8.self).replacingOccurrences(
            of: "\"zobrist_key\":\(records[0].zobristKey)",
            with: "\"zobrist_key\":\(records[0].zobristKey ^ 1)"
        )
        #expect(throws: DraughtsCorpusError.self) {
            _ = try DraughtsCorpusPipeline.decodeNDJSON(Data(tampered.utf8))
        }
    }
}

@Suite("Draughts 3-tier SPRT ladder core (#1358)")
struct DraughtsSPRTLadder1358Tests {
    @Test("Trinomial and pentanomial LLR match exact GSPRT math and SPRTCalculator")
    func trinomialAndPentanomialMath() throws {
        let cfg = DraughtsSPRTBoundsConfig(elo0: 0.0, elo1: 10.0, alpha: 0.05, beta: 0.05, usePentanomial: false)
        let tri = try DraughtsSPRTLadder.evaluateTrinomial(wins: 200, draws: 200, losses: 100, config: cfg)
        let refTri = SPRTCalculator.evaluateTrinomial(wins: 200, draws: 200, losses: 100, config: try cfg.toSPRTConfig())
        #expect(abs(tri.llr - refTri.llr) < 1e-9)
        #expect(abs(tri.lowerBound - log(0.05 / 0.95)) < 1e-12)
        #expect(abs(tri.upperBound - log(0.95 / 0.05)) < 1e-12)
        #expect(abs(tri.eloDelta - refTri.eloDelta) < 1e-9)
        #expect(tri.decision == .acceptH1)

        let lossRun = try DraughtsSPRTLadder.evaluateTrinomial(wins: 100, draws: 200, losses: 200, config: cfg)
        #expect(lossRun.decision == .acceptH0)

        let balanced = try DraughtsSPRTLadder.evaluateTrinomial(wins: 50, draws: 100, losses: 50, config: cfg)
        #expect(balanced.decision == .continue)
        #expect(abs(balanced.score - 0.5) < 1e-12)

        let pentaCfg = DraughtsSPRTBoundsConfig(elo0: 0.0, elo1: 10.0, alpha: 0.01, beta: 0.05, usePentanomial: true)
        let counts = DraughtsPentanomialCounts(ww: 30, wd: 60, ddOrWL: 80, ld: 20, ll: 10)
        let penta = try DraughtsSPRTLadder.evaluatePentanomial(counts, config: pentaCfg)
        let refPenta = SPRTCalculator.evaluatePentanomial(counts: counts.ascendingBuckets, config: try pentaCfg.toSPRTConfig())
        #expect(abs(penta.llr - refPenta.llr) < 1e-9)
        #expect(abs(penta.lowerBound - log(0.05 / 0.99)) < 1e-12)
        #expect(abs(penta.upperBound - log(0.95 / 0.01)) < 1e-12)
        #expect(penta.sampleCount == 200)
        #expect(penta.totalGames == 400)
    }

    @Test("Zero variance, empty counts, and invalid bounds never produce NaN or division by zero")
    func zeroVarianceAndInvalidBoundaries() throws {
        let cfg = DraughtsSPRTBoundsConfig(elo0: 0.0, elo1: 10.0, alpha: 0.05, beta: 0.05)
        let emptyTri = try DraughtsSPRTLadder.evaluateTrinomial(wins: 0, draws: 0, losses: 0, config: cfg)
        #expect(emptyTri.degenerateVariance)
        #expect(emptyTri.llr == 0.0)
        #expect(emptyTri.decision == .continue)

        let allDraws = try DraughtsSPRTLadder.evaluateTrinomial(wins: 0, draws: 40, losses: 0, config: cfg)
        #expect(allDraws.degenerateVariance)
        #expect(allDraws.llr == 0.0)
        #expect(allDraws.variance == 0.0)
        #expect(allDraws.eloError95 == 0.0)
        #expect(allDraws.decision == .continue)

        let allWW = try DraughtsSPRTLadder.evaluatePentanomial(
            DraughtsPentanomialCounts(ww: 20, wd: 0, ddOrWL: 0, ld: 0, ll: 0), config: cfg
        )
        #expect(allWW.degenerateVariance)
        #expect(allWW.llr.isFinite)
        #expect(allWW.decision == .continue)

        #expect(throws: DraughtsSPRTError.self) {
            _ = try DraughtsSPRTLadder.evaluateTrinomial(wins: -1, draws: 5, losses: 5, config: cfg)
        }
        #expect(throws: DraughtsSPRTError.self) {
            _ = try DraughtsSPRTLadder.waldBounds(alpha: 0.0, beta: 0.05)
        }
        #expect(throws: DraughtsSPRTError.self) {
            _ = try DraughtsSPRTLadder.waldBounds(alpha: 0.5, beta: 0.05)
        }
        #expect(throws: DraughtsSPRTError.self) {
            _ = try DraughtsSPRTLadder.evaluateTrinomial(
                wins: 10, draws: 10, losses: 10,
                config: DraughtsSPRTBoundsConfig(elo0: 15, elo1: 10, alpha: 0.05, beta: 0.05)
            )
        }
        #expect(throws: DraughtsSPRTError.self) {
            _ = try DraughtsSPRTLadder.evaluateTrinomial(
                wins: 10, draws: 10, losses: 10,
                config: DraughtsSPRTBoundsConfig(elo0: .nan, elo1: 10, alpha: 0.05, beta: 0.05)
            )
        }
    }

    @Test("Color-swap fairness validator and 3-tier ladder gate promotions properly")
    func ballotFairnessAndThreeTierLadder() throws {
        var fairPairs: [DraughtsOpeningBallotPair] = []
        for idx in 0 ..< 320 {
            let res1: MatchGameResult = idx % 3 == 0 ? .win : (idx % 3 == 1 ? .draw : .loss)
            let res2: MatchGameResult = idx % 4 == 0 ? .win : (idx % 2 == 0 ? .win : .draw)
            fairPairs.append(DraughtsOpeningBallotPair(
                ballotId: "b\(idx)",
                initialPDN: "W:W33:B1",
                game1CandidateWhite: true,
                game2CandidateWhite: false,
                game1ResultForCandidate: res1,
                game2ResultForCandidate: res2
            ))
        }
        let unfairPairs = [
            DraughtsOpeningBallotPair(
                ballotId: "u1", initialPDN: "W:W33:B1",
                game1CandidateWhite: true, game2CandidateWhite: true,
                game1ResultForCandidate: .win, game2ResultForCandidate: .win
            ),
            DraughtsOpeningBallotPair(
                ballotId: "u1", initialPDN: "W:W33:B1",
                game1CandidateWhite: true, game2CandidateWhite: false,
                game1ResultForCandidate: .win, game2ResultForCandidate: .draw
            ),
        ]
        let fairReport = try DraughtsSPRTLadder.validateBallotFairness(fairPairs)
        #expect(fairReport.isFair)
        let unfairReport = try DraughtsSPRTLadder.validateBallotFairness(unfairPairs)
        #expect(!unfairReport.isFair)
        #expect(unfairReport.unbalancedBallotIds == ["u1"])
        #expect(unfairReport.duplicateBallotIds == ["u1"])

        let promoted = try DraughtsSPRTLadder.evaluateLadder(inputs: [
            DraughtsSPRTStageInput(tier: .tier1Smoke, outcome: .ballotPairs(fairPairs)),
            DraughtsSPRTStageInput(tier: .tier2Standard, outcome: .ballotPairs(fairPairs)),
            DraughtsSPRTStageInput(tier: .tier3Promotion, outcome: .ballotPairs(fairPairs)),
        ])
        #expect(promoted.promoted)
        #expect(promoted.decision == .acceptH1)

        let rejected = try DraughtsSPRTLadder.evaluateLadder(inputs: [
            DraughtsSPRTStageInput(tier: .tier1Smoke, outcome: .trinomial(wins: 10, draws: 10, losses: 50)),
            DraughtsSPRTStageInput(tier: .tier2Standard, outcome: .ballotPairs(fairPairs)),
        ])
        #expect(!rejected.promoted)
        #expect(rejected.decision == .acceptH0)
        #expect(rejected.stages.count == 1)
    }

    @Test("Missing color-swap fairness and duplicate tier inputs fail closed (#1358)")
    func missingFairnessAndDuplicateTiers() throws {
        var fairPairs: [DraughtsOpeningBallotPair] = []
        for idx in 0 ..< 320 {
            let res1: MatchGameResult = idx % 3 == 0 ? .win : (idx % 3 == 1 ? .draw : .loss)
            let res2: MatchGameResult = idx % 4 == 0 ? .win : (idx % 2 == 0 ? .win : .draw)
            fairPairs.append(DraughtsOpeningBallotPair(
                ballotId: "b\(idx)", initialPDN: "W:W33:B1",
                game1CandidateWhite: true, game2CandidateWhite: false,
                game1ResultForCandidate: res1, game2ResultForCandidate: res2
            ))
        }
        let shortSample = try DraughtsSPRTLadder.evaluateLadder(inputs: [
            DraughtsSPRTStageInput(tier: .tier1Smoke, outcome: .trinomial(wins: 18, draws: 2, losses: 1)),
        ])
        #expect(!shortSample.promoted)
        #expect(shortSample.decision == .continue)
        #expect(shortSample.stages[0].blockedReason == "missing_color_swap_fairness")

        let noFairPromo = try DraughtsSPRTLadder.evaluateLadder(inputs: [
            DraughtsSPRTStageInput(tier: .tier1Smoke, outcome: .trinomial(wins: 200, draws: 50, losses: 10)),
            DraughtsSPRTStageInput(tier: .tier2Standard, outcome: .pentanomial(DraughtsPentanomialCounts(ww: 80, wd: 40, ddOrWL: 20, ld: 5, ll: 5))),
            DraughtsSPRTStageInput(tier: .tier3Promotion, outcome: .ballotPairs(fairPairs)),
        ])
        #expect(!noFairPromo.promoted && noFairPromo.decision == .continue)
        #expect(noFairPromo.stages[0].blockedReason == "missing_color_swap_fairness")

        #expect(throws: DraughtsSPRTError.self) {
            _ = try DraughtsSPRTLadder.evaluateLadder(inputs: [
                DraughtsSPRTStageInput(tier: .tier1Smoke, outcome: .trinomial(wins: 200, draws: 10, losses: 10)),
                DraughtsSPRTStageInput(tier: .tier1Smoke, outcome: .trinomial(wins: 1, draws: 1, losses: 200)),
            ])
        }
        #expect(throws: DraughtsSPRTError.self) {
            _ = try DraughtsSPRTLadder.evaluateLadder(inputs: [
                DraughtsSPRTStageInput(tier: .tier1Smoke, outcome: .trinomial(wins: 1, draws: 1, losses: 200)),
                DraughtsSPRTStageInput(tier: .tier1Smoke, outcome: .trinomial(wins: 200, draws: 10, losses: 10)),
            ])
        }

        let extreme = try DraughtsSPRTLadder.waldBounds(alpha: Double.leastNonzeroMagnitude, beta: 0.05)
        #expect(extreme.lower.isFinite && extreme.upper.isFinite && extreme.upper > 0)

        let quietCapConfig = DraughtsCorpusBalanceConfig(bucketWidthPlies: 16, maxPerBucket: 100, quietFractionCap: 1.0.nextDown, mode: .all, seed: 7)
        let tacticSample = try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
            id: "cap-t", tier: .d1MasterPDN, variant: .draughts100, pdn: "W:W32:B28", ply: 10
        ))
        let quietSample = try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
            id: "cap-q", tier: .d1MasterPDN, variant: .draughts100, pdn: "W:W32:B1", ply: 10
        ))
        let balanced = try DraughtsCorpusPipeline.balanceByPly([tacticSample, quietSample], config: quietCapConfig)
        #expect(balanced.count <= 2)
    }
}

@Suite("Draughts corpus and SPRT CLI subcommands (#1358)")
struct DraughtsCorpusAndSPRTCLI1358Tests {
    @Test("DraughtsCorpusSubcommand parses flags, validates conflicts, and executes offline JSONL")
    func corpusSubcommandParsingAndExecution() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("draughts-corpus-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let inputURL = dir.appendingPathComponent("in.jsonl")
        let outputURL = dir.appendingPathComponent("out.jsonl")
        let records = [
            try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "c1", tier: .d1MasterPDN, variant: .draughts100, pdn: "W:W33:B28,17", ply: 10
            )),
            try DraughtsCorpusPipeline.makeRecord(DraughtsCorpusRecordInput(
                id: "c2", tier: .d5PlayStrategyReplay, variant: .checkers, pdn: "W:W22:B1", ply: 12
            )),
        ]
        try DraughtsCorpusPipeline.encodeNDJSON(records).write(to: inputURL)

        let parsed = try SolverCommand.DraughtsCorpusSubcommand.parse([
            "--input", inputURL.path, "--output", outputURL.path, "--hard-tail-only", "--bucket-width", "5",
        ])
        #expect(parsed.hardTailOnly)
        #expect(parsed.bucketWidth == 5)

        let executed = try SolverCommand.DraughtsCorpusSubcommand.execute(
            inputPath: inputURL.path,
            outputPath: outputURL.path,
            config: DraughtsCorpusBalanceConfig(bucketWidthPlies: 10, maxPerBucket: 10, mode: .multiCaptureOnly)
        )
        #expect(executed.stats.outputCount == 1)
        #expect(executed.records[0].tier == .d3MultiCaptureHardTail)
        #expect(FileManager.default.fileExists(atPath: outputURL.path))

        #expect(throws: Error.self) {
            _ = try SolverCommand.DraughtsCorpusSubcommand.parse([
                "--input", inputURL.path, "--quiet-only", "--tactical-only",
            ])
        }
        #expect(throws: Error.self) {
            _ = try SolverCommand.DraughtsCorpusSubcommand.parse(["--input", "../escape.jsonl"])
        }
    }

    @Test("DraughtsSPRTSubcommand parses trinomial, pentanomial, and ballot modes and validates errors")
    func sprtSubcommandParsingAndExecution() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("draughts-sprt-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let ballotsURL = dir.appendingPathComponent("ballots.json")
        let pairs = [
            DraughtsOpeningBallotPair(
                ballotId: "p1", initialPDN: "W:W33:B1",
                game1CandidateWhite: true, game2CandidateWhite: false,
                game1ResultForCandidate: .win, game2ResultForCandidate: .draw
            ),
            DraughtsOpeningBallotPair(
                ballotId: "p2", initialPDN: "W:W32:B1",
                game1CandidateWhite: true, game2CandidateWhite: false,
                game1ResultForCandidate: .draw, game2ResultForCandidate: .loss
            ),
        ]
        try JSONEncoder().encode(pairs).write(to: ballotsURL)

        let triCmd = try SolverCommand.DraughtsSPRTSubcommand.parse([
            "--tier", "tier2_standard", "--wins", "200", "--draws", "200", "--losses", "100",
        ])
        #expect(triCmd.wins == 200)
        let triOut = try SolverCommand.DraughtsSPRTSubcommand.executeTrinomial(
            wins: 200, draws: 200, losses: 100, bounds: DraughtsSPRTBoundsConfig(), tier: .tier2Standard
        )
        #expect(triOut.result.decision == .acceptH1)

        let pentaCmd = try SolverCommand.DraughtsSPRTSubcommand.parse([
            "--pentanomial", "30,60,80,20,10", "--elo0", "0", "--elo1", "10",
        ])
        #expect(pentaCmd.pentanomial == "30,60,80,20,10")
        let pentaOut = try SolverCommand.DraughtsSPRTSubcommand.executePentanomial(
            counts: DraughtsPentanomialCounts(ww: 30, wd: 60, ddOrWL: 80, ld: 20, ll: 10),
            bounds: DraughtsSPRTBoundsConfig()
        )
        #expect(pentaOut.result.totalGames == 400)

        let ballotOut = try SolverCommand.DraughtsSPRTSubcommand.executeBallots(
            path: ballotsURL.path, bounds: DraughtsSPRTBoundsConfig()
        )
        #expect(ballotOut.fairness?.isFair == true)

        #expect(throws: Error.self) {
            _ = try SolverCommand.DraughtsSPRTSubcommand.parse(["--wins", "10", "--draws", "5"])
        }
        #expect(throws: Error.self) {
            _ = try SolverCommand.DraughtsSPRTSubcommand.parse(["--wins", "10", "--draws", "5", "--losses", "5", "--pentanomial", "1,1,1,1,1"])
        }
        #expect(throws: Error.self) {
            _ = try SolverCommand.DraughtsSPRTSubcommand.parse(["--wins", "10", "--draws", "5", "--losses", "5", "--elo0", "10", "--elo1", "5"])
        }
    }
}
