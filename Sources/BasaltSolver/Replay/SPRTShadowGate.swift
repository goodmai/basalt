import BasaltEnvs
import CryptoKit
import Foundation

public struct TacticalPuzzleCase: Sendable, Codable, Equatable {
    public let id: String
    public let domain: SolverReplayDomain
    public let fen: String
    public let expectedBestUCIs: [String]

    public init(id: String, domain: SolverReplayDomain = .chess, fen: String, expectedBestUCIs: [String]) {
        self.id = id
        self.domain = domain
        self.fen = fen
        self.expectedBestUCIs = expectedBestUCIs
    }
}

public struct TacticalPuzzlePrediction: Sendable, Equatable {
    public let uci: String
    public let scoreCp: Float

    public init(uci: String, scoreCp: Float) {
        self.uci = uci
        self.scoreCp = scoreCp
    }
}

public struct PairedOpeningSeed: Sendable, Codable, Equatable {
    public let id: String
    public let domain: SolverReplayDomain
    public let fen: String

    public init(id: String, domain: SolverReplayDomain = .chess, fen: String) {
        self.id = id
        self.domain = domain
        self.fen = fen
    }
}

public enum MatchGameResult: Int, Sendable, Codable, Equatable {
    case loss = 0
    case draw = 1
    case win = 2
}

public struct PairedGameOutcome: Sendable, Codable, Equatable {
    public let openingId: String
    public let asWhite: MatchGameResult
    public let asBlack: MatchGameResult
    public let illegalMoves: Int
    public let timeouts: Int

    public init(
        openingId: String,
        asWhite: MatchGameResult,
        asBlack: MatchGameResult,
        illegalMoves: Int = 0,
        timeouts: Int = 0
    ) {
        self.openingId = openingId
        self.asWhite = asWhite
        self.asBlack = asBlack
        self.illegalMoves = max(0, illegalMoves)
        self.timeouts = max(0, timeouts)
    }

    public var pentanomialBucket: Int {
        asWhite.rawValue + asBlack.rawValue
    }
}

public struct Tier1GateReport: Sendable, Codable, Equatable {
    public let passed: Bool
    public let frozenArtifactsVerified: Int
    public let mismatchedArtifacts: [String]
    public let nonFiniteOutputs: Int
    public let puzzlesPassed: Int
    public let puzzlesTotal: Int
    public let puzzleAccuracy: Double
    public let failureReason: String?
}

public struct Tier2GateReport: Sendable, Codable, Equatable {
    public let passed: Bool
    public let wins: Int
    public let draws: Int
    public let losses: Int
    public let pentanomial: [Int]
    public let winScore: Double
    public let sprt: SPRTResult
    public let illegalMoves: Int
    public let timeouts: Int
    public let failureReason: String?
}

public struct SolverGenerationRecord: Sendable, Codable, Equatable {
    public let generationId: String
    public let domain: SolverReplayDomain
    public let parentSHA256: String
    public let candidateSHA256: String
    public let artifactRelativePath: String
    public let replayPositions: Int
    public let puzzleAccuracy: Double
    public let h2hWinScore: Double
    public let eloDelta: Double
    public let sprtStatus: SPRTStatus
    public let promoted: Bool
    public let rejectionReason: String?
}

public struct ShadowGateThresholds: Sendable, Codable, Equatable {
    public var minPuzzleAccuracy: Double
    public var minH2HWinScore: Double
    public var sprtConfig: SPRTConfig

    public init(
        minPuzzleAccuracy: Double = 0.95,
        minH2HWinScore: Double = 0.55,
        sprtConfig: SPRTConfig = SPRTConfig()
    ) {
        self.minPuzzleAccuracy = max(0.0, min(1.0, minPuzzleAccuracy))
        self.minH2HWinScore = max(0.0, min(1.0, minH2HWinScore))
        self.sprtConfig = sprtConfig
    }
}

public struct ShadowGateCandidate: Sendable, Equatable {
    public let relativePath: String
    public let parentSHA256: String

    public init(relativePath: String, parentSHA256: String) {
        self.relativePath = relativePath
        self.parentSHA256 = parentSHA256
    }
}

public struct ShadowGateEvaluationRequest: Sendable {
    public let generationId: String
    public let domain: SolverReplayDomain
    public let candidateRelativePath: String
    public let parentSHA256: String
    public let frozenArtifactHashes: [String: String]
    public let replayPositions: Int
    public let thresholds: ShadowGateThresholds

    public init(
        generationId: String,
        domain: SolverReplayDomain,
        candidate: ShadowGateCandidate,
        frozenArtifactHashes: [String: String] = [:],
        replayPositions: Int = 0,
        thresholds: ShadowGateThresholds = ShadowGateThresholds()
    ) {
        self.generationId = generationId
        self.domain = domain
        self.candidateRelativePath = candidate.relativePath
        self.parentSHA256 = candidate.parentSHA256
        self.frozenArtifactHashes = frozenArtifactHashes
        self.replayPositions = max(0, replayPositions)
        self.thresholds = thresholds
    }
}

public struct ShadowGateDecision: Sendable, Codable, Equatable {
    public let promoted: Bool
    public let tier1: Tier1GateReport
    public let tier2: Tier2GateReport?
    public let record: SolverGenerationRecord
}

public struct RollbackVerification: Sendable, Codable, Equatable {
    public let generationId: String
    public let domain: SolverReplayDomain
    public let restoredArtifactPath: String
    public let verifiedSHA256: String
}

public enum ShadowGateError: Error, Sendable, Equatable {
    case invalidGenerationId(String)
    case pathOutsideRoot(String)
    case missingArtifact(String)
    case sha256Mismatch(expected: String, actual: String)
    case generationNotFound(String)
    case ioFailure(String)
}

public enum SPRTShadowGate {
    public static func sha256Hex(ofFile url: URL) throws(ShadowGateError) -> String {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw .missingArtifact(url.path)
        }
        return sha256Hex(of: data)
    }

    public static func sha256Hex(of data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    public static func evaluateTier1(
        rootDirectory: URL,
        frozenHashes: [String: String],
        puzzles: [TacticalPuzzleCase],
        minAccuracy: Double,
        predictor: @Sendable (TacticalPuzzleCase) -> TacticalPuzzlePrediction
    ) -> Tier1GateReport {
        var mismatched: [String] = []
        var verified = 0
        for (relPath, expectedHex) in frozenHashes.sorted(by: { $0.key < $1.key }) {
            guard let fileURL = try? resolveContainedURL(relativePath: relPath, under: rootDirectory),
                let actualHex = try? sha256Hex(ofFile: fileURL),
                actualHex.lowercased() == expectedHex.lowercased()
            else {
                mismatched.append(relPath)
                continue
            }
            verified += 1
        }
        var nonFinite = 0
        var passedPuzzles = 0
        for puzzle in puzzles {
            let pred = predictor(puzzle)
            if !pred.scoreCp.isFinite { nonFinite += 1 }
            let expectedSet = Set(puzzle.expectedBestUCIs.map { $0.lowercased() })
            if expectedSet.contains(pred.uci.lowercased()) {
                passedPuzzles += 1
            }
        }
        let accuracy = puzzles.isEmpty ? 1.0 : Double(passedPuzzles) / Double(puzzles.count)
        let reason = tier1FailureReason(
            mismatched: mismatched,
            nonFinite: nonFinite,
            accuracy: accuracy,
            minAccuracy: minAccuracy
        )
        return Tier1GateReport(
            passed: reason == nil,
            frozenArtifactsVerified: verified,
            mismatchedArtifacts: mismatched,
            nonFiniteOutputs: nonFinite,
            puzzlesPassed: passedPuzzles,
            puzzlesTotal: puzzles.count,
            puzzleAccuracy: accuracy,
            failureReason: reason
        )
    }

    public static func evaluateTier2(
        openings: [PairedOpeningSeed],
        thresholds: ShadowGateThresholds,
        playPair: @escaping @Sendable (PairedOpeningSeed) async -> PairedGameOutcome
    ) async -> Tier2GateReport {
        var outcomes: [PairedGameOutcome] = []
        outcomes.reserveCapacity(openings.count)
        await withTaskGroup(of: PairedGameOutcome.self) { group in
            for seed in openings {
                group.addTask { await playPair(seed) }
            }
            for await outcome in group {
                outcomes.append(outcome)
            }
        }
        outcomes.sort { $0.openingId < $1.openingId }
        return aggregateTier2(outcomes: outcomes, thresholds: thresholds)
    }

    public static func evaluateAndPromote(
        ledger: SPRTCheckpointLedger,
        request: ShadowGateEvaluationRequest,
        puzzles: [TacticalPuzzleCase],
        openings: [PairedOpeningSeed],
        predictor: @escaping @Sendable (TacticalPuzzleCase) -> TacticalPuzzlePrediction,
        playPair: @escaping @Sendable (PairedOpeningSeed) async -> PairedGameOutcome
    ) async throws(ShadowGateError) -> ShadowGateDecision {
        try validateGenerationId(request.generationId)
        let rootDir = ledger.rootDirectory
        let candidateURL = try resolveContainedURL(relativePath: request.candidateRelativePath, under: rootDir)
        let candidateSHA = try sha256Hex(ofFile: candidateURL)
        let tier1 = evaluateTier1(
            rootDirectory: rootDir,
            frozenHashes: request.frozenArtifactHashes,
            puzzles: puzzles,
            minAccuracy: request.thresholds.minPuzzleAccuracy,
            predictor: predictor
        )
        guard tier1.passed else {
            let rec = SolverGenerationRecord(
                generationId: request.generationId,
                domain: request.domain,
                parentSHA256: request.parentSHA256,
                candidateSHA256: candidateSHA,
                artifactRelativePath: request.candidateRelativePath,
                replayPositions: request.replayPositions,
                puzzleAccuracy: tier1.puzzleAccuracy,
                h2hWinScore: 0,
                eloDelta: 0,
                sprtStatus: .rejectedH0,
                promoted: false,
                rejectionReason: tier1.failureReason ?? "Tier 1 gate failed"
            )
            try await ledger.appendRecord(rec)
            return ShadowGateDecision(promoted: false, tier1: tier1, tier2: nil, record: rec)
        }
        let tier2 = await evaluateTier2(openings: openings, thresholds: request.thresholds, playPair: playPair)
        let rec = SolverGenerationRecord(
            generationId: request.generationId,
            domain: request.domain,
            parentSHA256: request.parentSHA256,
            candidateSHA256: candidateSHA,
            artifactRelativePath: request.candidateRelativePath,
            replayPositions: request.replayPositions,
            puzzleAccuracy: tier1.puzzleAccuracy,
            h2hWinScore: tier2.winScore,
            eloDelta: tier2.sprt.eloDelta,
            sprtStatus: tier2.sprt.status,
            promoted: tier2.passed,
            rejectionReason: tier2.failureReason
        )
        if tier2.passed {
            try await ledger.promoteAtomic(record: rec)
        } else {
            try await ledger.appendRecord(rec)
        }
        return ShadowGateDecision(promoted: tier2.passed, tier1: tier1, tier2: tier2, record: rec)
    }
}

public typealias SolverRegressionGate = SPRTShadowGate

extension SPRTShadowGate {
    private static func tier1FailureReason(
        mismatched: [String],
        nonFinite: Int,
        accuracy: Double,
        minAccuracy: Double
    ) -> String? {
        if !mismatched.isEmpty {
            return "Frozen artifact SHA-256 mismatch: \(mismatched.joined(separator: ", "))"
        }
        if nonFinite > 0 {
            return "Detected \(nonFinite) non-finite candidate outputs"
        }
        if accuracy + 1e-9 < minAccuracy {
            return String(format: "Puzzle accuracy %.3f below floor %.3f", accuracy, minAccuracy)
        }
        return nil
    }

    private static func aggregateTier2(
        outcomes: [PairedGameOutcome],
        thresholds: ShadowGateThresholds
    ) -> Tier2GateReport {
        var wins = 0
        var draws = 0
        var losses = 0
        var illegal = 0
        var timeouts = 0
        var penta = [0, 0, 0, 0, 0]
        for pair in outcomes {
            illegal += pair.illegalMoves
            timeouts += pair.timeouts
            let bucket = max(0, min(4, pair.pentanomialBucket))
            penta[bucket] += 1
            tally(pair.asWhite, wins: &wins, draws: &draws, losses: &losses)
            tally(pair.asBlack, wins: &wins, draws: &draws, losses: &losses)
        }
        let totalGames = max(1, wins + draws + losses)
        let winScore = (Double(wins) + 0.5 * Double(draws)) / Double(totalGames)
        let sprt = thresholds.sprtConfig.usePentanomial
            ? SPRTCalculator.evaluatePentanomial(counts: penta, config: thresholds.sprtConfig)
            : SPRTCalculator.evaluateTrinomial(wins: wins, draws: draws, losses: losses, config: thresholds.sprtConfig)
        let reason = tier2FailureReason(
            illegal: illegal,
            timeouts: timeouts,
            winScore: winScore,
            sprt: sprt,
            thresholds: thresholds
        )
        return Tier2GateReport(
            passed: reason == nil,
            wins: wins,
            draws: draws,
            losses: losses,
            pentanomial: penta,
            winScore: winScore,
            sprt: sprt,
            illegalMoves: illegal,
            timeouts: timeouts,
            failureReason: reason
        )
    }

    private static func tally(_ res: MatchGameResult, wins: inout Int, draws: inout Int, losses: inout Int) {
        switch res {
        case .win: wins += 1
        case .draw: draws += 1
        case .loss: losses += 1
        }
    }

    private static func tier2FailureReason(
        illegal: Int,
        timeouts: Int,
        winScore: Double,
        sprt: SPRTResult,
        thresholds: ShadowGateThresholds
    ) -> String? {
        if illegal > 0 { return "Candidate produced \(illegal) illegal move(s)" }
        if timeouts > 0 { return "Candidate suffered \(timeouts) timeout(s)" }
        if sprt.status == .rejectedH0 { return "SPRT rejected candidate (H0, LLR=\(String(format: "%.2f", sprt.llr)))" }
        if winScore + 1e-9 < thresholds.minH2HWinScore && sprt.status != .acceptedH1 {
            return String(format: "H2H win score %.3f below threshold %.3f", winScore, thresholds.minH2HWinScore)
        }
        return nil
    }

    static func validateGenerationId(_ id: String) throws(ShadowGateError) {
        guard !id.isEmpty, id.count <= 96 else { throw .invalidGenerationId(id) }
        for scalar in id.unicodeScalars {
            let ok = (scalar >= "a" && scalar <= "z")
                || (scalar >= "A" && scalar <= "Z")
                || (scalar >= "0" && scalar <= "9")
                || scalar == "-" || scalar == "_" || scalar == "."
            if !ok { throw .invalidGenerationId(id) }
        }
    }

    static func resolveContainedURL(relativePath: String, under root: URL) throws(ShadowGateError) -> URL {
        guard !relativePath.isEmpty, !relativePath.hasPrefix("/") else {
            throw .pathOutsideRoot(relativePath)
        }
        let canonicalRoot = root.standardizedFileURL.resolvingSymlinksInPath()
        let candidate = canonicalRoot.appendingPathComponent(relativePath).standardizedFileURL
        let resolvedParent = candidate.deletingLastPathComponent().resolvingSymlinksInPath()
        let resolved = resolvedParent.appendingPathComponent(candidate.lastPathComponent)
        let rootPrefix = canonicalRoot.path.hasSuffix("/") ? canonicalRoot.path : canonicalRoot.path + "/"
        guard resolved.path.hasPrefix(rootPrefix) else {
            throw .pathOutsideRoot(relativePath)
        }
        return resolved
    }
}
