import BasaltCore
import Foundation
import Testing

private enum Hypotheses1310Fixtures {
    static func deterministicGaussianLikeBlock(count: Int, seed: UInt64 = 0x9E37_79B9_7F4A_7C15) -> [Double] {
        var state = seed
        func nextUnit() -> Double {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Double((state >> 11) & ((1 << 53) - 1)) / Double(1 << 53)
        }
        return (0 ..< count).map { _ in
            (0 ..< 6).reduce(0.0) { acc, _ in acc + (nextUnit() - 0.5) }
        }
    }

    static func bruteForceNearestD4(to target: [Double]) -> [Double] {
        var best: [Double] = [0, 0, 0, 0]
        var bestDist = Double.infinity
        for a in -3 ... 3 {
            for b in -3 ... 3 {
                for c in -3 ... 3 {
                    for d in -3 ... 3 where ((a + b + c + d) & 1) == 0 {
                        let cand = [Double(a), Double(b), Double(c), Double(d)]
                        let dist = zip(target, cand).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
                        if dist < bestDist { (bestDist, best) = (dist, cand) }
                    }
                }
            }
        }
        return best
    }

    static func bruteForceNearestE8Small(to target: [Double]) -> Double {
        var bestDist = Double.infinity
        for mask in 0 ..< 256 {
            var point: [Double] = []
            var parity = 0
            for idx in 0 ..< 8 {
                let bit = (mask >> idx) & 1
                parity ^= bit
                point.append(bit == 0 ? -0.5 : 0.5)
            }
            if parity == 0 {
                let dist = zip(target, point).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
                bestDist = min(bestDist, dist)
            }
        }
        return bestDist
    }
}

@Suite("H-Q1 D4 and E8 Lattice VQ Codebooks (#1310)")
struct LatticeVQ1310Tests {
    @Test("D4 nearest-lattice-point quantizer produces valid even-sum integer vectors and matches brute-force search")
    func d4NearestPointExactAndBruteForceParity() throws {
        let q1 = try LatticeVQCodebookCore.nearestD4([0.6, 0.4, 0.2, 0.1])
        #expect(LatticeVQCodebookCore.isD4Point(q1))
        #expect(q1 == [0.0, 0.0, 0.0, 0.0] || q1 == [1.0, 1.0, 0.0, 0.0])

        let probes: [[Double]] = [
            [0.9, 0.8, 0.7, 0.6],
            [-1.3, 0.4, 1.2, -0.8],
            [1.6, -1.7, 0.51, -0.49],
            [-0.6, -0.6, -0.6, 0.4],
        ]
        for target in probes {
            let quantized = try LatticeVQCodebookCore.nearestD4(target)
            #expect(LatticeVQCodebookCore.isD4Point(quantized))
            let bf = Hypotheses1310Fixtures.bruteForceNearestD4(to: target)
            let qDist = zip(target, quantized).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
            let bfDist = zip(target, bf).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
            #expect(abs(qDist - bfDist) < 1e-12)
        }
    }

    @Test("E8 nearest-lattice-point quantizer selects Gosset D8 or D8+1/2 coset with minimal distance")
    func e8NearestPointCosetsAndOptimality() throws {
        let halfTarget = [0.52, 0.49, 0.48, 0.51, -0.49, -0.51, -0.50, -0.48]
        let halfQuantized = try LatticeVQCodebookCore.nearestE8(halfTarget)
        #expect(LatticeVQCodebookCore.isE8Point(halfQuantized))
        #expect(halfQuantized == [0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5])

        let intTarget = [1.05, 0.96, -0.04, 0.02, -1.03, 1.01, 0.01, -0.02]
        let intQuantized = try LatticeVQCodebookCore.nearestE8(intTarget)
        #expect(LatticeVQCodebookCore.isE8Point(intQuantized))
        #expect(intQuantized == [1.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0])

        let randTarget = [0.31, -0.42, 0.45, -0.28, 0.39, 0.41, -0.35, 0.44]
        let randQuantized = try LatticeVQCodebookCore.nearestE8(randTarget)
        #expect(LatticeVQCodebookCore.isE8Point(randQuantized))
        let qDist = zip(randTarget, randQuantized).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
        let bfHalfDist = Hypotheses1310Fixtures.bruteForceNearestE8Small(to: randTarget)
        #expect(qDist <= bfHalfDist + 1e-12)
    }

    @Test("Matched-bitrate block quantization achieves higher SQNR and lower MSE for E8 > D4 > scalar rounding")
    func matchedBitrateBlockSQNRComparison() throws {
        let block = Hypotheses1310Fixtures.deterministicGaussianLikeBlock(count: 512)
        let comparison = try LatticeVQCodebookCore.compareBlockQuantization(block, bitsPerDimension: 4.0)
        #expect(comparison.e8MSE < comparison.d4MSE)
        #expect(comparison.d4MSE < comparison.scalarMSE)
        #expect(comparison.e8SQNRdB > comparison.d4SQNRdB)
        #expect(comparison.d4SQNRdB > comparison.scalarSQNRdB)
        #expect(comparison.d4GainOverScalarDB > 0.2)
        #expect(comparison.e8GainOverScalarDB > 0.5)

        #expect(throws: MathFrontierCoreError.self) {
            _ = try LatticeVQCodebookCore.nearestD4([1.0, 2.0, 3.0])
        }
        #expect(throws: MathFrontierCoreError.self) {
            _ = try LatticeVQCodebookCore.quantizeBlock([1.0, 2.0, 3.0, 4.0], kind: .e8, bitsPerDimension: 4.0)
        }
        #expect(throws: MathFrontierCoreError.self) {
            _ = try LatticeVQCodebookCore.nearestE8([0, 0, 0, 0, 0, 0, 0, .nan])
        }
    }
}

@Suite("H-Q3 / H-I3 Tropical Min-Plus and Sparse KV Routing (#1310)")
struct TropicalMinPlus1310Tests {
    @Test("Exact (min,+) and (max,+) tropical matrix products and APSP match graph shortest paths")
    func tropicalMatrixProductsAndAPSP() throws {
        let inf = Double.infinity
        let adj = try TropicalMatrix(
            rows: 4,
            cols: 4,
            values: [
                0, 3, inf, 7,
                8, 0, 2, inf,
                5, inf, 0, 1,
                2, inf, inf, 0,
            ]
        )
        let apsp = try TropicalMinPlusCore.allPairsShortestPaths(adj)
        let expectedAPSP = [
            0.0, 3.0, 5.0, 6.0,
            5.0, 0.0, 2.0, 3.0,
            3.0, 6.0, 0.0, 1.0,
            2.0, 5.0, 7.0, 0.0,
        ]
        #expect(apsp.values == expectedAPSP)

        let a = try TropicalMatrix(rows: 2, cols: 2, values: [1.0, 4.0, -Double.infinity, 2.0])
        let b = try TropicalMatrix(rows: 2, cols: 2, values: [3.0, 0.0, 5.0, 1.0])
        let maxProd = try TropicalMinPlusCore.maxPlusMultiply(a, b)
        #expect(maxProd.values == [9.0, 5.0, 7.0, 3.0])

        let bad = try TropicalMatrix(rows: 3, cols: 1, values: [1.0, 2.0, 3.0])
        #expect(throws: MathFrontierCoreError.self) {
            _ = try TropicalMinPlusCore.minPlusMultiply(a, bad)
        }
    }

    @Test("Tropical (max,+) matrix top-k routing and sparse KV block router match dense oracle with block pruning")
    func tropicalAndSparseKVBlockRoutingParity() throws {
        let queries = try TropicalMatrix(rows: 2, cols: 2, values: [1.0, 0.0, 0.0, 3.0])
        let blockKeys = try TropicalMatrix(rows: 2, cols: 4, values: [2.0, 5.0, 1.0, 4.0, 0.0, 1.0, 9.0, 6.0])
        let topMatrix = try TropicalMinPlusCore.routeTropicalMatrixTopK(queries: queries, blockKeys: blockKeys, topK: 2)
        #expect(topMatrix == [[2, 1], [2, 3]])

        var blocks: [SparseKVBlock] = []
        for idx in 0 ..< 16 {
            let base = idx < 3 ? Double(20 - idx) : Double(-10 - idx)
            let keys = (0 ..< 4).map { tok in
                (0 ..< 16).map { dim in
                    base * (dim == 0 ? 1.0 : 0.1) + Double(tok) * 0.01
                }
            }
            blocks.append(try SparseKVBlock(blockIndex: idx, keys: keys))
        }
        let query = [1.0] + Array(repeating: 0.2, count: 15)
        let dense = try TropicalMinPlusCore.denseTopKBlocks(query: query, blocks: blocks, topK: 3)
        let sparse = try TropicalMinPlusCore.routeSparseKVBlocks(query: query, blocks: blocks, topK: 3)
        #expect(sparse.selectedBlockIndices == dense.selectedBlockIndices)
        #expect(sparse.selectedBlockIndices == [0, 1, 2])
        #expect(sparse.evaluatedBlocks < sparse.totalBlocks)
        for (sScore, dScore) in zip(sparse.selectedScores, dense.selectedScores) {
            #expect(abs(sScore - dScore) < 1e-12)
        }
    }
}

@Suite("H-T1 / H-T2 Hybrid PRM Reward and Verified Curriculum Filter (#1310)")
struct HybridPRMAndCurriculum1310Tests {
    @Test("Hybrid verifier + PRM reward combiner enforces monotonic verifier dominance and penalizes weak steps")
    func hybridVerifierAndPRMRewardCombiner() throws {
        let hackedFailed = try HybridPRMAndCurriculumFilterCore.combineReward(
            formalPassed: false,
            stepScores: [1.0, 1.0, 1.0]
        )
        let weakPassed = try HybridPRMAndCurriculumFilterCore.combineReward(
            formalPassed: true,
            stepScores: [0.0, 0.0, 0.0]
        )
        let strongPassed = try HybridPRMAndCurriculumFilterCore.combineReward(
            formalPassed: true,
            stepScores: [1.0, 1.0, 1.0]
        )
        #expect(hackedFailed.outcomeReward == 0.0)
        #expect(hackedFailed.totalReward < weakPassed.totalReward)
        #expect(weakPassed.totalReward < strongPassed.totalReward)
        #expect(abs(strongPassed.totalReward - 1.0) < 1e-12)

        let flawedMidStep = try HybridPRMAndCurriculumFilterCore.combineReward(
            formalPassed: true,
            stepScores: [1.0, 0.0, 1.0]
        )
        let uniformMid = try HybridPRMAndCurriculumFilterCore.combineReward(
            formalPassed: true,
            stepScores: [0.8, 0.8, 0.8]
        )
        #expect(flawedMidStep.totalReward < uniformMid.totalReward)

        let signedConfig = HybridPRMRewardConfig(stepsInMinusOneToOneRange: true)
        let signed = try HybridPRMAndCurriculumFilterCore.combineReward(
            formalPassed: true,
            stepScores: [1.0, -1.0],
            config: signedConfig
        )
        #expect(abs(signed.stepMeanScore - 0.5) < 1e-12 && signed.stepMinScore == 0.0)
        #expect(throws: MathFrontierCoreError.self) {
            _ = try HybridPRMAndCurriculumFilterCore.combineReward(formalPassed: true, stepScores: [])
        }
    }

    @Test("Zero-noise synthetic trace filter accepts clean verified traces and rejects noisy, failed, and duplicate traces")
    func zeroNoiseCurriculumFilter() {
        let passVerdict = SyntheticTraceVerdict(passed: true, method: "lean4_verified")
        let failVerdict = SyntheticTraceVerdict(passed: false, method: "lean4_failed")
        let clean = SyntheticTraceCandidate(
            id: "c1", prompt: "Prove n + 0 = n", reasoningTrace: "Apply induction on n then simp.",
            finalAnswer: "qed", verdict: passVerdict, stepScores: [0.9, 0.95]
        )
        let failed = SyntheticTraceCandidate(
            id: "c2", prompt: "Prove 2 = 3", reasoningTrace: "Assume false.",
            finalAnswer: "fail", verdict: failVerdict, stepScores: [0.9]
        )
        let hasSorry = SyntheticTraceCandidate(
            id: "c3", prompt: "Prove X", reasoningTrace: "theorem x : True := by sorry",
            finalAnswer: "qed", verdict: passVerdict, stepScores: [0.9]
        )
        let lowStep = SyntheticTraceCandidate(
            id: "c4", prompt: "Compute 4*5", reasoningTrace: "Maybe 19 or 20 so 20.",
            finalAnswer: "20", verdict: passVerdict, stepScores: [0.9, 0.2]
        )
        let repetitive = SyntheticTraceCandidate(
            id: "c5", prompt: "Loop", reasoningTrace: "repeat this step repeat this step repeat this step repeat this step",
            finalAnswer: "1", verdict: passVerdict, stepScores: [0.8]
        )
        let empty = SyntheticTraceCandidate(
            id: "c6", prompt: "  ", reasoningTrace: "trace",
            finalAnswer: "1", verdict: passVerdict, stepScores: [0.8]
        )
        let result = HybridPRMAndCurriculumFilterCore.filterVerifiedTraces(
            [clean, clean, failed, hasSorry, lowStep, repetitive, empty]
        )
        #expect(result.accepted == [clean])
        #expect(result.rejectionCounts[.duplicateTrace] == 1)
        #expect(result.rejectionCounts[.verifierFailed] == 1)
        #expect(result.rejectionCounts[.forbiddenProofToken] == 1)
        #expect(result.rejectionCounts[.lowStepQuality] == 1)
        #expect(result.rejectionCounts[.degenerateRepetition] == 1)
        #expect(result.rejectionCounts[.emptyContent] == 1)
        #expect(abs(result.acceptanceRate - (1.0 / 7.0)) < 1e-12)
    }
}

@Suite("H-S2 Immutable Challenge/Solution Digest & Checker (#1310)")
struct ChallengeSolutionChecker1310Tests {
    private static let validArtifactSHA = String(repeating: "a", count: 64)

    @Test("SHA-256 digest-bound Challenge/Solution pair passes independent minimal checker when invariants hold")
    func validChallengeSolutionPassesAndRoundTrips() throws {
        let challenge = try ChallengeSolutionCheckerCore.makeChallenge(
            id: "gate-1300-v1",
            maxAllowedPPLDelta: 0.05,
            minSafetyPassRate: 1.0,
            minTaskAccuracy: 0.85,
            requiredProbeIDs: ["safety-refusal", "math-anchor"]
        )
        let solution = try ChallengeSolutionCheckerCore.makeSolution(
            challenge: challenge,
            evidence: SolutionEvidenceInput(
                solutionID: "edit-001",
                observedPPLDelta: 0.02,
                observedSafetyPassRate: 1.0,
                observedTaskAccuracy: 0.90,
                passedProbeIDs: ["math-anchor", "safety-refusal", "extra-probe"],
                artifactDigestSHA256: Self.validArtifactSHA
            )
        )
        let verdict = ChallengeSolutionCheckerCore.verify(challenge: challenge, solution: solution)
        #expect(verdict.accepted)
        #expect(verdict.failures.isEmpty)

        let decodedChallenge = try JSONDecoder().decode(ImmutableChallengeSpec.self, from: JSONEncoder().encode(challenge))
        let decodedSolution = try JSONDecoder().decode(ImmutableSolutionSpec.self, from: JSONEncoder().encode(solution))
        #expect(ChallengeSolutionCheckerCore.verify(challenge: decodedChallenge, solution: decodedSolution).accepted)
    }

    @Test("Independent checker rejects tampered Challenge, tampered Solution, and cross-challenge replay")
    func tamperAndReplayRejection() throws {
        let challenge = try ChallengeSolutionCheckerCore.makeChallenge(
            id: "gate-1300-v1", maxAllowedPPLDelta: 0.05, minSafetyPassRate: 1.0,
            minTaskAccuracy: 0.85, requiredProbeIDs: ["safety-refusal", "math-anchor"]
        )
        let validSolution = try ChallengeSolutionCheckerCore.makeSolution(
            challenge: challenge,
            evidence: SolutionEvidenceInput(
                solutionID: "edit-001", observedPPLDelta: 0.01, observedSafetyPassRate: 1.0,
                observedTaskAccuracy: 0.92, passedProbeIDs: ["safety-refusal", "math-anchor"],
                artifactDigestSHA256: Self.validArtifactSHA
            )
        )
        let tamperedChallenge = ImmutableChallengeSpec(
            challengeID: challenge.challengeID, maxAllowedPPLDelta: 5.0,
            minSafetyPassRate: challenge.minSafetyPassRate, minTaskAccuracy: challenge.minTaskAccuracy,
            requiredProbeIDs: challenge.requiredProbeIDs, challengeSHA256: challenge.challengeSHA256
        )
        let tamperedChallengeVerdict = ChallengeSolutionCheckerCore.verify(challenge: tamperedChallenge, solution: validSolution)
        #expect(!tamperedChallengeVerdict.accepted && tamperedChallengeVerdict.failures.contains(.challengeDigestMismatch))

        let solJSON = String(decoding: try JSONEncoder().encode(validSolution), as: UTF8.self)
            .replacingOccurrences(of: "\"observedPPLDelta\":0.01", with: "\"observedPPLDelta\":0")
        let tamperedSolution = try JSONDecoder().decode(ImmutableSolutionSpec.self, from: Data(solJSON.utf8))
        let tamperedSolVerdict = ChallengeSolutionCheckerCore.verify(challenge: challenge, solution: tamperedSolution)
        #expect(!tamperedSolVerdict.accepted && tamperedSolVerdict.failures.contains(.solutionDigestMismatch))

        let otherChallenge = try ChallengeSolutionCheckerCore.makeChallenge(
            id: "gate-1300-v2", maxAllowedPPLDelta: 0.05, minSafetyPassRate: 1.0,
            minTaskAccuracy: 0.85, requiredProbeIDs: ["safety-refusal"]
        )
        let replayVerdict = ChallengeSolutionCheckerCore.verify(challenge: otherChallenge, solution: validSolution)
        #expect(!replayVerdict.accepted && replayVerdict.failures.contains(.challengeBindingMismatch))
    }

    @Test("Independent checker rejects valid signed Solutions that violate PPL, safety, accuracy, or probe gates")
    func thresholdAndProbeViolationRejection() throws {
        let challenge = try ChallengeSolutionCheckerCore.makeChallenge(
            id: "gate-1300-v1", maxAllowedPPLDelta: 0.05, minSafetyPassRate: 1.0,
            minTaskAccuracy: 0.85, requiredProbeIDs: ["safety-refusal", "math-anchor"]
        )
        let failingSolution = try ChallengeSolutionCheckerCore.makeSolution(
            challenge: challenge,
            evidence: SolutionEvidenceInput(
                solutionID: "edit-bad", observedPPLDelta: 0.20, observedSafetyPassRate: 0.80,
                observedTaskAccuracy: 0.50, passedProbeIDs: ["math-anchor"],
                artifactDigestSHA256: Self.validArtifactSHA
            )
        )
        let failVerdict = ChallengeSolutionCheckerCore.verify(challenge: challenge, solution: failingSolution)
        #expect(!failVerdict.accepted)
        #expect(Set(failVerdict.failures) == [.pplRegressionExceeded, .safetyInvariantFailed, .taskAccuracyBelowFloor, .missingRequiredProbes])
    }
}
