import BasaltCore
import Foundation
import Testing

@Suite("Monograph 10 Chapter 1 self_evolution spec and value core (#1829)")
struct W43Monograph10SelfEvolutionTests {
    @Test("ComposeSelfEvolutionSpec encodes and decodes all snake_case CodingKeys cleanly")
    func specCodableSnakeCaseRoundTrip() throws {
        let json = """
            {
              "strategy": "metaskill_evolve",
              "max_weight_delta_norm": 0.1,
              "alternating_harness_weight_ratio": 0.6,
              "archive_max_lineages": 32,
              "visit_cooling_exponent": 1.25,
              "canonicalize_skill_dag": true,
              "max_rounds": 10
            }
            """
        let decoded = try JSONDecoder().decode(ComposeSelfEvolutionSpec.self, from: Data(json.utf8))
        #expect(decoded.strategy == "metaskill_evolve")
        #expect(decoded.maxWeightDeltaNorm == 0.1)
        #expect(decoded.alternatingHarnessWeightRatio == 0.6)
        #expect(decoded.archiveMaxLineages == 32)
        #expect(decoded.visitCoolingExponent == 1.25)
        #expect(decoded.canonicalizeSkillDag == true)
        #expect(decoded.maxRounds == 10)
        #expect(decoded.issues.isEmpty)

        let encoded = try JSONEncoder().encode(decoded)
        let rawObject = try JSONSerialization.jsonObject(with: encoded)
        let rawMap = try #require(rawObject as? [String: Any])
        #expect(rawMap["max_weight_delta_norm"] != nil)
        #expect(rawMap["alternating_harness_weight_ratio"] != nil)
        #expect(rawMap["archive_max_lineages"] != nil)
        #expect(rawMap["visit_cooling_exponent"] != nil)
        #expect(rawMap["canonicalize_skill_dag"] != nil)
        #expect(rawMap["max_rounds"] != nil)
        let roundTripped = try JSONDecoder().decode(ComposeSelfEvolutionSpec.self, from: encoded)
        #expect(roundTripped == decoded)

        let minimal = try JSONDecoder().decode(ComposeSelfEvolutionSpec.self, from: Data(#"{"strategy":"dgm"}"#.utf8))
        #expect(minimal == ComposeSelfEvolutionSpec(strategy: "dgm"))
        #expect(minimal.issues.isEmpty)
    }

    @Test("All five Monograph 10 Chapter 1 strategies validate cleanly at boundary values", arguments: [
        "selfwrite", "sia", "dgm", "metaskill_evolve", "r2_flow",
    ])
    func allFiveStrategiesValidateAtBoundaries(strategy: String) {
        var spec = ComposeSelfEvolutionSpec(strategy: strategy, maxRounds: 1)
        spec.maxWeightDeltaNorm = 0.10
        spec.alternatingHarnessWeightRatio = 1.0
        spec.archiveMaxLineages = 1
        spec.visitCoolingExponent = 0.0
        spec.canonicalizeSkillDag = false
        #expect(spec.issues.isEmpty)
    }

    @Test("ComposeSelfEvolutionSpec flags invalid strategy, out-of-range fields, NaN and Infinity")
    func specRejectsInvalidAndNonFiniteBounds() {
        var outOfRange = ComposeSelfEvolutionSpec(strategy: "unknown_rsi", maxRounds: 0)
        outOfRange.maxWeightDeltaNorm = 0.0
        outOfRange.alternatingHarnessWeightRatio = 0.0
        outOfRange.archiveMaxLineages = 0
        outOfRange.visitCoolingExponent = -0.01
        let paths = Set(outOfRange.issues.map(\.path))
        #expect(paths == Set([
            "self_evolution.strategy",
            "self_evolution.max_weight_delta_norm",
            "self_evolution.alternating_harness_weight_ratio",
            "self_evolution.archive_max_lineages",
            "self_evolution.visit_cooling_exponent",
            "self_evolution.max_rounds",
        ]))

        var nonFinite = ComposeSelfEvolutionSpec(strategy: "selfwrite", maxRounds: 4)
        nonFinite.maxWeightDeltaNorm = .nan
        nonFinite.alternatingHarnessWeightRatio = .infinity
        nonFinite.visitCoolingExponent = -.infinity
        let nonFinitePaths = Set(nonFinite.issues.map(\.path))
        #expect(nonFinitePaths == Set([
            "self_evolution.max_weight_delta_norm",
            "self_evolution.alternating_harness_weight_ratio",
            "self_evolution.visit_cooling_exponent",
        ]))

        var ratioTooHigh = ComposeSelfEvolutionSpec(strategy: "sia")
        ratioTooHigh.alternatingHarnessWeightRatio = 1.01
        #expect(ratioTooHigh.issues.map(\.path) == ["self_evolution.alternating_harness_weight_ratio"])
    }

    @Test("SELFWRITE applies bounded weight edit directly within cap and clips Frobenius norm with rollback receipt above cap")
    func selfWriteAppliesAndClipsFrobeniusNorm() throws {
        let within = ComposeSelfEvolutionCore.applyBoundedSelfWrite(
            weights: [3.0, 4.0],
            proposedDelta: [0.3, 0.4],
            maxNorm: 1.0
        )
        #expect(within.rolledBack == false)
        #expect(within.wasClipped == false)
        #expect(within.rollbackReceipt == nil)
        #expect(abs(within.scaleFactor - 1.0) < 1e-12)
        #expect(abs(within.appliedNorm - 0.5) < 1e-12)
        #expect(abs(within.relativeNorm - 0.1) < 1e-12)
        try #require(within.weights.count == 2)
        #expect(abs(within.weights[0] - 3.3) < 1e-12)
        #expect(abs(within.weights[1] - 4.4) < 1e-12)

        let clipped = ComposeSelfEvolutionCore.applyBoundedSelfWrite(
            weights: [1.0, 0.0],
            proposedDelta: [3.0, 4.0],
            maxNorm: 1.0
        )
        #expect(clipped.rolledBack == false)
        #expect(clipped.wasClipped == true)
        #expect(abs(clipped.proposedNorm - 5.0) < 1e-12)
        #expect(abs(clipped.appliedNorm - 1.0) < 1e-12)
        #expect(abs(clipped.scaleFactor - 0.2) < 1e-12)
        try #require(clipped.appliedDelta.count == 2)
        #expect(abs(clipped.appliedDelta[0] - 0.6) < 1e-12)
        #expect(abs(clipped.appliedDelta[1] - 0.8) < 1e-12)
        #expect(abs(clipped.weights[0] - 1.6) < 1e-12)
        #expect(abs(clipped.weights[1] - 0.8) < 1e-12)

        let receipt = try #require(clipped.rollbackReceipt)
        #expect(receipt.reason == .normExceededClipped)
        #expect(receipt.originalWeights == [1.0, 0.0])
        #expect(receipt.wasReverted == false)
        #expect(receipt.proposedNorm == 5.0)
        #expect(receipt.maxNorm == 1.0)
    }

    @Test("SELFWRITE emits hard rollback receipts on non-finite values, shape mismatch, invalid bound and addition overflow")
    func selfWriteRollsBackOnInvalidOrNonFiniteInputs() throws {
        let nanDelta = ComposeSelfEvolutionCore.applyBoundedSelfWrite(
            weights: [2.0, -1.0],
            proposedDelta: [.nan, 0.1],
            maxNorm: 1.0
        )
        #expect(nanDelta.rolledBack == true)
        #expect(nanDelta.weights == [2.0, -1.0])
        #expect(nanDelta.appliedDelta == [0.0, 0.0])
        #expect(nanDelta.scaleFactor == 0.0)
        let nanReceipt = try #require(nanDelta.rollbackReceipt)
        #expect(nanReceipt.reason == .nonFiniteInput)
        #expect(nanReceipt.wasReverted == true)
        #expect(nanReceipt.proposedNorm == nil)
        let encodedReceipt = try JSONEncoder().encode(nanReceipt)
        let decodedReceipt = try JSONDecoder().decode(SelfWriteRollbackReceipt.self, from: encodedReceipt)
        #expect(decodedReceipt == nanReceipt)

        let mismatch = ComposeSelfEvolutionCore.applyBoundedSelfWrite(weights: [1.0, 2.0], proposedDelta: [0.1], maxNorm: 1.0)
        #expect(mismatch.rolledBack == true)
        #expect(mismatch.rollbackReceipt?.reason == .shapeMismatch)

        let badCap = ComposeSelfEvolutionCore.applyBoundedSelfWrite(weights: [1.0], proposedDelta: [0.1], maxNorm: 0.0)
        #expect(badCap.rolledBack == true)
        #expect(badCap.rollbackReceipt?.reason == .invalidNormBound)

        let overflow = ComposeSelfEvolutionCore.applyBoundedSelfWrite(
            weights: [Double.greatestFiniteMagnitude],
            proposedDelta: [Double.greatestFiniteMagnitude],
            maxNorm: Double.greatestFiniteMagnitude
        )
        #expect(overflow.rolledBack == true)
        #expect(overflow.rollbackReceipt?.reason == .nonFiniteOutput)

        let scaledStable = ComposeSelfEvolutionCore.applyBoundedSelfWrite(
            weights: [1e200, 0.0],
            proposedDelta: [3e200, 4e200],
            maxNorm: 1e200
        )
        #expect(scaledStable.rolledBack == false)
        #expect(scaledStable.wasClipped == true)
        #expect(abs(scaledStable.appliedNorm / 1e200 - 1.0) < 1e-12)

        let emptyUpdate = ComposeSelfEvolutionCore.applyBoundedSelfWrite(weights: [], proposedDelta: [], maxNorm: 0.1)
        #expect(emptyUpdate.rolledBack == false)
        #expect(emptyUpdate.appliedNorm == 0.0)
    }
}

extension W43Monograph10SelfEvolutionTests {
    @Test("SIA cycle planner alternates harness and weightsAndHarness according to ratio and handles edge ratios")
    func siaCycleScheduleRespectsRatio() {
        let halfSchedule = (0 ..< 6).map { ComposeSelfEvolutionCore.planSIACycle(round: $0, ratio: 0.5) }
        #expect(halfSchedule == [
            .harness, .weightsAndHarness, .harness, .weightsAndHarness, .harness, .weightsAndHarness,
        ])

        let harnessOnly = (0 ..< 5).map { ComposeSelfEvolutionCore.planSIACycle(round: $0, ratio: 1.0) }
        #expect(harnessOnly == Array(repeating: .harness, count: 5))

        let threeQuarters = (0 ..< 12).map { ComposeSelfEvolutionCore.planSIACycle(round: $0, ratio: 0.75) }
        #expect(threeQuarters.first == .harness)
        #expect(threeQuarters.filter { $0 == .harness }.count == 9)
        #expect(threeQuarters.filter { $0 == .weightsAndHarness }.count == 3)

        let quarter = (0 ..< 12).map { ComposeSelfEvolutionCore.planSIACycle(round: $0, ratio: 0.25) }
        #expect(quarter.first == .harness)
        #expect(quarter.filter { $0 == .harness }.count == 3)
        #expect(quarter.filter { $0 == .weightsAndHarness }.count == 9)

        #expect(ComposeSelfEvolutionCore.planSIACycle(round: 0, ratio: 0.0) == .weightsAndHarness)
        #expect(ComposeSelfEvolutionCore.planSIACycle(round: 0, ratio: .nan) == .weightsAndHarness)
        #expect(ComposeSelfEvolutionCore.planSIACycle(round: -4, ratio: 0.5) == .harness)
    }

    @Test("DGM archive parent selection rejects unverified lineages, favors score and diversity, and preserves stepping stones")
    func dgmSelectionWeightsAndSampling() throws {
        let unverifiedOnly = [
            DGMLineage(id: "broken", empiricalScore: 0.99, childrenCount: 0, verified: false),
            DGMLineage(id: "nan-score", empiricalScore: .nan, childrenCount: 0, verified: true),
        ]
        #expect(ComposeSelfEvolutionCore.selectDGMArchiveParent(archive: [], seed: 1) == nil)
        #expect(ComposeSelfEvolutionCore.selectDGMArchiveParent(archive: unverifiedOnly, seed: 1) == nil)

        let archive = [
            DGMLineage(id: "unverified-top", empiricalScore: 0.99, childrenCount: 0, verified: false),
            DGMLineage(id: "leader-fresh", empiricalScore: 0.85, childrenCount: 0, verified: true, novelFeatures: 0.5),
            DGMLineage(id: "leader-crowded", empiricalScore: 0.85, childrenCount: 8, verified: true, novelFeatures: 0.0),
            DGMLineage(id: "stepping-stone", empiricalScore: 0.25, childrenCount: 0, verified: true, novelFeatures: 0.2),
        ]
        let weights = ComposeSelfEvolutionCore.dgmSelectionWeights(archive: archive)
        #expect(weights[0] == 0.0)
        #expect(weights[1] > weights[2])
        #expect(weights[1] > weights[3])
        #expect(weights[3] > 0.0)
        #expect(abs(weights.reduce(0.0, +) - 1.0) < 1e-12)

        let firstDraw = try #require(ComposeSelfEvolutionCore.selectDGMArchiveParent(archive: archive, seed: 42))
        let repeatDraw = try #require(ComposeSelfEvolutionCore.selectDGMArchiveParent(archive: archive, seed: 42))
        #expect(firstDraw == repeatDraw)

        var counts: [String: Int] = [:]
        for seed in UInt64(0) ..< 512 {
            let picked = try #require(ComposeSelfEvolutionCore.selectDGMArchiveParent(archive: archive, seed: seed))
            counts[picked.id, default: 0] += 1
        }
        #expect(counts["unverified-top", default: 0] == 0)
        #expect(counts["leader-fresh", default: 0] > counts["leader-crowded", default: 0])
        #expect(counts["stepping-stone", default: 0] > 0)
    }

    @Test("MetaSkill-Evolve branch selection computes exact visit-cooled score with deterministic tie-breaking")
    func metaSkillVisitCooledSelection() throws {
        let branches = [
            MetaSkillBranch(id: "exploited", meanReward: 0.90, visits: 3),
            MetaSkillBranch(id: "fresh", meanReward: 0.50, visits: 0),
            MetaSkillBranch(id: "invalid", meanReward: .nan, visits: 0),
        ]
        let exploitedScore = try #require(
            ComposeSelfEvolutionCore.metaSkillBranchScore(branches[0], coolingExponent: 1.0)
        )
        let sqrtCooled = try #require(
            ComposeSelfEvolutionCore.metaSkillBranchScore(branches[0], coolingExponent: 0.5)
        )
        #expect(abs(exploitedScore - 0.225) < 1e-12)
        #expect(abs(sqrtCooled - 0.45) < 1e-12)
        #expect(ComposeSelfEvolutionCore.metaSkillBranchScore(branches[2], coolingExponent: 1.0) == nil)

        #expect(ComposeSelfEvolutionCore.selectMetaSkillBranch(branches: branches, coolingExponent: 1.0) == 1)
        #expect(ComposeSelfEvolutionCore.selectMetaSkillBranch(branches: branches, coolingExponent: 0.0) == 0)
        #expect(ComposeSelfEvolutionCore.selectMetaSkillBranch(branches: [], coolingExponent: 1.0) == nil)
        #expect(ComposeSelfEvolutionCore.selectMetaSkillBranch(branches: branches, coolingExponent: -0.5) == nil)
        #expect(ComposeSelfEvolutionCore.selectMetaSkillBranch(branches: branches, coolingExponent: .nan) == nil)

        let tieByVisits = [
            MetaSkillBranch(id: "visited", meanReward: 0.80, visits: 1),
            MetaSkillBranch(id: "unvisited", meanReward: 0.40, visits: 0),
        ]
        #expect(ComposeSelfEvolutionCore.selectMetaSkillBranch(branches: tieByVisits, coolingExponent: 1.0) == 1)

        let exactTie = [
            MetaSkillBranch(id: "first", meanReward: 0.60, visits: 2),
            MetaSkillBranch(id: "second", meanReward: 0.60, visits: 2),
        ]
        #expect(ComposeSelfEvolutionCore.selectMetaSkillBranch(branches: exactTie, coolingExponent: 1.0) == 0)
    }

    @Test("R2 Flow canonicalizes order-invariant commuting tool chains while preserving non-commuting dependencies")
    func r2FlowDAGCanonicalization() {
        let barrierPairs = [("read", "lint"), ("format", "typecheck")]
        let chainA = ["lint", "read", "compile", "typecheck", "format"]
        let chainB = ["read", "lint", "compile", "format", "typecheck"]
        let canonicalA = ComposeSelfEvolutionCore.canonicalizeR2FlowDAG(steps: chainA, commutingPairs: barrierPairs)
        let canonicalB = ComposeSelfEvolutionCore.canonicalizeR2FlowDAG(steps: chainB, commutingPairs: barrierPairs)
        #expect(canonicalA == ["lint", "read", "compile", "format", "typecheck"])
        #expect(canonicalA == canonicalB)
        #expect(ComposeSelfEvolutionCore.canonicalizeR2FlowDAG(steps: canonicalA, commutingPairs: barrierPairs) == canonicalA)

        let partialPairs = [("a", "b"), ("b", "c")]
        let perm1 = ComposeSelfEvolutionCore.canonicalizeR2FlowDAG(steps: ["a", "c", "b"], commutingPairs: partialPairs)
        let perm2 = ComposeSelfEvolutionCore.canonicalizeR2FlowDAG(steps: ["b", "a", "c"], commutingPairs: partialPairs)
        let perm3 = ComposeSelfEvolutionCore.canonicalizeR2FlowDAG(steps: ["a", "b", "c"], commutingPairs: partialPairs)
        #expect(perm1 == ["a", "b", "c"])
        #expect(perm1 == perm2)
        #expect(perm2 == perm3)

        let reversedDependent = ComposeSelfEvolutionCore.canonicalizeR2FlowDAG(steps: ["c", "a", "b"], commutingPairs: partialPairs)
        let reversedEquivalent = ComposeSelfEvolutionCore.canonicalizeR2FlowDAG(steps: ["c", "b", "a"], commutingPairs: partialPairs)
        #expect(reversedDependent == ["b", "c", "a"])
        #expect(reversedDependent == reversedEquivalent)
        #expect(reversedDependent != perm1)

        let repeated1 = ComposeSelfEvolutionCore.canonicalizeR2FlowDAG(steps: ["b", "a", "b"], commutingPairs: [("a", "b"), ("b", "b")])
        let repeated2 = ComposeSelfEvolutionCore.canonicalizeR2FlowDAG(steps: ["b", "b", "a"], commutingPairs: [("a", "b")])
        #expect(repeated1 == ["a", "b", "b"])
        #expect(repeated1 == repeated2)
        #expect(ComposeSelfEvolutionCore.canonicalizeR2FlowDAG(steps: ["only"], commutingPairs: [("a", "b")]) == ["only"])
        #expect(ComposeSelfEvolutionCore.canonicalizeR2FlowDAG(steps: ["z", "a"], commutingPairs: []) == ["z", "a"])
    }

    @Test("Stochastic role entropy check distinguishes empty, collapsed, organized and unstructured MAS regimes")
    func stochasticRoleEntropyCheck() {
        let empty = ComposeSelfEvolutionCore.evaluateStochasticRoleEntropy(roleAssignments: [])
        #expect(empty.regime == .empty)
        #expect(empty.passesInformationCondition == false)

        let monopoly = ComposeSelfEvolutionCore.evaluateStochasticRoleEntropy(roleAssignments: ["coder", "coder", "coder"])
        #expect(monopoly.regime == .collapsed)
        #expect(monopoly.entropyBits == 0.0)
        #expect(monopoly.normalizedEntropy == 0.0)
        #expect(monopoly.passesInformationCondition == false)

        let uniform = ComposeSelfEvolutionCore.evaluateStochasticRoleEntropy(roleAssignments: ["a", "b", "c", "d"])
        #expect(uniform.regime == .unstructured)
        #expect(abs(uniform.entropyBits - 2.0) < 1e-12)
        #expect(abs(uniform.normalizedEntropy - 1.0) < 1e-12)
        #expect(uniform.passesInformationCondition == false)

        let organized = ComposeSelfEvolutionCore.evaluateStochasticRoleEntropy(
            roleAssignments: ["planner", "coder", "coder", "coder", "coder", "verifier", "verifier"]
        )
        let expectedBits = -(1.0 / 7.0 * Foundation.log2(1.0 / 7.0) + 4.0 / 7.0 * Foundation.log2(4.0 / 7.0) + 2.0 / 7.0 * Foundation.log2(2.0 / 7.0))
        #expect(organized.regime == .organized)
        #expect(organized.distinctRoles == 3)
        #expect(abs(organized.entropyBits - expectedBits) < 1e-12)
        #expect(organized.passesInformationCondition == true)

        let skewed = Array(repeating: "coder", count: 99) + ["verifier"]
        let collapsedSkew = ComposeSelfEvolutionCore.evaluateStochasticRoleEntropy(roleAssignments: skewed)
        #expect(collapsedSkew.regime == .collapsed)
        #expect(collapsedSkew.passesInformationCondition == false)

        let badBounds = ComposeSelfEvolutionCore.evaluateStochasticRoleEntropy(
            roleAssignments: ["planner", "coder", "coder"],
            minNormalizedEntropy: 0.9,
            maxNormalizedEntropy: 0.2
        )
        #expect(badBounds.passesInformationCondition == false)
    }
}
