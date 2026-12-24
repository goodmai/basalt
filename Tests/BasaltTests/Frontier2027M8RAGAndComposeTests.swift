import BasaltCore
import Foundation
import MLX
import Testing
@testable import BasaltInference

private func makeChunk(_ id: String, text: String = "chunk") -> RAGDocumentChunk {
    RAGDocumentChunk(id: id, documentID: "doc-\(id)", text: text, offsetStart: 0, offsetEnd: text.count)
}

private func makeLeanSubmission(
    stepID: String,
    proofBytes: String,
    deps: [String] = [],
    toolchain: String = AmnesicLeanOrchestratorCore.pinnedLeanToolchainVersion,
    accepted: Bool = true,
    tokenCost: Int = 10
) -> AmnesicLeanProofSubmission {
    let proofSHA = AmnesicLeanOrchestratorCore.computeProofSHA256(proofBytes: proofBytes)
    let receiptSHA = AmnesicLeanOrchestratorCore.computeReceiptDigestSHA256(
        stepID: stepID,
        dependencyIDs: deps,
        leanToolchainVersion: toolchain,
        proofSHA256: proofSHA,
        verifierAccepted: accepted,
        tokenCost: tokenCost
    )
    let receipt = AmnesicLeanVerificationReceipt(
        stepID: stepID,
        leanToolchainVersion: toolchain,
        proofSHA256: proofSHA,
        receiptDigestSHA256: receiptSHA,
        verifierAccepted: accepted,
        tokenCost: tokenCost
    )
    return AmnesicLeanProofSubmission(
        stepID: stepID,
        dependencyIDs: deps,
        leanToolchainVersion: toolchain,
        proofBytes: proofBytes,
        claimedProofSHA256: proofSHA,
        receipt: receipt
    )
}

@Suite("Frontier 2027 M8 ThreadAtlas IMPRINT SPAR Tests")
struct Frontier2027M8KnowledgeMemoryTests {
    @Test("ThreadAtlas hard-rejects nil, NaN, infinity, and below-threshold nodes even when linked to 0.99")
    func threadAtlasRejectsUnrankedAndNonFiniteNodes() throws {
        let nodes = [
            ThreadAtlasNode(chunk: makeChunk("anchor"), sourceDocID: "src-a", parentIDs: [], directQuerySim: 0.99),
            ThreadAtlasNode(chunk: makeChunk("nil-node"), sourceDocID: "src-b", parentIDs: ["anchor"], directQuerySim: nil),
            ThreadAtlasNode(chunk: makeChunk("nan-node"), sourceDocID: "src-c", parentIDs: ["anchor"], directQuerySim: .nan),
            ThreadAtlasNode(chunk: makeChunk("inf-node"), sourceDocID: "src-d", parentIDs: ["anchor"], directQuerySim: .infinity),
            ThreadAtlasNode(chunk: makeChunk("neg-inf-node"), sourceDocID: "src-e", parentIDs: ["anchor"], directQuerySim: -.infinity),
            ThreadAtlasNode(chunk: makeChunk("low-node"), sourceDocID: "src-f", parentIDs: ["anchor"], directQuerySim: 0.54),
            ThreadAtlasNode(chunk: makeChunk("edge-node"), sourceDocID: "src-g", parentIDs: ["anchor"], directQuerySim: 0.55),
        ]
        let hits = try ThreadAtlasGraphCore.retrieveAudited(nodes: nodes)
        #expect(hits.map(\.chunk.id) == ["anchor", "edge-node"])
        #expect(hits[1].lineageIDs == ["anchor"])
    }

    @Test("ThreadAtlas rejects self-loop, 2-cycle, and 3-cycle graphs while accepting diamond DAG with deduplicated lineage")
    func threadAtlasCyclesAndDiamondDAG() throws {
        let selfLoop = [ThreadAtlasNode(chunk: makeChunk("a"), sourceDocID: "d1", parentIDs: ["a"], directQuerySim: 0.9)]
        #expect(throws: KnowledgeMemoryError.cycleDetected("a")) {
            _ = try ThreadAtlasGraphCore.validateDAG(selfLoop)
        }

        let twoCycle = [
            ThreadAtlasNode(chunk: makeChunk("a"), sourceDocID: "d1", parentIDs: ["b"], directQuerySim: 0.9),
            ThreadAtlasNode(chunk: makeChunk("b"), sourceDocID: "d2", parentIDs: ["a"], directQuerySim: 0.9),
        ]
        #expect(throws: KnowledgeMemoryError.self) {
            _ = try ThreadAtlasGraphCore.validateDAG(twoCycle)
        }

        let threeCycle = [
            ThreadAtlasNode(chunk: makeChunk("a"), sourceDocID: "d1", parentIDs: ["b"], directQuerySim: 0.9),
            ThreadAtlasNode(chunk: makeChunk("b"), sourceDocID: "d2", parentIDs: ["c"], directQuerySim: 0.9),
            ThreadAtlasNode(chunk: makeChunk("c"), sourceDocID: "d3", parentIDs: ["a"], directQuerySim: 0.9),
        ]
        #expect(throws: KnowledgeMemoryError.self) {
            _ = try ThreadAtlasGraphCore.validateDAG(threeCycle)
        }

        let diamond = [
            ThreadAtlasNode(chunk: makeChunk("d"), sourceDocID: "sd", parentIDs: ["b", "c"], directQuerySim: 0.95),
            ThreadAtlasNode(chunk: makeChunk("b"), sourceDocID: "sb", parentIDs: ["a"], directQuerySim: 0.9),
            ThreadAtlasNode(chunk: makeChunk("c"), sourceDocID: "sc", parentIDs: ["a"], directQuerySim: 0.9),
            ThreadAtlasNode(chunk: makeChunk("a"), sourceDocID: "sa", parentIDs: [], directQuerySim: 0.8),
        ]
        let hits = try ThreadAtlasGraphCore.retrieveAudited(nodes: diamond)
        let tip = try #require(hits.first(where: { $0.chunk.id == "d" }))
        #expect(tip.lineageIDs == ["a", "b", "c"])
    }

    @Test("ThreadAtlas enforces dangling parent, duplicate ID, control-char sourceDocID, node/depth caps, and deterministic tie-break")
    func threadAtlasStructuralGuardsAndTieBreak() throws {
        let dangling = [ThreadAtlasNode(chunk: makeChunk("a"), sourceDocID: "s1", parentIDs: ["missing"], directQuerySim: 0.9)]
        #expect(throws: KnowledgeMemoryError.danglingParent(nodeID: "a", parentID: "missing")) {
            _ = try ThreadAtlasGraphCore.validateDAG(dangling)
        }

        let dupes = [
            ThreadAtlasNode(chunk: makeChunk("a"), sourceDocID: "s1", directQuerySim: 0.9),
            ThreadAtlasNode(chunk: makeChunk("a"), sourceDocID: "s2", directQuerySim: 0.9),
        ]
        #expect(throws: KnowledgeMemoryError.duplicateNodeID("a")) {
            _ = try ThreadAtlasGraphCore.validateDAG(dupes)
        }

        let badSource = [ThreadAtlasNode(chunk: makeChunk("a"), sourceDocID: "doc\0bad", directQuerySim: 0.9)]
        #expect(throws: KnowledgeMemoryError.self) {
            _ = try ThreadAtlasGraphCore.validateDAG(badSource)
        }

        let blankSource = [ThreadAtlasNode(chunk: makeChunk("a"), sourceDocID: "   ", directQuerySim: 0.9)]
        #expect(throws: KnowledgeMemoryError.self) {
            _ = try ThreadAtlasGraphCore.validateDAG(blankSource)
        }

        let chain = [
            ThreadAtlasNode(chunk: makeChunk("n0"), sourceDocID: "s0", directQuerySim: 0.9),
            ThreadAtlasNode(chunk: makeChunk("n1"), sourceDocID: "s1", parentIDs: ["n0"], directQuerySim: 0.9),
            ThreadAtlasNode(chunk: makeChunk("n2"), sourceDocID: "s2", parentIDs: ["n1"], directQuerySim: 0.9),
        ]
        #expect(throws: KnowledgeMemoryError.nodeLimitExceeded(limit: 2)) {
            _ = try ThreadAtlasGraphCore.validateDAG(chain, config: ThreadAtlasConfig(maxNodes: 2))
        }
        #expect(throws: KnowledgeMemoryError.depthLimitExceeded(nodeID: "n2", limit: 1)) {
            _ = try ThreadAtlasGraphCore.validateDAG(chain, config: ThreadAtlasConfig(maxDepth: 1))
        }

        let tied = [
            ThreadAtlasNode(chunk: makeChunk("z"), sourceDocID: "sz", directQuerySim: 0.8),
            ThreadAtlasNode(chunk: makeChunk("a"), sourceDocID: "sa", directQuerySim: 0.8),
        ]
        let hits = try ThreadAtlasGraphCore.retrieveAudited(nodes: tied)
        #expect(hits.map(\.chunk.id) == ["a", "z"])
    }

    @Test("ThreadAtlas decay validates bounds and handles huge ageHours finitely")
    func threadAtlasDecayValidation() throws {
        #expect(throws: KnowledgeMemoryError.self) {
            _ = try ThreadAtlasGraphCore.decayedWeight(confidence: 0.8, ageHours: -0.1, halfLifeHours: 10.0)
        }
        #expect(throws: KnowledgeMemoryError.self) {
            _ = try ThreadAtlasGraphCore.decayedWeight(confidence: 0.8, ageHours: 1.0, halfLifeHours: 0.0)
        }
        #expect(throws: KnowledgeMemoryError.self) {
            _ = try ThreadAtlasGraphCore.decayedWeight(confidence: 0.8, ageHours: 1.0, halfLifeHours: .nan)
        }
        #expect(throws: KnowledgeMemoryError.self) {
            _ = try ThreadAtlasGraphCore.decayedWeight(confidence: 1.2, ageHours: 1.0, halfLifeHours: 10.0)
        }
        let hugeAge = try ThreadAtlasGraphCore.decayedWeight(confidence: 1.0, ageHours: 1e9, halfLifeHours: 1.0)
        #expect(hugeAge.isFinite && hugeAge == 0.0)
        let exactHalf = try ThreadAtlasGraphCore.decayedWeight(confidence: 0.8, ageHours: 10.0, halfLifeHours: 10.0)
        #expect(abs(exactHalf - 0.4) < 1e-12)
    }

    @Test("IMPRINT fuses normalized lexical terms, optional cosine, temporal decay, and deterministic tie-break")
    func imprintMemoryRetrieval() throws {
        let records = [
            IMPRINTSessionRecord(id: "s-b", summaryText: "Metal kernel roofline audit", ageHours: 0.0, salience: 1.0, cosineSimilarity: nil),
            IMPRINTSessionRecord(id: "s-a", summaryText: "Metal kernel roofline audit", ageHours: 0.0, salience: 1.0, cosineSimilarity: nil),
            IMPRINTSessionRecord(id: "s-old", summaryText: "Metal kernel roofline audit", ageHours: 144.0, salience: 1.0, cosineSimilarity: nil),
            IMPRINTSessionRecord(id: "s-cos", summaryText: "unrelated note", ageHours: 0.0, salience: 1.0, cosineSimilarity: 0.95),
        ]
        let hits = try IMPRINTMemoryCore.retrieve(
            query: "metal kernel",
            records: records,
            config: IMPRINTConfig(halfLifeHours: 72.0, lexicalWeight: 0.4, cosineWeight: 0.6, minScore: 0.0, topK: 3)
        )
        #expect(hits.count == 3)
        #expect(hits[0].id == "s-a")
        #expect(hits[1].id == "s-b")
        #expect(hits[2].id == "s-cos")

        let nanRecord = [IMPRINTSessionRecord(id: "bad", summaryText: "ok", cosineSimilarity: .nan)]
        #expect(throws: KnowledgeMemoryError.nonFiniteValue("cosineSimilarity")) {
            _ = try IMPRINTMemoryCore.retrieve(query: "ok", records: nanRecord)
        }
        for outOfRange in [1000.0, -1.5] {
            let bad = [IMPRINTSessionRecord(id: "oob", summaryText: "ok", cosineSimilarity: outOfRange)]
            #expect(throws: KnowledgeMemoryError.invalidInput("cosineSimilarity must be within [-1, 1]")) {
                _ = try IMPRINTMemoryCore.retrieve(query: "ok", records: bad)
            }
        }
        let tolRecords = [
            IMPRINTSessionRecord(id: "hi", summaryText: "unrelated", cosineSimilarity: 1.0 + 1e-7),
            IMPRINTSessionRecord(id: "lo", summaryText: "unrelated", cosineSimilarity: -1.0 - 1e-7),
        ]
        let clamped = try IMPRINTMemoryCore.retrieve(
            query: "other", records: tolRecords, config: IMPRINTConfig(lexicalWeight: 0.0, cosineWeight: 1.0, minScore: -2.0, topK: 2)
        )
        #expect(clamped.count == 2 && clamped[0].score == 1.0 && clamped[1].score == -1.0)
    }

    @Test(
        "SPAR fails closed across invalid entropy, elapsed time, in-flight state, cooldown, and turn caps",
        arguments: [
            (Double.nan, 0, false, 10.0, false, "suppressed"),
            (Double.infinity, 0, false, 10.0, false, "suppressed"),
            (-0.1, 0, false, 10.0, false, "suppressed"),
            (0.95, 0, false, -1.0, false, "suppressed"),
            (0.95, 0, false, Double.nan, false, "suppressed"),
            (0.95, 0, true, 10.0, false, "wait"),
            (0.95, 0, false, 2.0, false, "wait"),
            (0.95, 2, false, 10.0, false, "suppressed"),
            (0.5, 0, false, 10.0, false, "wait"),
            (0.85, 1, false, 5.0, true, "trigger"),
        ]
    )
    func sparFailClosedMatrix(
        entropy: Double,
        issued: Int,
        inFlight: Bool,
        elapsed: Double,
        shouldTrigger: Bool,
        expectedKind: String
    ) {
        let state = SPARState(turnQueriesIssued: issued, queryInFlight: inFlight, secondsSinceLastQuery: elapsed)
        let config = SPARConfig(entropyThreshold: 0.7, cooldownSeconds: 5.0, maxQueriesPerTurn: 2)
        let decision = SPARProactiveCore.decide(entropy: entropy, state: state, config: config)
        switch decision.action {
        case .triggerQuery:
            #expect(shouldTrigger && expectedKind == "trigger")
            #expect(decision.nextState.turnQueriesIssued == issued + 1)
            #expect(decision.nextState.queryInFlight)
            #expect(decision.nextState.secondsSinceLastQuery == 0.0)
        case .wait:
            #expect(!shouldTrigger && expectedKind == "wait")
            #expect(decision.nextState.turnQueriesIssued == state.turnQueriesIssued)
            #expect(decision.nextState.queryInFlight == state.queryInFlight)
            #expect(decision.nextState.secondsSinceLastQuery.bitPattern == state.secondsSinceLastQuery.bitPattern)
        case .suppressed:
            #expect(!shouldTrigger && expectedKind == "suppressed")
            #expect(decision.nextState.turnQueriesIssued == state.turnQueriesIssued)
            #expect(decision.nextState.queryInFlight == state.queryInFlight)
            #expect(decision.nextState.secondsSinceLastQuery.bitPattern == state.secondsSinceLastQuery.bitPattern)
        }
    }
}

@Suite("Frontier 2027 M8 Route-Teams OT, Amnesic Lean 4, Failure, and MA-SPL Tests")
struct Frontier2027M8ComposeAndLeanTests {
    @Test("Route-Teams solves rectangular 3x5 OT with all-negative costs and rejects bad marginals or non-convergence")
    func routeTeamsRectangularSinkhorn() throws {
        let costs: [[Double]] = [
            [-10.0, -5.0, -1.0, -2.0, -8.0],
            [-2.0, -9.0, -8.0, -1.0, -3.0],
            [-4.0, -2.0, -7.0, -10.0, -6.0],
        ]
        let rowM = [0.4, 0.35, 0.25]
        let colM = [0.2, 0.2, 0.2, 0.2, 0.2]
        let plan = try RouteTeamsOTCore.solveRectangularSinkhorn(
            costMatrix: costs,
            rowMarginals: rowM,
            colMarginals: colM,
            config: RouteTeamsSinkhornConfig(epsilon: 0.1, maxIterations: 1000, tolerance: 1e-7)
        )
        #expect(plan.matrix.count == 3 && plan.matrix[0].count == 5)
        for i in 0 ..< 3 {
            let rSum = plan.matrix[i].reduce(0.0, +)
            #expect(abs(rSum - rowM[i]) < 1e-6)
        }
        for j in 0 ..< 5 {
            var cSum = 0.0
            for i in 0 ..< 3 { cSum += plan.matrix[i][j] }
            #expect(abs(cSum - colM[j]) < 1e-6)
        }

        #expect(throws: MultiAgentRoutingError.self) {
            _ = try RouteTeamsOTCore.solveRectangularSinkhorn(
                costMatrix: costs,
                rowMarginals: [0.0, 0.5, 0.5],
                colMarginals: colM
            )
        }
        #expect(throws: MultiAgentRoutingError.self) {
            _ = try RouteTeamsOTCore.solveRectangularSinkhorn(
                costMatrix: costs,
                rowMarginals: [0.5, 0.5, 0.5],
                colMarginals: colM
            )
        }
        #expect(throws: MultiAgentRoutingError.self) {
            _ = try RouteTeamsOTCore.solveRectangularSinkhorn(
                costMatrix: costs,
                rowMarginals: rowM,
                colMarginals: colM,
                config: RouteTeamsSinkhornConfig(epsilon: 0.01, maxIterations: 1, tolerance: 1e-12)
            )
        }
    }

    @Test("Route-Teams scoreTeam returns zero diversityBonus for solo team and guards zero-norm embeddings")
    func routeTeamsScoreTeamEdgeCases() throws {
        let solo = [RouteTeamsAgentProfile(id: "a1", capabilityScore: 0.8, embedding: [1.0, 0.0])]
        let soloScore = try RouteTeamsOTCore.scoreTeam(members: solo, diversityWeight: 0.5)
        #expect(soloScore.diversityBonus == 0.0)
        #expect(soloScore.totalScore == 0.8)

        let zeroPair = [
            RouteTeamsAgentProfile(id: "z1", capabilityScore: 0.6, embedding: [0.0, 0.0]),
            RouteTeamsAgentProfile(id: "z2", capabilityScore: 0.8, embedding: [1.0, 0.0]),
        ]
        let zeroScore = try RouteTeamsOTCore.scoreTeam(members: zeroPair, diversityWeight: 0.5)
        #expect(zeroScore.diversityBonus == 0.0 && zeroScore.totalScore.isFinite)

        let ortho = [
            RouteTeamsAgentProfile(id: "o1", capabilityScore: 0.5, embedding: [1.0, 0.0]),
            RouteTeamsAgentProfile(id: "o2", capabilityScore: 0.5, embedding: [0.0, 1.0]),
        ]
        let orthoScore = try RouteTeamsOTCore.scoreTeam(members: ortho, diversityWeight: 0.4)
        #expect(abs(orthoScore.diversityBonus - 0.4) < 1e-12)
        #expect(abs(orthoScore.totalScore - 0.9) < 1e-12)
    }

    @Test("Amnesic Lean verifies canonical digests, toolchain pinning, dependencies, duplicates, and Int.max token overflow")
    func amnesicLeanSecurityGuards() throws {
        #expect(
            AmnesicLeanOrchestratorCore.canonicalFrame(["a|b", "c"])
                != AmnesicLeanOrchestratorCore.canonicalFrame(["a", "b|c"])
        )

        var state = AmnesicLeanState(maxTotalTokens: Int.max)
        let s1 = makeLeanSubmission(stepID: "lemma-1", proofBytes: "theorem t1 : True := trivial", tokenCost: Int.max - 5)
        state = try AmnesicLeanOrchestratorCore.apply(state: state, submission: s1)
        #expect(state.verifiedStepDigests.count == 1)
        #expect(state.verifiedStepDigests["lemma-1"] == s1.receipt.receiptDigestSHA256)

        let s2 = makeLeanSubmission(stepID: "lemma-2", proofBytes: "theorem t2 : True := trivial", deps: ["lemma-1"], tokenCost: 5)
        state = try AmnesicLeanOrchestratorCore.apply(state: state, submission: s2)
        #expect(state.totalTokensUsed == Int.max)

        let overflowStep = makeLeanSubmission(stepID: "lemma-3", proofBytes: "theorem t3 : True := trivial", tokenCost: 1)
        #expect(throws: MultiAgentRoutingError.tokenBudgetOverflow) {
            _ = try AmnesicLeanOrchestratorCore.apply(state: state, submission: overflowStep)
        }

        let fresh = AmnesicLeanState(maxTotalTokens: 100)
        let tamperedProof = AmnesicLeanProofSubmission(
            stepID: s1.stepID,
            dependencyIDs: [],
            leanToolchainVersion: s1.leanToolchainVersion,
            proofBytes: "tampered",
            claimedProofSHA256: s1.claimedProofSHA256,
            receipt: s1.receipt
        )
        #expect(throws: MultiAgentRoutingError.self) {
            _ = try AmnesicLeanOrchestratorCore.apply(state: fresh, submission: tamperedProof)
        }

        let upperReceipt = AmnesicLeanVerificationReceipt(
            stepID: s1.receipt.stepID,
            leanToolchainVersion: s1.receipt.leanToolchainVersion,
            proofSHA256: s1.receipt.proofSHA256.uppercased(),
            receiptDigestSHA256: s1.receipt.receiptDigestSHA256,
            verifierAccepted: true,
            tokenCost: 1
        )
        let upperSub = AmnesicLeanProofSubmission(
            stepID: s1.stepID,
            leanToolchainVersion: s1.leanToolchainVersion,
            proofBytes: s1.proofBytes,
            claimedProofSHA256: s1.claimedProofSHA256.uppercased(),
            receipt: upperReceipt
        )
        #expect(throws: MultiAgentRoutingError.self) {
            _ = try AmnesicLeanOrchestratorCore.apply(state: fresh, submission: upperSub)
        }

        let wrongToolchain = makeLeanSubmission(stepID: "bad-tc", proofBytes: "trivial", toolchain: "4.36.0")
        #expect(throws: MultiAgentRoutingError.invalidToolchainVersion(expected: "4.37.0", actual: "4.36.0")) {
            _ = try AmnesicLeanOrchestratorCore.apply(state: fresh, submission: wrongToolchain)
        }

        let dangling = makeLeanSubmission(stepID: "orphan", proofBytes: "trivial", deps: ["missing-dep"])
        #expect(throws: MultiAgentRoutingError.danglingDependency(stepID: "orphan", dependencyID: "missing-dep")) {
            _ = try AmnesicLeanOrchestratorCore.apply(state: fresh, submission: dangling)
        }

        let rejected = makeLeanSubmission(stepID: "rej", proofBytes: "trivial", accepted: false)
        #expect(throws: MultiAgentRoutingError.proofRejected(stepID: "rej")) {
            _ = try AmnesicLeanOrchestratorCore.apply(state: fresh, submission: rejected)
        }
    }

    @Test("Silent and gray failure classification and compounding probability handle p=0 and invalid inputs")
    func silentAndGrayFailures() throws {
        let healthy = SilentAndGrayFailureCore.classify(
            StepOutcomeObservation(status: .ok, outputText: "{\"ok\":true}", expectsJSON: true)
        )
        #expect(healthy.classification == .healthy)

        let empty = SilentAndGrayFailureCore.classify(StepOutcomeObservation(status: .ok, outputText: "   "))
        #expect(empty.classification == .silentFailure && empty.reasons.contains("empty_output"))

        let badJSON = SilentAndGrayFailureCore.classify(StepOutcomeObservation(status: .ok, outputText: "{bad", expectsJSON: true))
        #expect(badJSON.classification == .silentFailure && badJSON.reasons.contains("invalid_json"))

        let badProv = SilentAndGrayFailureCore.classify(StepOutcomeObservation(status: .ok, outputText: "ok", provenanceVerified: false))
        #expect(badProv.classification == .silentFailure && badProv.reasons.contains("unverified_provenance"))

        let repaired = SilentAndGrayFailureCore.classify(
            StepOutcomeObservation(status: .ok, outputText: "ok", toolAudit: ToolCallAudit(repairs: 1, rejections: 0))
        )
        #expect(repaired.classification == .silentFailure && repaired.reasons.contains("tool_call_repairs_or_rejections"))

        let lengthStop = SilentAndGrayFailureCore.classify(
            StepOutcomeObservation(status: .ok, outputText: "partial", finishReason: "length")
        )
        #expect(lengthStop.classification == .silentFailure && lengthStop.reasons.contains("length_stop"))

        let explicit = SilentAndGrayFailureCore.classify(StepOutcomeObservation(status: .timeout, outputText: ""))
        #expect(explicit.classification == .explicitFailure)

        let zeroProb = try SilentAndGrayFailureCore.compoundingGrayFailure(stepSuccessProbabilities: [0.9, 0.0, 0.8])
        #expect(zeroProb == 1.0)
        let threeStep = try SilentAndGrayFailureCore.compoundingGrayFailure(stepSuccessProbabilities: [0.9, 0.9, 0.9])
        #expect(abs(threeStep - 0.271) < 1e-12)

        #expect(throws: MultiAgentRoutingError.self) {
            _ = try SilentAndGrayFailureCore.compoundingGrayFailure(stepSuccessProbabilities: [0.9, .nan])
        }
        #expect(throws: MultiAgentRoutingError.self) {
            _ = try SilentAndGrayFailureCore.compoundingGrayFailure(stepSuccessProbabilities: [0.0, 1.2])
        }
    }

    @Test("MA-SPL rejects bad patch hashes and failed checks while tie-breaking deterministically on id")
    func masplLocalizerFailClosed() throws {
        let validHash = String(repeating: "a", count: 64)
        let upperHash = String(repeating: "A", count: 64)
        let candidates = [
            MASPLCandidate(id: "bad-hash", patchSHA256: upperHash, localizationScore: 0.99, staticChecksPassed: true, securityChecksPassed: true),
            MASPLCandidate(id: "bad-static", patchSHA256: validHash, localizationScore: 0.99, staticChecksPassed: false, securityChecksPassed: true),
            MASPLCandidate(id: "bad-sec", patchSHA256: validHash, localizationScore: 0.99, staticChecksPassed: true, securityChecksPassed: false),
            MASPLCandidate(id: "p-b", patchSHA256: validHash, localizationScore: 0.8, staticChecksPassed: true, securityChecksPassed: true),
            MASPLCandidate(id: "p-a", patchSHA256: validHash, localizationScore: 0.8, staticChecksPassed: true, securityChecksPassed: true),
        ]
        let ranked = try MASPLLocalizerCore.rankAdmitted(candidates)
        #expect(ranked.map(\.id) == ["p-a", "p-b"])

        #expect(throws: MultiAgentRoutingError.self) {
            _ = try MASPLLocalizerCore.admit(candidates[0])
        }
        #expect(throws: MultiAgentRoutingError.self) {
            _ = try MASPLLocalizerCore.admit(candidates[1])
        }
        #expect(throws: MultiAgentRoutingError.self) {
            _ = try MASPLLocalizerCore.admit(candidates[2])
        }
    }
}

@Suite("Frontier 2027 M8 RAG and Compose MLX Parity Tests", .serialized)
struct Frontier2027M8RAGAndComposeMLXTests {
    @Test("ThreadAtlasRAGMLX and IMPRINTMemoryMLX match CPU cosine similarity within 1e-5 and handle zero rows finitely")
    func ragAndImprintMLXParity() throws {
        let queryHost: [Float] = [1.0, 2.0, 3.0, -1.0]
        let matrixHost: [Float] = [
            1.0, 2.0, 3.0, -1.0,
            0.0, 0.0, 0.0, 0.0,
            -1.0, -2.0, -3.0, 1.0,
            2.0, -1.0, 0.5, 1.5,
        ]
        let query = MLXArray(queryHost, [4])
        let embeddings = MLXArray(matrixHost, [4, 4])
        let atlasScores = try ThreadAtlasRAGMLX.cosineSimilarities(query: query, nodeEmbeddings: embeddings)
        let imprintScores = try IMPRINTMemoryMLX.cosineSimilarities(query: query, sessionEmbeddings: embeddings)
        #expect(atlasScores.count == 4)
        #expect(imprintScores == atlasScores)
        #expect(atlasScores[1] == 0.0 && atlasScores[1].isFinite)

        let queryDouble = queryHost.map(Double.init)
        for row in 0 ..< 4 {
            let vec = Array(matrixHost[(row * 4) ..< ((row + 1) * 4)]).map(Double.init)
            let ref = try #require(FrontierVectorMath.safeCosine(queryDouble, vec))
            #expect(abs(Double(atlasScores[row]) - ref.similarity) <= 1e-5)
        }

        let nodes = [
            ThreadAtlasNode(chunk: makeChunk("match"), sourceDocID: "d0"),
            ThreadAtlasNode(chunk: makeChunk("zero"), sourceDocID: "d1"),
            ThreadAtlasNode(chunk: makeChunk("opp"), sourceDocID: "d2"),
            ThreadAtlasNode(chunk: makeChunk("other"), sourceDocID: "d3"),
        ]
        let hits = try ThreadAtlasRAGMLX.retrieveAudited(query: query, nodeEmbeddings: embeddings, nodes: nodes)
        #expect(hits.map(\.chunk.id) == ["match"])

        let records = [
            IMPRINTSessionRecord(id: "r0", summaryText: "alpha beta"),
            IMPRINTSessionRecord(id: "r1", summaryText: "zero"),
            IMPRINTSessionRecord(id: "r2", summaryText: "opposite"),
            IMPRINTSessionRecord(id: "r3", summaryText: "other"),
        ]
        let imprintHits = try IMPRINTMemoryMLX.retrieve(
            query: "alpha",
            queryEmbedding: query,
            sessionEmbeddings: embeddings,
            records: records,
            config: IMPRINTConfig(minScore: 0.1, topK: 2)
        )
        #expect(imprintHits.first?.id == "r0")
    }

    @Test("RouteTeamsOTMLX matches CPU cosine/L2 cost matrices, diversity Gram, and rectangular Sinkhorn routing")
    func routeTeamsMLXParity() throws {
        let agentsHost: [Float] = [
            1.0, 0.0,
            0.0, 1.0,
            0.0, 0.0,
        ]
        let tasksHost: [Float] = [
            1.0, 0.0,
            0.0, 1.0,
            1.0, 1.0,
            -1.0, 0.0,
            0.0, -1.0,
        ]
        let agents = MLXArray(agentsHost, [3, 2])
        let tasks = MLXArray(tasksHost, [5, 2])
        let cosCosts = try RouteTeamsOTMLX.computeCostMatrix(agentEmbeddings: agents, taskEmbeddings: tasks, metric: .cosineDistance)
        #expect(abs(cosCosts[0][0] - 0.0) <= 1e-5)
        #expect(abs(cosCosts[0][1] - 1.0) <= 1e-5)
        #expect(abs(cosCosts[0][3] - 2.0) <= 1e-5)
        #expect(abs(cosCosts[2][0] - 1.0) <= 1e-5)

        let l2Costs = try RouteTeamsOTMLX.computeCostMatrix(agentEmbeddings: agents, taskEmbeddings: tasks, metric: .l2Distance)
        #expect(abs(l2Costs[0][0] - 0.0) <= 1e-5)
        #expect(abs(l2Costs[0][1] - 2.0.squareRoot()) <= 1e-5)

        let gram = try RouteTeamsOTMLX.computeDiversityGram(agentEmbeddings: agents)
        #expect(abs(gram[0][0] - 1.0) <= 1e-5)
        #expect(abs(gram[0][1] - 0.0) <= 1e-5)
        #expect(abs(gram[2][2] - 0.0) <= 1e-5)

        let plan = try RouteTeamsOTMLX.route(
            agentEmbeddings: agents,
            taskEmbeddings: tasks,
            rowMarginals: [0.4, 0.4, 0.2],
            colMarginals: [0.2, 0.2, 0.2, 0.2, 0.2]
        )
        #expect(plan.matrix.count == 3 && plan.matrix[0].count == 5)
        #expect(plan.residual <= 1e-7)
    }
}
