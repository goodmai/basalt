import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("W56OpenFrontier10KTests", .serialized)
struct W56OpenFrontier10KTests {
    @Test("Generated DAG is acyclic with canonical topological order, unique keys, and exact modular resolution")
    func dagAcyclicityTopologicalOrderAndExactResolution() throws {
        let config = OpenFrontierDAGProbeConfig(
            targetTokenCount: 512, depth: 3, branchingFactor: 2, distractorRatio: 0.60, seed: 42
        )
        let artifact = try OpenFrontierDAGGenerator.generate(config: config)
        let expectedNodeCount = config.depth * config.branchingFactor + 1
        #expect(artifact.nodes.count == expectedNodeCount)
        #expect(artifact.topologicalOrder.count == expectedNodeCount)
        #expect(artifact.rootVerificationKeys.count == config.branchingFactor)
        #expect(artifact.leafVerificationKeys.count == 1)
        #expect(artifact.allVerificationKeys.count == expectedNodeCount)
        #expect(artifact.provenanceDigestSHA256.count == 64)
        #expect(artifact.promptSHA256.count == 64)

        var nodeByID: [String: OpenFrontierDAGResolvedNode] = [:]
        var positionByID: [String: Int] = [:]
        for node in artifact.nodes { nodeByID[node.id] = node }
        for (idx, id) in artifact.topologicalOrder.enumerated() { positionByID[id] = idx }

        let modulus = OpenFrontierDAGProbeConfig.resolutionModulus
        for node in artifact.nodes {
            let nodePos = try #require(positionByID[node.id])
            if node.isRoot {
                #expect(node.depth == 0)
                #expect(node.resolvedNumeric == node.localOffset)
            } else {
                var sum = 0
                for depID in node.dependencies {
                    let depNode = try #require(nodeByID[depID])
                    let depPos = try #require(positionByID[depID])
                    #expect(depNode.depth < node.depth)
                    #expect(depPos < nodePos)
                    sum = (sum + depNode.resolvedNumeric) % modulus
                }
                #expect(node.resolvedNumeric == ((sum + node.localOffset) % modulus) + 1)
            }
            #expect(artifact.allVerificationKeys[node.id] == node.resolvedValue)
        }

        let validator = OpenFrontierDAGValidator(minPromptTokens: 256, maxPromptTokens: 68_186)
        let validated = try validator.validate(artifact.asValidatorProbe())
        #expect(validated.topologicalOrder == artifact.topologicalOrder)
    }

    @Test("DAG generation is deterministic across seeds including zero and UInt64.max without wrapping traps")
    func determinismAcrossSeedBoundaries() throws {
        let seeds: [UInt64] = [0, 1, 42, UInt64.max &- 1, UInt64.max]
        var digests: Set<String> = []
        for seed in seeds {
            let config = OpenFrontierDAGProbeConfig(
                targetTokenCount: 384, depth: 4, branchingFactor: 2, distractorRatio: 0.70, seed: seed
            )
            let first = try OpenFrontierDAGGenerator.generate(config: config)
            let second = try OpenFrontierDAGGenerator.generate(config: config)
            let metadata = try OpenFrontierDAGGenerator.generateMetadata(config: config)
            #expect(first == second)
            #expect(first.metadata == metadata)
            #expect(first.tokenCount == 384)
            digests.insert(first.provenanceDigestSHA256)
        }
        #expect(digests.count == seeds.count)
    }

    @Test("Exact target token-budget sizing holds from 256 through 46,774 and 68,186 without excessive allocation")
    func exactTokenBudgetSizingAcrossOpenFrontierSpan() throws {
        for target in [256, 46_774, 57_289, 68_186] {
            let config = OpenFrontierDAGProbeConfig(
                targetTokenCount: target, depth: 4, branchingFactor: 3, distractorRatio: 0.75, seed: UInt64(target)
            )
            let budget = try OpenFrontierDAGGenerator.estimateBudget(config: config)
            #expect(budget.targetTokenCount == target)
            #expect(budget.totalAllocatedTokens == target)
            #expect(budget.withinOpenFrontierSpan == (target >= 46_774))
            let metadata = try OpenFrontierDAGGenerator.generateMetadata(config: config)
            #expect(metadata.budget == budget)
            #expect(metadata.provenanceDigestSHA256.count == 64)
        }

        for fullTarget in [256, 46_774, 68_186] {
            let config = OpenFrontierDAGProbeConfig(
                targetTokenCount: fullTarget, depth: 3, branchingFactor: 2,
                distractorRatio: 0.75, seed: UInt64(fullTarget) &+ 7
            )
            let artifact = try OpenFrontierDAGGenerator.generate(config: config)
            #expect(artifact.tokenCount == fullTarget)
            #expect(OpenFrontierDAGGenerator.countTokens(artifact.prompt) == fullTarget)
            #expect(artifact.prompt.utf8.count < 2_000_000)
            if fullTarget >= 46_774 {
                let validated = try OpenFrontierDAGValidator().validate(artifact.asValidatorProbe())
                #expect(validated.promptTokenCount == fullTarget)
            }
        }
    }
}

extension W56OpenFrontier10KTests {
    @Test("DAG verifier scores exact matches, depth-stratified recall, hallucination penalties, and cycle penalties")
    func dagVerifierScoringAndPenalties() throws {
        let config = OpenFrontierDAGProbeConfig(targetTokenCount: 512, depth: 3, branchingFactor: 2, seed: 99)
        let artifact = try OpenFrontierDAGGenerator.generate(config: config)
        let exactText = artifact.nodes.map { "\($0.id) = \($0.resolvedValue)" }.joined(separator: "\n")
        let perfect = try OpenFrontierDAGVerifier.verify(artifact: artifact, outputText: exactText)
        #expect(perfect.passed && perfect.sinkExactMatch)
        #expect(perfect.scores.exactMatchCount == artifact.nodes.count && perfect.exactMatchRate == 1.0)
        #expect(perfect.scores.rootExactMatchRate == 1.0 && perfect.scores.leafExactMatchRate == 1.0 && perfect.compositeScore == 1.0)
        #expect(perfect.hallucinatedKeyCount == 0 && perfect.cycleViolationCount == 0)
        #expect(perfect.depthRecall.count == 4 && perfect.depthRecall.allSatisfy { $0.recall == 1.0 })

        let jsonText = String(decoding: try JSONEncoder().encode(artifact.allVerificationKeys), as: UTF8.self)
        let fromJSON = try OpenFrontierDAGVerifier.verify(artifact: artifact, outputText: jsonText)
        #expect(fromJSON.passed && fromJSON.compositeScore == 1.0)

        var partialLines = artifact.nodes.filter { $0.depth <= 1 }.map { "\($0.id): \($0.resolvedValue)" }
        partialLines.append(contentsOf: [
            "decoy_0 = OFV-FAKE-1", "ghost_node = OFV-FAKE-2",
            "EDGE of_d1_n0 -> of_d0_n0", "EDGE of_d0_n0 -> of_d1_n0",
        ])
        let penalized = try OpenFrontierDAGVerifier.verify(artifact: artifact, outputText: partialLines.joined(separator: "\n"))
        #expect(!penalized.passed && !penalized.sinkExactMatch)
        #expect(penalized.penalties.hallucinatedKeys == ["decoy_0", "ghost_node"])
        #expect(penalized.penalties.cycleViolationNodeIDs == ["of_d0_n0", "of_d1_n0"])
        #expect(penalized.penalties.hallucinationPenalty > 0.0 && penalized.penalties.cyclePenalty == 0.50)
        #expect(penalized.compositeScore >= 0.0 && penalized.compositeScore < penalized.exactMatchRate)
        #expect(penalized.compositeScore.isFinite && penalized.penalties.totalPenalty.isFinite)
        #expect(try #require(penalized.depthRecall.first { $0.depth == 0 }).recall == 1.0)
        #expect(try #require(penalized.depthRecall.first { $0.depth == 3 }).recall == 0.0)
    }

    @Test("Generator and verifier reject cyclic, malformed, and out-of-bounds DAG configurations fail-closed")
    func failClosedRejectionOfCyclicAndMalformedDAGs() {
        let badConfigs = [
            OpenFrontierDAGProbeConfig(targetTokenCount: 255),
            OpenFrontierDAGProbeConfig(targetTokenCount: 68_187),
            OpenFrontierDAGProbeConfig(targetTokenCount: 512, depth: 0),
            OpenFrontierDAGProbeConfig(targetTokenCount: 512, depth: 17),
            OpenFrontierDAGProbeConfig(targetTokenCount: 512, branchingFactor: 0),
            OpenFrontierDAGProbeConfig(targetTokenCount: 512, branchingFactor: 9),
            OpenFrontierDAGProbeConfig(targetTokenCount: 512, distractorRatio: -0.1),
            OpenFrontierDAGProbeConfig(targetTokenCount: 512, distractorRatio: 0.96),
            OpenFrontierDAGProbeConfig(targetTokenCount: 512, distractorRatio: .nan),
            OpenFrontierDAGProbeConfig(targetTokenCount: 512, distractorRatio: .infinity),
            OpenFrontierDAGProbeConfig(targetTokenCount: 256, depth: 16, branchingFactor: 8),
        ]
        for cfg in badConfigs {
            #expect(throws: OpenFrontierDAGProbeError.self) { _ = try OpenFrontierDAGGenerator.generateMetadata(config: cfg) }
        }

        let emptyOut = OpenFrontierDAGModelOutput(predictedValues: [:])
        let cyclicRef = OpenFrontierDAGReference(
            probeID: "cyclic-probe",
            nodes: [OpenFrontierDAGNode(id: "a", dependencies: ["b"]), OpenFrontierDAGNode(id: "b", dependencies: ["a"])],
            groundTruth: ["a": "V1", "b": "V2"], depthByNodeID: ["a": 0, "b": 1]
        )
        #expect(throws: OpenFrontierDAGProbeError.dagValidationFailed(.cycleDetected(probeID: "cyclic-probe", cycleNodeIDs: ["a", "b"]))) {
            _ = try OpenFrontierDAGVerifier.verify(reference: cyclicRef, output: emptyOut)
        }

        let missingDepRef = OpenFrontierDAGReference(
            probeID: "dangling-probe", nodes: [OpenFrontierDAGNode(id: "a", dependencies: ["ghost"])],
            groundTruth: ["a": "V1"], depthByNodeID: ["a": 0]
        )
        #expect(throws: OpenFrontierDAGProbeError.dagValidationFailed(.missingDependency(probeID: "dangling-probe", nodeID: "a", dependencyID: "ghost"))) {
            _ = try OpenFrontierDAGVerifier.verify(reference: missingDepRef, output: emptyOut)
        }

        let badGTRef = OpenFrontierDAGReference(
            probeID: "bad-gt", nodes: [OpenFrontierDAGNode(id: "a", dependencies: [])],
            groundTruth: ["a": ""], depthByNodeID: ["a": 0]
        )
        #expect(throws: OpenFrontierDAGProbeError.self) { _ = try OpenFrontierDAGVerifier.verify(reference: badGTRef, output: emptyOut) }

        let validRef = OpenFrontierDAGReference(
            probeID: "ok-ref", nodes: [OpenFrontierDAGNode(id: "a", dependencies: [])],
            groundTruth: ["a": "V1"], depthByNodeID: ["a": 0]
        )
        #expect(throws: OpenFrontierDAGProbeError.self) {
            _ = try OpenFrontierDAGVerifier.verify(
                reference: validRef, output: emptyOut,
                penaltyConfig: OpenFrontierDAGPenaltyConfig(hallucinationPenaltyPerKey: .nan)
            )
        }
    }
}

extension W56OpenFrontier10KTests {
    private func samplePreferenceBatch(digest: String) -> [OpenFrontierPairedDistillRecord] {
        let validOutcome = OpenFrontierPairedDistillRecord(
            promptID: "of-001",
            chosenTrace: "Root node resolves to 120 and sink combines parents to emit OFV-2-sink-411.",
            rejectedTrace: "wait repeat again wait repeat again wait repeat again wait repeat again",
            teacherTopKDigest: digest,
            flags: OpenFrontierTraceFlags(loopDetectedChosen: false, loopDetectedRejected: true, verifiedOutcomeChosen: true, verifiedOutcomeRejected: false)
        )
        let validLoopAvoid = OpenFrontierPairedDistillRecord(
            promptID: "of-002",
            chosenTrace: "Trace dependencies cleanly from depth 0 to depth 3 and report OFV-3-sink-882.",
            rejectedTrace: "recheck value now please recheck value now please recheck value now please OFV-3-sink-882",
            teacherTopKDigest: digest,
            flags: OpenFrontierTraceFlags(loopDetectedChosen: false, loopDetectedRejected: false, verifiedOutcomeChosen: true, verifiedOutcomeRejected: true)
        )
        let chosenLoopSneak = OpenFrontierPairedDistillRecord(
            promptID: "of-003",
            chosenTrace: "looping trace here looping trace here looping trace here",
            rejectedTrace: "Wrong answer without repetition.",
            teacherTopKDigest: digest
        )
        let unverifiedChosen = OpenFrontierPairedDistillRecord(
            promptID: "of-004", chosenTrace: "Clean guess that failed verification.", rejectedTrace: "Another wrong guess.",
            teacherTopKDigest: digest, flags: OpenFrontierTraceFlags(verifiedOutcomeChosen: false, verifiedOutcomeRejected: false)
        )
        let identicalPair = OpenFrontierPairedDistillRecord(
            promptID: "of-005", chosenTrace: "Same trace text.", rejectedTrace: "  SAME   TRACE TEXT.\n", teacherTopKDigest: digest
        )
        let contaminated = OpenFrontierPairedDistillRecord(
            promptID: "of-leaked", chosenTrace: "Verified clean answer for leaked probe.",
            rejectedTrace: "Incorrect answer for leaked probe.", teacherTopKDigest: digest
        )
        let conflictForward = OpenFrontierPairedDistillRecord(
            promptID: "of-006", chosenTrace: "Candidate trace alpha for conflict test.",
            rejectedTrace: "Candidate trace beta for conflict test.", teacherTopKDigest: digest
        )
        let conflictReverse = OpenFrontierPairedDistillRecord(
            promptID: "of-006", chosenTrace: "Candidate trace beta for conflict test.",
            rejectedTrace: "Candidate trace alpha for conflict test.", teacherTopKDigest: digest
        )
        return [validOutcome, validLoopAvoid, validOutcome, chosenLoopSneak, unverifiedChosen, identicalPair, contaminated, conflictForward, conflictReverse]
    }

    @Test("Loop detector identifies 3-gram and 4-gram loops while preserving clean reasoning traces")
    func trigramAndFourgramLoopDetection() {
        let scorer = OpenFrontierLoopPreferenceScorer()
        let cleanTrace = "Resolve node_d0_n0 to 142. Combine with node_d0_n1 value 209 and offset 13 to yield final sink value OFV-1-sink-365."
        let clean = scorer.detectRepetitionLoop(in: cleanTrace)
        #expect(!clean.loopDetected && clean.loopSeverity == 0.0 && clean.maxTrigramCount == 1 && clean.maxFourgramCount == 1)

        let tri = scorer.detectRepetitionLoop(in: "check step one check step one check step one check step one")
        #expect(tri.loopDetected && tri.maxTrigramCount >= 3 && tri.hasContiguousLoop)
        #expect(tri.loopSeverity > 0.0 && tri.loopSeverity <= 1.0)

        let four = scorer.detectRepetitionLoop(in: "let us recheck this let us recheck this let us recheck this")
        #expect(four.loopDetected && four.maxFourgramCount >= 3 && four.hasContiguousLoop)

        let short = scorer.detectRepetitionLoop(in: "ok done")
        #expect(!short.loopDetected && short.trigramRepeatRatio == 0.0 && short.fourgramRepeatRatio == 0.0)
    }

    @Test("Preference scorer filters loops, duplicates, contamination, and emits deterministic JSON receipts")
    func loopPreferenceScoringFilteringAndDeterministicReceipt() throws {
        let scorer = OpenFrontierLoopPreferenceScorer()
        let batch = samplePreferenceBatch(digest: OpenFrontierLoopPreferenceScorer.teacherTopKDigest(for: "teacher-topk-v1"))
        let receiptA = try scorer.score(records: batch, contaminatedPromptIDs: ["OF-LEAKED"])
        let receiptB = try scorer.score(records: Array(batch.reversed()), contaminatedPromptIDs: ["of-leaked"])

        #expect(receiptA.acceptedCount == 2 && receiptA.rejectedCount == 7 && receiptA.totalRecords == 9)
        #expect(receiptA.meanPreferenceMargin > 0.0 && receiptA.meanPreferenceMargin.isFinite)
        #expect(receiptA.meanDPOLoss > 0.0 && receiptA.meanDPOLoss.isFinite)
        #expect(receiptA.receiptDigestSHA256.count == 64 && receiptA.receiptDigestSHA256 == receiptB.receiptDigestSHA256)
        #expect(receiptA.rejectionBreakdown[OpenFrontierPairRejectionReason.chosenSelfLoop.rawValue] != nil)
        #expect(receiptA.rejectionBreakdown[OpenFrontierPairRejectionReason.unverifiedChosenOutcome.rawValue] != nil)
        #expect(receiptA.rejectionBreakdown[OpenFrontierPairRejectionReason.identicalTraces.rawValue] != nil)
        #expect(receiptA.rejectionBreakdown[OpenFrontierPairRejectionReason.contaminatedPrompt.rawValue] != nil)
        #expect(receiptA.rejectionBreakdown[OpenFrontierPairRejectionReason.duplicatePair.rawValue] != nil)

        let decoded = try JSONDecoder().decode(OpenFrontierPreferenceReceipt.self, from: try receiptA.canonicalJSONData())
        #expect(decoded == receiptA)
    }

    @Test("Preference scorer integrates directly with OpenFrontierQuarantineReport and rejects invalid config")
    func preferenceScorerQuarantineReportIntegrationAndInvalidConfig() throws {
        let report = OpenFrontierQuarantineReport(
            cleanProbes: [],
            quarantinedProbes: [OpenFrontierQuarantinedProbe(
                probeID: "eval-q-1", componentID: "comp-1",
                reasons: [.solutionFingerprintOverlap], matchedTrainingProbeIDs: ["train-1"]
            )],
            components: [], totalEvaluationCount: 1, totalTrainingCount: 1
        )
        let record = OpenFrontierPairedDistillRecord(
            promptID: "eval-q-1", chosenTrace: "Correct non-looping solution.", rejectedTrace: "Wrong solution.",
            teacherTopKDigest: OpenFrontierLoopPreferenceScorer.teacherTopKDigest(for: "t1")
        )
        let receipt = try OpenFrontierLoopPreferenceScorer().score(records: [record], quarantineReport: report)
        #expect(receipt.acceptedCount == 0 && receipt.rejectedCount == 1)
        #expect(receipt.rejectedPairs[0].reasons.contains(.contaminatedPrompt))

        let badScorer = OpenFrontierLoopPreferenceScorer(config: OpenFrontierLoopPreferenceConfig(trigramRepeatThreshold: 1))
        #expect(throws: OpenFrontierPreferenceError.self) { _ = try badScorer.score(records: []) }
    }
}

extension W56OpenFrontier10KTests {
    @Test("OpenFrontierCommand parses generate-dag and score-preferences options and rejects invalid flags")
    func cliParsingAndValidation() throws {
        let genRoot = try OpenFrontierCommand.parseAsRoot([
            "generate-dag", "--target-tokens", "512", "--depth", "3",
            "--branching-factor", "2", "--distractor-ratio", "0.5",
            "--seed", "18446744073709551615", "--metadata-only",
        ])
        let genCmd = try #require(genRoot as? OpenFrontierCommand.GenerateDAG)
        #expect(genCmd.targetTokens == 512 && genCmd.seed == UInt64.max && genCmd.metadataOnly)
        let decodedMeta = try JSONDecoder().decode(OpenFrontierDAGMetadataReceipt.self, from: try genCmd.renderJSONData())
        #expect(decodedMeta.budget.targetTokenCount == 512 && decodedMeta.config.seed == UInt64.max)

        let scoreRoot = try OpenFrontierCommand.parseAsRoot([
            "score-preferences", "--input", "pairs.jsonl",
            "--trigram-threshold", "3", "--fourgram-threshold", "3", "--dpo-beta", "1.5", "--min-margin", "0.25",
        ])
        let scoreCmd = try #require(scoreRoot as? OpenFrontierCommand.ScorePreferences)
        #expect(scoreCmd.input == "pairs.jsonl" && scoreCmd.dpoBeta == 1.5 && scoreCmd.minMargin == 0.25)

        let badCommands: [[String]] = [
            ["generate-dag", "--target-tokens", "100"],
            ["generate-dag", "--target-tokens", "70000"],
            ["generate-dag", "--depth", "0"],
            ["generate-dag", "--branching-factor", "9"],
            ["generate-dag", "--distractor-ratio", "1.5"],
            ["generate-dag", "--target-tokens", "256", "--depth", "16", "--branching-factor", "8"],
            ["generate-dag", "--output", "   "],
            ["score-preferences", "--input", "   "],
            ["score-preferences", "--input", "p.jsonl", "--trigram-threshold", "1"],
            ["score-preferences", "--input", "p.jsonl", "--fourgram-threshold", "1"],
            ["score-preferences", "--input", "p.jsonl", "--dpo-beta=0"],
            ["score-preferences", "--input", "p.jsonl", "--min-margin=-0.5"],
        ]
        for args in badCommands {
            #expect(throws: (any Error).self) { _ = try OpenFrontierCommand.parseAsRoot(args) }
        }
    }

    @Test("OpenFrontierCommand generate-dag writes deterministic JSON artifact atomically")
    func cliGenerateDAGAtomicOutput() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "openfrontier-dag-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let dagOut = dir.appending(component: "dag.json")
        var genCmd = try #require(
            try OpenFrontierCommand.parseAsRoot([
                "generate-dag", "--target-tokens", "384", "--depth", "2",
                "--branching-factor", "2", "--seed", "77", "--output", dagOut.path,
            ]) as? OpenFrontierCommand.GenerateDAG
        )
        try await genCmd.run()
        let decodedArtifact = try JSONDecoder().decode(OpenFrontierDAGArtifact.self, from: try Data(contentsOf: dagOut))
        #expect(decodedArtifact.tokenCount == 384 && decodedArtifact.nodes.count == 5)
    }

    @Test("OpenFrontierCommand score-preferences handles JSONL, quarantine files, atomic output, and symlink refusal")
    func cliScorePreferencesEndToEndAndSymlinkRefusal() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "openfrontier-pref-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let digest = OpenFrontierLoopPreferenceScorer.teacherTopKDigest(for: "cli-test")
        let recA = OpenFrontierPairedDistillRecord(
            promptID: "p-clean", chosenTrace: "Clean step-by-step DAG resolution yielding OFV-2-sink-100.",
            rejectedTrace: "repeat loop text repeat loop text repeat loop text", teacherTopKDigest: digest
        )
        let recB = OpenFrontierPairedDistillRecord(
            promptID: "p-quarantined", chosenTrace: "Clean trace on quarantined prompt.",
            rejectedTrace: "Wrong trace on quarantined prompt.", teacherTopKDigest: digest
        )
        let encoder = JSONEncoder()
        let lines = [
            String(decoding: try encoder.encode(recA), as: UTF8.self),
            String(decoding: try encoder.encode(recB), as: UTF8.self),
        ].joined(separator: "\n") + "\n"
        let jsonlFile = dir.appending(component: "pairs.jsonl")
        try Data(lines.utf8).write(to: jsonlFile)
        let quarantineFile = dir.appending(component: "quarantine.json")
        try encoder.encode(["p-quarantined"]).write(to: quarantineFile)
        let receiptOut = dir.appending(component: "receipt.json")

        var scoreCmd = try #require(
            try OpenFrontierCommand.parseAsRoot([
                "score-preferences", "--input", jsonlFile.path,
                "--quarantine-prompts", quarantineFile.path, "--output", receiptOut.path,
            ]) as? OpenFrontierCommand.ScorePreferences
        )
        try await scoreCmd.run()
        let receipt = try JSONDecoder().decode(OpenFrontierPreferenceReceipt.self, from: try Data(contentsOf: receiptOut))
        #expect(receipt.acceptedCount == 1 && receipt.rejectedCount == 1)
        #expect(receipt.acceptedPairs[0].promptID == "p-clean")
        #expect(receipt.rejectedPairs[0].reasons.contains(.contaminatedPrompt))

        let symlinkFile = dir.appending(component: "symlink.jsonl")
        try FileManager.default.createSymbolicLink(at: symlinkFile, withDestinationURL: jsonlFile)
        let symlinkCmd = try #require(
            try OpenFrontierCommand.parseAsRoot(["score-preferences", "--input", symlinkFile.path])
                as? OpenFrontierCommand.ScorePreferences
        )
        #expect(throws: (any Error).self) { _ = try symlinkCmd.executeReceipt() }
    }
}

extension W56OpenFrontier10KTests {
    private func preference(
        _ prompt: String = "probe",
        digest: String = OpenFrontierLoopPreferenceScorer.teacherTopKDigest(for: "teacher"),
        flags: OpenFrontierTraceFlags = OpenFrontierTraceFlags()
    ) -> OpenFrontierPairedDistillRecord {
        OpenFrontierPairedDistillRecord(
            promptID: prompt, chosenTrace: "Choose north.", rejectedTrace: "Choose south.",
            teacherTopKDigest: digest, flags: flags
        )
    }

    @Test
    func conflictingPreferenceEvidenceIsQuarantinedInEitherOrder() throws {
        let scorer = OpenFrontierLoopPreferenceScorer()
        for flags in [
            OpenFrontierTraceFlags(verifiedOutcomeChosen: false),
            OpenFrontierTraceFlags(verifiedOutcomeRejected: true),
            OpenFrontierTraceFlags(loopDetectedChosen: true),
            OpenFrontierTraceFlags(loopDetectedRejected: true),
        ] {
            let pair = [preference(), preference(flags: flags)]
            let forward = try scorer.score(records: pair)
            let reverse = try scorer.score(records: Array(pair.reversed()))
            #expect(forward.acceptedCount == 0)
            #expect(forward.rejectionBreakdown[OpenFrontierPairRejectionReason.duplicatePair.rawValue] == 2)
            #expect(forward.receiptDigestSHA256 == reverse.receiptDigestSHA256)
        }
    }

    @Test
    func duplicatePreferenceUsesStableOriginalSpelling() throws {
        let scorer = OpenFrontierLoopPreferenceScorer()
        for alias in ["PROBE", " probe  ", "probe"] {
            let pair = [preference(), preference(alias)]
            let forward = try scorer.score(records: pair)
            let reverse = try scorer.score(records: Array(pair.reversed()))
            #expect(forward.acceptedCount == 1 && forward.rejectedCount == 1)
            #expect(forward.receiptDigestSHA256 == reverse.receiptDigestSHA256)
            #expect(try forward.canonicalJSONData() == reverse.canonicalJSONData())
        }
    }

    @Test
    func teacherDigestRequiresCanonicalSHA256() throws {
        let scorer = OpenFrontierLoopPreferenceScorer()
        for digest in ["missing", String(repeating: "g", count: 64), String(repeating: "a", count: 63)] {
            let receipt = try scorer.score(records: [preference(digest: digest)])
            #expect(receipt.acceptedCount == 0)
            let rejected = try #require(receipt.rejectedPairs.first)
            #expect(rejected.reasons.contains(.invalidTeacherDigest))
        }
    }
}
