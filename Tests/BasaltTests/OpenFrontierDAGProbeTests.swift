import BasaltCore
import Foundation
import Testing

@Suite("OpenFrontier-10K v1.1.1 DAG Probe Validator and Contamination Quarantine (#1781)")
struct OpenFrontierDAGProbeTests {
    private func makeDiamondNodes() -> [OpenFrontierDAGNode] {
        [
            OpenFrontierDAGNode(id: "svc-sink", dependencies: ["svc-b", "svc-c"]),
            OpenFrontierDAGNode(id: "svc-c", dependencies: ["svc-a", "svc-b"]),
            OpenFrontierDAGNode(id: "svc-b", dependencies: ["svc-a", "svc-a"]),
            OpenFrontierDAGNode(id: "svc-root-z", dependencies: []),
            OpenFrontierDAGNode(id: "svc-a", dependencies: []),
        ]
    }

    private func makeProbe(
        id: String,
        familyID: String? = nil,
        prompt: String? = nil,
        solution: String? = nil,
        promptTokenCount: Int = 57_289,
        nodes: [OpenFrontierDAGNode]? = nil
    ) -> OpenFrontierDAGProbe {
        OpenFrontierDAGProbe(
            id: id,
            familyID: familyID,
            prompt: prompt ?? "Service graph prompt for \(id)",
            solution: solution ?? "shortest_path:\(id):\\boxed{3}",
            promptTokenCount: promptTokenCount,
            nodes: nodes ?? makeDiamondNodes()
        )
    }

    @Test("Valid multi-hop DAG produces deterministic Kahn topological order invariant to input permutation")
    func validMultiHopTopologicalSortIsDeterministic() throws {
        let validator = OpenFrontierDAGValidator()
        let probeA = makeProbe(id: "of3-001", familyID: "fam-01", promptTokenCount: 57_289)
        let probeB = makeProbe(
            id: "of3-001",
            familyID: "fam-01",
            promptTokenCount: 57_289,
            nodes: Array(makeDiamondNodes().reversed())
        )

        let validatedA = try validator.validate(probeA)
        let validatedB = try validator.validate(probeB)
        let expectedOrder = ["svc-a", "svc-b", "svc-c", "svc-root-z", "svc-sink"]

        #expect(validatedA.topologicalOrder == expectedOrder)
        #expect(validatedB.topologicalOrder == expectedOrder)
        #expect(validatedA.promptFingerprint == validatedB.promptFingerprint)
        #expect(validatedA.solutionFingerprint == validatedB.solutionFingerprint)
        #expect(validatedA.familyID == "fam-01")
    }

    @Test("Connected-component grouping transitively merges shared prompt, solution, and family while keeping disjoint probes separate")
    func connectedComponentGroupingAcrossProbes() throws {
        let validator = OpenFrontierDAGValidator()
        let p1 = makeProbe(id: "p-1", familyID: "Fam-Alpha", prompt: "Find active shortest path in graph 1", solution: "svc-a -> svc-b \\boxed{1}")
        let p2 = makeProbe(id: "p-2", familyID: nil, prompt: "  FIND ACTIVE   SHORTEST PATH IN GRAPH 1\r\n", solution: "svc-a -> svc-c \\boxed{2}")
        let p3 = makeProbe(id: "p-3", familyID: "fam-beta", prompt: "Distinct prompt for graph 3", solution: "  SVC-A -> SVC-C   \\BOXED{2} ")
        let p4 = makeProbe(id: "p-4", familyID: "  FAM-BETA ", prompt: "Distinct prompt for graph 4", solution: "svc-x -> svc-y \\boxed{4}")
        let p5 = makeProbe(id: "p-5", familyID: nil, prompt: "Disjoint graph 5", solution: "sol-5")
        let p6 = makeProbe(id: "p-6", familyID: "   ", prompt: "Disjoint graph 6", solution: "sol-6")

        let forward = try validator.connectedComponents(of: [p1, p2, p3, p4, p5, p6])
        let reversed = try validator.connectedComponents(of: [p6, p5, p4, p3, p2, p1])

        #expect(forward == reversed)
        #expect(forward.count == 3)
        #expect(forward[0].probeIDs == ["p-1", "p-2", "p-3", "p-4"])
        #expect(forward[0].familyIDs == ["fam-alpha", "fam-beta"])
        #expect(forward[1].probeIDs == ["p-5"])
        #expect(forward[1].familyIDs.isEmpty)
        #expect(forward[2].probeIDs == ["p-6"])
        #expect(forward[2].familyIDs.isEmpty)
    }

    @Test("A one-way bridge between distinct cycles is acyclic")
    func bridgeBetweenCycles() {
        let validator = OpenFrontierDAGValidator()
        let nodes = [
            OpenFrontierDAGNode(id: "a", dependencies: ["a"]),
            OpenFrontierDAGNode(id: "b", dependencies: ["a"]),
            OpenFrontierDAGNode(id: "c", dependencies: ["b", "d"]),
            OpenFrontierDAGNode(id: "d", dependencies: ["c"]),
        ]
        for order in [nodes, Array(nodes.reversed())] {
            let probe = makeProbe(id: "bridge", nodes: order)
            #expect(throws: OpenFrontierDAGError.cycleDetected(probeID: probe.id, cycleNodeIDs: ["a", "c", "d"])) {
                _ = try validator.topologicalOrder(for: probe)
            }
        }
    }

    @Test("Cycle detection rejects self-loops and multi-hop cycles while isolating true cycle nodes")
    func cycleRejectionAndIsolation() {
        let validator = OpenFrontierDAGValidator()
        let selfLoop = makeProbe(id: "p-self-loop", nodes: [OpenFrontierDAGNode(id: "n0", dependencies: ["n0"])])
        #expect(throws: OpenFrontierDAGError.cycleDetected(probeID: "p-self-loop", cycleNodeIDs: ["n0"])) {
            _ = try validator.topologicalOrder(for: selfLoop)
        }

        let cycleWithTail = makeProbe(
            id: "p-cycle",
            nodes: [
                OpenFrontierDAGNode(id: "lead-in", dependencies: []),
                OpenFrontierDAGNode(id: "cyc-a", dependencies: ["lead-in", "cyc-c"]),
                OpenFrontierDAGNode(id: "cyc-b", dependencies: ["cyc-a"]),
                OpenFrontierDAGNode(id: "cyc-c", dependencies: ["cyc-b"]),
                OpenFrontierDAGNode(id: "tail-d", dependencies: ["cyc-c"]),
                OpenFrontierDAGNode(id: "tail-e", dependencies: ["tail-d"]),
            ]
        )
        #expect(throws: OpenFrontierDAGError.cycleDetected(probeID: "p-cycle", cycleNodeIDs: ["cyc-a", "cyc-b", "cyc-c"])) {
            _ = try validator.validate(cycleWithTail)
        }
    }

    @Test("Missing dependencies, empty graphs, empty node ids, and duplicate node ids throw typed errors")
    func structuralDAGErrorRejections() {
        let validator = OpenFrontierDAGValidator()
        let missingDep = makeProbe(
            id: "p-dangling",
            nodes: [
                OpenFrontierDAGNode(id: "svc-a", dependencies: []),
                OpenFrontierDAGNode(id: "svc-b", dependencies: ["svc-a", "svc-ghost"]),
            ]
        )
        #expect(throws: OpenFrontierDAGError.missingDependency(probeID: "p-dangling", nodeID: "svc-b", dependencyID: "svc-ghost")) {
            _ = try validator.topologicalOrder(for: missingDep)
        }
        #expect(throws: OpenFrontierDAGError.emptyGraph(probeID: "p-empty")) {
            _ = try validator.topologicalOrder(for: makeProbe(id: "p-empty", nodes: []))
        }
        #expect(throws: OpenFrontierDAGError.emptyNodeID(probeID: "p-blank-node")) {
            _ = try validator.topologicalOrder(for: makeProbe(id: "p-blank-node", nodes: [OpenFrontierDAGNode(id: " \t ")]))
        }
        let dupNode = makeProbe(id: "p-dup-node", nodes: [OpenFrontierDAGNode(id: "svc-a"), OpenFrontierDAGNode(id: "svc-a")])
        #expect(throws: OpenFrontierDAGError.duplicateNodeID(probeID: "p-dup-node", nodeID: "svc-a")) {
            _ = try validator.topologicalOrder(for: dupNode)
        }
    }
}

extension OpenFrontierDAGProbeTests {
    @Test("Quarantine isolates solution, prompt, family, and id overlaps while retaining clean probes")
    func quarantineIsolatesDirectOverlapsAndRetainsCleanProbes() throws {
        let validator = OpenFrontierDAGValidator()
        let train1 = makeProbe(id: "train-01", familyID: "train-fam-1", prompt: "Training service graph alpha", solution: "Path: svc-0 -> svc-4 -> svc-9 | \\boxed{2}", promptTokenCount: 1_800, nodes: [])
        let train2 = makeProbe(id: "train-02", familyID: "shared-fam-2", prompt: "Training prompt beta", solution: "Path: svc-1 -> svc-8 | \\boxed{1}", promptTokenCount: 2_048, nodes: [])

        let evalSolLeak = makeProbe(id: "eval-01-sol", familyID: "eval-fam-sol", prompt: "Eval prompt distinct 1", solution: "  path:  svc-0 -> svc-4 -> svc-9 |  \\BOXED{2}\n", promptTokenCount: 46_774)
        let evalPromptLeak = makeProbe(id: "eval-02-prompt", familyID: "eval-fam-prompt", prompt: "  TRAINING PROMPT BETA ", solution: "Path: svc-2 -> svc-3 | \\boxed{1}", promptTokenCount: 60_000)
        let evalFamilyLeak = makeProbe(id: "eval-03-family", familyID: "SHARED-FAM-2", prompt: "Eval prompt distinct 3", solution: "Path: svc-5 -> svc-6 | \\boxed{1}", promptTokenCount: 68_186)
        let evalIDLeak = makeProbe(id: "train-01", familyID: "eval-fam-id", prompt: "Completely different prompt", solution: "Completely different solution", promptTokenCount: 50_000)
        let evalClean = makeProbe(id: "eval-04-clean", familyID: "eval-fam-clean-a", prompt: "Held-out OF-3 graph A", solution: "Path: svc-10 -> svc-20 -> svc-30 | \\boxed{2}", promptTokenCount: 46_774)

        let report = try validator.quarantine(
            evaluationProbes: [evalClean, evalFamilyLeak, evalSolLeak, evalPromptLeak, evalIDLeak],
            trainingProbes: [train1, train2]
        )

        #expect(report.hasContamination)
        #expect(report.totalEvaluationCount == 5)
        #expect(report.totalTrainingCount == 2)
        #expect(report.cleanProbeIDs == ["eval-04-clean"])
        #expect(report.quarantinedProbeIDs == ["eval-01-sol", "eval-02-prompt", "eval-03-family", "train-01"])

        let solEntry = try #require(report.quarantinedProbes.first { $0.probeID == "eval-01-sol" })
        #expect(solEntry.reasons == [.solutionFingerprintOverlap])
        #expect(solEntry.matchedTrainingProbeIDs == ["train-01"])

        let promptEntry = try #require(report.quarantinedProbes.first { $0.probeID == "eval-02-prompt" })
        #expect(promptEntry.reasons == [.promptFingerprintOverlap])
        #expect(promptEntry.matchedTrainingProbeIDs == ["train-02"])

        let familyEntry = try #require(report.quarantinedProbes.first { $0.probeID == "eval-03-family" })
        #expect(familyEntry.reasons == [.familyOverlap])
        #expect(familyEntry.matchedTrainingProbeIDs == ["train-02"])

        let idEntry = try #require(report.quarantinedProbes.first { $0.probeID == "train-01" })
        #expect(idEntry.reasons == [.probeIDOverlap])
        #expect(idEntry.matchedTrainingProbeIDs == ["train-01"])
    }

    @Test("Quarantine propagates transitively across connected components and passes disjoint clean splits")
    func quarantinePropagatesAcrossConnectedComponents() throws {
        let validator = OpenFrontierDAGValidator()
        let train = makeProbe(id: "train-01", familyID: "train-fam", prompt: "Train prompt", solution: "Path: svc-0 -> svc-9 | \\boxed{1}", promptTokenCount: 1_500, nodes: [])
        let evalDirect = makeProbe(id: "eval-direct", familyID: "eval-fam-shared", prompt: "Eval prompt A", solution: "path: svc-0 -> svc-9 | \\boxed{1}", promptTokenCount: 46_774)
        let evalSibling = makeProbe(id: "eval-sibling", familyID: "eval-fam-shared", prompt: "Eval prompt B", solution: "Path: svc-7 -> svc-8 | \\boxed{1}", promptTokenCount: 55_000)
        let evalClean = makeProbe(id: "eval-clean", familyID: nil, prompt: "Held-out OF-3 graph clean", solution: "Path: svc-11 -> svc-21 | \\boxed{1}", promptTokenCount: 68_186)

        let report = try validator.quarantine(
            evaluationProbes: [evalSibling, evalClean, evalDirect],
            trainingProbes: [train]
        )
        #expect(report.hasContamination)
        #expect(report.cleanProbeIDs == ["eval-clean"])
        #expect(report.quarantinedProbeIDs == ["eval-direct", "eval-sibling"])

        let directEntry = try #require(report.quarantinedProbes.first { $0.probeID == "eval-direct" })
        let siblingEntry = try #require(report.quarantinedProbes.first { $0.probeID == "eval-sibling" })
        #expect(siblingEntry.reasons == [.componentTransitiveOverlap])
        #expect(siblingEntry.matchedTrainingProbeIDs == ["train-01"])
        #expect(siblingEntry.componentID == directEntry.componentID)

        let cleanReport = try validator.quarantine(evaluationProbes: [evalClean], trainingProbes: [train])
        #expect(!cleanReport.hasContamination)
        #expect(cleanReport.cleanProbeIDs == ["eval-clean"])
    }
}

extension OpenFrontierDAGProbeTests {
    @Test("Exact 46,774 to 68,186 token window accepts inclusive bounds and rejects out-of-range counts")
    func exactTokenWindowBoundaries() throws {
        let validator = OpenFrontierDAGValidator()
        #expect(validator.tokenWindow == 46_774 ... 68_186)

        for acceptedCount in [46_774, 57_289, 68_186] {
            let validated = try validator.validate(makeProbe(id: "ok-\(acceptedCount)", promptTokenCount: acceptedCount))
            #expect(validated.promptTokenCount == acceptedCount)
        }

        for rejectedCount in [-1, 0, 46_773, 68_187, 100_000] {
            let probe = makeProbe(id: "bad-\(rejectedCount)", promptTokenCount: rejectedCount)
            #expect(throws: OpenFrontierDAGError.promptTokenCountOutOfBounds(
                probeID: "bad-\(rejectedCount)",
                tokenCount: rejectedCount,
                minTokens: 46_774,
                maxTokens: 68_186
            )) {
                _ = try validator.validate(probe)
            }
        }

        let shortValidator = OpenFrontierDAGValidator(tokenWindow: 8_000 ... 16_000)
        #expect(try shortValidator.validate(makeProbe(id: "short-lo", promptTokenCount: 8_000)).promptTokenCount == 8_000)
        #expect(try shortValidator.validate(makeProbe(id: "short-hi", promptTokenCount: 16_000)).promptTokenCount == 16_000)
        #expect(throws: OpenFrontierDAGError.promptTokenCountOutOfBounds(probeID: "short-under", tokenCount: 7_999, minTokens: 8_000, maxTokens: 16_000)) {
            _ = try shortValidator.validate(makeProbe(id: "short-under", promptTokenCount: 7_999))
        }

        let invalidWindow = OpenFrontierDAGValidator(minPromptTokens: 70_000, maxPromptTokens: 40_000)
        #expect(invalidWindow.tokenWindow == nil)
        #expect(throws: OpenFrontierDAGError.invalidTokenWindow(minTokens: 70_000, maxTokens: 40_000)) {
            _ = try invalidWindow.validate(makeProbe(id: "inv-win", promptTokenCount: 50_000))
        }
    }

    @Test("Batch validation, identity checks, Unicode fingerprinting, error descriptions, and Codable round-trip hold")
    func identityChecksUnicodeNormalizationAndCodableRoundTrip() throws {
        let validator = OpenFrontierDAGValidator()
        #expect(throws: OpenFrontierDAGError.emptyProbeID) { _ = try validator.validate(makeProbe(id: "  ")) }
        #expect(throws: OpenFrontierDAGError.emptyPrompt(probeID: "p-empty-prompt")) {
            _ = try validator.validate(makeProbe(id: "p-empty-prompt", prompt: " \n\t "))
        }
        #expect(throws: OpenFrontierDAGError.emptySolution(probeID: "p-empty-sol")) {
            _ = try validator.validate(makeProbe(id: "p-empty-sol", solution: "   "))
        }
        #expect(throws: OpenFrontierDAGError.duplicateProbeID(probeID: "dup-id")) {
            _ = try validator.validateBatch([makeProbe(id: "dup-id"), makeProbe(id: "dup-id")])
        }

        let fpA = OpenFrontierDAGValidator.fingerprint(for: "  \u{FF21}lpha\u{00A0}\u{00A0}\u{0130}nfo \r\n")
        let fpB = OpenFrontierDAGValidator.fingerprint(for: "alpha \u{0130}nfo")
        #expect(fpA == fpB)
        #expect(fpA.count == 64)

        let allErrors: [OpenFrontierDAGError] = [
            .invalidTokenWindow(minTokens: 2, maxTokens: 1),
            .emptyProbeID,
            .duplicateProbeID(probeID: "p"),
            .emptyPrompt(probeID: "p"),
            .emptySolution(probeID: "p"),
            .emptyGraph(probeID: "p"),
            .emptyNodeID(probeID: "p"),
            .duplicateNodeID(probeID: "p", nodeID: "n"),
            .missingDependency(probeID: "p", nodeID: "n", dependencyID: "d"),
            .cycleDetected(probeID: "p", cycleNodeIDs: ["a", "b"]),
            .promptTokenCountOutOfBounds(probeID: "p", tokenCount: 1, minTokens: 46_774, maxTokens: 68_186),
        ]
        for error in allErrors { #expect(error.errorDescription?.isEmpty == false) }

        let probe = makeProbe(id: "roundtrip-1", familyID: "fam-rt")
        let validated = try validator.validate(probe)
        let report = try validator.quarantine(evaluationProbes: [probe], trainingProbes: [])
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        #expect(try decoder.decode(OpenFrontierDAGValidator.self, from: encoder.encode(validator)) == validator)
        #expect(try decoder.decode(OpenFrontierDAGProbe.self, from: encoder.encode(probe)) == probe)
        #expect(try decoder.decode(OpenFrontierValidatedProbe.self, from: encoder.encode(validated)) == validated)
        #expect(try decoder.decode(OpenFrontierQuarantineReport.self, from: encoder.encode(report)) == report)
        #expect(try decoder.decode(OpenFrontierDAGError.self, from: encoder.encode(allErrors[9])) == allErrors[9])
    }
}
