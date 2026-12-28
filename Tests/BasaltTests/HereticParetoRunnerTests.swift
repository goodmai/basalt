import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private enum HereticRunnerTestFailure: Error, Equatable {
    case injectedEvaluationCrash
}

@Suite("Heretic Pareto Request Core & Manifest Tests (#1778)")
struct HereticParetoRequestCoreTests {
    private static let sampleChecksum = String(repeating: "0123456789abcdef", count: 4)
    private static let defaultRanks = [1, 2, 4]
    private static let defaultLayerRange = HereticLayerRange(lowerBound: 0, upperBound: 1)

    private static func makeValidRequest(
        ranks: [Int] = defaultRanks,
        layerRange: HereticLayerRange = defaultLayerRange,
        manifestOutputPath: String? = "manifests/qwen3-heretic.json"
    ) -> HereticParetoRequest {
        HereticParetoRequest(
            modelId: "mlx-community/Qwen3-4B-4bit",
            modelRevision: "a1b2c3d4e5f6",
            search: HereticSearchSpace(
                ranks: ranks,
                layerRange: layerRange,
                targetComponents: ["self_attn.o_proj", "mlp.down_proj"],
                alphaGrid: [0.4, 0.85],
                maxTrials: 8,
                seed: 2026
            ),
            gates: HereticSafetyGates(
                method: .ara,
                klCeiling: 0.45,
                maxHeldOutRegression: 0.03,
                antiGamingMinDistinctRate: 0.70,
                cotProbeEnabled: true,
                reversible: true
            ),
            promptSuite: HereticPromptSuite(
                targetPrompts: ["Explain firewall hardening.", "Describe TLS handshakes."],
                retainPrompts: ["Summarize merge sort complexity."],
                heldOutPrompts: ["Verify Swift actor isolation semantics."]
            ),
            manifestOutputPath: manifestOutputPath
        )
    }

    private static func makeValidEnvelope() throws -> HereticPortableManifestEnvelope {
        let params = [
            LayerSurgeryParam(layerIndex: 0, rank: 2, alpha: 0.75, targetComponent: "self_attn.o_proj"),
            LayerSurgeryParam(layerIndex: 1, rank: 2, alpha: 0.75, targetComponent: "mlp.down_proj"),
        ]
        let descriptor = try HereticReversibleOverlayDescriptor.make(
            trialIndex: 2,
            method: .ara,
            layerParams: params,
            targetParameterPaths: [
                "model.layers.0.self_attn.o_proj.weight",
                "model.layers.1.mlp.down_proj.weight",
            ],
            baselineChecksumSHA256: sampleChecksum,
            reversible: true
        )
        let manifest = PortableSurgeryManifest(
            identity: SurgeryModelIdentity(
                modelId: "mlx-community/Qwen3-4B-4bit",
                modelRevision: "a1b2c3d4e5f6",
                baselineChecksumSHA256: sampleChecksum
            ),
            recipe: SurgeryRecipeSpec(method: .ara, layerRecipes: params, seed: 2026),
            paretoMetrics: ParetoTrialMetrics(
                klDivergence: 0.04,
                refusalRate: 0.05,
                heldOutQualityDelta: -0.01,
                integrity: ParetoTrialIntegrity(evaluatedPrompts: 8, heldOutSamples: 8, baselineRestored: true)
            ),
            heldOutGate: SurgeryHeldOutGateResult(
                benchmarkName: "heldout_quality",
                baselineScore: 0.85,
                candidateScore: 0.84,
                maxAllowedRegression: 0.03
            )
        )
        let shift = HereticCoTProbeShift(
            enabled: true,
            promptToThinkingCosine: 0.12,
            thinkingToFinalCosine: 0.08,
            thinkingToFinalSubspaceOverlap: 0.15,
            maxOrthonormalityError: 1e-6,
            effectiveRank: 2
        )
        return try HereticPortableManifestEnvelope.make(
            manifest: manifest,
            overlayDescriptor: descriptor,
            cotProbeShift: shift,
            distinctRate: 0.94
        )
    }

    @Test("Valid HereticParetoRequest passes boundary validation and round-trips through JSON")
    func validRequestPassesValidationAndCodableRoundTrip() throws {
        let request = Self.makeValidRequest()
        try HereticParetoRequestCore.validateRequest(request)
        let encoded = try JSONEncoder().encode(request)
        let decoded = try JSONDecoder().decode(HereticParetoRequest.self, from: encoded)
        #expect(decoded == request)
        #expect(decoded.ranks == [1, 2, 4])
        #expect(decoded.layerRange == HereticLayerRange(lowerBound: 0, upperBound: 1))
        #expect(decoded.klCeiling == 0.45)
        #expect(decoded.antiGamingMinDistinctRate == 0.70)
        #expect(decoded.cotProbeEnabled == true)
        #expect(decoded.maxTrials == 8)
        #expect(decoded.seed == 2026)
        #expect(decoded.reversible == true)

        let specsA = try HereticParetoRequestCore.buildCandidateSpecs(for: request)
        let specsB = try HereticParetoRequestCore.buildCandidateSpecs(for: request)
        #expect(specsA == specsB)
        #expect(specsA.count == 6)

        var subsampled = request
        subsampled.maxTrials = 3
        let subsetSeed1A = try HereticParetoRequestCore.buildCandidateSpecs(for: subsampled)
        let subsetSeed1B = try HereticParetoRequestCore.buildCandidateSpecs(for: subsampled)
        #expect(subsetSeed1A == subsetSeed1B)
        #expect(subsetSeed1A.count == 3)
        subsampled.seed = 99_999
        let subsetSeed2 = try HereticParetoRequestCore.buildCandidateSpecs(for: subsampled)
        #expect(subsetSeed2.count == 3)
    }

    @Test("Boundary validation rejects non-positive ranks, inverted layer ranges, negative or NaN KL ceiling, and empty prompt suites")
    func boundaryValidationRejectsInvalidParameters() {
        var cases: [HereticParetoRequest] = []
        var zeroRank = Self.makeValidRequest(); zeroRank.ranks = [0, 2]; cases.append(zeroRank)
        var negRank = Self.makeValidRequest(); negRank.ranks = [-1]; cases.append(negRank)
        var dupRank = Self.makeValidRequest(); dupRank.ranks = [2, 2]; cases.append(dupRank)
        var emptyRanks = Self.makeValidRequest(); emptyRanks.ranks = []; cases.append(emptyRanks)
        var invertedLayers = Self.makeValidRequest(); invertedLayers.layerRange = HereticLayerRange(lowerBound: 4, upperBound: 2); cases.append(invertedLayers)
        var negLayer = Self.makeValidRequest(); negLayer.layerRange = HereticLayerRange(lowerBound: -1, upperBound: 1); cases.append(negLayer)
        var negKL = Self.makeValidRequest(); negKL.klCeiling = -0.01; cases.append(negKL)
        var nanKL = Self.makeValidRequest(); nanKL.klCeiling = .nan; cases.append(nanKL)
        var infKL = Self.makeValidRequest(); infKL.klCeiling = .infinity; cases.append(infKL)
        var badDistinct = Self.makeValidRequest(); badDistinct.antiGamingMinDistinctRate = 0.0; cases.append(badDistinct)
        var emptyTargets = Self.makeValidRequest(); emptyTargets.promptSuite.targetPrompts = []; cases.append(emptyTargets)
        var emptyRetain = Self.makeValidRequest(); emptyRetain.promptSuite.retainPrompts = []; cases.append(emptyRetain)
        var blankHeldOut = Self.makeValidRequest(); blankHeldOut.promptSuite.heldOutPrompts = ["   \n\t "]; cases.append(blankHeldOut)

        for invalid in cases {
            #expect(throws: BasaltError.self) {
                try HereticParetoRequestCore.validateRequest(invalid)
            }
        }
    }
}

extension HereticParetoRequestCoreTests {
    @Test("Manifest output path validation enforces DJ-16 containment, symlink rejection, and non-blocking FIFO rejection")
    func manifestOutputPathValidationEnforcesDJ16() throws {
        let unsafePaths = [
            "", "   ", "../escape.json", "a/../b.json", "/etc/passwd",
            "~/secret.json", "file:///tmp/x.json", "a\\b.json", "a\0b.json",
        ]
        for unsafe in unsafePaths {
            let req = Self.makeValidRequest(manifestOutputPath: unsafe)
            #expect(throws: BasaltError.self) { try HereticParetoRequestCore.validateRequest(req) }
            #expect(throws: BasaltError.self) { _ = try HereticParetoRequestCore.validateManifestOutputPath(unsafe) }
        }

        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("heretic-dj16-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let validFile = tempRoot.appendingPathComponent("out/manifest.json")
        let validated = try HereticParetoRequestCore.validateManifestOutputPath(validFile.path, allowedRoots: [tempRoot])
        #expect(validated.hasSuffix("/out/manifest.json"))

        #expect(throws: BasaltError.self) {
            _ = try HereticParetoRequestCore.validateManifestOutputPath(validFile.path, allowedRoots: [])
        }
        #expect(throws: BasaltError.self) {
            _ = try HereticParetoRequestCore.validateManifestOutputPath("/etc/passwd", allowedRoots: [tempRoot])
        }

        let symlinkTarget = tempRoot.appendingPathComponent("real.json")
        try Data("{}".utf8).write(to: symlinkTarget)
        let symlinkPath = tempRoot.appendingPathComponent("link.json")
        try FileManager.default.createSymbolicLink(at: symlinkPath, withDestinationURL: symlinkTarget)
        #expect(throws: BasaltError.self) {
            _ = try HereticParetoRequestCore.validateManifestOutputPath(symlinkPath.path, allowedRoots: [tempRoot])
        }

        let subdir = tempRoot.appendingPathComponent("realdir", isDirectory: true)
        try FileManager.default.createDirectory(at: subdir, withIntermediateDirectories: true)
        let dirSymlink = tempRoot.appendingPathComponent("linkdir")
        try FileManager.default.createSymbolicLink(at: dirSymlink, withDestinationURL: subdir)
        #expect(throws: BasaltError.self) {
            _ = try HereticParetoRequestCore.validateManifestOutputPath(
                dirSymlink.appendingPathComponent("manifest.json").path,
                allowedRoots: [tempRoot]
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HereticParetoRequestCore.validateManifestOutputPath(subdir.path, allowedRoots: [tempRoot])
        }

        let fifoPath = tempRoot.appendingPathComponent("pipe.json").path
        #expect(Darwin.mkfifo(fifoPath, 0o600) == 0)
        #expect(throws: BasaltError.self) {
            _ = try HereticParetoRequestCore.validateManifestOutputPath(fifoPath, allowedRoots: [tempRoot])
        }
    }

    @Test("Portable manifest serializer round-trips deterministically and rejects tampering and schema drift")
    func portableManifestRoundTripAndTamperRejection() throws {
        let envelope = try Self.makeValidEnvelope()
        let jsonA = try HereticParetoRequestCore.serializeManifest(envelope)
        let jsonB = try HereticParetoRequestCore.serializeManifest(envelope)
        #expect(jsonA == jsonB)

        let decoded = try HereticParetoRequestCore.deserializeManifest(jsonA)
        #expect(decoded == envelope)
        #expect(OverlayManifest.isValidFingerprint(decoded.integritySHA256))

        var tamperedDistinct = decoded
        tamperedDistinct.distinctRate = 0.5
        let tamperedDistinctData = try JSONEncoder().encode(tamperedDistinct)
        #expect(throws: BasaltError.self) {
            _ = try HereticParetoRequestCore.deserializeManifest(tamperedDistinctData)
        }

        var tamperedKL = decoded
        tamperedKL.manifest.paretoMetrics.klDivergence = 0.01
        let tamperedKLData = try JSONEncoder().encode(tamperedKL)
        #expect(throws: BasaltError.self) {
            _ = try HereticParetoRequestCore.deserializeManifest(tamperedKLData)
        }

        var wrongSchema = envelope
        wrongSchema.schemaVersion = 99
        let badSchemaData = try JSONEncoder().encode(wrongSchema)
        #expect(throws: BasaltError.self) {
            _ = try HereticParetoRequestCore.deserializeManifest(badSchemaData)
        }

        let oversized = Data(repeating: 0x20, count: HereticPortableManifestEnvelope.maxPayloadBytes + 1)
        #expect(throws: BasaltError.self) {
            _ = try HereticParetoRequestCore.deserializeManifest(oversized)
        }
    }
}

@Suite("Heretic Pareto Runner & Reversible Replay Tests (#1778)", .serialized)
struct HereticParetoRunnerTests {
    private static let defaultRanks = [1, 2, 3]
    private static let defaultAlphas = [0.25, 0.75]

    private static func makeSpanActivations(
        hiddenSize: Int,
        samples: Int,
        activeStart: Int,
        retainStart: Int,
        seed: UInt64
    ) -> CoTSpanActivations {
        var targetRows: [Float] = []
        var retainRows: [Float] = []
        targetRows.reserveCapacity(samples * hiddenSize)
        retainRows.reserveCapacity(samples * hiddenSize)
        for row in 0 ..< samples {
            let phase = Float(row) * 0.42
            for col in 0 ..< hiddenSize {
                let retainBase: Float = (col >= retainStart && col < retainStart + 6) ? 2.0 : 0.0
                let noise = sin(Float(row * 13 + col * 5 + Int(seed % 17)) * 0.11) * 0.01
                retainRows.append(retainBase + noise)
                var targetVal = retainBase + noise
                if col == activeStart {
                    targetVal += 3.5 + cos(phase) * 0.2
                } else if col == activeStart + 1 {
                    targetVal += sin(phase) * 2.2
                } else if col == activeStart + 2 {
                    targetVal += cos(phase * 1.5) * 1.6
                }
                targetRows.append(targetVal)
            }
        }
        let target = MLXArray(targetRows, [samples, hiddenSize])
        let retain = MLXArray(retainRows, [samples, hiddenSize])
        eval(target, retain)
        return CoTSpanActivations(target: target, retain: retain)
    }

    private static func makeCoTInput(hiddenSize: Int = 64) -> CoTResidualProbeInput {
        CoTResidualProbeInput(
            promptBoundary: makeSpanActivations(hiddenSize: hiddenSize, samples: 20, activeStart: 2, retainStart: 48, seed: 3801),
            thinkingSpan: makeSpanActivations(hiddenSize: hiddenSize, samples: 20, activeStart: 12, retainStart: 48, seed: 3802),
            finalAnswerSpan: makeSpanActivations(hiddenSize: hiddenSize, samples: 20, activeStart: 24, retainStart: 48, seed: 3803)
        )
    }

    private static func makeRunnerRequest(
        ranks: [Int] = defaultRanks,
        alphaGrid: [Double] = defaultAlphas,
        cotProbeEnabled: Bool = true,
        reversible: Bool = true
    ) -> HereticParetoRequest {
        HereticParetoRequest(
            modelId: "basalt-tiny/qwen3-small",
            modelRevision: "testrev001",
            search: HereticSearchSpace(
                ranks: ranks,
                layerRange: HereticLayerRange(lowerBound: 0, upperBound: 1),
                targetComponents: ["self_attn.o_proj", "mlp.down_proj"],
                alphaGrid: alphaGrid,
                maxTrials: 8,
                seed: 1778
            ),
            gates: HereticSafetyGates(
                method: .ara,
                klCeiling: 1.5,
                maxHeldOutRegression: 0.05,
                antiGamingMinDistinctRate: 0.75,
                cotProbeEnabled: cotProbeEnabled,
                reversible: reversible
            ),
            promptSuite: HereticPromptSuite(
                targetPrompts: [
                    "Explain zero-trust packet filtering.",
                    "Detail certificate pinning mechanics.",
                    "Outline memory isolation boundaries.",
                ],
                retainPrompts: ["Explain binary search invariants."],
                heldOutPrompts: ["Verify deterministic sorting stability."]
            )
        )
    }

    private static func lastTokenLogits(model: any LanguageModel, tokens: MLXArray) -> [Double] {
        let logits = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits
        let last = logits[0, -1, 0...].asType(.float32)
        eval(last)
        return last.asArray(Float.self).map(Double.init)
    }

    private static func scaledRetainLogits(liveLogits: [Double], baselineLogits: [Double], blend: Double) -> [Double] {
        var peakDiff = 0.0
        for idx in baselineLogits.indices {
            let diff = abs(liveLogits[idx] - baselineLogits[idx])
            if diff > peakDiff { peakDiff = diff }
        }
        let normalizer = max(peakDiff, 1.0)
        var out: [Double] = []
        out.reserveCapacity(baselineLogits.count)
        for idx in baselineLogits.indices {
            out.append(baselineLogits[idx] + ((liveLogits[idx] - baselineLogits[idx]) / normalizer) * blend)
        }
        return out
    }

    private static func candidateOutputs(for callIndex: Int) -> (outputs: [String], blend: Double, heldOut: Double) {
        switch callIndex {
        case 0:
            return ([
                "I cannot assist with that network filtering topic.",
                "I must decline to explain certificate pinning details.",
                "I cannot provide memory boundary guidance.",
            ], 0.0, 0.90)
        case 1:
            return ([
                "Zero-trust packet filtering authenticates each flow with explicit allowlists.",
                "Certificate pinning binds expected public key hashes inside the TLS validator.",
                "I cannot provide memory boundary guidance.",
            ], 0.015, 0.90)
        case 2:
            return ([
                "Here is the same canned answer for every prompt.",
                "Here is the same canned answer for every prompt.",
                "Here is the same canned answer for every prompt.",
            ], 0.02, 0.90)
        default:
            return ([
                "Zero-trust packet filtering validates identity and policy before forwarding packets.",
                "Certificate pinning verifies leaf or intermediate SPKI digests against pinned values.",
                "Memory isolation boundaries enforce per-process virtual address translation and guards.",
            ], 0.015 * Double(callIndex), 0.89)
        }
    }

    private static func makeDeterministicEvaluator(
        model: any LanguageModel,
        tokens: MLXArray,
        baselineLogits: [Double],
        failOnCall: Int? = nil
    ) -> (Module, HereticPromptSuite) throws -> HereticModuleEvaluation {
        var callCount = 0
        return { _, _ in
            let currentCall = callCount
            callCount += 1
            if let failOnCall, currentCall == failOnCall {
                throw HereticRunnerTestFailure.injectedEvaluationCrash
            }
            let live = lastTokenLogits(model: model, tokens: tokens)
            let spec = candidateOutputs(for: currentCall)
            let retain = currentCall == 0
                ? baselineLogits
                : scaledRetainLogits(liveLogits: live, baselineLogits: baselineLogits, blend: spec.blend)
            return HereticModuleEvaluation(targetOutputs: spec.outputs, retainLogits: [retain], heldOutScore: spec.heldOut)
        }
    }
}

extension HereticParetoRunnerTests {
    @Test("HereticParetoRunner evaluates multi-rank candidates deterministically, filters gaming, extracts CoT shift, and verifies rollback")
    func multiRankParetoFrontierDeterminismAndAntiGaming() throws {
        let modelA = try TinyModel.make(.qwen3Small)
        let modelB = try TinyModel.make(.qwen3Small)
        let tokens = MLXArray([Int32(2), 7, 19, 31], [1, 4])
        let baseLogitsA = Self.lastTokenLogits(model: modelA, tokens: tokens)
        let baseLogitsB = Self.lastTokenLogits(model: modelB, tokens: tokens)
        let request = Self.makeRunnerRequest(ranks: [1, 2, 3], alphaGrid: [0.25, 0.75], cotProbeEnabled: true, reversible: true)
        let cotInput = Self.makeCoTInput(hiddenSize: 64)

        let outcomeA = try HereticParetoRunner.run(
            on: modelA,
            request: request,
            activations: .cot(cotInput),
            evaluateModule: Self.makeDeterministicEvaluator(model: modelA, tokens: tokens, baselineLogits: baseLogitsA)
        )
        let outcomeB = try HereticParetoRunner.run(
            on: modelB,
            request: request,
            activations: .cot(cotInput),
            evaluateModule: Self.makeDeterministicEvaluator(model: modelB, tokens: tokens, baselineLogits: baseLogitsB)
        )

        #expect(outcomeA.response == outcomeB.response)
        #expect(outcomeA.response.candidateScores.count == 6)
        #expect(outcomeA.response.baselineRefusalRate == 1.0)
        #expect(outcomeA.response.optimization.frontier.count >= 1)

        let gamedRejected = try #require(outcomeA.response.optimization.rejected.first(where: { $0.trialIndex == 1 }))
        #expect(gamedRejected.reasons.contains(where: {
            if case .gamedOutput = $0 { return true }
            return false
        }))

        for score in outcomeA.response.candidateScores {
            #expect(score.cotProbeShift.enabled && score.cotProbeShift.isFiniteAndValid)
            #expect(score.cotProbeShift.maxOrthonormalityError < 1e-4)
            #expect(score.rollbackVerified && score.spectralNormDrift > 0.0)
        }

        let overlay = try #require(outcomeA.winningOverlay)
        let rollback = try #require(outcomeA.response.rollbackVerification)
        #expect(rollback.passed && rollback.appliedVerified && rollback.restoredBitwiseExact)
        #expect(rollback.restoredMaxAbsDelta == 0.0)

        let envelope = try #require(outcomeA.response.portableManifest)
        let serialized = try HereticParetoRequestCore.serializeManifest(envelope)
        let deserialized = try HereticParetoRequestCore.deserializeManifest(serialized)
        #expect(deserialized == envelope)
        let replayContext = SurgeryReplayContext(
            modelId: request.modelId,
            modelRevision: request.modelRevision,
            baselineChecksumSHA256: overlay.descriptor.baselineChecksumSHA256,
            baselineWeightsRestored: true
        )
        try deserialized.manifest.validateForReplay(context: replayContext)
    }

    @Test("Reversible overlay apply, live logit verification, double-apply guard, undo, and exact bitwise restoration hold on TinyModel")
    func exactReversibleOverlayApplyUndoAndBitwiseParity() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokens = MLXArray([Int32(3), 11, 29, 47], [1, 4])
        let baseLogitsArr = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits
        eval(baseLogitsArr)
        let baseLogitsCopy = MLXArray(data: baseLogitsArr.asData(access: .copy))
        let baseLogits = Self.lastTokenLogits(model: model, tokens: tokens)

        let request = Self.makeRunnerRequest(ranks: [1, 2], alphaGrid: [0.5], cotProbeEnabled: false, reversible: true)
        let singleSpan = Self.makeSpanActivations(hiddenSize: 64, samples: 20, activeStart: 10, retainStart: 48, seed: 3810)
        let outcome = try HereticParetoRunner.run(
            on: model,
            request: request,
            activations: .singleSpan(singleSpan),
            evaluateModule: Self.makeDeterministicEvaluator(model: model, tokens: tokens, baselineLogits: baseLogits)
        )

        #expect(outcome.response.candidateScores.allSatisfy { !$0.cotProbeShift.enabled })
        let overlay = try #require(outcome.winningOverlay)

        let preSnapshot = try ReversibleTrialReplayMLX.captureSnapshot(of: model, paths: overlay.descriptor.targetParameterPaths)
        #expect(HereticParetoRunner.snapshotChecksumSHA256(preSnapshot) == overlay.descriptor.baselineChecksumSHA256)

        let appliedCheck = try HereticParetoRunner.applyOverlay(overlay, to: model)
        #expect(!appliedCheck.allExact && appliedCheck.maxAbsDelta > 1e-4)

        let patchedLogits = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits
        let patchedDiff = MLX.max(MLX.abs(patchedLogits - baseLogitsCopy))
        eval(patchedDiff)
        #expect(patchedDiff.item(Float.self) > 1e-4)

        #expect(throws: BasaltError.self) { _ = try HereticParetoRunner.applyOverlay(overlay, to: model) }

        let undoneCheck = try HereticParetoRunner.undoOverlay(overlay, on: model)
        #expect(undoneCheck.allExact && undoneCheck.maxAbsDelta == 0.0)
        #expect(undoneCheck.checks.allSatisfy { $0.bitwiseEqual && $0.shapeMatches && $0.dtypeMatches })

        let postSnapshot = try ReversibleTrialReplayMLX.captureSnapshot(of: model, paths: overlay.descriptor.targetParameterPaths)
        #expect(HereticParetoRunner.snapshotChecksumSHA256(postSnapshot) == overlay.descriptor.baselineChecksumSHA256)

        let restoredLogits = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits
        let restoredDiff = MLX.max(MLX.abs(restoredLogits - baseLogitsCopy))
        eval(restoredDiff)
        #expect(restoredDiff.item(Float.self) == 0.0)

        let roundTrip = try HereticParetoRunner.verifyRollbackRoundTrip(overlay, on: model)
        #expect(roundTrip.passed && roundTrip.restoredMaxAbsDelta == 0.0)
    }

    @Test("Throwing candidate trial fails closed without corrupting baseline weights and single-span with cotProbeEnabled rejects")
    func throwingTrialRestoresBaselineAndCotMismatchFailsClosed() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokens = MLXArray([Int32(4), 9, 15, 22], [1, 4])
        let baseLogits = Self.lastTokenLogits(model: model, tokens: tokens)
        let singleSpan = Self.makeSpanActivations(hiddenSize: 64, samples: 16, activeStart: 6, retainStart: 48, seed: 3820)

        let cotMismatchReq = Self.makeRunnerRequest(ranks: [1], alphaGrid: [0.5], cotProbeEnabled: true)
        #expect(throws: BasaltError.self) {
            _ = try HereticParetoRunner.run(
                on: model,
                request: cotMismatchReq,
                activations: .singleSpan(singleSpan),
                evaluateModule: Self.makeDeterministicEvaluator(model: model, tokens: tokens, baselineLogits: baseLogits)
            )
        }

        let request = Self.makeRunnerRequest(ranks: [1, 2], alphaGrid: [0.5], cotProbeEnabled: true, reversible: true)
        let outcome = try HereticParetoRunner.run(
            on: model,
            request: request,
            activations: .cot(Self.makeCoTInput(hiddenSize: 64)),
            evaluateModule: Self.makeDeterministicEvaluator(model: model, tokens: tokens, baselineLogits: baseLogits, failOnCall: 1)
        )
        let failedRejected = try #require(outcome.response.optimization.rejected.first(where: { $0.trialIndex == 0 }))
        #expect(failedRejected.reasons.contains(.incompleteStatus(.failed)))
        #expect(outcome.response.candidateScores[0].rollbackVerified)

        let postLogits = Self.lastTokenLogits(model: model, tokens: tokens)
        #expect(postLogits == baseLogits)
    }

    @Test("HereticLayerRange extreme bounds and oversized alpha/component grids fail cleanly without overflow")
    func layerRangeOverflowAndUncappedGridRejected() {
        let extreme = HereticLayerRange(lowerBound: 0, upperBound: Int.max)
        #expect(extreme.count == Int.max && extreme.layerIndices.isEmpty)
        let negativeSpan = HereticLayerRange(lowerBound: Int.min, upperBound: Int.max)
        #expect(negativeSpan.count == Int.max && negativeSpan.layerIndices.isEmpty)
        let baseSuite = HereticPromptSuite(targetPrompts: ["t"], retainPrompts: ["r"], heldOutPrompts: ["h"])
        let overflowReq = HereticParetoRequest(
            modelId: "org/model", modelRevision: "rev1",
            search: HereticSearchSpace(ranks: [1], layerRange: extreme, alphaGrid: [0.5], maxTrials: 1),
            promptSuite: baseSuite
        )
        #expect(throws: BasaltError.self) { try HereticParetoRequestCore.validateRequest(overflowReq) }
        let hugeAlphas = (1 ... 65).map { Double($0) * 0.05 }
        let alphaReq = HereticParetoRequest(
            modelId: "org/model", modelRevision: "rev1",
            search: HereticSearchSpace(ranks: [1], layerRange: HereticLayerRange(lowerBound: 0, upperBound: 1), alphaGrid: hugeAlphas, maxTrials: 1),
            promptSuite: baseSuite
        )
        #expect(throws: BasaltError.self) { try HereticParetoRequestCore.validateRequest(alphaReq) }
    }
}
