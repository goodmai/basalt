import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import Testing
@testable import BasaltInference

@Suite("W55PrefillTailFamiliesTests", .serialized)
struct W55PrefillTailFamiliesTests {
    struct FamilySpec: Sendable {
        let tinyFamily: TinyModel.Family
        let modelType: String
        let tailFamily: PrefillTailModelFamily
        let architectureClass: PrefillTailArchitectureClass
        let expectedSnapshotKind: String
        let expectedSparsePresentSlots: [Int]?
    }

    static let targetFamilies: [FamilySpec] = [
        FamilySpec(
            tinyFamily: .qwen35, modelType: "qwen3_5",
            tailFamily: .arraysCacheGDN, architectureClass: .linearAttentionHybrid,
            expectedSnapshotKind: "MambaCache", expectedSparsePresentSlots: [0, 1]
        ),
        FamilySpec(
            tinyFamily: .gemma4, modelType: "gemma4",
            tailFamily: .swaHybrid, architectureClass: .swaHybrid,
            expectedSnapshotKind: "RotatingKVCache", expectedSparsePresentSlots: nil
        ),
        FamilySpec(
            tinyFamily: .nemotronH, modelType: "nemotron_h",
            tailFamily: .ssmLinearHybrid, architectureClass: .convSSMHybrid,
            expectedSnapshotKind: "MambaCache", expectedSparsePresentSlots: [0, 1]
        ),
        FamilySpec(
            tinyFamily: .lfm2, modelType: "lfm2",
            tailFamily: .ssmLinearHybrid, architectureClass: .convSSMHybrid,
            expectedSnapshotKind: "MambaCache", expectedSparsePresentSlots: [0]
        ),
        FamilySpec(
            tinyFamily: .lfm2Moe, modelType: "lfm2_moe",
            tailFamily: .ssmLinearHybrid, architectureClass: .convSSMHybrid,
            expectedSnapshotKind: "MambaCache", expectedSparsePresentSlots: [0]
        ),
    ]

    static let engineLFMFamilies: [TinyModel.Family] = [.lfm2, .lfm2Moe, .lfm3]

    static let prefix12 = [5, 13, 21, 29, 37, 45, 53, 61, 69, 77, 85, 93]
    static let initialSuffix = [201, 202, 203]
    static let editedSuffix = [101, 109, 117]

    static let fixedStride4 = PrefillTailScheduleOptions(
        isBalanced: true, hasExplicitStepSize: false, defaultStep: 4, strideKind: .fixedStep
    )

    static let boundedConfig = PrefillTailRuntimeConfig(
        enabled: true,
        budget: PrefillTailBudget(byteBudget: 64 * 1024 * 1024),
        schedule: fixedStride4
    )

    static func greedyToken(from logits: MLXArray) -> Int {
        let token = argMax(logits, axis: -1).asType(.int32)
        eval(token)
        return Int(token.item(Int32.self))
    }

    static func collectLogits(
        model: any LanguageModel,
        cache: [any KVCache],
        initialState: LMOutput.State?,
        firstLogits: MLXArray,
        decodeSteps: Int
    ) -> [[Float]] {
        var state = initialState
        let firstVector = firstLogits.asType(.float32)
        eval(firstVector)
        var vectors = [firstVector.asArray(Float.self)]
        var nextToken = greedyToken(from: firstVector)
        for _ in 0 ..< decodeSteps {
            let input = LMInput.Text(tokens: MLXArray([Int32(nextToken)])[.newAxis, 0...])
            let out = model(input, cache: cache, state: state)
            state = out.state ?? state
            let row = out.logits[0, -1, 0...].asType(.float32)
            eval(row)
            vectors.append(row.asArray(Float.self))
            nextToken = greedyToken(from: row)
        }
        return vectors
    }

    static func coldLogits(model: any LanguageModel, tokens: [Int], decodeSteps: Int) throws -> [[Float]] {
        let cache = try model.newCache(parameters: nil)
        let input = LMInput.Text(tokens: MLXArray(tokens.map(Int32.init))[.newAxis, 0...])
        let out = model(input, cache: cache, state: nil)
        return collectLogits(
            model: model, cache: cache, initialState: out.state,
            firstLogits: out.logits[0, -1, 0...], decodeSteps: decodeSteps
        )
    }

    static func resumedLogits(
        model: any LanguageModel,
        restored: PrefillTailRestoreResult,
        decodeSteps: Int
    ) -> [[Float]] {
        let input = LMInput.Text(tokens: MLXArray(restored.deltaSuffixTokens.map(Int32.init))[.newAxis, 0...])
        let out = model(input, cache: restored.layers, state: restored.modelState)
        return collectLogits(
            model: model, cache: restored.layers, initialState: out.state ?? restored.modelState,
            firstLogits: out.logits[0, -1, 0...], decodeSteps: decodeSteps
        )
    }

    static func prefillChunkedAndCapture(
        coordinator: PrefillTailRuntimeCoordinator,
        model: any LanguageModel,
        promptTokens: [Int],
        identity: PrefillTailSlotIdentity
    ) throws -> PrefillTailCheckpointReceipt {
        let cache = try model.newCache(parameters: nil)
        let boundary = try #require(coordinator.planBoundary(
            promptLength: promptTokens.count,
            family: identity.family,
            strideKind: identity.strideKind,
            slidingWindow: cache.compactMap(\.maxSize).min()
        ))
        var state: LMOutput.State?
        var cursor = 0
        var receipt: PrefillTailCheckpointReceipt?
        while cursor < promptTokens.count {
            let nextEnd = min(cursor + boundary.stride, promptTokens.count)
            let chunk = Array(promptTokens[cursor ..< nextEnd])
            let out = model(LMInput.Text(tokens: MLXArray(chunk.map(Int32.init))[.newAxis, 0...]), cache: cache, state: state)
            state = out.state ?? state
            eval(cache.flatMap { $0.innerState() })
            cursor = nextEnd
            if cursor == boundary.offset {
                receipt = try coordinator.captureAtBoundary(
                    identity: identity, promptTokens: promptTokens, boundary: boundary,
                    cache: cache, modelState: state, storePolicy: .store
                )
            }
        }
        return try #require(receipt)
    }

    static func makeEngine(
        family: TinyModel.Family,
        promptCacheBytes: Int = 1 << 28,
        tailEnabled: Bool = true
    ) async throws -> MLXInferenceEngine {
        var config = EngineConfiguration(promptCacheBytes: promptCacheBytes, hybridAnchors: 8)
        config.promptCacheTail = tailEnabled
        let engine = MLXInferenceEngine(config)
        await engine.setHeadroomProbe { (ByteCount(16 << 30), ByteCount(1 << 30)) }
        await engine.attach(try TinyModel.container(family))
        return engine
    }
}

extension W55PrefillTailFamiliesTests {
    @Test("PrefillTailParityAuditCore distinguishes exact matches, exact 0.0000 BF16 top-1 ties, and genuine logit divergence")
    func tieSafeLogitParityAuditDistinguishesExactTieAndDiverged() throws {
        let refExact: [Float] = [0.25, 3.50, 1.10, -0.40]
        let candExact: [Float] = [0.2502, 3.5001, 1.0999, -0.4001]
        let exactStep = PrefillTailParityAuditCore.auditLogitStep(
            stepIndex: 0, referenceLogits: refExact, candidateLogits: candExact
        )
        #expect(exactStep.classification == .exact)
        #expect(exactStep.referenceTokenID == 1 && exactStep.candidateTokenID == 1)
        #expect(exactStep.tieMarginGap == 0.0)

        let tiedRef: [Float] = [1.00, 3.50, 3.50, 0.25]
        let tiedCand: [Float] = [1.00, 3.50, 3.50, 0.25]
        #expect(PrefillTailParityAuditCore.argMaxLowestID(tiedRef) == 1)
        let exactZeroTie = PrefillTailParityAuditCore.auditLogitStep(
            stepIndex: 7, referenceLogits: tiedRef, candidateLogits: tiedCand,
            candidateTokenID: 2, thresholds: .exactBF16Tie
        )
        #expect(exactZeroTie.classification == .bf16Tie)
        #expect(exactZeroTie.referenceTokenID == 1 && exactZeroTie.candidateTokenID == 2)
        #expect(exactZeroTie.tieMarginGap == 0.0 && exactZeroTie.maxAbsDiff == 0.0)

        let flippedTieCand: [Float] = [1.00, 3.4998, 3.5000, 0.25]
        let withinMarginTie = PrefillTailParityAuditCore.auditLogitStep(
            stepIndex: 7, referenceLogits: tiedRef, candidateLogits: flippedTieCand
        )
        #expect(withinMarginTie.classification == .bf16Tie)
        let strictZeroReject = PrefillTailParityAuditCore.auditLogitStep(
            stepIndex: 7, referenceLogits: tiedRef, candidateLogits: flippedTieCand,
            thresholds: .exactBF16Tie
        )
        #expect(strictZeroReject.classification == .diverged)

        let driftedCand: [Float] = [1.00, 3.10, 3.50, 0.25]
        let genuineDrift = PrefillTailParityAuditCore.auditLogitStep(
            stepIndex: 7, referenceLogits: tiedRef, candidateLogits: driftedCand
        )
        #expect(genuineDrift.classification == .diverged)

        let nanStep = PrefillTailParityAuditCore.auditLogitStep(
            stepIndex: 0, referenceLogits: [1.0, .nan], candidateLogits: [1.0, 1.0]
        )
        #expect(nanStep.classification == .diverged && nanStep.maxAbsDiff == nil)

        let seqReport = PrefillTailParityAuditCore.auditLogitSequence(
            reference: [refExact, tiedRef],
            candidate: [candExact, flippedTieCand]
        )
        #expect(seqReport.verdict == .bf16Tie && seqReport.isParityPass)
        #expect(seqReport.exactStepCount == 1 && seqReport.bf16TieStepCount == 1 && seqReport.divergedStepCount == 0)
        #expect(seqReport.firstTieStep == 1 && seqReport.firstDivergedStep == nil && !seqReport.divergedBeforeAnyTie)

        let encoded = try JSONEncoder().encode(seqReport)
        let decoded = try JSONDecoder().decode(PrefillTailParityAuditReport.self, from: encoded)
        #expect(decoded == seqReport)
    }

    @Test("PrefillTailParityAuditCore classifies nemotron_4b_ssm token-7 exact 0.0000 BF16 top-1 tie in token telemetry and fails closed on drift or missing top-k")
    func tieSafeTokenTelemetryAuditHandlesNemotronToken7Tie() throws {
        let matched = (0 ..< 7).map { idx in
            PrefillTailTokenStep(
                tokenID: 10 + idx, logprob: -0.15,
                topLogprobs: [
                    PrefillTailRankedScore(tokenID: 10 + idx, score: -0.15),
                    PrefillTailRankedScore(tokenID: 90 + idx, score: -2.40),
                ]
            )
        }
        let refTie7 = PrefillTailTokenStep(
            tokenID: 1200, logprob: -0.6931,
            topLogprobs: [
                PrefillTailRankedScore(tokenID: 1200, score: -0.6931),
                PrefillTailRankedScore(tokenID: 4512, score: -0.6931),
                PrefillTailRankedScore(tokenID: 89, score: -4.12),
            ]
        )
        let candTie7 = PrefillTailTokenStep(
            tokenID: 4512, logprob: -0.6931,
            topLogprobs: [
                PrefillTailRankedScore(tokenID: 4512, score: -0.6931),
                PrefillTailRankedScore(tokenID: 1200, score: -0.6931),
                PrefillTailRankedScore(tokenID: 89, score: -4.12),
            ]
        )
        let report = PrefillTailParityAuditCore.auditTokenSequence(
            reference: matched + [refTie7],
            candidate: matched + [candTie7],
            thresholds: .exactBF16Tie
        )
        #expect(report.verdict == .bf16Tie && report.isParityPass)
        #expect(report.exactStepCount == 7 && report.bf16TieStepCount == 1 && report.firstTieStep == 7)
        #expect(report.steps[7].tieMarginGap == 0.0 && report.steps[7].maxAbsDiff == 0.0)

        let missingTopK = PrefillTailTokenStep(
            tokenID: 4512, logprob: -0.6931,
            topLogprobs: [PrefillTailRankedScore(tokenID: 4512, score: -0.6931)]
        )
        let missingReport = PrefillTailParityAuditCore.auditTokenSequence(
            reference: [refTie7], candidate: [missingTopK]
        )
        #expect(missingReport.verdict == .diverged && !missingReport.isParityPass)
        #expect(missingReport.divergedBeforeAnyTie)

        let lengthMismatch = PrefillTailParityAuditCore.auditTokenSequence(
            reference: matched, candidate: Array(matched.dropLast())
        )
        #expect(lengthMismatch.verdict == .diverged && !lengthMismatch.isParityPass)
    }

    @Test("PrefillTailParityAuditCore eligibility matrix covers dense, SWA, linear/attention hybrid, and conv/SSM hybrid families with sliding-window gating")
    func familyEligibilityMatrixCoversDenseSWALinearAndConvSSM() throws {
        let matrix = PrefillTailParityAuditCore.canonicalEligibilityMatrix()
        #expect(matrix.count >= 8)
        let dense = try #require(PrefillTailParityAuditCore.eligibility(forModelType: "qwen3"))
        #expect(dense.architectureClass == .dense && !dense.eligibleForPromptCacheTail && dense.tailFamily == nil)
        #expect(!PrefillTailParityAuditCore.isCaptureEligible(modelType: "qwen3", promptLength: 2_048))

        let gemma4 = try #require(PrefillTailParityAuditCore.eligibility(forModelType: "gemma4"))
        #expect(gemma4.architectureClass == .swaHybrid && gemma4.tailFamily == .swaHybrid && gemma4.needsSlidingWindowBoundary)
        #expect(!gemma4.requiresStrictBalancedStride)
        #expect(!PrefillTailParityAuditCore.isCaptureEligible(modelType: "gemma4", promptLength: 1_024, slidingWindow: 1_024))
        #expect(PrefillTailParityAuditCore.isCaptureEligible(modelType: "gemma4", promptLength: 1_025, slidingWindow: 1_024))

        let qwen35 = try #require(PrefillTailParityAuditCore.eligibility(forModelType: "qwen3_5"))
        #expect(qwen35.architectureClass == .linearAttentionHybrid && qwen35.tailFamily == .arraysCacheGDN)
        #expect(qwen35.eligibleForPromptCacheTail && qwen35.requiresStrictBalancedStride)

        for name in ["lfm2", "lfm2_moe", "lfm2-vl", "lfm3", "lfm3_omni", "nemotron_h"] {
            let entry = try #require(PrefillTailParityAuditCore.eligibility(forModelType: name))
            #expect(entry.architectureClass == .convSSMHybrid)
            #expect(entry.tailFamily == .ssmLinearHybrid)
            #expect(entry.eligibleForPromptCacheTail && entry.requiresStrictBalancedStride)
            #expect(PrefillTailParityAuditCore.isCaptureEligible(modelType: name, promptLength: 1_025))
        }
        #expect(PrefillTailParityAuditCore.eligibility(forModelType: "unregistered_family") == nil)
        #expect(!PrefillTailParityAuditCore.isCaptureEligible(modelType: "unregistered_family", promptLength: 2_048))

        let lfmWrappers: [Any.Type] = [
            MLXLLM::LFM2Model.self, MLXLLM::LFM2MoEModel.self, MLXLLM::LFM3Model.self,
            MLXVLM::LFM2VL.self, MLXVLM::LFM3VL.self, MLXVLM::LFM3Audio.self,
            MLXVLM::LFM3Omni.self, MLXVLM::Gemma3.self,
        ]
        for wrapper in lfmWrappers {
            #expect(wrapper is any PrefillTailObservable.Type)
        }
    }
}

extension W55PrefillTailFamiliesTests {
    @Test(
        "Parameterized hybrid, SWA, and conv/SSM families classify eagerly on attach, capture bounded checkpoints, and match cold prefill under tie-safe audit",
        arguments: targetFamilies
    )
    func multiFamilyBoundedCaptureAndEditResumeParity(spec: FamilySpec) async throws {
        let model = try TinyModel.make(spec.tinyFamily)
        model.train(false)
        let observable = try #require(model as? any PrefillTailObservable)
        #expect(observable.tailModelFamily == spec.tailFamily)

        let matrixEntry = try #require(PrefillTailParityAuditCore.eligibility(forModelType: spec.modelType))
        #expect(matrixEntry.tailFamily == spec.tailFamily)
        #expect(matrixEntry.architectureClass == spec.architectureClass)

        let engine = try await Self.makeEngine(family: spec.tinyFamily)
        defer { await engine.unload() }
        let binding = await engine.prefillTailRuntimeBinding(namespace: "w55-\(spec.tinyFamily.rawValue)")
        #expect(binding.enabled && binding.identity.family == spec.tailFamily)

        let coordinator = PrefillTailRuntimeCoordinator(configuration: Self.boundedConfig)
        let identity = PrefillTailSlotIdentity(
            namespace: "w55-\(spec.tinyFamily.rawValue)", epoch: 1, cacheFence: 0,
            family: spec.tailFamily, strideKind: .fixedStep
        )
        let initialPrompt = Self.prefix12 + Self.initialSuffix
        let editedPrompt = Self.prefix12 + Self.editedSuffix
        let receipt = try Self.prefillChunkedAndCapture(
            coordinator: coordinator, model: model, promptTokens: initialPrompt, identity: identity
        )
        #expect(receipt.metadata.offset == Self.prefix12.count)
        #expect(receipt.metadata.bytes > 0 && receipt.metadata.bytes <= Self.boundedConfig.budget.byteBudget)
        let snapSig = try #require(receipt.layerSignatures.first { $0.kind == spec.expectedSnapshotKind })
        if let expectedSlots = spec.expectedSparsePresentSlots {
            #expect(snapSig.sparseLayout?.presentSlots == expectedSlots)
        }
        if spec.tinyFamily == .gemma4 {
            let keyShape = try #require(snapSig.shapes.first)
            #expect(keyShape.count >= 3 && keyShape[2] <= TinyModel.slidingWindow)
        }

        let restored = try #require(try coordinator.prepareRestore(
            identity: identity, promptTokens: editedPrompt,
            templateCache: try model.newCache(parameters: nil), storePolicy: .store
        ))
        #expect(restored.reusedTokens == Self.prefix12.count)
        #expect(restored.deltaSuffixTokens == Self.editedSuffix)

        let resumedVecs = Self.resumedLogits(model: model, restored: restored, decodeSteps: 3)
        let coldVecs = try Self.coldLogits(model: model, tokens: editedPrompt, decodeSteps: 3)
        let audit = PrefillTailParityAuditCore.auditLogitSequence(reference: coldVecs, candidate: resumedVecs)
        #expect(audit.verdict == .exact && audit.isParityPass && audit.steps.count == 4)
        let stats = coordinator.telemetrySnapshot()
        #expect(stats.hits == 1 && stats.misses == 0 && stats.tailBytes == receipt.metadata.bytes)
    }

    @Test(
        "LFM2, LFM2MoE, and LFM3 engines capture tail checkpoints, hit edited tails, and pass tie-safe telemetry parity against cold controls",
        arguments: engineLFMFamilies
    )
    func lfmEngineTailReplayAndTieSafeTelemetryParity(family: TinyModel.Family) async throws {
        let tailEngine = try await Self.makeEngine(family: family, promptCacheBytes: 1 << 28, tailEnabled: true)
        let coldEngine = try await Self.makeEngine(family: family, promptCacheBytes: 0, tailEnabled: false)
        defer {
            await tailEngine.unload()
            await coldEngine.unload()
        }
        let stem = String(repeating: "ab", count: 512)
        let key = "w55-engine-\(family.rawValue)"
        let initialReq = greedy(stem + "x", key: key, maxTokens: 4).with {
            $0.logprobs = true
            $0.topLogprobs = 4
        }
        let editReq = greedy(stem + "y", key: key, maxTokens: 4).with {
            $0.logprobs = true
            $0.topLogprobs = 4
        }
        let coldReq = greedy(stem + "y", key: nil, maxTokens: 4).with {
            $0.logprobs = true
            $0.topLogprobs = 4
        }

        let initialOut = try await tailEngine.generate(request: initialReq)
        #expect(initialOut.cachedPromptTokens == 0)
        let storedTail = await tailEngine.readPromptCaches { tree in
            (family: tree.qwenTail?.family, count: tree.qwenTail?.tokens.count)
        }
        #expect(storedTail.family == .ssmLinearHybrid && storedTail.count == 512)

        let editOut = try await tailEngine.generate(request: editReq)
        let coldOut = try await coldEngine.generate(request: coldReq)
        #expect(editOut.cachedPromptTokens == 512)
        let editTelemetry = try #require(editOut.tokenTelemetry)
        let coldTelemetry = try #require(coldOut.tokenTelemetry)
        let audit = PrefillTailParityAuditCore.auditTelemetrySequence(
            reference: coldTelemetry, candidate: editTelemetry
        )
        #expect(audit.isParityPass && audit.divergedStepCount == 0)

        let repeatOut = try await tailEngine.generate(request: editReq)
        #expect(repeatOut.cachedPromptTokens == 1_025)
        let repeatTelemetry = try #require(repeatOut.tokenTelemetry)
        let repeatAudit = PrefillTailParityAuditCore.auditTelemetrySequence(
            reference: coldTelemetry, candidate: repeatTelemetry
        )
        #expect(repeatAudit.isParityPass && repeatAudit.divergedStepCount == 0)
        #expect(await tailEngine.checkInvariants(idle: true).isEmpty)
    }
}

extension W55PrefillTailFamiliesTests {
    @Test(
        "Hybrid and SWA families reject zero, negative, unaligned, out-of-range, and half-rewound offsets without corrupting checkpoints",
        arguments: targetFamilies
    )
    func multiFamilyInvalidOffsetRejection(spec: FamilySpec) throws {
        let model = try TinyModel.make(spec.tinyFamily)
        model.train(false)
        let cache = try model.newCache(parameters: nil)
        _ = model(LMInput.Text(tokens: MLXArray(Self.prefix12.map(Int32.init))[.newAxis, 0...]), cache: cache, state: nil)
        eval(cache.flatMap { $0.innerState() })

        let bridge = PrefillTailCheckpointBridge()
        let identity = PrefillTailSlotIdentity(
            namespace: "invalid-\(spec.tinyFamily.rawValue)", epoch: 2, cacheFence: 0,
            family: spec.tailFamily, strideKind: .fixedStep
        )
        let policy = PrefillTailCapturePolicy(budget: Self.boundedConfig.budget)
        let prompt = Self.prefix12 + Self.initialSuffix

        #expect(throws: PrefillTailBridgeError.invalidBoundaryOffset(expected: prompt.count, actual: 0)) {
            _ = try bridge.capture(
                PrefillTailCaptureRequest(
                    identity: identity, promptTokens: prompt,
                    boundary: PrefillTailBoundary(offset: 0, stride: 4), cache: cache
                ),
                policy: policy
            )
        }
        #expect(throws: PrefillTailBridgeError.invalidBoundaryOffset(expected: prompt.count, actual: -4)) {
            _ = try bridge.capture(
                PrefillTailCaptureRequest(
                    identity: identity, promptTokens: prompt,
                    boundary: PrefillTailBoundary(offset: -4, stride: 4), cache: cache
                ),
                policy: policy
            )
        }
        #expect(throws: PrefillTailBridgeError.unalignedBoundary(offset: 10, stride: 4)) {
            _ = try bridge.capture(
                PrefillTailCaptureRequest(
                    identity: identity, promptTokens: prompt,
                    boundary: PrefillTailBoundary(offset: 10, stride: 4), cache: cache
                ),
                policy: policy
            )
        }
        #expect(throws: PrefillTailBridgeError.invalidBoundaryOffset(expected: prompt.count, actual: 16)) {
            _ = try bridge.capture(
                PrefillTailCaptureRequest(
                    identity: identity, promptTokens: prompt,
                    boundary: PrefillTailBoundary(offset: 16, stride: 4), cache: cache
                ),
                policy: policy
            )
        }
        let expectedMismatchLayer = spec.tinyFamily == .gemma4 ? 0 : 1
        #expect(throws: PrefillTailBridgeError.layerOffsetMismatch(layer: expectedMismatchLayer, expected: 8, actual: 12)) {
            _ = try bridge.capture(
                PrefillTailCaptureRequest(
                    identity: identity, promptTokens: prompt,
                    boundary: PrefillTailBoundary(offset: 8, stride: 4), cache: cache
                ),
                policy: policy
            )
        }
        #expect(bridge.currentGenerationID == nil && bridge.telemetry.tailBytes == 0)

        let receipt = try bridge.capture(
            PrefillTailCaptureRequest(
                identity: identity, promptTokens: prompt,
                boundary: PrefillTailBoundary(offset: 12, stride: 4), cache: cache
            ),
            policy: policy
        )
        let lookup = PrefillTailLookupRequest(
            namespace: identity.namespace, promptTokens: Self.prefix12 + Self.editedSuffix,
            context: PrefillTailExecutionContext(epoch: 2, cacheFence: 0, family: spec.tailFamily),
            schedule: Self.fixedStride4
        )
        #expect(throws: PrefillTailBridgeError.invalidBoundaryOffset(expected: 8, actual: 12)) {
            _ = try bridge.restore(
                for: lookup,
                expectation: PrefillTailRestoreExpectation(expectedOffset: 8, expectedGenerationID: receipt.generationID)
            )
        }
        #expect(bridge.currentGenerationID == receipt.generationID)
    }

    @Test("Pure dense KVCacheSimple positive control permits slicing back to an earlier aligned offset while still rejecting overshoot offsets")
    func denseWholeContextPositiveControlAndOvershootRejection() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let cache = try model.newCache(parameters: nil)
        _ = model(LMInput.Text(tokens: MLXArray(Self.prefix12.map(Int32.init))[.newAxis, 0...]), cache: cache, state: nil)
        eval(cache.flatMap { $0.innerState() })

        let bridge = PrefillTailCheckpointBridge()
        let identity = PrefillTailSlotIdentity(
            namespace: "dense-slice", epoch: 1, cacheFence: 0, family: .swaHybrid, strideKind: .fixedStep
        )
        let policy = PrefillTailCapturePolicy(budget: Self.boundedConfig.budget)
        let sliced = try bridge.capture(
            PrefillTailCaptureRequest(
                identity: identity, promptTokens: Self.prefix12 + Self.initialSuffix,
                boundary: PrefillTailBoundary(offset: 8, stride: 4), cache: cache
            ),
            policy: policy
        )
        #expect(sliced.metadata.offset == 8)
        let lookup = PrefillTailLookupRequest(
            namespace: "dense-slice",
            promptTokens: Array(Self.prefix12.prefix(8)) + Self.editedSuffix,
            context: PrefillTailExecutionContext(epoch: 1, cacheFence: 0, family: .swaHybrid),
            schedule: Self.fixedStride4
        )
        let restored = try #require(try bridge.restore(for: lookup))
        let resumedVecs = Self.resumedLogits(model: model, restored: restored, decodeSteps: 2)
        let coldVecs = try Self.coldLogits(
            model: model, tokens: Array(Self.prefix12.prefix(8)) + Self.editedSuffix, decodeSteps: 2
        )
        let audit = PrefillTailParityAuditCore.auditLogitSequence(reference: coldVecs, candidate: resumedVecs)
        #expect(audit.verdict == .exact && audit.isParityPass)

        let longerPrompt = Self.prefix12 + [100, 101, 102, 103, 104]
        #expect(throws: PrefillTailBridgeError.layerOffsetMismatch(layer: 0, expected: 16, actual: 12)) {
            _ = try bridge.capture(
                PrefillTailCaptureRequest(
                    identity: identity, promptTokens: longerPrompt,
                    boundary: PrefillTailBoundary(offset: 16, stride: 4), cache: cache
                ),
                policy: policy
            )
        }
    }
}
