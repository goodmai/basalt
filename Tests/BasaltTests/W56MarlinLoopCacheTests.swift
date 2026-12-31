import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W56MarlinLoopCacheTests", .serialized)
struct W56MarlinLoopCacheTests {
    private static func makeTensor4D(
        shape: [Int],
        seedOffset: Float
    ) -> [Float] {
        let total = shape.reduce(1, *)
        return (0 ..< total).map { idx in
            sin(Float(idx + 1) * 0.31 + seedOffset) * 0.75 + cos(Float(idx + 3) * 0.17) * 0.25
        }
    }

    private static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        precondition(lhs.count == rhs.count)
        var worst: Float = 0
        for (a, b) in zip(lhs, rhs) {
            worst = max(worst, abs(a - b))
        }
        return worst
    }

    @Test("findSubspanTokenIndices matches NFD combining-mark prompts against NFC and ASCII queries and preserves trailing marks")
    func subspanUnicodeCombiningMarkMatching() throws {
        let prompt = "The cafe\u{0301} serves pie"
        let offsets: [(Int, Int)] = [
            (0, 0),
            (0, 4),
            (4, 8),
            (8, 9),
            (9, 16),
            (16, 20),
        ]
        let nfcMatch = try MarlinSubspanFinder.findSubspanTokenIndices(
            prompt: prompt,
            substring: "caf\u{00E9}",
            tokenOffsets: offsets
        )
        #expect(nfcMatch == 2 ..< 4)

        let asciiMatch = try MarlinSubspanFinder.findSubspanTokenIndices(
            prompt: prompt,
            substring: "cafe",
            tokenOffsets: offsets
        )
        #expect(asciiMatch == 2 ..< 4)

        let stackedPrompt = "Go e\u{0302}\u{0323} now"
        let stackedSpan = MarlinSubspanFinder.findSubspanScalarRange(
            prompt: stackedPrompt,
            substring: "e"
        )
        #expect(stackedSpan == 3 ..< 6)

        let nfcPrompt = "Visit caf\u{00E9} soon"
        let nfcOffsets: [Range<Int>] = [0 ..< 6, 6 ..< 10, 10 ..< 15]
        let nfdQueryMatch = try MarlinSubspanFinder.findSubspanTokenIndices(
            prompt: nfcPrompt,
            substring: "cafe\u{0301}",
            tokenOffsets: nfcOffsets
        )
        #expect(nfdQueryMatch == 1 ..< 2)
    }

    @Test("findSubspanTokenIndices enforces word boundaries, handles Turkish dotted I case folding safely, and rejects bad offsets")
    func subspanWordBoundariesAndValidation() throws {
        let prompt = "The catalog has a cat."
        let offsets: [Range<Int>] = [
            0 ..< 4,
            4 ..< 11,
            11 ..< 16,
            16 ..< 18,
            18 ..< 21,
            21 ..< 22,
        ]
        let wordMatch = try MarlinSubspanFinder.findSubspanTokenIndices(
            prompt: prompt,
            substring: "cat",
            tokenOffsets: offsets
        )
        #expect(wordMatch == 4 ..< 5)

        let strictMiss = try MarlinSubspanFinder.findSubspanTokenIndices(
            prompt: "The catalog.",
            substring: "cat",
            tokenOffsets: [0 ..< 4, 4 ..< 11, 11 ..< 12],
            requireWordBoundary: true
        )
        #expect(strictMiss == nil)

        let relaxedHit = try MarlinSubspanFinder.findSubspanTokenIndices(
            prompt: "The catalog.",
            substring: "cat",
            tokenOffsets: [0 ..< 4, 4 ..< 11, 11 ..< 12],
            requireWordBoundary: false
        )
        #expect(relaxedHit == 1 ..< 2)

        let turkishPrompt = "City \u{0130}stanbul"
        let turkishOffsets: [Range<Int>] = [0 ..< 5, 5 ..< 13]
        let turkishHit = try MarlinSubspanFinder.findSubspanTokenIndices(
            prompt: turkishPrompt,
            substring: "istanbul",
            tokenOffsets: turkishOffsets,
            requireWordBoundary: true,
            caseInsensitive: true
        )
        #expect(turkishHit == 1 ..< 2)

        #expect(throws: BasaltError.self) {
            _ = try MarlinSubspanFinder.findSubspanTokenIndices(
                prompt: prompt,
                substring: "cat",
                tokenOffsets: [(-1, 2)]
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinSubspanFinder.findSubspanTokenIndices(
                prompt: prompt,
                substring: "cat",
                tokenOffsets: [(5, 3)]
            )
        }
    }
}

extension W56MarlinLoopCacheTests {
    @Test("makeCausal4DMask matches CPU reference within 1e-6 across dtypes and prevents NaN softmax on all-padding rows")
    func causal4DMaskCPUAndMLXParity() throws {
        let maskRows: [[Int]] = [
            [0, 0, 1, 1, 1],
            [1, 1, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ]
        let maskMLX = MLXArray(maskRows.flatMap { $0.map(Int32.init) }, [3, 5])
        let dtypePairs: [(MarlinMaskDType, DType)] = [
            (.float32, .float32),
            (.float16, .float16),
            (.bfloat16, .bfloat16),
        ]
        for (coreDType, mlxDType) in dtypePairs {
            let cpu = try MarlinCausalMaskCore.makeCausal4DMaskFlat(attentionMask: maskRows, dtype: coreDType)
            let gpu = try MarlinCausalMaskMLX.makeCausal4DMask(attentionMask: maskMLX, dtype: mlxDType)
            eval(gpu)
            #expect(gpu.shape == cpu.shape)
            #expect(gpu.dtype == mlxDType)
            let gpuFlat = gpu.asType(.float32).reshaped(-1).asArray(Float.self)
            #expect(Self.maxAbsDiff(cpu.values, gpuFlat) < 1e-6)
        }

        let infCPU = try MarlinCausalMaskCore.makeCausal4DMaskFlat(
            attentionMask: maskRows,
            dtype: .float32,
            maskedValue: -.infinity
        )
        let infGPU = try MarlinCausalMaskMLX.makeCausal4DMask(
            attentionMask: maskMLX,
            dtype: .float32,
            maskedValue: -.infinity
        )
        eval(infGPU)
        let infFlat = infGPU.reshaped(-1).asArray(Float.self)
        for (expected, actual) in zip(infCPU.values, infFlat) {
            if expected.isInfinite {
                #expect(actual == -.infinity)
            } else {
                #expect(abs(expected - actual) < 1e-6)
            }
        }

        let scores = MLXArray(Self.makeTensor4D(shape: [3, 1, 5, 5], seedOffset: 0.4), [3, 1, 5, 5])
        let probs = softmax(scores + infGPU, axis: -1, precise: true)
        let allFinite = MLX.all(MLX.isFinite(probs))
        let rowSumsTensor = probs.sum(axis: -1)
        eval(probs, allFinite, rowSumsTensor)
        #expect(allFinite.item(Bool.self))
        let rowSums = rowSumsTensor.reshaped(-1).asArray(Float.self)
        for rowSum in rowSums {
            #expect(abs(rowSum - 1.0) < 1e-5)
        }
    }

    @Test("makeCausal4DMask fails closed on invalid rank, empty dims, unsupported dtype, and invalid maskedValue")
    func causal4DMaskValidationFailsClosed() {
        let mask1D = MLXArray([Int32(1), Int32(1), Int32(0)], [3])
        #expect(throws: BasaltError.self) {
            _ = try MarlinCausalMaskMLX.makeCausal4DMask(attentionMask: mask1D)
        }
        let valid2D = MLXArray([Int32(1), Int32(0)], [1, 2])
        #expect(throws: BasaltError.self) {
            _ = try MarlinCausalMaskMLX.makeCausal4DMask(attentionMask: valid2D, dtype: .int32)
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinCausalMaskMLX.makeCausal4DMask(attentionMask: valid2D, maskedValue: 1.0)
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinCausalMaskMLX.makeCausal4DMask(attentionMask: valid2D, maskedValue: .nan)
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinCausalMaskCore.makeCausal4DMask(attentionMask: [[1, 1], [1]])
        }
    }
}

extension W56MarlinLoopCacheTests {
    private static func assertLoopCachesMatch(
        mlxCache: MarlinLoopCacheMLX,
        cpuCache: MarlinCPULoopCache,
        expectedSlots: [MLXArray],
        fullShape: [Int],
        slotShape: [Int]
    ) throws {
        for layerIdx in 0 ..< mlxCache.numLayers {
            let gpuEntry = try #require(try mlxCache.layer(layerIdx))
            let cpuEntry = try #require(try cpuCache.layer(layerIdx))
            eval(gpuEntry.keys, gpuEntry.values)
            #expect(gpuEntry.keys.shape == fullShape)
            #expect(gpuEntry.values.shape == fullShape)
            #expect(Self.maxAbsDiff(cpuEntry.keys, gpuEntry.keys.reshaped(-1).asArray(Float.self)) < 1e-6)
            #expect(Self.maxAbsDiff(cpuEntry.values, gpuEntry.values.reshaped(-1).asArray(Float.self)) < 1e-6)
            let slice = try mlxCache.virtualSlotsSlice(layerIndex: layerIdx)
            eval(slice.keys, slice.values)
            #expect(slice.keys.shape == slotShape)
            #expect(Self.maxAbsDiff(expectedSlots[layerIdx].reshaped(-1).asArray(Float.self), slice.keys.reshaped(-1).asArray(Float.self)) < 1e-6)
        }
    }

    @Test("MarlinLoopCacheMLX performs O(1) virtual-prefix register overwrite across 4 loops keeping [B, H, L, D] constant and matching CPU reference")
    func loopCacheFourLoopOverwriteParity() throws {
        let (numLayers, batch, heads, bos, slots, suffix, dim) = (2, 2, 3, 1, 4, 5, 8)
        let seqLen = bos + slots + suffix
        let fullShape = [batch, heads, seqLen, dim]
        let slotShape = [batch, heads, slots, dim]

        let mlxCache = try MarlinLoopCacheMLX(numLayers: numLayers, bosCount: bos, virtualSlots: slots)
        var cpuCache = try MarlinCPULoopCache(numLayers: numLayers, bosCount: bos, virtualSlots: slots)

        for layerIdx in 0 ..< numLayers {
            let k0 = Self.makeTensor4D(shape: fullShape, seedOffset: Float(layerIdx) + 0.1)
            let v0 = Self.makeTensor4D(shape: fullShape, seedOffset: Float(layerIdx) + 1.3)
            _ = try mlxCache.update(layerIndex: layerIdx, keys: MLXArray(k0, fullShape), values: MLXArray(v0, fullShape))
            _ = try cpuCache.update(layerIndex: layerIdx, keys: k0, values: v0, shape: fullShape)
        }
        try mlxCache.recordLoop(rmsScalingRatio: 1.0, prefillLatencyMs: 3.5)
        try cpuCache.recordLoop(rmsScalingRatio: 1.0, prefillLatencyMs: 3.5)

        for loopIdx in 1 ..< 4 {
            var nextKeys: [MLXArray] = []
            var nextValues: [MLXArray] = []
            for layerIdx in 0 ..< numLayers {
                let sk = Self.makeTensor4D(shape: slotShape, seedOffset: Float(loopIdx * 10 + layerIdx) + 2.2)
                let sv = Self.makeTensor4D(shape: slotShape, seedOffset: Float(loopIdx * 10 + layerIdx) + 4.7)
                nextKeys.append(MLXArray(sk, slotShape))
                nextValues.append(MLXArray(sv, slotShape))
                _ = try cpuCache.overwriteVirtualSlots(layerIndex: layerIdx, keys: sk, values: sv, shape: slotShape)
            }
            let ratio = try MarlinLoopCacheMLX.computeRMSScalingRatio(slotTensor: nextKeys[0], referenceRMS: 0.5)
            try mlxCache.overwriteAllLayers(keys: nextKeys, values: nextValues, rmsScalingRatio: ratio, prefillLatencyMs: 1.25)
            try cpuCache.recordLoop(rmsScalingRatio: ratio, prefillLatencyMs: 1.25)
            try Self.assertLoopCachesMatch(mlxCache: mlxCache, cpuCache: cpuCache, expectedSlots: nextKeys, fullShape: fullShape, slotShape: slotShape)
        }

        let snap = mlxCache.telemetrySnapshot
        #expect(snap.loopCount == 4)
        #expect(snap.slotCount == slots)
        #expect(snap.registerOverwriteCount == 3 * numLayers)
        #expect(snap.sequenceLength == seqLen)
        #expect(abs(snap.prefillLatencyMs - 7.25) < 1e-9)
        #expect(snap.rmsScalingRatio > 0 && snap.rmsScalingRatio.isFinite)
        #expect(mlxCache.memoryBytes > 0)

        let stepShape = [batch, heads, 1, dim]
        let stepK = Self.makeTensor4D(shape: stepShape, seedOffset: 9.1)
        let stepV = Self.makeTensor4D(shape: stepShape, seedOffset: 9.7)
        let appendedGPU = try mlxCache.update(layerIndex: 0, keys: MLXArray(stepK, stepShape), values: MLXArray(stepV, stepShape))
        let appendedCPU = try cpuCache.update(layerIndex: 0, keys: stepK, values: stepV, shape: stepShape)
        eval(appendedGPU.keys, appendedGPU.values)
        #expect(appendedGPU.keys.shape == [batch, heads, seqLen + 1, dim])
        #expect(Self.maxAbsDiff(appendedCPU.keys, appendedGPU.keys.reshaped(-1).asArray(Float.self)) < 1e-6)
    }

    @Test("MarlinLoopCacheMLX copy isolates forks, overwriteAllLayers is transactional, and invalid geometry fails closed")
    func loopCacheIsolationAndTransactionalFailure() throws {
        let shape = [1, 2, 6, 4]
        let slotShape = [1, 2, 3, 4]
        let cache = try MarlinLoopCacheMLX(numLayers: 2, bosCount: 1, virtualSlots: 3)
        let k0 = MLXArray(Self.makeTensor4D(shape: shape, seedOffset: 0.2), shape)
        let v0 = MLXArray(Self.makeTensor4D(shape: shape, seedOffset: 0.9), shape)
        _ = try cache.update(layerIndex: 0, keys: k0, values: v0)
        _ = try cache.update(layerIndex: 1, keys: k0, values: v0)

        let forked = cache.copy()
        let forkSlot = MLXArray(Self.makeTensor4D(shape: slotShape, seedOffset: 5.5), slotShape)
        _ = try forked.overwriteVirtualSlots(layerIndex: 0, keys: forkSlot, values: forkSlot)
        let origSlice = try cache.virtualSlotsSlice(layerIndex: 0)
        let forkSlice = try forked.virtualSlotsSlice(layerIndex: 0)
        eval(origSlice.keys, forkSlice.keys)
        #expect(Self.maxAbsDiff(origSlice.keys.reshaped(-1).asArray(Float.self), forkSlice.keys.reshaped(-1).asArray(Float.self)) > 1e-3)
        #expect(cache.telemetrySnapshot.registerOverwriteCount == 0)
        #expect(forked.telemetrySnapshot.registerOverwriteCount == 1)

        let badSlot = MLXArray(Self.makeTensor4D(shape: [1, 2, 2, 4], seedOffset: 1.0), [1, 2, 2, 4])
        #expect(throws: BasaltError.self) {
            try cache.overwriteAllLayers(keys: [forkSlot, badSlot], values: [forkSlot, badSlot])
        }
        #expect(cache.telemetrySnapshot.registerOverwriteCount == 0)
        let afterFailSlice = try cache.virtualSlotsSlice(layerIndex: 0)
        eval(afterFailSlice.keys)
        #expect(Self.maxAbsDiff(origSlice.keys.reshaped(-1).asArray(Float.self), afterFailSlice.keys.reshaped(-1).asArray(Float.self)) < 1e-6)

        cache.reset()
        #expect(cache.sequenceLength == 0)
        let clearedLayer = try cache.layer(0)
        #expect(clearedLayer == nil)
        #expect(throws: BasaltError.self) {
            _ = try cache.overwriteVirtualSlots(layerIndex: 0, keys: forkSlot, values: forkSlot)
        }

        let zeroBos = try MarlinLoopCacheMLX(numLayers: 1, bosCount: 0, virtualSlots: 3)
        let fullSlot = MLXArray(Self.makeTensor4D(shape: slotShape, seedOffset: 2.1), slotShape)
        _ = try zeroBos.update(layerIndex: 0, keys: fullSlot, values: fullSlot)
        let replacement = MLXArray(Self.makeTensor4D(shape: slotShape, seedOffset: 7.3), slotShape)
        let overwritten = try zeroBos.overwriteVirtualSlots(layerIndex: 0, keys: replacement, values: replacement)
        eval(overwritten.keys, replacement)
        #expect(overwritten.keys.shape == slotShape)
        #expect(Self.maxAbsDiff(replacement.reshaped(-1).asArray(Float.self), overwritten.keys.reshaped(-1).asArray(Float.self)) < 1e-6)
        #expect(throws: BasaltError.self) {
            _ = try MarlinLoopCacheMLX(numLayers: 1, bosCount: Int.max, virtualSlots: 4)
        }
    }
}

extension W56MarlinLoopCacheTests {
    @Test("MarlinComposeStageSpec validates presets, decodes aliases, plans silent reasoning, and round-trips Codable")
    func composeMarlinStageValidationAndPlan() throws {
        let stage = MarlinComposeStageSpec.forPreset(
            .marlin9B,
            loops: 4,
            virtualSlots: 16,
            boundedThinkingBudget: 512,
            subspanQuery: "Solve step by step"
        ).withSampling(topK: 64, temperature: 0.85, matchEmbeddingRMS: true)

        #expect(stage.issues.isEmpty)
        let plan = try MarlinComposeStageCore.plan(stage, declaredModels: ["SimeronAI/Marlin-9B"])
        #expect(plan.resolvedPreset == .marlin9B)
        #expect(plan.isSilentReasoningActive)
        #expect(plan.memoryConfig.loops == 4)
        #expect(plan.memoryConfig.virtualSlots == 16)
        #expect(plan.memoryConfig.topK == 64)
        #expect(abs(plan.memoryConfig.temperature - 0.85) < 1e-6)
        #expect(plan.subspanQuery == "Solve step by step")

        let encoded = try JSONEncoder().encode(stage)
        let decoded = try JSONDecoder().decode(MarlinComposeStageSpec.self, from: encoded)
        #expect(decoded == stage)

        let camelJSON = #"{"model":"marlin-dory","preset":"marlin4BDory","loops":2,"virtual_slots":8,"subspan_query":"Proof:"}"#
        let parsedCamel = try JSONDecoder().decode(MarlinComposeStageSpec.self, from: Data(camelJSON.utf8))
        #expect(parsedCamel.preset == .marlin4BDory)
        #expect(parsedCamel.topK == MarlinModelPreset.defaultTopK)
        #expect(parsedCamel.temperature == MarlinModelPreset.defaultTemperature)
        #expect(parsedCamel.boundedThinkingBudget == MarlinModelPreset.defaultBoundedThinkingBudget)
        #expect(parsedCamel.issues.isEmpty)
    }

    @Test("MarlinComposeStageSpec and MarlinComposeStageCore fail closed on invalid parameters, undeclared models, and unknown presets")
    func composeMarlinStageFailsClosed() {
        let badSpecs: [MarlinComposeStageSpec] = [
            MarlinComposeStageSpec(model: "   "),
            MarlinComposeStageSpec(model: "m", loops: 0),
            MarlinComposeStageSpec(model: "m", loops: 17),
            MarlinComposeStageSpec(model: "m", virtualSlots: 0),
            MarlinComposeStageSpec(model: "m", virtualSlots: 513),
            MarlinComposeStageSpec(model: "m", boundedThinkingBudget: -1),
            MarlinComposeStageSpec(model: "m", boundedThinkingBudget: 300_000),
            MarlinComposeStageSpec(model: "m").withSampling(topK: 0, temperature: 1.0),
            MarlinComposeStageSpec(model: "m").withSampling(topK: 32, temperature: 0),
            MarlinComposeStageSpec(model: "m").withSampling(topK: 32, temperature: .nan),
            MarlinComposeStageSpec(model: "m").withBosCount(-1),
            MarlinComposeStageSpec(model: "m", subspanQuery: "   "),
        ]
        for spec in badSpecs {
            #expect(!spec.issues.isEmpty)
            #expect(throws: BasaltError.self) {
                _ = try spec.validated()
            }
        }

        let undeclared = MarlinComposeStageSpec.forPreset(.marlin4B)
        #expect(throws: BasaltError.self) {
            _ = try MarlinComposeStageCore.plan(undeclared, declaredModels: ["other-model"])
        }

        let badPresetJSON = #"{"model":"m","preset":"marlin99B"}"#
        #expect(throws: (any Error).self) {
            _ = try JSONDecoder().decode(MarlinComposeStageSpec.self, from: Data(badPresetJSON.utf8))
        }
    }

    @Test("MarlinLoopTelemetrySnapshot round-trips Codable with snake_case keys and rejects negative or non-finite values")
    func telemetrySnapshotCodableRoundTripAndValidation() throws {
        let snapshot = try MarlinLoopTelemetrySnapshot(
            loopCount: 4,
            slotCount: 8,
            registerOverwriteCount: 96,
            rmsScalingRatio: 1.0125,
            prefillLatencyMs: 14.75,
            sequenceLength: 136
        ).validated()
        let data = try JSONEncoder().encode(snapshot)
        let text = try #require(String(data: data, encoding: .utf8))
        #expect(text.contains("\"loop_count\""))
        #expect(text.contains("\"slot_count\""))
        #expect(text.contains("\"register_overwrite_count\""))
        #expect(text.contains("\"rms_scaling_ratio\""))
        #expect(text.contains("\"prefill_latency_ms\""))
        #expect(text.contains("\"sequence_length\""))
        let decoded = try JSONDecoder().decode(MarlinLoopTelemetrySnapshot.self, from: data)
        #expect(decoded == snapshot)

        let invalidSnapshots: [MarlinLoopTelemetrySnapshot] = [
            MarlinLoopTelemetrySnapshot(loopCount: -1, slotCount: 8, registerOverwriteCount: 0),
            MarlinLoopTelemetrySnapshot(loopCount: 1, slotCount: -1, registerOverwriteCount: 0),
            MarlinLoopTelemetrySnapshot(loopCount: 1, slotCount: 8, registerOverwriteCount: -1),
            MarlinLoopTelemetrySnapshot(loopCount: 1, slotCount: 8, registerOverwriteCount: 0, rmsScalingRatio: -0.1),
            MarlinLoopTelemetrySnapshot(loopCount: 1, slotCount: 8, registerOverwriteCount: 0, rmsScalingRatio: .nan),
            MarlinLoopTelemetrySnapshot(loopCount: 1, slotCount: 8, registerOverwriteCount: 0, prefillLatencyMs: -1.0),
            MarlinLoopTelemetrySnapshot(loopCount: 1, slotCount: 8, registerOverwriteCount: 0, prefillLatencyMs: .infinity),
            MarlinLoopTelemetrySnapshot(loopCount: 1, slotCount: 8, registerOverwriteCount: 0, sequenceLength: -1),
        ]
        for bad in invalidSnapshots {
            #expect(throws: BasaltError.self) {
                _ = try bad.validated()
            }
        }
    }
}
