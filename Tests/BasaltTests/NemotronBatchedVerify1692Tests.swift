import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Nemotron batched [1, K, D] armed verify with per-step Mamba-2 SSM rewind (#1692)", .serialized)
struct NemotronBatchedVerify1692Tests {
    private static func makeBatchedAndSerialPair(
        seed: UInt64,
        pattern: String = "M-E*ME",
        nRoutedExperts: Int = 8,
        expertWidth: Int = 32,
        topK: Int = 2
    ) throws -> (batched: NemotronLightningModel, serial: NemotronLightningModel) {
        let batched: NemotronLightningModel
        let serial: NemotronLightningModel
        if topK == 2 {
            batched = try TinyModel.makeNemotronCascade3(
                seed: seed,
                pattern: pattern,
                nRoutedExperts: nRoutedExperts,
                expertWidth: expertWidth
            )
            serial = try TinyModel.makeNemotronCascade3(
                seed: seed,
                pattern: pattern,
                nRoutedExperts: nRoutedExperts,
                expertWidth: expertWidth
            )
        } else {
            let cfg = TinyModel.nemotronCascade3Config(
                pattern: pattern,
                nRoutedExperts: nRoutedExperts,
                expertWidth: expertWidth
            ).replacingOccurrences(
                of: "\"num_experts_per_tok\": 2",
                with: "\"num_experts_per_tok\": \(topK)"
            )
            batched = try withRandomState(MLXRandom.RandomState(seed: seed)) {
                try NemotronLightningModel(configurationData: Data(cfg.utf8))
            }
            serial = try withRandomState(MLXRandom.RandomState(seed: seed)) {
                try NemotronLightningModel(configurationData: Data(cfg.utf8))
            }
        }
        batched.train(false)
        serial.train(true)
        eval(batched, serial)
        return (batched, serial)
    }

    private static func expectParity(
        got: LMOutput,
        expected: LMOutput,
        tolerance: Float = 1e-3,
        expectHidden: Bool = true
    ) throws {
        eval(got.logits, expected.logits)
        #expect(got.logits.shape == expected.logits.shape)
        let logitDiff = MLX.abs(got.logits.asType(.float32) - expected.logits.asType(.float32)).max().item(Float.self)
        #expect(logitDiff <= tolerance)
        #expect(argMax(got.logits, axis: -1).asArray(Int.self) == argMax(expected.logits, axis: -1).asArray(Int.self))
        if expectHidden {
            let gotH = try #require(got.state?[mtpLastHiddenStatesKey])
            let expH = try #require(expected.state?[mtpLastHiddenStatesKey])
            eval(gotH, expH)
            #expect(gotH.shape == expH.shape)
            let hiddenDiff = MLX.abs(gotH.asType(.float32) - expH.asType(.float32)).max().item(Float.self)
            #expect(hiddenDiff <= tolerance)
        } else {
            #expect(got.state?[mtpLastHiddenStatesKey] == nil)
        }
    }

    private static func runSerialSteps(
        model: NemotronLightningModel,
        tokens: [Int32],
        cache: [any KVCache],
        state: LMOutput.State?
    ) -> LMOutput {
        var logitParts: [MLXArray] = []
        var hiddenParts: [MLXArray] = []
        logitParts.reserveCapacity(tokens.count)
        for tok in tokens {
            let out = model(LMInput.Text(tokens: MLXArray([tok]).reshaped(1, 1)), cache: cache, state: state)
            logitParts.append(out.logits)
            if let h = out.state?[mtpLastHiddenStatesKey] {
                hiddenParts.append(h)
            }
        }
        let logits = logitParts.count == 1 ? logitParts[0] : concatenated(logitParts, axis: 1)
        var outState = state ?? LMOutput.State()
        if hiddenParts.count == tokens.count {
            outState[mtpLastHiddenStatesKey] = hiddenParts.count == 1
                ? hiddenParts[0]
                : concatenated(hiddenParts, axis: 1)
        }
        return LMOutput(logits: logits, state: state == nil ? nil : outState)
    }

    private static func expectMambaAndOffsetParity(
        lhsCache: [any KVCache],
        rhsCache: [any KVCache],
        tolerance: Float = 1e-4
    ) throws {
        #expect(lhsCache.count == rhsCache.count)
        for (lhs, rhs) in zip(lhsCache, rhsCache) {
            #expect(lhs.offset == rhs.offset)
            if let lm = lhs as? NemotronMambaCache, let rm = rhs as? NemotronMambaCache {
                #expect((lm[0] == nil) == (rm[0] == nil))
                #expect((lm[1] == nil) == (rm[1] == nil))
                if let l0 = lm[0], let r0 = rm[0] {
                    eval(l0, r0)
                    #expect(MLX.abs(l0.asType(.float32) - r0.asType(.float32)).max().item(Float.self) <= tolerance)
                }
                if let l1 = lm[1], let r1 = rm[1] {
                    eval(l1, r1)
                    #expect(MLX.abs(l1.asType(.float32) - r1.asType(.float32)).max().item(Float.self) <= tolerance)
                }
            }
        }
    }

    @Test("Batched [1, K, D] armed verify matches serial reference on logits, argmax, final hidden, and 1x segment count for K = 2, 4, 8 (#228)", arguments: [2, 4, 8])
    func batchedArmedVerifyFinalHiddenAndPlainParity(width: Int) throws {
        let (batched, serial) = try Self.makeBatchedAndSerialPair(seed: UInt64(169260 + width))
        let batchedCache = try batched.newCache(parameters: nil)
        let serialCache = try serial.newCache(parameters: nil)
        let prompt = MLXArray([Int32(3), 7, 11, 15]).reshaped(1, 4)
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true
        eval(
            batched(LMInput.Text(tokens: prompt), cache: batchedCache, state: emitState).logits,
            serial(LMInput.Text(tokens: prompt), cache: serialCache, state: emitState).logits
        )

        let verifyList = (0 ..< width).map { Int32(19 + $0 * 4) }
        let verifyTensor = MLXArray(verifyList).reshaped(1, width)
        NemotronLightningModel.armRewind(in: batchedCache)
        let execBefore = batched.compiledDecode.compiledSegmentExecutions
        let batchBefore = batched.compiledDecode.compiledBatchedArmedExecutions
        let gotEmit = batched(LMInput.Text(tokens: verifyTensor), cache: batchedCache, state: emitState)
        let expEmit = Self.runSerialSteps(model: serial, tokens: verifyList, cache: serialCache, state: emitState)
        try Self.expectParity(got: gotEmit, expected: expEmit)
        try Self.expectMambaAndOffsetParity(lhsCache: batchedCache, rhsCache: serialCache)
        if Device.defaultDevice() == .gpu {
            #expect(batched.compiledDecode.compiledSegmentExecutions - execBefore == batched.compiledDecode.nonEmptySegmentCount)
            #expect(batched.compiledDecode.compiledBatchedArmedExecutions - batchBefore == batched.compiledDecode.nonEmptySegmentCount)
        }
        NemotronLightningModel.disarmRewind(in: batchedCache)

        let plainBatchedCache = try batched.newCache(parameters: nil)
        let plainSerialCache = try serial.newCache(parameters: nil)
        eval(batched(prompt, cache: plainBatchedCache), serial(prompt, cache: plainSerialCache))
        NemotronLightningModel.armRewind(in: plainBatchedCache)
        let plainBatchBefore = batched.compiledDecode.compiledBatchedArmedExecutions
        let gotPlain = batched(verifyTensor, cache: plainBatchedCache)
        let expPlain = Self.runSerialSteps(model: serial, tokens: verifyList, cache: plainSerialCache, state: nil).logits
        eval(gotPlain, expPlain)
        #expect(MLX.abs(gotPlain.asType(.float32) - expPlain.asType(.float32)).max().item(Float.self) <= 1e-3)
        #expect(argMax(gotPlain, axis: -1).asArray(Int.self) == argMax(expPlain, axis: -1).asArray(Int.self))
        if Device.defaultDevice() == .gpu {
            #expect(batched.compiledDecode.compiledBatchedArmedExecutions - plainBatchBefore == batched.compiledDecode.nonEmptySegmentCount)
        }
        NemotronLightningModel.disarmRewind(in: plainBatchedCache)
    }
}

extension NemotronBatchedVerify1692Tests {
    @Test("Batched [1, K, D] armed verify matches serial DFlash2 aux hidden capture across .output and .blockInput tap styles for K = 2, 4, 8 (#228)", arguments: [DFlashTapStyle.output, DFlashTapStyle.blockInput])
    func batchedAuxCaptureParityAcrossTapStyles(tapStyle: DFlashTapStyle) throws {
        let layerSets: [[Int]] = [[0, 1, 2, 3, 4, 5], [5, 3, 1, 3]]
        for targetLayerIds in layerSets {
            for width in [2, 4, 8] {
                let (batched, serial) = try Self.makeBatchedAndSerialPair(seed: UInt64(169270 + width))
                batched.dflashTargetLayerIds = targetLayerIds
                batched.dflashTapStyle = tapStyle
                serial.dflashTargetLayerIds = targetLayerIds
                serial.dflashTapStyle = tapStyle

                let bCache = try batched.newCache(parameters: nil)
                let sCache = try serial.newCache(parameters: nil)
                var emitState = LMOutput.State()
                emitState[mtpEmitFlagKey] = true
                let prompt = MLXArray([Int32(2), 6, 10]).reshaped(1, 3)
                eval(
                    batched(LMInput.Text(tokens: prompt), cache: bCache, state: emitState).logits,
                    serial(LMInput.Text(tokens: prompt), cache: sCache, state: emitState).logits
                )

                let verifyList = (0 ..< width).map { Int32(14 + $0 * 3) }
                let verifyTensor = MLXArray(verifyList).reshaped(1, width)
                NemotronLightningModel.armRewind(in: bCache)
                let execBefore = batched.compiledDecode.compiledSegmentExecutions
                let batchBefore = batched.compiledDecode.compiledBatchedArmedExecutions
                let got = batched(LMInput.Text(tokens: verifyTensor), cache: bCache, state: emitState)
                let exp = Self.runSerialSteps(model: serial, tokens: verifyList, cache: sCache, state: emitState)
                try Self.expectParity(got: got, expected: exp)
                #expect(got.state?[mtpLastHiddenStatesKey]?.shape == [1, width, 64 * targetLayerIds.count])
                if Device.defaultDevice() == .gpu {
                    #expect(batched.compiledDecode.compiledSegmentExecutions - execBefore == batched.compiledDecode.nonEmptySegmentCount)
                    #expect(batched.compiledDecode.compiledBatchedArmedExecutions - batchBefore == batched.compiledDecode.nonEmptySegmentCount)
                }
                NemotronLightningModel.disarmRewind(in: bCache)
            }
        }
    }

    @Test("Batched [1, 8, D] armed verify trimPromptCache(r) for r = 0, 1, 3, 7, 8 matches serial reference across multi-step continued decode (#228)", arguments: [0, 1, 3, 7, 8])
    func batchedArmedVerifyTrimAndContinuedDecodeParity(rejected: Int) throws {
        let (batched, serial) = try Self.makeBatchedAndSerialPair(seed: 169280, pattern: "M-E*ME")
        batched.dflashTargetLayerIds = [0, 2, 3, 5]
        serial.dflashTargetLayerIds = [0, 2, 3, 5]
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true

        let prompt = MLXArray([Int32(2), 5, 9, 13]).reshaped(1, 4)
        let verifyTokens: [Int32] = [17, 21, 25, 29, 33, 37, 41, 45]
        let followTokens: [Int32] = [51, 57, 63]

        let baseCache = try batched.newCache(parameters: nil)
        eval(batched(LMInput.Text(tokens: prompt), cache: baseCache, state: emitState).logits)
        let snapshot = batched.snapshotCache(baseCache)

        let specCache = try batched.newCache(parameters: nil)
        batched.restoreCache(snapshot, into: specCache)
        NemotronLightningModel.armRewind(in: specCache)
        let batchBefore = batched.compiledDecode.compiledBatchedArmedExecutions
        let verified = batched(
            LMInput.Text(tokens: MLXArray(verifyTokens).reshaped(1, verifyTokens.count)),
            cache: specCache,
            state: emitState
        )
        eval(verified.logits)
        if Device.defaultDevice() == .gpu {
            #expect(batched.compiledDecode.compiledBatchedArmedExecutions - batchBefore == batched.compiledDecode.nonEmptySegmentCount)
        }
        #expect(trimPromptCache(specCache, numTokens: rejected) == rejected)
        NemotronLightningModel.disarmRewind(in: specCache)

        let refCache = try serial.newCache(parameters: nil)
        serial.restoreCache(snapshot, into: refCache)
        let keptCount = verifyTokens.count - rejected
        if keptCount > 0 {
            let keptOut = Self.runSerialSteps(
                model: serial,
                tokens: Array(verifyTokens.prefix(keptCount)),
                cache: refCache,
                state: emitState
            )
            eval(keptOut.logits)
        }
        try Self.expectMambaAndOffsetParity(lhsCache: specCache, rhsCache: refCache)

        for tok in followTokens {
            let step = MLXArray([tok]).reshaped(1, 1)
            let got = batched(LMInput.Text(tokens: step), cache: specCache, state: emitState)
            let exp = serial(LMInput.Text(tokens: step), cache: refCache, state: emitState)
            try Self.expectParity(got: got, expected: exp)
        }
    }
}

extension NemotronBatchedVerify1692Tests {
    @Test("Quantized 4-bit MoE batched armed verify exercises fused relu2DownReduce (K=4, 8), sorted gatherSort (K=12, topK=6), and DJ-13 trace invalidation (#228)")
    func quantizedMoEFusedAndSortedBatchedVerifyWithInvalidation() throws {
        let (batched, serial) = try Self.makeBatchedAndSerialPair(
            seed: 169290,
            pattern: "ME*E",
            nRoutedExperts: 8,
            expertWidth: 64,
            topK: 6
        )
        quantize(model: batched, groupSize: 64, bits: 4, mode: .affine)
        quantize(model: serial, groupSize: 64, bits: 4, mode: .affine)
        try serial.update(parameters: batched.parameters(), verify: [.all])
        batched.train(false)
        serial.train(true)
        eval(batched, serial)

        batched.dflashTargetLayerIds = [0, 1, 2, 3]
        serial.dflashTargetLayerIds = [0, 1, 2, 3]
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true

        for width in [4, 8, 12] {
            let bCache = try batched.newCache(parameters: nil)
            let sCache = try serial.newCache(parameters: nil)
            let prompt = MLXArray([Int32(3), 8, 13]).reshaped(1, 3)
            eval(
                batched(LMInput.Text(tokens: prompt), cache: bCache, state: emitState).logits,
                serial(LMInput.Text(tokens: prompt), cache: sCache, state: emitState).logits
            )
            let tokens = (0 ..< width).map { Int32(20 + $0 * 2) }
            NemotronLightningModel.armRewind(in: bCache)
            let batchBefore = batched.compiledDecode.compiledBatchedArmedExecutions
            let got = batched(LMInput.Text(tokens: MLXArray(tokens).reshaped(1, width)), cache: bCache, state: emitState)
            let exp = Self.runSerialSteps(model: serial, tokens: tokens, cache: sCache, state: emitState)
            try Self.expectParity(got: got, expected: exp, tolerance: 5e-3)
            if Device.defaultDevice() == .gpu {
                #expect(batched.compiledDecode.compiledBatchedArmedExecutions - batchBefore == batched.compiledDecode.nonEmptySegmentCount)
            }
            #expect(trimPromptCache(bCache, numTokens: width - 1) == width - 1)
            NemotronLightningModel.disarmRewind(in: bCache)
        }

        try assertInvalidationRecompilesBatched(batched: batched, serial: serial, emitState: emitState)
    }

    private func assertInvalidationRecompilesBatched(
        batched: NemotronLightningModel,
        serial: NemotronLightningModel,
        emitState: LMOutput.State
    ) throws {
        let tokens: [Int32] = [9, 15, 21, 27]
        let preCache = try batched.newCache(parameters: nil)
        NemotronLightningModel.armRewind(in: preCache)
        let preOut = batched(LMInput.Text(tokens: MLXArray(tokens).reshaped(1, 4)), cache: preCache, state: emitState)
        eval(preOut.logits)
        NemotronLightningModel.disarmRewind(in: preCache)

        let invBefore = batched.compiledDecode.invalidationCount
        let scaledBatched = batched.parameters().mapValues { arr in
            arr.dtype.isFloatingPoint ? (arr * 1.25).asType(arr.dtype) : arr
        }
        let scaledSerial = serial.parameters().mapValues { arr in
            arr.dtype.isFloatingPoint ? (arr * 1.25).asType(arr.dtype) : arr
        }
        try batched.update(parameters: scaledBatched, verify: [.all])
        try serial.update(parameters: scaledSerial, verify: [.all])
        eval(batched, serial)
        #expect(batched.compiledDecode.invalidationCount > invBefore)
        #expect(!batched.compiledDecode.hasResolvedPlan)
        #expect(batched.compiledDecode.cachedRunnerCount == 0)

        let postCacheB = try batched.newCache(parameters: nil)
        let postCacheS = try serial.newCache(parameters: nil)
        NemotronLightningModel.armRewind(in: postCacheB)
        let batchBefore = batched.compiledDecode.compiledBatchedArmedExecutions
        let postGot = batched(LMInput.Text(tokens: MLXArray(tokens).reshaped(1, 4)), cache: postCacheB, state: emitState)
        let postExp = Self.runSerialSteps(model: serial, tokens: tokens, cache: postCacheS, state: emitState)
        try Self.expectParity(got: postGot, expected: postExp, tolerance: 5e-3)
        #expect(MLX.abs(postGot.logits.asType(.float32) - preOut.logits.asType(.float32)).max().item(Float.self) > 1e-4)
        if Device.defaultDevice() == .gpu {
            #expect(batched.compiledDecode.compiledBatchedArmedExecutions - batchBefore == batched.compiledDecode.nonEmptySegmentCount)
        }
        NemotronLightningModel.disarmRewind(in: postCacheB)
    }
}

extension NemotronBatchedVerify1692Tests {
    @Test("Edge cases: external probe, K == 1, K > maximumRewind, empty cache full rollback, CPU fallback, and lastRowLogitsOnly prefill parity")
    func edgeCasesFallbacksAndLastRowPrefillParity() throws {
        let (batched, serial) = try Self.makeBatchedAndSerialPair(seed: 169295, pattern: "M-E*ME")
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true

        try assertExternalProbeAndWidthEdges(batched: batched, serial: serial, emitState: emitState)
        try assertFreshCacheCPUAndLastRowPrefill(batched: batched, serial: serial, emitState: emitState)
    }

    private func assertExternalProbeAndWidthEdges(
        batched: NemotronLightningModel,
        serial: NemotronLightningModel,
        emitState: LMOutput.State
    ) throws {
        let probeTokens: [Int32] = [5, 11, 17, 23]
        let probeCache = try batched.newCache(parameters: nil)
        let serialProbeCache = try serial.newCache(parameters: nil)
        NemotronLightningModel.armRewind(in: probeCache)
        let extProbe = DFlash2AuxHiddenProbe(targetLayerIds: [0, 3], targetHiddenSize: 64, tapStyle: .output)
        let batchBeforeProbe = batched.compiledDecode.compiledBatchedArmedExecutions
        let probedOut = withBasaltForwardProbe(extProbe) {
            batched(LMInput.Text(tokens: MLXArray(probeTokens).reshaped(1, 4)), cache: probeCache, state: emitState)
        }
        serial.dflashTargetLayerIds = [0, 3]
        let expProbeOut = Self.runSerialSteps(model: serial, tokens: probeTokens, cache: serialProbeCache, state: emitState)
        try Self.expectParity(got: probedOut, expected: expProbeOut)
        #expect(batched.compiledDecode.compiledBatchedArmedExecutions == batchBeforeProbe)
        NemotronLightningModel.disarmRewind(in: probeCache)
        serial.dflashTargetLayerIds = nil

        let k1Cache = try batched.newCache(parameters: nil)
        let k1Ref = try serial.newCache(parameters: nil)
        NemotronLightningModel.armRewind(in: k1Cache)
        let batchBeforeK1 = batched.compiledDecode.compiledBatchedArmedExecutions
        let execBeforeK1 = batched.compiledDecode.compiledSegmentExecutions
        let k1Got = batched(LMInput.Text(tokens: MLXArray([Int32(19)]).reshaped(1, 1)), cache: k1Cache, state: emitState)
        let k1Exp = serial(LMInput.Text(tokens: MLXArray([Int32(19)]).reshaped(1, 1)), cache: k1Ref, state: emitState)
        try Self.expectParity(got: k1Got, expected: k1Exp)
        #expect(batched.compiledDecode.compiledBatchedArmedExecutions == batchBeforeK1)
        if Device.defaultDevice() == .gpu {
            #expect(batched.compiledDecode.compiledSegmentExecutions - execBeforeK1 == batched.compiledDecode.nonEmptySegmentCount)
        }
        #expect(trimPromptCache(k1Cache, numTokens: 1) == 1)
        NemotronLightningModel.disarmRewind(in: k1Cache)

        let overCache = try batched.newCache(parameters: nil)
        NemotronLightningModel.armRewind(in: overCache)
        let overTokens = MLXArray((0 ..< (NemotronMambaCache.maximumRewind + 1)).map { Int32(10 + $0) })
            .reshaped(1, NemotronMambaCache.maximumRewind + 1)
        let batchBeforeOver = batched.compiledDecode.compiledBatchedArmedExecutions
        let overOut = batched(LMInput.Text(tokens: overTokens), cache: overCache, state: emitState)
        eval(overOut.logits)
        #expect(overOut.logits.dim(1) == 0 && overOut.state == nil)
        #expect(batched.compiledDecode.compiledBatchedArmedExecutions == batchBeforeOver)
        #expect(overCache.allSatisfy { $0.offset == 0 })
        NemotronLightningModel.disarmRewind(in: overCache)
    }

    private func assertFreshCacheCPUAndLastRowPrefill(
        batched: NemotronLightningModel,
        serial: NemotronLightningModel,
        emitState: LMOutput.State
    ) throws {
        let freshB = try batched.newCache(parameters: nil)
        let freshS = try serial.newCache(parameters: nil)
        let four: [Int32] = [4, 9, 14, 19]
        NemotronLightningModel.armRewind(in: freshB)
        let freshGot = batched(LMInput.Text(tokens: MLXArray(four).reshaped(1, 4)), cache: freshB, state: emitState)
        let freshExp = Self.runSerialSteps(model: serial, tokens: four, cache: freshS, state: emitState)
        try Self.expectParity(got: freshGot, expected: freshExp)
        #expect(trimPromptCache(freshB, numTokens: 4) == 4)
        #expect(freshB.allSatisfy { $0.offset == 0 })
        #expect(freshB.compactMap { $0 as? NemotronMambaCache }.allSatisfy { $0[0] == nil && $0[1] == nil })
        NemotronLightningModel.disarmRewind(in: freshB)

        let cpuCache = try batched.newCache(parameters: nil)
        NemotronLightningModel.armRewind(in: cpuCache)
        let cpuBatchBefore = batched.compiledDecode.compiledBatchedArmedExecutions
        let cpuNil = Device.withDefaultDevice(.cpu) {
            batched.forwardCompiledArmedBatch(
                ids: MLXArray(four).reshaped(1, 4),
                cache: cpuCache,
                emitHidden: true,
                auxConfig: nil
            )
        }
        #expect(cpuNil == nil)
        #expect(batched.compiledDecode.compiledBatchedArmedExecutions == cpuBatchBefore)
        #expect(cpuCache.allSatisfy { $0.offset == 0 })
        NemotronLightningModel.disarmRewind(in: cpuCache)

        let prompt = MLXArray([Int32(2), 6, 10, 14, 18, 22])
        let prunedCache = try batched.newCache(parameters: nil)
        let fullCache = try batched.newCache(parameters: nil)
        var lastRowPrefill = PrefillParameters()
        lastRowPrefill.lastRowLogitsOnly = true
        let prepared = try batched.prepare(LMInput(tokens: prompt), cache: prunedCache, state: nil, prefill: lastRowPrefill)
        guard case .logits(let prunedOut) = prepared else {
            Issue.record("Expected lastRowLogitsOnly prepare to return .logits")
            return
        }
        let fullLogits = batched(prompt[.newAxis], cache: fullCache)
        eval(prunedOut.logits, fullLogits)
        #expect(prunedOut.logits.shape == [1, 1, 256])
        let lastFull = fullLogits[0..., (-1)..., 0...]
        #expect(MLX.abs(prunedOut.logits.asType(.float32) - lastFull.asType(.float32)).max().item(Float.self) <= 1e-5)
        try Self.expectMambaAndOffsetParity(lhsCache: prunedCache, rhsCache: fullCache)

        let emitCache = try batched.newCache(parameters: nil)
        let emitPrepared = try batched.prepare(LMInput(tokens: prompt), cache: emitCache, state: emitState, prefill: lastRowPrefill)
        if case .logits = emitPrepared {
            Issue.record("Expected emitting prepare to preserve .tokens path without pruning")
        }
    }

    @Test("Batched armed verify declines KIVI2BitKVCache across flush boundary so rejected tokens cannot poison earlier logits or trim (H4)")
    func kivi2DeclinesBatchedArmedVerifyAcrossFlushBoundary() throws {
        let (batched, serial) = try Self.makeBatchedAndSerialPair(seed: 16929)
        let kiviB = try batched.newCache(parameters: nil).map { entry -> any KVCache in
            type(of: entry) == KVCacheSimple.self
                ? KIVI2BitKVCache(residualWindowSize: 0, flushChunkSize: 4, precision: .fp16)
                : entry
        }
        let kiviS = try serial.newCache(parameters: nil).map { entry -> any KVCache in
            type(of: entry) == KVCacheSimple.self
                ? KIVI2BitKVCache(residualWindowSize: 0, flushChunkSize: 4, precision: .fp16)
                : entry
        }
        let prefill = MLXArray([Int32(3), 7, 11]).reshaped(1, 3)
        _ = batched(LMInput.Text(tokens: prefill), cache: kiviB, state: nil)
        _ = serial(LMInput.Text(tokens: prefill), cache: kiviS, state: nil)

        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true
        let verifyTokens: [Int32] = [15, 240]
        NemotronLightningModel.armRewind(in: kiviB)
        NemotronLightningModel.armRewind(in: kiviS)
        let beforeBatched = batched.compiledDecode.compiledBatchedArmedExecutions
        let got = batched(LMInput.Text(tokens: MLXArray(verifyTokens).reshaped(1, 2)), cache: kiviB, state: emitState)
        let exp = Self.runSerialSteps(model: serial, tokens: verifyTokens, cache: kiviS, state: emitState)
        #expect(batched.compiledDecode.compiledBatchedArmedExecutions == beforeBatched)
        try Self.expectParity(got: got, expected: exp, tolerance: 1e-4)

        #expect(trimPromptCache(kiviB, numTokens: 1) == 1)
        #expect(trimPromptCache(kiviS, numTokens: 1) == 1)
        NemotronLightningModel.disarmRewind(in: kiviB)
        NemotronLightningModel.disarmRewind(in: kiviS)
        let next = MLXArray([Int32(21)]).reshaped(1, 1)
        let afterB = batched(LMInput.Text(tokens: next), cache: kiviB, state: nil)
        let afterS = serial(LMInput.Text(tokens: next), cache: kiviS, state: nil)
        try Self.expectParity(got: afterB, expected: afterS, tolerance: 1e-4, expectHidden: false)
    }
}
