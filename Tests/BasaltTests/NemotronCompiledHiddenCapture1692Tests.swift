import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Nemotron compiled hidden-state capture for DFlash2 and MTP (#1692)", .serialized)
struct NemotronCompiledHiddenCapture1692Tests {
    private static func makeCompiledAndEagerPair(
        seed: UInt64,
        pattern: String = "M-E*ME",
        nRoutedExperts: Int = 8,
        expertWidth: Int = 32
    ) throws -> (compiled: NemotronLightningModel, eager: NemotronLightningModel) {
        let compiled = try TinyModel.makeNemotronCascade3(
            seed: seed,
            pattern: pattern,
            nRoutedExperts: nRoutedExperts,
            expertWidth: expertWidth
        )
        let eager = try TinyModel.makeNemotronCascade3(
            seed: seed,
            pattern: pattern,
            nRoutedExperts: nRoutedExperts,
            expertWidth: expertWidth
        )
        compiled.train(false)
        eager.train(true)
        eval(compiled, eager)
        return (compiled, eager)
    }

    private static func expectOutputParity(
        compiled: LMOutput,
        eager: LMOutput,
        tolerance: Float = 1e-3,
        expectHidden: Bool = true
    ) throws {
        eval(compiled.logits, eager.logits)
        let logitDiff = MLX.abs(compiled.logits.asType(.float32) - eager.logits.asType(.float32)).max().item(Float.self)
        #expect(logitDiff <= tolerance)
        #expect(argMax(compiled.logits, axis: -1).asArray(Int.self) == argMax(eager.logits, axis: -1).asArray(Int.self))
        if expectHidden {
            let compiledHidden = try #require(compiled.state?[mtpLastHiddenStatesKey])
            let eagerHidden = try #require(eager.state?[mtpLastHiddenStatesKey])
            eval(compiledHidden, eagerHidden)
            #expect(compiledHidden.shape == eagerHidden.shape)
            let hiddenDiff = MLX.abs(compiledHidden.asType(.float32) - eagerHidden.asType(.float32)).max().item(Float.self)
            #expect(hiddenDiff <= tolerance)
        } else {
            #expect(compiled.state?[mtpLastHiddenStatesKey] == nil)
            #expect(eager.state?[mtpLastHiddenStatesKey] == nil)
        }
    }

    @Test("Compiled final hidden-state capture matches eager RecordingRMSNorm across multi-step decode, armed verify, rewind, and state threading (#228)")
    func finalHiddenStateParityAndRewind() throws {
        let (compiled, eager) = try Self.makeCompiledAndEagerPair(seed: 169210, pattern: "M-E*ME")
        let compiledCache = try compiled.newCache(parameters: nil)
        let eagerCache = try eager.newCache(parameters: nil)
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true

        let prompt = MLXArray([Int32(3), 7, 11, 15]).reshaped(1, 4)
        let preC = compiled(LMInput.Text(tokens: prompt), cache: compiledCache, state: emitState)
        let preE = eager(LMInput.Text(tokens: prompt), cache: eagerCache, state: emitState)
        try Self.expectOutputParity(compiled: preC, eager: preE)

        let execBeforeSingle = compiled.compiledDecode.compiledSegmentExecutions
        for tok: Int32 in [19, 23] {
            let inp = MLXArray([tok]).reshaped(1, 1)
            let outC = compiled(LMInput.Text(tokens: inp), cache: compiledCache, state: emitState)
            let outE = eager(LMInput.Text(tokens: inp), cache: eagerCache, state: emitState)
            try Self.expectOutputParity(compiled: outC, eager: outE)
            #expect(outC.state?[mtpEmitFlagKey] == true)
        }
        if Device.defaultDevice() == .gpu {
            #expect(compiled.compiledDecode.compiledSegmentExecutions - execBeforeSingle == 2 * compiled.compiledDecode.nonEmptySegmentCount)
            #expect(eager.compiledDecode.compiledSegmentExecutions == 0)
        }

        NemotronLightningModel.armRewind(in: compiledCache)
        NemotronLightningModel.armRewind(in: eagerCache)
        let verifyTokens = MLXArray([Int32(27), 31, 35, 39]).reshaped(1, 4)
        let execBeforeArmed = compiled.compiledDecode.compiledSegmentExecutions
        let batchBeforeArmed = compiled.compiledDecode.compiledBatchedArmedExecutions
        let armC = compiled(LMInput.Text(tokens: verifyTokens), cache: compiledCache, state: emitState)
        let armE = eager(LMInput.Text(tokens: verifyTokens), cache: eagerCache, state: emitState)
        try Self.expectOutputParity(compiled: armC, eager: armE)
        #expect(armC.state?[mtpEmitFlagKey] == true)
        if Device.defaultDevice() == .gpu {
            #expect(compiled.compiledDecode.compiledSegmentExecutions - execBeforeArmed == compiled.compiledDecode.nonEmptySegmentCount)
            #expect(compiled.compiledDecode.compiledBatchedArmedExecutions - batchBeforeArmed == compiled.compiledDecode.nonEmptySegmentCount)
        }

        #expect(trimPromptCache(compiledCache, numTokens: 2) == 2)
        #expect(trimPromptCache(eagerCache, numTokens: 2) == 2)
        NemotronLightningModel.disarmRewind(in: compiledCache)
        NemotronLightningModel.disarmRewind(in: eagerCache)

        let contTok = MLXArray([Int32(43)]).reshaped(1, 1)
        let contC = compiled(LMInput.Text(tokens: contTok), cache: compiledCache, state: emitState)
        let contE = eager(LMInput.Text(tokens: contTok), cache: eagerCache, state: emitState)
        try Self.expectOutputParity(compiled: contC, eager: contE)

        var nonEmitState = LMOutput.State()
        nonEmitState[mtpEmitFlagKey] = false
        let plainC = compiled(LMInput.Text(tokens: MLXArray([Int32(47)]).reshaped(1, 1)), cache: compiledCache, state: nonEmitState)
        #expect(plainC.state?[mtpEmitFlagKey] == false)
    }

    @Test("Compiled DFlash2 aux hidden capture matches DFlash2AuxHiddenProbe across Mamba, MLP, MoE, Attention layers, rewind, and tapStyle (#228)", arguments: [DFlashTapStyle.output, DFlashTapStyle.blockInput])
    func dflash2AuxCaptureParityAllTapStyles(tapStyle: DFlashTapStyle) throws {
        let layerConfigs: [[Int]] = [[0, 1, 2, 3, 4, 5], [5, 3, 1], [3, 2, 3]]
        for targetLayerIds in layerConfigs {
            let (compiled, eager) = try Self.makeCompiledAndEagerPair(seed: 169220, pattern: "M-E*ME")
            compiled.dflashTargetLayerIds = targetLayerIds
            compiled.dflashTapStyle = tapStyle
            eager.dflashTargetLayerIds = targetLayerIds
            eager.dflashTapStyle = tapStyle

            let compiledCache = try compiled.newCache(parameters: nil)
            let eagerCache = try eager.newCache(parameters: nil)
            var emitState = LMOutput.State()
            emitState[mtpEmitFlagKey] = true

            let prompt = MLXArray([Int32(2), 6, 10]).reshaped(1, 3)
            let preC = compiled(LMInput.Text(tokens: prompt), cache: compiledCache, state: emitState)
            let preE = eager(LMInput.Text(tokens: prompt), cache: eagerCache, state: emitState)
            try Self.expectOutputParity(compiled: preC, eager: preE)

            let singleTok = MLXArray([Int32(14)]).reshaped(1, 1)
            let execBeforeSingle = compiled.compiledDecode.compiledSegmentExecutions
            let singleC = compiled(LMInput.Text(tokens: singleTok), cache: compiledCache, state: emitState)
            let singleE = eager(LMInput.Text(tokens: singleTok), cache: eagerCache, state: emitState)
            try Self.expectOutputParity(compiled: singleC, eager: singleE)
            #expect(singleC.state?[mtpLastHiddenStatesKey]?.shape == [1, 1, 64 * targetLayerIds.count])
            if Device.defaultDevice() == .gpu {
                #expect(compiled.compiledDecode.compiledSegmentExecutions - execBeforeSingle == compiled.compiledDecode.nonEmptySegmentCount)
                #expect(compiled.compiledDecode.cachedRunnerCount > 0)
            }

            NemotronLightningModel.armRewind(in: compiledCache)
            NemotronLightningModel.armRewind(in: eagerCache)
            let verifyBlock = MLXArray([Int32(18), 22, 26, 30]).reshaped(1, 4)
            let execBeforeVerify = compiled.compiledDecode.compiledSegmentExecutions
            let batchBeforeVerify = compiled.compiledDecode.compiledBatchedArmedExecutions
            let verC = compiled(LMInput.Text(tokens: verifyBlock), cache: compiledCache, state: emitState)
            let verE = eager(LMInput.Text(tokens: verifyBlock), cache: eagerCache, state: emitState)
            try Self.expectOutputParity(compiled: verC, eager: verE)
            #expect(verC.state?[mtpLastHiddenStatesKey]?.shape == [1, 4, 64 * targetLayerIds.count])
            if Device.defaultDevice() == .gpu {
                #expect(compiled.compiledDecode.compiledSegmentExecutions - execBeforeVerify == compiled.compiledDecode.nonEmptySegmentCount)
                #expect(compiled.compiledDecode.compiledBatchedArmedExecutions - batchBeforeVerify == compiled.compiledDecode.nonEmptySegmentCount)
                #expect(eager.compiledDecode.compiledSegmentExecutions == 0)
            }

            #expect(trimPromptCache(compiledCache, numTokens: 2) == 2)
            #expect(trimPromptCache(eagerCache, numTokens: 2) == 2)
            let replayBlock = MLXArray([Int32(34), 38]).reshaped(1, 2)
            let repC = compiled(LMInput.Text(tokens: replayBlock), cache: compiledCache, state: emitState)
            let repE = eager(LMInput.Text(tokens: replayBlock), cache: eagerCache, state: emitState)
            try Self.expectOutputParity(compiled: repC, eager: repE)
            NemotronLightningModel.disarmRewind(in: compiledCache)
            NemotronLightningModel.disarmRewind(in: eagerCache)
        }
    }
}

extension NemotronCompiledHiddenCapture1692Tests {
    @Test("Quantized 4-bit MoE and EAGLE-3 armed verify capture match eager within tolerance (#228)")
    func quantizedMoEAndEagle3CompiledCaptureParity() throws {
        let (compiled, eager) = try Self.makeCompiledAndEagerPair(
            seed: 169230,
            pattern: "ME*E",
            nRoutedExperts: 8,
            expertWidth: 64
        )
        quantize(model: compiled, groupSize: 64, bits: 4, mode: .affine)
        quantize(model: eager, groupSize: 64, bits: 4, mode: .affine)
        try eager.update(parameters: compiled.parameters(), verify: [.all])
        compiled.train(false)
        eager.train(true)
        eval(compiled, eager)

        let eagleCfg = EAGLE3LayerTapConfig(lowLayer: 0, midLayer: 2, highLayer: 3)
        compiled.eagle3TapConfig = eagleCfg
        eager.eagle3TapConfig = eagleCfg

        let compiledCache = try compiled.newCache(parameters: nil)
        let eagerCache = try eager.newCache(parameters: nil)
        let prompt = MLXArray([Int32(4), 8, 12]).reshaped(1, 3)
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true
        eval(
            compiled(LMInput.Text(tokens: prompt), cache: compiledCache, state: emitState).logits,
            eager(LMInput.Text(tokens: prompt), cache: eagerCache, state: emitState).logits
        )

        NemotronLightningModel.armRewind(in: compiledCache)
        NemotronLightningModel.armRewind(in: eagerCache)
        let verify = MLXArray([Int32(16), 20, 24, 28]).reshaped(1, 4)
        let execBefore = compiled.compiledDecode.compiledSegmentExecutions
        let batchBefore = compiled.compiledDecode.compiledBatchedArmedExecutions
        let outC = compiled(LMInput.Text(tokens: verify), cache: compiledCache, state: emitState)
        let outE = eager(LMInput.Text(tokens: verify), cache: eagerCache, state: emitState)
        try Self.expectOutputParity(compiled: outC, eager: outE, tolerance: 5e-3)
        #expect(outC.state?[mtpLastHiddenStatesKey]?.shape == [1, 4, 192])
        if Device.defaultDevice() == .gpu {
            #expect(compiled.compiledDecode.compiledSegmentExecutions - execBefore == compiled.compiledDecode.nonEmptySegmentCount)
            #expect(compiled.compiledDecode.compiledBatchedArmedExecutions - batchBefore == compiled.compiledDecode.nonEmptySegmentCount)
        }
        NemotronLightningModel.disarmRewind(in: compiledCache)
        NemotronLightningModel.disarmRewind(in: eagerCache)
    }

    @Test("invalidateCompiledTraces resets cached capture runners and recompiles cleanly after weight updates (DJ-13)")
    func invalidationResetsCaptureRunnersAndRecompiles() throws {
        let (compiled, eager) = try Self.makeCompiledAndEagerPair(seed: 169240, pattern: "M-E*ME")
        compiled.dflashTargetLayerIds = [0, 1, 3, 5]
        eager.dflashTargetLayerIds = [0, 1, 3, 5]

        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true
        let token = MLXArray([Int32(9)]).reshaped(1, 1)
        let beforeOut = compiled(LMInput.Text(tokens: token), cache: try compiled.newCache(parameters: nil), state: emitState)
        let beforeHidden = try #require(beforeOut.state?[mtpLastHiddenStatesKey])
        eval(beforeOut.logits, beforeHidden)
        if Device.defaultDevice() == .gpu {
            #expect(compiled.compiledDecode.hasResolvedPlan)
            #expect(compiled.compiledDecode.cachedRunnerCount > 0)
            #expect(compiled.compiledDecode.compiledSegmentExecutions > 0)
        }

        let invBefore = compiled.compiledDecode.invalidationCount
        compiled.invalidateCompiledTraces()
        #expect(compiled.compiledDecode.invalidationCount > invBefore)
        #expect(!compiled.compiledDecode.hasResolvedPlan)
        #expect(compiled.compiledDecode.cachedRunnerCount == 0)

        let scaledCompiled = compiled.parameters().mapValues { $0 * 1.25 }
        let scaledEager = eager.parameters().mapValues { $0 * 1.25 }
        try compiled.update(parameters: scaledCompiled, verify: [.all])
        try eager.update(parameters: scaledEager, verify: [.all])
        eval(compiled, eager)

        let execBeforeReload = compiled.compiledDecode.compiledSegmentExecutions
        let afterC = compiled(LMInput.Text(tokens: token), cache: try compiled.newCache(parameters: nil), state: emitState)
        let afterE = eager(LMInput.Text(tokens: token), cache: try eager.newCache(parameters: nil), state: emitState)
        try Self.expectOutputParity(compiled: afterC, eager: afterE)
        let afterHidden = try #require(afterC.state?[mtpLastHiddenStatesKey])
        eval(afterHidden)
        #expect(MLX.abs(afterHidden.asType(.float32) - beforeHidden.asType(.float32)).max().item(Float.self) > 1e-4)
        if Device.defaultDevice() == .gpu {
            #expect(compiled.compiledDecode.hasResolvedPlan)
            #expect(compiled.compiledDecode.cachedRunnerCount > 0)
            #expect(compiled.compiledDecode.compiledSegmentExecutions > execBeforeReload)
        }
    }
}

extension NemotronCompiledHiddenCapture1692Tests {
    @Test("Out-of-range or empty targetLayerIds, training mode, external probes, CPU device, and mismatched caches match eager safely")
    func edgeCasesAndFallbacksMatchEagerWithoutCacheCorruption() throws {
        let (compiled, eager) = try Self.makeCompiledAndEagerPair(seed: 169250, pattern: "ME*E")
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true

        for invalidIDs in [[0, 99], [-1, 2], [99]] {
            compiled.dflashTargetLayerIds = invalidIDs
            eager.dflashTargetLayerIds = invalidIDs
            let cCache = try compiled.newCache(parameters: nil)
            let eCache = try eager.newCache(parameters: nil)
            NemotronLightningModel.armRewind(in: cCache)
            NemotronLightningModel.armRewind(in: eCache)
            let step = MLXArray([Int32(5), 11]).reshaped(1, 2)
            let outC = compiled(LMInput.Text(tokens: step), cache: cCache, state: emitState)
            let outE = eager(LMInput.Text(tokens: step), cache: eCache, state: emitState)
            try Self.expectOutputParity(compiled: outC, eager: outE, expectHidden: false)
            #expect(cCache.map(\.offset) == eCache.map(\.offset))
            NemotronLightningModel.disarmRewind(in: cCache)
            NemotronLightningModel.disarmRewind(in: eCache)
        }

        compiled.dflashTargetLayerIds = []
        eager.dflashTargetLayerIds = []
        let emptyC = compiled(LMInput.Text(tokens: MLXArray([Int32(7)]).reshaped(1, 1)), cache: try compiled.newCache(parameters: nil), state: emitState)
        let emptyE = eager(LMInput.Text(tokens: MLXArray([Int32(7)]).reshaped(1, 1)), cache: try eager.newCache(parameters: nil), state: emitState)
        try Self.expectOutputParity(compiled: emptyC, eager: emptyE, expectHidden: true)

        compiled.dflashTargetLayerIds = [0, 1, 2, 3]
        eager.dflashTargetLayerIds = [0, 1, 2, 3]
        try assertFallbackGuards(compiled: compiled, eager: eager, emitState: emitState)
    }

    private func assertFallbackGuards(
        compiled: NemotronLightningModel,
        eager: NemotronLightningModel,
        emitState: LMOutput.State
    ) throws {
        let tok = MLXArray([Int32(13)]).reshaped(1, 1)
        compiled.train(true)
        let execBeforeTrain = compiled.compiledDecode.compiledSegmentExecutions
        let trainC = compiled(LMInput.Text(tokens: tok), cache: try compiled.newCache(parameters: nil), state: emitState)
        let trainE = eager(LMInput.Text(tokens: tok), cache: try eager.newCache(parameters: nil), state: emitState)
        try Self.expectOutputParity(compiled: trainC, eager: trainE)
        #expect(compiled.compiledDecode.compiledSegmentExecutions == execBeforeTrain)
        compiled.train(false)

        let extProbe = DFlash2AuxHiddenProbe(targetLayerIds: [0, 2], targetHiddenSize: 64, tapStyle: .output)
        let extCache = try compiled.newCache(parameters: nil)
        let execBeforeProbe = compiled.compiledDecode.compiledSegmentExecutions
        let probedOut = withBasaltForwardProbe(extProbe) {
            compiled(LMInput.Text(tokens: tok), cache: extCache, state: emitState)
        }
        eval(probedOut.logits)
        #expect(compiled.compiledDecode.compiledSegmentExecutions == execBeforeProbe)
        #expect(extProbe.capturedByLayer[0]?.shape == [1, 1, 64])
        #expect(extProbe.capturedByLayer[2]?.shape == [1, 1, 64])

        let cpuCache = try compiled.newCache(parameters: nil)
        let execBeforeCPU = compiled.compiledDecode.compiledSegmentExecutions
        let cpuNil = Device.withDefaultDevice(.cpu) {
            compiled.forwardCompiledSingleToken(
                ids: tok,
                cache: cpuCache,
                emitHidden: true,
                auxConfig: compiled.resolveAuxCaptureConfig()
            )
        }
        #expect(cpuNil == nil)
        #expect(compiled.compiledDecode.compiledSegmentExecutions == execBeforeCPU)
        #expect(cpuCache.allSatisfy { $0.offset == 0 })

        let shortCache = Array(try compiled.newCache(parameters: nil).dropLast())
        let execBeforeShort = compiled.compiledDecode.compiledSegmentExecutions
        let shortNil = compiled.forwardCompiledSingleToken(
            ids: tok,
            cache: shortCache,
            emitHidden: true,
            auxConfig: compiled.resolveAuxCaptureConfig()
        )
        #expect(shortNil == nil)
        #expect(compiled.compiledDecode.compiledSegmentExecutions == execBeforeShort)
        #expect(shortCache.allSatisfy { $0.offset == 0 })
    }
}

extension NemotronCompiledHiddenCapture1692Tests {
    @Test("Switching tapStyle between output and blockInput reuses compiled segment runners with exact parity")
    func switchingTapStyleReusesCompiledRunner() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (compiled, eager) = try Self.makeCompiledAndEagerPair(seed: 169299, pattern: "M-E*ME")
        compiled.dflashTargetLayerIds = [1, 4]
        eager.dflashTargetLayerIds = [1, 4]
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true

        compiled.dflashTapStyle = .output
        eager.dflashTapStyle = .output
        let tok = MLXArray([Int32(9)]).reshaped(1, 1)
        let outC1 = compiled(LMInput.Text(tokens: tok), cache: try compiled.newCache(parameters: nil), state: emitState)
        let outE1 = eager(LMInput.Text(tokens: tok), cache: try eager.newCache(parameters: nil), state: emitState)
        try Self.expectOutputParity(compiled: outC1, eager: outE1)
        let runnersAfterOutput = compiled.compiledDecode.cachedRunnerCount
        #expect(runnersAfterOutput > 0)

        compiled.dflashTapStyle = .blockInput
        eager.dflashTapStyle = .blockInput
        let outC2 = compiled(LMInput.Text(tokens: tok), cache: try compiled.newCache(parameters: nil), state: emitState)
        let outE2 = eager(LMInput.Text(tokens: tok), cache: try eager.newCache(parameters: nil), state: emitState)
        try Self.expectOutputParity(compiled: outC2, eager: outE2)
        #expect(compiled.compiledDecode.cachedRunnerCount == runnersAfterOutput)
    }
}
