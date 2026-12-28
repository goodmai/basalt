import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct LiveParityPair {
    let fused: NemotronLightningModel
    let unfused: NemotronLightningModel
    let stock: NemotronHModel
    let mambaLayerCount: Int
}

private struct DecodeContinuationSpec {
    let seedToken: Int32
    let fusedCache: [KVCache]
    let unfusedCache: [KVCache]
    let stockCache: [KVCache]
    let prefillLen: Int
    let dtype: DType
    let tolerance: Float
}

@Suite("Nemotron live fused SSM prefill parity, state continuity, and native telemetry (#1692)", .serialized)
struct NemotronFusedSSMPrefillLiveParityTests {
    @Test("Rank-one IDs preserve logits and Mamba state on the unfused stock fallback")
    func unfusedRankOneFallback() throws {
        let pair = try Self.makeParityPair(seed: 1692501, pattern: "M-E*ME", dtype: .float32)
        let actualCache = try pair.unfused.newCache(parameters: nil)
        let stockCache = try pair.stock.newCache(parameters: nil)
        var offset = 0
        for length in [17, 1] {
            let ids = Self.makePromptTokens(batch: 1, seqLen: length, vocabSize: pair.fused.vocabularySize, offset: offset)
            let actual = pair.unfused(ids.squeezed(axis: 0), cache: actualCache)
            let expected = pair.stock(ids, cache: stockCache).squeezed(axis: 0)
            eval(actual, expected)
            try #require(actual.shape == expected.shape)
            Self.expectLogitsParity(actual, expected, tolerance: 1e-4, label: "fallback-T\(length)")
            offset += length
            try Self.expectMambaCacheParity(fusedCache: actualCache, refCache: stockCache, expectedOffset: offset, tolerance: 1e-4)
        }
    }

    @Test(
        "Live fused SSM prefill (T=16, 23, 64) + 4 single-token decode steps match stock unfused logits, argmax, and SSM cache state (#228)",
        arguments: [DType.float32, .float16, .bfloat16]
    )
    func livePrefillAndDecodeParityAcrossDTypesAndLengths(dtype: DType) throws {
        let tol: Float = switch dtype {
        case .float32: 1e-4
        case .float16: 1.5e-2
        default: 1e-1
        }
        let pair = try Self.makeParityPair(seed: 1692101, pattern: "M-E*ME", dtype: dtype)
        for seqLen in [16, 23, 64] {
            try Self.verifyPrefillAndFourDecodeSteps(
                pair: pair,
                seqLen: seqLen,
                dtype: dtype,
                tolerance: tol
            )
        }
    }

    @Test("Live prefill reports nemotron_fused_ssm_prefill hits to global native_kernel_status (/api/v1/stats) with zero silent fallback")
    func globalNativeKernelStatusReportsPrefillHitsWithoutSilentFallback() throws {
        let pair = try Self.makeParityPair(seed: 1692199, pattern: "M-E*ME", dtype: .float32)
        let prompt = Self.makePromptTokens(batch: 1, seqLen: 16, vocabSize: pair.fused.vocabularySize, offset: 3)
        let cache = try pair.fused.newCache(parameters: nil)
        let beforeHits = Self.nativeStatusEntry(in: native_kernel_status())?.hitCount ?? 0
        let pre = pair.fused(prompt, cache: cache)
        eval(pre)
        let after = native_kernel_status()
        if Device.defaultDevice() == .gpu {
            let entry = try #require(Self.nativeStatusEntry(in: after))
            #expect(entry.category == NemotronFusedSSMPrefillKernel.kernelStatusCategory)
            #expect(entry.uses64BitOffsets)
            #expect(entry.fallbackCount == 0)
            #expect(entry.state == .loaded)
            #expect(entry.hitCount >= beforeHits + UInt64(2 * pair.mambaLayerCount))
        }
    }

    @Test("Multi-chunk prepare prefill, batched B=2, 1D input, stateless nil cache, and MTP/DFlash2/EAGLE-3 emitting prefill match stock (#228)")
    func multiChunkBatchedAndEmittingPrefillParity() throws {
        let pair = try Self.makeParityPair(seed: 1692201, pattern: "M-E*ME", dtype: .float32)
        try Self.verifyMultiChunkPreparePrefill(pair: pair, totalLen: 39, stepSize: 16, tolerance: 1e-4)
        try Self.verifyBatchedOneDAndStatelessPrefill(pair: pair, tolerance: 1e-4)
        try Self.verifyEmittingHiddenAndAuxPrefill(pair: pair, tolerance: 1e-4)
    }

    @Test("Quantized 4-bit, dense NemotronH, and grouped-MoE Nemotron models match stock across fused prefill and 4 decode steps (#228)")
    func quantizedDenseAndGroupedMoEPrefillParity() throws {
        try Self.verifyQuantized4BitPrefillParity(tolerance: 1e-3)
        try Self.verifyConfigFamilyPrefillParity(configJSON: TinyModel.Family.nemotronH.config, seed: 1692302, mambaLayers: 2)
        try Self.verifyConfigFamilyPrefillParity(configJSON: TinyModel.Family.sigmoidMoe.config, seed: 1692303, mambaLayers: 1)
    }

    @Test("Ineligible prefill paths fall back cleanly without spurious hits or silent fallback, and DJ-13 invalidation rebuilds cleanly")
    func ineligiblePathsAndDJ13Invalidation() throws {
        let pair = try Self.makeParityPair(seed: 1692401, pattern: "ME*EM", dtype: .float32)
        try Self.verifyIneligibleGuards(pair: pair)
        try Self.verifyInvalidationAfterWeightUpdate(pair: pair)
    }
}

extension NemotronFusedSSMPrefillLiveParityTests {
    private static func makeParityPair(
        seed: UInt64,
        pattern: String,
        dtype: DType,
        nRoutedExperts: Int = 8,
        expertWidth: Int = 32
    ) throws -> LiveParityPair {
        let fused = try TinyModel.makeNemotronCascade3(
            seed: seed,
            pattern: pattern,
            nRoutedExperts: nRoutedExperts,
            expertWidth: expertWidth
        )
        try castParameters(fused, to: dtype)
        let unfused = try TinyModel.makeNemotronCascade3(
            seed: seed,
            pattern: pattern,
            nRoutedExperts: nRoutedExperts,
            expertWidth: expertWidth
        )
        try unfused.update(parameters: fused.parameters(), verify: [.all])
        let stock = NemotronHModel(fused.configuration)
        try stock.update(parameters: fused.parameters(), verify: [.all])
        fused.train(false)
        unfused.train(false)
        stock.train(false)
        fused.allowFusedSSMPrefill = true
        unfused.allowFusedSSMPrefill = false
        eval(fused, unfused, stock)
        let mambaCount = pattern.filter { $0 == "M" }.count
        return LiveParityPair(fused: fused, unfused: unfused, stock: stock, mambaLayerCount: mambaCount)
    }

    private static func castParameters(_ model: NemotronLightningModel, to dtype: DType) throws {
        guard dtype != .float32 else { return }
        let predicate = model.castPredicate
        let cast = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { key, value in
            let shouldCast = predicate?(key) ?? true
            return (key, (shouldCast && value.dtype.isFloatingPoint) ? value.asType(dtype) : value)
        })
        try model.update(parameters: ModuleParameters.unflattened(cast), verify: [.all])
    }

    private static func makePromptTokens(batch: Int, seqLen: Int, vocabSize: Int, offset: Int = 3) -> MLXArray {
        var ids: [Int32] = []
        ids.reserveCapacity(batch * seqLen)
        for idx in 0 ..< (batch * seqLen) {
            ids.append(Int32((idx * 17 + offset) % vocabSize))
        }
        return MLXArray(ids).reshaped(batch, seqLen)
    }

    private static func nativeStatusEntry(in snap: NativeKernelStatusSnapshot) -> NativeKernelEntry? {
        snap.kernels.first { $0.name == NemotronFusedSSMPrefillKernel.kernelStatusName }
    }

    private static func expectMambaCacheParity(
        fusedCache: [KVCache],
        refCache: [KVCache],
        expectedOffset: Int,
        tolerance: Float
    ) throws {
        #expect(fusedCache.count == refCache.count)
        for (lhs, rhs) in zip(fusedCache, refCache) {
            #expect(lhs.offset == expectedOffset)
            if let lm = NemotronLightningModel.unwrapMambaCache(lhs),
               let rm = NemotronLightningModel.unwrapMambaCache(rhs)
            {
                if rhs is NemotronMambaCache {
                    #expect(rhs.offset == expectedOffset)
                }
                let lConv = try #require(lm[0])
                let rConv = try #require(rm[0])
                let lSSM = try #require(lm[1])
                let rSSM = try #require(rm[1])
                eval(lConv, rConv, lSSM, rSSM)
                #expect(lConv.shape == rConv.shape && lConv.dtype == rConv.dtype)
                #expect(lSSM.shape == rSSM.shape && lSSM.dtype == rSSM.dtype)
                let convDiff = MLX.abs(lConv.asType(.float32) - rConv.asType(.float32)).max().item(Float.self)
                let ssmDiff = MLX.abs(lSSM.asType(.float32) - rSSM.asType(.float32)).max().item(Float.self)
                #expect(convDiff <= tolerance, "convState maxAbs \(convDiff) > \(tolerance)")
                #expect(ssmDiff <= tolerance, "ssmState maxAbs \(ssmDiff) > \(tolerance)")
            } else {
                #expect(lhs.offset == rhs.offset)
            }
        }
    }
}

extension NemotronFusedSSMPrefillLiveParityTests {
    private static func verifyPrefillAndFourDecodeSteps(
        pair: LiveParityPair,
        seqLen: Int,
        dtype: DType,
        tolerance: Float
    ) throws {
        let prompt = makePromptTokens(batch: 1, seqLen: seqLen, vocabSize: pair.fused.vocabularySize, offset: seqLen)
        let fusedCache = try pair.fused.newCache(parameters: nil)
        let unfusedCache = try pair.unfused.newCache(parameters: nil)
        let stockCache = try pair.stock.newCache(parameters: nil)

        let prefillRegistry = NativeKernelStatusRegistry()
        let (fusedPre, prefillTelemetry) = NemotronFusedSSMPrefillKernel.withTelemetryScope(registry: prefillRegistry) {
            pair.fused(prompt, cache: fusedCache)
        }
        let unfusedPre = pair.unfused(prompt, cache: unfusedCache)
        let stockPre = pair.stock(prompt, cache: stockCache)
        eval(fusedPre, unfusedPre, stockPre)

        expectPrefillTelemetry(
            mambaLayers: pair.mambaLayerCount,
            telemetry: prefillTelemetry,
            nativeSnap: prefillRegistry.snapshot()
        )
        expectLogitsParity(fusedPre, unfusedPre, tolerance: tolerance, label: "prefill-unfused T=\(seqLen) \(dtype)")
        expectLogitsParity(fusedPre, stockPre, tolerance: tolerance, label: "prefill-stock T=\(seqLen) \(dtype)")
        try expectMambaCacheParity(fusedCache: fusedCache, refCache: unfusedCache, expectedOffset: seqLen, tolerance: tolerance)
        try expectMambaCacheParity(fusedCache: fusedCache, refCache: stockCache, expectedOffset: seqLen, tolerance: tolerance)

        try verifyFourDecodeSteps(
            pair: pair,
            spec: DecodeContinuationSpec(
                seedToken: fusedPre[0, -1].argMax().item(Int32.self),
                fusedCache: fusedCache,
                unfusedCache: unfusedCache,
                stockCache: stockCache,
                prefillLen: seqLen,
                dtype: dtype,
                tolerance: tolerance
            )
        )
    }

    private static func expectPrefillTelemetry(
        mambaLayers: Int,
        telemetry: NemotronFusedSSMPrefillTelemetry,
        nativeSnap: NativeKernelStatusSnapshot
    ) {
        if Device.defaultDevice() == .gpu {
            #expect(telemetry.convSiluHits == mambaLayers)
            #expect(telemetry.dtDecayHits == mambaLayers)
            #expect(telemetry.totalFallbacks == 0)
            let entry = nativeStatusEntry(in: nativeSnap)
            #expect(entry != nil)
            #expect(entry?.category == NemotronFusedSSMPrefillKernel.kernelStatusCategory)
            #expect(entry?.uses64BitOffsets == true)
            #expect(entry?.fallbackCount == 0)
            #expect(entry?.state == .loaded)
            #expect(entry?.hitCount == UInt64(2 * mambaLayers))
            #expect(!nativeSnap.silentFallbackDetected)
        }
    }

    private static func verifyFourDecodeSteps(
        pair: LiveParityPair,
        spec: DecodeContinuationSpec
    ) throws {
        let decodeRegistry = NativeKernelStatusRegistry()
        let (_, decodeTelemetry) = NemotronFusedSSMPrefillKernel.withTelemetryScope(registry: decodeRegistry) {
            var nextTok = spec.seedToken
            for step in 0 ..< 4 {
                let inp = MLXArray([nextTok]).reshaped(1, 1)
                let fLogits = pair.fused(inp, cache: spec.fusedCache)
                let uLogits = pair.unfused(inp, cache: spec.unfusedCache)
                let sLogits = pair.stock(inp, cache: spec.stockCache)
                eval(fLogits, uLogits, sLogits)
                expectLogitsParity(
                    fLogits,
                    uLogits,
                    tolerance: spec.tolerance,
                    label: "decode-unfused step=\(step) T=\(spec.prefillLen) \(spec.dtype)"
                )
                let fTok = fLogits[0, -1].argMax().item(Int32.self)
                let sTok = sLogits[0, -1].argMax().item(Int32.self)
                #expect(fTok == sTok, "decode argmax mismatch vs stock at step=\(step) T=\(spec.prefillLen) \(spec.dtype)")
                if spec.dtype == .float32 {
                    expectLogitsParity(
                        fLogits,
                        sLogits,
                        tolerance: spec.tolerance,
                        label: "decode-stock step=\(step) T=\(spec.prefillLen)"
                    )
                }
                nextTok = fTok
            }
        }
        let decodeNative = decodeRegistry.snapshot()
        #expect(decodeTelemetry.totalHits == 0)
        #expect(decodeTelemetry.totalFallbacks == 0)
        #expect(nativeStatusEntry(in: decodeNative) == nil)
        #expect(decodeNative.customKernelFallbacks == 0)

        try expectMambaCacheParity(
            fusedCache: spec.fusedCache,
            refCache: spec.unfusedCache,
            expectedOffset: spec.prefillLen + 4,
            tolerance: spec.tolerance
        )
        if spec.dtype == .float32 {
            try expectMambaCacheParity(
                fusedCache: spec.fusedCache,
                refCache: spec.stockCache,
                expectedOffset: spec.prefillLen + 4,
                tolerance: spec.tolerance
            )
        }
    }

    private static func expectLogitsParity(_ got: MLXArray, _ expected: MLXArray, tolerance: Float, label: String) {
        #expect(got.shape == expected.shape, "\(label) shape mismatch")
        let gotF = got.asType(.float32)
        let expF = expected.asType(.float32)
        let maxDiff = MLX.abs(gotF - expF).max().item(Float.self)
        #expect(maxDiff <= tolerance, "\(label) maxAbs \(maxDiff) > \(tolerance)")
        let gotIds = argMax(got, axis: -1).asArray(Int.self)
        let expIds = argMax(expected, axis: -1).asArray(Int.self)
        if got.dtype == .bfloat16, gotIds != expIds {
            let expRows = expF.reshaped(-1, expected.dim(-1))
            for row in 0 ..< gotIds.count where gotIds[row] != expIds[row] {
                let rv = expRows[row].asArray(Float.self)
                let gap = rv[expIds[row]] - rv[gotIds[row]]
                #expect(gap <= 2.0 * maxDiff, "\(label) non-tie BF16 argmax mismatch at row \(row): gap \(gap) > 2*maxDiff \(2.0 * maxDiff)")
            }
        } else {
            #expect(gotIds == expIds, "\(label) argmax mismatch")
        }
    }
}

extension NemotronFusedSSMPrefillLiveParityTests {
    private static func verifyMultiChunkPreparePrefill(
        pair: LiveParityPair,
        totalLen: Int,
        stepSize: Int,
        tolerance: Float
    ) throws {
        let prompt2D = makePromptTokens(batch: 1, seqLen: totalLen, vocabSize: pair.fused.vocabularySize, offset: 11)
        let prompt1D = prompt2D.squeezed(axis: 0)
        let fusedCache = try pair.fused.newCache(parameters: nil)
        let stockCache = try pair.stock.newCache(parameters: nil)
        let prefillParams = BasaltPrefillCompatibility.makeParameters(stepSize: stepSize, lastRowLogitsOnly: true)
        let registry = NativeKernelStatusRegistry()
        let (prep, telemetry) = try NemotronFusedSSMPrefillKernel.withTelemetryScope(registry: registry) {
            try pair.fused.prepare(LMInput(tokens: prompt1D), cache: fusedCache, state: nil, prefill: prefillParams)
        }
        let fusedLastLogits: MLXArray
        switch prep {
        case .logits(let out):
            fusedLastLogits = out.logits
        case .tokens(let tail):
            let ids = tail.tokens.ndim == 1 ? tail.tokens[.newAxis] : tail.tokens
            fusedLastLogits = pair.fused(ids, cache: fusedCache)[0..., (-1)..., 0...]
        }
        let stockFull = pair.stock(prompt2D, cache: stockCache)
        let stockLastLogits = stockFull[0..., (-1)..., 0...]
        eval(fusedLastLogits, stockLastLogits)
        if Device.defaultDevice() == .gpu {
            #expect(telemetry.convSiluHits >= 2 * pair.mambaLayerCount)
            #expect(telemetry.dtDecayHits >= 2 * pair.mambaLayerCount)
            #expect(telemetry.totalFallbacks == 0)
            #expect(!registry.snapshot().silentFallbackDetected)
        }
        expectLogitsParity(fusedLastLogits, stockLastLogits, tolerance: tolerance, label: "prepare-multi-chunk")
        try expectMambaCacheParity(fusedCache: fusedCache, refCache: stockCache, expectedOffset: totalLen, tolerance: tolerance)

        var tok = fusedLastLogits[0, -1].argMax().item(Int32.self)
        for step in 0 ..< 4 {
            let inp = MLXArray([tok]).reshaped(1, 1)
            let f = pair.fused(inp, cache: fusedCache)
            let s = pair.stock(inp, cache: stockCache)
            eval(f, s)
            expectLogitsParity(f, s, tolerance: tolerance, label: "prepare-decode-\(step)")
            tok = f[0, -1].argMax().item(Int32.self)
        }
        try expectMambaCacheParity(fusedCache: fusedCache, refCache: stockCache, expectedOffset: totalLen + 4, tolerance: tolerance)
    }

    private static func verifyBatchedOneDAndStatelessPrefill(pair: LiveParityPair, tolerance: Float) throws {
        let batched = makePromptTokens(batch: 2, seqLen: 23, vocabSize: pair.fused.vocabularySize, offset: 5)
        let fBatchCache = try pair.fused.newCache(parameters: nil)
        let sBatchCache = try pair.stock.newCache(parameters: nil)
        let fBatch = pair.fused(batched, cache: fBatchCache)
        let sBatch = pair.stock(batched, cache: sBatchCache)
        eval(fBatch, sBatch)
        expectLogitsParity(fBatch, sBatch, tolerance: tolerance, label: "batched-B2-T23")
        try expectMambaCacheParity(fusedCache: fBatchCache, refCache: sBatchCache, expectedOffset: 23, tolerance: tolerance)

        let oneD = makePromptTokens(batch: 1, seqLen: 17, vocabSize: pair.fused.vocabularySize, offset: 7).squeezed(axis: 0)
        let f1D = pair.fused(oneD, cache: try pair.fused.newCache(parameters: nil))
        let s1D = pair.stock(oneD[.newAxis], cache: try pair.stock.newCache(parameters: nil)).squeezed(axis: 0)
        eval(f1D, s1D)
        expectLogitsParity(f1D, s1D, tolerance: tolerance, label: "1D-T17")

        let stateless = makePromptTokens(batch: 1, seqLen: 19, vocabSize: pair.fused.vocabularySize, offset: 9)
        let fNil = pair.fused(stateless, cache: nil)
        let sNil = pair.stock(stateless, cache: nil)
        eval(fNil, sNil)
        expectLogitsParity(fNil, sNil, tolerance: tolerance, label: "stateless-nil-cache")
    }

    private static func verifyEmittingHiddenAndAuxPrefill(pair: LiveParityPair, tolerance: Float) throws {
        let prompt = makePromptTokens(batch: 1, seqLen: 23, vocabSize: pair.fused.vocabularySize, offset: 13)
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true

        let fMTP = pair.fused(LMInput.Text(tokens: prompt), cache: try pair.fused.newCache(parameters: nil), state: emitState)
        let uMTP = pair.unfused(LMInput.Text(tokens: prompt), cache: try pair.unfused.newCache(parameters: nil), state: emitState)
        let fHid = try #require(fMTP.state?[mtpLastHiddenStatesKey])
        let uHid = try #require(uMTP.state?[mtpLastHiddenStatesKey])
        eval(fMTP.logits, uMTP.logits, fHid, uHid)
        expectLogitsParity(fMTP.logits, uMTP.logits, tolerance: tolerance, label: "emit-mtp-logits")
        #expect(MLX.abs(fHid.asType(.float32) - uHid.asType(.float32)).max().item(Float.self) <= tolerance)

        pair.fused.dflashTargetLayerIds = [0, 3, 5]
        pair.unfused.dflashTargetLayerIds = [0, 3, 5]
        defer {
            pair.fused.dflashTargetLayerIds = nil
            pair.unfused.dflashTargetLayerIds = nil
        }
        let fAux = pair.fused(LMInput.Text(tokens: prompt), cache: try pair.fused.newCache(parameters: nil), state: emitState)
        let uAux = pair.unfused(LMInput.Text(tokens: prompt), cache: try pair.unfused.newCache(parameters: nil), state: emitState)
        let fAuxH = try #require(fAux.state?[mtpLastHiddenStatesKey])
        let uAuxH = try #require(uAux.state?[mtpLastHiddenStatesKey])
        eval(fAux.logits, uAux.logits, fAuxH, uAuxH)
        expectLogitsParity(fAux.logits, uAux.logits, tolerance: tolerance, label: "emit-dflash-logits")
        #expect(fAuxH.shape == [1, 23, 192])
        #expect(MLX.abs(fAuxH.asType(.float32) - uAuxH.asType(.float32)).max().item(Float.self) <= tolerance)
    }
}

extension NemotronFusedSSMPrefillLiveParityTests {
    private static func verifyQuantized4BitPrefillParity(tolerance: Float) throws {
        let fused = try TinyModel.makeNemotronCascade3(seed: 1692301, pattern: "ME*EM", nRoutedExperts: 8, expertWidth: 64)
        let stock = NemotronHModel(fused.configuration)
        try stock.update(parameters: fused.parameters(), verify: [.all])
        quantize(model: fused, groupSize: 64, bits: 4, mode: .affine)
        quantize(model: stock, groupSize: 64, bits: 4, mode: .affine)
        try stock.update(parameters: fused.parameters(), verify: [.all])
        fused.train(false)
        stock.train(false)
        eval(fused, stock)

        let prompt = makePromptTokens(batch: 1, seqLen: 23, vocabSize: fused.vocabularySize, offset: 21)
        let fCache = try fused.newCache(parameters: nil)
        let sCache = try stock.newCache(parameters: nil)
        let registry = NativeKernelStatusRegistry()
        let (fPre, telemetry) = NemotronFusedSSMPrefillKernel.withTelemetryScope(registry: registry) {
            fused(prompt, cache: fCache)
        }
        let sPre = stock(prompt, cache: sCache)
        eval(fPre, sPre)
        if Device.defaultDevice() == .gpu {
            #expect(telemetry.convSiluHits == 2)
            #expect(telemetry.dtDecayHits == 2)
            #expect(telemetry.totalFallbacks == 0)
            #expect(!registry.snapshot().silentFallbackDetected)
        }
        expectLogitsParity(fPre, sPre, tolerance: tolerance, label: "q4-prefill")
        try expectMambaCacheParity(fusedCache: fCache, refCache: sCache, expectedOffset: 23, tolerance: tolerance)

        var tok = fPre[0, -1].argMax().item(Int32.self)
        for step in 0 ..< 4 {
            let inp = MLXArray([tok]).reshaped(1, 1)
            let f = fused(inp, cache: fCache)
            let s = stock(inp, cache: sCache)
            eval(f, s)
            expectLogitsParity(f, s, tolerance: 5e-3, label: "q4-decode-\(step)")
            tok = f[0, -1].argMax().item(Int32.self)
        }
    }

    private static func verifyConfigFamilyPrefillParity(configJSON: String, seed: UInt64, mambaLayers: Int) throws {
        let fused = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            try NemotronLightningModel(configurationData: Data(configJSON.utf8))
        }
        let stock = NemotronHModel(fused.configuration)
        try stock.update(parameters: fused.parameters(), verify: [.all])
        fused.train(false)
        stock.train(false)
        eval(fused, stock)

        let prompt = makePromptTokens(batch: 1, seqLen: 23, vocabSize: fused.vocabularySize, offset: 17)
        let fCache = try fused.newCache(parameters: nil)
        let sCache = try stock.newCache(parameters: nil)
        let registry = NativeKernelStatusRegistry()
        let (fPre, telemetry) = NemotronFusedSSMPrefillKernel.withTelemetryScope(registry: registry) {
            fused(prompt, cache: fCache)
        }
        let sPre = stock(prompt, cache: sCache)
        eval(fPre, sPre)
        if Device.defaultDevice() == .gpu {
            #expect(telemetry.convSiluHits == mambaLayers)
            #expect(telemetry.dtDecayHits == mambaLayers)
            #expect(telemetry.totalFallbacks == 0)
            #expect(!registry.snapshot().silentFallbackDetected)
        }
        expectLogitsParity(fPre, sPre, tolerance: 1e-4, label: "family-prefill")
        try expectMambaCacheParity(fusedCache: fCache, refCache: sCache, expectedOffset: 23, tolerance: 1e-4)
    }

    private static func verifyIneligibleGuards(pair: LiveParityPair) throws {
        let prompt = makePromptTokens(batch: 1, seqLen: 16, vocabSize: pair.fused.vocabularySize, offset: 31)
        let registry = NativeKernelStatusRegistry()
        let (_, telemetry) = try NemotronFusedSSMPrefillKernel.withTelemetryScope(registry: registry) {
            pair.fused.train(true)
            eval(pair.fused(prompt, cache: try pair.fused.newCache(parameters: nil)))
            pair.fused.train(false)

            eval(pair.unfused(prompt, cache: try pair.unfused.newCache(parameters: nil)))
            eval(pair.fused(MLXArray([Int32(5)]).reshaped(1, 1), cache: try pair.fused.newCache(parameters: nil)))

            let maskedCache = try pair.fused.newCache(parameters: nil)
            for entry in maskedCache { entry.prepare(lengths: [12]) }
            eval(pair.fused(prompt, cache: maskedCache))
            for entry in maskedCache { entry.finalize() }

            let probe = DFlash2AuxHiddenProbe(targetLayerIds: [0, 2], targetHiddenSize: 64, tapStyle: .output)
            let probed = withBasaltForwardProbe(probe) {
                pair.fused(prompt, cache: try? pair.fused.newCache(parameters: nil))
            }
            eval(probed)
            #expect(probe.capturedByLayer[0]?.shape == [1, 16, 64])

            let cpuNil = Device.withDefaultDevice(.cpu) {
                pair.fused.forwardFusedSSMPrefill(ids: prompt, cache: nil, emitHidden: false, auxConfig: nil)
            }
            #expect(cpuNil == nil)

            let shortCache = Array(try pair.fused.newCache(parameters: nil).dropLast())
            #expect(pair.fused.forwardFusedSSMPrefill(ids: prompt, cache: shortCache, emitHidden: false, auxConfig: nil) == nil)
        }
        let nativeSnap = registry.snapshot()
        #expect(telemetry.totalHits == 0)
        #expect(telemetry.totalFallbacks == 0)
        #expect(nativeStatusEntry(in: nativeSnap) == nil)
        #expect(nativeSnap.customKernelFallbacks == 0)
    }

    private static func verifyInvalidationAfterWeightUpdate(pair: LiveParityPair) throws {
        let prompt = makePromptTokens(batch: 1, seqLen: 16, vocabSize: pair.fused.vocabularySize, offset: 41)
        let beforeOut = pair.fused(prompt, cache: try pair.fused.newCache(parameters: nil))
        eval(beforeOut)

        let invBefore = pair.fused.compiledDecode.invalidationCount
        let scaled = pair.fused.parameters().mapValues { $0 * 1.25 }
        try pair.fused.update(parameters: scaled, verify: [.all])
        try pair.stock.update(parameters: pair.fused.parameters(), verify: [.all])
        #expect(pair.fused.compiledDecode.invalidationCount > invBefore)
        eval(pair.fused, pair.stock)

        let fCache = try pair.fused.newCache(parameters: nil)
        let sCache = try pair.stock.newCache(parameters: nil)
        let afterF = pair.fused(prompt, cache: fCache)
        let afterS = pair.stock(prompt, cache: sCache)
        eval(afterF, afterS)
        #expect(MLX.abs(afterF.asType(.float32) - beforeOut.asType(.float32)).max().item(Float.self) > 1e-4)
        expectLogitsParity(afterF, afterS, tolerance: 1e-4, label: "post-invalidation-prefill")
        try expectMambaCacheParity(fusedCache: fCache, refCache: sCache, expectedOffset: 16, tolerance: 1e-4)
    }
}
