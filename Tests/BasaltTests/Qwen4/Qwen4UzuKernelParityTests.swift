@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 Uzu PLE GPU ring and NGramGate parity (#12, #228)", .serialized)
struct Qwen4UzuPLEAndNGramTests {
    @Test("Qwen4PLETokenHistory GPU ring and hashRowIndicesGPU match host computeRowIndices across n-grams and trim")
    func pleGPURingAndHashParity() throws {
        var history = Qwen4PLETokenHistory()
        let seq1 = MLXArray([Int32(3), 17, 42, 9]).reshaped(1, 4)
        history.append(seq1, limit: 6)
        #expect(history.gpuHistoryArray()?.shape == [1, 4])
        history.trim(1)
        #expect(history.gpuHistoryArray()?.shape == [1, 3])
        let meta = try #require(history.encodedMeta())
        var restored = Qwen4PLETokenHistory()
        restored.decodeMeta(from: [meta])
        #expect(restored.rows == [[3, 17, 42]])

        for ngram in [1, 2, 3] {
            let cfgJSON = TinyModel.Family.qwen4Exp.config.replacingOccurrences(
                of: "\"ple_ngram_size\": 1",
                with: "\"ple_ngram_size\": \(ngram)"
            )
            let cfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(cfgJSON.utf8)).validated()
            let ple = Qwen4ExpPLEBlock(cfg)
            let batchTokens = MLXArray([Int32(5), 11, 23, 7, 19, 31]).reshaped(2, 3)
            var h = Qwen4PLETokenHistory()
            h.append(MLXArray([Int32(1), 2, 4, 8]).reshaped(2, 2), limit: 4)
            let gpuIdx = try #require(Qwen4NGramInjectionKernel.hashRowIndicesGPU(
                tokenIds: batchTokens,
                gpuHistory: h.gpuHistoryArray(),
                pleVocabSize: cfg.pleVocabSize,
                pleNGramSize: ngram
            ))
            eval(gpuIdx)
            let cpuIdx = ple.computeRowIndices(tokenIds: batchTokens, previousTokens: h.rows)
            #expect(gpuIdx.asArray(Int32.self).map(Int.init) == cpuIdx)

            let gpuOut = ple(batchTokens, gpuHistory: h.gpuHistoryArray(), dtype: .float32)
            let refOut = ple(batchTokens, previousTokens: h.rows, dtype: .float32)
            eval(gpuOut, refOut)
            #expect(abs(gpuOut - refOut).max().item(Float.self) == 0)
        }
    }

    @Test("Qwen4NGramInjectionKernel ngramGate matches Qwen4MoePLEBlock reference and TinyModel.qwen4Exp/qwen4Moe greedy parity")
    func ngramGateAndTinyModelParity() throws {
        let (b, t, hc, h) = (1, 4, 4, 64)
        let keys = MLXRandom.normal([b, t, hc * h], key: MLXRandom.key(146501)).asType(.bfloat16)
        let stream = MLXRandom.normal([b, t, hc * h], key: MLXRandom.key(146502)).asType(.bfloat16)
        let values = MLXRandom.normal([b, t, h], key: MLXRandom.key(146503)).asType(.bfloat16)
        let ks = MLXRandom.normal([hc * h], key: MLXRandom.key(146504)).asType(.float32) * 0.2
        let qs = MLXRandom.normal([hc * h], key: MLXRandom.key(146505)).asType(.float32) * 0.2
        let cs = MLXRandom.normal([hc * h], key: MLXRandom.key(146506)).asType(.float32) * 0.2
        let eps: Float = 1e-6

        let fused = try #require(Qwen4NGramInjectionKernel.ngramGate(Qwen4NGramGateInputs(
            keys: keys, stream: stream, values: values,
            keyScales: ks, queryScales: qs, convScales: cs,
            hcCount: hc, hiddenSize: h, eps: eps
        )))
        let kNorm = Qwen4RMSNorm(dimensions: hc * h, groupSize: h, eps: eps)
        let qNorm = Qwen4RMSNorm(dimensions: hc * h, groupSize: h, eps: eps)
        let cNorm = Qwen4RMSNorm(dimensions: hc * h, groupSize: h, eps: eps)
        try kNorm.update(parameters: ModuleParameters.unflattened(["weight": ks]), verify: [.all])
        try qNorm.update(parameters: ModuleParameters.unflattened(["weight": qs]), verify: [.all])
        try cNorm.update(parameters: ModuleParameters.unflattened(["weight": cs]), verify: [.all])
        let kN = kNorm.referenceForward(keys).reshaped(b, t, hc, h).asType(.float32)
        let qN = qNorm.referenceForward(stream).reshaped(b, t, hc, h).asType(.float32)
        let dot = (kN * qN).sum(axis: -1, keepDims: true) * Float(1.0 / Double(h).squareRoot())
        let signed = sqrt(maximum(abs(dot), Float(1e-6))) * sign(dot)
        let refGated = (sigmoid(signed) * values.asType(.float32).expandedDimensions(axis: -2))
            .asType(.bfloat16).reshaped(b, t, hc * h)
        let refConvIn = cNorm.referenceForward(refGated)
        eval(fused.gated, fused.convIn, refGated, refConvIn)
        #expect(abs(fused.gated.asType(.float32) - refGated.asType(.float32)).max().item(Float.self) <= 0.05)
        #expect(abs(fused.convIn.asType(.float32) - refConvIn.asType(.float32)).max().item(Float.self) <= 0.1)

        let zeroFused = try #require(Qwen4NGramInjectionKernel.ngramGate(Qwen4NGramGateInputs(
            keys: MLXArray.zeros([1, 1, 4], dtype: .float32),
            stream: MLXArray.zeros([1, 1, 4], dtype: .float32),
            values: MLXArray.zeros([1, 1, 4], dtype: .float32),
            keyScales: MLXArray.zeros([4], dtype: .float32),
            queryScales: MLXArray.zeros([4], dtype: .float32),
            convScales: MLXArray.zeros([4], dtype: .float32),
            hcCount: 1, hiddenSize: 4, eps: eps
        )))
        eval(zeroFused.gated, zeroFused.convIn)
        #expect(isFinite(zeroFused.gated).all().item(Bool.self))
        #expect(isFinite(zeroFused.convIn).all().item(Bool.self))

        for family in [TinyModel.Family.qwen4Exp, .qwen4Moe] {
            let model = try TinyModel.make(family) as! Qwen4ExpModel
            model.train(false)
            let fastTokens = try LookupFixture.baseline(model, prompt: [3, 19, 41, 7], maxTokens: 8)
            model.train(true)
            let refTokens = try LookupFixture.baseline(model, prompt: [3, 19, 41, 7], maxTokens: 8)
            expectTokenSequence(fastTokens, refTokens)
        }
    }
}

@Suite("Qwen4 Uzu GDN Chunked Prefill, 512-thread DeltaNetUpdate, and TreeVerify parity (#13-#15, #228)", .serialized)
struct Qwen4UzuGDNParityTests {
    @Test("64-token chunked WY prefill matches GatedDeltaFastPath reference across TinyModel and Dk=128 shapes")
    func chunkedPrefillParity() throws {
        let cases: [(b: Int, t: Int, hk: Int, hv: Int, dk: Int, dv: Int)] = [
            (1, 17, 2, 4, 32, 16),
            (1, 65, 2, 4, 32, 16),
            (1, 130, 4, 8, 128, 128),
            (2, 64, 2, 4, 128, 64),
        ]
        for (idx, c) in cases.enumerated() {
            let seed = UInt64(146600 + idx * 20)
            let qRaw = MLXRandom.normal([c.b, c.t, c.hk, c.dk], scale: 0.5, key: MLXRandom.key(seed))
            let kRaw = MLXRandom.normal([c.b, c.t, c.hk, c.dk], scale: 0.5, key: MLXRandom.key(seed + 1))
            let q = (qRaw * rsqrt((qRaw * qRaw).sum(axis: -1, keepDims: true) + 1e-6) * pow(Float(c.dk), -0.5)).asType(.bfloat16)
            let k = (kRaw * rsqrt((kRaw * kRaw).sum(axis: -1, keepDims: true) + 1e-6)).asType(.bfloat16)
            let v = MLXRandom.normal([c.b, c.t, c.hv, c.dv], scale: 0.3, key: MLXRandom.key(seed + 2)).asType(.bfloat16)
            let a = MLXRandom.normal([c.b, c.t, c.hv], scale: 0.3, key: MLXRandom.key(seed + 3)).asType(.bfloat16)
            let bIn = MLXRandom.normal([c.b, c.t, c.hv], scale: 0.3, key: MLXRandom.key(seed + 4)).asType(.bfloat16)
            let aLog = MLXRandom.uniform(low: -1.5, high: 0.5, [c.hv], key: MLXRandom.key(seed + 5))
            let dtBias = MLXRandom.uniform(low: -0.5, high: 0.5, [c.hv], key: MLXRandom.key(seed + 6))
            let initState = idx % 2 == 0 ? MLXRandom.normal([c.b, c.hv, c.dv, c.dk], scale: 0.1, key: MLXRandom.key(seed + 7)) : nil

            let got = try #require(Qwen4GDNUzuKernels.chunkedPrefill(Qwen4GDNChunkedInputs(
                q: q, k: k, v: v, a: a, b: bIn, aLog: aLog, dtBias: dtBias, state: initState
            )))
            let gate = Qwen35GatedDeltaGate(a: a, b: bIn, aLog: aLog, dtBias: dtBias)
            let ref = try GatedDeltaFastPath.gatedDeltaStepReference(
                GatedDeltaInputs.fromQwen35(queries: q, keys: k, values: v, gate: gate).withInitialState(initState)
            )
            eval(got.output, got.nextState, ref.output, ref.state)
            let outDiff = abs(got.output.asType(.float32) - ref.output.asType(.float32)).max().item(Float.self)
            let stDiff = abs(got.nextState - ref.state).max().item(Float.self)
            #expect(outDiff <= 0.08)
            #expect(stDiff <= 0.08)
        }
    }

    @Test("512-thread coalesced DeltaNetUpdate and convPack match stock reference across Dk=32 and Dk=128")
    func deltaNetUpdateAndConvPackParity() throws {
        for (dk, dv, useSig, normQK) in [(32, 16, false, false), (128, 128, true, true)] {
            let (b, hk, hv) = (2, 2, 4)
            let q = MLXRandom.normal([b, 1, hk, dk], scale: 0.5, key: MLXRandom.key(146700)).asType(.bfloat16)
            let k = MLXRandom.normal([b, 1, hk, dk], scale: 0.5, key: MLXRandom.key(146701)).asType(.bfloat16)
            let v = MLXRandom.normal([b, 1, hv, dv], scale: 0.4, key: MLXRandom.key(146702)).asType(.bfloat16)
            let z = MLXRandom.normal([b, 1, hv, dv], scale: 0.4, key: MLXRandom.key(146703)).asType(.bfloat16)
            let a = MLXRandom.normal([b, 1, hv], scale: 0.3, key: MLXRandom.key(146704)).asType(.bfloat16)
            let bIn = MLXRandom.normal([b, 1, hv], scale: 0.3, key: MLXRandom.key(146705)).asType(.bfloat16)
            let aLog = MLXRandom.uniform(low: -1.5, high: 0.5, [hv], key: MLXRandom.key(146706))
            let dtBias = MLXRandom.uniform(low: -0.5, high: 0.5, [hv], key: MLXRandom.key(146707))
            let normW = MLXRandom.uniform(low: 0.5, high: 1.5, [dv], key: MLXRandom.key(146708)).asType(.bfloat16)
            let state = MLXRandom.normal([b, hv, dv, dk], scale: 0.15, key: MLXRandom.key(146709))

            let got = try #require(Qwen4GDNUzuKernels.deltaNetUpdate(Qwen4GDNUpdateInputs(
                q: q, k: k, v: v, z: z, a: a, b: bIn,
                aLog: aLog, dtBias: dtBias, normWeight: normW,
                state: state, eps: 1e-6, useSigmoid: useSig, normalizeQK: normQK
            )))
            let qRef = normQK
                ? (q.asType(.float32) * rsqrt((q.asType(.float32) * q.asType(.float32)).sum(axis: -1, keepDims: true) + 1e-6) * pow(Float(dk), -0.5)).asType(.bfloat16)
                : q
            let kRef = normQK
                ? (k.asType(.float32) * rsqrt((k.asType(.float32) * k.asType(.float32)).sum(axis: -1, keepDims: true) + 1e-6)).asType(.bfloat16)
                : k
            let gate = Qwen35GatedDeltaGate(a: a, b: bIn, aLog: aLog, dtBias: dtBias)
            let refGDN = try GatedDeltaFastPath.gatedDeltaStepReference(
                GatedDeltaInputs.fromQwen35(queries: qRef, keys: kRef, values: v, gate: gate).withInitialState(state)
            )
            let normMod = Qwen4RMSNormGated(dimensions: dv, eps: 1e-6, activation: useSig ? "sigmoid" : "silu")
            try normMod.update(parameters: ModuleParameters.unflattened(["weight": normW]), verify: [.all])
            let refGated = normMod.referenceForward(refGDN.output, gate: z)
            eval(got.gated, got.nextState, refGated, refGDN.state)
            #expect(abs(got.gated.asType(.float32) - refGated.asType(.float32)).max().item(Float.self) <= 0.05)
            #expect(abs(got.nextState - refGDN.state).max().item(Float.self) <= 0.05)
        }

        let st = MLXRandom.normal([1, 3, 24], key: MLXRandom.key(146720)).asType(.bfloat16)
        let x = MLXRandom.normal([1, 35, 24], key: MLXRandom.key(146721)).asType(.bfloat16)
        let packed = try #require(Qwen4GDNUzuKernels.convPack(stateIn: st, x: x, tileTokens: 16, kernelSize: 4))
        let cat = concatenated([st, x], axis: 1).asType(.float32)
        eval(packed, cat)
        #expect(packed.shape == [1, 3, 3, 24])
        #expect(abs(packed[0, 0] - cat[0, 0 ..< 3]).max().item(Float.self) <= 1e-4)
        #expect(abs(packed[0, 1] - cat[0, 16 ..< 19]).max().item(Float.self) <= 1e-4)
        #expect(abs(packed[0, 2] - cat[0, 32 ..< 35]).max().item(Float.self) <= 1e-4)
    }

    @Test("GDN treeVerify and stateAdvance match step-by-step tree execution and TinyModel.qwen4 prefill/decode parity")
    func treeVerifyAndTinyQwen4Parity() throws {
        let geom = Qwen4GDNGeometry(numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 16, convKernelSize: 4)
        let parents = MLXArray([Int32(-1), 0, 1, 0, 3])
        let trieStart = MLXArray([UInt32(0), 1, 2, 3, 4])
        let trieEnd = MLXArray([UInt32(4), 2, 2, 4, 4])
        let qkv = MLXRandom.normal([1, 5, geom.convDim], scale: 0.3, key: MLXRandom.key(146800)).asType(.bfloat16)
        let z = MLXRandom.normal([1, 5, geom.numVHeads, geom.headVDim], scale: 0.3, key: MLXRandom.key(146801)).asType(.bfloat16)
        let a = MLXRandom.normal([1, 5, geom.numVHeads], scale: 0.3, key: MLXRandom.key(146802)).asType(.bfloat16)
        let bIn = MLXRandom.normal([1, 5, geom.numVHeads], scale: 0.3, key: MLXRandom.key(146803)).asType(.bfloat16)
        let convW = MLXRandom.normal([geom.convDim, geom.convKernelSize, 1], scale: 0.2, key: MLXRandom.key(146804)).asType(.bfloat16)
        let aLog = MLXRandom.uniform(low: -1.0, high: 0.5, [geom.numVHeads], key: MLXRandom.key(146805))
        let dtBias = MLXRandom.uniform(low: -0.5, high: 0.5, [geom.numVHeads], key: MLXRandom.key(146806))
        let normW = MLXRandom.uniform(low: 0.5, high: 1.5, [geom.headVDim], key: MLXRandom.key(146807)).asType(.bfloat16)
        let prior = MLXRandom.normal([1, geom.stateLen, geom.convDim], scale: 0.2, key: MLXRandom.key(146808)).asType(.bfloat16)
        let state = MLXRandom.normal([1, geom.numVHeads, geom.headVDim, geom.headKDim], scale: 0.1, key: MLXRandom.key(146809))

        let tv = try #require(Qwen4GDNUzuKernels.treeVerify(Qwen4GDNTreeVerifyInputs(
            qkv: qkv, z: z, a: a, b: bIn, convWeight: convW, aLog: aLog, dtBias: dtBias, normWeight: normW,
            priorConv: prior, recState: state, parents: parents, trieStart: trieStart, trieEnd: trieEnd,
            eps: 1e-6, useSigmoid: true
        ), geometry: geom))

        let path = [0, 3, 4]
        var curConv: MLXArray? = prior
        var curRec: MLXArray? = state
        var pathOuts: [MLXArray] = []
        for idx in path {
            let step = try #require(Qwen4GDNMetalKernel.step(Qwen4GDNDecodeInputs(
                qkv: qkv[0..., idx ..< (idx + 1), 0...],
                z: z[0..., idx ..< (idx + 1), 0..., 0...],
                a: a[0..., idx ..< (idx + 1), 0...],
                b: bIn[0..., idx ..< (idx + 1), 0...],
                convWeight: convW, aLog: aLog, dtBias: dtBias, normWeight: normW,
                priorConv: curConv, recState: curRec, eps: 1e-6, useSigmoid: true
            ), geometry: geom))
            pathOuts.append(step.gated)
            curConv = step.nextConvState
            curRec = step.nextRecState
        }
        let adv = try #require(Qwen4GDNUzuKernels.stateAdvance(Qwen4GDNStateAdvanceInputs(
            k: tv.k, v: tv.v, logDecay: tv.logDecay, beta: tv.beta,
            acceptedIndices: MLXArray(path.map(UInt32.init)), recState: state,
            qkv: qkv, convState: prior, convKernelSize: geom.convKernelSize
        )))
        let tvPath = concatenated([tv.gated[0..., 0 ..< 1], tv.gated[0..., 3 ..< 4], tv.gated[0..., 4 ..< 5]], axis: 1)
        let refPath = concatenated(pathOuts, axis: 1)
        eval(tvPath, refPath, adv.nextRecState, adv.nextConvState, curRec!, curConv!)
        #expect(abs(tvPath.asType(.float32) - refPath.asType(.float32)).max().item(Float.self) <= 0.05)
        #expect(abs(adv.nextRecState - curRec!).max().item(Float.self) <= 0.05)
        #expect(abs(adv.nextConvState.asType(.float32) - curConv!.asType(.float32)).max().item(Float.self) <= 1e-4)

        let model = try TinyModel.make(.qwen4) as! Qwen4Model
        model.train(false)
        let prompt = MLXArray([Int32(1), 7, 15, 29, 44, 61, 88, 102]).reshaped(1, 8)
        let kernelLogits = model.forward(prompt, cache: nil, useKernel: true)
        let stockLogits = model.forward(prompt, cache: nil, useKernel: false)
        eval(kernelLogits, stockLogits)
        #expect(abs(kernelLogits.asType(.float32) - stockLogits.asType(.float32)).max().item(Float.self) <= 0.05)
        let fastTokens = try LookupFixture.baseline(model, prompt: [1, 7, 15, 29, 44, 61], maxTokens: 8)
        model.train(true)
        let refTokens = try LookupFixture.baseline(model, prompt: [1, 7, 15, 29, 44, 61], maxTokens: 8)
        expectTokenSequence(fastTokens, refTokens)
    }
}

@Suite("Qwen4 Uzu FusedGatedOps, BlockAttnRes, and Mega-MoE parity (#8, #16, #228)", .serialized)
struct Qwen4UzuGatedOpsAndMegaMoETests {
    @Test("GatedActMul, GatedResidual, and BlockAttnRes match stock MLX across odd shapes and zero rows")
    func fusedGatedOpsAndAttnResParity() throws {
        for dim in [1, 7, 17, 65, 256] {
            let g = MLXRandom.normal([2, dim], key: MLXRandom.key(UInt64(146900 + dim))).asType(.bfloat16)
            let v = MLXRandom.normal([2, dim], key: MLXRandom.key(UInt64(146950 + dim))).asType(.bfloat16)
            let out = try #require(Qwen4FusedGatedOpsKernel.gatedActMul(gate: g, value: v, activation: .silu))
            let ref = (silu(g.asType(.float32)) * v.asType(.float32)).asType(.bfloat16)
            eval(out, ref)
            #expect(abs(out.asType(.float32) - ref.asType(.float32)).max().item(Float.self) <= 0.05)
        }

        let x = MLXRandom.normal([2, 3, 17], key: MLXRandom.key(146960)).asType(.bfloat16)
        let expOut = try #require(Qwen4FusedGatedOpsKernel.gatedResidualExpand(x, hcCount: 4))
        let expRef = MLX.tiled(x, repetitions: [1, 1, 4])
        eval(expOut, expRef)
        #expect(abs(expOut.asType(.float32) - expRef.asType(.float32)).max().item(Float.self) == 0)

        let streams = MLXRandom.normal([2, 3, 4 * 17], key: MLXRandom.key(146961)).asType(.bfloat16)
        let logits = MLXRandom.normal([2, 3, 4 * 17], key: MLXRandom.key(146962)).asType(.bfloat16)
        let mixOut = try #require(Qwen4FusedGatedOpsKernel.gatedResidualMix(streams: streams, logits: logits, hcCount: 4, hiddenSize: 17))
        let mixRef = (sigmoid(logits.asType(.float32)).reshaped(2, 3, 4, 17) * streams.asType(.float32).reshaped(2, 3, 4, 17)).mean(axis: -2).asType(.bfloat16)
        eval(mixOut, mixRef)
        #expect(abs(mixOut.asType(.float32) - mixRef.asType(.float32)).max().item(Float.self) <= 0.05)

        let inj = MLXRandom.normal([2, 3, 4], key: MLXRandom.key(146963)).asType(.bfloat16)
        let upd = MLXRandom.normal([2, 3, 17], key: MLXRandom.key(146964)).asType(.bfloat16)
        let resOut = try #require(Qwen4FusedGatedOpsKernel.gatedResidualUpdate(streams: streams, injectionLogits: inj, update: upd, hcCount: 4))
        let resRef = (streams.asType(.float32).reshaped(2, 3, 4, 17)
            + upd.asType(.float32).reshaped(2, 3, 1, 17)
            * (2.0 * sigmoid(inj.asType(.float32) / 4.0)).expandedDimensions(axis: -1)).reshaped(2, 3, 4 * 17)
        eval(resOut, resRef)
        #expect(abs(resOut.asType(.float32) - resRef).max().item(Float.self) <= 0.05)

        let sources = MLXRandom.normal([3, 4, 65], key: MLXRandom.key(146970)).asType(.bfloat16)
        let queries = MLXRandom.normal([2, 65], key: MLXRandom.key(146971))
        let arOut = try #require(Qwen4FusedGatedOpsKernel.blockAttnRes(Qwen4BlockAttnResInputs(
            sources: sources, queries: queries, eps: 1e-6, normalizeValues: false
        )))
        let sFP = sources.asType(.float32)
        let sNorm = sFP * rsqrt((sFP * sFP).mean(axis: -1, keepDims: true) + 1e-6)
        let scores = matmul(sNorm, queries.transposed()).transposed(2, 0, 1)
        let weights = softmax(scores, axis: 1, precise: true)
        let arRef = (weights.expandedDimensions(axis: -1) * sFP.expandedDimensions(axis: 0)).sum(axis: 1).asType(.bfloat16)
        eval(arOut, arRef)
        #expect(abs(arOut.asType(.float32) - arRef.asType(.float32)).max().item(Float.self) <= 0.05)
    }

    @Test("Mega-MoE dense and affine-Q4 kernels match stock SwitchGLU and reject oversized grids safely")
    func megaMoEDenseQAffineAndFallbackParity() throws {
        #expect(!Qwen4MegaMoEKernel.fitsThreadgroupLimits(batch: 16, modelDim: 64, hiddenDim: 32, numExperts: 8, topK: 2))
        #expect(!Qwen4MegaMoEKernel.fitsThreadgroupLimits(batch: 1, modelDim: 4096, hiddenDim: 32, numExperts: 8, topK: 2))

        let cfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(TinyModel.Family.qwen4Exp.config.utf8)).validated()
        let moe = Qwen4ExpSparseMoeBlock(cfg)
        let x = MLXRandom.normal([2, 1, cfg.base.hiddenSize], key: MLXRandom.key(146980)).asType(.bfloat16)
        let x32 = x.asType(.float32)
        moe.train(false)
        let fastOut = moe(x)
        let denseKernel = try #require(Qwen4MegaMoEKernel.forward(x: x32, block: moe))
        moe.train(true)
        let refOut = moe(x)
        let refOut32 = moe(x32)
        eval(fastOut, denseKernel, refOut, refOut32)
        #expect(abs(fastOut.asType(.float32) - refOut.asType(.float32)).max().item(Float.self) <= 0.08)
        #expect(abs(denseKernel.asType(.float32) - refOut32.asType(.float32)).max().item(Float.self) <= 0.08)

        let q4Block = Qwen4ExpSparseMoeBlock(cfg)
        quantize(model: q4Block, groupSize: 32, bits: 4, mode: .affine) { path, _ in
            path.contains("switch_mlp")
        }
        let kids = q4Block.switchMLP.children()
        guard case .value(let upM)? = kids["up_proj"],
              case .value(let gateM)? = kids["gate_proj"],
              case .value(let downM)? = kids["down_proj"],
              let upQ = upM as? QuantizedSwitchLinear,
              let gateQ = gateM as? QuantizedSwitchLinear,
              let downQ = downM as? QuantizedSwitchLinear
        else {
            Issue.record("Expected QuantizedSwitchLinear children after quantize")
            return
        }
        q4Block.train(false)
        let qFast = q4Block(x)
        let qKernel = try #require(Qwen4MegaMoEKernel.runQAffine(Qwen4MegaMoEQAffineInputs(
            x: x, routerWeight: q4Block.gate.weight, up: upQ, gate: gateQ, down: downQ,
            topK: cfg.numExpertsPerToken, normTopkProb: cfg.normTopkProb,
            sharedOut: q4Block.sharedExpert?(x), sharedGate: q4Block.sharedExpertGate?(x)
        )))
        q4Block.train(true)
        let qRef = q4Block(x)
        eval(qFast, qKernel, qRef)
        #expect(abs(qFast.asType(.float32) - qRef.asType(.float32)).max().item(Float.self) <= 0.08)
        #expect(abs(qKernel.asType(.float32) - qRef.asType(.float32)).max().item(Float.self) <= 0.08)

        let cpuNil = Device.withDefaultDevice(.cpu) {
            Qwen4MegaMoEKernel.forward(x: x, block: moe)
        }
        #expect(cpuNil == nil)
    }
}
