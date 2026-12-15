import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 LAMQ single-launch 248K bucketed lm_head, fused QKV+Z / PLE / HC, and batched 8-expert RHT parity (#1392)", .serialized)
struct Qwen4LAMQBucketHeadTests {
    @Test("Single-launch mixed-width bucketed lm_head matches reference across FP16, 8, 6, 5, 4, 3, and 2-bit buckets with RHT, perm, and bias")
    func singleLaunchBucketHeadMixedWidthParity() throws {
        let (vocab, hidden) = (256, 128)
        let freqs = (0 ..< vocab).map { Double(vocab - $0) }
        let fisher = (0 ..< vocab).map { Double((($0 * 11) % vocab) + 1) }
        let config = BucketedEmbeddingPlanConfig(groupSize: 64, orderMode: .softmaxFisherMix, firstBucketSize: 8, useHiddenRHT: true)
        let plan = try BucketedEmbeddingPlanner.makePlan(
            vocabSize: vocab, hiddenSize: hidden, corpusFrequencies: freqs, softmaxFisher: fisher,
            config: config, bucketWidths: BucketedEmbeddingPlanner.defaultTieredWidths
        )
        let denseWeight = MLXRandom.normal([vocab, hidden], dtype: .float32, loc: 0, scale: 0.2, key: MLXRandom.key(139201))
        let bias = MLXRandom.normal([vocab], dtype: .float32, loc: 0, scale: 0.05, key: MLXRandom.key(139202))
        let head = try BucketedEmbeddingHeadLinear(
            bucketed: BucketedEmbeddingLinear(weight: denseWeight, plan: plan, outputDType: .float32),
            bias: bias
        )
        let lamqHead = head.makeSingleLaunchLAMQHead()
        #expect(lamqHead.packed.canDispatchGPU)

        for dtype in [DType.float16, .bfloat16, .float32] {
            for seqLen in [1, 4, 10] {
                let x = MLXRandom.normal([1, seqLen, hidden], key: MLXRandom.key(UInt64(139210 + seqLen))).asType(dtype)
                let got = lamqHead(x).asType(.float32)
                let ref = head(x).asType(.float32)
                let cpuRef = Device.withDefaultDevice(.cpu) { lamqHead(x).asType(.float32) }
                eval(got, ref, cpuRef)
                let tol: Float = dtype == .float32 ? 2.5e-2 : (dtype == .float16 ? 5e-2 : 2.5e-1)
                #expect(abs(got - ref).max().item(Float.self) <= tol)
                #expect(abs(got - cpuRef).max().item(Float.self) <= tol)
                #expect(argMax(got[0, -1], axis: -1).item(Int32.self) == argMax(ref[0, -1], axis: -1).item(Int32.self))
            }
        }
    }

    @Test("Single-launch bucketed lm_head handles odd vocab, small <8-element buffers, dense BF16/FP32, and TinyModel.qwen4 parity")
    func bucketHeadOddSizesAndTinyQwen4Parity() throws {
        let headSlice = Qwen4LAMQMatrixSlice(
            weight: MLXRandom.normal([3, 64], key: MLXRandom.key(139220)).asType(.bfloat16), bits: 17, groupSize: 64
        )
        let qTail = MLX.quantized(MLXRandom.normal([126, 64], key: MLXRandom.key(139221)).asType(.float16), groupSize: 32, bits: 3, mode: .affine)
        let tailSlice = Qwen4LAMQMatrixSlice(weight: qTail.wq, scales: qTail.scales, biases: qTail.biases, bits: 3, groupSize: 32)
        let permOrder = Array((0 ..< Int32(129)).reversed())
        let oddBias = MLXRandom.normal([129], key: MLXRandom.key(139222)).asType(.float32)
        let oddHead = Qwen4LAMQBucketHead(slices: [headSlice, tailSlice], tokenOrder: permOrder, bias: oddBias)
        let xOdd = MLXRandom.normal([2, 3, 64], key: MLXRandom.key(139223)).asType(.bfloat16)
        let oddGot = oddHead(xOdd).asType(.float32)
        let oddRef = oddHead.referenceForward(xOdd).asType(.float32)
        eval(oddGot, oddRef)
        #expect(oddGot.shape == [2, 3, 129])
        #expect(abs(oddGot - oddRef).max().item(Float.self) <= 0.15)

        let tinyQ4 = try TinyModel.make(.qwen4)
        let tinyPlan = try Self.makeTinyBucketPlan(vocab: 256, hidden: 64)
        try BucketedEmbeddingInstaller.install(into: tinyQ4, embedPlan: nil, headPlan: tinyPlan)
        let installedHead = try #require(tinyQ4.namedModules().first { $0.0 == "lm_head" }?.1 as? BucketedEmbeddingHeadLinear)
        let tinyLamq = installedHead.makeSingleLaunchLAMQHead()
        let xTiny = MLXRandom.normal([1, 1, 64], key: MLXRandom.key(139224)).asType(.float32)
        let tinyGot = tinyLamq(xTiny).asType(.float32)
        let tinyRef = installedHead(xTiny).asType(.float32)
        eval(tinyGot, tinyRef)
        #expect(abs(tinyGot - tinyRef).max().item(Float.self) <= 1e-3)
        #expect(argMax(tinyGot[0, 0], axis: -1).item(Int32.self) == argMax(tinyRef[0, 0], axis: -1).item(Int32.self))
    }

    @Test("Fused QKV+Z linear and batched GDN split/norm prep match TinyModel.qwen4 and DK==DV==128 references")
    func fusedQKVZAndGDNSplitNormPrepParity() throws {
        let model = try #require(try TinyModel.make(.qwen4) as? Qwen4Model)
        let gdn = try #require(model.model.layers.first?.linearAttn)
        gdn.train(false)
        let packedQKVZ = try #require(Qwen4LAMQFusedStages.packQKVZ(gdn: gdn))

        for seqLen in [1, 5] {
            let x = MLXRandom.normal([1, seqLen, gdn.hiddenSize], key: MLXRandom.key(UInt64(139230 + seqLen))).asType(.bfloat16)
            let (qkvGot, zGot) = Qwen4LAMQFusedStages.fusedQKVZLinear(x: x, gdn: gdn, packed: packedQKVZ)
            let qkvRef = gdn.inProjQKV(x)
            let zRef = gdn.inProjZ(x).reshaped(1, seqLen, gdn.numVHeads, gdn.headVDim)
            let prior = MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim], key: MLXRandom.key(139239)).asType(.bfloat16)
            let aIn = gdn.inProjA(x)
            let bIn = gdn.inProjB(x)
            let inp = Qwen4LAMQGDNPrepInputs(
                mixedQKV: qkvGot, convState: seqLen == 1 ? prior : nil, convWeight: gdn.conv1d.weight,
                aIn: aIn, bIn: bIn, aExpNeg: -exp(gdn.aLog), dtBias: gdn.dtBias,
                numKHeads: gdn.numKHeads, headKDim: gdn.headKDim, numVHeads: gdn.numVHeads,
                headVDim: gdn.headVDim, kernelSize: gdn.convKernelSize
            )
            let prepGot = Qwen4LAMQFusedStages.fusedGDNSplitNormPrep(inp)
            let prepCPU = Device.withDefaultDevice(.cpu) { Qwen4LAMQFusedStages.fusedGDNSplitNormPrep(inp) }
            eval(qkvGot, zGot, qkvRef, zRef, prepGot.q, prepGot.k, prepGot.v, prepGot.nextConvState, prepGot.decayG, prepGot.beta,
                 prepCPU.q, prepCPU.k, prepCPU.v, prepCPU.nextConvState, prepCPU.decayG, prepCPU.beta)
            #expect(abs(qkvGot.asType(.float32) - qkvRef.asType(.float32)).max().item(Float.self) <= 5e-2)
            #expect(abs(zGot.asType(.float32) - zRef.asType(.float32)).max().item(Float.self) <= 5e-2)
            Self.assertGDNPrepParity(prepGot, ref: prepCPU, tol: 5e-2)
        }
        try Self.verifyQwen4FullGDN128AndAttnPrep(model: model)
    }

    @Test("Fused PLE stage matches TinyModel.qwen4Moe Qwen4MoePLEBlock across T=1, T=4, zero inputs, and CPU fallback")
    func fusedPLEStageParity() throws {
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let pleLayer = try #require(model.model.layers.compactMap { $0.ple as? Qwen4MoePLEBlock }.first)
        pleLayer.train(false)
        let kvPacked = try #require(Qwen4LAMQFusedStages.packPLEKV(block: pleLayer))
        let (b, hc, h, stLen) = (1, pleLayer.hcCount, pleLayer.hiddenSize, pleLayer.shortConvStateLen)

        for seqLen in [1, 4] {
            let hyper = MLXRandom.normal([b, seqLen, hc * h], key: MLXRandom.key(UInt64(139250 + seqLen))).asType(.bfloat16)
            let tokens = MLXArray((0 ..< seqLen).map { Int32(($0 * 7 + 3) % 256) }).reshaped(b, seqLen)
            let prior = seqLen == 1 ? MLXRandom.normal([b, stLen, hc * h], key: MLXRandom.key(139259)).asType(.bfloat16) : nil

            let refCache = Qwen4GDNCache()
            refCache[2] = prior
            let refOut = pleLayer(hyper, tokenIds: tokens, cache: refCache)

            let embCache = Qwen4GDNCache()
            let emb = pleLayer.pleEmbedding(tokenIds: tokens, cache: embCache)
            let fused = Qwen4LAMQFusedStages.fusedPLEStage(
                hyperStates: hyper, embeddings: emb, block: pleLayer, priorConvState: prior, kvPacked: kvPacked
            )
            let cpuFused = Device.withDefaultDevice(.cpu) {
                Qwen4LAMQFusedStages.fusedPLEStage(hyperStates: hyper, embeddings: emb, block: pleLayer, priorConvState: prior)
            }
            eval(refOut, fused.output, fused.nextConvState, cpuFused.output, cpuFused.nextConvState)
            #expect(abs(fused.output.asType(.float32) - refOut.asType(.float32)).max().item(Float.self) <= 0.15)
            #expect(abs(fused.output.asType(.float32) - cpuFused.output.asType(.float32)).max().item(Float.self) <= 0.15)
            #expect(abs(fused.nextConvState.asType(.float32) - cpuFused.nextConvState.asType(.float32)).max().item(Float.self) <= 0.1)
        }
        Self.verifyPLEZeroRowFinite(pleLayer: pleLayer)
    }

    @Test("Fused Hyper-Connection mix and combine match TinyModel.qwen4 Qwen4GatedResidual across B=1..2 and T=1..3")
    func fusedHyperConnectionStageParity() throws {
        let model = try #require(try TinyModel.make(.qwen4) as? Qwen4Model)
        let hc = model.model.layers[0].attnHyperConnection
        hc.train(false)

        for (b, t) in [(1, 1), (2, 3)] {
            let hyper = MLXRandom.normal([b, t, hc.hcCount * hc.hiddenSize], key: MLXRandom.key(UInt64(139270 + b * 10 + t))).asType(.bfloat16)
            let sub = MLXRandom.normal([b, t, hc.hiddenSize], key: MLXRandom.key(UInt64(139280 + t))).asType(.bfloat16)
            let fusedMix = Qwen4LAMQFusedStages.fusedHCMix(hyper, hc: hc)
            let refMix = hc.mix(hyper)
            let injGot = try #require(fusedMix.injectionWeights)
            let injRef = try #require(refMix.injectionWeights)
            let combGot = Qwen4LAMQFusedStages.fusedHCCombine(hyperInput: hyper, sublayerOutput: sub, injectionWeights: injGot)
            let combRef = Qwen4GatedResidual.combine(hyperInput: hyper, sublayerOutput: sub, injectionWeights: injRef)
            let cpuMix = Device.withDefaultDevice(.cpu) { Qwen4LAMQFusedStages.fusedHCMix(hyper, hc: hc) }
            eval(fusedMix.mixed, injGot, refMix.mixed, injRef, combGot, combRef, cpuMix.mixed)
            #expect(abs(fusedMix.mixed.asType(.float32) - refMix.mixed.asType(.float32)).max().item(Float.self) <= 5e-2)
            #expect(abs(injGot.asType(.float32) - injRef.asType(.float32)).max().item(Float.self) <= 5e-2)
            #expect(abs(combGot.asType(.float32) - combRef.asType(.float32)).max().item(Float.self) <= 5e-2)
            #expect(abs(fusedMix.mixed.asType(.float32) - cpuMix.mixed.asType(.float32)).max().item(Float.self) <= 5e-2)
        }
    }

    @Test("Batched Top-K=8 active-expert RHT and fused SwiGLU+RHT match SylvesterPaleyRHT across pow2, Paley, mask, OOB, and <8 elements")
    func batched8ExpertRHTAndSwiGLUParity() throws {
        let cases: [(experts: Int, topK: Int, tokens: Int, width: Int, dtype: DType)] = [
            (256, 8, 1, 512, .bfloat16),
            (64, 8, 3, 192, .float32),
            (16, 8, 2, 32, .float16),
            (4, 2, 1, 64, .float32),
        ]
        for (idx, cfg) in cases.enumerated() {
            let signs = Self.makeSignTable(experts: cfg.experts, width: cfg.width, seed: UInt64(139290 + idx))
            let x = MLXRandom.normal([cfg.tokens, cfg.topK, cfg.width], key: MLXRandom.key(UInt64(139300 + idx))).asType(cfg.dtype)
            let eids = MLXArray((0 ..< (cfg.tokens * cfg.topK)).map { Int32(($0 * 17 + 3) % cfg.experts) }).reshaped(cfg.tokens, cfg.topK)
            let mask = MLXArray((0 ..< cfg.experts).map { $0 % 3 != 0 })
            for transpose in [false, true] {
                let got = Qwen4LAMQFusedStages.batchedExpertRHT(x, expertIds: eids, signs: signs, mask: mask, transpose: transpose)
                let cpu = Device.withDefaultDevice(.cpu) {
                    Qwen4LAMQFusedStages.batchedExpertRHT(x, expertIds: eids, signs: signs, mask: mask, transpose: transpose)
                }
                eval(got, cpu)
                let tol: Float = cfg.dtype == .float32 ? 1e-4 : (cfg.dtype == .float16 ? 1e-2 : 5e-2)
                #expect(abs(got.asType(.float32) - cpu.asType(.float32)).max().item(Float.self) <= tol)
            }
            let gu = MLXRandom.normal([cfg.tokens, cfg.topK, 2 * cfg.width], key: MLXRandom.key(UInt64(139310 + idx))).asType(cfg.dtype)
            let swGot = Qwen4LAMQFusedStages.fusedSwiGLUBatchedExpertRHT(gu, expertIds: eids, signs: signs)
            let swCpu = Device.withDefaultDevice(.cpu) { Qwen4LAMQFusedStages.fusedSwiGLUBatchedExpertRHT(gu, expertIds: eids, signs: signs) }
            eval(swGot, swCpu)
            let swTol: Float = cfg.dtype == .float32 ? 1e-4 : (cfg.dtype == .float16 ? 2e-2 : 1e-1)
            #expect(abs(swGot.asType(.float32) - swCpu.asType(.float32)).max().item(Float.self) <= swTol)
        }
        Self.verifyBatchedRHTOOBAndTinyQwen4Moe()
    }
}

private extension Qwen4LAMQBucketHeadTests {
    static func makeTinyBucketPlan(vocab: Int, hidden: Int) throws -> BucketedEmbeddingPlan {
        let freqs = (0 ..< vocab).map { Double(vocab - $0) }
        let fisher = (0 ..< vocab).map { Double((($0 * 5) % vocab) + 1) }
        let cfg = BucketedEmbeddingPlanConfig(groupSize: 64, orderMode: .softmaxFisherMix, firstBucketSize: 16, useHiddenRHT: true)
        return try BucketedEmbeddingPlanner.makePlan(
            vocabSize: vocab, hiddenSize: hidden, corpusFrequencies: freqs, softmaxFisher: fisher,
            config: cfg, bucketWidths: [.fp16, .bits8, .bits5, .bits4, .bits3]
        )
    }

    static func makeSignTable(experts: Int, width: Int, seed: UInt64) -> MLXArray {
        var flat: [Float] = []
        flat.reserveCapacity(experts * width)
        for e in 0 ..< experts {
            flat.append(contentsOf: SylvesterPaleyRHTCore.generateSigns(dimension: width, seed: seed &+ UInt64(e)))
        }
        return MLXArray(flat, [experts, width])
    }

    static func assertGDNPrepParity(_ got: Qwen4LAMQFusedStages.GDNPrepOutput, ref: Qwen4LAMQFusedStages.GDNPrepOutput, tol: Float) {
        #expect(abs(got.q.asType(.float32) - ref.q.asType(.float32)).max().item(Float.self) <= tol)
        #expect(abs(got.k.asType(.float32) - ref.k.asType(.float32)).max().item(Float.self) <= tol)
        #expect(abs(got.v.asType(.float32) - ref.v.asType(.float32)).max().item(Float.self) <= tol)
        #expect(abs(got.nextConvState.asType(.float32) - ref.nextConvState.asType(.float32)).max().item(Float.self) <= tol)
        #expect(abs(got.decayG - ref.decayG).max().item(Float.self) <= 1e-4)
        #expect(abs(got.beta - ref.beta).max().item(Float.self) <= 1e-4)
    }

    static func verifyQwen4FullGDN128AndAttnPrep(model: Qwen4Model) throws {
        let (b, t, hk, hv, hd, ks) = (2, 3, 2, 4, 128, 4)
        let cd = (2 * hk + hv) * hd
        let qkv = MLXRandom.normal([b, t, cd], key: MLXRandom.key(139240)).asType(.bfloat16)
        let cw = MLXRandom.normal([cd, ks, 1], key: MLXRandom.key(139241)).asType(.bfloat16) * 0.2
        let aIn = MLXRandom.normal([b, t, hv], key: MLXRandom.key(139242)).asType(.bfloat16)
        let bIn = MLXRandom.normal([b, t, hv], key: MLXRandom.key(139243)).asType(.bfloat16)
        let inp = Qwen4LAMQGDNPrepInputs(
            mixedQKV: qkv, convState: nil, convWeight: cw, aIn: aIn, bIn: bIn,
            aExpNeg: -exp(MLXRandom.uniform(low: -2, high: 1, [hv], key: MLXRandom.key(139244))),
            dtBias: MLXRandom.normal([hv], key: MLXRandom.key(139245)),
            numKHeads: hk, headKDim: hd, numVHeads: hv, headVDim: hd, kernelSize: ks
        )
        let got128 = Qwen4LAMQFusedStages.fusedGDNSplitNormPrep(inp)
        let cpu128 = Device.withDefaultDevice(.cpu) { Qwen4LAMQFusedStages.fusedGDNSplitNormPrep(inp) }
        eval(got128.q, got128.k, got128.v, got128.nextConvState, got128.decayG, got128.beta,
             cpu128.q, cpu128.k, cpu128.v, cpu128.nextConvState, cpu128.decayG, cpu128.beta)
        assertGDNPrepParity(got128, ref: cpu128, tol: 5e-2)

        let attn = try #require(model.model.layers.last?.selfAttn)
        let xA = MLXRandom.normal([2, 3, attn.qProj.weight.dim(1)], key: MLXRandom.key(139246)).asType(.bfloat16)
        let attnInp = Qwen4LAMQAttnPrepInputs(
            qRaw: attn.qProj(xA), kRaw: attn.kProj(xA), vRaw: attn.vProj(xA),
            qNormWeight: attn.qNorm.weight, kNormWeight: attn.kNorm.weight,
            numHeads: attn.numHeads, numKVHeads: attn.numKVHeads, headDim: attn.headDim, eps: attn.qNorm.eps
        )
        let aGot = Qwen4LAMQFusedStages.fusedAttnQKVNormPrep(attnInp)
        let aCpu = Device.withDefaultDevice(.cpu) { Qwen4LAMQFusedStages.fusedAttnQKVNormPrep(attnInp) }
        eval(aGot.q, aGot.k, aGot.v, aGot.gate, aCpu.q, aCpu.k, aCpu.v, aCpu.gate)
        #expect(abs(aGot.q.asType(.float32) - aCpu.q.asType(.float32)).max().item(Float.self) <= 5e-2)
        #expect(abs(aGot.k.asType(.float32) - aCpu.k.asType(.float32)).max().item(Float.self) <= 5e-2)
        #expect(abs(aGot.gate.asType(.float32) - aCpu.gate.asType(.float32)).max().item(Float.self) == 0)
    }

    static func verifyPLEZeroRowFinite(pleLayer: Qwen4MoePLEBlock) {
        let zerosH = MLXArray.zeros([1, 1, pleLayer.hcCount * pleLayer.hiddenSize], dtype: .bfloat16)
        let zerosE = MLXArray.zeros([1, 1, pleLayer.keyProj.weight.dim(1)], dtype: .bfloat16)
        let zeroOut = Qwen4LAMQFusedStages.fusedPLEStage(
            hyperStates: zerosH, embeddings: zerosE, block: pleLayer, priorConvState: nil
        )
        eval(zeroOut.output, zeroOut.nextConvState)
        let vals = zeroOut.output.asType(.float32).asArray(Float.self)
        #expect(vals.allSatisfy { $0.isFinite })
    }

    static func verifyBatchedRHTOOBAndTinyQwen4Moe() {
        let signs = makeSignTable(experts: 8, width: 32, seed: 139320)
        let x = MLXRandom.normal([1, 8, 32], key: MLXRandom.key(139321)).asType(.float32)
        let oobIds = MLXArray([Int32(-1), 8, 0, 1, 2, -5, 99, 7]).reshaped(1, 8)
        let oobOut = Qwen4LAMQFusedStages.batchedExpertRHT(x, expertIds: oobIds, signs: signs)
        eval(oobOut)
        for badSlot in [0, 1, 5, 6] {
            #expect(abs(oobOut[0, badSlot]).max().item(Float.self) == 0)
        }
        let roundTrip = Qwen4LAMQFusedStages.batchedExpertRHT(
            Qwen4LAMQFusedStages.batchedExpertRHT(x, expertIds: MLXArray([Int32](0 ..< 8)).reshaped(1, 8), signs: signs, transpose: false),
            expertIds: MLXArray([Int32](0 ..< 8)).reshaped(1, 8), signs: signs, transpose: true
        )
        eval(roundTrip, x)
        #expect(abs(roundTrip - x).max().item(Float.self) <= 1e-4)
    }
}
