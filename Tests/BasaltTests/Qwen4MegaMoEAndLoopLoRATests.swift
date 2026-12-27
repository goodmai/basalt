@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 MegaMoE Multi-TG, Zero-Sync Verify Grouping, and 2-Stage LoopLoRA Parity (#228, #1777)", .serialized)
struct Qwen4MegaMoEAndLoopLoRATests {
    @Test("Multi-TG Qwen4MegaMoEKernel dense matches reference across odd dims, <8-element DJ-12 buffers, and shared experts")
    func megaMoEDenseOddAndSmallDJ12Parity() throws {
        Qwen4MegaMoEKernel.resetKernelStatus()
        let cases: [(b: Int, d: Int, h: Int, e: Int, k: Int, shH: Int, shGate: Bool, dtype: DType, seed: UInt64)] = [
            (1, 3, 5, 3, 2, 0, false, .float32, 31001),
            (1, 7, 19, 5, 2, 11, true, .float32, 31002),
            (2, 17, 33, 7, 3, 13, false, .bfloat16, 31003),
            (3, 65, 37, 8, 2, 19, true, .float16, 31004),
        ]
        for c in cases {
            let x = MLXRandom.normal([c.b, 1, c.d], key: MLXRandom.key(c.seed)).asType(c.dtype) * Float(0.25)
            let rw = MLXRandom.normal([c.e, c.d], key: MLXRandom.key(c.seed + 1)).asType(c.dtype) * Float(0.2)
            let uw = MLXRandom.normal([c.e, c.h, c.d], key: MLXRandom.key(c.seed + 2)).asType(c.dtype) * Float(0.15)
            let gw = MLXRandom.normal([c.e, c.h, c.d], key: MLXRandom.key(c.seed + 3)).asType(c.dtype) * Float(0.15)
            let dw = MLXRandom.normal([c.e, c.d, c.h], key: MLXRandom.key(c.seed + 4)).asType(c.dtype) * Float(0.15)
            let shU: MLXArray? = c.shH > 0 ? MLXRandom.normal([c.shH, c.d], key: MLXRandom.key(c.seed + 5)).asType(c.dtype) * Float(0.15) : nil
            let shG: MLXArray? = c.shH > 0 ? MLXRandom.normal([c.shH, c.d], key: MLXRandom.key(c.seed + 6)).asType(c.dtype) * Float(0.15) : nil
            let shD: MLXArray? = c.shH > 0 ? MLXRandom.normal([c.d, c.shH], key: MLXRandom.key(c.seed + 7)).asType(c.dtype) * Float(0.15) : nil
            let shR: MLXArray? = c.shGate ? MLXRandom.normal([1, c.d], key: MLXRandom.key(c.seed + 8)).asType(c.dtype) * Float(0.2) : nil
            let inp = Qwen4MegaMoEDenseInputs(
                x: x, routerWeight: rw, upWeight: uw, gateWeight: gw, downWeight: dw,
                topK: c.k, normTopkProb: true,
                sharedUpWeight: shU, sharedGateWeight: shG, sharedDownWeight: shD, sharedRouterWeight: shR
            )
            let got = try #require(Qwen4MegaMoEKernel.runDense(inp))
            let ref = Self.referenceDenseMegaMoE(inp)
            eval(got, ref)
            #expect(got.shape == x.shape)
            #expect(got.dtype == c.dtype)
            let tol: Float = c.dtype == .float32 ? 1e-4 : 0.06
            let diff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            #expect(diff <= tol, "b=\(c.b) d=\(c.d) h=\(c.h) dtype=\(c.dtype) diff=\(diff)")
        }
        let status = Qwen4MegaMoEKernel.nativeKernelStatus()
        #expect(status.gpuAvailable)
        #expect(status.denseHits >= UInt64(cases.count))
    }

    @Test("Multi-TG Qwen4MegaMoEKernel Q4 and Q8 affine match stock SwitchGLU across batch sizes and group sizes")
    func megaMoEQAffineQ4Q8AndSharedParity() throws {
        Qwen4MegaMoEKernel.resetKernelStatus()
        let baseCfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(TinyModel.Family.qwen4Exp.config.utf8)).validated()
        let configs: [(bits: Int, groupSize: Int, batch: Int, dtype: DType, seed: UInt64)] = [
            (4, 32, 1, .bfloat16, 31101),
            (4, 64, 2, .bfloat16, 31102),
            (8, 32, 1, .float16, 31103),
            (8, 64, 4, .float32, 31104),
        ]
        for cfgCase in configs {
            var cfg = baseCfg
            cfg.base.hiddenSize = max(cfg.base.hiddenSize, cfgCase.groupSize)
            cfg.moeIntermediateSize = max(cfg.moeIntermediateSize, cfgCase.groupSize)
            let block = Qwen4ExpSparseMoeBlock(cfg)
            quantize(model: block, groupSize: cfgCase.groupSize, bits: cfgCase.bits, mode: .affine) { path, _ in
                path.contains("switch_mlp")
            }
            let x = MLXRandom.normal([cfgCase.batch, 1, cfg.base.hiddenSize], key: MLXRandom.key(cfgCase.seed)).asType(cfgCase.dtype) * Float(0.3)
            let kids = block.switchMLP.children()
            guard case .value(let upM)? = kids["up_proj"], case .value(let gateM)? = kids["gate_proj"], case .value(let downM)? = kids["down_proj"],
                  let upQ = upM as? QuantizedSwitchLinear, let gateQ = gateM as? QuantizedSwitchLinear, let downQ = downM as? QuantizedSwitchLinear
            else { Issue.record("Expected QuantizedSwitchLinear children"); return }
            block.train(false)
            let kernelOut = try #require(Qwen4MegaMoEKernel.runQAffine(Qwen4MegaMoEQAffineInputs(
                x: x, routerWeight: block.gate.weight, up: upQ, gate: gateQ, down: downQ,
                topK: cfg.numExpertsPerToken, normTopkProb: cfg.normTopkProb,
                sharedOut: block.sharedExpert?(x), sharedGate: block.sharedExpertGate?(x)
            )))
            block.train(true)
            let stockOut = block(x)
            eval(kernelOut, stockOut)
            let diff = abs(kernelOut.asType(.float32) - stockOut.asType(.float32)).max().item(Float.self)
            #expect(diff <= 0.08, "bits=\(cfgCase.bits) gs=\(cfgCase.groupSize) batch=\(cfgCase.batch) diff=\(diff)")
        }
        #expect(Qwen4MegaMoEKernel.nativeKernelStatus().qAffineHits >= UInt64(configs.count))
    }

    @Test("Qwen4MegaMoEKernel returns nil on CPU fallback and rejects out-of-range shapes while tracking status")
    func megaMoECPUFallbackAndLimitRejection() throws {
        Qwen4MegaMoEKernel.resetKernelStatus()
        #expect(!Qwen4MegaMoEKernel.fitsThreadgroupLimits(batch: 9, modelDim: 64, hiddenDim: 64, numExperts: 8, topK: 2))
        #expect(!Qwen4MegaMoEKernel.fitsThreadgroupLimits(batch: 1, modelDim: 2049, hiddenDim: 64, numExperts: 8, topK: 2))
        let cfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(TinyModel.Family.qwen4Exp.config.utf8)).validated()
        let moe = Qwen4ExpSparseMoeBlock(cfg)
        let x = MLXRandom.normal([1, 1, cfg.base.hiddenSize], key: MLXRandom.key(31200)).asType(.float32)
        let cpuResult = Device.withDefaultDevice(.cpu) {
            (Qwen4MegaMoEKernel.forward(x: x, block: moe), Qwen4MegaMoEKernel.nativeKernelStatus())
        }
        #expect(cpuResult.0 == nil)
        #expect(!cpuResult.1.gpuAvailable)
        #expect(cpuResult.1.fallbackHits >= 1)
    }
}

extension Qwen4MegaMoEAndLoopLoRATests {
    @Test("Zero-sync GPU verify grouping plan matches CPU plan bit-for-bit across M=1,2,4,8, colliding, disjoint, remapped, and <8 DJ-12 cases")
    func verifyGPUGroupPlanMatchesCPUExact() throws {
        Qwen4VerifyMoEKernels.resetKernelStatus()
        let cases: [(routed: [Int], topK: Int, numExp: Int, slots: [Int32])] = [
            ([2, 0], 2, 4, [3, 1, 0, 2]),
            ([1, 1, 1, 1], 2, 8, [0, 5, 2, 3, 4, 1, 6, 7]),
            ([0, 1, 2, 3, 4, 5, 6, 7], 2, 8, [7, 6, 5, 4, 3, 2, 1, 0]),
            ([3, 1, 3, 2, 1, 3, 0, 2, 3, 1, 0, 3, 2, 1, 3, 0], 2, 8, [4, 2, 5, 0, 1, 3, 6, 7]),
        ]
        for c in cases {
            let cpuPlan = try #require(Qwen4VerifyExpertGroupPlan.build(routed: c.routed, topK: c.topK, numExperts: c.numExp) { e in
                let s = Int(c.slots[e])
                return Qwen4VerifyExpertSlots(up: s, gate: s, down: s)
            })
            let slotArr = MLXArray(c.slots, [c.numExp])
            let gpuPlan = try #require(Qwen4VerifyExpertGroupPlan.buildOnGPU(
                indices: MLXArray(c.routed.map(Int32.init), [c.routed.count]), topK: c.topK,
                upSlotMap: slotArr, gateSlotMap: slotArr, downSlotMap: slotArr
            ))
            let stats = try #require(gpuPlan.stats)
            eval(gpuPlan.pairTok, gpuPlan.pairExp, gpuPlan.pairOut, gpuPlan.upGateMeta, gpuPlan.downMeta, stats,
                 cpuPlan.pairTok, cpuPlan.pairExp, cpuPlan.pairOut, cpuPlan.upGateMeta, cpuPlan.downMeta)
            let statsHost = stats.asArray(Int32.self)
            try #require(statsHost.count >= 3)
            #expect(Int(statsHost[0]) == cpuPlan.uniqueCount)
            #expect(Int(statsHost[1]) == c.routed.count)
            #expect(statsHost[2] == 0)
            let p = c.routed.count
            #expect(Array(gpuPlan.pairTok.asArray(Int32.self).prefix(p)) == Array(cpuPlan.pairTok.asArray(Int32.self).prefix(p)))
            #expect(Array(gpuPlan.pairExp.asArray(Int32.self).prefix(p)) == Array(cpuPlan.pairExp.asArray(Int32.self).prefix(p)))
            #expect(Array(gpuPlan.pairOut.asArray(Int32.self).prefix(p)) == Array(cpuPlan.pairOut.asArray(Int32.self).prefix(p)))
            let metaLen = cpuPlan.uniqueCount * 4
            #expect(Array(gpuPlan.upGateMeta.asArray(Int32.self).prefix(metaLen)) == Array(cpuPlan.upGateMeta.asArray(Int32.self).prefix(metaLen)))
            #expect(Array(gpuPlan.downMeta.asArray(Int32.self).prefix(metaLen)) == Array(cpuPlan.downMeta.asArray(Int32.self).prefix(metaLen)))
        }
        let missMap = MLXArray([Int32(0), -1, 1, -1])
        let missPlan = try #require(Qwen4VerifyExpertGroupPlan.buildOnGPU(
            indices: MLXArray([Int32(0), 1, 2, 3]), topK: 2, upSlotMap: missMap, gateSlotMap: missMap, downSlotMap: missMap
        ))
        let missStats = try #require(missPlan.stats)
        eval(missStats)
        let missHost = missStats.asArray(Int32.self)
        try #require(missHost.count >= 3)
        #expect(missHost[2] == 2)
        #expect(Qwen4VerifyMoEKernels.nativeKernelStatus().gpuPlanHits >= UInt64(cases.count + 1))
    }
}

extension Qwen4MegaMoEAndLoopLoRATests {
    @Test("GPU verify plan scatter parity across 32/64/256 boundaries including stats and zeroed tails (H6)")
    func verifyPlanScatterParity() throws {
        let sizes = [32, 64, 128, 256]
        let numExp = 16
        let slots = (0 ..< numExp).map { Int32((($0 * 7) + 3) % numExp) }
        let slotArr = MLXArray(slots, [numExp])
        for p in sizes {
            let routed = (0 ..< p).map { (($0 * 11) ^ ($0 >> 2)) % numExp }
            let cpuPlan = try #require(Qwen4VerifyExpertGroupPlan.build(routed: routed, topK: 4, numExperts: numExp) { e in
                let s = Int(slots[e])
                return Qwen4VerifyExpertSlots(up: s, gate: s, down: s)
            })
            let gpuPlan = try #require(Qwen4VerifyExpertGroupPlan.buildOnGPU(
                indices: MLXArray(routed.map(Int32.init), [p]), topK: 4,
                upSlotMap: slotArr, gateSlotMap: slotArr, downSlotMap: slotArr
            ))
            let stats = try #require(gpuPlan.stats)
            eval(gpuPlan.pairTok, gpuPlan.pairExp, gpuPlan.pairOut, gpuPlan.upGateMeta, gpuPlan.downMeta, stats,
                 cpuPlan.pairTok, cpuPlan.pairExp, cpuPlan.pairOut, cpuPlan.upGateMeta, cpuPlan.downMeta)
            let statsHost = stats.asArray(Int32.self)
            try #require(statsHost.count >= 3)
            #expect(Int(statsHost[0]) == cpuPlan.uniqueCount && Int(statsHost[1]) == p && statsHost[2] == 0)
            let tokHost = gpuPlan.pairTok.asArray(Int32.self)
            let expHost = gpuPlan.pairExp.asArray(Int32.self)
            let outHost = gpuPlan.pairOut.asArray(Int32.self)
            #expect(Array(tokHost.prefix(p)) == Array(cpuPlan.pairTok.asArray(Int32.self).prefix(p)))
            #expect(Array(expHost.prefix(p)) == Array(cpuPlan.pairExp.asArray(Int32.self).prefix(p)))
            #expect(Array(outHost.prefix(p)) == Array(cpuPlan.pairOut.asArray(Int32.self).prefix(p)))
            #expect(tokHost.dropFirst(p).allSatisfy { $0 == 0 })
            let metaLen = cpuPlan.uniqueCount * 4
            let ugHost = gpuPlan.upGateMeta.asArray(Int32.self)
            #expect(Array(ugHost.prefix(metaLen)) == Array(cpuPlan.upGateMeta.asArray(Int32.self).prefix(metaLen)))
            #expect(ugHost.dropFirst(metaLen).allSatisfy { $0 == 0 })
        }
    }

    @Test("Qwen4MegaMoEKernel rejects malformed rank, dtype, scale/bias shape, and partial shared inputs safely (H4)")
    func qAffineAndDenseRejectMalformedInputs() throws {
        let (e, d, h, gs) = (2, 64, 64, 32)
        let x = MLXArray.ones([1, 1, d], dtype: .float16)
        let router = MLXArray.ones([e, d], dtype: .float16)
        let makeQ = { (w: MLXArray, s: MLXArray, b: MLXArray) throws -> QuantizedSwitchLinear in
            let q = QuantizedSwitchLinear(
                SwitchLinear(inputDims: d, outputDims: h, numExperts: e, bias: false),
                groupSize: gs, bits: 4, mode: .affine
            )
            try q.update(parameters: ModuleParameters.unflattened(["weight": w, "scales": s, "biases": b]), verify: .none)
            return q
        }
        let goodW = MLXArray.zeros([e, h, d / 8], dtype: .uint32)
        let goodS = MLXArray.ones([e, h, d / gs], dtype: .float16)
        let goodB = MLXArray.zeros([e, h, d / gs], dtype: .float16)
        let badDownS = MLXArray.ones([e, d, 1], dtype: .float16)
        let up = try makeQ(goodW, goodS, goodB)
        let gate = try makeQ(goodW, goodS, goodB)
        let badDown = try makeQ(goodW, badDownS, goodB)
        #expect(Qwen4MegaMoEKernel.runQAffine(Qwen4MegaMoEQAffineInputs(
            x: x, routerWeight: router, up: up, gate: gate, down: badDown,
            topK: 1, normTopkProb: true, sharedOut: nil, sharedGate: nil
        )) == nil)
        let badRouter = MLXArray.ones([e], dtype: .float16)
        let goodDown = try makeQ(goodW, goodS, goodB)
        #expect(Qwen4MegaMoEKernel.runQAffine(Qwen4MegaMoEQAffineInputs(
            x: x, routerWeight: badRouter, up: up, gate: gate, down: goodDown,
            topK: 1, normTopkProb: true, sharedOut: nil, sharedGate: nil
        )) == nil)
        let badTypeW = try makeQ(MLXArray.zeros([e, h, d / 8], dtype: .int32), goodS, goodB)
        #expect(Qwen4MegaMoEKernel.runQAffine(Qwen4MegaMoEQAffineInputs(
            x: x, routerWeight: router, up: badTypeW, gate: gate, down: goodDown,
            topK: 1, normTopkProb: true, sharedOut: nil, sharedGate: nil
        )) == nil)
        #expect(Qwen4MegaMoEKernel.runQAffine(Qwen4MegaMoEQAffineInputs(
            x: x, routerWeight: router, up: up, gate: gate, down: goodDown,
            topK: 1, normTopkProb: true, sharedOut: nil, sharedGate: MLXArray.ones([1], dtype: .float16)
        )) == nil)
        let denseW = MLXArray.ones([e, h, d], dtype: .float16)
        #expect(Qwen4MegaMoEKernel.runDense(Qwen4MegaMoEDenseInputs(
            x: x, routerWeight: router, upWeight: denseW, gateWeight: denseW, downWeight: denseW,
            topK: 1, normTopkProb: true,
            sharedUpWeight: MLXArray.ones([h, d], dtype: .float16),
            sharedGateWeight: nil, sharedDownWeight: nil, sharedRouterWeight: nil
        )) == nil)
    }

    @Test("Zero-sync GPU-grouped Qwen4VerifyMoEKernels matches ungrouped reference for M=1,2,4,8 with colliding and disjoint experts")
    func verifyGPUGroupedEndToEndParityAcrossM1To8() throws {
        Qwen4VerifyMoEKernels.resetKernelStatus()
        let cases: [(steps: Int, topK: Int, kIn: Int, nOut: Int, collide: Bool, seed: UInt64)] = [
            (1, 2, 64, 67, false, 31301),
            (2, 2, 128, 131, true, 31302),
            (4, 2, 128, 128, false, 31303),
            (8, 2, 128, 131, true, 31304),
        ]
        for c in cases {
            let numExp = max(8, c.steps * c.topK)
            let up = Self.makeQ3Bank(slots: numExp, nOut: 512, k: c.kIn, seed: c.seed)
            let gate = Self.makeQ3Bank(slots: numExp, nOut: 512, k: c.kIn, seed: c.seed + 10)
            let down = Self.makeQ3Bank(slots: numExp, nOut: c.nOut, k: 512, seed: c.seed + 20)
            let upPre = MLXRandom.uniform(low: 0.7, high: 1.3, [numExp, c.kIn], key: MLXRandom.key(c.seed + 30)).asType(.bfloat16)
            let gatePre = MLXRandom.uniform(low: 0.7, high: 1.3, [numExp, c.kIn], key: MLXRandom.key(c.seed + 40)).asType(.bfloat16)
            let downPre = MLXRandom.uniform(low: 0.7, high: 1.3, [numExp, 512], key: MLXRandom.key(c.seed + 50)).asType(.bfloat16)
            var routed: [Int] = []
            routed.reserveCapacity(c.steps * c.topK)
            for s in 0 ..< c.steps {
                for k in 0 ..< c.topK {
                    routed.append(c.collide ? (k == 0 ? 0 : (1 + (s % 2))) : ((s * c.topK + k) % numExp))
                }
            }
            let x = MLXRandom.normal([1, c.steps, c.kIn], key: MLXRandom.key(c.seed + 60)).asType(.bfloat16)
            let plan = try #require(Qwen4VerifyExpertGroupPlan.buildIdentityOnGPU(
                indices: MLXArray(routed.map(Int32.init), [1, c.steps, c.topK]), topK: c.topK, numExperts: numExp
            ))
            let act = try #require(Qwen4VerifyMoEKernels.upGateQ3SiluGrouped(Qwen4VerifyUpGateInputs(
                x: x, plan: plan, upPreScale: upPre, gatePreScale: gatePre, up: up, gate: gate
            )))
            let ye = try #require(Qwen4VerifyMoEKernels.downQ3Grouped(Qwen4VerifyDownInputs(
                act: act, plan: plan, preScale: downPre, down: down, steps: c.steps, topK: c.topK
            )))
            let refYe = Self.referenceVerifyMoE(
                x: x, routed: routed, topK: c.topK,
                banks: Self.RefQ3Banks(up: up, gate: gate, down: down, upPre: upPre, gatePre: gatePre, downPre: downPre)
            )
            eval(ye, refYe)
            let diff = abs(ye.asType(.float32) - refYe.asType(.float32)).max().item(Float.self)
            #expect(diff <= 0.15, "steps=\(c.steps) collide=\(c.collide) diff=\(diff)")
        }
        let status = Qwen4VerifyMoEKernels.nativeKernelStatus()
        #expect(status.gpuPlanHits >= UInt64(cases.count))
        #expect(status.upGateHits >= UInt64(cases.count))
        #expect(status.downHits >= UInt64(cases.count))
    }

    @Test("Zero-sync verify GPU plan returns nil cleanly on CPU fallback")
    func verifyGPUGroupPlanCPUFallback() {
        Qwen4VerifyMoEKernels.resetKernelStatus()
        let idx = MLXArray([Int32(0), 1, 0, 1])
        let map = MLXArray([Int32(0), 1, 2, 3])
        let res = Device.withDefaultDevice(.cpu) {
            (
                Qwen4VerifyExpertGroupPlan.buildIdentityOnGPU(indices: idx, topK: 2, numExperts: 4),
                Qwen4VerifyExpertGroupPlan.buildOnGPU(indices: idx, topK: 2, upSlotMap: map, gateSlotMap: map, downSlotMap: map),
                Qwen4VerifyMoEKernels.nativeKernelStatus()
            )
        }
        #expect(res.0 == nil)
        #expect(res.1 == nil)
        #expect(!res.2.gpuAvailable)
        #expect(res.2.fallbackHits >= 2)
    }
}

extension Qwen4MegaMoEAndLoopLoRATests {
    @Test("2-stage loopLoRAAddKernel matches dense x @ A.T @ B.T across ranks, odd dims, <8 DJ-12 shapes, gating, and dtypes")
    func twoStageLoopLoRAParityAcrossShapesRanksAndDTypes() throws {
        Qwen4LoopMetalKernels.resetKernelStatus()
        let cases: [(nTok: Int, rank: Int, inDim: Int, outDim: Int, dtype: DType, gated: Bool, seed: UInt64)] = [
            (1, 1, 3, 5, .float32, false, 31401),
            (1, 4, 7, 19, .bfloat16, true, 31402),
            (3, 8, 65, 129, .float16, true, 31403),
            (7, 16, 256, 512, .bfloat16, false, 31404),
            (33, 32, 128, 256, .float32, true, 31405),
        ]
        for c in cases {
            let x = MLXRandom.normal([c.nTok, c.inDim], key: MLXRandom.key(c.seed)).asType(c.dtype) * Float(0.25)
            let a = MLXRandom.normal([c.rank, c.inDim], key: MLXRandom.key(c.seed + 1)).asType(c.dtype) * Float(0.2)
            let b = MLXRandom.normal([c.outDim, c.rank], key: MLXRandom.key(c.seed + 2)).asType(c.dtype) * Float(0.2)
            let y = MLXRandom.normal([c.nTok, c.outDim], key: MLXRandom.key(c.seed + 3)).asType(c.dtype) * Float(0.3)
            let omega: Float? = c.gated ? 0.25 : nil
            let flags: MLXArray? = c.gated ? MLXArray((0 ..< c.nTok).map { Float($0 % 2 == 0 ? 1 : 0) }) : nil
            let hook = Qwen4LoopBridge.LoRAHook(a: MLX.materialize(a), bEff: MLX.materialize(b), codaOmega: omega)
            let got = try #require(Qwen4LoopMetalKernels.loraAddGPU(x: x, hook: hook, y: y, gateFlags: flags))
            var delta = matmul(matmul(x.asType(.float32), a.asType(.float32).T), b.asType(.float32).T)
            if let flags, let omega {
                let scale = MLX.where(flags.reshaped(-1, 1) .> 0.5, MLXArray(omega), MLXArray(Float(1.0)))
                delta = delta * scale
            }
            let ref = (y.asType(.float32) + delta).asType(c.dtype)
            eval(got, ref)
            #expect(got.shape == y.shape)
            #expect(got.dtype == c.dtype)
            let tol: Float = c.dtype == .float32 ? 1e-4 : 0.05
            let diff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            #expect(diff <= tol, "nTok=\(c.nTok) rank=\(c.rank) in=\(c.inDim) out=\(c.outDim) dtype=\(c.dtype) diff=\(diff)")
        }
        let satHook = Qwen4LoopBridge.LoRAHook(
            a: MLX.materialize((MLXArray.ones([2, 8]) * Float(100)).asType(.float16)),
            bEff: MLX.materialize((MLXArray.ones([8, 2]) * Float(100)).asType(.float16)),
            codaOmega: nil
        )
        let satOut = try #require(Qwen4LoopMetalKernels.loraAddGPU(
            x: (MLXArray.ones([1, 8]) * Float(100)).asType(.float16), hook: satHook,
            y: MLXArray.zeros([1, 8], dtype: .float16), gateFlags: nil
        ))
        eval(satOut)
        #expect(all(isFinite(satOut)).item(Bool.self))
        #expect(Qwen4LoopMetalKernels.nativeKernelStatus().loraMetalHits >= UInt64(cases.count + 1))
    }

    @Test("Qwen4LoopBridge.applyBlockLoRA matches CPU fallback and loraAddGPU returns nil on CPU while tracking status")
    func twoStageLoopLoRABridgeAndCPUFallback() throws {
        Qwen4LoopMetalKernels.resetKernelStatus()
        let (nTok, dim, rank) = (4, 32, 4)
        let x = MLXRandom.normal([1, nTok, dim], key: MLXRandom.key(31501)).asType(.bfloat16) * Float(0.3)
        let y = MLXRandom.normal([1, nTok, dim], key: MLXRandom.key(31502)).asType(.bfloat16) * Float(0.3)
        let a = MLXRandom.normal([rank, dim], key: MLXRandom.key(31503)).asType(.float32) * Float(0.2)
        let b = MLXRandom.normal([dim, rank], key: MLXRandom.key(31504)).asType(.float32) * Float(0.2)
        let hook = Qwen4LoopBridge.LoRAHook(a: MLX.materialize(a), bEff: MLX.materialize(b), codaOmega: 0.4)
        let key = Qwen4LoopBridge.LoRAHookKey(pass: 1, layer: 2, target: .dualAttn)
        let cfg = Qwen4LoopBridgeConfig(coreStart: 1, coreEnd: 3, numPasses: 2, hiddenSize: dim, mixerLayers: [2])
        let bridge = Qwen4LoopBridge(config: cfg, dualMixers: [:], loraHooks: [key: hook])
        let flags = MLXArray([Float(0), 1, 0, 1])
        let gpuOut = bridge.applyBlockLoRA(pass: 1, layer: 2, target: .dualAttn, input: x, output: y, afterCloseFlags: flags)
        let (cpuLoRANil, cpuOut, cpuStatus) = Device.withDefaultDevice(.cpu) {
            let direct = Qwen4LoopMetalKernels.loraAddGPU(x: x, hook: hook, y: y, gateFlags: flags)
            let fallback = bridge.applyBlockLoRA(pass: 1, layer: 2, target: .dualAttn, input: x, output: y, afterCloseFlags: flags)
            return (direct, fallback, Qwen4LoopMetalKernels.nativeKernelStatus())
        }
        eval(gpuOut, cpuOut)
        #expect(cpuLoRANil == nil)
        #expect(!cpuStatus.gpuAvailable)
        #expect(cpuStatus.loraMetalHits >= 1)
        #expect(cpuStatus.loraFallbackHits >= 1)
        let diff = abs(gpuOut.asType(.float32) - cpuOut.asType(.float32)).max().item(Float.self)
        #expect(diff <= 0.05)
    }
}

private extension Qwen4MegaMoEAndLoopLoRATests {
    static func referenceDenseMegaMoE(_ inp: Qwen4MegaMoEDenseInputs) -> MLXArray {
        let d = inp.x.dim(-1)
        let b = inp.x.size / d
        let x2d = inp.x.reshaped(b, d)
        let logits = matmul(x2d.asType(.float32), inp.routerWeight.asType(.float32).T)
        let routed = FusedMoERouterKernel.reference(logits, k: inp.topK, normTopkProb: inp.normTopkProb, softmaxBeforeTopK: true, weightDType: .float32)
        eval(routed.indices, routed.weights)
        let ids = routed.indices.asArray(Int32.self)
        let wts = routed.weights.asArray(Float.self)
        var rows: [MLXArray] = []
        for tok in 0 ..< b {
            let xt = x2d[tok ..< (tok + 1), 0...].asType(.float32)
            var acc = MLXArray.zeros([1, d], dtype: .float32)
            for s in 0 ..< inp.topK {
                let eid = Int(ids[tok * inp.topK + s])
                let u = matmul(xt, inp.upWeight[eid].asType(.float32).T).asType(inp.x.dtype).asType(.float32)
                let g = matmul(xt, inp.gateWeight[eid].asType(.float32).T).asType(inp.x.dtype).asType(.float32)
                let act = (silu(g) * u).asType(inp.x.dtype).asType(.float32)
                let dn = matmul(act, inp.downWeight[eid].asType(.float32).T).asType(inp.x.dtype).asType(.float32)
                acc = acc + dn * wts[tok * inp.topK + s]
            }
            if let shU = inp.sharedUpWeight, let shG = inp.sharedGateWeight, let shD = inp.sharedDownWeight {
                let sg = matmul(xt, shG.asType(.float32).T)
                let su = matmul(xt, shU.asType(.float32).T)
                let sAct = (silu(sg) * su).asType(inp.x.dtype).asType(.float32)
                var shOut = matmul(sAct, shD.asType(.float32).T).asType(inp.x.dtype).asType(.float32)
                if let shR = inp.sharedRouterWeight {
                    let gVal = sigmoid(matmul(xt, shR.asType(.float32).T)).asType(inp.x.dtype).asType(.float32)
                    shOut = shOut * gVal
                }
                acc = acc + shOut
            }
            rows.append(acc.asType(inp.x.dtype))
        }
        return concatenated(rows, axis: 0).reshaped(inp.x.shape)
    }

    static func makeQ3Bank(slots: Int, nOut: Int, k: Int, seed: UInt64) -> MACaQPackedWeights {
        let raw = MLXRandom.normal([slots, nOut, k], key: MLXRandom.key(seed)).asType(.bfloat16) * Float(0.05)
        let q = MLX.quantized(raw, groupSize: 64, bits: 3, mode: .affine)
        return MACaQPackedWeights(weight: q.wq, scales: q.scales, biases: q.biases)
    }

    struct RefQ3Banks {
        let up, gate, down: MACaQPackedWeights
        let upPre, gatePre, downPre: MLXArray
    }

    static func referenceVerifyMoE(x: MLXArray, routed: [Int], topK: Int, banks: RefQ3Banks) -> MLXArray {
        let (steps, kIn, nOut) = (x.dim(1), x.dim(2), banks.down.weight.dim(1))
        let xFlat = x.reshaped(steps, kIn)
        var rows: [MLXArray] = []
        rows.reserveCapacity(steps * topK)
        for p in 0 ..< (steps * topK) {
            let (tok, exp) = (p / topK, routed[p])
            let xt = xFlat[tok ..< (tok + 1), 0...]
            let rUp = MACaQFusedKernels.blockHadamard(xt, scaleVector: banks.upPre[exp], blockSize: 64)
            let rGate = MACaQFusedKernels.blockHadamard(xt, scaleVector: banks.gatePre[exp], blockSize: 64)
            let uOut = MLX.quantizedMM(
                rUp, banks.up.weight[exp], scales: banks.up.scales[exp], biases: banks.up.biases![exp],
                transpose: true, groupSize: 64, bits: 3, mode: .affine
            )
            let gOut = MLX.quantizedMM(
                rGate, banks.gate.weight[exp], scales: banks.gate.scales[exp], biases: banks.gate.biases![exp],
                transpose: true, groupSize: 64, bits: 3, mode: .affine
            )
            let act = (silu(gOut.asType(.float32)) * uOut.asType(.float32)).asType(x.dtype)
            let rAct = MACaQFusedKernels.blockHadamard(act, scaleVector: banks.downPre[exp], blockSize: 64)
            let dOut = MLX.quantizedMM(
                rAct, banks.down.weight[exp], scales: banks.down.scales[exp], biases: banks.down.biases![exp],
                transpose: true, groupSize: 64, bits: 3, mode: .affine
            )
            rows.append(dOut.reshaped(1, nOut))
        }
        return concatenated(rows, axis: 0).reshaped(1, steps, topK, nOut)
    }
}
