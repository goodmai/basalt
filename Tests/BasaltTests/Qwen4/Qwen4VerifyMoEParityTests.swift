@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 Verify Multi-Token Grouped MoE Kernels Parity (#228)", .serialized)
struct Qwen4VerifyMoEParityTests {
    @Test("Split reduction matches the stock TinyModel Qwen4 MoE block")
    func tinySplitParity() throws {
        let model = try TinyModel.make(.qwen4Moe)
        let block = try #require(model.namedModules().compactMap { $0.1 as? Qwen4ExpSparseMoeBlock }.first)
        block.train(true)
        let input = MLXRandom.normal([1, 4, 64], key: MLXRandom.key(149010)).asType(.bfloat16)
        let reference = block(input)
        block.train(false)
        let route = LatentMoEReduction.routeSoftmax(
            logits: block.gate(input), topK: block.topK, normTopkProb: block.normTopkProb
        )
        let experts = block.switchMLP(input, route.indices).reshaped(8, 64)
        let result = try #require(Qwen4VerifyMoEKernels.splitReduceGPU(
            yeRes: experts[MLXArray([Int32(0), 2, 4, 6])],
            yeMiss: experts[MLXArray([Int32(1), 3, 5, 7])],
            combineInv: [0, 4, 1, 5, 2, 6, 3, 7],
            weights: route.weights, sharedOut: block.sharedExpert?(input), sharedGate: block.sharedExpertGate?(input)
        ))
        let difference = abs(result.asType(.float32) - reference.asType(.float32)).max().item(Float.self)
        #expect(difference <= 0.02)
    }

    @Test("upGateQ3SiluGrouped and downQ3Grouped match unfused MLX reference across repeated experts, odd N, and P < 8")
    func groupedUpGateAndDownParity() {
        let cases: [(steps: Int, topK: Int, kIn: Int, inter: Int, nOut: Int, seed: UInt64)] = [
            (steps: 2, topK: 2, kIn: 128, inter: 512, nOut: 131, seed: 149001),
            (steps: 8, topK: 4, kIn: 256, inter: 512, nOut: 259, seed: 149002),
            (steps: 6, topK: 3, kIn: 128, inter: 512, nOut: 128, seed: 149003),
        ]
        for c in cases {
            let (slots, totalE) = (6, 8)
            let up = Self.makeQ3Bank(slots: slots, nOut: c.inter, k: c.kIn, seed: c.seed)
            let gate = Self.makeQ3Bank(slots: slots, nOut: c.inter, k: c.kIn, seed: c.seed + 10)
            let down = Self.makeQ3Bank(slots: slots, nOut: c.nOut, k: c.inter, seed: c.seed + 20)
            let upPre = MLXRandom.uniform(low: 0.7, high: 1.3, [totalE, c.kIn], key: MLXRandom.key(c.seed + 30)).asType(.bfloat16)
            let gatePre = MLXRandom.uniform(low: 0.7, high: 1.3, [totalE, c.kIn], key: MLXRandom.key(c.seed + 40)).asType(.bfloat16)
            let downPre = MLXRandom.uniform(low: 0.7, high: 1.3, [totalE, c.inter], key: MLXRandom.key(c.seed + 50)).asType(.bfloat16)
            let slotMap: [Int: Int] = [0: 2, 1: 0, 2: 4, 3: 1, 5: 5, 7: 3]
            let resident = [0, 1, 2, 3, 5, 7]
            var routed: [Int] = []
            routed.reserveCapacity(c.steps * c.topK)
            for s in 0 ..< c.steps {
                for k in 0 ..< c.topK {
                    let pick = (k == 0) ? 0 : resident[(s + k) % resident.count]
                    routed.append(pick)
                }
            }
            let plan = Qwen4VerifyExpertGroupPlan.build(
                routed: routed, topK: c.topK
            ) { slotMap[$0].map { Qwen4VerifyExpertSlots(up: $0, gate: $0, down: $0) } }!
            let x = MLXRandom.normal([1, c.steps, c.kIn], key: MLXRandom.key(c.seed + 60)).asType(.bfloat16)
            let act = Qwen4VerifyMoEKernels.upGateQ3SiluGrouped(Qwen4VerifyUpGateInputs(
                x: x, plan: plan, upPreScale: upPre, gatePreScale: gatePre, up: up, gate: gate
            ))!
            let ye = Qwen4VerifyMoEKernels.downQ3Grouped(Qwen4VerifyDownInputs(
                act: act, plan: plan, preScale: downPre, down: down, steps: c.steps, topK: c.topK
            ))!
            let banks = Self.RefBanks(
                up: up, gate: gate, down: down,
                upPre: upPre, gatePre: gatePre, downPre: downPre
            )
            let refYe = Self.referenceVerifyMoE(
                x: x, routed: routed, slotMap: slotMap, topK: c.topK, banks: banks
            )
            eval(ye, refYe)
            let maxDiff = abs(ye.asType(.float32) - refYe.asType(.float32)).max().item(Float.self)
            #expect(maxDiff <= 0.15, "steps=\(c.steps) topK=\(c.topK) nOut=\(c.nOut) maxDiff=\(maxDiff)")
        }
    }

    @Test("Qwen4VerifyMoEKernels returns nil cleanly on CPU fallback")
    func cpuFallbackReturnsNil() {
        let up = Self.makeQ3Bank(slots: 2, nOut: 512, k: 64, seed: 149100)
        let gate = Self.makeQ3Bank(slots: 2, nOut: 512, k: 64, seed: 149101)
        let down = Self.makeQ3Bank(slots: 2, nOut: 64, k: 512, seed: 149102)
        let pre = MLXArray.ones([64], dtype: .bfloat16)
        let downPre = MLXArray.ones([512], dtype: .bfloat16)
        let plan = Qwen4VerifyExpertGroupPlan.build(
            routed: [0, 1, 0, 1], topK: 2
        ) { Qwen4VerifyExpertSlots(up: $0, gate: $0, down: $0) }!
        let x = MLXArray.ones([1, 2, 64], dtype: .bfloat16)
        let act = MLXArray.ones([4, 512], dtype: .bfloat16)
        Device.withDefaultDevice(.cpu) {
            let ug = Qwen4VerifyMoEKernels.upGateQ3SiluGrouped(Qwen4VerifyUpGateInputs(
                x: x, plan: plan, upPreScale: pre, gatePreScale: pre, up: up, gate: gate
            ))
            let dn = Qwen4VerifyMoEKernels.downQ3Grouped(Qwen4VerifyDownInputs(
                act: act, plan: plan, preScale: downPre, down: down, steps: 2, topK: 2
            ))
            let sp = Qwen4VerifyMoEKernels.splitReduceGPU(
                yeRes: MLXArray.ones([2, 64], dtype: .bfloat16),
                yeMiss: MLXArray.ones([2, 64], dtype: .bfloat16),
                combineInv: [0, 2, 1, 3],
                weights: MLXArray.ones([1, 2, 2], dtype: .float32),
                sharedOut: nil,
                sharedGate: nil
            )
            #expect(ug == nil)
            #expect(dn == nil)
            #expect(sp == nil)
        }
    }

    @Test("splitReduceGPU matches concatenated gather + reduce with and without shared expert and gate, including P < 8")
    func splitReduceGPUParity() {
        let configs: [(steps: Int, topK: Int, nOut: Int, hasShared: Bool, hasGate: Bool, seed: UInt64)] = [
            (2, 2, 131, true, true, 149201),
            (8, 8, 256, true, true, 149202),
            (6, 4, 192, true, false, 149203),
            (3, 2, 64, false, false, 149204),
        ]
        for cfg in configs {
            let total = cfg.steps * cfg.topK
            let resCount = max(1, total * 2 / 3)
            let missCount = total - resCount
            var combInv = [Int32](repeating: 0, count: total)
            var rIdx = 0
            var mIdx = 0
            for i in 0 ..< total {
                if (i % 3 == 0 && mIdx < missCount) || rIdx >= resCount {
                    combInv[i] = Int32(resCount + mIdx)
                    mIdx += 1
                } else {
                    combInv[i] = Int32(rIdx)
                    rIdx += 1
                }
            }
            let yeRes = MLXRandom.normal([resCount, cfg.nOut], key: MLXRandom.key(cfg.seed)).asType(.bfloat16)
            let yeMiss = MLXRandom.normal([missCount, cfg.nOut], key: MLXRandom.key(cfg.seed + 1)).asType(.bfloat16)
            let weights = MLXRandom.uniform(low: 0.05, high: 0.5, [1, cfg.steps, cfg.topK], key: MLXRandom.key(cfg.seed + 2))
            let shOut: MLXArray? = cfg.hasShared ? MLXRandom.normal([1, cfg.steps, cfg.nOut], key: MLXRandom.key(cfg.seed + 3)).asType(.bfloat16) : nil
            let shGate: MLXArray? = cfg.hasGate ? MLXRandom.normal([1, cfg.steps, 1], key: MLXRandom.key(cfg.seed + 4)).asType(.bfloat16) : nil
            let got = Qwen4VerifyMoEKernels.splitReduceGPU(
                yeRes: yeRes, yeMiss: yeMiss, combineInv: combInv,
                weights: weights, sharedOut: shOut, sharedGate: shGate
            )!
            let merged = concatenated([yeRes, yeMiss], axis: 0)[MLXArray(combInv)].reshaped(1, cfg.steps, cfg.topK, cfg.nOut)
            var ref = (merged.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(.bfloat16)
            if let shOut {
                if let shGate {
                    ref = ref + sigmoid(shGate.asType(.float32)).asType(.bfloat16) * shOut
                } else {
                    ref = ref + shOut
                }
            }
            eval(got, ref)
            let diff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            #expect(diff <= 0.02, "steps=\(cfg.steps) topK=\(cfg.topK) nOut=\(cfg.nOut) diff=\(diff)")
        }
    }

    @Test("DFlash2MetalKernels.conv native bfloat16 matches applyBranchReference across branches and residual")
    func dflash2ConvSingleBFloat16Parity() {
        let conv = DFlash2DynamicConv2Tap(hiddenSize: 64, groupSize: 16)
        let x = MLXRandom.normal([1, 8, 64], key: MLXRandom.key(149301)).asType(.bfloat16)
        let resid = MLXRandom.normal([1, 8, 64], key: MLXRandom.key(149302)).asType(.bfloat16)
        let dyn = conv.projectDynamicKernels(x)
        for branch in [0, 1] {
            for res: MLXArray? in [nil, resid] {
                let fast = conv.applyBranch(x, branch: branch, dyn: dyn, residual: res, useMetalKernel: true)
                let ref = conv.applyBranchReference(x, branch: branch, dyn: dyn, residual: res)
                eval(fast, ref)
                #expect(fast.dtype == .bfloat16)
                let diff = abs(fast.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                #expect(diff <= 0.02, "branch=\(branch) hasRes=\(res != nil) diff=\(diff)")
            }
        }
    }

}

extension Qwen4VerifyMoEParityTests {
    @Test("DFlash retains the rollback margin across wraparound", arguments: [8, 10])
    func ringRollback(firstCount: Int) {
        let ring = DFlashRingKVCache(layers: 1, ringSize: 8, kvHeads: 1, headDim: 16, hiddenSize: 16, window: 5)
        let rows = MLXRandom.normal([10, 1, 16], key: MLXRandom.key(149450)).asType(.bfloat16)
        let prefix = rows[..<firstCount]
        ring.writeSlotRows(layer: 0, keys: prefix, values: -prefix, startPos: 0)
        if firstCount < 10 {
            let suffix = rows[firstCount...]
            ring.writeSlotRows(layer: 0, keys: suffix, values: -suffix, startPos: firstCount)
        }
        ring.advancePosition(to: 10)
        #expect(ring.trim(4) == 4)
        let expected = rows[2 ..< 6].reshaped(1, 1, 4, 16).asType(.float32)
        let actual = ring.readWindowedKV(layer: 0, anchorPos: ring.offset)
        #expect(abs(actual.keys.asType(.float32) - expected).max().item(Float.self) == 0)
        #expect(abs(actual.values.asType(.float32) + expected).max().item(Float.self) == 0)
    }

    @Test("DFlashRingKVCache fast linear bfloat16 append, trim, and lazy rowLog flush match state and gatherRowLog")
    func dflashRingFastLinearAppendAndLazyRowLogParity() {
        let ring = DFlashRingKVCache(layers: 2, ringSize: 32, kvHeads: 2, headDim: 16, hiddenSize: 32, window: 24)
        let rows1 = MLXRandom.normal([4, 32], key: MLXRandom.key(149401)).asType(.bfloat16)
        let rows2 = MLXRandom.normal([3, 32], key: MLXRandom.key(149402)).asType(.bfloat16)
        ring.writeRowLog(hiddenNormRows: rows1, startPos: 0)
        for l in 0 ..< 2 {
            let k1 = MLXRandom.normal([4, 2, 16], key: MLXRandom.key(UInt64(149410 + l))).asType(.bfloat16)
            let v1 = MLXRandom.normal([4, 2, 16], key: MLXRandom.key(UInt64(149420 + l))).asType(.bfloat16)
            ring.writeSlotRows(layer: l, keys: k1, values: v1, startPos: 0)
        }
        ring.advancePosition(to: 4)
        ring.writeRowLog(hiddenNormRows: rows2, startPos: 4)
        for l in 0 ..< 2 {
            let k2 = MLXRandom.normal([3, 2, 16], key: MLXRandom.key(UInt64(149430 + l))).asType(.bfloat16)
            let v2 = MLXRandom.normal([3, 2, 16], key: MLXRandom.key(UInt64(149440 + l))).asType(.bfloat16)
            ring.writeSlotRows(layer: l, keys: k2, values: v2, startPos: 4)
        }
        ring.advancePosition(to: 7)
        let (kWin, vWin) = ring.readWindowedKV(layer: 0, anchorPos: 7)
        #expect(kWin.dtype == .bfloat16)
        #expect(kWin.shape == [1, 2, 7, 16])
        #expect(vWin.shape == [1, 2, 7, 16])
        let gathered = ring.gatherRowLog(startPos: 0, count: 7)
        let expected = concatenated([rows1, rows2], axis: 0)
        eval(gathered, expected)
        let diff = abs(gathered.asType(.float32) - expected.asType(.float32)).max().item(Float.self)
        #expect(diff <= 1e-4)
        let trimmed = ring.trim(2)
        #expect(trimmed == 2)
        #expect(ring.offset == 5)
        let (kAfter, _) = ring.readWindowedKV(layer: 0, anchorPos: 5)
        #expect(kAfter.shape == [1, 2, 5, 16])
    }
}

private extension Qwen4VerifyMoEParityTests {
    struct RefBanks {
        let up: MACaQPackedWeights
        let gate: MACaQPackedWeights
        let down: MACaQPackedWeights
        let upPre: MLXArray
        let gatePre: MLXArray
        let downPre: MLXArray
    }

    static func makeQ3Bank(slots: Int, nOut: Int, k: Int, seed: UInt64) -> MACaQPackedWeights {
        let raw = MLXRandom.normal([slots, nOut, k], key: MLXRandom.key(seed)).asType(.bfloat16) * Float(0.05)
        let q = MLX.quantized(raw, groupSize: 64, bits: 3, mode: .affine)
        return MACaQPackedWeights(weight: q.wq, scales: q.scales, biases: q.biases)
    }

    static func referenceVerifyMoE(
        x: MLXArray,
        routed: [Int],
        slotMap: [Int: Int],
        topK: Int,
        banks: RefBanks
    ) -> MLXArray {
        let steps = x.dim(1)
        let kIn = x.dim(2)
        let nOut = banks.down.weight.dim(1)
        let xFlat = x.reshaped(steps, kIn)
        var rows: [MLXArray] = []
        rows.reserveCapacity(steps * topK)
        for p in 0 ..< (steps * topK) {
            let tok = p / topK
            let exp = routed[p]
            let slot = slotMap[exp]!
            let xt = xFlat[tok ..< (tok + 1), 0...]
            let rUp = MACaQFusedKernels.blockHadamard(xt, scaleVector: banks.upPre[exp], blockSize: 64)
            let rGate = MACaQFusedKernels.blockHadamard(xt, scaleVector: banks.gatePre[exp], blockSize: 64)
            let uOut = MLX.quantizedMM(
                rUp, banks.up.weight[slot], scales: banks.up.scales[slot], biases: banks.up.biases![slot],
                transpose: true, groupSize: 64, bits: 3, mode: .affine
            )
            let gOut = MLX.quantizedMM(
                rGate, banks.gate.weight[slot], scales: banks.gate.scales[slot], biases: banks.gate.biases![slot],
                transpose: true, groupSize: 64, bits: 3, mode: .affine
            )
            let act = (silu(gOut.asType(.float32)) * uOut.asType(.float32)).asType(x.dtype)
            let rAct = MACaQFusedKernels.blockHadamard(act, scaleVector: banks.downPre[exp], blockSize: 64)
            let dOut = MLX.quantizedMM(
                rAct, banks.down.weight[slot], scales: banks.down.scales[slot], biases: banks.down.biases![slot],
                transpose: true, groupSize: 64, bits: 3, mode: .affine
            )
            rows.append(dOut.reshaped(1, nOut))
        }
        return concatenated(rows, axis: 0).reshaped(1, steps, topK, nOut)
    }
}
