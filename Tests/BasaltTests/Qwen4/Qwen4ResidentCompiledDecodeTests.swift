@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 Resident Compiled Decode, Tier B2 3-bit MACaQ MoE, and Async On-Disk PLE Parity (#228)", .serialized)
struct Qwen4ResidentCompiledDecodeTests {
    @Test("Resident MACaQSwitchLinear 3-bit MoE matches stock SwitchGLU for s=1 decode and s=4 verify with 1D and 2D per-expert pre_scale (#228)",
          arguments: [false, true])
    func residentMACaQ3BitMoEDecodeAndVerifyParity(perExpertPreScale: Bool) throws {
        var cfg = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(TinyModel.Family.qwen4MoeConfig.utf8))
        cfg.moeIntermediateSize = 512
        cfg.sharedExpertIntermediateSize = 512
        let moe = Qwen4ExpSparseMoeBlock(cfg)
        Self.installResidentMACaQ3Bit(in: moe, perExpertPreScale: perExpertPreScale, seed: perExpertPreScale ? 29402 : 29401)
        moe.train(false)
        eval(moe)

        let views = try #require(moe.residentExpertViews(slotMapProvider: { n in
            MLXArray((0 ..< n).map(Int32.init), [n])
        }))
        #expect(views.up.preScale.ndim == (perExpertPreScale ? 2 : 1))

        let x1 = MLXRandom.normal([1, 1, cfg.base.hiddenSize], key: MLXRandom.key(29410)).asType(.bfloat16)
        let fastDecode = moe(x1)
        let pureDecode = try #require(moe.residentMoEPure(x1, views: views))
        moe.train(true)
        let stockDecode = moe(x1)
        moe.train(false)
        eval(fastDecode, pureDecode, stockDecode)

        let decodeDiff = abs(fastDecode.asType(.float32) - stockDecode.asType(.float32)).max().item(Float.self)
        let pureDiff = abs(pureDecode.asType(.float32) - stockDecode.asType(.float32)).max().item(Float.self)
        #expect(decodeDiff <= 0.15, "perExpert=\(perExpertPreScale) decodeDiff=\(decodeDiff)")
        #expect(pureDiff <= 0.15, "perExpert=\(perExpertPreScale) pureDiff=\(pureDiff)")

        let x4 = MLXRandom.normal([1, 4, cfg.base.hiddenSize], key: MLXRandom.key(29411)).asType(.bfloat16)
        moe.train(false)
        let fastVerify = moe(x4)
        moe.train(true)
        let stockVerify = moe(x4)
        moe.train(false)
        eval(fastVerify, stockVerify)

        let verifyDiff = abs(fastVerify.asType(.float32) - stockVerify.asType(.float32)).max().item(Float.self)
        #expect(verifyDiff <= 0.15, "perExpert=\(perExpertPreScale) verifyDiff=\(verifyDiff)")
    }

    @Test("Compiled resident Qwen4ExpModel decode matches eager rollout, survives GDN rewind, and invalidates traces on weight swap (#228, DJ-13)")
    func compiledResidentDecodeRewindAndTraceInvalidation() throws {
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let prompt: [Int32] = [3, 17, 42, 99, 7, 13]
        let promptArr = MLXArray(prompt).reshaped(1, prompt.count)

        let fastCache = try model.newCache(parameters: nil)
        let refCache = try model.newCache(parameters: nil)
        model.train(false)
        let fastPrefill = model(promptArr, cache: fastCache)
        model.train(true)
        let refPrefill = model(promptArr, cache: refCache)
        eval(fastPrefill, refPrefill)

        var nextTok = argMax(fastPrefill[0, -1], axis: -1).asType(.int32).item(Int32.self)
        var fastTokens: [Int32] = [nextTok]
        var refTokens: [Int32] = [argMax(refPrefill[0, -1], axis: -1).asType(.int32).item(Int32.self)]
        for step in 0 ..< 8 {
            let tokArr = MLXArray([nextTok]).reshaped(1, 1)
            model.train(false)
            let fastLogits = model(tokArr, cache: fastCache)
            model.train(true)
            let refLogits = model(tokArr, cache: refCache)
            eval(fastLogits, refLogits)
            let diff = abs(fastLogits.asType(.float32) - refLogits.asType(.float32)).max().item(Float.self)
            #expect(diff <= 3e-2, "step=\(step) diff=\(diff)")
            let fTok = argMax(fastLogits[0, -1], axis: -1).asType(.int32).item(Int32.self)
            let rTok = argMax(refLogits[0, -1], axis: -1).asType(.int32).item(Int32.self)
            fastTokens.append(fTok)
            refTokens.append(rTok)
            nextTok = fTok
        }
        #expect(fastTokens == refTokens)

        let rewound = fastCache.map { $0.trim(2) }
        #expect(rewound.allSatisfy { $0 == 2 })
        model.train(false)
        let replay = model(MLXArray([fastTokens[fastTokens.count - 3]]).reshaped(1, 1), cache: fastCache)
        eval(replay)
        #expect(argMax(replay[0, -1], axis: -1).asType(.int32).item(Int32.self) == fastTokens[fastTokens.count - 2])

        let saved = model.parameters()
        model.update(parameters: saved.mapValues { $0 * 0.5 })
        model.invalidateCompiledTraces()
        let freshCache = try model.newCache(parameters: nil)
        let refFresh = try model.newCache(parameters: nil)
        model.train(false)
        _ = model(promptArr, cache: freshCache)
        let afterInv = model(MLXArray([nextTok]).reshaped(1, 1), cache: freshCache)
        model.train(true)
        _ = model(promptArr, cache: refFresh)
        let refAfterInv = model(MLXArray([nextTok]).reshaped(1, 1), cache: refFresh)
        model.train(false)
        eval(afterInv, refAfterInv)
        let invDiff = abs(afterInv.asType(.float32) - refAfterInv.asType(.float32)).max().item(Float.self)
        #expect(invDiff <= 3e-2, "post-invalidation diff=\(invDiff)")
    }

    @Test("On-disk PLE async forward prefetch and GDN host history mirror match resident logits across prefill, decode, and trim (#228)")
    func onDiskPLEAsyncPrefetchAndHostHistoryRewindParity() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qwen4-resident-ple-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let resident = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let flat = Dictionary(uniqueKeysWithValues: resident.parameters().flattened())
        eval(Array(flat.values))
        try MLX.save(arrays: flat, url: root.appending(component: "model.safetensors"))
        try Data(TinyModel.Family.qwen4MoeConfig.utf8).write(to: root.appending(component: "config.json"))
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: root)

        let diskContainer = try #require(await NGramRowStore.loadDiskPLEContainer(
            from: root, tokenizerLoader: DefaultTokenizerLoader()
        ))

        let prompt: [Int32] = [4, 19, 255, 31, 88, 12]
        let steps: [Int32] = [7, 255, 41, 63, 15, 22]

        resident.train(false)
        let refCache = try resident.newCache(parameters: nil)
        let refPrefill = resident(MLXArray(prompt).reshaped(1, prompt.count), cache: refCache).asType(.float32)
        eval(refPrefill)
        let refPrefillValues = refPrefill.asArray(Float.self)
        var refStepBuffer: [[Float]] = []
        for tok in steps {
            let out = resident(MLXArray([tok]).reshaped(1, 1), cache: refCache).asType(.float32)
            eval(out)
            refStepBuffer.append(out.asArray(Float.self))
        }
        let refStepValues = refStepBuffer

        try await diskContainer.perform { context in
            let diskModel = try #require(context.model as? Qwen4ExpModel)
            diskModel.train(false)
            let diskCache = try diskModel.newCache(parameters: nil)
            let diskPrefill = diskModel(MLXArray(prompt).reshaped(1, prompt.count), cache: diskCache).asType(.float32)
            eval(diskPrefill)
            let prefillDiff = zip(diskPrefill.asArray(Float.self), refPrefillValues).map { abs($0 - $1) }.max() ?? .infinity
            #expect(prefillDiff <= 2e-2, "prefillDiff=\(prefillDiff)")

            let gdnPLE = try #require(diskCache[1] as? Qwen4GDNCache)
            #expect(gdnPLE.engramHostHistory == [88, 12])

            for (idx, tok) in steps.enumerated() {
                let out = diskModel(MLXArray([tok]).reshaped(1, 1), cache: diskCache).asType(.float32)
                eval(out)
                let diff = zip(out.asArray(Float.self), refStepValues[idx]).map { abs($0 - $1) }.max() ?? .infinity
                #expect(diff <= 2e-2, "decode step \(idx) diff=\(diff)")
            }
            #expect(gdnPLE.engramHostHistory == [15, 22])

            #expect(gdnPLE.trim(2) == 2)
            #expect(gdnPLE.engramHostHistory == [41, 63])
            for idx in 0 ..< diskCache.count where idx != 1 {
                #expect(diskCache[idx].trim(2) == 2)
            }
            let replayed = diskModel(MLXArray([steps[4]]).reshaped(1, 1), cache: diskCache).asType(.float32)
            eval(replayed)
            let replayDiff = zip(replayed.asArray(Float.self), refStepValues[4]).map { abs($0 - $1) }.max() ?? .infinity
            #expect(replayDiff <= 2e-2, "replayDiff=\(replayDiff)")
        }
    }
}

private extension Qwen4ResidentCompiledDecodeTests {
    static func installResidentMACaQ3Bit(
        in moe: Qwen4ExpSparseMoeBlock,
        perExpertPreScale: Bool,
        seed: UInt64
    ) {
        let up = makeMACaQSwitchQ3(experts: 8, outputs: 512, inputs: 64, perExpertPreScale: perExpertPreScale, seed: seed)
        let gate = makeMACaQSwitchQ3(experts: 8, outputs: 512, inputs: 64, perExpertPreScale: perExpertPreScale, seed: seed + 10)
        let down = makeMACaQSwitchQ3(experts: 8, outputs: 64, inputs: 512, perExpertPreScale: perExpertPreScale, seed: seed + 20)
        moe.switchMLP.update(modules: ModuleChildren(values: [
            "up_proj": .value(up),
            "gate_proj": .value(gate),
            "down_proj": .value(down),
        ]))
    }

    static func makeMACaQSwitchQ3(
        experts: Int,
        outputs: Int,
        inputs: Int,
        perExpertPreScale: Bool,
        seed: UInt64
    ) -> MACaQSwitchLinear {
        let raw = MLXRandom.normal([experts, outputs, inputs], key: MLXRandom.key(seed)).asType(.bfloat16) * 0.05
        var wq: [MLXArray] = []
        var sc: [MLXArray] = []
        var bi: [MLXArray] = []
        for e in 0 ..< experts {
            let q = MLX.quantized(raw[e], groupSize: 64, bits: 3, mode: .affine)
            wq.append(q.wq)
            sc.append(q.scales)
            bi.append(q.biases!)
        }
        let packed = MACaQPackedWeights(weight: stacked(wq), scales: stacked(sc), biases: stacked(bi))
        let preShape = perExpertPreScale ? [experts, inputs] : [inputs]
        let preScale = MLXRandom.uniform(low: 0.7, high: 1.3, preShape, key: MLXRandom.key(seed + 1)).asType(.bfloat16)
        var spec = MACaQLayerSpec(bits: 3, groupSize: 64, mode: .affine, hadamardBlock: 64)
        spec.perExpertPreScale = perExpertPreScale
        return MACaQSwitchLinear(
            geometry: MACaQSwitchGeometry(experts: experts, outputs: outputs, inputs: inputs),
            packed: packed,
            bias: nil,
            preScale: preScale,
            spec: spec
        )
    }
}
