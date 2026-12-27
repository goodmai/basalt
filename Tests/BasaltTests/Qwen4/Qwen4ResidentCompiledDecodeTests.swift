@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 Resident Compiled Decode, Tier B2 3-bit MACaQ MoE, and Async On-Disk PLE Parity (#228)", .serialized)
struct Qwen4ResidentCompiledDecodeTests {
    @Test("Resident MACaQSwitchLinear 3-bit MoE matches stock SwitchGLU for s=1 decode and s=4 grouped verify with exact routing and geometry validation (H5, M3)",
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
        let rawLogits = moe.gate(x4)
        let fastRouted = FusedMoERouterKernel.route(
            rawLogits, k: moe.topK, normTopkProb: moe.normTopkProb, softmaxBeforeTopK: true, weightDType: .float32
        )
        let refRouted = LatentMoEReduction.routeSoftmax(logits: rawLogits, topK: moe.topK, normTopkProb: moe.normTopkProb)
        eval(fastRouted.indices, fastRouted.weights, refRouted.indices, refRouted.weights)
        #expect(fastRouted.indices.asArray(Int32.self) == refRouted.indices.asArray(Int32.self))
        #expect(abs(fastRouted.weights - refRouted.weights).max().item(Float.self) < 1e-4)

        let groupedVerify = try #require(moe.residentFusedVerifyForward(x4, indices: fastRouted.indices, weights: fastRouted.weights))
        let fastVerify = moe(x4)
        moe.train(true)
        let stockVerify = moe(x4)
        moe.train(false)
        eval(groupedVerify, fastVerify, stockVerify)

        let groupedDiff = abs(groupedVerify.asType(.float32) - stockVerify.asType(.float32)).max().item(Float.self)
        let verifyDiff = abs(fastVerify.asType(.float32) - stockVerify.asType(.float32)).max().item(Float.self)
        #expect(groupedDiff <= 0.15, "perExpert=\(perExpertPreScale) groupedDiff=\(groupedDiff)")
        #expect(verifyDiff <= 0.15, "perExpert=\(perExpertPreScale) verifyDiff=\(verifyDiff)")
    }

    @Test("Resident Q3 geometry validator independently rejects short gate scales, mismatched down rows, and non-uint32 weights (H5, R2-L1)")
    func residentQ3GeometryValidatorRejectsMalformedTensors() throws {
        var cfg = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(TinyModel.Family.qwen4MoeConfig.utf8))
        cfg.base.hiddenSize = 128
        cfg.moeIntermediateSize = 512
        let moe = Qwen4ExpSparseMoeBlock(cfg)
        let up = Self.makeMACaQSwitchQ3(experts: 8, outputs: 512, inputs: 128, perExpertPreScale: false, seed: 29450)
        let goodGate = Self.makeMACaQSwitchQ3(experts: 8, outputs: 512, inputs: 128, perExpertPreScale: false, seed: 29452)
        let goodDown = Self.makeMACaQSwitchQ3(experts: 8, outputs: 128, inputs: 512, perExpertPreScale: false, seed: 29453)
        let badDown = Self.makeMACaQSwitchQ3(experts: 8, outputs: 64, inputs: 512, perExpertPreScale: false, seed: 29451)
        guard case .value(let upW)? = up.parameters()["weight"] else {
            Issue.record("Missing weight parameter on up_proj")
            return
        }
        let q3Spec = MACaQLayerSpec(bits: 3, groupSize: 64, mode: .affine, hadamardBlock: 64)
        let geom = MACaQSwitchGeometry(experts: 8, outputs: 512, inputs: 128)
        let shortScalesGate = MACaQSwitchLinear(
            geometry: geom,
            packed: MACaQPackedWeights(weight: upW, scales: up.scales[0..., 0..., 0 ..< 1], biases: up.biases.map { $0[0..., 0..., 0 ..< 1] }),
            bias: nil, preScale: up.preScale, spec: q3Spec
        )
        let nonUInt32Gate = MACaQSwitchLinear(
            geometry: geom,
            packed: MACaQPackedWeights(weight: upW.asType(.int32), scales: up.scales, biases: up.biases),
            bias: nil, preScale: up.preScale, spec: q3Spec
        )
        moe.train(false)
        let slotMap: (Int) -> MLXArray = { MLXArray((0 ..< $0).map(Int32.init), [$0]) }

        let invalidTriples: [(MACaQSwitchLinear, MACaQSwitchLinear, MACaQSwitchLinear)] = [
            (up, shortScalesGate, goodDown),
            (up, goodGate, badDown),
            (up, nonUInt32Gate, goodDown),
        ]
        for (u, g, d) in invalidTriples {
            moe.switchMLP.update(modules: ModuleChildren(values: ["up_proj": .value(u), "gate_proj": .value(g), "down_proj": .value(d)]))
            #expect(moe.residentExpertViews(slotMapProvider: slotMap) == nil)
        }
        moe.switchMLP.update(modules: ModuleChildren(values: ["up_proj": .value(up), "gate_proj": .value(goodGate), "down_proj": .value(goodDown)]))
        #expect(moe.residentExpertViews(slotMapProvider: slotMap) != nil)
    }

    @Test("Compiled resident Qwen4ExpModel with real Q3 MACaQ MoE executes compiled segments, survives GDN rewind, and auto-invalidates traces on update (M3, DJ-13)")
    func compiledResidentDecodeRewindAndTraceInvalidation() throws {
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        for (idx, layer) in model.model.layers.enumerated() {
            if let moe = layer.mlp as? Qwen4ExpSparseMoeBlock {
                Self.installResidentMACaQ3Bit(in: moe, perExpertPreScale: idx.isMultiple(of: 2), seed: UInt64(29460 + idx * 30))
            }
        }
        eval(model)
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
            #expect(diff <= 0.15, "step=\(step) diff=\(diff)")
            let fTok = argMax(fastLogits[0, -1], axis: -1).asType(.int32).item(Int32.self)
            let rTok = argMax(refLogits[0, -1], axis: -1).asType(.int32).item(Int32.self)
            fastTokens.append(fTok)
            refTokens.append(rTok)
            nextTok = fTok
        }
        #expect(fastTokens == refTokens)
        #expect(model.model.residentDecode.compiledSegmentExecutions >= 8)
        #expect(model.model.residentDecode.compiledQSAPostExecutions >= 8)

        let rewound = fastCache.map { $0.trim(2) }
        #expect(rewound.allSatisfy { $0 == 2 })
        model.train(false)
        let replay = model(MLXArray([fastTokens[fastTokens.count - 3]]).reshaped(1, 1), cache: fastCache)
        eval(replay)
        #expect(argMax(replay[0, -1], axis: -1).asType(.int32).item(Int32.self) == fastTokens[fastTokens.count - 2])

        let saved = model.parameters()
        model.update(parameters: saved.mapValues { $0.dtype.isFloatingPoint ? ($0 * 0.5) : $0 })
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
        #expect(invDiff <= 0.15, "post-auto-invalidation diff=\(invDiff)")
    }
}

extension Qwen4ResidentCompiledDecodeTests {
    @Test("On-disk PLE async forward prefetch and GDN host history mirror match resident logits across prefill, decode, and trim (#228)")
    func onDiskPLEAsyncPrefetchAndHostHistoryRewindParity() async throws {
        let (root, resident, diskContainer) = try await Self.makeDiskPLEFixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let prompt: [Int32] = [4, 19, 255, 31, 88, 12]
        let steps: [Int32] = [7, 255, 41, 63, 15, 22]

        resident.train(false)
        let refCache = try resident.newCache(parameters: nil)
        let refPrefill = resident(MLXArray(prompt).reshaped(1, prompt.count), cache: refCache).asType(.float32)
        eval(refPrefill)
        let refPrefillValues = refPrefill.asArray(Float.self)
        var refStepValues: [[Float]] = []
        for tok in steps {
            let out = resident(MLXArray([tok]).reshaped(1, 1), cache: refCache).asType(.float32)
            eval(out)
            refStepValues.append(out.asArray(Float.self))
        }
        let expectedSteps = refStepValues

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
                let diff = zip(out.asArray(Float.self), expectedSteps[idx]).map { abs($0 - $1) }.max() ?? .infinity
                #expect(diff <= 2e-2, "decode step \(idx) diff=\(diff)")
            }
            #expect(gdnPLE.engramHostHistory == [15, 22])
            #expect(gdnPLE.trim(2) == 2)
            #expect(gdnPLE.engramHostHistory == [41, 63])
            for idx in 0 ..< diskCache.count where idx != 1 { #expect(diskCache[idx].trim(2) == 2) }
            let replayed = diskModel(MLXArray([steps[4]]).reshaped(1, 1), cache: diskCache).asType(.float32)
            eval(replayed)
            let replayDiff = zip(replayed.asArray(Float.self), expectedSteps[4]).map { abs($0 - $1) }.max() ?? .infinity
            #expect(replayDiff <= 2e-2, "replayDiff=\(replayDiff)")
        }
    }

    @Test("On-disk PLE chunked prepare replays live GDN host history across cold and warm suffixes (H7)")
    func onDiskPLEChunkedPrepareAcrossColdAndWarmSuffixes() async throws {
        let (root, resident, diskContainer) = try await Self.makeDiskPLEFixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let shortSeq: [Int32] = [7, 8, 19, 31]
        let warmSuffix: [Int32] = [44, 55, 66]

        resident.train(false)
        let refChunkCache = try resident.newCache(parameters: nil)
        let refShortLogits = resident(MLXArray(shortSeq).reshaped(1, shortSeq.count), cache: refChunkCache)[0..., (-1)..., 0...].asType(.float32)
        let refWarmLogits = resident(MLXArray(warmSuffix).reshaped(1, warmSuffix.count), cache: refChunkCache)[0..., (-1)..., 0...].asType(.float32)
        eval(refShortLogits, refWarmLogits)
        let refShortVals = refShortLogits.asArray(Float.self)
        let refWarmVals = refWarmLogits.asArray(Float.self)

        try await diskContainer.perform { context in
            let diskModel = try #require(context.model as? Qwen4ExpModel)
            diskModel.train(false)
            let chunkCache = try diskModel.newCache(parameters: nil)
            let prepOut = try diskModel.prepare(LMInput(tokens: MLXArray(shortSeq)), cache: chunkCache, state: nil, prefill: PrefillParameters(stepSize: 1))
            let gdnChunk = try #require(chunkCache[1] as? Qwen4GDNCache)
            #expect(gdnChunk.engramHostHistory == [8, 19])
            guard case .tokens(let tail) = prepOut else {
                Issue.record("Expected .tokens tail from stepSize=1 prepare")
                return
            }
            let tailLogits = diskModel(tail.batchedForForward.tokens, cache: chunkCache).asType(.float32)
            eval(tailLogits)
            #expect(gdnChunk.engramHostHistory == [19, 31])
            let shortDiff = zip(tailLogits.asArray(Float.self), refShortVals).map { abs($0 - $1) }.max() ?? .infinity
            #expect(shortDiff <= 2e-2, "chunked shortSeq diff=\(shortDiff)")

            let warmOut = try diskModel.prepare(LMInput(tokens: MLXArray(warmSuffix)), cache: chunkCache, state: nil, prefill: PrefillParameters(stepSize: 1))
            #expect(gdnChunk.engramHostHistory == [44, 55])
            guard case .tokens(let warmTail) = warmOut else {
                Issue.record("Expected .tokens tail from warm stepSize=1 prepare")
                return
            }
            let warmLogits = diskModel(warmTail.batchedForForward.tokens, cache: chunkCache).asType(.float32)
            eval(warmLogits)
            let warmDiff = zip(warmLogits.asArray(Float.self), refWarmVals).map { abs($0 - $1) }.max() ?? .infinity
            #expect(warmDiff <= 2e-2, "chunked warmSuffix diff=\(warmDiff)")
        }
    }
}

private extension Qwen4ResidentCompiledDecodeTests {
    static func makeDiskPLEFixture() async throws -> (root: URL, resident: Qwen4ExpModel, diskContainer: ModelContainer) {
        let root = FileManager.default.temporaryDirectory.appending(path: "qwen4-resident-ple-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        var keepRoot = false
        defer { if !keepRoot { try? FileManager.default.removeItem(at: root) } }
        let resident = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let flat = Dictionary(uniqueKeysWithValues: resident.parameters().flattened())
        eval(Array(flat.values))
        try MLX.save(arrays: flat, url: root.appending(component: "model.safetensors"))
        try Data(TinyModel.Family.qwen4MoeConfig.utf8).write(to: root.appending(component: "config.json"))
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: root)
        let diskContainer = try #require(await NGramRowStore.loadDiskPLEContainer(
            from: root, tokenizerLoader: DefaultTokenizerLoader()
        ))
        keepRoot = true
        return (root, resident, diskContainer)
    }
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
