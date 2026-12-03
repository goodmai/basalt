import Foundation
import Testing
import MLX
import MLXLMCommon
import MLXNN
@testable import BasaltCore
@testable import BasaltInference

enum Raon1ParitySupport {
    static let env = ProcessInfo.processInfo.environment
    static var modelPath: String? {
        guard env["BASALT_E2E"] == "1", let raw = env["BASALT_E2E_RAON1_MODEL_PATH"], !raw.isEmpty else { return nil }
        return raw.hasPrefix("/") ? raw : ModelCache.cacheDir(for: raw).path
    }
    static var parityDir: String? { env["BASALT_E2E"] == "1" ? env["BASALT_RAON1_PARITY_DIR"] : nil }
    static var parityModelPath: String? {
        if let modelPath { return modelPath }
        guard let parityDir else { return nil }
        return FileManager.default.fileExists(atPath: URL(fileURLWithPath: parityDir).appending(component: "config.json").path) ? parityDir : nil
    }
    static let filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
    static var passkeyLengths: [Int] {
        guard let raw = env["BASALT_E2E_PASSKEY_LENGTHS"], !raw.isEmpty else { return [4_096, 16_384, 32_768, 65_536] }
        let parsed = raw.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }.filter { $0 > 0 }
        return parsed.isEmpty ? [4_096, 16_384, 32_768, 65_536] : parsed
    }

    static func decode(_ json: String) throws -> Raon1Configuration {
        try JSONDecoder.json5().decode(Raon1Configuration.self, from: Data(json.utf8)).validated()
    }

    static func seed(_ module: Module, seed: UInt64, suffixes: [String], scale: Float = 0.25) {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            let matching = module.parameters().flattened().filter { key, _ in suffixes.contains { key == $0 || key.hasSuffix($0) } }
            module.update(parameters: ModuleParameters.unflattened(matching.map { ($0.0, MLXRandom.normal($0.1.shape).asType($0.1.dtype) * scale) }))
        }
    }

    static func helmertBasis(streams: Int) -> MLXArray {
        let cols = streams - 1
        let values = (0 ..< streams).flatMap { i in
            (1 ... cols).map { k -> Float in Float(i < k ? 1 : (i == k ? -k : 0)) / Float(k * (k + 1)).squareRoot() }
        }
        return MLXArray(values, [streams, cols])
    }

    static func cpuSiTU(up: Double, gate: Double, gateBeta: Double = 4.0, upBeta: Double = 25.0) -> Double {
        (gateBeta * tanh(gate / gateBeta) / (1.0 + exp(-gate))) * (upBeta * tanh(up / upBeta))
    }

    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    static func cosineSimilarity(_ a: MLXArray, _ b: MLXArray) -> Double {
        let af = a.asType(.float32).reshaped(-1)
        let bf = b.asType(.float32).reshaped(-1)
        let normA = MLX.sqrt((af * af).sum()).item(Float.self)
        let normB = MLX.sqrt((bf * bf).sum()).item(Float.self)
        let denom = Double(normA) * Double(normB)
        guard denom > 0 else { return 0 }
        return Double((af * bf).sum().item(Float.self)) / denom
    }

    static func parityTolerance(modelPath: String) -> (maxDiff: Float, minCosine: Double?) {
        if let raw = env["BASALT_RAON1_PARITY_TOLERANCE"], let override = Float(raw), override > 0 {
            return (override, nil)
        }
        let cfgURL = URL(fileURLWithPath: modelPath).appending(component: "config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return (1e-3, nil) }
        let dtype = (json["dtype"] as? String) ?? (json["torch_dtype"] as? String)
        let isQuantized = json["quantization"] != nil || json["quantization_config"] != nil
        if isQuantized && dtype == "bfloat16" {
            return (0.25, 0.9999)
        }
        return (1e-3, nil)
    }

    static func runGreedyTrace(_ model: any LanguageModel, prompt: [Int32], decodeSteps: Int) throws -> (logits: [MLXArray], tokens: [Int32]) {
        let cache = try model.newCache(parameters: nil)
        let prefill = model(MLXArray(prompt)[.newAxis], cache: cache)[0, -1].reshaped(-1)
        var (logits, nextTok) = ([prefill], argMax(prefill, axis: -1).item(Int32.self))
        var tokens = [nextTok]
        for _ in 0 ..< decodeSteps {
            let step = model(MLXArray([nextTok])[.newAxis], cache: cache)[0, -1].reshaped(-1)
            logits.append(step)
            nextTok = argMax(step, axis: -1).item(Int32.self)
            tokens.append(nextTok)
        }
        eval(logits)
        return (logits, tokens)
    }
}

private final class Raon1ProbeCapture: ForwardProbe {
    var residuals: [Int: [MLXArray]] = [:]
    var routerLogitsByLayer: [Int: [MLXArray]] = [:]
    var topKByLayer: [Int: [(indices: MLXArray, gates: MLXArray)]] = [:]
    var residualDeltaByLayer: [Int: Float] = [:]
    var masksByLayer: [Int: MLXArray] = [:]

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        residuals[layer, default: []].append(hidden)
        guard let delta = residualDeltaByLayer[layer] else { return hidden }
        return hidden + MLXArray(delta, dtype: hidden.dtype)
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) { routerLogitsByLayer[layer, default: []].append(logits) }
    func expertMask(layer: Int) -> MLXArray? { masksByLayer[layer] }
    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) { topKByLayer[layer, default: []].append((indices, gates)) }
}

@Suite("Raon-1 parity: config indexing, Helmert mHC, NoPE Gated MLA, 4D RDA, Metal kernel #228, PLE, sanitize, probe, and passkey", .serialized)
struct Raon1ParityTests {
    @Test("Raon1Configuration separates 1-indexed RDA/MLA layers from 0-indexed steering layers and resolves effort alphas")
    func configurationLayerIndexingAndEffortAlpha() throws {
        let nano = try Raon1ParitySupport.decode(TinyModel.Family.raon1Nano.config)
        #expect(nano.isNano && nano.hasPLE && nano.numHiddenLayers == 2)
        #expect(nano.isRDALayer(0) && !nano.isMLALayer(0) && !nano.isRDALayer(1) && nano.isMLALayer(1))
        #expect(!nano.isMoELayer(0) && !nano.isMoELayer(1) && !nano.isSteeringLayer(1))
        #expect(nano.resolveEffortAlpha(reasoningEffort: "none") == 0.0)

        let mini = try Raon1ParitySupport.decode(TinyModel.Family.raon1Mini.config)
        #expect(!mini.isNano && !mini.hasPLE && mini.numHiddenLayers == 3)
        #expect(mini.isRDALayer(0) && mini.isRDALayer(1) && mini.isMLALayer(2))
        #expect(!mini.isMoELayer(0) && mini.isMoELayer(1) && mini.isMoELayer(2))
        #expect(!mini.isSteeringLayer(0) && !mini.isSteeringLayer(1) && mini.isSteeringLayer(2))
        #expect(mini.resolveEffortAlpha(reasoningEffort: "none") == 0.1 && mini.resolveEffortAlpha(enableThinking: false) == 0.1)
        #expect(mini.resolveEffortAlpha(reasoningEffort: "max") == 0.0 && mini.resolveEffortAlpha() == 0.05)
        #expect(mini.resolveEffortAlpha(reasoningEffort: "low") == 0.3 && mini.resolveEffortAlpha(reasoningEffort: "medium") == 0.1)
        #expect(mini.resolveEffortAlpha(reasoningEffort: "xhigh") == 0.02)

        var custom = mini
        custom.reasoningEffortSteering?.alpha["none"] = 0.25
        #expect(custom.resolveEffortAlpha(reasoningEffort: "none") == 0.25)

        let invalid = TinyModel.Family.raon1Nano.config.replacingOccurrences(
            of: "\"rda_layers\": [1], \"mla_layers\": [2]",
            with: "\"rda_layers\": [0], \"mla_layers\": [1]"
        )
        #expect(throws: BasaltError.self) { _ = try Raon1ParitySupport.decode(invalid) }
    }

    @Test("Raon1HelmertMHC satisfies Helmert column orthogonality and doubly-stochastic stream conservation")
    func helmertMHCOrthogonalityAndConservation() throws {
        let basis = Raon1ParitySupport.helmertBasis(streams: 4)
        #expect(Raon1ParitySupport.maxAbsDiff(matmul(basis.T, basis), MLXArray.eye(3, dtype: .float32)) < 1e-5)
        #expect(Raon1ParitySupport.maxAbsDiff(basis.sum(axis: 0), MLXArray.zeros([3], dtype: .float32)) < 1e-5)

        let config = try Raon1ParitySupport.decode(TinyModel.Family.raon1Nano.config)
        let mhc = withRandomState(MLXRandom.RandomState(seed: 10551)) { Raon1HelmertMHC(config) }
        Raon1ParitySupport.seed(
            mhc, seed: 10552, suffixes: ["phi_pre", "phi_post", "res.phi_z", "res.eta", "b_pre", "b_post", "res.b_z"]
        )
        let streams = withRandomState(MLXRandom.RandomState(seed: 10553)) {
            MLXRandom.normal([2, 5, 4, config.hiddenSize]).asType(.float32)
        }
        let (normInput, hRes, hPost) = mhc.pre(streams)
        eval(normInput, hRes, hPost)
        #expect(normInput.shape == [2, 5, config.hiddenSize] && hRes.shape == [2, 5, 4, 4] && hPost.shape == [2, 5, 4])
        #expect(hRes.min().item(Float.self) >= -1e-6)
        let ones = MLXArray.ones([2, 5, 4], dtype: .float32)
        #expect(Raon1ParitySupport.maxAbsDiff(hRes.sum(axis: -1), ones) < 1e-5)
        #expect(Raon1ParitySupport.maxAbsDiff(hRes.sum(axis: -2), ones) < 1e-5)

        let zeroCombined = mhc.combine(streams, update: MLXArray.zeros([2, 5, config.hiddenSize]), hRes: hRes, hPost: hPost)
        #expect(Raon1ParitySupport.maxAbsDiff(zeroCombined.sum(axis: -2), streams.sum(axis: -2)) < 1e-4)

        let update = normInput * Float(0.5)
        let combined = mhc.combine(streams, update: update, hRes: hRes, hPost: hPost)
        let expectedSum = streams.sum(axis: -2) + hPost.sum(axis: -1, keepDims: true) * update
        #expect(Raon1ParitySupport.maxAbsDiff(combined.sum(axis: -2), expectedSum) < 1e-4)
        #expect(mhc.pre(MLXArray.zeros([2, 0, 4, config.hiddenSize], dtype: .float32)).normInput.shape == [2, 0, config.hiddenSize])
    }

    @Test("Raon1MLA L==1 (uncached and cached) matches non-absorbed reference and L>1 causal + padding mask prefill")
    func mlaLengthOneAndCausalMaskParity() throws {
        let config = try Raon1ParitySupport.decode(TinyModel.Family.raon1Nano.config)
        let mla = withRandomState(MLXRandom.RandomState(seed: 10554)) { Raon1MLA(config) }
        let xSeq = withRandomState(MLXRandom.RandomState(seed: 10555)) {
            MLXRandom.normal([1, 6, config.hiddenSize]).asType(.float32)
        }
        let xOne = xSeq[0..., ..<1, 0...]
        let uncachedOne = mla(xOne, mask: .none, cache: nil)
        let singleCache = KVCacheSimple()
        let cachedFirstOne = mla(xOne, mask: .none, cache: singleCache)
        #expect(Raon1ParitySupport.maxAbsDiff(uncachedOne, cachedFirstOne) < 1e-5)
        #expect(singleCache.state[0].shape == [1, 1, 1, config.kvLoraRank])
        #expect(singleCache.state[1].shape == [1, 1, 1, config.qkRopeHeadDim])

        let kv = mla.kvAProjWithMqa(xOne)
        let latent = mla.kvALayerNorm(split(kv, indices: [config.kvLoraRank], axis: -1)[0]).expandedDimensions(axis: 1)
        let latentHeads = broadcast(latent, to: [1, config.numAttentionHeads, 1, config.kvLoraRank])
        let proj = Raon1MLAAbsorption.project(mla.unembedOut, latentHeads).transposed(0, 2, 1, 3).reshaped(1, 1, -1)
        let manualOne = mla.oProj(mla.gProj.map { proj * sigmoid($0(xOne)) } ?? proj)
        #expect(Raon1ParitySupport.maxAbsDiff(uncachedOne, manualOne) < 1e-5)

        let prefill = mla(xSeq, mask: .causal, cache: KVCacheSimple())
        let stepCache = KVCacheSimple()
        let decoded = concatenated((0 ..< xSeq.dim(1)).map { mla(xSeq[0..., $0 ..< ($0 + 1), 0...], mask: .none, cache: stepCache) }, axis: 1)
        #expect(Raon1ParitySupport.maxAbsDiff(prefill, decoded) < 1e-4)

        let secondRow = xSeq[0..., 2..., 0...]
        let unpadded = mla(secondRow, mask: .causal, cache: nil)
        let batched = concatenated([xSeq, concatenated([MLXArray.zeros([1, 2, config.hiddenSize]), secondRow], axis: 1)], axis: 0)
        let padMask = MLXArray([true, true, true, true, true, true, false, false, true, true, true, true], [2, 1, 1, 6])
        let masked = mla(batched, mask: .array(padMask), cache: nil)
        #expect(Raon1ParitySupport.maxAbsDiff(masked[1..., 2..., 0...], unpadded) < 1e-4)
    }

    @Test("Raon1MLA preserves bfloat16 dtype, handles additive float masks, and matches attendQuantized across L==1/keyLength and L>1")
    func mlaBFloat16AdditiveMaskAndQuantizedCacheParity() throws {
        let json = TinyModel.Family.raon1Nano.config
            .replacingOccurrences(of: "\"kv_lora_rank\": 16", with: "\"kv_lora_rank\": 32")
            .replacingOccurrences(of: "\"qk_rope_head_dim\": 8", with: "\"qk_rope_head_dim\": 32")
        let config = try Raon1ParitySupport.decode(json)
        let mla = withRandomState(MLXRandom.RandomState(seed: 10566)) { Raon1MLA(config) }
        let xSeq = withRandomState(MLXRandom.RandomState(seed: 10567)) {
            MLXRandom.normal([1, 4, config.hiddenSize]).asType(.float32) * 0.5
        }
        let bfMLA = withRandomState(MLXRandom.RandomState(seed: 10566)) { Raon1MLA(config) }
        bfMLA.update(parameters: bfMLA.parameters().mapValues { $0.asType(.bfloat16) })
        let bfOut = bfMLA(xSeq.asType(.bfloat16), mask: .causal, cache: nil)
        #expect(bfOut.dtype == .bfloat16)
        #expect(Raon1ParitySupport.maxAbsDiff(bfOut, mla(xSeq, mask: .causal, cache: nil)) < 3e-2)

        let boolPad = MLXArray([true, true, false, true], [1, 1, 1, 4])
        let floatPad = MLX.where(boolPad, MLXArray(Float(0)), MLXArray(Float(-1e9)))
        #expect(Raon1ParitySupport.maxAbsDiff(mla(xSeq, mask: .array(floatPad), cache: nil), mla(xSeq, mask: .array(boolPad), cache: nil)) < 1e-5)

        let stepBool = MLXArray([true, false], [1, 1, 1, 2])
        let stepFloat = MLX.where(stepBool, MLXArray(Float(0)), MLXArray(Float(-1e9)))
        let qCache = BatchQuantizedKVCache(groupSize: 32, bits: 8, mode: .affine)
        let refCache = KVCacheSimple()
        let qOne = mla(xSeq[0..., 0 ..< 1, 0...], mask: .none, cache: qCache)
        let rOne = mla(xSeq[0..., 0 ..< 1, 0...], mask: .none, cache: refCache)
        #expect(Raon1ParitySupport.maxAbsDiff(qOne, rOne) < 3e-2)

        let qTwo = mla(xSeq[0..., 1 ..< 2, 0...], mask: .array(stepFloat), cache: qCache)
        let rTwo = mla(xSeq[0..., 1 ..< 2, 0...], mask: .array(stepBool), cache: refCache)
        #expect(Raon1ParitySupport.maxAbsDiff(qTwo, rTwo) < 3e-2)

        let qPrefill = mla(xSeq, mask: .causal, cache: BatchQuantizedKVCache(groupSize: 32, bits: 8, mode: .affine))
        let rPrefill = mla(xSeq, mask: .causal, cache: KVCacheSimple())
        #expect(Raon1ParitySupport.maxAbsDiff(qPrefill, rPrefill) < 3e-2)
    }
}

extension Raon1ParityTests {
    @Test("Raon1RDAKernel 4D decay, padded ShortConv lengths extraction, RDA L==0 guard, and step decode parity",
          arguments: [DType.float32, DType.bfloat16, DType.float16])
    func rdaFourDDecayPaddedConvStateAndZeroLengthGuard(dtype: DType) throws {
        let (batch, steps, hk, hv, dim) = (2, 5, 2, 4, 32)
        let (q, k, v, beta, state0, mask, gBase) = withRandomState(MLXRandom.RandomState(seed: 10556)) {
            (
                MLXRandom.normal([batch, steps, hk, dim]).asType(dtype) * 0.4,
                MLXRandom.normal([batch, steps, hk, dim]).asType(dtype) * 0.4,
                MLXRandom.normal([batch, steps, hv, dim]).asType(dtype) * 0.4,
                sigmoid(MLXRandom.normal([batch, steps, hv])).asType(.float32),
                MLXRandom.normal([batch, hv, dim, dim]).asType(.float32) * 0.2,
                MLXArray([true, true, false, true, true, false, true, true, true, false], [batch, steps]),
                sigmoid(MLXRandom.normal([batch, steps, hv, dim])).asType(.float32)
            )
        }
        let dimSlope = MLXArray((0 ..< dim).map { 0.3 + Float($0) * 0.02 }, [1, 1, 1, dim])
        let g4d = gBase * dimSlope
        let inputs = Raon1RDAInputs(q: q, k: k, v: v, g: g4d, beta: beta)
        #expect(Device.defaultDevice() != .gpu || Raon1RDAKernel.canUseKernel(inputs, state: state0, mask: mask))

        let (kOut, kState) = Raon1RDAKernel.run(inputs, state: state0, mask: mask)
        let (rOut, rState) = Raon1RDAKernel.recurrentStepReference(inputs, state: state0, mask: mask)
        let tol: Float = dtype == .float32 ? 1e-4 : 2e-2
        #expect(kOut.dtype == dtype && Raon1ParitySupport.maxAbsDiff(kOut, rOut) < tol && Raon1ParitySupport.maxAbsDiff(kState, rState) < tol)

        let perturbed = MLX.where(MLXArray(0 ..< dim).reshaped(1, 1, 1, dim) .>= 16, g4d * Float(0.25), g4d)
        let (pOut, _) = Raon1RDAKernel.run(Raon1RDAInputs(q: q, k: k, v: v, g: perturbed, beta: beta), state: state0, mask: mask)
        #expect(Raon1ParitySupport.maxAbsDiff(kOut, pOut) > 1e-4)

        let conv = Raon1ShortConv(channels: 12, kernelSize: 4)
        Raon1ParitySupport.seed(conv, seed: 10557, suffixes: ["weight"], scale: 0.4)
        let convX = withRandomState(MLXRandom.RandomState(seed: 10558)) { MLXRandom.normal([2, 6, 12]).asType(.float32) }
        let (_, paddedStates) = conv(convX, state: nil, mask: nil, lengths: MLXArray([Int32(6), Int32(3)]))
        #expect(Raon1ParitySupport.maxAbsDiff(paddedStates[0..<1], conv(convX[0..<1, 0..<6, 0...], state: nil).1) < 1e-5)
        #expect(Raon1ParitySupport.maxAbsDiff(paddedStates[1..<2], conv(convX[1..<2, 0..<3, 0...], state: nil).1) < 1e-5)
        let (emptyConvOut, keptConvState) = conv(MLXArray.zeros([2, 0, 12], dtype: .float32), state: paddedStates)
        #expect(emptyConvOut.shape == [2, 0, 12] && Raon1ParitySupport.maxAbsDiff(keptConvState, paddedStates) == 0)

        let spec = Raon1RDAInitSpec(hiddenSize: 64, numHeads: 2, headDim: 32, decayRank: 16, convKernel: 4, rmsNormEps: 1e-6)
        let rda = withRandomState(MLXRandom.RandomState(seed: 10559)) { Raon1RDA(spec) }
        Raon1ParitySupport.seed(rda, seed: 10560, suffixes: ["weight", ".A_log", ".dt_bias"])
        let seq = withRandomState(MLXRandom.RandomState(seed: 10561)) { MLXRandom.normal([1, 6, 64]).asType(.float32) }
        #expect(rda(MLXArray.zeros([1, 0, 64], dtype: .float32), cache: ArraysCache(size: 3)).shape == [1, 0, 64])
        let wholeOut = rda(seq, cache: ArraysCache(size: 3))
        let stepCache = ArraysCache(size: 3)
        let stepOut = concatenated((0 ..< 6).map { rda(seq[0..., $0 ..< ($0 + 1), 0...], cache: stepCache) }, axis: 1)
        #expect(Raon1ParitySupport.maxAbsDiff(wholeOut, stepOut) < 1e-4)
    }

    @Test("Raon1RDAKernel handles dk=128, steps=0/1, state=nil, mask=nil, negative canUseKernel guards, and CustomFunction VJP")
    func rdaKernelEdgesGuardsAndVJP() throws {
        let (q128, k128, v128, g128, beta128) = withRandomState(MLXRandom.RandomState(seed: 10568)) {
            (
                MLXRandom.normal([1, 1, 2, 128]) * 0.3,
                MLXRandom.normal([1, 1, 2, 128]) * 0.3,
                MLXRandom.normal([1, 1, 2, 128]) * 0.3,
                sigmoid(MLXRandom.normal([1, 1, 2, 128])),
                sigmoid(MLXRandom.normal([1, 1, 2]))
            )
        }
        let in128 = Raon1RDAInputs(q: q128, k: k128, v: v128, g: g128, beta: beta128)
        let (out128, st128) = Raon1RDAKernel.run(in128, state: nil, mask: nil)
        let (ref128, refSt128) = Raon1RDAKernel.recurrentStepReference(in128, state: nil, mask: nil)
        #expect(Raon1ParitySupport.maxAbsDiff(out128, ref128) < 1e-4 && Raon1ParitySupport.maxAbsDiff(st128, refSt128) < 1e-4)

        let zeroIn = Raon1RDAInputs(
            q: MLXArray.zeros([1, 0, 2, 32]), k: MLXArray.zeros([1, 0, 2, 32]),
            v: MLXArray.zeros([1, 0, 2, 32]), g: MLXArray.zeros([1, 0, 2, 32]), beta: MLXArray.zeros([1, 0, 2])
        )
        let initSt = MLXArray.ones([1, 2, 32, 32], dtype: .float32) * 0.5
        let (zeroOut, zeroSt) = Raon1RDAKernel.run(zeroIn, state: initSt)
        #expect(zeroOut.shape == [1, 0, 2, 32] && Raon1ParitySupport.maxAbsDiff(zeroSt, initSt) == 0)

        let make = { (hk: Int, hv: Int, dk: Int, dt: DType) in
            Raon1RDAInputs(
                q: MLXArray.zeros([1, 2, hk, dk], dtype: dt), k: MLXArray.zeros([1, 2, hk, dk], dtype: dt),
                v: MLXArray.zeros([1, 2, hv, dk], dtype: dt), g: MLXArray.ones([1, 2, hv, dk]), beta: MLXArray.ones([1, 2, hv])
            )
        }
        #expect(!Raon1RDAKernel.canUseKernel(make(2, 2, 16, .float32)))
        #expect(!Raon1RDAKernel.canUseKernel(make(2, 2, 544, .float32)))
        #expect(!Raon1RDAKernel.canUseKernel(make(3, 4, 32, .float32)))
        let halfGood = make(2, 2, 32, .float16)
        let mismatchKV = Raon1RDAInputs(q: halfGood.q, k: halfGood.k.asType(.float32), v: halfGood.v, g: halfGood.g, beta: halfGood.beta)
        #expect(!Raon1RDAKernel.canUseKernel(mismatchKV))
        #expect(!Raon1RDAKernel.canUseKernel(Raon1RDAInputs(q: q128.asType(.float64, stream: .cpu), k: k128, v: v128, g: g128, beta: beta128)))
        #expect(!Raon1RDAKernel.canUseKernel(make(2, 2, 32, .float32), state: MLXArray.zeros([1, 2, 16, 32])))
        #expect(!Raon1RDAKernel.canUseKernel(make(2, 2, 32, .float32), mask: MLXArray.zeros([1, 5], dtype: .bool)))

        let (qg, kg, vg, gg, bg, sg) = (q128[0..., 0..., 0..., ..<32], k128[0..., 0..., 0..., ..<32], v128[0..., 0..., 0..., ..<32], g128[0..., 0..., 0..., ..<32], beta128, MLXArray.ones([1, 2, 32, 32]) * 0.1)
        let lossFn: (Bool) -> ([MLXArray]) -> [MLXArray] = { train in
            { p in
                let (o, s) = Raon1RDAKernel.run(Raon1RDAInputs(q: p[0], k: p[1], v: p[2], g: p[3], beta: p[4]), state: p[5], isTraining: train)
                return [o.square().sum() + s.square().sum() * 0.25]
            }
        }
        let (valEval, gradEval) = valueAndGrad(lossFn(false))([qg, kg, vg, gg, bg, sg])
        let (valTrain, gradTrain) = valueAndGrad(lossFn(true))([qg, kg, vg, gg, bg, sg])
        eval(valEval + gradEval + valTrain + gradTrain)
        #expect(Raon1ParitySupport.maxAbsDiff(valEval[0], valTrain[0]) < 1e-4)
        for (ge, gt) in zip(gradEval, gradTrain) {
            #expect(ge.asArray(Float.self).allSatisfy(\.isFinite) && Raon1ParitySupport.maxAbsDiff(ge, gt) < 1e-4)
        }
    }

    @Test("Kernel Admission Rule #228: TinyModel Raon-1 Nano and Mini Metal kernel matches pure MLX reference",
          arguments: [TinyModel.Family.raon1Nano, .raon1Mini])
    func tinyModelMetalVsPureMLXParity(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let prompt: [Int32] = [3, 19, 42, 7, 15]
        model.train(false)
        let metal = try Raon1ParitySupport.runGreedyTrace(model, prompt: prompt, decodeSteps: 2)
        model.train(true)
        let pure = try Raon1ParitySupport.runGreedyTrace(model, prompt: prompt, decodeSteps: 2)
        model.train(false)
        #expect(metal.tokens == pure.tokens)
        for (ml, pl) in zip(metal.logits, pure.logits) {
            #expect(Raon1ParitySupport.maxAbsDiff(ml, pl) < 5e-4)
        }
    }

    @Test("Raon1SiTU matches Double reference with beta=4/upBeta=25 caps and MoE effort steering respects alpha")
    func situActivationAndMoESteeringParity() throws {
        let upRaw: [Float] = [-200, -40, -10, -4, -0.5, 0, 0.5, 4, 10, 40, 200]
        let gateRaw: [Float] = [-50, -8, -4, -1, -0.2, 0, 0.2, 1, 4, 8, 50]
        let situ = Raon1SiTU(gateBeta: 4.0, upBeta: 25.0)
        let out = situ(up: MLXArray(upRaw), gate: MLXArray(gateRaw)).asArray(Float.self)
        for idx in upRaw.indices {
            #expect(abs(out[idx] - Float(Raon1ParitySupport.cpuSiTU(up: Double(upRaw[idx]), gate: Double(gateRaw[idx])))) < 1e-5)
        }
        #expect(situ(up: MLXArray([Float(1000)]), gate: MLXArray([Float(1000)])).item(Float.self) <= 100.0 + 1e-3)

        let moeSpec = Raon1MoESpec(
            hiddenSize: 32, moeIntermediateSize: 16, numExperts: 4, numExpertsPerToken: 2, numSharedExperts: 1
        ).with(renormalize: true, isSteeringLayer: true, situ: situ)
        let moe = withRandomState(MLXRandom.RandomState(seed: 10562)) { Raon1MoEBlock(moeSpec) }
        Raon1ParitySupport.seed(moe, seed: 10563, suffixes: [".gate.weight", ".e_score_correction_bias", ".reasoning_effort_steering"])
        let x = withRandomState(MLXRandom.RandomState(seed: 10564)) { MLXRandom.normal([1, 3, 32]).asType(.float32) }
        let unsteered = moe(x, alpha: nil)
        #expect(Raon1ParitySupport.maxAbsDiff(unsteered, moe(x, alpha: MLXArray(Float(0.0)))) == 0)
        let steering = try #require(moe.steering)
        #expect(Raon1ParitySupport.maxAbsDiff(moe(x, alpha: MLXArray(Float(0.1))) - unsteered, steering * Float(0.1)) < 1e-5)
    }
}

extension Raon1ParityTests {
    @Test("Raon1PleNorm (eager false/true), PerLayerInputs, PerLayerInputGate match reference and affect Nano logits")
    func pleReferenceAndNanoLogitImpact() throws {
        let w = MLXArray([Float(0.5), 1.2, -0.8, 0.3], [4])
        let x = MLXArray([Float(1.0), -2.0, 0.5, 1.5], [1, 4]).asType(.bfloat16)
        let xf = x.asType(.float32).asArray(Float.self).map(Double.init)
        let meanSq = xf.reduce(0.0) { $0 + $1 * $1 } / Double(xf.count)
        let rsqrtVal = 1.0 / sqrt(meanSq + 1e-6)
        let wf = w.asArray(Float.self).map(Double.init)
        let expected = MLXArray(zip(xf, wf).map { Float($0 * rsqrtVal * $1) }, [1, 4])

        for eager in [false, true] {
            let norm = Raon1PleNorm(dimensions: 4, eps: 1e-6, eager: eager)
            norm.update(parameters: ModuleParameters.unflattened([("weight", w)]))
            let y = norm(x)
            #expect(y.dtype == .bfloat16 && Raon1ParitySupport.maxAbsDiff(y, expected) < 2e-2)
        }

        let ple = withRandomState(MLXRandom.RandomState(seed: 10569)) { Raon1PerLayerInputs(vocabSize: 32, hiddenSize: 16, numLayers: 2, pleDim: 8) }
        let (tokens, emb) = (MLXArray([Int32(2), 5], [1, 2]), withRandomState(MLXRandom.RandomState(seed: 10570)) { MLXRandom.normal([1, 2, 16]) })
        let pleOut = ple(tokens, embeddings: emb)
        let projManual = ple.projectionNorm(ple.embeddingProjection(emb).reshaped([1, 2, 2, 8]))
        let tblManual = ple.table(tokens).reshaped([1, 2, 2, 8]) * Float(8.0).squareRoot()
        #expect(Raon1ParitySupport.maxAbsDiff(pleOut, (projManual + tblManual) * Float(1.0 / 2.0.squareRoot())) < 1e-5)

        let gate = withRandomState(MLXRandom.RandomState(seed: 10571)) { Raon1PerLayerInputGate(hiddenSize: 16, pleDim: 8) }
        let streams = withRandomState(MLXRandom.RandomState(seed: 10572)) { MLXRandom.normal([1, 2, 4, 16]) }
        let gated = gate(streams, perLayerToken: pleOut[0..., 0..., 0, 0...])
        let delta = gate.outputNorm(gate.projection(geluApproximate(gate.gate(streams.mean(axis: 2))) * pleOut[0..., 0..., 0, 0...]))
        #expect(Raon1ParitySupport.maxAbsDiff(gated, streams + delta.expandedDimensions(axis: 2)) < 1e-5)

        let nano = try #require(try TinyModel.make(.raon1Nano) as? Raon1NanoModel)
        let input = MLXArray([Int32(1), 4, 7])[.newAxis]
        let baseline = nano(input, cache: nil)
        let table = try #require(nano.model.perLayerInputs?.table)
        nano.update(parameters: ModuleParameters.unflattened([("model.per_layer_inputs.table.weight", table.weight + Float(0.75))]))
        #expect(Raon1ParitySupport.maxAbsDiff(baseline, nano(input, cache: nil)) > 1e-3)
    }

    @Test("BasaltProbableModel forwardWithProbe captures and intervenes on Raon-1 Nano and Mini residuals and MoE routers")
    func forwardWithProbeNanoAndMini() throws {
        let tokens = MLXArray([Int32(2), 9, 14])[.newAxis]
        let nano = try #require(try TinyModel.make(.raon1Nano) as? Raon1NanoModel)
        let nanoCapture = Raon1ProbeCapture()
        let nanoBaseline = nano(tokens, cache: nil)
        let nanoProbed = nano.forwardWithProbe(tokens, cache: nil, probe: nanoCapture)
        #expect(nanoCapture.residuals.keys.sorted() == [0, 1] && Raon1ParitySupport.maxAbsDiff(nanoBaseline, nanoProbed) == 0)

        nanoCapture.residualDeltaByLayer[1] = 0.5
        #expect(Raon1ParitySupport.maxAbsDiff(nanoBaseline, nano.forwardWithProbe(tokens, cache: nil, probe: nanoCapture)) > 1e-3)

        let mini = try #require(try TinyModel.make(.raon1Mini) as? Raon1MiniModel)
        let miniCapture = Raon1ProbeCapture()
        let miniBaseline = mini.forwardWithProbe(tokens, cache: nil, probe: miniCapture)
        #expect(miniCapture.residuals.keys.sorted() == [0, 1, 2])
        #expect(miniCapture.routerLogitsByLayer.keys.sorted() == [1, 2] && miniCapture.topKByLayer.keys.sorted() == [1, 2])

        let maskCapture = Raon1ProbeCapture()
        maskCapture.masksByLayer[1] = MLXArray([Float(0), 1, 1, 1], [4])
        let miniMasked = mini.forwardWithProbe(tokens, cache: nil, probe: maskCapture)
        let picked = try #require(maskCapture.topKByLayer[1]?.first).indices.asArray(Int32.self)
        #expect(!picked.isEmpty && !picked.contains(0) && Raon1ParitySupport.maxAbsDiff(miniBaseline, miniMasked) > 1e-4)
    }
}

extension Raon1ParityTests {
    @Test("Raon1Configuration sanitize remaps HF/Conv/PLE keys, splits dense & NVFP4 kv_b_proj, and drops MTP unconditionally")
    func sanitizeKeyRemapsMLAKVBProjAndMTPDrop() throws {
        let nanoJson = TinyModel.Family.raon1Nano.config
            .replacingOccurrences(of: "\"kv_lora_rank\": 16", with: "\"kv_lora_rank\": 32")
            .replacingOccurrences(of: "\"tie_word_embeddings\": false", with: "\"tie_word_embeddings\": false, \"num_nextn_predict_layers\": 1")
        let nanoCfg = try Raon1ParitySupport.decode(nanoJson)
        let rawKVB = withRandomState(MLXRandom.RandomState(seed: 10573)) { MLXRandom.normal([4 * 32, 32]).asType(.float32) * 0.25 }
        let (qKVB, sKVB, gsKVB) = WeightConverter.quantizedNVFP4(rawKVB)
        var nanoRaw: [String: MLXArray] = [
            "model.embed_tokens.weight": MLXArray.zeros([256, 64], dtype: .float32),
            "model.layers.0.self_attn_mhc.res.eta": MLXArray(Float(0.2), dtype: .float16),
            "model.layers.0.mlp_mhc.b_pre": MLXArray.zeros([4], dtype: .float32),
            "model.layers.0.self_attn.q_conv1d.weight": MLXArray.ones([64, 4], dtype: .float32),
            "model.layers.0.self_attn.k_conv1d.weight": MLXArray.ones([64, 1, 4], dtype: .float32),
            "model.layers.0.self_attn.v_conv1d.weight": MLXArray.ones([64, 4], dtype: .float32),
            "model.layers.1.self_attn.kv_b_proj.weight": qKVB,
            "model.layers.1.self_attn.kv_b_proj.scales": sKVB,
            "model.layers.1.self_attn.kv_b_proj.global_scale": gsKVB,
            "model.layers.0.per_layer_input_gate.gate": MLXArray.zeros([8, 64]),
            "model.per_layer_inputs.table": MLXArray.zeros([256, 16]),
            "mtp.layers.0.self_attn.q_proj.weight": MLXArray.ones([4, 4]),
            "model.nextn_predict.weight": MLXArray.ones([4, 4]),
            "model.layers.2.input_layernorm.weight": MLXArray.ones([64]),
        ]
        let mappedNano = nanoCfg.sanitize(weights: nanoRaw)
        #expect(mappedNano["model.layers.0.self_attn_raon_mhc.res.eta"]?.dtype == .float32)
        #expect(mappedNano["model.layers.0.mlp_raon_mhc.b_pre"] != nil && mappedNano["model.layers.0.self_attn.qkv_conv1d.weight"]?.shape == [192, 4, 1])
        #expect(mappedNano["model.layers.0.per_layer_input_gate.gate.weight"] != nil && mappedNano["model.per_layer_inputs.table.weight"] != nil)
        #expect(mappedNano["mtp.layers.0.self_attn.q_proj.weight"] == nil && mappedNano["model.nextn_predict.weight"] == nil && mappedNano["model.layers.2.input_layernorm.weight"] == nil)
        let embedGS = try #require(mappedNano["model.layers.1.self_attn.embed_q.global_scale"])
        let embedDeq = dequantized(
            try #require(mappedNano["model.layers.1.self_attn.embed_q.weight"]),
            scales: try #require(mappedNano["model.layers.1.self_attn.embed_q.scales"]),
            biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, dtype: .float32
        ) * (embedGS.reshaped([4, 1, 1]) / Float(448 * 6))
        let reshaped = rawKVB.reshaped(4, 32, 32)
        #expect(Raon1ParitySupport.maxAbsDiff(embedDeq, reshaped[0..., ..<16, 0...].swappedAxes(-1, -2)) < 0.25)

        nanoRaw.removeValue(forKey: "model.layers.1.self_attn.kv_b_proj.scales")
        nanoRaw.removeValue(forKey: "model.layers.1.self_attn.kv_b_proj.global_scale")
        nanoRaw["model.layers.1.self_attn.kv_b_proj.weight"] = rawKVB
        let denseNano = nanoCfg.sanitize(weights: nanoRaw)
        #expect(Raon1ParitySupport.maxAbsDiff(try #require(denseNano["model.layers.1.self_attn.embed_q.weight"]), reshaped[0..., ..<16, 0...].swappedAxes(-1, -2)) == 0)
        #expect(Raon1ParitySupport.maxAbsDiff(try #require(denseNano["model.layers.1.self_attn.unembed_out.weight"]), reshaped[0..., 16..., 0...]) == 0)
    }

    @Test("Raon1Configuration sanitize stacks HF MXFP8 experts, reconciles mismatched gate_up global_scale, and filters steering")
    func sanitizeHFExpertsAndMismatchedGateUp() throws {
        let miniCfg = try Raon1ParitySupport.decode(TinyModel.Family.raon1Mini.config)
        let upBase = withRandomState(MLXRandom.RandomState(seed: 10574)) { MLXRandom.normal([4, 32, 64]) * 0.25 }
        let gateBase = withRandomState(MLXRandom.RandomState(seed: 10575)) { MLXRandom.normal([4, 32, 64]) * 0.5 }
        let (uqW, uqS, _) = MLX.quantized(upBase, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: MLXArray(Float(2.0)))
        let (gqW, gqS, _) = MLX.quantized(gateBase, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: MLXArray(Float(5.0)))
        var miniWeights: [String: MLXArray] = [
            "model.embed_tokens.weight": MLXArray.zeros([256, 64], dtype: .float32),
            "model.layers.1.block_sparse_moe.reasoning_effort_steering": MLXArray.ones([64], dtype: .float16),
            "model.layers.2.moe.reasoning_effort_steering": MLXArray.ones([64], dtype: .float16),
            "model.layers.1.moe.experts.up_proj.weight": uqW,
            "model.layers.1.moe.experts.up_proj.scales": uqS,
            "model.layers.1.moe.experts.up_proj.global_scale": MLXArray(Float(2.0)),
            "model.layers.1.moe.experts.gate_proj.weight": gqW,
            "model.layers.1.moe.experts.gate_proj.scales": gqS,
            "model.layers.1.moe.experts.gate_proj.global_scale": MLXArray(Float(5.0)),
        ]
        for idx in 0 ..< 4 {
            miniWeights["model.layers.1.moe.experts.\(idx).down_proj.weight"] = MLXArray.full([64, 32], values: MLXArray(UInt8(0x38)))
            miniWeights["model.layers.1.moe.experts.\(idx).down_proj.weight_scale_inv"] = MLXArray.full([64, 1], values: MLXArray(UInt8(127)))
        }
        let mappedMini = miniCfg.sanitize(weights: miniWeights)
        #expect(mappedMini["model.layers.1.moe.reasoning_effort_steering"] == nil)
        #expect(mappedMini["model.layers.2.moe.reasoning_effort_steering"]?.dtype == .float32)
        #expect(mappedMini["model.layers.1.moe.experts.down_proj.weight"]?.shape == [4, 64, 32])
        #expect(mappedMini["model.layers.1.moe.experts.gate_up.global_scale"] != nil && mappedMini["model.layers.1.moe.experts.gate_up.scales"]?.dim(1) == 64)
    }
}

extension Raon1ParityTests {
    @Test("Golden parity against verify_raon1_python_parity.py safetensors passes strict FP32 and quantized bfloat16 gates",
          .enabled(if: Raon1ParitySupport.parityDir != nil && Raon1ParitySupport.parityModelPath != nil,
                   "set BASALT_E2E=1 and BASALT_RAON1_PARITY_DIR (plus BASALT_E2E_RAON1_MODEL_PATH if non-synthetic)"))
    func pythonParityMatchesReference() async throws {
        let modelPath = try #require(Raon1ParitySupport.parityModelPath)
        let parityDir = try #require(Raon1ParitySupport.parityDir)
        let dirURL = URL(fileURLWithPath: parityDir)
        let inputs = try MLX.loadArrays(url: dirURL.appending(component: "inputs.safetensors"))
        let expected = try MLX.loadArrays(url: dirURL.appending(component: "expected_logits.safetensors"))
        let inputIds = try #require(inputs["prompt_tokens"] ?? inputs["input_ids"]).asArray(Int32.self)
        let alpha = inputs["reasoning_effort_alpha"]?.item(Float.self)
        let expectedPrefill = try #require(expected["prefill_last_logits"]).asArray(Float.self)
        let expectedDecode1 = try #require(expected["decode1_logits"]).asArray(Float.self)
        let expectedGreedy = try #require(expected["greedy_next_tokens"]).asArray(Int32.self)
        let gate = Raon1ParitySupport.parityTolerance(modelPath: modelPath)

        let log = try await ModelRunLog("raon1-py-parity", modelPath: modelPath)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine()
        try await log.step("load") { try await engine.load(modelPath: modelPath) }
        let container = try #require(await engine.container)

        let (prefillDiff, decode1Diff, prefillCos, decode1Cos, prefillTop1Match, decode1Top1Match, greedy) = try await container.perform { context in
            let cache = try context.model.newCache(parameters: nil)
            if let alpha, let mini = context.model as? Raon1MiniModel { mini.setEffortAlpha(alpha, cache: cache) }
            let prefillLogits = context.model(MLXArray(inputIds)[.newAxis], cache: cache)[0, -1].reshaped(-1)
            let firstTok = argMax(prefillLogits, axis: -1).item(Int32.self)
            var nextTok = firstTok
            var tokens = [firstTok]
            let decode1Logits = context.model(MLXArray([firstTok])[.newAxis], cache: cache)[0, -1].reshaped(-1)
            eval(prefillLogits, decode1Logits)
            if expectedGreedy.count > 1 {
                nextTok = argMax(decode1Logits, axis: -1).item(Int32.self)
                tokens.append(nextTok)
            }
            while tokens.count < expectedGreedy.count {
                let step = context.model(MLXArray([nextTok])[.newAxis], cache: cache)[0, -1]
                nextTok = argMax(step, axis: -1).item(Int32.self)
                tokens.append(nextTok)
            }
            let refPrefill = MLXArray(expectedPrefill).reshaped(-1)
            let refDecode1 = MLXArray(expectedDecode1).reshaped(-1)
            let pTop1 = argMax(prefillLogits, axis: -1).item(Int32.self) == argMax(refPrefill, axis: -1).item(Int32.self)
            let dTop1 = argMax(decode1Logits, axis: -1).item(Int32.self) == argMax(refDecode1, axis: -1).item(Int32.self)
            return (
                Raon1ParitySupport.maxAbsDiff(prefillLogits, refPrefill),
                Raon1ParitySupport.maxAbsDiff(decode1Logits, refDecode1),
                Raon1ParitySupport.cosineSimilarity(prefillLogits, refPrefill),
                Raon1ParitySupport.cosineSimilarity(decode1Logits, refDecode1),
                pTop1,
                dTop1,
                tokens
            )
        }
        log.record("result", "prefill_max_diff=\(prefillDiff) decode1_max_diff=\(decode1Diff) cos=(\(prefillCos),\(decode1Cos)) top1=(\(prefillTop1Match),\(decode1Top1Match)) limit=\(gate.maxDiff) greedy=\(greedy)")
        #expect(prefillDiff <= gate.maxDiff && decode1Diff <= gate.maxDiff && greedy == expectedGreedy)
        #expect(prefillTop1Match && decode1Top1Match)
        if let minCos = gate.minCosine {
            #expect(prefillCos >= minCos && decode1Cos >= minCos)
        }
    }

    @Test("5-depth passkey across long contexts (4K to 64K+) succeeds with reasoning effort none",
          .enabled(if: Raon1ParitySupport.modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_RAON1_MODEL_PATH"))
    func raon1PasskeyLongContext() async throws {
        let path = try #require(Raon1ParitySupport.modelPath)
        let log = try await ModelRunLog("raon1-passkey", modelPath: path)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine()
        try await log.step("load") { try await engine.load(modelPath: path) }
        let container = try #require(await engine.container)
        let fillerSample = Array(repeating: Raon1ParitySupport.filler, count: 16).joined(separator: "\n")
        let sampleTokens = await container.perform { max(1, $0.tokenizer.encode(text: fillerSample, addSpecialTokens: false).count) }
        let tokensPerLine = Double(sampleTokens) / 16.0

        for targetLength in Raon1ParitySupport.passkeyLengths {
            var found = 0
            let lineCount = max(16, Int(Double(targetLength) / max(tokensPerLine, 1.0)))
            for (index, depth) in [0.1, 0.3, 0.5, 0.7, 0.9].enumerated() {
                let key = 100_000 + (index * 137_911 + targetLength) % 900_000
                var lines = Array(repeating: Raon1ParitySupport.filler, count: lineCount)
                lines.insert("The pass key is \(key). Remember it. \(key) is the pass key.", at: Int(Double(lines.count) * depth))
                let prompt = lines.joined(separator: "\n") + "\nWhat is the pass key? Reply with the number only."
                Memory.peakMemory = 0
                let response = try await log.step("passkey len=\(targetLength) depth=\(depth)") {
                    var request = GenerationRequest(prompt: prompt, maxTokens: 128, temperature: 0)
                    request.reasoningEffort = "none"
                    return try await engine.generate(request: request)
                }
                let ok = response.generatedText.contains(String(key))
                found += ok ? 1 : 0
                log.record("result", "target=\(targetLength) depth=\(depth) prompt_tokens=\(response.promptTokens) ok=\(ok) peak_mb=\(Memory.peakMemory / 1_048_576)")
            }
            #expect(found == 5, "Expected 5/5 passkey hits at \(targetLength) tokens")
        }
    }
}
