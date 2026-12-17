import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum StrataWave8LoopedFixtures {
    static func writeDualCodaDirectory(to dir: URL, coreStart: Int, coreEnd: Int, hiddenSize: Int = 64, hcCount: Int = 4) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let hcDim = hcCount * hiddenSize
        let rank = 4
        let json = """
        {
          "format": "strata_dual_coda_loop_v1",
          "num_passes": 3,
          "core_start": \(coreStart),
          "core_end": \(coreEnd),
          "hc_count": \(hcCount),
          "hidden_size": \(hiddenSize),
          "coda_selection": "universal",
          "lora_rank": \(rank),
          "coda_lora_rank": \(rank)
        }
        """
        try Data(json.utf8).write(to: dir.appending(path: "loop_adapter_mlx.json"))
        var arrays: [String: MLXArray] = [
            "meta.cd_omega": MLXArray([Float(0.15)]),
        ]
        for lid in coreStart ..< coreEnd {
            arrays["mixers.\(lid).norm.weight"] = MLXRandom.normal([hcDim], scale: 0.05, key: MLXRandom.key(UInt64(8100 + lid))).asType(.float32)
            arrays["mixers.\(lid).mix_a.weight"] = MLXRandom.normal([rank, hcDim], scale: 0.05, key: MLXRandom.key(UInt64(8200 + lid))).asType(.float32)
            arrays["mixers.\(lid).mix_b.weight"] = MLXRandom.normal([hcDim, rank], scale: 0.05, key: MLXRandom.key(UInt64(8300 + lid))).asType(.float32)
            arrays["mixers.\(lid).gate.weight"] = MLXArray(Array(repeating: Float(0.0), count: hcDim), [hcDim])
            for pass in 1 ..< 3 {
                arrays["core_lora.pass_\(pass).\(lid).attn_a.weight"] = MLXRandom.normal([rank, hiddenSize], scale: 0.05, key: MLXRandom.key(UInt64(8400 + pass * 10 + lid))).asType(.float32)
                arrays["core_lora.pass_\(pass).\(lid).attn_b.weight"] = MLXRandom.normal([hiddenSize, rank], scale: 0.05, key: MLXRandom.key(UInt64(8500 + pass * 10 + lid))).asType(.float32)
            }
        }
        arrays["coda_lora.universal.\(coreEnd).mlp_a.weight"] = MLXRandom.normal([rank, hiddenSize], scale: 0.05, key: MLXRandom.key(8600)).asType(.float32)
        arrays["coda_lora.universal.\(coreEnd).mlp_b.weight"] = MLXRandom.normal([hiddenSize, rank], scale: 0.05, key: MLXRandom.key(8601)).asType(.float32)
        try MLX.save(arrays: arrays, url: dir.appending(path: "loop_adapter_mlx.safetensors"))
    }
}

@Suite("StrataWave8LoopedMetalTests")
struct StrataWave8LoopedMetalTests {
    @Test("F71+F72+F74: Phase-adaptive depth, QSA sharing env overrides, and dynamic LoopedRequestConfig")
    func phaseAdaptiveQSASharingAndRequestConfig() throws {
        let model = try TinyModel.make(.qwen4Moe)
        let dir = FileManager.default.temporaryDirectory.appending(path: "sw8-loop-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        try StrataWave8LoopedFixtures.writeDualCodaDirectory(to: dir, coreStart: 2, coreEnd: 3)
        let baseAdapter = try LoopedQwen4AdapterContainer.from(directory: dir)
        var cfg = baseAdapter.bridge.config.applyingEnvironmentOverrides([
            "STRATA_METAL_LOOP_ADAPTIVE": "1",
            "STRATA_METAL_LOOP_SHARE_QSA": "1",
            "STRATA_METAL_LOOP_SHARE_QIDS": "1",
            "STRATA_METAL_LOOP_CD_OMEGA": "0.15",
            "STRATA_METAL_LOOP_CD_THINKING": "1",
        ])
        cfg.thinkStartTokenId = 10
        cfg.thinkEndTokenId = 11
        #expect(cfg.adaptiveThinkDepth)
        #expect(cfg.shareQSAMode == 1)
        #expect(cfg.shareQSAIds)
        #expect(cfg.loopCDThinking)

        let qwen4Host = try #require(model as? any Qwen4LoopedBridgeHost)
        let patchedBridge = baseAdapter.bridge.with(config: cfg)
        try qwen4Host.setLoopBridge(patchedBridge)
        model.invalidateCompiledTraces()
        let caches = try model.newCache(parameters: nil)
        let thinkLogits = model(MLXArray([Int32(10), Int32(5)])[.newAxis], cache: caches)[0, -1].asType(.float32)
        let closeLogits = Qwen4LoopRequestContext.withRequest(LoopedRequestConfig(loopPasses: 2)) {
            model(MLXArray([Int32(11)])[.newAxis], cache: caches)[0, -1].asType(.float32)
        }
        eval(thinkLogits, closeLogits)
        #expect(all(isFinite(thinkLogits)).item(Bool.self))
        #expect(all(isFinite(closeLogits)).item(Bool.self))

        var genReq = GenerationRequest(prompt: "hi")
        genReq.cacheKey = "k"
        var settings = GenerationPlan.Settings()
        settings.loopCacheTag = LoopedRequestConfig(loopPasses: 1, loopDirectT1: true).resolved(defaultPasses: 3, defaultCDOmega: 0.15, defaultCDThinking: true, directT1: true).cacheTag
        let nsA = GenerationPlan.cacheNamespace(genReq, settings, cacheEnabled: true, media: .text, sameEpoch: true)
        settings.loopCacheTag = LoopedRequestConfig(loopPasses: 3).resolved(defaultPasses: 3, defaultCDOmega: 0.15, defaultCDThinking: true).cacheTag
        let nsB = GenerationPlan.cacheNamespace(genReq, settings, cacheEnabled: true, media: .text, sameEpoch: true)
        #expect(nsA != nil && nsB != nil && nsA != nsB)
    }

    @Test("F73: Tail-looped T=1 chunked prefill clones pass-0 state into pass caches")
    func tailLoopedChunkedPrefillAndCloneState() throws {
        let model = try TinyModel.make(.qwen4Moe)
        let dir = FileManager.default.temporaryDirectory.appending(path: "sw8-tail-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        try StrataWave8LoopedFixtures.writeDualCodaDirectory(to: dir, coreStart: 2, coreEnd: 3)
        let adapter = try LoopedQwen4AdapterContainer.from(directory: dir)
        var cfg = adapter.bridge.config
        let qwen4Host = try #require(model as? any Qwen4LoopedBridgeHost)
        cfg.prefillTailTokens = 4
        let bridge = adapter.bridge.with(config: cfg)
        try qwen4Host.setLoopBridge(bridge)
        model.invalidateCompiledTraces()

        let caches = try model.newCache(parameters: nil)
        let promptTokens = MLXArray((0 ..< 10).map { Int32($0 + 1) })[.newAxis]
        let prep = try model.prepare(
            LMInput(text: .init(tokens: promptTokens)),
            cache: caches,
            state: nil,
            prefill: PrefillParameters(stepSize: 3)
        )
        let logits: MLXArray
        switch prep {
        case .logits(let lm):
            logits = lm.logits
        case .tokens(let tail):
            logits = model(tail.tokens[.newAxis], cache: caches)
        }
        eval(logits)
        #expect(all(isFinite(logits)).item(Bool.self))
        #expect(caches.first?.offset == 10)
    }

    @Test("F75: loop_cd_hidden_per_tok Metal kernel matches reference in think and stays bit-identical outside")
    func loopCDHiddenPerTokenKernelParity() throws {
        let (nTok, hc, dim) = (3, 4, 64)
        let cur = MLXRandom.normal([nTok, hc, dim], scale: 0.5, key: MLXRandom.key(9001)).asType(.float32)
        let ref = MLXRandom.normal([nTok, hc, dim], scale: 0.5, key: MLXRandom.key(9002)).asType(.float32)
        let omegaVals: [Float] = [0.0, 0.15, 0.0]
        let omegas = MLXArray(omegaVals)
        let gpuOut = try #require(Qwen4LoopMetalKernels.loopCDHiddenPerTokGPU(
            current: cur, reference: ref, omegaPerToken: omegas, hcCount: hc, hiddenSize: dim
        ))
        let gateOut = LoopCDHiddenGate.contrastHiddenPerToken(
            current: cur, reference: ref, omegaPerToken: omegaVals, hcCount: hc, hiddenSize: dim
        )
        let shifted = cur + omegas.reshaped(nTok, 1, 1) * (cur - ref)
        let rmsC = sqrt((cur * cur).mean(axis: -1, keepDims: true) + Float(1e-6))
        let rmsS = sqrt((shifted * shifted).mean(axis: -1, keepDims: true) + Float(1e-6))
        let cpuOut = MLX.where(omegas.reshaped(nTok, 1, 1) .== Float(0), cur, shifted * (rmsC / rmsS))
        eval(gpuOut, gateOut, cpuOut, cur)

        let tok0Diff = max(abs(gpuOut[0] - cur[0])).item(Float.self)
        let tok2Diff = max(abs(gpuOut[2] - cur[2])).item(Float.self)
        #expect(tok0Diff == 0.0)
        #expect(tok2Diff == 0.0)
        #expect(GGUFKernelTests.relativeError(gpuOut[1], cpuOut[1]) < 1e-4)
        #expect(GGUFKernelTests.relativeError(gateOut[1], cpuOut[1]) < 1e-4)
    }

    @Test("F76: Looped FP32 Metal kernels, GDN value-head tiling, and loraAddGPU match reference")
    func loopedFP32KernelsVHeadTileAndLoRAParity() throws {
        let (nTok, hc, dim, rank) = (4, 4, 64, 4)
        let anchor = MLXRandom.normal([nTok, hc, dim], scale: 0.4, key: MLXRandom.key(9101)).asType(.float32)
        let prev = MLXRandom.normal([nTok, hc, dim], scale: 0.4, key: MLXRandom.key(9102)).asType(.float32)
        let normW = MLXRandom.normal([hc * dim], scale: 0.1, key: MLXRandom.key(9103)).asType(.float32)
        let mixAT = MLXRandom.normal([hc * dim, rank], scale: 0.05, key: MLXRandom.key(9104)).asType(.float32)
        let mixBT = MLXRandom.normal([rank, hc * dim], scale: 0.05, key: MLXRandom.key(9105)).asType(.float32)
        let gateSig = sigmoid(MLXRandom.normal([hc * dim], scale: 0.2, key: MLXRandom.key(9106)).asType(.float32))

        let dual = Qwen4LoopBridge.DualCodaMixer(
            normWeight: MLX.materialize(normW),
            mixAT: MLX.materialize(mixAT),
            mixBT: MLX.materialize(mixBT),
            gateSig: MLX.materialize(gateSig)
        )
        let gpuDual = try #require(Qwen4LoopMetalKernels.dualCodaMixerGPU(
            current: anchor, source: prev, dual: dual, hcCount: hc, hiddenSize: dim
        ))
        let cpuDual = Qwen4LoopBridge.applyDualCodaReference(
            current: anchor, source: prev, dual: dual
        )
        eval(gpuDual, cpuDual)
        #expect(GGUFKernelTests.relativeError(gpuDual, cpuDual) < 2e-4)

        let loraX = MLXRandom.normal([nTok, dim], scale: 0.3, key: MLXRandom.key(9110)).asType(.float32)
        let loraA = MLXRandom.normal([rank, dim], scale: 0.2, key: MLXRandom.key(9111)).asType(.float32)
        let loraB = MLXRandom.normal([dim, rank], scale: 0.2, key: MLXRandom.key(9112)).asType(.float32)
        let loraY = MLXRandom.normal([nTok, dim], scale: 0.3, key: MLXRandom.key(9113)).asType(.float32)
        let hook = Qwen4LoopBridge.LoRAHook(a: MLX.materialize(loraA), bEff: MLX.materialize(loraB), codaOmega: nil)
        let loraGPU = try #require(Qwen4LoopMetalKernels.loraAddGPU(
            x: loraX, hook: hook, y: loraY, gateFlags: nil
        ))
        let loraRef = loraY + matmul(matmul(loraX, loraA.transposed()), loraB.transposed())
        eval(loraGPU, loraRef)
        #expect(GGUFKernelTests.relativeError(loraGPU, loraRef) < 1e-4)

        #expect(Qwen4LoopVHeadTile.slot(v: 0, keyHeads: 4, valueHeads: 8) == 0)
        #expect(Qwen4LoopVHeadTile.slot(v: 1, keyHeads: 4, valueHeads: 8) == 4)
        let orig = Array((0 ..< 16).map(Float.init))
        var tiled = orig
        let geom = Qwen4LoopVHeadTile.Geometry(keyHeads: 4, valueHeads: 8, headDim: 2)
        #expect(Qwen4LoopVHeadTile.tile(&tiled, rows: 16, cols: 1, byRows: true, row0: 0, geometry: geom))
        #expect(tiled != orig)
    }
}
