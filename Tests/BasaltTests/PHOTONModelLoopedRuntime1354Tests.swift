import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("PHOTONModel looped trunk runtime and stable_stop (#1354)", .serialized)
struct PHOTONModelLoopedRuntime1354Tests {
    @Test("Nil loopedConfig stays bit-identical to stock and omits looped_config when encoded")
    func nilLoopedConfigBitIdentical() throws {
        let stock = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        #expect(stock.configuration.loopedConfig == nil)
        #expect(stock.loopedTrunk == nil)
        #expect(stock.lastLoopTelemetry == nil)

        let plain = cloneModel(from: stock, loopSpec: nil)
        let tokens = MLXArray((0 ..< 8).map { Int32(($0 * 7 + 3) % stock.vocabularySize) }).reshaped(1, 8)
        let uncachedStock = stock.forward(tokens, cache: nil, mode: .hierGen)
        let uncachedPlain = plain.forward(tokens, cache: nil, mode: .hierGen)
        #expect(maxAbsDiff(uncachedStock, uncachedPlain) == 0)

        let stockCache = try stock.newCache(parameters: nil)
        let plainCache = try plain.newCache(parameters: nil)
        let cachedStock = stock.forward(tokens, cache: stockCache, mode: .hierGen)
        let cachedPlain = plain.forward(tokens, cache: plainCache, mode: .hierGen)
        #expect(maxAbsDiff(cachedStock, cachedPlain) == 0)
        #expect(plain.lastLoopTelemetry == nil)

        let encoded = try JSONEncoder().encode(stock.configuration)
        let jsonString = try #require(String(data: encoded, encoding: .utf8))
        #expect(!jsonString.contains("looped_config"))
        let decoded = try JSONDecoder().decode(PHOTONConfiguration.self, from: encoded).validated()
        #expect(decoded.loopedConfig == nil)
    }

    @Test("K=1 zero-init AdaLN matches stock within 1e-5 on prefill and autoregressive decode")
    func k1ZeroInitMatchesStock() throws {
        let stock = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let spec = PHOTONLoopedSpec(maxLoops: 1, earlyExitThreshold: 0.02, useBlockAttnRes: true, adalnRank: 8)
        let looped = cloneModel(from: stock, loopSpec: spec)
        #expect(looped.loopedTrunk != nil)

        let tokens = MLXArray((0 ..< 16).map { Int32(($0 * 5 + 1) % stock.vocabularySize) }).reshaped(1, 16)
        let prefill = tokens[0..., ..<8]

        let stockCache = try stock.newCache(parameters: nil)
        let loopedCache = try looped.newCache(parameters: nil)
        let stockPrefill = stock.forward(prefill, cache: stockCache, mode: .hierGen)
        let loopedPrefill = looped.forward(prefill, cache: loopedCache, mode: .hierGen)
        #expect(maxAbsDiff(stockPrefill, loopedPrefill) < 1e-5)
        let prefillTelemetry = try #require(looped.lastLoopTelemetry)
        #expect(prefillTelemetry.stepsExecuted == 1)
        #expect(prefillTelemetry.haltedEarly == false)
        #expect(prefillTelemetry.boundariesExecuted == 2)
        #expect(prefillTelemetry.stoppingResiduals.count == 1)

        let uncachedLooped = looped.forward(prefill, cache: nil, mode: .hierGen)
        #expect(maxAbsDiff(stockPrefill, uncachedLooped) < 1e-5)
        let uncachedStock = stock.forward(prefill, cache: nil, mode: .hierGen)
        #expect(maxAbsDiff(uncachedStock, uncachedLooped) < 1e-4)

        for pos in 8 ..< 16 {
            let stepTok = tokens[0..., pos ..< (pos + 1)]
            let stockStep = stock.forward(stepTok, cache: stockCache, mode: .hierGen)
            let loopedStep = looped.forward(stepTok, cache: loopedCache, mode: .hierGen)
            #expect(maxAbsDiff(stockStep, loopedStep) < 1e-5)
        }
        #expect(looped.lastLoopTelemetry?.boundariesExecuted == 6)

        let recStock = cloneModel(from: stock, loopSpec: nil, mode: .recGen)
        let recLooped = cloneModel(from: stock, loopSpec: spec, mode: .recGen)
        let input = LMInput(tokens: tokens[0, ..<6])
        let sPrep = try recStock.prepare(input, cache: try recStock.newCache(parameters: nil), state: nil, prefill: PrefillParameters(stepSize: 4))
        let lPrep = try recLooped.prepare(input, cache: try recLooped.newCache(parameters: nil), state: nil, prefill: PrefillParameters(stepSize: 4))
        guard case .logits(let sOut) = sPrep, case .logits(let lOut) = lPrep else {
            Issue.record("Expected .logits from recGen prepare")
            return
        }
        #expect(maxAbsDiff(sOut.logits, lOut.logits) < 1e-5)
        #expect((recLooped.lastLoopTelemetry?.boundariesExecuted ?? 0) >= 1)
    }

    @Test("K=4 stable_stop halts deterministically with finite logits on prefill and decode")
    func k4StableStopDeterministic() throws {
        let stock = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let spec = PHOTONLoopedSpec(maxLoops: 4, earlyExitThreshold: 0.02, useBlockAttnRes: true, adalnRank: 8)
        let tokens = MLXArray((0 ..< 12).map { Int32(($0 * 11 + 2) % stock.vocabularySize) }).reshaped(1, 12)

        let first = try runPrefillAndDecode(cloneModel(from: stock, loopSpec: spec), tokens: tokens, prefillCount: 6)
        let second = try runPrefillAndDecode(cloneModel(from: stock, loopSpec: spec), tokens: tokens, prefillCount: 6)
        #expect(maxAbsDiff(first.logits, second.logits) == 0)
        #expect(isFinite(first.logits).all().item(Bool.self))
        #expect(first.telemetry == second.telemetry)
        #expect(first.telemetry.haltedEarly == true)
        #expect(first.telemetry.stepsExecuted == 1)
        #expect(first.telemetry.boundariesExecuted == 3)

        let fullSpec = PHOTONLoopedSpec(maxLoops: 4, earlyExitThreshold: 0.0, useBlockAttnRes: true, adalnRank: 8)
        let fullModel = cloneModel(from: stock, loopSpec: fullSpec)
        activateLoopedAdaLN(fullModel, seed: 1354)
        let fullRun = try runPrefillAndDecode(fullModel, tokens: tokens, prefillCount: 6)
        let stockRun = try runPrefillAndDecode(cloneModel(from: stock, loopSpec: nil), tokens: tokens, prefillCount: 6)
        #expect(isFinite(fullRun.logits).all().item(Bool.self))
        #expect(fullRun.telemetry.haltedEarly == false)
        #expect(fullRun.telemetry.stepsExecuted == 4)
        #expect(fullRun.telemetry.stoppingResiduals.count == 4)
        #expect(fullRun.telemetry.boundariesExecuted == 3)
        #expect(maxAbsDiff(fullRun.logits, stockRun.logits) > 1e-5)

        let earlySpec = PHOTONLoopedSpec(maxLoops: 4, earlyExitThreshold: 100.0, useBlockAttnRes: true, adalnRank: 8)
        let earlyA = cloneModel(from: stock, loopSpec: earlySpec)
        let earlyB = cloneModel(from: stock, loopSpec: earlySpec)
        activateLoopedAdaLN(earlyA, seed: 1354)
        activateLoopedAdaLN(earlyB, seed: 1354)
        let runA = try runPrefillAndDecode(earlyA, tokens: tokens, prefillCount: 6)
        let runB = try runPrefillAndDecode(earlyB, tokens: tokens, prefillCount: 6)
        #expect(maxAbsDiff(runA.logits, runB.logits) == 0)
        #expect(runA.telemetry == runB.telemetry)
        #expect(runA.telemetry.haltedEarly == true)
        #expect(runA.telemetry.stepsExecuted == 1)
        #expect(isFinite(runA.logits).all().item(Bool.self))
    }

    @Test("Invalid looped_config and looped_trunk JSON fail closed via JSONDecoder and validated()")
    func invalidLoopedConfigFailsClosed() throws {
        let base = #"{"model_type":"photon","vocab_size":32,"levels":2,"chunk_factors":[2,2],"conditioning_lengths":[2,2],"hidden_dim":32,"intermediate_dim":64,"num_layers":1,"num_heads":4,"num_kv_heads":2,"head_dim":8"#
        let flatData = Data((base + #","looped_config":{"max_loops":3,"early_exit_threshold":0.05,"use_block_attn_res":false,"adaln_rank":16}}"#).utf8)
        let flatCfg = try JSONDecoder().decode(PHOTONConfiguration.self, from: flatData).validated()
        #expect(flatCfg.loopedConfig?.maxLoops == 3)
        #expect(flatCfg.loopedConfig?.useBlockAttnRes == false)
        let roundTripped = try JSONDecoder().decode(PHOTONConfiguration.self, from: JSONEncoder().encode(flatCfg)).validated()
        #expect(roundTripped == flatCfg)

        let nestedData = Data((base + #","looped_config":{"loop_spec":{"max_loops":2,"adaln_rank":8}}}"#).utf8)
        let nestedCfg = try JSONDecoder().decode(PHOTONConfiguration.self, from: nestedData).validated()
        #expect(nestedCfg.loopedConfig?.maxLoops == 2)

        let fallbackData = Data((base + #","looped_trunk":{"max_loops":4,"early_exit_threshold":0.01}}"#).utf8)
        let fallbackCfg = try JSONDecoder().decode(PHOTONConfiguration.self, from: fallbackData).validated()
        #expect(fallbackCfg.loopedConfig?.maxLoops == 4)

        let invalidValidationPayloads = [
            #","looped_config":{"max_loops":0}}"#,
            #","looped_config":{"max_loops":5}}"#,
            #","looped_config":{"early_exit_threshold":-0.05}}"#,
            #","looped_config":{"adaln_rank":0}}"#,
            #","looped_config":{"adaln_rank":513}}"#,
            #","looped_config":{"adaln_rank":\#(Int.max)}}"#,
            #","looped_config":{"loop_spec":{"max_loops":0}}}"#,
            #","looped_trunk":{"max_loops":9}}"#,
        ]
        for suffix in invalidValidationPayloads {
            let data = Data((base + suffix).utf8)
            let decoded = try JSONDecoder().decode(PHOTONConfiguration.self, from: data)
            #expect(throws: BasaltError.self) {
                _ = try decoded.validated()
            }
            #expect(throws: BasaltError.self) {
                _ = try PHOTONModel(configurationData: data)
            }
        }

        let invalidJSONPayloads = [
            #","looped_config":{"max_loops":"four"}}"#,
            #","looped_config":"invalid"}"#,
            #","looped_config":{"loop_spec":null}}"#,
        ]
        for suffix in invalidJSONPayloads {
            let data = Data((base + suffix).utf8)
            #expect(throws: (any Error).self) {
                _ = try JSONDecoder().decode(PHOTONConfiguration.self, from: data)
            }
        }
        try verifyOversizedLoopedWrapperRejected()
    }
}

private extension PHOTONModelLoopedRuntime1354Tests {
    func verifyOversizedLoopedWrapperRejected() throws {
        let wideJSON = Data(#"{"model_type":"photon","vocab_size":32,"levels":2,"chunk_factors":[2,2],"conditioning_lengths":[2,2],"hidden_dim":65536,"intermediate_dim":65536,"num_layers":1,"num_heads":16,"num_kv_heads":4,"head_dim":4096}"#.utf8)
        let wideBase = try JSONDecoder().decode(PHOTONConfiguration.self, from: wideJSON)
        let oversizedWrapper = PHOTONLoopedConfiguration(
            base: wideBase,
            loopSpec: PHOTONLoopedSpec(maxLoops: 2, adalnRank: 512)
        )
        #expect(throws: BasaltError.self) {
            _ = try oversizedWrapper.validated()
        }
    }
    func cloneModel(
        from stock: PHOTONModel,
        loopSpec: PHOTONLoopedSpec?,
        mode: PHOTONDecodingMode? = nil
    ) -> PHOTONModel {
        var cfg = stock.configuration
        cfg.loopedConfig = loopSpec
        if let mode {
            cfg.decodingMode = mode
        }
        let candidate = withRandomState(MLXRandom.RandomState(seed: 1354)) {
            PHOTONModel(cfg)
        }
        candidate.update(parameters: stock.parameters())
        eval(candidate)
        return candidate
    }

    func activateLoopedAdaLN(_ model: PHOTONModel, seed: UInt64) {
        guard let upProj = model.loopedTrunk?.loopAdaLN.upProj else { return }
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            let weight = MLXRandom.normal(upProj.weight.shape) * 0.1
            let bias = MLXArray.zeros([upProj.weight.dim(0)], dtype: weight.dtype)
            upProj.update(parameters: ModuleParameters.unflattened(["weight": weight, "bias": bias]))
        }
        eval(model)
    }

    func runPrefillAndDecode(
        _ model: PHOTONModel,
        tokens: MLXArray,
        prefillCount: Int
    ) throws -> (logits: MLXArray, telemetry: PHOTONLoopRunTelemetry) {
        let cache = try model.newCache(parameters: nil)
        var parts: [MLXArray] = [model.forward(tokens[0..., ..<prefillCount], cache: cache, mode: .hierGen)]
        for pos in prefillCount ..< tokens.dim(1) {
            parts.append(model.forward(tokens[0..., pos ..< (pos + 1)], cache: cache, mode: .hierGen))
        }
        let allLogits = concatenated(parts, axis: 1)
        eval(allLogits)
        let fallback = PHOTONLoopRunTelemetry(stepsExecuted: 0, haltedEarly: false, stoppingResiduals: [], boundariesExecuted: 0)
        return (allLogits, model.lastLoopTelemetry ?? fallback)
    }

    func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        eval(a, b)
        return abs(a - b).max().item(Float.self)
    }
}
