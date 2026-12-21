import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("The cost of the unfused rank-eight branch on resident QLoRA layers (#1664)", .serialized, TrainingScratch())
struct QLoRAOverheadTests {
    private struct Pass {
        let logits: MLXArray
        let prefillSeconds: Double
        let decodeSeconds: Double
    }

    @Test("Disabling QLoRA restores plain logits and re-enabling it restores the stock adapter at every step")
    func toggleParity() throws {
        let model = try TinyModel.make(.qwen3)
        model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
        MLXNN.quantize(model: model, groupSize: 64, bits: 4, mode: .affine)
        model.invalidateCompiledTraces()
        try model.prepare()
        let directory = try LabGateTests.adapterDirectory(rank: 8, storedRank: 8, seed: 1, dropout: 0.5)
        try Self.exercise(model, directory: directory, steps: 2, log: nil)
    }

    @Test("Paired fixed-input forwards isolate the rank-eight branch from switching and generation",
          .enabled(if: AdapterServingRealModelTests.modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_LORA_MODEL_PATH"))
    func pairedForwards() async throws {
        let path = try #require(AdapterServingRealModelTests.modelPath)
        let log = try await ModelRunLog("qlora-overhead", modelPath: path)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 0))
        defer { await withTaskCancellationShield { await engine.unload() } }
        try await log.step("load") { try await engine.load(modelPath: path) }
        let container = try #require(await engine.container)
        let supported = await container.perform { $0.model is Qwen3Model || $0.model is LFM2Model }
        try #require(supported && Device.defaultDevice() == .gpu)
        let directories = try await log.step("adapters") { try await AdapterServingRealModelTests.trained(container) }
        let directory = try #require(directories["a"])
        try await log.step("paired") {
            try await container.performEvaluating(nonSendable: ()) { context, _ in
                try withError { try Self.exercise(context.model, directory: directory, steps: 64, log: log) }
            }
        }
    }

    private static func exercise(_ model: any LanguageModel, directory: URL, steps: Int, log: ModelRunLog?) throws {
        eval(model)
        let plain = try forward(model, steps: steps)
        let adapter = try MLXInferenceEngine.loadServedAdapter(
            at: directory, into: model, refused: MLXInferenceEngine.adapterRefusal("a")
        )
        try #require(model.namedModules().allSatisfy { !$0.1.training })
        let weights = try #require(adapter as? LoRAContainer)
        try #require(weights.configuration.fineTuneType == .lora && weights.configuration.loraParameters.rank == 8)
        try MLXInferenceEngine.swapAdapter(nil, for: weights, in: model)
        do {
            defer {
                try? MLXInferenceEngine.swapAdapter(weights, for: nil, in: model)
            }
            let trainingCount = model.namedModules().filter { $0.1 is QLoRALinear && $0.1.training }.count
            log?.record("mode", "training before eval \(trainingCount) dropout \(weights.configuration.loraParameters.dropout)")
            try #require(trainingCount == 0)
            try checkLayers(model, weights: weights, log: log)
            let stock = try forward(model, steps: steps)
            try #require(BatchProbe.maxAbs(stock.logits, plain.logits) > 0)
            try pairs(model, stock: stock, plain: plain, steps: steps, log: log)
        }
        try #require(MLXInferenceEngine.loraModules(of: model).isEmpty)
        try #require(model.namedModules().allSatisfy { !$0.1.training })
        try match(forward(model, steps: steps), plain)
        log?.record("restored", "plain logits and greedy IDs match after unloading")
    }

    private static func checkLayers(_ model: any LanguageModel, weights: LoRAContainer, log: ModelRunLog?) throws {
        var count = 0
        for (path, module) in model.namedModules() where module is LoRALayer {
            let layer = try #require(module as? QLoRALinear)
            try #require(layer.loraEnabled && !layer.training && layer.mode == .affine && layer.bits == 4)
            let factors = layer.parameters().flattened()
            let a = try #require(factors.first { $0.0 == "lora_a" }?.1)
            let b = try #require(factors.first { $0.0 == "lora_b" }?.1)
            try #require(a.shape == [layer.shape.1, 8] && b.shape == [8, layer.shape.0])
            log?.record(path, "base \(layer.scales.dtype) group \(layer.groupSize) A \(a.shape) \(a.dtype) B \(b.shape) \(b.dtype)")
            count += 1
        }
        try #require(count > 0 && weights.parameters.flattened().count == 2 * count)
        eval(model)
        log?.record("attached", "QLoRALinear \(count) rank 8 scale \(weights.configuration.loraParameters.scale)")
    }

    private static func forward(_ model: any LanguageModel, steps: Int) throws -> Pass {
        let cache = try model.newCache(parameters: nil)
        let prompt = MLXArray((1...32).map(Int32.init)).reshaped(1, -1)
        let inputs = (0..<steps).map { MLXArray([Int32(33 + $0)]).reshaped(1, 1) }
        var rows: [MLXArray] = []
        rows.reserveCapacity(steps + 1)
        eval([prompt] + inputs)
        Stream.defaultStream.synchronize()
        let start = ContinuousClock.now
        var output = model(LMInput.Text(tokens: prompt), cache: cache, state: nil)
        let prefill = output.logits[0, -1]
        eval([prefill] + cache.flatMap { $0.innerState() })
        rows.append(prefill)
        let split = ContinuousClock.now
        for input in inputs {
            output = model(LMInput.Text(tokens: input), cache: cache, state: output.state)
            let step = output.logits[0, -1]
            eval([step] + cache.flatMap { $0.innerState() })
            rows.append(step)
        }
        Stream.defaultStream.synchronize()
        let end = ContinuousClock.now
        let logits = stacked(rows).asType(.float32)
        try #require(isFinite(logits).all().item(Bool.self))
        return Pass(
            logits: logits, prefillSeconds: (split - start).inSeconds,
            decodeSeconds: (end - split).inSeconds
        )
    }

    private static func match(_ actual: Pass, _ expected: Pass) throws {
        try #require(actual.logits.shape == expected.logits.shape)
        try #require(BatchProbe.maxAbs(actual.logits, expected.logits) == 0)
        let ids = argMax(actual.logits, axis: -1).asArray(Int32.self)
        try #require(ids == argMax(expected.logits, axis: -1).asArray(Int32.self))
    }

    private static func pairs(
        _ model: any LanguageModel, stock: Pass, plain: Pass, steps: Int, log: ModelRunLog?
    ) throws {
        defer {
            model.setLoRAEnabled(true)
            model.invalidateCompiledTraces()
        }
        var deltas: [Double] = []
        for pair in 0...(log == nil ? 0 : 6) {
            var delta = 0.0
            for enabled in (pair.isMultiple(of: 2) ? [false, true] : [true, false]) {
                try Task.checkCancellation()
                model.setLoRAEnabled(enabled)
                model.invalidateCompiledTraces()
                if log != nil {
                    Memory.clearCache()
                    Memory.peakMemory = 0
                }
                let result = try forward(model, steps: steps)
                try #require(result.prefillSeconds > 0 && result.decodeSeconds > 0)
                let micros = result.decodeSeconds * 1e6 / Double(steps)
                log?.record("pair \(pair)", "warmup \(pair == 0) enabled \(enabled) prefill32_s \(result.prefillSeconds)"
                    + " forced_steps \(steps) decode_us_per_step \(micros)"
                    + " active_bytes \(Memory.activeMemory) arm_peak_bytes \(Memory.peakMemory)")
                try match(result, enabled ? stock : plain)
                delta += enabled ? micros : -micros
            }
            if pair > 0 { deltas.append(delta) }
        }
        if let log {
            log.record("on_minus_off", "paired_us_per_step \(deltas) median \(WeightSpectrum.median(deltas.sorted()))")
        }
    }
}
