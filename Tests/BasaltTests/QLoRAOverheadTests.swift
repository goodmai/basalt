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
        let directories = try await log.step("adapters") { try await AdapterServingRealModelTests.trained(engine, container: container, includeB: false) }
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
        let weights = try #require((adapter as? FastServedLoRAContainer)?.base ?? (adapter as? LoRAContainer))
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
            let factors = try AdapterServingRealModelTests.factorDigest(model)
            let digest = try #require(factors)
            log?.record("adapter", "factor_sha256 a \(digest)")
            let stock = try forward(model, steps: steps)
            try #require(BatchProbe.maxAbs(stock.logits, plain.logits) > 0)
            try pairs(model, stock: stock, plain: plain, steps: steps, log: log)
            if log == nil || AdapterServingRealModelTests.environment["BASALT_E2E_LORA_OPS"] == "1" {
                try ProjectionCosts.run(model, scale: weights.configuration.loraParameters.scale, log: log)
                try match(forward(model, steps: steps), stock)
            }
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

private enum ProjectionCosts {
    enum Arm: String, CaseIterable {
        case base, promoteInput, first, second, scaled, converted, joined, reuseScale, stock
    }

    struct Projection {
        let layer: QLoRALinear
        let a: MLXArray
        let b: MLXArray
        let x: MLXArray
        let promoted: DType
        let scale: Float
        let multiplier: MLXArray

        init(_ layer: QLoRALinear, scale: Float, inputType: DType? = nil) throws {
            let parameters = layer.parameters().flattened()
            let a = try #require(parameters.first { $0.0 == "lora_a" }?.1)
            let b = try #require(parameters.first { $0.0 == "lora_b" }?.1)
            let values = (0..<layer.shape.1).map { Float(($0 % 31) - 15) / 31 }
            let x = MLXArray(values).asType(inputType ?? layer.scales.dtype).reshaped(1, 1, -1)
            let hidden = matmul(x, a)
            let z = matmul(hidden, b)
            let scalar = scale.asMLXArray(dtype: z.dtype)
            eval(x, scalar)
            self.layer = layer
            self.a = a
            self.b = b
            self.x = x
            self.promoted = hidden.dtype
            self.scale = scale
            self.multiplier = scalar
        }

        func append(_ arm: Arm, to outputs: inout [MLXArray]) {
            let y = layer(x)
            if arm == .base || arm == .stock {
                outputs.append(y)
                return
            }
            if arm == .promoteInput {
                outputs.append(y)
                outputs.append(x.asType(promoted))
                return
            }
            let hidden = matmul(x, a)
            if arm == .first {
                outputs.append(y)
                outputs.append(hidden)
                return
            }
            let z = matmul(hidden, b)
            if arm == .second {
                outputs.append(y)
                outputs.append(z)
                return
            }
            let scaled = arm == .reuseScale ? multiplier * z : scale * z
            if arm == .scaled {
                outputs.append(y)
                outputs.append(scaled)
                return
            }
            let converted = scaled.asType(y.dtype)
            if arm == .converted {
                outputs.append(y)
                outputs.append(converted)
                return
            }
            outputs.append(y + converted)
        }

        func verifyLiveUpdate() throws {
            let saved = MLXArray(data: b.asData(access: .copy))
            let previous = contiguous(layer(x)).asData().data
            let changed = -saved
            eval(changed)
            defer { layer.update(parameters: ModuleParameters.unflattened(["lora_b": saved])) }
            try layer.update(
                parameters: ModuleParameters.unflattened(["lora_b": changed]), verify: [.noUnusedKeys, .shapeMismatch])
            try #require(contiguous(layer(x)).asData().data != previous)
            try verify()
        }

        func verify() throws {
            try #require(layer.loraEnabled && !layer.training)
            let stock = layer(x)
            eval(stock)
            try #require(isFinite(stock).all().item(Bool.self))
            let bytes = contiguous(stock).asData().data
            layer.loraEnabled = false
            defer { layer.loraEnabled = true }
            for arm in [Arm.joined, .reuseScale] {
                var outputs: [MLXArray] = []
                append(arm, to: &outputs)
                let actual = try #require(outputs.first)
                try #require(actual.shape == stock.shape && actual.dtype == stock.dtype)
                try #require(contiguous(actual).asData().data == bytes)
            }
        }
    }

    static func run(_ model: any LanguageModel, scale: Float, log: ModelRunLog?) throws {
        var items: [Projection] = []
        for (path, module) in model.namedModules().sorted(by: { $0.0 < $1.0 }) {
            guard let layer = module as? QLoRALinear else { continue }
            let item = try Projection(layer, scale: scale)
            try item.verify()
            if log == nil {
                try item.verifyLiveUpdate()
                try Projection(layer, scale: scale, inputType: .float16).verify()
                try Projection(layer, scale: scale, inputType: .float32).verify()
            }
            items.append(item)
            log?.record("projection", "\(path) x \(item.x.dtype) xa \(item.promoted) z \(item.multiplier.dtype)")
        }
        try #require(!items.isEmpty)
        guard let log else { return }
        let arms = Arm.allCases
        let steps = 32
        var deltas: [Double] = []
        for block in 0...8 {
            let order = block.isMultiple(of: 2) ? arms : Array(arms.reversed())
            var delta = 0.0
            for arm in order {
                try Task.checkCancellation()
                let micros = timed(arm, items: items, steps: steps)
                try #require(micros.isFinite && micros > 0)
                log.record("projections", "block \(block) warmup \(block == 0) arm \(arm.rawValue)"
                    + " layers \(items.count) repeats \(steps) us_per_sweep \(micros)"
                    + " active_bytes \(Memory.activeMemory) peak_bytes \(Memory.peakMemory)")
                if arm == .joined { delta += micros }
                if arm == .reuseScale { delta -= micros }
            }
            if block > 0 { deltas.append(delta) }
        }
        log.record("scale", "joined_minus_reuse_us \(deltas) median \(WeightSpectrum.median(deltas.sorted()))")
    }

    static func timed(_ arm: Arm, items: [Projection], steps: Int) -> Double {
        for item in items { item.layer.loraEnabled = arm == .stock }
        defer {
            for item in items { item.layer.loraEnabled = true }
        }
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(2 * items.count)
        Stream.defaultStream.synchronize()
        Memory.peakMemory = 0
        let start = ContinuousClock.now
        for _ in 0..<steps {
            outputs.removeAll(keepingCapacity: true)
            for item in items { item.append(arm, to: &outputs) }
            eval(outputs)
        }
        Stream.defaultStream.synchronize()
        return (ContinuousClock.now - start).inSeconds * 1e6 / Double(steps)
    }
}
