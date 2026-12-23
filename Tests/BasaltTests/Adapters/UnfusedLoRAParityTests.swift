import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Unfused LoRA fast-path parity, dtype fallback, cache isolation and error preservation (#1664)", .serialized, TrainingScratch())
struct UnfusedLoRAParityTests {
    @Test("Dense SpectralLoRALinear matches stock unfused math across float32, bfloat16, disabled toggle, and live dtype swap")
    func denseSpectralParity() throws {
        try withRandomState(MLXRandom.RandomState(seed: 17)) {
            let weight = MLXRandom.normal([64, 64], dtype: .float32) * Float(0.05)
            let baseF32 = Linear(weight: weight, bias: nil)
            let layerF32 = try SpectralLoRALinear(linear: baseF32, rank: 8, scale: 10.0, initMethod: .standard)
            let aF32 = MLXRandom.normal([64, 8], dtype: .float32) * Float(0.05)
            let bF32 = MLXRandom.normal([8, 64], dtype: .float32) * Float(0.05)
            try layerF32.update(
                parameters: ModuleParameters.unflattened(["lora_a": aF32, "lora_b": bF32]),
                verify: [.noUnusedKeys, .shapeMismatch]
            )
            let xF32 = MLXRandom.normal([1, 1, 64], dtype: .float32)
            let refBase = baseF32(xF32)
            let refOut = refBase + (MLXArray(Float(10.0)) * matmul(matmul(xF32, aF32), bF32)).asType(refBase.dtype)
            let actualF32 = layerF32(xF32)
            eval(refBase, refOut, actualF32)
            #expect(actualF32.dtype == refOut.dtype)
            #expect(BatchProbe.maxAbs(actualF32, refOut) == 0)

            layerF32.loraEnabled = false
            let disabledOut = layerF32(xF32)
            eval(disabledOut)
            #expect(BatchProbe.maxAbs(disabledOut, refBase) == 0)
            layerF32.loraEnabled = true

            let aF16 = aF32.asType(.float16)
            let bF16 = bF32.asType(.float16)
            try layerF32.update(
                parameters: ModuleParameters.unflattened(["lora_a": aF16, "lora_b": bF16]),
                verify: [.noUnusedKeys, .shapeMismatch]
            )
            let refF16 = refBase + (MLXArray(Float(10.0)) * matmul(matmul(xF32.asType(.float16), aF16), bF16)).asType(refBase.dtype)
            let actualF16 = layerF32(xF32)
            eval(refF16, actualF16)
            #expect(actualF16.dtype == .float32)
            #expect(BatchProbe.maxAbs(actualF16, refF16) < 1e-3)

            let baseBF16 = Linear(weight: weight.asType(.bfloat16), bias: nil)
            let layerBF16 = try SpectralLoRALinear(linear: baseBF16, rank: 8, scale: 10.0, initMethod: .standard)
            let aBF16 = aF32.asType(.bfloat16)
            let bBF16 = bF32.asType(.bfloat16)
            try layerBF16.update(
                parameters: ModuleParameters.unflattened(["lora_a": aBF16, "lora_b": bBF16]),
                verify: [.noUnusedKeys, .shapeMismatch]
            )
            let xBF16 = xF32.asType(.bfloat16)
            let refBaseBF16 = baseBF16(xBF16)
            let refBF16 = refBaseBF16 + (MLXArray(Float(10.0)) * matmul(matmul(xBF16, aBF16), bBF16)).asType(refBaseBF16.dtype)
            let actualBF16 = layerBF16(xBF16)
            eval(refBF16, actualBF16)
            #expect(actualBF16.dtype == .bfloat16)
            #expect(BatchProbe.maxAbs(actualBF16.asType(.float32), refBF16.asType(.float32)) < 2e-2)
        }
    }

    @Test("QuantizedSpectralLoRALinear matches stock unfused math on 4-bit affine decode inputs and restores base when disabled")
    func quantizedSpectralParity() throws {
        try withRandomState(MLXRandom.RandomState(seed: 29)) {
            let dense = Linear(weight: (MLXRandom.normal([64, 64], dtype: .float32) * Float(0.05)).asType(.bfloat16), bias: nil)
            let qBase = QuantizedLinear(dense, groupSize: 64, bits: 4, mode: .affine)
            let layer = try QuantizedSpectralLoRALinear(linear: qBase, rank: 8, scale: 10.0, initMethod: .standard)
            let a = (MLXRandom.normal([64, 8], dtype: .float32) * Float(0.05)).asType(.bfloat16)
            let b = (MLXRandom.normal([8, 64], dtype: .float32) * Float(0.05)).asType(.bfloat16)
            try layer.update(
                parameters: ModuleParameters.unflattened(["lora_a": a, "lora_b": b]),
                verify: [.noUnusedKeys, .shapeMismatch]
            )
            let xBF16 = (MLXRandom.normal([1, 1, 64], dtype: .float32) * Float(0.5)).asType(.bfloat16)
            let refBase = qBase(xBF16)
            let refOut = refBase + (MLXArray(Float(10.0)) * matmul(matmul(xBF16, a), b)).asType(refBase.dtype)
            let actualBF16 = layer(xBF16)
            eval(refBase, refOut, actualBF16)
            #expect(actualBF16.dtype == refOut.dtype)
            #expect(BatchProbe.maxAbs(actualBF16.asType(.float32), refOut.asType(.float32)) < 2e-2)

            let xF32 = xBF16.asType(.float32)
            let actualF32 = layer(xF32)
            eval(actualF32)
            #expect(actualF32.dtype == refOut.dtype)
            #expect(BatchProbe.maxAbs(actualF32.asType(.float32), refOut.asType(.float32)) < 2e-2)

            layer.loraEnabled = false
            let disabledOut = layer(xBF16)
            eval(disabledOut)
            #expect(BatchProbe.maxAbs(disabledOut.asType(.float32), refBase.asType(.float32)) == 0)
            layer.loraEnabled = true
        }
    }

    @Test("TinyModel quantized greedy decode with QuantizedSpectralLoRALinear preserves plain logits when disabled and exact token IDs when enabled")
    func tinyModelQuantizedSpectralDecodeParity() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
        MLXNN.quantize(model: model, groupSize: 64, bits: 4, mode: .affine)
        model.invalidateCompiledTraces()
        try model.prepare()
        let plain = try greedyTrace(model, steps: 6)

        _ = try SpectralLoRAApplicator.apply(
            to: model,
            rank: 8,
            scale: 4.0,
            initMethod: .standard,
            layers: [0, 1],
            targetSuffixes: ["self_attn.q_proj"]
        )
        for (_, module) in model.namedModules() {
            guard let layer = module as? QuantizedSpectralLoRALinear else { continue }
            let a = (MLXRandom.normal(layer.loraA.shape, dtype: .float32) * Float(0.05)).asType(layer.loraA.dtype)
            let b = (MLXRandom.normal(layer.loraB.shape, dtype: .float32) * Float(0.05)).asType(layer.loraB.dtype)
            try layer.update(
                parameters: ModuleParameters.unflattened(["lora_a": a, "lora_b": b]),
                verify: [.noUnusedKeys, .shapeMismatch]
            )
        }
        model.invalidateCompiledTraces()
        Memory.peakMemory = 0
        let adaptedFirst = try greedyTrace(model, steps: 6)
        let adaptedSecond = try greedyTrace(model, steps: 6)
        #expect(adaptedFirst.tokens == adaptedSecond.tokens)
        #expect(BatchProbe.maxAbs(adaptedFirst.logits, adaptedSecond.logits) == 0)
        #expect(BatchProbe.maxAbs(adaptedFirst.logits, plain.logits) > 0)
        #expect(Memory.peakMemory < 1 << 30)

        model.setLoRAEnabled(false)
        model.invalidateCompiledTraces()
        let disabled = try greedyTrace(model, steps: 6)
        #expect(disabled.tokens == plain.tokens)
        #expect(BatchProbe.maxAbs(disabled.logits, plain.logits) == 0)
    }
}

extension UnfusedLoRAParityTests {
    @Test("QALoRALinear, IRQLoRALinear and AdaLoRALinear fast paths match reference math and restore base when disabled")
    func siblingLoRALayersParity() throws {
        try withRandomState(MLXRandom.RandomState(seed: 41)) {
            let denseSquare = Linear(weight: MLXRandom.normal([64, 64], dtype: .float32) * Float(0.05), bias: nil)
            let denseRect = Linear(weight: MLXRandom.normal([128, 64], dtype: .float32) * Float(0.05), bias: nil)
            let x = MLXRandom.normal([1, 1, 64], dtype: .float32)

            let qa = try QALoRALinear(linear: denseSquare, rank: 8, groupSize: 32, scale: 6.0)
            let qaA = MLXRandom.normal(qa.loraA.shape, dtype: .float32) * Float(0.05)
            let qaB = MLXRandom.normal(qa.loraB.shape, dtype: .float32) * Float(0.05)
            try qa.update(parameters: ModuleParameters.unflattened(["lora_a": qaA, "lora_b": qaB]), verify: [.noUnusedKeys, .shapeMismatch])
            let qaRef = denseSquare(x) + QALoRAMath.forwardDelta(x: x, loraA: qaA, loraB: qaB, groupSize: 32, scale: 6.0)
            let qaActual = qa(x)
            eval(qaRef, qaActual)
            #expect(BatchProbe.maxAbs(qaActual, qaRef) == 0)
            qa.loraEnabled = false
            #expect(BatchProbe.maxAbs(qa(x), denseSquare(x)) == 0)

            let irqId = try IRQLoRALinear(linear: denseSquare, rank: 8, scale: 6.0, enableIRC: true)
            let irqA = MLXRandom.normal(irqId.loraA.shape, dtype: .float32) * Float(0.05)
            let irqB = MLXRandom.normal(irqId.loraB.shape, dtype: .float32) * Float(0.05)
            let irqG = MLXArray([Float(0.25)])
            try irqId.update(parameters: ModuleParameters.unflattened(["lora_a": irqA, "lora_b": irqB, "irc_gamma": irqG]), verify: [.noUnusedKeys, .shapeMismatch])
            let irqIdRef = denseSquare(x) + MLXArray(Float(6.0)) * matmul(matmul(x, irqA), irqB) + irqG * x
            let irqIdActual = irqId(x)
            eval(irqIdRef, irqIdActual)
            #expect(BatchProbe.maxAbs(irqIdActual, irqIdRef) <= 1e-6)

            let irqUp = try IRQLoRALinear(linear: denseRect, rank: 8, scale: 6.0, enableIRC: true)
            let upA = MLXRandom.normal(irqUp.loraA.shape, dtype: .float32) * Float(0.05)
            let upB = MLXRandom.normal(irqUp.loraB.shape, dtype: .float32) * Float(0.05)
            try irqUp.update(parameters: ModuleParameters.unflattened(["lora_a": upA, "lora_b": upB, "irc_gamma": irqG]), verify: [.noUnusedKeys, .shapeMismatch])
            let irqUpRef = denseRect(x) + MLXArray(Float(6.0)) * matmul(matmul(x, upA), upB) + irqG * IRQLoRAMath.elasticPool(x, inputDim: 64, outputDim: 128)
            let irqUpActual = irqUp(x)
            eval(irqUpRef, irqUpActual)
            #expect(BatchProbe.maxAbs(irqUpActual, irqUpRef) <= 1e-6)

            let qSquare = QuantizedLinear(denseSquare, groupSize: 64, bits: 4, mode: .affine)
            let qAda = try QuantizedAdaLoRALinear(linear: qSquare, rank: 8, scale: 4.0, skipRandomInit: true)
            let adaA = MLXRandom.normal(qAda.loraA.shape, dtype: .float32) * Float(0.05)
            let adaB = MLXRandom.normal(qAda.loraB.shape, dtype: .float32) * Float(0.05)
            let adaE = MLXRandom.normal(qAda.loraE.shape, dtype: .float32) * Float(0.1)
            try qAda.update(parameters: ModuleParameters.unflattened(["lora_a": adaA, "lora_b": adaB, "lora_e": adaE]), verify: [.noUnusedKeys, .shapeMismatch])
            let adaRefBase = qSquare(x)
            let adaRef = adaRefBase + (qAda.effectiveAdapterScale * AdaLoRAMath.forward(x, loraA: adaA, loraB: adaB, loraE: adaE, rankMask: qAda.rankMask)).asType(adaRefBase.dtype)
            let adaActual = qAda(x)
            eval(adaRef, adaActual)
            #expect(BatchProbe.maxAbs(adaActual, adaRef) == 0)
            qAda.loraEnabled = false
            #expect(BatchProbe.maxAbs(qAda(x), adaRefBase) == 0)
        }
    }

    @Test("Switching adapters isolates prompt caches and incompatible adapters are refused without disturbing active state")
    func cacheIsolationAndIncompatibleRefusal() async throws {
        let engine = try await TinyModel.engine(.qwen3, promptCacheBytes: 1 << 20)
        let dirA = try LabGateTests.adapterDirectory(rank: 8, storedRank: 8, seed: 101)
        let dirB = try LabGateTests.adapterDirectory(rank: 8, storedRank: 8, seed: 202)
        let badDir = try LabGateTests.adapterDirectory(rank: 8, storedRank: 4, seed: 303)
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())

        let refusal = await #expect(throws: BasaltError.self) {
            try await engine.loadAdapters(["bad": badDir])
        }
        #expect(refusal?.localizedDescription.isEmpty == false)
        #expect(await engine.adapterNames.isEmpty)

        try await orchestrator.loadAdapters(["a": dirA, "b": dirB])
        let prompt = "Shared cache isolation check prompt."
        let firstA = try await orchestrator.generate(request: greedy(prompt, key: "iso", maxTokens: 6).withAdapter("a"))
        let firstB = try await orchestrator.generate(request: greedy(prompt, key: "iso", maxTokens: 6).withAdapter("b"))
        let plain = try await orchestrator.generate(request: greedy(prompt, key: "iso", maxTokens: 6))
        #expect(firstB.cachedPromptTokens == 0)
        #expect(plain.cachedPromptTokens == 0)
        #expect(firstA.generatedText != firstB.generatedText || firstA.generatedText != plain.generatedText)
        let replayPlain = try await orchestrator.generate(request: greedy(prompt, key: nil, maxTokens: 6))
        #expect(replayPlain.generatedText == plain.generatedText)
    }

    private func greedyTrace(_ model: any LanguageModel, steps: Int) throws -> (tokens: [Int32], logits: MLXArray) {
        let cache = try model.newCache(parameters: nil)
        var current = MLXArray([Int32(1), 5, 9, 13]).reshaped(1, -1)
        var rows: [MLXArray] = []
        var ids: [Int32] = []
        var state: LMOutput.State?
        for _ in 0 ..< steps {
            let output = model(LMInput.Text(tokens: current), cache: cache, state: state)
            state = output.state
            let last = output.logits[0, -1]
            let next = argMax(last, axis: -1)
            eval([last, next] + cache.flatMap { $0.innerState() })
            let id = next.item(Int32.self)
            rows.append(last)
            ids.append(id)
            current = MLXArray([id]).reshaped(1, 1)
        }
        return (ids, stacked(rows).asType(.float32))
    }
}
