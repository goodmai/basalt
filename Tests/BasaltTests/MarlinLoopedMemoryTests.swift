import Foundation
import Hummingbird
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import NIOCore
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("MarlinLoopedMemoryTests", .serialized)
struct MarlinLoopedMemoryTests {
    @Test("MarlinLoopedMemoryConfig validation rejects invalid loops, temperature, topK, slots, bosCount, and thinking budget")
    func configValidationFailsClosed() {
        let invalidConfigs: [MarlinLoopedMemoryConfig] = [
            MarlinLoopedMemoryConfig(loops: 0),
            MarlinLoopedMemoryConfig(loops: -1),
            MarlinLoopedMemoryConfig(loops: 17),
            MarlinLoopedMemoryConfig(loops: 99),
            MarlinLoopedMemoryConfig(loops: 2, virtualSlots: 0),
            MarlinLoopedMemoryConfig(loops: 2, virtualSlots: 513),
            MarlinLoopedMemoryConfig(loops: 2, topK: 0),
            MarlinLoopedMemoryConfig(loops: 2, topK: -4),
            MarlinLoopedMemoryConfig(loops: 2, temperature: 0),
            MarlinLoopedMemoryConfig(loops: 2, temperature: -0.5),
            MarlinLoopedMemoryConfig(loops: 2, temperature: .nan),
            MarlinLoopedMemoryConfig(loops: 2, temperature: .infinity),
            MarlinLoopedMemoryConfig(loops: 2, bosCount: -1),
            MarlinLoopedMemoryConfig(loops: 2).withBoundedThinkingBudget(-1),
        ]
        for config in invalidConfigs {
            #expect(throws: BasaltError.self) {
                _ = try config.validated()
            }
        }
    }

    @Test("MarlinLoopedMemoryConfig boundary values, Codable round-trip, and MarlinModelPreset metadata match upstream Marlin-4B contract")
    func configBoundariesAndPresets() throws {
        let low = try MarlinLoopedMemoryConfig(
            loops: 1, virtualSlots: 1, topK: 1, temperature: 0.01, matchEmbeddingRMS: false, bosCount: 0
        ).withBoundedThinkingBudget(0).validated()
        #expect(!low.isActive)
        #expect(low.cacheTag == "marlin:k1")

        let high = try MarlinLoopedMemoryConfig(
            loops: 16, virtualSlots: 512, topK: 128, temperature: 1.0, matchEmbeddingRMS: true, bosCount: 2
        ).withBoundedThinkingBudget(512).validated()
        #expect(high.isActive)
        let encoded = try JSONEncoder().encode(high)
        let decoded = try JSONDecoder().decode(MarlinLoopedMemoryConfig.self, from: encoded)
        #expect(decoded == high)

        let minimal = try JSONDecoder().decode(MarlinLoopedMemoryConfig.self, from: Data(#"{"loops": 4}"#.utf8))
        #expect(minimal.loops == 4)
        #expect(minimal.virtualSlots == 8)
        #expect(minimal.topK == 128)
        #expect(minimal.temperature == 1.0)
        #expect(minimal.matchEmbeddingRMS)
        #expect(minimal.boundedThinkingBudget == 512)

        #expect(MarlinModelPreset.marlin4B.repoID == "SimeronAI/Marlin-4B")
        #expect(MarlinModelPreset.marlin9B.repoID == "SimeronAI/Marlin-9B")
        #expect(MarlinModelPreset.marlin4BDory.repoID == "SimeronAI/Marlin-4B-Dory")
        #expect(MarlinModelPreset.marlin4B.modelType == "qwen3_5_text")
        #expect(MarlinModelPreset.marlin4B.architecture == "Qwen3_5ForCausalLM")
        #expect(MarlinModelPreset.marlin4B.hiddenSize == 2560)
        #expect(MarlinModelPreset.marlin4B.numHiddenLayers == 32)
        #expect(MarlinModelPreset.marlin4B.linearAttentionLayers == 24)
        #expect(MarlinModelPreset.marlin4B.fullAttentionLayers == 8)
        #expect(MarlinModelPreset.marlin4B.vocabSize == 248_320)
        #expect(MarlinModelPreset.marlin4B.maxPositionEmbeddings == 262_144)
        #expect(MarlinModelPreset.marlin4B.mtpNumHiddenLayers == 1)
        #expect(MarlinModelPreset.marlin4B.tieWordEmbeddings)
        #expect(MarlinModelPreset.marlin4B.eosTokenID == 248_044)
        #expect(MarlinModelPreset.marlin4B.boundedThinkingBudget == 512)
        #expect(MarlinModelPreset.marlin4B.systemPrompt == "Think concisely and directly inside <think>. Give a clear final answer.")
        #expect(MarlinModelPreset.detect(modelID: "SimeronAI/Marlin-4B") == .marlin4B)
        #expect(MarlinModelPreset.detect(modelID: "SimeronAI/Marlin-9B") == .marlin9B)
        #expect(MarlinModelPreset.detect(modelID: "SimeronAI/Marlin-4B-Dory") == .marlin4BDory)
        #expect(MarlinModelPreset.detect(modelID: "mlx-community/Qwen3.5-4B-4bit") == nil)
    }

    @Test("CLI flags and REST parsing wire --marlin-* options and fail closed on out-of-range values")
    func cliAndRestWiringValidation() throws {
        let serve = try ServeCommand.parse([
            "--marlin-loops", "4",
            "--marlin-slots", "12",
            "--marlin-topk", "64",
            "--marlin-tau", "0.75",
            "--marlin-thinking-budget", "512",
        ])
        let cfg = try #require(try serve.marlin.resolvedConfig())
        #expect(cfg.loops == 4)
        #expect(cfg.virtualSlots == 12)
        #expect(cfg.topK == 64)
        #expect(abs(cfg.temperature - 0.75) < 1e-6)
        #expect(cfg.boundedThinkingBudget == 512)

        let chat = try ChatCommand.parse(["--marlin-loops", "2", "--marlin-slots", "4"])
        #expect(try chat.marlin.resolvedConfig()?.loops == 2)

        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--marlin-loops", "0"]) }
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--marlin-loops", "17"]) }
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--marlin-slots", "0"]) }
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--marlin-topk", "0"]) }
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--marlin-tau", "0"]) }
        #expect(throws: (any Error).self) { _ = try ChatCommand.parse(["--marlin-thinking-budget", "-1"]) }

        var req = GenerationRequest(prompt: "Solve 2 + 2")
        req.marlinMemory = MarlinLoopedMemoryConfig(loops: 0)
        #expect(throws: BasaltError.self) { _ = try req.validated() }

        let pipeline = ChatPipeline(
            orchestrator: ModelOrchestratorActor(engine: MockInferenceEngine()),
            label: "marlin-test",
            source: "rest",
            endpoint: "/v1/chat/completions",
            zeroCopyBody: false,
            reject: { status, message in Response(status: status, body: ResponseBody(byteBuffer: ByteBuffer(string: message))) }
        )
        let flatBody = ByteBuffer(string: #"{"marlin_loops": 3, "marlin_slots": 6, "marlin_topk": 32, "marlin_tau": 0.8, "marlin_thinking_budget": 256}"#)
        let parsedFlat = try #require(try pipeline.parseMarlinMemory(in: flatBody))
        #expect(parsedFlat.loops == 3)
        #expect(parsedFlat.virtualSlots == 6)
        #expect(parsedFlat.topK == 32)
        #expect(abs(parsedFlat.temperature - 0.8) < 1e-6)
        #expect(parsedFlat.boundedThinkingBudget == 256)

        try checkIntegerInputs(pipeline)
    }

    private func checkIntegerInputs(_ pipeline: ChatPipeline) throws {
        let valid = ByteBuffer(string: #"{"marlin_memory":{"loops":2},"marlin_loops":3.0,"marlin_topk":32,"marlin_slots":4e0}"#)
        let options = try #require(try pipeline.parseMarlinMemory(in: valid))
        #expect(options.loops == 3 && options.topK == 32 && options.virtualSlots == 4)

        for field in [
            #""marlin_loops":99"#,
            #""marlin_loops":18446744073709551618"#,
            #""marlin_slots":true"#,
            #""marlin_topk":1e25"#,
            #""marlin_thinking_budget":18446744073709551617"#,
            #""marlin_loops":2.000000000000000001"#,
            #""marlin_memory":{"loops":2.000000000000000001}"#,
            #""marlin_memory":{"bos_count":1.5}"#,
        ] {
            let body = ByteBuffer(string: "{\(field)}")
            let error = try #require(throws: ChatPipeline.Rejection.self) {
                _ = try pipeline.parseMarlinMemory(in: body)
            }
            #expect(error.response.status == .badRequest)
        }
    }
}

extension MarlinLoopedMemoryTests {
    private static func makeMatrix(rows: Int, cols: Int, seedOffset: Float) -> [[Float]] {
        (0 ..< rows).map { r in
            (0 ..< cols).map { c in
                sin(Float(r * cols + c + 1) * 0.37 + seedOffset) * 0.8 + cos(Float(r + 2 * c) * 0.19) * 0.2
            }
        }
    }

    private static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        precondition(lhs.count == rhs.count)
        var worst: Float = 0
        for (a, b) in zip(lhs, rhs) {
            worst = max(worst, abs(a - b))
        }
        return worst
    }

    @Test("softDecodeTopK matches CPU reference within 1e-5 for tied, untied, RMS-matched, un-matched, and full-vocab modes (#228)")
    func softDecodeTopKParity() throws {
        let vocab = 16
        let dim = 8
        let embedRows = Self.makeMatrix(rows: vocab, cols: dim, seedOffset: 0.1)
        let untiedOutRows = Self.makeMatrix(rows: vocab, cols: dim, seedOffset: 1.7)
        let hiddenRow: [Float] = (0 ..< dim).map { Float($0 + 1) * 0.25 - 0.9 }
        let embedMLX = MLXArray(embedRows.flatMap { $0 }, [vocab, dim])
        let untiedMLX = MLXArray(untiedOutRows.flatMap { $0 }, [vocab, dim])
        let hiddenMLX = MLXArray(hiddenRow, [1, 1, dim])

        let cases: [(tied: Bool, topK: Int, tau: Float, rms: Bool)] = [
            (true, 4, 1.0, true),
            (true, 4, 0.5, false),
            (false, 6, 1.3, true),
            (false, 6, 1.0, false),
            (true, 1, 1.0, true),
            (false, 32, 0.9, true),
        ]
        for testCase in cases {
            let options = MarlinSoftDecodeOptions(
                topK: testCase.topK,
                temperature: testCase.tau,
                matchEmbeddingRMS: testCase.rms
            )
            let outRows = testCase.tied ? embedRows : untiedOutRows
            let outMLX = testCase.tied ? embedMLX : untiedMLX
            let cpu = try MarlinModelPreset.cpuSoftDecodeTopK(
                hidden: hiddenRow,
                outputWeights: outRows,
                inputEmbeddings: embedRows,
                options: options
            )
            let gpu = try MarlinManifoldProjection.softDecodeTopK(
                hidden: hiddenMLX,
                outputWeight: outMLX,
                inputEmbeddings: embedMLX,
                options: options
            )
            eval(gpu)
            #expect(gpu.shape == [1, 1, dim])
            let gpuFlat = gpu.asType(.float32).reshaped(-1).asArray(Float.self)
            #expect(Self.maxAbsDiff(cpu, gpuFlat) < 1e-5)
        }
    }

    @Test("softDecodeTopK handles zero vectors safely without NaN or Inf and supports QuantizedEmbedding")
    func softDecodeTopKZeroSafeAndQuantized() throws {
        let vocab = 12
        let dim = 32
        let zeroEmb = MLXArray.zeros([vocab, dim], dtype: .float32)
        let zeroHidden = MLXArray.zeros([1, 2, dim], dtype: .float32)
        let options = MarlinSoftDecodeOptions(topK: 4, temperature: 1.0, matchEmbeddingRMS: true)
        let gpuZero = try MarlinManifoldProjection.softDecodeTopK(
            hidden: zeroHidden,
            outputWeight: zeroEmb,
            inputEmbeddings: zeroEmb,
            options: options
        )
        eval(gpuZero)
        let flatZero = gpuZero.reshaped(-1).asArray(Float.self)
        #expect(flatZero.allSatisfy { $0.isFinite && abs($0) < 1e-6 })

        let cpuZero = try MarlinModelPreset.cpuSoftDecodeTopK(
            hidden: [Float](repeating: 0, count: dim),
            outputWeights: Array(repeating: [Float](repeating: 0, count: dim), count: vocab),
            inputEmbeddings: Array(repeating: [Float](repeating: 0, count: dim), count: vocab),
            options: options
        )
        #expect(Self.maxAbsDiff(cpuZero, Array(flatZero.prefix(dim))) < 1e-6)

        let weightRows = Self.makeMatrix(rows: vocab, cols: dim, seedOffset: 0.4)
        let denseEmbed = Embedding(weight: MLXArray(weightRows.flatMap { $0 }, [vocab, dim]))
        let qEmbed = QuantizedEmbedding(denseEmbed, groupSize: 32, bits: 4, mode: .affine)
        let logits = MLXArray((0 ..< vocab).map { Float($0) * 0.3 - 1.5 }, [1, 1, vocab])
        let qOut = try MarlinManifoldProjection.softDecodeTopK(
            logits: logits,
            embedding: qEmbed,
            targetDType: .float32,
            options: options
        )
        eval(qOut)
        #expect(qOut.shape == [1, 1, dim])
        let qValues = qOut.reshaped(-1).asArray(Float.self)
        #expect(qValues.allSatisfy { $0.isFinite })
        let outRMS = (qValues.reduce(0.0) { $0 + $1 * $1 } / Float(dim)).squareRoot()
        let refRMS = MarlinManifoldProjection.referenceEmbeddingRMS(embedding: qEmbed)
        eval(refRMS)
        #expect(abs(outRMS - refRMS.item(Float.self)) < 1e-4)
    }
}

extension MarlinLoopedMemoryTests {
    private static func verifyPrefixParity(maskRows: [[Int]], leftPadding: Bool, bosCount: Int = 1) throws {
        let dim = 4
        let prompts = [Self.makeMatrix(rows: 5, cols: dim, seedOffset: 0.2), Self.makeMatrix(rows: 5, cols: dim, seedOffset: 2.3)]
        let slots = [Self.makeMatrix(rows: 2, cols: dim, seedOffset: 4.1), Self.makeMatrix(rows: 2, cols: dim, seedOffset: 5.9)]
        let nextSlots = [Self.makeMatrix(rows: 2, cols: dim, seedOffset: 7.4), Self.makeMatrix(rows: 2, cols: dim, seedOffset: 8.8)]

        let promptMLX = MLXArray(prompts.flatMap { $0.flatMap { $0 } }, [2, 5, dim])
        let slotsMLX = MLXArray(slots.flatMap { $0.flatMap { $0 } }, [2, 2, dim])
        let nextSlotsMLX = MLXArray(nextSlots.flatMap { $0.flatMap { $0 } }, [2, 2, dim])
        let maskMLX = MLXArray(maskRows.flatMap { $0.map(Int32.init) }, [2, 5])

        let injected = try MarlinVirtualPrefixMemory.injectVirtualPrefix(
            promptEmbeds: promptMLX, memorySlots: slotsMLX, bosCount: bosCount, attentionMask: maskMLX, leftPadding: leftPadding
        )
        let overwritten = try MarlinVirtualPrefixMemory.overwriteRegisterSlots(
            currentPrefix: injected.embeddings, newSlots: nextSlotsMLX, bosCount: bosCount, attentionMask: injected.attentionMask, leftPadding: leftPadding
        )
        eval(injected.embeddings, overwritten)
        #expect(injected.embeddings.shape == [2, 7, dim])
        #expect(overwritten.shape == [2, 7, dim])

        for b in 0 ..< 2 {
            let cpuInj = try MarlinModelPreset.cpuInjectVirtualPrefix(
                promptEmbeds: prompts[b], memorySlots: slots[b], bosCount: bosCount, attentionMask: maskRows[b], leftPadding: leftPadding
            )
            let cpuOver = try MarlinModelPreset.cpuOverwriteRegisterSlots(
                currentPrefix: cpuInj.embeddings, newSlots: nextSlots[b], bosCount: bosCount, attentionMask: cpuInj.attentionMask, leftPadding: leftPadding
            )
            let gpuInj = injected.embeddings[b].reshaped(-1).asArray(Float.self)
            let gpuOver = overwritten[b].reshaped(-1).asArray(Float.self)
            #expect(Self.maxAbsDiff(cpuInj.embeddings.flatMap { $0 }, gpuInj) < 1e-6)
            #expect(Self.maxAbsDiff(cpuOver.flatMap { $0 }, gpuOver) < 1e-6)
            let gpuMask = try #require(injected.attentionMask)[b].asArray(Int32.self).map(Int.init)
            #expect(gpuMask == cpuInj.attentionMask)
        }
    }

    @Test("injectVirtualPrefix and overwriteRegisterSlots match CPU reference for right padding (#228)")
    func rightPaddedVirtualPrefixParity() throws {
        try Self.verifyPrefixParity(maskRows: [[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], leftPadding: false)
    }

    @Test("Left padding matches CPU for bounded and oversized BOS counts (#228)", arguments: [0, 1, Int.max])
    func leftPaddedVirtualPrefixParity(bosCount: Int) throws {
        try Self.verifyPrefixParity(maskRows: [[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]], leftPadding: true, bosCount: bosCount)
    }

    @Test("Register overwrite rejects BOS counts larger than the available prefix", arguments: [1, Int.max])
    func overwriteRegisterSlotsFailsClosed(bosCount: Int) {
        let prefix = MLXArray.zeros([1, 2, 4], dtype: .float32)
        let slots = MLXArray.ones([1, 2, 4], dtype: .float32)
        #expect(throws: BasaltError.self) {
            _ = try MarlinVirtualPrefixMemory.overwriteRegisterSlots(currentPrefix: prefix, newSlots: slots, bosCount: bosCount)
        }
    }

    @Test("Register overwrite validates mask length on both padding paths", arguments: [false, true])
    func overwriteRejectsInvalidMask(leftPadding: Bool) {
        let prefix = MLXArray.zeros([1, 3, 4], dtype: .float32)
        let slots = MLXArray.ones([1, 2, 4], dtype: .float32)
        let mask = MLXArray.ones([1, 2], dtype: .int32)
        #expect(throws: BasaltError.self) {
            _ = try MarlinVirtualPrefixMemory.overwriteRegisterSlots(
                currentPrefix: prefix, newSlots: slots, attentionMask: mask, leftPadding: leftPadding
            )
        }
    }

    @Test("CPU virtual prefix bounds a large BOS count before adding padding or slots")
    func cpuPrefixBoundary() throws {
        let injected = try MarlinModelPreset.cpuInjectVirtualPrefix(
            promptEmbeds: [[0], [1]], memorySlots: [[2]], bosCount: Int.max, attentionMask: [0, 1], leftPadding: true
        )
        #expect(injected.embeddings == [[0], [1], [2]])
        #expect(injected.attentionMask == [0, 1, 1])
        let updated = try MarlinModelPreset.cpuOverwriteRegisterSlots(
            currentPrefix: injected.embeddings, newSlots: [[3]], bosCount: Int.max,
            attentionMask: injected.attentionMask, leftPadding: true
        )
        #expect(updated == [[0], [1], [3]])
        #expect(throws: BasaltError.self) {
            _ = try MarlinModelPreset.cpuOverwriteRegisterSlots(currentPrefix: updated, newSlots: [[4]], bosCount: Int.max)
        }
    }
}

extension MarlinLoopedMemoryTests {
    private static func verifyModelLoopedPrefillAndDecode(_ family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let promptIds: [Int32] = [3, 17, 42, 9, 25, 11]
        let tokens = MLXArray(promptIds, [1, promptIds.count])

        let stockCache = try model.newCache(parameters: nil)
        let stockOut = model(LMInput.Text(tokens: tokens), cache: stockCache, state: nil)
        eval(stockOut.logits)

        let k1 = try MarlinLoopedPrefillRunner.prefill(
            model: model,
            tokens: tokens,
            config: MarlinLoopedMemoryConfig(loops: 1, virtualSlots: 4, topK: 16)
        )
        #expect(k1.telemetry.stockBypass)
        #expect(k1.telemetry.loopsExecuted == 1)
        #expect(k1.telemetry.effectivePrefixLength == promptIds.count)
        let stockFlat = stockOut.logits.asType(.float32).reshaped(-1).asArray(Float.self)
        let k1Flat = k1.logits.asType(.float32).reshaped(-1).asArray(Float.self)
        #expect(Self.maxAbsDiff(stockFlat, k1Flat) < 1e-5)

        for loops in [2, 4] {
            let slots = 4
            let looped = try MarlinLoopedPrefillRunner.prefill(
                model: model,
                tokens: tokens,
                config: MarlinLoopedMemoryConfig(loops: loops, virtualSlots: slots, topK: 16, temperature: 1.0, matchEmbeddingRMS: true, bosCount: 1)
            )
            #expect(!looped.telemetry.stockBypass)
            #expect(looped.telemetry.loopsExecuted == loops)
            #expect(looped.telemetry.virtualSlots == slots)
            #expect(looped.telemetry.effectivePrefixLength == promptIds.count + slots)
            #expect(looped.logits.shape[0] == 1)
            #expect(looped.logits.shape[1] == promptIds.count + slots)
            #expect(looped.telemetry.lastSlotRMS.map { $0.isFinite && $0 > 0 } == true)

            let vocabSize = looped.logits.dim(-1)
            var nextToken = argMax(looped.logits[0..., -1, 0...], axis: -1)
            eval(nextToken)
            for _ in 0 ..< 3 {
                let tokenId = nextToken.item(Int.self)
                #expect((0 ..< vocabSize).contains(tokenId))
                let stepOut = model(LMInput.Text(tokens: nextToken.reshaped(1, 1)), cache: looped.cache, state: nil)
                eval(stepOut.logits)
                let finite = MLX.all(MLX.isFinite(stepOut.logits.asType(.float32)))
                eval(finite)
                #expect(finite.item(Bool.self))
                nextToken = argMax(stepOut.logits[0..., -1, 0...], axis: -1)
                eval(nextToken)
            }
        }
    }

    @Test("TinyModel qwen35 runs exact k=1 stock parity and finite k=2, k=4 recurrent virtual-prefix prefill + cached decode")
    func tinyQwen35LoopedPrefillAndDecode() throws {
        try Self.verifyModelLoopedPrefillAndDecode(.qwen35)
    }

    @Test("TinyModel qwen3Small runs exact k=1 stock parity and finite k=2, k=4 recurrent virtual-prefix prefill + cached decode")
    func tinyQwen3SmallLoopedPrefillAndDecode() throws {
        try Self.verifyModelLoopedPrefillAndDecode(.qwen3Small)
    }

    @Test("MLXInferenceEngine generates finite tokens end-to-end with Marlin looped memory enabled on TinyModel qwen35")
    func engineEndToEndMarlinGeneration() async throws {
        var config = EngineConfiguration.standard
        config.marlinMemory = MarlinLoopedMemoryConfig(loops: 2, virtualSlots: 4, topK: 16, temperature: 1.0)
        let engine = MLXInferenceEngine(config)
        await engine.attach(try TinyModel.container(.qwen35))
        let response = try await engine.generate(
            request: GenerationRequest(prompt: "hi", maxTokens: 4, temperature: 0)
        )
        #expect(response.completionTokens > 0)
    }
}

extension MarlinLoopedMemoryTests {
    @Test("SimeronAI/Marlin-4B config JSON decodes into Qwen35TextConfiguration with mtp_num_hidden_layers=1 and tie_word_embeddings=true")
    func marlin4BConfigJSONDecodesCleanly() throws {
        let marlin4BJSON = """
        {
          "architectures": ["Qwen3_5ForCausalLM"],
          "model_type": "qwen3_5_text",
          "hidden_size": 2560,
          "num_hidden_layers": 32,
          "intermediate_size": 9216,
          "num_attention_heads": 16,
          "num_key_value_heads": 4,
          "head_dim": 256,
          "linear_num_value_heads": 32,
          "linear_num_key_heads": 16,
          "linear_key_head_dim": 128,
          "linear_value_head_dim": 128,
          "linear_conv_kernel_dim": 4,
          "full_attention_interval": 4,
          "vocab_size": 248320,
          "max_position_embeddings": 262144,
          "mtp_num_hidden_layers": 1,
          "tie_word_embeddings": true,
          "eos_token_id": 248044,
          "rms_norm_eps": 1e-6,
          "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10]
          }
        }
        """
        let decoded = try JSONDecoder.json5().decode(Qwen35TextConfiguration.self, from: Data(marlin4BJSON.utf8))
        let fields = Dictionary(uniqueKeysWithValues: Mirror(reflecting: decoded).children.compactMap { child -> (String, Any)? in
            guard let label = child.label else { return nil }
            return (label, child.value)
        })
        #expect(fields["modelType"] as? String == "qwen3_5_text")
        #expect(fields["hiddenSize"] as? Int == 2560)
        #expect(fields["hiddenLayers"] as? Int == 32)
        #expect(fields["vocabularySize"] as? Int == 248_320)
        #expect(fields["maxPositionEmbeddings"] as? Int == 262_144)
        #expect(fields["mtpNumHiddenLayers"] as? Int == 1)
        #expect(fields["tieWordEmbeddings"] as? Bool == true)
    }

    @Test("Qwen35TextModel with Marlin-4B tied embeddings and mtp_num_hidden_layers=1 strips mtp.* and lm_head.* keys on load")
    func marlin4BSanitizeStripsMTPAndTiedLMHead() throws {
        let tinyTiedJSON = """
        {
          "architectures": ["Qwen3_5ForCausalLM"],
          "model_type": "qwen3_5_text",
          "hidden_size": 64,
          "num_hidden_layers": 4,
          "intermediate_size": 128,
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "head_dim": 16,
          "linear_num_value_heads": 4,
          "linear_num_key_heads": 2,
          "linear_key_head_dim": 16,
          "linear_value_head_dim": 16,
          "linear_conv_kernel_dim": 4,
          "full_attention_interval": 4,
          "rms_norm_eps": 1e-6,
          "vocab_size": 256,
          "mtp_num_hidden_layers": 1,
          "tie_word_embeddings": true,
          "eos_token_id": 248044
        }
        """
        let tinyCfg = try JSONDecoder.json5().decode(Qwen35TextConfiguration.self, from: Data(tinyTiedJSON.utf8))
        let tinyModel = Qwen35TextModel(tinyCfg)
        var raw = Dictionary(uniqueKeysWithValues: tinyModel.parameters().flattened())
        raw["mtp.fc.weight"] = MLXArray.zeros([64, 128], dtype: .float32)
        raw["mtp.layers.0.self_attn.q_proj.weight"] = MLXArray.zeros([128, 64], dtype: .float32)
        raw["lm_head.weight"] = MLXArray.zeros([256, 64], dtype: .float32)
        let sanitized = tinyModel.sanitize(weights: raw)
        #expect(!sanitized.keys.contains(where: { $0.contains("mtp.") }))
        #expect(sanitized["lm_head.weight"] == nil)
        try tinyModel.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(tinyModel)
    }
}
