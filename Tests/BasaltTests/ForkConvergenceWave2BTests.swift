import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Synchronization
import Testing
@testable import BasaltInference

private final class UntracedProbeModule: Module, BasaltUntracedModuleMarker {
    @ParameterInfo(key: "scale") var scale: MLXArray
    let calls = Mutex(0)

    let compiledForward = CompiledTrace<UntracedProbeModule> { module, arguments in
        module.calls.withLock { $0 += 1 }
        return [arguments[0] * module.scale]
    }

    init(_ value: Float) {
        self._scale.wrappedValue = MLXArray([value])
        super.init()
    }
}

private final class UntracedContainerModule: Module {
    @ModuleInfo(key: "probe") var probe: UntracedProbeModule

    init(_ probe: UntracedProbeModule) {
        self._probe.wrappedValue = probe
        super.init()
    }
}

private struct StandardIteratorStub: TokenIteratorProtocol {
    var maxTokens: Int?
    var tokenCount = 0
    var promptPrefillTime: TimeInterval = 0

    mutating func next() -> Int? {
        nil
    }
}

private struct SelfSerializingIteratorStub: SelfSerializingTokenIterator {
    var maxTokens: Int?
    var tokenCount = 0
    var promptPrefillTime: TimeInterval = 0
    let evaluatedModel: (any LanguageModel)?

    mutating func next() -> Int? {
        nil
    }
}

@Suite("Wave I7 Fork Convergence: BasaltEvalAndTraceSeam & UntracedModule", .serialized)
struct ForkConvergenceWave2BTests {
    @Test("BasaltEvaluationSeam matches ModelContainer.performEvaluating and LanguageModel.evaluating on TinyModel.qwen3")
    func evaluationSeamMatchesStockEvaluation() async throws {
        let container = try TinyModel.container(.qwen3)
        let promptA = LMInput(tokens: MLXArray([Int32](1 ... 6)))
        let promptB = LMInput(tokens: MLXArray([Int32](1 ... 6)))

        let seamOutput: ([Int], [Float]) = try await BasaltEvaluationSeam.performEvaluating(
            on: container,
            nonSendable: promptA
        ) { context, input in
            let logits = context.model(input.text[.newAxis, 0...], cache: nil, state: nil).logits
            eval(logits)
            return (logits.shape, logits.asArray(Float.self))
        }

        let stockOutput: ([Int], [Float]) = try await container.performEvaluating(
            nonSendable: promptB
        ) { context, input in
            let logits = context.model(input.text[.newAxis, 0...], cache: nil, state: nil).logits
            eval(logits)
            return (logits.shape, logits.asArray(Float.self))
        }

        let noArgOutput: ([Int], [Float]) = try await BasaltEvaluationSeam.performEvaluating(on: container) { context in
            let tokens = MLXArray([Int32](1 ... 6)).reshaped(1, 6)
            let logits = context.model(tokens, cache: nil)
            eval(logits)
            return (logits.shape, logits.asArray(Float.self))
        }

        #expect(seamOutput.0 == stockOutput.0)
        #expect(seamOutput.1 == stockOutput.1)
        #expect(noArgOutput.0 == stockOutput.0)
        #expect(noArgOutput.1 == stockOutput.1)

        let sentTokens = try await BasaltEvaluationSeam.performSending(
            on: container,
            nonSendable: LMInput(tokens: MLXArray([Int32](2 ... 5)))
        ) { _, input in
            input.text.tokens.asArray(Int.self)
        }
        #expect(sentTokens == [2, 3, 4, 5])
    }

    @Test("BasaltEvaluationSeam.evaluating and iterator serialization helpers preserve model parity")
    func languageModelEvaluatingAndIteratorClassification() throws {
        let model = try TinyModel.make(.qwen3)
        let tokens = MLXArray([Int32](1 ... 8)).reshaped(1, 8)

        let direct = model.evaluating {
            let logits = model(tokens, cache: nil)
            eval(logits)
            return logits.asArray(Float.self)
        }
        let seam = BasaltEvaluationSeam.evaluating(model) {
            let logits = model(tokens, cache: nil)
            eval(logits)
            return logits.asArray(Float.self)
        }
        #expect(direct == seam)

        let standard = StandardIteratorStub(maxTokens: 4)
        let selfSerializing = SelfSerializingIteratorStub(maxTokens: 4, evaluatedModel: model)
        #expect(!BasaltEvaluationSeam.isSelfSerializing(standard))
        #expect(BasaltEvaluationSeam.isSelfSerializing(selfSerializing))
        #expect(BasaltEvaluationSeam.evaluatedModel(of: standard) == nil)
        #expect(BasaltEvaluationSeam.evaluatedModel(of: selfSerializing) != nil)
    }

    @Test("BasaltUntracedModuleMarker bridges UntracedModule and runs CompiledTrace eagerly")
    func untracedMarkerRunsCompiledTraceEagerlyAndDetectsTinyModelTaps() throws {
        let probe = UntracedProbeModule(2)
        let container = UntracedContainerModule(probe)
        let linear = Linear(4, 4, bias: false)

        #expect(probe is UntracedModule)
        #expect(BasaltCompiledTraceSeam.isUntraced(probe))
        #expect(!BasaltCompiledTraceSeam.isUntraced(linear))
        #expect(BasaltCompiledTraceSeam.containsUntracedModule(in: container))
        #expect(BasaltCompiledTraceSeam.containsUntracedModule(in: [linear, container]))

        let input = MLXArray([Float(3)])
        let first = probe.compiledForward(probe, input)
        let second = probe.compiledForward(probe, input)
        eval(first, second)
        #expect(first.item(Float.self) == 6)
        #expect(second.item(Float.self) == 6)
        #expect(probe.calls.withLock { $0 } == 2)

        probe.update(parameters: ModuleParameters.unflattened(["scale": MLXArray([Float(5)])]))
        let updated = probe.compiledForward(probe, input)
        eval(updated)
        #expect(updated.item(Float.self) == 15)
        #expect(probe.calls.withLock { $0 } == 3)

        let moeModel = try TinyModel.make(.qwen35Moe)
        #expect(!BasaltCompiledTraceSeam.containsUntracedModule(in: moeModel))
        if let module = moeModel as? Module {
            ResidentExpertRoutingTap.installIfNeeded(in: module)
            #expect(BasaltCompiledTraceSeam.containsUntracedModule(in: module))
            BasaltCompiledTraceSeam.invalidateCompiledTraces(in: module)
        } else {
            Issue.record("expected TinyModel .qwen35Moe to be a Module")
        }
    }

    @Test("BasaltPrefillCompatibility abstracts PrefillParameters, UserInput.Processing, and RerankExecutionOptions")
    func prefillCompatibilityHelpersWorkWithTinyModel() throws {
        let prefill = BasaltPrefillCompatibility.makeParameters(
            stepSize: 4,
            chunking: .balanced,
            lastRowLogitsOnly: true
        )
        #expect(prefill.stepSize == 4)
        #expect(BasaltPrefillCompatibility.isLastRowLogitsOnly(prefill))

        let disabled = BasaltPrefillCompatibility.withLastRowLogitsOnly(prefill, enabled: false)
        #expect(!BasaltPrefillCompatibility.isLastRowLogitsOnly(disabled))

        let generateParams = BasaltPrefillCompatibility.withLastRowPrefill(GenerateParameters(maxTokens: 8))
        #expect(generateParams.prefill.lastRowLogitsOnly)

        let processing = BasaltPrefillCompatibility.processing(maxSoftTokens: 140)
        #expect(BasaltPrefillCompatibility.maxSoftTokens(in: processing) == 140)
        let updatedProcessing = BasaltPrefillCompatibility.withMaxSoftTokens(processing, 280)
        #expect(BasaltPrefillCompatibility.maxSoftTokens(in: updatedProcessing) == 280)

        let rerank = BasaltPrefillCompatibility.rerankOptions(beforeMicroBatch: { false })
        #expect(rerank.beforeMicroBatch != nil)
        let clearedRerank = BasaltPrefillCompatibility.withBeforeMicroBatch(rerank, nil)
        #expect(clearedRerank.beforeMicroBatch == nil)

        let model = try TinyModel.make(.qwen3)
        let cache = try model.newCache(parameters: nil)
        let prompt = LMInput(tokens: MLXArray([Int32](1 ... 10)))
        let tail = try BasaltEvaluationSeam.evaluating(model) {
            try BasaltChunkedPrefill.prefillAllButTail(
                model: model,
                input: prompt,
                cache: cache,
                state: nil,
                prefill: prefill
            )
        }
        #expect(tail.tokens.size > 0)
    }
}
