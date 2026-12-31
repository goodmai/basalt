import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class ToyRecurrentModule: Module {
    @ParameterInfo(key: "decay") var decay: MLXArray
    @ParameterInfo(key: "proj") var proj: MLXArray

    init(decay: MLXArray, proj: MLXArray) {
        self._decay.wrappedValue = decay
        self._proj.wrappedValue = proj
        super.init()
    }

    func step(input: MLXArray, state: MLXArray) -> (output: MLXArray, nextState: MLXArray) {
        let next = state * decay + input
        let output = next * proj
        return (output, next)
    }
}

private final class ToyUntracedOverlayModule: Module, BasaltUntracedModuleMarker {
    @ParameterInfo(key: "gain") var gain: MLXArray

    init(gain: Float = 1.0) {
        self._gain.wrappedValue = MLXArray([gain])
        super.init()
        train(false)
    }
}

private final class ToyForwardProbe: ForwardProbe {
    var observedCount = 0

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        observedCount += 1
        return hidden
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
}

@Suite("W56CompiledStatefulDecodeTests", .serialized)
struct W56CompiledStatefulDecodeTests {
    static let parityFamilies: [(tiny: TinyModel.Family, decode: CompiledStatefulDecodeFamily)] = [
        (.qwen35, .qwen35Hybrid),
        (.lfm2, .lfm2SSM),
        (.nemotronH, .nemotronH),
        (.rwkv7, .rwkv7),
    ]

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = MLX.abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func greedyToken(_ logits: MLXArray) -> Int32 {
        let last = logits.ndim == 3 ? logits[0, -1, 0...] : logits
        let token = argMax(last, axis: -1).asType(.int32)
        eval(token)
        return token.item(Int32.self)
    }

    static func scaleFloatingParameters(of model: Module, factor: Float) {
        let updated = model.parameters().mapValues { array in
            array.dtype.isFloatingPoint ? (array * factor).asType(array.dtype) : array
        }
        model.update(parameters: updated)
    }

    static func makeBaseShape() -> CompiledStatefulDecodeShapeState {
        let state = [CompiledStateTensorDescriptor(shape: [1, 4, 16], dtypeTag: "float32")]
        return CompiledStatefulDecodeShapeState(
            batchSize: 1,
            tokenCount: 1,
            stateDescriptors: state,
            expectedStateDescriptors: state
        )
    }

    @Test("CompiledStatefulDecodeEligibility admits all 7 hybrid and recurrent families when invariants hold")
    func eligibilityAdmitsAllSevenFamilies() {
        let states = [
            CompiledStateTensorDescriptor(shape: [1, 3, 64], dtypeTag: "float32"),
            CompiledStateTensorDescriptor(shape: [1, 4, 16, 16], dtypeTag: "float32"),
        ]
        let attentionSlots = [CompiledAttentionSlotCapacity(layerIndex: 1, offset: 4, capacity: 256)]
        for family in CompiledStatefulDecodeFamily.allCases {
            let slots = family.hasHybridAttentionLayers ? attentionSlots : []
            let shape = CompiledStatefulDecodeShapeState(
                batchSize: 1, tokenCount: 1, stateDescriptors: states,
                expectedStateDescriptors: states, attentionSlots: slots
            )
            let guards = CompiledStatefulDecodeRuntimeGuards(currentEpoch: 7, expectedEpoch: 7)
            let decision = CompiledStatefulDecodeEligibility.evaluate(
                CompiledStatefulDecodeRequest(family: family, shape: shape, guards: guards)
            )
            #expect(decision.isAdmitted)
            #expect(decision.rejection == nil)
            #expect(decision.admittedKey?.family == family)
            #expect(decision.admittedKey?.epoch == 7)
            #expect(decision.admittedKey?.attentionCursor == slots.map(\.offset))
        }
        #expect(CompiledStatefulDecodeFamily.allCases.count == 7)
        #expect(CompiledStatefulDecodeFamily.rwkv7.isPureRecurrentState)
        #expect(CompiledStatefulDecodeFamily.aldersonState.isPureRecurrentState)
        #expect(CompiledStatefulDecodeFamily.dflyDrafter.isPureRecurrentState)
        #expect(CompiledStatefulDecodeFamily.qwen35Hybrid.hasHybridAttentionLayers)
        #expect(CompiledStatefulDecodeFamily.qwen4Hybrid.hasHybridAttentionLayers)
        #expect(CompiledStatefulDecodeFamily.lfm2SSM.hasHybridAttentionLayers)
        #expect(CompiledStatefulDecodeFamily.nemotronH.hasHybridAttentionLayers)
    }
}

extension W56CompiledStatefulDecodeTests {
    @Test("CompiledStatefulDecodeEligibility rejects T != 1, invalid batch, untraced overlays, and stale epochs")
    func eligibilityRejectsTokensOverlaysAndEpochs() {
        let base = Self.makeBaseShape()
        for badTokens in [0, 2, 4, -1] {
            var shape = base
            shape.tokenCount = badTokens
            let res = CompiledStatefulDecodeEligibility.evaluate(
                CompiledStatefulDecodeRequest(family: .qwen35Hybrid, shape: shape)
            )
            #expect(res.rejection == .invalidDecodeTokenCount(badTokens))
        }
        for badBatch in [0, -2] {
            var shape = base
            shape.batchSize = badBatch
            let res = CompiledStatefulDecodeEligibility.evaluate(
                CompiledStatefulDecodeRequest(family: .lfm2SSM, shape: shape)
            )
            #expect(res.rejection == .invalidBatchSize(badBatch))
        }
        for badOverlays in [1, 3, -1] {
            let guards = CompiledStatefulDecodeRuntimeGuards(activeUntracedOverlayCount: badOverlays)
            let res = CompiledStatefulDecodeEligibility.evaluate(
                CompiledStatefulDecodeRequest(family: .qwen4Hybrid, shape: base, guards: guards)
            )
            #expect(res.rejection == .untracedOverlayActive(count: badOverlays))
        }
        let stale = CompiledStatefulDecodeEligibility.evaluate(
            CompiledStatefulDecodeRequest(
                family: .nemotronH,
                shape: base,
                guards: CompiledStatefulDecodeRuntimeGuards(currentEpoch: 5, expectedEpoch: 4)
            )
        )
        #expect(stale.rejection == .epochMismatch(expected: 4, actual: 5))
        #expect(CompiledStatefulDecodeEligibility.hasEpochChanged(cachedEpoch: 4, currentEpoch: 5))
    }

    @Test("CompiledStatefulDecodeEligibility rejects training mode, external probes, and non-GPU when required")
    func eligibilityRejectsTrainingProbeAndDeviceMismatch() {
        let base = Self.makeBaseShape()
        let trainingRes = CompiledStatefulDecodeEligibility.evaluate(
            CompiledStatefulDecodeRequest(
                family: .qwen35Hybrid, shape: base,
                guards: CompiledStatefulDecodeRuntimeGuards(isTraining: true)
            )
        )
        #expect(trainingRes.rejection == .trainingModeActive)

        let probeRes = CompiledStatefulDecodeEligibility.evaluate(
            CompiledStatefulDecodeRequest(
                family: .qwen35Hybrid, shape: base,
                guards: CompiledStatefulDecodeRuntimeGuards(hasExternalProbe: true)
            )
        )
        #expect(probeRes.rejection == .externalProbeActive)

        let gpuOnly = CompiledStatefulDecodeEligibility.evaluate(
            CompiledStatefulDecodeRequest(
                family: .qwen35Hybrid, shape: base,
                guards: CompiledStatefulDecodeRuntimeGuards(isGPUDevice: false),
                limits: CompiledStatefulDecodeLimits(requireGPUDevice: true)
            )
        )
        #expect(gpuOnly.rejection == .unsupportedDevice)
    }

    private static func evaluateStateRejection(
        family: CompiledStatefulDecodeFamily,
        states: [CompiledStateTensorDescriptor],
        expected: [CompiledStateTensorDescriptor]? = nil,
        attention: [CompiledAttentionSlotCapacity] = [],
        limits: CompiledStatefulDecodeLimits = CompiledStatefulDecodeLimits()
    ) -> CompiledStatefulDecodeRejection? {
        let shape = CompiledStatefulDecodeShapeState(
            batchSize: 1, tokenCount: 1, stateDescriptors: states,
            expectedStateDescriptors: expected, attentionSlots: attention
        )
        return CompiledStatefulDecodeEligibility.evaluate(
            CompiledStatefulDecodeRequest(family: family, shape: shape, limits: limits)
        ).rejection
    }

    @Test("CompiledStatefulDecodeEligibility rejects empty state, shape drift, count/element overflow, and exceeded KV capacity")
    func eligibilityRejectsStateShapeAndOverflowViolations() {
        let baseState = [CompiledStateTensorDescriptor(shape: [1, 4, 16], dtypeTag: "float32")]
        let drifted = Self.evaluateStateRejection(
            family: .rwkv7,
            states: [CompiledStateTensorDescriptor(shape: [1, 8, 16], dtypeTag: "float32")],
            expected: baseState
        )
        #expect(drifted == .stateShapeDrift(expectedCount: 1, actualCount: 1))
        #expect(Self.evaluateStateRejection(family: .aldersonState, states: []) == .emptyState)

        let overflowCount = Self.evaluateStateRejection(
            family: .dflyDrafter,
            states: Array(repeating: baseState[0], count: 5),
            limits: CompiledStatefulDecodeLimits(maxStateTensors: 4)
        )
        #expect(overflowCount == .stateCountOverflow(count: 5, limit: 4))

        let zeroDim = Self.evaluateStateRejection(
            family: .rwkv7,
            states: [CompiledStateTensorDescriptor(shape: [1, 0, 16], dtypeTag: "float32")]
        )
        #expect(zeroDim == .invalidStateShape(index: 0, shape: [1, 0, 16]))

        let elemOverflow = Self.evaluateStateRejection(
            family: .rwkv7,
            states: [CompiledStateTensorDescriptor(shape: [Int.max / 2, 4], dtypeTag: "float32")]
        )
        #expect(elemOverflow == .stateElementOverflow(index: 0))

        let capExceeded = Self.evaluateStateRejection(
            family: .qwen35Hybrid,
            states: baseState,
            attention: [CompiledAttentionSlotCapacity(layerIndex: 1, offset: 256, capacity: 256)]
        )
        #expect(capExceeded == .dynamicAttentionCapacityExceeded(layer: 1, offset: 256, capacity: 256))
    }
}

extension W56CompiledStatefulDecodeTests {
    private static func makeToyFixture() -> (module: ToyRecurrentModule, initial: MLXArray) {
        let decay = MLXArray([Float(0.75), 0.5, 0.85, 0.6]).reshaped(1, 1, 4)
        let proj = MLXArray([Float(1.2), -0.8, 0.9, 1.5]).reshaped(1, 1, 4)
        let module = ToyRecurrentModule(decay: decay, proj: proj)
        module.train(false)
        let initial = MLXArray([Float(0.1), -0.2, 0.3, -0.4]).reshaped(1, 1, 4)
        eval(module, initial)
        return (module, initial)
    }

    @Test("CompiledStatefulDecodeStep mutates and returns Updatable state across 6 steps with single compilation (#536)")
    func pureStatefulStepMutateAndReturnSingleCompile() throws {
        let (module, initial) = Self.makeToyFixture()
        let box = CompiledRecurrentStateBox(states: [initial])
        let harness = CompiledStatefulDecodeStep(stateBox: box, initialEpoch: 1, returnUpdatedState: true)
        let program = PureStatefulProgram(trackedModules: [module]) { args, states in
            let res = module.step(input: args[0], state: states[0])
            return ([res.output], [res.nextState])
        }
        var eagerState = initial

        for stepIdx in 0 ..< 6 {
            let base = Float(stepIdx + 1) * 0.1
            let x = MLXArray([base, -base * 0.5, base * 0.25, base * 0.75]).reshaped(1, 1, 4)
            let compiled = harness.executePureStep(
                inputs: [x],
                options: CompiledStatefulStepOptions(family: .aldersonState, epoch: 1),
                program: program
            )
            let eager = module.step(input: x, state: eagerState)
            eagerState = eager.nextState

            #expect(compiled.executedCompiled)
            #expect(compiled.rejectionReason == nil)
            try #require(compiled.outputs.count == 1)
            try #require(compiled.updatedStates.count == 1)
            let snap = box.detachedSnapshot()
            try #require(snap.count == 1)
            #expect(Self.maxAbsDiff(compiled.outputs[0], eager.output) < 1e-5)
            #expect(Self.maxAbsDiff(compiled.updatedStates[0], eager.nextState) < 1e-5)
            #expect(Self.maxAbsDiff(snap[0], eager.nextState) < 1e-5)
        }
        #expect(harness.metrics.compilationCount == 1)
        #expect(harness.metrics.compiledExecutionCount == 6)
        #expect(harness.metrics.eagerFallbackCount == 0)
    }

    @Test("CompiledStatefulDecodeStep enforces strict epoch, untraced overlay, and T != 1 eager fallbacks")
    func pureStatefulStepStrictEpochOverlayAndTokenFallbacks() {
        let (module, initial) = Self.makeToyFixture()
        let box = CompiledRecurrentStateBox(states: [initial])
        let harness = CompiledStatefulDecodeStep(stateBox: box, initialEpoch: 1, returnUpdatedState: true)
        let x = MLXArray([Float(0.2), 0.1, -0.1, 0.3]).reshaped(1, 1, 4)
        let body: PureStatefulStepBody = { args, states in
            let res = module.step(input: args[0], state: states[0])
            return ([res.output], [res.nextState])
        }

        let warm = harness.executePureStep(
            inputs: [x], options: CompiledStatefulStepOptions(family: .aldersonState, epoch: 1),
            trackedModules: [module], stepBody: body
        )
        #expect(warm.executedCompiled)

        harness.strictEpochRejection = true
        let stale = harness.executePureStep(
            inputs: [x], options: CompiledStatefulStepOptions(family: .aldersonState, epoch: 2),
            trackedModules: [module], stepBody: body
        )
        #expect(!stale.executedCompiled)
        #expect(stale.rejectionReason == .epochMismatch(expected: 1, actual: 2))

        for (declared, expected) in [(0, 1), (2, 3), (Int.max, Int.max), (-1, -1)] {
            let options = CompiledStatefulStepOptions(
                family: .aldersonState, epoch: 1, activeUntracedOverlayCount: declared
            )
            let untraced = harness.executePureStep(
                inputs: [x], options: options, trackedModules: [module, ToyUntracedOverlayModule()], stepBody: body
            )
            #expect(!untraced.executedCompiled)
            #expect(untraced.rejectionReason == .untracedOverlayActive(count: expected))
        }

        let multi = MLXArray(Array(repeating: Float(0.25), count: 8)).reshaped(1, 2, 4)
        let multiRes = harness.executePureStep(
            inputs: [multi], options: CompiledStatefulStepOptions(family: .aldersonState, epoch: 1),
            trackedModules: [module]
        ) { args, states in
            let res = module.step(input: args[0][0..., 0 ..< 1, 0...], state: states[0])
            return ([res.output], [res.nextState])
        }
        #expect(!multiRes.executedCompiled)
        #expect(multiRes.rejectionReason == .invalidDecodeTokenCount(2))
    }

    @Test("CompiledStatefulDecodeStep enforces strict shape drift fallback and auto-recompiles after epoch bump")
    func pureStatefulStepShapeDriftAndEpochRecompile() throws {
        let (module, initial) = Self.makeToyFixture()
        let box = CompiledRecurrentStateBox(states: [initial])
        let harness = CompiledStatefulDecodeStep(stateBox: box, initialEpoch: 1, returnUpdatedState: true)
        let x = MLXArray([Float(0.2), 0.1, -0.1, 0.3]).reshaped(1, 1, 4)
        let body: PureStatefulStepBody = { args, states in
            let res = module.step(input: args[0], state: states[0])
            return ([res.output], [res.nextState])
        }

        let warm = harness.executePureStep(
            inputs: [x], options: CompiledStatefulStepOptions(family: .aldersonState, epoch: 1),
            trackedModules: [module], stepBody: body
        )
        #expect(warm.executedCompiled)

        harness.strictShapeStability = true
        box.load(states: [MLXArray(Array(repeating: Float(0.1), count: 8)).reshaped(1, 1, 8)])
        let driftRes = harness.executePureStep(
            inputs: [MLXArray(Array(repeating: Float(0.2), count: 8)).reshaped(1, 1, 8)],
            options: CompiledStatefulStepOptions(family: .aldersonState, epoch: 1),
            trackedModules: [module]
        ) { args, states in
            let next = states[0] + args[0]
            return ([next], [next])
        }
        #expect(!driftRes.executedCompiled)
        #expect(driftRes.rejectionReason == .stateShapeDrift(expectedCount: 1, actualCount: 1))

        harness.strictShapeStability = false
        Self.scaleFloatingParameters(of: module, factor: 1.5)
        eval(module)
        box.load(states: [initial])
        let postMut = harness.executePureStep(
            inputs: [x], options: CompiledStatefulStepOptions(family: .aldersonState, epoch: 2),
            trackedModules: [module], stepBody: body
        )
        let expectedMut = module.step(input: x, state: initial)
        try #require(warm.outputs.count == 1 && postMut.outputs.count == 1)
        #expect(postMut.executedCompiled)
        #expect(harness.compiledEpoch == 2)
        #expect(harness.metrics.epochInvalidationCount == 1)
        #expect(Self.maxAbsDiff(postMut.outputs[0], expectedMut.output) < 1e-5)
        #expect(Self.maxAbsDiff(postMut.outputs[0], warm.outputs[0]) > 1e-3)
    }
}

extension W56CompiledStatefulDecodeTests {
    private static func makeModelPair(
        _ tiny: TinyModel.Family
    ) throws -> (compiled: any LanguageModel, eager: any LanguageModel) {
        let compiled = try TinyModel.make(tiny)
        let eager = try TinyModel.make(tiny)
        compiled.train(false)
        eager.train(false)
        eval(compiled, eager)
        return (compiled, eager)
    }

    private static func verifyEightStepParity(
        tiny: TinyModel.Family,
        decode: CompiledStatefulDecodeFamily
    ) throws {
        let prompt = MLXArray([Int32(3), 11, 19, 27]).reshaped(1, 4)
        let (compiledModel, eagerModel) = try makeModelPair(tiny)
        let (compiledCache, eagerCache) = (try compiledModel.newCache(parameters: nil), try eagerModel.newCache(parameters: nil))
        let harness = CompiledStatefulDecodeStep(initialEpoch: 1, returnUpdatedState: true)
        let options = CompiledStatefulStepOptions(family: decode, epoch: 1)

        let cPre = harness.decodeModelStep(model: compiledModel, tokens: prompt, cache: compiledCache, state: nil, options: options)
        let ePre = eagerModel(LMInput.Text(tokens: prompt), cache: eagerCache, state: nil)
        eval(cPre.output.logits, ePre.logits)
        eval(compiledCache.flatMap { $0.innerState() } + eagerCache.flatMap { $0.innerState() })
        #expect(!cPre.executedCompiled)
        #expect(cPre.rejectionReason == .invalidDecodeTokenCount(4))
        #expect(Self.maxAbsDiff(cPre.output.logits, ePre.logits) < 1e-5)

        var (cState, eState) = (cPre.output.state, ePre.state)
        var nextToken = Self.greedyToken(ePre.logits)
        for _ in 0 ..< 8 {
            let stepInput = MLXArray([nextToken]).reshaped(1, 1)
            let cStep = harness.decodeModelStep(model: compiledModel, tokens: stepInput, cache: compiledCache, state: cState, options: options)
            let eStep = eagerModel(LMInput.Text(tokens: stepInput), cache: eagerCache, state: eState)
            eval(cStep.output.logits, eStep.logits)
            eval(cStep.updatedStates)
            #expect(cStep.executedCompiled)
            #expect(cStep.rejectionReason == nil)
            #expect(!cStep.updatedStates.isEmpty)
            let cTok = Self.greedyToken(cStep.output.logits)
            let eTok = Self.greedyToken(eStep.logits)
            #expect(Self.maxAbsDiff(cStep.output.logits, eStep.logits) < 1e-4)
            #expect(cTok == eTok)
            #expect(compiledCache.map { $0.offset } == eagerCache.map { $0.offset })
            (cState, eState, nextToken) = (cStep.output.state, eStep.state, eTok)
        }
        #expect(harness.metrics.compiledExecutionCount == 8)
        #expect(harness.metrics.eagerFallbackCount == 1)
        #expect(decode.isPureRecurrentState ? harness.metrics.compilationCount == 1 : harness.metrics.compilationCount >= 1)
    }

    @Test("Multi-step compiled stateful decode matches eager across Qwen35, LFM2, NemotronH, and RWKV7 for 8 decode steps (#228)")
    func multiStepHybridAndRecurrentParityEightSteps() throws {
        for pair in Self.parityFamilies {
            try Self.verifyEightStepParity(tiny: pair.tiny, decode: pair.decode)
        }
    }
}

extension W56CompiledStatefulDecodeTests {
    private static func prefillAndSingleProbe(
        compiledModel: any LanguageModel,
        eagerModel: any LanguageModel,
        harness: CompiledStatefulDecodeStep,
        options: CompiledStatefulStepOptions
    ) throws -> (compiled: CompiledModelDecodeResult, eager: LMOutput) {
        let prompt = MLXArray([Int32(5), 13, 21, 29]).reshaped(1, 4)
        let probeToken = MLXArray([Int32(37)]).reshaped(1, 1)
        let cCache = try compiledModel.newCache(parameters: nil)
        let eCache = try eagerModel.newCache(parameters: nil)
        let cPre = harness.decodeModelStep(model: compiledModel, tokens: prompt, cache: cCache, state: nil, options: options)
        let ePre = eagerModel(LMInput.Text(tokens: prompt), cache: eCache, state: nil)
        eval(cPre.output.logits, ePre.logits)
        eval(cCache.flatMap { $0.innerState() } + eCache.flatMap { $0.innerState() })
        let cStep = harness.decodeModelStep(
            model: compiledModel, tokens: probeToken, cache: cCache, state: cPre.output.state, options: options
        )
        let eStep = eagerModel(LMInput.Text(tokens: probeToken), cache: eCache, state: ePre.state)
        eval(cStep.output.logits, eStep.logits)
        return (cStep, eStep)
    }

    @Test("Epoch invalidation recompiles cleanly after simulated weight mutation across Qwen35, LFM2, NemotronH, and RWKV7 (DJ-13)")
    func epochInvalidationAfterWeightMutationRecompilesCleanly() throws {
        for pair in Self.parityFamilies {
            let (compiledModel, eagerModel) = try Self.makeModelPair(pair.tiny)
            let harness = CompiledStatefulDecodeStep(initialEpoch: 1, returnUpdatedState: true)
            let epoch1 = CompiledStatefulStepOptions(family: pair.decode, epoch: 1)
            let before = try Self.prefillAndSingleProbe(
                compiledModel: compiledModel, eagerModel: eagerModel, harness: harness, options: epoch1
            )
            #expect(before.compiled.executedCompiled)
            #expect(Self.maxAbsDiff(before.compiled.output.logits, before.eager.logits) < 1e-4)

            Self.scaleFloatingParameters(of: compiledModel, factor: 1.15)
            Self.scaleFloatingParameters(of: eagerModel, factor: 1.15)
            eagerModel.invalidateCompiledTraces()
            eval(compiledModel, eagerModel)

            let epoch2 = CompiledStatefulStepOptions(family: pair.decode, epoch: 2)
            let invBefore = harness.metrics.epochInvalidationCount
            let after = try Self.prefillAndSingleProbe(
                compiledModel: compiledModel, eagerModel: eagerModel, harness: harness, options: epoch2
            )
            #expect(after.compiled.executedCompiled)
            #expect(harness.compiledEpoch == 2)
            #expect(harness.metrics.epochInvalidationCount == invBefore + 1)
            #expect(Self.maxAbsDiff(after.compiled.output.logits, after.eager.logits) < 1e-4)
            #expect(Self.greedyToken(after.compiled.output.logits) == Self.greedyToken(after.eager.logits))
            #expect(Self.maxAbsDiff(after.compiled.output.logits, before.compiled.output.logits) > 1e-4)
        }
    }

    @Test("Live model decode fails closed to eager when untraced overlays or forward probes are active")
    func liveModelOverlayAndProbeFailClosedToEager() throws {
        let (model, refModel) = try Self.makeModelPair(.rwkv7)
        let (cache, refCache) = (try model.newCache(parameters: nil), try refModel.newCache(parameters: nil))
        let prompt = MLXArray([Int32(2), 4, 6]).reshaped(1, 3)
        eval(
            model(LMInput.Text(tokens: prompt), cache: cache, state: nil).logits,
            refModel(LMInput.Text(tokens: prompt), cache: refCache, state: nil).logits
        )
        let harness = CompiledStatefulDecodeStep(initialEpoch: 1)
        let tok1 = MLXArray([Int32(8)]).reshaped(1, 1)
        let overlayStep = harness.decodeModelStep(
            model: model, tokens: tok1, cache: cache, state: nil,
            options: CompiledStatefulStepOptions(family: .rwkv7, epoch: 1, activeUntracedOverlayCount: 1)
        )
        let refOut1 = refModel(LMInput.Text(tokens: tok1), cache: refCache, state: nil)
        eval(overlayStep.output.logits, refOut1.logits)
        #expect(!overlayStep.executedCompiled)
        #expect(overlayStep.rejectionReason == .untracedOverlayActive(count: 1))
        #expect(Self.maxAbsDiff(overlayStep.output.logits, refOut1.logits) < 1e-5)

        let tok2 = MLXArray([Int32(10)]).reshaped(1, 1)
        let probedStep = withBasaltForwardProbe(ToyForwardProbe()) {
            harness.decodeModelStep(
                model: model, tokens: tok2, cache: cache, state: nil,
                options: CompiledStatefulStepOptions(family: .rwkv7, epoch: 1)
            )
        }
        let refOut2 = refModel(LMInput.Text(tokens: tok2), cache: refCache, state: nil)
        eval(probedStep.output.logits, refOut2.logits)
        #expect(!probedStep.executedCompiled)
        #expect(probedStep.rejectionReason == .externalProbeActive)
        #expect(Self.maxAbsDiff(probedStep.output.logits, refOut2.logits) < 1e-5)
        #expect(harness.metrics.compiledExecutionCount == 0)
        #expect(harness.metrics.eagerFallbackCount == 2)
    }
}
