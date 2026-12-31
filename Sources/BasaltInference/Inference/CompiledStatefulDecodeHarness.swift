import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum CompiledStateSlotKind: String, Sendable, Equatable {
    case recurrent
    case attentionKV
    case custom
}

public final class CompiledRecurrentStateBox: Updatable {
    public private(set) var slots: [MLXArray]
    public private(set) var layerSlotCounts: [Int]
    public private(set) var layerKinds: [CompiledStateSlotKind]

    public init(states: [MLXArray] = [], detach: Bool = true) {
        let prepared = detach ? states.map { stopGradient(contiguous($0)) } : states
        self.slots = prepared
        self.layerSlotCounts = prepared.isEmpty ? [] : [prepared.count]
        self.layerKinds = prepared.isEmpty ? [] : [.custom]
    }

    public var stateCount: Int { slots.count }
    public func innerState() -> [MLXArray] { slots }
    public func currentStates() -> [MLXArray] { slots }

    public func load(states: [MLXArray], detach: Bool = true) {
        slots = detach ? states.map { stopGradient(contiguous($0)) } : states
        layerSlotCounts = slots.isEmpty ? [] : [slots.count]
        layerKinds = slots.isEmpty ? [] : [.custom]
    }

    public func replaceStates(_ updated: [MLXArray]) {
        slots = updated
    }

    public func capture(from caches: [any KVCache]) {
        var flattened: [MLXArray] = []
        var counts: [Int] = []
        var kinds: [CompiledStateSlotKind] = []
        counts.reserveCapacity(caches.count)
        kinds.reserveCapacity(caches.count)
        for cache in caches {
            let arrays = cache.innerState()
            flattened.append(contentsOf: arrays)
            counts.append(arrays.count)
            kinds.append(Self.classifyCache(cache))
        }
        slots = flattened
        layerSlotCounts = counts
        layerKinds = kinds
    }

    public func detachedSnapshot() -> [MLXArray] {
        slots.map { stopGradient(contiguous($0)) }
    }

    public func clear() {
        slots.removeAll(keepingCapacity: false)
        layerSlotCounts.removeAll(keepingCapacity: false)
        layerKinds.removeAll(keepingCapacity: false)
    }

    public var shapeDescriptors: [CompiledStateTensorDescriptor] {
        slots.map { CompiledStateTensorDescriptor(shape: $0.shape, dtypeTag: String(describing: $0.dtype)) }
    }

    public static func classifyCache(_ cache: any KVCache) -> CompiledStateSlotKind {
        if isRecurrentCache(cache) { return .recurrent }
        if isStandardAttentionCache(cache) || isBasaltAttentionCache(cache) { return .attentionKV }
        return .custom
    }

    public static func attentionSlotCapacities(
        from caches: [any KVCache]
    ) -> (slots: [CompiledAttentionSlotCapacity], hasUninitializedAttention: Bool) {
        var result: [CompiledAttentionSlotCapacity] = []
        for (index, cache) in caches.enumerated() where classifyCache(cache) == .attentionKV {
            let tensors = cache.innerState()
            guard tensors.count >= 2, tensors[0].ndim >= 3 else { return ([], true) }
            let backingCapacity = tensors[0].dim(2)
            let capacity = cache.maxSize.map { backingCapacity >= $0 ? Int.max : backingCapacity } ?? backingCapacity
            result.append(CompiledAttentionSlotCapacity(layerIndex: index, offset: cache.offset, capacity: capacity))
        }
        return (result, false)
    }

    private static func isRecurrentCache(_ cache: any KVCache) -> Bool {
        cache is MambaCache || cache is NemotronMambaCache || cache is ArraysCache
            || cache is Qwen4GDNCache || cache is RWKV7LayerCache || cache is AliceAIKDACache
            || cache is XLSTMLayerCache || cache is FastWeightLayerCache
            || cache is ConvolutionStatesCache || cache is LastKVLayerCacheAdapter
    }

    private static func isStandardAttentionCache(_ cache: any KVCache) -> Bool {
        cache is KVCacheSimple || cache is RotatingKVCache || cache is TurboQuantKVCache
            || cache is any QuantizedKVCacheProtocol || cache is any KVCacheAttentionProtocol
    }

    private static func isBasaltAttentionCache(_ cache: any KVCache) -> Bool {
        cache is BatchRotatingKVCache || cache is BatchKVCache || cache is EvictingKVCache
            || cache is Inkling2WindowKVCache || cache is GaugeRoPEKVCache || cache is PagedKVCache
            || cache is Qwen4QSACache || cache is DSALatentKVCache
            || cache is KEqVRowKVCache || cache is PHOTONLevelCache
    }
}

public struct CompiledStatefulDecodeMetrics: Sendable, Equatable {
    public let compilationCount: Int
    public let compiledExecutionCount: Int
    public let eagerFallbackCount: Int
    public let invalidationCount: Int
    public let epochInvalidationCount: Int
    public let shapeInvalidationCount: Int

    public init(
        compilationCount: Int,
        compiledExecutionCount: Int,
        eagerFallbackCount: Int,
        invalidationCount: Int,
        epochInvalidationCount: Int,
        shapeInvalidationCount: Int
    ) {
        self.compilationCount = compilationCount
        self.compiledExecutionCount = compiledExecutionCount
        self.eagerFallbackCount = eagerFallbackCount
        self.invalidationCount = invalidationCount
        self.epochInvalidationCount = epochInvalidationCount
        self.shapeInvalidationCount = shapeInvalidationCount
    }
}

public struct CompiledStatefulStepResult {
    public let outputs: [MLXArray]
    public let updatedStates: [MLXArray]
    public let executedCompiled: Bool
    public let rejectionReason: CompiledStatefulDecodeRejection?

    public init(
        outputs: [MLXArray],
        updatedStates: [MLXArray],
        executedCompiled: Bool,
        rejectionReason: CompiledStatefulDecodeRejection?
    ) {
        self.outputs = outputs
        self.updatedStates = updatedStates
        self.executedCompiled = executedCompiled
        self.rejectionReason = rejectionReason
    }
}

public struct CompiledModelDecodeResult {
    public let output: LMOutput
    public let updatedStates: [MLXArray]
    public let executedCompiled: Bool
    public let rejectionReason: CompiledStatefulDecodeRejection?

    public init(
        output: LMOutput,
        updatedStates: [MLXArray],
        executedCompiled: Bool,
        rejectionReason: CompiledStatefulDecodeRejection?
    ) {
        self.output = output
        self.updatedStates = updatedStates
        self.executedCompiled = executedCompiled
        self.rejectionReason = rejectionReason
    }
}

public struct CompiledStatefulStepOptions: Sendable, Equatable {
    public var family: CompiledStatefulDecodeFamily
    public var epoch: UInt64
    public var activeUntracedOverlayCount: Int
    public var limits: CompiledStatefulDecodeLimits
    public var isTraining: Bool

    public init(
        family: CompiledStatefulDecodeFamily,
        epoch: UInt64 = 0,
        activeUntracedOverlayCount: Int = 0,
        limits: CompiledStatefulDecodeLimits = CompiledStatefulDecodeLimits(),
        isTraining: Bool = false
    ) {
        self.family = family
        self.epoch = epoch
        self.activeUntracedOverlayCount = activeUntracedOverlayCount
        self.limits = limits
        self.isTraining = isTraining
    }

    fileprivate func overlayCount(including untraced: Bool) -> Int {
        let count = activeUntracedOverlayCount
        guard untraced, count >= 0, count < Int.max else { return count }
        return count + 1
    }
}

public final class CompiledStatefulDecodeStep: CompiledTraceInvalidating {
    public let stateBox: CompiledRecurrentStateBox
    public private(set) var compiledEpoch: UInt64
    public private(set) var compiledKey: CompiledStatefulDecodeKey?
    public private(set) var lastRejection: CompiledStatefulDecodeRejection?
    public var strictEpochRejection: Bool
    public var strictShapeStability: Bool
    public var returnUpdatedState: Bool

    private var compiledFn: (([MLXArray]) -> [MLXArray])?
    private var compiledProgram: PureStatefulProgram?
    private var compiledReturnsState = true
    private weak var compiledModelRef: Module?
    private var activeCache: [any KVCache] = []
    private var activeInputState: LMOutput.State?
    private var activeTracedOutputState: LMOutput.State?
    private var didTraceCurrentCall = false
    private var tracedOffsetDeltas: [Int] = []
    private var compilationCount = 0
    private var compiledExecutionCount = 0
    private var eagerFallbackCount = 0
    private var invalidationCount = 0
    private var epochInvalidationCount = 0
    private var shapeInvalidationCount = 0

    public init(
        stateBox: CompiledRecurrentStateBox = CompiledRecurrentStateBox(),
        initialEpoch: UInt64 = 0,
        strictEpochRejection: Bool = false,
        strictShapeStability: Bool = false,
        returnUpdatedState: Bool = true
    ) {
        self.stateBox = stateBox
        self.compiledEpoch = initialEpoch
        self.strictEpochRejection = strictEpochRejection
        self.strictShapeStability = strictShapeStability
        self.returnUpdatedState = returnUpdatedState
    }

    public var hasCompiledTrace: Bool { compiledFn != nil }

    public var metrics: CompiledStatefulDecodeMetrics {
        CompiledStatefulDecodeMetrics(
            compilationCount: compilationCount,
            compiledExecutionCount: compiledExecutionCount,
            eagerFallbackCount: eagerFallbackCount,
            invalidationCount: invalidationCount,
            epochInvalidationCount: epochInvalidationCount,
            shapeInvalidationCount: shapeInvalidationCount
        )
    }

    public func invalidate() {
        compiledFn = nil
        compiledKey = nil
        compiledModelRef = nil
        compiledProgram = nil
        tracedOffsetDeltas = []
        activeCache = []
        activeInputState = nil
        activeTracedOutputState = nil
        didTraceCurrentCall = false
        invalidationCount += 1
    }

    public func invalidate(epoch newEpoch: UInt64, model: Module? = nil) {
        invalidate()
        compiledEpoch = newEpoch
        if let model {
            BasaltCompiledTraceSeam.invalidateCompiledTraces(in: model)
        }
    }

    public func executePureStep(
        inputs: [MLXArray],
        options: CompiledStatefulStepOptions,
        program: PureStatefulProgram,
        eagerFallback: PureStatefulStepBody? = nil
    ) -> CompiledStatefulStepResult {
        reconcilePureCacheState(options: options, trackedModules: program.trackedModules)
        let request = makePureRequest(inputs: inputs, options: options, trackedModules: program.trackedModules)
        switch CompiledStatefulDecodeEligibility.evaluate(request) {
        case .reject(let reason):
            return runPureFallback(inputs: inputs, reason: reason, fallback: eagerFallback ?? program.body)
        case .admit(let key):
            return runPureCompiled(inputs: inputs, key: key, program: program)
        }
    }

    public func decodeModelStep(
        model: any LanguageModel,
        tokens: MLXArray,
        cache: [any KVCache],
        state: LMOutput.State? = nil,
        options: CompiledStatefulStepOptions
    ) -> CompiledModelDecodeResult {
        stateBox.capture(from: cache)
        let (attentionSlots, hasUninitialized) = CompiledRecurrentStateBox.attentionSlotCapacities(from: cache)
        reconcileModelCacheState(model: model, attentionSlots: attentionSlots, options: options)
        let request = makeModelRequest(model: model, tokens: tokens, attentionSlots: attentionSlots, options: options)
        switch CompiledStatefulDecodeEligibility.evaluate(request) {
        case .reject(let reason):
            return runModelFallback(model: model, tokens: tokens, cache: cache, state: state, reason: reason)
        case .admit(let key):
            if hasUninitialized {
                return runModelFallback(model: model, tokens: tokens, cache: cache, state: state, reason: .emptyState)
            }
            return runModelCompiled(model: model, tokens: tokens, cache: cache, state: state, key: key)
        }
    }
}

private extension CompiledStatefulDecodeStep {
    func reconcilePureCacheState(options: CompiledStatefulStepOptions, trackedModules: [Module]) {
        guard compiledFn != nil else { return }
        if options.epoch != compiledEpoch, !strictEpochRejection {
            epochInvalidationCount += 1
            invalidate()
            compiledEpoch = options.epoch
            for module in trackedModules {
                BasaltCompiledTraceSeam.invalidateCompiledTraces(in: module)
            }
            return
        }
        if let cached = compiledKey, cached.stateDescriptors != stateBox.shapeDescriptors, !strictShapeStability {
            shapeInvalidationCount += 1
            invalidate()
        }
    }

    func reconcileModelCacheState(
        model: any LanguageModel,
        attentionSlots: [CompiledAttentionSlotCapacity],
        options: CompiledStatefulStepOptions
    ) {
        guard compiledFn != nil else { return }
        let modelModule: Module = model
        if compiledModelRef !== modelModule {
            invalidate()
            return
        }
        if options.epoch != compiledEpoch, !strictEpochRejection {
            epochInvalidationCount += 1
            invalidate()
            compiledEpoch = options.epoch
            BasaltCompiledTraceSeam.invalidateCompiledTraces(in: modelModule)
            return
        }
        if let cached = compiledKey, cached.stateDescriptors != stateBox.shapeDescriptors, !strictShapeStability {
            shapeInvalidationCount += 1
            invalidate()
            return
        }
        if let cached = compiledKey, cached.attentionCursor != attentionSlots.map(\.offset) {
            compiledFn = nil
            compiledKey = nil
            tracedOffsetDeltas = []
        }
    }

    func makePureRequest(
        inputs: [MLXArray],
        options: CompiledStatefulStepOptions,
        trackedModules: [Module]
    ) -> CompiledStatefulDecodeRequest {
        let (batchSize, tokenCount) = Self.extractBatchAndTokens(from: inputs.first)
        let shape = CompiledStatefulDecodeShapeState(
            batchSize: batchSize,
            tokenCount: tokenCount,
            stateDescriptors: stateBox.shapeDescriptors,
            expectedStateDescriptors: compiledFn != nil ? compiledKey?.stateDescriptors : nil
        )
        let untraced = options.overlayCount(including: BasaltCompiledTraceSeam.containsUntracedModule(in: trackedModules))
        let guards = CompiledStatefulDecodeRuntimeGuards(
            activeUntracedOverlayCount: untraced,
            isTraining: options.isTraining || trackedModules.contains { $0.training },
            hasExternalProbe: currentBasaltForwardProbe != nil,
            isGPUDevice: Device.defaultDevice() == .gpu,
            currentEpoch: options.epoch,
            expectedEpoch: compiledFn != nil ? compiledEpoch : nil
        )
        return CompiledStatefulDecodeRequest(family: options.family, shape: shape, guards: guards, limits: options.limits)
    }

    func makeModelRequest(
        model: any LanguageModel,
        tokens: MLXArray,
        attentionSlots: [CompiledAttentionSlotCapacity],
        options: CompiledStatefulStepOptions
    ) -> CompiledStatefulDecodeRequest {
        let (batchSize, tokenCount) = Self.extractBatchAndTokens(from: tokens)
        let shape = CompiledStatefulDecodeShapeState(
            batchSize: batchSize,
            tokenCount: tokenCount,
            stateDescriptors: stateBox.shapeDescriptors,
            expectedStateDescriptors: compiledFn != nil ? compiledKey?.stateDescriptors : nil,
            attentionSlots: attentionSlots
        )
        let untraced = options.overlayCount(including: BasaltCompiledTraceSeam.containsUntracedModule(in: model))
        let guards = CompiledStatefulDecodeRuntimeGuards(
            activeUntracedOverlayCount: untraced,
            isTraining: options.isTraining || model.training,
            hasExternalProbe: currentBasaltForwardProbe != nil,
            isGPUDevice: Device.defaultDevice() == .gpu,
            currentEpoch: options.epoch,
            expectedEpoch: compiledFn != nil ? compiledEpoch : nil
        )
        return CompiledStatefulDecodeRequest(family: options.family, shape: shape, guards: guards, limits: options.limits)
    }
}

private extension CompiledStatefulDecodeStep {
    func runPureFallback(
        inputs: [MLXArray],
        reason: CompiledStatefulDecodeRejection,
        fallback: PureStatefulStepBody
    ) -> CompiledStatefulStepResult {
        eagerFallbackCount += 1
        lastRejection = reason
        let res = fallback(inputs, stateBox.currentStates())
        stateBox.replaceStates(res.nextStates)
        return CompiledStatefulStepResult(
            outputs: res.outputs,
            updatedStates: res.nextStates,
            executedCompiled: false,
            rejectionReason: reason
        )
    }

    func needsCompilation(for key: CompiledStatefulDecodeKey, program: PureStatefulProgram? = nil) -> Bool {
        compiledFn == nil || compiledKey != key || compiledProgram !== program || compiledReturnsState != returnUpdatedState
    }

    func runPureCompiled(
        inputs: [MLXArray],
        key: CompiledStatefulDecodeKey,
        program: PureStatefulProgram
    ) -> CompiledStatefulStepResult {
        if needsCompilation(for: key, program: program) {
            if compiledFn != nil { invalidate() }
            var compileInputs: [any Updatable] = [stateBox]
            for module in program.trackedModules { compileInputs.append(module) }
            let box = stateBox
            let includeState = returnUpdatedState
            compiledFn = MLX.compile(inputs: compileInputs, outputs: [box], shapeless: false) { [unowned box] stepArgs in
                let result = program.body(stepArgs, box.currentStates())
                box.replaceStates(result.nextStates)
                return includeState ? (result.outputs + result.nextStates) : result.outputs
            }
            compiledProgram = program
            compiledReturnsState = includeState
            compiledKey = key
            compiledEpoch = key.epoch
            compilationCount += 1
        }
        guard let runner = compiledFn else {
            return runPureFallback(inputs: inputs, reason: .emptyState, fallback: program.body)
        }
        let (outputs, updatedStates) = splitOutputsAndStates(raw: runner(inputs))
        compiledExecutionCount += 1
        lastRejection = nil
        return CompiledStatefulStepResult(
            outputs: outputs,
            updatedStates: updatedStates,
            executedCompiled: true,
            rejectionReason: nil
        )
    }
}

private extension CompiledStatefulDecodeStep {
    func runModelFallback(
        model: any LanguageModel,
        tokens: MLXArray,
        cache: [any KVCache],
        state: LMOutput.State?,
        reason: CompiledStatefulDecodeRejection
    ) -> CompiledModelDecodeResult {
        eagerFallbackCount += 1
        lastRejection = reason
        let output = model(LMInput.Text(tokens: tokens), cache: cache, state: state)
        stateBox.capture(from: cache)
        return CompiledModelDecodeResult(
            output: output,
            updatedStates: stateBox.currentStates(),
            executedCompiled: false,
            rejectionReason: reason
        )
    }

    func runModelCompiled(
        model: any LanguageModel,
        tokens: MLXArray,
        cache: [any KVCache],
        state: LMOutput.State?,
        key: CompiledStatefulDecodeKey
    ) -> CompiledModelDecodeResult {
        if needsCompilation(for: key) {
            if compiledFn != nil { invalidate() }
            installModelRunner(model: model, key: key)
        }
        guard let runner = compiledFn else {
            return runModelFallback(model: model, tokens: tokens, cache: cache, state: state, reason: .emptyState)
        }
        let beforeOffsets = cache.map(\.offset)
        activeCache = cache
        activeInputState = state
        activeTracedOutputState = state
        didTraceCurrentCall = false
        defer {
            activeCache = []
            activeInputState = nil
            activeTracedOutputState = nil
            didTraceCurrentCall = false
        }
        let raw = runner([tokens])
        if didTraceCurrentCall {
            tracedOffsetDeltas = zip(cache, beforeOffsets).map { $0.offset - $1 }
        } else if tracedOffsetDeltas.count == cache.count {
            Self.advanceCacheOffsets(cache, by: tracedOffsetDeltas)
        }
        guard let logits = raw.first else {
            return runModelFallback(model: model, tokens: tokens, cache: cache, state: state, reason: .emptyState)
        }
        let updatedStates = returnUpdatedState ? Array(raw.dropFirst()) : stateBox.currentStates()
        let outState = activeTracedOutputState
        compiledExecutionCount += 1
        lastRejection = nil
        return CompiledModelDecodeResult(
            output: LMOutput(logits: logits, state: outState),
            updatedStates: updatedStates,
            executedCompiled: true,
            rejectionReason: nil
        )
    }

    func installModelRunner(model: any LanguageModel, key: CompiledStatefulDecodeKey) {
        let modelModule: Module = model
        let box = stateBox
        let includeState = returnUpdatedState
        compiledFn = MLX.compile(inputs: [box, modelModule], outputs: [box], shapeless: false) { [unowned self, unowned box] stepArgs in
            self.didTraceCurrentCall = true
            let out = model(LMInput.Text(tokens: stepArgs[0]), cache: self.activeCache, state: self.activeInputState)
            self.activeTracedOutputState = out.state
            box.capture(from: self.activeCache)
            let nextStates = box.currentStates()
            return includeState ? ([out.logits] + nextStates) : [out.logits]
        }
        compiledKey = key
        compiledEpoch = key.epoch
        compiledModelRef = modelModule
        compiledReturnsState = includeState
        compilationCount += 1
    }

    func splitOutputsAndStates(raw: [MLXArray]) -> (outputs: [MLXArray], updatedStates: [MLXArray]) {
        guard returnUpdatedState else { return (raw, stateBox.currentStates()) }
        let count = stateBox.stateCount
        guard raw.count >= count else { return (raw, stateBox.currentStates()) }
        let split = raw.count - count
        return (Array(raw[..<split]), Array(raw[split...]))
    }

    static func extractBatchAndTokens(from tensor: MLXArray?) -> (batchSize: Int, tokenCount: Int) {
        guard let tensor else { return (0, 0) }
        switch tensor.ndim {
        case 1: return (1, tensor.dim(0))
        case 2...: return (tensor.dim(0), tensor.dim(1))
        default: return (0, 0)
        }
    }

    static func advanceCacheOffsets(_ caches: [any KVCache], by deltas: [Int]) {
        for (cache, delta) in zip(caches, deltas) where delta > 0 {
            if let rwkv = cache as? RWKV7LayerCache {
                rwkv.advance(by: delta)
            } else if let gdn = cache as? Qwen4GDNCache {
                gdn.advance(delta)
            } else if let nemotron = cache as? NemotronMambaCache {
                nemotron.offset += delta
            } else if let arrays = cache as? ArraysCache {
                arrays.offset += delta
            }
        }
    }
}
