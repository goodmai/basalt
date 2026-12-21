import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class FWEMInjectedEmbedding: Embedding {
    public let wrapped: Embedding
    public var runtime: FWEMRuntime?
    private var pendingEmbeddings: MLXArray?

    public init(wrapping wrapped: Embedding) {
        self.wrapped = wrapped
        super.init(weight: wrapped.weight)
    }

    public override var shape: (Int, Int) {
        wrapped.shape
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let injected = pendingEmbeddings {
            pendingEmbeddings = nil
            return injected
        }
        return wrapped(x)
    }

    public override func asLinear(_ x: MLXArray) -> MLXArray {
        wrapped.asLinear(x)
    }

    public func withInjectedEmbeddings<T>(_ embeddings: MLXArray, body: () throws -> T) rethrows -> T {
        pendingEmbeddings = embeddings
        defer { pendingEmbeddings = nil }
        return try body()
    }

    public static func measureTokenEmbeddingRMS(_ embedding: Embedding, sampleCount: Int = 256) -> Float {
        let (vocabSize, _) = embedding.shape
        let count = max(1, min(vocabSize, sampleCount))
        let ids = MLXArray((0 ..< count).map(Int32.init))
        let rows = embedding(ids).asType(.float32)
        let rms = mean(sqrt(mean(rows * rows, axis: -1)))
        eval(rms)
        let value = rms.item(Float.self)
        return value.isFinite && value > 0 ? value : 1.0
    }
}

public struct FWEMGenerationResult: Sendable, Equatable {
    public let tokenIDs: [Int]
    public let memoryReads: Int
    public let memoryWrites: Int
    public let evictedTokens: Int
    public let gateOpenRate: Double
}

public struct FWEMRequestContext: Sendable, Equatable {
    public let enabled: Bool
    public let namespace: String?
    public let allowStore: Bool

    public init(enabled: Bool = true, namespace: String?, allowStore: Bool) {
        self.enabled = enabled
        self.namespace = namespace
        self.allowStore = allowStore
    }

    @TaskLocal public static var current: FWEMRequestContext?

    public static func withContext<T>(_ context: FWEMRequestContext?, body: () throws -> T) rethrows -> T {
        try $current.withValue(context, operation: body)
    }
}

public struct FWEMRuntimeSpec: Sendable, Equatable {
    public let config: FWEMCheckpointConfig
    public let geometry: FWEMValidatedGeometry
    public let options: FWEMRuntimeOptions
    public let readLimits: FWEMReadLimits

    public init(
        config: FWEMCheckpointConfig,
        geometry: FWEMValidatedGeometry,
        options: FWEMRuntimeOptions,
        readLimits: FWEMReadLimits
    ) {
        self.config = config
        self.geometry = geometry
        self.options = options
        self.readLimits = readLimits
    }
}

public struct FWEMAttachedBackbone {
    public let embeddingPath: String
    public let injectedEmbedding: FWEMInjectedEmbedding
    public let tokenEmbeddingRMS: Float
    public let loraApplied: Bool

    public init(
        embeddingPath: String,
        injectedEmbedding: FWEMInjectedEmbedding,
        tokenEmbeddingRMS: Float,
        loraApplied: Bool
    ) {
        self.embeddingPath = embeddingPath
        self.injectedEmbedding = injectedEmbedding
        self.tokenEmbeddingRMS = tokenEmbeddingRMS
        self.loraApplied = loraApplied
    }
}

public final class FWEMRuntime {
    public let config: FWEMCheckpointConfig
    public let geometry: FWEMValidatedGeometry
    public let options: FWEMRuntimeOptions
    public let readLimits: FWEMReadLimits
    public let writer: FWEMWriterModule
    public let reader: FWEMReaderModule
    public let embeddingPath: String
    public weak var injectedEmbedding: FWEMInjectedEmbedding?
    public let tokenEmbeddingRMS: Float
    public let sessionStore: FWEMSessionStore
    public let loraApplied: Bool

    public private(set) var totalWrites: Int = 0
    public private(set) var totalReads: Int = 0
    public private(set) var totalEvictedTokens: Int = 0
    public private(set) var lastGateOpenRate: Double = 0

    public init(
        spec: FWEMRuntimeSpec,
        writer: FWEMWriterModule,
        reader: FWEMReaderModule,
        backbone: FWEMAttachedBackbone
    ) {
        self.config = spec.config
        self.geometry = spec.geometry
        self.options = spec.options
        self.readLimits = spec.readLimits
        self.writer = writer
        self.reader = reader
        self.embeddingPath = backbone.embeddingPath
        self.injectedEmbedding = backbone.injectedEmbedding
        self.tokenEmbeddingRMS = backbone.tokenEmbeddingRMS
        self.sessionStore = FWEMSessionStore(
            geometry: spec.geometry,
            precision: spec.options.statePrecision,
            maxSessions: spec.options.maxSessions
        )
        self.loraApplied = backbone.loraApplied
        backbone.injectedEmbedding.runtime = self
    }

    public static func attached(to model: any LanguageModel) -> FWEMRuntime? {
        for (_, module) in model.namedModules() {
            if let injected = module as? FWEMInjectedEmbedding {
                return injected.runtime
            }
        }
        return nil
    }

    public var effectiveMaxReads: Int { readLimits.maxReads }
    public var effectiveAnswerReads: Int { readLimits.answerReads }

    public func makeGateState() -> FWEMReadGateState {
        FWEMReadGateState(
            maxConsecutiveReads: readLimits.maxReads,
            maxAnswerReads: readLimits.answerReads,
            gateThreshold: options.gateThreshold
        )
    }

    public func recordReadStats(reads: Int, openRate: Double) {
        let added = max(0, reads)
        let (sum, overflow) = totalReads.addingReportingOverflow(added)
        totalReads = overflow ? Int.max : sum
        lastGateOpenRate = openRate
    }

    public func telemetrySnapshot() -> FWEMTelemetrySnapshot {
        let summary = sessionStore.summaryMetrics()
        var snapshot = FWEMTelemetrySnapshot()
        snapshot.activeSessions = sessionStore.activeSessionCount
        snapshot.totalWrites = totalWrites
        snapshot.totalReads = totalReads
        snapshot.totalEvictedTokens = totalEvictedTokens
        snapshot.memoryBytes = sessionStore.totalMemoryBytes
        snapshot.lastGateOpenRate = lastGateOpenRate
        snapshot.maxWeightFrobeniusNorm = summary.maxNorm
        snapshot.allWeightsFinite = summary.allFinite
        return snapshot
    }

    public func detach(from model: any LanguageModel) {
        if let injected = injectedEmbedding {
            injected.runtime = nil
            PHMAdapterApplicator.updateLeafModules(in: model, updates: [(embeddingPath, injected.wrapped)])
        }
        if loraApplied {
            _ = PHMAdapterApplicator.revert(in: model)
        }
        model.invalidateCompiledTraces()
    }

    func normalizedSessionKey(_ namespace: String?) -> String? {
        guard let namespace else { return nil }
        let trimmed = namespace.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    func noteWrites(_ count: Int, evictedTokens: Int) {
        let (nextW, wOverflow) = totalWrites.addingReportingOverflow(max(0, count))
        let (nextE, eOverflow) = totalEvictedTokens.addingReportingOverflow(max(0, evictedTokens))
        totalWrites = wOverflow ? Int.max : nextW
        totalEvictedTokens = eOverflow ? Int.max : nextE
    }
}

extension FWEMRuntime {
    public func writeChunk(
        on model: any LanguageModel,
        tokenIds: [Int],
        namespace: String?,
        allowStore: Bool = true
    ) throws(BasaltError) {
        guard !tokenIds.isEmpty, allowStore, let key = normalizedSessionKey(namespace) else { return }
        var state = sessionStore.stateForWrite(namespace: key)
        let fp = FWEMChunkFingerprint.compute(tokens: tokenIds[...])
        try applyWritePass(on: model, tokenIds: tokenIds, fingerprint: fp, into: &state)
        sessionStore.update(state, for: key)
        noteWrites(1, evictedTokens: tokenIds.count)
    }

    func applyWritePass(
        on model: any LanguageModel,
        tokenIds: [Int],
        fingerprint: FWEMChunkFingerprint? = nil,
        into state: inout FWEMMemoryState
    ) throws(BasaltError) {
        guard let injected = injectedEmbedding else {
            throw .inferenceHardwareFailure(reason: "FWEM runtime is detached from its backbone embedding")
        }
        let tokenArray = MLXArray(tokenIds.map(Int32.init)).expandedDimensions(axis: 0)
        let chunkEmbeds = injected.wrapped(tokenArray)
        let weightEmbeds = writer.embedWeights(state.concatenatedNeuronWeights(), targetRMS: tokenEmbeddingRMS)
            .expandedDimensions(axis: 0)
            .asType(chunkEmbeds.dtype)
        let combined = concatenated([chunkEmbeds, weightEmbeds], axis: 1)
        let totalLen = tokenIds.count + geometry.neuronCount
        let dummyTokens = MLXArray.zeros([1, totalLen], type: Int32.self)
        let writeCache: [any KVCache]
        do {
            writeCache = try model.newCache(parameters: nil)
        } catch {
            throw .inferenceHardwareFailure(reason: "FWEM failed to allocate write cache: \(error)")
        }
        var lmState = LMOutput.State()
        lmState[mtpEmitFlagKey] = true
        let output = injected.withInjectedEmbeddings(combined) {
            model(LMInput.Text(tokens: dummyTokens), cache: writeCache, state: lmState)
        }
        guard let hidden = output.state?[mtpLastHiddenStatesKey] else {
            throw .inferenceHardwareFailure(
                reason: "Backbone model did not emit hidden states for FWEM write pass (missing mtpLastHiddenStatesKey)"
            )
        }
        let weightHidden = hidden[0..., tokenIds.count ..< totalLen, 0...]
        let deltaW = writer.predictDelta(weightHidden)
        state.applyResidualUpdate(deltaW, evictedTokens: tokenIds.count, chunkFingerprint: fingerprint)
    }

    public func prepareMemoryForPrompt(
        on model: any LanguageModel,
        promptTokens: [Int],
        namespace: String?,
        allowStore: Bool
    ) throws(BasaltError) -> (memory: FWEMMemoryState, retainedTokens: [Int], writes: Int, evicted: Int) {
        let plan = FWEMEvictionPlanner.plan(
            tokenCount: promptTokens.count,
            activeWindow: options.activeWindow,
            evictChunkSize: options.evictChunkSize
        )
        let sessionKey = allowStore ? normalizedSessionKey(namespace) : nil
        let plannedPrints = plan.evictedChunks.map { FWEMChunkFingerprint.compute(tokens: promptTokens[$0]) }
        var memory = sessionKey.map { sessionStore.stateForWrite(namespace: $0) }
            ?? FWEMMemoryState.empty(geometry: geometry, precision: options.statePrecision)
        let startIdx = resolveCommittedPrefix(existing: memory.committedChunks, planned: plannedPrints)
        if startIdx == 0 && !memory.committedChunks.isEmpty {
            memory = FWEMMemoryState.empty(geometry: geometry, precision: options.statePrecision)
            if plannedPrints.isEmpty, let sessionKey {
                sessionStore.reset(namespace: sessionKey)
            }
        }
        var writes = 0
        var evicted = 0
        for idx in startIdx ..< plan.evictedChunks.count {
            let chunk = Array(promptTokens[plan.evictedChunks[idx]])
            try applyWritePass(on: model, tokenIds: chunk, fingerprint: plannedPrints[idx], into: &memory)
            writes += 1
            evicted += chunk.count
        }
        if writes > 0 {
            noteWrites(writes, evictedTokens: evicted)
            if let sessionKey {
                sessionStore.update(memory, for: sessionKey)
            }
        }
        return (memory, Array(promptTokens[plan.retainedWindow]), writes, evicted)
    }

    private func resolveCommittedPrefix(
        existing: [FWEMChunkFingerprint],
        planned: [FWEMChunkFingerprint]
    ) -> Int {
        guard !existing.isEmpty, existing.count <= planned.count else { return 0 }
        for idx in 0 ..< existing.count {
            if existing[idx] != planned[idx] { return 0 }
        }
        return existing.count
    }
}

extension FWEMRuntime {
    private struct DecodeLimits {
        let maxNewTokens: Int
        let writes: Int
        let evicted: Int
        let eosTokenIDs: Set<Int>
    }

    public func prepareAndGenerate(
        on model: any LanguageModel,
        promptTokens: [Int],
        namespace: String?,
        maxNewTokens: Int,
        eosTokenIDs: Set<Int> = [],
        allowStore: Bool = true
    ) throws(BasaltError) -> FWEMGenerationResult {
        guard !promptTokens.isEmpty, maxNewTokens > 0 else {
            return FWEMGenerationResult(tokenIDs: [], memoryReads: 0, memoryWrites: 0, evictedTokens: 0, gateOpenRate: 0)
        }
        let prepared = try prepareMemoryForPrompt(
            on: model, promptTokens: promptTokens, namespace: namespace, allowStore: allowStore
        )
        let decodeCache: [any KVCache]
        do {
            decodeCache = try model.newCache(parameters: nil)
        } catch {
            throw .inferenceHardwareFailure(reason: "FWEM failed to allocate decode cache: \(error)")
        }
        var lmState = LMOutput.State()
        lmState[mtpEmitFlagKey] = true
        let retainedArray = MLXArray(prepared.retainedTokens.map(Int32.init)).expandedDimensions(axis: 0)
        let prefillOutput = model(LMInput.Text(tokens: retainedArray), cache: decodeCache, state: lmState)
        if let nextState = prefillOutput.state { lmState = nextState }
        lmState[mtpEmitFlagKey] = true
        return try runDecodeLoop(
            on: model,
            initialOutput: prefillOutput,
            cache: decodeCache,
            lmState: &lmState,
            memory: prepared.memory,
            limits: DecodeLimits(
                maxNewTokens: maxNewTokens,
                writes: prepared.writes,
                evicted: prepared.evicted,
                eosTokenIDs: eosTokenIDs
            )
        )
    }

    private func runDecodeLoop(
        on model: any LanguageModel,
        initialOutput: LMOutput,
        cache: [any KVCache],
        lmState: inout LMOutput.State,
        memory: FWEMMemoryState,
        limits: DecodeLimits
    ) throws(BasaltError) -> FWEMGenerationResult {
        guard let injected = injectedEmbedding else {
            throw .inferenceHardwareFailure(reason: "FWEM runtime is detached from its backbone embedding")
        }
        var output = initialOutput
        var gate = makeGateState()
        var generated: [Int] = []
        generated.reserveCapacity(min(limits.maxNewTokens, 4096))
        let (stepSum, stepOverflow) = limits.maxNewTokens.addingReportingOverflow(readLimits.answerReads)
        let maxSteps = stepOverflow ? Int.max : stepSum
        var step = 0
        while generated.count < limits.maxNewTokens, step < maxSteps {
            step += 1
            guard let hidden = output.state?[mtpLastHiddenStatesKey] else {
                throw .inferenceHardwareFailure(reason: "Backbone model did not emit hidden states during FWEM decode")
            }
            let hLast = hidden[0, hidden.dim(1) - 1, 0...]
            let gateVal = reader.gateLogit(hiddenState: hLast).asType(.float32)
            eval(gateVal)
            switch gate.step(gateLogit: gateVal.item(Float.self)) {
            case .readMemoryToken:
                let memEmbed = reader.readMemoryToken(
                    hiddenState: hLast, memory: memory, targetRMS: tokenEmbeddingRMS
                ).reshaped([1, 1, geometry.hiddenSize]).asType(hLast.dtype)
                let dummy = MLXArray.zeros([1, 1], type: Int32.self)
                output = injected.withInjectedEmbeddings(memEmbed) {
                    model(LMInput.Text(tokens: dummy), cache: cache, state: lmState)
                }
            case .emitTextToken:
                let nextTokenArr = argMax(output.logits[0, output.logits.dim(1) - 1, 0...], axis: -1)
                eval(nextTokenArr)
                let nextToken = Int(nextTokenArr.item(Int32.self))
                generated.append(nextToken)
                if limits.eosTokenIDs.contains(nextToken) || generated.count >= limits.maxNewTokens { break }
                output = model(LMInput.Text(tokens: MLXArray([Int32(nextToken)]).reshaped([1, 1])), cache: cache, state: lmState)
            }
            if let nextState = output.state { lmState = nextState }
            lmState[mtpEmitFlagKey] = true
        }
        recordReadStats(reads: gate.totalReads, openRate: gate.gateOpenRate)
        return FWEMGenerationResult(
            tokenIDs: generated,
            memoryReads: gate.totalReads,
            memoryWrites: limits.writes,
            evictedTokens: limits.evicted,
            gateOpenRate: gate.gateOpenRate
        )
    }
}
