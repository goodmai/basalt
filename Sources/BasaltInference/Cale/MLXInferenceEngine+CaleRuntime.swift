import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct CaleBucketSnapshot: Sendable {
    let gateUpWeight: DetachedTensorSnapshot
    let gateUpScales: DetachedTensorSnapshot?
    let gateUpBiases: DetachedTensorSnapshot?
    let downWeight: DetachedTensorSnapshot
    let downScales: DetachedTensorSnapshot?
    let downBiases: DetachedTensorSnapshot?
    let activeMask: DetachedTensorSnapshot
    let bits: Int?
    let groupSize: Int?
    let downTranspose: Bool

    static func capture(_ bucket: RaggedExpertBucket) -> CaleBucketSnapshot {
        CaleBucketSnapshot(
            gateUpWeight: DetachedTensorSnapshot.capture(bucket.gateUpWeight),
            gateUpScales: bucket.gateUpScales.map(DetachedTensorSnapshot.capture),
            gateUpBiases: bucket.gateUpBiases.map(DetachedTensorSnapshot.capture),
            downWeight: DetachedTensorSnapshot.capture(bucket.downWeight),
            downScales: bucket.downScales.map(DetachedTensorSnapshot.capture),
            downBiases: bucket.downBiases.map(DetachedTensorSnapshot.capture),
            activeMask: DetachedTensorSnapshot.capture(bucket.activeMask),
            bits: bucket.bits,
            groupSize: bucket.groupSize,
            downTranspose: bucket.downTranspose
        )
    }

    func materialize() -> RaggedExpertBucket {
        if let guS = gateUpScales, let guB = gateUpBiases, let dnS = downScales, let dnB = downBiases,
           let bits, let groupSize {
            return RaggedExpertBucket(
                gateUpWeight: gateUpWeight.materialize(),
                gateUpQuant: RaggedAffineQuantParams(scales: guS.materialize(), biases: guB.materialize(), bits: bits, groupSize: groupSize),
                downWeight: downWeight.materialize(),
                downQuant: RaggedAffineQuantParams(scales: dnS.materialize(), biases: dnB.materialize(), bits: bits, groupSize: groupSize),
                activeMask: activeMask.materialize(),
                downTranspose: downTranspose
            )
        }
        return RaggedExpertBucket(
            gateUpWeight: gateUpWeight.materialize(),
            downWeight: downWeight.materialize(),
            activeMask: activeMask.materialize(),
            downTranspose: downTranspose
        )
    }
}

enum CaleLayerBackup: Sendable {
    case bucketed(
        buckets: [CaleBucketSnapshot],
        expertBucketIndex: DetachedTensorSnapshot,
        expertRemap: DetachedTensorSnapshot,
        hiddenSize: Int,
        bias: DetachedTensorSnapshot?,
        liveExpertMask: DetachedTensorSnapshot?,
        sharedExpertDownDelta: DetachedTensorSnapshot?
    )
    case sparseSwitch(parameters: [String: DetachedTensorSnapshot])
}

struct CaleCartridgeRollbackRecord: Sendable {
    let token: UInt64
    let previousAlias: String?
    let previousFence: String?
    let qwen4Layers: [Int: CaleLayerBackup]
    let denseParameters: [String: DetachedTensorSnapshot]
    let previousReadout: MicroJevCartridge?
}

public struct CaleCartridgeApplyReceipt: Sendable, Equatable {
    public let rollbackToken: UInt64
    public let appliedKind: String
    public let updatedCount: Int
    public let cacheFence: Int
    public let weightRevision: UInt64
}

extension MLXInferenceEngine {
    public func activeCaleCartridgeState() -> (alias: String?, fence: String?, cacheFence: Int, weightRevision: UInt64) {
        (modelFacts.caleActiveCartridge, modelFacts.caleCartridgeFence, modelFacts.cacheFence, modelFacts.weightRevision)
    }

    public func promptCacheNodeCount() -> Int {
        promptCaches.roots.values.reduce(0) { $0 + $1.children.count } + promptCaches.leafCount
    }

    public func configureMicroJevHead(_ head: MicroJevLinearHead?) {
        record(.learned(modelEpoch) { $0.microJevHead = head })
    }

    @discardableResult
    public func loadMicroJevHead(from fileURL: URL, allowedRoots: [URL]) throws(BasaltError) -> MicroJevLinearHead {
        let data = try VerifyPathPolicy.readRegularFile(fileURL.path, allowedRoots: allowedRoots, maxBytes: 16 * 1024 * 1024)
        let head: MicroJevLinearHead
        do { head = try JSONDecoder().decode(MicroJevLinearHead.self, from: data) }
        catch { throw .modelConfigurationInvalid(path: fileURL.path, reason: "invalid micro-jev head JSON: \(error.localizedDescription)") }
        configureMicroJevHead(head)
        return head
    }

    func checkGenerationSelection(_ request: borrowing GenerationRequest) throws(BasaltError) {
        try checkAdapter(request.adapter)
        try request.requiredCaleFence?.validate(current: modelFacts.caleCartridgeFence)
        if let marlin = request.marlinMemory {
            _ = try marlin.validated()
            try configuration.marlinExecutionModeState(requestSpeculativeLookup: request.speculativeLookup)
                .validate(marlin: marlin)
        }
    }

    func finishCaleRollback(_ state: CaleSwapState) {
        guard container != nil, !modelFacts.switchingAdapter, modelFacts.calePendingRollback == nil,
              state.activeAlias == modelFacts.caleActiveCartridge else { return }
        record(.learned(modelEpoch) { $0.caleCartridgeFence = state.kvCacheFenceKey })
    }

    public func invalidateCaleRuntimeCaches(fence: String? = nil) async {
        let currentEpoch = modelEpoch
        if let container {
            await container.perform { context in
                context.model.invalidateCompiledTraces()
            }
        }
        guard modelEpoch == currentEpoch else { return }
        weightsChanged { facts in
            if let fence { facts.caleCartridgeFence = fence }
        }
        Memory.clearCache()
    }

    public func applyCaleCartridge(
        entry: CaleCartridgeEntry,
        fileURL: URL,
        checkpointRoot: URL
    ) async throws(BasaltError) -> CaleCartridgeApplyReceipt {
        guard let container else { throw .modelNotLoaded }
        try checkAdapterIdle()
        guard launches.isEmpty, leases.isEmpty, modelFacts.calePendingRollback == nil else {
            throw .serverBusy(retryAfterSeconds: 1)
        }
        guard !Task.isCancelled else { throw .cancelled }
        let epoch = modelEpoch
        caleSwapSequence &+= 1
        let token = caleSwapSequence
        record(.learned(epoch) { $0.switchingAdapter = true })
        defer {
            record(.learned(epoch) { facts in
                if facts.calePendingRollback == nil { facts.switchingAdapter = false }
            })
        }
        let previousAlias = modelFacts.caleActiveCartridge
        let previousFence = modelFacts.caleCartridgeFence
        let swapContext = CartridgeSwapContext(
            entry: entry, fileURL: fileURL, checkpointRoot: checkpointRoot,
            token: token, previousAlias: previousAlias, previousFence: previousFence
        )
        let outcome = try await Self.labRun(container, "cale cartridge swap '\(entry.alias)'") { context in
            try Self.installCartridge(swapContext, on: context.model)
        }
        guard modelEpoch == epoch, self.container === container else {
            throw .inferenceError("cale: model changed during cartridge swap '\(entry.alias)'")
        }
        weightsChanged { facts in
            facts.caleActiveCartridge = entry.alias
            facts.calePendingRollback = outcome.rollback
        }
        Memory.clearCache()
        return CaleCartridgeApplyReceipt(
            rollbackToken: token,
            appliedKind: outcome.kind,
            updatedCount: outcome.updatedCount,
            cacheFence: modelFacts.cacheFence,
            weightRevision: modelFacts.weightRevision
        )
    }

    public func commitCaleCartridgeSwap(token: UInt64, fence: String) async {
        guard modelFacts.calePendingRollback?.token == token else { return }
        record(.learned(modelEpoch) { facts in
            facts.calePendingRollback = nil
            facts.switchingAdapter = false
            facts.caleCartridgeFence = fence
        })
        Memory.clearCache()
    }

    public func rollbackCaleCartridgeSwap(token: UInt64) async {
        await withTaskCancellationShield {
            guard let record = modelFacts.calePendingRollback, record.token == token, let container else { return }
            let epoch = modelEpoch
            self.record(.learned(epoch) { $0.calePendingRollback = nil })
            do {
                try await Self.labRun(container, "cale cartridge rollback") { context in
                    try Self.restoreCartridgeRollback(record, on: context.model)
                }
            } catch {
                guard modelEpoch == epoch, self.container === container else { return }
                logger.error("Cale rollback failed, unloading inconsistent model: \(error.localizedDescription)")
                dropPromptCaches()
                await unloadCurrentModel()
                return
            }
            guard modelEpoch == epoch, self.container === container else { return }
            weightsChanged { facts in
                facts.caleActiveCartridge = record.previousAlias
                facts.caleCartridgeFence = record.previousFence
                facts.switchingAdapter = false
            }
            Memory.clearCache()
        }
    }
}

private extension MLXInferenceEngine {
    struct CartridgeSwapContext: Sendable {
        let entry: CaleCartridgeEntry
        let fileURL: URL
        let checkpointRoot: URL
        let token: UInt64
        let previousAlias: String?
        let previousFence: String?
    }

    struct CartridgeInstallOutcome: Sendable {
        let kind: String
        let updatedCount: Int
        let rollback: CaleCartridgeRollbackRecord
    }

    static func installCartridge(
        _ ctx: CartridgeSwapContext,
        on model: any LanguageModel
    ) throws(BasaltError) -> CartridgeInstallOutcome {
        if let qwen4 = model as? Qwen4ExpModel,
           let layout = try CaleNativeLoader.cartridgeLayout(for: ctx.fileURL, under: ctx.checkpointRoot, entry: ctx.entry) {
            return try installBucketedCartridge(qwen4: qwen4, layout: layout, ctx: ctx)
        }
        guard ctx.entry.manifestSHA256 == nil else {
            throw .modelConfigurationInvalid(path: ctx.fileURL.path, reason: "Missing Micro-Jev cartridge layout")
        }
        return try installParameterCartridge(ctx, on: model)
    }

    static func installBucketedCartridge(
        qwen4: Qwen4ExpModel,
        layout: CaleLoadedLayout,
        ctx: CartridgeSwapContext
    ) throws(BasaltError) -> CartridgeInstallOutcome {
        try layout.verifyReadout(for: ctx.entry)
        let previousReadout = qwen4.activeMicroJev
        let directory = layout.manifestURL.deletingLastPathComponent()
        let payload = try CaleNativeLoader.loadBucketedLayers(from: directory, layout: layout, scope: .cartridge)
        var backups: [Int: CaleLayerBackup] = [:]
        for idx in payload.bucketedLayers.keys.sorted() {
            guard idx >= 0, idx < qwen4.model.layers.count else { continue }
            let mlp = qwen4.model.layers[idx].mlp
            if let existingCale = mlp as? CaleQwen4SparseMoeBlock {
                let b = existingCale.bucketedMLP
                backups[idx] = .bucketed(
                    buckets: b.buckets.map(CaleBucketSnapshot.capture),
                    expertBucketIndex: DetachedTensorSnapshot.capture(b.expertBucketIndex),
                    expertRemap: DetachedTensorSnapshot.capture(b.expertRemap),
                    hiddenSize: b.hiddenSize,
                    bias: b.bias.map(DetachedTensorSnapshot.capture),
                    liveExpertMask: existingCale.liveExpertMask.map(DetachedTensorSnapshot.capture),
                    sharedExpertDownDelta: existingCale.sharedExpertDownDelta.map(DetachedTensorSnapshot.capture)
                )
            } else if let sparse = mlp as? Qwen4ExpSparseMoeBlock {
                var snap: [String: DetachedTensorSnapshot] = [:]
                for (k, v) in sparse.switchMLP.parameters().flattened() {
                    guard CaleNativeLoader.realFloatDTypes.contains(v.dtype) else {
                        throw .modelConfigurationInvalid(path: ctx.fileURL.path, reason: "cale: packed switch weights require a matching rollback module")
                    }
                    snap[k] = DetachedTensorSnapshot.capture(v)
                }
                backups[idx] = .sparseSwitch(parameters: snap)
            }
        }
        guard backups.count == payload.bucketedLayers.count else {
            throw .modelConfigurationInvalid(path: ctx.fileURL.path, reason: "cale: cartridge requires an existing sparse MoE layer at every selected index")
        }
        let summary = try qwen4.applyCalePayload(payload, scope: .cartridge)
        let rollback = CaleCartridgeRollbackRecord(
            token: ctx.token, previousAlias: ctx.previousAlias, previousFence: ctx.previousFence,
            qwen4Layers: backups, denseParameters: [:], previousReadout: previousReadout
        )
        return CartridgeInstallOutcome(kind: "bucketed_moe", updatedCount: summary.attachedLayerIndices.count, rollback: rollback)
    }
}

private extension MLXInferenceEngine {
    static func installParameterCartridge(
        _ ctx: CartridgeSwapContext,
        on model: any LanguageModel
    ) throws(BasaltError) -> CartridgeInstallOutcome {
        let loaded: [String: MLXArray]
        do { loaded = try MLX.loadArrays(url: ctx.fileURL) }
        catch { throw .weightsCorrupted(path: ctx.fileURL.path, reason: "cale: cannot decode cartridge safetensors: \(error.localizedDescription)") }
        guard !loaded.isEmpty else {
            throw .weightsCorrupted(path: ctx.fileURL.path, reason: "cale: cartridge safetensors is empty")
        }
        let existing = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var backups: [String: DetachedTensorSnapshot] = [:]
        var updates: [(String, MLXArray)] = []
        for key in loaded.keys.sorted() {
            guard let incoming = loaded[key] else { continue }
            guard let current = existing[key] else {
                throw .modelConfigurationInvalid(path: ctx.fileURL.path, reason: "cale: cartridge '\(ctx.entry.alias)' tensor '\(key)' not found on resident model")
            }
            guard incoming.shape == current.shape else {
                throw .modelConfigurationInvalid(path: ctx.fileURL.path, reason: "cale: cartridge '\(ctx.entry.alias)' tensor '\(key)' shape \(incoming.shape) != \(current.shape)")
            }
            let floats = CaleNativeLoader.realFloatDTypes
            guard incoming.dtype == current.dtype || (floats.contains(incoming.dtype) && floats.contains(current.dtype)) else {
                throw .modelConfigurationInvalid(path: ctx.fileURL.path, reason: "cale: incompatible cartridge dtype for '\(key)'")
            }
            let replacement = MLX.stopGradient(incoming.asType(current.dtype))
            if floats.contains(current.dtype) {
                let finite = MLX.isFinite(replacement.asType(.float32)).all()
                MLX.eval(finite)
                guard finite.item(Bool.self) else {
                    throw .weightsCorrupted(path: ctx.fileURL.path, reason: "cale: cartridge '\(ctx.entry.alias)' tensor '\(key)' is non-finite")
                }
            }
            backups[key] = DetachedTensorSnapshot.capture(current)
            updates.append((key, replacement))
        }
        eval(updates.map(\.1))
        let previousReadout = (model as? Qwen4ExpModel)?.activeMicroJev
        model.update(parameters: ModuleParameters.unflattened(updates))
        model.invalidateCompiledTraces()
        let rollback = CaleCartridgeRollbackRecord(
            token: ctx.token, previousAlias: ctx.previousAlias, previousFence: ctx.previousFence,
            qwen4Layers: [:], denseParameters: backups, previousReadout: previousReadout
        )
        return CartridgeInstallOutcome(kind: "resident_parameters", updatedCount: updates.count, rollback: rollback)
    }

    static func restoreCartridgeRollback(_ record: CaleCartridgeRollbackRecord, on model: any LanguageModel) throws(BasaltError) {
        if !record.qwen4Layers.isEmpty {
            guard let qwen4 = model as? Qwen4ExpModel,
                  record.qwen4Layers.keys.allSatisfy({ qwen4.model.layers.indices.contains($0) }) else {
                throw .inferenceError("cale: cartridge rollback does not match the resident model")
            }
            for (idx, backup) in record.qwen4Layers.sorted(by: { $0.key < $1.key }) {
                switch backup {
                case .bucketed(let buckets, let idxSnap, let remapSnap, let hidden, let biasSnap, let liveSnap, let deltaSnap):
                    let restored = BucketedRaggedSwitchGLU(
                        buckets: buckets.map { $0.materialize() },
                        expertBucketIndex: idxSnap.materialize(),
                        expertRemap: remapSnap.materialize(),
                        hiddenSize: hidden,
                        bias: biasSnap?.materialize()
                    )
                    try qwen4.attachCaleBucketedLayer(
                        restored, atCompactLayer: idx,
                        liveExpertMask: liveSnap?.materialize(), sharedExpertDownDelta: deltaSnap?.materialize()
                    )
                case .sparseSwitch(let params):
                    let restoredBlock = Qwen4ExpSparseMoeBlock(qwen4.configuration)
                    let source = qwen4.model.layers[idx].mlp
                    let children = try restoredBlock.caleRouterChildren(from: source)
                    restoredBlock.update(modules: children)
                    restoredBlock.train(source.training)
                    let updates = params.map { ($0.key, $0.value.materialize()) }
                    eval(updates.map(\.1))
                    restoredBlock.switchMLP.update(parameters: ModuleParameters.unflattened(updates))
                    qwen4.model.layers[idx].update(modules: ModuleChildren(values: ["mlp": .value(restoredBlock)]))
                    if idx > 0 { qwen4.model.layers[idx - 1].compiledDecode.nextVerifyGate = nil }
                }
            }
            qwen4.activeMicroJev = record.previousReadout
            qwen4.invalidateCompiledTraces()
            return
        }
        guard !record.denseParameters.isEmpty else { throw .inferenceError("cale: missing cartridge rollback weights") }
        let updates = record.denseParameters.map { ($0.key, $0.value.materialize()) }
        eval(updates.map(\.1))
        model.update(parameters: ModuleParameters.unflattened(updates))
        (model as? Qwen4ExpModel)?.activeMicroJev = record.previousReadout
        model.invalidateCompiledTraces()
    }
}

extension Qwen4ExpSparseMoeBlock {
    func caleRouterChildren(from module: Module) throws(BasaltError) -> ModuleChildren {
        guard let source = module as? CaleQwen4SparseMoeBlock,
              (source.sharedExpert == nil) == (sharedExpert == nil),
              (source.sharedExpertGate == nil) == (sharedExpertGate == nil) else {
            throw .inferenceError("cale: incompatible resident MoE router during rollback")
        }
        var children: [String: NestedItem<String, Module>] = ["gate": .value(source.gate)]
        if let shared = source.sharedExpert { children["shared_expert"] = .value(shared) }
        if let gate = source.sharedExpertGate { children["shared_expert_gate"] = .value(gate) }
        return ModuleChildren(values: children)
    }
}

extension MLXInferenceEngine {
    public func runCaleSurgeryCarve(
        _ request: CaleSurgeryCarveRequest,
        allowedRoots: [URL]
    ) async throws(BasaltError) -> CaleSurgeryCarveResponse {
        let spec = try CaleCircuitCarverMLX.loadSpec(from: request.specPath, allowedRoots: allowedRoots)
        if request.auditOnly || spec.donorWeightsPath != nil {
            return try CaleCircuitCarverMLX.executeFromSpecFile(
                request: request,
                allowedRoots: allowedRoots
            ).response
        }
        guard let container else { throw .modelNotLoaded }
        return try await Self.labRun(container, "cale surgery carve") { context in
            let liveDonor = Self.extractLiveMoEDonor(from: context.model)
            return try CaleCircuitCarverMLX.executeFromSpecFile(
                request: request,
                allowedRoots: allowedRoots,
                fallbackDonor: liveDonor
            ).response
        }
    }

    private static func extractLiveMoEDonor(from model: any LanguageModel) -> CaleDonorMoEWeights? {
        guard let qwen4 = model as? Qwen4ExpModel else { return nil }
        var layers: [CaleDonorLayerWeights] = []
        for layer in qwen4.model.layers {
            guard let sparse = layer.mlp as? Qwen4ExpSparseMoeBlock else { return nil }
            let kids = sparse.switchMLP.children()
            guard let gate = extractDenseSwitchWeight(kids["gate_proj"]),
                  let up = extractDenseSwitchWeight(kids["up_proj"]),
                  let down = extractDenseSwitchWeight(kids["down_proj"]) else { return nil }
            layers.append(CaleDonorLayerWeights(gateProj: gate, upProj: up, downProj: down))
        }
        return layers.isEmpty ? nil : CaleDonorMoEWeights(layers: layers)
    }

    private static func extractDenseSwitchWeight(_ item: NestedItem<String, Module>?) -> MLXArray? {
        guard case .value(let module) = item else { return nil }
        if let q = module as? QuantizedSwitchLinear {
            let params = Dictionary(uniqueKeysWithValues: q.parameters().flattened())
            guard let weight = params["weight"], let scales = params["scales"] else { return nil }
            let dense = MLX.dequantized(
                weight, scales: scales, biases: params["biases"],
                groupSize: q.groupSize, bits: q.bits, mode: q.mode
            )
            return MLX.stopGradient(dense.asType(.bfloat16))
        }
        if let sw = module as? SwitchLinear {
            let params = Dictionary(uniqueKeysWithValues: sw.parameters().flattened())
            return params["weight"].map { MLX.stopGradient($0) }
        }
        return nil
    }
}

extension MLXInferenceEngine {
    public func scoreMicroJev(_ request: MicroJevLiveScoreRequest) async throws(BasaltError) -> MicroJevLiveScoreReport {
        let started = ContinuousClock.now
        try checkAdapterIdle()
        let epoch = modelEpoch
        let revision = modelFacts.weightRevision
        let attachedHead = modelFacts.microJevHead
        let modelName = modelDescription.isEmpty ? nil : URL(fileURLWithPath: modelDescription).lastPathComponent
        guard let container else { throw .modelNotLoaded }
        let (rawLogits, readout) = try await Self.labRun(container, "micro-jev scoring") { context in
            try Self.computeMicroJevLogits(request: request, head: attachedHead, context: context)
        }
        try checkAdapterIdle()
        guard modelEpoch == epoch, self.container === container, modelFacts.weightRevision == revision,
              modelFacts.microJevHead == attachedHead else {
            throw .inferenceError("Micro-Jev model or readout changed during scoring")
        }
        let elapsed = ContinuousClock.now - started
        let elapsedMs = max(0.0, Double(elapsed.components.seconds) * 1_000.0 + Double(elapsed.components.attoseconds) / 1e15)
        let withinBudget = request.latencyBudgetMs.isFinite && request.latencyBudgetMs > 0 && elapsedMs <= request.latencyBudgetMs
        var decision = MicroJevClassifierCore.classify(
            choiceLogits: rawLogits,
            profile: request.profile,
            calibration: request.calibration,
            threshold: request.threshold,
            latencyMs: elapsedMs
        )
        readout.enforceBinding(on: &decision)
        decision.telemetry.exceededLatencyBudget = !withinBudget
        let timing = MicroJevLiveScoreTiming(elapsedMs: elapsedMs, latencyBudgetMs: request.latencyBudgetMs, withinLatencyBudget: withinBudget)
        return MicroJevLiveScoreReport(
            decision: decision, timing: timing, runtimeError: nil, scoringPath: readout.path, modelId: modelName
        )
    }

    private static func computeMicroJevLogits(
        request: MicroJevLiveScoreRequest,
        head: MicroJevLinearHead?,
        context: ModelContext
    ) throws(BasaltError) -> (logits: [Double], readout: MicroJevReadout) {
        if let model = context.model as? Qwen4ExpModel, let spec = model.activeMicroJev {
            guard spec.supports(request.profile) else {
                throw .invalidRequestStructure(details: "Micro-Jev cartridge does not support requested profile or label order")
            }
            let tokens = try spec.inputTokens(for: request.input, tokenizer: context.tokenizer, vocabularySize: model.vocabularySize)
            let raw = try choiceLogits(tokens: tokens, ids: spec.choiceTokenIDs, model: model)
            return (try spec.calibratedLogits(raw), .cartridge(spec))
        }
        if let head, head.matches(request.profile) {
            let tokens = MultiHeadDecisionEngine.encodeState(request.input, tokenizer: context.tokenizer)
            let hidden: MLXArray
            do { hidden = try MultiHeadDecisionEngine.lastHidden(context.model, tokens: tokens) }
            catch let err as BasaltError { throw err }
            catch { throw .inferenceError("micro-jev hidden readout failed: \(error.localizedDescription)") }
            return (try head.project(hidden).map(Double.init), .linear(labels: head.labels))
        }
        let choiceIDs = try resolveChoiceTokenIDs(labels: request.profile.labels, tokenizer: context.tokenizer, model: context.model)
        let prompt = buildMicroJevPrompt(input: request.input, profile: request.profile, symbols: choiceIDs.symbols)
        let tokens = encodeMicroJevPrompt(prompt, tokenizer: context.tokenizer)
        let raw = try choiceLogits(tokens: tokens, ids: choiceIDs.ids, model: context.model)
        return (raw.map(Double.init), .letter)
    }

    static func choiceLogits(
        tokens: [Int], ids: [Int], model: any LanguageModel
    ) throws(BasaltError) -> [Float] {
        guard !tokens.isEmpty else { throw .invalidRequestStructure(details: "micro-jev prompt tokenized to empty sequence") }
        let cache: [any KVCache]
        do { cache = try model.newCache(parameters: nil) }
        catch { throw .inferenceError("micro-jev cache init failed: \(error.localizedDescription)") }
        let input = LMInput.Text(tokens: MLXArray(tokens.map(Int32.init)).reshaped(1, -1))
        let output = model(input, cache: cache, state: nil)
        guard output.logits.ndim == 3, output.logits.dim(0) == 1, output.logits.dim(1) > 0,
              ids.allSatisfy({ (0 ..< output.logits.dim(-1)).contains($0) && Int32(exactly: $0) != nil }) else {
            throw .inferenceError("Micro-Jev choice outside model output")
        }
        let last = output.logits[0, -1].asType(.float32)
        let selected = last[MLXArray(ids.map(Int32.init))]
        MLX.eval(selected)
        return selected.asArray(Float.self)
    }

    private static func resolveChoiceTokenIDs(
        labels: [String],
        tokenizer: any Tokenizer,
        model: any LanguageModel
    ) throws(BasaltError) -> (ids: [Int], symbols: [String]) {
        let vocabSize = vocabularySize(model)
        let direct = labels.map { tokenizer.encode(text: $0, addSpecialTokens: false) }
        if direct.allSatisfy({ $0.count == 1 && $0[0] >= 0 && $0[0] < vocabSize }),
           Set(direct.map { $0[0] }).count == labels.count {
            return (direct.map { $0[0] }, labels)
        }
        let alphabet = Array("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-").map(String.init)
        guard labels.count <= alphabet.count else {
            throw .invalidRequestStructure(details: "micro-jev profile exceeds single-token symbol capacity (\(alphabet.count))")
        }
        let symbols = Array(alphabet.prefix(labels.count))
        let encoded = symbols.map { tokenizer.encode(text: $0, addSpecialTokens: false) }
        guard encoded.allSatisfy({ $0.count == 1 && $0[0] >= 0 && $0[0] < vocabSize }),
              Set(encoded.map { $0[0] }).count == labels.count else {
            throw .modelConfigurationInvalid(path: "tokenizer", reason: "micro-jev choice symbols do not map to distinct single tokens")
        }
        return (encoded.map { $0[0] }, symbols)
    }

    private static func buildMicroJevPrompt(input: String, profile: MicroJevProfile, symbols: [String]) -> String {
        let options = zip(symbols, profile.labels).map { "\($0.0)=\($0.1)" }.joined(separator: ", ")
        return "Classify [\(profile.name)] into one option (\(options)).\nInput: \(input)\nAnswer:"
    }

    private static func encodeMicroJevPrompt(_ prompt: String, tokenizer: any Tokenizer) -> [Int] {
        if let templated = try? tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": prompt]],
            tools: nil,
            additionalContext: ["enable_thinking": false]
        ), !templated.isEmpty {
            return templated
        }
        return tokenizer.encode(text: prompt, addSpecialTokens: true)
    }
}
