import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum CaleLoadScope: Sendable {
    case checkpoint
    case cartridge
}

extension CaleNativeLoader {
    static func cartridgeLayout(for verifiedFile: URL, under root: URL, entry: CaleCartridgeEntry? = nil) throws(BasaltError) -> CaleLoadedLayout? {
        let canonicalFile = verifiedFile.resolvingSymlinksInPath().standardizedFileURL
        let canonicalRoot = root.resolvingSymlinksInPath().standardizedFileURL
        let parent = canonicalFile.deletingLastPathComponent()
        for directory in parent.path == canonicalRoot.path ? [parent] : [parent, canonicalRoot] {
            guard isCaleCheckpointDirectory(directory) else { continue }
            let layout = try inspectSingleLayout(at: directory)
            guard layout.weightFileURLs.contains(where: {
                $0.resolvingSymlinksInPath().standardizedFileURL.path == canonicalFile.path
            }) else { continue }
            if let entry, entry.packedShards != nil {
                try layout.verifyReadout(for: entry)
            } else if layout.weightFileURLs.count != 1 {
                throw invalid(verifiedFile.path, "cale: expert swaps require one file or a verified pack")
            }
            guard !layout.manifest.layers.isEmpty else {
                throw .modelConfigurationInvalid(
                    path: verifiedFile.path,
                    reason: "cale: a live expert swap requires expert layers"
                )
            }
            return layout
        }
        return nil
    }
}

public struct CaleAttachmentSummary: Sendable, Equatable {
    public let format: CaleFormatKind
    public let attachedLayerIndices: [Int]
    public let pleAttachedLayerIndices: [Int]
    public let pleDetachedLayerIndices: [Int]
    public let invalidatedCompiledTraces: Bool

    public init(
        format: CaleFormatKind,
        attachedLayerIndices: [Int],
        pleAttachedLayerIndices: [Int],
        pleDetachedLayerIndices: [Int],
        invalidatedCompiledTraces: Bool
    ) {
        self.format = format
        self.attachedLayerIndices = attachedLayerIndices
        self.pleAttachedLayerIndices = pleAttachedLayerIndices
        self.pleDetachedLayerIndices = pleDetachedLayerIndices
        self.invalidatedCompiledTraces = invalidatedCompiledTraces
    }
}

public final class CaleQwen4SparseMoeBlock: Module, UnaryLayer {
    public let topK: Int
    public let normTopkProb: Bool

    @ModuleInfo(key: "gate") public var gate: Linear
    @ModuleInfo(key: "bucketed_mlp") public var bucketedMLP: BucketedRaggedSwitchGLU
    @ModuleInfo(key: "shared_expert") package var sharedExpert: Qwen4MLP?
    @ModuleInfo(key: "shared_expert_gate") public var sharedExpertGate: Linear?
    @ParameterInfo(key: "live_expert_mask") public var liveExpertMask: MLXArray?
    @ParameterInfo(key: "shared_expert_down_delta") public var sharedExpertDownDelta: MLXArray?

    package init(
        replacing original: Qwen4ExpSparseMoeBlock,
        bucketedMLP: BucketedRaggedSwitchGLU,
        liveExpertMask: MLXArray? = nil,
        sharedExpertDownDelta: MLXArray? = nil
    ) {
        self.topK = original.topK
        self.normTopkProb = original.normTopkProb
        self._gate.wrappedValue = original.gate
        self._bucketedMLP.wrappedValue = bucketedMLP
        self._sharedExpert.wrappedValue = original.sharedExpert
        self._sharedExpertGate.wrappedValue = original.sharedExpertGate
        self._liveExpertMask.wrappedValue = liveExpertMask?.asType(.bool)
        self._sharedExpertDownDelta.wrappedValue = sharedExpertDownDelta
        super.init()
        train(original.training)
    }

    package init(
        replacing existing: CaleQwen4SparseMoeBlock,
        bucketedMLP: BucketedRaggedSwitchGLU,
        liveExpertMask: MLXArray? = nil,
        sharedExpertDownDelta: MLXArray? = nil
    ) {
        self.topK = existing.topK
        self.normTopkProb = existing.normTopkProb
        self._gate.wrappedValue = existing.gate
        self._bucketedMLP.wrappedValue = bucketedMLP
        self._sharedExpert.wrappedValue = existing.sharedExpert
        self._sharedExpertGate.wrappedValue = existing.sharedExpertGate
        self._liveExpertMask.wrappedValue = liveExpertMask?.asType(.bool)
        self._sharedExpertDownDelta.wrappedValue = sharedExpertDownDelta
        super.init()
        train(existing.training)
    }

    public func route(_ x: MLXArray) -> (indices: MLXArray, weights: MLXArray) {
        let rawLogits = gate(x)
        let indices: MLXArray
        let rawWeights: MLXArray
        if !training, FusedMoERouterKernel.supports(rawLogits, k: topK) {
            let r = FusedMoERouterKernel.route(
                rawLogits, k: topK, normTopkProb: normTopkProb, softmaxBeforeTopK: true, weightDType: .float32
            )
            (indices, rawWeights) = (r.indices, r.weights)
        } else {
            let r = LatentMoEReduction.routeSoftmax(logits: rawLogits, topK: topK, normTopkProb: normTopkProb)
            (indices, rawWeights) = (r.indices, r.weights)
        }
        guard let liveExpertMask else { return (indices, rawWeights) }
        let flat = indices.reshaped(-1)
        let live = liveExpertMask.asType(.bool).take(flat, axis: 0).reshaped(indices.shape)
        let masked = MLX.where(live, rawWeights, MLXArray(Float(0), dtype: rawWeights.dtype))
        return (indices, masked)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (indices, weights) = route(x)
        let routed = bucketedMLP(x, topkIndices: indices, topkWeights: weights)
        guard let sharedExpert else { return routed }
        let sharedOut: MLXArray
        if let delta = sharedExpertDownDelta {
            let activated = silu(sharedExpert.gateProj(x)) * sharedExpert.upProj(x)
            let base = sharedExpert.downProj(activated).asType(.float32)
            let correction = matmul(activated.asType(.float32), delta.asType(.float32))
            sharedOut = (base + correction).asType(x.dtype)
        } else {
            sharedOut = sharedExpert(x)
        }
        if let sharedExpertGate {
            let scale = sigmoid(sharedExpertGate(x).asType(.float32)).asType(sharedOut.dtype)
            return (routed.asType(.float32) + (scale * sharedOut).asType(.float32)).asType(x.dtype)
        }
        return (routed.asType(.float32) + sharedOut.asType(.float32)).asType(x.dtype)
    }
}

public extension Qwen4ExpModel {
    var attachedCaleLayerIndices: [Int] {
        var indices: [Int] = []
        for (idx, layer) in model.layers.enumerated() where layer.mlp is CaleQwen4SparseMoeBlock {
            indices.append(idx)
        }
        return indices
    }

    @discardableResult
    func applyCalePayload(_ payload: CaleLoadedPayload) throws(BasaltError) -> CaleAttachmentSummary {
        try applyCalePayload(payload, scope: .checkpoint)
    }

    internal func applyCalePayload(_ payload: CaleLoadedPayload, scope: CaleLoadScope) throws(BasaltError) -> CaleAttachmentSummary {
        let schedule = payload.layout.schedule
        guard scope == .checkpoint || !payload.bucketedLayers.isEmpty else {
            throw .modelConfigurationInvalid(path: payload.layout.manifestURL.path, reason: "cale: cartridge contains no expert layers")
        }
        try validateCaleSchedule(schedule, manifest: payload.layout.manifest)
        let sortedLayerIndices = payload.bucketedLayers.keys.sorted()
        if payload.layout.manifest.microJev != nil, sortedLayerIndices != Array(model.layers.indices) {
            throw .modelConfigurationInvalid(path: payload.layout.manifestURL.path, reason: "Micro-Jev requires every expert layer")
        }
        var replacements: [(index: Int, block: CaleQwen4SparseMoeBlock)] = []
        replacements.reserveCapacity(sortedLayerIndices.count)
        for compactIdx in sortedLayerIndices {
            guard let bucketed = payload.bucketedLayers[compactIdx] else { continue }
            let block = try prepareCaleBlock(CaleLayerReplacementRequest(
                bucketed: bucketed, compactIndex: compactIdx,
                liveMask: payload.liveExpertMasks[compactIdx],
                sharedDelta: payload.sharedExpertDownDeltas[compactIdx]
            ))
            replacements.append((compactIdx, block))
        }
        let plePlan = scope == .cartridge
            ? CalePLEPlan(attachIndex: nil, detachIndices: [])
            : try prepareCalePLEPlan(schedule: schedule, pleRowStore: payload.pleRowStore)
        for item in replacements {
            model.layers[item.index].update(modules: ModuleChildren(values: ["mlp": .value(item.block)]))
            if item.index > 0 { model.layers[item.index - 1].compiledDecode.nextVerifyGate = nil }
        }
        for detachIdx in plePlan.detachIndices {
            attachNGramRowStore(nil, layerIdx: detachIdx)
            model.layers[detachIdx].update(modules: ModuleChildren(values: ["ple": .none]))
        }
        if let attachIdx = plePlan.attachIndex, let pleStore = payload.pleRowStore {
            attachNGramRowStore(pleStore, layerIdx: attachIdx)
        }
        activeMicroJev = payload.layout.manifest.microJev
        invalidateCompiledTraces()
        return CaleAttachmentSummary(
            format: payload.layout.format,
            attachedLayerIndices: sortedLayerIndices,
            pleAttachedLayerIndices: plePlan.attachIndex.map { [$0] } ?? [],
            pleDetachedLayerIndices: plePlan.detachIndices,
            invalidatedCompiledTraces: true
        )
    }

    func attachCaleBucketedLayer(
        _ bucketed: BucketedRaggedSwitchGLU,
        atCompactLayer compactIndex: Int,
        liveExpertMask: MLXArray? = nil,
        sharedExpertDownDelta: MLXArray? = nil
    ) throws(BasaltError) {
        let block = try prepareCaleBlock(CaleLayerReplacementRequest(
            bucketed: bucketed, compactIndex: compactIndex,
            liveMask: liveExpertMask, sharedDelta: sharedExpertDownDelta
        ))
        activeMicroJev = nil
        model.layers[compactIndex].update(modules: ModuleChildren(values: ["mlp": .value(block)]))
        if compactIndex > 0 { model.layers[compactIndex - 1].compiledDecode.nextVerifyGate = nil }
        invalidateCompiledTraces()
    }

    func attachCaleBucketedLayer(
        _ bucketed: BucketedRaggedSwitchGLU,
        forDonorLayer donorIndex: Int,
        schedule: CaleQwen4LayerSchedule,
        liveExpertMask: MLXArray? = nil,
        sharedExpertDownDelta: MLXArray? = nil
    ) throws(BasaltError) {
        guard let compact = try schedule.compactIndex(forDonorLayer: donorIndex) else {
            throw .modelConfigurationInvalid(
                path: configuration.base.modelType,
                reason: "donor layer \(donorIndex) is dropped by Cale schedule"
            )
        }
        try attachCaleBucketedLayer(
            bucketed, atCompactLayer: compact, liveExpertMask: liveExpertMask, sharedExpertDownDelta: sharedExpertDownDelta
        )
    }

    static func loadCale(
        from directory: URL,
        configuration: Qwen4ExpConfiguration? = nil
    ) throws(BasaltError) -> (model: Qwen4ExpModel, payload: CaleLoadedPayload, summary: CaleAttachmentSummary) {
        let layout = try CaleNativeLoader.inspectLayout(at: directory)
        return try loadCale(from: directory, configuration: configuration, verified: layout)
    }

    internal static func loadCale(
        from directory: URL, configuration: Qwen4ExpConfiguration?, verified layout: CaleLoadedLayout
    ) throws(BasaltError) -> (model: Qwen4ExpModel, payload: CaleLoadedPayload, summary: CaleAttachmentSummary) {
        let resolvedConfig = try resolveCaleConfiguration(explicit: configuration, directory: directory, layout: layout)
        let raw = layout.format == .coldStandaloneRCMBF16v2 && layout.manifest.layers.isEmpty
        let payload = raw
            ? try CaleNativeLoader.loadBucketedLayers(from: directory, layout: layout, scope: .checkpoint)
            : try CaleNativeLoader.loadBucketedLayers(from: directory, layout: layout)
        do throws(BasaltError) {
            guard !payload.backboneWeights.isEmpty else {
                throw .weightsCorrupted(path: directory.path, reason: "Cale requires a complete backbone for standalone loading")
            }
            guard !raw || resolvedConfig.base.vocabSize <= CaleRawManifest.maxVocabularySize else {
                throw .modelConfigurationInvalid(path: directory.path, reason: "Cale vocabulary exceeds compact BPE loader bounds")
            }
            let model = Qwen4ExpModel(resolvedConfig)
            if raw {
                try model.validateCaleSchedule(layout.schedule, manifest: layout.manifest)
                let summary = try model.installRawCore(payload, from: directory)
                return (model, payload, summary)
            }
            let diskKeys = try model.applyCaleBackboneWeights(payload)
            let summary = try model.applyCalePayload(payload)
            try model.installCaleDiskPlaceholders(diskKeys, store: payload.pleRowStore, summary: summary)
            return (model, payload, summary)
        } catch {
            payload.close()
            throw error
        }
    }
}

private extension Qwen4ExpModel {
    struct CaleLayerReplacementRequest {
        let bucketed: BucketedRaggedSwitchGLU
        let compactIndex: Int
        let liveMask: MLXArray?
        let sharedDelta: MLXArray?
    }

    func validateCaleSchedule(_ schedule: CaleQwen4LayerSchedule, manifest: CaleCheckpointManifest) throws(BasaltError) {
        let requiresExactCount = !schedule.dropLayers.isEmpty
            || !manifest.topology.layerTypes.isEmpty
            || manifest.format == .coldStandaloneRCMBF16v2
        guard requiresExactCount else { return }
        guard model.layers.count == schedule.survivingLayerCount else {
            throw .modelConfigurationInvalid(
                path: configuration.base.modelType,
                reason: "model has \(model.layers.count) layers, but Cale schedule expects \(schedule.survivingLayerCount)"
            )
        }
        for idx in 0 ..< model.layers.count {
            let expectedLinear = (try schedule.layerKind(atCompactLayer: idx)).isLinearAttention
            guard model.layers[idx].isLinear == expectedLinear else {
                throw .modelConfigurationInvalid(
                    path: configuration.base.modelType,
                    reason: "layer \(idx) attention kind disagrees with Cale schedule"
                )
            }
        }
    }

    func prepareCaleBlock(_ req: CaleLayerReplacementRequest) throws(BasaltError) -> CaleQwen4SparseMoeBlock {
        guard req.compactIndex >= 0, req.compactIndex < model.layers.count else {
            throw .modelConfigurationInvalid(
                path: configuration.base.modelType,
                reason: "compact layer index \(req.compactIndex) out of bounds 0..<\(model.layers.count)"
            )
        }
        guard req.bucketed.hiddenSize == configuration.base.hiddenSize else {
            throw .modelConfigurationInvalid(
                path: configuration.base.modelType,
                reason: "bucketed hiddenSize \(req.bucketed.hiddenSize) != model hiddenSize \(configuration.base.hiddenSize)"
            )
        }
        let layer = model.layers[req.compactIndex]
        if let sparse = layer.mlp as? Qwen4ExpSparseMoeBlock {
            try validateMoEReplacementGeometry(req, gate: sparse.gate, shared: sparse.sharedExpert)
            return CaleQwen4SparseMoeBlock(
                replacing: sparse, bucketedMLP: req.bucketed,
                liveExpertMask: req.liveMask, sharedExpertDownDelta: req.sharedDelta
            )
        }
        if let existing = layer.mlp as? CaleQwen4SparseMoeBlock {
            try validateMoEReplacementGeometry(req, gate: existing.gate, shared: existing.sharedExpert)
            return CaleQwen4SparseMoeBlock(
                replacing: existing, bucketedMLP: req.bucketed,
                liveExpertMask: req.liveMask, sharedExpertDownDelta: req.sharedDelta
            )
        }
        throw .modelConfigurationInvalid(path: configuration.base.modelType, reason: "layer \(req.compactIndex) is not a sparse MoE layer")
    }

    func validateMoEReplacementGeometry(
        _ req: CaleLayerReplacementRequest,
        gate: Linear,
        shared: Qwen4MLP?
    ) throws(BasaltError) {
        guard gate.shape == (req.bucketed.numExperts, configuration.base.hiddenSize) else {
            throw .modelConfigurationInvalid(
                path: configuration.base.modelType,
                reason: "layer \(req.compactIndex) router shape \(gate.shape) mismatches numExperts=\(req.bucketed.numExperts)"
            )
        }
        if let liveMask = req.liveMask {
            guard liveMask.ndim == 1, liveMask.dim(0) == req.bucketed.numExperts else {
                throw .weightsCorrupted(path: "L\(req.compactIndex).live_r_mask", reason: "live_r_mask shape mismatch")
            }
        }
        if let sharedDelta = req.sharedDelta {
            guard let shared, sharedDelta.ndim == 2,
                  sharedDelta.dim(0) == shared.downProj.shape.1, sharedDelta.dim(1) == shared.downProj.shape.0 else {
                throw .weightsCorrupted(path: "L\(req.compactIndex).dW_sh", reason: "dW_sh mismatches shared_expert.down_proj")
            }
        }
    }
}

private extension Qwen4ExpModel {
    struct CalePLEPlan {
        let attachIndex: Int?
        let detachIndices: [Int]
    }

    func prepareCalePLEPlan(schedule: CaleQwen4LayerSchedule, pleRowStore: NGramRowStore?) throws(BasaltError) -> CalePLEPlan {
        if schedule.isPLEStandaloneOff {
            guard pleRowStore == nil else {
                throw .modelConfigurationInvalid(path: configuration.base.modelType, reason: "PLE=OFF forbids attaching a PLE row store")
            }
            var detach: [Int] = []
            for (idx, layer) in model.layers.enumerated() where layer.ple != nil { detach.append(idx) }
            return CalePLEPlan(attachIndex: nil, detachIndices: detach)
        }
        guard let pleRowStore else { return CalePLEPlan(attachIndex: nil, detachIndices: []) }
        let candidates = schedule.survivingPLECompactIndices.isEmpty ? [pleRowStore.layerID] : schedule.survivingPLECompactIndices
        let targetIdx = candidates.contains(pleRowStore.layerID) ? pleRowStore.layerID : candidates[0]
        guard targetIdx >= 0, targetIdx < model.layers.count, let pleModule = model.layers[targetIdx].ple else {
            throw .modelConfigurationInvalid(path: configuration.base.modelType, reason: "target PLE layer \(targetIdx) has no PLE module")
        }
        if let engram = pleModule as? Qwen4MoePLEBlock {
            let requiredRows = engram.pleEmbedding.headVocabSizes.reduce(0, +)
            guard pleRowStore.index.embedDim == engram.pleEmbedding.headDim, pleRowStore.index.totalRows >= requiredRows else {
                throw .modelConfigurationInvalid(path: configuration.base.modelType, reason: "PLE row store disagrees with engram PLE block")
            }
        } else if let legacy = pleModule as? Qwen4ExpPLEBlock {
            guard pleRowStore.index.embedDim == legacy.pleEmbeddingDim, pleRowStore.index.totalRows >= legacy.pleVocabSize else {
                throw .modelConfigurationInvalid(path: configuration.base.modelType, reason: "PLE row store disagrees with legacy PLE block")
            }
        } else {
            throw .modelConfigurationInvalid(path: configuration.base.modelType, reason: "unsupported PLE module at layer \(targetIdx)")
        }
        return CalePLEPlan(attachIndex: targetIdx, detachIndices: [])
    }

    func applyCaleBackboneWeights(_ payload: CaleLoadedPayload) throws(BasaltError) -> Set<String> {
        let rawWeights = payload.backboneWeights
        let schedule = payload.layout.schedule
        var filtered: [String: MLXArray] = [:]
        filtered.reserveCapacity(rawWeights.count)
        for (key, value) in rawWeights {
            if schedule.isPLEStandaloneOff,
               (ModelFitAnalyzer.isSSDResidentPLEKey(key) || key.contains(".ple.") || key.hasPrefix("ple.")) { continue }
            filtered[key] = value
        }
        let sanitized = sanitize(weights: filtered)
        let replaced = payload.bucketedLayers.keys.map { "model.layers.\($0).mlp.switch_mlp." }
        var diskKeys = Set<String>()
        for (key, _) in parameters().flattened() where sanitized[key] == nil {
            if replaced.contains(where: { key.hasPrefix($0) }) { continue }
            if schedule.isPLEStandaloneOff, key.contains(".ple.") { continue }
            if payload.pleRowStore != nil, ModelFitAnalyzer.isSSDResidentPLEKey(key) {
                diskKeys.insert(key)
                continue
            }
            throw .weightsCorrupted(path: configuration.base.modelType, reason: "missing Cale backbone parameter \(key)")
        }
        do { try update(parameters: ModuleParameters.unflattened(sanitized), verify: [.shapeMismatch]) }
        catch { throw .weightsCorrupted(path: configuration.base.modelType, reason: "failed to apply Cale backbone weights: \(error.localizedDescription)") }
        return diskKeys
    }

    func installCaleDiskPlaceholders(
        _ keys: Set<String>, store: NGramRowStore?, summary: CaleAttachmentSummary
    ) throws(BasaltError) {
        guard !keys.isEmpty else { return }
        guard let store, let index = summary.pleAttachedLayerIndices.first,
              model.attachedRowStoreLayers.contains(index), let block = model.layers[index].ple else {
            throw .weightsCorrupted(path: configuration.base.modelType, reason: "Missing Cale PLE row store")
        }
        var placeholders: [String: MLXArray] = [:]
        NGramRowStore.collectPLEPlaceholders(
            layerIdx: index, dtype: store.index.outputDType,
            named: ["model.layers.\(index).ple": block], into: &placeholders
        )
        if let key = keys.first(where: { placeholders[$0] == nil }) {
            throw .weightsCorrupted(path: configuration.base.modelType, reason: "No Cale PLE row store for \(key)")
        }
        for (key, weight) in parameters().flattened() where placeholders[key] != nil {
            guard weight.shape == [1], weight.dtype == store.index.outputDType else {
                throw .weightsCorrupted(path: configuration.base.modelType, reason: "Cale PLE table still resident at \(key)")
            }
        }
    }
}

extension Qwen4ExpModel {
    static func resolveCaleConfiguration(
        explicit: Qwen4ExpConfiguration?, directory: URL, layout: CaleLoadedLayout
    ) throws(BasaltError) -> Qwen4ExpConfiguration {
        let baseConfig: Qwen4ExpConfiguration
        if let explicit {
            baseConfig = try explicit.validated()
        } else {
            let (data, sourcePath) = try CaleNativeLoader.readContainedConfigOrManifestData(in: directory, manifestURL: layout.manifestURL)
            do { baseConfig = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: data).validated() }
            catch let error as BasaltError { throw error }
            catch { throw .modelConfigurationInvalid(path: sourcePath, reason: "invalid Qwen4Exp configuration: \(error.localizedDescription)") }
        }
        if baseConfig.base.numHiddenLayers == layout.schedule.donorLayerCount,
           (!layout.schedule.dropLayers.isEmpty || layout.schedule.isPLEStandaloneOff) {
            return try layout.schedule.applying(to: baseConfig)
        }
        if layout.format == .coldStandaloneRCMBF16v2, layout.manifest.layers.isEmpty {
            var compact = baseConfig
            compact.pleLayerIds = []
            compact.pleVocabSize = 0
            compact.ngramVocabSizeBase = nil
            compact.pleLayerIdx = 0
            return try compact.validated()
        }
        return baseConfig
    }
}
