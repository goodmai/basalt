import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension D4S4HessianEncoder {
    package static func calibrateDirectory(
        workingSource: URL,
        specMetadata: [String: String],
        calibrationText: String?,
        config: D4S4HessianConfig = D4S4HessianConfig(),
        onProgress: @escaping @Sendable (BasaltCore::ModelConversionProgress) -> Void
    ) async throws -> [String: D4S4CalibratedPayload] {
        try Task.checkCancellation()
        guard !DiTBlockQuantizer.isDiTCheckpoint(workingSource) else { return [:] }
        let specBases = Set(specMetadata.keys.filter { $0.hasSuffix(".spec") }.map {
            String($0.dropLast(".spec".count))
        })
        guard !specBases.isEmpty else { return [:] }
        if hasTokenizerFiles(in: workingSource) {
            return try await calibrateWithTokenizer(
                workingSource: workingSource, specBases: specBases,
                calibrationText: calibrationText, config: config, onProgress: onProgress)
        }
        return try await calibrateWithoutTokenizer(
            workingSource: workingSource, specBases: specBases, config: config, onProgress: onProgress)
    }

    private static func hasTokenizerFiles(in directory: URL) -> Bool {
        let fm = FileManager.default
        return ["tokenizer.json", "tokenizer_config.json", "tokenizer.model"].contains {
            fm.fileExists(atPath: directory.appending(component: $0).path)
        }
    }

    private static func calibrateWithTokenizer(
        workingSource: URL,
        specBases: Set<String>,
        calibrationText: String?,
        config: D4S4HessianConfig,
        onProgress: @escaping @Sendable (BasaltCore::ModelConversionProgress) -> Void
    ) async throws -> [String: D4S4CalibratedPayload] {
        let engine = MLXInferenceEngine(.conversion)
        defer { await withTaskCancellationShield { await engine.unload(); Memory.clearCache() } }
        do {
            try await engine.load(modelPath: workingSource.path)
        } catch {
            if case .inferenceError("Cancelled") = error { throw CancellationError() }
            try Task.checkCancellation()
            return [:]
        }
        try Task.checkCancellation()
        guard let container = await engine.container else { return [:] }
        let corpus = (calibrationText?.isEmpty == false ? calibrationText : nil) ?? PVTuner.defaultCalibrationCorpus
        var batches = await GSQRCOConverter.tokenizeCalibration(
            container, corpus: corpus, count: config.calibrationBatches, seqLen: config.calibrationSeqLen)
        if batches.isEmpty {
            batches = await fallbackTokenBatches(container: container, corpus: corpus, directory: workingSource)
        }
        guard !batches.isEmpty else { return [:] }
        let frozenBatches = batches
        return try await container.perform { ctx in
            try calibrateModel(
                ctx.model, specBases: specBases, batches: frozenBatches, config: config, onProgress: onProgress)
        }
    }

    private static func calibrateWithoutTokenizer(
        workingSource: URL,
        specBases: Set<String>,
        config: D4S4HessianConfig,
        onProgress: @escaping @Sendable (BasaltCore::ModelConversionProgress) -> Void
    ) async throws -> [String: D4S4CalibratedPayload] {
        let loaded: (model: any LanguageModel, vocabSize: Int)?
        do {
            loaded = try await loadTokenizerlessModel(from: workingSource)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            try Task.checkCancellation()
            return [:]
        }
        guard let (model, vocabSize) = loaded else { return [:] }
        defer { Memory.clearCache() }
        let batches = syntheticBatches(vocabSize: vocabSize, count: 4, seqLen: 32)
        return try calibrateModel(
            model, specBases: specBases, batches: batches, config: config, onProgress: onProgress)
    }

    private static func loadTokenizerlessModel(
        from directory: URL
    ) async throws -> (model: any LanguageModel, vocabSize: Int)? {
        guard let config = try NativeCheckpointConfiguration(in: directory) else { return nil }
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: config.data)
        await MLXInferenceEngine.registerAliases()
        var created: (any LanguageModel)?
        for family in Array(ExpertStreamingLoader.families.reversed()) where await family.types.contains(base.modelType) {
            if let model = try? await family.types.createModel(configuration: config.data, modelType: base.modelType) {
                created = model
                break
            }
        }
        guard let model = created else { return nil }
        try NativeCheckpointConfiguration.loadWeights(from: directory, model: model, format: "D4S4-source") { raw, meta in
            Qwen35MoEUnfusedLoader.sanitizeForModel(model, weights: raw, metadata: meta)
        }
        let textCfg = config.fields["text_config"] as? [String: Any]
        let vocab = (config.fields["vocab_size"] as? Int) ?? (textCfg?["vocab_size"] as? Int) ?? 256
        return (model, max(2, vocab))
    }

    private static func fallbackTokenBatches(
        container: ModelContainer, corpus: String, directory: URL
    ) async -> [[Int32]] {
        let encoded = await container.perform { ctx in
            ctx.tokenizer.encode(text: corpus, addSpecialTokens: false).map(Int32.init)
        }
        if encoded.count >= 8 { return [Array(encoded.prefix(256))] }
        let cfg = try? NativeCheckpointConfiguration(in: directory)
        let textCfg = cfg?.fields["text_config"] as? [String: Any]
        let vocab = (cfg?.fields["vocab_size"] as? Int) ?? (textCfg?["vocab_size"] as? Int) ?? 256
        return syntheticBatches(vocabSize: max(2, vocab), count: 4, seqLen: 32)
    }

    private static func syntheticBatches(vocabSize: Int, count: Int, seqLen: Int) -> [[Int32]] {
        let bound = max(2, min(vocabSize, 32_768))
        var rng = SplitMix64(seed: 0xD454_CA1B_2026_0048)
        return (0 ..< count).map { _ in
            (0 ..< seqLen).map { _ in Int32(1 + Int(rng.next() % UInt64(bound - 1))) }
        }
    }
}

private extension D4S4HessianEncoder {
    static func calibrateModel(
        _ model: any LanguageModel,
        specBases: Set<String>,
        batches: [[Int32]],
        config: D4S4HessianConfig,
        onProgress: @escaping @Sendable (BasaltCore::ModelConversionProgress) -> Void
    ) throws -> [String: D4S4CalibratedPayload] {
        guard !MLXInferenceEngine.skipsTeacherForcedProbe(model) else { return [:] }
        let root = model as Module
        root.train(false)
        let blockGroups = MACaQRefiner.groupedBlockKeys(
            in: root, stepSize: config.blockGroupSize, maxHessianBytes: config.maxHessianBytes)
        var encodedByBase: [String: D4S4CalibratedPayload] = [:]
        for (gIdx, group) in blockGroups.enumerated() {
            try Task.checkCancellation()
            onProgress(.init(
                phase: "quantizing",
                completed: gIdx + 1,
                total: max(1, blockGroups.count),
                message: "D4S4 Hessian-LDLQ calibrating block group \(gIdx + 1)/\(blockGroups.count)"))
            let targets = collectBlockTargets(root, blocks: Set(group), specBases: specBases)
            guard !targets.isEmpty else { continue }
            let entries = targets.map(\.entry)
            let captured = try MACaQRefiner.captureBlockHessians(
                model: model, root: root,
                targets: MACaQRefiner.BlockTargets(linears: entries, switches: []),
                batches: batches, maxSwitchRows: 0)
            var hCache = MACaQHessianCache(boxes: captured.linear, targets: entries)
            for target in targets {
                try Task.checkCancellation()
                defer { hCache.release(target.entry) }
                guard let rawH = hCache.resolve(for: target.entry) else { continue }
                let (dense, bias) = QTIPQuantizer.extractDenseWeight(target.entry.module)
                let signs = D4S4MathCore.hadamardSigns(columns: dense.dim(1), seedKey: target.specBase)
                let encoded = try quantizeProjection(
                    weight: dense, hessian: rawH, seedKey: target.specBase, config: config)
                encodedByBase[target.specBase] = encoded.toCalibratedPayload(signs: signs)
                try PVTuner.swapModule(target.entry.path, with: D4S4Linear(encoded.storage, bias: bias), in: root)
            }
            root.invalidateCompiledTraces()
            Memory.clearCache()
        }
        MLXInferenceEngine.settle(root)
        return encodedByBase
    }

    static func collectBlockTargets(
        _ root: Module,
        blocks: Set<String>,
        specBases: Set<String>
    ) -> [(entry: MACaQRefiner.LinearEntry, specBase: String)] {
        var out: [(MACaQRefiner.LinearEntry, String)] = []
        for (path, mod) in root.namedModules() {
            guard let bKey = MACaQRefiner.blockKey(path), blocks.contains(bKey),
                  type(of: mod) == Linear.self, let lin = mod as? Linear,
                  let specBase = resolveSpecBase(for: path, in: specBases) else { continue }
            let (outF, inF) = lin.shape
            guard outF > 0, inF > 0, inF.isMultiple(of: D4S4Constants.columnsPerLadderIndexByte) else { continue }
            let gKey = QTIPQuantizer.sharedInputGroupKey(path: path, inFeatures: inF, sharedMoERHT: false)
            let entry = MACaQRefiner.LinearEntry(
                path: path, groupKey: gKey, module: lin, outFeatures: outF, inFeatures: inF)
            out.append((entry, specBase))
        }
        return out
    }

    static func resolveSpecBase(for path: String, in specBases: Set<String>) -> String? {
        if specBases.contains(path) { return path }
        let prefixed = "language_model." + path
        if specBases.contains(prefixed) { return prefixed }
        if path.hasPrefix("language_model.") {
            let stripped = String(path.dropFirst("language_model.".count))
            if specBases.contains(stripped) { return stripped }
        }
        return nil
    }
}
