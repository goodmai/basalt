import BasaltCore
import MLX

enum HYV4FlashExpertPlan {
    private struct Source {
        let file: Int
        let offset: Int64
        let length: Int64

        func tensor(_ array: MLXArray, dtype: DType, parts: Int, part: Int) -> ExpertTensor {
            let stride = array.nbytes / array.dim(0)
            let bytes = stride / parts
            let start = offset + Int64(part * bytes)
            let slices = parts == 1 ? nil : (0..<array.dim(0)).map {
                ExpertSlice(file: file, offset: start + Int64($0 * stride))
            }
            return ExpertTensor(file: file, offset: start, expertBytes: bytes,
                                shape: [array.dim(1) / parts, array.dim(2)], dtype: dtype, slices: slices)
        }
    }

    private static func sources(_ shards: [SafetensorsShard], manifest: SafetensorsIndexManifest) throws -> [String: Source] {
        var result: [String: Source] = [:]
        for (file, shard) in shards.enumerated() {
            let keys = manifest.allowedKeys(forShard: shard.url.lastPathComponent) ?? Set(shard.entries.keys)
            for key in keys where key.hasSuffix("_proj_packed") || key.hasSuffix("_proj_scale") {
                let path = HYV4FlashCheckpoint.canonicalizeKey(key)
                guard result[path] == nil, let span = shard.span(of: key) else {
                    throw BasaltError.modelConfigurationInvalid(path: key, reason: "Duplicate or invalid Hy4.1 expert span")
                }
                result[path] = Source(file: file, offset: span.offset, length: span.length)
            }
        }
        return result
    }

    private static func projections(
        prefix: String, geometry: HYV4FlashStackedINT4Geometry, sources: [String: Source], weights: inout [String: MLXArray]
    ) throws -> [ExpertLayout] {
        let packedKey = prefix + geometry.role.packedKeySuffix
        let scaleKey = prefix + geometry.role.scaleKeySuffix
        guard geometry.supportsNativeMLXAffine,
              let packed = weights.removeValue(forKey: packedKey), let scales = weights.removeValue(forKey: scaleKey),
              let words = sources[packedKey], let factors = sources[scaleKey],
              words.length == packed.nbytes, factors.length == scales.nbytes else {
            throw BasaltError.modelConfigurationInvalid(path: packedKey, reason: "Expected complete native Hy4.1 INT4 expert spans")
        }
        try HYV4FlashINT4LayoutCore.validateStackedExpertContract(
            packed: HYV4FlashINT4Loader.descriptor(name: packedKey, array: packed),
            scale: HYV4FlashINT4Loader.descriptor(name: scaleKey, array: scales), expected: geometry
        )
        let bias = (scales.asType(.float32) * Float(-8)).asType(.bfloat16)
        guard MLX.all(MLX.isFinite(bias)).item(Bool.self) else {
            throw BasaltError.modelConfigurationInvalid(path: scaleKey, reason: "Non-finite streamed Hy4.1 scale or affine bias")
        }
        let names = geometry.role.splitsGateAndUp ? ["experts_gate_proj", "experts_up_proj"] : ["experts_down_proj"]
        return names.enumerated().map { part, name in
            ExpertLayout(
                path: prefix + name, numExperts: geometry.numExperts,
                weight: words.tensor(packed, dtype: .uint32, parts: names.count, part: part),
                scales: factors.tensor(scales, dtype: .bfloat16, parts: names.count, part: part),
                quantization: (geometry.groupSize, 4, .affine), affineZeroPoint: 8
            )
        }
    }

    static func layouts(
        shards: [SafetensorsShard], manifest: SafetensorsIndexManifest, model: HYV4FlashModel,
        weights: inout [String: MLXArray], streaming: ExpertStreaming, budget: ByteCount
    ) throws -> [ExpertLayout] {
        guard !streaming.routingSteering.isActive, streaming.routingSteering.prefetchDepth == 1 else {
            throw BasaltError.inferenceError("Hy4.1 expert streaming requires unmodified routing without lookahead")
        }
        let index = try sources(shards, manifest: manifest)
        let dense = HYV4FlashMixedLoader.decodedBytes(weights.filter { index[$0.key] == nil })
        let rows = streaming.ngramRowCacheBytes ?? ModelFitAnalyzer.defaultNGramRowCacheBytes
        let fixed = [dense, rows, streaming.ramTierBytes ?? .zero].reduce(ByteCount.zero, CoResidentExpertBudget.saturatingAdd)
        guard fixed <= budget else {
            throw BasaltError.inferenceError("Insufficient memory for streamed Hy4.1 dense weights, RAM tier and Engram cache")
        }
        var layouts: [ExpertLayout] = []
        for layer in 0..<model.config.numHiddenLayers where model.config.isMoELayer(layer) {
            try Task.checkCancellation()
            let prefix = "model.layers.\(layer).mlp."
            for role in [HYV4FlashStackedExpertRole.gateUp, .down] {
                let geometry = try HYV4FlashINT4LayoutCore.stackedExpertGeometry(config: model.config, role: role, path: prefix)
                layouts += try projections(prefix: prefix, geometry: geometry, sources: index, weights: &weights)
            }
        }
        guard !layouts.isEmpty else { throw BasaltError.inferenceError("Hy4.1 mixed checkpoint has no routed experts") }
        return layouts
    }

    static func plan(_ store: ExpertStore, streaming: ExpertStreaming, budget: ByteCount, dense: ByteCount) throws -> ExpertCacheBudgetPlan {
        let host = ExpertArenaHost.current()
        let rowCache = streaming.ngramRowCacheBytes ?? ModelFitAnalyzer.defaultNGramRowCacheBytes
        let ram = streaming.ramTierBytes ?? .zero
        let scratch = max(store.reserve, ExpertStreaming.derivedScratchBytes(denseWeights: dense, expertBytes: store.expertBytes, host: host))
        let fixed = [dense, rowCache, ram, scratch].reduce(ByteCount.zero, CoResidentExpertBudget.saturatingAdd)
        guard rowCache >= .zero, ram >= .zero, fixed <= budget else {
            throw BasaltError.inferenceError("Hy4.1 streamed weights, caches and scratch require \(fixed.rawValue) bytes; available \(budget.rawValue)")
        }
        let workload = ExpertArenaWorkload(denseWeightsBytes: dense + ram, scratchOverheadBytes: scratch,
                                           expertBytesTotal: store.expertBytes, ngramRowCacheBytes: rowCache)
        var request = streaming
        let requested = min(store.expertBytes, streaming.cache(forExperts: store.expertBytes))
        guard requested <= budget - fixed else {
            throw BasaltError.inferenceError("Hy4.1 expert cache requires \(requested.rawValue) bytes; available \((budget - fixed).rawValue)")
        }
        request.cacheBytes = requested
        let plan = request.budgetPlan(workload: workload, host: host)
        guard plan.fitsBudget else { throw BasaltError.inferenceError("Hy4.1 expert slots exceed working-set budget") }
        return plan
    }

    static func configure(_ store: ExpertStore, streaming: ExpertStreaming, plan: ExpertCacheBudgetPlan) throws {
        store.warmStart = false
        store.nextLayerPrefetch = false
        try store.applyEvictionPolicy(streaming.evictionPolicy)
        try store.configureSlots(capacity: plan.cacheBytes, budget: plan)
        store.configureRAMTier(streaming.ramTierBytes ?? .zero)
        store.applyWiredArenaIfEligible(host: .current(), wireArena: streaming.wireArena)
    }
}
