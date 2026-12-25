import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXVLM
import BasaltCore

final class ResidentExpertRoutingStore {
    static let defaultMaxPendingBytes = 4 * 1024 * 1024
    private(set) var routing = ExpertRouting()
    let expertCountsByLayer: [Int: Int]
    let maxPendingBytes: Int
    private var pending: [(layer: Int, indices: MLXArray)] = []
    private(set) var pendingBytes = 0

    init(expertCountsByLayer: [Int: Int], maxPendingBytes: Int = defaultMaxPendingBytes) {
        self.expertCountsByLayer = expertCountsByLayer
        self.maxPendingBytes = max(1, maxPendingBytes)
    }

    var pendingCount: Int { pending.count }

    func record(layer: Int, indices: MLXArray) {
        guard indices.size > 0 else { return }
        let entryBytes = max(1, indices.nbytes)
        if !pending.isEmpty, pendingBytes + entryBytes > maxPendingBytes {
            drain()
        }
        pending.append((layer, stopGradient(indices)))
        pendingBytes += entryBytes
        if pendingBytes >= maxPendingBytes {
            drain()
        }
    }

    func drain() {
        guard !pending.isEmpty else { return }
        let batch = pending
        pending.removeAll(keepingCapacity: true)
        pendingBytes = 0
        let flat = batch.map { $0.indices.reshaped(-1).asType(.int32) }
        eval(flat)
        for (item, arr) in zip(batch, flat) {
            let experts = arr.asArray(Int32.self).map(Int.init)
            routing.record(module: item.layer, experts)
        }
    }

    func snapshot() -> ExpertTelemetry {
        drain()
        return ExpertTelemetry(
            cache: ExpertCacheStats(),
            capacityBytes: 0,
            layers: routing.layers(expertCounts: expertCountsByLayer)
        )
    }
}

private protocol ResidentExpertTapMarker: AnyObject {
    var routingStore: ResidentExpertRoutingStore { get }
}

final class TappedSwitchLinear: SwitchLinear, ResidentExpertTapMarker, UntracedModule {
    let routingStore: ResidentExpertRoutingStore
    let layerIndex: Int

    init?(wrapping source: SwitchLinear, layerIndex: Int, store: ResidentExpertRoutingStore) {
        let params = Dictionary(source.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        guard let weight = params["weight"], weight.ndim >= 3 else { return nil }
        self.routingStore = store
        self.layerIndex = layerIndex
        super.init(
            inputDims: weight.dim(2),
            outputDims: weight.dim(1),
            numExperts: weight.dim(0),
            weight: weight,
            bias: params["bias"]
        )
        train(source.training)
    }

    override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        if x.ndim > 0, x.size == x.dim(-1) {
            routingStore.record(layer: layerIndex, indices: indices)
        }
        return super.callAsFunction(x, indices, sortedIndices: sortedIndices)
    }
}

package enum ResidentExpertRoutingTap {
    package static func installIfNeeded(in model: Module) {
        guard !(model is Inkling2Model),
              ExpertStreamingLoader.store(in: model) == nil,
              store(in: model) == nil else {
            return
        }
        var selected: [(path: String, layer: Int, module: SwitchLinear, experts: Int)] = []
        var seenLayers = Set<Int>()
        for (path, module) in model.namedModules() {
            guard let sw = module as? SwitchLinear,
                  !(sw is StreamedSwitchLinear),
                  !(sw is MACaQStreamedSwitchLinear),
                  !(sw is ResidentExpertTapMarker),
                  isExactTappable(sw),
                  let experts = expertCount(of: sw) else {
                continue
            }
            let layer = layerIndex(from: path) ?? selected.count
            guard seenLayers.insert(layer).inserted else { continue }
            selected.append((path, layer, sw, experts))
        }
        guard !selected.isEmpty else { return }
        let counts = Dictionary(uniqueKeysWithValues: selected.map { ($0.layer, $0.experts) })
        let store = ResidentExpertRoutingStore(expertCountsByLayer: counts)
        var updates: [(String, Module)] = []
        for entry in selected {
            if let tapped = wrap(entry.module, layerIndex: entry.layer, store: store) {
                updates.append((entry.path, tapped))
            }
        }
        guard !updates.isEmpty else { return }
        do {
            try model.update(modules: ModuleChildren.unflattened(updates), verify: .noUnusedKeys)
            model.invalidateCompiledTraces()
        } catch {
            BasaltLogger(module: "ExpertRouting").warn("ResidentExpertRoutingTap install failed: \(error.localizedDescription)")
        }
    }

    static func store(in model: Module) -> ResidentExpertRoutingStore? {
        model.namedModules().lazy.compactMap { ($0.1 as? any ResidentExpertTapMarker)?.routingStore }.first
    }

    private static func wrap(_ module: SwitchLinear, layerIndex: Int, store: ResidentExpertRoutingStore) -> Module? {
        if let quantized = module as? QuantizedSwitchLinear {
            let params = Dictionary(quantized.parameters().flattened(), uniquingKeysWith: { first, _ in first })
            guard let weight = params["weight"], weight.ndim >= 3, let scales = params["scales"] else { return nil }
            let source = TappedQuantizedSwitchLinear.Source(linear: quantized, weight: weight, scales: scales, params: params)
            return TappedQuantizedSwitchLinear(source: source, layerIndex: layerIndex, store: store)
        }
        return TappedSwitchLinear(wrapping: module, layerIndex: layerIndex, store: store)
    }

    private static func isExactTappable(_ module: SwitchLinear) -> Bool {
        let id = ObjectIdentifier(type(of: module))
        return id == ObjectIdentifier(QuantizedSwitchLinear.self) || id == ObjectIdentifier(SwitchLinear.self)
    }

    private static func expertCount(of module: SwitchLinear) -> Int? {
        guard let weight = module.parameters().flattened().first(where: { $0.0 == "weight" })?.1,
              weight.ndim >= 3, weight.dim(0) > 1 else {
            return nil
        }
        return weight.dim(0)
    }

    private static func layerIndex(from path: String) -> Int? {
        let parts = path.split(separator: ".")
        for index in parts.indices where parts[index] == "layers" || parts[index] == "blocks" {
            let next = parts.index(after: index)
            if next < parts.endIndex, let parsed = Int(parts[next]) {
                return parsed
            }
        }
        return nil
    }
}

package enum ActiveWeightEstimator {
    private static let nonTextDecodeRoots: Set<Substring> = [
        "vision_model", "vision_tower", "vision_encoder", "vision_connector",
        "vision_fusion", "vision_adapter", "vision_projection", "vision_embedder",
        "visual", "multi_modal_projector", "mm_projector", "audio_tower",
        "audio_projector", "embed_vision", "embed_audio", "density_router",
    ]
    private static let mirageNonTextDecodeRoots: Set<Substring> = ["dense", "pe_gate"]
    private static let nemotronTranscribeNonTextDecodeRoots: Set<Substring> = ["perception"]

    private struct EstimationContext {
        let isVLM: Bool
        let isMirage: Bool
        let isNemotronTranscribe: Bool
        let photon: PHOTONModel?
        let expertsPerToken: Int?
        let routedCounts: [String: Int]
        let inputOnlyRows: [String: Int]
        let diskEmbeddings: Set<String>
    }

    package static func activeBytes(model: Module, expertsPerToken: Int?) -> UInt64 {
        let streamedStore = ExpertStreamingLoader.store(in: model)
        if streamedStore != nil, (expertsPerToken ?? 0) <= 0 {
            return 0
        }
        let isVLM = model is any VLMModel
        let isMirage = model is MirageModel
        let isNemotronTranscribe = model is NemotronTranscribeModel
        let photon = model as? PHOTONModel
        var inputOnlyRows = inputOnlyEmbeddingRows(
            in: model,
            isVLM: isVLM,
            isMirage: isMirage,
            isNemotronTranscribe: isNemotronTranscribe
        )
        if let photon {
            inputOnlyRows["encoder_embed_tokens"] = photon.encoderEmbedTokens.shape.0
            if photon.configuration.tieWordEmbeddings {
                inputOnlyRows.removeValue(forKey: "decoder_embed_tokens")
            } else {
                inputOnlyRows["decoder_embed_tokens"] = photon.decoderEmbedTokens.shape.0
            }
        }
        let ctx = EstimationContext(
            isVLM: isVLM,
            isMirage: isMirage,
            isNemotronTranscribe: isNemotronTranscribe,
            photon: photon,
            expertsPerToken: expertsPerToken,
            routedCounts: routedExpertCounts(in: model),
            inputOnlyRows: inputOnlyRows,
            diskEmbeddings: diskEmbeddingPaths(in: model)
        )
        var total = model.parameters().flattened().reduce(0.0) { acc, item in
            acc + parameterContribution(name: item.0, array: item.1, context: ctx)
        }
        if let streamedStore, let k = expertsPerToken, k > 0 {
            for layout in streamedStore.layouts {
                total += Double(layout.expertBytes.rawValue) * Double(min(k, layout.numExperts))
            }
        }
        guard total.isFinite, total > 0 else { return 0 }
        return UInt64(total.rounded())
    }

    private static func isNonTextDecodePath(
        _ path: String,
        isVLM: Bool,
        isMirage: Bool,
        isNemotronTranscribe: Bool
    ) -> Bool {
        guard let first = path.split(separator: ".").first else { return false }
        if isVLM, nonTextDecodeRoots.contains(first) { return true }
        if isMirage, mirageNonTextDecodeRoots.contains(first) { return true }
        return isNemotronTranscribe && nemotronTranscribeNonTextDecodeRoots.contains(first)
    }

    private static func parameterContribution(
        name: String,
        array: MLXArray,
        context: EstimationContext
    ) -> Double {
        if isNonTextDecodePath(
            name,
            isVLM: context.isVLM,
            isMirage: context.isMirage,
            isNemotronTranscribe: context.isNemotronTranscribe
        ) { return 0 }
        let owner = name.split(separator: ".").dropLast().joined(separator: ".")
        guard !context.diskEmbeddings.contains(owner) else { return 0 }
        let cadence = context.photon.map { photonCadence(for: name, model: $0) } ?? 1.0
        guard cadence > 0 else { return 0 }
        let bytes = Double(max(0, array.nbytes))
        let effectiveK = context.photon.flatMap { photonExpertsPerToken(for: name, model: $0) } ?? context.expertsPerToken
        if let totalExperts = context.routedCounts[owner],
           let k = effectiveK,
           k > 0, totalExperts > 0, k < totalExperts {
            return bytes * (Double(k) / Double(totalExperts)) * cadence
        }
        if let rows = context.inputOnlyRows[owner] {
            return (bytes / Double(rows)) * cadence
        }
        return bytes * cadence
    }

    private static func photonCadence(for name: String, model: PHOTONModel) -> Double {
        let cfg = model.configuration
        let parts = name.split(separator: ".")
        guard let first = parts.first else { return 1.0 }
        if first == "encoder_embed_tokens" {
            return (cfg.decodingMode == .recGen && cfg.levels > 1) ? 0.0 : 1.0
        }
        guard first == "levels", parts.count >= 3,
              let levelIndex = Int(parts[1]),
              levelIndex >= 0, levelIndex < cfg.levels else {
            return 1.0
        }
        let prevProduct = cfg.chunkFactors[..<levelIndex].reduce(1) { $0 * max(1, $1) }
        let cumProduct = prevProduct * max(1, cfg.chunkFactors[levelIndex])
        switch parts[2] {
        case "decoder":
            return 1.0 / Double(prevProduct)
        case "encoder", "chunker":
            if cfg.decodingMode == .recGen && cfg.levels > 1 && levelIndex < cfg.levels - 1 {
                return 0.0
            }
            return 1.0 / Double(cumProduct)
        case "converter":
            return 1.0 / Double(cumProduct)
        case "start_latent":
            return 0.0
        default:
            return 1.0
        }
    }

    private static func photonExpertsPerToken(for name: String, model: PHOTONModel) -> Int? {
        let parts = name.split(separator: ".")
        guard parts.count >= 2, parts[0] == "levels", let levelIndex = Int(parts[1]) else { return nil }
        return model.configuration.moeSpec(at: levelIndex)?.numExpertsPerToken
    }

    private static func diskEmbeddingPaths(in model: Module) -> Set<String> {
        Set(model.namedModules().compactMap { $0.1 is DiskEmbedding ? $0.0 : nil })
    }

    private static func routedExpertCounts(in model: Module) -> [String: Int] {
        var counts: [String: Int] = [:]
        for (path, module) in model.namedModules() {
            if let sw = module as? SwitchLinear,
               let weight = sw.parameters().flattened().first(where: { $0.0 == "weight" })?.1,
               weight.ndim >= 3, weight.dim(0) > 1 {
                counts[path] = weight.dim(0)
            } else if let qtip = module as? QTIPSwitchLinear, qtip.weight.ndim >= 3, qtip.weight.dim(0) > 1 {
                counts[path] = qtip.weight.dim(0)
            }
        }
        return counts
    }

    private static func inputOnlyEmbeddingRows(
        in model: Module,
        isVLM: Bool,
        isMirage: Bool,
        isNemotronTranscribe: Bool
    ) -> [String: Int] {
        var tables: [(path: String, shape: [Int])] = []
        var headShapes = Set<[Int]>()
        for (path, module) in model.namedModules() {
            if isNonTextDecodePath(
                path,
                isVLM: isVLM,
                isMirage: isMirage,
                isNemotronTranscribe: isNemotronTranscribe
            ) { continue }
            if let table = module as? Embedding, table.weight.ndim == 2, table.weight.dim(0) > 0 {
                tables.append((path, [table.shape.0, table.shape.1]))
            } else if let head = module as? Linear, head.weight.ndim == 2 {
                headShapes.insert([head.shape.0, head.shape.1])
            }
        }
        var rows: [String: Int] = [:]
        for table in tables where headShapes.contains(table.shape) || table.path.hasSuffix("_per_layer") {
            rows[table.path] = table.shape[0]
        }
        return rows
    }

    private static func positiveStrictInt(_ raw: Any?) -> Int? {
        guard let raw, let number = raw as? NSNumber,
              CFGetTypeID(number) != CFBooleanGetTypeID(),
              let value = raw as? Int, value > 0 else { return nil }
        return value
    }

    package static func resolveExpertsPerToken(from json: [String: Any]) -> Int? {
        let text = json["text_config"] as? [String: Any]
        let llm = json["llm_config"] as? [String: Any]
        for key in ["num_experts_per_tok", "num_experts_per_token", "top_k_experts", "moe_topk", "num_selected_experts"] {
            if let value = positiveStrictInt(text?[key]) ?? positiveStrictInt(llm?[key]) ?? positiveStrictInt(json[key]) {
                return value
            }
        }
        return nil
    }
}

final class TappedQuantizedSwitchLinear: QuantizedSwitchLinear, ResidentExpertTapMarker, UntracedModule {
    let routingStore: ResidentExpertRoutingStore
    let layerIndex: Int

    struct Source {
        let linear: QuantizedSwitchLinear
        let weight: MLXArray
        let scales: MLXArray
        let params: [String: MLXArray]
    }

    override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        if x.ndim > 0, x.size == x.dim(-1) {
            routingStore.record(layer: layerIndex, indices: indices)
        }
        return super.callAsFunction(x, indices, sortedIndices: sortedIndices)
    }

    init(source: Source, layerIndex: Int, store: ResidentExpertRoutingStore) {
        self.routingStore = store
        self.layerIndex = layerIndex
        super.init(
            weight: source.weight,
            scales: source.scales,
            biases: source.params["biases"],
            bias: source.params["bias"],
            inputDims: source.scales.dim(2) * source.linear.groupSize,
            outputDims: source.weight.dim(1),
            numExperts: source.weight.dim(0),
            groupSize: source.linear.groupSize,
            bits: source.linear.bits,
            mode: source.linear.mode,
            globalScale: source.params["global_scale"]
        )
        train(source.linear.training)
    }
}
