import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package struct WeightConverter: Sendable {
    package enum Format: String, Sendable, CaseIterable { case mlx, hf }

    package enum Precision: Sendable, Equatable {
        case source
        case affine(bits: Int, groupSize: Int)
        case mixed(MixedBits)
        case nf4(groupSize: Int)
        case mxfp4
        case nvfp4
        case dense(DType?)
    }

    package enum Failure: LocalizedError {
        case options(String)
        case refused(String)
        case malformed(String)

        package var errorDescription: String? {
            switch self {
            case .options(let message), .refused(let message), .malformed(let message): message
            }
        }
    }

    package struct Summary: Sendable {
        package var tensors = 0
        package var outputTensors = 0
        package var bytesBefore = 0
        package var bytesAfter = 0
        package var shards = 0
        package var plan: BitPlan?
        package var sinq: SINQSummary?
        package var groupMisfits: [String: GroupMisfit] = [:]
        package var groupFallbacks: [String: BaseConfiguration.Quantization] = [:]
        package var zeroDequantMergedLayers = 0
        package var adapterInitPath: String?
    }

    package var precision: Precision
    package var format: Format
    package var adapter: URL?
    package var moeFuseMean: Bool
    package var recipe: SINQRecipe
    package var sinqConfig: SINQConfig
    package var maxShardBytes = 5 << 30
    package var adapterMergeMode: AdapterMergeMode = .auto
    package var loftqConfig: LoftQConfig = LoftQConfig()
    package var adapterInitOutput: URL?
    package var baseContext: PEFTBaseContext = PEFTBaseContext()
    package var assumeResidualBase: Bool {
        get { baseContext.assumeResidualBase }
        set { baseContext.assumeResidualBase = newValue }
    }
    var allowsBareStackedExperts = false
    var requiresCanonicalDecode = false

    package init(
        precision: Precision,
        format: Format = .mlx,
        adapter: URL? = nil,
        recipe: SINQRecipe = .rtn,
        sinqConfig: SINQConfig = SINQConfig(),
        moeFuseMean: Bool = false
    ) {
        self.precision = precision
        self.format = format
        self.adapter = adapter
        self.recipe = recipe
        self.sinqConfig = sinqConfig
        self.moeFuseMean = moeFuseMean
    }

    package static func precision(
        quantize: String?, dequantize: String?, format: Format, budgetGB: Double? = nil
    ) throws(Failure) -> Precision {
        guard budgetGB == nil || quantize?.hasPrefix("mixed:") == true else { throw .options("--budget-gb goes with --quantize mixed:<low>:<high>:<group>") }
        switch (quantize, dequantize) {
        case (_?, _?):
            throw .options("--quantize and --dequantize exclude each other")
        case (let spec?, nil):
            guard format == .mlx else { throw .options("--format hf writes dense weights; drop --quantize") }
            return try quantization(spec, budgetGB: budgetGB)
        case (nil, let name?):
            guard let dtype = ["bf16": DType.bfloat16, "f16": DType.float16][name] else {
                throw .options("--dequantize takes bf16 or f16, got '\(name)'")
            }
            return .dense(dtype)
        case (nil, nil):
            return format == .hf ? .dense(nil) : .source
        }
    }

    static func quantization(_ spec: String, budgetGB: Double?) throws(Failure) -> Precision {
        let parts = spec.split(separator: ":")
        let numbers = parts.dropFirst().compactMap { Int($0) }
        let bitsValid = numbers.dropLast().allSatisfy { [2, 3, 4, 5, 6, 8].contains($0) } && [32, 64, 128].contains(numbers.last ?? 0)
        switch parts.first.map(String.init) {
        case "mxfp4" where parts.count == 1:
            return .mxfp4
        case "nvfp4" where parts.count == 1:
            return .nvfp4
        case "nf4" where parts.count == 2 && numbers.count == 1 && [32, 64, 128].contains(numbers[0]):
            return .nf4(groupSize: numbers[0])
        case "affine" where parts.count == 3 && numbers.count == 2 && bitsValid:
            return .affine(bits: numbers[0], groupSize: numbers[1])
        case "mixed" where parts.count == 4 && numbers.count == 3 && bitsValid && numbers[0] < numbers[1]:
            guard let budgetGB, budgetGB.isFinite, budgetGB > 0, budgetGB * 1e9 < Double(Int.max) else { throw .options("--quantize mixed needs --budget-gb, a positive size in GB (10^9 bytes)") }
            return .mixed(MixedBits(low: numbers[0], high: numbers[1], groupSize: numbers[2], budgetBytes: Int(budgetGB * 1e9)))
        default:
            throw .options(
                "--quantize takes affine:<bits>:<group>, mixed:<low>:<high>:<group> (bits 2-6 or 8, low below high, group 32, 64 or 128), nf4:<group> (group 32, 64 or 128), mxfp4 or nvfp4, got '\(spec)'")
        }
    }

    @discardableResult
    package func run(source: URL, output: URL) throws -> Summary {
        try Self.checkOutput(output, source: source)
        let configURL = source.appending(component: "config.json")
        guard let sourceConfig = ModelCache.config(at: source) else { throw Failure.malformed("\(configURL.path) is missing or unreadable") }
        let layout = try SourceLayout(directory: source, config: sourceConfig, configData: Data(contentsOf: configURL))
        let config = if case .nf4 = precision {
            Self.recordingNF4Passthrough(sourceConfig, layout)
        } else if precision == .nvfp4 {
            Self.recordingNonLinearPassthrough(sourceConfig, layout)
        } else {
            sourceConfig
        }
        try checkNF4Source(layout, source: source)
        if recipe.emitsInitialAdapter {
            switch precision {
            case .source, .dense:
                throw Failure.refused("\(recipe.rawValue) requires a quantized target")
            default:
                break
            }
            if let adapterInitOutput {
                try Self.checkOutput(adapterInitOutput, source: source)
            }
        }
        let effectiveBase = PEFTBaseContext.detect(fromModelDirectory: source, assumeResidualBase: baseContext.assumeResidualBase)
        let lora = try adapter.map {
            try LoRAUpdate(directory: $0, keys: layout.shardOf, baseContext: effectiveBase, moeFuseMean: moeFuseMean)
        }
        return try executeRun(source: source, output: output, layout: layout, config: config, lora: lora)
    }

    private func executeRun(
        source: URL,
        output: URL,
        layout: SourceLayout,
        config: [String: Any],
        lora: LoRAUpdate?
    ) throws -> Summary {
        var converter = self
        converter.allowsBareStackedExperts = layout.allowsBareStackedExperts
        converter.requiresCanonicalDecode = [
            "macaq_quantization", "flatquant_quantization", "lirquant_quantization", "qtip_quantization", "prism_hadamard",
        ].contains { config[$0] != nil }
        var bitPlan: BitPlan?
        if case .mixed(var mixed) = precision {
            let made = try converter.plan(layout, mixed)
            mixed.highLayers = made.highLayers
            converter.precision = .mixed(mixed)
            bitPlan = made
        }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        do {
            try converter.copySidecars(from: source, to: output, config: config)
            var summary: Summary
            if converter.recipe.emitsInitialAdapter {
                summary = try converter.streamQuantAligned(layout, lora: lora, config: config, to: output)
            } else if converter.recipe == .rtn {
                summary = try converter.stream(layout, lora: lora, to: output)
            } else {
                let inInfo = SINQStreamInputs(config: config, lora: lora, activationRMS: [:], calibrationTokens: 0)
                (summary, _) = try converter.streamWithSINQ(layout, inputs: inInfo, to: output)
            }
            summary.plan = bitPlan
            return summary
        } catch {
            try? FileManager.default.removeItem(at: output)
            if let adapterInitOutput, !Self.canonical(adapterInitOutput).starts(with: Self.canonical(output)) {
                try? FileManager.default.removeItem(at: adapterInitOutput)
            }
            throw error
        }
    }
}

extension WeightConverter {
    func stream(_ layout: SourceLayout, lora: LoRAUpdate?, to output: URL) throws -> Summary {
        var writer = ShardWriter(directory: output, maxBytes: maxShardBytes, metadata: ["format": format == .hf ? "pt" : "mlx"])
        var summary = Summary()
        for shard in layout.shards {
            var arrays = try loadArrays(url: shard)
            for key in arrays.keys.sorted() where !layout.isCompanion(key) {
                guard let tensor = arrays.removeValue(forKey: key) else { continue }
                let packed = try layout.packed(key, taking: &arrays)
                let converted = try convertTracked(key, tensor, packed: packed, lora: lora, sourceQuantized: layout.quantization != nil)
                let outputs = converted.outputs
                if converted.zeroDequantMerged { summary.zeroDequantMergedLayers += 1 }
                noteGroupChoice(key, tensor, packed: packed, sourceQuantized: layout.quantization != nil, into: &summary)
                let inputs = [tensor, packed?.scales, packed?.biases, packed?.globalScale].compactMap { $0 }
                summary.tensors += inputs.count
                summary.bytesBefore += inputs.reduce(0) { $0 + $1.nbytes }
                summary.outputTensors += outputs.count
                summary.bytesAfter += outputs.values.reduce(0) { $0 + $1.nbytes }
                try writer.add(outputs)
            }
        }
        summary.shards = try writer.finish()
        try finishGroupChoices(summary, output: output)
        return summary
    }

    func convert(
        _ key: String, _ tensor: MLXArray, packed: PackedWeight?, lora: LoRAUpdate?, sourceQuantized: Bool
    ) throws -> [String: MLXArray] {
        try convertTracked(key, tensor, packed: packed, lora: lora, sourceQuantized: sourceQuantized).outputs
    }

    private func convertTracked(
        _ key: String, _ tensor: MLXArray, packed: PackedWeight?, lora: LoRAUpdate?, sourceQuantized: Bool
    ) throws -> (outputs: [String: MLXArray], zeroDequantMerged: Bool) {
        if let overridden = try convertWithLongLoRAExtra(key, tensor, packed: packed, lora: lora, sourceQuantized: sourceQuantized) {
            return (overridden, false)
        }
        if let fullRankMerged = try convertWithFullRankDelta(key, tensor, packed: packed, lora: lora, sourceQuantized: sourceQuantized) {
            return (fullRankMerged, false)
        }
        let isWeight = key.hasSuffix(".weight")
        let base = isWeight ? String(key.dropLast(".weight".count)) : key
        let pair = isWeight ? lora?.pairs[base] : nil
        let special = specialFormat(key, tensor, packed: packed, sourceQuantized: sourceQuantized)
        let target = targetQuantization(key, tensor, packed: packed, sourceQuantized: sourceQuantized)
        if pair == nil, let unchanged = unchangedOutput(key, tensor, packed: packed, special: special, target: target) {
            return (unchanged, false)
        }
        if let pair, let lora, adapterMergeMode != .denseRequant {
            if LoRAUpdate.canMergeZeroDequant(
                pair: pair,
                packed: packed,
                target: target,
                special: special,
                requiresCanonicalDecode: requiresCanonicalDecode
            ) {
                let merged = try LoRAUpdate.mergeZeroDequant(
                    tensor: tensor, packed: packed!, pair: pair, scale: lora.scale, base: base
                )
                return (merged, true)
            }
            if adapterMergeMode == .zeroDequant {
                throw Failure.refused("zero-dequant merge is not supported on layer \(base); check affine mode, group-size divisibility, and target format")
            }
        }
        var weight = Self.dense(tensor, packed)
        if let pair, let lora { weight = try LoRAUpdate.merged(weight, pair, scale: lora.scale, layer: base) }
        if let special { return (encodedSpecial(special, weight: weight, base: base), false) }
        guard let target else { return ([key: cast(weight)], false) }
        let (wq, scales, biases) = MLX.quantized(weight, groupSize: target.groupSize, bits: target.bits, mode: target.mode)
        return (PackedWeight(scales: scales, biases: biases, quantization: target).arrays(base, weight: wq), false)
    }

    func targetQuantization(
        _ key: String, _ tensor: MLXArray, packed: PackedWeight?, sourceQuantized: Bool
    ) -> BaseConfiguration.Quantization? {
        switch precision {
        case .dense:
            return nil
        case .source, .nf4, .mxfp4:
            return packed?.quantization
        case .nvfp4:
            return packed?.directGlobalScale == true ? nil : packed?.quantization
        case .affine(let bits, let groupSize):
            guard let group = Self.fittingGroup(key, tensor, packed: packed, sourceQuantized: sourceQuantized, requested: groupSize, allowBareExperts: allowsBareStackedExperts) else { return nil }
            return BaseConfiguration.Quantization(groupSize: group, bits: bits)
        case .mixed(let mixed):
            guard let group = Self.fittingGroup(key, tensor, packed: packed, sourceQuantized: sourceQuantized, requested: mixed.groupSize, allowBareExperts: allowsBareStackedExperts) else { return nil }
            return BaseConfiguration.Quantization(groupSize: group, bits: mixed.bits(layer: Self.layerBase(key)))
        }
    }

    static func layerBase(_ key: String) -> String {
        key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
    }

    static func isBareStackedExpert(_ path: [Substring]) -> Bool {
        path.count >= 2
            && path[path.count - 2] == "experts"
            && (path.last == "gate_up_proj" || path.last == "down_proj")
    }

    static func quantizable(
        _ key: String, _ tensor: MLXArray, packed: PackedWeight?, sourceQuantized: Bool, groupSize: Int, allowBareExperts: Bool = false
    ) -> Bool {
        if let packed { return (packed.scales.dim(-1) * packed.quantization.groupSize) % groupSize == 0 }
        return !sourceQuantized && isLinearLike(key, tensor, allowBareExperts: allowBareExperts) && tensor.dim(-1) % groupSize == 0
    }

    static func dense(_ tensor: MLXArray, _ packed: PackedWeight?) -> MLXArray {
        guard let packed else { return tensor }
        if packed.directGlobalScale, let globalScale = packed.globalScale {
            return UniversalSourceReader.dequantizeDirectGlobalScale(
                tensor, scales: packed.scales, biases: packed.biases,
                globalScale: globalScale, quantization: packed.quantization)
        }
        return UniversalSourceReader.dequantizeWithGlobalScale(
            tensor, scales: packed.scales, biases: packed.biases,
            globalScale: packed.globalScale, quantization: packed.quantization)
    }

    static func isLinearLike(_ key: String, _ tensor: MLXArray, allowBareExperts: Bool = false) -> Bool {
        (2 ... 3).contains(tensor.ndim) && tensor.dtype.isFloatingPoint && isLinearPath(key, allowBareExperts: allowBareExperts)
    }

    static func isLinearPath(_ key: String, allowBareExperts: Bool = false) -> Bool {
        let path = key.split(separator: ".")
        let bareExpert = allowBareExperts && isBareStackedExpert(path)
        guard path.last == "weight" || bareExpert else { return false }
        let parents = bareExpert ? path[...] : path.dropLast()
        return !parents.contains { part in
            part == "gate" || part == "per_layer_inputs"
                || ["embed", "norm", "router", "vision", "visual", "audio"].contains { part.contains($0) }
        }
    }

    static func takesNF4(
        _ key: String, _ tensor: MLXArray, packed: PackedWeight?, sourceQuantized: Bool, groupSize: Int, allowBareExperts: Bool = false
    ) -> Bool {
        guard (2 ... 3).contains(tensor.ndim), isLinearPath(key, allowBareExperts: allowBareExperts) else { return false }
        guard let packed else { return !sourceQuantized && tensor.dtype.isFloatingPoint && tensor.dim(-1) % groupSize == 0 }
        return packed.quantization.bits == 4 && packed.quantization.mode == .affine
            && (packed.scales.dim(-1) * packed.quantization.groupSize) % groupSize == 0
    }

    func cast(_ tensor: MLXArray) -> MLXArray {
        guard case .dense(let dtype?) = precision, tensor.dtype.isFloatingPoint, tensor.dtype != dtype else { return tensor }
        return tensor.asType(dtype)
    }
}

extension WeightConverter {
    static func checkOutput(_ output: URL, source: URL) throws(Failure) {
        guard !FileManager.default.fileExists(atPath: output.path) else {
            throw .refused("\(output.path) exists; --out must name a new directory")
        }
        guard !canonical(output).starts(with: canonical(source)) else {
            throw .refused("\(output.path) is inside the source \(source.path), which is never written")
        }
    }

    func checkNF4Source(_ layout: SourceLayout, source: URL) throws(Failure) {
        guard case .nf4 = precision else { return }
        let unbiased = layout.shardOf.keys.filter { $0.hasSuffix(".scales") && layout.shardOf[String($0.dropLast(".scales".count)) + ".biases"] == nil }
        guard let example = unbiased.min() else { return }
        throw .refused("\(source.path) has quantized layers without biases (\(example)); nf4 conversion needs a dense or affine source, since the loader reads scales without biases as nf4")
    }

    static func canonical(_ url: URL) -> [String] {
        var existing = url.standardizedFileURL
        var missing: [String] = []
        while !FileManager.default.fileExists(atPath: existing.path), existing.pathComponents.count > 1 {
            missing.insert(existing.lastPathComponent, at: 0)
            existing = existing.deletingLastPathComponent()
        }
        return existing.resolvingSymlinksInPath().pathComponents + missing
    }

    func copySidecars(from source: URL, to output: URL, config: [String: Any]) throws {
        let fileManager = FileManager.default
        for name in try fileManager.contentsOfDirectory(atPath: source.path) where !name.hasPrefix(".") {
            let lowercased = name.lowercased()
            guard lowercased != "config.json", !lowercased.hasSuffix(".safetensors"), !lowercased.hasSuffix(".safetensors.index.json") else { continue }
            let file = source.appending(component: name).resolvingSymlinksInPath()
            guard (try file.resourceValues(forKeys: [.isRegularFileKey])).isRegularFile == true else { continue }
            try fileManager.copyItem(at: file, to: output.appending(component: name))
        }
        var config = config
        let disabledLayers = Self.disabledQuantizationEntries(in: config)
        switch precision {
        case .source:
            break
        case .dense:
            config["quantization"] = nil
            config["quantization_config"] = nil
        case .affine(let bits, let groupSize):
            let block = Self.mergingDisabled(disabledLayers, into: ["bits": bits, "group_size": groupSize, "mode": "affine"])
            config["quantization"] = block
            config["quantization_config"] = block
        case .mixed(let mixed):
            let block = Self.mergingDisabled(disabledLayers, into: mixed.configBlock)
            config["quantization"] = block
            config["quantization_config"] = block
        case .nf4(let groupSize):
            var block = config["quantization"] as? [String: Any] ?? [:]
            (block["bits"], block["group_size"], block["mode"]) = (4, groupSize, "nf4")
            block["quant_method"] = nil
            let merged = Self.mergingDisabled(disabledLayers, into: block)
            config["quantization"] = merged
            config["quantization_config"] = merged
        case .mxfp4:
            let block = Self.mergingDisabled(disabledLayers, into: ["bits": 4, "group_size": 32, "mode": "mxfp4"])
            config["quantization"] = block
            config["quantization_config"] = block
        case .nvfp4:
            var block: [String: Any] = ["bits": 4, "group_size": 16, "mode": "nvfp4"]
            for (k, v) in Self.nonLinearQuantizationEntries(in: config) where block[k] == nil { block[k] = v }
            let merged = Self.mergingDisabled(disabledLayers, into: block)
            config["quantization"] = merged
            config["quantization_config"] = merged
        }
        if precision != .source { config["raon_global_scaled_linears"] = nil }
        try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys])
            .write(to: output.appending(component: "config.json"))
    }

    static func disabledQuantizationEntries(in config: [String: Any]) -> [String: Bool] {
        var disabled: [String: Bool] = [:]
        for section in [config["quantization"] as? [String: Any], config["quantization_config"] as? [String: Any]].compactMap({ $0 }) {
            for (key, value) in section where !["bits", "group_size", "mode"].contains(key) {
                if let num = value as? NSNumber, CFGetTypeID(num) == CFBooleanGetTypeID(), !num.boolValue {
                    disabled[key] = false
                }
            }
        }
        return disabled
    }

    static func mergingDisabled(_ disabled: [String: Bool], into block: [String: Any]) -> [String: Any] {
        var merged = block
        for (key, value) in disabled where merged[key] == nil { merged[key] = value }
        return merged
    }
}

struct PackedWeight {
    var scales: MLXArray
    var biases: MLXArray?
    var globalScale: MLXArray? = nil
    var directGlobalScale: Bool = false
    var quantization: BaseConfiguration.Quantization

    func arrays(_ base: String, weight: MLXArray) -> [String: MLXArray] {
        var arrays = [base + ".weight": weight, base + ".scales": scales]
        arrays[base + ".biases"] = biases
        arrays[base + ".global_scale"] = globalScale
        return arrays
    }
}

struct SourceLayout {
    let shards: [URL]
    let shardOf: [String: URL]
    let quantization: BaseConfiguration.PerLayerQuantization?
    let allowsBareStackedExperts: Bool
    let globalScaledLinears: Set<String>

    init(directory: URL, config: [String: Any], configData: Data) throws {
        let index = (try? Data(contentsOf: directory.appending(component: "model.safetensors.index.json")))
            .flatMap { (try? JSONSerialization.jsonObject(with: $0)) as? [String: Any] }
        let files = Set(try FileManager.default.contentsOfDirectory(atPath: directory.path))
        shards = ModelDeepCheck.weightFiles(in: files, prefix: "", weightMap: index?["weight_map"] as? [String: String])
            .map { directory.appending(component: $0) }
        guard !shards.isEmpty else { throw WeightConverter.Failure.malformed("no .safetensors weights in \(directory.path)") }
        var shardOf: [String: URL] = [:]
        for shard in shards {
            for key in try loadArrays(url: shard).keys { shardOf[key] = shard }
        }
        self.shardOf = shardOf
        let modelType = (config["model_type"] as? String)
            ?? ((config["text_config"] as? [String: Any])?["model_type"] as? String)
        allowsBareStackedExperts = modelType.map { AliceAIModel.supportedModelTypes.contains($0.lowercased()) } ?? false
        globalScaledLinears = Self.directGlobalScaledLayers(in: config)
        quantization = (config["quantization"] == nil && config["quantization_config"] == nil)
            ? nil : try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData).perLayerQuantization
        for key in shardOf.keys where key.hasSuffix(".scales") {
            let base = String(key.dropLast(".scales".count))
            if shardOf[base + ".weight"] != nil, quantization?.quantization(layer: base) == nil {
                throw WeightConverter.Failure.malformed("\(base) is quantized but config.json has no quantization for it")
            }
        }
    }

    static func directGlobalScaledLayers(in config: [String: Any]) -> Set<String> {
        let entries = (config["raon_global_scaled_linears"] as? [String]) ?? []
        var out: Set<String> = []
        for entry in entries {
            out.insert(entry)
            out.insert(entry.hasPrefix("model.") ? String(entry.dropFirst("model.".count)) : "model.\(entry)")
        }
        return out
    }

    func isCompanion(_ key: String) -> Bool {
        let base: String
        if key.hasSuffix(".scales") { base = String(key.dropLast(".scales".count)) }
        else if key.hasSuffix(".biases") { base = String(key.dropLast(".biases".count)) }
        else if key.hasSuffix(".global_scale") { base = String(key.dropLast(".global_scale".count)) }
        else { return false }
        return shardOf[base + ".weight"] != nil && shardOf[base + ".scales"] != nil
    }

    func packed(_ key: String, taking arrays: inout [String: MLXArray]) throws -> PackedWeight? {
        guard key.hasSuffix(".weight") else { return nil }
        let base = String(key.dropLast(".weight".count))
        guard shardOf[base + ".scales"] != nil, let quantization = quantization?.quantization(layer: base) else { return nil }
        func take(_ name: String) throws -> MLXArray? {
            guard let shard = shardOf[name] else { return nil }
            return try arrays.removeValue(forKey: name) ?? loadArrays(url: shard)[name]
        }
        guard let scales = try take(base + ".scales") else { return nil }
        return PackedWeight(
            scales: scales, biases: try take(base + ".biases"),
            globalScale: try take(base + ".global_scale"),
            directGlobalScale: globalScaledLinears.contains(base),
            quantization: quantization)
    }
}

struct ShardWriter {
    let directory: URL
    let maxBytes: Int
    let metadata: [String: String]
    private var pending: [String: MLXArray] = [:]
    private var pendingBytes = 0
    private var written: [[String]] = []
    private var totalBytes = 0

    init(directory: URL, maxBytes: Int, metadata: [String: String]) {
        self.directory = directory
        self.maxBytes = maxBytes
        self.metadata = metadata
    }

    mutating func add(_ arrays: [String: MLXArray]) throws {
        let bytes = arrays.values.reduce(0) { $0 + $1.nbytes }
        if !pending.isEmpty, pendingBytes + bytes > maxBytes { try flush() }
        eval(Array(arrays.values))
        pending.merge(arrays) { _, new in new }
        pendingBytes += bytes
    }

    mutating func finish() throws -> Int {
        if !pending.isEmpty { try flush() }
        var weightMap: [String: String] = [:]
        for (index, keys) in written.enumerated() {
            let name = written.count == 1
                ? "model.safetensors" : String(format: "model-%05d-of-%05d.safetensors", index + 1, written.count)
            try FileManager.default.moveItem(at: part(index), to: directory.appending(component: name))
            for key in keys { weightMap[key] = name }
        }
        let index: [String: Any] = ["metadata": ["total_size": totalBytes], "weight_map": weightMap]
        try JSONSerialization.data(withJSONObject: index, options: [.prettyPrinted, .sortedKeys])
            .write(to: directory.appending(component: "model.safetensors.index.json"))
        return written.count
    }

    private mutating func flush() throws {
        try save(arrays: pending, metadata: metadata, url: part(written.count))
        written.append(Array(pending.keys))
        totalBytes += pendingBytes
        pending = [:]
        pendingBytes = 0
        Memory.clearCache()
    }

    private func part(_ index: Int) -> URL {
        directory.appending(component: "part-\(index).safetensors")
    }
}

extension WeightConverter {
    package static func quantizedNVFP4(_ weight: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        guard weight.ndim == 3 else {
            let global = maximum(abs(weight.asType(.float32)).max(), MLXArray(Float(1e-12)))
            let (wq, scales, _) = MLX.quantized(weight, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: global)
            return (wq, scales, global)
        }
        let experts = (0 ..< weight.dim(0)).map { quantizedNVFP4(weight[$0]) }
        return (stacked(experts.map(\.0)), stacked(experts.map(\.1)), stacked(experts.map(\.2)))
    }
}
