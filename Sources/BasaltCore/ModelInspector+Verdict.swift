import Foundation

extension ModelInspector {
    enum ShardOutcome: Sendable {
        case missingBlob
        case escapedSymlink
        case present(sizeBytes: Int64, header: Result<SafetensorsHeader, ShardProblem>?, tfq6Rates: Set<Int> = [])
    }

    struct ShardScan: Sendable {
        var errors: [String] = []
        var shards: [ShardInfo] = []
        var containers: [URL] = []
        var totalSizeBytes: Int64 = 0
        var dtypes = Set<String>()
        var tensors: [String: Tensor] = [:]
        var floating = FloatingHeaders()
        var tfq6Rates = Set<Int>()

        mutating func record(_ name: String, _ outcome: ShardOutcome, tensorPrefix: String = "") {
            switch outcome {
            case .missingBlob:
                errors.append("Weight shard points to a missing blob: \(name)")
                shards.append(ShardInfo(name: name, sizeBytes: 0, sizeFormatted: "0 B", valid: false))
                return
            case .escapedSymlink:
                errors.append("Weight shard symlink escapes model directory: \(name)")
                shards.append(ShardInfo(name: name, sizeBytes: 0, sizeFormatted: "0 B", valid: false))
                return
            case .present(let size, let header, let rates):
                guard size > 0 else {
                    errors.append("Weight shard is empty (0 bytes): \(name)")
                    shards.append(ShardInfo(name: name, sizeBytes: 0, sizeFormatted: "0 B", valid: false))
                    return
                }
                let (total, overflow) = totalSizeBytes.addingReportingOverflow(size)
                guard !overflow else {
                    errors.append("Weight shard size overflow: \(name)")
                    shards.append(ShardInfo(name: name, sizeBytes: size, sizeFormatted: formatBytes(size), valid: false))
                    return
                }
                totalSizeBytes = total
                tfq6Rates.formUnion(rates)
                var valid = true
                switch header {
                case .failure(let problem):
                    errors.append("\(problem.message): \(name)")
                    valid = false
                case .success(let parsed):
                    recordTensors(parsed, prefix: tensorPrefix)
                case nil:
                    break
                }
                shards.append(ShardInfo(name: name, sizeBytes: size, sizeFormatted: formatBytes(size), valid: valid))
            }
        }
    }

    package static func isResidentWeightExtension(_ suffix: String) -> Bool {
        ["safetensors", "tffp6", "aimodel", "mlirb"].contains(suffix.lowercased())
    }

    static func isWeightShard(_ url: URL) -> Bool {
        let ext = url.pathExtension.lowercased()
        return ext == "safetensors" || ext == "tffp6" || ext == "npz"
            || (ext == "bin" && url.lastPathComponent.hasPrefix("pytorch_model"))
    }

    static func requiredShards(index data: Data) -> Set<String>? {
        guard StreamingShardStamp.validMetadata(data),
              let indexJSON = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let weightMap = indexJSON["weight_map"] as? [String: String] else { return nil }
        return Set(weightMap.values)
    }
}

extension ModelInspector {
    struct QuantizationConfig: Sendable, Equatable {
        var gguf: NativeGGUF?
        var bits: Int?
        var groupSize: Int?
        var mode: String?
        var dtype: String?
        var qtipBPW: Double?
        var tfq6RateX2: Int?
        var measuredTFQ6Rates: Set<Int>
        var layerGroupSizes: [String: Int] = [:]
        let packedLayout: PackedLayout?
        let vectorIndex: VectorIndex?

        init(json: [String: Any]?, floating: FloatingHeaders = .init(), tfq6Rates: Set<Int> = []) {
            measuredTFQ6Rates = tfq6Rates
            packedLayout = PackedLayout(json, floating: floating)
            vectorIndex = VectorIndex(json)
            guard let json else { return }
            if let quantization = json["quantization"] as? [String: Any] {
                applyQuantizationSection(quantization, isLegacy: false)
            } else if let quantization = json["quantization_config"] as? [String: Any] {
                applyQuantizationSection(quantization, isLegacy: true)
            }
            if let qtip = json["qtip_quantization"] as? [String: Any] {
                qtipBPW = NativePackedSpanMath.finiteDouble(qtip["bpw"]) ?? 0
                mode = "qtip"
                groupSize = 16
            }
            applyModuleManifest(json, key: "macaq_quantization", modeName: "macaq")
            applyModuleManifest(json, key: "flatquant_quantization", modeName: "flatquant")
            applyModuleManifest(json, key: "lirquant_quantization", modeName: "lirquant")
            if let tag = packedLayout?.tag { mode = tag }
            dtype = json["torch_dtype"] as? String
            if let manifest = json["gguf_quantization"], !(manifest is NSNull) {
                gguf = NativeGGUF(manifest)
            }
        }

        private mutating func applyQuantizationSection(_ quantization: [String: Any], isLegacy: Bool) {
            let qMethod = (quantization["quant_method"] as? String)?.lowercased()
            let isD4S4 = qMethod == "d4s4" || qMethod == "lattice:d4"
            bits = (quantization["bits"] as? Int) ?? (isLegacy ? quantization["weight_bits"] as? Int : nil) ?? (isD4S4 ? 2 : nil)
            groupSize = quantization["group_size"] as? Int
            if isD4S4 { mode = "d4s4" }
            else if !isLegacy { mode = qMethod == "nf4" ? "nf4" : quantization["mode"] as? String }
            else { mode = (qMethod == nil || qMethod == "mlx") ? (quantization["mode"] as? String) : quantization["quant_method"] as? String }
            applyHiFloat4Defaults(quantization, qMethod: qMethod)
            applyTFQ6Defaults(quantization, qMethod: qMethod)
            for (layer, value) in quantization {
                if let override = value as? [String: Any], let size = override["group_size"] as? Int {
                    layerGroupSizes[layer] = size
                }
            }
        }

        private mutating func applyModuleManifest(_ json: [String: Any], key: String, modeName: String) {
            guard let manifest = json[key] as? [String: Any],
                  let modules = manifest["modules"] as? [String: Any] else { return }
            mode = modeName
            let hasBaseQuant = json["quantization"] != nil || json["quantization_config"] != nil
            if hasBaseQuant { bits = nil }
            var declared = Set<Int>()
            for (layer, raw) in modules {
                guard let entry = raw as? [String: Any] else { continue }
                if let g = entry["group_size"] as? Int {
                    layerGroupSizes[layer] = g
                    declared.insert(g)
                }
                if !hasBaseQuant, bits == nil {
                    bits = vectorIndex?.modules[layer]?.layout.indexBitWidth ?? entry["bits"] as? Int
                }
            }
            if !hasBaseQuant, groupSize == nil, declared.count == 1 { groupSize = declared.first }
        }

        var defaultGroupSize: Int {
            switch mode?.lowercased() {
            case "nvfp4": 16
            case "mxfp4", "mxfp8": 32
            default: 64
            }
        }

        func groupSize(forLayer layer: String) -> Int {
            let unscoped = layer.firstIndex(of: "/").map { String(layer[layer.index(after: $0)...]) } ?? layer
            for candidate in LayerPathCandidates.candidates(for: unscoped) {
                if let size = layerGroupSizes[candidate] { return size }
            }
            return groupSize ?? defaultGroupSize
        }
    }

    struct BitWidth: Sendable, Equatable {
        let bits: Int
        let description: String
        var mismatch: String? = nil
        var measuredGroups: [Int] = []
        var nativeGGUFOnly = false
        var nominalBitsPerWeight: Double? = nil

        func singleGroupSize(fallback: Int?) -> Int? {
            guard !measuredGroups.isEmpty else { return fallback }
            return measuredGroups.count == 1 ? measuredGroups.first : nil
        }

        static let invalid = BitWidth(bits: 0, description: "Invalid quantization metadata",
                                      mismatch: "Cannot determine a valid bit width from the supplied metadata")
    }
}

extension ModelInspector.QuantizationConfig {
    mutating func applyHiFloat4Defaults(_ quantization: [String: Any], qMethod: String?) {
        guard qMethod == "hifloat4" || mode?.lowercased() == "hifloat4" else { return }
        mode = "hifloat4"
        bits = bits ?? 4
        groupSize = groupSize ?? (quantization["group1_size"] as? Int)
    }

    mutating func applyTFQ6Defaults(_ quantization: [String: Any], qMethod: String?) {
        guard qMethod == "tfq6" || qMethod == "tfp6" || mode?.lowercased() == "tfq6" || mode?.lowercased() == "tfp6" else { return }
        mode = "tfq6"
        tfq6RateX2 = ModelInspector.TFQ6Spec.parse(quantization)?.rateX2
        if bits == nil, let rx2 = tfq6RateX2 {
            bits = max(1, Int((Double(rx2) * 0.5).rounded(.down)))
        }
        groupSize = groupSize ?? 128
    }

    func tfq6Width() -> ModelInspector.BitWidth {
        let rates = measuredTFQ6Rates
        let nominal = tfq6RateX2
        if mode == "tfq6", nominal == nil { return .invalid }
        if rates.count == 1, let nominal, !rates.contains(nominal) { return .invalid }
        guard let rate = nominal ?? rates.min() else { return .invalid }
        let bpw = Double(rate) * 0.5
        let detail = rates.count > 1
            ? "Mixed TFQ6 rates " + rates.sorted().map { String(Double($0) * 0.5) }.joined(separator: "/") + " bpw"
            : "\(bpw)-bit TFQ6 pure-ALU trellis"
        return ModelInspector.BitWidth(
            bits: max(1, rate / 2), description: detail,
            nominalBitsPerWeight: rates.count > 1 && nominal == nil ? nil : bpw)
    }
}

extension ModelInspector {
    static func bitWidth(tensors: [String: Tensor], dtypes: Set<String>, config: QuantizationConfig, modelId: String) -> BitWidth {
        if let layout = config.packedLayout { return layout.measure(tensors) }
        if let bpw = config.qtipBPW {
            guard (1 ... 8).contains(bpw), let bits = Int(exactly: bpw.rounded(.down)) else { return .invalid }
            return BitWidth(bits: bits, description: "\(bpw)-bit QTIP bitshift trellis", nominalBitsPerWeight: bpw)
        }
        if config.mode == "tfq6" || !config.measuredTFQ6Rates.isEmpty {
            return config.tfq6Width()
        }
        guard let vectorIndex = config.vectorIndex,
            let (measured, groups) = quantizedBits(tensors: tensors, config: config, index: vectorIndex)
        else { return .invalid }
        if let gguf = config.gguf {
            return gguf.measure(tensors, alongside: measured, groups: groups, config: config)
        }
        guard let common = mostCommon(Array(measured.values)) else {
            return unmeasuredBitWidth(dtypes: dtypes, config: config, modelId: modelId)
        }
        if let rate = vectorIndex.uniformRate(total: measured.count) {
            return BitWidth(bits: common, description: "\(rate)-bit MACaQ vector indices (measured from packed rows)", measuredGroups: groups)
        }
        let measuredBits = Set(measured.values).sorted()
        let measuredList = measuredBits.map(String.init).joined(separator: "/")
        let description = measuredBits.count > 1
            ? "mixed \(measuredList)-bit quantized (measured over \(measured.count) layers)"
            : "\(common)-bit quantized (measured from weights\(config.mode.map { ", \($0)" } ?? ""))"
        let mismatch = config.bits.flatMap { claimed in
            measuredBits.contains(claimed) ? nil : "config.json claims \(claimed)-bit but the weights are \(measuredList)-bit"
        }
        return BitWidth(bits: common, description: description, mismatch: mismatch, measuredGroups: groups)
    }

    static func unmeasuredBitWidth(dtypes: Set<String>, config: QuantizationConfig, modelId: String) -> BitWidth {
        let configDtype = config.dtype?.lowercased()
        if let bits = config.bits {
            return BitWidth(bits: bits, description: "\(bits)-bit quantized (from config.json; no packed layers to measure)")
        } else if config.mode?.lowercased() == "mxfp4" {
            return BitWidth(bits: 4, description: "4-bit quantized (MXFP4)")
        } else if config.mode?.lowercased() == "d4s4" {
            return BitWidth(bits: 2, description: "2-bit quantized (D4S4)")
        } else if config.mode?.lowercased() == "hifloat4" {
            return BitWidth(bits: 4, description: "4-bit quantized (HiFloat4, ~5.125 bpw)")
        } else if config.mode?.lowercased() == "tfq6" || config.mode?.lowercased() == "tfp6" {
            let b = config.bits ?? 2
            return BitWidth(bits: b, description: "\(b)-bit quantized (TFQ TFP6 pure-ALU trellis)")
        } else if dtypes.contains("I8") || dtypes.contains("U8") {
            return BitWidth(bits: 8, description: "8-bit quantized")
        } else if dtypes.contains("F16") || dtypes.contains("BF16") || configDtype?.contains("float16") == true {
            return BitWidth(bits: 16, description: "16-bit unquantized (FP16/BF16)")
        } else if dtypes.contains("F32") {
            return BitWidth(bits: 32, description: "32-bit floating point")
        } else if modelId.lowercased().contains("4bit") {
            return BitWidth(bits: 4, description: "4-bit (from repo name, unverified)")
        } else if modelId.lowercased().contains("8bit") {
            return BitWidth(bits: 8, description: "8-bit (from repo name, unverified)")
        }
        return BitWidth(bits: 16, description: "16-bit (default)")
    }

    static func quantizedBits(
        tensors: [String: Tensor],
        config: QuantizationConfig,
        index: VectorIndex
    ) -> (widths: [String: Int], groups: [Int])? {
        guard var bits = index.measure(tensors) else { return nil }
        var groupSizes = Set(index.modules.values.map(\.groupSize))
        let nf4 = config.mode?.lowercased() == "nf4"
        for (name, weight) in tensors where name.hasSuffix(".weight") && weight.dtype == "U32" {
            let layer = String(name.dropLast(".weight".count))
            guard bits[layer] == nil, let scales = tensors[layer + ".scales"],
                  let packed = weight.shape.last, let groups = scales.shape.last else { continue }
            if nf4, tensors[layer + ".biases"] == nil {
                bits[layer] = 4
                continue
            }
            let size = config.groupSize(forLayer: layer)
            let (denominator, tooManyGroups) = groups.multipliedReportingOverflow(by: size)
            let (numerator, tooManyBits) = packed.multipliedReportingOverflow(by: 32)
            guard groups > 0, size > 0, packed > 0, !tooManyGroups, !tooManyBits else { return nil }
            if numerator % denominator == 0 {
                bits[layer] = numerator / denominator
                if !config.layerGroupSizes.isEmpty { groupSizes.insert(size) }
            }
        }
        return (bits, groupSizes.sorted())
    }

    static func mostCommon(_ values: [Int]) -> Int? {
        let counts = Dictionary(values.map { ($0, 1) }, uniquingKeysWith: +)
        return counts.max { a, b in a.value == b.value ? a.key < b.key : a.value < b.value }?.key
    }
}

extension ModelInspector.Report {
    init(missingDirectory path: String, modelId: String) {
        self.init(
            modelId: modelId,
            path: path,
            intact: false,
            totalShards: 0,
            totalSizeBytes: 0,
            totalSizeFormatted: "0 B",
            detectedBitWidth: 0,
            bitWidthDescription: "Not downloaded / missing directory",
            quantizationMode: nil,
            groupSize: nil,
            tensorDtype: "unknown",
            shardFiles: [],
            errors: ["Model directory not found at: \(path)"]
        )
    }

    init(modelId: String, path: String, scan: ModelInspector.ShardScan, config: [String: Any]?, nanoExperts: Bool = false) {
        let quantization = ModelInspector.QuantizationConfig(json: config, floating: scan.floating, tfq6Rates: scan.tfq6Rates)
        var errors = scan.errors
        if config == nil && !nanoExperts {
            errors.append("config.json is missing or not valid JSON")
        }
        let bitWidth = nanoExperts
            ? ModelInspector.BitWidth(bits: 4, description: "4-bit MXFP4 routed experts only (params.json)")
            : ModelInspector.bitWidth(tensors: scan.tensors, dtypes: scan.dtypes, config: quantization, modelId: modelId)
        if let mismatch = bitWidth.mismatch {
            errors.append(mismatch)
        }
        let primaryDtype = scan.dtypes.sorted().joined(separator: ", ")
        self.init(
            modelId: modelId,
            path: path,
            intact: errors.isEmpty && !scan.shards.isEmpty,
            totalShards: scan.shards.count,
            totalSizeBytes: scan.totalSizeBytes,
            totalSizeFormatted: formatBytes(scan.totalSizeBytes),
            detectedBitWidth: bitWidth.bits,
            bitWidthDescription: bitWidth.description,
            quantizationMode: nanoExperts ? "mxfp4" : bitWidth.nativeGGUFOnly ? "gguf" : quantization.mode,
            groupSize: nanoExperts ? 32 : bitWidth.nativeGGUFOnly ? nil : bitWidth.singleGroupSize(fallback: quantization.groupSize),
            tensorDtype: primaryDtype.isEmpty ? (quantization.dtype ?? "unknown") : primaryDtype,
            shardFiles: scan.shards,
            errors: errors,
            groupSizes: bitWidth.measuredGroups.count > 1 ? bitWidth.measuredGroups : nil
        )
        nominalBitsPerWeight = bitWidth.nominalBitsPerWeight
    }
}
