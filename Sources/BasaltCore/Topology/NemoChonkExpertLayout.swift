import Foundation

package enum NemoChonkExpertLayout: String, Sendable {
    case mxFP4
    case pvMACaQ3

    private static let pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    package static let groups: Set<String> = Set(pattern.enumerated().compactMap { index, element in
        element == "E" ? "layers.\(index - 1)" : nil
    }).union(["mtp_layers.0"])

    package var suffixes: [String] {
        switch self {
        case .mxFP4: ["weight", "weight_scale"]
        case .pvMACaQ3: ["weight", "scales", "biases", "pre_scale"]
        }
    }

    package static func inspect(_ topology: CheckpointTopology) throws(BasaltError) -> Self {
        let path = topology.sourcePath
        let config = try parameters(of: topology)
        let layout = try resolve(config, path: path)
        let modules = config["macaq_quantization"]?.objectValue?["modules"]?.objectValue
        var count = 0
        for tensor in topology.allTensors where tensor.name.contains(".experts.") {
            if Task.isCancelled { throw .cancelled }
            try layout.validate(tensor)
            if let modules, tensor.name.hasSuffix(".weight") {
                let key = String(tensor.name.dropLast(".weight".count))
                guard modules[key] == expectedModule else {
                    throw .modelConfigurationInvalid(path: path, reason: "Inconsistent Nano PV quantization for \(key)")
                }
            }
            count += 1
        }
        let projections = groups.count * 512 * 2
        guard count == projections * layout.suffixes.count,
              layout == .mxFP4 || routedCount(modules) == projections else {
            throw .weightsCorrupted(path: path, reason: "Incomplete Nano decoder or MTP expert set")
        }
        return layout
    }

    static func routedCount(_ modules: [String: TopologyConfigValue]?) -> Int {
        modules?.keys.lazy.filter { $0.contains(".experts.") }.count ?? 0
    }

    private static let expectedModule: TopologyConfigValue = .object([
        "bits": .int(3), "group_size": .int(64), "hadamard_block": .int(64),
        "has_bias": .bool(false), "mode": .string("affine"), "scale_dtype": .string("bfloat16")
    ])

    private static func parameters(of topology: CheckpointTopology) throws(BasaltError) -> [String: TopologyConfigValue] {
        if let config = topology.config {
            guard config.modelType == "nemochonk_nano" else {
                throw .modelConfigurationInvalid(path: topology.sourcePath, reason: "Expected a NemoChonk Nano checkpoint")
            }
            return config.rawFields
        }
        let root = URL(fileURLWithPath: topology.sourcePath)
        let url = root.appending(component: "params.json")
        guard let data = try TopologyFileGuard.readChildFileNoFollow(
            at: url, under: root, maxBytes: TensorTopologyScanner.maxConfigBytes, allowMissing: false
        ), StreamingShardStamp.validMetadata(data),
           let config = try? JSONDecoder().decode([String: TopologyConfigValue].self, from: data) else {
            throw .modelConfigurationInvalid(path: url.path, reason: "Invalid NemoChonk Nano parameters")
        }
        return config
    }

    package static func resolve(
        _ config: [String: TopologyConfigValue],
        path: String
    ) throws(BasaltError) -> Self {
        let moe = config["moe"]?.objectValue
        let mtp = config["mtp"]?.objectValue
        guard config["dim"] == .int(3072), config["n_layers"] == .int(72),
              config["hybrid_layer_pattern"] == .string(pattern),
              moe?["num_experts"] == .int(512), moe?["num_experts_per_tok"] == .int(10),
              moe?["expert_latent_dim"] == .int(768), moe?["expert_hidden_dim"] == .int(4096),
              mtp?["n_layers"] == .int(1), mtp?["is_moe"] == .bool(true) else {
            throw .modelConfigurationInvalid(path: path, reason: "Expected Nano 95B-A7B expert and MTP dimensions")
        }
        if config["converted"]?.objectValue?["PackMxfp4RoutedExperts"] == .bool(true),
           config["macaq_quantization"] == nil {
            return .mxFP4
        }
        guard config["converted"] == nil, let spec = config["macaq_quantization"]?.objectValue,
              spec["version"] == .int(1), spec["bits"] == .int(3), spec["group_size"] == .int(64),
              spec["hadamard_block"] == .int(64), spec["per_expert_pre_scale"] == .bool(true) else {
            throw .modelConfigurationInvalid(path: path, reason: "Expected Nano MXFP4 or per-expert PV-MACaQ 3-bit")
        }
        return .pvMACaQ3
    }

    package func validate(_ tensor: TensorDescriptor) throws(BasaltError) {
        let parts = tensor.name.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 6, Self.groups.contains("\(parts[0]).\(parts[1])"), parts[2] == "experts",
              let id = Int(parts[3]), (0..<512).contains(id), String(id) == parts[3],
              parts[4] == "w1" || parts[4] == "w2" else {
            throw .weightsCorrupted(path: tensor.name, reason: "Invalid Nano expert key")
        }
        let (rows, cols) = parts[4] == "w1" ? (4096, 768) : (768, 4096)
        let spec: (String, [Int])
        switch (self, parts[5]) {
        case (.mxFP4, "weight"): spec = ("U8", [rows, cols / 2])
        case (.mxFP4, "weight_scale"): spec = ("U8", [rows, cols / 32])
        case (.pvMACaQ3, "weight"): spec = ("U32", [rows, cols * 3 / 32])
        case (.pvMACaQ3, "scales"), (.pvMACaQ3, "biases"): spec = ("BF16", [rows, cols / 64])
        case (.pvMACaQ3, "pre_scale"): spec = ("BF16", [cols])
        default: throw .weightsCorrupted(path: tensor.name, reason: "Unknown Nano expert component")
        }
        let width = spec.0 == "U32" ? 4 : spec.0 == "BF16" ? 2 : 1
        let expected = spec.1.reduce(width, *)
        guard tensor.dtype == spec.0, tensor.shape == spec.1, tensor.byteLength == expected else {
            throw .weightsCorrupted(path: tensor.name, reason: "Incorrect Nano expert dtype or shape")
        }
    }
}
