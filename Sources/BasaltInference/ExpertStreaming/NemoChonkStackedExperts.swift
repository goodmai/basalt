import BasaltCore

struct NemoChonkStackedExperts: Sendable {
    private struct Component: Sendable {
        let tensor: TensorDescriptor
        let suffix: String
        let shape: [Int]
        let stride: Int64
    }

    private let groups: [String: [Component]]

    init(_ topology: CheckpointTopology) throws(BasaltError) {
        let path = topology.sourcePath
        guard let fields = topology.config?.rawFields, let text = fields["text_config"]?.objectValue,
              let quant = fields["quantization"]?.objectValue,
              fields["quantization_config"] == nil || fields["quantization_config"] == fields["quantization"],
              text["model_type"] == .string("mistral_large5"), text["hidden_size"] == .int(3072),
              text["moe_latent_size"] == .int(768), text["moe_intermediate_size"] == .int(4096),
              text["n_routed_experts"] == .int(512), text["num_experts_per_tok"] == .int(10),
              text["mtp_config"]?.objectValue?["is_moe"] == .bool(true),
              text["mtp_config"]?.objectValue?["n_layers"] == .int(1) else {
            throw .modelConfigurationInvalid(path: path, reason: "Expected stacked Nano MXFP4 decoder and MTP experts")
        }
        let mapping = try Self.mapping(text, path: path)
        let tensors = try Self.index(topology, expectedCount: mapping.count * 4)
        var result: [String: [Component]] = [:]
        for (group, block) in mapping {
            let base = "language_model.\(block).mlp.switch_mlp"
            result[group] = try Self.components(base, tensors: tensors, quant: quant)
        }
        groups = result
    }

    private static func index(
        _ topology: CheckpointTopology, expectedCount: Int
    ) throws(BasaltError) -> [String: TensorDescriptor] {
        let path = topology.sourcePath
        var tensors: [String: TensorDescriptor] = [:]
        for item in topology.allTensors {
            if Task.isCancelled { throw .cancelled }
            guard !item.name.contains(".experts.") else {
                throw .weightsCorrupted(path: path, reason: "Mixed individual and stacked Nano experts")
            }
            if item.name.contains(".switch_mlp.") { tensors[item.name] = item }
        }
        guard tensors.count == expectedCount else {
            throw .weightsCorrupted(path: path, reason: "Unexpected stacked Nano tensor count")
        }
        return tensors
    }

    private static func components(
        _ base: String, tensors: [String: TensorDescriptor], quant: [String: TopologyConfigValue]
    ) throws(BasaltError) -> [Component] {
        var result: [Component] = []
        for (op, rows, cols) in [("w1", 4096, 768), ("w2", 768, 4096)] {
            let key = "\(base).\(op)"
            guard quant[key] == .object(["bits": .int(4), "group_size": .int(32), "mode": .string("mxfp4")]) else {
                throw .modelConfigurationInvalid(path: key, reason: "Expected MXFP4/32 for \(key)")
            }
            for (source, suffix, dtype, packed, bytes) in [
                ("weight", "weight", "U32", cols / 8, cols / 2), ("scales", "weight_scale", "U8", cols / 32, cols / 32),
            ] {
                let name = "\(key).\(source)"
                let stride = Int64(rows * bytes)
                guard let item = tensors[name], item.dtype == dtype, item.shape == [512, rows, packed],
                      item.byteLength == 512 * stride, item.byteOffset >= 0, item.byteOffset <= Int64.max - item.byteLength else {
                    throw .weightsCorrupted(path: name, reason: "Invalid stacked Nano tensor \(name)")
                }
                result.append(Component(tensor: item, suffix: "\(op).\(suffix)", shape: [rows, bytes], stride: stride))
            }
        }
        return result
    }

    private static func mapping(
        _ text: [String: TopologyConfigValue], path: String
    ) throws(BasaltError) -> [String: String] {
        let pattern = NemoChonkExpertLayout.pattern
        let blocks = pattern.enumerated().filter { $0.element == "M" || $0.element == "*" }
        guard text["hybrid_layer_pattern"] == .string(pattern), text["num_hidden_layers"] == .int(blocks.count),
              let ffn = text["ffn_layer_types"]?.arrayValue, ffn.count == blocks.count else {
            throw .modelConfigurationInvalid(path: path, reason: "Invalid Nano hybrid layer mapping")
        }
        var result = ["mtp_layers.0": "mtp.layers.0"]
        let symbols = Array(pattern)
        for (index, block) in blocks.enumerated() {
            let group = "layers.\(block.offset)"
            let expected = switch symbols[block.offset + 1] {
            case "E": "moe"
            case "-": "dense"
            default: "none"
            }
            guard ffn[index] == .string(expected) else {
                throw .modelConfigurationInvalid(path: path, reason: "Invalid Nano FFN block \(index)")
            }
            if expected == "moe" { result[group] = "model.layers.\(index)" }
        }
        return result
    }

    func items(group: String, id: Int) throws(BasaltError) -> [TensorDescriptor] {
        guard let parts = groups[group], (0..<512).contains(id) else {
            throw .invalidRequestStructure(details: "Invalid stacked Nano expert")
        }
        return parts.map { part in
            TensorDescriptor(
                name: "\(group).experts.\(id).\(part.suffix)", shape: part.shape, dtype: "U8",
                byteOffset: part.tensor.byteOffset + Int64(id) * part.stride,
                byteLength: part.stride, shardID: part.tensor.shardID
            )
        }
    }
}
