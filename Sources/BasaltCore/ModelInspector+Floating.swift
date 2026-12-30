import Foundation

extension ModelInspector {
    struct FloatingHeaders: Sendable {
        var fp8Modes = Set<String>()
        var descriptors = [String: String]()
        var conflict = false

        mutating func record(_ metadata: [String: String], prefix: String) {
            if let mode = metadata[FP8ExportMode.metadataKey] { fp8Modes.insert(mode) }
            let marker = HiFloat4TensorMeta.metadataPrefix
            for (key, entry) in metadata where key.hasPrefix(marker) {
                let name = prefix + key.dropFirst(marker.count)
                if key == marker || descriptors[name].map({ $0 != entry }) == true {
                    conflict = true
                }
                descriptors[name] = entry
            }
        }
    }
}

extension ModelInspector.ShardScan {
    mutating func recordTensors(_ header: ModelInspector.SafetensorsHeader, prefix: String) {
        floating.record(header.metadata, prefix: prefix)
        for (name, tensor) in header.tensors {
            let key = prefix.isEmpty ? name : prefix + name
            if tensors[key] == nil {
                tensors[key] = tensor
            } else {
                floating.conflict = true
            }
            dtypes.insert(tensor.dtype)
        }
    }
}

extension ModelInspector.PackedLayout {
    static func floatingLayout(_ json: [String: Any], _ headers: ModelInspector.FloatingHeaders) -> Self? {
        let q = json["quantization"] as? [String: Any]
        let hf = json["quantization_config"] as? [String: Any]
        if !headers.fp8Modes.isEmpty {
            guard !headers.conflict, headers.descriptors.isEmpty, json["quantization"] == nil,
                  headers.fp8Modes.count == 1, let raw = headers.fp8Modes.first,
                  let mode = FP8ExportMode(rawValue: raw), let hf else { return .invalid }
            return fp8Layout(hf, mode)
        }
        let section = q ?? hf
        let method = (section?["quant_method"] as? String)?.lowercased()
        let mode = (section?["mode"] as? String)?.lowercased()
        guard method == "hifloat4" || mode == "hifloat4" || !headers.descriptors.isEmpty else { return nil }
        guard !headers.conflict, let q, json["quantization_config"] == nil,
              q["mode"] as? String == "hifloat4", q["quant_method"] as? String == "hifloat4",
              integer(q["bits"]) == 4, integer(q["group1_size"]) == HiFloat4Config.defaultGroup1Size,
              integer(q["group2_size"]) == HiFloat4Config.defaultGroup2Size else { return .invalid }
        let decoder = JSONDecoder()
        let specs = headers.descriptors.compactMapValues { HiFloat4TensorMeta.descriptor($0, decoder: decoder) }
        return !specs.isEmpty && specs.count == headers.descriptors.count ? .hiFloat4(specs) : .invalid
    }

    private static func fp8Layout(_ q: [String: Any], _ mode: FP8ExportMode) -> Self {
        guard q["quant_method"] as? String == mode.quantMethodName, q["fmt"] as? String == mode.format.hfFormatName,
              integer(q["bits"]) == 8, q["activation_scheme"] as? String == "dynamic",
              let raw = q["scale_granularity"] as? String else { return .invalid }
        if mode.isMXFP8 {
            let size = FP8CodecCore.mxfp8BlockSize
            guard raw == "block32", q["mode"] as? String == mode.quantMethodName, integer(q["group_size"]) == size,
                  let block = q["weight_block_size"] as? [Any], block.map(integer) == [1, size] else { return .invalid }
            return .mxFP8
        }
        guard q["mode"] == nil, q["group_size"] == nil, q["weight_block_size"] == nil,
              let granularity = FP8ScaleGranularity(rawValue: raw) else { return .invalid }
        return .fp8(granularity)
    }

    static func matchesFP8(
        _ base: String, _ tensors: [String: ModelInspector.Tensor], _ granularity: FP8ScaleGranularity?
    ) -> Bool {
        guard let weight = tensors[base + ".weight"], weight.dtype == "U8",
              let leading = prefix(weight.shape, multiplier: 1), let columns = weight.shape.last else { return false }
        let scales = tensors[base + ".weight_scale"]
        let inverse = tensors[base + ".weight_scale_inv"]
        if let granularity {
            let shape = granularity == .perChannel ? leading + [1] : [1]
            return inverse == nil && scales?.dtype == "F32" && scales?.shape == shape
        }
        let block = FP8CodecCore.mxfp8BlockSize
        return scales == nil && columns.isMultiple(of: block)
            && inverse?.dtype == "U8" && inverse?.shape == leading + [columns / block]
    }

    static func matchesHiFloat4(
        _ base: String, _ tensors: [String: ModelInspector.Tensor], _ meta: HiFloat4TensorMeta?
    ) -> Bool {
        guard let meta, tensors[base + ".weight"] == nil,
              let codes = tensors[base + ".codes"], codes.dtype == "U8", prefix(codes.shape, multiplier: 2) != nil,
              let s0 = tensors[base + ".s0"], s0.dtype == "F32",
              let s1 = tensors[base + ".s1"], s1.dtype == "U8",
              let s2 = tensors[base + ".s2"], s2.dtype == "U16" else { return false }
        return (try? meta.validateStorage(codes: codes.shape, s0: s0.shape, s1: s1.shape, s2: s2.shape)) != nil
    }
}
