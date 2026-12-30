import Foundation

extension ModelInspector {
    enum PackedLayout: Sendable, Equatable {
        case d4s4
        case fp8(FP8ScaleGranularity)
        case mxFP8
        case hiFloat4([String: HiFloat4TensorMeta])
        case mxfp6(MXFP6Format)
        case lamq(method: String, allowed: [Int])
        case invalid

        init?(_ json: [String: Any]?, floating: FloatingHeaders) {
            guard let json else { return nil }
            if let layout = Self.floatingLayout(json, floating) {
                self = layout
                return
            }
            let section = json["quantization"] ?? json["quantization_config"]
            if let meta = json["lamq_quantization"] as? [String: Any], meta["format"] as? String == "lamq-packed-1" {
                self = section == nil ? Self.lamq(meta) : .invalid
                return
            }
            guard let q = section as? [String: Any] else { return nil }
            let method = (q["quant_method"] as? String)?.lowercased()
            let mode = (q["mode"] as? String)?.lowercased()
            if method == "d4s4" || method == "lattice:d4" || mode == "d4s4" {
                self = Self.isD4S4(q) ? .d4s4 : .invalid
            } else if let format = MXFP6Format.allCases.first(where: { $0.configTag == mode || $0.configTag == method }) {
                self = Self.isMXFP6(q, format) && json["quantization_config"] == nil ? .mxfp6(format) : .invalid
            } else {
                return nil
            }
        }

        static func integer(_ raw: Any?) -> Int? {
            guard let number = raw as? NSNumber, case .integer(let value) = JSONNumber(number) else { return nil }
            return value
        }

        private static func isD4S4(_ q: [String: Any]) -> Bool {
            let fields = [
                "bits": UInt8.bitWidth / D4S4Constants.valuesPerCode,
                "values_per_code": D4S4Constants.valuesPerCode,
                "codebook_size": D4S4Constants.codebookSize,
                "columns_per_ladder_scale": D4S4Constants.columnsPerLadderScale,
                "ladder_size": D4S4Constants.ladderSize,
            ]
            return fields.allSatisfy { q[$0.key] == nil || integer(q[$0.key]) == $0.value }
        }

        private static func isMXFP6(_ q: [String: Any], _ format: MXFP6Format) -> Bool {
            q["mode"] as? String == format.configTag && q["quant_method"] as? String == format.configTag
                && q["element_format"] as? String == format.rawValue && q["scale_dtype"] as? String == "e8m0"
                && integer(q["bits"]) == 6 && integer(q["group_size"]) == MXFP6Constants.blockSize
        }

        private static func lamq(_ meta: [String: Any]) -> Self {
            guard let target = meta["target"] as? String, let spec = try? QuantizationTarget.parse(target),
                let method = meta["method"] as? String, let bits = integer(meta["bits"]),
                let raw = meta["quant_plan"] as? String, let plan = LAMQQuantPlan(rawValue: raw)
            else { return .invalid }
            let allowed: [Int]
            switch spec {
            case .lamqTrellis(let n, let variant) where n == bits && method == variant.rawValue:
                allowed = variant.allowedBits
            case .lamqLloydMax(let n) where n == bits && method == "lm":
                allowed = [4, 5, 6, 8]
            case .lamqRowTrellis05 where bits == 0 && method == "rtr0p5":
                allowed = [0]
            case .lamqNested4 where bits == 4 && method == "nested4":
                allowed = [4]
            default:
                return .invalid
            }
            return .lamq(method: method, allowed: plan == .uniform ? [bits] : allowed)
        }

        var tag: String? {
            switch self {
            case .d4s4: "d4s4"
            case .fp8: "fp8"
            case .mxFP8: "mxfp8"
            case .hiFloat4: "hifloat4"
            case .mxfp6(let format): format.configTag
            case .lamq: "lamq"
            case .invalid: nil
            }
        }

        private var suffixes: [String] {
            switch self {
            case .d4s4: [".codes", ".row_scales", ".ladder_indices", ".ladder", ".table"]
            case .mxfp6: [".weight", ".scales"]
            case .fp8, .mxFP8: [".weight", ".weight_scale", ".weight_scale_inv"]
            case .hiFloat4: [".codes", ".s0", ".s1", ".s2"]
            case .lamq: [".lamq_codes", ".lamq_scales"]
            case .invalid: []
            }
        }

        func measure(_ tensors: [String: Tensor]) -> BitWidth {
            guard let tag else { return .invalid }
            let endings = suffixes
            var widths = [String: Int]()
            var groups = Set<Int>()
            for (name, tensor) in tensors {
                guard let suffix = endings.first(where: { name.hasSuffix($0) }) else { continue }
                if suffix == ".weight" && tensor.dtype != "U8" { continue }
                guard Self.validSize(tensor) else { return .invalid }
                let base = String(name.dropLast(suffix.count))
                guard !base.isEmpty else { return .invalid }
                if widths[base] != nil { continue }
                guard let entry = measureLayer(base, tensors) else { return .invalid }
                widths[base] = entry.bits
                if let group = entry.group { groups.insert(group) }
            }
            guard completeInventory(tensors, widths: &widths, groups: &groups) else { return .invalid }
            return Self.summary(widths, groups: groups, tag: tag)
        }

        private func completeInventory(
            _ tensors: [String: Tensor], widths: inout [String: Int], groups: inout Set<Int>
        ) -> Bool {
            switch self {
            case .hiFloat4(let specs):
                specs.count == widths.count && !tensors.keys.contains(where: { $0.hasSuffix(".scales") })
            case .lamq:
                Self.measureBuckets(tensors, widths: &widths, groups: &groups)
            default:
                true
            }
        }

        private static func summary(_ widths: [String: Int], groups: Set<Int>, tag: String) -> BitWidth {
            guard let common = ModelInspector.mostCommon(Array(widths.values)) else { return .invalid }
            let widthsText = Set(widths.values).sorted().map { $0 == 0 ? "0.5" : String($0) }.joined(separator: "/")
            let prefix = widthsText.contains("/") ? "mixed " : ""
            let unit = widths.count == 1 ? "layer" : "layers"
            return BitWidth(
                bits: max(1, common),
                description: "\(prefix)\(widthsText)-bit \(tag) (measured over \(widths.count) packed \(unit))",
                measuredGroups: groups.sorted()
            )
        }
    }
}

extension ModelInspector.PackedLayout {
    fileprivate func measureLayer(_ base: String, _ tensors: [String: ModelInspector.Tensor]) -> (bits: Int, group: Int?)? {
        switch self {
        case .fp8(let granularity):
            return Self.matchesFP8(base, tensors, granularity) ? (8, nil) : nil
        case .mxFP8:
            return Self.matchesFP8(base, tensors, nil) ? (8, FP8CodecCore.mxfp8BlockSize) : nil
        case .hiFloat4(let specs):
            return Self.matchesHiFloat4(base, tensors, specs[base]) ? (4, HiFloat4Config.defaultGroup1Size) : nil
        case .d4s4:
            guard Self.matchesD4S4(base, tensors) else { return nil }
            return (UInt8.bitWidth / D4S4Constants.valuesPerCode, D4S4Constants.columnsPerLadderScale)
        case .mxfp6:
            guard let codes = tensors[base + ".weight"], let scales = tensors[base + ".scales"],
                codes.dtype == "U8", scales.dtype == "U8", let blocks = scales.shape.last,
                let shape = Self.prefix(scales.shape, multiplier: MXFP6Constants.blockSize),
                codes.shape == shape + [blocks * MXFP6Constants.bytesPerBlock]
            else { return nil }
            return (UInt8.bitWidth * MXFP6Constants.bytesPerBlock / MXFP6Constants.blockSize, MXFP6Constants.blockSize)
        case .lamq(let method, let allowed):
            guard let codes = tensors[base + ".lamq_codes"], let scales = tensors[base + ".lamq_scales"],
                scales.dtype == "F16", tensors[base + ".weight"] == nil,
                let rate = Self.lamqRate(codes, scales, method), allowed.contains(rate.bits)
            else { return nil }
            return rate
        case .invalid:
            return nil
        }
    }
}

extension ModelInspector.PackedLayout {
    private static func validSize(_ tensor: ModelInspector.Tensor) -> Bool {
        var bytes: Int
        switch tensor.dtype {
        case "U8", "I8": bytes = 1
        case "BF16", "F16", "U16": bytes = 2
        case "U32", "F32": bytes = 4
        default: return false
        }
        for extent in tensor.shape {
            guard extent > 0 && extent <= Int.max / bytes else { return false }
            bytes *= extent
        }
        return bytes == tensor.byteSpan
    }

    static func prefix(_ dimensions: [Int], multiplier: Int) -> [Int]? {
        guard (2...3).contains(dimensions.count) else { return nil }
        var budget = Int(Int32.max) / multiplier
        for size in dimensions {
            guard size > 0 && size <= budget else { return nil }
            budget /= size
        }
        return Array(dimensions.dropLast())
    }

    private static func matchesD4S4(_ base: String, _ tensors: [String: ModelInspector.Tensor]) -> Bool {
        guard let codes = tensors[base + ".codes"], codes.dtype == "U8", codes.shape.count == 2,
            let prefix = prefix(codes.shape, multiplier: D4S4Constants.valuesPerCode),
            let rows = tensors[base + ".row_scales"], rows.shape == prefix,
            let ladder = tensors[base + ".ladder"], ladder.shape == [D4S4Constants.ladderSize],
            let indices = tensors[base + ".ladder_indices"], indices.dtype == "U8",
            let table = tensors[base + ".table"], table.dtype == "I8"
        else { return false }
        let cols = codes.shape[1] * D4S4Constants.valuesPerCode
        let floats = ["BF16", "F16", "F32"]
        return floats.contains(rows.dtype) && floats.contains(ladder.dtype)
            && table.shape == [D4S4Constants.codebookSize, D4S4Constants.valuesPerCode]
            && cols.isMultiple(of: D4S4Constants.columnsPerLadderIndexByte)
            && indices.shape == prefix + [cols / D4S4Constants.columnsPerLadderIndexByte]
    }

    private static func lamqRate(_ codes: ModelInspector.Tensor, _ scales: ModelInspector.Tensor, _ method: String) -> (bits: Int, group: Int?)? {
        if method == "rtr0p5" {
            guard codes.dtype == "U32", prefix(codes.shape, multiplier: 64) == scales.shape else { return nil }
            return (0, nil)
        }
        guard codes.dtype == "U8" else { return nil }
        if method == "nested4" {
            guard (1...2).contains(scales.shape.count), codes.shape.count == scales.shape.count + 2,
                let width = codes.shape.last, codes.shape == scales.shape + [4, width],
                prefix(scales.shape + [width], multiplier: 8) != nil
            else { return nil }
            return (4, nil)
        }
        guard let bits = codes.shape.last, let groups = scales.shape.last, groups > 0,
            let prefix = prefix(Array(codes.shape.dropLast()), multiplier: 8),
            let chunks = codes.shape.dropLast().last, scales.shape == prefix + [groups]
        else { return nil }
        let width = chunks * 8
        guard width.isMultiple(of: groups) else { return nil }
        return (bits, width / groups)
    }
}

extension ModelInspector.PackedLayout {
    private static func measureBuckets(
        _ tensors: [String: ModelInspector.Tensor], widths: inout [String: Int], groups: inout Set<Int>
    ) -> Bool {
        var shapes = [String: (width: Int, group: Int, indices: Set<Int>)]()
        for (name, tensor) in tensors {
            guard let marker = name.range(of: ".lamq_bucket_") else { continue }
            let root = String(name[..<marker.lowerBound])
            let tail = name[marker.upperBound...].split(separator: "_", omittingEmptySubsequences: false)
            guard !root.isEmpty, tail.count == 2, let index = Int(tail[0]), index >= 0, String(index) == tail[0],
                tail[1] == "codes" || tail[1] == "scales", validSize(tensor)
            else { return false }
            let base = String(name.dropLast(tail[1].count + 1))
            if widths[base] != nil { continue }
            guard let codes = tensors[base + "_codes"], let scales = tensors[base + "_scales"],
                scales.dtype == "F16", codes.shape.count == 3, tensors[root + ".weight"] == nil,
                tensors[root + ".lamq_codes"] == nil, let rate = lamqRate(codes, scales, "lm"),
                let group = rate.group, (2...8).contains(rate.bits)
            else { return false }
            let width = codes.shape[1] * 8
            if let current = shapes[root] {
                guard width == current.width, group == current.group else { return false }
            }
            shapes[root, default: (width, group, [])].indices.insert(index)
            widths[base] = rate.bits
            groups.insert(group)
        }
        return shapes.values.allSatisfy { $0.indices.max() == $0.indices.count - 1 }
    }
}
