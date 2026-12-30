import Foundation

extension ModelInspector {
    struct NativeGGUF: Sendable, Equatable {
        private let modules: [String: GGMLType?]

        init?(_ manifest: Any) {
            guard let entries = manifest as? [String: Any] else {
                modules = [:]
                return
            }
            guard !entries.isEmpty else { return nil }
            modules = entries.mapValues(Self.moduleType)
        }

        private static func moduleType(_ raw: Any) -> GGMLType? {
            guard let entry = raw as? [String: Any], let name = entry["type"] as? String,
                  let type = GGMLType(name: name), type.block.elements > 1 else { return nil }
            for key in ["input_order", "pre_scale", "hadamard_block", "dtype"] {
                guard let value = entry[key], !(value is NSNull) else { continue }
                switch key {
                case "dtype":
                    guard value is String else { return nil }
                case "hadamard_block":
                    guard let n = value as? NSNumber, case .integer(let block) = JSONNumber(n), block > 0 else { return nil }
                default:
                    guard let n = value as? NSNumber, case .boolean = JSONNumber(n) else { return nil }
                }
            }
            return type
        }

        func measure(
            _ tensors: [String: Tensor], alongside measured: [String: Int], groups: [Int], config: QuantizationConfig
        ) -> BitWidth {
            guard !modules.isEmpty else { return .invalid }
            var widths = measured
            var labels = Set<String>()
            for (layer, type) in modules {
                guard let type, let weight = tensors[layer + ".weight"], widths[layer] == nil,
                      Self.matches(weight, blockBytes: type.block.bytes),
                      let format = ModelFacetExtractor.ggufFormat(type.name), let label = format.quant,
                      let bits = format.bits.flatMap(Int.init(exactly:)) else { return .invalid }
                widths[layer] = bits
                labels.insert(label.uppercased())
            }
            guard let common = ModelInspector.mostCommon(Array(widths.values)) else { return .invalid }
            let distinct = Set(widths.values).sorted()
            let rates = distinct.map(String.init).joined(separator: "/")
            let prefix = distinct.count > 1 ? "mixed " : ""
            let formats = labels.sorted().joined(separator: ", ")
            var description = "\(prefix)\(rates)-bit nominal (GGUF \(formats))"
            if let rate = config.vectorIndex?.uniformRate(total: measured.count) {
                description += " + \(rate)-bit MACaQ vector indices"
            } else if !measured.isEmpty {
                description += " + measured \(config.mode ?? "non-GGUF") weights"
            }
            let mismatch = config.bits.flatMap { claimed in
                measured.isEmpty || measured.values.contains(claimed) ? nil : "config.json claims \(claimed)-bit but the non-GGUF weights disagree"
            }
            return BitWidth(bits: common, description: description, mismatch: mismatch, measuredGroups: groups, nativeGGUFOnly: measured.isEmpty)
        }

        private static func matches(_ tensor: Tensor, blockBytes: Int) -> Bool {
            guard tensor.dtype == "U8", (2...3).contains(tensor.shape.count),
                  let rowBytes = tensor.shape.last, rowBytes.isMultiple(of: blockBytes) else { return false }
            var bytes = tensor.byteSpan
            for extent in tensor.shape {
                guard extent > 0, bytes.isMultiple(of: extent) else { return false }
                bytes /= extent
            }
            return bytes == 1
        }
    }
}
