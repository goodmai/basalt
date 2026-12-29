import Foundation

extension ModelInspector {
    struct VectorIndex: Sendable, Equatable {
        private(set) var modules: [String: Codebook] = [:]

        init?(_ json: [String: Any]?) {
            guard let manifest = json?["macaq_quantization"] as? [String: Any],
                let entries = manifest["modules"] as? [String: Any]
            else { return }
            for (name, raw) in entries {
                guard let entry = raw as? [String: Any] else { continue }
                guard entry["vq_layout"] != nil || (entry["codebook_size"] != nil && manifest["vq_layout"] != nil) else { continue }
                guard let spec = Codebook(entry, manifest: manifest) else { return nil }
                modules[name] = spec
            }
        }

        func uniformRate(total: Int) -> Double? {
            guard modules.count == total, let first = modules.values.first else { return nil }
            let rate = first.layout.idealIndexBitsPerWeight
            return modules.values.allSatisfy { $0.layout.idealIndexBitsPerWeight == rate } ? rate : nil
        }

        func measure(_ tensors: [String: Tensor]) -> [String: Int]? {
            guard !modules.isEmpty else { return [:] }
            var widths: [String: Int] = [:]
            var seen: Set<String> = []
            for name in tensors.keys where name.hasSuffix(".weight") {
                let layer = String(name.dropLast(".weight".count))
                let path = layer.firstIndex(of: "/").map { String(layer[layer.index(after: $0)...]) } ?? layer
                guard let key = LayerPathCandidates.candidates(for: path).first(where: { modules[$0] != nil }),
                    let spec = modules[key]
                else { continue }
                guard spec.matches(layer, tensors: tensors) else { return nil }
                widths[layer] = spec.layout.indexBitWidth
                seen.insert(key)
            }
            return seen.count == modules.count ? widths : nil
        }

        struct Codebook: Sendable, Equatable {
            let layout: MACaQVQLayout
            let size: Int
            let groupSize: Int
            let perExpert: Bool

            init?(_ entry: [String: Any], manifest: [String: Any]) {
                guard let tag = (entry["vq_layout"] ?? manifest["vq_layout"]) as? String,
                    let layout = MACaQVQLayout(rawValue: tag),
                    let bits = Self.int(entry["bits"]), layout.acceptsIndexBitWidth(bits),
                    let size = Self.int(entry["codebook_size"]),
                    let group = Self.int(entry["group_size"]), [32, 64, 128].contains(group)
                else { return nil }
                if let top = manifest["vq_layout"], top as? String != tag { return nil }
                func field(_ key: String) -> Int? {
                    guard let raw = entry[key] ?? manifest[key] else { return nil }
                    return Self.int(raw) ?? -1
                }
                do {
                    try layout.validateManifestFields(
                        vectorDim: field("vector_dim"), numCodebooks: field("num_codebooks"),
                        signBits: field("vq_sign_bits"), codebookSize: size, path: tag)
                } catch { return nil }
                self.layout = layout
                self.size = size
                groupSize = group
                perExpert = (entry["per_expert_codebook"] as? Bool) == true
            }

            private static func int(_ raw: Any?) -> Int? {
                guard let value = raw as? NSNumber, case .integer(let n) = JSONNumber(value) else { return nil }
                return n
            }

            func matches(_ name: String, tensors: [String: Tensor]) -> Bool {
                guard let codes = tensors[name + ".weight"], codes.dtype == "U32",
                    let scales = tensors[name + ".scales"], let groups = scales.shape.last,
                    let cb = tensors[name + ".codebook"], groups > 0
                else { return false }
                let leading = scales.shape.dropLast()
                guard (1...2).contains(leading.count), leading.allSatisfy({ $0 > 0 }),
                    !perExpert || leading.count == 2 else { return false }
                let (columns, overflow) = groups.multipliedReportingOverflow(by: groupSize)
                guard !overflow, let words = try? layout.physicalWordsPerRow(columns: columns) else { return false }
                return codes.shape == Array(leading) + [words]
                    && cb.shape == layout.codebookShape(entries: size, experts: perExpert ? leading.first : nil)
            }
        }
    }
}
