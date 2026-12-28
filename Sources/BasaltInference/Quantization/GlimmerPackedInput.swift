import BasaltCore
import Foundation
import MLX
import MLXLMCommon

struct GlimmerPackedInput {
    typealias Tensor = ModelInspector.Tensor
    let entries: [String: Tensor]
    let kind: MuseGlimmerSourceKind
    let perLayer: BaseConfiguration.PerLayerQuantization?

    func matches(_ key: String, shape: [Int]) -> Bool {
        guard let actual = entries[key] else { return false }
        let base = String(key.dropLast(".weight".count))
        if Self.isReal(actual) {
            guard actual.shape == shape else { return false }
            if key.hasSuffix(".weight") {
                if nativeEntry(base) != nil { return false }
                return entries[base + ".scales"] == nil && entries[base + ".biases"] == nil && entries[base + ".global_scale"] == nil
            }
            return true
        }
        guard key.hasSuffix(".weight"), shape.count == 2, actual.shape.count == 2,
              shape[0] == actual.shape[0], shape[1] > 0, shape[1] <= Int(Int32.max) else { return false }
        switch actual.dtype.uppercased() {
        case "U32": return matchesAffine(base, packed: actual, columns: shape[1])
        case "U8": return matchesNative(base, packed: actual, columns: shape[1])
        default: return false
        }
    }

    private func matchesAffine(_ base: String, packed: Tensor, columns: Int) -> Bool {
        guard case .safetensorsAffine(let bits, let groupSize) = kind else { return false }
        let spec = perLayer?.resolvedQuantization(layer: base, extraCandidates: ["language_model." + base])
            ?? BaseConfiguration.Quantization(groupSize: groupSize, bits: bits, mode: .affine)
        guard spec.mode == .affine, [4, 6, 8].contains(spec.bits), [32, 64, 128].contains(spec.groupSize),
              columns.isMultiple(of: spec.groupSize), packed.shape[1] == columns * spec.bits / 32 else { return false }
        let expected = [packed.shape[0], columns / spec.groupSize]
        guard let scales = entries[base + ".scales"], let biases = entries[base + ".biases"],
              Self.isReal(scales), scales.dtype == biases.dtype, scales.shape == expected, biases.shape == expected else { return false }
        guard let global = entries[base + ".global_scale"] else { return true }
        return Self.isReal(global) && (global.shape.allSatisfy { $0 == 1 }
            || (global.shape.first == packed.shape[0] && global.shape.dropFirst().allSatisfy { $0 == 1 }))
    }

    private func nativeEntry(_ base: String) -> GGUFNativeLoader.Entry? {
        guard case .ggufNative(let entries) = kind else { return nil }
        return entries[base] ?? entries["language_model." + base]
    }

    private func matchesNative(_ base: String, packed: Tensor, columns: Int) -> Bool {
        guard let entry = nativeEntry(base), entry.inputOrder != true, entry.preScale != true, entry.hadamardBlock == nil,
              let type = GGMLType(name: entry.type), MuseGlimmerConversionGuard.admittedGGUFTypes.contains(type),
              columns.isMultiple(of: type.block.elements) else { return false }
        return packed.shape[1] == columns / type.block.elements * type.block.bytes
    }

    private static func isReal(_ tensor: Tensor) -> Bool {
        ["F16", "BF16", "F32"].contains(tensor.dtype.uppercased())
    }
}
