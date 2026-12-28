import BasaltCore
import Foundation
import MLX

enum GlimmerProjectionGroups {
    static func forEach(
        keys: [String],
        decode: (String) throws -> MLXArray,
        emit: ([String: MLXArray]) throws -> Void
    ) throws {
        let groups = Dictionary(grouping: keys, by: groupKey)
        for group in groups.keys.sorted() {
            try Task.checkCancellation()
            var decoded: [String: MLXArray] = [:]
            for key in (groups[group] ?? []).sorted() {
                decoded[key] = try decode(key)
            }
            try emit(decoded)
        }
    }

    private static func groupKey(_ key: String) -> String {
        if key.hasSuffix(".bias") {
            return sharedPreScaleGroupKey(for: String(key.dropLast(5)) + ".weight")
        }
        guard key.hasSuffix(".weight") else { return key }
        return sharedPreScaleGroupKey(for: key)
    }

    static func sharedPreScaleGroupKey(for key: String) -> String {
        let base = String(key.dropLast(".weight".count))
        for suffix in [".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj", ".self_attn.gate_proj"] where base.hasSuffix(suffix) {
            return String(base.dropLast(suffix.count)) + ".self_attn.shared_in"
        }
        for suffix in [".mlp.gate_proj", ".mlp.up_proj"] where base.hasSuffix(suffix) {
            return String(base.dropLast(suffix.count)) + ".mlp.shared_in"
        }
        return base
    }
}
