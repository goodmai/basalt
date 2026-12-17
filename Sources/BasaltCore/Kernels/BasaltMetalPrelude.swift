import Foundation

public enum BasaltMetalPrelude: Sendable {
    public struct Feature: OptionSet, Sendable, Hashable {
        public let rawValue: UInt32

        public init(rawValue: UInt32) {
            self.rawValue = rawValue
        }

        public static let simdgroup = Feature(rawValue: 1 << 0)
        public static let simdgroupMatrix = Feature(rawValue: 1 << 1)
        public static let atomic = Feature(rawValue: 1 << 2)
        public static let math = Feature(rawValue: 1 << 3)
        public static let templatedLoads = Feature(rawValue: 1 << 4)
        public static let nanMath = Feature(rawValue: 1 << 5)
        public static let softcapMath = Feature(rawValue: 1 << 6)
        public static let stdlib = Feature(rawValue: 1 << 7)
        public static let usingNamespaceMetal = Feature(rawValue: 1 << 8)

        public static let attentionDefaults: Feature = [
            .simdgroup, .math, .templatedLoads, .nanMath, .softcapMath,
        ]
    }

    public static let log2eConstant = "constant float BASALT_LOG2E = 1.4426950408889634f;"

    public static let templatedLoadsSnippet = """
        template <typename P>
        inline uint basalt_load_u32(P ptr, ulong idx) { return uint(ptr[idx]); }

        template <typename P>
        inline int basalt_load_i32(P ptr, ulong idx) { return int(ptr[idx]); }

        template <typename P>
        inline float basalt_load_f32(P ptr, ulong idx) { return float(ptr[idx]); }

        template <typename P>
        inline float4 basalt_load_f32x4(P ptr, ulong base_idx) {
            return float4(float(ptr[base_idx]), float(ptr[base_idx + 1ul]), float(ptr[base_idx + 2ul]), float(ptr[base_idx + 3ul]));
        }

        template <typename P>
        inline uint4 basalt_load_u32x4(P ptr, ulong base_idx) {
            return uint4(uint(ptr[base_idx]), uint(ptr[base_idx + 1ul]), uint(ptr[base_idx + 2ul]), uint(ptr[base_idx + 3ul]));
        }
        """

    public static let nanMathSnippet = """
        inline bool basalt_is_nan(float x) {
            const uint bits = as_type<uint>(x);
            return ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u);
        }

        inline bool basalt_is_finite(float x) {
            return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
        }

        inline float basalt_nan_max(float a, float b) {
            return (basalt_is_nan(a) || basalt_is_nan(b)) ? NAN : max(a, b);
        }

        inline float basalt_simd_nan_max(float v) {
            v = basalt_nan_max(v, simd_shuffle_xor(v, ushort(16)));
            v = basalt_nan_max(v, simd_shuffle_xor(v, ushort(8)));
            v = basalt_nan_max(v, simd_shuffle_xor(v, ushort(4)));
            v = basalt_nan_max(v, simd_shuffle_xor(v, ushort(2)));
            v = basalt_nan_max(v, simd_shuffle_xor(v, ushort(1)));
            return v;
        }
        """

    public static let softcapMathSnippet = """
        inline float basalt_safe_div(float num, float den) {
            return precise::divide(num, den);
        }

        inline float basalt_safe_tanh(float x) {
            if (basalt_is_nan(x)) { return NAN; }
            if (x >= 20.0f) { return 1.0f; }
            if (x <= -20.0f) { return -1.0f; }
            return metal::tanh(x);
        }

        inline float basalt_softcap(float score, float cap) {
            return cap * basalt_safe_tanh(basalt_safe_div(score, cap));
        }
        """

    public static func header(features: Feature, extra: String = "") -> String {
        var sections: [String] = []
        if features.contains(.stdlib) { sections.append("#include <metal_stdlib>") }
        if features.contains(.atomic) { sections.append("#include <metal_atomic>") }
        if features.contains(.simdgroup) { sections.append("#include <metal_simdgroup>") }
        if features.contains(.simdgroupMatrix) { sections.append("#include <metal_simdgroup_matrix>") }
        if features.contains(.math) || features.contains(.softcapMath) { sections.append("#include <metal_math>") }
        if features.contains(.usingNamespaceMetal) { sections.append("using namespace metal;") }
        if features.contains(.nanMath) {
            sections.append(log2eConstant)
            sections.append(nanMathSnippet)
        }
        if features.contains(.softcapMath) {
            if !features.contains(.nanMath) { sections.append(nanMathSnippet) }
            sections.append(softcapMathSnippet)
        }
        if features.contains(.templatedLoads) { sections.append(templatedLoadsSnippet) }
        let trimmedExtra = extra.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedExtra.isEmpty { sections.append(trimmedExtra) }
        return sections.joined(separator: "\n") + "\n"
    }

    public static func headerAndRecordDump(
        kernelName: String,
        features: Feature,
        source: String,
        extra: String = "",
        templateDefines: [String: String] = [:]
    ) -> String {
        let built = header(features: features, extra: extra)
        BasaltMetalMSLDumper.dumpIfConfigured(
            kernelName: kernelName,
            header: built,
            source: source,
            templateDefines: templateDefines
        )
        return built
    }

    public static func deduplicateIncludes(_ source: String) -> String {
        var seenIncludes: Set<String> = []
        var kept: [String] = []
        for rawLine in source.components(separatedBy: "\n") {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("#include <metal_") || trimmed == "using namespace metal;" {
                if seenIncludes.insert(trimmed).inserted {
                    kept.append(rawLine)
                }
            } else {
                kept.append(rawLine)
            }
        }
        return kept.joined(separator: "\n")
    }
}
