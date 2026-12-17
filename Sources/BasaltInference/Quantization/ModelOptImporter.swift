import BasaltCore
import Foundation
import MLX

package struct ModelOptImporter: Sendable {
    package struct Refused: Error, Equatable, CustomStringConvertible {
        package let description: String
    }

    package struct Summary: Sendable, Equatable {
        package var nvfp4 = 0
        package var fp8 = 0
        package var fp8PerChannel = 0
        package var mxfp8 = 0
        package var plain = 0
        package var stackedExperts = 0
        package var dropped = 0
        package var fp8MaxRelativeRMSE: Float = 0
        package var bytes = 0
        package var oddGroupReport = OddGroupAuditReport()
    }

    package enum Kind: Equatable {
        case nvfp4, fp8, fp8PerChannel, mxfp8, plain
    }

    static let supported = ["NVFP4", "MIXED_PRECISION", "FP8", "FP8_PER_CHANNEL_PER_TOKEN", "MXFP8"]
    static let companions = [
        ".weight_scale", ".weight_scale_2", ".weight_scale_inv",
        ".input_scale", ".k_scale", ".v_scale",
        ".nvfp4_csf_fixed", ".nvfp4_csf_exceptions",
    ]
    static let csfFixedSuffix = ".weight_scale.nvfp4_csf_fixed"
    static let csfExceptionsSuffix = ".weight_scale.nvfp4_csf_exceptions"
    static let globalScaleFactor: Float = 448 * 6
    static let fp8GroupSize = 64

    package let source: URL
    package let algorithm: String
    package let groupSize: Int
    package let excludes: [String]
    package let oddGroupPolicy: NVFP4OddGroupPolicy

    package init(source: URL, oddGroupPolicy: NVFP4OddGroupPolicy = .keepDense) throws(Refused) {
        let (algorithm, groupSize, excludes) = try Self.readQuantConfig(source)
        guard Self.supported.contains(algorithm) else {
            throw Refused(description: "ModelOpt quant_algo \(algorithm) is not imported; only \(Self.supported.joined(separator: ", ")) are (#677)")
        }
        try Self.validateGroupSize(groupSize, algorithm: algorithm)
        (self.source, self.algorithm, self.groupSize, self.excludes, self.oddGroupPolicy) = (source, algorithm, groupSize, excludes, oddGroupPolicy)
    }

    static func readQuantConfig(_ source: URL) throws(Refused) -> (String, Int, [String]) {
        let hf = source.appending(component: "hf_quant_config.json")
        if let data = try? Data(contentsOf: hf), let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            let quantization = json["quantization"] as? [String: Any] ?? json
            guard let algorithm = quantization["quant_algo"] as? String else { throw Refused(description: "hf_quant_config.json has no quant_algo") }
            return (algorithm, quantization["group_size"] as? Int ?? defaultGroupSize(for: algorithm), quantization["exclude_modules"] as? [String] ?? [])
        }
        guard let config = try? Data(contentsOf: source.appending(component: "config.json")),
              let json = try? JSONSerialization.jsonObject(with: config) as? [String: Any],
              let quantization = json["quantization_config"] as? [String: Any],
              (quantization["quant_method"] as? String) == "modelopt"
        else { throw Refused(description: "\(source.lastPathComponent) is not a ModelOpt checkpoint (no hf_quant_config.json, no quant_method modelopt)") }
        guard let algorithm = quantization["quant_algo"] as? String else { throw Refused(description: "quantization_config has no quant_algo") }
        return (algorithm, quantization["group_size"] as? Int ?? defaultGroupSize(for: algorithm), quantization["exclude_modules"] as? [String] ?? quantization["ignore"] as? [String] ?? [])
    }

    static func kind(stem: String, in arrays: [String: MLXArray]) -> Kind {
        if arrays[stem + ".weight_scale_2"] != nil,
           arrays[stem + ".weight_scale"] != nil || hasCSFScale(stem: stem, in: arrays) {
            return .nvfp4
        }
        guard let weight = arrays[stem + ".weight"], weight.dtype == .uint8,
              let scale = scaleTensor(stem: stem, in: arrays) else {
            return .plain
        }
        if scale.size == 1 { return .fp8 }
        if isPerChannelFP8Scale(scale, for: weight) { return .fp8PerChannel }
        if isMXFP8Scale(scale, for: weight) { return .mxfp8 }
        return .plain
    }

    static func hasCSFScale(stem: String, in arrays: [String: MLXArray]) -> Bool {
        (arrays[stem + csfFixedSuffix] != nil && arrays[stem + csfExceptionsSuffix] != nil)
            || (arrays[stem + ".nvfp4_csf_fixed"] != nil && arrays[stem + ".nvfp4_csf_exceptions"] != nil)
    }

    static func resolveNVFP4Scale(stem: String, in arrays: [String: MLXArray]) throws(Refused) -> MLXArray? {
        if let direct = arrays[stem + ".weight_scale"] {
            return direct
        }
        if let fixed = arrays[stem + csfFixedSuffix],
           let exc = arrays[stem + csfExceptionsSuffix] {
            return try decodeCSFScales(fixed: fixed, exceptions: exc, stem: stem)
        }
        if let fixed = arrays[stem + ".nvfp4_csf_fixed"],
           let exc = arrays[stem + ".nvfp4_csf_exceptions"] {
            return try decodeCSFScales(fixed: fixed, exceptions: exc, stem: stem)
        }
        return nil
    }

    package static func decodeCSFScales(
        fixed: MLXArray,
        exceptions: MLXArray,
        stem: String = "csf"
    ) throws(Refused) -> MLXArray {
        guard fixed.dtype == .uint8, fixed.ndim == 2,
              fixed.dim(1) >= 32, fixed.dim(1).isMultiple(of: 16),
              exceptions.dtype == .uint32 else {
            throw Refused(description: "\(stem) has invalid CSF stream shape or dtype")
        }
        let slabs = fixed.dim(0)
        let rows = slabs * 16
        let cols = (fixed.dim(1) / 16 - 1) * 2
        let fArr = contiguous(fixed)
        let eArr = contiguous(exceptions.reshaped(-1))
        eval(fArr, eArr)
        let fBytes = fArr.asArray(UInt8.self)
        let excWords = eArr.asArray(UInt32.self)
        var out = [UInt8](repeating: 0, count: rows * cols)
        let strideBytes = fixed.dim(1)
        let halfCols = cols / 2
        for s in 0 ..< slabs {
            let slabBase = s * strideBytes
            for rLocal in 0 ..< 16 {
                let baseVal = Int(fBytes[slabBase + rLocal])
                guard baseVal <= 240 else {
                    throw Refused(description: "\(stem) CSF row base \(baseVal) exceeds 240")
                }
                let row = s * 16 + rLocal
                let packStart = slabBase + 16 + rLocal * halfCols
                let outRow = row * cols
                for hc in 0 ..< halfCols {
                    let packed = Int(fBytes[packStart + hc])
                    out[outRow + 2 * hc] = UInt8(clamping: baseVal + (packed & 0x0F))
                    out[outRow + 2 * hc + 1] = UInt8(clamping: baseVal + (packed >> 4))
                }
            }
        }
        for word in excWords {
            let pos = Int(word & 0xFF_FFFF)
            guard pos < out.count else {
                throw Refused(description: "\(stem) CSF exception position \(pos) exceeds \(out.count)")
            }
            out[pos] = UInt8(truncatingIfNeeded: word >> 24)
        }
        return MLXArray(out, [rows, cols])
    }

    static func isCompanion(_ key: String) -> Bool {
        companions.contains { key.hasSuffix($0) }
    }

    static func nvfp4(stem: String, weight: MLXArray, scale: MLXArray, scale2: MLXArray) -> [String: MLXArray] {
        [
            stem + ".weight": weight.view(dtype: .uint32),
            stem + ".scales": scale.asType(.uint8),
            stem + ".global_scale": (scale2.asType(.float32) * globalScaleFactor).reshaped([]),
        ]
    }

    static func expertKey(_ stem: String) -> (prefix: String, index: Int, projection: String)? {
        guard let match = stem.firstMatch(of: /^(.*\.experts)\.(\d+)\.(\w+)$/), let index = Int(match.2) else { return nil }
        return (String(match.1), index, String(match.3))
    }

    static func matches(_ pattern: String, _ name: String) -> Bool {
        guard pattern.hasSuffix("*") else { return name == pattern }
        return name.hasPrefix(String(pattern.dropLast()))
    }

    func excluded(_ stem: String) -> Bool {
        excludes.contains { Self.matches($0, stem) }
    }
}
