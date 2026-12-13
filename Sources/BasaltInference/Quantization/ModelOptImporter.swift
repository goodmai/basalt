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
    static let companions = [".weight_scale", ".weight_scale_2", ".weight_scale_inv", ".input_scale", ".k_scale", ".v_scale"]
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
        if arrays[stem + ".weight_scale_2"] != nil, arrays[stem + ".weight_scale"] != nil { return .nvfp4 }
        guard let weight = arrays[stem + ".weight"], weight.dtype == .uint8,
              let scale = scaleTensor(stem: stem, in: arrays) else {
            return .plain
        }
        if scale.size == 1 { return .fp8 }
        if isPerChannelFP8Scale(scale, for: weight) { return .fp8PerChannel }
        if isMXFP8Scale(scale, for: weight) { return .mxfp8 }
        return .plain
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
