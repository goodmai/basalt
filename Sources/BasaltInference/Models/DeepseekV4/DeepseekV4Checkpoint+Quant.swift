import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

extension DeepseekV4Checkpoint {
    static func dequantizeFP8Blocks(_ out: inout [String: MLXArray], config: DeepseekV4Configuration) {
        let blockSize = config.quantization?.resolvedBlockSize ?? (128, 128)
        let targetDType = preferredFloatDType(in: out)
        for scaleKey in Array(out.keys) where scaleKey.hasSuffix(".weight_scale_inv") {
            guard let scaleInv = out.removeValue(forKey: scaleKey) else { continue }
            let weightKey = String(scaleKey.dropLast(".weight_scale_inv".count)) + ".weight"
            guard let weight = out[weightKey],
                  let decoded = try? UniversalSourceReader.dequantizeHFMXFP8(
                      weight, scaleInv: scaleInv, blockSize: blockSize, dtype: targetDType
                  ) else {
                continue
            }
            out[weightKey] = decoded
        }
    }

    private static func preferredFloatDType(in weights: [String: MLXArray]) -> DType {
        if let embed = weights["model.embed_tokens.weight"], embed.dtype.isFloatingPoint {
            return embed.dtype
        }
        return weights.values.first(where: { $0.dtype.isFloatingPoint })?.dtype ?? .bfloat16
    }
}

extension DeepseekV4Model {
    static func registerVisionAliases() async {
        for type in supportedModelTypes {
            await VLMTypeRegistry.shared.registerModelType(type) { data in try DeepseekV4Model(configurationData: data) }
        }
    }
}
