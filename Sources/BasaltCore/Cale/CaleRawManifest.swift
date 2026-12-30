import Foundation

package struct CaleRawManifest: Decodable, Sendable {
    package static let maxVocabularySize = 2_000_000

    package let vocabMode: String
    package let vSub: Int
    package let quantization: String
    package let routerMode: String
    package let coreKinds: [String: String]
    package let coreLayerParams: [String: Int]
    package let totalRealBf16Params: Int
    package let shScales: [String: Float]
    package let textConfig: Text

    package struct Text: Decodable, Sendable {
        package let keptOrigLayers: [Int]
    }

    package static func decode(_ data: Data, path: String) throws(BasaltError) -> Self {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        do {
            return try decoder.decode(Self.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid Cale raw core manifest: \(error)")
        }
    }

    package func validateInventory(
        count: Int, surviving: [Int], path: String, parameterCount: (String) -> Int?
    ) throws(BasaltError) {
        guard vocabMode == "core_bpe_raw", routerMode == "full256_a2", quantization == "none_pure_bf16",
              (1 ... Self.maxVocabularySize).contains(vSub), textConfig.keptOrigLayers == surviving,
              (1 ... CaleCheckpointManifestCore.maxLayerCount).contains(count), count == surviving.count,
              coreKinds.count == count, coreLayerParams.count == count else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported Cale raw core topology")
        }
        for i in 0 ..< count {
            let key = layerKey(i)
            guard coreKinds[key] == "hybrid_dense_routed_moe", let expected = coreLayerParams[key], expected > 0,
                  parameterCount("core_ops.\(key).") == expected else {
                throw .weightsCorrupted(path: path, reason: "invalid Cale expert bank \(key)")
            }
        }
        guard parameterCount("") == totalRealBf16Params else {
            throw .weightsCorrupted(path: path, reason: "incorrect Cale parameter count")
        }
    }

    package func layerKey(_ index: Int) -> String {
        String(format: "L%02d", index)
    }
}
