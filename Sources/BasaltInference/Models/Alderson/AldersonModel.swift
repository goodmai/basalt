import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public final class AldersonModel: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = AldersonConfiguration.modelType
    public static let supportedModelTypes = AldersonConfiguration.supportedModelTypes

    public let configuration: AldersonConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "encoder") public var encoder: AldersonEncoder
    @ModuleInfo(key: "core") public var core: AldersonStateStep

    public init(_ configuration: AldersonConfiguration) {
        self.configuration = configuration
        self.vocabularySize = configuration.vocabSize
        self.kvHeads = Array(repeating: configuration.numAttentionHeads, count: configuration.numUpperLayers + 1)
        self._encoder.wrappedValue = AldersonEncoder(configuration)
        self._core.wrappedValue = AldersonStateStep(configuration)
        super.init()
        train(false)
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(AldersonConfiguration.self, from: data).validated()
        self.init(decoded)
    }

    public var loraLayers: [Module] {
        encoder.upper
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        []
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs.expandedDimensions(axis: 0) : inputs
        let (_, baseLogit) = encoder(inputIds: ids, attentionMask: nil)
        let stackedLogits = stacked([-baseLogit, baseLogit], axis: -1)
        return stackedLogits.expandedDimensions(axis: 1)
    }

    public func encode(
        inputIds: MLXArray,
        attentionMask: MLXArray? = nil
    ) -> (eventEmb: MLXArray, baseLogit: MLXArray) {
        encoder(inputIds: inputIds, attentionMask: attentionMask)
    }

    public func stepState(
        eventEmb: MLXArray,
        contextFeatures: MLXArray,
        dtSeconds: MLXArray,
        statePrev: MLXArray,
        baseLogit: MLXArray
    ) -> AldersonStepOutputs {
        core(
            eventEmb: eventEmb,
            contextFeatures: contextFeatures,
            dtSeconds: dtSeconds,
            statePrev: statePrev,
            baseLogit: baseLogit)
    }

    public func zeroEntityState(batch: Int = 1, dtype: DType = .float32) -> MLXArray {
        MLXArray.zeros([batch, configuration.stateHeads, configuration.stateHeadDim], dtype: dtype)
    }

    public static let derivedOptionalBufferKeys: Set<String> = [
        "encoder.cos_cache",
        "encoder.sin_cache",
        "encoder.inv_freq",
    ]

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let expected = Dictionary(parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            let key = Self.canonicalParameterKey(rawKey)
            guard expected[key] != nil else { continue }
            out[key] = value
        }
        return out
    }

    package func sanitizeChecked(
        weights: [String: MLXArray],
        path: String = "alderson"
    ) throws(BasaltError) -> [String: MLXArray] {
        let expected = Dictionary(parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var out: [String: MLXArray] = [:]
        var rawSourceByCanonical: [String: String] = [:]
        out.reserveCapacity(expected.count)
        for rawKey in weights.keys.sorted() {
            guard let value = weights[rawKey] else { continue }
            let key = Self.canonicalParameterKey(rawKey)
            if let existing = rawSourceByCanonical[key] {
                throw .weightsCorrupted(
                    path: path,
                    reason: "alderson canonical key collision for '\(key)' between '\(existing)' and '\(rawKey)'")
            }
            rawSourceByCanonical[key] = rawKey
            guard let target = expected[key] else {
                if Self.derivedOptionalBufferKeys.contains(key) { continue }
                throw .weightsCorrupted(
                    path: path,
                    reason: "unexpected alderson tensor '\(rawKey)' (canonical '\(key)')")
            }
            guard target.shape == value.shape else {
                throw .weightsCorrupted(
                    path: path,
                    reason: "alderson tensor '\(key)' shape \(value.shape) does not match expected \(target.shape)")
            }
            guard Self.isCompatibleDType(value.dtype, expected: target.dtype) else {
                throw .weightsCorrupted(
                    path: path,
                    reason: "alderson tensor '\(key)' dtype \(value.dtype) is incompatible with expected \(target.dtype)")
            }
            out[key] = value
        }
        let missing = expected.keys.filter { out[$0] == nil }.sorted()
        guard missing.isEmpty else {
            let preview = missing.prefix(8).joined(separator: ", ")
            throw .weightsCorrupted(
                path: path,
                reason: "missing \(missing.count) required alderson tensor(s): \(preview)")
        }
        return out
    }

    private static func isCompatibleDType(_ actual: DType, expected: DType) -> Bool {
        if expected == .uint32 { return actual == .uint32 }
        if expected == .uint8 { return actual == .uint8 }
        if expected.isFloatingPoint {
            return actual == .float16 || actual == .bfloat16 || actual == .float32
        }
        return actual == expected
    }

    private static let upstreamKeyPrefixes: [(String, String)] = [
        ("encoder.head_delta.0.", "encoder.head_delta.fc1."),
        ("encoder.head_delta.2.", "encoder.head_delta.fc2."),
        ("core.film.net.0.", "core.film.net.fc1."),
        ("core.film.net.2.", "core.film.net.fc2."),
        ("core.pre_event_delta.0.", "core.pre_event_delta.fc1."),
        ("core.pre_event_delta.3.", "core.pre_event_delta.fc2."),
        ("core.fuse.0.", "core.fuse.fc1."),
        ("core.fuse.1.", "core.fuse.norm1."),
        ("core.fuse.4.", "core.fuse.fc2."),
        ("core.fuse.5.", "core.fuse.norm2."),
    ]

    private static func canonicalParameterKey(_ rawKey: String) -> String {
        if rawKey == "core.onnx::Add_578" { return "core.log_tau_base" }
        for (src, dst) in upstreamKeyPrefixes where rawKey.hasPrefix(src) {
            return dst + rawKey.dropFirst(src.count)
        }
        return rawKey
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try AldersonModel(configurationData: data)
            }
        }
    }
}
