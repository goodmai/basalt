import Foundation

public enum Qwen4AudioProjectorFormat: String, Codable, Sendable, Equatable, CaseIterable {
    case autGGUF = "aut_gguf"
    case omniInputGGUF = "omni_input_gguf"
    case o4NativeSVE3 = "o4_native_sve3"
}

public enum Qwen4AuTGGUFKeyMapper: Sendable {
    private static let audioPrefixes = [
        "model.audio_tower.", "thinker.audio_tower.", "audio_tower.", "audio.", "a.",
    ]

    private static let directProjectorStemMap: [String: String] = [
        "mm.a.mlp.0": "projector.linear_1", "mm.a.0": "projector.linear_1",
        "mm.a.mlp.2": "projector.linear_2", "mm.a.2": "projector.linear_2",
    ]

    private static let staticAudioStemMap: [String: String] = [
        "conv2d1": "conv2d1", "conv2d.1": "conv2d1",
        "conv2d2": "conv2d2", "conv2d.2": "conv2d2",
        "conv2d3": "conv2d3", "conv2d.3": "conv2d3",
        "post_ln": "ln_post", "ln_post": "ln_post",
        "mm.0": "projector.linear_1", "mm.mlp.0": "projector.linear_1",
        "proj1": "projector.linear_1", "projector.linear_1": "projector.linear_1",
        "mm.2": "projector.linear_2", "mm.mlp.2": "projector.linear_2",
        "proj2": "projector.linear_2", "projector.linear_2": "projector.linear_2",
    ]

    private static let blockMemberMap: [String: String] = [
        "attn_q": "self_attn.q_proj", "self_attn.q_proj": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj", "self_attn.k_proj": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj", "self_attn.v_proj": "self_attn.v_proj",
        "attn_out": "self_attn.out_proj", "attn_output": "self_attn.out_proj", "self_attn.out_proj": "self_attn.out_proj",
        "ln1": "self_attn_layer_norm", "attn_norm": "self_attn_layer_norm", "self_attn_layer_norm": "self_attn_layer_norm",
        "ffn_up": "fc1", "fc1": "fc1",
        "ffn_down": "fc2", "fc2": "fc2",
        "ln2": "final_layer_norm", "ffn_norm": "final_layer_norm", "final_layer_norm": "final_layer_norm",
    ]

    private static let visionPrefixes = [
        "v.", "vision.", "mm.v.", "visual.", "model.visual.", "thinker.visual.",
    ]

    public static func mapToQwen3ASRTowerKey(_ rawKey: String) -> String? {
        if let (stem, param) = splitWeightOrBias(rawKey[...]), let mapped = directProjectorStemMap[stem] {
            return "\(mapped).\(param)"
        }
        guard let suffix = stripAudioPrefix(rawKey) else { return nil }
        if suffix == "conv_out.weight" { return "conv_out.weight" }
        if let (stem, param) = splitWeightOrBias(suffix[...]), let mapped = staticAudioStemMap[stem] {
            return "\(mapped).\(param)"
        }
        return mapBlockSuffix(suffix)
    }

    public static func isConv2dWeightKey(_ localKey: String) -> Bool {
        switch localKey {
        case "conv2d1.weight", "conv2d2.weight", "conv2d3.weight": true
        default: false
        }
    }

    public static func isConv2dBiasKey(_ localKey: String) -> Bool {
        switch localKey {
        case "conv2d1.bias", "conv2d2.bias", "conv2d3.bias": true
        default: false
        }
    }

    public static func needsConv2dOIHWToOHWITranspose(
        localKey: String,
        tensorShape: [Int],
        audioConfig: Qwen3ASRAudioConfig,
        checkpointIsOIHW: Bool? = nil
    ) -> Bool {
        Qwen3ASRWeightKeyMapper.needsConv2dOIHWToOHWITranspose(
            canonicalKey: "audio_tower." + localKey,
            tensorShape: tensorShape,
            audioConfig: audioConfig,
            checkpointIsOIHW: checkpointIsOIHW
        )
    }

    public static func detectProjectorKind(
        metadata: [String: GGUFValue],
        tensorNames: [String]
    ) -> Qwen4AudioProjectorFormat? {
        if isO4NativeMetadata(metadata) { return .o4NativeSVE3 }
        let metaAudio = boolMeta(metadata, key: "clip.has_audio_encoder")
        if metaAudio == false { return nil }
        let hasAudioTensor = tensorNames.contains { mapToQwen3ASRTowerKey($0) != nil }
        guard metaAudio == true || hasAudioTensor else { return nil }
        let metaVision = boolMeta(metadata, key: "clip.has_vision_encoder")
        let hasVisionTensor = tensorNames.contains { name in
            visionPrefixes.contains { name.hasPrefix($0) }
        }
        return (metaVision == true || hasVisionTensor) ? .omniInputGGUF : .autGGUF
    }

    private static func stripAudioPrefix(_ rawKey: String) -> String? {
        for prefix in audioPrefixes where rawKey.hasPrefix(prefix) {
            return String(rawKey.dropFirst(prefix.count))
        }
        return nil
    }

    private static func splitWeightOrBias(_ text: Substring) -> (stem: String, param: String)? {
        guard let lastDot = text.lastIndex(of: ".") else { return nil }
        let param = String(text[text.index(after: lastDot)...])
        guard param == "weight" || param == "bias" else { return nil }
        return (String(text[..<lastDot]), param)
    }

    private static func mapBlockSuffix(_ suffix: String) -> String? {
        let rest: Substring
        if suffix.hasPrefix("blk.") {
            rest = suffix.dropFirst("blk.".count)
        } else if suffix.hasPrefix("layers.") {
            rest = suffix.dropFirst("layers.".count)
        } else {
            return nil
        }
        guard let firstDot = rest.firstIndex(of: ".") else { return nil }
        let idxPart = rest[..<firstDot]
        guard let idx = Int(idxPart), idx >= 0, String(idx) == String(idxPart) else { return nil }
        let member = rest[rest.index(after: firstDot)...]
        guard let (stem, param) = splitWeightOrBias(member), let mappedStem = blockMemberMap[stem] else {
            return nil
        }
        return "layers.\(idx).\(mappedStem).\(param)"
    }
}

extension Qwen4AuTGGUFKeyMapper {
    public static func inferAudioConfig(
        from metadata: [String: GGUFValue],
        tensorDims: [String: [Int]] = [:],
        path: String = "<gguf>"
    ) throws(BasaltError) -> Qwen3ASRAudioConfig {
        if boolMeta(metadata, key: "clip.has_audio_encoder") == false {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF projector declares clip.has_audio_encoder = false")
        }
        let inferred = try inferDimsFromTensors(tensorDims, path: path)
        var config = Qwen3ASRAudioConfig()
        config.modelType = "qwen3_omni_moe_audio_encoder"
        config.numMelBins = intMeta(metadata, keys: ["clip.audio.num_mel_bins"]) ?? 128
        config.downsampleHiddenSize = intMeta(metadata, keys: ["clip.audio.downsample_hidden_size", "clip.audio.conv_channels"])
            ?? inferred.convChannels ?? 480
        config.dModel = intMeta(metadata, keys: ["clip.audio.embedding_length"]) ?? inferred.dModel ?? 1280
        config.encoderLayers = intMeta(metadata, keys: ["clip.audio.block_count"]) ?? inferred.layerCount ?? 32
        let defaultHeads = config.dModel.isMultiple(of: 64) ? max(1, config.dModel / 64) : 14
        config.encoderAttentionHeads = intMeta(metadata, keys: ["clip.audio.attention.head_count"]) ?? defaultHeads
        let (defaultFfn, ffnOverflow) = config.dModel.multipliedReportingOverflow(by: 4)
        config.encoderFfnDim = intMeta(metadata, keys: ["clip.audio.feed_forward_length"])
            ?? inferred.ffnDim ?? (ffnOverflow ? 0 : defaultFfn)
        config.outputDim = intMeta(metadata, keys: ["clip.audio.projection_dim"]) ?? inferred.outputDim ?? 2048
        config.nWindow = intMeta(metadata, keys: ["clip.audio.n_window"]) ?? 50
        config.nWindowInfer = intMeta(metadata, keys: ["clip.audio.n_window_infer"])
            ?? defaultWindowInfer(for: config.nWindow)
        config.convChunksize = intMeta(metadata, keys: ["clip.audio.conv_chunksize"]) ?? 500
        if let eps = floatMeta(metadata, keys: ["clip.audio.attention.layer_norm_epsilon"]) {
            config.layerNormEps = eps
        }
        config.activationFunction = activationMeta(metadata)
        let validated = try config.validated(path: path)
        if let availableCount = inferred.layerCount {
            let expectedLayers = Set(0 ..< validated.encoderLayers)
            guard availableCount == validated.encoderLayers, inferred.layerIndices == expectedLayers else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "GGUF audio block_count (\(validated.encoderLayers)) does not match available layers (\(inferred.layerIndices.sorted()))"
                )
            }
        }
        return validated
    }

    private static func defaultWindowInfer(for nWindow: Int) -> Int {
        guard nWindow > 0 else { return 800 }
        let (chunk, overflow) = nWindow.multipliedReportingOverflow(by: 2)
        guard !overflow, chunk > 0 else { return 800 }
        let chunks = max(1, 800 / chunk)
        let (window, winOverflow) = chunks.multipliedReportingOverflow(by: chunk)
        return winOverflow ? chunk : window
    }

    private struct InferredTensorDims {
        var convChannels: Int?
        var dModel: Int?
        var ffnDim: Int?
        var outputDim: Int?
        var layerCount: Int?
        var layerIndices: Set<Int> = []
    }

    private static func inferDimsFromTensors(
        _ tensorDims: [String: [Int]],
        path: String
    ) throws(BasaltError) -> InferredTensorDims {
        var out = InferredTensorDims()
        var maxLayer = -1
        for (rawKey, dims) in tensorDims {
            guard let local = mapToQwen3ASRTowerKey(rawKey) else { continue }
            if local == "conv2d1.weight", dims.count == 4, dims[0] == 3, dims[1] == 3, dims[2] == 1 {
                out.convChannels = dims[3]
            } else if local == "conv_out.weight" || local == "layers.0.self_attn.q_proj.weight", dims.count == 2 {
                out.dModel = dims[1]
            } else if local == "layers.0.fc1.weight", dims.count == 2 {
                out.ffnDim = dims[1]
            } else if local == "projector.linear_2.weight", dims.count == 2 {
                out.outputDim = dims[1]
            }
            if let layerIdx = layerIndex(fromLocalKey: local) {
                guard layerIdx >= 0, layerIdx < Qwen3ASRAudioConfig.maxEncoderLayers else {
                    throw .modelConfigurationInvalid(path: path, reason: "GGUF audio layer index \(layerIdx) exceeds bound")
                }
                out.layerIndices.insert(layerIdx)
                maxLayer = max(maxLayer, layerIdx)
            }
        }
        if maxLayer >= 0 {
            let (count, overflow) = maxLayer.addingReportingOverflow(1)
            guard !overflow else {
                throw .modelConfigurationInvalid(path: path, reason: "GGUF audio layer count overflowed")
            }
            out.layerCount = count
        }
        return out
    }
}

private extension Qwen4AuTGGUFKeyMapper {
    static func layerIndex(fromLocalKey local: String) -> Int? {
        guard local.hasPrefix("layers.") else { return nil }
        let rest = local.dropFirst("layers.".count)
        guard let dot = rest.firstIndex(of: ".") else { return nil }
        return Int(rest[..<dot])
    }

    static func isO4NativeMetadata(_ metadata: [String: GGUFValue]) -> Bool {
        for key in ["general.architecture", "clip.projector_type", "general.name"] {
            if case .string(let raw) = metadata[key] {
                let lower = raw.lowercased()
                if lower.contains("o4_native") || lower.contains("sve3") || lower.contains("platonic_grafting") {
                    return true
                }
            }
        }
        return false
    }

    static func boolMeta(_ metadata: [String: GGUFValue], key: String) -> Bool? {
        if case .bool(let value) = metadata[key] { return value }
        return nil
    }

    static func intMeta(_ metadata: [String: GGUFValue], keys: [String]) -> Int? {
        for key in keys {
            guard let raw = metadata[key] else { continue }
            switch raw {
            case .uint(let value): if let exact = Int(exactly: value) { return exact }
            case .int(let value): if let exact = Int(exactly: value) { return exact }
            default: continue
            }
        }
        return nil
    }

    static func floatMeta(_ metadata: [String: GGUFValue], keys: [String]) -> Float? {
        for key in keys {
            guard let raw = metadata[key] else { continue }
            switch raw {
            case .float(let value): return Float(value)
            case .uint(let value): return Float(value)
            case .int(let value): return Float(value)
            default: continue
            }
        }
        return nil
    }

    static func activationMeta(_ metadata: [String: GGUFValue]) -> String {
        if case .string(let act) = metadata["clip.audio.activation_function"], !act.isEmpty { return act }
        if case .bool(true) = metadata["clip.audio.use_silu"] { return "silu" }
        return "gelu"
    }
}

public enum Qwen4SVE3DType: UInt32, Codable, Sendable, Equatable, CaseIterable {
    case float32 = 0
    case bfloat16 = 1

    public var byteWidth: Int { self == .float32 ? 4 : 2 }
}

public struct Qwen4SVE3ValidationTarget: Sendable, Equatable {
    public let expectedHiddenDim: Int?
    public let numLayers: Int?
    public let hcCount: Int
    public let maxPayloadBytes: Int

    public init(
        expectedHiddenDim: Int? = nil,
        numLayers: Int? = nil,
        hcCount: Int = 1,
        maxPayloadBytes: Int = Qwen4SVE3EmbeddingHeader.defaultMaxPayloadBytes
    ) {
        self.expectedHiddenDim = expectedHiddenDim
        self.numLayers = numLayers
        self.hcCount = hcCount
        self.maxPayloadBytes = maxPayloadBytes
    }
}

public struct Qwen4SVE3EmbeddingHeader: Codable, Sendable, Equatable {
    public static let magicString = "SVE3"
    public static let magicLE: UInt32 = 0x3345_5653
    public static let supportedVersion: UInt32 = 1
    public static let headerByteCount = 32
    public static let defaultMaxPayloadBytes = 512 * 1024 * 1024
    public static let defaultO4InjectionLayer = 2

    public let version: UInt32
    public let dtype: Qwen4SVE3DType
    public let injectionLayer: Int
    public let tokenCount: Int
    public let hiddenDim: Int
    public let flags: UInt32

    public init(
        version: UInt32 = Self.supportedVersion,
        dtype: Qwen4SVE3DType = .float32,
        injectionLayer: Int = Self.defaultO4InjectionLayer,
        tokenCount: Int,
        hiddenDim: Int,
        flags: UInt32 = 0
    ) {
        self.version = version
        self.dtype = dtype
        self.injectionLayer = injectionLayer
        self.tokenCount = tokenCount
        self.hiddenDim = hiddenDim
        self.flags = flags
    }

    public func checkedElementCount(path: String = "<sve3>") throws(BasaltError) -> Int {
        guard tokenCount > 0, hiddenDim > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "SVE3 requires positive tokenCount (\(tokenCount)) and hiddenDim (\(hiddenDim))")
        }
        let (elements, overflow) = tokenCount.multipliedReportingOverflow(by: hiddenDim)
        guard !overflow, elements > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "SVE3 element count \(tokenCount) * \(hiddenDim) overflowed")
        }
        return elements
    }

    public func checkedPayloadByteCount(
        maxPayloadBytes: Int = Self.defaultMaxPayloadBytes,
        path: String = "<sve3>"
    ) throws(BasaltError) -> Int {
        let elements = try checkedElementCount(path: path)
        let (payloadBytes, byteOverflow) = elements.multipliedReportingOverflow(by: dtype.byteWidth)
        guard !byteOverflow, payloadBytes > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "SVE3 payload byte size overflowed")
        }
        let (_, totalOverflow) = Self.headerByteCount.addingReportingOverflow(payloadBytes)
        guard !totalOverflow else {
            throw .modelConfigurationInvalid(path: path, reason: "SVE3 total byte size overflowed")
        }
        guard maxPayloadBytes > 0, payloadBytes <= maxPayloadBytes else {
            throw .modelConfigurationInvalid(path: path, reason: "SVE3 payload size \(payloadBytes) exceeds limit \(maxPayloadBytes)")
        }
        return payloadBytes
    }

    public func validated(
        against target: Qwen4SVE3ValidationTarget = .init(),
        path: String = "<sve3>"
    ) throws(BasaltError) -> Qwen4SVE3EmbeddingHeader {
        guard version == Self.supportedVersion else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported SVE3 version \(version) (expected \(Self.supportedVersion))")
        }
        guard flags == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported SVE3 flags \(flags)")
        }
        guard injectionLayer >= 0,
              UInt32(exactly: injectionLayer) != nil,
              UInt32(exactly: tokenCount) != nil,
              UInt32(exactly: hiddenDim) != nil else {
            throw .modelConfigurationInvalid(path: path, reason: "SVE3 header fields out of uint32 range")
        }
        try validateTargetDimensions(target, path: path)
        _ = try checkedPayloadByteCount(maxPayloadBytes: target.maxPayloadBytes, path: path)
        return self
    }

    private func validateTargetDimensions(
        _ target: Qwen4SVE3ValidationTarget,
        path: String
    ) throws(BasaltError) {
        guard target.hcCount > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "target hcCount must be positive")
        }
        if let numLayers = target.numLayers {
            guard numLayers > 0, injectionLayer >= 0, injectionLayer < numLayers else {
                throw .modelConfigurationInvalid(path: path, reason: "SVE3 injectionLayer \(injectionLayer) out of range 0..<\(numLayers)")
            }
        }
        if let expected = target.expectedHiddenDim {
            guard expected > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "target hiddenDim must be positive")
            }
            if injectionLayer == 0 || target.hcCount == 1 {
                guard hiddenDim == expected else {
                    throw .modelConfigurationInvalid(path: path, reason: "SVE3 hiddenDim \(hiddenDim) != target hiddenDim \(expected)")
                }
            } else {
                let (hyperDim, overflow) = expected.multipliedReportingOverflow(by: target.hcCount)
                guard !overflow, hiddenDim == expected || hiddenDim == hyperDim else {
                    throw .modelConfigurationInvalid(path: path, reason: "SVE3 hiddenDim \(hiddenDim) != target \(expected) or hyper width \(hyperDim)")
                }
            }
        }
    }
}

public struct Qwen4SVE3Embedding: Sendable, Equatable {
    public let header: Qwen4SVE3EmbeddingHeader
    public let values: [Float]

    public init(header: Qwen4SVE3EmbeddingHeader, values: [Float]) {
        self.header = header
        self.values = values
    }
}

public enum Qwen4SVE3BinaryCodec: Sendable {
    public static func encode(
        _ embedding: Qwen4SVE3Embedding,
        target: Qwen4SVE3ValidationTarget = .init(),
        path: String = "<sve3>"
    ) throws(BasaltError) -> Data {
        let header = try embedding.header.validated(against: target, path: path)
        let elements = try header.checkedElementCount(path: path)
        let payloadBytes = try header.checkedPayloadByteCount(maxPayloadBytes: target.maxPayloadBytes, path: path)
        guard embedding.values.count == elements else {
            throw .invalidRequestStructure(details: "SVE3 value count \(embedding.values.count) != expected \(elements)")
        }
        var out = Data()
        out.reserveCapacity(Qwen4SVE3EmbeddingHeader.headerByteCount + payloadBytes)
        for word: UInt32 in [
            Qwen4SVE3EmbeddingHeader.magicLE, header.version, header.dtype.rawValue,
            UInt32(header.injectionLayer), UInt32(header.tokenCount), UInt32(header.hiddenDim), header.flags, 0,
        ] {
            appendLE32(word, to: &out)
        }
        try encodePayload(embedding.values, dtype: header.dtype, path: path, into: &out)
        return out
    }

    public static func parseHeader(
        from data: Data,
        target: Qwen4SVE3ValidationTarget = .init(),
        path: String = "<sve3>"
    ) throws(BasaltError) -> Qwen4SVE3EmbeddingHeader {
        let raw = data.bytes
        guard raw.byteCount >= Qwen4SVE3EmbeddingHeader.headerByteCount else {
            throw .weightsCorrupted(path: path, reason: "SVE3 header truncated: got \(raw.byteCount) bytes, need \(Qwen4SVE3EmbeddingHeader.headerByteCount)")
        }
        guard readLE32(raw, at: 0) == Qwen4SVE3EmbeddingHeader.magicLE else {
            throw .weightsCorrupted(path: path, reason: "invalid SVE3 magic (expected SVE3)")
        }
        let version = readLE32(raw, at: 4)
        let rawDType = readLE32(raw, at: 8)
        guard let dtype = Qwen4SVE3DType(rawValue: rawDType) else {
            throw .weightsCorrupted(path: path, reason: "unsupported SVE3 dtype code \(rawDType)")
        }
        let reserved = readLE32(raw, at: 28)
        guard reserved == 0 else {
            throw .weightsCorrupted(path: path, reason: "non-zero SVE3 reserved header field \(reserved)")
        }
        guard let injectionLayer = Int(exactly: readLE32(raw, at: 12)),
              let tokenCount = Int(exactly: readLE32(raw, at: 16)),
              let hiddenDim = Int(exactly: readLE32(raw, at: 20)) else {
            throw .weightsCorrupted(path: path, reason: "SVE3 header dimensions exceed platform integer range")
        }
        let header = Qwen4SVE3EmbeddingHeader(
            version: version,
            dtype: dtype,
            injectionLayer: injectionLayer,
            tokenCount: tokenCount,
            hiddenDim: hiddenDim,
            flags: readLE32(raw, at: 24)
        )
        return try header.validated(against: target, path: path)
    }

    public static func decode(
        from data: Data,
        target: Qwen4SVE3ValidationTarget = .init(),
        path: String = "<sve3>"
    ) throws(BasaltError) -> Qwen4SVE3Embedding {
        let header = try parseHeader(from: data, target: target, path: path)
        let elements = try header.checkedElementCount(path: path)
        let payloadBytes = try header.checkedPayloadByteCount(maxPayloadBytes: target.maxPayloadBytes, path: path)
        let expectedTotal = Qwen4SVE3EmbeddingHeader.headerByteCount + payloadBytes
        let raw = data.bytes
        guard raw.byteCount == expectedTotal else {
            throw .weightsCorrupted(path: path, reason: "SVE3 payload size mismatch: got \(raw.byteCount) bytes, expected \(expectedTotal)")
        }
        let values = try decodePayload(raw, count: elements, dtype: header.dtype, path: path)
        return Qwen4SVE3Embedding(header: header, values: values)
    }

    public static func encodeBFloat16(_ value: Float, path: String = "<sve3>") throws(BasaltError) -> UInt16 {
        guard value.isFinite else {
            throw .weightsCorrupted(path: path, reason: "SVE3 payload contains non-finite float value")
        }
        let bits = value.bitPattern
        let rounded = bits &+ 0x7FFF &+ ((bits >> 16) & 1)
        let bf16 = UInt16(truncatingIfNeeded: rounded >> 16)
        guard decodeBFloat16(bf16).isFinite else {
            throw .weightsCorrupted(path: path, reason: "SVE3 bfloat16 rounding overflowed to non-finite value")
        }
        return bf16
    }

    public static func decodeBFloat16(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    private static func encodePayload(
        _ values: [Float],
        dtype: Qwen4SVE3DType,
        path: String,
        into out: inout Data
    ) throws(BasaltError) {
        switch dtype {
        case .float32:
            for value in values {
                guard value.isFinite else {
                    throw .weightsCorrupted(path: path, reason: "SVE3 float32 payload contains non-finite value")
                }
                appendLE32(value.bitPattern, to: &out)
            }
        case .bfloat16:
            for value in values {
                let bf16 = try encodeBFloat16(value, path: path)
                out.append(UInt8(truncatingIfNeeded: bf16))
                out.append(UInt8(truncatingIfNeeded: bf16 >> 8))
            }
        }
    }

    private static func decodePayload(
        _ raw: RawSpan,
        count: Int,
        dtype: Qwen4SVE3DType,
        path: String
    ) throws(BasaltError) -> [Float] {
        var values: [Float] = []
        values.reserveCapacity(count)
        let base = Qwen4SVE3EmbeddingHeader.headerByteCount
        switch dtype {
        case .float32:
            for index in 0 ..< count {
                let value = Float(bitPattern: readLE32(raw, at: base + index * 4))
                guard value.isFinite else {
                    throw .weightsCorrupted(path: path, reason: "SVE3 float32 element \(index) is non-finite")
                }
                values.append(value)
            }
        case .bfloat16:
            for index in 0 ..< count {
                let off = base + index * 2
                let value = decodeBFloat16(UInt16(raw[off]) | (UInt16(raw[off + 1]) << 8))
                guard value.isFinite else {
                    throw .weightsCorrupted(path: path, reason: "SVE3 bfloat16 element \(index) is non-finite")
                }
                values.append(value)
            }
        }
        return values
    }

    private static func readLE32(_ raw: RawSpan, at offset: Int) -> UInt32 {
        UInt32(raw[offset])
            | (UInt32(raw[offset + 1]) << 8)
            | (UInt32(raw[offset + 2]) << 16)
            | (UInt32(raw[offset + 3]) << 24)
    }

    private static func appendLE32(_ value: UInt32, to out: inout Data) {
        out.append(UInt8(truncatingIfNeeded: value))
        out.append(UInt8(truncatingIfNeeded: value >> 8))
        out.append(UInt8(truncatingIfNeeded: value >> 16))
        out.append(UInt8(truncatingIfNeeded: value >> 24))
    }
}
