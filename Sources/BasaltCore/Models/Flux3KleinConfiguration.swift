import Darwin
import Foundation

public struct Flux3KleinConfiguration: Sendable, Equatable {
    public static let modelType = "flux3_klein"
    public static let transformerClassName = "Flux3Transformer2DModel"
    public static let supportedModelTypes = [
        modelType,
        "flux3transformer",
        "flux3_image_klein",
        "flux_3_klein",
    ]
    public static let defaultInChannels = 128
    public static let defaultCondInChannels = 128
    public static let defaultNumLayers = 5
    public static let defaultNumSingleLayers = 28
    public static let defaultAttentionHeadDim = 128
    public static let defaultNumAttentionHeads = 24
    public static let defaultJointAttentionDim = 20480
    public static let defaultTimestepChannels = 256
    public static let defaultMLPRatio: Float = 3.0
    public static let defaultAxesDimsRope = [32, 32, 32, 32]
    public static let defaultRopeTheta: Float = 10_000.0
    public static let defaultFlowAlpha: Float = 6.93
    public static let defaultImageRopeScale: Float = 0.5
    public static let defaultTextEncoderLayers = [4, 8, 12, 16, 20, 24, 28, 32]
    public static let defaultTextPadMultiple = 80
    public static let defaultTextMaxTokens = 4096

    public var modelType: String = Flux3KleinConfiguration.modelType
    public var className: String? = Flux3KleinConfiguration.transformerClassName
    public var inChannels: Int = Flux3KleinConfiguration.defaultInChannels
    public var condInChannels: Int = Flux3KleinConfiguration.defaultCondInChannels
    public var numLayers: Int = Flux3KleinConfiguration.defaultNumLayers
    public var numSingleLayers: Int = Flux3KleinConfiguration.defaultNumSingleLayers
    public var attentionHeadDim: Int = Flux3KleinConfiguration.defaultAttentionHeadDim
    public var numAttentionHeads: Int = Flux3KleinConfiguration.defaultNumAttentionHeads
    public var jointAttentionDim: Int = Flux3KleinConfiguration.defaultJointAttentionDim
    public var timestepChannels: Int = Flux3KleinConfiguration.defaultTimestepChannels
    public var mlpRatio: Float = Flux3KleinConfiguration.defaultMLPRatio
    public var axesDimsRope: [Int] = Flux3KleinConfiguration.defaultAxesDimsRope
    public var ropeTheta: Float = Flux3KleinConfiguration.defaultRopeTheta
    public var imageRopeScale: Float = Flux3KleinConfiguration.defaultImageRopeScale
    public var flowMap: Bool = true
    public var flowAlpha: Float = Flux3KleinConfiguration.defaultFlowAlpha
    public var textEncoderLayers: [Int] = Flux3KleinConfiguration.defaultTextEncoderLayers
    public var textPadMultiple: Int = Flux3KleinConfiguration.defaultTextPadMultiple
    public var textMaxTokens: Int = Flux3KleinConfiguration.defaultTextMaxTokens
    public var vocabSize: Int = 256
    public var torchDType: String? = "bfloat16"

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public var innerDim: Int {
        numAttentionHeads * attentionHeadDim
    }

    public var ffHiddenDim: Int {
        max(1, Int((Float(innerDim) * mlpRatio).rounded()))
    }
}

private struct Flux3NestedDiT: Decodable {
    let hidden: Int?
    let heads: Int?
    let depth: Int?
    let depthSingle: Int?
    let mlpRatio: Float?
    let axesDim: [Int]?
    let theta: Float?
    let inChannels: [String: Int]?
    let imageRopeScale: Float?
    let flowMap: Bool?

    enum CodingKeys: String, CodingKey {
        case hidden, heads, depth, theta
        case depthSingle = "depth_single"
        case mlpRatio = "mlp_ratio"
        case axesDim = "axes_dim"
        case inChannels = "in_channels"
        case imageRopeScale = "image_rope_scale"
        case flowMap = "flow_map"
    }
}

private struct Flux3NestedTextEncoder: Decodable {
    let layers: [Int]?
    let padMultiple: Int?
    let maxTokens: Int?

    enum CodingKeys: String, CodingKey {
        case layers
        case padMultiple = "pad_multiple"
        case maxTokens = "max_tokens"
    }
}

private struct Flux3NestedSampler: Decodable {
    let alpha: Float?
}

extension Flux3KleinConfiguration: Codable {
    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case className = "_class_name"
        case inChannels = "in_channels"
        case condInChannels = "cond_in_channels"
        case numLayers = "num_layers"
        case numSingleLayers = "num_single_layers"
        case attentionHeadDim = "attention_head_dim"
        case numAttentionHeads = "num_attention_heads"
        case jointAttentionDim = "joint_attention_dim"
        case timestepChannels = "timestep_channels"
        case mlpRatio = "mlp_ratio"
        case axesDimsRope = "axes_dims_rope"
        case ropeTheta = "rope_theta"
        case imageRopeScale = "image_rope_scale"
        case flowMap = "flow_map"
        case flowAlpha = "flow_alpha"
        case textEncoderLayers = "text_encoder_layers"
        case textPadMultiple = "text_pad_multiple"
        case textMaxTokens = "text_max_tokens"
        case guidanceEmbeds = "guidance_embeds"
        case isDistilled = "is_distilled"
        case vocabSize = "vocab_size"
        case torchDType = "torch_dtype"
        case dtype
        case dit
        case textEncoder = "text_encoder"
        case sampler
    }

    public init(from decoder: any Decoder) throws {
        self.init()
        let c = try decoder.container(keyedBy: CodingKeys.self)
        applyNestedDiT(try c.decodeIfPresent(Flux3NestedDiT.self, forKey: .dit))
        applyNestedText(try c.decodeIfPresent(Flux3NestedTextEncoder.self, forKey: .textEncoder))
        if let samplerAlpha = try c.decodeIfPresent(Flux3NestedSampler.self, forKey: .sampler)?.alpha {
            flowAlpha = samplerAlpha
        }
        try applyFlatGeometry(from: c)
        try applyFlatScheduleAndText(from: c)
    }

    private mutating func applyNestedDiT(_ dit: Flux3NestedDiT?) {
        guard let dit else { return }
        if let v = dit.inChannels?["image"] { inChannels = v }
        if let v = dit.inChannels?["image_cond"] { condInChannels = v } else { condInChannels = inChannels }
        if let v = dit.inChannels?["text"] { jointAttentionDim = v }
        if let v = dit.depth { numLayers = v }
        if let v = dit.depthSingle { numSingleLayers = v }
        if let v = dit.heads { numAttentionHeads = v }
        if let hidden = dit.hidden, numAttentionHeads > 0 { attentionHeadDim = max(2, hidden / numAttentionHeads) }
        if let v = dit.mlpRatio { mlpRatio = v }
        if let v = dit.axesDim { axesDimsRope = v }
        if let v = dit.theta { ropeTheta = v }
        if let v = dit.imageRopeScale { imageRopeScale = v }
        if let v = dit.flowMap { flowMap = v }
    }

    private mutating func applyNestedText(_ te: Flux3NestedTextEncoder?) {
        guard let te else { return }
        if let v = te.layers { textEncoderLayers = v }
        if let v = te.padMultiple { textPadMultiple = v }
        if let v = te.maxTokens { textMaxTokens = v }
    }

    private mutating func applyFlatGeometry(from c: KeyedDecodingContainer<CodingKeys>) throws {
        if let v = try c.decodeIfPresent(String.self, forKey: .modelType) { modelType = v }
        className = try c.decodeIfPresent(String.self, forKey: .className)
        if let v = try? c.decodeIfPresent(Int.self, forKey: .inChannels) {
            inChannels = v
            condInChannels = v
        }
        if let v = try c.decodeIfPresent(Int.self, forKey: .condInChannels) { condInChannels = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .numLayers) { numLayers = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .numSingleLayers) { numSingleLayers = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .attentionHeadDim) { attentionHeadDim = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) { numAttentionHeads = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .jointAttentionDim) { jointAttentionDim = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .timestepChannels) { timestepChannels = v }
        if let v = try c.decodeIfPresent(Float.self, forKey: .mlpRatio) { mlpRatio = v }
    }

    private mutating func applyFlatScheduleAndText(from c: KeyedDecodingContainer<CodingKeys>) throws {
        if let v = try c.decodeIfPresent([Int].self, forKey: .axesDimsRope) { axesDimsRope = v }
        if let v = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) { ropeTheta = v }
        if let v = try c.decodeIfPresent(Float.self, forKey: .imageRopeScale) { imageRopeScale = v }
        if let v = try c.decodeIfPresent(Bool.self, forKey: .flowMap) {
            flowMap = v
        } else if let v = try c.decodeIfPresent(Bool.self, forKey: .isDistilled) {
            flowMap = v
        } else if let v = try c.decodeIfPresent(Bool.self, forKey: .guidanceEmbeds) {
            flowMap = !v
        }
        if let v = try c.decodeIfPresent(Float.self, forKey: .flowAlpha) { flowAlpha = v }
        if let v = try c.decodeIfPresent([Int].self, forKey: .textEncoderLayers) { textEncoderLayers = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .textPadMultiple) { textPadMultiple = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .textMaxTokens) { textMaxTokens = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .vocabSize) { vocabSize = v }
        torchDType = try c.decodeIfPresent(String.self, forKey: .torchDType)
            ?? c.decodeIfPresent(String.self, forKey: .dtype)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encodeIfPresent(className, forKey: .className)
        try c.encode(inChannels, forKey: .inChannels)
        try c.encode(condInChannels, forKey: .condInChannels)
        try c.encode(numLayers, forKey: .numLayers)
        try c.encode(numSingleLayers, forKey: .numSingleLayers)
        try c.encode(attentionHeadDim, forKey: .attentionHeadDim)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(jointAttentionDim, forKey: .jointAttentionDim)
        try c.encode(timestepChannels, forKey: .timestepChannels)
        try c.encode(mlpRatio, forKey: .mlpRatio)
        try c.encode(axesDimsRope, forKey: .axesDimsRope)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encode(imageRopeScale, forKey: .imageRopeScale)
        try c.encode(flowMap, forKey: .flowMap)
        try c.encode(flowAlpha, forKey: .flowAlpha)
        try c.encode(textEncoderLayers, forKey: .textEncoderLayers)
        try c.encode(textPadMultiple, forKey: .textPadMultiple)
        try c.encode(textMaxTokens, forKey: .textMaxTokens)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encodeIfPresent(torchDType, forKey: .torchDType)
    }
}

extension Flux3KleinConfiguration {
    public func validated() throws(BasaltError) -> Flux3KleinConfiguration {
        try validateDimensions()
        try validateRoPEAndText()
        return self
    }

    private func validateDimensions() throws(BasaltError) {
        guard inChannels > 0, condInChannels > 0, numLayers > 0, numSingleLayers > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flux3_klein requires positive in_channels, cond_in_channels, num_layers, and num_single_layers")
        }
        guard attentionHeadDim > 0, attentionHeadDim.isMultiple(of: 2), numAttentionHeads > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flux3_klein requires positive even attention_head_dim and positive num_attention_heads")
        }
        guard jointAttentionDim > 0, timestepChannels > 0, timestepChannels.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flux3_klein requires positive joint_attention_dim and positive even timestep_channels")
        }
    }

    private func validateRoPEAndText() throws(BasaltError) {
        guard mlpRatio.isFinite, mlpRatio > 0, ropeTheta.isFinite, ropeTheta > 0,
              flowAlpha.isFinite, flowAlpha > 0, imageRopeScale.isFinite, imageRopeScale > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flux3_klein requires finite positive mlp_ratio, rope_theta, flow_alpha, and image_rope_scale")
        }
        guard !axesDimsRope.isEmpty,
              axesDimsRope.allSatisfy({ $0 > 0 && $0.isMultiple(of: 2) }),
              axesDimsRope.reduce(0, +) == attentionHeadDim else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flux3_klein axes_dims_rope must contain positive even values summing to attention_head_dim (\(attentionHeadDim))")
        }
        guard textPadMultiple > 0, textMaxTokens > 0,
              !textEncoderLayers.isEmpty, textEncoderLayers.allSatisfy({ $0 >= 0 }) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flux3_klein requires positive text_pad_multiple, text_max_tokens, and non-empty text_encoder_layers")
        }
    }
}

extension Flux3KleinConfiguration {
    public static func load(from directory: URL) throws(BasaltError) -> Flux3KleinConfiguration {
        let candidates = ["transformer/config.json", "config.json"]
        var loadedData: (url: URL, data: Data)?
        for rel in candidates {
            let fileURL = directory.appending(path: rel)
            if FileManager.default.fileExists(atPath: fileURL.path) {
                loadedData = (fileURL, try readContainedFile(fileURL, under: directory))
                break
            }
        }
        guard let target = loadedData else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "missing Flux3 config.json")
        }
        let decoder = JSONDecoder()
        decoder.allowsJSON5 = true
        do {
            let decoded = try decoder.decode(Flux3KleinConfiguration.self, from: target.data)
            return try decoded.validated()
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .modelConfigurationInvalid(path: target.url.path, reason: error.localizedDescription)
        }
    }

    public static func isContainedOrHubBlob(_ fileURL: URL, under directory: URL) -> Bool {
        let rootStd = directory.standardizedFileURL.path
        let fileStd = fileURL.standardizedFileURL.path
        let lexicalPrefix = rootStd.hasSuffix("/") ? rootStd : rootStd + "/"
        guard fileStd.hasPrefix(lexicalPrefix) else { return false }
        let resolvedRoot = directory.resolvingSymlinksInPath().standardizedFileURL.path
        let resolvedFile = fileURL.resolvingSymlinksInPath().standardizedFileURL.path
        let resolvedPrefix = resolvedRoot.hasSuffix("/") ? resolvedRoot : resolvedRoot + "/"
        if resolvedFile.hasPrefix(resolvedPrefix) { return true }
        let snapshotsDir = directory.standardizedFileURL.deletingLastPathComponent()
        if snapshotsDir.lastPathComponent == "snapshots" {
            let hubRepoRoot = snapshotsDir.deletingLastPathComponent().resolvingSymlinksInPath().standardizedFileURL.path
            let blobsPrefix = (hubRepoRoot.hasSuffix("/") ? hubRepoRoot : hubRepoRoot + "/") + "blobs/"
            return resolvedFile.hasPrefix(blobsPrefix)
        }
        return false
    }

    private static func readContainedFile(_ fileURL: URL, under directory: URL) throws(BasaltError) -> Data {
        guard isContainedOrHubBlob(fileURL, under: directory) else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config path escapes model directory")
        }
        let resolvedPath = fileURL.resolvingSymlinksInPath().path
        let fd = Darwin.open(resolvedPath, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: String(cString: strerror(errno)))
        }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config path must be a regular file")
        }
        guard st.st_size >= 0, st.st_size <= 16_777_216 else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config file exceeds 16 MiB limit")
        }
        do {
            return try FileHandle(fileDescriptor: fd, closeOnDealloc: false).read(upToCount: 16_777_217) ?? Data()
        } catch {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: error.localizedDescription)
        }
    }
}
