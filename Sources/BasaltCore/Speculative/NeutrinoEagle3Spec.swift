import Foundation

public enum NeutrinoEagle3Error: Error, Sendable, Equatable, CustomStringConvertible {
    case truncatedHeader(actualBytes: Int, minimumBytes: Int)
    case invalidMagic(expected: String, actual: String)
    case headerLengthOutOfBounds(length: UInt64, limit: UInt64)
    case malformedMetadata(String)
    case unsupportedVersion(UInt32)
    case invalidGeometry(String)
    case excessiveDraftTokens(requested: Int, maxAllowed: Int)
    case invalidContextCutoff(Int)
    case tensorOutOfBounds(name: String, end: UInt64, limit: UInt64)
    case invalidVerificationInput(String)
    case nonFiniteLogits(position: Int)

    public var description: String {
        switch self {
        case .truncatedHeader(let actual, let minimum): "FEAG3M01 header truncated: \(actual) < \(minimum) bytes"
        case .invalidMagic(let expected, let actual): "FEAG3M01 bad magic: expected \(expected), got \(actual)"
        case .headerLengthOutOfBounds(let length, let limit): "FEAG3M01 header length \(length) outside 1...\(limit)"
        case .malformedMetadata(let reason): "FEAG3M01 malformed metadata: \(reason)"
        case .unsupportedVersion(let version): "FEAG3M01 unsupported version \(version)"
        case .invalidGeometry(let reason): "FEAG3M01 invalid geometry: \(reason)"
        case .excessiveDraftTokens(let requested, let maxAllowed): "FEAG3M01 max_draft_tokens \(requested) outside 1...\(maxAllowed)"
        case .invalidContextCutoff(let cutoff): "FEAG3M01 invalid context_cutoff \(cutoff)"
        case .tensorOutOfBounds(let name, let end, let limit): "FEAG3M01 tensor \(name) ends at \(end) > \(limit)"
        case .invalidVerificationInput(let reason): "Neutrino verification invalid input: \(reason)"
        case .nonFiniteLogits(let position): "Neutrino verification non-finite logits at position \(position)"
        }
    }
}

public struct NeutrinoEagle3Identity: Sendable, Equatable, Codable {
    public let version: UInt32
    public let format: String
    public let arch: String

    public init(version: UInt32 = 2, format: String = NeutrinoEagle3Header.defaultFormat, arch: String = NeutrinoEagle3Header.defaultArch) {
        (self.version, self.format, self.arch) = (version, format, arch)
    }
}

public struct NeutrinoEagle3TensorEntry: Sendable, Equatable, Codable {
    public let name: String
    public let offset: UInt64
    public let nbytes: UInt64
    public let dtype: String
    public let shape: [Int]

    public init(name: String, offset: UInt64, nbytes: UInt64, dtype: String, shape: [Int]) {
        (self.name, self.offset, self.nbytes, self.dtype, self.shape) = (name, offset, nbytes, dtype, shape)
    }
}

public struct NeutrinoEagle3ModelShape: Sendable, Equatable, Codable {
    public let vocabSize: Int
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numLayers: Int
    public let shortlistSize: Int?

    public init(vocabSize: Int, hiddenSize: Int, intermediateSize: Int? = nil, numLayers: Int = 3, shortlistSize: Int? = nil) {
        (self.vocabSize, self.hiddenSize, self.intermediateSize) = (vocabSize, hiddenSize, intermediateSize ?? Int(clamping: Int128(hiddenSize) * 4))
        (self.numLayers, self.shortlistSize) = (numLayers, shortlistSize)
    }

    public var outputVocabSize: Int { shortlistSize ?? vocabSize }
}

public struct NeutrinoEagle3AttentionConfig: Sendable, Equatable, Codable {
    public static let defaultLayerWindows = [1024, 8192, 1024]
    public static let defaultTargetLayerIds = [17, 29, 41, 48]

    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int
    public let layerWindows: [Int]
    public let targetLayerIds: [Int]
    public let finalLogitSoftcapping: Float

    public init(
        numAttentionHeads: Int = 24,
        numKeyValueHeads: Int = 8,
        headDim: Int = 128,
        layerWindows: [Int] = Self.defaultLayerWindows,
        targetLayerIds: [Int] = Self.defaultTargetLayerIds,
        finalLogitSoftcapping: Float = 30.0
    ) {
        (self.numAttentionHeads, self.numKeyValueHeads, self.headDim) = (numAttentionHeads, numKeyValueHeads, headDim)
        (self.layerWindows, self.targetLayerIds, self.finalLogitSoftcapping) = (layerWindows, targetLayerIds, finalLogitSoftcapping)
    }

    public static func scaled(hiddenSize: Int, numLayers: Int) -> NeutrinoEagle3AttentionConfig {
        if hiddenSize == 2304, numLayers == 3 { return NeutrinoEagle3AttentionConfig() }
        let headDim: Int
        if hiddenSize >= 128, hiddenSize.isMultiple(of: 128) { headDim = 128 }
        else if hiddenSize >= 32, hiddenSize.isMultiple(of: 32) { headDim = 32 }
        else if hiddenSize >= 16, hiddenSize.isMultiple(of: 16) { headDim = 16 }
        else { headDim = max(2, hiddenSize & ~1) }
        let heads = max(1, hiddenSize / headDim)
        let kvHeads = heads > 1 && heads.isMultiple(of: 2) ? heads / 2 : heads
        return NeutrinoEagle3AttentionConfig(
            numAttentionHeads: heads, numKeyValueHeads: kvHeads, headDim: headDim,
            layerWindows: Array(repeating: 1024, count: min(32, max(1, numLayers))),
            targetLayerIds: defaultTargetLayerIds, finalLogitSoftcapping: 30.0
        )
    }
}

public struct NeutrinoEagle3DraftLimits: Sendable, Equatable, Codable {
    public static let maxAllowedDraftTokens = 16
    public static let defaultContextCutoff = 32_768
    public static let maxAllowedContextCutoff = 2_097_152

    public let maxDraftTokens: Int
    public let contextCutoff: Int
    public let nf4GroupSize: Int

    public init(maxDraftTokens: Int = 16, contextCutoff: Int = 32_768, nf4GroupSize: Int = 128) {
        (self.maxDraftTokens, self.contextCutoff, self.nf4GroupSize) = (maxDraftTokens, contextCutoff, nf4GroupSize)
    }
}

public struct NeutrinoEagle3Header: Sendable, Equatable {
    public static let magic = "FEAG3M01"
    public static let magicByteCount = 8
    public static let prefixByteCount = 16
    public static let supportedVersions: ClosedRange<UInt32> = 1 ... 2
    public static let maxHeaderBytes: UInt64 = 16 * 1024 * 1024
    public static let defaultFormat = "fermion_v51_eagle3_v2_nf4_mac_v2"
    public static let defaultArch = "eagle3_v2_nf4_g128_v2"
    public static let defaultIdentity = NeutrinoEagle3Identity()
    public static let defaultLimits = NeutrinoEagle3DraftLimits()

    public let identity: NeutrinoEagle3Identity
    public let shape: NeutrinoEagle3ModelShape
    public let attention: NeutrinoEagle3AttentionConfig
    public let limits: NeutrinoEagle3DraftLimits
    public let tensors: [NeutrinoEagle3TensorEntry]
    public let payloadOffset: UInt64

    public init(
        identity: NeutrinoEagle3Identity = Self.defaultIdentity,
        shape: NeutrinoEagle3ModelShape,
        attention: NeutrinoEagle3AttentionConfig? = nil,
        limits: NeutrinoEagle3DraftLimits = Self.defaultLimits,
        tensors: [NeutrinoEagle3TensorEntry] = [],
        payloadOffset: UInt64 = 0
    ) {
        (self.identity, self.shape, self.limits, self.tensors, self.payloadOffset) = (identity, shape, limits, tensors, payloadOffset)
        self.attention = attention ?? NeutrinoEagle3AttentionConfig.scaled(hiddenSize: shape.hiddenSize, numLayers: shape.numLayers)
    }

    public init(
        version: UInt32 = 2, vocabSize: Int, hiddenSize: Int,
        maxDraftTokens: Int = 16, contextCutoff: Int = 32_768, tensors: [NeutrinoEagle3TensorEntry] = []
    ) {
        let modelShape = NeutrinoEagle3ModelShape(vocabSize: vocabSize, hiddenSize: hiddenSize)
        (self.identity, self.shape, self.tensors, self.payloadOffset) = (NeutrinoEagle3Identity(version: version), modelShape, tensors, 0)
        self.attention = NeutrinoEagle3AttentionConfig.scaled(hiddenSize: hiddenSize, numLayers: modelShape.numLayers)
        self.limits = NeutrinoEagle3DraftLimits(maxDraftTokens: maxDraftTokens, contextCutoff: contextCutoff)
    }

    public var version: UInt32 { identity.version }
    public var format: String { identity.format }
    public var arch: String { identity.arch }
    public var vocabSize: Int { shape.vocabSize }
    public var hiddenSize: Int { shape.hiddenSize }
    public var intermediateSize: Int { shape.intermediateSize }
    public var numLayers: Int { shape.numLayers }
    public var shortlistSize: Int? { shape.shortlistSize }
    public var maxDraftTokens: Int { limits.maxDraftTokens }
    public var contextCutoff: Int { limits.contextCutoff }
    public var nf4GroupSize: Int { limits.nf4GroupSize }

    public static let neutrino2Default = NeutrinoEagle3Header(
        identity: defaultIdentity,
        shape: NeutrinoEagle3ModelShape(vocabSize: 201_024, hiddenSize: 2304, intermediateSize: 9216, numLayers: 3, shortlistSize: 32_826),
        attention: NeutrinoEagle3AttentionConfig(),
        limits: defaultLimits
    )
}

struct NeutrinoEagle3WireMetadata: Codable {
    var version: UInt32?
    var format, arch: String?
    var vocabSize, hiddenSize: Int
    var intermediateSize, numLayers, shortlistSize: Int?
    var numAttentionHeads, numKeyValueHeads, headDim: Int?
    var layerWindows, targetLayerIds: [Int]?
    var finalLogitSoftcapping: Float?
    var maxDraftTokens, contextCutoff, nf4GroupSize: Int?
    var tensors: [NeutrinoEagle3TensorEntry]?

    enum CodingKeys: String, CodingKey {
        case version, format, arch, tensors
        case vocabSize = "vocab_size", hiddenSize = "hidden_size", intermediateSize = "intermediate_size"
        case numLayers = "num_hidden_layers", shortlistSize = "shortlist_size"
        case numAttentionHeads = "num_attention_heads", numKeyValueHeads = "num_key_value_heads", headDim = "head_dim"
        case layerWindows = "layer_windows", targetLayerIds = "target_layer_ids"
        case finalLogitSoftcapping = "final_logit_softcapping", maxDraftTokens = "max_draft_tokens"
        case contextCutoff = "context_cutoff", nf4GroupSize = "nf4_group_size"
    }
}

extension NeutrinoEagle3Header {
    public func isDraftActive(contextLength: Int) -> Bool {
        contextLength >= 0 && contextLength <= limits.contextCutoff
    }

    public func effectiveDraftSteps(requested: Int, contextLength: Int) -> Int {
        guard isDraftActive(contextLength: contextLength), requested > 0 else { return 0 }
        return min(requested, limits.maxDraftTokens)
    }

    public func validated(fileSize: UInt64? = nil) throws(NeutrinoEagle3Error) -> NeutrinoEagle3Header {
        try validateIdentityAndLimits()
        try validateShapeAndAttention()
        try validateTensors(fileSize: fileSize)
        return self
    }

    public static func parse(_ data: Data, fileSize: UInt64? = nil) throws(NeutrinoEagle3Error) -> NeutrinoEagle3Header {
        guard data.count >= prefixByteCount else {
            throw .truncatedHeader(actualBytes: data.count, minimumBytes: prefixByteCount)
        }
        let magicSlice = data.prefix(magicByteCount)
        guard magicSlice.elementsEqual(magic.utf8) else {
            throw .invalidMagic(expected: magic, actual: String(decoding: magicSlice, as: UTF8.self))
        }
        let headerLength = UInt64(littleEndian: data.bytes.unsafeLoadUnaligned(fromByteOffset: magicByteCount, as: UInt64.self))
        guard headerLength > 0, headerLength <= maxHeaderBytes else {
            throw .headerLengthOutOfBounds(length: headerLength, limit: maxHeaderBytes)
        }
        let (payloadStart, overflow) = UInt64(prefixByteCount).addingReportingOverflow(headerLength)
        guard !overflow else { throw .headerLengthOutOfBounds(length: headerLength, limit: maxHeaderBytes) }
        guard payloadStart <= UInt64(data.count) else {
            throw .truncatedHeader(actualBytes: data.count, minimumBytes: Int(min(payloadStart, UInt64(Int.max))))
        }
        if let fileSize, payloadStart > fileSize {
            throw .headerLengthOutOfBounds(length: payloadStart, limit: fileSize)
        }
        let jsonStart = data.index(data.startIndex, offsetBy: prefixByteCount)
        let jsonEnd = data.index(jsonStart, offsetBy: Int(headerLength))
        return try parseDirectory(Data(data[jsonStart ..< jsonEnd]), fileSize: fileSize)
    }

    public func encodeHeader() throws(NeutrinoEagle3Error) -> Data {
        let valid = try validated()
        let wire = NeutrinoEagle3WireMetadata(
            version: valid.version, format: valid.format, arch: valid.arch,
            vocabSize: valid.vocabSize, hiddenSize: valid.hiddenSize, intermediateSize: valid.intermediateSize,
            numLayers: valid.numLayers, shortlistSize: valid.shortlistSize,
            numAttentionHeads: valid.attention.numAttentionHeads, numKeyValueHeads: valid.attention.numKeyValueHeads,
            headDim: valid.attention.headDim, layerWindows: valid.attention.layerWindows,
            targetLayerIds: valid.attention.targetLayerIds, finalLogitSoftcapping: valid.attention.finalLogitSoftcapping,
            maxDraftTokens: valid.maxDraftTokens, contextCutoff: valid.contextCutoff,
            nf4GroupSize: valid.nf4GroupSize, tensors: valid.tensors
        )
        let jsonData = try Self.encodeWireMetadata(wire)
        guard !jsonData.isEmpty, UInt64(jsonData.count) <= Self.maxHeaderBytes else {
            throw .headerLengthOutOfBounds(length: UInt64(jsonData.count), limit: Self.maxHeaderBytes)
        }
        var out = Data()
        out.reserveCapacity(Self.prefixByteCount + jsonData.count)
        out.append(contentsOf: Self.magic.utf8)
        let length = UInt64(jsonData.count)
        for shift in stride(from: 0, to: 64, by: 8) { out.append(UInt8(truncatingIfNeeded: length >> shift)) }
        out.append(jsonData)
        return out
    }
}

extension NeutrinoEagle3Header {
    static func parseDirectory(
        _ data: Data, fileSize: UInt64?, publishedOnly: Bool = false
    ) throws(NeutrinoEagle3Error) -> Self {
        let wire = try NeutrinoEagle3WireMetadata.read(data, fileSize: fileSize, publishedOnly: publishedOnly)
        let offset = UInt64(prefixByteCount) + UInt64(data.count)
        return try buildHeader(from: wire, payloadOffset: offset).validated(fileSize: fileSize)
    }

    private static func encodeWireMetadata(_ wire: NeutrinoEagle3WireMetadata) throws(NeutrinoEagle3Error) -> Data {
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            return try encoder.encode(wire)
        } catch {
            throw .malformedMetadata(error.localizedDescription)
        }
    }

    private static func buildHeader(from wire: NeutrinoEagle3WireMetadata, payloadOffset: UInt64) -> NeutrinoEagle3Header {
        let layers = wire.numLayers ?? 3
        let fallback = NeutrinoEagle3AttentionConfig.scaled(hiddenSize: wire.hiddenSize, numLayers: layers)
        let attn = NeutrinoEagle3AttentionConfig(
            numAttentionHeads: wire.numAttentionHeads ?? fallback.numAttentionHeads,
            numKeyValueHeads: wire.numKeyValueHeads ?? fallback.numKeyValueHeads,
            headDim: wire.headDim ?? fallback.headDim,
            layerWindows: wire.layerWindows ?? fallback.layerWindows,
            targetLayerIds: wire.targetLayerIds ?? fallback.targetLayerIds,
            finalLogitSoftcapping: wire.finalLogitSoftcapping ?? fallback.finalLogitSoftcapping
        )
        return NeutrinoEagle3Header(
            identity: NeutrinoEagle3Identity(version: wire.version ?? 2, format: wire.format ?? defaultFormat, arch: wire.arch ?? defaultArch),
            shape: NeutrinoEagle3ModelShape(vocabSize: wire.vocabSize, hiddenSize: wire.hiddenSize, intermediateSize: wire.intermediateSize, numLayers: layers, shortlistSize: wire.shortlistSize),
            attention: attn,
            limits: NeutrinoEagle3DraftLimits(maxDraftTokens: wire.maxDraftTokens ?? 16, contextCutoff: wire.contextCutoff ?? 32_768, nf4GroupSize: wire.nf4GroupSize ?? 128),
            tensors: wire.tensors ?? [],
            payloadOffset: payloadOffset
        )
    }

    private func validateIdentityAndLimits() throws(NeutrinoEagle3Error) {
        guard Self.supportedVersions.contains(identity.version) else { throw .unsupportedVersion(identity.version) }
        guard !identity.format.isEmpty, !identity.arch.isEmpty else { throw .malformedMetadata("format and arch must be non-empty") }
        let maxDraft = NeutrinoEagle3DraftLimits.maxAllowedDraftTokens
        guard limits.maxDraftTokens >= 1, limits.maxDraftTokens <= maxDraft else {
            throw .excessiveDraftTokens(requested: limits.maxDraftTokens, maxAllowed: maxDraft)
        }
        guard limits.contextCutoff >= 1, limits.contextCutoff <= NeutrinoEagle3DraftLimits.maxAllowedContextCutoff else {
            throw .invalidContextCutoff(limits.contextCutoff)
        }
        guard limits.nf4GroupSize >= 16, limits.nf4GroupSize <= 1024, limits.nf4GroupSize.isMultiple(of: 16) else {
            throw .invalidGeometry("nf4_group_size \(limits.nf4GroupSize)")
        }
    }

    private func validateShapeAndAttention() throws(NeutrinoEagle3Error) {
        guard shape.vocabSize >= 1, shape.vocabSize <= 2_000_000 else { throw .invalidGeometry("vocab_size \(shape.vocabSize)") }
        guard shape.hiddenSize >= 2, shape.hiddenSize <= 65_536 else { throw .invalidGeometry("hidden_size \(shape.hiddenSize)") }
        guard shape.intermediateSize >= 1, shape.intermediateSize <= 262_144 else { throw .invalidGeometry("intermediate_size \(shape.intermediateSize)") }
        guard shape.numLayers >= 1, shape.numLayers <= 32 else { throw .invalidGeometry("num_hidden_layers \(shape.numLayers)") }
        if let shortlist = shape.shortlistSize, shortlist < 1 || shortlist > shape.vocabSize {
            throw .invalidGeometry("shortlist_size \(shortlist) outside 1...\(shape.vocabSize)")
        }
        try validateAttentionGeometry()
    }

    private func validateAttentionGeometry() throws(NeutrinoEagle3Error) {
        guard attention.numAttentionHeads >= 1, attention.numKeyValueHeads >= 1,
              attention.numAttentionHeads.isMultiple(of: attention.numKeyValueHeads),
              attention.headDim >= 2, attention.headDim.isMultiple(of: 2)
        else { throw .invalidGeometry("attention \(attention.numAttentionHeads)/\(attention.numKeyValueHeads)x\(attention.headDim)") }
        guard attention.numAttentionHeads <= Int(Int32.max) / attention.headDim,
              attention.targetLayerIds.count <= Int(Int32.max) / shape.hiddenSize else {
            throw .invalidGeometry("attention projection exceeds MLX dimension limit")
        }
        guard attention.finalLogitSoftcapping.isFinite, attention.finalLogitSoftcapping >= 0 else {
            throw .invalidGeometry("final_logit_softcapping \(attention.finalLogitSoftcapping)")
        }
        if !attention.layerWindows.isEmpty {
            guard attention.layerWindows.count == shape.numLayers, attention.layerWindows.allSatisfy({ $0 > 0 }) else {
                throw .invalidGeometry("layer_windows \(attention.layerWindows)")
            }
        }
        for index in 0 ..< attention.targetLayerIds.count {
            let id = attention.targetLayerIds[index]
            if id < 0 || (index > 0 && id <= attention.targetLayerIds[index - 1]) {
                throw .invalidGeometry("target_layer_ids \(attention.targetLayerIds)")
            }
        }
    }

    private func validateTensors(fileSize: UInt64?) throws(NeutrinoEagle3Error) {
        var seen: Set<String> = []
        seen.reserveCapacity(tensors.count)
        for entry in tensors {
            guard !entry.name.isEmpty, seen.insert(entry.name).inserted else {
                throw .malformedMetadata("empty or duplicate tensor name '\(entry.name)'")
            }
            guard !entry.dtype.isEmpty, entry.shape.allSatisfy({ $0 > 0 }) else {
                throw .invalidGeometry("tensor \(entry.name) dtype/shape invalid")
            }
            let (relEnd, ov1) = entry.offset.addingReportingOverflow(entry.nbytes)
            let (absEnd, ov2) = payloadOffset.addingReportingOverflow(relEnd)
            guard !ov1, !ov2 else { throw .tensorOutOfBounds(name: entry.name, end: UInt64.max, limit: fileSize ?? UInt64.max) }
            if let fileSize, absEnd > fileSize { throw .tensorOutOfBounds(name: entry.name, end: absEnd, limit: fileSize) }
        }
    }
}

public struct NeutrinoVerificationResult: Sendable, Equatable {
    public let acceptedCount: Int
    public let emittedTokens: [Int]
    public let draftedCount: Int

    public init(acceptedCount: Int, emittedTokens: [Int], draftedCount: Int) {
        (self.acceptedCount, self.emittedTokens, self.draftedCount) = (acceptedCount, emittedTokens, draftedCount)
    }

    public var rejectedCount: Int { max(0, draftedCount - acceptedCount) }
    public var kvRollbackCount: Int { draftedCount > cachedDraftCount ? draftedCount - cachedDraftCount : 0 }
    public var allAccepted: Bool { acceptedCount == draftedCount }

    package var cachedDraftCount: Int { max(0, emittedTokens.count - 1) }

    package func stopping(after limit: Int, eosTokenID: Int?) -> Self {
        let budget = emittedTokens.prefix(max(0, limit))
        let count = budget.firstIndex { $0 == eosTokenID }.map { $0 + 1 } ?? budget.count
        guard count < emittedTokens.count else { return self }
        return Self(
            acceptedCount: min(acceptedCount, count),
            emittedTokens: Array(budget.prefix(count)),
            draftedCount: draftedCount
        )
    }
}

public enum NeutrinoRejectionSampler: Sendable {
    public static func argMax(_ logits: [Float], position: Int = 0) throws(NeutrinoEagle3Error) -> Int {
        guard !logits.isEmpty else { throw .invalidVerificationInput("empty logits at position \(position)") }
        var (bestIndex, bestValue) = (-1, -Float.infinity)
        for index in 0 ..< logits.count {
            let value = logits[index]
            if value.isNaN || value == .infinity { throw .nonFiniteLogits(position: position) }
            if value > bestValue { (bestValue, bestIndex) = (value, index) }
        }
        guard bestIndex >= 0 else { throw .nonFiniteLogits(position: position) }
        return bestIndex
    }

    public static func probabilities(fromLogits logits: [Float], temperature: Float, position: Int = 0) throws(NeutrinoEagle3Error) -> [Double] {
        guard !logits.isEmpty else { throw .invalidVerificationInput("empty logits at position \(position)") }
        guard temperature.isFinite, temperature > 0 else {
            throw .invalidVerificationInput("temperature \(temperature) must be finite and > 0")
        }
        let maxVal = try maxFiniteLogit(logits, position: position)
        let invTemp = 1.0 / Double(temperature)
        var probs = [Double](repeating: 0, count: logits.count)
        var sum = 0.0
        for index in 0 ..< logits.count where logits[index] != -.infinity {
            let w = Foundation.exp((Double(logits[index]) - Double(maxVal)) * invTemp)
            probs[index] = w
            sum += w
        }
        guard sum.isFinite, sum > 0 else { throw .nonFiniteLogits(position: position) }
        let invSum = 1.0 / sum
        for index in 0 ..< probs.count { probs[index] *= invSum }
        return probs
    }

    public static func sampleIndex(from probabilities: [Double], rng: inout SplitMix64) -> Int {
        let u = uniformUnit(&rng)
        var (cumulative, lastPositive) = (0.0, 0)
        for index in 0 ..< probabilities.count {
            let p = probabilities[index]
            if p.isFinite, p > 0 {
                lastPositive = index
                cumulative += p
                if u < cumulative { return index }
            }
        }
        return lastPositive
    }

    public static func sampleToken(logits: [Float], temperature: Float, rng: inout SplitMix64, position: Int = 0) throws(NeutrinoEagle3Error) -> Int {
        guard temperature.isFinite, temperature >= 0 else {
            throw .invalidVerificationInput("temperature \(temperature) must be finite and >= 0")
        }
        if temperature == 0 { return try argMax(logits, position: position) }
        return sampleIndex(from: try probabilities(fromLogits: logits, temperature: temperature, position: position), rng: &rng)
    }

    public static func verify(
        draftTokens: [Int], draftLogits: [[Float]], targetLogits: [[Float]], temperature: Float = 0, seed: UInt64 = 0
    ) throws(NeutrinoEagle3Error) -> NeutrinoVerificationResult {
        var rng = SplitMix64(seed: seed)
        return try verify(draftTokens: draftTokens, draftLogits: draftLogits, targetLogits: targetLogits, temperature: temperature, rng: &rng)
    }

    public static func verify(
        draftTokens: [Int], draftLogits: [[Float]], targetLogits: [[Float]], temperature: Float, rng: inout SplitMix64
    ) throws(NeutrinoEagle3Error) -> NeutrinoVerificationResult {
        try validateInputs(draftTokens: draftTokens, draftLogits: draftLogits, targetLogits: targetLogits, temperature: temperature)
        if draftTokens.isEmpty {
            let token = try sampleToken(logits: targetLogits[0], temperature: temperature, rng: &rng, position: 0)
            return NeutrinoVerificationResult(acceptedCount: 0, emittedTokens: [token], draftedCount: 0)
        }
        if temperature == 0 { return try verifyGreedy(draftTokens: draftTokens, targetLogits: targetLogits) }
        var (targetProbs, draftProbs) = ([[Double]](), [[Double]]())
        targetProbs.reserveCapacity(targetLogits.count)
        draftProbs.reserveCapacity(draftLogits.count)
        for idx in 0 ..< targetLogits.count {
            targetProbs.append(try probabilities(fromLogits: targetLogits[idx], temperature: temperature, position: idx))
        }
        for idx in 0 ..< draftLogits.count {
            draftProbs.append(try probabilities(fromLogits: draftLogits[idx], temperature: temperature, position: idx))
        }
        return try verifyProbabilities(draftTokens: draftTokens, draftProbs: draftProbs, targetProbs: targetProbs, rng: &rng)
    }

    public static func verifyProbabilities(
        draftTokens: [Int], draftProbs: [[Double]], targetProbs: [[Double]], rng: inout SplitMix64
    ) throws(NeutrinoEagle3Error) -> NeutrinoVerificationResult {
        let vocab = try validateProbabilityInputs(draftTokens: draftTokens, draftProbs: draftProbs, targetProbs: targetProbs)
        var emitted: [Int] = []
        emitted.reserveCapacity(draftTokens.count + 1)
        for step in 0 ..< draftTokens.count {
            let token = draftTokens[step]
            let (p, q) = (targetProbs[step], draftProbs[step])
            guard token >= 0, token < vocab, p.count == vocab, q.count == vocab else {
                throw .invalidVerificationInput("token or probability shape invalid at step \(step)")
            }
            let (px, qx) = (p[token], q[token])
            guard px.isFinite, qx.isFinite, px >= 0, qx >= 0 else { throw .nonFiniteLogits(position: step) }
            if uniformUnit(&rng) < (qx > 0 ? min(1.0, px / qx) : 0.0) {
                emitted.append(token)
            } else {
                emitted.append(sampleResidual(target: p, draft: q, rng: &rng))
                return NeutrinoVerificationResult(acceptedCount: step, emittedTokens: emitted, draftedCount: draftTokens.count)
            }
        }
        emitted.append(sampleIndex(from: targetProbs[draftTokens.count], rng: &rng))
        return NeutrinoVerificationResult(acceptedCount: draftTokens.count, emittedTokens: emitted, draftedCount: draftTokens.count)
    }
}

extension NeutrinoRejectionSampler {
    private static func uniformUnit(_ rng: inout SplitMix64) -> Double {
        Double(rng.next() >> 11) * (1.0 / Double(1 << 53))
    }

    private static func maxFiniteLogit(_ logits: [Float], position: Int) throws(NeutrinoEagle3Error) -> Float {
        var maxVal = -Float.infinity
        for value in logits {
            if value.isNaN || value == .infinity { throw .nonFiniteLogits(position: position) }
            if value > maxVal { maxVal = value }
        }
        guard maxVal.isFinite else { throw .nonFiniteLogits(position: position) }
        return maxVal
    }

    private static func validateProbabilityInputs(draftTokens: [Int], draftProbs: [[Double]], targetProbs: [[Double]]) throws(NeutrinoEagle3Error) -> Int {
        let maxDraft = NeutrinoEagle3DraftLimits.maxAllowedDraftTokens
        guard draftTokens.count <= maxDraft else { throw .excessiveDraftTokens(requested: draftTokens.count, maxAllowed: maxDraft) }
        guard draftProbs.count == draftTokens.count, targetProbs.count == draftTokens.count + 1 else {
            throw .invalidVerificationInput("probability counts mismatch")
        }
        let vocab = targetProbs[0].count
        guard vocab > 0 else { throw .invalidVerificationInput("empty vocabulary") }
        return vocab
    }

    private static func validateInputs(draftTokens: [Int], draftLogits: [[Float]], targetLogits: [[Float]], temperature: Float) throws(NeutrinoEagle3Error) {
        let maxDraft = NeutrinoEagle3DraftLimits.maxAllowedDraftTokens
        guard draftTokens.count <= maxDraft else { throw .excessiveDraftTokens(requested: draftTokens.count, maxAllowed: maxDraft) }
        guard temperature.isFinite, temperature >= 0 else { throw .invalidVerificationInput("temperature \(temperature) invalid") }
        guard draftLogits.count == draftTokens.count, targetLogits.count == draftTokens.count + 1 else {
            throw .invalidVerificationInput("draft/target logit counts mismatch")
        }
        let vocab = targetLogits[0].count
        guard vocab > 0 else { throw .invalidVerificationInput("empty target vocabulary") }
        for row in targetLogits where row.count != vocab { throw .invalidVerificationInput("target logits width mismatch") }
        for row in draftLogits where row.count != vocab { throw .invalidVerificationInput("draft logits width mismatch") }
        for token in draftTokens where token < 0 || token >= vocab { throw .invalidVerificationInput("draft token \(token) out of range") }
    }

    private static func verifyGreedy(draftTokens: [Int], targetLogits: [[Float]]) throws(NeutrinoEagle3Error) -> NeutrinoVerificationResult {
        var emitted: [Int] = []
        emitted.reserveCapacity(draftTokens.count + 1)
        for step in 0 ..< draftTokens.count {
            let targetToken = try argMax(targetLogits[step], position: step)
            emitted.append(targetToken)
            if draftTokens[step] != targetToken {
                return NeutrinoVerificationResult(acceptedCount: step, emittedTokens: emitted, draftedCount: draftTokens.count)
            }
        }
        emitted.append(try argMax(targetLogits[draftTokens.count], position: draftTokens.count))
        return NeutrinoVerificationResult(acceptedCount: draftTokens.count, emittedTokens: emitted, draftedCount: draftTokens.count)
    }

    private static func sampleResidual(target: [Double], draft: [Double], rng: inout SplitMix64) -> Int {
        var residual = [Double](repeating: 0, count: target.count)
        var sum = 0.0
        for index in 0 ..< target.count {
            let diff = target[index] - draft[index]
            if diff.isFinite, diff > 0 {
                residual[index] = diff
                sum += diff
            }
        }
        guard sum > 0 else { return sampleIndex(from: target, rng: &rng) }
        let inv = 1.0 / sum
        for index in 0 ..< residual.count { residual[index] *= inv }
        return sampleIndex(from: residual, rng: &rng)
    }
}
