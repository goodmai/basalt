import BasaltCore
import Foundation

public enum CaleQwen4LayerKind: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case linearAttention = "linear_attention"
    case fullAttention = "full_attention"
    case indexedAttention = "indexed_attention"

    public var isLinearAttention: Bool { self == .linearAttention }
    public var isFullAttention: Bool { self == .fullAttention }
    public var isIndexedAttention: Bool { self == .indexedAttention }
    public var canonicalQwen4LayerType: String { self == .linearAttention ? "linear_attention" : "indexed_attention" }

    public static func parse(_ raw: String) throws(BasaltError) -> CaleQwen4LayerKind {
        guard let kind = CaleQwen4LayerKind(rawValue: raw) else {
            throw .modelConfigurationInvalid(
                path: "cale_qwen4_layer_schedule",
                reason: "unsupported layer type '\(raw)'; expected linear_attention, full_attention, or indexed_attention"
            )
        }
        return kind
    }
}

public struct CaleQwen4LayerEntry: Sendable, Codable, Equatable {
    public let compactIndex: Int
    public let donorIndex: Int
    public let kind: CaleQwen4LayerKind
    public let pleEnabled: Bool

    public init(compactIndex: Int, donorIndex: Int, kind: CaleQwen4LayerKind, pleEnabled: Bool = false) {
        self.compactIndex = compactIndex; self.donorIndex = donorIndex
        self.kind = kind; self.pleEnabled = pleEnabled
    }
}

public struct CaleQwen4LayerSchedule: Sendable, Codable, Equatable {
    public let donorLayerCount: Int
    public let dropLayers: [Int]
    public let survivingDonorIndices: [Int]
    public let layerKinds: [CaleQwen4LayerKind]
    public let pleEnabled: Bool
    public let survivingPLECompactIndices: [Int]

    public var survivingLayerCount: Int { survivingDonorIndices.count }
    public var droppedLayerCount: Int { dropLayers.count }
    public var isPLEStandaloneOff: Bool { !pleEnabled && survivingPLECompactIndices.isEmpty }
    public var canonicalQwen4LayerTypes: [String] { layerKinds.map(\.canonicalQwen4LayerType) }
    public var indexedAttentionCompactIndices: [Int] { compactIndices(of: .indexedAttention) }
    public var fullAttentionCompactIndices: [Int] { compactIndices(of: .fullAttention) }
    public var linearAttentionCompactIndices: [Int] { compactIndices(of: .linearAttention) }

    public var entries: [CaleQwen4LayerEntry] {
        let pleSet = Set(survivingPLECompactIndices)
        return survivingDonorIndices.indices.map { idx in
            CaleQwen4LayerEntry(
                compactIndex: idx, donorIndex: survivingDonorIndices[idx],
                kind: layerKinds[idx], pleEnabled: pleEnabled && pleSet.contains(idx)
            )
        }
    }

    public init(
        donorLayerCount: Int, survivingDonorIndices: [Int], layerKinds: [CaleQwen4LayerKind],
        pleEnabled: Bool = false, survivingPLECompactIndices: [Int] = []
    ) throws(BasaltError) {
        try Self.validateSurvivingIndices(survivingDonorIndices, donorLayerCount: donorLayerCount)
        guard layerKinds.count == survivingDonorIndices.count else {
            throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "layer_types count mismatch")
        }
        try Self.validatePLEIndices(survivingPLECompactIndices, pleEnabled: pleEnabled, survivingCount: survivingDonorIndices.count)
        let survivingSet = Set(survivingDonorIndices)
        var dropped: [Int] = []
        dropped.reserveCapacity(donorLayerCount - survivingDonorIndices.count)
        for donor in 0 ..< donorLayerCount where !survivingSet.contains(donor) { dropped.append(donor) }
        self.donorLayerCount = donorLayerCount; self.dropLayers = dropped
        self.survivingDonorIndices = survivingDonorIndices; self.layerKinds = layerKinds
        self.pleEnabled = pleEnabled; self.survivingPLECompactIndices = survivingPLECompactIndices
    }

    enum CodingKeys: String, CodingKey {
        case donorLayerCount = "donor_layer_count", numHiddenLayers = "num_hidden_layers", dropLayers = "drop_layers"
        case survivingDonorIndices = "surviving_donor_indices", survivingLayers = "surviving_layers"
        case layerTypes = "layer_types", fullAttentionInterval = "full_attention_interval"
        case pleEnabled = "ple_enabled", pleOff = "ple_off"
        case survivingPLECompactIndices = "surviving_ple_compact_indices", donorPLEIndices = "donor_ple_indices"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let resolvedPLE = try Self.decodePLEFlag(from: c)
        let explicitDrop = try c.decodeIfPresent([Int].self, forKey: .dropLayers)
        let explicitSurviving = try c.decodeIfPresent([Int].self, forKey: .survivingDonorIndices)
            ?? c.decodeIfPresent([Int].self, forKey: .survivingLayers)
        let rawTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes)
        let parsedKinds = try rawTypes.map(Self.parseLayerKinds)
        let donorCount = try Self.decodeDonorLayerCount(
            from: c, explicitSurviving: explicitSurviving, explicitDrop: explicitDrop, parsedKinds: parsedKinds
        )
        let surviving = try Self.decodeSurvivingIndices(donorCount: donorCount, explicitSurviving: explicitSurviving, explicitDrop: explicitDrop)
        let interval = try c.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        let kinds = try Self.decodeLayerKinds(parsedKinds: parsedKinds, donorCount: donorCount, surviving: surviving, interval: interval)
        let pleIndices = try Self.decodePLEIndices(from: c, pleEnabled: resolvedPLE, donorCount: donorCount, surviving: surviving)
        try self.init(
            donorLayerCount: donorCount, survivingDonorIndices: surviving,
            layerKinds: kinds, pleEnabled: resolvedPLE, survivingPLECompactIndices: pleIndices
        )
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(donorLayerCount, forKey: .donorLayerCount); try c.encode(dropLayers, forKey: .dropLayers)
        try c.encode(survivingDonorIndices, forKey: .survivingDonorIndices)
        try c.encode(layerKinds.map(\.rawValue), forKey: .layerTypes)
        try c.encode(pleEnabled, forKey: .pleEnabled); try c.encode(survivingPLECompactIndices, forKey: .survivingPLECompactIndices)
    }
}

extension CaleQwen4LayerSchedule {
    public static func decode(from data: Data, path: String = "cale_qwen4_layer_schedule") throws(BasaltError) -> CaleQwen4LayerSchedule {
        do { return try JSONDecoder().decode(CaleQwen4LayerSchedule.self, from: data) }
        catch let error as BasaltError { throw error }
        catch { throw .modelConfigurationInvalid(path: path, reason: "invalid CALE Qwen4 schedule JSON: \(error.localizedDescription)") }
    }

    public static func resolve(
        donorLayerTypes: [CaleQwen4LayerKind], dropLayers: [Int],
        pleEnabled: Bool = false, donorPLEIndices: [Int] = []
    ) throws(BasaltError) -> CaleQwen4LayerSchedule {
        guard !donorLayerTypes.isEmpty else {
            throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "donor layer_types must not be empty")
        }
        let dropSet = try validateDropLayers(dropLayers, donorLayerCount: donorLayerTypes.count)
        var surviving: [Int] = []
        var kinds: [CaleQwen4LayerKind] = []
        for donor in 0 ..< donorLayerTypes.count where !dropSet.contains(donor) {
            surviving.append(donor)
            kinds.append(donorLayerTypes[donor])
        }
        let mappedPLE = try mapDonorPLEIndices(donorPLEIndices, pleEnabled: pleEnabled, donorCount: donorLayerTypes.count, surviving: surviving)
        return try CaleQwen4LayerSchedule(
            donorLayerCount: donorLayerTypes.count, survivingDonorIndices: surviving,
            layerKinds: kinds, pleEnabled: pleEnabled, survivingPLECompactIndices: mappedPLE
        )
    }

    public static func resolve(
        donorLayerTypeNames: [String], dropLayers: [Int],
        pleEnabled: Bool = false, donorPLEIndices: [Int] = []
    ) throws(BasaltError) -> CaleQwen4LayerSchedule {
        let kinds = try parseLayerKinds(donorLayerTypeNames)
        return try resolve(donorLayerTypes: kinds, dropLayers: dropLayers, pleEnabled: pleEnabled, donorPLEIndices: donorPLEIndices)
    }

    public static func resolve(
        donorLayerCount: Int, fullAttentionInterval: Int = 4, dropLayers: [Int],
        attentionKind: CaleQwen4LayerKind = .indexedAttention, pleEnabled: Bool = false
    ) throws(BasaltError) -> CaleQwen4LayerSchedule {
        guard (1 ... CaleCheckpointManifestCore.maxLayerCount).contains(donorLayerCount), fullAttentionInterval > 0, attentionKind != .linearAttention else {
            throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "invalid donorLayerCount, interval, or attentionKind")
        }
        let donorKinds: [CaleQwen4LayerKind] = (0 ..< donorLayerCount).map {
            ($0 + 1).isMultiple(of: fullAttentionInterval) ? attentionKind : .linearAttention
        }
        return try resolve(donorLayerTypes: donorKinds, dropLayers: dropLayers, pleEnabled: pleEnabled)
    }

    public static func resolve(
        configuration: Qwen4Configuration, dropLayers: [Int],
        pleEnabled: Bool = false, donorPLEIndices: [Int] = []
    ) throws(BasaltError) -> CaleQwen4LayerSchedule {
        let valid = try configuration.validated()
        return try resolve(donorLayerTypeNames: valid.layerTypes, dropLayers: dropLayers, pleEnabled: pleEnabled, donorPLEIndices: donorPLEIndices)
    }

    public static func resolve(
        configuration: Qwen4ExpConfiguration, dropLayers: [Int], pleEnabled: Bool? = nil
    ) throws(BasaltError) -> CaleQwen4LayerSchedule {
        let valid = try configuration.validated()
        let effectivePLE = pleEnabled ?? (valid.pleMode != .none)
        let donorPLE: [Int] = switch valid.pleMode {
        case .engramMultiHead: valid.engramPLELayerIndices
        case .legacySharded: [valid.pleLayerIdx]
        case .none: []
        }
        return try resolve(
            donorLayerTypeNames: valid.base.layerTypes, dropLayers: dropLayers,
            pleEnabled: effectivePLE, donorPLEIndices: effectivePLE ? donorPLE : []
        )
    }
}

extension CaleQwen4LayerSchedule {
    public func donorIndex(forCompactLayer compactIndex: Int) throws(BasaltError) -> Int {
        guard compactIndex >= 0, compactIndex < survivingDonorIndices.count else {
            throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "compact index \(compactIndex) out of bounds")
        }
        return survivingDonorIndices[compactIndex]
    }

    public func compactIndex(forDonorLayer donorIndex: Int) throws(BasaltError) -> Int? {
        guard donorIndex >= 0, donorIndex < donorLayerCount else {
            throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "donor index \(donorIndex) out of bounds")
        }
        return Self.binarySearch(donorIndex, in: survivingDonorIndices)
    }

    public func isDropped(donorLayer donorIndex: Int) throws(BasaltError) -> Bool {
        try compactIndex(forDonorLayer: donorIndex) == nil
    }

    public func layerKind(atCompactLayer compactIndex: Int) throws(BasaltError) -> CaleQwen4LayerKind {
        _ = try donorIndex(forCompactLayer: compactIndex)
        return layerKinds[compactIndex]
    }

    public func layerKind(atDonorLayer donorIndex: Int) throws(BasaltError) -> CaleQwen4LayerKind? {
        guard let compact = try compactIndex(forDonorLayer: donorIndex) else { return nil }
        return layerKinds[compact]
    }

    public func hasPLE(atCompactLayer compactIndex: Int) throws(BasaltError) -> Bool {
        _ = try donorIndex(forCompactLayer: compactIndex)
        return pleEnabled && survivingPLECompactIndices.contains(compactIndex)
    }

    public func remapTensorKey(_ key: String) throws(BasaltError) -> String? {
        if !pleEnabled, isPLEKey(key) { return nil }
        let markerRange: Range<String.Index>? = key.range(of: ".layers.")
            ?? (key.hasPrefix("layers.") ? key.startIndex ..< key.index(key.startIndex, offsetBy: 7) : nil)
        guard let markerRange else { return key }
        let afterMarker = markerRange.upperBound
        guard let dotAfter = key[afterMarker...].firstIndex(of: "."),
              let donorIdx = Int(key[afterMarker ..< dotAfter]) else { return key }
        guard let compactIdx = try compactIndex(forDonorLayer: donorIdx) else { return nil }
        return String(key[..<afterMarker]) + "\(compactIdx)" + String(key[dotAfter...])
    }

    public func applying(to configuration: Qwen4Configuration) throws(BasaltError) -> Qwen4Configuration {
        var copy = try configuration.validated()
        guard copy.numHiddenLayers == donorLayerCount else {
            throw .modelConfigurationInvalid(path: copy.modelType, reason: "num_hidden_layers disagrees with donorLayerCount")
        }
        copy.numHiddenLayers = survivingLayerCount
        copy.layerTypes = canonicalQwen4LayerTypes
        return try copy.validated()
    }

    public func applying(to configuration: Qwen4ExpConfiguration) throws(BasaltError) -> Qwen4ExpConfiguration {
        var copy = try configuration.validated()
        copy.base = try applying(to: copy.base)
        var remappedMLPOnly: [Int] = []
        for donor in copy.mlpOnlyLayers {
            if let compact = try compactIndex(forDonorLayer: donor) { remappedMLPOnly.append(compact) }
        }
        copy.mlpOnlyLayers = remappedMLPOnly
        if !pleEnabled {
            copy.pleLayerIds = []; copy.pleVocabSize = 0; copy.ngramVocabSizeBase = nil; copy.pleLayerIdx = 0
        } else if copy.pleMode == .engramMultiHead {
            copy.pleLayerIds = survivingPLECompactIndices.map { $0 + 1 }
            copy.pleLayerIdx = survivingPLECompactIndices.first ?? 0
        } else if copy.pleMode == .legacySharded {
            copy.pleLayerIdx = survivingPLECompactIndices.first ?? 0
        }
        return try copy.validated()
    }

    private func compactIndices(of target: CaleQwen4LayerKind) -> [Int] {
        layerKinds.enumerated().compactMap { $0.element == target ? $0.offset : nil }
    }

    private func isPLEKey(_ key: String) -> Bool {
        ModelFitAnalyzer.isSSDResidentPLEKey(key) || key.contains(".ple.") || key.hasPrefix("ple.")
    }
}

extension CaleQwen4LayerSchedule {
    private static func parseLayerKinds(_ rawNames: [String]) throws(BasaltError) -> [CaleQwen4LayerKind] {
        var kinds: [CaleQwen4LayerKind] = []
        kinds.reserveCapacity(rawNames.count)
        for name in rawNames { kinds.append(try CaleQwen4LayerKind.parse(name)) }
        return kinds
    }

    private static func validateSurvivingIndices(_ indices: [Int], donorLayerCount: Int) throws(BasaltError) {
        guard (1 ... CaleCheckpointManifestCore.maxLayerCount).contains(donorLayerCount),
              !indices.isEmpty, indices.count <= donorLayerCount else {
            throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "invalid donor or surviving layer count")
        }
        var previous = -1
        for idx in indices {
            guard idx >= 0, idx < donorLayerCount, idx > previous else {
                throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "surviving indices must be strictly monotonic")
            }
            previous = idx
        }
    }

    private static func validateDropLayers(_ dropLayers: [Int], donorLayerCount: Int) throws(BasaltError) -> Set<Int> {
        guard (1 ... CaleCheckpointManifestCore.maxLayerCount).contains(donorLayerCount) else {
            throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "donor layer count out of range")
        }
        var seen: Set<Int> = []
        for idx in dropLayers {
            guard idx >= 0, idx < donorLayerCount, seen.insert(idx).inserted else {
                throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "invalid or duplicate drop_layers index \(idx)")
            }
        }
        guard seen.count < donorLayerCount else {
            throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "drop_layers cannot drop all layers")
        }
        return seen
    }

    private static func validatePLEIndices(_ indices: [Int], pleEnabled: Bool, survivingCount: Int) throws(BasaltError) {
        if !pleEnabled {
            guard indices.isEmpty else {
                throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "PLE=OFF schedule must have no PLE indices")
            }
            return
        }
        var previous = -1
        for idx in indices {
            guard idx >= 0, idx < survivingCount, idx > previous else {
                throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "invalid PLE compact index \(idx)")
            }
            previous = idx
        }
    }

    private static func mapDonorPLEIndices(
        _ donorPLEIndices: [Int], pleEnabled: Bool, donorCount: Int, surviving: [Int]
    ) throws(BasaltError) -> [Int] {
        guard pleEnabled else { return [] }
        var seen: Set<Int> = []
        var mapped: [Int] = []
        for donor in donorPLEIndices {
            guard donor >= 0, donor < donorCount, seen.insert(donor).inserted else {
                throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "invalid or duplicate donor PLE index \(donor)")
            }
            guard let compact = binarySearch(donor, in: surviving) else {
                throw .modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "PLE enabled on dropped donor layer \(donor)")
            }
            mapped.append(compact)
        }
        return mapped.sorted()
    }

    private static func binarySearch(_ target: Int, in sorted: [Int]) -> Int? {
        var low = 0
        var high = sorted.count - 1
        while low <= high {
            let mid = low + (high - low) / 2
            if sorted[mid] == target { return mid }
            if sorted[mid] < target { low = mid + 1 } else { high = mid - 1 }
        }
        return nil
    }
}

extension CaleQwen4LayerSchedule {
    private static func decodePLEFlag(from c: KeyedDecodingContainer<CodingKeys>) throws -> Bool {
        let enabled = try c.decodeIfPresent(Bool.self, forKey: .pleEnabled)
        let off = try c.decodeIfPresent(Bool.self, forKey: .pleOff)
        if let enabled, let off, enabled == off {
            throw DecodingError.dataCorruptedError(forKey: .pleOff, in: c, debugDescription: "contradictory ple_enabled and ple_off")
        }
        return enabled ?? off.map { !$0 } ?? false
    }

    private static func decodeDonorLayerCount(
        from c: KeyedDecodingContainer<CodingKeys>, explicitSurviving: [Int]?,
        explicitDrop: [Int]?, parsedKinds: [CaleQwen4LayerKind]?
    ) throws -> Int {
        if let explicit = try c.decodeIfPresent(Int.self, forKey: .donorLayerCount) { return explicit }
        if let numHidden = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) { return numHidden }
        if let explicitSurviving, let explicitDrop { return explicitSurviving.count + explicitDrop.count }
        if let parsedKinds { return parsedKinds.count }
        let context = DecodingError.Context(codingPath: c.codingPath, debugDescription: "missing donor_layer_count")
        throw DecodingError.keyNotFound(CodingKeys.donorLayerCount, context)
    }

    private static func decodeSurvivingIndices(
        donorCount: Int, explicitSurviving: [Int]?, explicitDrop: [Int]?
    ) throws -> [Int] {
        if let explicitSurviving {
            try validateSurvivingIndices(explicitSurviving, donorLayerCount: donorCount)
            if let explicitDrop {
                let dropSet = try validateDropLayers(explicitDrop, donorLayerCount: donorCount)
                guard (0 ..< donorCount).filter({ !dropSet.contains($0) }) == explicitSurviving else {
                    throw BasaltError.modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "surviving indices disagree with drop_layers")
                }
            }
            return explicitSurviving
        }
        let dropSet = try validateDropLayers(explicitDrop ?? [], donorLayerCount: donorCount)
        return (0 ..< donorCount).filter { !dropSet.contains($0) }
    }

    private static func decodeLayerKinds(
        parsedKinds: [CaleQwen4LayerKind]?, donorCount: Int, surviving: [Int], interval: Int
    ) throws -> [CaleQwen4LayerKind] {
        if let parsedKinds {
            if parsedKinds.count == surviving.count { return parsedKinds }
            if parsedKinds.count == donorCount { return surviving.map { parsedKinds[$0] } }
            throw BasaltError.modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "layer_types count mismatch")
        }
        guard interval > 0 else {
            throw BasaltError.modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "full_attention_interval must be positive")
        }
        return surviving.map { ($0 + 1).isMultiple(of: interval) ? .indexedAttention : .linearAttention }
    }

    private static func decodePLEIndices(
        from c: KeyedDecodingContainer<CodingKeys>, pleEnabled: Bool, donorCount: Int, surviving: [Int]
    ) throws -> [Int] {
        let compact = try c.decodeIfPresent([Int].self, forKey: .survivingPLECompactIndices)
        let donor = try c.decodeIfPresent([Int].self, forKey: .donorPLEIndices)
        if !pleEnabled {
            guard compact?.isEmpty ?? true, donor?.isEmpty ?? true else {
                throw BasaltError.modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "PLE=OFF forbids PLE indices")
            }
            return []
        }
        if let compact, let donor {
            let mapped = try mapDonorPLEIndices(donor, pleEnabled: true, donorCount: donorCount, surviving: surviving)
            guard mapped == compact else {
                throw BasaltError.modelConfigurationInvalid(path: "cale_qwen4_layer_schedule", reason: "PLE compact/donor indices disagree")
            }
            return compact
        }
        if let compact { return compact }
        if let donor { return try mapDonorPLEIndices(donor, pleEnabled: true, donorCount: donorCount, surviving: surviving) }
        return []
    }
}
