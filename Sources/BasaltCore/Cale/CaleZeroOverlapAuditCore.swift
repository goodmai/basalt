import CryptoKit
import Foundation

public enum CaleCollisionKind: String, Sendable, Codable, Equatable {
    case exact, ngram
}

public struct CaleCollisionPair: Sendable, Codable, Equatable {
    public let traceIndex: Int
    public let evalIndex: Int
    public let kind: CaleCollisionKind
    public let matchedNgramCount: Int
    public let sampleNgram: String?

    public init(traceIndex: Int, evalIndex: Int, kind: CaleCollisionKind, matchedNgramCount: Int = 0, sampleNgram: String? = nil) {
        (self.traceIndex, self.evalIndex, self.kind) = (traceIndex, evalIndex, kind)
        (self.matchedNgramCount, self.sampleNgram) = (matchedNgramCount, sampleNgram)
    }

    enum CodingKeys: String, CodingKey {
        case traceIndex = "trace_index", evalIndex = "eval_index", kind
        case matchedNgramCount = "matched_ngram_count", sampleNgram = "sample_ngram"
    }
}

public struct CaleOverlapAuditReport: Sendable, Codable, Equatable {
    public let carveTraceCount: Int
    public let evalPromptCount: Int
    public let ngramSize: Int
    public let collisionCount: Int
    public let exactCollisions: Int
    public let ngramCollisions: Int
    public let collidingPairs: [CaleCollisionPair]
    public let isClean: Bool
    public let failureReason: String?
    public let auditDigestSHA256: String

    enum CodingKeys: String, CodingKey {
        case carveTraceCount = "carve_trace_count", evalPromptCount = "eval_prompt_count", ngramSize = "ngram_size"
        case collisionCount = "n_collisions", exactCollisions = "exact_collisions", ngramCollisions = "ngram_collisions"
        case collidingPairs = "colliding_pairs", isClean = "is_clean", failureReason = "failure_reason"
        case auditDigestSHA256 = "audit_digest_sha256"
    }
}

public enum CaleZeroOverlapAuditCore {
    public static let defaultNgramSize = 8
    public static let minimumNgramSize = 3

    public static func normalizeTokens(_ text: String) -> [String] {
        var tokens: [String] = [], current = ""
        for scalar in text.precomposedStringWithCompatibilityMapping.unicodeScalars {
            if scalar.properties.isAlphabetic || scalar.properties.numericType != nil {
                current.append(contentsOf: String(scalar).lowercased())
            } else if scalar.properties.generalCategory == .nonspacingMark, !current.isEmpty {
                current.unicodeScalars.append(scalar)
            } else if !current.isEmpty {
                tokens.append(current)
                current.removeAll(keepingCapacity: true)
            }
        }
        if !current.isEmpty { tokens.append(current) }
        return tokens
    }

    public static func normalizeText(_ text: String) -> String { normalizeTokens(text).joined(separator: " ") }

    public static func promptHashSHA256(_ text: String) -> String {
        var hasher = CaleSHA256Hasher()
        hasher.updateString(normalizeText(text))
        return hasher.finalizeHex()
    }

    public static func audit(carveTraces: [String], evalPrompts: [String], ngramSize: Int = defaultNgramSize) -> CaleOverlapAuditReport {
        if let failure = preflightFailure(carveTraces: carveTraces, evalPrompts: evalPrompts, ngramSize: ngramSize) {
            return makeReport(carveTraces: carveTraces, evalPrompts: evalPrompts, ngramSize: ngramSize, pairs: [], failureReason: failure)
        }
        let traceTokens = carveTraces.map(normalizeTokens)
        if let idx = traceTokens.firstIndex(where: \.isEmpty) {
            return makeReport(carveTraces: carveTraces, evalPrompts: evalPrompts, ngramSize: ngramSize, pairs: [], failureReason: "carveTraces[\(idx)] is empty after normalization")
        }
        let evalTokens = evalPrompts.map(normalizeTokens)
        if let idx = evalTokens.firstIndex(where: \.isEmpty) {
            return makeReport(carveTraces: carveTraces, evalPrompts: evalPrompts, ngramSize: ngramSize, pairs: [], failureReason: "evalPrompts[\(idx)] is empty after normalization")
        }
        let indexes = buildTraceIndexes(traceTokens: traceTokens, ngramSize: ngramSize)
        let pairs = collectCollisions(evalTokens: evalTokens, indexes: indexes, ngramSize: ngramSize)
        return makeReport(carveTraces: carveTraces, evalPrompts: evalPrompts, ngramSize: ngramSize, pairs: pairs, failureReason: nil)
    }
}

private extension CaleZeroOverlapAuditCore {
    struct TraceIndexes { let exactHashes: [String: [Int]]; let ngrams: [String: [Int]] }

    static func preflightFailure(carveTraces: [String], evalPrompts: [String], ngramSize: Int) -> String? {
        if ngramSize < minimumNgramSize { return "ngramSize must be >= \(minimumNgramSize), got \(ngramSize)" }
        if carveTraces.isEmpty { return "carveTraces must not be empty" }
        if evalPrompts.isEmpty { return "evalPrompts must not be empty" }
        return nil
    }

    static func hashNormalizedTokens(_ tokens: [String]) -> String {
        var hasher = CaleSHA256Hasher()
        hasher.updateString(tokens.joined(separator: " "))
        return hasher.finalizeHex()
    }

    static func buildTraceIndexes(traceTokens: [[String]], ngramSize: Int) -> TraceIndexes {
        var exactHashes: [String: [Int]] = [:], ngrams: [String: [Int]] = [:]
        for (traceIdx, tokens) in traceTokens.enumerated() {
            exactHashes[hashNormalizedTokens(tokens), default: []].append(traceIdx)
            guard tokens.count >= ngramSize else { continue }
            var seenInTrace = Set<String>()
            for start in 0 ... (tokens.count - ngramSize) {
                let gram = tokens[start ..< (start + ngramSize)].joined(separator: " ")
                if seenInTrace.insert(gram).inserted { ngrams[gram, default: []].append(traceIdx) }
            }
        }
        return TraceIndexes(exactHashes: exactHashes, ngrams: ngrams)
    }

    static func collectCollisions(evalTokens: [[String]], indexes: TraceIndexes, ngramSize: Int) -> [CaleCollisionPair] {
        var pairs: [CaleCollisionPair] = []
        for (evalIdx, tokens) in evalTokens.enumerated() {
            let exactTraces = Set(indexes.exactHashes[hashNormalizedTokens(tokens)] ?? [])
            for traceIdx in exactTraces.sorted() { pairs.append(CaleCollisionPair(traceIndex: traceIdx, evalIndex: evalIdx, kind: .exact)) }
            if tokens.count >= ngramSize {
                pairs.append(contentsOf: collectNgramPairs(evalIdx: evalIdx, tokens: tokens, exactTraces: exactTraces, indexes: indexes, ngramSize: ngramSize))
            }
        }
        pairs.sort { lhs, rhs in
            if lhs.traceIndex != rhs.traceIndex { return lhs.traceIndex < rhs.traceIndex }
            if lhs.evalIndex != rhs.evalIndex { return lhs.evalIndex < rhs.evalIndex }
            return lhs.kind.rawValue < rhs.kind.rawValue
        }
        return pairs
    }

    static func collectNgramPairs(evalIdx: Int, tokens: [String], exactTraces: Set<Int>, indexes: TraceIndexes, ngramSize: Int) -> [CaleCollisionPair] {
        var seenGrams = Set<String>(), hitCounts: [Int: Int] = [:], firstGram: [Int: String] = [:]
        for start in 0 ... (tokens.count - ngramSize) {
            let gram = tokens[start ..< (start + ngramSize)].joined(separator: " ")
            guard seenGrams.insert(gram).inserted, let traceIndices = indexes.ngrams[gram] else { continue }
            for traceIdx in traceIndices where !exactTraces.contains(traceIdx) {
                hitCounts[traceIdx, default: 0] += 1
                if firstGram[traceIdx] == nil { firstGram[traceIdx] = gram }
            }
        }
        return hitCounts.keys.sorted().map { traceIdx in
            CaleCollisionPair(traceIndex: traceIdx, evalIndex: evalIdx, kind: .ngram, matchedNgramCount: hitCounts[traceIdx] ?? 1, sampleNgram: firstGram[traceIdx])
        }
    }

    static func makeReport(carveTraces: [String], evalPrompts: [String], ngramSize: Int, pairs: [CaleCollisionPair], failureReason: String?) -> CaleOverlapAuditReport {
        let exactCount = pairs.reduce(0) { $0 + ($1.kind == .exact ? 1 : 0) }
        let ngramCount = pairs.count - exactCount
        let isClean = failureReason == nil && pairs.isEmpty
        var hasher = CaleSHA256Hasher()
        hasher.updateString("basalt.cale.zero-overlap-audit.v1")
        hasher.updateInt64(Int64(ngramSize))
        hasher.updateStrings(carveTraces)
        hasher.updateStrings(evalPrompts)
        hasher.updateBool(isClean)
        for count in [pairs.count, exactCount, ngramCount] { hasher.updateInt64(Int64(count)) }
        hasher.updateOptionalString(failureReason)
        hasher.updateUInt64(UInt64(pairs.count))
        for pair in pairs {
            for v in [pair.traceIndex, pair.evalIndex, pair.matchedNgramCount] { hasher.updateInt64(Int64(v)) }
            hasher.updateString(pair.kind.rawValue)
            hasher.updateOptionalString(pair.sampleNgram)
        }
        return CaleOverlapAuditReport(
            carveTraceCount: carveTraces.count, evalPromptCount: evalPrompts.count, ngramSize: ngramSize,
            collisionCount: pairs.count, exactCollisions: exactCount, ngramCollisions: ngramCount,
            collidingPairs: pairs, isClean: isClean, failureReason: failureReason, auditDigestSHA256: hasher.finalizeHex()
        )
    }
}

public struct CaleKitTensorRecord: Sendable, Codable, Equatable {
    public let name: String
    public let layerIndex: Int
    public let byteOffset: UInt64
    public let byteLength: UInt64
    public let l2Norm: Double
    public let maxAbsValue: Double?

    public init(name: String, layerIndex: Int, byteOffset: UInt64, byteLength: UInt64, l2Norm: Double, maxAbsValue: Double? = nil) {
        (self.name, self.layerIndex, self.byteOffset, self.byteLength) = (name, layerIndex, byteOffset, byteLength)
        (self.l2Norm, self.maxAbsValue) = (l2Norm, maxAbsValue)
    }

    enum CodingKeys: String, CodingKey {
        case name, layerIndex = "layer_index", byteOffset = "byte_offset"
        case byteLength = "byte_length", l2Norm = "l2_norm", maxAbsValue = "max_abs_value"
    }
}

public struct CaleKitShardDescriptor: Sendable, Codable, Equatable {
    public let relativePath: String
    public let byteSize: UInt64
    public let sha256: String?
    public let tensors: [CaleKitTensorRecord]

    public init(relativePath: String, byteSize: UInt64, sha256: String? = nil, tensors: [CaleKitTensorRecord]) {
        (self.relativePath, self.byteSize, self.sha256, self.tensors) = (relativePath, byteSize, sha256, tensors)
    }

    enum CodingKeys: String, CodingKey { case relativePath = "relative_path", byteSize = "byte_size", sha256, tensors }
}

public struct Cale32KKitManifest: Sendable, Codable, Equatable {
    public let kitID: String
    public let contextLength: Int
    public let layerCount: Int
    public let workingMemoryOverheadBytes: UInt64
    public let expectedKitSHA256: String?
    public let shards: [CaleKitShardDescriptor]

    public init(
        kitID: String, contextLength: Int = Cale32KKitVerifier.minimumContextLength, layerCount: Int,
        workingMemoryOverheadBytes: UInt64 = 0, expectedKitSHA256: String? = nil, shards: [CaleKitShardDescriptor]
    ) {
        (self.kitID, self.contextLength, self.layerCount) = (kitID, contextLength, layerCount)
        (self.workingMemoryOverheadBytes, self.expectedKitSHA256, self.shards) = (workingMemoryOverheadBytes, expectedKitSHA256, shards)
    }

    enum CodingKeys: String, CodingKey {
        case kitID = "kit_id", contextLength = "context_length", layerCount = "layer_count"
        case workingMemoryOverheadBytes = "working_memory_overhead_bytes", expectedKitSHA256 = "expected_kit_sha256", shards
    }
}

public enum CaleKitViolationKind: String, Sendable, Codable, Equatable {
    case invalidKitMetadata = "invalid_kit_metadata", invalidContextLength = "invalid_context_length"
    case invalidLayerCount = "invalid_layer_count", emptyShards = "empty_shards"
    case unsafeRelativePath = "unsafe_relative_path", duplicateShardPath = "duplicate_shard_path"
    case invalidShardSize = "invalid_shard_size", invalidChecksum = "invalid_checksum"
    case emptyShardTensors = "empty_shard_tensors", duplicateTensorName = "duplicate_tensor_name"
    case tensorLayerOutOfRange = "tensor_layer_out_of_range", invalidTensorOffsetOrLength = "invalid_tensor_offset_or_length"
    case overlappingTensorRange = "overlapping_tensor_range", nonFiniteTensorNorm = "non_finite_tensor_norm"
    case memoryBudgetExceeded = "memory_budget_exceeded"
}

public struct CaleKitVerificationViolation: Sendable, Codable, Equatable {
    public let kind: CaleKitViolationKind
    public let subject: String
    public let detail: String

    public init(kind: CaleKitViolationKind, subject: String, detail: String) { (self.kind, self.subject, self.detail) = (kind, subject, detail) }
}

public struct CaleKitVerificationReport: Sendable, Codable, Equatable {
    public let kitID: String
    public let isValid: Bool
    public let shardCount: Int
    public let tensorCount: Int
    public let layerCount: Int
    public let totalShardBytes: UInt64
    public let requiredMemoryBytes: UInt64
    public let availableMemoryBytes: UInt64
    public let uses64BitOffsets: Bool
    public let violations: [CaleKitVerificationViolation]
    public let manifestDigestSHA256: String

    enum CodingKeys: String, CodingKey {
        case kitID = "kit_id", isValid = "is_valid", shardCount = "shard_count", tensorCount = "tensor_count"
        case layerCount = "layer_count", totalShardBytes = "total_shard_bytes", requiredMemoryBytes = "required_memory_bytes"
        case availableMemoryBytes = "available_memory_bytes", uses64BitOffsets = "uses_64bit_offsets"
        case violations, manifestDigestSHA256 = "manifest_digest_sha256"
    }
}

public enum Cale32KKitVerifier {
    public static let minimumContextLength = 32_768

    public static func isSafeKitRelativePath(_ relativePath: String) -> Bool {
        SessionSecureFileIO.isSafeRelativePath(relativePath)
            && !relativePath.hasPrefix("~")
            && !relativePath.contains("\\")
            && !relativePath.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F })
    }

    public static func verify(manifest: Cale32KKitManifest, availableMemoryBytes: UInt64, maxLayerCount: Int = 256) -> CaleKitVerificationReport {
        var state = KitScanState()
        validateHeader(manifest: manifest, maxLayerCount: maxLayerCount, state: &state)
        scanShards(manifest: manifest, state: &state)
        let requiredBytes = validateMemoryFit(manifest: manifest, state: &state, availableMemoryBytes: availableMemoryBytes)
        let digest = computeManifestDigest(manifest: manifest, availableMemoryBytes: availableMemoryBytes, maxLayerCount: maxLayerCount, violations: state.violations)
        return CaleKitVerificationReport(
            kitID: manifest.kitID, isValid: state.violations.isEmpty, shardCount: manifest.shards.count,
            tensorCount: state.tensorCount, layerCount: manifest.layerCount, totalShardBytes: state.totalShardBytes,
            requiredMemoryBytes: requiredBytes, availableMemoryBytes: availableMemoryBytes,
            uses64BitOffsets: state.uses64BitOffsets, violations: state.violations, manifestDigestSHA256: digest
        )
    }
}

private extension Cale32KKitVerifier {
    struct TensorByteRange { let start: UInt64; let end: UInt64; let name: String }

    struct KitScanState {
        var violations: [CaleKitVerificationViolation] = []
        var seenShardPaths: Set<String> = [], seenTensorNames: Set<String> = []
        var tensorCount = 0, totalShardBytes: UInt64 = 0, shardBytesOverflowed = false, uses64BitOffsets = false
        mutating func add(_ kind: CaleKitViolationKind, _ subject: String, _ detail: String) {
            violations.append(CaleKitVerificationViolation(kind: kind, subject: subject, detail: detail))
        }
    }

    static func isPrintableNonEmpty(_ value: String) -> Bool {
        !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !value.unicodeScalars.contains { $0.value < 0x20 || $0.value == 0x7F }
    }

    static func isValidNonNegativeFinite(_ value: Double) -> Bool { value.isFinite && value >= 0 }

    static func validateHeader(manifest: Cale32KKitManifest, maxLayerCount: Int, state: inout KitScanState) {
        if !isPrintableNonEmpty(manifest.kitID) { state.add(.invalidKitMetadata, "kit_id", "kit_id must be non-empty printable") }
        if manifest.contextLength < minimumContextLength { state.add(.invalidContextLength, "context_length", "context_length \(manifest.contextLength) < \(minimumContextLength)") }
        if maxLayerCount <= 0 || manifest.layerCount <= 0 || manifest.layerCount > maxLayerCount {
            state.add(.invalidLayerCount, "layer_count", "layer_count \(manifest.layerCount) outside 1...\(max(0, maxLayerCount))")
        }
        if let sha = manifest.expectedKitSHA256, !BasaltLockfile.isValidSHA256Hex(sha) {
            state.add(.invalidChecksum, "expected_kit_sha256", "expected_kit_sha256 must be 64 lowercase hex chars")
        }
        if manifest.shards.isEmpty { state.add(.emptyShards, "shards", "32K carving kit requires at least one shard") }
    }

    static func scanShards(manifest: Cale32KKitManifest, state: inout KitScanState) {
        for shard in manifest.shards {
            if !isSafeKitRelativePath(shard.relativePath) { state.add(.unsafeRelativePath, shard.relativePath, "path violates DJ-16 relative containment") }
            else if !state.seenShardPaths.insert(shard.relativePath).inserted { state.add(.duplicateShardPath, shard.relativePath, "duplicate shard relative_path") }
            if shard.byteSize == 0 { state.add(.invalidShardSize, shard.relativePath, "shard byte_size must be > 0") }
            if shard.byteSize > UInt64(UInt32.max) { state.uses64BitOffsets = true }
            let (sum, ov) = state.totalShardBytes.addingReportingOverflow(shard.byteSize)
            if ov { state.shardBytesOverflowed = true; state.totalShardBytes = UInt64.max } else { state.totalShardBytes = sum }
            if let sha = shard.sha256, !BasaltLockfile.isValidSHA256Hex(sha) { state.add(.invalidChecksum, shard.relativePath, "invalid shard sha256") }
            scanShardTensors(shard: shard, layerCount: manifest.layerCount, state: &state)
        }
    }

    static func scanShardTensors(shard: CaleKitShardDescriptor, layerCount: Int, state: inout KitScanState) {
        if shard.tensors.isEmpty { state.add(.emptyShardTensors, shard.relativePath, "shard must declare at least one tensor"); return }
        var ranges: [TensorByteRange] = []
        ranges.reserveCapacity(shard.tensors.count)
        for tensor in shard.tensors {
            state.tensorCount += 1
            if let range = validateTensorRecord(tensor: tensor, shard: shard, layerCount: layerCount, state: &state) { ranges.append(range) }
        }
        validateRangeOverlaps(ranges: ranges, shardPath: shard.relativePath, state: &state)
    }

    static func validateTensorRecord(tensor: CaleKitTensorRecord, shard: CaleKitShardDescriptor, layerCount: Int, state: inout KitScanState) -> TensorByteRange? {
        if !isPrintableNonEmpty(tensor.name) { state.add(.invalidKitMetadata, shard.relativePath, "tensor name must be non-empty printable") }
        else if !state.seenTensorNames.insert(tensor.name).inserted { state.add(.duplicateTensorName, tensor.name, "duplicate tensor name across kit") }
        if tensor.layerIndex < 0 || tensor.layerIndex >= layerCount {
            state.add(.tensorLayerOutOfRange, tensor.name, "layer_index \(tensor.layerIndex) outside 0..<\(max(0, layerCount))")
        }
        let maxAbsOK = tensor.maxAbsValue.map(isValidNonNegativeFinite) ?? true
        if !isValidNonNegativeFinite(tensor.l2Norm) || !maxAbsOK { state.add(.nonFiniteTensorNorm, tensor.name, "tensor norms must be finite and non-negative") }
        let (endOffset, overflow) = tensor.byteOffset.addingReportingOverflow(tensor.byteLength)
        guard tensor.byteLength > 0, !overflow, endOffset <= shard.byteSize else {
            state.add(.invalidTensorOffsetOrLength, tensor.name, "byte range [\(tensor.byteOffset), +\(tensor.byteLength)) exceeds shard size \(shard.byteSize)")
            return nil
        }
        if endOffset > UInt64(UInt32.max) { state.uses64BitOffsets = true }
        return TensorByteRange(start: tensor.byteOffset, end: endOffset, name: tensor.name)
    }

    static func validateRangeOverlaps(ranges: [TensorByteRange], shardPath: String, state: inout KitScanState) {
        let sorted = ranges.sorted { lhs, rhs in
            if lhs.start != rhs.start { return lhs.start < rhs.start }
            if lhs.end != rhs.end { return lhs.end < rhs.end }
            return lhs.name < rhs.name
        }
        guard var active = sorted.first else { return }
        for current in sorted.dropFirst() {
            if current.start < active.end {
                state.add(.overlappingTensorRange, shardPath, "tensors '\(active.name)' and '\(current.name)' overlap")
            }
            if current.end > active.end { active = current }
        }
    }

    static func validateMemoryFit(manifest: Cale32KKitManifest, state: inout KitScanState, availableMemoryBytes: UInt64) -> UInt64 {
        let (required, ov) = state.totalShardBytes.addingReportingOverflow(manifest.workingMemoryOverheadBytes)
        let overflowed = state.shardBytesOverflowed || ov
        let capped = overflowed ? UInt64.max : required
        if availableMemoryBytes == 0 || overflowed || capped > availableMemoryBytes {
            state.add(.memoryBudgetExceeded, manifest.kitID, "required \(capped) bytes exceeds available \(availableMemoryBytes) bytes")
        }
        return capped
    }
}

private extension Cale32KKitVerifier {
    static func computeManifestDigest(manifest: Cale32KKitManifest, availableMemoryBytes: UInt64, maxLayerCount: Int, violations: [CaleKitVerificationViolation]) -> String {
        var hasher = CaleSHA256Hasher()
        hasher.updateString("basalt.cale.kit32k-verify.v1")
        hasher.updateString(manifest.kitID)
        for v in [manifest.contextLength, manifest.layerCount, maxLayerCount] { hasher.updateInt64(Int64(v)) }
        for u in [manifest.workingMemoryOverheadBytes, availableMemoryBytes, UInt64(manifest.shards.count)] { hasher.updateUInt64(u) }
        hasher.updateOptionalString(manifest.expectedKitSHA256)
        for shard in manifest.shards {
            hasher.updateString(shard.relativePath)
            hasher.updateUInt64(shard.byteSize)
            hasher.updateOptionalString(shard.sha256)
            hasher.updateUInt64(UInt64(shard.tensors.count))
            for tensor in shard.tensors {
                hasher.updateString(tensor.name)
                hasher.updateInt64(Int64(tensor.layerIndex))
                for u in [tensor.byteOffset, tensor.byteLength] { hasher.updateUInt64(u) }
                hasher.updateDouble(tensor.l2Norm)
                hasher.updateOptionalDouble(tensor.maxAbsValue)
            }
        }
        hasher.updateUInt64(UInt64(violations.count))
        for v in violations { hasher.updateStrings([v.kind.rawValue, v.subject, v.detail]) }
        return hasher.finalizeHex()
    }
}

private struct CaleSHA256Hasher {
    private var hasher = SHA256()
    mutating func updateUInt64(_ value: UInt64) { var le = value.littleEndian; withUnsafeBytes(of: &le) { hasher.update(bufferPointer: $0) } }
    mutating func updateInt64(_ value: Int64) { updateUInt64(UInt64(bitPattern: value)) }
    mutating func updateBool(_ value: Bool) { updateUInt64(value ? 1 : 0) }
    mutating func updateDouble(_ value: Double) { updateUInt64(value.isNaN ? 0x7FF8_0000_0000_0000 : (value == 0 ? 0 : value.bitPattern)) }
    mutating func updateOptionalString(_ value: String?) { updateBool(value != nil); if let value { updateString(value) } }
    mutating func updateOptionalDouble(_ value: Double?) { updateBool(value != nil); if let value { updateDouble(value) } }
    mutating func updateString(_ value: String) { let data = Data(value.utf8); updateUInt64(UInt64(data.count)); hasher.update(data: data) }
    mutating func updateStrings(_ values: [String]) { updateUInt64(UInt64(values.count)); for value in values { updateString(value) } }
    consuming func finalizeHex() -> String { hasher.finalize().map { ($0 < 16 ? "0" : "") + String($0, radix: 16, uppercase: false) }.joined() }
}
