import BasaltEnvs
import Foundation

public enum DraughtsBoardVariant: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case draughts100, checkers

    public var squareCount: Int { self == .draughts100 ? 50 : 32 }
    public var maxPieces: Int { self == .draughts100 ? 40 : 24 }

    public static func parse(_ raw: String) -> DraughtsBoardVariant? {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "draughts100", "international", "draughts": .draughts100
        case "checkers", "english", "draughts64": .checkers
        default: nil
        }
    }
}

public enum DraughtsCorpusTier: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case d1MasterPDN = "D1"
    case d2Teacher = "D2"
    case d3MultiCaptureHardTail = "D3"
    case d4EndgameBitbase = "D4"
    case d5PlayStrategyReplay = "D5"

    public static func parse(_ raw: String) -> DraughtsCorpusTier? {
        DraughtsCorpusTier(rawValue: raw.trimmingCharacters(in: .whitespacesAndNewlines).uppercased())
    }
}

public enum DraughtsCorpusError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidJSONL(line: Int, detail: String)
    case inputTooLarge(bytes: Int, limit: Int)
    case tooManyRecords(count: Int, limit: Int)
    case invalidRecord(id: String, detail: String)
    case invalidConfig(String)
    case invalidPDN(String)

    public var description: String {
        switch self {
        case .invalidJSONL(let line, let detail): "Invalid corpus JSONL at line \(line): \(detail)"
        case .inputTooLarge(let bytes, let limit): "Corpus input size \(bytes) exceeds limit \(limit)"
        case .tooManyRecords(let count, let limit): "Corpus record count \(count) exceeds limit \(limit)"
        case .invalidRecord(let id, let detail): "Invalid corpus record '\(id)': \(detail)"
        case .invalidConfig(let detail): "Invalid corpus config: \(detail)"
        case .invalidPDN(let detail): "Invalid draughts PDN: \(detail)"
        }
    }
}

public struct DraughtsTacticalAnalysis: Sendable, Codable, Equatable {
    public let zobristKey: UInt64
    public let pieceCount: Int
    public let hasCapture: Bool
    public let hasTacticalMove: Bool
    public let isQuiet: Bool
    public let isMultiCapture: Bool
    public let maxCaptureCount: Int

    public init(zobristKey: UInt64, pieceCount: Int, hasCapture: Bool, hasTacticalMove: Bool, isMultiCapture: Bool, maxCaptureCount: Int) {
        self.zobristKey = zobristKey; self.pieceCount = pieceCount; self.hasCapture = hasCapture
        self.hasTacticalMove = hasTacticalMove; self.isQuiet = !hasCapture && !hasTacticalMove
        self.isMultiCapture = isMultiCapture; self.maxCaptureCount = maxCaptureCount
    }
}

public struct DraughtsCorpusAnnotations: Sendable, Equatable {
    public let teacherCP: Float?
    public let wdl: SolverReplayWDL?
    public let policy: [String: Float]?
    public let sourceGameId: String?

    public init(teacherCP: Float? = nil, wdl: SolverReplayWDL? = nil, policy: [String: Float]? = nil, sourceGameId: String? = nil) {
        self.teacherCP = teacherCP; self.wdl = wdl; self.policy = policy; self.sourceGameId = sourceGameId
    }
}

public struct DraughtsCorpusRecordInput: Sendable, Equatable {
    public let id: String
    public let tier: DraughtsCorpusTier
    public let variant: DraughtsBoardVariant
    public let pdn: String
    public let ply: Int
    public let annotations: DraughtsCorpusAnnotations

    public init(
        id: String, tier: DraughtsCorpusTier, variant: DraughtsBoardVariant,
        pdn: String, ply: Int, annotations: DraughtsCorpusAnnotations = DraughtsCorpusAnnotations()
    ) {
        self.id = id; self.tier = tier; self.variant = variant
        self.pdn = pdn; self.ply = ply; self.annotations = annotations
    }
}

public struct DraughtsCorpusRecord: Sendable, Codable, Equatable {
    public let id: String
    public let tier: DraughtsCorpusTier
    public let variant: DraughtsBoardVariant
    public let pdn: String
    public let ply: Int
    public let zobristKey: UInt64
    public let pieceCount: Int
    public let isQuiet: Bool
    public let isMultiCapture: Bool
    public let maxCaptureCount: Int
    public let teacherCP: Float?
    public let wdl: SolverReplayWDL?
    public let policy: [String: Float]?
    public let sourceGameId: String?

    enum CodingKeys: String, CodingKey {
        case id, tier, variant, pdn, ply, wdl, policy
        case zobristKey = "zobrist_key"; case pieceCount = "piece_count"; case isQuiet = "is_quiet"
        case isMultiCapture = "is_multi_capture"; case maxCaptureCount = "max_capture_count"
        case teacherCP = "teacher_cp"; case sourceGameId = "source_game_id"
    }

    init(input: DraughtsCorpusRecordInput, analysis: DraughtsTacticalAnalysis) {
        self.id = input.id; self.tier = input.tier; self.variant = input.variant
        self.pdn = input.pdn; self.ply = input.ply; self.zobristKey = analysis.zobristKey
        self.pieceCount = analysis.pieceCount; self.isQuiet = analysis.isQuiet
        self.isMultiCapture = analysis.isMultiCapture; self.maxCaptureCount = analysis.maxCaptureCount
        self.teacherCP = input.annotations.teacherCP; self.wdl = input.annotations.wdl
        self.policy = input.annotations.policy; self.sourceGameId = input.annotations.sourceGameId
    }

    public func withTier(_ newTier: DraughtsCorpusTier) -> DraughtsCorpusRecord {
        let input = DraughtsCorpusRecordInput(
            id: id, tier: newTier, variant: variant, pdn: pdn, ply: ply,
            annotations: DraughtsCorpusAnnotations(
                teacherCP: teacherCP, wdl: wdl, policy: policy, sourceGameId: sourceGameId
            )
        )
        let analysis = DraughtsTacticalAnalysis(
            zobristKey: zobristKey, pieceCount: pieceCount, hasCapture: maxCaptureCount > 0,
            hasTacticalMove: !isQuiet, isMultiCapture: isMultiCapture, maxCaptureCount: maxCaptureCount
        )
        return DraughtsCorpusRecord(input: input, analysis: analysis)
    }
}

public enum DraughtsCorpusFilterMode: String, Sendable, Codable, Equatable {
    case all, quietOnly, tacticalOnly, multiCaptureOnly
}

public struct DraughtsCorpusBalanceConfig: Sendable, Codable, Equatable {
    public let bucketWidthPlies: Int
    public let maxPerBucket: Int
    public let quietFractionCap: Double?
    public let requireQuietOnly: Bool
    public let requireTacticalOnly: Bool
    public let requireMultiCaptureOnly: Bool
    public let seed: UInt64

    public init(
        bucketWidthPlies: Int = 10,
        maxPerBucket: Int = 500,
        quietFractionCap: Double? = nil,
        mode: DraughtsCorpusFilterMode = .all,
        seed: UInt64 = 2026
    ) {
        self.bucketWidthPlies = bucketWidthPlies
        self.maxPerBucket = maxPerBucket
        self.quietFractionCap = quietFractionCap
        self.requireQuietOnly = mode == .quietOnly
        self.requireTacticalOnly = mode == .tacticalOnly
        self.requireMultiCaptureOnly = mode == .multiCaptureOnly
        self.seed = seed
    }

    public func validate() throws(DraughtsCorpusError) {
        guard bucketWidthPlies >= 1, bucketWidthPlies <= 500 else {
            throw .invalidConfig("bucketWidthPlies must be between 1 and 500")
        }
        guard maxPerBucket >= 1 else {
            throw .invalidConfig("maxPerBucket must be at least 1")
        }
        if let cap = quietFractionCap {
            guard cap.isFinite, cap >= 0.0, cap <= 1.0 else {
                throw .invalidConfig("quietFractionCap must be finite within 0...1")
            }
        }
        let activeModes = [requireQuietOnly, requireTacticalOnly, requireMultiCaptureOnly].filter { $0 }.count
        guard activeModes <= 1 else {
            throw .invalidConfig("Only one of quietOnly, tacticalOnly, or multiCaptureOnly may be enabled")
        }
    }
}

public struct DraughtsCorpusStats: Sendable, Codable, Equatable {
    public let totalInput: Int
    public let afterValidation: Int
    public let afterDedup: Int
    public let afterFilter: Int
    public let outputCount: Int
    public let tierCounts: [String: Int]
    public let plyBucketCounts: [String: Int]
    public let quietCount: Int
    public let tacticalCount: Int
    public let multiCaptureCount: Int

    enum CodingKeys: String, CodingKey {
        case totalInput = "total_input"; case afterValidation = "after_validation"
        case afterDedup = "after_dedup"; case afterFilter = "after_filter"; case outputCount = "output_count"
        case tierCounts = "tier_counts"; case plyBucketCounts = "ply_bucket_counts"
        case quietCount = "quiet_count"; case tacticalCount = "tactical_count"; case multiCaptureCount = "multi_capture_count"
    }
}

public struct DraughtsCorpusBatchResult: Sendable, Codable, Equatable {
    public let records: [DraughtsCorpusRecord]
    public let stats: DraughtsCorpusStats
}

public enum DraughtsCorpusPipeline: Sendable {
    public static let defaultMaxBytes = 64 * 1024 * 1024
    public static let defaultMaxRecords = 500_000
    public static let maxPly = 500
    public static let maxPolicyEntries = 256
    public static let maxTeacherCP: Float = 30_000
    private static let draughts100DomainTag: UInt64 = 0xD100_0000_0000_0001
    private static let checkersDomainTag: UInt64 = 0xD064_0000_0000_0002
    private static let maxCaptureSearchNodes = 256
    private static let maxCaptureSearchDepth = 20

    public static func zobristKey(for position: Draughts100) -> UInt64 {
        mix64(DraughtsPositionHash.repetitionHash(draughts100: position) ^ draughts100DomainTag)
    }

    public static func zobristKey(for position: Checkers) -> UInt64 {
        mix64(DraughtsPositionHash.repetitionHash(checkers: position) ^ checkersDomainTag)
    }

    public static func zobristKey(variant: DraughtsBoardVariant, pdn: String) throws(DraughtsCorpusError) -> UInt64 {
        try analyze(variant: variant, pdn: pdn).zobristKey
    }

    public static func analyze(_ position: Draughts100) -> DraughtsTacticalAnalysis {
        let count = position.ownMen.nonzeroBitCount + position.ownKings.nonzeroBitCount
            + (position.opponentMen & ~position.capturedMask).nonzeroBitCount
            + (position.opponentKings & ~position.capturedMask).nonzeroBitCount
        return analyzeBoard(position, zobristKey: zobristKey(for: position), pieceCount: count)
    }

    public static func analyze(_ position: Checkers) -> DraughtsTacticalAnalysis {
        let count = position.ownMen.nonzeroBitCount + position.ownKings.nonzeroBitCount
            + position.opponentMen.nonzeroBitCount + position.opponentKings.nonzeroBitCount
        return analyzeBoard(position, zobristKey: zobristKey(for: position), pieceCount: count)
    }

    public static func analyze(variant: DraughtsBoardVariant, pdn: String) throws(DraughtsCorpusError) -> DraughtsTacticalAnalysis {
        switch variant {
        case .draughts100:
            guard let position = try? Draughts100(pdn: pdn) else {
                throw .invalidPDN("Cannot parse draughts100 PDN '\(pdn)'")
            }
            return analyze(position)
        case .checkers:
            guard let position = try? Checkers(pdn: pdn) else {
                throw .invalidPDN("Cannot parse checkers PDN '\(pdn)'")
            }
            return analyze(position)
        }
    }

    public static func makeRecord(_ input: DraughtsCorpusRecordInput) throws(DraughtsCorpusError) -> DraughtsCorpusRecord {
        let analysis = try analyze(variant: input.variant, pdn: input.pdn)
        let record = DraughtsCorpusRecord(input: input, analysis: analysis)
        try validate(record)
        return record
    }
}

extension DraughtsCorpusPipeline {
    public static func validate(_ record: DraughtsCorpusRecord) throws(DraughtsCorpusError) {
        let trimmedId = record.id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedId.isEmpty, record.id.count <= 128 else {
            throw .invalidRecord(id: record.id, detail: "id must be 1...128 characters")
        }
        guard record.ply >= 0, record.ply <= maxPly else {
            throw .invalidRecord(id: record.id, detail: "ply \(record.ply) out of bounds 0...\(maxPly)")
        }
        let analysis = try analyze(variant: record.variant, pdn: record.pdn)
        guard analysis.pieceCount > 0, analysis.pieceCount <= record.variant.maxPieces else {
            throw .invalidRecord(id: record.id, detail: "pieceCount \(analysis.pieceCount) out of range")
        }
        try verifyDerivedFields(record: record, analysis: analysis)
        try validateAnnotations(record)
    }

    private static func verifyDerivedFields(
        record: DraughtsCorpusRecord,
        analysis: DraughtsTacticalAnalysis
    ) throws(DraughtsCorpusError) {
        guard record.zobristKey == analysis.zobristKey, record.pieceCount == analysis.pieceCount else {
            throw .invalidRecord(id: record.id, detail: "zobrist_key or piece_count mismatch for PDN state")
        }
        guard record.isQuiet == analysis.isQuiet,
              record.isMultiCapture == analysis.isMultiCapture,
              record.maxCaptureCount == analysis.maxCaptureCount else {
            throw .invalidRecord(id: record.id, detail: "tactical flags mismatch for PDN state")
        }
        guard record.maxCaptureCount >= 0, record.maxCaptureCount <= record.variant.maxPieces / 2 else {
            throw .invalidRecord(id: record.id, detail: "max_capture_count out of range")
        }
        if record.tier == .d3MultiCaptureHardTail, !(analysis.isMultiCapture && record.isMultiCapture) {
            throw .invalidRecord(id: record.id, detail: "D3 hard-tail record must be a multi-capture position")
        }
    }

    public static func deduplicate(_ records: [DraughtsCorpusRecord]) -> [DraughtsCorpusRecord] {
        var seen: Set<UInt64> = []
        seen.reserveCapacity(records.count)
        return records.filter { seen.insert($0.zobristKey).inserted }
    }

    public static func extractMultiCaptureHardTail(_ records: [DraughtsCorpusRecord]) -> [DraughtsCorpusRecord] {
        records.compactMap { ($0.isMultiCapture || $0.maxCaptureCount >= 2) ? $0.withTier(.d3MultiCaptureHardTail) : nil }
    }

    public static func filter(
        _ records: [DraughtsCorpusRecord],
        config: DraughtsCorpusBalanceConfig
    ) throws(DraughtsCorpusError) -> [DraughtsCorpusRecord] {
        try config.validate()
        if config.requireQuietOnly { return records.filter(\.isQuiet) }
        if config.requireTacticalOnly { return records.filter { !$0.isQuiet } }
        if config.requireMultiCaptureOnly { return extractMultiCaptureHardTail(records) }
        return records
    }

    public static func balanceByPly(
        _ records: [DraughtsCorpusRecord],
        config: DraughtsCorpusBalanceConfig
    ) throws(DraughtsCorpusError) -> [DraughtsCorpusRecord] {
        try config.validate()
        var buckets: [Int: [DraughtsCorpusRecord]] = [:]
        for record in records {
            buckets[record.ply / config.bucketWidthPlies, default: []].append(record)
        }
        var out: [DraughtsCorpusRecord] = []
        for key in buckets.keys.sorted() {
            if let items = buckets[key] { out.append(contentsOf: selectFromBucket(items, config: config)) }
        }
        return out
    }

    public static func process(
        _ records: [DraughtsCorpusRecord],
        config: DraughtsCorpusBalanceConfig = DraughtsCorpusBalanceConfig()
    ) throws(DraughtsCorpusError) -> DraughtsCorpusBatchResult {
        try config.validate()
        for record in records { try validate(record) }
        let deduped = deduplicate(records)
        let filtered = try filter(deduped, config: config)
        let balanced = try balanceByPly(filtered, config: config)
        return DraughtsCorpusBatchResult(
            records: balanced,
            stats: makeStats(
                totalInput: records.count,
                afterDedup: deduped.count,
                afterFilter: filtered.count,
                output: balanced,
                bucketWidth: config.bucketWidthPlies
            )
        )
    }
}

extension DraughtsCorpusPipeline {
    public static func encodeNDJSON(_ records: [DraughtsCorpusRecord]) throws(DraughtsCorpusError) -> Data {
        for record in records { try validate(record) }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var output = Data()
        for record in records {
            do {
                output.append(try encoder.encode(record))
                output.append(0x0A)
            } catch {
                throw .invalidRecord(id: record.id, detail: "JSON encode failed: \(error.localizedDescription)")
            }
        }
        return output
    }

    public static func decodeNDJSON(
        _ data: Data,
        maxBytes: Int = defaultMaxBytes,
        maxRecords: Int = defaultMaxRecords
    ) throws(DraughtsCorpusError) -> [DraughtsCorpusRecord] {
        guard maxBytes > 0, maxRecords >= 0 else {
            throw .invalidConfig("maxBytes must be positive and maxRecords must be non-negative")
        }
        guard data.count <= maxBytes else { throw .inputTooLarge(bytes: data.count, limit: maxBytes) }
        guard let text = String(data: data, encoding: .utf8) else {
            throw .invalidJSONL(line: 0, detail: "Corpus NDJSON is not valid UTF-8")
        }
        let decoder = JSONDecoder()
        var out: [DraughtsCorpusRecord] = []
        for (idx, rawLine) in text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).enumerated() {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            guard out.count < maxRecords else { throw .tooManyRecords(count: out.count + 1, limit: maxRecords) }
            let record = try decodeLine(trimmed, lineNumber: idx + 1, decoder: decoder)
            try validate(record)
            out.append(record)
        }
        return out
    }

    private static func decodeLine(
        _ line: String,
        lineNumber: Int,
        decoder: JSONDecoder
    ) throws(DraughtsCorpusError) -> DraughtsCorpusRecord {
        guard let data = line.data(using: .utf8) else {
            throw .invalidJSONL(line: lineNumber, detail: "Cannot convert line to UTF-8 data")
        }
        do {
            return try decoder.decode(DraughtsCorpusRecord.self, from: data)
        } catch {
            throw .invalidJSONL(line: lineNumber, detail: error.localizedDescription)
        }
    }

    private static func validateAnnotations(_ record: DraughtsCorpusRecord) throws(DraughtsCorpusError) {
        if let cp = record.teacherCP {
            guard cp.isFinite, abs(cp) <= maxTeacherCP else {
                throw .invalidRecord(id: record.id, detail: "teacher_cp must be finite within ±\(maxTeacherCP)")
            }
        }
        if let wdl = record.wdl { try validateWDL(wdl, id: record.id) }
        if let policy = record.policy { try validatePolicy(policy, id: record.id) }
    }

    private static func validateWDL(_ wdl: SolverReplayWDL, id: String) throws(DraughtsCorpusError) {
        for value in [wdl.win, wdl.draw, wdl.loss] where !value.isFinite || value < 0 {
            throw .invalidRecord(id: id, detail: "wdl probabilities must be finite and non-negative")
        }
        guard abs((wdl.win + wdl.draw + wdl.loss) - 1.0) <= 1e-3 else {
            throw .invalidRecord(id: id, detail: "wdl probabilities must sum to 1")
        }
    }

    private static func validatePolicy(_ policy: [String: Float], id: String) throws(DraughtsCorpusError) {
        guard !policy.isEmpty, policy.count <= maxPolicyEntries else {
            throw .invalidRecord(id: id, detail: "policy must have 1...\(maxPolicyEntries) entries")
        }
        var sum = 0.0
        for (move, prob) in policy {
            guard !move.isEmpty, prob.isFinite, prob >= 0, prob <= 1 else {
                throw .invalidRecord(id: id, detail: "policy entry '\(move)' must be finite within 0...1")
            }
            sum += Double(prob)
        }
        guard abs(sum - 1.0) <= 1e-3 else {
            throw .invalidRecord(id: id, detail: "policy probabilities must sum to 1")
        }
    }
}

extension DraughtsCorpusPipeline {
    private static func selectFromBucket(
        _ items: [DraughtsCorpusRecord],
        config: DraughtsCorpusBalanceConfig
    ) -> [DraughtsCorpusRecord] {
        let ordered = items.sorted { lhs, rhs in
            let leftRank = rank(record: lhs, seed: config.seed)
            let rightRank = rank(record: rhs, seed: config.seed)
            return leftRank != rightRank ? leftRank < rightRank : lhs.id < rhs.id
        }
        guard let cap = config.quietFractionCap, cap < 1.0 else {
            return Array(ordered.prefix(config.maxPerBucket))
        }
        let tactical = ordered.filter { !$0.isQuiet }
        let quiet = ordered.filter(\.isQuiet)
        let tacticalTake = min(tactical.count, config.maxPerBucket)
        let maxQuiet = max(0, config.maxPerBucket - tacticalTake)
        let quietTake: Int
        if cap <= 0.0 || maxQuiet == 0 {
            quietTake = 0
        } else {
            let raw = Double(tacticalTake) * cap / (1.0 - cap)
            let capped = raw.isFinite && raw < Double(maxQuiet) ? Int(floor(raw)) : maxQuiet
            quietTake = min(quiet.count, min(maxQuiet, max(0, capped)))
        }
        return Array(tactical.prefix(tacticalTake)) + Array(quiet.prefix(quietTake))
    }

    private static func makeStats(
        totalInput: Int,
        afterDedup: Int,
        afterFilter: Int,
        output: [DraughtsCorpusRecord],
        bucketWidth: Int
    ) -> DraughtsCorpusStats {
        var tierCounts: [String: Int] = [:]
        var bucketCounts: [String: Int] = [:]
        var quietCount = 0
        var multiCaptureCount = 0
        for record in output {
            tierCounts[record.tier.rawValue, default: 0] += 1
            let start = (record.ply / bucketWidth) * bucketWidth
            bucketCounts["\(start)-\(start + bucketWidth - 1)", default: 0] += 1
            if record.isQuiet { quietCount += 1 }
            if record.isMultiCapture { multiCaptureCount += 1 }
        }
        return DraughtsCorpusStats(
            totalInput: totalInput,
            afterValidation: totalInput,
            afterDedup: afterDedup,
            afterFilter: afterFilter,
            outputCount: output.count,
            tierCounts: tierCounts,
            plyBucketCounts: bucketCounts,
            quietCount: quietCount,
            tacticalCount: output.count - quietCount,
            multiCaptureCount: multiCaptureCount
        )
    }

    private static func analyzeBoard<B: DraughtsSearchBoard>(
        _ position: B,
        zobristKey: UInt64,
        pieceCount: Int
    ) -> DraughtsTacticalAnalysis {
        var hasCapture = position.isMidCaptureChain
        var hasTactical = hasCapture
        var maxCaptures = 0
        var nodes = 0
        var actions: [Int] = []
        position.legalMask.forEach { actions.append($0) }
        for action in actions {
            if position.isTactical(action) { hasTactical = true }
            if position.isCaptureAction(action) {
                hasCapture = true
                let count = captureLength(position, action: action, remainingDepth: maxCaptureSearchDepth, nodes: &nodes)
                if count > maxCaptures { maxCaptures = count }
            }
        }
        return DraughtsTacticalAnalysis(
            zobristKey: zobristKey,
            pieceCount: pieceCount,
            hasCapture: hasCapture,
            hasTacticalMove: hasTactical,
            isMultiCapture: position.isMidCaptureChain || maxCaptures >= 2,
            maxCaptureCount: maxCaptures
        )
    }

    private static func captureLength<B: DraughtsSearchBoard>(
        _ position: B,
        action: Int,
        remainingDepth: Int,
        nodes: inout Int
    ) -> Int {
        guard remainingDepth > 0, nodes < maxCaptureSearchNodes else { return 1 }
        nodes += 1
        var next = position
        guard let result = try? next.step(action), !result.sideToMoveChanged else { return 1 }
        var best = 0
        var nextActions: [Int] = []
        next.legalMask.forEach { nextActions.append($0) }
        for nextAction in nextActions where next.isCaptureAction(nextAction) {
            let length = captureLength(next, action: nextAction, remainingDepth: remainingDepth - 1, nodes: &nodes)
            if length > best { best = length }
        }
        return 1 + best
    }

    private static func rank(record: DraughtsCorpusRecord, seed: UInt64) -> UInt64 {
        var h = mix64(record.zobristKey ^ seed)
        for byte in record.id.utf8 { h = (h ^ UInt64(byte)) &* 0x0000_0100_0000_01B3 }
        return mix64(h)
    }

    @inline(__always)
    private static func mix64(_ x: UInt64) -> UInt64 {
        var z = x &+ 0x9E37_79B9_7F4A_7C15
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
