import Crypto
import Foundation

public struct SealedSplitManifest: Sendable, Codable, Equatable {
    public let runID: String
    public let corpusSHA256: String
    public let validationSHA256: String
    public let sealedTestSHA256: String
    public let admittedTrainIDs: [String]
    public let admittedValidationIDs: [String]
    public let admittedTestIDs: [String]
    public let excludedOverlengthIDs: [String]
}

public struct CorpusSplitResult: Sendable, Codable, Equatable {
    public let train: [SpecializerRecord]
    public let validation: [SpecializerRecord]
    public let test: [SpecializerRecord]
    public let groupColumn: String?
    public let independentGroupCount: Int
    public let overlapCount: Int
    public let isStratified: Bool
    public let sparsityWarnings: [String]
    public let overrodePreassignedSplits: Bool
    public let externalHoldoutPreserved: Bool
    public let droppedCorruptedCount: Int
    public let droppedDuplicateCount: Int
    public let componentIDByExampleID: [String: String]
    public let validationSHA256: String
    public let holdoutSHA256: String
    public let manifest: SealedSplitManifest
}

public struct FFDPackSegment: Sendable, Codable, Equatable {
    public let itemIndex: Int
    public let startOffset: Int
    public let length: Int

    public init(itemIndex: Int, startOffset: Int, length: Int) throws(BasaltError) {
        guard itemIndex >= 0, startOffset >= 0, length >= 1, length <= FFDPackBin.maxPackCapacity,
              startOffset <= FFDPackBin.maxPackCapacity - length else {
            throw .invalidRequestStructure(details: "specializer: invalid FFDPackSegment bounds")
        }
        self.itemIndex = itemIndex
        self.startOffset = startOffset
        self.length = length
    }

    fileprivate init(validatedItemIndex: Int, startOffset: Int, length: Int) {
        self.itemIndex = validatedItemIndex
        self.startOffset = startOffset
        self.length = length
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let idx = try container.decode(Int.self, forKey: .itemIndex)
        let start = try container.decode(Int.self, forKey: .startOffset)
        let len = try container.decode(Int.self, forKey: .length)
        do {
            try self.init(itemIndex: idx, startOffset: start, length: len)
        } catch {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "Invalid FFDPackSegment bounds"))
        }
    }

    public var positionIDs: [Int] {
        guard (1 ... FFDPackBin.maxPackCapacity).contains(length) else { return [] }
        return Array(0 ..< length)
    }
}

public struct FFDPackBin: Sendable, Codable, Equatable {
    public static let maxPackCapacity = 131_072
    public static let maxDenseMaskCapacity = 4096

    public let segments: [FFDPackSegment]
    public let totalTokens: Int

    public init(segments: [FFDPackSegment], totalTokens: Int) throws(BasaltError) {
        guard totalTokens >= 0, totalTokens <= Self.maxPackCapacity else {
            throw .invalidRequestStructure(details: "specializer: invalid FFDPackBin totalTokens \(totalTokens)")
        }
        let sorted = segments.sorted { $0.startOffset < $1.startOffset }
        var cursor = 0
        var sum = 0
        for seg in sorted {
            guard seg.itemIndex >= 0, seg.startOffset == cursor, seg.length >= 1,
                  sum <= Self.maxPackCapacity - seg.length else {
                throw .invalidRequestStructure(details: "specializer: overlapping, gapped, or overflowing FFDPackSegment")
            }
            cursor += seg.length
            sum += seg.length
        }
        guard sum == totalTokens, cursor <= Self.maxPackCapacity else {
            throw .invalidRequestStructure(details: "specializer: mismatched FFDPackBin totalTokens")
        }
        self.segments = segments
        self.totalTokens = totalTokens
    }

    fileprivate init(validatedSegments: [FFDPackSegment], totalTokens: Int) {
        self.segments = validatedSegments
        self.totalTokens = totalTokens
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let segs = try container.decode([FFDPackSegment].self, forKey: .segments)
        let total = try container.decode(Int.self, forKey: .totalTokens)
        do {
            try self.init(segments: segs, totalTokens: total)
        } catch {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "Invalid FFDPackBin"))
        }
    }

    public var itemIndices: [Int] { segments.map(\.itemIndex) }
    public var requiredCapacity: Int {
        var maxEnd = 0
        for seg in segments where seg.startOffset >= 0 && seg.length > 0 {
            let (end, overflow) = seg.startOffset.addingReportingOverflow(seg.length)
            maxEnd = max(maxEnd, overflow ? Self.maxPackCapacity + 1 : end)
        }
        return maxEnd
    }

    public func positionIDs(capacity: Int) throws(BasaltError) -> [Int] {
        let minCap = max(1, requiredCapacity)
        guard capacity >= minCap, capacity <= Self.maxPackCapacity else {
            throw .invalidRequestStructure(details: "specializer: positionIDs capacity \(capacity) outside \(minCap)...\(Self.maxPackCapacity)")
        }
        var pos = Array(repeating: 0, count: capacity)
        for seg in segments where seg.length > 0 {
            for k in 0 ..< seg.length { pos[seg.startOffset + k] = k }
        }
        return pos
    }

    public func blockDiagonalCausalMask(capacity: Int) throws(BasaltError) -> [[Bool]] {
        let minCap = max(1, requiredCapacity)
        guard capacity >= minCap, capacity <= Self.maxDenseMaskCapacity else {
            throw .invalidRequestStructure(
                details: "specializer: dense causal mask capacity \(capacity) must be >=\(minCap) and <=\(Self.maxDenseMaskCapacity)"
            )
        }
        var owner = Array(repeating: -1, count: capacity)
        for (segID, seg) in segments.enumerated() where seg.length > 0 {
            for k in 0 ..< seg.length { owner[seg.startOffset + k] = segID }
        }
        var mask = Array(repeating: Array(repeating: false, count: capacity), count: capacity)
        for i in 0 ..< capacity where owner[i] >= 0 {
            for j in 0 ... i where owner[j] == owner[i] { mask[i][j] = true }
        }
        return mask
    }

    public func shiftedLossMask(capacity: Int) throws(BasaltError) -> [Bool] {
        let minCap = max(2, requiredCapacity)
        guard capacity >= minCap, capacity <= Self.maxPackCapacity else {
            throw .invalidRequestStructure(details: "specializer: shiftedLossMask capacity \(capacity) outside \(minCap)...\(Self.maxPackCapacity)")
        }
        var mask = Array(repeating: false, count: capacity - 1)
        for seg in segments where seg.length > 1 {
            for k in 0 ..< (seg.length - 1) { mask[seg.startOffset + k] = true }
        }
        return mask
    }

    public func weightedLossDenominator(capacity: Int) throws(BasaltError) -> Int {
        try shiftedLossMask(capacity: capacity).filter { $0 }.count
    }
}

public enum FFDSequencePacker {
    public static func pack(tokenLengths: [Int], capacity: Int) throws(BasaltError) -> [FFDPackBin] {
        guard (1 ... FFDPackBin.maxPackCapacity).contains(capacity) else {
            throw .invalidRequestStructure(details: "specializer: FFD packing capacity must lie in 1...\(FFDPackBin.maxPackCapacity)")
        }
        guard !tokenLengths.isEmpty else { return [] }
        for (idx, len) in tokenLengths.enumerated() where len <= 0 || len > capacity {
            throw .invalidRequestStructure(
                details: "specializer: item \(idx) length \(len) outside 1...\(capacity); oversized examples are never silently truncated"
            )
        }
        let sortedIndices = tokenLengths.indices.sorted { lhs, rhs in
            tokenLengths[lhs] != tokenLengths[rhs] ? tokenLengths[lhs] > tokenLengths[rhs] : lhs < rhs
        }
        var bins: [(segments: [FFDPackSegment], used: Int)] = []
        for idx in sortedIndices {
            let len = tokenLengths[idx]
            var placed = false
            for b in bins.indices where len <= capacity - bins[b].used {
                let seg = FFDPackSegment(validatedItemIndex: idx, startOffset: bins[b].used, length: len)
                bins[b].segments.append(seg)
                bins[b].used += len
                placed = true
                break
            }
            if !placed {
                let seg = FFDPackSegment(validatedItemIndex: idx, startOffset: 0, length: len)
                bins.append(([seg], len))
            }
        }
        return bins.map { FFDPackBin(validatedSegments: $0.segments, totalTokens: $0.used) }
    }

    public static func effectivePackedLearningRate(_ requested: Float, floor: Float = 1e-5, applyFloor: Bool = true) -> Float {
        applyFloor ? max(requested, floor) : requested
    }

    public static func recommendedEpochs(trainCount: Int) -> Int {
        if trainCount < 500 { return 3 }
        if trainCount < 5000 { return 2 }
        return 1
    }
}

public struct SplitExecutionOptions: Sendable, Codable, Equatable {
    public var ratios: SplitRatios = .standard
    public var seed: UInt64 = 42
    public var groupColumn: String? = nil
    public var stratify: Bool = true
    public var dedupThreshold: Double = 0.0
    public var externalHoldoutPolicy: ExternalHoldoutPolicy = .preserveImmutable
    public var runID: String = "run-default"
    public var maxSeqLen: Int? = nil

    public init() {}
}

public enum CorpusSplitter {
    public static func split(
        records: [SpecializerRecord],
        options: SplitExecutionOptions = SplitExecutionOptions(),
        tokenLengthsByID: [String: Int]? = nil
    ) throws(BasaltError) -> CorpusSplitResult {
        try options.ratios.validate()
        try verifyAdmissionInvariants(records: records, options: options, tokenLengthsByID: tokenLengthsByID)
        let (components, compByID) = buildTransitiveComponents(records)
        let preassigned = try resolveExternalHoldout(records: records, components: components, options: options)
        let rawPartition = if let preserved = preassigned.preserved {
            preserved
        } else {
            try partitionTransitiveComponents(components: components, options: options)
        }
        let filtered = try filterSplitsPreservingHoldout(
            rawPartition,
            options: options,
            tokenLengthsByID: tokenLengthsByID,
            holdoutImmutable: preassigned.preserved != nil
        )
        let overlap = verifyZeroTransitiveOverlap(train: filtered.train, val: filtered.val, test: filtered.test)
        guard overlap == 0 else {
            throw .invalidRequestStructure(details: "specializer: fatal cross-split transitive overlap (\(overlap))")
        }
        let allAdmitted = filtered.train + filtered.val + filtered.test
        let corpusHash = computeSplitSHA256(allAdmitted)
        let valHash = computeSplitSHA256(filtered.val)
        let testHash = computeSplitSHA256(filtered.test)
        let manifest = SealedSplitManifest(
            runID: options.runID,
            corpusSHA256: corpusHash,
            validationSHA256: valHash,
            sealedTestSHA256: testHash,
            admittedTrainIDs: filtered.train.map(\.exampleID),
            admittedValidationIDs: filtered.val.map(\.exampleID),
            admittedTestIDs: filtered.test.map(\.exampleID),
            excludedOverlengthIDs: filtered.excludedOverlengthIDs
        )
        return CorpusSplitResult(
            train: filtered.train,
            validation: filtered.val,
            test: filtered.test,
            groupColumn: options.groupColumn ?? (allAdmitted.contains { ($0.groupKey ?? "").isEmpty == false } ? "group_key" : nil),
            independentGroupCount: Set(allAdmitted.compactMap { compByID[$0.exampleID] }).count,
            overlapCount: overlap,
            isStratified: rawPartition.isStratified,
            sparsityWarnings: rawPartition.warnings,
            overrodePreassignedSplits: preassigned.overrode,
            externalHoldoutPreserved: preassigned.preserved != nil,
            droppedCorruptedCount: filtered.droppedCorrupted,
            droppedDuplicateCount: filtered.droppedDuplicates,
            componentIDByExampleID: compByID,
            validationSHA256: valHash,
            holdoutSHA256: testHash,
            manifest: manifest
        )
    }

    public static func computeSplitSHA256(_ records: [SpecializerRecord]) -> String {
        var hasher = SHA256()
        for rec in records {
            let fields = [
                rec.exampleID,
                rec.systemPrompt ?? "",
                rec.prompt,
                rec.target,
                rec.label ?? "",
                rec.groupKey ?? "",
                rec.preassignedSplit ?? ""
            ]
            let framed = fields.map { "\($0.utf8.count):\($0)" }.joined(separator: "|") + "\n"
            hasher.update(data: Data(framed.utf8))
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

extension CorpusSplitter {
    fileprivate struct PartitionOutcome {
        let train: [SpecializerRecord]
        let val: [SpecializerRecord]
        let test: [SpecializerRecord]
        let isStratified: Bool
        let warnings: [String]
    }

    fileprivate struct FilteredOutcome {
        let train: [SpecializerRecord]
        let val: [SpecializerRecord]
        let test: [SpecializerRecord]
        let droppedCorrupted: Int
        let droppedDuplicates: Int
        let excludedOverlengthIDs: [String]
    }

    fileprivate struct SplitMix64 {
        var state: UInt64

        init(seed: UInt64) { self.state = seed == 0 ? 0x9E37_79B9_7F4A_7C15 : seed }

        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }

        mutating func shuffle<T>(_ items: inout [T]) {
            guard items.count > 1 else { return }
            for i in stride(from: items.count - 1, through: 1, by: -1) {
                let j = Int(next() % UInt64(i + 1))
                if i != j { items.swapAt(i, j) }
            }
        }
    }

    fileprivate static func verifyAdmissionInvariants(
        records: [SpecializerRecord],
        options: SplitExecutionOptions,
        tokenLengthsByID: [String: Int]?
    ) throws(BasaltError) {
        guard records.count >= 3 else {
            throw .invalidRequestStructure(details: "specializer: at least 3 records are required for train/val/test")
        }
        var seen: Set<String> = []
        for rec in records {
            let trimmed = rec.exampleID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else {
                throw .invalidRequestStructure(details: "specializer: record at row \(rec.rowIndex) has empty exampleID")
            }
            guard seen.insert(trimmed).inserted else {
                throw .invalidRequestStructure(details: "specializer: duplicate exampleID '\(trimmed)' rejected at admission")
            }
            if let col = options.groupColumn {
                guard let g = rec.groupKey?.trimmingCharacters(in: .whitespacesAndNewlines), !g.isEmpty else {
                    throw .invalidRequestStructure(details: "specializer: explicit group column '\(col)' missing value on exampleID '\(trimmed)'")
                }
            }
            if let lengths = tokenLengthsByID {
                guard let tokLen = lengths[rec.exampleID], tokLen > 0 else {
                    throw .invalidRequestStructure(details: "specializer: missing or non-positive token length for exampleID '\(trimmed)'")
                }
            }
        }
    }

    fileprivate static func buildTransitiveComponents(
        _ records: [SpecializerRecord]
    ) -> (components: [[SpecializerRecord]], compByID: [String: String]) {
        var parent = Array(0 ..< records.count)
        func find(_ x: Int) -> Int {
            var r = x
            while parent[r] != r { r = parent[r] }
            var c = x
            while parent[c] != r { let nxt = parent[c]; parent[c] = r; c = nxt }
            return r
        }
        func union(_ a: Int, _ b: Int) {
            let ra = find(a), rb = find(b)
            if ra != rb { parent[rb] = ra }
        }
        var entityOwner: [String: Int] = [:]
        var contentOwner: [String: Int] = [:]
        for (idx, rec) in records.enumerated() {
            if let g = rec.groupKey, !g.isEmpty {
                if let prev = entityOwner[g] { union(prev, idx) } else { entityOwner[g] = idx }
            }
            let contentKey = normalizedContentKey(rec)
            if let prev = contentOwner[contentKey] { union(prev, idx) } else { contentOwner[contentKey] = idx }
        }
        var buckets: [Int: [SpecializerRecord]] = [:]
        var compByID: [String: String] = [:]
        for (idx, rec) in records.enumerated() {
            let root = find(idx)
            buckets[root, default: []].append(rec)
            compByID[rec.exampleID] = "comp_\(root)"
        }
        return (buckets.keys.sorted().compactMap { buckets[$0] }, compByID)
    }

    fileprivate static func normalizedContentKey(_ rec: SpecializerRecord) -> String {
        let p = rec.prompt.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let t = rec.target.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return "\(p)\u{1F}\(t)"
    }
}

extension CorpusSplitter {
    fileprivate static func filterSplitsPreservingHoldout(
        _ raw: PartitionOutcome,
        options: SplitExecutionOptions,
        tokenLengthsByID: [String: Int]?,
        holdoutImmutable: Bool
    ) throws(BasaltError) -> FilteredOutcome {
        var excludedOverlength: [String] = []
        func filterPartition(_ rows: [SpecializerRecord], dedup: Bool) throws(BasaltError) -> (kept: [SpecializerRecord], corrupt: Int, dups: Int) {
            let cleaned = dedup
                ? CorpusProfiler.cleanRecords(rows, dedupThreshold: options.dedupThreshold)
                : (cleaned: rows, droppedCorrupted: 0, droppedDuplicates: 0)
            guard let lengths = tokenLengthsByID, let cap = options.maxSeqLen else {
                return (cleaned.cleaned, cleaned.droppedCorrupted, cleaned.droppedDuplicates)
            }
            var kept: [SpecializerRecord] = []
            for rec in cleaned.cleaned {
                if let tokLen = lengths[rec.exampleID], tokLen > cap {
                    if holdoutImmutable && !dedup {
                        throw .invalidRequestStructure(
                            details: "specializer: immutable external holdout record '\(rec.exampleID)' (\(tokLen) tokens) exceeds maxSeqLen \(cap)"
                        )
                    }
                    excludedOverlength.append(rec.exampleID)
                } else {
                    kept.append(rec)
                }
            }
            return (kept, cleaned.droppedCorrupted, cleaned.droppedDuplicates)
        }
        let tr = try filterPartition(raw.train, dedup: true)
        let va = try filterPartition(raw.val, dedup: true)
        let te = try filterPartition(raw.test, dedup: !holdoutImmutable)
        guard !tr.kept.isEmpty, !va.kept.isEmpty, !te.kept.isEmpty else {
            throw .invalidRequestStructure(details: "specializer: filtering left an empty train, validation, or holdout partition")
        }
        return FilteredOutcome(
            train: tr.kept, val: va.kept, test: te.kept,
            droppedCorrupted: tr.corrupt + va.corrupt + te.corrupt,
            droppedDuplicates: tr.dups + va.dups + te.dups,
            excludedOverlengthIDs: excludedOverlength
        )
    }

    fileprivate static func resolveExternalHoldout(
        records: [SpecializerRecord],
        components: [[SpecializerRecord]],
        options: SplitExecutionOptions
    ) throws(BasaltError) -> (preserved: PartitionOutcome?, overrode: Bool) {
        let hasExternalTest = records.contains { $0.preassignedSplit?.lowercased() == "test" }
        guard hasExternalTest else { return (nil, false) }
        var leakedComponents = 0
        var testRows: [SpecializerRecord] = []
        var nonTestComponents: [[SpecializerRecord]] = []
        for comp in components {
            let splits = Set(comp.map { $0.preassignedSplit?.lowercased() ?? "__unassigned__" })
            if splits.contains("test") && splits.count > 1 {
                leakedComponents += 1
            } else if splits == ["test"] {
                testRows.append(contentsOf: comp)
            } else {
                nonTestComponents.append(comp)
            }
        }
        if leakedComponents > 0 {
            if options.externalHoldoutPolicy == .preserveImmutable {
                throw .invalidRequestStructure(
                    details: "specializer: external holdout has \(leakedComponents) transitive entity/content leak(s); set externalHoldoutPolicy=.explicitResplitWithProvenance to repartition explicitly"
                )
            }
            return (nil, true)
        }
        guard !testRows.isEmpty, nonTestComponents.count >= 2 else {
            if options.externalHoldoutPolicy == .preserveImmutable {
                throw .invalidRequestStructure(details: "specializer: external holdout leaves fewer than 2 independent train/val groups")
            }
            return (nil, true)
        }
        var rng = SplitMix64(seed: options.seed)
        var shuffled = nonTestComponents
        rng.shuffle(&shuffled)
        let valGroups = max(1, (shuffled.count * options.ratios.validationPercent) / max(1, options.ratios.trainPercent + options.ratios.validationPercent))
        let trGroups = max(1, shuffled.count - valGroups)
        return (PartitionOutcome(
            train: shuffled[0 ..< trGroups].flatMap { $0 },
            val: shuffled[trGroups...].flatMap { $0 },
            test: testRows, isStratified: false, warnings: []
        ), false)
    }
}

extension CorpusSplitter {
    fileprivate static func partitionTransitiveComponents(
        components: [[SpecializerRecord]],
        options: SplitExecutionOptions
    ) throws(BasaltError) -> PartitionOutcome {
        guard components.count >= 3 else {
            throw .invalidRequestStructure(details: "specializer: at least 3 independent transitive groups required for train/val/test split (found \(components.count))")
        }
        let hasMultiRowGroups = components.contains { $0.count > 1 }
        if options.stratify && !hasMultiRowGroups {
            if let strat = tryStratifiedPartition(records: components.flatMap { $0 }, ratios: options.ratios, seed: options.seed) {
                return strat
            }
        }
        var shuffled = components
        var rng = SplitMix64(seed: options.seed)
        rng.shuffle(&shuffled)
        let (trN, vaN) = partitionCounts(total: shuffled.count, ratios: options.ratios)
        return PartitionOutcome(
            train: shuffled[0 ..< trN].flatMap { $0 },
            val: shuffled[trN ..< (trN + vaN)].flatMap { $0 },
            test: shuffled[(trN + vaN)...].flatMap { $0 },
            isStratified: false, warnings: []
        )
    }

    fileprivate static func tryStratifiedPartition(
        records: [SpecializerRecord],
        ratios: SplitRatios,
        seed: UInt64
    ) -> PartitionOutcome? {
        var byClass: [String: [SpecializerRecord]] = [:]
        for rec in records {
            let cls = (rec.label ?? rec.target).trimmingCharacters(in: .whitespacesAndNewlines)
            byClass[cls, default: []].append(rec)
        }
        guard byClass.count >= 2, byClass.count <= 32 else { return nil }
        var rng = SplitMix64(seed: seed)
        var train: [SpecializerRecord] = [], val: [SpecializerRecord] = [], test: [SpecializerRecord] = []
        var warnings: [String] = []
        for cls in byClass.keys.sorted() {
            var bucket = byClass[cls] ?? []
            rng.shuffle(&bucket)
            if bucket.count < 3 {
                warnings.append("Stratum '\(cls)' has only \(bucket.count) independent group(s); assigned to train with unstratified fallback.")
                train.append(contentsOf: bucket)
                continue
            }
            let (trN, vaN) = partitionCounts(total: bucket.count, ratios: ratios)
            train.append(contentsOf: bucket[0 ..< trN])
            val.append(contentsOf: bucket[trN ..< (trN + vaN)])
            test.append(contentsOf: bucket[(trN + vaN)...])
        }
        guard !train.isEmpty, !val.isEmpty, !test.isEmpty else { return nil }
        return PartitionOutcome(train: train, val: val, test: test, isStratified: true, warnings: warnings)
    }

    fileprivate static func partitionCounts(total: Int, ratios: SplitRatios) -> (train: Int, val: Int) {
        let testN = max(1, (total * ratios.testPercent) / 100)
        let valN = max(1, (total * ratios.validationPercent) / 100)
        let trainN = max(1, total - valN - testN)
        return (trainN, min(valN, max(1, total - trainN - 1)))
    }

    fileprivate static func verifyZeroTransitiveOverlap(
        train: [SpecializerRecord],
        val: [SpecializerRecord],
        test: [SpecializerRecord]
    ) -> Int {
        func keys(_ rows: [SpecializerRecord]) -> (entities: Set<String>, content: Set<String>) {
            (Set(rows.compactMap { $0.groupKey?.isEmpty == false ? $0.groupKey : nil }), Set(rows.map(normalizedContentKey)))
        }
        let kTr = keys(train), kVa = keys(val), kTe = keys(test)
        let ent = kTr.entities.intersection(kVa.entities).count
            + kTr.entities.intersection(kTe.entities).count
            + kVa.entities.intersection(kTe.entities).count
        let txt = kTr.content.intersection(kVa.content).count
            + kTr.content.intersection(kTe.content).count
            + kVa.content.intersection(kTe.content).count
        return ent + txt
    }
}
