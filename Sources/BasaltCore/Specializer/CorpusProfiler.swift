import Foundation

public struct TextLengthQuantiles: Sendable, Codable, Equatable {
    public let minChars: Int
    public let p50Chars: Int
    public let p95Chars: Int
    public let p99Chars: Int
    public let maxChars: Int
    public let estimatedExceedsMaxSeqLen: Int

    public init(
        minChars: Int,
        p50Chars: Int,
        p95Chars: Int,
        p99Chars: Int,
        maxChars: Int,
        estimatedExceedsMaxSeqLen: Int
    ) {
        self.minChars = minChars
        self.p50Chars = p50Chars
        self.p95Chars = p95Chars
        self.p99Chars = p99Chars
        self.maxChars = maxChars
        self.estimatedExceedsMaxSeqLen = estimatedExceedsMaxSeqLen
    }
}

public struct CorpusEDAProfile: Sendable, Codable, Equatable {
    public let totalRows: Int
    public let cleanRows: Int
    public let corruptedTargetRows: Int
    public let exactDuplicateRows: Int
    public let duplicateRate: Double
    public let textLengths: TextLengthQuantiles
    public let classCounts: [String: Int]
    public let minorityPrevalence: Double?
    public let singletonClasses: [String]
    public let selectedGroupColumn: String?
    public let uniqueGroupCount: Int
    public let repeatedGroupRows: Int
    public let hasTemporalColumn: Bool
    public let promptTargetContradiction: Bool
    public let literalNullQuirk: String?
    public let looksNumericRegression: Bool
    public let looksStructuredExtraction: Bool
    public let varianceDisclaimerRequired: Bool
    public let hazards: [CorpusHazard]

    public var isClassification: Bool {
        classCounts.count >= 2 && classCounts.count <= 32 && !looksNumericRegression
    }
}

public enum CorpusProfiler {
    private static let degenerateTargets: Set<String> = ["", "unanswerable", "null", "none", "nan"]
    private static let knownGroupKeys: [String] = [
        "patient_id", "subject_id", "claim_id", "claim", "doi", "doc_id", "document_id", "session_id", "group_id", "group"
    ]
    private static let knownTimeKeys: [String] = ["timestamp", "created_at", "date", "encounter_time"]

    public static func loadJSONL(
        at url: URL,
        maxBytes: Int = 128 * 1024 * 1024,
        explicitGroupColumn: String? = nil
    ) throws(BasaltError) -> (records: [SpecializerRecord], detectedGroupColumn: String?) {
        let data = try PosixIO.readRegularFile(path: url.path, maxBytes: maxBytes, allowSymlinks: false)
        return try parseJSONL(data: data, explicitGroupColumn: explicitGroupColumn)
    }

    public static func parseJSONL(
        data: Data,
        explicitGroupColumn: String? = nil
    ) throws(BasaltError) -> (records: [SpecializerRecord], detectedGroupColumn: String?) {
        guard let text = String(data: data, encoding: .utf8) else {
            throw .invalidRequestStructure(details: "specializer: corpus file is not valid UTF-8")
        }
        let lines = text.split(whereSeparator: \.isNewline)
        var rawObjects: [[String: Any]] = []
        rawObjects.reserveCapacity(lines.count)
        for (idx, line) in lines.enumerated() {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            guard let lineData = trimmed.data(using: .utf8),
                  let obj = (try? JSONSerialization.jsonObject(with: lineData)) as? [String: Any] else {
                throw .invalidRequestStructure(details: "specializer: invalid JSON object at line \(idx + 1)")
            }
            rawObjects.append(obj)
        }
        guard !rawObjects.isEmpty else {
            throw .invalidRequestStructure(details: "specializer: corpus contains zero JSONL records")
        }
        let groupCol = explicitGroupColumn ?? detectGroupColumn(in: rawObjects)
        var records: [SpecializerRecord] = []
        records.reserveCapacity(rawObjects.count)
        for (idx, obj) in rawObjects.enumerated() {
            records.append(mapRecord(obj, index: idx, groupColumn: groupCol))
        }
        return (records, groupCol)
    }

    public static func profile(
        records: [SpecializerRecord],
        maxSeqLen: Int,
        groupColumn: String? = nil
    ) -> CorpusEDAProfile {
        let corrupted = records.filter { isCorruptedTarget($0.target) }.count
        let exactDuplicates = countExactDuplicates(records)
        let dupRate = records.isEmpty ? 0.0 : Double(exactDuplicates) / Double(records.count)
        let lengths = computeLengthQuantiles(records: records, maxSeqLen: maxSeqLen)
        let looksNumeric = detectNumericTargets(records: records)
        let looksStructured = detectStructuredTargets(records: records)
        let classStats = (looksNumeric || looksStructured)
            ? ClassStats(counts: [:], minorityPrevalence: nil, singletons: [])
            : computeClassStats(records: records)
        let groupStats = computeGroupStats(records: records)
        let hasTemporal = records.contains { $0.timestamp != nil }
        let contradiction = detectPromptTargetContradiction(records: records, classCounts: classStats.counts)
        let nullQuirk = detectLiteralNullQuirk(records: records)
        let cleanCount = max(0, records.count - corrupted - exactDuplicates)
        let varianceDisclaimer = max(1, cleanCount / 10) < 100 || (classStats.counts.values.min() ?? 30) < 30
        let hazards = buildHazards(HazardInputs(
            corrupted: corrupted, exactDuplicates: exactDuplicates, dupRate: dupRate, lengths: lengths,
            classStats: classStats, groupStats: groupStats, groupColumn: groupColumn, hasTemporal: hasTemporal,
            contradiction: contradiction, nullQuirk: nullQuirk, looksStructured: looksStructured, varianceDisclaimer: varianceDisclaimer
        ))
        return CorpusEDAProfile(
            totalRows: records.count, cleanRows: cleanCount, corruptedTargetRows: corrupted,
            exactDuplicateRows: exactDuplicates, duplicateRate: dupRate, textLengths: lengths,
            classCounts: classStats.counts, minorityPrevalence: classStats.minorityPrevalence,
            singletonClasses: classStats.singletons,
            selectedGroupColumn: groupColumn ?? (groupStats.repeatedRows > 0 ? "group_key" : nil),
            uniqueGroupCount: groupStats.uniqueGroups, repeatedGroupRows: groupStats.repeatedRows,
            hasTemporalColumn: hasTemporal, promptTargetContradiction: contradiction,
            literalNullQuirk: nullQuirk, looksNumericRegression: looksNumeric,
            looksStructuredExtraction: looksStructured, varianceDisclaimerRequired: varianceDisclaimer,
            hazards: hazards
        )
    }

    private static func countExactDuplicates(_ records: [SpecializerRecord]) -> Int {
        var seen: Set<String> = []
        var dups = 0
        for rec in records {
            if !seen.insert("\(rec.prompt)\u{1F}\(rec.target)").inserted { dups += 1 }
        }
        return dups
    }

    public static func cleanRecords(
        _ records: [SpecializerRecord],
        dedupThreshold: Double = 0.0
    ) -> (cleaned: [SpecializerRecord], droppedCorrupted: Int, droppedDuplicates: Int) {
        var valid: [SpecializerRecord] = []
        valid.reserveCapacity(records.count)
        var droppedCorrupted = 0
        for rec in records {
            if isCorruptedTarget(rec.target) {
                droppedCorrupted += 1
            } else {
                valid.append(rec)
            }
        }
        var seen: Set<String> = []
        var dupCount = 0
        for rec in valid {
            if !seen.insert("\(rec.prompt)\u{1F}\(rec.target)").inserted { dupCount += 1 }
        }
        let rate = valid.isEmpty ? 0.0 : Double(dupCount) / Double(valid.count)
        guard dupCount > 0, rate >= dedupThreshold else {
            return (valid, droppedCorrupted, 0)
        }
        seen.removeAll(keepingCapacity: true)
        var deduped: [SpecializerRecord] = []
        deduped.reserveCapacity(valid.count - dupCount)
        for rec in valid where seen.insert("\(rec.prompt)\u{1F}\(rec.target)").inserted {
            deduped.append(rec)
        }
        return (deduped, droppedCorrupted, dupCount)
    }
}

extension CorpusProfiler {
    fileprivate struct ClassStats {
        let counts: [String: Int]
        let minorityPrevalence: Double?
        let singletons: [String]
    }

    fileprivate struct GroupStats {
        let uniqueGroups: Int
        let repeatedRows: Int
    }

    fileprivate static func detectGroupColumn(in objects: [[String: Any]]) -> String? {
        for key in knownGroupKeys {
            var values: [String] = []
            for obj in objects {
                if let raw = stringValue(obj[key]), !raw.isEmpty { values.append(raw) }
            }
            if values.count >= objects.count / 2, Set(values).count < values.count {
                return key
            }
        }
        return nil
    }

    fileprivate static func mapRecord(_ obj: [String: Any], index: Int, groupColumn: String?) -> SpecializerRecord {
        let prompt = extractPrompt(from: obj)
        let target = extractTarget(from: obj)
        let sys = stringValue(obj["system_prompt"]) ?? stringValue(obj["system"])
        let label = stringValue(obj["label"])
        let groupVal = groupColumn.flatMap { stringValue(obj[$0]) }
        var timeVal: String?
        for key in knownTimeKeys {
            if let v = stringValue(obj[key]), !v.isEmpty { timeVal = v; break }
        }
        let splitVal = stringValue(obj["split"])
        var rec = SpecializerRecord(
            rowIndex: index,
            prompt: prompt,
            target: target,
            systemPrompt: sys,
            label: label,
            groupKey: groupVal
        )
        if let customID = stringValue(obj["example_id"]) ?? stringValue(obj["id"]), !customID.isEmpty {
            rec.exampleID = customID
        }
        rec.timestamp = timeVal
        rec.preassignedSplit = splitVal
        return rec
    }

    private static func extractPrompt(from obj: [String: Any]) -> String {
        if let direct = stringValue(obj["prompt"]) ?? stringValue(obj["input"]) ?? stringValue(obj["text"]) {
            return direct
        }
        if let claim = stringValue(obj["claim"]), let source = stringValue(obj["source"]) {
            return "Claim: \(claim)\nSource: \(source)"
        }
        if let messages = obj["messages"] as? [[String: Any]] {
            for msg in messages where stringValue(msg["role"]) == "user" {
                if let content = stringValue(msg["content"]) { return content }
            }
        }
        return ""
    }

    private static func extractTarget(from obj: [String: Any]) -> String {
        if let direct = stringValue(obj["completion"]) ?? stringValue(obj["target"]) ?? stringValue(obj["output"]) ?? stringValue(obj["label"]) {
            return direct
        }
        if let messages = obj["messages"] as? [[String: Any]] {
            for msg in messages.reversed() where stringValue(msg["role"]) == "assistant" {
                if let content = stringValue(msg["content"]) { return content }
            }
        }
        return ""
    }

    private static func stringValue(_ raw: Any?) -> String? {
        guard let raw, !(raw is NSNull) else { return nil }
        if let s = raw as? String { return s }
        if let n = raw as? NSNumber { return n.stringValue }
        return nil
    }

    fileprivate static func isCorruptedTarget(_ target: String) -> Bool {
        let trimmed = target.trimmingCharacters(in: .whitespacesAndNewlines)
        return degenerateTargets.contains(trimmed.lowercased())
    }

    fileprivate static func computeLengthQuantiles(records: [SpecializerRecord], maxSeqLen: Int) -> TextLengthQuantiles {
        guard !records.isEmpty else {
            return TextLengthQuantiles(minChars: 0, p50Chars: 0, p95Chars: 0, p99Chars: 0, maxChars: 0, estimatedExceedsMaxSeqLen: 0)
        }
        let sorted = records.map { $0.prompt.count + $0.target.count }.sorted()
        let charBudget = maxSeqLen * 4
        let exceeds = sorted.filter { $0 > charBudget }.count
        func q(_ pct: Double) -> Int {
            let idx = min(sorted.count - 1, max(0, Int(Double(sorted.count - 1) * pct)))
            return sorted[idx]
        }
        return TextLengthQuantiles(
            minChars: sorted.first ?? 0,
            p50Chars: q(0.50),
            p95Chars: q(0.95),
            p99Chars: q(0.99),
            maxChars: sorted.last ?? 0,
            estimatedExceedsMaxSeqLen: exceeds
        )
    }

    fileprivate static func computeClassStats(records: [SpecializerRecord]) -> ClassStats {
        var counts: [String: Int] = [:]
        var total = 0
        for rec in records where !isCorruptedTarget(rec.target) {
            let raw = (rec.label ?? rec.target).trimmingCharacters(in: .whitespacesAndNewlines)
            if raw.count <= 48 && !raw.contains("\n") {
                counts[raw, default: 0] += 1
                total += 1
            }
        }
        guard counts.count >= 2, counts.count <= 32, total > 0 else {
            return ClassStats(counts: [:], minorityPrevalence: nil, singletons: [])
        }
        let minCount = counts.values.min() ?? 0
        let singletons = counts.filter { $0.value <= 3 }.map(\.key).sorted()
        return ClassStats(counts: counts, minorityPrevalence: Double(minCount) / Double(total), singletons: singletons)
    }

    fileprivate static func computeGroupStats(records: [SpecializerRecord]) -> GroupStats {
        var counts: [String: Int] = [:]
        for rec in records {
            if let g = rec.groupKey, !g.isEmpty { counts[g, default: 0] += 1 }
        }
        let repeated = counts.values.filter { $0 > 1 }.reduce(0, +)
        return GroupStats(uniqueGroups: counts.count, repeatedRows: repeated)
    }
}

extension CorpusProfiler {
    fileprivate static func detectPromptTargetContradiction(records: [SpecializerRecord], classCounts: [String: Int]) -> Bool {
        guard !classCounts.isEmpty else { return false }
        let targetsAreNumeric = classCounts.keys.allSatisfy { Double($0) != nil }
        guard !targetsAreNumeric else { return false }
        return records.contains { rec in
            guard let sys = rec.systemPrompt?.lowercased() else { return false }
            return (sys.contains("<score>") || sys.contains("likert") || sys.contains("-2 to +2")) && !rec.target.contains("<score>")
        }
    }

    fileprivate static func detectLiteralNullQuirk(records: [SpecializerRecord]) -> String? {
        let naDot = records.filter { $0.target.trimmingCharacters(in: .whitespacesAndNewlines) == "NA." }.count
        return naDot >= 3 ? "NA." : nil
    }

    fileprivate static func detectNumericTargets(records: [SpecializerRecord]) -> Bool {
        let nonEmpty = records.filter { !isCorruptedTarget($0.target) }
        guard !nonEmpty.isEmpty else { return false }
        let numeric = nonEmpty.filter { Double($0.target.trimmingCharacters(in: .whitespacesAndNewlines)) != nil }.count
        return Double(numeric) / Double(nonEmpty.count) >= 0.85
    }

    fileprivate static func detectStructuredTargets(records: [SpecializerRecord]) -> Bool {
        let nonEmpty = records.filter { !isCorruptedTarget($0.target) }
        guard !nonEmpty.isEmpty else { return false }
        let structured = nonEmpty.filter {
            let t = $0.target.trimmingCharacters(in: .whitespacesAndNewlines)
            return (t.hasPrefix("{") && t.hasSuffix("}")) || (t.hasPrefix("[") && t.hasSuffix("]")) || t.contains("<|tool_call>")
        }.count
        return Double(structured) / Double(nonEmpty.count) >= 0.50
    }

    fileprivate struct HazardInputs {
        let corrupted: Int
        let exactDuplicates: Int
        let dupRate: Double
        let lengths: TextLengthQuantiles
        let classStats: ClassStats
        let groupStats: GroupStats
        let groupColumn: String?
        let hasTemporal: Bool
        let contradiction: Bool
        let nullQuirk: String?
        let looksStructured: Bool
        let varianceDisclaimer: Bool
    }

    fileprivate static func buildHazards(_ input: HazardInputs) -> [CorpusHazard] {
        var out: [CorpusHazard] = []
        appendDataHazards(input, to: &out)
        appendTargetAndContextHazards(input, to: &out)
        return out
    }

    private static func appendDataHazards(_ input: HazardInputs, to out: inout [CorpusHazard]) {
        if input.groupStats.repeatedRows > 0 {
            out.append(CorpusHazard(
                kind: .entityGroupLeakage,
                severity: "critical",
                detail: "\(input.groupStats.repeatedRows) rows share repeating entity keys (\(input.groupColumn ?? "group_key"))",
                requiredMitigation: "Enforce GroupShuffleSplit with programmatic zero overlap across train/val/test."
            ))
        }
        if input.exactDuplicates > 0 {
            out.append(CorpusHazard(
                kind: .exactDuplicates,
                severity: "high",
                detail: "\(input.exactDuplicates) exact duplicate rows (\(String(format: "%.1f", input.dupRate * 100))%)",
                requiredMitigation: "Deduplicate identical prompt-target rows prior to splitting."
            ))
        }
        if let minPrev = input.classStats.minorityPrevalence, minPrev < 0.10 {
            out.append(CorpusHazard(
                kind: .severeClassImbalance,
                severity: "high",
                detail: "Minority class prevalence is \(String(format: "%.2f", minPrev * 100))%",
                requiredMitigation: "Reject raw accuracy; use Macro-F1 / AUC-ROC and class-weighted loss."
            ))
        }
        if !input.classStats.singletons.isEmpty {
            out.append(CorpusHazard(
                kind: .singletonClass,
                severity: "high",
                detail: "Ultra-rare classes (<=3 rows): \(input.classStats.singletons.joined(separator: ", "))",
                requiredMitigation: "Apply class-weighted loss and log sparsity warning during stratification."
            ))
        }
    }

    private static func appendTargetAndContextHazards(_ input: HazardInputs, to out: inout [CorpusHazard]) {
        if input.contradiction {
            out.append(CorpusHazard(
                kind: .promptTargetContradiction,
                severity: "critical",
                detail: "Bundled system_prompt requests numeric/XML Likert score contradicting categorical target labels",
                requiredMitigation: "Override conflicting system prompt with clean categorical label instruction."
            ))
        }
        if input.corrupted > 0 {
            out.append(CorpusHazard(
                kind: .corruptedTargets,
                severity: "medium",
                detail: "\(input.corrupted) degenerate/empty/Unanswerable targets",
                requiredMitigation: "Purge corrupted target records prior to splitting and SFT."
            ))
        }
        if let quirk = input.nullQuirk {
            out.append(CorpusHazard(
                kind: .literalNullQuirk,
                severity: "medium",
                detail: "Exact literal null token '\(quirk)' appears in targets",
                requiredMitigation: "Inject explicit system prompt rule requiring exact literal '\(quirk)'."
            ))
        }
        if input.lengths.estimatedExceedsMaxSeqLen > 0 {
            out.append(CorpusHazard(
                kind: .longContextTruncation,
                severity: "high",
                detail: "\(input.lengths.estimatedExceedsMaxSeqLen) records exceed estimated maxSeqLen char budget",
                requiredMitigation: "Apply structured lead-chunking or raise maxSeqLen before training."
            ))
        }
        if input.hasTemporal {
            out.append(CorpusHazard(
                kind: .temporalOrdering,
                severity: "medium",
                detail: "Timestamp column detected",
                requiredMitigation: "Preserve chronological split order without future leakage."
            ))
        }
        if input.looksStructured {
            out.append(CorpusHazard(
                kind: .backgroundTokenSkew,
                severity: "medium",
                detail: "Structured JSON/tool outputs with heavy prompt/background token ratio",
                requiredMitigation: "Apply span/answer-weighted loss to prevent background-token overfitting."
            ))
        }
        if input.varianceDisclaimer {
            out.append(CorpusHazard(
                kind: .smallSampleVariance,
                severity: "medium",
                detail: "Estimated test partition < 100 rows or minority class < 30 instances",
                requiredMitigation: "Include Statistical Variance Disclaimer and 2,000-draw paired bootstrap 95% CI."
            ))
        }
    }
}
