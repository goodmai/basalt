import Foundation

public enum IMOBenchSubset: String, Sendable, Codable, CaseIterable, Equatable {
    case answerBench = "answerbench"
    case proofBench = "proofbench"
    case gradingBench = "gradingbench"
    case aletheia = "aletheia"

    public static func infer(from hint: String) -> IMOBenchSubset {
        let lower = hint.lowercased()
        if lower.contains("proof") { return .proofBench }
        if lower.contains("grad") { return .gradingBench }
        if lower.contains("aletheia") { return .aletheia }
        return .answerBench
    }
}

public struct IMOBenchRecord: Sendable, Codable, Equatable {
    public var id: String
    public var subset: IMOBenchSubset
    public var problem: String
    public var expectedAnswer: String?
    public var referenceSolution: String?
    public var rubric: String?
    public var grade: String?
    public var source: String?

    public init(
        id: String,
        subset: IMOBenchSubset,
        problem: String,
        expectedAnswer: String? = nil,
        source: String? = nil
    ) {
        self.id = id
        self.subset = subset
        self.problem = problem
        self.expectedAnswer = expectedAnswer
        self.referenceSolution = nil
        self.rubric = nil
        self.grade = nil
        self.source = source
    }

    enum CodingKeys: String, CodingKey {
        case id, subset, problem, rubric, grade, source
        case expectedAnswer = "expected_answer"
        case referenceSolution = "reference_solution"
    }
}

public enum DeepMindIMOBenchParser {
    public static func parseJSONL(_ data: Data, defaultSubset: IMOBenchSubset = .answerBench) throws -> [IMOBenchRecord] {
        let text = String(decoding: data, as: UTF8.self)
        var records: [IMOBenchRecord] = []
        for (idx, rawLine) in text.split(whereSeparator: \.isNewline).enumerated() {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }
            let obj = try FrontierMathFileIO.parseJSONObject(Data(line.utf8), label: "imobench JSONL line \(idx + 1)")
            records.append(try decodeRow(obj, rowIndex: idx, defaultSubset: defaultSubset))
        }
        guard !records.isEmpty else {
            throw BenchmarkError.invalidResponse("imobench JSONL yielded zero records")
        }
        return records
    }

    public static func parseJSONArray(_ data: Data, defaultSubset: IMOBenchSubset = .answerBench) throws -> [IMOBenchRecord] {
        let raw: Any
        do {
            raw = try JSONSerialization.jsonObject(with: data, options: [])
        } catch {
            throw BenchmarkError.invalidResponse("imobench JSON malformed: \(error.localizedDescription)")
        }
        guard let list = raw as? [[String: Any]], !list.isEmpty else {
            throw BenchmarkError.invalidResponse("imobench JSON must be a non-empty array of objects")
        }
        return try list.enumerated().map { try decodeRow($0.element, rowIndex: $0.offset, defaultSubset: defaultSubset) }
    }

    public static func parseCSV(_ data: Data, defaultSubset: IMOBenchSubset = .answerBench) throws -> [IMOBenchRecord] {
        let rows = FrontierMathFileIO.parseCSVRows(String(decoding: data, as: UTF8.self))
        guard rows.count >= 2 else {
            throw BenchmarkError.invalidResponse("imobench CSV requires a header row and at least one problem row")
        }
        let headers = rows[0].map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
        var records: [IMOBenchRecord] = []
        for (idx, row) in rows.dropFirst().enumerated() {
            if row.allSatisfy({ $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) { continue }
            var dict: [String: Any] = [:]
            for (col, key) in headers.enumerated() where col < row.count {
                dict[key] = row[col].trimmingCharacters(in: .whitespacesAndNewlines)
            }
            records.append(try decodeRow(dict, rowIndex: idx, defaultSubset: defaultSubset))
        }
        guard !records.isEmpty else {
            throw BenchmarkError.invalidResponse("imobench CSV yielded zero records")
        }
        return records
    }

    public static func loadPath(at url: URL, under root: URL? = nil) throws -> [IMOBenchRecord] {
        if FrontierMathFileIO.isDirectoryNoFollow(at: url) {
            let effectiveRoot = root ?? url
            let files = try FrontierMathFileIO.listRegularFiles(
                in: url, under: effectiveRoot, extensions: ["jsonl", "json", "csv"]
            )
            var all: [IMOBenchRecord] = []
            for file in files {
                let subset = IMOBenchSubset.infer(from: file.path)
                let data = try FrontierMathFileIO.readRegularFile(at: file, under: effectiveRoot)
                all += try parseByExtension(file.pathExtension.lowercased(), data: data, defaultSubset: subset)
            }
            guard !all.isEmpty else {
                throw BenchmarkError.invalidResponse("no imobench/aletheia JSONL or CSV datasets found under '\(url.path)'")
            }
            return all
        }
        let data = try FrontierMathFileIO.readRegularFile(at: url, under: root)
        let subset = IMOBenchSubset.infer(from: url.lastPathComponent)
        return try parseByExtension(url.pathExtension.lowercased(), data: data, defaultSubset: subset)
    }

    private static func parseByExtension(
        _ ext: String,
        data: Data,
        defaultSubset: IMOBenchSubset
    ) throws -> [IMOBenchRecord] {
        switch ext {
        case "csv":
            return try parseCSV(data, defaultSubset: defaultSubset)
        case "json":
            return try parseJSONArray(data, defaultSubset: defaultSubset)
        default:
            return try parseJSONL(data, defaultSubset: defaultSubset)
        }
    }

    private static func decodeRow(
        _ obj: [String: Any],
        rowIndex: Int,
        defaultSubset: IMOBenchSubset
    ) throws -> IMOBenchRecord {
        let id = firstString(obj, keys: ["id", "problem_id", "question_id", "uid"]) ?? "imo-\(rowIndex)"
        guard let problem = firstString(obj, keys: ["problem", "question", "prompt", "statement"]), !problem.isEmpty else {
            throw BenchmarkError.invalidResponse("imobench row \(rowIndex + 1) ('\(id)') is missing problem text")
        }
        let subsetHint = firstString(obj, keys: ["subset", "benchmark", "split", "track"])
        let subset = subsetHint.map(IMOBenchSubset.infer(from:)) ?? defaultSubset
        let answer = firstString(obj, keys: ["expected_answer", "short_answer", "final_answer", "answer", "target"])
        let solution = firstString(obj, keys: ["reference_solution", "solution", "proof", "model_solution"])
        let rubric = firstString(obj, keys: ["rubric", "grading_guidelines", "criteria"])
        let grade = firstString(obj, keys: ["grade", "label", "verdict"]) ?? numericString(obj["score"])
        let source = firstString(obj, keys: ["source", "category", "contest", "origin"])
        var record = IMOBenchRecord(
            id: id,
            subset: subset,
            problem: problem,
            expectedAnswer: answer,
            source: source
        )
        record.referenceSolution = solution
        record.rubric = rubric
        record.grade = grade
        return record
    }

    private static func firstString(_ obj: [String: Any], keys: [String]) -> String? {
        for key in keys {
            if let value = obj[key] as? String {
                let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { return trimmed }
            }
        }
        return nil
    }

    private static func numericString(_ raw: Any?) -> String? {
        if let number = raw as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() {
            return number.stringValue
        }
        return nil
    }
}
