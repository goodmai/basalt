import Foundation

public struct AlphaEvolveProblemStatus: Sendable, Codable, Equatable {
    public var id: String
    public var name: String
    public var category: String?
    public var bestKnownBound: String?
    public var alphaEvolveBound: String?
    public var status: String
    public var improved: Bool

    public init(
        id: String,
        name: String,
        status: String = "open",
        improved: Bool = false,
        category: String? = nil
    ) {
        self.id = id
        self.name = name
        self.category = category
        self.bestKnownBound = nil
        self.alphaEvolveBound = nil
        self.status = status
        self.improved = improved
    }

    enum CodingKeys: String, CodingKey {
        case id, name, category, status, improved
        case bestKnownBound = "best_known_bound"
        case alphaEvolveBound = "alphaevolve_bound"
    }
}

public struct AlphaEvolveTensorSpec: Sendable, Codable, Equatable {
    public var id: String
    public var matrixShape: String
    public var rank: Int
    public var field: String?
    public var omegaExponent: Double?

    public init(id: String, matrixShape: String, rank: Int, field: String? = nil, omegaExponent: Double? = nil) {
        self.id = id
        self.matrixShape = matrixShape
        self.rank = rank
        self.field = field
        self.omegaExponent = omegaExponent
    }

    enum CodingKeys: String, CodingKey {
        case id, rank, field
        case matrixShape = "matrix_shape"
        case omegaExponent = "omega_exponent"
    }
}

public struct FormalConjectureDecl: Sendable, Codable, Equatable {
    public var name: String
    public var kind: String
    public var signature: String
    public var relativePath: String?
    public var hasSorry: Bool

    public init(name: String, kind: String, signature: String, relativePath: String? = nil, hasSorry: Bool = false) {
        self.name = name
        self.kind = kind
        self.signature = signature
        self.relativePath = relativePath
        self.hasSorry = hasSorry
    }

    enum CodingKeys: String, CodingKey {
        case name, kind, signature
        case relativePath = "relative_path"
        case hasSorry = "has_sorry"
    }
}

public enum DeepMindAlphaEvolveParser {
    public static func parseStatusJSON(_ data: Data) throws -> [AlphaEvolveProblemStatus] {
        let raw: Any
        do {
            raw = try JSONSerialization.jsonObject(with: data, options: [])
        } catch {
            throw BenchmarkError.invalidResponse("alphaevolve status.json malformed: \(error.localizedDescription)")
        }
        if let list = raw as? [[String: Any]] {
            return list.enumerated().map { decodeProblem($0.element, fallbackID: "problem-\($0.offset)") }
        }
        guard let dict = raw as? [String: Any] else {
            throw BenchmarkError.invalidResponse("alphaevolve status.json must be a JSON object or array")
        }
        if let problems = dict["problems"] as? [[String: Any]] {
            return problems.enumerated().map { decodeProblem($0.element, fallbackID: "problem-\($0.offset)") }
        }
        var results: [AlphaEvolveProblemStatus] = []
        for key in dict.keys.sorted() {
            if let entry = dict[key] as? [String: Any] {
                results.append(decodeProblem(entry, fallbackID: key))
            } else if let text = dict[key] as? String {
                results.append(AlphaEvolveProblemStatus(id: key, name: key, status: text, improved: text.lowercased().contains("improv")))
            }
        }
        guard !results.isEmpty else {
            throw BenchmarkError.invalidResponse("alphaevolve status.json contained no problem records")
        }
        return results
    }

    public static func parseMatmulDecompositions(_ data: Data, fallbackID: String = "matmul") throws -> [AlphaEvolveTensorSpec] {
        let raw: Any
        do {
            raw = try JSONSerialization.jsonObject(with: data, options: [])
        } catch {
            throw BenchmarkError.invalidResponse("alphaevolve matmul JSON malformed: \(error.localizedDescription)")
        }
        if let list = raw as? [[String: Any]] {
            return try list.enumerated().map { try decodeTensor($0.element, fallbackID: "\(fallbackID)-\($0.offset)") }
        }
        if let obj = raw as? [String: Any] {
            if let list = obj["decompositions"] as? [[String: Any]] {
                return try list.enumerated().map { try decodeTensor($0.element, fallbackID: "\(fallbackID)-\($0.offset)") }
            }
            return [try decodeTensor(obj, fallbackID: fallbackID)]
        }
        throw BenchmarkError.invalidResponse("alphaevolve matmul JSON must be an object or array")
    }

    public static func parseFormalConjecturesLean(_ source: String, relativePath: String? = nil) -> [FormalConjectureDecl] {
        let lines = source.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).map(String.init)
        var decls: [FormalConjectureDecl] = []
        for (idx, rawLine) in lines.enumerated() {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            guard let (kind, name) = parseDeclHeader(trimmed) else { continue }
            let bodyEnd = nextDeclIndex(lines: lines, after: idx)
            let bodySlice = lines[idx ..< bodyEnd].joined(separator: "\n")
            let hasSorry = containsWord("sorry", in: bodySlice)
            decls.append(FormalConjectureDecl(
                name: name, kind: kind, signature: trimmed, relativePath: relativePath, hasSorry: hasSorry
            ))
        }
        return decls
    }

    public static func loadDirectory(at rootURL: URL) throws -> (
        problems: [AlphaEvolveProblemStatus],
        tensors: [AlphaEvolveTensorSpec],
        conjectures: [FormalConjectureDecl]
    ) {
        guard FrontierMathFileIO.isDirectoryNoFollow(at: rootURL) else {
            throw BenchmarkError.invalidResponse("AlphaEvolve dataset root '\(rootURL.path)' must be a non-symlink directory")
        }
        var problems: [AlphaEvolveProblemStatus] = []
        let statusURL = rootURL.appendingPathComponent("status.json")
        if FrontierMathFileIO.isRegularFileNoFollow(at: statusURL) {
            problems = try parseStatusJSON(FrontierMathFileIO.readRegularFile(at: statusURL, under: rootURL))
        }
        var tensors: [AlphaEvolveTensorSpec] = []
        for folder in ["matmul_tensor_decompositions", "omega"] {
            let dir = rootURL.appendingPathComponent(folder)
            let files = try FrontierMathFileIO.listRegularFiles(in: dir, under: rootURL, extensions: ["json"])
            for file in files {
                let data = try FrontierMathFileIO.readRegularFile(at: file, under: rootURL)
                let stem = file.deletingPathExtension().lastPathComponent
                tensors += try parseMatmulDecompositions(data, fallbackID: stem)
            }
        }
        var conjectures: [FormalConjectureDecl] = []
        let conjDir = rootURL.appendingPathComponent("FormalConjectures")
        let leanRoot = FrontierMathFileIO.isDirectoryNoFollow(at: conjDir) ? conjDir : rootURL
        let leanFiles = try FrontierMathFileIO.listRegularFiles(in: leanRoot, under: rootURL, extensions: ["lean"])
        for file in leanFiles {
            let text = try FrontierMathFileIO.readUTF8(at: file, under: rootURL)
            let rel = OpenAIMathParser.relativePath(of: file, under: rootURL)
            conjectures += parseFormalConjecturesLean(text, relativePath: rel)
        }
        return (problems, tensors, conjectures)
    }

    private static func decodeProblem(_ obj: [String: Any], fallbackID: String) -> AlphaEvolveProblemStatus {
        let id = stringValue(obj["id"]) ?? fallbackID
        let name = stringValue(obj["name"]) ?? stringValue(obj["title"]) ?? id
        let category = stringValue(obj["category"]) ?? stringValue(obj["domain"])
        let bestKnown = stringValue(obj["best_known_bound"]) ?? stringValue(obj["best_known"]) ?? stringValue(obj["baseline"])
        let aeBound = stringValue(obj["alphaevolve_bound"]) ?? stringValue(obj["new_bound"]) ?? stringValue(obj["bound"])
        let status = stringValue(obj["status"]) ?? "tracked"
        let improved = (obj["improved"] as? Bool) ?? status.lowercased().contains("improv")
        var item = AlphaEvolveProblemStatus(
            id: id, name: name, status: status, improved: improved, category: category
        )
        item.bestKnownBound = bestKnown
        item.alphaEvolveBound = aeBound
        return item
    }

    private static func decodeTensor(_ obj: [String: Any], fallbackID: String) throws -> AlphaEvolveTensorSpec {
        let id = stringValue(obj["id"]) ?? fallbackID
        let shape = extractShape(obj)
        guard let rank = intValue(obj["rank"]) ?? intValue(obj["num_multiplications"]) ?? intValue(obj["multiplications"]),
              rank > 0 else {
            throw BenchmarkError.invalidResponse("matmul tensor '\(id)' missing positive integer rank")
        }
        let field = stringValue(obj["field"]) ?? stringValue(obj["ring"])
        let omega = doubleValue(obj["omega"]) ?? doubleValue(obj["omega_exponent"]) ?? doubleValue(obj["exponent"])
        return AlphaEvolveTensorSpec(id: id, matrixShape: shape, rank: rank, field: field, omegaExponent: omega)
    }

    private static func extractShape(_ obj: [String: Any]) -> String {
        if let s = stringValue(obj["shape"]) ?? stringValue(obj["matrix_shape"]) { return s }
        if let dims = obj["dims"] as? [Any] {
            let ints = dims.compactMap(intValue)
            if !ints.isEmpty { return ints.map(String.init).joined(separator: "x") }
        }
        if let m = intValue(obj["m"]), let n = intValue(obj["n"]), let p = intValue(obj["p"]) {
            return "\(m)x\(n)x\(p)"
        }
        return "unknown"
    }

    private static func parseDeclHeader(_ line: String) -> (kind: String, name: String)? {
        for keyword in ["theorem ", "conjecture ", "lemma "] {
            if line.hasPrefix(keyword) {
                let rest = line.dropFirst(keyword.count).trimmingCharacters(in: .whitespaces)
                let name = String(rest.prefix { !$0.isWhitespace && $0 != ":" && $0 != "(" && $0 != "{" && $0 != "[" })
                if !name.isEmpty {
                    return (String(keyword.dropLast()), name)
                }
            }
        }
        return nil
    }

    private static func nextDeclIndex(lines: [String], after idx: Int) -> Int {
        var cursor = idx + 1
        while cursor < lines.count {
            let t = lines[cursor].trimmingCharacters(in: .whitespaces)
            if parseDeclHeader(t) != nil || t.hasPrefix("end ") { return cursor }
            cursor += 1
        }
        return lines.count
    }

    private static func containsWord(_ word: String, in text: String) -> Bool {
        let tokens = text.split { !($0.isLetter || $0.isNumber || $0 == "_") }
        return tokens.contains { $0 == word }
    }

    private static func stringValue(_ raw: Any?) -> String? {
        if let s = raw as? String {
            let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : trimmed
        }
        if let n = raw as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() {
            return n.stringValue
        }
        return nil
    }

    private static func intValue(_ raw: Any?) -> Int? {
        if let n = raw as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() {
            let v = n.intValue
            return Double(v) == n.doubleValue ? v : nil
        }
        return nil
    }

    private static func doubleValue(_ raw: Any?) -> Double? {
        if let n = raw as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.doubleValue.isFinite {
            return n.doubleValue
        }
        return nil
    }
}
