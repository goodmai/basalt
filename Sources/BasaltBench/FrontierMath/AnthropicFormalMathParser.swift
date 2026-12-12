import Foundation

public struct PalomarProjectManifest: Sendable, Codable, Equatable {
    public var id: String
    public var name: String
    public var problem: String
    public var status: String
    public var leanVersion: String?
    public var challengeFile: String?
    public var solutionFile: String?
    public var comparatorFiles: [String]
    public var theoremSignatures: [String]
    public var comparatorPassed: Bool?

    public init(
        id: String,
        name: String,
        problem: String,
        status: String = "open",
        leanVersion: String? = nil
    ) {
        self.id = id
        self.name = name
        self.problem = problem
        self.status = status
        self.leanVersion = leanVersion
        self.challengeFile = nil
        self.solutionFile = nil
        self.comparatorFiles = []
        self.theoremSignatures = []
        self.comparatorPassed = nil
    }

    enum CodingKeys: String, CodingKey {
        case id, name, problem, status
        case leanVersion = "lean_version"
        case challengeFile = "challenge_file"
        case solutionFile = "solution_file"
        case comparatorFiles = "comparator_files"
        case theoremSignatures = "theorem_signatures"
        case comparatorPassed = "comparator_passed"
    }
}

public struct FormalMathReadmeProject: Sendable, Codable, Equatable {
    public var name: String
    public var path: String?
    public var status: String
    public var description: String

    public init(name: String, path: String? = nil, status: String = "", description: String = "") {
        self.name = name
        self.path = path
        self.status = status
        self.description = description
    }
}

public enum AnthropicFormalMathParser {
    public static func parseFormalizationYAML(_ yaml: String, fallbackID: String = "palomar") -> PalomarProjectManifest {
        var fields: [String: String] = [:]
        var comparators: [String] = []
        var inComparators = false
        for rawLine in yaml.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty || trimmed.hasPrefix("#") { continue }
            if trimmed.hasPrefix("- ") {
                if inComparators {
                    comparators.append(stripQuotes(String(trimmed.dropFirst(2))))
                }
                continue
            }
            guard let colon = trimmed.firstIndex(of: ":") else { continue }
            let key = String(trimmed[..<colon]).trimmingCharacters(in: .whitespaces).lowercased()
            let rawValue = String(trimmed[trimmed.index(after: colon)...]).trimmingCharacters(in: .whitespaces)
            inComparators = (key == "comparators" || key == "comparator_files") && rawValue.isEmpty
            if !rawValue.isEmpty {
                fields[key] = stripQuotes(rawValue)
            }
        }
        let id = fields["id"] ?? fields["slug"] ?? fallbackID
        let name = fields["name"] ?? fields["title"] ?? id
        let problem = fields["problem"] ?? fields["description"] ?? fields["statement"] ?? name
        let status = fields["status"] ?? "active"
        if let singleComp = fields["comparator"] ?? fields["comparator_file"] {
            comparators.append(singleComp)
        }
        var manifest = PalomarProjectManifest(
            id: id,
            name: name,
            problem: problem,
            status: status,
            leanVersion: fields["lean_version"] ?? fields["toolchain"]
        )
        manifest.challengeFile = fields["challenge"] ?? fields["challenge_file"]
        manifest.solutionFile = fields["solution"] ?? fields["solution_file"]
        manifest.comparatorFiles = comparators
        return manifest
    }

    public static func parseReadmeProjects(_ markdown: String) -> [FormalMathReadmeProject] {
        var projects: [FormalMathReadmeProject] = []
        var sawHeader = false
        for rawLine in markdown.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard line.hasPrefix("|"), line.hasSuffix("|") else {
                sawHeader = false
                continue
            }
            let cells = splitPipeRow(line)
            guard cells.count >= 2 else { continue }
            if cells.allSatisfy(isSeparatorCell) {
                sawHeader = true
                continue
            }
            if !sawHeader { continue }
            let (name, link) = parseMarkdownLinkCell(cells[0])
            guard !name.isEmpty else { continue }
            let status = cells.count >= 2 ? cells[1] : ""
            let description = cells.count >= 3 ? cells[2] : ""
            projects.append(FormalMathReadmeProject(name: name, path: link, status: status, description: description))
        }
        return projects
    }

    public static func parseComparatorJSON(_ data: Data, label: String = "comparator.json") throws -> (passed: Bool, summary: String) {
        let obj = try FrontierMathFileIO.parseJSONObject(data, label: label)
        if let flag = (obj["passed"] as? Bool) ?? (obj["ok"] as? Bool) ?? (obj["valid"] as? Bool) ?? (obj["verified"] as? Bool) {
            let summary = (obj["summary"] as? String) ?? (obj["message"] as? String) ?? (flag ? "passed" : "failed")
            return (flag, summary)
        }
        if let status = (obj["status"] as? String)?.lowercased() {
            let passed = status == "pass" || status == "passed" || status == "ok" || status == "verified"
            let summary = (obj["summary"] as? String) ?? status
            return (passed, summary)
        }
        throw BenchmarkError.invalidResponse("\(label): missing boolean passed/ok/valid or status field")
    }

    public static func extractLeanTheorems(_ leanSource: String) -> [String] {
        var declarations: [String] = []
        for rawLine in leanSource.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("theorem ") || trimmed.hasPrefix("lemma ") {
                declarations.append(trimmed)
            }
        }
        return declarations
    }

    public static func loadDirectory(at rootURL: URL) throws -> [PalomarProjectManifest] {
        guard FrontierMathFileIO.isDirectoryNoFollow(at: rootURL) else {
            throw BenchmarkError.invalidResponse("Anthropic formal-math root '\(rootURL.path)' must be a non-symlink directory")
        }
        var manifests: [PalomarProjectManifest] = []
        let yamlFiles = try FrontierMathFileIO.listRegularFiles(in: rootURL, under: rootURL, extensions: ["yaml", "yml"])
            .filter { $0.lastPathComponent.lowercased() == "formalization.yaml" || $0.lastPathComponent.lowercased() == "formalization.yml" }
        for yamlURL in yamlFiles {
            let projectDir = yamlURL.deletingLastPathComponent()
            let manifest = try loadProjectDirectory(projectDir, yamlURL: yamlURL, under: rootURL)
            manifests.append(manifest)
        }
        if manifests.isEmpty {
            let readmeURL = rootURL.appendingPathComponent("README.md")
            if FrontierMathFileIO.isRegularFileNoFollow(at: readmeURL) {
                let readme = try FrontierMathFileIO.readUTF8(at: readmeURL, under: rootURL)
                for item in parseReadmeProjects(readme) {
                    var manifest = PalomarProjectManifest(
                        id: slugify(item.name),
                        name: item.name,
                        problem: item.description.isEmpty ? item.name : item.description,
                        status: item.status.isEmpty ? "listed" : item.status
                    )
                    manifest.challengeFile = item.path
                    manifests.append(manifest)
                }
            }
        }
        return manifests
    }

    private static func loadProjectDirectory(_ projectDir: URL, yamlURL: URL, under rootURL: URL) throws -> PalomarProjectManifest {
        let yamlText = try FrontierMathFileIO.readUTF8(at: yamlURL, under: rootURL)
        var manifest = parseFormalizationYAML(yamlText, fallbackID: projectDir.lastPathComponent)
        let challengeName = manifest.challengeFile ?? "Challenge.lean"
        let challengeURL = projectDir.appendingPathComponent(challengeName)
        if FrontierMathFileIO.isRegularFileNoFollow(at: challengeURL) {
            let leanSource = try FrontierMathFileIO.readUTF8(at: challengeURL, under: rootURL)
            manifest.challengeFile = OpenAIMathParser.relativePath(of: challengeURL, under: rootURL)
            manifest.theoremSignatures = extractLeanTheorems(leanSource)
        }
        let solutionName = manifest.solutionFile ?? "Solution.lean"
        let solutionURL = projectDir.appendingPathComponent(solutionName)
        if FrontierMathFileIO.isRegularFileNoFollow(at: solutionURL) {
            manifest.solutionFile = OpenAIMathParser.relativePath(of: solutionURL, under: rootURL)
        }
        let jsonFiles = try FrontierMathFileIO.listRegularFiles(in: projectDir, under: rootURL, extensions: ["json"])
            .filter { $0.lastPathComponent.lowercased().hasPrefix("comparator") }
        var compPaths: [String] = []
        for compURL in jsonFiles {
            let rel = OpenAIMathParser.relativePath(of: compURL, under: rootURL)
            compPaths.append(rel)
            let data = try FrontierMathFileIO.readRegularFile(at: compURL, under: rootURL)
            let verdict = try parseComparatorJSON(data, label: rel)
            manifest.comparatorPassed = (manifest.comparatorPassed ?? true) && verdict.passed
        }
        if !compPaths.isEmpty { manifest.comparatorFiles = compPaths }
        return manifest
    }

    private static func stripQuotes(_ raw: String) -> String {
        let t = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.count >= 2 && ((t.hasPrefix("\"") && t.hasSuffix("\"")) || (t.hasPrefix("'") && t.hasSuffix("'"))) {
            return String(t.dropFirst().dropLast())
        }
        return t
    }

    private static func splitPipeRow(_ line: String) -> [String] {
        let inner = line.dropFirst().dropLast()
        return inner.split(separator: "|", omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespaces) }
    }

    private static func isSeparatorCell(_ cell: String) -> Bool {
        let stripped = cell.replacingOccurrences(of: ":", with: "").replacingOccurrences(of: "-", with: "")
        return !cell.isEmpty && stripped.isEmpty
    }

    private static func parseMarkdownLinkCell(_ cell: String) -> (name: String, path: String?) {
        if let open = cell.firstIndex(of: "["),
           let mid = cell.range(of: "](", range: open ..< cell.endIndex),
           let close = cell.range(of: ")", range: mid.upperBound ..< cell.endIndex) {
            let label = String(cell[cell.index(after: open) ..< mid.lowerBound]).trimmingCharacters(in: .whitespaces)
            let link = String(cell[mid.upperBound ..< close.lowerBound]).trimmingCharacters(in: .whitespaces)
            return (label, link.isEmpty ? nil : link)
        }
        return (cell.replacingOccurrences(of: "`", with: ""), nil)
    }

    private static func slugify(_ raw: String) -> String {
        let lower = raw.lowercased()
        let mapped = lower.map { ($0.isASCII && ($0.isLetter || $0.isNumber)) ? $0 : "-" }
        let collapsed = String(mapped).split(separator: "-").joined(separator: "-")
        return collapsed.isEmpty ? "project" : collapsed
    }
}
