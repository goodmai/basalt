import Foundation

public struct OpenAIManuscriptEntry: Sendable, Codable, Equatable {
    public var number: String
    public var title: String
    public var summary: String
    public var preprintLinks: [String]

    public init(number: String, title: String, summary: String, preprintLinks: [String] = []) {
        self.number = number
        self.title = title
        self.summary = summary
        self.preprintLinks = preprintLinks
    }

    enum CodingKeys: String, CodingKey {
        case number, title, summary
        case preprintLinks = "preprint_links"
    }
}

public struct OpenAIMathTaskDescriptor: Sendable, Codable, Equatable {
    public enum Kind: String, Sendable, Codable, Equatable {
        case manuscript
        case lean
        case reasoningTrace = "reasoning_trace"
    }

    public var id: String
    public var kind: Kind
    public var title: String
    public var prompt: String
    public var relativePath: String?
    public var expected: String?

    public init(
        id: String,
        kind: Kind,
        title: String,
        prompt: String,
        relativePath: String? = nil,
        expected: String? = nil
    ) {
        self.id = id
        self.kind = kind
        self.title = title
        self.prompt = prompt
        self.relativePath = relativePath
        self.expected = expected
    }

    enum CodingKeys: String, CodingKey {
        case id, kind, title, prompt, expected
        case relativePath = "relative_path"
    }
}

public enum OpenAIMathParser {
    public static func parseContentsMarkdown(_ markdown: String) -> [OpenAIManuscriptEntry] {
        var entries: [OpenAIManuscriptEntry] = []
        var active: OpenAIManuscriptEntry?
        for rawLine in markdown.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if let parsed = parseEntryHeader(line) {
                if let current = active { entries.append(current) }
                active = parsed
                continue
            }
            if line.hasPrefix("#") {
                if let current = active {
                    entries.append(current)
                    active = nil
                }
                continue
            }
            if !line.isEmpty, var current = active {
                let extraLinks = extractLinks(from: line)
                if !extraLinks.isEmpty {
                    current.preprintLinks = deduplicated(current.preprintLinks + extraLinks)
                }
                current.summary = current.summary.isEmpty ? line : "\(current.summary) \(line)"
                active = current
            }
        }
        if let current = active { entries.append(current) }
        return entries
    }

    private static func parseEntryHeader(_ line: String) -> OpenAIManuscriptEntry? {
        var working = line
        if working.hasPrefix("- ") || working.hasPrefix("* ") {
            working = String(working.dropFirst(2)).trimmingCharacters(in: .whitespaces)
        }
        guard working.hasPrefix("**"),
              let closing = working.range(of: "**", range: working.index(working.startIndex, offsetBy: 2) ..< working.endIndex) else {
            return nil
        }
        let boldStart = working.index(working.startIndex, offsetBy: 2)
        let boldContent = String(working[boldStart ..< closing.lowerBound]).trimmingCharacters(in: .whitespaces)
        guard let dot = boldContent.firstIndex(of: ".") else { return nil }
        let numberPart = String(boldContent[..<dot]).trimmingCharacters(in: .whitespaces)
        guard !numberPart.isEmpty, numberPart.allSatisfy(\.isASCII), numberPart.allSatisfy(\.isNumber) else {
            return nil
        }
        var title = String(boldContent[boldContent.index(after: dot)...]).trimmingCharacters(in: .whitespaces)
        if title.hasSuffix(".") {
            title = String(title.dropLast()).trimmingCharacters(in: .whitespaces)
        }
        guard !title.isEmpty else { return nil }
        let rest = String(working[closing.upperBound...]).trimmingCharacters(in: .whitespaces)
        let links = extractLinks(from: line)
        return OpenAIManuscriptEntry(number: numberPart, title: title, summary: rest, preprintLinks: links)
    }

    static func extractLinks(from text: String) -> [String] {
        var links: [String] = []
        var cursor = text.startIndex
        while let openBracket = text.range(of: "](", range: cursor ..< text.endIndex) {
            guard let closeParen = text.range(of: ")", range: openBracket.upperBound ..< text.endIndex) else {
                break
            }
            let target = String(text[openBracket.upperBound ..< closeParen.lowerBound])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !target.isEmpty { links.append(target) }
            cursor = closeParen.upperBound
        }
        return deduplicated(links)
    }

    private static func deduplicated(_ values: [String]) -> [String] {
        var seen: Set<String> = []
        var ordered: [String] = []
        for value in values where seen.insert(value).inserted {
            ordered.append(value)
        }
        return ordered
    }

    public static func parseLeanTask(id: String, source: String, relativePath: String) -> OpenAIMathTaskDescriptor {
        let signatures = source
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { $0.hasPrefix("theorem ") || $0.hasPrefix("lemma ") || $0.hasPrefix("def ") }
        let title = signatures.first ?? id
        let snippet = String(source.prefix(1600))
        return OpenAIMathTaskDescriptor(
            id: id,
            kind: .lean,
            title: title,
            prompt: "Complete or verify this OpenAI math Lean 4 artifact (\(relativePath)):\n\(snippet)",
            relativePath: relativePath
        )
    }

    public static func loadDirectory(at rootURL: URL) throws -> [OpenAIMathTaskDescriptor] {
        guard FrontierMathFileIO.isDirectoryNoFollow(at: rootURL) else {
            throw BenchmarkError.invalidResponse("OpenAI math dataset root '\(rootURL.path)' must be a non-symlink directory")
        }
        var tasks: [OpenAIMathTaskDescriptor] = []
        let contentsURL = rootURL.appendingPathComponent("CONTENTS.md")
        if FrontierMathFileIO.isRegularFileNoFollow(at: contentsURL) {
            let markdown = try FrontierMathFileIO.readUTF8(at: contentsURL, under: rootURL)
            for entry in parseContentsMarkdown(markdown) {
                let prompt = "Summarize the proof strategy and key claim for manuscript \(entry.number) (\(entry.title)): \(entry.summary)"
                tasks.append(OpenAIMathTaskDescriptor(
                    id: "openai-math-\(entry.number)",
                    kind: .manuscript,
                    title: entry.title,
                    prompt: prompt,
                    relativePath: entry.preprintLinks.first ?? "CONTENTS.md"
                ))
            }
        }
        try appendLeanTasks(under: rootURL, into: &tasks)
        try appendReasoningTraceTasks(under: rootURL, into: &tasks)
        return tasks
    }

    private static func appendLeanTasks(under rootURL: URL, into tasks: inout [OpenAIMathTaskDescriptor]) throws {
        let leanDir = rootURL.appendingPathComponent("lean")
        let files = try FrontierMathFileIO.listRegularFiles(in: leanDir, under: rootURL, extensions: ["lean"])
        for file in files {
            let rel = relativePath(of: file, under: rootURL)
            let source = try FrontierMathFileIO.readUTF8(at: file, under: rootURL)
            let id = "openai-lean-\(file.deletingPathExtension().lastPathComponent)"
            tasks.append(parseLeanTask(id: id, source: source, relativePath: rel))
        }
    }

    private static func appendReasoningTraceTasks(under rootURL: URL, into tasks: inout [OpenAIMathTaskDescriptor]) throws {
        let traceDir = rootURL.appendingPathComponent("reasoning_traces")
        let files = try FrontierMathFileIO.listRegularFiles(
            in: traceDir, under: rootURL, extensions: ["json", "jsonl", "md", "txt"]
        )
        for file in files {
            let rel = relativePath(of: file, under: rootURL)
            let data = try FrontierMathFileIO.readRegularFile(at: file, under: rootURL)
            let stem = file.deletingPathExtension().lastPathComponent
            if file.pathExtension.lowercased() == "json",
               let obj = try? FrontierMathFileIO.parseJSONObject(data, label: rel) {
                let prompt = (obj["prompt"] as? String) ?? (obj["problem"] as? String) ?? String(decoding: data.prefix(1200), as: UTF8.self)
                let expected = (obj["expected"] as? String) ?? (obj["answer"] as? String)
                let title = (obj["title"] as? String) ?? stem
                tasks.append(OpenAIMathTaskDescriptor(
                    id: "openai-trace-\(stem)", kind: .reasoningTrace, title: title,
                    prompt: prompt, relativePath: rel, expected: expected
                ))
            } else {
                let snippet = String(decoding: data.prefix(1200), as: UTF8.self)
                tasks.append(OpenAIMathTaskDescriptor(
                    id: "openai-trace-\(stem)", kind: .reasoningTrace, title: stem,
                    prompt: snippet, relativePath: rel
                ))
            }
        }
    }

    static func relativePath(of file: URL, under root: URL) -> String {
        let rootPath = root.standardizedFileURL.path
        let prefix = rootPath.hasSuffix("/") ? rootPath : rootPath + "/"
        let full = file.standardizedFileURL.path
        return full.hasPrefix(prefix) ? String(full.dropFirst(prefix.count)) : file.lastPathComponent
    }
}
