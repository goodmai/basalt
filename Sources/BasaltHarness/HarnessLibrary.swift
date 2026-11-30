import Foundation
import BasaltCore
import Synchronization

public enum HarnessKnowledgeStatus: String, Codable, Sendable, Equatable {
    case staged
    case promoted
}

public struct HarnessKnowledgeEntry: Sendable, Equatable {
    public let slug: String
    public let topic: String
    public let domain: String
    public let content: String
    public let cue: String
    public let confidence: String
    public let attributions: [HarnessComponentAttribution]
    public let delta: [String: String]?
    public let createdAt: String
    public var status: HarnessKnowledgeStatus = .staged
}

extension HarnessKnowledgeEntry: Codable {
    enum CodingKeys: String, CodingKey {
        case slug, topic, domain, content, cue, confidence, attributions, delta, createdAt, status
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        slug = try container.decode(String.self, forKey: .slug)
        topic = try container.decode(String.self, forKey: .topic)
        domain = try container.decode(String.self, forKey: .domain)
        content = try container.decode(String.self, forKey: .content)
        cue = try container.decode(String.self, forKey: .cue)
        confidence = try container.decode(String.self, forKey: .confidence)
        attributions = try container.decode([HarnessComponentAttribution].self, forKey: .attributions)
        delta = try container.decodeIfPresent([String: String].self, forKey: .delta)
        createdAt = try container.decode(String.self, forKey: .createdAt)
        status = try container.decodeIfPresent(HarnessKnowledgeStatus.self, forKey: .status) ?? .promoted
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(slug, forKey: .slug)
        try container.encode(topic, forKey: .topic)
        try container.encode(domain, forKey: .domain)
        try container.encode(content, forKey: .content)
        try container.encode(cue, forKey: .cue)
        try container.encode(confidence, forKey: .confidence)
        try container.encode(attributions, forKey: .attributions)
        try container.encodeIfPresent(delta, forKey: .delta)
        try container.encode(createdAt, forKey: .createdAt)
        try container.encode(status, forKey: .status)
    }
}

struct HarnessKnowledgeDraft: Sendable {
    let topic: String
    let content: String
    let domain: String
    let cue: String
    let confidence: String
    var attributions: [HarnessComponentAttribution] = []
    var delta: [String: String]?
}

public struct HarnessLibraryLimits: Sendable, Equatable {
    public var maxTopicChars = 200
    public var maxCueChars = 500
    public var maxDomainChars = 64
    public var maxContentBytes = 32 * 1024
    public var maxDeltaBytes = 64 * 1024
    public var maxEntries = 1000
    public var maxLibraryBytes = 8 * 1024 * 1024

    public init() {}

    func validate(
        topic: String, cue: String, domain: String, content: String, confidence: String, delta: [String: String]?
    ) throws(HarnessLibraryError) {
        try Self.check(!topic.isEmpty && topic.count <= maxTopicChars, "topic must be 1...\(maxTopicChars) characters")
        try Self.check(cue.count <= maxCueChars, "cue must be at most \(maxCueChars) characters")
        try Self.check(domain.count <= maxDomainChars, "domain must be at most \(maxDomainChars) characters")
        try Self.check(!content.isEmpty && content.utf8.count <= maxContentBytes, "content must be 1...\(maxContentBytes) bytes")
        try Self.check(HarnessExperienceLibrary.confidences.contains(confidence), "confidence must be one of low, medium, high")
        if let token = HarnessLeakGuard.forbiddenToken(in: topic + "\n" + cue) {
            throw .invalidArgument("topic and cue reach the harness proposer and must not contain '\(token)'")
        }
        let deltaBytes = delta.map(HarnessExperienceLibrary.deltaBytes) ?? 0
        try Self.check(deltaBytes <= maxDeltaBytes, "harness delta must be at most \(maxDeltaBytes) bytes")
    }

    private static func check(_ condition: Bool, _ message: String) throws(HarnessLibraryError) {
        if !condition { throw .invalidArgument(message) }
    }
}

public enum HarnessLibraryError: Error, Equatable, CustomStringConvertible {
    case invalidArgument(String)
    case notFound(String)
    case full(String)
    case io(String)

    public var description: String {
        switch self {
        case .invalidArgument(let message), .notFound(let message), .full(let message), .io(let message): message
        }
    }
}

public struct HarnessExperienceLibrary: Sendable {
    public static let confidences: Set<String> = ["low", "medium", "high"]
    public static var defaultRoot: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".basalt/harness-library", isDirectory: true)
    }

    public let rootDirectory: URL
    public let limits: HarnessLibraryLimits
    private let logger = BasaltLogger(module: "HarnessLibrary")

    public init(rootDirectory: URL, limits: HarnessLibraryLimits = HarnessLibraryLimits()) {
        self.rootDirectory = rootDirectory
        self.limits = limits
    }

    var entriesURL: URL { rootDirectory.appendingPathComponent("entries.json") }

    @discardableResult
    public func addKnowledge(
        topic: String, content: String, domain: String = "general", cue: String = "", confidence: String = "medium"
    ) async throws -> HarnessKnowledgeEntry {
        try await addKnowledge(HarnessKnowledgeDraft(topic: topic, content: content, domain: domain, cue: cue, confidence: confidence))
    }

    func addKnowledge(_ draft: HarnessKnowledgeDraft) async throws -> HarnessKnowledgeEntry {
        let topic = Self.singleLine(draft.topic)
        let cue = Self.singleLine(draft.cue.isEmpty ? topic : draft.cue)
        let domainSlug = Self.slugify(draft.domain.isEmpty ? "general" : draft.domain)
        try limits.validate(
            topic: topic, cue: cue, domain: draft.domain, content: draft.content, confidence: draft.confidence, delta: draft.delta)
        return try await onWriterQueue { try withLock {
            var entries = try loadEntries(quarantineCorrupt: true)
            guard entries.count < limits.maxEntries else {
                throw HarnessLibraryError.full("library holds the maximum of \(limits.maxEntries) entries")
            }
            let domainDir = rootDirectory.appendingPathComponent(domainSlug, isDirectory: true)
            let slug = uniqueSlug(Self.slugify(topic), domain: domainSlug, entries: entries, domainDir: domainDir)
            let entry = HarnessKnowledgeEntry(
                slug: slug, topic: topic, domain: domainSlug, content: draft.content, cue: cue,
                confidence: draft.confidence, attributions: draft.attributions, delta: draft.delta,
                createdAt: ISO8601DateFormatter().string(from: Date()),
                status: .staged
            )
            entries.append(entry)
            let encoded = try Self.encoder.encode(entries)
            guard encoded.count <= limits.maxLibraryBytes else {
                throw HarnessLibraryError.full("library would exceed \(limits.maxLibraryBytes) bytes")
            }

            let taskDir = domainDir.appendingPathComponent("harnesses/\(slug)", isDirectory: true)
            do {
                try FileManager.default.createDirectory(at: taskDir, withIntermediateDirectories: true)
                try Data(Self.renderExperience(entry).utf8).write(to: taskDir.appendingPathComponent("EXPERIENCE.md"), options: .atomic)
                try encoded.write(to: entriesURL, options: .atomic)
            } catch {
                try? FileManager.default.removeItem(at: taskDir)
                throw HarnessLibraryError.io("cannot write the library: \(error.localizedDescription)")
            }
            let index = Self.renderIndex(domain: domainSlug, entries: entries.filter { $0.domain == domainSlug && $0.status == .promoted })
            do {
                try Data(index.utf8).write(to: domainDir.appendingPathComponent("INDEX.md"), options: .atomic)
            } catch {
                logger.warn("INDEX.md for \(domainSlug) not updated: \(error.localizedDescription)")
            }
            return entry
        } }
    }

    @concurrent public func query(_ text: String? = nil, domain: String? = nil, includeStaged: Bool = false) async throws -> [HarnessKnowledgeEntry] {
        let needle = text?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        let domainSlug = domain.flatMap { $0.isEmpty ? nil : Self.slugify($0) }
        return try loadEntries(quarantineCorrupt: false).filter { entry in
            if !includeStaged, entry.status != .promoted { return false }
            if let domainSlug, entry.domain != domainSlug { return false }
            return needle.isEmpty || [entry.topic, entry.cue, entry.content].contains { $0.lowercased().contains(needle) }
        }
    }

    public func index(domain: String, includeStaged: Bool = false) async throws -> String {
        let domainSlug = Self.slugify(domain)
        let indexable = try await query(domain: domainSlug, includeStaged: includeStaged)
            .filter { HarnessLeakGuard.forbiddenToken(in: $0.topic + "\n" + $0.cue) == nil }
        return Self.renderIndex(domain: domainSlug, entries: indexable)
    }

    private actor WriterLane {
        func run<T: Sendable>(_ body: @Sendable () throws -> T) throws -> T { try body() }
    }

    private static let lanes = Mutex<[String: WriterLane]>([:])

    private static func lane(for root: URL) -> WriterLane {
        let key = root.standardizedFileURL.path
        return lanes.withLock { lanes in
            if let lane = lanes[key] { return lane }
            let lane = WriterLane()
            lanes[key] = lane
            return lane
        }
    }

    private func onWriterQueue<T: Sendable>(_ body: @escaping @Sendable () throws -> T) async throws -> T {
        try await Self.lane(for: rootDirectory).run(body)
    }

    private func withLock<T>(_ body: () throws -> T) throws -> T {
        do {
            try FileManager.default.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        } catch {
            throw HarnessLibraryError.io("cannot create \(rootDirectory.path): \(error.localizedDescription)")
        }
        let descriptor = open(rootDirectory.appendingPathComponent(".lock").path, O_CREAT | O_RDWR, 0o600)
        guard descriptor >= 0 else { throw HarnessLibraryError.io("cannot open the library lock: errno \(errno)") }
        defer { close(descriptor) }
        guard flock(descriptor, LOCK_EX) == 0 else { throw HarnessLibraryError.io("cannot lock the library: errno \(errno)") }
        defer { flock(descriptor, LOCK_UN) }
        return try body()
    }

    private func loadEntries(quarantineCorrupt: Bool) throws -> [HarnessKnowledgeEntry] {
        guard FileManager.default.fileExists(atPath: entriesURL.path) else { return [] }
        let data: Data
        do {
            data = try Data(contentsOf: entriesURL)
        } catch {
            throw HarnessLibraryError.io("cannot read \(entriesURL.path): \(error.localizedDescription)")
        }
        if let entries = try? JSONDecoder().decode([HarnessKnowledgeEntry].self, from: data) {
            return entries
        }
        guard quarantineCorrupt else {
            throw HarnessLibraryError.io("\(entriesURL.path) is not a valid entry list; the next write moves it aside")
        }
        let quarantine = rootDirectory.appendingPathComponent("entries.json.corrupt-\(Int(Date().timeIntervalSince1970))-\(UUID().uuidString.prefix(8))")
        do {
            try FileManager.default.moveItem(at: entriesURL, to: quarantine)
        } catch {
            throw HarnessLibraryError.io("\(entriesURL.path) is corrupt and cannot be moved aside: \(error.localizedDescription)")
        }
        logger.warn("\(entriesURL.path) is not a valid entry list; moved to \(quarantine.lastPathComponent), starting an empty library")
        return []
    }

    private func uniqueSlug(_ base: String, domain: String, entries: [HarnessKnowledgeEntry], domainDir: URL) -> String {
        let taken = Set(entries.filter { $0.domain == domain }.map(\.slug))
        var candidate = base
        var counter = 2
        while taken.contains(candidate)
            || FileManager.default.fileExists(atPath: domainDir.appendingPathComponent("harnesses/\(candidate)").path) {
            candidate = "\(base)-\(counter)"
            counter += 1
        }
        return candidate
    }

    private static let encoder: JSONEncoder = {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return encoder
    }()
}

extension HarnessExperienceLibrary {
    static func deltaBytes(_ delta: [String: String]) -> Int {
        delta.reduce(0) { $0 + $1.key.utf8.count + $1.value.utf8.count }
    }

    static func singleLine(_ text: String) -> String {
        let scalars = text.unicodeScalars.map { CharacterSet.controlCharacters.union(.newlines).contains($0) ? " " : Character($0) }
        return String(scalars).split(separator: " ", omittingEmptySubsequences: true).joined(separator: " ")
    }

    public static func slugify(_ input: String) -> String {
        var slug = ""
        for scalar in input.lowercased().unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar), scalar.isASCII {
                slug.unicodeScalars.append(scalar)
            } else if !slug.isEmpty, !slug.hasSuffix("-") {
                slug += "-"
            }
        }
        let trimmed = String(slug.prefix(64)).trimmingCharacters(in: CharacterSet(charactersIn: "-"))
        return trimmed.isEmpty ? "entry" : trimmed
    }

    static func yamlString(_ text: String) -> String {
        let data = (try? JSONEncoder().encode(singleLine(text))) ?? Data("\"\"".utf8)
        return String(decoding: data, as: UTF8.self)
    }

    static func fenced(_ text: String) -> String {
        let longestRun = text.split(whereSeparator: { $0 != "`" }).map(\.count).max() ?? 0
        let fence = String(repeating: "`", count: max(3, longestRun + 1))
        return "\(fence)text\n\(text)\n\(fence)"
    }

    static func renderExperience(_ entry: HarnessKnowledgeEntry) -> String {
        var lines = [
            "---",
            "topic: \(yamlString(entry.topic))",
            "domain: \(yamlString(entry.domain))",
            "cue: \(yamlString(entry.cue))",
            "confidence: \(yamlString(entry.confidence))",
            "status: \(yamlString(entry.status.rawValue))",
            "created_at: \(yamlString(entry.createdAt))",
            "---",
            "",
            "# \(entry.topic)",
            "",
            fenced(entry.content)
        ]
        if !entry.attributions.isEmpty {
            lines += ["", "## Component attribution", "", "| candidate | component | paths | verdict |", "|---|---|---|---|"]
            lines += entry.attributions.map { attribution in
                let paths = attribution.paths.map { $0.replacingOccurrences(of: "|", with: "\\|") }.joined(separator: ", ")
                return "| \(attribution.candidateId) | \(attribution.component.rawValue) | \(paths) | \(attribution.verdict.rawValue) |"
            }
        }
        return lines.joined(separator: "\n") + "\n"
    }

    static func renderIndex(domain: String, entries: [HarnessKnowledgeEntry]) -> String {
        var lines = ["# Experience Library index (\(domain))", ""]
        lines += entries.map { entry in
            "- [\(entry.confidence)] \(entry.topic) | cue: \(entry.cue) | harnesses/\(entry.slug)/EXPERIENCE.md"
        }
        return lines.joined(separator: "\n") + "\n"
    }
}

extension HarnessExperienceLibrary {
    @discardableResult
    public func promote(id: String) async throws -> HarnessKnowledgeEntry {
        try await setStatus(.promoted, for: id)
    }

    @discardableResult
    public func demote(id: String) async throws -> HarnessKnowledgeEntry {
        try await setStatus(.staged, for: id)
    }

    private static func entryIndex(for rawId: String, in entries: [HarnessKnowledgeEntry]) throws -> Int {
        let id = rawId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !id.isEmpty else { throw HarnessLibraryError.invalidArgument("entry id must not be empty") }
        let matches = id.contains("/")
            ? entries.indices.filter { "\(entries[$0].domain)/\(entries[$0].slug)" == id }
            : entries.indices.filter { entries[$0].slug == id }
        if matches.isEmpty { throw HarnessLibraryError.notFound("entry '\(id)' not found") }
        if matches.count > 1 { throw HarnessLibraryError.invalidArgument("ambiguous entry id '\(id)'; qualify as <domain>/<slug>") }
        return matches[0]
    }

    private func setStatus(_ status: HarnessKnowledgeStatus, for id: String) async throws -> HarnessKnowledgeEntry {
        try await onWriterQueue { try withLock {
            var entries = try loadEntries(quarantineCorrupt: false)
            let index = try Self.entryIndex(for: id, in: entries)
            if entries[index].status == status { return entries[index] }
            entries[index].status = status
            let updated = entries[index]
            try persistStatusChange(entries: entries, updated: updated)
            return updated
        } }
    }

    private func persistStatusChange(entries: [HarnessKnowledgeEntry], updated: HarnessKnowledgeEntry) throws {
        let encoded = try Self.encoder.encode(entries)
        guard encoded.count <= limits.maxLibraryBytes else {
            throw HarnessLibraryError.full("library would exceed \(limits.maxLibraryBytes) bytes")
        }
        let domainDir = rootDirectory.appendingPathComponent(updated.domain, isDirectory: true)
        let taskDir = domainDir.appendingPathComponent("harnesses/\(updated.slug)", isDirectory: true)
        do {
            try encoded.write(to: entriesURL, options: .atomic)
            if FileManager.default.fileExists(atPath: taskDir.path) {
                try Data(Self.renderExperience(updated).utf8).write(to: taskDir.appendingPathComponent("EXPERIENCE.md"), options: .atomic)
            }
        } catch {
            throw HarnessLibraryError.io("cannot write the library: \(error.localizedDescription)")
        }
        let domainIndex = Self.renderIndex(domain: updated.domain, entries: entries.filter { $0.domain == updated.domain && $0.status == .promoted })
        if FileManager.default.fileExists(atPath: domainDir.path) {
            do {
                try Data(domainIndex.utf8).write(to: domainDir.appendingPathComponent("INDEX.md"), options: .atomic)
            } catch {
                logger.warn("INDEX.md for \(updated.domain) not updated: \(error.localizedDescription)")
            }
        }
    }
}
