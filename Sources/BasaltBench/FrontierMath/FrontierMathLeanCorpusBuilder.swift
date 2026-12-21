import Darwin
import Foundation
import BasaltCore

public struct LeanVerificationCommand: Sendable, Codable, Equatable {
    public var recordID: String
    public var relativePath: String
    public var backend: FormalVerifierBackend
    public var tier: FormalVerificationTier
    public var executable: String
    public var arguments: [String]
    public var timeoutSeconds: Double

    enum CodingKeys: String, CodingKey {
        case backend, tier, executable, arguments
        case recordID = "record_id", relativePath = "relative_path", timeoutSeconds = "timeout_seconds"
    }

    public static func make(recordID: String, relativePath: String, outputDirectory: String) -> LeanVerificationCommand {
        let backend = FormalVerifierBackend.lean4
        let tier = backend.defaultTier
        return LeanVerificationCommand(
            recordID: recordID, relativePath: relativePath, backend: backend, tier: tier,
            executable: backend.executableCandidates.first ?? "lean",
            arguments: backend.invocationArguments(entryFile: relativePath, outputDir: outputDirectory, allowUnsafeCode: false, extraArguments: []),
            timeoutSeconds: tier.recommendedTimeoutSeconds
        )
    }
}

public struct LeanCorpusBuildOptions: Sendable, Codable, Equatable {
    public var repoID: String?
    public var customRepoName: String?
    public var spdxLicense: String?
    public var commitSHA: String?
    public var policy: LeanHygienePolicy
    public var includeConjectures: Bool
    public var selectedTracks: Set<LeanCorpusTrack>
    public var splitRatios: LeanSplitRatios
    public var emitVerificationManifest: Bool
    public var maxFileCount: Int = 2048
    public var maxFileBytes: Int = 2 * 1024 * 1024
    public var maxTotalBytes: Int = 64 * 1024 * 1024
    public var maxEmittedBytes: Int = 64 * 1024 * 1024
    public var maxRecordCount: Int = 50_000

    public init(
        repoID: String? = nil,
        policy: LeanHygienePolicy = LeanHygienePolicy(),
        includeConjectures: Bool = false,
        selectedTracks: Set<LeanCorpusTrack> = [.verifiedProofSFT, .conjectureRLVR],
        splitRatios: LeanSplitRatios = LeanSplitRatios(),
        emitVerificationManifest: Bool = false
    ) {
        self.repoID = repoID
        self.policy = policy
        self.includeConjectures = includeConjectures
        self.selectedTracks = selectedTracks
        self.splitRatios = splitRatios
        self.emitVerificationManifest = emitVerificationManifest
    }
}

public struct LeanCorpusBuildStats: Sendable, Codable, Equatable {
    public var repoID: String
    public var repo: String
    public var spdxLicense: String
    public var scannedFiles: Int
    public var pairedProjects: Int
    public var parsedDeclarations: Int
    public var emittedRecords: Int
    public var sftRecords: Int
    public var rlvrRecords: Int
    public var preferenceRecords: Int
    public var hygieneRejected: Int
    public var skippedSymlinks: Int
    public var skippedNonRegular: Int
    public var splitCounts: [String: Int]
    public var rejectionReasons: [String: Int]

    enum CodingKeys: String, CodingKey {
        case repo, repoID = "repo_id", spdxLicense = "spdx_license"
        case scannedFiles = "scanned_files", pairedProjects = "paired_projects"
        case parsedDeclarations = "parsed_declarations", emittedRecords = "emitted_records"
        case sftRecords = "sft_records", rlvrRecords = "rlvr_records", preferenceRecords = "preference_records"
        case hygieneRejected = "hygiene_rejected", skippedSymlinks = "skipped_symlinks"
        case skippedNonRegular = "skipped_non_regular", splitCounts = "split_counts", rejectionReasons = "rejection_reasons"
    }
}

public struct LeanCorpusBuildResult: Sendable, Codable, Equatable {
    public var records: [LeanCorpusRecord]
    public var stats: LeanCorpusBuildStats
    public var verificationManifest: [LeanVerificationCommand]

    enum CodingKeys: String, CodingKey {
        case records, stats, verificationManifest = "verification_manifest"
    }

    public func encodeJSONL() throws(LeanCorpusError) -> Data { try LeanCorpusJSONL.encode(records) }
    public func renderSummaryJSON() throws -> Data { try FrontierMathFileIO.makeEncoder().encode(self) }

    public func renderSummaryMarkdown() -> String {
        let splitLine = LeanCorpusSplit.allCases.map { "\($0.rawValue)=\(stats.splitCounts[$0.rawValue] ?? 0)" }.joined(separator: ", ")
        var lines = [
            "# Frontier Math Lean 4 Corpus Summary (#1666)",
            "",
            "- Repo: `\(stats.repoID)` (`\(stats.repo)`)",
            "- License: `\(stats.spdxLicense)`",
            "- Scanned files: \(stats.scannedFiles) (paired projects: \(stats.pairedProjects))",
            "- Parsed declarations: \(stats.parsedDeclarations)",
            "- Emitted records: \(stats.emittedRecords) (SFT: \(stats.sftRecords), RLVR: \(stats.rlvrRecords), DPO: \(stats.preferenceRecords))",
            "- Hygiene rejected: \(stats.hygieneRejected)",
            "- Skipped entries: symlinks=\(stats.skippedSymlinks), non_regular=\(stats.skippedNonRegular)",
            "- Splits: \(splitLine)",
        ]
        if !stats.rejectionReasons.isEmpty {
            let sorted = stats.rejectionReasons.keys.sorted().map { "\($0)=\(stats.rejectionReasons[$0] ?? 0)" }
            lines.append("- Rejections: \(sorted.joined(separator: ", "))")
        }
        return lines.joined(separator: "\n")
    }
}

public enum FrontierMathLeanCorpusBuilder {
    public static func build(at repoDir: URL, options: LeanCorpusBuildOptions = LeanCorpusBuildOptions()) throws -> LeanCorpusBuildResult {
        _ = try options.splitRatios.validated()
        guard options.maxFileCount > 0, options.maxFileBytes > 0, options.maxTotalBytes >= options.maxFileBytes,
              options.maxEmittedBytes > 0, options.maxRecordCount > 0 else {
            throw LeanCorpusError.invalidOptions("file count, record count, and byte caps must be positive and total >= file cap")
        }
        guard PosixIO.isDirectoryNoFollow(path: repoDir.standardizedFileURL.path) else {
            throw LeanCorpusError.invalidRoot("'\(repoDir.path)' must be an existing non-symlink directory")
        }
        let rootStd = repoDir.standardizedFileURL
        var scan = ScanState(maxFileCount: options.maxFileCount)
        try walkDirectory(rootStd, under: rootStd, into: &scan)
        var state = BuildState(meta: resolveMetadata(repoDir: repoDir, options: options), options: options, scan: scan)
        try processPairedDirectories(rootStd: rootStd, into: &state)
        try processStandaloneFiles(rootStd: rootStd, into: &state)
        return LeanCorpusBuildResult(records: state.records, stats: state.makeStats(), verificationManifest: state.manifest)
    }

    public static func writeJSONL(_ result: LeanCorpusBuildResult, to outputURL: URL) throws {
        let rawPath = outputURL.path
        guard !rawPath.isEmpty, !rawPath.contains("\0"),
              !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw LeanCorpusError.pathViolation("unsafe output path '\(rawPath)'")
        }
        try PosixIO.writeAtomic(data: try result.encodeJSONL(), to: outputURL.standardizedFileURL, mode: S_IRUSR | S_IWUSR)
    }

    public static func readContainedFile(at fileURL: URL, under root: URL, maxBytes: Int) throws -> String {
        let rawPath = fileURL.path
        guard !rawPath.isEmpty, !rawPath.contains("\0"),
              !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw LeanCorpusError.pathViolation("unsafe file path '\(rawPath)'")
        }
        try HFEFileGuard.verifyContainedNoSymlink(fileURL: fileURL, under: root)
        let descriptor = try PosixIO.openRegularReadOnly(path: fileURL.standardizedFileURL.path, allowSymlinks: false)
        return String(decoding: try descriptor.readAll(maxBytes: maxBytes, path: fileURL.standardizedFileURL.path), as: UTF8.self)
    }

    fileprivate struct ResolvedMeta { let repoID: String; let repo: String; let spdxLicense: String }
    fileprivate struct ScanState { let maxFileCount: Int; var files: [URL] = []; var skippedSymlinks = 0; var skippedNonRegular = 0; var totalBytes = 0 }

    fileprivate struct BuildState {
        let meta: ResolvedMeta
        let options: LeanCorpusBuildOptions
        var scan: ScanState
        var handledPaths: Set<String> = []
        var familyOverridesByDir: [String: String] = [:]
        var emittedBytes = 0
        var records: [LeanCorpusRecord] = []
        var manifest: [LeanVerificationCommand] = []
        var pairedProjects = 0
        var parsedDeclarations = 0
        var hygieneRejected = 0
        var splitCounts: [String: Int] = [:]
        var rejectionReasons: [String: Int] = [:]

        mutating func reject(_ reason: String) { hygieneRejected += 1; rejectionReasons[reason, default: 0] += 1 }
        mutating func recordFileBytes(_ byteCount: Int) throws {
            let (next, overflow) = scan.totalBytes.addingReportingOverflow(byteCount)
            guard !overflow, next <= options.maxTotalBytes else { throw LeanCorpusError.limitExceeded("corpus bytes exceed \(options.maxTotalBytes)") }
            scan.totalBytes = next
        }

        mutating func emit(declaration: LeanTheoremDeclaration, relativePath: String, index: Int, familyOverride: String?, comparatorPassed: Bool?) throws {
            parsedDeclarations += 1
            let report = options.policy.inspect(declaration: declaration)
            guard let track = routeTrack(declaration: declaration, report: report, comparatorPassed: comparatorPassed) else { return }
            try reserveEmittedBudget(for: declaration)
            let familyGroup = LeanSplitRatios.canonicalFamilyGroup(repo: meta.repo, relativePath: relativePath, familyOverride: familyOverride)
            let split = try options.splitRatios.assignSplit(groupKey: familyGroup)
            let recID = "\(meta.repoID):\(relativePath):\(declaration.name):\(index)"
            let record = LeanCorpusRecord(
                id: recID, track: track, split: split, kind: declaration.kind, name: declaration.name,
                statement: declaration.statement, proof: (track == .conjectureRLVR) ? nil : declaration.proof,
                rejectedProof: (track == .preferencePair) ? "by sorry" : nil,
                imports: declaration.imports, context: declaration.context,
                prompt: LeanCorpusRecord.makePrompt(imports: declaration.imports, context: declaration.context, statement: declaration.statement),
                provenance: LeanProvenance(repoID: meta.repoID, repo: meta.repo, relativePath: relativePath, commitSHA: options.commitSHA),
                spdxLicense: meta.spdxLicense, problemFamilyGroup: familyGroup,
                hasSorry: report.hasSorry || declaration.hasSorry, comparatorPassed: comparatorPassed
            )
            records.append(record)
            splitCounts[split.rawValue, default: 0] += 1
            if options.emitVerificationManifest {
                manifest.append(LeanVerificationCommand.make(recordID: recID, relativePath: relativePath, outputDirectory: ".basalt/lean-check"))
            }
        }

        private mutating func reserveEmittedBudget(for declaration: LeanTheoremDeclaration) throws {
            guard records.count < options.maxRecordCount else {
                throw LeanCorpusError.limitExceeded("emitted records exceed \(options.maxRecordCount)")
            }
            let importsBytes = declaration.imports.reduce(0) { $0 + $1.utf8.count + 1 }
            let baseBytes = declaration.context.utf8.count &+ declaration.statement.utf8.count &+ declaration.proof.utf8.count
            let (projected, ov1) = baseBytes.addingReportingOverflow(importsBytes)
            let (nextBytes, ov2) = emittedBytes.addingReportingOverflow(projected)
            guard !ov1, !ov2, nextBytes <= options.maxEmittedBytes else {
                throw LeanCorpusError.limitExceeded("emitted corpus bytes exceed \(options.maxEmittedBytes)")
            }
            emittedBytes = nextBytes
        }

        private mutating func routeTrack(declaration: LeanTheoremDeclaration, report: LeanHygieneReport, comparatorPassed: Bool?) -> LeanCorpusTrack? {
            if comparatorPassed == false { reject("comparator_failed"); return nil }
            if report.hasUnterminatedConstruct { reject("unterminated_lexical_construct"); return nil }
            if let first = report.nonSorryViolations.first { reject(first.rule); return nil }
            let emptyProof = declaration.proof.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            let effectiveSorry = report.hasSorry || declaration.hasSorry
            if effectiveSorry || emptyProof {
                if options.includeConjectures && options.selectedTracks.contains(.conjectureRLVR) { return .conjectureRLVR }
                reject(effectiveSorry ? "sorry" : "empty_proof")
                return nil
            }
            if options.selectedTracks.contains(.verifiedProofSFT) { return .verifiedProofSFT }
            if options.selectedTracks.contains(.preferencePair) { return .preferencePair }
            return nil
        }

        func makeStats() -> LeanCorpusBuildStats {
            LeanCorpusBuildStats(
                repoID: meta.repoID, repo: meta.repo, spdxLicense: meta.spdxLicense,
                scannedFiles: scan.files.count, pairedProjects: pairedProjects, parsedDeclarations: parsedDeclarations,
                emittedRecords: records.count,
                sftRecords: records.filter { $0.track == .verifiedProofSFT }.count,
                rlvrRecords: records.filter { $0.track == .conjectureRLVR }.count,
                preferenceRecords: records.filter { $0.track == .preferencePair }.count,
                hygieneRejected: hygieneRejected, skippedSymlinks: scan.skippedSymlinks,
                skippedNonRegular: scan.skippedNonRegular, splitCounts: splitCounts, rejectionReasons: rejectionReasons
            )
        }
    }
}

private extension FrontierMathLeanCorpusBuilder {
    static func resolveMetadata(repoDir: URL, options: LeanCorpusBuildOptions) -> ResolvedMeta {
        let candidateID = options.repoID?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if let entry = FrontierMathRepoCatalog.entry(id: candidateID) ?? FrontierMathRepoCatalog.entry(repo: candidateID) {
            return ResolvedMeta(repoID: entry.id, repo: entry.repo, spdxLicense: options.spdxLicense ?? entry.license)
        }
        let fallbackID = candidateID.isEmpty ? repoDir.lastPathComponent : candidateID
        return ResolvedMeta(repoID: fallbackID, repo: options.customRepoName ?? fallbackID, spdxLicense: options.spdxLicense ?? "NOASSERTION")
    }

    static func walkDirectory(_ directory: URL, under root: URL, into scan: inout ScanState) throws {
        let names = try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
        for name in names where !name.hasPrefix(".") {
            let child = directory.appendingPathComponent(name)
            guard let info = PosixIO.lstat(path: child.path) else { continue }
            let kind = info.st_mode & S_IFMT
            if kind == S_IFLNK { scan.skippedSymlinks += 1; continue }
            if kind == S_IFDIR {
                try HFEFileGuard.verifyContainedNoSymlink(fileURL: child, under: root)
                try walkDirectory(child, under: root, into: &scan)
            } else if kind == S_IFREG {
                if child.pathExtension.lowercased() == "lean" {
                    guard scan.files.count < scan.maxFileCount else { throw LeanCorpusError.limitExceeded("file count exceeds \(scan.maxFileCount)") }
                    try HFEFileGuard.verifyContainedNoSymlink(fileURL: child, under: root)
                    scan.files.append(child)
                }
            } else { scan.skippedNonRegular += 1 }
        }
    }

    static func processPairedDirectories(rootStd: URL, into state: inout BuildState) throws {
        var dirsByPath: [String: [URL]] = [:]
        for file in state.scan.files { dirsByPath[file.deletingLastPathComponent().standardizedFileURL.path, default: []].append(file) }
        for dirPath in dirsByPath.keys.sorted() {
            let siblings = dirsByPath[dirPath] ?? []
            guard let chURL = siblings.first(where: { $0.lastPathComponent.lowercased() == "challenge.lean" }),
                  let solURL = siblings.first(where: { $0.lastPathComponent.lowercased() == "solution.lean" }) else { continue }
            state.pairedProjects += 1
            state.handledPaths.insert(chURL.standardizedFileURL.path)
            state.handledPaths.insert(solURL.standardizedFileURL.path)
            let chText = try readContainedFile(at: chURL, under: rootStd, maxBytes: state.options.maxFileBytes)
            let solText = try readContainedFile(at: solURL, under: rootStd, maxBytes: state.options.maxFileBytes)
            try state.recordFileBytes(chText.utf8.count + solText.utf8.count)
            let meta = try loadPairedMetadata(dirURL: URL(fileURLWithPath: dirPath, isDirectory: true), under: rootStd, into: &state)
            if let familyID = meta.familyID { state.familyOverridesByDir[dirPath] = familyID }
            let parsed = LeanDeclarationParser.parsePaired(challenge: chText, solution: solText)
            if parsed.hasUnterminatedConstruct { state.reject("unterminated_lexical_construct"); continue }
            let relPath = OpenAIMathParser.relativePath(of: solURL, under: rootStd)
            for (idx, decl) in parsed.declarations.enumerated() {
                try state.emit(declaration: decl, relativePath: relPath, index: idx, familyOverride: meta.familyID, comparatorPassed: meta.comparatorPassed)
            }
        }
    }

    static func loadPairedMetadata(dirURL: URL, under rootStd: URL, into state: inout BuildState) throws -> (familyID: String?, comparatorPassed: Bool?) {
        var familyID: String?
        let maxBytes = state.options.maxFileBytes
        let yamlURL = dirURL.appendingPathComponent("formalization.yaml")
        if let info = PosixIO.lstat(path: yamlURL.path), (info.st_mode & S_IFMT) == S_IFREG {
            let text = try readContainedFile(at: yamlURL, under: rootStd, maxBytes: maxBytes)
            try state.recordFileBytes(text.utf8.count)
            familyID = AnthropicFormalMathParser.parseFormalizationYAML(text, fallbackID: dirURL.lastPathComponent).id
        }
        var comparatorPassed: Bool?
        for name in ((try? FileManager.default.contentsOfDirectory(atPath: dirURL.path).sorted()) ?? []) {
            let lower = name.lowercased()
            guard lower.hasPrefix("comparator") && lower.hasSuffix(".json") else { continue }
            let compURL = dirURL.appendingPathComponent(name)
            guard let info = PosixIO.lstat(path: compURL.path), (info.st_mode & S_IFMT) == S_IFREG else { continue }
            let raw = try readContainedFile(at: compURL, under: rootStd, maxBytes: maxBytes)
            try state.recordFileBytes(raw.utf8.count)
            let verdict = try AnthropicFormalMathParser.parseComparatorJSON(Data(raw.utf8), label: name)
            comparatorPassed = (comparatorPassed ?? true) && verdict.passed
        }
        return (familyID, comparatorPassed)
    }

    static func processStandaloneFiles(rootStd: URL, into state: inout BuildState) throws {
        for fileURL in state.scan.files.sorted(by: { $0.path < $1.path }) where !state.handledPaths.contains(fileURL.standardizedFileURL.path) {
            let text = try readContainedFile(at: fileURL, under: rootStd, maxBytes: state.options.maxFileBytes)
            try state.recordFileBytes(text.utf8.count)
            let parsed = LeanDeclarationParser.parseFile(text)
            if parsed.hasUnterminatedConstruct { state.reject("unterminated_lexical_construct"); continue }
            let relPath = OpenAIMathParser.relativePath(of: fileURL, under: rootStd)
            let siblingFamily = state.familyOverridesByDir[fileURL.deletingLastPathComponent().standardizedFileURL.path]
            for (idx, decl) in parsed.declarations.enumerated() {
                try state.emit(declaration: decl, relativePath: relPath, index: idx, familyOverride: siblingFamily, comparatorPassed: nil)
            }
        }
    }
}
