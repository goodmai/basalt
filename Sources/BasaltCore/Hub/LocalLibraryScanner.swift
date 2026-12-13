import Darwin
import Foundation

public enum DiscoveredModelSource: String, Codable, Sendable, Equatable, CaseIterable {
    case configuredDirectory = "model_dir"
    case ollama
    case lmStudio = "lmstudio"
    case huggingFaceCache = "hf_cache"
}

public enum DiscoveredModelFormat: String, Codable, Sendable, Equatable, CaseIterable {
    case mlx
    case gguf
    case safetensors
}

public struct DiscoveredLocalModel: Codable, Sendable, Equatable, Identifiable {
    public struct Paths: Sendable, Equatable {
        public let primaryPath: String
        public let directoryPath: String
        public let mmprojPath: String?

        public init(primaryPath: String, directoryPath: String, mmprojPath: String? = nil) {
            self.primaryPath = primaryPath
            self.directoryPath = directoryPath
            self.mmprojPath = mmprojPath
        }
    }

    public let id: String
    public var displayName: String
    public let source: DiscoveredModelSource
    public let format: DiscoveredModelFormat
    public let primaryPath: String
    public let directoryPath: String
    public let mmprojPath: String?
    public let sizeBytes: Int64
    public let sizeHuman: String
    public let readOnly: Bool

    public init(
        id: String,
        source: DiscoveredModelSource,
        format: DiscoveredModelFormat,
        paths: Paths,
        sizeBytes: Int64,
        readOnly: Bool = true
    ) {
        self.id = id
        self.displayName = id
        self.source = source
        self.format = format
        self.primaryPath = paths.primaryPath
        self.directoryPath = paths.directoryPath
        self.mmprojPath = paths.mmprojPath
        self.sizeBytes = max(0, sizeBytes)
        self.sizeHuman = BinarySizeFormatter.format(sizeBytes)
        self.readOnly = readOnly
    }
}

public struct LocalLibraryScanReport: Codable, Sendable, Equatable {
    public let models: [DiscoveredLocalModel]
    public let warnings: [String]
    public let scannedRoots: [String]
}

public enum LocalLibraryScanner {
    public static var defaultOllamaRoot: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".ollama/models")
    }

    public static var defaultLMStudioRoot: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".lmstudio/models")
    }

    public static func scanAll(
        modelDirs: [URL] = [],
        includeOllama: Bool = false,
        includeLMStudio: Bool = false,
        ollamaRoot: URL? = nil,
        lmStudioRoot: URL? = nil
    ) -> LocalLibraryScanReport {
        var found: [DiscoveredLocalModel] = []
        var warnings: [String] = []
        var scannedRoots: [String] = []

        for dir in modelDirs {
            scannedRoots.append(dir.path)
            let result = scanDirectoryHierarchy(at: dir, source: .configuredDirectory)
            found.append(contentsOf: result.models)
            warnings.append(contentsOf: result.warnings)
        }
        if includeOllama {
            let root = ollamaRoot ?? defaultOllamaRoot
            scannedRoots.append(root.path)
            let result = scanOllamaStore(at: root)
            found.append(contentsOf: result.models)
            warnings.append(contentsOf: result.warnings)
        }
        if includeLMStudio {
            let root = lmStudioRoot ?? defaultLMStudioRoot
            scannedRoots.append(root.path)
            let result = scanLMStudioStore(at: root)
            found.append(contentsOf: result.models)
            warnings.append(contentsOf: result.warnings)
        }

        var seenPaths: Set<String> = []
        let deduped = found.filter { seenPaths.insert($0.primaryPath).inserted }
            .sorted { lhs, rhs in
                if lhs.source.rawValue != rhs.source.rawValue { return lhs.source.rawValue < rhs.source.rawValue }
                return lhs.id < rhs.id
            }
        return LocalLibraryScanReport(models: deduped, warnings: warnings, scannedRoots: scannedRoots)
    }

    public static func scanDirectoryHierarchy(
        at root: URL,
        source: DiscoveredModelSource = .configuredDirectory
    ) -> (models: [DiscoveredLocalModel], warnings: [String]) {
        guard let canonicalRoot = verifiedDirectoryRoot(root) else {
            return ([], ["Directory not readable or not a directory: \(root.path)"])
        }
        var report: (models: [DiscoveredLocalModel], warnings: [String]) = ([], [])
        let context = ScanContext(root: canonicalRoot, source: source, maxDepth: 3)
        collectModels(in: canonicalRoot, relativePrefix: "", depth: 0, context: context, report: &report)
        return report
    }

    public static func scanLMStudioStore(at root: URL) -> (models: [DiscoveredLocalModel], warnings: [String]) {
        scanDirectoryHierarchy(at: root, source: .lmStudio)
    }

    public static func scanOllamaStore(at root: URL) -> (models: [DiscoveredLocalModel], warnings: [String]) {
        guard let canonicalRoot = verifiedDirectoryRoot(root) else {
            return ([], ["Ollama models root not found: \(root.path)"])
        }
        let manifestsRoot = canonicalRoot.appendingPathComponent("manifests")
        let blobsRoot = canonicalRoot.appendingPathComponent("blobs")
        guard let canonicalManifests = verifiedContainedDirectory(manifestsRoot, under: canonicalRoot),
              let canonicalBlobs = verifiedContainedDirectory(blobsRoot, under: canonicalRoot) else {
            return ([], ["Ollama manifests/ or blobs/ directory missing under \(canonicalRoot.path)"])
        }
        var models: [DiscoveredLocalModel] = []
        var warnings: [String] = []
        let manifestFiles = collectRegularFiles(under: canonicalManifests, allowedRoot: canonicalManifests, maxDepth: 5)
        for manifestURL in manifestFiles {
            if let model = parseOllamaManifest(
                manifestURL,
                manifestsRoot: canonicalManifests,
                blobsRoot: canonicalBlobs,
                warnings: &warnings
            ) {
                models.append(model)
            }
        }
        return (models, warnings)
    }
}

extension LocalLibraryScanner {
    private struct ScanContext {
        let root: URL
        let source: DiscoveredModelSource
        let maxDepth: Int
    }

    private static func collectModels(
        in dir: URL,
        relativePrefix: String,
        depth: Int,
        context: ScanContext,
        report: inout (models: [DiscoveredLocalModel], warnings: [String])
    ) {
        guard depth <= context.maxDepth else { return }
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: dir.path) else {
            report.warnings.append("Unreadable directory skipped: \(dir.path)")
            return
        }
        let entries = classifyEntries(names.sorted(), in: dir, root: context.root, warnings: &report.warnings)
        let isReadOnly = Darwin.access(dir.path, W_OK) != 0
        let label = relativePrefix.isEmpty ? dir.lastPathComponent : relativePrefix
        if entries.hasConfig && entries.safetensorsCount > 0 {
            let size = directoryRegularFileBytes(dir, root: context.root)
            report.models.append(DiscoveredLocalModel(
                id: label,
                source: context.source,
                format: .mlx,
                paths: .init(primaryPath: dir.path, directoryPath: dir.path),
                sizeBytes: size,
                readOnly: isReadOnly
            ))
        }
        let pairedMMProj = entries.mmprojFiles.first?.path
        for gguf in primaryGGUFEntries(entries.ggufFiles) {
            let size = fileBytes(gguf, under: context.root)
            let stem = gguf.deletingPathExtension().lastPathComponent
            let modelId = relativePrefix.isEmpty ? stem : "\(relativePrefix)/\(stem)"
            report.models.append(DiscoveredLocalModel(
                id: modelId,
                source: context.source,
                format: .gguf,
                paths: .init(primaryPath: gguf.path, directoryPath: dir.path, mmprojPath: pairedMMProj),
                sizeBytes: size,
                readOnly: isReadOnly
            ))
        }
        guard depth < context.maxDepth else { return }
        for sub in entries.subdirs {
            let nextDir = dir.appendingPathComponent(sub)
            let nextRel = relativePrefix.isEmpty ? sub : "\(relativePrefix)/\(sub)"
            collectModels(in: nextDir, relativePrefix: nextRel, depth: depth + 1, context: context, report: &report)
        }
    }

    private struct DirectoryEntries {
        var subdirs: [String] = []
        var ggufFiles: [URL] = []
        var mmprojFiles: [URL] = []
        var hasConfig = false
        var safetensorsCount = 0
    }

    private static func classifyEntries(
        _ names: [String],
        in dir: URL,
        root: URL,
        warnings: inout [String]
    ) -> DirectoryEntries {
        var entries = DirectoryEntries()
        for name in names where !name.hasPrefix(".") {
            let child = dir.appendingPathComponent(name)
            guard let resolvedChild = containedCanonicalURL(child, under: root) else {
                warnings.append("Skipped symlink escaping root: \(child.path)")
                continue
            }
            var st = stat()
            guard Darwin.lstat(resolvedChild.path, &st) == 0 else { continue }
            let kind = st.st_mode & S_IFMT
            if kind == S_IFDIR {
                entries.subdirs.append(name)
            } else if kind == S_IFREG {
                let lower = name.lowercased()
                if lower == "config.json" { entries.hasConfig = true }
                else if lower.hasSuffix(".safetensors") { entries.safetensorsCount += 1 }
                else if lower.hasSuffix(".gguf") {
                    if lower.contains("mmproj") { entries.mmprojFiles.append(child) }
                    else { entries.ggufFiles.append(child) }
                }
            }
        }
        return entries
    }

    private static func primaryGGUFEntries(_ files: [URL]) -> [URL] {
        var result: [URL] = []
        for file in files {
            let lower = file.lastPathComponent.lowercased()
            if let range = lower.range(of: "-of-"), lower.contains("-0000") {
                let prefix = lower[..<range.lowerBound]
                if prefix.hasSuffix("-00001") { result.append(file) }
            } else {
                result.append(file)
            }
        }
        return result
    }
}

extension LocalLibraryScanner {
    private static func parseOllamaManifest(
        _ manifestURL: URL,
        manifestsRoot: URL,
        blobsRoot: URL,
        warnings: inout [String]
    ) -> DiscoveredLocalModel? {
        guard let data = readContainedRegularFile(manifestURL, under: manifestsRoot, maxBytes: 1 * 1024 * 1024),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let layers = obj["layers"] as? [[String: Any]] else {
            warnings.append("Skipped unreadable Ollama manifest: \(manifestURL.path)")
            return nil
        }
        var modelDigest: String?
        var projectorDigest: String?
        for layer in layers {
            guard let media = layer["mediaType"] as? String, let digest = layer["digest"] as? String else { continue }
            if media == "application/vnd.ollama.image.model" { modelDigest = digest }
            else if media == "application/vnd.ollama.image.projector" { projectorDigest = digest }
        }
        guard let digest = modelDigest,
              let blobURL = resolveOllamaBlob(digest: digest, blobsRoot: blobsRoot) else {
            return nil
        }
        let mmprojURL = projectorDigest.flatMap { resolveOllamaBlob(digest: $0, blobsRoot: blobsRoot) }
        let logicalName = ollamaLogicalName(for: manifestURL, manifestsRoot: manifestsRoot)
        let size = fileBytes(blobURL, under: blobsRoot)
        var model = DiscoveredLocalModel(
            id: "ollama/\(logicalName)",
            source: .ollama,
            format: .gguf,
            paths: .init(primaryPath: blobURL.path, directoryPath: blobsRoot.path, mmprojPath: mmprojURL?.path),
            sizeBytes: size,
            readOnly: true
        )
        model.displayName = logicalName
        return model
    }

    private static func resolveOllamaBlob(digest: String, blobsRoot: URL) -> URL? {
        let trimmed = digest.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard trimmed.hasPrefix("sha256:") else { return nil }
        let hex = String(trimmed.dropFirst("sha256:".count))
        guard hex.utf8.count == 64,
              hex.utf8.allSatisfy({ (48 ... 57).contains($0) || (97 ... 102).contains($0) }) else {
            return nil
        }
        let candidate = blobsRoot.appendingPathComponent("sha256-\(hex)")
        guard let resolved = containedCanonicalURL(candidate, under: blobsRoot) else { return nil }
        var st = stat()
        guard Darwin.lstat(resolved.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { return nil }
        return resolved
    }

    private static func ollamaLogicalName(for manifestURL: URL, manifestsRoot: URL) -> String {
        let prefix = manifestsRoot.path.hasSuffix("/") ? manifestsRoot.path : manifestsRoot.path + "/"
        let rel = manifestURL.path.hasPrefix(prefix) ? String(manifestURL.path.dropFirst(prefix.count)) : manifestURL.lastPathComponent
        let parts = rel.split(separator: "/")
        if parts.count >= 2 {
            let tag = parts.last!
            let model = parts[parts.count - 2]
            return "\(model):\(tag)"
        }
        return rel
    }
}

extension LocalLibraryScanner {
    private static func verifiedDirectoryRoot(_ url: URL) -> URL? {
        guard let canonical = HubPathContainment.canonicalPath(url.path) else { return nil }
        var st = stat()
        guard Darwin.lstat(canonical, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR else { return nil }
        return URL(fileURLWithPath: canonical)
    }

    private static func verifiedContainedDirectory(_ url: URL, under root: URL) -> URL? {
        guard let resolved = containedCanonicalURL(url, under: root) else { return nil }
        var st = stat()
        guard Darwin.lstat(resolved.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR else { return nil }
        return resolved
    }

    private static func containedCanonicalURL(_ candidate: URL, under root: URL) -> URL? {
        guard !candidate.path.contains("\0"),
              !candidate.path.split(separator: "/").contains(".."),
              let resolved = HubPathContainment.canonicalPath(candidate.path),
              let rootCanonical = HubPathContainment.canonicalPath(root.path) else {
            return nil
        }
        let prefix = rootCanonical.hasSuffix("/") ? rootCanonical : rootCanonical + "/"
        guard resolved == rootCanonical || resolved.hasPrefix(prefix) else { return nil }
        return URL(fileURLWithPath: resolved)
    }

    private static func collectRegularFiles(under dir: URL, allowedRoot: URL, maxDepth: Int) -> [URL] {
        guard maxDepth >= 0, let names = try? FileManager.default.contentsOfDirectory(atPath: dir.path) else {
            return []
        }
        var results: [URL] = []
        for name in names.sorted() where !name.hasPrefix(".") {
            let child = dir.appendingPathComponent(name)
            guard let resolved = containedCanonicalURL(child, under: allowedRoot) else { continue }
            var st = stat()
            guard Darwin.lstat(resolved.path, &st) == 0 else { continue }
            let kind = st.st_mode & S_IFMT
            if kind == S_IFREG {
                results.append(resolved)
            } else if kind == S_IFDIR && maxDepth > 0 {
                results.append(contentsOf: collectRegularFiles(under: resolved, allowedRoot: allowedRoot, maxDepth: maxDepth - 1))
            }
        }
        return results
    }

    private static func readContainedRegularFile(_ file: URL, under root: URL, maxBytes: Int) -> Data? {
        guard let resolved = containedCanonicalURL(file, under: root) else { return nil }
        let fd = Darwin.open(resolved.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { return nil }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG,
              st.st_size >= 0, st.st_size <= Int64(maxBytes) else {
            return nil
        }
        return try? FileHandle(fileDescriptor: fd, closeOnDealloc: false).read(upToCount: maxBytes + 1)
    }

    private static func fileBytes(_ file: URL, under root: URL) -> Int64 {
        guard let resolved = containedCanonicalURL(file, under: root) else { return 0 }
        var st = stat()
        guard Darwin.lstat(resolved.path, &st) == 0 else { return 0 }
        return max(0, st.st_size)
    }

    private static func directoryRegularFileBytes(_ dir: URL, root: URL) -> Int64 {
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: dir.path) else { return 0 }
        var total: Int64 = 0
        for name in names where !name.hasPrefix(".") {
            let child = dir.appendingPathComponent(name)
            guard let resolved = containedCanonicalURL(child, under: root) else { continue }
            var st = stat()
            guard Darwin.lstat(resolved.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { continue }
            total += max(0, st.st_size)
        }
        return total
    }
}
