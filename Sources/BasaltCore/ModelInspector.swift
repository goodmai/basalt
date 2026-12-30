import Darwin
import Foundation

public actor ModelInspector {
    private static let componentDirectories: Set<String> = [
        "transformer", "unet", "vae", "text_encoder", "text_encoder_2", "text_encoder_3",
        "audio_vae", "vocoder", "connectors", "image_encoder", "vision_encoder",
        "model", "preprocessing",
    ]
    private static let indexFilenames = [
        "model.safetensors.index.json",
        "diffusion_pytorch_model.safetensors.index.json",
    ]

    public init() {}

    public struct Report: Codable, Sendable {
        public let modelId: String
        public let path: String
        public let intact: Bool
        public let totalShards: Int
        public let totalSizeBytes: Int64
        public let totalSizeFormatted: String
        public let detectedBitWidth: Int
        public let bitWidthDescription: String
        public let quantizationMode: String?
        public let groupSize: Int?
        public let tensorDtype: String
        public let shardFiles: [ShardInfo]
        public let errors: [String]
        public var groupSizes: [Int]? = nil
        public var files: [HubFileVerdict]? = nil
        public internal(set) var nominalBitsPerWeight: Double? = nil
    }

    public struct ShardInfo: Codable, Sendable {
        public let name: String
        public let sizeBytes: Int64
        public let sizeFormatted: String
        public let valid: Bool
    }

    public func inspect(modelIdOrPath: String, quant: String? = nil) async -> Report {
        await inspect(modelIdOrPath: modelIdOrPath, quant: quant, verifyingWith: nil)
    }

    package func inspect(
        modelIdOrPath: String, quant: String? = nil, verifyingWith hub: HuggingFaceHub?, allowNanoExperts: Bool = false
    ) async -> Report {
        let (dirURL, resolvedId) = resolveModelDirectory(modelIdOrPath: modelIdOrPath, quant: quant)
        guard let dirURL, FileManager.default.fileExists(atPath: dirURL.path) else {
            return Report(missingDirectory: dirURL?.path ?? modelIdOrPath, modelId: resolvedId)
        }

        let suffix = dirURL.pathExtension.lowercased()
        let direct = ["gguf", "weights", "strata"].contains(suffix) && !PosixIO.isDirectory(path: dirURL.path)
        var scan = direct ? ShardScan() : scanWeights(in: dirURL)
        if direct && suffix != "gguf" { scan.containers = [dirURL] }
        if scan.shards.isEmpty {
            if scan.errors.isEmpty,
               let report = await Self.inspectContainers(
                   at: dirURL, direct: direct, weights: scan.containers, modelId: resolvedId, hub: hub
               ) {
                return report
            }
            scan.errors.append("No weight shards (.safetensors, .gguf, .weights, .strata, .tffp6, .npz, .bin) found in \(dirURL.path)")
        }
        var files: [HubFileVerdict]?
        if let hub { files = await HubSnapshot(directory: dirURL).verify(hub: hub) }
        scan.errors += (files ?? []).filter { $0.verified == .mismatch }.map { "Digest mismatch: \($0.name)" }
        let config = ModelCache.inspectConfig(at: dirURL)
        if config == nil, var report = Self.inspectRawCale(in: dirURL, modelId: resolvedId, scan: scan) {
            report.files = files
            return report
        }
        let expertOnly = allowNanoExperts && config == nil && Self.verifiedNanoExperts(at: dirURL, scan: scan)
        var report = Report(modelId: resolvedId, path: dirURL.path, scan: scan, config: config, nanoExperts: expertOnly)
        report.files = files
        return report
    }

    private static func verifiedNanoExperts(at directory: URL, scan: ShardScan) -> Bool {
        guard scan.errors.isEmpty, !scan.shards.isEmpty,
              PosixIO.lstat(path: directory.appending(component: "params.json").path) != nil else { return false }
        let otherConfigs = ["config.json", "transformer/config.json", "unet/config.json", "model_index.json", "model_config.yaml"]
        for file in otherConfigs {
            let absent = directory.appending(path: file).path.withCString { path in
                var info = Darwin.stat()
                return Darwin.lstat(path, &info) != 0 && errno == ENOENT
            }
            guard absent else { return false }
        }
        guard let inventory = try? StreamingShardStamp.scan(directory: directory),
              inventory.topology.config == nil,
              inventory.topology.totalFileBytes == scan.totalSizeBytes,
              Set(inventory.topology.shardNames) == Set(scan.shards.map(\.name)),
              (try? NemoChonkExpertLayout.inspect(inventory.topology)) == .mxFP4 else { return false }
        return true
    }

    private func scanWeights(in dirURL: URL) -> ShardScan {
        let fileURLs = (try? FileManager.default.contentsOfDirectory(at: dirURL, includingPropertiesForKeys: [.fileSizeKey], options: [])) ?? []
        let topLevelShards = fileURLs.filter(Self.isWeightShard).sorted { $0.lastPathComponent < $1.lastPathComponent }
        var scan = ShardScan(errors: indexProblems(in: dirURL, under: dirURL, prefix: ""))
        if !topLevelShards.isEmpty {
            for fileURL in topLevelShards {
                scan.record(fileURL.lastPathComponent, shardOutcome(fileURL, under: dirURL))
            }
            return scan
        }
        scan.containers = fileURLs.filter {
            ["weights", "strata"].contains($0.pathExtension.lowercased()) && !$0.lastPathComponent.hasPrefix(".")
        }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        for subDir in componentSubdirectories(in: dirURL, entries: fileURLs) {
            let subEntries = (try? FileManager.default.contentsOfDirectory(at: subDir, includingPropertiesForKeys: [.fileSizeKey], options: [])) ?? []
            let subShards = subEntries.filter(Self.isWeightShard).sorted { $0.lastPathComponent < $1.lastPathComponent }
            let prefix = "\(subDir.lastPathComponent)/"
            let subErrors = indexProblems(in: subDir, under: dirURL, prefix: prefix)
            scan.errors += subErrors
            for shardURL in subShards {
                scan.record("\(prefix)\(shardURL.lastPathComponent)", shardOutcome(shardURL, under: dirURL), tensorPrefix: prefix)
            }
        }
        if !scan.shards.isEmpty, scan.shards.allSatisfy({ $0.name.hasPrefix("preprocessing/") }) {
            scan.errors.append("No primary model weight shards found (only preprocessing shards) in \(dirURL.path)")
        }
        return scan
    }

    private func componentSubdirectories(in dirURL: URL, entries: [URL]) -> [URL] {
        var allowed = Self.componentDirectories
        let indexURL = dirURL.appendingPathComponent("model_index.json")
        if let data = try? HubPathContainment.readContainedFile(indexURL, under: dirURL),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            for key in json.keys where !key.hasPrefix("_") {
                allowed.insert(key)
            }
        }
        return entries
            .filter { url in
                guard allowed.contains(url.lastPathComponent) else { return false }
                var st = stat()
                return Darwin.lstat(url.path, &st) == 0 && (st.st_mode & S_IFMT) == S_IFDIR
            }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    private func indexProblems(in dirURL: URL, under rootDir: URL, prefix: String) -> [String] {
        var problems: [String] = []
        for indexName in Self.indexFilenames {
            let indexURL = dirURL.appendingPathComponent(indexName)
            guard FileManager.default.fileExists(atPath: indexURL.path) else { continue }
            guard let data = try? HubPathContainment.readContainedFile(indexURL, under: rootDir, maxBytes: 33_554_432),
                  let required = Self.requiredShards(index: data) else {
                problems.append("Malformed \(prefix)\(indexName)")
                continue
            }
            problems += required
                .sorted()
                .filter { !FileManager.default.fileExists(atPath: dirURL.appendingPathComponent($0).path) }
                .map { "Missing shard referenced in index: \(prefix)\($0)" }
        }
        return problems
    }

    private func shardOutcome(_ fileURL: URL, under rootDir: URL) -> ShardOutcome {
        var st = stat()
        guard Darwin.lstat(fileURL.path, &st) == 0 else { return .missingBlob }
        let resolved: URL
        if (st.st_mode & S_IFMT) == S_IFLNK {
            guard let targetPath = HubPathContainment.canonicalPath(fileURL.path) else { return .missingBlob }
            guard HubPathContainment.isContainedOrHubBlob(fileURL, under: rootDir) else { return .escapedSymlink }
            resolved = URL(fileURLWithPath: targetPath)
        } else {
            resolved = fileURL
        }
        guard FileManager.default.fileExists(atPath: resolved.path) else { return .missingBlob }
        let size = (try? resolved.resourceValues(forKeys: [.fileSizeKey]).fileSize).map { Int64($0) } ?? 0
        if fileURL.pathExtension.lowercased() == "tffp6" {
            guard let rates = Self.tfq6Rates(at: resolved, fileSize: size) else {
                return .present(sizeBytes: size, header: .failure(.init(message: "Invalid or truncated TFQ6 metadata")))
            }
            return .present(sizeBytes: size, header: nil, tfq6Rates: rates)
        }
        guard fileURL.pathExtension.lowercased() == "safetensors" else { return .present(sizeBytes: size, header: nil) }
        return .present(sizeBytes: size, header: Self.readSafetensors(at: resolved, fileSize: size))
    }

    private static func tfq6Rates(at url: URL, fileSize: Int64) -> Set<Int>? {
        guard fileSize >= TFQ6Constants.headerBytes,
              let file = try? TopologyFileGuard.openRegularFileNoFollow(at: url, under: nil, allowMissing: false) else { return nil }
        defer { _ = Darwin.close(file.fd) }
        let handle = FileHandle(fileDescriptor: file.fd, closeOnDealloc: false)
        guard file.fileSize == fileSize, let before = try? StreamingShardStamp(file.fd),
              let prefix = try? handle.read(upToCount: TFQ6Constants.headerBytes),
              let header = try? prefix.withUnsafeBytes({ try TFQ6ShardHeader.parse(prefix: $0, fileSize: UInt64(fileSize)) }),
              header.numTensors > 0,
              let rates = try? TFQ6ParsedShard.inspectedRates(header: header, file: handle),
              (try? StreamingShardStamp(file.fd)) == before else { return nil }
        return rates
    }

    private func resolveModelDirectory(modelIdOrPath: String, quant: String?) -> (URL?, String) {
        let expanded = (modelIdOrPath as NSString).expandingTildeInPath
        if FileManager.default.fileExists(atPath: expanded) {
            let url = URL(fileURLWithPath: expanded)
            return (url, url.lastPathComponent)
        }
        let dir = ModelCache.resolve(repoId: modelIdOrPath, quant: quant)
            ?? ModelCache.cacheDir(for: modelIdOrPath).appendingPathComponent(quant ?? "")
        return (dir, modelIdOrPath)
    }
}

extension ModelInspector.Report {
    package var displayBitWidth: String {
        if let value = nominalBitsPerWeight, value != Double(detectedBitWidth) {
            return "\(value)-bit"
        }
        return "\(detectedBitWidth)-bit"
    }
}
