import Foundation

package struct CalePackFile: Codable, Hashable, Sendable {
    package let relativePath: String
    package let sha256: String
    package let sizeBytes: Int64

    enum CodingKeys: String, CodingKey {
        case relativePath = "relative_path", sha256, sizeBytes = "size_bytes"
    }

    static func digest(_ files: [Self]) throws(BasaltError) -> String {
        if files.count == 1 { return files[0].sha256 }
        return try CanonicalManifestDigest.sha256Hex(of: CanonicalManifestDigest.canonicalJSONData(files))
    }
}

extension CaleCartridgeEntry {
    func validatePackFiles() throws(BasaltError) {
        guard let packedShards else { return }
        guard (1 ... 16).contains(packedShards.count), packedShards.first?.relativePath == relativePath,
              Set(packedShards.map(\.relativePath)).count == packedShards.count, manifestSHA256 != nil,
              packedShards.reduce(Int128(0), { $0 + Int128($1.sizeBytes) }) == Int128(sizeBytes),
              try CalePackFile.digest(packedShards) == sha256 else {
            throw .modelConfigurationInvalid(path: relativePath, reason: "cale: inconsistent packed shard inventory")
        }
        let prefix = "cartridges/\(alias)/"
        for shard in packedShards {
            let name = String(shard.relativePath.dropFirst(prefix.count))
            guard shard.relativePath.hasPrefix(prefix), shard.sizeBytes > 0,
                  name.hasSuffix(".safetensors"), !name.contains("/") else {
                throw .modelConfigurationInvalid(path: relativePath, reason: "cale: invalid packed shard")
            }
            try CaleCartridgeCatalog.validateRelativePath(shard.relativePath, label: alias)
            try CaleCartridgeCatalog.validateSHA256Hex(shard.sha256, path: shard.relativePath)
        }
    }
}

package struct CalePackIndex: Sendable {
    package static let format = "cale_cartridge_pack_mlx_v1"

    private struct Marker: Decodable {
        let format: String?
    }

    private struct Manifest: Decodable {
        let hf_repo_id: String
        let cartridges: [String: Item]
    }

    private struct Item: Decodable {
        let alias: String
        let kind: CaleCartridgeKind
        let description: String?
        let mask_sha256: String
    }

    private struct Metadata: Decodable {
        struct Budget: Decodable { let mask_sha256: String }
        let format: String
        let alias: String
        let kind: CaleCartridgeKind
        let budget: Budget
        let moe_shards: [String]
    }

    package let catalog: CaleCartridgeCatalog
    let checksums: CalePackChecksums

    package static func discover(data: Data, under directory: URL) throws(BasaltError) -> Self? {
        guard data.count <= CaleCartridgeCatalog.maxManifestBytes else { throw invalid(directory.path) }
        guard let marker = try? JSONDecoder().decode(Marker.self, from: data), marker.format == format else { return nil }
        let name = CaleCartridgeCatalog.manifestFileName
        let checksums = try CalePackChecksums(under: directory)
        try checksums.verify(data, named: name)
        let manifest: Manifest = try decode(data, path: name)
        guard (1 ... CaleCartridgeCatalog.maxCartridgeCount).contains(manifest.cartridges.count) else { throw invalid(name) }
        let backbone = try checksums.file("backbone.safetensors")
        let spec = CaleBackboneSpec(
            modelID: manifest.hf_repo_id, residentBytes: backbone.sizeBytes,
            relativePath: backbone.relativePath, sha256: backbone.sha256
        )
        let entries = try localEntries(manifest, checksums: checksums)
        let catalog = CaleCartridgeCatalog(backbone: spec, cartridges: entries, defaultAlias: entries.first?.alias)
        try catalog.validate(path: name)
        return Self(catalog: catalog, checksums: checksums)
    }

    private static func localEntries(_ manifest: Manifest, checksums: CalePackChecksums) throws(BasaltError) -> [CaleCartridgeEntry] {
        var seen = Set<String>(), entries: [CaleCartridgeEntry] = []
        let directory = try checksums.cartridgeDirectory()
        for (alias, item) in manifest.cartridges.sorted(by: { $0.key < $1.key }) {
            try CaleCartridgeCatalog.validateAlias(alias)
            try CaleCartridgeCatalog.validateSHA256Hex(item.mask_sha256, path: alias)
            guard item.alias == alias, seen.insert(alias.lowercased()).inserted else { throw invalid(alias) }
            guard try checksums.hasCartridge(alias, in: directory) else { continue }
            entries.append(try entry(item, checksums: checksums))
        }
        guard !entries.isEmpty else {
            throw .modelConfigurationInvalid(path: checksums.root, reason: "cale: download at least one complete cartridge")
        }
        return entries
    }

    private static func entry(_ item: Item, checksums: CalePackChecksums) throws(BasaltError) -> CaleCartridgeEntry {
        let prefix = "cartridges/\(item.alias)/"
        let path = prefix + "cartridge_meta.json"
        let data = try checksums.read(path, limit: CaleCheckpointManifestCore.maxManifestBytes)
        let meta: Metadata = try decode(data, path: path)
        guard meta.format == CaleFormatKind.cartridgeMLXv1.rawValue, meta.alias == item.alias,
              meta.kind == item.kind, meta.budget.mask_sha256 == item.mask_sha256,
              (1 ... 16).contains(meta.moe_shards.count) else { throw invalid(path) }
        var shards: [CalePackFile] = []
        for name in meta.moe_shards {
            guard HubPathContainment.isSafePathComponent(name), name.hasSuffix(".safetensors") else { throw invalid(path) }
            shards.append(try checksums.file(prefix + name))
        }
        var result = CaleCartridgeEntry(
            alias: item.alias, kind: item.kind, relativePath: shards[0].relativePath,
            sha256: try CalePackFile.digest(shards), sizeBytes: shards.reduce(0) { $0 + $1.sizeBytes },
            description: item.description
        )
        result.manifestSHA256 = CanonicalManifestDigest.sha256Hex(of: data)
        result.packedShards = shards
        return result
    }

    private static func decode<T: Decodable>(_ data: Data, path: String) throws(BasaltError) -> T {
        try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "cale")
        do { return try JSONDecoder().decode(T.self, from: data) }
        catch { throw invalid(path) }
    }

    static func invalid(_ path: String) -> BasaltError {
        .modelConfigurationInvalid(path: path, reason: "cale: invalid cartridge pack or inconsistent metadata")
    }
}

extension CalePackIndex {
    package var root: URL { URL(fileURLWithPath: checksums.root, isDirectory: true) }

    package var hasByteRanks: Bool { checksums.contains("tiktoken.model") }

    package func read(_ name: String, limit: Int) throws(BasaltError) -> Data {
        try checksums.read(name, limit: limit)
    }

    package func verifiedURL(_ name: String) throws(BasaltError) -> URL {
        try checksums.verifyFile(name)
    }

    package func readManifest(for entry: CaleCartridgeEntry) throws(BasaltError) -> (CaleCheckpointManifest, Data) {
        guard catalog.entry(forAlias: entry.alias) == entry else { throw Self.invalid(entry.relativePath) }
        let name = "cartridges/\(entry.alias)/cartridge_meta.json"
        let bytes = try read(name, limit: CaleCheckpointManifestCore.maxManifestBytes)
        let ple: Data
        do {
            ple = try read("ple-store.json", limit: CaleCheckpointManifestCore.maxPLEStoreBytes)
        } catch {
            throw .modelConfigurationInvalid(path: "ple-store.json", reason: "cale: missing or invalid shared PLE descriptor")
        }
        let manifest: CaleCheckpointManifest
        do {
            manifest = try CaleCheckpointManifestCore.parse(manifestData: bytes, pleStoreData: ple)
            try CaleCheckpointManifestCore.validatePackedPLE(manifest, under: root)
        } catch {
            throw .modelConfigurationInvalid(path: name, reason: error.localizedDescription)
        }
        guard let store = manifest.pleStore, store.sourceRoot == ".", !store.shards.isEmpty else {
            throw Self.invalid("ple-store.json")
        }
        var names = Set<String>()
        for shard in store.shards {
            names.insert(shard.weight.file)
            if let file = shard.scales?.file { names.insert(file) }
            if let file = shard.biases?.file { names.insert(file) }
        }
        for file in names.sorted() { _ = try verifiedURL(file) }
        return (manifest, bytes)
    }
}

extension CaleCartridgeCatalog {
    package func compositionEntry(_ alias: String) throws(BasaltError) -> CaleCartridgeEntry {
        guard let entry = entry(forAlias: alias) else { throw .modelNotFound(identifier: alias) }
        guard (entry.packedShards?.count ?? 1) == 1 else {
            throw .modelConfigurationInvalid(path: entry.relativePath, reason: "cale: composition requires a single cartridge shard")
        }
        return entry
    }

    package static func load(manifestData data: Data, under directory: URL) throws(BasaltError) -> Self {
        if let pack = try CalePackIndex.discover(data: data, under: directory) { return pack.catalog }
        return try parse(manifestData: data, path: directory.appending(component: manifestFileName).path)
    }
}
