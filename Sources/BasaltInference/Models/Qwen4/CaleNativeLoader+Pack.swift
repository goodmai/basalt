import BasaltCore
import Foundation
import MLXLLM
import MLXLMCommon

extension CaleNativeLoader {
    struct PackLayout {
        let index: CalePackIndex
        let config: Qwen4ExpConfiguration
        let layout: CaleLoadedLayout
    }

    public static func inspectLayout(at directory: URL) throws(BasaltError) -> CaleLoadedLayout {
        if let pack = try cartridgePack(at: directory) {
            return try inspectPack(pack, initialAlias: nil).layout
        }
        return try inspectSingleLayout(at: directory)
    }

    static func cartridgePack(at directory: URL) throws(BasaltError) -> CalePackIndex? {
        let name = CaleCartridgeCatalog.manifestFileName
        guard FileManager.default.fileExists(atPath: directory.appending(component: name).path) else { return nil }
        let root = try canonicalRoot(directory)
        let (data, _) = try readContainedBytes(
            relativePath: name, rootCanonical: root, maxBytes: CaleCartridgeCatalog.maxManifestBytes
        )
        return try CalePackIndex.discover(data: data, under: directory)
    }

    static func inspectPack(_ index: CalePackIndex, initialAlias: String?) throws(BasaltError) -> PackLayout {
        guard let alias = initialAlias ?? index.catalog.defaultAlias, let entry = index.catalog.entry(forAlias: alias) else {
            throw .modelNotFound(identifier: initialAlias ?? index.root.path)
        }
        let (manifest, bytes) = try index.readManifest(for: entry)
        let config = try packConfiguration(index)
        let schedule = try resolveSchedule(manifest: manifest, config: config, pleDescriptor: nil)
        let parent = index.root.appending(component: "cartridges").appending(component: alias)
        let part = try inspectSingleLayout(at: parent)
        guard part.backboneURL == nil, !part.hasConfigJSON, part.pleStoreDescriptor == nil,
              part.manifest.pleStore == nil, !part.manifest.layers.isEmpty,
              part.manifestSHA256 == entry.manifestSHA256 else {
            throw invalid(parent.path, "cale: expected an expert-only cartridge bound to the pack")
        }
        try part.verifyReadout(for: entry)
        let first = try index.catalog.verifyCartridgeFile(forAlias: alias, under: index.root)
        guard part.weightFileURLs.first?.path == first.path else {
            throw invalid(first.path, "cale: packed shard path changed")
        }
        let files = CaleCheckpointFiles(
            manifestURL: part.manifestURL, backboneURL: try index.verifiedURL("backbone.safetensors"),
            weightFileURLs: part.weightFileURLs, hasConfigJSON: true
        )
        let layout = CaleLoadedLayout(manifest: manifest, files: files, schedule: schedule).withManifestDigest(bytes)
        try layout.verifyReadout(for: entry)
        return PackLayout(index: index, config: config, layout: layout)
    }

    private static func packConfiguration(_ index: CalePackIndex) throws(BasaltError) -> Qwen4ExpConfiguration {
        let data = try index.read("config.json", limit: maxConfigBytes)
        guard let config = try? JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: data),
              Qwen4ExpModel.supportedModelTypes.contains(config.base.modelType) else {
            throw invalid("config.json", "cale: invalid Qwen4 pack configuration")
        }
        return try config.validated()
    }

    static func packedTokenizer(
        in directory: URL, pack: CalePackIndex?, vocabularySize: Int
    ) async throws -> any Tokenizer {
        if let pack, pack.hasByteRanks {
            return try CalePackTokenizer(
                model: pack.read("tiktoken.model", limit: 16 << 20),
                configuration: pack.read("tokenizer_config.json", limit: 1 << 20),
                vocabularySize: vocabularySize
            )
        }
        try checkDonorFiles(in: directory, vocabularySize: vocabularySize, pack: pack)
        return try await DefaultTokenizerLoader().load(from: directory)
    }
}
