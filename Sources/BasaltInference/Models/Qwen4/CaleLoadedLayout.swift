import BasaltCore
import Foundation
import MLX

extension CaleQwen4LayerSchedule {
    var matchesRaw3B: Bool {
        dropLayers == [3, 16, 24, 30] && fullAttentionCompactIndices.isEmpty
            && indexedAttentionCompactIndices == [6, 10, 14, 17, 21, 24, 27, 31, 35]
    }
}

public struct CaleCheckpointFiles: Sendable, Equatable {
    public let manifestURL: URL
    public let backboneURL: URL?
    public let weightFileURLs: [URL]
    public let hasConfigJSON: Bool
    public init(manifestURL: URL, backboneURL: URL? = nil, weightFileURLs: [URL], hasConfigJSON: Bool = false) {
        (self.manifestURL, self.backboneURL, self.weightFileURLs, self.hasConfigJSON) = (manifestURL, backboneURL, weightFileURLs, hasConfigJSON)
    }
}

public struct CaleLoadedLayout: Sendable, Equatable {
    public let manifest: CaleCheckpointManifest
    public let files: CaleCheckpointFiles
    public let schedule: CaleQwen4LayerSchedule
    public let pleStoreDescriptor: CalePLEStoreDescriptor?
    public internal(set) var rawCore: CaleRawCoreLayout?
    private(set) var manifestSHA256: String?

    func withManifestDigest(_ data: Data) -> Self {
        guard manifest.format == .cartridgeMLXv1 || manifest.microJev != nil else { return self }
        var layout = self
        layout.manifestSHA256 = CanonicalManifestDigest.sha256Hex(of: data)
        return layout
    }

    func verifyReadout(for entry: CaleCartridgeEntry) throws(BasaltError) {
        if let shards = entry.packedShards {
            let prefix = "cartridges/\(entry.alias)/"
            guard format == .cartridgeMLXv1, manifestURL.lastPathComponent == "cartridge_meta.json",
                  manifestURL.deletingLastPathComponent().lastPathComponent == entry.alias,
                  (entry.kind == .microJev) == (manifest.microJev != nil),
                  let digest = manifestSHA256, entry.manifestSHA256 == digest,
                  manifest.weightFiles.map({ prefix + $0 }) == shards.map(\.relativePath),
                  weightFileURLs.map(\.lastPathComponent) == manifest.weightFiles else {
                throw .modelConfigurationInvalid(path: entry.relativePath, reason: "cale: packed cartridge metadata mismatch")
            }
            return
        }
        guard manifest.microJev != nil || entry.manifestSHA256 != nil else { return }
        guard entry.kind == .microJev, manifest.microJev != nil,
              let expected = entry.manifestSHA256, expected.lowercased() == manifestSHA256 else {
            throw .modelConfigurationInvalid(path: entry.relativePath, reason: "Micro-Jev requires the matching manifest_sha256")
        }
    }

    public var format: CaleFormatKind { manifest.format }
    public var manifestURL: URL { files.manifestURL }
    public var backboneURL: URL? { files.backboneURL }
    public var weightFileURLs: [URL] { files.weightFileURLs }
    public var hasConfigJSON: Bool { files.hasConfigJSON }
    public var pleEnabled: Bool { schedule.pleEnabled }
    public init(manifest: CaleCheckpointManifest, files: CaleCheckpointFiles, schedule: CaleQwen4LayerSchedule, pleStoreDescriptor: CalePLEStoreDescriptor? = nil) {
        (self.manifest, self.files, self.schedule, self.pleStoreDescriptor) = (manifest, files, schedule, pleStoreDescriptor)
    }
}

public struct CaleLoadedPayload {
    public let layout: CaleLoadedLayout
    public let bucketedLayers: [Int: BucketedRaggedSwitchGLU]
    public let liveExpertMasks: [Int: MLXArray]
    public let sharedExpertDownDeltas: [Int: MLXArray]
    public let pleRowStore: NGramRowStore?
    public let backboneWeights: [String: MLXArray]
    public init(
        layout: CaleLoadedLayout, bucketedLayers: [Int: BucketedRaggedSwitchGLU], liveExpertMasks: [Int: MLXArray] = [:],
        sharedExpertDownDeltas: [Int: MLXArray] = [:], pleRowStore: NGramRowStore? = nil, backboneWeights: [String: MLXArray] = [:]
    ) {
        (self.layout, self.bucketedLayers, self.liveExpertMasks) = (layout, bucketedLayers, liveExpertMasks)
        (self.sharedExpertDownDeltas, self.pleRowStore, self.backboneWeights) = (sharedExpertDownDeltas, pleRowStore, backboneWeights)
    }
    public func close() { pleRowStore?.close() }
}
