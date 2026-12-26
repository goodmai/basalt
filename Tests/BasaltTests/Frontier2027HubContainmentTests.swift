import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("Frontier 2027 Hub blob symlink containment across indexed, unindexed, and fallback paths (#1594)", .serialized)
struct Frontier2027HubContainmentTests {
    private static let matJSON = """
    {"model_type":"matformer","architectures":["MatFormerForCausalLM"],"vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"tie_word_embeddings":true}
    """

    private static func saveBlob(_ arrays: [String: MLXArray], to url: URL) throws {
        let staged = url.appendingPathExtension("safetensors")
        try MLX.save(arrays: arrays, url: staged)
        try FileManager.default.moveItem(at: staged, to: url)
    }

    private static func makeMatWeights() throws -> (Data, [String: MLXArray]) {
        let data = Data(matJSON.utf8)
        let model = try MatFormerModel(configurationData: data)
        eval(model)
        return (data, Dictionary(uniqueKeysWithValues: model.parameters().flattened()))
    }

    private static func expectUnsafeShardRejection(at dir: URL, label: String) async {
        do {
            _ = try await ModelContainerLoadRequest.loadResidentContainer(from: dir, tokenizerLoader: ByteTokenizerLoader())
            Issue.record("Expected unsafe shard rejection for \(label)")
        } catch let err as BasaltError {
            #expect(err.localizedDescription.contains("Unsafe shard path"), "\(label): \(err.localizedDescription)")
        } catch {
            Issue.record("Unexpected error for \(label): \(error)")
        }
    }

    @Test("Indexed, unindexed, and missing-index-fallback HF snapshot blob symlinks load cleanly")
    func allowedHubBlobSymlinksAndFallbackLoad() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "r5-hub-ok-\(UUID().uuidString)")
        try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let (matData, matWeights) = try Self.makeMatWeights()
        let matKeys = matWeights.keys.sorted()
        let splitAt = max(1, matKeys.count / 2)
        let partA = Dictionary(uniqueKeysWithValues: matKeys.prefix(splitAt).compactMap { k in matWeights[k].map { (k, $0) } })
        let partB = Dictionary(uniqueKeysWithValues: matKeys.dropFirst(splitAt).compactMap { k in matWeights[k].map { (k, $0) } })
        var wm: [String: String] = [:]
        for k in partA.keys { wm[k] = "model-01.safetensors" }
        for k in partB.keys { wm[k] = "model-02.safetensors" }

        let hubRoot = tmp.appending(component: "hub")
        let (sharedBlobs, repoRoot) = (hubRoot.appending(component: "blobs"), hubRoot.appending(component: "models--foo--bar"))
        let (repoBlobs, snapDir) = (repoRoot.appending(component: "blobs"), repoRoot.appending(path: "snapshots/abc"))
        let unidxSnap = repoRoot.appending(path: "snapshots/unidx")
        let fallbackDir = repoRoot.appending(path: "snapshots/fallback")
        for d in [sharedBlobs, repoBlobs, snapDir, unidxSnap, fallbackDir] {
            try fm.createDirectory(at: d, withIntermediateDirectories: true)
        }
        try Self.saveBlob(partA, to: repoBlobs.appending(component: "blobA"))
        try Self.saveBlob(partB, to: sharedBlobs.appending(component: "blobB"))
        try Self.saveBlob(matWeights, to: repoBlobs.appending(component: "blobFull"))

        try matData.write(to: snapDir.appending(component: "config.json"))
        try JSONSerialization.data(withJSONObject: ["weight_map": wm]).write(to: snapDir.appending(component: "model.safetensors.index.json"))
        try fm.createSymbolicLink(atPath: snapDir.appending(component: "model-01.safetensors").path, withDestinationPath: "../../blobs/blobA")
        try fm.createSymbolicLink(atPath: snapDir.appending(component: "model-02.safetensors").path, withDestinationPath: "../../../blobs/blobB")
        _ = try await ModelContainerLoadRequest.loadResidentContainer(from: snapDir, tokenizerLoader: ByteTokenizerLoader())

        try matData.write(to: unidxSnap.appending(component: "config.json"))
        try fm.createSymbolicLink(atPath: unidxSnap.appending(component: "model-01.safetensors").path, withDestinationPath: "../../blobs/blobFull")
        _ = try await ModelContainerLoadRequest.loadResidentContainer(from: unidxSnap, tokenizerLoader: ByteTokenizerLoader())

        try matData.write(to: fallbackDir.appending(component: "config.json"))
        try JSONSerialization.data(withJSONObject: ["weight_map": ["a": "missing.safetensors"]]).write(to: fallbackDir.appending(component: "model.safetensors.index.json"))
        try fm.createSymbolicLink(atPath: fallbackDir.appending(component: "model.safetensors").path, withDestinationPath: "../../blobs/blobFull")
        _ = try await ModelContainerLoadRequest.loadResidentContainer(from: fallbackDir, tokenizerLoader: ByteTokenizerLoader())
    }

    @Test("External shard and index symlinks fail closed on indexed, unindexed, missing-index fallback, and index-symlink paths")
    func externalSymlinksFailClosedAcrossAllSelectionPaths() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "r5-hub-evil-\(UUID().uuidString)")
        try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let (matData, matWeights) = try Self.makeMatWeights()
        let outsideBlob = tmp.appending(component: "outside.safetensors")
        let outsideIdx = tmp.appending(component: "outside.index.json")
        try MLX.save(arrays: matWeights, url: outsideBlob)
        let evilWm = Dictionary(uniqueKeysWithValues: matWeights.keys.map { ($0, "model-01.safetensors") })
        try JSONSerialization.data(withJSONObject: ["weight_map": evilWm]).write(to: outsideIdx)

        for (name, mode) in [("indexed", 0), ("unindexed", 1), ("missing-fallback", 2), ("index-symlink", 3)] {
            let dir = tmp.appending(component: name)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            try matData.write(to: dir.appending(component: "config.json"))
            if mode == 0 {
                try JSONSerialization.data(withJSONObject: ["weight_map": evilWm]).write(to: dir.appending(component: "model.safetensors.index.json"))
            } else if mode == 2 {
                try JSONSerialization.data(withJSONObject: ["weight_map": ["a": "missing.safetensors"]]).write(to: dir.appending(component: "model.safetensors.index.json"))
            } else if mode == 3 {
                try fm.createSymbolicLink(atPath: dir.appending(component: "model.safetensors.index.json").path, withDestinationPath: outsideIdx.path)
            }
            if mode != 3 {
                try fm.createSymbolicLink(atPath: dir.appending(component: "model-01.safetensors").path, withDestinationPath: outsideBlob.path)
            }
            await Self.expectUnsafeShardRejection(at: dir, label: name)
        }
    }
}
