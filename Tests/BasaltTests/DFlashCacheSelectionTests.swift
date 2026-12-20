@testable import BasaltCore
@testable import BasaltInference
import Darwin
import Foundation
import Testing

@Suite("DFlash cache selection and unindexed shard validation (#1584)")
struct DFlashCacheSelectionTests {
    @Test("resolveCachedHFRepo falls back from partial unindexed refs/main and skips sidecar-only snapshots until missing shard arrives")
    func fallbackThenRecoverPreferredRevision() throws {
        let fm = FileManager.default
        let root = try Self.makeTempDir("dflash-cache-1584")
        defer { try? fm.removeItem(at: root) }

        let modelRoot = root.appending(path: "models--acme--draft")
        let olderComplete = modelRoot.appending(path: "snapshots/rev-older-complete")
        let sidecarOnly = modelRoot.appending(path: "snapshots/rev-sidecar-only")
        let preferredPartial = modelRoot.appending(path: "snapshots/rev-preferred-partial")
        let refsDir = modelRoot.appending(path: "refs")
        for dir in [olderComplete, sidecarOnly, preferredPartial, refsDir] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }

        try Self.touch(olderComplete.appending(component: "config.json"), contents: Data("{}".utf8))
        try Self.touch(olderComplete.appending(component: "model.safetensors"))
        try Self.touch(sidecarOnly.appending(component: "config.json"), contents: Data("{}".utf8))
        try Self.touch(sidecarOnly.appending(component: "mtp.safetensors"))
        try Self.touch(preferredPartial.appending(component: "config.json"), contents: Data("{}".utf8))
        try Self.touch(preferredPartial.appending(component: "model-00001-of-00002.safetensors"))

        try fm.setAttributes([.modificationDate: Date(timeIntervalSince1970: 1_000)], ofItemAtPath: olderComplete.path)
        try fm.setAttributes([.modificationDate: Date(timeIntervalSince1970: 2_000)], ofItemAtPath: sidecarOnly.path)
        try fm.setAttributes([.modificationDate: Date(timeIntervalSince1970: 3_000)], ofItemAtPath: preferredPartial.path)
        try Self.touch(refsDir.appending(component: "main"), contents: Data("rev-preferred-partial\n".utf8))

        let fallback = DFlash2PackLoader.resolveCachedHFRepo("acme/draft", cacheRoot: root)
        #expect(fallback?.lastPathComponent == "rev-older-complete")

        let fakeShardDir = preferredPartial.appending(component: "model-00002-of-00002.safetensors")
        try fm.createDirectory(at: fakeShardDir, withIntermediateDirectories: true)
        #expect(DFlash2PackLoader.resolveCachedHFRepo("acme/draft", cacheRoot: root)?.lastPathComponent == "rev-older-complete")

        try fm.removeItem(at: fakeShardDir)
        try Self.touch(fakeShardDir)
        let recovered = DFlash2PackLoader.resolveCachedHFRepo("acme/draft", cacheRoot: root)
        #expect(recovered?.lastPathComponent == "rev-preferred-partial")
    }

    @Test("resolveCachedHFRepo rejects partial unindexed snapshots alone across model and weight shard prefixes")
    func partialUnindexedSnapshotAloneIsRejected() throws {
        let fm = FileManager.default
        let root = try Self.makeTempDir("dflash-partial-only")
        defer { try? fm.removeItem(at: root) }

        let modelRoot = root.appending(path: "models--acme--partial")
        let snap1 = modelRoot.appending(path: "snapshots/s1")
        let snap2 = modelRoot.appending(path: "snapshots/s2")
        let snap3 = modelRoot.appending(path: "snapshots/s3")
        let refsDir = modelRoot.appending(path: "refs")
        for dir in [snap1, snap2, snap3, refsDir] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }

        try Self.touch(snap1.appending(component: "config.json"), contents: Data("{}".utf8))
        try Self.touch(snap1.appending(component: "model-00001-of-00002.safetensors"))
        try Self.touch(snap2.appending(component: "config.json"), contents: Data("{}".utf8))
        try Self.touch(snap2.appending(component: "weight-00001-of-00003.safetensors"))
        try Self.touch(snap2.appending(component: "weight-00003-of-00003.safetensors"))
        try Self.touch(snap3.appending(component: "config.json"), contents: Data("{}".utf8))
        try Self.touch(snap3.appending(component: "model-mtp.safetensors"))
        try Self.touch(refsDir.appending(component: "main"), contents: Data("s1\n".utf8))

        #expect(!DFlash2PackLoader.isCompleteDFlashSnapshot(snap1))
        #expect(!DFlash2PackLoader.isCompleteDFlashSnapshot(snap2))
        #expect(!DFlash2PackLoader.isCompleteDFlashSnapshot(snap3))
        #expect(DFlash2PackLoader.resolveCachedHFRepo("acme/partial", cacheRoot: root) == nil)
    }

    @Test("isCompleteDFlashSnapshot preserves single-file, complete numbered, symlinked, and indexed packs while rejecting unsafe names and directories")
    func preservesValidPacksAndRejectsUnsafeOrDirectoryEntries() throws {
        let fm = FileManager.default
        let root = try Self.makeTempDir("dflash-packs-1584")
        defer { try? fm.removeItem(at: root) }

        let singleDir = root.appending(path: "single")
        try fm.createDirectory(at: singleDir, withIntermediateDirectories: true)
        try Self.touch(singleDir.appending(component: "config.json"), contents: Data("{}".utf8))
        try Self.touch(singleDir.appending(component: "model.safetensors"))
        try Self.touch(singleDir.appending(component: "mtp.safetensors"))
        #expect(DFlash2PackLoader.isCompleteDFlashSnapshot(singleDir))

        let indexedDir = root.appending(path: "indexed")
        try fm.createDirectory(at: indexedDir, withIntermediateDirectories: true)
        try Self.touch(indexedDir.appending(component: "config.json"), contents: Data("{}".utf8))
        try Self.touch(indexedDir.appending(component: "model-00001-of-00002.safetensors"))
        try Self.touch(indexedDir.appending(component: "model-00002-of-00002.safetensors"))
        let goodIndex = #"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#
        try Self.touch(indexedDir.appending(component: "model.safetensors.index.json"), contents: Data(goodIndex.utf8))
        #expect(DFlash2PackLoader.isCompleteDFlashSnapshot(indexedDir))

        let unsafeIndexDir = root.appending(path: "unsafe-index")
        try fm.createDirectory(at: unsafeIndexDir, withIntermediateDirectories: true)
        try Self.touch(root.appending(component: "outside.safetensors"))
        try Self.touch(unsafeIndexDir.appending(component: "config.json"), contents: Data("{}".utf8))
        let unsafeIndex = #"{"weight_map":{"a":"../outside.safetensors"}}"#
        try Self.touch(unsafeIndexDir.appending(component: "model.safetensors.index.json"), contents: Data(unsafeIndex.utf8))
        #expect(!DFlash2PackLoader.isCompleteDFlashSnapshot(unsafeIndexDir))

        let dirShardIndexed = root.appending(path: "dir-shard-indexed")
        try fm.createDirectory(at: dirShardIndexed.appending(component: "model.safetensors"), withIntermediateDirectories: true)
        try Self.touch(dirShardIndexed.appending(component: "config.json"), contents: Data("{}".utf8))
        let dirIndex = #"{"weight_map":{"a":"model.safetensors"}}"#
        try Self.touch(dirShardIndexed.appending(component: "model.safetensors.index.json"), contents: Data(dirIndex.utf8))
        #expect(!DFlash2PackLoader.isCompleteDFlashSnapshot(dirShardIndexed))

        let dirConfig = root.appending(path: "dir-config")
        try fm.createDirectory(at: dirConfig.appending(component: "config.json"), withIntermediateDirectories: true)
        try Self.touch(dirConfig.appending(component: "model.safetensors"))
        #expect(!DFlash2PackLoader.isCompleteDFlashSnapshot(dirConfig))

        let blobs = root.appending(path: "blobs")
        let symSnap = root.appending(path: "snapshots/s1")
        try fm.createDirectory(at: blobs, withIntermediateDirectories: true)
        try fm.createDirectory(at: symSnap, withIntermediateDirectories: true)
        try Self.touch(blobs.appending(component: "cfg"), contents: Data("{}".utf8))
        try Self.touch(blobs.appending(component: "b1"))
        try Self.touch(blobs.appending(component: "b2"))
        try fm.createSymbolicLink(atPath: symSnap.appending(component: "config.json").path, withDestinationPath: "../../blobs/cfg")
        try fm.createSymbolicLink(atPath: symSnap.appending(component: "model-00001-of-00002.safetensors").path, withDestinationPath: "../../blobs/b1")
        try fm.createSymbolicLink(atPath: symSnap.appending(component: "model-00002-of-00002.safetensors").path, withDestinationPath: "../../blobs/b2")
        #expect(DFlash2PackLoader.isCompleteDFlashSnapshot(symSnap))

        try fm.removeItem(at: blobs.appending(component: "b2"))
        #expect(!DFlash2PackLoader.isCompleteDFlashSnapshot(symSnap))
    }

    @Test("isCompleteUnindexedShardSet validates complete numbered sets and rejects gaps, mismatches, unsafe names, and sidecars")
    func unindexedShardSetValueCoreValidation() {
        #expect(DFlash2PackLoader.isCompleteUnindexedShardSet(["model.safetensors"]))
        #expect(DFlash2PackLoader.isCompleteUnindexedShardSet(["model-00001-of-00001.safetensors"]))
        #expect(DFlash2PackLoader.isCompleteUnindexedShardSet(["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]))
        #expect(DFlash2PackLoader.isCompleteUnindexedShardSet(["model-00000-of-00002.safetensors", "model-00001-of-00002.safetensors"]))
        #expect(DFlash2PackLoader.isCompleteUnindexedShardSet(["weight-00001-of-00003.safetensors", "weight-00002-of-00003.safetensors", "weight-00003-of-00003.safetensors"]))
        #expect(DFlash2PackLoader.isCompleteUnindexedShardSet(["best-of-3.safetensors"]))

        #expect(!DFlash2PackLoader.isCompleteUnindexedShardSet([]))
        #expect(!DFlash2PackLoader.isCompleteUnindexedShardSet(["model-00001-of-00002.safetensors"]))
        #expect(!DFlash2PackLoader.isCompleteUnindexedShardSet(["weight-00001-of-00003.safetensors", "weight-00003-of-00003.safetensors"]))
        #expect(!DFlash2PackLoader.isCompleteUnindexedShardSet(["model-00000-of-00002.safetensors", "model-00002-of-00002.safetensors"]))
        #expect(!DFlash2PackLoader.isCompleteUnindexedShardSet(["model-00001-of-00002.safetensors", "model-00002-of-00003.safetensors"]))
        #expect(!DFlash2PackLoader.isCompleteUnindexedShardSet(["model-00001-of-00002.safetensors", "model-1-of-2.safetensors"]))
        #expect(!DFlash2PackLoader.isCompleteUnindexedShardSet(["model-00001-of-00000.safetensors"]))
        #expect(!DFlash2PackLoader.isCompleteUnindexedShardSet(["model-00003-of-00002.safetensors"]))
        #expect(!DFlash2PackLoader.isCompleteUnindexedShardSet(["-00001-of-00002.safetensors"]))
        #expect(!DFlash2PackLoader.isCompleteUnindexedShardSet(["../model.safetensors"]))
        #expect(!DFlash2PackLoader.isCompleteUnindexedShardSet(["mtp.safetensors"]))
        #expect(!DFlash2PackLoader.isCompleteUnindexedShardSet(["model.safetensors", "model-00001-of-00002.safetensors"]))
    }

    @Test("resolveCachedHFRepo rejects preferred FIFO, config-only, and sidecar-only indexed snapshots and falls back to complete snapshot (#1584)")
    func rejectsPreferredFifoAndNonPrimaryIndexedSnapshots() throws {
        let fm = FileManager.default
        let root = try Self.makeTempDir("dflash-idx-guards-1584")
        defer { try? fm.removeItem(at: root) }

        let modelRoot = root.appending(path: "models--acme--indexed")
        let validSnap = modelRoot.appending(path: "snapshots/rev-valid")
        let configIdxSnap = modelRoot.appending(path: "snapshots/rev-config-idx")
        let sidecarIdxSnap = modelRoot.appending(path: "snapshots/rev-sidecar-idx")
        let fifoIdxSnap = modelRoot.appending(path: "snapshots/rev-fifo-idx")
        let blobsDir = modelRoot.appending(path: "blobs")
        let refsDir = modelRoot.appending(path: "refs")
        for dir in [validSnap, configIdxSnap, sidecarIdxSnap, fifoIdxSnap, blobsDir, refsDir] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }

        try Self.touch(blobsDir.appending(component: "cfg"), contents: Data("{}".utf8))
        try Self.touch(blobsDir.appending(component: "w1"))
        try Self.touch(
            blobsDir.appending(component: "idx"),
            contents: Data(#"{"weight_map":{"a":"model.safetensors"}}"#.utf8)
        )
        try fm.createSymbolicLink(atPath: validSnap.appending(component: "config.json").path, withDestinationPath: "../../blobs/cfg")
        try fm.createSymbolicLink(atPath: validSnap.appending(component: "model.safetensors").path, withDestinationPath: "../../blobs/w1")
        try fm.createSymbolicLink(atPath: validSnap.appending(component: "model.safetensors.index.json").path, withDestinationPath: "../../blobs/idx")

        try Self.touch(configIdxSnap.appending(component: "config.json"), contents: Data("{}".utf8))
        try Self.touch(
            configIdxSnap.appending(component: "model.safetensors.index.json"),
            contents: Data(#"{"weight_map":{"a":"config.json"}}"#.utf8)
        )

        try Self.touch(sidecarIdxSnap.appending(component: "config.json"), contents: Data("{}".utf8))
        try Self.touch(sidecarIdxSnap.appending(component: "mtp.safetensors"))
        try Self.touch(
            sidecarIdxSnap.appending(component: "model.safetensors.index.json"),
            contents: Data(#"{"weight_map":{"a":"mtp.safetensors"}}"#.utf8)
        )

        try Self.touch(fifoIdxSnap.appending(component: "config.json"), contents: Data("{}".utf8))
        let fifoTarget = blobsDir.appending(component: "idx.fifo")
        #expect(Darwin.mkfifo(fifoTarget.path, 0o600) == 0)
        try fm.createSymbolicLink(
            atPath: fifoIdxSnap.appending(component: "model.safetensors.index.json").path,
            withDestinationPath: "../../blobs/idx.fifo"
        )

        try fm.setAttributes([.modificationDate: Date(timeIntervalSince1970: 1_000)], ofItemAtPath: validSnap.path)
        try fm.setAttributes([.modificationDate: Date(timeIntervalSince1970: 2_000)], ofItemAtPath: configIdxSnap.path)
        try fm.setAttributes([.modificationDate: Date(timeIntervalSince1970: 3_000)], ofItemAtPath: sidecarIdxSnap.path)
        try fm.setAttributes([.modificationDate: Date(timeIntervalSince1970: 4_000)], ofItemAtPath: fifoIdxSnap.path)

        for badRev in ["rev-config-idx", "rev-sidecar-idx", "rev-fifo-idx"] {
            try Self.touch(refsDir.appending(component: "main"), contents: Data("\(badRev)\n".utf8))
            let picked = DFlash2PackLoader.resolveCachedHFRepo("acme/indexed", cacheRoot: root)
            #expect(picked?.lastPathComponent == "rev-valid")
        }
        #expect(DFlash2PackLoader.isCompleteDFlashSnapshot(validSnap))
        #expect(!DFlash2PackLoader.isCompleteDFlashSnapshot(configIdxSnap))
        #expect(!DFlash2PackLoader.isCompleteDFlashSnapshot(sidecarIdxSnap))
        #expect(!DFlash2PackLoader.isCompleteDFlashSnapshot(fifoIdxSnap))
    }

    private static func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private static func touch(_ url: URL, contents: Data = Data([0])) throws {
        try contents.write(to: url)
    }
}
