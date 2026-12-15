import Darwin
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

private enum DeltaChainFixture {
    static func directory() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("basalt-delta-chain-\(UUID().uuidString)")
    }

    static func store(_ directory: URL, quotaBytes: Int64 = 64 << 20, maxChain: Int = 4) -> PromptCacheDeltaChainDiskStore {
        PromptCacheDeltaChainDiskStore(directory: directory, byteQuota: quotaBytes, maxDeltaChain: maxChain)
    }

    static func row(_ tokens: [Int]) -> MLXArray {
        MLXArray(tokens.map(Int32.init))[.newAxis]
    }

    static func tokens(count: Int, salt: Int = 0) -> [Int] {
        (0 ..< count).map { (($0 + salt * 7) % 200) + 1 }
    }

    static func identical(_ a: MLXArray, _ b: MLXArray) -> Bool {
        a.shape == b.shape && a.dtype == b.dtype && arrayEqual(a, b).item(Bool.self)
    }

    static func captureIncremental(model: any LanguageModel, segments: [[Int]]) throws -> ([Int], [PromptCacheDeltaSnapshot]) {
        let layers = try model.newCache(parameters: nil)
        var prefix: [Int] = []
        var snapshots: [PromptCacheDeltaSnapshot] = []
        for seg in segments {
            prefix.append(contentsOf: seg)
            eval(model(row(seg), cache: layers))
            snapshots.append(try PromptCacheDeltaSnapshot.capture(cache: layers))
        }
        return (prefix, snapshots)
    }

    static func assertCachesBitEqual(_ lhs: [any KVCache], _ rhs: [any KVCache]) throws {
        #expect(lhs.count == rhs.count)
        for (a, b) in zip(lhs, rhs) {
            #expect(type(of: a) == type(of: b))
            #expect(a.offset == b.offset)
            #expect(a.metaState == b.metaState)
            #expect(a.state.count == b.state.count)
            for (ta, tb) in zip(a.state, b.state) {
                #expect(identical(ta, tb))
            }
        }
    }

    static func assertNextLogitsEqual(model: any LanguageModel, nextToken: Int, lhs: [any KVCache], rhs: [any KVCache]) {
        let la = model(row([nextToken]), cache: lhs)
        let lb = model(row([nextToken]), cache: rhs)
        eval(la, lb)
        #expect(identical(la, lb))
    }

    static func metaDictionary(entryId: String, in directory: URL) throws -> [String: Any] {
        let data = try Data(contentsOf: directory.appendingPathComponent("\(entryId).meta.json"))
        let obj = try JSONSerialization.jsonObject(with: data)
        return try #require(obj as? [String: Any])
    }
}

@Suite("PromptCacheDeltaChainDiskStore (#1399)", .serialized)
struct PromptCacheDeltaChainDiskStoreTests {

    @Test("Base snapshot and depth 1..4 delta chain save restores bit-exact KV and logits vs full snapshot")
    func baseAndDepth1To4DenseDeltaChainIsBitExact() async throws {
        let dir = DeltaChainFixture.directory()
        let fullDir = DeltaChainFixture.directory()
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: fullDir)
        }
        let model = try TinyModel.make(.qwen3Small)
        let chunks = (0 ..< 5).map { i in DeltaChainFixture.tokens(count: 8, salt: i + 1) }
        let (allTokens, snapshots) = try DeltaChainFixture.captureIncremental(model: model, segments: chunks)
        let deltaStore = DeltaChainFixture.store(dir)
        let fullStore = DeltaChainFixture.store(fullDir)
        var entries: [PromptCacheDeltaEntry] = []
        var prefix: [Int] = []
        for (depth, chunk) in chunks.enumerated() {
            prefix.append(contentsOf: chunk)
            let saved = try #require(await deltaStore.save(tokens: prefix, fingerprint: "fp-qwen3", namespace: "chat", snapshot: snapshots[depth]))
            entries.append(saved)
            #expect(saved.depth == depth)
            #expect(saved.isDelta == (depth > 0))
            #expect(saved.parentId == (depth == 0 ? nil : entries[depth - 1].entryId))
            #expect(saved.prefixLength == prefix.count)
            let json = try DeltaChainFixture.metaDictionary(entryId: saved.entryId, in: dir)
            #expect(json["formatVersion"] as? Int == PromptCacheDeltaEntry.currentFormatVersion)
            #expect(json["entryId"] as? String == saved.entryId)
            #expect(json["depth"] as? Int == depth)
            #expect(json["isDelta"] as? Bool == (depth > 0))
            #expect(json["prefixLength"] as? Int == prefix.count)
            #expect(json["fingerprint"] as? String == "fp-qwen3")
        }
        let fullLeaf = try #require(await fullStore.save(tokens: allTokens, fingerprint: "fp-qwen3", namespace: "chat", snapshot: snapshots[4]))
        #expect(entries[4].byteSize < fullLeaf.byteSize)
        #expect(entries[4].slotShapes.allSatisfy { $0.deltaStart == 32 && $0.offset == 40 })
        let restoredDelta = try #require(await deltaStore.restore(for: allTokens + [9], fingerprint: "fp-qwen3", namespace: "chat"))
        let restoredFull = try #require(await fullStore.restore(for: allTokens + [9], fingerprint: "fp-qwen3", namespace: "chat"))
        #expect(restoredDelta.chainDepth == 4)
        #expect(restoredDelta.chainEntryIds == entries.map(\.entryId))
        let deltaLayers = try restoredDelta.instantiateCache()
        let fullLayers = try restoredFull.instantiateCache()
        try DeltaChainFixture.assertCachesBitEqual(deltaLayers, fullLayers)
        DeltaChainFixture.assertNextLogitsEqual(model: model, nextToken: 9, lhs: deltaLayers, rhs: fullLayers)
    }

    @Test("Hybrid recurrent and sliding-window delta chains restore bit-exact KV and logits", arguments: ["qwen35", "gemma3"])
    func hybridAndSlidingWindowDeltaChainIsBitExact(kind: String) async throws {
        let dir = DeltaChainFixture.directory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let model: any LanguageModel = kind == "qwen35" ? try TinyModel.make(.qwen35) : try TinyModel.make(.gemma3)
        let chunks = (0 ..< 4).map { i in DeltaChainFixture.tokens(count: 10, salt: i + 3) }
        let (allTokens, snapshots) = try DeltaChainFixture.captureIncremental(model: model, segments: chunks)
        let store = DeltaChainFixture.store(dir)
        var prefix: [Int] = []
        for (depth, chunk) in chunks.enumerated() {
            prefix.append(contentsOf: chunk)
            let saved = try #require(await store.save(tokens: prefix, fingerprint: "fp-\(kind)", snapshot: snapshots[depth]))
            #expect(saved.depth == depth)
        }
        let restored = try #require(await store.restore(for: allTokens + [5], fingerprint: "fp-\(kind)"))
        #expect(restored.chainDepth == 3)
        let restoredLayers = try restored.instantiateCache()
        let expectedLayers = try snapshots[3].instantiateCache()
        try DeltaChainFixture.assertCachesBitEqual(restoredLayers, expectedLayers)
        DeltaChainFixture.assertNextLogitsEqual(model: model, nextToken: 5, lhs: restoredLayers, rhs: expectedLayers)
    }

    @Test("MTP drafter KV cache and extra tensors delta-chain and restore bit-for-bit")
    func drafterDeltaChainIsBitExact() async throws {
        let dir = DeltaChainFixture.directory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = DeltaChainFixture.store(dir)
        let model = try TinyModel.make(.qwen3Small)
        let segs = [DeltaChainFixture.tokens(count: 6, salt: 1), DeltaChainFixture.tokens(count: 6, salt: 2), DeltaChainFixture.tokens(count: 6, salt: 3)]
        let mainLayers = try model.newCache(parameters: nil)
        let d0 = [KVCacheSimple(), KVCacheSimple()]
        var tokens: [Int] = []
        var expectedSnap: PromptCacheDeltaSnapshot?
        for (idx, seg) in segs.enumerated() {
            tokens.append(contentsOf: seg)
            eval(model(DeltaChainFixture.row(seg), cache: mainLayers))
            let prev = idx * 6
            let nextK = MLXRandom.normal([1, 2, 6, 8], key: MLXRandom.key(UInt64(idx * 2 + 1)))
            let nextV = MLXRandom.normal([1, 2, 6, 8], key: MLXRandom.key(UInt64(idx * 2 + 2)))
            let seedTok = MLXArray([Int32(idx + 11)])
            let carry = MLXRandom.normal([1, 1, 16], key: MLXRandom.key(UInt64(idx + 100)))
            eval(nextK, nextV, seedTok, carry)
            if prev == 0 {
                d0.forEach { $0.state = [nextK, nextV]; $0.offset = 6 }
            } else {
                d0.forEach {
                    $0.state = [concatenated([$0.state[0], nextK], axis: 2), concatenated([$0.state[1], nextV], axis: 2)]
                    $0.offset = prev + 6
                }
            }
            let drafter = MTPDrafterState(cache: d0, nextPosition: prev + 6, seedToken: seedTok, seedHidden: nil, proposalAppended: idx, carryHidden: carry)
            let snap = try PromptCacheDeltaSnapshot.capture(cache: mainLayers, drafter: drafter)
            expectedSnap = snap
            let entry = try #require(await store.save(tokens: tokens, fingerprint: "fp-mtp", snapshot: snap))
            #expect(entry.depth == idx)
            #expect(entry.drafter?.slotShapes.allSatisfy { $0.deltaStart == prev && $0.offset == prev + 6 } == true)
        }
        let restored = try #require(await store.restore(for: tokens, fingerprint: "fp-mtp"))
        let restoredDrafter = try #require(try restored.instantiateDrafter())
        let expectedDrafter = try #require(try expectedSnap?.instantiateDrafter())
        try DeltaChainFixture.assertCachesBitEqual(restoredDrafter.cache, expectedDrafter.cache)
        #expect(restoredDrafter.nextPosition == expectedDrafter.nextPosition)
        #expect(restoredDrafter.proposalAppended == expectedDrafter.proposalAppended)
        #expect(DeltaChainFixture.identical(try #require(restoredDrafter.seedToken), try #require(expectedDrafter.seedToken)))
        #expect(DeltaChainFixture.identical(try #require(restoredDrafter.carryHidden), try #require(expectedDrafter.carryHidden)))
    }

    @Test("Extending past maxDeltaChain = 4 triggers automatic full-snapshot rebase and persists across reload")
    func automaticRebaseAtMaxDeltaChain() async throws {
        let dir = DeltaChainFixture.directory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let model = try TinyModel.make(.qwen3Small)
        let chunks = (0 ..< 7).map { i in DeltaChainFixture.tokens(count: 6, salt: i + 10) }
        let (allTokens, snapshots) = try DeltaChainFixture.captureIncremental(model: model, segments: chunks)
        let store = DeltaChainFixture.store(dir)
        var prefix: [Int] = []
        var savedEntries: [PromptCacheDeltaEntry] = []
        for (i, chunk) in chunks.enumerated() {
            prefix.append(contentsOf: chunk)
            let entry = try #require(await store.save(tokens: prefix, fingerprint: "fp-rebase", snapshot: snapshots[i]))
            savedEntries.append(entry)
        }
        #expect(savedEntries[4].depth == 4)
        #expect(savedEntries[5].depth == 0)
        #expect(savedEntries[5].parentId == nil)
        #expect(!savedEntries[5].isDelta)
        #expect(savedEntries[6].depth == 1)
        #expect(savedEntries[6].parentId == savedEntries[5].entryId)
        let stats = try await store.stats()
        #expect(stats.rebases == 1)
        #expect(stats.baseCount == 2)
        #expect(stats.deltaCount == 5)
        let reloaded = DeltaChainFixture.store(dir)
        let restored = try #require(await reloaded.restore(for: allTokens, fingerprint: "fp-rebase"))
        #expect(restored.chainEntryIds == [savedEntries[5].entryId, savedEntries[6].entryId])
        try DeltaChainFixture.assertCachesBitEqual(try restored.instantiateCache(), try snapshots[6].instantiateCache())
    }
}

extension PromptCacheDeltaChainDiskStoreTests {
    private static func expectChainError(_ body: () async throws -> Void, matches: (PromptCacheDeltaChainError) -> Bool) async {
        do {
            try await body()
            Issue.record("Expected PromptCacheDeltaChainError")
        } catch let error as PromptCacheDeltaChainError {
            #expect(matches(error))
        } catch {
            Issue.record("Unexpected error: \(error)")
        }
    }

    @Test("Quota eviction removes leaves first, protects extending ancestors, and leaves zero orphans")
    func quotaEvictionLeavesNoOrphans() async throws {
        let dir = DeltaChainFixture.directory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let model = try TinyModel.make(.qwen3Small)
        let segsA = [DeltaChainFixture.tokens(count: 8, salt: 1), DeltaChainFixture.tokens(count: 8, salt: 2), DeltaChainFixture.tokens(count: 8, salt: 3)]
        let (_, snapsA) = try DeltaChainFixture.captureIncremental(model: model, segments: segsA)
        let (toksB, snapsB) = try DeltaChainFixture.captureIncremental(model: model, segments: [DeltaChainFixture.tokens(count: 8, salt: 30)])
        let probe = DeltaChainFixture.store(dir)
        var pA: [Int] = []
        var chainA: [PromptCacheDeltaEntry] = []
        for (i, seg) in segsA.prefix(2).enumerated() {
            pA.append(contentsOf: seg)
            chainA.append(try #require(await probe.save(tokens: pA, fingerprint: "fp", snapshot: snapsA[i])))
        }
        let eB = try #require(await probe.save(tokens: toksB, fingerprint: "fp", snapshot: snapsB[0]))
        let tightQuota = chainA[0].byteSize + chainA[1].byteSize + eB.byteSize
        let tightStore = DeltaChainFixture.store(dir, quotaBytes: tightQuota)
        try await tightStore.reload()
        let c2 = try #require(await tightStore.save(tokens: pA + segsA[2], fingerprint: "fp", snapshot: snapsA[2]))
        #expect(c2.parentId == chainA[1].entryId)
        #expect(try await tightStore.entry(id: eB.entryId) == nil)
        #expect(try await tightStore.entry(id: chainA[0].entryId) != nil)
        #expect(try await tightStore.entry(id: chainA[1].entryId) != nil)
        try await verifyEvictionAndPrune(dir: dir, model: model, chainA: chainA, c2: c2)
    }

    private func verifyEvictionAndPrune(dir: URL, model: any LanguageModel, chainA: [PromptCacheDeltaEntry], c2: PromptCacheDeltaEntry) async throws {
        let (toksC, snapsC) = try DeltaChainFixture.captureIncremental(model: model, segments: [DeltaChainFixture.tokens(count: 24, salt: 55)])
        let quotaForC = chainA[0].byteSize + chainA[1].byteSize + c2.byteSize
        let evictStore = DeltaChainFixture.store(dir, quotaBytes: quotaForC)
        try await evictStore.reload()
        _ = try await evictStore.restore(for: chainA[0].tokens, fingerprint: "fp")
        if let savedC = try await evictStore.save(tokens: toksC, fingerprint: "fp", snapshot: snapsC[0]) {
            #expect(savedC.depth == 0)
        }
        let remaining = try await evictStore.entries()
        let ids = Set(remaining.map(\.entryId))
        for item in remaining where item.parentId != nil {
            #expect(ids.contains(item.parentId ?? ""))
        }
        #expect(try await evictStore.stats().totalBytes <= quotaForC)
        let pruned = try await evictStore.prune(olderThan: Date.distantFuture)
        #expect(pruned.entriesRemoved == remaining.count)
        #expect(try await evictStore.entries().isEmpty)
    }

    @Test("Corrupt parent fallback, orphan purge, and fingerprint mismatch rejection")
    func corruptParentAndFingerprintRejection() async throws {
        let dir = DeltaChainFixture.directory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let model = try TinyModel.make(.qwen3Small)
        let segs = [DeltaChainFixture.tokens(count: 6, salt: 1), DeltaChainFixture.tokens(count: 6, salt: 2), DeltaChainFixture.tokens(count: 6, salt: 3)]
        let (allTokens, snaps) = try DeltaChainFixture.captureIncremental(model: model, segments: segs)
        let store = DeltaChainFixture.store(dir)
        let base = try #require(await store.save(tokens: segs[0], fingerprint: "fp-good", namespace: "ns1", snapshot: snaps[0]))
        let d1 = try #require(await store.save(tokens: segs[0] + segs[1], fingerprint: "fp-good", namespace: "ns1", snapshot: snaps[1]))
        let d2 = try #require(await store.save(tokens: allTokens, fingerprint: "fp-good", namespace: "ns1", snapshot: snaps[2]))
        let fallback = try #require(await store.save(tokens: segs[0] + [240], fingerprint: "fp-good", namespace: "ns1", snapshot: snaps[0]))
        #expect(fallback.parentId == base.entryId)
        #expect(try await store.restore(for: allTokens, fingerprint: "fp-other", namespace: "ns1") == nil)
        #expect(try await store.restore(for: allTokens, fingerprint: "fp-good", namespace: "ns2") == nil)
        await Self.expectChainError({
            _ = try await store.loadEntry(entryId: d2.entryId, expectedFingerprint: "fp-other", namespace: "ns1")
        }, matches: { $0 == .fingerprintMismatch(expected: "fp-other", actual: "fp-good") })
        try Data("bad-leaf".utf8).write(to: dir.appendingPathComponent("\(d2.entryId).safetensors"))
        let fellBackToParent = try #require(await store.restore(for: allTokens, fingerprint: "fp-good", namespace: "ns1"))
        #expect(fellBackToParent.entry.entryId == d1.entryId)
        #expect(try await store.entry(id: d2.entryId) == nil)
        try Data("bad".utf8).write(to: dir.appendingPathComponent("\(base.entryId).safetensors"))
        #expect(try await store.restore(for: allTokens, fingerprint: "fp-good", namespace: "ns1") == nil)
        #expect(try await store.stats().orphanCleanups >= 3)
        #expect(try await store.entry(id: d1.entryId) == nil)
        #expect(try await store.entry(id: fallback.entryId) == nil)
    }
}

extension PromptCacheDeltaChainDiskStoreTests {
    @Test("DJ-16 path traversal, symlinked cache dir, and symlinked entry files are refused")
    func pathTraversalAndSymlinkRefusalDJ16() async throws {
        let root = DeltaChainFixture.directory()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let realDir = root.appendingPathComponent("real")
        let linkDir = root.appendingPathComponent("link")
        try FileManager.default.createDirectory(at: realDir, withIntermediateDirectories: true)
        #expect(Darwin.symlink(realDir.path, linkDir.path) == 0)
        let symStore = DeltaChainFixture.store(linkDir)
        await Self.expectChainError({ _ = try await symStore.stats() }, matches: { $0 == .symlinkRefused(linkDir.path) })
        let realStore = DeltaChainFixture.store(realDir)
        for badId in ["../evil", "sub/entry", ".hidden", "", "bad.id"] {
            await Self.expectChainError({ _ = try await realStore.loadEntry(entryId: badId) }, matches: { $0 == .pathTraversalRefused(badId) })
            await Self.expectChainError({ _ = try await realStore.remove(entryId: badId) }, matches: { $0 == .pathTraversalRefused(badId) })
        }
        let model = try TinyModel.make(.qwen3Small)
        let (toks, snaps) = try DeltaChainFixture.captureIncremental(model: model, segments: [DeltaChainFixture.tokens(count: 6, salt: 8)])
        let valid = try #require(await realStore.save(tokens: toks, fingerprint: "fp", snapshot: snaps[0]))
        let tensorURL = realDir.appendingPathComponent("\(valid.entryId).safetensors")
        let decoyURL = root.appendingPathComponent("decoy.safetensors")
        try Data(contentsOf: tensorURL).write(to: decoyURL)
        #expect(Darwin.unlink(tensorURL.path) == 0)
        #expect(Darwin.symlink(decoyURL.path, tensorURL.path) == 0)
        await Self.expectChainError({ _ = try await realStore.loadEntry(entryId: valid.entryId, expectedFingerprint: "fp") }, matches: { _ in true })
        try await realStore.reload()
        #expect(try await realStore.entry(id: valid.entryId) == nil)
    }

    @Test("Concurrent save, restore, and prune across tasks remain consistent without races")
    func concurrentSaveRestoreStress() async throws {
        let dir = DeltaChainFixture.directory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let model = try TinyModel.make(.qwen3Small)
        let segsA = (0 ..< 5).map { i in DeltaChainFixture.tokens(count: 6, salt: i + 1) }
        let segsB = (0 ..< 3).map { i in DeltaChainFixture.tokens(count: 6, salt: i + 20) }
        let (allA, snapsA) = try DeltaChainFixture.captureIncremental(model: model, segments: segsA)
        let (allB, snapsB) = try DeltaChainFixture.captureIncremental(model: model, segments: segsB)
        let store = DeltaChainFixture.store(dir)
        let restoredResults = try await withThrowingTaskGroup(of: [(Bool, RestoredPromptCacheDelta)].self) { group in
            for worker in 0 ..< 8 {
                group.addTask {
                    let isBranchA = worker.isMultiple(of: 2)
                    let segs = isBranchA ? segsA : segsB
                    let snaps = isBranchA ? snapsA : snapsB
                    let full = isBranchA ? allA : allB
                    var local: [(Bool, RestoredPromptCacheDelta)] = []
                    var prefix: [Int] = []
                    for (idx, seg) in segs.enumerated() {
                        prefix.append(contentsOf: seg)
                        _ = try await store.save(tokens: prefix, fingerprint: "fp-stress", namespace: isBranchA ? "a" : "b", snapshot: snaps[idx])
                        if let hit = try await store.restore(for: full, fingerprint: "fp-stress", namespace: isBranchA ? "a" : "b") {
                            local.append((isBranchA, hit))
                        }
                    }
                    if worker == 7 { _ = try await store.prune(olderThan: nil) }
                    _ = try await store.stats()
                    return local
                }
            }
            var collected: [(Bool, RestoredPromptCacheDelta)] = []
            for try await batch in group { collected.append(contentsOf: batch) }
            return collected
        }
        #expect(!restoredResults.isEmpty)
        let expectedFullA = try snapsA[4].instantiateCache()
        let expectedFullB = try snapsB[2].instantiateCache()
        for (isA, restored) in restoredResults where restored.usableTokens == (isA ? allA.count : allB.count) {
            try DeltaChainFixture.assertCachesBitEqual(try restored.instantiateCache(), isA ? expectedFullA : expectedFullB)
        }
        #expect(try await store.stats().entryCount >= 8)
    }
}
