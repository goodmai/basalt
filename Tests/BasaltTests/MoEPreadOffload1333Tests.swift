import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("MoE pread offload policy, Fit-to-Memory 4 GB headroom, eviction policies, anti-eviction shield, and 64-bit offsets (#1333)")
struct MoEPreadOffload1333CoreTests {
    @Test("Fractional residentFraction validates 0.05...0.95 bounds and CLI options enforce strict boundary checks")
    func fractionalResidencyAndCLIValidation() throws {
        #expect(MoEFitToMemoryCalculator.clampFraction(0.01) == 0.05)
        #expect(MoEFitToMemoryCalculator.clampFraction(0.99) == 0.95)
        #expect(MoEFitToMemoryCalculator.clampFraction(.nan) == 0.05)
        #expect(try MoEFitToMemoryCalculator.validateFraction(0.25) == 0.25)
        #expect(throws: BasaltError.self) { _ = try MoEFitToMemoryCalculator.validateFraction(0.04) }
        #expect(throws: BasaltError.self) { _ = try MoEFitToMemoryCalculator.validateFraction(0.96) }

        let parsed = try ExpertStreamingOptions.parse([
            "--expert-streaming",
            "--expert-resident-fraction", "0.25",
            "--expert-eviction-policy", "s3fifo",
        ])
        let setting = try #require(parsed.setting)
        #expect(setting.residentFraction == 0.25)
        #expect(setting.evictionPolicy == .s3fifo)
        #expect(throws: (any Error).self) {
            try ExpertStreamingOptions.parse(["--expert-resident-fraction", "0.25"])
        }
        #expect(throws: (any Error).self) {
            try ExpertStreamingOptions.parse(["--expert-streaming", "--expert-resident-fraction", "0.02"])
        }
        #expect(throws: (any Error).self) {
            try ExpertStreamingOptions.parse(["--expert-streaming", "--expert-eviction-policy", "bogus"])
        }
    }

    @Test("Automatic Fit-to-Memory preserves 4 GB prompt headroom and offloads PLE to SSD on 24 GB UMA")
    func fitToMemoryPreservesHeadroomAndOffloadsPLE() {
        let gib = Int64(1_073_741_824)
        let gemmaInput = MoEFitToMemoryCalculator.Input(
            availableBytes: ByteCount(16 * gib),
            denseWeightsBytes: ByteCount(Int64(4.69 * Double(gib))),
            expertBytesTotal: ByteCount(Int64(9.59 * Double(gib))),
            pleBytes: ByteCount(2 * gib)
        ).withOverrides(ramTierBytes: ByteCount(2 * gib))
        let gemmaPlan = MoEFitToMemoryCalculator.calculate(gemmaInput)
        #expect(gemmaPlan.reservedPromptHeadroomBytes == MoEFitToMemoryCalculator.defaultPromptHeadroomBytes)
        #expect(gemmaPlan.pleOffloadedToSSD)
        #expect(gemmaPlan.fitsWithinMemory)
        #expect(gemmaPlan.residentFraction >= 0.05 && gemmaPlan.residentFraction <= 0.95)
        #expect(gemmaPlan.gpuExpertCacheBytes + gemmaPlan.ramExpertCacheBytes + gemmaInput.denseWeightsBytes + gemmaPlan.reservedPromptHeadroomBytes <= gemmaInput.availableBytes)
        #expect(gemmaPlan.shieldProtectedBytes == gemmaPlan.gpuExpertCacheBytes + gemmaPlan.ramExpertCacheBytes)
    }

    @Test("Pluggable eviction policies distinguish LRU, LFU, and scan-resistant S3-FIFO on ExpertSlotTable")
    func pluggableEvictionPolicies() throws {
        var lru = ExpertSlotTable(slots: 2, evictionPolicy: .lru)
        for batch in [[10, 20], [10], [10], [20], [30]] {
            let placed = lru.place(batch)
            _ = try #require(placed)
        }
        #expect(lru.slot(of: 10) == nil && lru.slot(of: 20) != nil && lru.slot(of: 30) != nil)

        var lfu = ExpertSlotTable(slots: 2, evictionPolicy: .lfu)
        for batch in [[10, 20], [10], [10], [20], [30]] {
            let placed = lfu.place(batch)
            _ = try #require(placed)
        }
        #expect(lfu.slot(of: 10) != nil && lfu.slot(of: 20) == nil && lfu.slot(of: 30) != nil)

        var s3fifo = ExpertSlotTable(slots: 2, evictionPolicy: .s3fifo)
        for batch in [[1, 2], [1], [99]] {
            let placed = s3fifo.place(batch)
            _ = try #require(placed)
        }
        #expect(s3fifo.slot(of: 1) != nil && s3fifo.slot(of: 2) == nil && s3fifo.slot(of: 99) != nil)
        let scanStep = s3fifo.place([100])
        _ = try #require(scanStep)
        #expect(s3fifo.slot(of: 1) != nil && s3fifo.slot(of: 99) == nil && s3fifo.slot(of: 100) != nil)
    }

    @Test("TwoTierExpertCacheCore demotes evicted GPU experts into RAM and promotes back without disk misses")
    func twoTierCacheCoreDemotionAndPromotion() throws {
        var core = TwoTierExpertCacheCore(gpuSlots: 2, ramSlots: 2, evictionPolicy: .lru)
        let s1 = core.step([0, 1])
        let d1 = try #require(s1)
        #expect(d1.diskMisses == 2 && d1.gpuHits == 0 && d1.ramHits == 0)
        let s2 = core.step([0, 2])
        let d2 = try #require(s2)
        #expect(d2.gpuHits == 1 && d2.diskMisses == 1 && d2.demotionsToRAM.count == 1)
        #expect(d2.demotionsToRAM[0].expert == 1)
        #expect(core.tier(of: 1) == .ram(slot: d2.demotionsToRAM[0].ramSlot))
        let s3 = core.step([0, 1])
        let d3 = try #require(s3)
        #expect(d3.gpuHits == 1 && d3.ramHits == 1 && d3.diskMisses == 0)
        #expect(d3.ramPromotions.count == 1 && d3.ramPromotions[0].expert == 1)
        #expect(core.totalRAMPromotions == 1 && core.totalDemotionsToRAM == 2)
    }

    @Test("Anti-eviction shield prevents RAM prompt cache from encroaching on offloaded MoE slabs under tight UMA")
    func antiEvictionShieldProtectsMoESlabs() {
        let gib = Int64(1_073_741_824)
        let shield = MoESlabAntiEvictionShield(protectedSlabBytes: ByteCount(10 * gib))
        let allowed = shield.clampPromptCacheBudget(
            workingSet: ByteCount(16 * gib),
            uncachedActive: ByteCount(6 * gib),
            requestedPromptBudget: ByteCount(8 * gib),
            cacheReserve: ByteCount(512 << 20),
            scratchReserve: ByteCount(512 << 20)
        )
        #expect(allowed <= ByteCount(16 * gib) - shield.totalReservedBytes - ByteCount(1 * gib))
        #expect(!shield.canAdmitPromptCache(
            currentPromptBytes: allowed,
            incomingBytes: ByteCount(256 << 20),
            workingSet: ByteCount(16 * gib),
            uncachedActive: ByteCount(6 * gib),
            cacheReserve: ByteCount(512 << 20),
            scratchReserve: ByteCount(512 << 20)
        ))

        let policy = HeadroomPolicy(
            workingSet: ByteCount(16 * gib),
            activeMemory: ByteCount(11 * gib),
            promptCacheBytes: ByteCount(2 * gib),
            fullPromptCacheBudget: ByteCount(8 * gib),
            configuredGPUCacheLimit: Int(512 << 20),
            configuredHybridAnchors: 2,
            wiresWorkingSet: false,
            coordinatorDirective: .relaxed,
            currentDirective: .relaxed,
            observedSnapshotBytes: ByteCount(64 << 20),
            moESlabShieldBytes: ByteCount(10 * gib)
        )
        #expect(policy.promptCacheByteBudget <= ByteCount(16 * gib) - shield.totalReservedBytes)
    }

    @Test("64-bit UInt64 offset math handles 74B-400B+ MoE offsets past 4 GiB and rejects overflow")
    func checkedOffset64HandlesLargeModelsAndOverflow() throws {
        let over4GiB = UInt64(UInt32.max) + 1_048_576
        let offset80GiB = try CheckedOffset64.byteOffset(base: over4GiB, index: 64, strideBytes: 1_073_741_824)
        #expect(offset80GiB == over4GiB + 64 * 1_073_741_824)
        #expect(try CheckedOffset64.toInt64(offset80GiB) == Int64(offset80GiB))
        #expect(try CheckedOffset64.toOffT(offset80GiB) == off_t(offset80GiB))

        let entry: [String: Any] = ["data_offsets": [NSNumber(value: over4GiB), NSNumber(value: over4GiB + 4096)]]
        let parsed = try #require(CheckedOffset64.parseDataOffsets(
            from: entry, headerBytes: 128, fileSize: over4GiB + 8192))
        #expect(parsed.offset == 8 + 128 + over4GiB)
        #expect(parsed.length == 4096)

        #expect(throws: BasaltError.self) {
            _ = try CheckedOffset64.add(UInt64.max - 8, 16)
        }
        #expect(throws: BasaltError.self) {
            _ = try CheckedOffset64.byteOffset(base: 0, index: -1, strideBytes: 64)
        }
    }

    @Test("Qwen4 hyper-connection projections stay at 8-bit in sub-4-bit packs")
    func qwen4HyperConnectionPrecisionPreserved() {
        let down = "model.layers.3.attn_hyper_connection.input_mix_weight_down.weight"
        let up = "model.layers.3.mlp_hyper_connection.input_mix_weight_up"
        let mlp = "model.layers.3.mlp.gate_proj.weight"
        #expect(Qwen4HyperConnectionPrecisionPolicy.isHyperConnectionProjectionPath(down))
        #expect(Qwen4HyperConnectionPrecisionPolicy.isHyperConnectionProjectionPath(up))
        #expect(!Qwen4HyperConnectionPrecisionPolicy.isHyperConnectionProjectionPath(mlp))
        #expect(Qwen4HyperConnectionPrecisionPolicy.effectiveBits(forPath: down, packBits: 3) == 8)
        #expect(Qwen4HyperConnectionPrecisionPolicy.effectiveBits(forPath: up, packBits: 2) == 8)
        #expect(Qwen4HyperConnectionPrecisionPolicy.effectiveBits(forPath: down, packBits: 4) == 4)
        #expect(Qwen4HyperConnectionPrecisionPolicy.effectiveBits(forPath: mlp, packBits: 3) == 3)
    }

    @Test("SafetensorsIndexResolver strictly follows model.safetensors.index.json, ignores stray shards, and rejects malformed or escaping indices")
    func strictSafetensorsIndexResolver() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "strict-index-1333-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        try Data("a".utf8).write(to: dir.appending(component: "model-00001-of-00001.safetensors"))
        try Data("stray".utf8).write(to: dir.appending(component: "stray-overlay.safetensors"))
        let goodIndex: [String: Any] = ["weight_map": ["model.embed.weight": "model-00001-of-00001.safetensors"]]
        try JSONSerialization.data(withJSONObject: goodIndex).write(to: dir.appending(component: "model.safetensors.index.json"))

        let manifest = try SafetensorsIndexResolver.resolve(in: dir)
        #expect(manifest.isIndexDriven)
        #expect(manifest.shardURLs.map(\.lastPathComponent) == ["model-00001-of-00001.safetensors"])
        #expect(!manifest.shardNames.contains("stray-overlay.safetensors"))
        #expect(manifest.allowedKeys(forShard: "model-00001-of-00001.safetensors") == ["model.embed.weight"])

        let escapeIndex: [String: Any] = ["weight_map": ["a.weight": "../escape.safetensors"]]
        try JSONSerialization.data(withJSONObject: escapeIndex).write(to: dir.appending(component: "model.safetensors.index.json"))
        #expect(throws: BasaltError.self) { _ = try SafetensorsIndexResolver.resolve(in: dir) }

        let missingIndex: [String: Any] = ["weight_map": ["a.weight": "missing-shard.safetensors"]]
        try JSONSerialization.data(withJSONObject: missingIndex).write(to: dir.appending(component: "model.safetensors.index.json"))
        #expect(throws: BasaltError.self) { _ = try SafetensorsIndexResolver.resolve(in: dir) }

        try Data("{not-json".utf8).write(to: dir.appending(component: "model.safetensors.index.json"))
        #expect(throws: BasaltError.self) { _ = try SafetensorsIndexResolver.resolve(in: dir) }
    }
}

@Suite("SafetensorsIndexResolver HuggingFace Hub shared CAS blobs (#1333)")
struct MoEPreadOffload1333CasIndexTests {
    @Test("SafetensorsIndexResolver allows HuggingFace Hub shared CAS blobs while rejecting escapes outside hub blobs")
    func sharedHubCasBlobSymlinksAllowed() throws {
        let tmp = FileManager.default.temporaryDirectory.appending(component: "cas-index-1333-\(UUID().uuidString)")
        let hubRoot = tmp.appending(component: "hub")
        let snapDir = hubRoot.appending(component: "models--goodmai--demo")
            .appending(component: "snapshots")
            .appending(component: "rev1")
        let sharedBlobDir = hubRoot.appending(component: "blobs").appending(component: "13")
        let outsideFile = tmp.appending(component: "outside.safetensors")
        try FileManager.default.createDirectory(at: snapDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: sharedBlobDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let blobFile = sharedBlobDir.appending(component: "abc123")
        try Data("shard".utf8).write(to: blobFile)
        try Data("bad".utf8).write(to: outsideFile)
        try FileManager.default.createSymbolicLink(
            atPath: snapDir.appending(component: "model-00001-of-00001.safetensors").path,
            withDestinationPath: "../../../blobs/13/abc123"
        )
        let goodIndex: [String: Any] = ["weight_map": ["model.embed.weight": "model-00001-of-00001.safetensors"]]
        try JSONSerialization.data(withJSONObject: goodIndex).write(to: snapDir.appending(component: "model.safetensors.index.json"))

        let manifest = try SafetensorsIndexResolver.resolve(in: snapDir)
        #expect(manifest.shardURLs.map(\.lastPathComponent) == ["model-00001-of-00001.safetensors"])

        try FileManager.default.createSymbolicLink(
            atPath: snapDir.appending(component: "model-00002-of-00002.safetensors").path,
            withDestinationPath: "../../../../outside.safetensors"
        )
        let badIndex: [String: Any] = ["weight_map": ["a": "model-00002-of-00002.safetensors"]]
        try JSONSerialization.data(withJSONObject: badIndex).write(to: snapDir.appending(component: "model.safetensors.index.json"))
        #expect(throws: BasaltError.self) { _ = try SafetensorsIndexResolver.resolve(in: snapDir) }
    }
}

@Suite("Native kernel status runtime self-audit, telemetry, explain, and concurrent registry (#1333)")
struct MoEPreadOffload1333NativeKernelTests {
    @Test("native_kernel_status reports Metal GPU backend, fused SDPA hit rate, custom kernel counters, and catches silent fallbacks")
    func nativeKernelStatusSelfAudit() throws {
        let registry = NativeKernelStatusRegistry()
        registry.setBackend(metalActive: true, deviceName: "Apple M4 Pro", gpuArchitecture: "applegpu_g16s")
        registry.recordKernelCompile("basalt_moe_mul_mat_id", category: "moe_gemv", uses64BitOffsets: true)
        registry.recordKernelLoad("basalt_moe_mul_mat_id", category: "moe_gemv", uses64BitOffsets: true)
        registry.recordKernelHit("basalt_moe_mul_mat_id", category: "moe_gemv", uses64BitOffsets: true)
        registry.recordFusedSDPAHit()
        registry.recordFusedSDPAHit()

        let healthy = native_kernel_status(registry: registry)
        #expect(healthy.metalBackendActive)
        #expect(healthy.activeBackend == "metal_gpu")
        #expect(healthy.fusedSDPAHits == 2 && healthy.unfusedSDPAFallbacks == 0)
        #expect(healthy.fusedSDPAHitRate == 1.0)
        #expect(healthy.customKernelHits == 1 && healthy.customKernelFallbacks == 0)
        #expect(healthy.allCriticalKernelsNative && !healthy.silentFallbackDetected)
        #expect(healthy.warnings.isEmpty)

        registry.recordUnfusedSDPAFallback(reason: "mask-shape")
        registry.setBackend(metalActive: false, deviceName: "CPU", gpuArchitecture: "cpu")
        let degraded = native_kernel_status(registry: registry)
        #expect(!degraded.metalBackendActive)
        #expect(degraded.silentFallbackDetected && !degraded.allCriticalKernelsNative)
        #expect(degraded.fusedSDPAHitRate < 1.0)
        #expect(degraded.warnings.count >= 2)

        var snap = ServerTelemetrySnapshot()
        snap.nativeKernelStatus = healthy
        let encoded = try JSONEncoder().encode(snap)
        let decoded = try JSONDecoder().decode(ServerTelemetrySnapshot.self, from: encoded)
        #expect(decoded.nativeKernelStatus == healthy)

        let metrics = TelemetryExport.openMetrics(snap)
        #expect(metrics.contains("basalt_native_kernel_metal_backend_active"))
        #expect(metrics.contains("basalt_native_kernel_fused_sdpa_hits_total 2"))
        #expect(metrics.contains("basalt_native_kernel_silent_fallback_detected 0"))
        #expect(metrics.contains("basalt_native_kernel_hits_total{kernel=\"basalt_moe_mul_mat_id\",category=\"moe_gemv\"} 1"))
    }

    @Test("ExecutionPlanManifest exposes native_kernel_status in JSON, text, and JSON Schema")
    func explainManifestIncludesNativeKernelStatus() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "explain-nk-1333-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let config: [String: Any] = [
            "model_type": "qwen3_moe",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 128,
            "num_experts": 4,
            "num_experts_per_tok": 2,
        ]
        try JSONSerialization.data(withJSONObject: config).write(to: dir.appending(component: "config.json"))
        let header: [String: Any] = [
            "model.embed_tokens.weight": ["dtype": "BF16", "shape": [128, 64], "data_offsets": [0, 16384]],
            "model.layers.0.mlp.experts.gate_proj.weight": ["dtype": "BF16", "shape": [4, 64, 64], "data_offsets": [16384, 49152]],
        ]
        let headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var len = UInt64(headerData.count).littleEndian
        var blob = Data(bytes: &len, count: 8)
        blob.append(headerData)
        blob.append(Data(count: 49152))
        try blob.write(to: dir.appending(component: "model.safetensors"))

        let topo = try TensorTopologyScanner().scan(directory: dir)
        let manifest = try ExecutionPlanBuilder.build(topology: topo)
        let jsonText = try manifest.canonicalJSON()
        #expect(jsonText.contains("\"native_kernel_status\""))
        #expect(manifest.formatText().contains("NativeKernels:"))
        #expect(ExecutionPlanManifest.jsonSchemaString().contains("\"native_kernel_status\""))
    }

    @Test("NativeKernelStatusRegistry handles concurrent multi-task recording without data races")
    func concurrentRegistryAccess() async {
        let registry = NativeKernelStatusRegistry()
        registry.setBackend(metalActive: true, deviceName: "Apple M4 Pro", gpuArchitecture: "applegpu_g16s")
        await withTaskGroup(of: Void.self) { group in
            for worker in 0 ..< 8 {
                group.addTask {
                    for step in 0 ..< 50 {
                        registry.recordFusedSDPAHit()
                        registry.recordKernelHit("kernel_\(worker % 4)", category: "moe_gemv")
                        if step % 10 == 0 { _ = registry.snapshot() }
                    }
                }
            }
        }
        let final = registry.snapshot()
        #expect(final.fusedSDPAHits == 400)
        #expect(final.customKernelHits == 400)
        #expect(!final.silentFallbackDetected)
    }
}

@Suite("2-secret concurrent cross-prompt KV isolation across tiered RAM and SSD stores (#1333)")
struct MoEPreadOffload1333KVIsolationTests {
    @Test("Concurrent SECRET_A vs SECRET_B tiered KV cache lookups never bleed across namespaces or prompts")
    func concurrentTwoSecretTieredKVIsolation() async {
        let sharedPrefix = Array(1 ... 64)
        let secretA = sharedPrefix + Array(1001 ... 1192)
        let secretB = sharedPrefix + Array(2001 ... 2192)
        let hashesA = TieredPromptCacheTracker.prefixHashes(namespace: "tenant-A", chunks: [secretA])
        let hashesB = TieredPromptCacheTracker.prefixHashes(namespace: "tenant-B", chunks: [secretB])
        let sameTokensDiffNS = TieredPromptCacheTracker.prefixHashes(namespace: "tenant-B", chunks: [secretA])
        #expect(hashesA != hashesB)
        #expect(hashesA != sameTokensDiffNS)

        actor IsolatedTrackerBox {
            var tracker = TieredPromptCacheTracker(ramBudgetBytes: 8 * 1_048_576, diskBudgetBytes: 32 * 1_048_576)
            func store(ns: String, tokens: [Int]) {
                tracker.recordStore(namespace: ns, tokens: tokens, bytes: 65_536, layerCount: 4)
            }
            func lookup(ns: String, tokens: [Int]) -> TieredKVLookupResult {
                tracker.recordLookup(namespace: ns, tokens: tokens)
            }
        }

        let box = IsolatedTrackerBox()
        await box.store(ns: "tenant-A", tokens: secretA)
        await box.store(ns: "tenant-B", tokens: secretB)

        await withTaskGroup(of: Bool.self) { group in
            for iter in 0 ..< 32 {
                group.addTask {
                    let isA = iter.isMultiple(of: 2)
                    let ownNS = isA ? "tenant-A" : "tenant-B"
                    let otherNS = isA ? "tenant-B" : "tenant-A"
                    let ownTokens = isA ? secretA : secretB
                    let ownHit = await box.lookup(ns: ownNS, tokens: ownTokens)
                    let crossHit = await box.lookup(ns: otherNS, tokens: ownTokens)
                    return ownHit.matchedTokens == ownTokens.count && crossHit.matchedTokens == 0
                }
            }
            for await isolated in group {
                #expect(isolated)
            }
        }
    }

    @Test("SSD prompt cache selection isolates SECRET_A vs SECRET_B namespaces and rejects tampered namespace metadata")
    func ssdPromptCacheTwoSecretIsolation() {
        let shared = [10, 20, 30, 40]
        let tokensA = shared + [111, 222, 333, 444]
        let tokensB = shared + [555, 666, 777, 888]
        let fp = "fp-model-1333"
        let nameA = PromptCacheDiskStore.fileName(fingerprint: fp, namespace: "secret-a", tokens: tokensA)
        let nameB = PromptCacheDiskStore.fileName(fingerprint: fp, namespace: "secret-b", tokens: tokensB)
        #expect(nameA != nameB)

        let entryA = PromptCacheDiskEntry(
            name: nameA, fingerprint: fp, namespace: "secret-a", tokens: tokensA, servesAnyPrefix: true, bytes: 4096)
        let entryB = PromptCacheDiskEntry(
            name: nameB, fingerprint: fp, namespace: "secret-b", tokens: tokensB, servesAnyPrefix: true, bytes: 4096)

        let matchA = PromptCacheDiskSelection.longestPrefix(
            in: [entryA, entryB], fingerprint: fp, namespace: "secret-a", of: tokensA, longerThan: 0, maxBytes: ByteCount(1 << 20))
        let crossA = PromptCacheDiskSelection.longestPrefix(
            in: [entryA, entryB], fingerprint: fp, namespace: "secret-a", of: tokensB, longerThan: 0, maxBytes: ByteCount(1 << 20))
        #expect(matchA?.entry.namespace == "secret-a" && matchA?.usable == tokensA.count)
        #expect(crossA?.entry.namespace == "secret-a" && crossA?.entry.name != entryB.name)

        let validMeta = PromptCacheDiskManifest.encode(
            fingerprint: fp, model: "m", namespace: "secret-a", tokens: tokensA, servesAnyPrefix: true)
        let tamperedMeta = PromptCacheDiskManifest.encode(
            fingerprint: fp, model: "m", namespace: "secret-b", tokens: tokensA, servesAnyPrefix: true)
        #expect(PromptCacheDiskManifest.matches(snapshot: validMeta, entryA))
        #expect(!PromptCacheDiskManifest.matches(snapshot: tamperedMeta, entryA))
    }
}

@Suite("Zero-copy pread MoE offload @ 25% parity, two-tier RAM slab promotion, strict index resident view, and PLE SSD streaming (#1333)", .serialized)
struct MoEPreadOffload1333ParityTests {
    @Test("Offload at residentFraction 0.25 with S3-FIFO matches resident model bitwise and ignores stray overlay safetensors")
    func offload25PercentParityAndStrictIndex() async throws {
        let source = ExpertStreamingParityTests.fixtures.appending(component: "gemma4_moe")
        let tempDir = FileManager.default.temporaryDirectory.appending(component: "moe-1333-parity-\(UUID().uuidString)")
        try FileManager.default.copyItem(at: source, to: tempDir)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let shardURL = tempDir.appending(component: "model.safetensors")
        let keys = Array(try loadArrays(url: shardURL).keys)
        let weightMap = Dictionary(uniqueKeysWithValues: keys.map { ($0, "model.safetensors") })
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
            .write(to: tempDir.appending(component: "model.safetensors.index.json"))
        try MLX.save(
            arrays: ["model.layers.0.mlp.experts.gate_proj.weight": MLXArray.zeros([1], dtype: .float32)],
            url: tempDir.appending(component: "stray-corrupt-overlay.safetensors")
        )

        let resident = try await ExpertStreamingParityTests.outputs(
            try await loadModelContainer(from: source, using: ByteTokenizerLoader())
        )
        let streaming = ExpertStreaming(residentFraction: 0.25, evictionPolicy: .s3fifo)
        let container = try #require(try await ExpertStreamingLoader.loadContainer(
            from: tempDir, streaming: streaming, tokenizerLoader: ByteTokenizerLoader()
        ))
        let streamed = try await ExpertStreamingParityTests.outputs(container)
        #expect(streamed.tokens == resident.tokens)
        #expect(streamed.logits == resident.logits)
        let isStreamed = await container.perform { ExpertStreamingLoader.store(in: $0.model) != nil }
        #expect(isStreamed)
    }

    @Test("TwoTierModuleSlabs reads via pread64, demotes GPU victims to host RAM, and promotes back with zero extra disk reads")
    func twoTierModuleSlabsPreadAndRAMPromotion() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "two-tier-1333-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let fileURL = dir.appending(component: "experts.bin")
        let expertFloats = 16
        let expertBytes = expertFloats * MemoryLayout<Float>.stride
        var payload = Data()
        for expert in 0 ..< 4 {
            for elem in 0 ..< expertFloats {
                var val = Float(expert * 100 + elem)
                withUnsafeBytes(of: &val) { payload.append(contentsOf: $0) }
            }
        }
        try payload.write(to: fileURL)
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }

        let tensor = ExpertTensor(file: 0, offset: 0, expertBytes: expertBytes, shape: [4, 4], dtype: .float32)
        var slabs = try TwoTierModuleSlabs(tensor: tensor, gpuSlots: 2, ramSlots: 2, evictionPolicy: .lru)
        let fds = [handle.fileDescriptor]

        _ = try slabs.fetch(experts: [0, 1], descriptors: fds)
        #expect(slabs.diskReadsCount == 2 && slabs.ramPromotionsCount == 0)

        _ = try slabs.fetch(experts: [0, 2], descriptors: fds)
        #expect(slabs.diskReadsCount == 3 && slabs.ramDemotionsCount == 1)

        let promoted = try slabs.fetch(experts: [0, 1], descriptors: fds)
        #expect(promoted.ramHits == 1 && promoted.diskMisses == 0)
        #expect(slabs.diskReadsCount == 3 && slabs.ramPromotionsCount == 1)
        let promotedSlot = promoted.gpuSlots[1]
        let values = slabs.gpuBuffer.array[promotedSlot].asType(.float32).flattened().asArray(Float.self)
        #expect(values == (0 ..< expertFloats).map { Float(100 + $0) })
    }

    @Test("NGramRowStore streams PLE rows from SSD via 64-bit offsets with bit-exact parity")
    func pleSSDStreamingBitExactParity() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "ple-ssd-1333-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let rows = 16
        let dim = 8
        let values = (0 ..< (rows * dim)).map { Float($0) * 0.25 }
        let table = MLXArray(values, [rows, dim]).asType(.float32)
        let shardURL = dir.appending(component: "model.safetensors")
        try MLX.save(arrays: ["model.embed_tokens_per_layer.weight": table], url: shardURL)

        let store = try NGramRowStore(
            shards: [shardURL],
            config: NGramRowStoreConfig(tablePrefix: "model.embed_tokens_per_layer", maxCacheBytes: ByteCount(256), bypassOSPageCache: true)
        )
        defer { store.close() }
        let query = [0, 7, 15, 7, 3]
        let actual = try store.lookup(query).asType(.float32)
        eval(actual)
        let expected = table.take(MLXArray(query.map(Int32.init)), axis: 0)
        eval(expected)
        #expect(actual.asArray(Float.self) == expected.asArray(Float.self))
        #expect(store.stats.misses > 0)
    }
}
