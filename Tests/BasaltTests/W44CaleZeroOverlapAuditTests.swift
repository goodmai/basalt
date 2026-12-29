import BasaltCore
import Foundation
import Testing

@Suite("CALE zero-overlap audit and 32K kit verifier")
struct W44CaleZeroOverlapAuditTests {
    @Test("Clean split across 16 donor carving traces and held-out prompts reports zero collisions and valid SHA-256 receipt")
    func cleanSplitReportsZeroCollisions() {
        let traces = (1 ... 16).map { idx in
            "Donor trace \(idx) explores alpine botany glacier meltwater stratification across northern watershed basin \(idx * 17)"
        }
        let evalPrompts = [
            "Evaluate orbital mechanics resonance perturbations for Jovian moons during perihelion passage",
            "Donor trace 1 explores alpine botany glacier with completely distinct continuation about marine coral reefs",
            "Compare Renaissance Venetian glassmaking furnace annealing schedules with modern borosilicate kilns",
            "Derive stability criteria for Runge Kutta fourth order integrators on stiff chemical oscillators",
        ]
        let report = CaleZeroOverlapAuditCore.audit(carveTraces: traces, evalPrompts: evalPrompts)
        #expect(report.isClean)
        #expect(report.collisionCount == 0)
        #expect(report.exactCollisions == 0)
        #expect(report.ngramCollisions == 0)
        #expect(report.collidingPairs.isEmpty)
        #expect(report.failureReason == nil)
        #expect(report.carveTraceCount == 16)
        #expect(report.evalPromptCount == 4)
        #expect(report.ngramSize == 8)
        #expect(BasaltLockfile.isValidSHA256Hex(report.auditDigestSHA256))
    }

    @Test("Exact prompt leaks with whitespace, case, punctuation, and Unicode normalization are caught")
    func exactLeakNormalizationDetection() {
        let traces = [
            "What is the capital of France?",
            "Café\u{00A0}menu:   espresso,   latte!",
            "Unrelated donor trace on quantum thermodynamics and superconducting flux qubits",
        ]
        let evalPrompts = [
            "   WHAT   IS THE\nCAPITAL\tOF   FRANCE!!! ",
            "cafe\u{0301} menu espresso latte",
            "Completely disjoint held-out question about medieval cartography in Genoa",
        ]
        #expect(CaleZeroOverlapAuditCore.promptHashSHA256(traces[0]) == CaleZeroOverlapAuditCore.promptHashSHA256(evalPrompts[0]))
        #expect(CaleZeroOverlapAuditCore.promptHashSHA256(traces[1]) == CaleZeroOverlapAuditCore.promptHashSHA256(evalPrompts[1]))
        let report = CaleZeroOverlapAuditCore.audit(carveTraces: traces, evalPrompts: evalPrompts)
        #expect(!report.isClean)
        #expect(report.collisionCount == 2)
        #expect(report.exactCollisions == 2)
        #expect(report.ngramCollisions == 0)
        #expect(report.failureReason == nil)
        #expect(report.collidingPairs == [
            CaleCollisionPair(traceIndex: 0, evalIndex: 0, kind: .exact),
            CaleCollisionPair(traceIndex: 1, evalIndex: 1, kind: .exact),
        ])
    }

    @Test("Eight-gram substring leaks are caught without double-counting exact duplicates")
    func ngramLeakAndExactNonDuplication() {
        let exactText = "Prove that every finite integral domain is necessarily a field using pigeonhole counting"
        let traces = [
            exactText,
            "Prefix context alpha beta gamma delta epsilon zeta eta theta iota kappa lambda trailing words",
        ]
        let evalPrompts = [
            exactText.uppercased() + "!!!",
            "Intro: ALPHA, BETA; GAMMA—DELTA EPSILON ZETA ETA THETA IOTA! outro segment",
        ]
        let report = CaleZeroOverlapAuditCore.audit(carveTraces: traces, evalPrompts: evalPrompts)
        #expect(!report.isClean)
        #expect(report.exactCollisions == 1)
        #expect(report.ngramCollisions == 1)
        #expect(report.collisionCount == 2)
        #expect(report.collidingPairs.count == 2)
        #expect(report.collidingPairs[0] == CaleCollisionPair(traceIndex: 0, evalIndex: 0, kind: .exact))
        #expect(report.collidingPairs[1].traceIndex == 1)
        #expect(report.collidingPairs[1].evalIndex == 1)
        #expect(report.collidingPairs[1].kind == .ngram)
        #expect(report.collidingPairs[1].matchedNgramCount == 2)
        #expect(report.collidingPairs[1].sampleNgram == "alpha beta gamma delta epsilon zeta eta theta")
    }

    @Test("Custom ngramSize threshold catches shorter leaks at minimum size 3")
    func customNgramSizeThreshold() {
        let traces = ["red fox jumps swiftly over mossy cedar logs"]
        let evalPrompts = ["a red fox jumps across snowy mountain ridges"]
        let report3 = CaleZeroOverlapAuditCore.audit(carveTraces: traces, evalPrompts: evalPrompts, ngramSize: 3)
        let report4 = CaleZeroOverlapAuditCore.audit(carveTraces: traces, evalPrompts: evalPrompts, ngramSize: 4)
        #expect(!report3.isClean)
        #expect(report3.ngramCollisions == 1)
        #expect(report3.collidingPairs.first?.sampleNgram == "red fox jumps")
        #expect(report4.isClean)
        #expect(report4.collisionCount == 0)
    }

    @Test("Empty inputs, punctuation-only entries, and ngramSize below 3 fail closed")
    func failClosedOnInvalidInputs() {
        let cases: [([String], [String], Int)] = [
            ([], ["valid eval prompt"], 8),
            (["valid carve trace"], [], 8),
            ([], [], 8),
            (["   !!! --- \t\n  "], ["valid eval prompt"], 8),
            (["valid carve trace"], ["... ;;; ()"], 8),
            (["valid carve trace"], ["valid eval prompt"], 2),
            (["valid carve trace"], ["valid eval prompt"], 0),
            (["valid carve trace"], ["valid eval prompt"], -5),
        ]
        for (traces, evals, ngram) in cases {
            let report = CaleZeroOverlapAuditCore.audit(carveTraces: traces, evalPrompts: evals, ngramSize: ngram)
            #expect(!report.isClean)
            #expect(report.failureReason != nil)
            #expect(report.collisionCount == 0)
            #expect(BasaltLockfile.isValidSHA256Hex(report.auditDigestSHA256))
        }
    }

    @Test("Audit SHA-256 digest is deterministic and JSON encodes n_collisions")
    func deterministicDigestAndCodableRoundTrip() throws {
        let traces = ["First clean carving trace about acoustic wave propagation in granite"]
        let evals = ["Held out question regarding botanical taxonomy of boreal conifers"]
        let first = CaleZeroOverlapAuditCore.audit(carveTraces: traces, evalPrompts: evals)
        let second = CaleZeroOverlapAuditCore.audit(carveTraces: traces, evalPrompts: evals)
        let altered = CaleZeroOverlapAuditCore.audit(carveTraces: traces, evalPrompts: evals + ["Extra prompt"])
        #expect(first == second)
        #expect(first.auditDigestSHA256 == second.auditDigestSHA256)
        #expect(first.auditDigestSHA256 != altered.auditDigestSHA256)
        let data = try JSONEncoder().encode(first)
        let jsonObject = try JSONSerialization.jsonObject(with: data)
        let dict = try #require(jsonObject as? [String: Any])
        #expect(dict["n_collisions"] as? Int == 0)
        #expect(dict["audit_digest_sha256"] as? String == first.auditDigestSHA256)
        let decoded = try JSONDecoder().decode(CaleOverlapAuditReport.self, from: data)
        #expect(decoded == first)
    }
}

extension W44CaleZeroOverlapAuditTests {
    private static let validSHA = String(repeating: "a", count: 64)

    private static func makeValid32KManifest() -> Cale32KKitManifest {
        let above4GiB: UInt64 = UInt64(UInt32.max) + 4_096
        let shard0 = CaleKitShardDescriptor(
            relativePath: "shards/kit-00001-of-00002.safetensors",
            byteSize: 2_048,
            sha256: validSHA,
            tensors: [
                CaleKitTensorRecord(name: "layers.0.cale_proj", layerIndex: 0, byteOffset: 0, byteLength: 1_024, l2Norm: 1.25, maxAbsValue: 0.4),
                CaleKitTensorRecord(name: "layers.1.cale_bias", layerIndex: 1, byteOffset: 1_024, byteLength: 1_024, l2Norm: 0.0, maxAbsValue: 0.0),
            ]
        )
        let shard1 = CaleKitShardDescriptor(
            relativePath: "shards/kit-00002-of-00002.safetensors",
            byteSize: above4GiB + 65_536,
            sha256: String(repeating: "b", count: 64),
            tensors: [
                CaleKitTensorRecord(name: "layers.31.cale_proj", layerIndex: 31, byteOffset: above4GiB, byteLength: 65_536, l2Norm: 3.75, maxAbsValue: 0.9),
            ]
        )
        return Cale32KKitManifest(
            kitID: "cale-32k-v1",
            contextLength: 32_768,
            layerCount: 32,
            workingMemoryOverheadBytes: 1_048_576,
            expectedKitSHA256: validSHA,
            shards: [shard0, shard1]
        )
    }

    @Test("Valid 32K carving kit with 64-bit offsets past 4 GiB verifies cleanly and round-trips Codable")
    func valid32KKitWith64BitOffsets() throws {
        let manifest = Self.makeValid32KManifest()
        let exactBudget = manifest.shards.reduce(UInt64(0)) { $0 + $1.byteSize } + manifest.workingMemoryOverheadBytes
        let first = Cale32KKitVerifier.verify(manifest: manifest, availableMemoryBytes: exactBudget, maxLayerCount: 64)
        let second = Cale32KKitVerifier.verify(manifest: manifest, availableMemoryBytes: exactBudget, maxLayerCount: 64)
        #expect(first.isValid)
        #expect(first.violations.isEmpty)
        #expect(first.uses64BitOffsets)
        #expect(first.shardCount == 2)
        #expect(first.tensorCount == 3)
        #expect(first.requiredMemoryBytes == exactBudget)
        #expect(BasaltLockfile.isValidSHA256Hex(first.manifestDigestSHA256))
        #expect(first == second)
        let encoded = try JSONEncoder().encode(first)
        let decoded = try JSONDecoder().decode(CaleKitVerificationReport.self, from: encoded)
        #expect(decoded == first)
    }

    @Test("DJ-16 unsafe relative paths and duplicate shard paths fail verification")
    func unsafeRelativePathsAndDuplicateShards() {
        let unsafePaths = [
            "", "/etc/passwd", "../outside.safetensors", "shards/../../escape.bin",
            "./shard.bin", "shards//shard.bin", "shards/", "shards\\win.bin",
            "~/shard.bin", "bad\u{0000}.bin", "bad\nline.bin",
        ]
        for path in unsafePaths {
            #expect(!Cale32KKitVerifier.isSafeKitRelativePath(path))
            let tensor = CaleKitTensorRecord(name: "t0", layerIndex: 0, byteOffset: 0, byteLength: 64, l2Norm: 1.0)
            let manifest = Cale32KKitManifest(kitID: "kit", layerCount: 4, shards: [CaleKitShardDescriptor(relativePath: path, byteSize: 64, tensors: [tensor])])
            let report = Cale32KKitVerifier.verify(manifest: manifest, availableMemoryBytes: 1_024, maxLayerCount: 8)
            #expect(!report.isValid)
            #expect(report.violations.contains { $0.kind == .unsafeRelativePath })
        }
        let s0 = CaleKitShardDescriptor(relativePath: "shards/dup.bin", byteSize: 64, tensors: [CaleKitTensorRecord(name: "t0", layerIndex: 0, byteOffset: 0, byteLength: 64, l2Norm: 1.0)])
        let s1 = CaleKitShardDescriptor(relativePath: "shards/dup.bin", byteSize: 64, tensors: [CaleKitTensorRecord(name: "t1", layerIndex: 1, byteOffset: 0, byteLength: 64, l2Norm: 1.0)])
        let dupReport = Cale32KKitVerifier.verify(manifest: Cale32KKitManifest(kitID: "kit", layerCount: 4, shards: [s0, s1]), availableMemoryBytes: 1_024, maxLayerCount: 8)
        #expect(!dupReport.isValid)
        #expect(dupReport.violations.contains { $0.kind == .duplicateShardPath })
    }

    @Test("64-bit offset overflow, out-of-bounds ranges, zero lengths, and nested overlapping ranges fail verification")
    func offsetOverflowAndOverlapChecks() {
        let shard = CaleKitShardDescriptor(
            relativePath: "shards/overlap.safetensors",
            byteSize: 1_000,
            tensors: [
                CaleKitTensorRecord(name: "outer", layerIndex: 0, byteOffset: 0, byteLength: 500, l2Norm: 1.0),
                CaleKitTensorRecord(name: "innerA", layerIndex: 1, byteOffset: 100, byteLength: 100, l2Norm: 1.0),
                CaleKitTensorRecord(name: "innerB", layerIndex: 2, byteOffset: 250, byteLength: 50, l2Norm: 1.0),
                CaleKitTensorRecord(name: "overflow64", layerIndex: 3, byteOffset: UInt64.max - 16, byteLength: 64, l2Norm: 1.0),
                CaleKitTensorRecord(name: "pastEnd", layerIndex: 3, byteOffset: 900, byteLength: 200, l2Norm: 1.0),
                CaleKitTensorRecord(name: "zeroLen", layerIndex: 3, byteOffset: 600, byteLength: 0, l2Norm: 1.0),
            ]
        )
        let manifest = Cale32KKitManifest(kitID: "kit-overlap", layerCount: 4, shards: [shard])
        let report = Cale32KKitVerifier.verify(manifest: manifest, availableMemoryBytes: 8_192, maxLayerCount: 8)
        #expect(!report.isValid)
        #expect(report.violations.filter { $0.kind == .overlappingTensorRange }.count == 2)
        #expect(report.violations.filter { $0.kind == .invalidTensorOffsetOrLength }.count == 3)
    }

    @Test("Non-finite and negative tensor norms are rejected with deterministic Codable report")
    func nonFiniteTensorNormsRejected() throws {
        let badNorms: [(Double, Double?)] = [(.nan, 1.0), (.infinity, 1.0), (-.infinity, 1.0), (-0.5, 1.0), (1.0, .nan), (1.0, -0.1)]
        for (idx, pair) in badNorms.enumerated() {
            let tensor = CaleKitTensorRecord(name: "t\(idx)", layerIndex: 0, byteOffset: 0, byteLength: 64, l2Norm: pair.0, maxAbsValue: pair.1)
            let shard = CaleKitShardDescriptor(relativePath: "shards/norm.bin", byteSize: 64, tensors: [tensor])
            let manifest = Cale32KKitManifest(kitID: "kit-norm", layerCount: 4, shards: [shard])
            let first = Cale32KKitVerifier.verify(manifest: manifest, availableMemoryBytes: 1_024, maxLayerCount: 8)
            let second = Cale32KKitVerifier.verify(manifest: manifest, availableMemoryBytes: 1_024, maxLayerCount: 8)
            #expect(!first.isValid)
            #expect(first.violations.contains { $0.kind == .nonFiniteTensorNorm })
            #expect(first.manifestDigestSHA256 == second.manifestDigestSHA256)
            let encoded = try JSONEncoder().encode(first)
            let decoded = try JSONDecoder().decode(CaleKitVerificationReport.self, from: encoded)
            #expect(decoded == first)
        }
    }

    @Test("Header bounds, checksums, duplicate tensors, and memory budget enforcement reject invalid kits")
    func headerAndMemoryBudgetEnforcement() {
        let validManifest = Self.makeValid32KManifest()
        let required = validManifest.shards.reduce(UInt64(0)) { $0 + $1.byteSize } + validManifest.workingMemoryOverheadBytes
        let tight = Cale32KKitVerifier.verify(manifest: validManifest, availableMemoryBytes: required - 1, maxLayerCount: 64)
        #expect(!tight.isValid)
        #expect(tight.violations.contains { $0.kind == .memoryBudgetExceeded })

        let badHeader = Cale32KKitManifest(kitID: "  ", contextLength: 16_384, layerCount: 40, expectedKitSHA256: "NOTHEX", shards: [])
        let headerReport = Cale32KKitVerifier.verify(manifest: badHeader, availableMemoryBytes: 0, maxLayerCount: 32)
        let headerKinds = Set(headerReport.violations.map(\.kind))
        #expect(!headerReport.isValid)
        #expect(headerKinds.contains(.invalidKitMetadata))
        #expect(headerKinds.contains(.invalidContextLength))
        #expect(headerKinds.contains(.invalidLayerCount))
        #expect(headerKinds.contains(.invalidChecksum))
        #expect(headerKinds.contains(.emptyShards))
        #expect(headerKinds.contains(.memoryBudgetExceeded))

        let s0 = CaleKitShardDescriptor(relativePath: "a.bin", byteSize: UInt64.max - 10, sha256: "bad", tensors: [
            CaleKitTensorRecord(name: "dup", layerIndex: -1, byteOffset: 0, byteLength: 64, l2Norm: 1.0),
        ])
        let s1 = CaleKitShardDescriptor(relativePath: "b.bin", byteSize: 0, tensors: [])
        let s2 = CaleKitShardDescriptor(relativePath: "c.bin", byteSize: 128, tensors: [
            CaleKitTensorRecord(name: "dup", layerIndex: 4, byteOffset: 0, byteLength: 64, l2Norm: 1.0),
            CaleKitTensorRecord(name: "   ", layerIndex: 0, byteOffset: 64, byteLength: 64, l2Norm: 1.0),
        ])
        let bodyReport = Cale32KKitVerifier.verify(manifest: Cale32KKitManifest(kitID: "k", layerCount: 4, shards: [s0, s1, s2]), availableMemoryBytes: UInt64.max, maxLayerCount: 8)
        let bodyKinds = Set(bodyReport.violations.map(\.kind))
        #expect(bodyKinds.contains(.invalidKitMetadata))
        #expect(bodyKinds.contains(.invalidShardSize))
        #expect(bodyKinds.contains(.invalidChecksum))
        #expect(bodyKinds.contains(.emptyShardTensors))
        #expect(bodyKinds.contains(.duplicateTensorName))
        #expect(bodyKinds.contains(.tensorLayerOutOfRange))
        #expect(bodyKinds.contains(.memoryBudgetExceeded))
    }
}
