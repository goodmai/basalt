import BasaltCore
import Darwin
import Foundation
import Testing

@Suite("CaleCartridgeCatalogCore validates manifests, DJ-16 containment, atomic swap epochs, KV isolation, rollback recovery, and REST boundaries (#1817)")
struct W44CaleCartridgeCatalogTests {
    static let backboneSHA = String(repeating: "a", count: 64)
    static let microJevSHA = String(repeating: "b", count: 64)
    static let specialistSHA = String(repeating: "c", count: 64)

    static func sampleCatalog() -> CaleCartridgeCatalog {
        let backbone = CaleBackboneSpec(
            modelID: "cale-1.94b-resident",
            parameterCount: 1_940_000_000,
            residentBytes: 1_200_000_000,
            relativePath: "backbone/cale-1.94b.safetensors",
            sha256: backboneSHA
        )
        let microJev = CaleCartridgeEntry(
            alias: "micro-jev-math", kind: .microJev, relativePath: "cartridges/micro-jev-math.safetensors",
            sha256: microJevSHA, sizeBytes: 140_000_000, description: "140MB Micro-Jev math specialist"
        )
        let specialist = CaleCartridgeEntry(
            alias: "code_specialist.v1", kind: .specialist, relativePath: "cartridges/code-specialist.safetensors",
            sha256: specialistSHA, sizeBytes: 4_800_000_000, description: "4.8GB coding specialist"
        )
        return CaleCartridgeCatalog(backbone: backbone, cartridges: [microJev, specialist], defaultAlias: "micro-jev-math")
    }

    static func makeTempRoot() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("cale-w44-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    @Test("Manifest parser decodes resident 1.94B backbone with 140MB Micro-Jev and 4.8GB specialist cartridges cleanly")
    func parseValidManifestAndRoundTrip() throws {
        let json = """
        {
          "schema_version": 1,
          "default_alias": "micro-jev-math",
          "backbone": {
            "model_id": "cale-1.94b-resident",
            "resident_bytes": 1200000000,
            "relative_path": "backbone/cale-1.94b.safetensors",
            "sha256": "\(Self.backboneSHA)"
          },
          "cartridges": [
            {
              "alias": "micro-jev-math",
              "kind": "micro_jev",
              "relative_path": "cartridges/micro-jev-math.safetensors",
              "sha256": "\(Self.microJevSHA)",
              "size_bytes": 140000000,
              "description": "140MB Micro-Jev math specialist"
            },
            {
              "alias": "code_specialist.v1",
              "kind": "specialist",
              "relative_path": "cartridges/code-specialist.safetensors",
              "sha256": "\(Self.specialistSHA)",
              "size_bytes": 4800000000,
              "description": "4.8GB coding specialist"
            }
          ]
        }
        """
        let catalog = try CaleCartridgeCatalog.parse(manifestData: Data(json.utf8))
        #expect(catalog.backbone.parameterCount == 1_940_000_000)
        #expect(catalog.cartridges.count == 2)
        #expect(catalog.entry(forAlias: "micro-jev-math")?.kind == .microJev)
        #expect(catalog.entry(forAlias: "code_specialist.v1")?.sizeBytes == 4_800_000_000)
        let reparsed = try CaleCartridgeCatalog.parse(manifestData: try catalog.encodeCanonical())
        #expect(reparsed == catalog)
        #expect(reparsed == Self.sampleCatalog())
    }

    @Test("Manifest validation rejects duplicate aliases including case collisions, bad schema, missing default, and oversized cartridges")
    func rejectInvalidManifests() {
        let base = Self.sampleCatalog()
        let caseColliding = CaleCartridgeEntry(
            alias: "Micro-Jev-Math", kind: .microJev, relativePath: "cartridges/alt.safetensors",
            sha256: Self.specialistSHA, sizeBytes: 140_000_000
        )
        let oversized = CaleCartridgeEntry(
            alias: "too-big", kind: .specialist, relativePath: "cartridges/too-big.safetensors",
            sha256: Self.specialistSHA, sizeBytes: CaleCartridgeCatalog.maxCartridgeBytes + 1
        )
        #expect(throws: BasaltError.self) { try CaleCartridgeCatalog(backbone: base.backbone, cartridges: [base.cartridges[0], base.cartridges[0]]).validate() }
        #expect(throws: BasaltError.self) { try CaleCartridgeCatalog(backbone: base.backbone, cartridges: [base.cartridges[0], caseColliding]).validate() }
        #expect(throws: BasaltError.self) { try CaleCartridgeCatalog(schemaVersion: 2, backbone: base.backbone, cartridges: base.cartridges).validate() }
        #expect(throws: BasaltError.self) { try CaleCartridgeCatalog(backbone: base.backbone, cartridges: base.cartridges, defaultAlias: "ghost").validate() }
        #expect(throws: BasaltError.self) { try CaleCartridgeCatalog(backbone: base.backbone, cartridges: []).validate() }
        #expect(throws: BasaltError.self) { try oversized.validate() }
        #expect(throws: BasaltError.self) { _ = try CaleCartridgeCatalog.parse(manifestData: Data()) }
        #expect(throws: BasaltError.self) { _ = try CaleCartridgeCatalog.parse(manifestData: Data("{not-json".utf8)) }
    }

    @Test(
        "SHA-256 validator rejects malformed digests and matches valid payloads case-insensitively",
        arguments: ["", String(repeating: "a", count: 63), String(repeating: "a", count: 65), String(repeating: "g", count: 64), String(repeating: "0", count: 63) + "!"]
    )
    func validateSHA256Digests(badDigest: String) {
        #expect(!CaleCartridgeCatalog.isValidSHA256Hex(badDigest))
        #expect(throws: BasaltError.self) { try CaleCartridgeCatalog.validateSHA256Hex(badDigest, path: "cartridges/test.safetensors") }
        let payload = Data("cale-cartridge-weights-v1".utf8)
        let upperHex = CanonicalManifestDigest.sha256Hex(of: payload).uppercased()
        let entry = CaleCartridgeEntry(
            alias: "verify-hex", kind: .microJev, relativePath: "cartridges/verify.safetensors",
            sha256: upperHex, sizeBytes: Int64(payload.count)
        )
        #expect(entry.matchesDigest(of: payload))
        #expect(!entry.matchesDigest(of: Data("tampered".utf8)))
    }

    @Test(
        "Alias syntax validator rejects empty, traversal, leading punctuation, control chars, non-ASCII, and oversized aliases",
        arguments: ["", " math", "../evil", "a/b", "a\\b", "a..b", "-flag", ".hidden", "math\0x", "math\nx", "math🚀", String(repeating: "a", count: 65)]
    )
    func rejectInvalidAliases(badAlias: String) {
        #expect(throws: BasaltError.self) { try CaleCartridgeCatalog.validateAlias(badAlias) }
    }
}

extension W44CaleCartridgeCatalogTests {
    @Test(
        "DJ-16 lexical path validator rejects traversal, absolute paths, home expansion, backslashes, URLs, and control characters",
        arguments: [
            "", "../outside.safetensors", "cartridges/../../etc/passwd", "/etc/passwd", "~/cartridges/a.safetensors",
            "cartridges//a.safetensors", "cartridges/./a.safetensors", "cartridges/", "cartridges\\a.safetensors",
            "file:///etc/passwd", "cartridges/a\0b.safetensors", "cartridges/a\nb.safetensors", " cartridges/a.safetensors",
        ]
    )
    func rejectUnsafeRelativePaths(badPath: String) {
        #expect(throws: BasaltError.self) { try CaleCartridgeCatalog.validateRelativePath(badPath, label: "relative_path") }
    }

    @Test("DJ-16 on-disk verification enforces real directory containment, rejects symlinks, FIFOs, and SHA-256 tampering")
    func verifyOnDiskContainmentAndSHA256() throws {
        let root = try Self.makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let outside = try Self.makeTempRoot()
        defer { try? FileManager.default.removeItem(at: outside) }

        let subDir = root.appendingPathComponent("cartridges", isDirectory: true)
        try FileManager.default.createDirectory(at: subDir, withIntermediateDirectories: true)
        let goodBytes = Data("verified-micro-jev-tensor-payload".utf8)
        let goodSHA = CanonicalManifestDigest.sha256Hex(of: goodBytes)
        try goodBytes.write(to: subDir.appendingPathComponent("good.safetensors"))

        let outsideFile = outside.appendingPathComponent("secret.safetensors")
        try goodBytes.write(to: outsideFile)
        try FileManager.default.createSymbolicLink(at: subDir.appendingPathComponent("leaf-link.safetensors"), withDestinationURL: outsideFile)
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("linked-dir"), withDestinationURL: outside)
        #expect(Darwin.mkfifo(subDir.appendingPathComponent("trap.fifo").path, 0o600) == 0)

        let size = Int64(goodBytes.count)
        let catalog = CaleCartridgeCatalog(
            backbone: Self.sampleCatalog().backbone,
            cartridges: [
                CaleCartridgeEntry(alias: "good", kind: .microJev, relativePath: "cartridges/good.safetensors", sha256: goodSHA, sizeBytes: size),
                CaleCartridgeEntry(alias: "bad-hash", kind: .microJev, relativePath: "cartridges/good.safetensors", sha256: Self.microJevSHA, sizeBytes: size),
                CaleCartridgeEntry(alias: "leaf-link", kind: .microJev, relativePath: "cartridges/leaf-link.safetensors", sha256: goodSHA, sizeBytes: size),
                CaleCartridgeEntry(alias: "dir-link", kind: .microJev, relativePath: "linked-dir/secret.safetensors", sha256: goodSHA, sizeBytes: size),
                CaleCartridgeEntry(alias: "fifo-trap", kind: .microJev, relativePath: "cartridges/trap.fifo", sha256: goodSHA, sizeBytes: size),
            ]
        )

        #expect(try catalog.verifyCartridgeFile(forAlias: "good", under: root).lastPathComponent == "good.safetensors")
        let hashErr = #expect(throws: BasaltError.self) { _ = try catalog.verifyCartridgeFile(forAlias: "bad-hash", under: root) }
        if case .weightsCorrupted? = hashErr { } else { Issue.record("Expected weightsCorrupted for hash mismatch") }
        #expect(throws: BasaltError.self) { _ = try catalog.verifyCartridgeFile(forAlias: "leaf-link", under: root) }
        #expect(throws: BasaltError.self) { _ = try catalog.verifyCartridgeFile(forAlias: "dir-link", under: root) }
        #expect(throws: BasaltError.self) { _ = try catalog.verifyCartridgeFile(forAlias: "fifo-trap", under: root) }

        let rootSymlink = outside.appendingPathComponent("root-link")
        try FileManager.default.createSymbolicLink(at: rootSymlink, withDestinationURL: root)
        #expect(throws: BasaltError.self) { _ = try catalog.verifyCartridgeFile(forAlias: "good", under: rootSymlink) }
    }

    @Test("Memory budget check admits fitting cartridges, refuses UMA overflow, guards Int64 saturation, and integrates IOGPUMemoryGuard")
    func checkUMAMemoryBudgetAndIOGPUGuard() throws {
        let catalog = Self.sampleCatalog()
        let microCheck = try catalog.checkMemoryBudget(
            forAlias: "micro-jev-math", availableUMABytes: 2_000_000_000, reservedOverheadBytes: 200_000_000
        )
        #expect(microCheck.admitted)
        #expect(microCheck.requiredBytes == 1_540_000_000)
        #expect(microCheck.headroomBytes == 460_000_000)
        #expect(microCheck.refusalReason == nil)

        let tightCheck = try catalog.checkMemoryBudget(forAlias: "code_specialist.v1", availableUMABytes: 4_000_000_000)
        #expect(!tightCheck.admitted)
        #expect(tightCheck.refusalReason != nil)
        let oomErr = #expect(throws: BasaltError.self) {
            _ = try catalog.requireMemoryBudget(forAlias: "code_specialist.v1", availableUMABytes: 4_000_000_000)
        }
        if case .outOfMemory? = oomErr { } else { Issue.record("Expected outOfMemory refusal") }

        let overflowCheck = try catalog.checkMemoryBudget(
            forAlias: "code_specialist.v1", availableUMABytes: 10_000_000_000, reservedOverheadBytes: Int64.max - 10
        )
        #expect(!overflowCheck.admitted)
        #expect(overflowCheck.requiredBytes == Int64.max)

        let guard12GB = IOGPUMemoryGuard(wiredLimitBytes: 12_000_000_000)
        let guardCheck = try catalog.checkMemoryBudget(forAlias: "code_specialist.v1", memoryGuard: guard12GB)
        #expect(guardCheck.availableUMABytes == guard12GB.hardCeilingBytes)
        #expect(guardCheck.admitted)
        #expect(throws: BasaltError.self) { _ = try catalog.checkMemoryBudget(forAlias: "micro-jev-math", availableUMABytes: -1) }
        #expect(throws: BasaltError.self) { _ = try catalog.checkMemoryBudget(forAlias: "missing", availableUMABytes: 8_000_000_000) }
    }
}

extension W44CaleCartridgeCatalogTests {
    @Test("Atomic swap reducer validates before mutating, bumps swap and prompt-cache epochs, and flags trace and memory clears")
    func atomicSwapBeginCommitAndCacheInvalidation() throws {
        var reducer = try CaleCartridgeSwapReducer(catalog: Self.sampleCatalog())
        #expect(reducer.state.activeAlias == "micro-jev-math")
        #expect(reducer.state.swapEpoch == 0)
        #expect(reducer.state.promptCacheEpoch == 0)
        let initialFence = reducer.state.kvCacheFenceKey
        let snapshotBeforeErrors = reducer.state

        #expect(throws: BasaltError.self) { _ = try reducer.beginSwap(alias: "unknown", expectedEpoch: 0) }
        #expect(throws: BasaltError.self) { _ = try reducer.beginSwap(alias: "../bad", expectedEpoch: 0) }
        #expect(throws: BasaltError.self) { _ = try reducer.beginSwap(alias: "code_specialist.v1", expectedEpoch: 99) }
        #expect(throws: BasaltError.self) {
            _ = try reducer.beginSwap(alias: "code_specialist.v1", expectedEpoch: 0, availableUMABytes: 2_000_000_000)
        }
        #expect(reducer.state == snapshotBeforeErrors)

        let begun = try reducer.beginSwap(alias: "code_specialist.v1", expectedEpoch: 0, availableUMABytes: 8_000_000_000)
        #expect(begun.kind == .begun)
        #expect(begun.requiresTraceInvalidation && begun.requiresMemoryCacheClear)
        #expect(begun.token.epoch == 1 && begun.token.promptCacheEpoch == 1)
        #expect(begun.token.previousAlias == "micro-jev-math")
        #expect(reducer.state.activeAlias == "micro-jev-math" && reducer.state.pendingEpoch == 1)
        #expect(reducer.state.pendingAlias == "code_specialist.v1" && reducer.state.promptCacheEpoch == 1)
        #expect(reducer.state.kvCacheFenceKey != initialFence)

        let switchingErr = #expect(throws: BasaltError.self) { _ = try reducer.beginSwap(alias: "micro-jev-math", expectedEpoch: 1) }
        if case .modelSwitching? = switchingErr { } else { Issue.record("Expected modelSwitching while swap pending") }

        let committed = try reducer.commitSwap(token: begun.token)
        #expect(committed.kind == .committed && committed.requiresTraceInvalidation && committed.requiresMemoryCacheClear)
        #expect(reducer.state.activeAlias == "code_specialist.v1" && reducer.state.pendingEpoch == nil && !reducer.state.isSwapping)

        try reducer.acknowledgeRuntimeMaintenance(for: committed.state, traceInvalidated: true, memoryCacheCleared: true)
        #expect(!reducer.state.requiresTraceInvalidation && !reducer.state.requiresMemoryCacheClear)

        let decoded = try JSONDecoder().decode(CaleCartridgeSwapReducer.self, from: try JSONEncoder().encode(reducer))
        #expect(decoded == reducer)
    }

    @Test("Rollback restores prior active cartridge, bumps KV prompt-cache epoch again, and stale tokens never corrupt state")
    func rollbackRecoveryAndStaleTokenRejection() throws {
        var reducer = try CaleCartridgeSwapReducer(catalog: Self.sampleCatalog())
        let first = try reducer.beginSwap(alias: "code_specialist.v1", expectedEpoch: 0)
        let rolled = try reducer.rollbackSwap(token: first.token, reason: "safetensors checksum failed")
        #expect(rolled.kind == .rolledBack && rolled.requiresTraceInvalidation && rolled.requiresMemoryCacheClear)
        #expect(rolled.reason == "safetensors checksum failed")
        #expect(reducer.state.activeAlias == "micro-jev-math" && reducer.state.pendingEpoch == nil)
        #expect(reducer.state.swapEpoch == 1 && reducer.state.promptCacheEpoch == 2)
        #expect(reducer.lastRollbackReason == "safetensors checksum failed")

        let afterRollback = reducer.state
        #expect(throws: BasaltError.self) { _ = try reducer.commitSwap(token: first.token) }
        #expect(throws: BasaltError.self) { _ = try reducer.rollbackSwap(token: first.token, reason: "late") }
        #expect(reducer.state == afterRollback)

        let second = try reducer.beginSwap(alias: "code_specialist.v1", expectedEpoch: 1)
        #expect(second.token.epoch == 2 && second.token.promptCacheEpoch == 3)
        let whilePending = reducer.state
        #expect(throws: BasaltError.self) { _ = try reducer.commitSwap(token: first.token) }
        #expect(throws: BasaltError.self) { _ = try reducer.rollbackSwap(token: first.token, reason: "stale") }
        let forged = CaleSwapToken(epoch: 2, promptCacheEpoch: 99, targetAlias: "code_specialist.v1", previousAlias: "micro-jev-math")
        #expect(throws: BasaltError.self) { _ = try reducer.commitSwap(token: forged) }
        #expect(reducer.state == whilePending)

        let committed = try reducer.commitSwap(token: second.token)
        #expect(committed.state.activeAlias == "code_specialist.v1" && reducer.lastRollbackReason == nil)
        #expect(throws: BasaltError.self) { _ = try reducer.commitSwap(token: second.token) }
    }

    @Test("REST boundary validator enforces admin auth, origin checks, alias syntax, and chat implicit-swap isolation before mutation")
    func restBoundaryValidation() throws {
        let catalog = Self.sampleCatalog()
        let request = try JSONDecoder().decode(CaleCartridgeRESTRequest.self, from: Data(#"{"alias":"code_specialist.v1","expected_epoch":0}"#.utf8))
        #expect(request.forceCacheClear && request.expectedEpoch == 0)

        let authErr = #expect(throws: BasaltError.self) {
            _ = try request.validateActivationRequest(isAdmin: false, catalog: catalog, currentEpoch: 0)
        }
        if case .authenticationFailed? = authErr { } else { Issue.record("Expected authenticationFailed for non-admin") }

        let originErr = #expect(throws: BasaltError.self) {
            _ = try CaleCartridgeRESTRequest.validateActivationRequest(request, isAdmin: true, catalog: catalog, currentEpoch: 0, originAllowed: false)
        }
        if case .authenticationFailed? = originErr { } else { Issue.record("Expected authenticationFailed for blocked origin") }

        #expect(throws: BasaltError.self) { _ = try request.validateActivationRequest(isAdmin: true, catalog: catalog, currentEpoch: 1) }
        #expect(throws: BasaltError.self) { _ = try CaleCartridgeRESTRequest(alias: "../evil").validateActivationRequest(isAdmin: true, catalog: catalog) }
        #expect(throws: BasaltError.self) { _ = try CaleCartridgeRESTRequest(alias: "missing").validateActivationRequest(isAdmin: true, catalog: catalog) }
        #expect(try request.validateActivationRequest(isAdmin: true, catalog: catalog, currentEpoch: 0).alias == "code_specialist.v1")

        #expect(try CaleCartridgeRESTRequest.validateChatCartridgeField(nil, catalog: catalog, activeAlias: "micro-jev-math") == nil)
        let activeHit = try CaleCartridgeRESTRequest.validateChatCartridgeField(
            "micro-jev-math", catalog: catalog, activeAlias: "micro-jev-math", allowImplicitSwap: false, isAdmin: false
        )
        #expect(activeHit?.alias == "micro-jev-math")

        let nonAdminSwap = #expect(throws: BasaltError.self) {
            _ = try CaleCartridgeRESTRequest.validateChatCartridgeField(
                "code_specialist.v1", catalog: catalog, activeAlias: "micro-jev-math", allowImplicitSwap: true, isAdmin: false
            )
        }
        if case .authenticationFailed? = nonAdminSwap { } else { Issue.record("Expected authenticationFailed for non-admin chat swap") }
        #expect(throws: BasaltError.self) {
            _ = try CaleCartridgeRESTRequest.validateChatCartridgeField(
                "code_specialist.v1", catalog: catalog, activeAlias: "micro-jev-math", allowImplicitSwap: false, isAdmin: true
            )
        }
        let adminSwap = try CaleCartridgeRESTRequest.validateChatCartridgeField(
            "code_specialist.v1", catalog: catalog, activeAlias: "micro-jev-math", allowImplicitSwap: true, isAdmin: true
        )
        #expect(adminSwap?.alias == "code_specialist.v1")
    }
}

extension W44CaleCartridgeCatalogTests {
    private struct Snapshot: Encodable {
        let catalog: CaleCartridgeCatalog
        let state: CaleSwapState
    }

    private static func restore(_ state: CaleSwapState) throws -> CaleCartridgeSwapReducer {
        let data = try JSONEncoder().encode(Snapshot(catalog: sampleCatalog(), state: state))
        return try JSONDecoder().decode(CaleCartridgeSwapReducer.self, from: data)
    }

    @Test("Saturation cannot admit a cartridge even with the largest reported memory ceiling")
    func overflowingClaimsAreRefused() throws {
        let catalog = Self.sampleCatalog()
        let alias = "micro-jev-math"
        let exact = try catalog.requireMemoryBudget(
            forAlias: alias, availableUMABytes: .max, reservedOverheadBytes: .max - 1_340_000_000
        )
        #expect(exact.admitted && exact.requiredBytes == .max)
        let overflow = try catalog.checkMemoryBudget(forAlias: alias, availableUMABytes: .max, reservedOverheadBytes: .max)
        #expect(!overflow.admitted && overflow.refusalReason != nil)
        #expect(throws: BasaltError.self) {
            _ = try catalog.requireMemoryBudget(forAlias: alias, availableUMABytes: .max, reservedOverheadBytes: .max)
        }
    }

    @Test("Restored pending swaps preserve the current epoch, aliases and fence")
    func restoredSwapValidation() throws {
        let active = "micro-jev-math"
        let target = "code_specialist.v1"
        var reducer = try CaleCartridgeSwapReducer(catalog: Self.sampleCatalog())
        let begun = try reducer.beginSwap(alias: target, expectedEpoch: 0)
        let restored = try Self.restore(begun.state)
        #expect(restored == reducer)
        for token in [
            CaleSwapToken(epoch: 1, promptCacheEpoch: 1, targetAlias: "missing", previousAlias: active),
            CaleSwapToken(epoch: 1, promptCacheEpoch: 1, targetAlias: target, previousAlias: target),
            CaleSwapToken(epoch: 0, promptCacheEpoch: 1, targetAlias: target, previousAlias: active),
            CaleSwapToken(epoch: 1, promptCacheEpoch: 2, targetAlias: target, previousAlias: active),
        ] {
            let forged = CaleSwapState(
                activeAlias: active, pendingToken: token, swapEpoch: 1, promptCacheEpoch: 1,
                requiresTraceInvalidation: true, requiresMemoryCacheClear: true
            )
            #expect(throws: BasaltError.self) { _ = try Self.restore(forged) }
        }
        #expect(throws: BasaltError.self) { _ = try Self.restore(CaleSwapState(activeAlias: "missing")) }
        #expect(throws: BasaltError.self) { _ = try Self.restore(CaleSwapState(swapEpoch: 1)) }
    }

    @Test("A begun swap always has one more prompt epoch available to roll back")
    func reserveRollbackEpoch() throws {
        let prior = CaleSwapState(activeAlias: "micro-jev-math", swapEpoch: .max - 2, promptCacheEpoch: .max - 1)
        var reducer = try Self.restore(prior)
        #expect(throws: BasaltError.self) {
            _ = try reducer.beginSwap(alias: "code_specialist.v1", expectedEpoch: prior.swapEpoch)
        }
        #expect(reducer.state == prior)
    }

    @Test("A delayed maintenance reply cannot clear a later rollback or an in-progress swap")
    func staleMaintenanceFences() throws {
        var reducer = try CaleCartridgeSwapReducer(catalog: Self.sampleCatalog())
        let first = try reducer.beginSwap(alias: "code_specialist.v1", expectedEpoch: 0)
        let committed = try reducer.commitSwap(token: first.token)
        let second = try reducer.beginSwap(alias: "micro-jev-math", expectedEpoch: 1)
        #expect(throws: BasaltError.self) {
            try reducer.acknowledgeRuntimeMaintenance(for: second.state, traceInvalidated: true, memoryCacheCleared: true)
        }
        let rolled = try reducer.rollbackSwap(token: second.token, reason: "cancelled")
        #expect(throws: BasaltError.self) {
            try reducer.acknowledgeRuntimeMaintenance(for: committed.state, traceInvalidated: true, memoryCacheCleared: true)
        }
        #expect(reducer.state == rolled.state)
        try reducer.acknowledgeRuntimeMaintenance(for: rolled.state, traceInvalidated: true, memoryCacheCleared: false)
        #expect(!reducer.state.requiresTraceInvalidation && reducer.state.requiresMemoryCacheClear)
        try reducer.acknowledgeRuntimeMaintenance(for: rolled.state, traceInvalidated: false, memoryCacheCleared: true)
        #expect(!reducer.state.requiresTraceInvalidation && !reducer.state.requiresMemoryCacheClear)
    }
}
