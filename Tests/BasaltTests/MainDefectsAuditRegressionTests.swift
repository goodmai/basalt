import Foundation
import MLX
import MLXLMCommon
import Synchronization
import Testing
@testable import BasaltAppCore
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private final class DummyThreeTensorKVCache: KVCache {
    var offset: Int
    var maxSize: Int? { nil }
    var isTrimmable: Bool { false }
    var tensors: [MLXArray] = [
        MLXArray.zeros([1, 1, 4, 4]),
        MLXArray.zeros([1, 1, 4, 4]),
        MLXArray.zeros([1, 1, 4, 4]),
    ]

    init(offset: Int = 0) {
        self.offset = offset
    }

    var state: [MLXArray] {
        get { tensors }
        set { tensors = newValue }
    }

    var metaState: [String] {
        get { [] }
        set {}
    }

    func innerState() -> [MLXArray] { tensors }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        .causal
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        (keys, values)
    }

    @discardableResult
    func trim(_ n: Int) -> Int { 0 }

    func copy() -> any KVCache {
        let clone = DummyThreeTensorKVCache(offset: offset)
        clone.tensors = tensors
        return clone
    }
}

@Suite("Main branch defects audit regressions")
struct MainDefectsAuditRegressionTests {
    private static func makeTarHeader(
        name: String,
        linkName: String = "",
        size: Int,
        typeFlag: UInt8
    ) -> Data {
        var block = [UInt8](repeating: 0, count: 512)
        for (idx, b) in name.utf8.prefix(100).enumerated() { block[idx] = b }
        let modeBytes = Array("0000644\0".utf8)
        for (idx, b) in modeBytes.enumerated() { block[100 + idx] = b }
        let uidBytes = Array("0000000\0".utf8)
        for (idx, b) in uidBytes.enumerated() { block[108 + idx] = b }
        for (idx, b) in uidBytes.enumerated() { block[116 + idx] = b }
        let sizeStr = String(format: "%011o", max(0, size)) + "\0"
        for (idx, b) in sizeStr.utf8.prefix(12).enumerated() { block[124 + idx] = b }
        let mtimeStr = "00000000000\0"
        for (idx, b) in mtimeStr.utf8.enumerated() { block[136 + idx] = b }
        for idx in 148..<156 { block[idx] = 0x20 }
        block[156] = typeFlag
        for (idx, b) in linkName.utf8.prefix(100).enumerated() { block[157 + idx] = b }
        for (idx, b) in "ustar\0".utf8.enumerated() { block[257 + idx] = b }
        for (idx, b) in "00".utf8.enumerated() { block[263 + idx] = b }
        let sum = block.reduce(0) { $0 + Int($1) }
        let cksumStr = String(format: "%06o\0 ", sum)
        for (idx, b) in cksumStr.utf8.prefix(8).enumerated() { block[148 + idx] = b }
        return Data(block)
    }

    @Test("TarBlockCodec and ContainerArchive reject negative/oversized PAX sizes and '..' symlinks")
    func tarArchiveRejectsOversizedPAXAndSymlinkTraversal() throws {
        let validBlock = Self.makeTarHeader(name: "weights.bin", size: 128, typeFlag: 0x30)
        #expect(throws: ContainerArchiveError.self) {
            _ = try TarBlockCodec.parseHeader(validBlock[0..<512], pax: ["size": "-5"])
        }
        #expect(throws: ContainerArchiveError.self) {
            _ = try TarBlockCodec.parseHeader(
                validBlock[0..<512],
                pax: ["size": String(ContainerArchive.maxUnpackedBytes + 1)]
            )
        }

        let escapeLink = Self.makeTarHeader(name: "evil-link", linkName: "../outside", size: 0, typeFlag: 0x32)
        var archive = Data()
        archive.append(escapeLink)
        archive.append(Data(repeating: 0, count: 1024))
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-tar-audit-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        #expect(throws: ContainerArchiveError.self) {
            try ContainerArchive.unpack(archive, to: tmp)
        }
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        #expect(ContainerPathValidator.resolveContainedSourceDirectory("/etc", hubRoot: tmp) == nil)
        #expect(ContainerPathValidator.resolveContainedSourceDirectory("../outside", hubRoot: tmp) == nil)
        let outsideTarget = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-outside-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: outsideTarget, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: outsideTarget) }
        let symlinkInside = tmp.appendingPathComponent("sym-escape")
        try FileManager.default.createSymbolicLink(at: symlinkInside, withDestinationURL: outsideTarget)
        #expect(ContainerPathValidator.resolveContainedSourceDirectory(symlinkInside.path, hubRoot: tmp) == nil)
    }

    @Test("HFContainerAuth allows HuggingFace realms and loopback, rejects external hosts")
    func hfContainerAuthRestrictsCredentialsToHuggingFaceAndLoopback() {
        #expect(HFContainerAuth.isCredentialRealmAllowed(URL(string: "https://huggingface.co/v2/org/repo")!))
        #expect(HFContainerAuth.isCredentialRealmAllowed(URL(string: "https://cdn-lfs-us-1.hf.co/blob")!))
        #expect(HFContainerAuth.isCredentialRealmAllowed(URL(string: "http://127.0.0.1:8080/v2/")!))
        #expect(!HFContainerAuth.isCredentialRealmAllowed(URL(string: "https://evil.example.com/v2/")!))
        #expect(!HFContainerAuth.isCredentialRealmAllowed(URL(string: "https://not-huggingface.co/v2/")!))
    }

    @Test("GrammarSafetyGuard and RubricJSONSchemaValidator reject catastrophic ReDoS patterns")
    func rubricValidatorRejectsReDoSPatterns() throws {
        #expect(throws: (any Error).self) {
            try GrammarSafetyGuard.validateRegex("^(a+)+$")
        }
        let schema = #"{"type":"string","pattern":"^(a+)+$"}"#
        let candidate = #""aaaaaaaaaaaaaaaaaaaaaa""#
        #expect(!RubricJSONSchemaValidator.matches(candidateJSON: candidate, schemaJSON: schema))
        _ = try GrammarSafetyGuard.validateRegex(#"^([0-9]{1,3}\.){3}[0-9]{1,3}$"#)
        _ = try GrammarSafetyGuard.validateRegex(#"^([0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}$"#)
        _ = try GrammarSafetyGuard.validateRegex(#"^\d{4}(-\d{2}){2}$"#)
        #expect(throws: (any Error).self) {
            try GrammarSafetyGuard.validateRegex("^(a+){3}$")
        }
        #expect(throws: (any Error).self) {
            try GrammarSafetyGuard.validateRegex("^(a{1,10}){1,10}$")
        }
    }

    @Test(
        "AsyncCacheRestoreCoordinator cancels sole waiter immediately and preserves shared coalesced waiter",
        .timeLimit(.minutes(1))
    )
    func asyncCacheRestoreSoleAndCoalescedCancellation() async {
        let coordinator = AsyncCacheRestoreCoordinator<String>()
        let cancelledFlag = Mutex(false)
        let startedGate = AsyncStream<Void>.makeStream()
        let blockGate = AsyncStream<Void>.makeStream()

        let soleTask = Task {
            await coordinator.restore(key: "sole") {
                startedGate.continuation.yield(())
                return await withTaskCancellationHandler {
                    for await _ in blockGate.stream { break }
                    return "never"
                } onCancel: {
                    cancelledFlag.withLock { $0 = true }
                    blockGate.continuation.finish()
                }
            }
        }
        var startedIter = startedGate.stream.makeAsyncIterator()
        _ = await startedIter.next()
        soleTask.cancel()
        let soleOutcome = await soleTask.value
        if case .cancelled = soleOutcome {
            #expect(cancelledFlag.withLock { $0 })
        } else {
            Issue.record("Expected sole-waiter restore to cancel immediately")
        }

        let sharedGate = AsyncStream<Void>.makeStream()
        let sharedStarted = AsyncStream<Void>.makeStream()
        let w1 = Task {
            await coordinator.restore(key: "shared") {
                sharedStarted.continuation.yield(())
                for await _ in sharedGate.stream { break }
                return "ok"
            }
        }
        var sharedIter = sharedStarted.stream.makeAsyncIterator()
        _ = await sharedIter.next()
        let w2 = Task {
            await coordinator.restore(key: "shared") {
                "unused"
            }
        }
        while await coordinator.waiterCount(for: "shared") < 2 {
            await Task.yield()
        }
        w1.cancel()
        sharedGate.continuation.yield(())
        sharedGate.continuation.finish()
        let w2Outcome = await w2.value
        if case .restored(let value) = w2Outcome {
            #expect(value == "ok")
        } else {
            Issue.record("Expected coalesced waiter 2 to receive restored payload")
        }
        _ = await w1.value
    }

    @Test("AsyncCacheRestoreCoordinator bumpEpoch resets inFlight and pre-cancelled tasks do not start", .timeLimit(.minutes(1)))
    func asyncCacheRestoreBumpEpochResetsInFlight() async {
        let coordinator = AsyncCacheRestoreCoordinator<String>()
        let gate = AsyncStream<Void>.makeStream()
        let started = AsyncStream<Void>.makeStream()
        let active = Task {
            await coordinator.restore(key: "epoch-active") {
                started.continuation.yield(())
                for await _ in gate.stream { break }
                return "done"
            }
        }
        var iter = started.stream.makeAsyncIterator()
        _ = await iter.next()
        #expect(await coordinator.currentStats.inFlight == 1)

        await coordinator.bumpEpoch()
        #expect(await coordinator.currentStats.inFlight == 0)
        gate.continuation.finish()
        _ = await active.value
        #expect(await coordinator.currentStats.inFlight == 0)

        let startedBefore = await coordinator.currentStats.started
        let readyGate = AsyncStream<Void>.makeStream()
        let cancelledTask = Task {
            for await _ in readyGate.stream { break }
            return await coordinator.restore(key: "already-cancelled") { "unused" }
        }
        cancelledTask.cancel()
        readyGate.continuation.finish()
        let cancelledOutcome = await cancelledTask.value
        if case .cancelled = cancelledOutcome {
        } else {
            Issue.record("Expected pre-cancelled restore to return .cancelled")
        }
        let statsAfter = await coordinator.currentStats
        #expect(statsAfter.started == startedBefore)
        #expect(statsAfter.inFlight == 0)
    }

    @Test("BoundarySnapshotStore routes non-2-tensor cache state safely to snapshotOnly")
    func boundarySnapshotRoutesNonTwoStateLayersToSnapshotOnly() throws {
        let layer1 = DummyThreeTensorKVCache(offset: 4)
        let layer2 = DummyThreeTensorKVCache(offset: 8)
        let store = BoundarySnapshotStore(policy: BoundarySnapshotPolicy(blockSize: 4, enableDeltaKV: true))
        let k1 = try #require(store.capture(namespace: "dummy", tokens: [1, 2, 3, 4], cache: [layer1]))
        let k2 = try #require(store.capture(namespace: "dummy", tokens: [1, 2, 3, 4, 5, 6, 7, 8], cache: [layer2]))
        #expect(k1.boundaryOffset == 4)
        #expect(k2.boundaryOffset == 8)
        let restored = try #require(store.restoreLongestPrefix(namespace: "dummy", tokens: [1, 2, 3, 4, 5, 6, 7, 8]))
        #expect(restored.restoredTokens == 8)
        #expect(restored.layers.first?.state.count == 3)
    }
}

extension MainDefectsAuditRegressionTests {
    @Test("ImagePNGCodec rejects oversized target dimensions before allocation")
    func imagePNGCodecRejectsOversizedDimensions() throws {
        let tensor = MLXArray.ones([2, 2, 4], type: Float.self)
        let encoded = try ImagePNGCodec.encode(tensor, format: .png)
        #expect(throws: BasaltError.self) {
            _ = try ImagePNGCodec.decodePixels(encoded.data, targetWidth: 1_000_000, targetHeight: 1_000_000)
        }
    }

    @Test("PagedKVPool retains shared source segments across independent releases until last sequence releases")
    func pagedKVPoolFreesLentSegmentsAfterRelease() {
        let pool = PagedKVPool(blockTokens: 4)
        let seqA = pool.open()
        let seqB = pool.open()
        let keys = MLXArray.zeros([1, 2, 4, 8])
        let values = MLXArray.zeros([1, 2, 4, 8])
        pool.borrow([[keys, values]], sourceIDs: [77], into: seqA)
        pool.borrow([[keys, values]], sourceIDs: [77], into: seqB)

        pool.release(seqA)
        let exportedB = pool.exportBlocks(of: seqB)
        #expect(exportedB.count == 1)
        if case .shared(let origin, _, _, let length) = exportedB.first {
            #expect(origin.sourceID == 77)
            #expect(length == 4)
        } else {
            Issue.record("Expected remaining sequence B to retain shared lent origin")
        }

        pool.release(seqB)
        #expect(pool.usage.blocks == 0)
    }

    @Test("BasaltMetalSubstrate cpuMXFP4 rounds exact E2M1 ties cleanly and SpecTr CPU handles edge probabilities")
    func metalSubstrateE2M1AndSpecTrVerify() {
        var block = [Float](repeating: 0, count: 32)
        block[0] = 6.0
        block[1] = 1.75
        block[2] = 0.25
        let dq = BasaltMetalSubstrate.cpuMXFP4QuantDequantBlock32(block)
        #expect(dq[0] == 6.0)
        #expect(dq[1] == 2.0)
        #expect(dq[2] == 0.5)

        let out = SpecTrAndResidualRaceMetal.verifyCPU(
            targetLogits: [[10, 0], [0, 10]],
            draftLogits: [[[10, 0]]],
            draftTokens: [[0]],
            temperature: 0.0,
            mode: .residualRace,
            seed: 42
        )
        #expect(out.acceptedCount == 1)
        #expect(out.emittedTokens == [0, 1])
    }

    @MainActor
    @Test("ObservatoryReducer tracks active tab loading state and hasLoadedActiveTab correctly")
    func observatoryReducerTracksLoadedTabsAndCancellation() {
        var state = ObservatoryState()
        #expect(!state.hasLoadedActiveTab)
        let eff1 = ObservatoryReducer.reduce(&state, .selectTab(.rmtSpectrum))
        #expect(state.isLoading)
        #expect(!state.hasLoadedActiveTab)
        #expect(eff1 == [.fetchRMT])

        let rmt = RMTSpectrumResponse(
            layers: [],
            perExpert: [],
            meanAlpha: 2.5,
            zeroDataAudit: true
        )
        _ = ObservatoryReducer.reduce(&state, .loadedRMT(rmt))
        #expect(!state.isLoading)
        #expect(state.hasLoadedActiveTab)
    }

    @Test("AdminLibraryController destination validation rejects symlink escapes and dangling links")
    func adminLibraryDestinationValidationRejectsSymlinks() throws {
        let root = ModelCache.root
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let suffix = UUID().uuidString
        let dangling = root.appendingPathComponent("dangling-\(suffix)")
        let escapeDir = root.appendingPathComponent("escape-\(suffix)")
        defer {
            try? FileManager.default.removeItem(at: dangling)
            try? FileManager.default.removeItem(at: escapeDir)
        }
        try FileManager.default.createSymbolicLink(atPath: dangling.path, withDestinationPath: "/tmp/nonexistent-escape-\(suffix)")
        #expect(AdminLibraryController.validatedDestinationPath(dangling.path) == nil)
        try FileManager.default.createSymbolicLink(atPath: escapeDir.path, withDestinationPath: "/tmp")
        #expect(AdminLibraryController.validatedDestinationPath(escapeDir.appendingPathComponent("nested/new-dir/model").path) == nil)
        let valid = root.appendingPathComponent("clean-\(suffix)/sub/weights.safetensors")
        #expect(AdminLibraryController.validatedDestinationPath(valid.path) != nil)
    }

    @Test("ObservatoryReducer handler ignores task cancellation without dispatching failure")
    func observatoryHandlerIgnoresCancellation() async {
        let nilClientHandler = ObservatoryReducer.handler { nil }
        if case .run(_, let actionWork) = nilClientHandler(.fetchRMT) {
            let received = Mutex<[ObservatoryAction]>([])
            let send: @Sendable (ObservatoryAction) async -> Void = { action in
                received.withLock { $0.append(action) }
            }
            let readyGate = AsyncStream<Void>.makeStream()
            let cancelledTask = Task {
                for await _ in readyGate.stream { break }
                await actionWork(send)
            }
            cancelledTask.cancel()
            readyGate.continuation.finish()
            await cancelledTask.value
            #expect(received.withLock { $0.isEmpty })
        }

        let errHandler = ObservatoryReducer.handler {
            ObservatoryClient(
                lossLandscape: { _ in throw CancellationError() },
                tdaMapper: { _ in throw CancellationError() },
                rmtSpectrum: { _ in throw CancellationError() },
                trajectory3D: { _ in throw CancellationError() },
                outlierCompare: { _ in throw CancellationError() },
                frontierTelemetry: { throw CancellationError() }
            )
        }
        if case .run(_, let actionWork) = errHandler(.fetchRMT) {
            let received = Mutex<[ObservatoryAction]>([])
            let send: @Sendable (ObservatoryAction) async -> Void = { action in
                received.withLock { $0.append(action) }
            }
            await actionWork(send)
            #expect(received.withLock { $0.isEmpty })
        }
    }

    @Test("SSEStream does not start producer task until ResponseBody is written")
    func sseStreamStartsProducerLazily() async {
        let started = Mutex(false)
        _ = SSEStream.response { continuation in
            started.withLock { $0 = true }
            continuation.finish()
        }
        await Task.yield()
        #expect(!started.withLock { $0 })
    }
}
