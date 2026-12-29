import BasaltCore
import Foundation
import Testing

@Suite("PrefillTailCheckpointCore enforces model-agnostic balanced schedule, budget, isolation, headroom, eviction, and telemetry invariants (#1808)")
struct W41PrefillTailCheckpointCoreTests {
    static func simulatedBalancedBoundaries(
        promptLength: Int,
        defaultStep: Int = PrefillTailScheduleCore.defaultStep
    ) -> (stride: Int, boundaries: [Int]) {
        guard promptLength > defaultStep else { return (0, []) }
        let chunkable = Double(promptLength - 1)
        let chunkCount = ceil(chunkable / Double(defaultStep))
        let stride = Int(ceil(chunkable / chunkCount))
        var processed = 0
        var boundaries: [Int] = []
        while promptLength - processed > 1 {
            let chunk = min(stride, promptLength - processed - 1)
            processed += chunk
            boundaries.append(processed)
        }
        return (stride: stride, boundaries: boundaries)
    }

    static let defaultIdentity = PrefillTailSlotIdentity(
        namespace: "tenant-a",
        epoch: 1,
        cacheFence: 0,
        family: .qwen4Hybrid
    )

    static func makeSlot(
        identity: PrefillTailSlotIdentity = Self.defaultIdentity,
        tokens: [Int],
        offset: Int,
        stride: Int,
        bytes: Int,
        snapshotBytes: Int? = nil
    ) -> PrefillTailSlotMetadata {
        PrefillTailSlotMetadata(
            identity: identity,
            tokens: tokens,
            offset: offset,
            stride: stride,
            bytes: bytes,
            snapshotBytes: snapshotBytes
        )
    }

    @Test(
        "Model families report strict balanced stride for recurrent, GDN, and SSM families and relax only for SWA hybrids",
        arguments: [
            (PrefillTailModelFamily.qwen4Hybrid, true),
            (PrefillTailModelFamily.arraysCacheGDN, true),
            (PrefillTailModelFamily.ssmLinearHybrid, true),
            (PrefillTailModelFamily.pureRecurrent, true),
            (PrefillTailModelFamily.swaHybrid, false),
        ]
    )
    func modelFamilyStrictBalancedStride(
        family: PrefillTailModelFamily,
        expectedStrict: Bool
    ) throws {
        #expect(family.requiresStrictBalancedStride == expectedStrict)
        let encoded = try JSONEncoder().encode(family)
        let decoded = try JSONDecoder().decode(PrefillTailModelFamily.self, from: encoded)
        #expect(decoded == family)
    }

    @Test("Model family minimum prompt length gates SWA hybrids above slidingWindow while keeping recurrent families active")
    func modelFamilyMinimumPromptLength() {
        #expect(PrefillTailModelFamily.allCases.count == 5)
        #expect(PrefillTailModelFamily.swaHybrid.minimumPromptLength(slidingWindow: 1_024) == 1_025)
        #expect(PrefillTailModelFamily.swaHybrid.minimumPromptLength(slidingWindow: 512) == 513)
        #expect(PrefillTailModelFamily.swaHybrid.minimumPromptLength(slidingWindow: nil) == 2)
        #expect(PrefillTailModelFamily.swaHybrid.minimumPromptLength(slidingWindow: 0) == 2)
        #expect(PrefillTailModelFamily.swaHybrid.minimumPromptLength(slidingWindow: Int.max) == Int.max)
        for family in PrefillTailModelFamily.allCases where family != .swaHybrid {
            #expect(family.minimumPromptLength(slidingWindow: 4_096) == 2)
            #expect(family.minimumPromptLength(slidingWindow: nil) == 2)
        }
    }

    @Test("Balanced schedule sweep across lengths 1 through 2049 proves exact capture boundaries and zero admitted stride mismatches")
    func balancedScheduleSweep1To2049() throws {
        let defaultStep = PrefillTailScheduleCore.defaultStep
        for length in 1 ... 2_049 {
            let captured = PrefillTailScheduleCore.captureBoundary(
                promptLength: length,
                defaultStep: defaultStep,
                hasExistingCut: false,
                isBalanced: true,
                hasExplicitStepSize: false
            )
            let simulated = Self.simulatedBalancedBoundaries(promptLength: length, defaultStep: defaultStep)
            let intermediate = simulated.boundaries.filter { $0 < length - 1 }
            if length <= defaultStep + 1 {
                #expect(captured == nil)
                #expect(intermediate.isEmpty)
                continue
            }
            let boundary = try #require(captured)
            #expect(boundary.stride == simulated.stride)
            #expect(boundary.offset == intermediate.last)
            #expect(boundary.offset > 0)
            #expect(boundary.offset < length - 1)
            #expect(boundary.offset.isMultiple(of: boundary.stride))
            #expect(
                PrefillTailScheduleCore.canReuseWithoutCopy(
                    checkpointOffset: boundary.offset,
                    checkpointStride: boundary.stride,
                    forkIndex: length,
                    isBalanced: true,
                    hasExplicitStepSize: false,
                    defaultStep: defaultStep
                )
            )
        }
    }
}

extension W41PrefillTailCheckpointCoreTests {
    @Test("Balanced schedule planner rejects stride mismatches and multi-chunk tail overflows")
    func balancedScheduleRejectsStrideAndTailMismatches() throws {
        let captured700 = try #require(
            PrefillTailScheduleCore.captureBoundary(
                promptLength: 700,
                defaultStep: 512,
                hasExistingCut: false,
                isBalanced: true,
                hasExplicitStepSize: false
            )
        )
        #expect(captured700.offset == 350)
        #expect(captured700.stride == 350)
        #expect(PrefillTailScheduleCore.canReuseWithoutCopy(
            checkpointOffset: 350, checkpointStride: 350, forkIndex: 701,
            isBalanced: true, hasExplicitStepSize: false, defaultStep: 512
        ))
        #expect(!PrefillTailScheduleCore.canReuseWithoutCopy(
            checkpointOffset: 350, checkpointStride: 350, forkIndex: 699,
            isBalanced: true, hasExplicitStepSize: false, defaultStep: 512
        ))
        #expect(!PrefillTailScheduleCore.canReuseWithoutCopy(
            checkpointOffset: 350, checkpointStride: 350, forkIndex: 702,
            isBalanced: true, hasExplicitStepSize: false, defaultStep: 512
        ))
        #expect(PrefillTailScheduleCore.balancedChunkLength(total: 1_050, defaultStep: 512) == 350)
        #expect(!PrefillTailScheduleCore.canReuseWithoutCopy(
            checkpointOffset: 350, checkpointStride: 350, forkIndex: 1_051,
            isBalanced: true, hasExplicitStepSize: false, defaultStep: 512
        ))
    }

    @Test("Balanced schedule planner rejects existing cuts, non-balanced modes, explicit step sizes, and malformed offsets")
    func balancedScheduleRejectsPolicyAndGeometryViolations() {
        #expect(PrefillTailScheduleCore.captureBoundary(
            promptLength: 700, defaultStep: 512, hasExistingCut: true, isBalanced: true, hasExplicitStepSize: false
        ) == nil)
        #expect(PrefillTailScheduleCore.captureBoundary(
            promptLength: 700, defaultStep: 512, hasExistingCut: false, isBalanced: false, hasExplicitStepSize: false
        ) == nil)
        #expect(PrefillTailScheduleCore.captureBoundary(
            promptLength: 700, defaultStep: 512, hasExistingCut: false, isBalanced: true, hasExplicitStepSize: true
        ) == nil)
        #expect(PrefillTailScheduleCore.captureBoundary(
            promptLength: 700, defaultStep: 0, hasExistingCut: false, isBalanced: true, hasExplicitStepSize: false
        ) == nil)
        #expect(!PrefillTailScheduleCore.canReuseWithoutCopy(
            checkpointOffset: 350, checkpointStride: 350, forkIndex: 700,
            isBalanced: false, hasExplicitStepSize: false, defaultStep: 512
        ))
        #expect(!PrefillTailScheduleCore.canReuseWithoutCopy(
            checkpointOffset: 350, checkpointStride: 350, forkIndex: 700,
            isBalanced: true, hasExplicitStepSize: true, defaultStep: 512
        ))
        #expect(!PrefillTailScheduleCore.canReuseWithoutCopy(
            checkpointOffset: 349, checkpointStride: 350, forkIndex: 700,
            isBalanced: true, hasExplicitStepSize: false, defaultStep: 512
        ))
        #expect(!PrefillTailScheduleCore.canReuseWithoutCopy(
            checkpointOffset: 700, checkpointStride: 350, forkIndex: 700,
            isBalanced: true, hasExplicitStepSize: false, defaultStep: 512
        ))
    }

    @Test("Exhaustive pairwise balanced schedule check over step 16 verifies zero mismatched reuse pairs")
    func pairwiseBalancedReuseExactness() {
        let step = 16
        for captureLen in 18 ... 96 {
            guard let captured = PrefillTailScheduleCore.captureBoundary(
                promptLength: captureLen,
                defaultStep: step,
                hasExistingCut: false,
                isBalanced: true,
                hasExplicitStepSize: false
            ) else { continue }
            for forkLen in 1 ... 96 {
                let allowed = PrefillTailScheduleCore.canReuseWithoutCopy(
                    checkpointOffset: captured.offset,
                    checkpointStride: captured.stride,
                    forkIndex: forkLen,
                    isBalanced: true,
                    hasExplicitStepSize: false,
                    defaultStep: step
                )
                let target = Self.simulatedBalancedBoundaries(promptLength: forkLen, defaultStep: step)
                let exactPrefixBoundary = target.stride == captured.stride
                    && target.boundaries.contains(captured.offset)
                    && (forkLen - 1 - captured.offset) <= captured.stride
                    && captured.offset < forkLen
                #expect(allowed == exactPrefixBoundary)
            }
        }
    }
}

extension W41PrefillTailCheckpointCoreTests {
    @Test("Cold-start initial, repeat, and tail-edit flow captures when observedSnapshotBytes is zero and hits compatible edits")
    func coldStartInitialRepeatAndEditFlow() throws {
        var reducer = PrefillTailSlotReducer()
        let budget = PrefillTailBudget(byteBudget: 2_000, ordinaryBytes: 400, sharedABytes: 200)
        let room = reducer.availableTailRoom(budget: budget, replacingExisting: true)
        #expect(room == 1_400)

        let coldCap = reducer.shouldCaptureOnColdStart(availableRoom: room, observedSnapshotBytes: 0)
        #expect(coldCap == 700)
        #expect(reducer.shouldCaptureOnColdStart(availableRoom: room, observedSnapshotBytes: 700) == 700)
        #expect(reducer.shouldCaptureOnColdStart(availableRoom: room, observedSnapshotBytes: 701) == 0)
        #expect(reducer.shouldCaptureOnColdStart(availableRoom: 1, observedSnapshotBytes: 0) == 0)
        #expect(reducer.shouldCaptureOnColdStart(availableRoom: room, observedSnapshotBytes: -1) == 0)

        let initialPrompt = Array(100 ..< 800)
        let boundary = try #require(
            PrefillTailScheduleCore.captureBoundary(
                promptLength: initialPrompt.count,
                defaultStep: 512,
                hasExistingCut: false,
                isBalanced: true,
                hasExplicitStepSize: false
            )
        )
        let identity = PrefillTailSlotIdentity(namespace: "session-1", epoch: 3, cacheFence: 2, family: .arraysCacheGDN)
        let slot = Self.makeSlot(
            identity: identity,
            tokens: Array(initialPrompt.prefix(boundary.offset)),
            offset: boundary.offset,
            stride: boundary.stride,
            bytes: 600
        )
        let installed = reducer.install(slot, budget: budget, allowStore: true, maxBytes: coldCap)
        #expect(installed)

        let context = PrefillTailExecutionContext(epoch: 3, cacheFence: 2, family: .arraysCacheGDN, modelModified: false, allowStore: true)
        #expect(reducer.lookupCandidate(PrefillTailLookupRequest(namespace: "session-1", promptTokens: initialPrompt, context: context)) == slot)

        var editedPrompt = initialPrompt
        editedPrompt[699] = 9_999
        #expect(reducer.lookupCandidate(PrefillTailLookupRequest(namespace: "session-1", promptTokens: editedPrompt, context: context)) == slot)
        #expect(reducer.lookupCandidate(PrefillTailLookupRequest(namespace: "session-1", promptTokens: editedPrompt + [10_000], context: context)) == slot)
        #expect(reducer.lookupCandidate(PrefillTailLookupRequest(namespace: "session-1", promptTokens: Array(editedPrompt.dropLast()), context: context)) == nil)
    }

    @Test("Combined sharedA budget computes replacement room before clamping to zero and rejects overflowing candidates")
    func combinedSharedABudgetOverflowRejection() {
        let tokens = Array(0 ..< 350)
        let existing = Self.makeSlot(tokens: tokens, offset: 350, stride: 350, bytes: 500)
        var reducer = PrefillTailSlotReducer(slot: existing)

        let overWithExisting = PrefillTailBudget(
            byteBudget: 1_000, ordinaryBytes: 400, sharedABytes: 200, snapshotBudget: 700, snapshotBytes: 100
        )
        #expect(reducer.availableTailRoom(budget: overWithExisting, replacingExisting: true) == 400)
        #expect(reducer.availableTailRoom(budget: overWithExisting, replacingExisting: false) == 0)
        #expect(reducer.availableTailRoom(
            byteBudget: 1_000, ordinaryBytes: 400, sharedABytes: 200,
            snapshotBudget: 700, snapshotBytes: 100, replacingExisting: true
        ) == 400)

        let severelyOver = PrefillTailBudget(byteBudget: 1_000, ordinaryBytes: 700, sharedABytes: 500)
        #expect(reducer.availableTailRoom(budget: severelyOver, replacingExisting: true) == 0)
        let exceedsBytes = reducer.install(Self.makeSlot(tokens: tokens, offset: 350, stride: 350, bytes: 401), budget: overWithExisting)
        #expect(!exceedsBytes)
        #expect(reducer.slot == existing)

        let tightSnapshot = PrefillTailBudget(
            byteBudget: 2_000, ordinaryBytes: 200, sharedABytes: 200, snapshotBudget: 500, snapshotBytes: 250
        )
        #expect(reducer.availableTailRoom(budget: tightSnapshot, replacingExisting: true) == 250)
        let exceedsSnapshots = reducer.install(Self.makeSlot(tokens: tokens, offset: 350, stride: 350, bytes: 251), budget: tightSnapshot)
        #expect(!exceedsSnapshots)

        let hugeBudget = PrefillTailBudget.fromByteCounts(
            byteBudget: ByteCount(1_000),
            ordinaryBytes: ByteCount(Int64.max),
            sharedABytes: ByteCount(500)
        )
        #expect(reducer.availableTailRoom(budget: hugeBudget, replacingExisting: true) == 0)
    }

    @Test("Disposable tail evicts before sharedA or ordinary nodes on total or snapshot budget pressure")
    func disposableTailEvictsBeforeSharedA() {
        let existing = Self.makeSlot(tokens: Array(0 ..< 350), offset: 350, stride: 350, bytes: 500)
        var reducer = PrefillTailSlotReducer(slot: existing)
        let fitsRoom = PrefillTailBudget(
            byteBudget: 1_500, ordinaryBytes: 300, sharedABytes: 400, snapshotBudget: 1_000, snapshotBytes: 200
        )

        #expect(!reducer.shouldEvictTailBeforeSharedA(budget: fitsRoom, incomingBytes: 300, incomingSnapshotBytes: 300))
        #expect(reducer.shouldEvictTailBeforeSharedA(budget: fitsRoom, incomingBytes: 301, incomingSnapshotBytes: 0))
        #expect(reducer.shouldEvictTailBeforeSharedA(budget: fitsRoom, incomingBytes: 100, incomingSnapshotBytes: 301))

        let freed = reducer.evictTailBeforeSharedAIfNeeded(
            budget: fitsRoom,
            incomingBytes: 350,
            incomingSnapshotBytes: 0
        )
        #expect(freed == 500)
        #expect(reducer.slot == nil)
        #expect(reducer.evictions == 1)
        #expect(!reducer.shouldEvictTailBeforeSharedA(budget: fitsRoom, incomingBytes: 999, incomingSnapshotBytes: 999))
    }
}

extension W41PrefillTailCheckpointCoreTests {
    @Test("Namespace and prefix eviction purge the tail slot directly with exact freed bytes even without external trie roots")
    func namespaceAndPrefixEviction() {
        let tokens = [10, 20, 30, 40] + Array(50 ..< 396)
        let identity = PrefillTailSlotIdentity(namespace: "ns-alpha", epoch: 1, cacheFence: 0, family: .qwen4Hybrid)
        let slot = Self.makeSlot(identity: identity, tokens: tokens, offset: 350, stride: 350, bytes: 768)
        var reducer = PrefillTailSlotReducer(slot: slot)

        #expect(reducer.evictNamespace("ns-beta") == 0)
        #expect(reducer.slot == slot)
        #expect(reducer.evictions == 0)

        #expect(reducer.evictNamespace("ns-alpha") == 768)
        #expect(reducer.slot == nil)
        #expect(reducer.evictions == 1)
        #expect(reducer.evictNamespace("ns-alpha") == 0)
        #expect(reducer.evictions == 1)

        reducer = PrefillTailSlotReducer(slot: slot)
        #expect(reducer.evictPrefix([], in: "ns-alpha") == 0)
        #expect(reducer.evictPrefix([10, 20], in: "ns-beta") == 0)
        #expect(reducer.evictPrefix([10, 20, 999], in: "ns-alpha") == 0)
        #expect(reducer.slot == slot)
        #expect(reducer.evictions == 0)

        #expect(reducer.evictPrefix([10, 20], in: "ns-alpha") == 768)
        #expect(reducer.slot == nil)
        #expect(reducer.evictions == 1)

        reducer = PrefillTailSlotReducer(slot: slot)
        let longerPromptPrefix = Array(tokens.prefix(350)) + [888, 999]
        #expect(reducer.evictPrefix(longerPromptPrefix, in: "ns-alpha") == 768)
        #expect(reducer.slot == nil)
        #expect(reducer.evictions == 1)
    }

    @Test("Two-secret cross-namespace isolation and X-Cache-Store off refuse both install and lookup")
    func twoSecretIsolationAndNoStoreRefusal() {
        let secretPrompt = Array(1_000 ..< 1_700)
        let budget = PrefillTailBudget(byteBudget: 4_000)
        let identityA = PrefillTailSlotIdentity(namespace: "tenant-a", epoch: 5, cacheFence: 9, family: .ssmLinearHybrid)
        let slotA = Self.makeSlot(
            identity: identityA,
            tokens: Array(secretPrompt.prefix(350)),
            offset: 350,
            stride: 350,
            bytes: 512
        )
        var reducer = PrefillTailSlotReducer()

        let noStoreHeader = PromptCacheStorePolicy.resolve(xCacheStoreHeader: "off", cacheControlHeader: nil)
        let noStoreControl = PromptCacheStorePolicy.resolve(xCacheStoreHeader: nil, cacheControlHeader: "private, no-store")
        #expect(!noStoreHeader.allowsBoundaryStore)
        #expect(!noStoreControl.allowsBoundaryStore)
        let blockedInstall = reducer.install(slotA, budget: budget, allowStore: noStoreHeader.allowsBoundaryStore)
        #expect(!blockedInstall)
        #expect(reducer.slot == nil)

        let allowedInstall = reducer.install(slotA, budget: budget, allowStore: true)
        #expect(allowedInstall)
        let validContext = PrefillTailExecutionContext(epoch: 5, cacheFence: 9, family: .ssmLinearHybrid, modelModified: false, allowStore: true)
        #expect(reducer.lookupCandidate(PrefillTailLookupRequest(namespace: "tenant-a", promptTokens: secretPrompt, context: validContext)) == slotA)
        #expect(reducer.lookupCandidate(PrefillTailLookupRequest(namespace: "tenant-b", promptTokens: secretPrompt, context: validContext)) == nil)

        let noStoreContext = PrefillTailExecutionContext(epoch: 5, cacheFence: 9, family: .ssmLinearHybrid, modelModified: false, storePolicy: noStoreHeader)
        #expect(reducer.lookupCandidate(PrefillTailLookupRequest(namespace: "tenant-a", promptTokens: secretPrompt, context: noStoreContext)) == nil)
    }

    @Test("Stale epoch, bumped cacheFence, modelModified, and prefix mutations refuse tail reuse")
    func invalidationFencesAndPrefixMutationRefusal() {
        let prompt = Array(1_000 ..< 1_700)
        let identity = PrefillTailSlotIdentity(namespace: "tenant-a", epoch: 5, cacheFence: 9, family: .ssmLinearHybrid)
        let slot = Self.makeSlot(
            identity: identity,
            tokens: Array(prompt.prefix(350)),
            offset: 350,
            stride: 350,
            bytes: 512
        )
        let reducer = PrefillTailSlotReducer(slot: slot)

        let staleEpoch = PrefillTailExecutionContext(epoch: 6, cacheFence: 9, family: .ssmLinearHybrid, modelModified: false, allowStore: true)
        let bumpedFence = PrefillTailExecutionContext(epoch: 5, cacheFence: 10, family: .ssmLinearHybrid, modelModified: false, allowStore: true)
        let modifiedModel = PrefillTailExecutionContext(epoch: 5, cacheFence: 9, family: .ssmLinearHybrid, modelModified: true, allowStore: true)
        let validContext = PrefillTailExecutionContext(epoch: 5, cacheFence: 9, family: .ssmLinearHybrid, modelModified: false, allowStore: true)

        #expect(reducer.lookupCandidate(PrefillTailLookupRequest(namespace: "tenant-a", promptTokens: prompt, context: staleEpoch)) == nil)
        #expect(reducer.lookupCandidate(PrefillTailLookupRequest(namespace: "tenant-a", promptTokens: prompt, context: bumpedFence)) == nil)
        #expect(reducer.lookupCandidate(PrefillTailLookupRequest(namespace: "tenant-a", promptTokens: prompt, context: modifiedModel)) == nil)

        var mutatedPrefix = prompt
        mutatedPrefix[349] = -1
        #expect(reducer.lookupCandidate(PrefillTailLookupRequest(namespace: "tenant-a", promptTokens: mutatedPrefix, context: validContext)) == nil)
    }
}

extension W41PrefillTailCheckpointCoreTests {
    @Test("Headroom policy drops disposable tail at or above 8192 new tokens only under tight headroom")
    func tightVersusRelaxedHeadroomPolicy() {
        let identity = PrefillTailSlotIdentity(namespace: "tenant-a", epoch: 1, cacheFence: 0, family: .pureRecurrent)
        let slot = Self.makeSlot(identity: identity, tokens: Array(0 ..< 350), offset: 350, stride: 350, bytes: 1_024)
        var reducer = PrefillTailSlotReducer(slot: slot)

        #expect(reducer.shouldPreserveUnderHeadroom(newTokensIfMiss: 8_192, isTightHeadroom: false))
        #expect(reducer.shouldPreserveUnderHeadroom(newTokensIfMiss: 32_768, isTightHeadroom: false))
        #expect(reducer.applyHeadroomPolicy(newTokensIfMiss: 16_384, isTightHeadroom: false) == 0)
        #expect(reducer.slot == slot)

        #expect(reducer.shouldPreserveUnderHeadroom(newTokensIfMiss: 8_191, isTightHeadroom: true))
        #expect(reducer.applyHeadroomPolicy(newTokensIfMiss: 8_191, isTightHeadroom: true) == 0)
        #expect(reducer.slot == slot)

        #expect(!reducer.shouldPreserveUnderHeadroom(newTokensIfMiss: 8_192, isTightHeadroom: true))
        let freed = reducer.applyHeadroomPolicy(newTokensIfMiss: 8_192, isTightHeadroom: true)
        #expect(freed == 1_024)
        #expect(reducer.slot == nil)
        #expect(reducer.evictions == 1)
    }

    @Test("Telemetry settles hits without consuming prior misses and reconciles bytes into the owning namespace")
    func telemetryHitConversionAndNamespaceByteReconciliation() {
        let identity = PrefillTailSlotIdentity(namespace: "tenant-a", epoch: 1, cacheFence: 0, family: .swaHybrid)
        let slot = Self.makeSlot(identity: identity, tokens: Array(0 ..< 350), offset: 350, stride: 350, bytes: 400)
        var reducer = PrefillTailSlotReducer(slot: slot)

        reducer.recordResolvedAccess(tailHit: false)
        #expect(reducer.hits == 0 && reducer.misses == 1)

        reducer.recordResolvedAccess(tailHit: true)
        #expect(reducer.hits == 1 && reducer.misses == 1)

        reducer.recordResolvedAccess(tailHit: true)
        #expect(reducer.hits == 2 && reducer.misses == 1)

        let existingNs = reducer.reconciledNamespaceBytes(
            ordinaryByNamespace: ["tenant-a": 1_000, "tenant-b": 500]
        )
        #expect(existingNs == ["tenant-a": 1_400, "tenant-b": 500])

        let missingNs = reducer.reconciledNamespaceBytes(
            ordinaryByNamespace: ["tenant-b": 500]
        )
        #expect(missingNs == ["tenant-a": 400, "tenant-b": 500])
        #expect(reducer.reconciledTotalBytes(ordinaryBytes: 1_500, sharedABytes: 250) == 2_150)

        reducer.clear()
        #expect(reducer.reconciledNamespaceBytes(ordinaryByNamespace: ["tenant-b": 500]) == ["tenant-b": 500])
        #expect(reducer.reconciledTotalBytes(ordinaryBytes: 1_500, sharedABytes: 250) == 1_750)
    }
}
