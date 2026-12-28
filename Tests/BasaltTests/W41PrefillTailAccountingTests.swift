import BasaltCore
import Foundation
import Testing

@Suite("Tail checkpoint capacity, isolation and fixed-step prefill (#1808)")
struct W41PrefillTailAccountingTests {
    private static let key = PrefillTailSlotIdentity(namespace: "a", epoch: 1, family: .qwen4Hybrid, strideKind: .fixedStep)
    private static let slot = PrefillTailSlotMetadata(
        identity: key, tokens: Array(0 ..< 512), offset: 512, stride: 512, bytes: 100, snapshotBytes: 80
    )

    @Test("Total memory and recurrent snapshots are bounded independently before replacing a live slot")
    func independentBudgets() {
        var reducer = PrefillTailSlotReducer()
        var budget = PrefillTailBudget(
            byteBudget: 500, ordinaryBytes: 300, sharedABytes: 100, snapshotBudget: 100, snapshotBytes: 20
        )
        let fits = reducer.install(Self.slot, budget: budget)
        #expect(fits && reducer.slot == Self.slot)
        #expect(!reducer.shouldEvictTailBeforeSharedA(budget: budget, incomingBytes: 0))
        #expect(reducer.shouldEvictTailBeforeSharedA(budget: budget, incomingBytes: 1))
        #expect(reducer.shouldEvictTailBeforeSharedA(budget: budget, incomingBytes: 0, incomingSnapshotBytes: 1))

        var candidate = Self.slot
        candidate.identity.namespace = "b"
        budget.snapshotBytes = 21
        let rejected = reducer.install(candidate, budget: budget)
        #expect(!rejected && reducer.slot == Self.slot)
        budget.snapshotBytes = 20
        budget.sharedABytes = 101
        let overTotal = reducer.install(candidate, budget: budget)
        #expect(!overTotal && reducer.slot == Self.slot)
        budget.sharedABytes = 100
        let overCap = reducer.install(candidate, budget: budget, maxBytes: 99)
        #expect(!overCap && reducer.slot == Self.slot)
        let replaced = reducer.install(candidate, budget: budget)
        #expect(replaced && reducer.slot == candidate)
    }

    @Test("Byte comparisons reject overflowing totals and snapshot charges, even with Int.max caps")
    func overflowAndCounters() {
        var reducer = PrefillTailSlotReducer(slot: Self.slot, hits: .max, misses: .max, evictions: .max)
        let exact = PrefillTailBudget(byteBudget: .max, ordinaryBytes: Int.max - 100, snapshotBytes: Int.max - 80)
        #expect(!reducer.shouldEvictTailBeforeSharedA(budget: exact, incomingBytes: 0))
        #expect(reducer.shouldEvictTailBeforeSharedA(budget: exact, incomingBytes: 1))
        #expect(reducer.shouldEvictTailBeforeSharedA(budget: exact, incomingBytes: 0, incomingSnapshotBytes: 1))
        reducer.recordResolvedAccess(tailHit: true)
        reducer.recordResolvedAccess(tailHit: false)
        let freed = reducer.evictSlot()
        #expect(freed == 100)
        #expect(reducer.evictions == Int.max && reducer.misses == Int.max && reducer.hits == Int.max)
    }

    @Test("Reject invalid slot accounting and offsets across all entry points")
    func invalidSlots() throws {
        for field in ["snapshotBytes", "offset", "stride", "bytes"] {
            var invalid = Self.slot
            switch field {
            case "offset": invalid.offset = -1
            case "stride": invalid.stride = 0
            case "bytes": invalid.bytes = 0
            default: invalid.snapshotBytes = 101
            }
            var reducer = PrefillTailSlotReducer(slot: invalid)
            #expect(reducer.slot == nil)
            let accepted = reducer.install(invalid, budget: .init(byteBudget: 500))
            #expect(!accepted)
            let encoded = try JSONEncoder().encode(PrefillTailSlotReducer(slot: Self.slot))
            var root = try #require(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
            root["slot"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(invalid))
            let modified = try JSONSerialization.data(withJSONObject: root)
            #expect(throws: DecodingError.self) {
                _ = try JSONDecoder().decode(PrefillTailSlotReducer.self, from: modified)
            }
        }
    }

    @Test("Model family, schedule and pacer are all part of tail admission")
    func scheduleIsolation() {
        let reducer = PrefillTailSlotReducer(slot: Self.slot)
        var query = PrefillTailLookupRequest(
            namespace: "a", promptTokens: Array(0 ..< 1_025), forkIndex: 1_025,
            context: .init(epoch: 1, family: .qwen4Hybrid), schedule: .init(strideKind: .fixedStep)
        )
        #expect(reducer.lookupCandidate(query) == Self.slot)
        query.context.family = .pureRecurrent
        #expect(reducer.lookupCandidate(query) == nil)
        query.context.family = .qwen4Hybrid
        query.schedule.strideKind = .balanced
        #expect(reducer.lookupCandidate(query) == nil)
        query.schedule.strideKind = .fixedStep
        query.schedule.hasPacer = true
        #expect(reducer.lookupCandidate(query) == nil)
    }

    @Test("Wave 8 fixed-step capture uses a complete 512-token chunk at head 1023, balanced capture uses 511")
    func variantSchedules() throws {
        let fixed = PrefillTailScheduleOptions(strideKind: .fixedStep)
        let stored = try #require(PrefillTailScheduleCore.captureBoundary(
            promptLength: 1_023, hasExistingCut: false, schedule: fixed
        ))
        #expect(stored.offset == 512 && stored.stride == 512)
        let balanced = try #require(PrefillTailScheduleCore.captureBoundary(
            promptLength: 1_023, hasExistingCut: false, schedule: .init()
        ))
        #expect(balanced.offset == 511 && balanced.stride == 511)
        for remainder in [0, 1, 2, 510, 512, 513, 514] {
            let accepted = PrefillTailScheduleCore.canReuseWithoutCopy(
                checkpointOffset: stored.offset, checkpointStride: stored.stride,
                forkIndex: stored.offset + remainder, schedule: fixed
            )
            #expect(accepted == (1 ... 513).contains(remainder))
        }
        #expect(PrefillTailScheduleCore.captureBoundary(promptLength: 514, hasExistingCut: false, schedule: fixed) == nil)
        #expect(PrefillTailScheduleCore.captureBoundary(promptLength: 1_023, hasExistingCut: true, schedule: fixed) == nil)
        let paced = PrefillTailScheduleOptions(strideKind: .fixedStep, hasPacer: true)
        #expect(PrefillTailScheduleCore.captureBoundary(promptLength: 1_023, hasExistingCut: false, schedule: paced) == nil)
    }
}
