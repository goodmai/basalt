import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("Fermion cache admission, rollback and visibility", .serialized)
struct Inkling2FermionKVContractTests {
    private typealias Budget = Inkling2FermionKVMemoryBudget

    @Test(arguments: [1, 2, 3, 4, 5, 37])
    func contextStraddlesLocalWindow(tokens: Int) {
        let budget = Budget(globalVisits: 1, localVisits: 2, localWindow: 4)
        let bytes = UInt64(5 + 7 + 1152 * tokens + 2 * 2048 * min(4, tokens))
        let exact = budget.maxContextTokens(budgetBytes: bytes, weightBytes: 5, localBits: 8, overheadBytes: 7)
        let short = budget.maxContextTokens(budgetBytes: bytes - 1, weightBytes: 5, localBits: 8, overheadBytes: 7)
        #expect(exact == tokens)
        #expect(short == tokens - 1)
        #expect(budget.fitsWithinBudget(contextTokens: tokens, budgetBytes: bytes, weightBytes: 5, localBits: 8, overheadBytes: 7))
        #expect(!budget.fitsWithinBudget(contextTokens: tokens + 1, budgetBytes: bytes, weightBytes: 5, localBits: 8, overheadBytes: 7))
    }

    @Test
    func localOnlyAtCapacity() {
        let budget = Budget(globalVisits: 0, localVisits: 1, localWindow: 4)
        #expect(budget.maxContextTokens(budgetBytes: 4607, weightBytes: 0) == 3)
        #expect(budget.maxContextTokens(budgetBytes: 4608, weightBytes: 0) == Int.max)
        #expect(budget.kvBytes(contextTokens: Int.max) == 4608)
        let empty = Budget(globalVisits: 0, localVisits: 0)
        #expect(empty.maxContextTokens(budgetBytes: 1, weightBytes: 1) == Int.max)
        #expect(!empty.fitsWithinBudget(contextTokens: 0, budgetBytes: 1, weightBytes: 1, overheadBytes: 1))
        #expect(!empty.fitsWithinBudget(contextTokens: -1))
    }

    @Test
    func saturatedFootprintsDoNotFit() {
        let budget = Budget(globalVisits: .max, localVisits: .max, localWindow: .max, kvHeads: .max, headDim: .max, groupSize: 1)
        #expect(budget.packedCodeBytesPerTokenPerLayer == Int.max)
        #expect(budget.metadataBytesPerTokenPerLayer == Int.max)
        #expect(budget.bytesPerTokenPerLayer == Int.max)
        #expect(budget.fp16BytesPerTokenPerLayer == Int.max)
        #expect(budget.layerBytesPerToken(bits: 4) == UInt64.max)
        #expect(budget.kvBytes(contextTokens: .max) == UInt64.max)
        #expect(budget.totalRAMBytes(contextTokens: .max, weightBytes: .max, overheadBytes: .max) == UInt64.max)
        #expect(budget.maxContextTokens(budgetBytes: .max, weightBytes: 0) == 0)
        #expect(!budget.fitsWithinBudget(contextTokens: 1, budgetBytes: .max, weightBytes: 0))
        #expect(!budget.fitsWithinBudget(contextTokens: 0, budgetBytes: .max, weightBytes: .max, overheadBytes: 1))
        #expect(budget.compressionRatioVsFP16.isFinite)
    }

    private func populatedCache() -> Inkling2Fermion4BitKVCache {
        let cache = Inkling2Fermion4BitKVCache()
        let input = MLXArray((0 ..< 384).map { Float($0) / 32 }).reshaped(1, 1, 6, 64)
        _ = cache.updateQuantized(keys: input, values: input)
        return cache
    }

    @Test
    func rollbackNeverResurrectsStaleRows() throws {
        let cache = populatedCache()
        let saved = cache.metaState
        #expect(cache.trim(3) == 3)
        let visible = cache.metaState
        #expect(visible == ["3", "64", "f32"])
        for bad in [saved, ["201", "64", "f16"], ["2", "128", "f16"], ["2", "64", "other"], ["2"]] {
            cache.metaState = bad
            #expect(cache.metaState == visible)
        }
        let empty = MLXArray.zeros([1, 1, 0, 64], dtype: .float16)
        _ = cache.updateQuantized(keys: empty, values: empty)
        #expect(cache.metaState == visible)
        let (keys, values) = try #require(cache.dequantizedState())
        #expect(keys.dim(2) == 3)
        #expect(values.dim(2) == 3)
        #expect(!cache.isTrimmable(after: Int.max))
        #expect(!cache.isTrimmable(after: -1))
        #expect(cache.isTrimmable(after: Int(Int32.max) - 3))
        cache.metaState = ["2", "64", "f32"]
        #expect(cache.offset == 2)
    }

    @Test
    func masksRespectOffsetAndExplicitArrays() {
        let cache = populatedCache()
        #expect(cache.trim(3) == 3)
        guard case .array(let pair) = cache.makeMask(n: 2, windowSize: 2, returnArray: false),
              case .array(let last) = cache.makeMask(n: 1, windowSize: 2, returnArray: false),
              case .array(let full) = cache.makeMask(n: 2, windowSize: nil, returnArray: true),
              case .causal = cache.makeMask(n: 2, windowSize: 5, returnArray: false),
              case .none = cache.makeMask(n: 1, windowSize: nil, returnArray: false) else {
            Issue.record("Fermion ignored a mask mode or sliding width")
            return
        }
        #expect(pair.shape == [2, 5])
        #expect(pair.asArray(Int32.self) == [0, 0, 1, 1, 0, 0, 0, 0, 1, 1])
        #expect(last.shape == [1, 4])
        #expect(last.asArray(Int32.self) == [0, 0, 1, 1])
        #expect(full.asArray(Int32.self) == [1, 1, 1, 1, 0, 1, 1, 1, 1, 1])
    }
}
