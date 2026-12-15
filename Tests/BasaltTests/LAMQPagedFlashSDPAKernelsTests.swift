import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

fileprivate struct LAMQTestCase: Sendable, CustomTestStringConvertible {
    let batch: Int
    let nHeads: Int
    let nKVHeads: Int
    let headDim: Int
    let blockSize: Int
    let seqQ: Int
    let seqLens: [Int]
    let sharedBlocks: Int
    let mode: LAMQPagedKVMode
    let causal: Bool
    let slidingWindow: Int?
    let softcap: Float?
    let forcedSplits: Int?

    var testDescription: String {
        "B=\(batch) Hq=\(nHeads) Hkv=\(nKVHeads) D=\(headDim) blk=\(blockSize) Q=\(seqQ) mode=\(mode) causal=\(causal)"
    }
}

private enum LAMQTestFixture {
    static func makeInputs(
        _ spec: LAMQTestCase,
        qDType: DType,
        seed: UInt64
    ) -> (queries: MLXArray, pool: LAMQPagedKVPool, layout: LAMQPagedBlockLayout, denseK: [MLXArray], denseV: [MLXArray]) {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            let maxBlocks = Swift.max(1, spec.seqLens.map { ($0 + spec.blockSize - 1) / spec.blockSize }.max() ?? 1)
            let sharedCount = Swift.min(spec.sharedBlocks, maxBlocks)
            var table = [Int32](repeating: 0, count: spec.batch * maxBlocks)
            let totalNeeded = sharedCount + spec.batch * maxBlocks
            let permuted = Array((0 ..< totalNeeded).reversed()).map(Int32.init)
            var cursor = 0
            for blk in 0 ..< sharedCount {
                for bi in 0 ..< spec.batch where blk * spec.blockSize < spec.seqLens[bi] {
                    table[bi * maxBlocks + blk] = permuted[blk]
                }
                cursor += 1
            }
            for bi in 0 ..< spec.batch {
                let nBlks = (spec.seqLens[bi] + spec.blockSize - 1) / spec.blockSize
                for blk in sharedCount ..< nBlks {
                    table[bi * maxBlocks + blk] = permuted[cursor]
                    cursor += 1
                }
            }
            let numBlocks = Swift.max(1, totalNeeded)
            let pk = (MLXRandom.normal([numBlocks, spec.blockSize, spec.nKVHeads, spec.headDim]) * 0.25).asType(.float16)
            let pv = (MLXRandom.normal([numBlocks, spec.blockSize, spec.nKVHeads, spec.headDim]) * 0.25).asType(.float16)
            let pool = LAMQPagedKVPool.fromBlockBuffers(keys: pk, values: pv, mode: spec.mode)
            let q = (MLXRandom.normal([spec.batch, spec.nHeads, spec.seqQ, spec.headDim]) * 0.25).asType(qDType)
            let layout = LAMQPagedBlockLayout(
                blockTable: MLXArray(table, [spec.batch, maxBlocks]),
                seqLens: MLXArray(spec.seqLens.map(Int32.init)),
                maxSeqLen: spec.seqLens.max() ?? 0)
            let (dk, dv) = gatherDense(pool: pool, table: table, maxBlocks: maxBlocks, spec: spec, targetDType: qDType)
            return (q, pool, layout, dk, dv)
        }
    }

    static func gatherDense(
        pool: LAMQPagedKVPool,
        table: [Int32],
        maxBlocks: Int,
        spec: LAMQTestCase,
        targetDType: DType
    ) -> ([MLXArray], [MLXArray]) {
        let (deqK, deqV) = pool.dequantizedBlockBuffers()
        var denseK: [MLXArray] = []
        var denseV: [MLXArray] = []
        for bi in 0 ..< spec.batch {
            let len = spec.seqLens[bi]
            if len <= 0 {
                let empty = MLXArray.zeros([1, spec.nKVHeads, 0, spec.headDim], dtype: targetDType)
                denseK.append(empty)
                denseV.append(empty)
                continue
            }
            let nBlks = (len + spec.blockSize - 1) / spec.blockSize
            var kParts: [MLXArray] = []
            var vParts: [MLXArray] = []
            for blk in 0 ..< nBlks {
                let phys = Int(table[bi * maxBlocks + blk])
                let used = Swift.min(spec.blockSize, len - blk * spec.blockSize)
                kParts.append(deqK[phys, 0 ..< used, 0..., 0...].transposed(1, 0, 2).expandedDimensions(axis: 0))
                vParts.append(deqV[phys, 0 ..< used, 0..., 0...].transposed(1, 0, 2).expandedDimensions(axis: 0))
            }
            let fk = (kParts.count == 1 ? kParts[0] : concatenated(kParts, axis: 2)).asType(targetDType)
            let fv = (vParts.count == 1 ? vParts[0] : concatenated(vParts, axis: 2)).asType(targetDType)
            denseK.append(fk)
            denseV.append(fv)
        }
        return (denseK, denseV)
    }

    static func stockSDPA(
        q: MLXArray, k: MLXArray, v: MLXArray, options: LAMQPagedAttentionOptions
    ) -> MLXArray {
        let (seqQ, kvLen) = (q.dim(2), k.dim(2))
        if kvLen == 0 { return MLXArray.zeros(q.shape, dtype: q.dtype) }
        if options.softcap == nil && (options.causal || options.slidingWindow == nil) {
            let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = (options.causal && (seqQ > 1 || options.slidingWindow != nil))
                ? .array(createCausalMask(n: seqQ, offset: Swift.max(0, kvLen - seqQ), windowSize: options.slidingWindow))
                : .none
            return MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: options.scale, mask: maskMode)
        }
        return explicitSDPA(q: q, k: k, v: v, options: options)
    }

    private static func explicitSDPA(
        q: MLXArray, k: MLXArray, v: MLXArray, options: LAMQPagedAttentionOptions
    ) -> MLXArray {
        let (b, nHeads, seqQ, d) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
        let (nKV, kvLen) = (k.dim(1), k.dim(2))
        let qg = q.asType(.float32).reshaped(b, nKV, nHeads / nKV, seqQ, d)
        var scores = matmul(qg, k.asType(.float32).expandedDimensions(axis: 2).swappedAxes(-1, -2)) * options.scale
        if let cap = options.softcap, cap > 0 { scores = cap * MLX.tanh(scores / cap) }
        let qPos = MLXArray(Int32(Swift.max(0, kvLen - seqQ)) ..< Int32(Swift.max(0, kvLen - seqQ) + seqQ)).expandedDimensions(axis: 1)
        let kPos = MLXArray(Int32(0) ..< Int32(kvLen)).expandedDimensions(axis: 0)
        var visible = MLXArray.full([seqQ, kvLen], values: MLXArray(true))
        if options.causal { visible = visible .&& (kPos .<= qPos) }
        if let win = options.slidingWindow { visible = visible .&& ((qPos - kPos) .< Int32(win)) }
        scores = MLX.where(visible.reshaped(1, 1, 1, seqQ, kvLen), scores, MLXArray(-Float.infinity))
        let probs = softmax(scores, axis: -1, precise: true)
        return matmul(probs, v.asType(.float32).expandedDimensions(axis: 2)).reshaped(b, nHeads, seqQ, d).asType(q.dtype)
    }

    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }
}

private final class LAMQTestPagedCache: KVCacheAttentionProtocol {
    private let base = KVCacheSimple()
    private let blockSize: Int
    private let mode: LAMQPagedKVMode

    init(blockSize: Int, mode: LAMQPagedKVMode) {
        self.blockSize = blockSize
        self.mode = mode
    }

    var requiresAttentionThroughCache: Bool { true }
    var offset: Int { base.offset }
    var maxSize: Int? { nil }
    var isTrimmable: Bool { true }

    func innerState() -> [MLXArray] { base.innerState() }

    var state: [MLXArray] {
        get { base.state }
        set { base.state = newValue }
    }

    var metaState: [String] {
        get { base.metaState }
        set { base.metaState = newValue }
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        base.makeMask(n: n, windowSize: windowSize, returnArray: returnArray)
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        base.update(keys: keys, values: values)
    }

    func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let (k, v) = base.update(keys: keys, values: values)
        let (kvLen, nKV, d) = (k.dim(2), k.dim(1), k.dim(3))
        let nBlks = Swift.max(1, (kvLen + blockSize - 1) / blockSize)
        let padLen = nBlks * blockSize - kvLen
        let kPad = padLen > 0 ? concatenated([k, MLXArray.zeros([1, nKV, padLen, d], dtype: k.dtype)], axis: 2) : k
        let vPad = padLen > 0 ? concatenated([v, MLXArray.zeros([1, nKV, padLen, d], dtype: v.dtype)], axis: 2) : v
        let kBlocks = kPad.squeezed(axis: 0).reshaped(nKV, nBlks, blockSize, d).transposed(1, 2, 0, 3)
        let vBlocks = vPad.squeezed(axis: 0).reshaped(nKV, nBlks, blockSize, d).transposed(1, 2, 0, 3)
        let perm = Array((0 ..< nBlks).reversed())
        let kShuffled = kBlocks.take(MLXArray(perm.map(Int32.init)), axis: 0)
        let vShuffled = vBlocks.take(MLXArray(perm.map(Int32.init)), axis: 0)
        let pool = LAMQPagedKVPool.fromBlockBuffers(keys: kShuffled, values: vShuffled, mode: mode)
        let inverseOrder = Array((0 ..< nBlks).reversed()).map(Int32.init)
        let layout = LAMQPagedBlockLayout(
            blockTable: MLXArray(inverseOrder, [1, nBlks]),
            seqLens: MLXArray([Int32(kvLen)]), maxSeqLen: kvLen)
        let isCausal: Bool
        switch mask {
        case .none: isCausal = false
        default: isCausal = true
        }
        let options = LAMQPagedAttentionOptions(scale: scale, causal: isCausal)
        return LAMQPagedFlashSDPAKernels.pagedAttention(queries: queries, pool: pool, layout: layout, options: options)
    }

    @discardableResult
    func trim(_ n: Int) -> Int { base.trim(n) }

    func copy() -> any KVCache { LAMQTestPagedCache(blockSize: blockSize, mode: mode) }
}

@Suite("LAMQPagedFlashSDPAKernels Split-K decode, FlashAttention-2 prefill and TinyModel parity (#1398, #999, #228)", .serialized)
struct LAMQPagedFlashSDPAKernelsTests {
    private static let splitKCases: [LAMQTestCase] = [
        LAMQTestCase(batch: 1, nHeads: 4, nKVHeads: 2, headDim: 16, blockSize: 16, seqQ: 1, seqLens: [23], sharedBlocks: 0, mode: .fp16, causal: true, slidingWindow: nil, softcap: nil, forcedSplits: 1),
        LAMQTestCase(batch: 4, nHeads: 8, nKVHeads: 2, headDim: 64, blockSize: 16, seqQ: 1, seqLens: [19, 67, 130, 195], sharedBlocks: 1, mode: .fp16, causal: true, slidingWindow: nil, softcap: nil, forcedSplits: 4),
        LAMQTestCase(batch: 3, nHeads: 12, nKVHeads: 4, headDim: 128, blockSize: 64, seqQ: 1, seqLens: [130, 260, 325], sharedBlocks: 2, mode: .q8, causal: true, slidingWindow: nil, softcap: nil, forcedSplits: 4),
        LAMQTestCase(batch: 3, nHeads: 6, nKVHeads: 2, headDim: 128, blockSize: 64, seqQ: 4, seqLens: [70, 140, 210], sharedBlocks: 1, mode: .q4, causal: true, slidingWindow: nil, softcap: nil, forcedSplits: 2),
        LAMQTestCase(batch: 2, nHeads: 16, nKVHeads: 2, headDim: 256, blockSize: 32, seqQ: 1, seqLens: [45, 97], sharedBlocks: 1, mode: .q8, causal: true, slidingWindow: 32, softcap: 30.0, forcedSplits: 2),
        LAMQTestCase(batch: 2, nHeads: 4, nKVHeads: 4, headDim: 33, blockSize: 16, seqQ: 3, seqLens: [17, 35], sharedBlocks: 1, mode: .q4, causal: true, slidingWindow: nil, softcap: nil, forcedSplits: 2),
    ]

    private static let flashPrefillCases: [LAMQTestCase] = [
        LAMQTestCase(batch: 1, nHeads: 4, nKVHeads: 2, headDim: 16, blockSize: 16, seqQ: 17, seqLens: [17], sharedBlocks: 0, mode: .fp16, causal: true, slidingWindow: nil, softcap: nil, forcedSplits: nil),
        LAMQTestCase(batch: 1, nHeads: 12, nKVHeads: 4, headDim: 128, blockSize: 64, seqQ: 65, seqLens: [137], sharedBlocks: 0, mode: .fp16, causal: true, slidingWindow: nil, softcap: nil, forcedSplits: nil),
        LAMQTestCase(batch: 3, nHeads: 8, nKVHeads: 2, headDim: 64, blockSize: 32, seqQ: 33, seqLens: [45, 70, 110], sharedBlocks: 1, mode: .q8, causal: true, slidingWindow: 24, softcap: 30.0, forcedSplits: nil),
        LAMQTestCase(batch: 2, nHeads: 6, nKVHeads: 2, headDim: 128, blockSize: 64, seqQ: 40, seqLens: [80, 130], sharedBlocks: 1, mode: .q4, causal: true, slidingWindow: nil, softcap: nil, forcedSplits: nil),
        LAMQTestCase(batch: 2, nHeads: 4, nKVHeads: 1, headDim: 256, blockSize: 32, seqQ: 20, seqLens: [40, 65], sharedBlocks: 1, mode: .fp16, causal: false, slidingWindow: nil, softcap: nil, forcedSplits: nil),
    ]

    @Test("Split-K decode matches CPU reference and stock SDPA across GQA, multi-batch block_table, fp16/q8/q4, softcap and sliding window",
          arguments: splitKCases)
    fileprivate func splitKDecodeParity(spec: LAMQTestCase) {
        let dtypes: [(DType, Float)] = [(.float32, 1e-4), (.float16, 1e-3), (.bfloat16, 5e-3)]
        for (idx, (dtype, tol)) in dtypes.enumerated() {
            let (q, pool, layout, dk, dv) = LAMQTestFixture.makeInputs(spec, qDType: dtype, seed: UInt64(1398 + idx * 19))
            let options = LAMQPagedAttentionOptions(
                scale: 1.0 / Float(spec.headDim).squareRoot(),
                causal: spec.causal, slidingWindow: spec.slidingWindow,
                softcap: spec.softcap, forcedSplits: spec.forcedSplits)
            let got = LAMQPagedFlashSDPAKernels.pagedSplitKDecode(queries: q, pool: pool, layout: layout, options: options)
            let cpu = LAMQPagedFlashSDPAKernels.referencePagedAttention(queries: q, pool: pool, layout: layout, options: options)
            eval(got, cpu)
            let cpuGap = LAMQTestFixture.maxAbsDiff(got, cpu)
            #expect(cpuGap <= tol, "\(spec.testDescription) \(dtype): cpuGap=\(cpuGap) > \(tol)")
            for bi in 0 ..< spec.batch {
                let ref = LAMQTestFixture.stockSDPA(q: q[bi ..< (bi + 1)], k: dk[bi], v: dv[bi], options: options)
                let gap = LAMQTestFixture.maxAbsDiff(got[bi ..< (bi + 1)], ref)
                #expect(gap <= tol, "\(spec.testDescription) \(dtype) row \(bi): sdpaGap=\(gap) > \(tol)")
            }
        }
    }

    @Test("FlashAttention-2 prefill matches CPU reference and stock SDPA across fp16/q8/q4, GQA, causal, sliding window and softcap",
          arguments: flashPrefillCases)
    fileprivate func flashPrefillParity(spec: LAMQTestCase) {
        let dtypes: [(DType, Float)] = [(.float32, 2e-3), (.float16, 2e-3), (.bfloat16, 6e-3)]
        for (idx, (dtype, tol)) in dtypes.enumerated() {
            let (q, pool, layout, dk, dv) = LAMQTestFixture.makeInputs(spec, qDType: dtype, seed: UInt64(999 + idx * 23))
            let options = LAMQPagedAttentionOptions(
                scale: 1.0 / Float(spec.headDim).squareRoot(),
                causal: spec.causal, slidingWindow: spec.slidingWindow, softcap: spec.softcap)
            let got = LAMQPagedFlashSDPAKernels.pagedFlashPrefill(queries: q, pool: pool, layout: layout, options: options)
            let cpu = LAMQPagedFlashSDPAKernels.referencePagedAttention(queries: q, pool: pool, layout: layout, options: options)
            eval(got, cpu)
            let cpuGap = LAMQTestFixture.maxAbsDiff(got, cpu)
            #expect(cpuGap <= tol, "\(spec.testDescription) \(dtype): cpuGap=\(cpuGap) > \(tol)")
            for bi in 0 ..< spec.batch {
                let ref = LAMQTestFixture.stockSDPA(q: q[bi ..< (bi + 1)], k: dk[bi], v: dv[bi], options: options)
                let gap = LAMQTestFixture.maxAbsDiff(got[bi ..< (bi + 1)], ref)
                #expect(gap <= tol, "\(spec.testDescription) \(dtype) row \(bi): sdpaGap=\(gap) > \(tol)")
            }
        }
    }

    @Test("choosePagedSplits scales splits for small batch/long span and keeps short spans at 1")
    func splitHeuristic() {
        #expect(LAMQPagedFlashSDPAKernels.choosePagedSplits(batch: 1, seqQ: 1, nKVHeads: 8, maxSpan: 128) == 1)
        #expect(LAMQPagedFlashSDPAKernels.choosePagedSplits(batch: 1, seqQ: 1, nKVHeads: 8, maxSpan: 255) == 1)
        #expect(LAMQPagedFlashSDPAKernels.choosePagedSplits(batch: 1, seqQ: 1, nKVHeads: 8, maxSpan: 4096) >= 4)
        #expect(LAMQPagedFlashSDPAKernels.choosePagedSplits(batch: 1, seqQ: 1, nKVHeads: 8, maxSpan: 16384) >= 8)
        #expect(LAMQPagedFlashSDPAKernels.choosePagedSplits(batch: 16, seqQ: 1, nKVHeads: 8, maxSpan: 1024) == 1)
    }

    @Test("Small <8-element buffers (DJ-12), empty sequences, NaN propagation and CPU device fallback")
    func adversarialEdgeCases() {
        let smallSpec = LAMQTestCase(
            batch: 1, nHeads: 1, nKVHeads: 1, headDim: 4, blockSize: 1, seqQ: 1,
            seqLens: [1], sharedBlocks: 0, mode: .q4, causal: true, slidingWindow: nil, softcap: nil, forcedSplits: 1)
        let (sq, spool, slayout, _, _) = LAMQTestFixture.makeInputs(smallSpec, qDType: .float32, seed: 7)
        let sGot = LAMQPagedFlashSDPAKernels.pagedSplitKDecode(
            queries: sq, pool: spool, layout: slayout, options: LAMQPagedAttentionOptions(scale: 0.5))
        let sCpu = LAMQPagedFlashSDPAKernels.referencePagedAttention(
            queries: sq, pool: spool, layout: slayout, options: LAMQPagedAttentionOptions(scale: 0.5))
        eval(sGot, sCpu)
        #expect(LAMQTestFixture.maxAbsDiff(sGot, sCpu) <= 1e-4)

        let emptySpec = LAMQTestCase(
            batch: 2, nHeads: 4, nKVHeads: 2, headDim: 32, blockSize: 16, seqQ: 2,
            seqLens: [0, 20], sharedBlocks: 0, mode: .fp16, causal: true, slidingWindow: nil, softcap: nil, forcedSplits: 2)
        let (eq, epool, elayout, _, _) = LAMQTestFixture.makeInputs(emptySpec, qDType: .float32, seed: 42)
        let eOpts = LAMQPagedAttentionOptions(scale: 1.0 / Float(32).squareRoot(), forcedSplits: 2)
        let eOut = LAMQPagedFlashSDPAKernels.pagedSplitKDecode(queries: eq, pool: epool, layout: elayout, options: eOpts)
        eval(eOut)
        #expect(abs(eOut[0]).max().item(Float.self) == 0)
        #expect(isFinite(eOut[1]).all().item(Bool.self))

        let nanQ = MLXArray.full(eq.shape, values: MLXArray(Float.nan))
        let nanSplit = LAMQPagedFlashSDPAKernels.pagedSplitKDecode(queries: nanQ, pool: epool, layout: elayout, options: eOpts)
        let nanFlash = LAMQPagedFlashSDPAKernels.pagedFlashPrefill(queries: nanQ, pool: epool, layout: elayout, options: eOpts)
        eval(nanSplit, nanFlash)
        #expect(abs(nanSplit[0]).max().item(Float.self) == 0 && isNaN(nanSplit[1]).all().item(Bool.self))
        #expect(abs(nanFlash[0]).max().item(Float.self) == 0 && isNaN(nanFlash[1]).all().item(Bool.self))

        Device.withDefaultDevice(.cpu) {
            let cpuSplit = LAMQPagedFlashSDPAKernels.pagedSplitKDecode(queries: eq, pool: epool, layout: elayout, options: eOpts)
            let cpuFlash = LAMQPagedFlashSDPAKernels.pagedFlashPrefill(queries: eq, pool: epool, layout: elayout, options: eOpts)
            let cpuRef = LAMQPagedFlashSDPAKernels.referencePagedAttention(queries: eq, pool: epool, layout: elayout, options: eOpts)
            eval(cpuSplit, cpuFlash, cpuRef)
            #expect(LAMQTestFixture.maxAbsDiff(cpuSplit, cpuRef) <= 1e-6)
            #expect(LAMQTestFixture.maxAbsDiff(cpuFlash, cpuRef) <= 1e-6)
        }
    }

    @Test("TinyModel.make(.qwen3Small) matches stock KVCacheSimple on greedy tokens and logits across prefill and decode (#228)",
          arguments: [LAMQPagedKVMode.fp16, .q8])
    func tinyModelQwen3SmallParity(mode: LAMQPagedKVMode) throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let promptTokens = (0 ..< 36).map { Int32(($0 * 11 + 5) % 240) }
        let stockCaches = try model.newCache(parameters: nil)
        let pagedCaches: [any KVCache] = stockCaches.map { _ in LAMQTestPagedCache(blockSize: 16, mode: mode) }
        let promptInput = LMInput.Text(tokens: MLXArray(promptTokens).reshaped(1, promptTokens.count))
        var stockOut = model(promptInput, cache: stockCaches, state: nil)
        var pagedOut = model(promptInput, cache: pagedCaches, state: nil)
        eval(stockOut.logits, pagedOut.logits)
        let logitTol: Float = mode == .fp16 ? 8e-3 : 1e-1
        let prefillScale = Swift.max(abs(stockOut.logits.asType(.float32)).max().item(Float.self), 1e-6)
        #expect(LAMQTestFixture.maxAbsDiff(pagedOut.logits, stockOut.logits) / prefillScale <= logitTol)
        var nextStock = argMax(stockOut.logits[0, -1]).item(Int.self)
        var nextPaged = argMax(pagedOut.logits[0, -1]).item(Int.self)
        if mode == .fp16 { #expect(nextPaged == nextStock) }
        for _ in 0 ..< 6 {
            let stepInput = LMInput.Text(tokens: MLXArray([Int32(nextStock)]).reshaped(1, 1))
            stockOut = model(stepInput, cache: stockCaches, state: stockOut.state)
            pagedOut = model(stepInput, cache: pagedCaches, state: pagedOut.state)
            eval(stockOut.logits, pagedOut.logits)
            let stepScale = Swift.max(abs(stockOut.logits.asType(.float32)).max().item(Float.self), 1e-6)
            #expect(LAMQTestFixture.maxAbsDiff(pagedOut.logits, stockOut.logits) / stepScale <= logitTol)
            nextStock = argMax(stockOut.logits[0, -1]).item(Int.self)
            nextPaged = argMax(pagedOut.logits[0, -1]).item(Int.self)
            if mode == .fp16 { #expect(nextPaged == nextStock) }
        }
    }
}
