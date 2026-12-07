import BasaltCore
import Foundation
import MLX

package enum PagedAttentionMetal {
    package static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]
    package static let maxHeadDim = 512

    package struct KVBuffers {
        package var keys: MLXArray
        package var values: MLXArray

        package init(keys: MLXArray, values: MLXArray) {
            self.keys = keys
            self.values = values
        }
    }

    package struct BlockLayout {
        package var blockTable: MLXArray
        package var seqLens: MLXArray
        package var maxSeqLen: Int
        package var blockTokens: Int

        package init(blockTable: MLXArray, seqLens: MLXArray, maxSeqLen: Int, blockTokens: Int) {
            self.blockTable = blockTable
            self.seqLens = seqLens
            self.maxSeqLen = maxSeqLen
            self.blockTokens = blockTokens
        }
    }

    package struct Inputs {
        package var queries: MLXArray
        package var pool: KVBuffers
        package var shared: KVBuffers?
        package var layout: BlockLayout
        package var scale: Float
        package var kEqV: Bool

        package init(
            queries: MLXArray,
            pool: KVBuffers,
            shared: KVBuffers? = nil,
            layout: BlockLayout,
            scale: Float,
            kEqV: Bool = false
        ) {
            self.queries = queries
            self.pool = pool
            self.shared = shared
            self.layout = layout
            self.scale = scale
            self.kEqV = kEqV
        }
    }

    private struct LaunchConfig {
        let batch: Int
        let numHeads: Int
        let numKVHeads: Int
        let headDim: Int
        let vecW: Int
        let chunks: Int
        let gqaGroup: Int
        let fullSimd: Bool
        let hasShared: Bool
        let sharedLen: Int
        let maxBlocks: Int
        let numSplits: Int
        let origType: DType
    }

    package static func supports(_ inputs: Inputs) -> Bool {
        guard Device.defaultDevice() == .gpu,
              inputs.queries.ndim == 4, inputs.queries.dim(2) == 1,
              inputs.pool.keys.ndim == 4, inputs.pool.values.ndim == 4,
              supportedDTypes.contains(inputs.queries.dtype),
              inputs.pool.keys.dtype == inputs.queries.dtype,
              inputs.pool.values.dtype == inputs.queries.dtype
        else { return false }
        return hasValidShapes(inputs) && hasValidShared(inputs)
    }

    private static func hasValidShapes(_ inputs: Inputs) -> Bool {
        let (b, hQ, d) = (inputs.queries.dim(0), inputs.queries.dim(1), inputs.queries.dim(3))
        let hKV = inputs.pool.keys.dim(1)
        return b > 0 && hQ > 0 && hKV > 0 && hQ.isMultiple(of: hKV)
            && d > 0 && d <= maxHeadDim && inputs.layout.blockTokens > 0
            && inputs.pool.keys.dim(2) == inputs.layout.blockTokens
            && inputs.pool.keys.dim(3) == d
            && inputs.pool.values.shape == inputs.pool.keys.shape
            && inputs.layout.blockTable.ndim == 2 && inputs.layout.blockTable.dim(0) == b
            && inputs.layout.seqLens.ndim == 1 && inputs.layout.seqLens.dim(0) == b
    }

    private static func hasValidShared(_ inputs: Inputs) -> Bool {
        guard let shared = inputs.shared else { return true }
        return shared.keys.ndim == 3 && shared.values.ndim == 3
            && shared.keys.dtype == inputs.queries.dtype && shared.values.dtype == inputs.queries.dtype
            && shared.keys.dim(0) == inputs.pool.keys.dim(1) && shared.keys.dim(2) == inputs.queries.dim(3)
            && shared.values.shape == shared.keys.shape
    }

    package static func splitCount(batch: Int, numHeads: Int, maxSeqLen: Int) -> Int {
        guard maxSeqLen > 256 else { return 1 }
        let totalHeads = max(1, batch * numHeads)
        let desired = max(1, (128 + totalHeads - 1) / totalHeads)
        let maxByLen = max(1, (maxSeqLen + 255) / 256)
        let minForLong = maxSeqLen >= 2048 ? 4 : (maxSeqLen >= 1024 ? 2 : 1)
        return min(16, max(minForLong, min(desired, maxByLen)))
    }

    package static func decode(_ inputs: Inputs, forcedSplits: Int? = nil) -> MLXArray {
        let origType = inputs.queries.dtype
        if inputs.queries.dim(0) == 0 || inputs.layout.maxSeqLen <= 0 {
            return MLXArray.zeros(inputs.queries.shape, dtype: origType)
        }
        guard supports(inputs) else {
            let host = cpuDecode(inputs)
            return MLXArray(host, inputs.queries.shape).asType(origType)
        }
        return dispatchMetal(inputs, config: makeConfig(inputs, forcedSplits: forcedSplits))
    }

    private static func makeConfig(_ inputs: Inputs, forcedSplits: Int?) -> LaunchConfig {
        let b = inputs.queries.dim(0)
        let hQ = inputs.queries.dim(1)
        let d = inputs.queries.dim(3)
        let hKV = inputs.pool.keys.dim(1)
        let gqaRatio = hQ / hKV
        let gqaGroup = gqaRatio.isMultiple(of: 4) ? 4 : (gqaRatio.isMultiple(of: 2) ? 2 : 1)
        let vecW = d.isMultiple(of: 128) ? 4 : 1
        let chunks = (d + 32 * vecW - 1) / (32 * vecW)
        let numSplits = max(1, min(16, forcedSplits ?? splitCount(batch: b, numHeads: hQ, maxSeqLen: inputs.layout.maxSeqLen)))
        return LaunchConfig(
            batch: b, numHeads: hQ, numKVHeads: hKV, headDim: d,
            vecW: vecW, chunks: chunks, gqaGroup: gqaGroup,
            fullSimd: d == chunks * 32 * vecW,
            hasShared: inputs.shared != nil,
            sharedLen: inputs.shared?.keys.dim(1) ?? 0,
            maxBlocks: inputs.layout.blockTable.dim(1),
            numSplits: numSplits, origType: inputs.queries.dtype)
    }

    private static func dispatchMetal(_ inputs: Inputs, config c: LaunchConfig) -> MLXArray {
        let qContig = contiguous(inputs.queries).reshaped(c.batch, c.numHeads, c.headDim)
        let pK = contiguous(inputs.pool.keys)
        let pV = inputs.kEqV ? pK : contiguous(inputs.pool.values)
        let sK = inputs.shared.map { contiguous($0.keys) } ?? pK
        let sV = inputs.shared.map { inputs.kEqV ? sK : contiguous($0.values) } ?? pV
        let shapes = MLXArray([
            Int32(c.batch), Int32(c.numHeads), Int32(c.numKVHeads), Int32(c.headDim),
            Int32(inputs.layout.blockTokens), Int32(c.maxBlocks), Int32(c.sharedLen), Int32(c.numSplits),
        ])
        let kernelInputs = [
            qContig, pK, pV, sK, sV,
            contiguous(inputs.layout.blockTable.asType(.int32)),
            contiguous(inputs.layout.seqLens.asType(.int32)),
            MLXArray([inputs.scale]), shapes,
        ]
        let template: [(String, KernelTemplateArg)] = [
            ("T", c.origType), ("VEC_W", c.vecW), ("CHUNKS", c.chunks),
            ("GQA_GROUP", c.gqaGroup), ("FULL_SIMD", c.fullSimd),
            ("HAS_SHARED", c.hasShared), ("K_EQ_V", inputs.kEqV),
        ]
        let numQGroups = (c.numHeads + c.gqaGroup - 1) / c.gqaGroup
        if c.numSplits == 1 {
            let out = pagedDecodeDirectKernel(
                kernelInputs, template: template,
                grid: (32, c.gqaGroup * numQGroups, c.batch),
                threadGroup: (32, c.gqaGroup, 1),
                outputShapes: [[c.batch, c.numHeads, c.headDim]],
                outputDTypes: [c.origType]
            )[0]
            return out.reshaped(c.batch, c.numHeads, 1, c.headDim)
        }
        let partials = pagedDecodeSplitKKernel(
            kernelInputs, template: template,
            grid: (32 * c.numSplits, c.gqaGroup * numQGroups, c.batch),
            threadGroup: (32, c.gqaGroup, 1),
            outputShapes: [[c.batch, c.numHeads, c.numSplits, c.headDim], [c.batch, c.numHeads, c.numSplits], [c.batch, c.numHeads, c.numSplits]],
            outputDTypes: [.float32, .float32, .float32]
        )
        let reduced = pagedDecodeReduceKernel(
            [partials[0], partials[1], partials[2], shapes],
            template: [("T", c.origType), ("VEC_W", c.vecW), ("CHUNKS", c.chunks), ("FULL_SIMD", c.fullSimd)],
            grid: (32, c.numHeads, c.batch), threadGroup: (32, 1, 1),
            outputShapes: [[c.batch, c.numHeads, c.headDim]], outputDTypes: [c.origType]
        )[0]
        return reduced.reshaped(c.batch, c.numHeads, 1, c.headDim)
    }
}

extension PagedAttentionMetal {
    private struct CPUContext {
        let q: [Float]
        let pk: [Float]
        let pv: [Float]
        let sk: [Float]
        let sv: [Float]
        let bt: [Int32]
        let lens: [Int32]
        let hQ: Int
        let hKV: Int
        let d: Int
        let blockTokens: Int
        let maxBlocks: Int
        let sharedLen: Int
        let scale: Float
    }

    package static func cpuDecode(_ inputs: Inputs) -> [Float] {
        let (b, hQ, d) = (inputs.queries.dim(0), inputs.queries.dim(1), inputs.queries.dim(3))
        let hKV = inputs.pool.keys.dim(1)
        guard b > 0, hQ > 0, hKV > 0, d > 0 else { return [] }
        let pk = inputs.pool.keys.asType(.float32).asArray(Float.self)
        let sk = inputs.shared?.keys.asType(.float32).asArray(Float.self) ?? []
        let ctx = CPUContext(
            q: inputs.queries.asType(.float32).asArray(Float.self),
            pk: pk,
            pv: inputs.kEqV ? pk : inputs.pool.values.asType(.float32).asArray(Float.self),
            sk: sk,
            sv: inputs.kEqV ? sk : (inputs.shared?.values.asType(.float32).asArray(Float.self) ?? []),
            bt: inputs.layout.blockTable.asType(.int32).asArray(Int32.self),
            lens: inputs.layout.seqLens.asType(.int32).asArray(Int32.self),
            hQ: hQ, hKV: hKV, d: d,
            blockTokens: inputs.layout.blockTokens,
            maxBlocks: inputs.layout.blockTable.dim(1),
            sharedLen: inputs.shared?.keys.dim(1) ?? 0,
            scale: inputs.scale)
        var out = [Float](repeating: 0, count: b * hQ * d)
        for bi in 0 ..< b {
            guard Int(ctx.lens[bi]) > 0 else { continue }
            for hq in 0 ..< hQ {
                let row = cpuAttendHead(ctx, batch: bi, head: hq)
                let dst = (bi * hQ + hq) * d
                for c in 0 ..< d { out[dst + c] = row[c] }
            }
        }
        return out
    }

    private struct SoftmaxState {
        var m: Float = -.infinity
        var l: Float = 0
        var acc: [Float]
    }

    private static func cpuAttendHead(_ ctx: CPUContext, batch bi: Int, head hq: Int) -> [Float] {
        let seqLen = Int(ctx.lens[bi])
        let hkv = hq / max(1, ctx.hQ / ctx.hKV)
        let qOff = (bi * ctx.hQ + hq) * ctx.d
        var state = SoftmaxState(acc: [Float](repeating: 0, count: ctx.d))
        let numBlocks = (seqLen + ctx.blockTokens - 1) / ctx.blockTokens
        for blk in 0 ..< numBlocks {
            let phys = Int(ctx.bt[bi * ctx.maxBlocks + blk])
            let count = min(ctx.blockTokens, seqLen - blk * ctx.blockTokens)
            let isShared = phys < 0
            let base = isShared
                ? (hkv * ctx.sharedLen + (-phys - 1) * ctx.blockTokens) * ctx.d
                : (phys * ctx.hKV + hkv) * ctx.blockTokens * ctx.d
            cpuAttendBlock(ctx, qOff: qOff, base: base, count: count, isShared: isShared, state: &state)
        }
        let invL: Float = (state.l.isNaN || state.m.isNaN) ? .nan : (state.l > 0 ? 1.0 / state.l : 0)
        return state.acc.map { $0 * invL }
    }

    private static func onlineSoftmaxStep(score: Float, state: inout SoftmaxState) -> (alpha: Float, beta: Float) {
        let mPrev = state.m
        if score.isNaN || mPrev.isNaN {
            state.m = .nan
            state.l = .nan
            return (.nan, .nan)
        }
        let mNew = max(mPrev, score)
        let alpha: Float = mNew == -.infinity ? 0 : (mPrev == mNew ? 1 : (mPrev > -.infinity ? expf(mPrev - mNew) : 0))
        let beta: Float = mNew == -.infinity ? 0 : (score == mNew ? 1 : (score > -.infinity ? expf(score - mNew) : 0))
        state.l = state.l * alpha + beta
        state.m = mNew
        return (alpha, beta)
    }

    private static func cpuAttendBlock(
        _ ctx: CPUContext, qOff: Int, base: Int, count: Int, isShared: Bool, state: inout SoftmaxState
    ) {
        let kSrc = isShared ? ctx.sk : ctx.pk
        let vSrc = isShared ? ctx.sv : ctx.pv
        for t in 0 ..< count {
            let tokBase = base + t * ctx.d
            var dot: Float = 0
            for c in 0 ..< ctx.d { dot += ctx.q[qOff + c] * kSrc[tokBase + c] }
            let (alpha, beta) = onlineSoftmaxStep(score: dot * ctx.scale, state: &state)
            for c in 0 ..< ctx.d { state.acc[c] = state.acc[c] * alpha + beta * vSrc[tokBase + c] }
        }
    }
}

private let pagedAttnHeader = """
    template <typename T, int VEC_W, int CHUNKS, bool FULL_SIMD, bool HAS_SHARED, bool K_EQ_V, typename BTPtr>
    static inline void paged_attn_accumulate(
        const device T* q,
        const device T* pool_k,
        const device T* pool_v,
        const device T* shared_k,
        const device T* shared_v,
        BTPtr block_table,
        const int batch_idx,
        const int h_q,
        const int h_kv,
        const int H_q,
        const int H_kv,
        const int D,
        const int block_tokens,
        const int max_blocks,
        const int shared_len,
        const int t_start,
        const int t_end,
        const float attn_scale,
        const int lane,
        thread float* o_acc,
        thread float& m_run,
        thread float& l_run
    ) {
        const size_t q_base = (size_t(batch_idx) * size_t(H_q) + size_t(h_q)) * size_t(D);
        float q_reg[CHUNKS * VEC_W];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col0 = c * (32 * VEC_W) + lane * VEC_W;
            #pragma unroll
            for (int j = 0; j < VEC_W; ++j) {
                const int col = col0 + j;
                q_reg[c * VEC_W + j] = (FULL_SIMD || col < D) ? float(q[q_base + size_t(col)]) : 0.0f;
                o_acc[c * VEC_W + j] = 0.0f;
            }
        }
        m_run = -INFINITY;
        l_run = 0.0f;
        if (t_start >= t_end) { return; }

        const int first_blk = t_start / block_tokens;
        const int last_blk = (t_end - 1) / block_tokens;
        const size_t bt_row = size_t(batch_idx) * size_t(max_blocks);

        for (int bi = first_blk; bi <= last_blk; ++bi) {
            const int phys = block_table[bt_row + size_t(bi)];
            const int blk_t0 = (bi == first_blk) ? (t_start - bi * block_tokens) : 0;
            const int blk_t1 = (bi == last_blk) ? (t_end - bi * block_tokens) : block_tokens;

            const device T* k_blk;
            const device T* v_blk;
            if (HAS_SHARED && phys < 0) {
                const int shared_blk = (-phys) - 1;
                const size_t s_base = (size_t(h_kv) * size_t(shared_len) + size_t(shared_blk) * size_t(block_tokens)) * size_t(D);
                k_blk = shared_k + s_base;
                v_blk = K_EQ_V ? k_blk : (shared_v + s_base);
            } else {
                const size_t p_base = (size_t(phys) * size_t(H_kv) + size_t(h_kv)) * size_t(block_tokens) * size_t(D);
                k_blk = pool_k + p_base;
                v_blk = K_EQ_V ? k_blk : (pool_v + p_base);
            }

            for (int t = blk_t0; t < blk_t1; ++t) {
                const size_t tok_off = size_t(t) * size_t(D);
                float dot_part = 0.0f;
                float k_tmp[CHUNKS * VEC_W];
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const int col0 = c * (32 * VEC_W) + lane * VEC_W;
                    #pragma unroll
                    for (int j = 0; j < VEC_W; ++j) {
                        const int col = col0 + j;
                        const float kv = (FULL_SIMD || col < D) ? float(k_blk[tok_off + size_t(col)]) : 0.0f;
                        if (K_EQ_V) { k_tmp[c * VEC_W + j] = kv; }
                        dot_part = fma(q_reg[c * VEC_W + j], kv, dot_part);
                    }
                }
                const float score = simd_sum(dot_part) * attn_scale;
                const bool bad = isnan(score) || isnan(m_run);
                const float m_new = bad ? NAN : max(m_run, score);
                const float alpha = bad ? NAN
                    : ((m_new == -INFINITY) ? 0.0f : ((m_run == m_new) ? 1.0f : ((m_run > -INFINITY) ? exp(m_run - m_new) : 0.0f)));
                const float beta = bad ? NAN
                    : ((m_new == -INFINITY) ? 0.0f : ((score == m_new) ? 1.0f : ((score > -INFINITY) ? exp(score - m_new) : 0.0f)));
                l_run = l_run * alpha + beta;
                m_run = m_new;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const int col0 = c * (32 * VEC_W) + lane * VEC_W;
                    #pragma unroll
                    for (int j = 0; j < VEC_W; ++j) {
                        const int col = col0 + j;
                        const float vv = K_EQ_V ? k_tmp[c * VEC_W + j]
                            : ((FULL_SIMD || col < D) ? float(v_blk[tok_off + size_t(col)]) : 0.0f);
                        o_acc[c * VEC_W + j] = fma(beta, vv, o_acc[c * VEC_W + j] * alpha);
                    }
                }
            }
        }
    }
    """

private let pagedDecodeDirectSource = """
    const int B = shapes[0];
    const int H_q = shapes[1];
    const int H_kv = shapes[2];
    const int D = shapes[3];
    const int block_tokens = shapes[4];
    const int max_blocks = shapes[5];
    const int shared_len = shapes[6];
    const int lane = int(thread_position_in_threadgroup.x);
    const int sg = int(thread_position_in_threadgroup.y);
    const int q_group = int(threadgroup_position_in_grid.y);
    const int batch_idx = int(threadgroup_position_in_grid.z);
    const int h_q = q_group * GQA_GROUP + sg;
    if (batch_idx >= B || h_q >= H_q) { return; }
    const int h_kv = h_q / (H_q / H_kv);
    const int seq_len = seq_lens[batch_idx];

    float o_acc[CHUNKS * VEC_W];
    float m_run = -INFINITY;
    float l_run = 0.0f;
    paged_attn_accumulate<T, VEC_W, CHUNKS, FULL_SIMD, HAS_SHARED, K_EQ_V>(
        q, pool_k, pool_v, shared_k, shared_v, block_table,
        batch_idx, h_q, h_kv, H_q, H_kv, D, block_tokens, max_blocks, shared_len,
        0, seq_len, params[0], lane, o_acc, m_run, l_run);

    const float inv_l = (isnan(l_run) || isnan(m_run)) ? NAN : ((l_run > 0.0f) ? (1.0f / l_run) : 0.0f);
    const size_t out_base = (size_t(batch_idx) * size_t(H_q) + size_t(h_q)) * size_t(D);
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col0 = c * (32 * VEC_W) + lane * VEC_W;
        #pragma unroll
        for (int j = 0; j < VEC_W; ++j) {
            const int col = col0 + j;
            if (FULL_SIMD || col < D) {
                out[out_base + size_t(col)] = static_cast<T>(o_acc[c * VEC_W + j] * inv_l);
            }
        }
    }
    """

private let pagedDecodeSplitKSource = """
    const int B = shapes[0];
    const int H_q = shapes[1];
    const int H_kv = shapes[2];
    const int D = shapes[3];
    const int block_tokens = shapes[4];
    const int max_blocks = shapes[5];
    const int shared_len = shapes[6];
    const int num_splits = shapes[7];
    const int lane = int(thread_position_in_threadgroup.x);
    const int sg = int(thread_position_in_threadgroup.y);
    const int split_idx = int(threadgroup_position_in_grid.x);
    const int q_group = int(threadgroup_position_in_grid.y);
    const int batch_idx = int(threadgroup_position_in_grid.z);
    const int h_q = q_group * GQA_GROUP + sg;
    if (batch_idx >= B || h_q >= H_q || split_idx >= num_splits) { return; }
    const int h_kv = h_q / (H_q / H_kv);
    const int seq_len = seq_lens[batch_idx];
    const int tokens_per_split = (seq_len + num_splits - 1) / num_splits;
    const int t_start = split_idx * tokens_per_split;
    const int t_end = min(seq_len, t_start + tokens_per_split);

    float o_acc[CHUNKS * VEC_W];
    float m_run = -INFINITY;
    float l_run = 0.0f;
    paged_attn_accumulate<T, VEC_W, CHUNKS, FULL_SIMD, HAS_SHARED, K_EQ_V>(
        q, pool_k, pool_v, shared_k, shared_v, block_table,
        batch_idx, h_q, h_kv, H_q, H_kv, D, block_tokens, max_blocks, shared_len,
        t_start, t_end, params[0], lane, o_acc, m_run, l_run);

    const size_t split_base = (size_t(batch_idx) * size_t(H_q) + size_t(h_q)) * size_t(num_splits) + size_t(split_idx);
    const size_t out_base = split_base * size_t(D);
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col0 = c * (32 * VEC_W) + lane * VEC_W;
        #pragma unroll
        for (int j = 0; j < VEC_W; ++j) {
            const int col = col0 + j;
            if (FULL_SIMD || col < D) {
                p_out[out_base + size_t(col)] = o_acc[c * VEC_W + j];
            }
        }
    }
    if (lane == 0) {
        p_m[split_base] = m_run;
        p_l[split_base] = l_run;
    }
    """

private let pagedDecodeReduceSource = """
    const int B = shapes[0];
    const int H_q = shapes[1];
    const int D = shapes[3];
    const int num_splits = shapes[7];
    const int lane = int(thread_position_in_threadgroup.x);
    const int h_q = int(threadgroup_position_in_grid.y);
    const int batch_idx = int(threadgroup_position_in_grid.z);
    if (batch_idx >= B || h_q >= H_q) { return; }

    const size_t head_base = (size_t(batch_idx) * size_t(H_q) + size_t(h_q)) * size_t(num_splits);
    float m_global = -INFINITY;
    bool bad = false;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = p_m[head_base + size_t(s)];
        const float ls = p_l[head_base + size_t(s)];
        if (isnan(ms) || isnan(ls)) {
            bad = true;
        } else if (ls > 0.0f) {
            m_global = max(m_global, ms);
        }
    }

    float l_global = 0.0f;
    float o_acc[CHUNKS * VEC_W];
    #pragma unroll
    for (int idx = 0; idx < CHUNKS * VEC_W; ++idx) { o_acc[idx] = 0.0f; }

    if (!bad && m_global > -INFINITY) {
        for (int s = 0; s < num_splits; ++s) {
            const float ls = p_l[head_base + size_t(s)];
            if (ls <= 0.0f) { continue; }
            const float ms = p_m[head_base + size_t(s)];
            const float w = (ms == m_global) ? 1.0f : ((ms > -INFINITY) ? exp(ms - m_global) : 0.0f);
            l_global += ls * w;
            const size_t src_base = (head_base + size_t(s)) * size_t(D);
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int col0 = c * (32 * VEC_W) + lane * VEC_W;
                #pragma unroll
                for (int j = 0; j < VEC_W; ++j) {
                    const int col = col0 + j;
                    if (FULL_SIMD || col < D) {
                        o_acc[c * VEC_W + j] = fma(w, p_out[src_base + size_t(col)], o_acc[c * VEC_W + j]);
                    }
                }
            }
        }
    }

    const float inv_l = bad ? NAN : ((l_global > 0.0f) ? (1.0f / l_global) : 0.0f);
    const size_t out_base = (size_t(batch_idx) * size_t(H_q) + size_t(h_q)) * size_t(D);
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col0 = c * (32 * VEC_W) + lane * VEC_W;
        #pragma unroll
        for (int j = 0; j < VEC_W; ++j) {
            const int col = col0 + j;
            if (FULL_SIMD || col < D) {
                out[out_base + size_t(col)] = static_cast<T>(o_acc[c * VEC_W + j] * inv_l);
            }
        }
    }
    """

private let pagedDecodeDirectKernel = MLXFast.metalKernel(
    name: "paged_attn_decode_direct",
    inputNames: ["q", "pool_k", "pool_v", "shared_k", "shared_v", "block_table", "seq_lens", "params", "shapes"],
    outputNames: ["out"],
    source: pagedDecodeDirectSource,
    header: pagedAttnHeader
)

private let pagedDecodeSplitKKernel = MLXFast.metalKernel(
    name: "paged_attn_decode_splitk",
    inputNames: ["q", "pool_k", "pool_v", "shared_k", "shared_v", "block_table", "seq_lens", "params", "shapes"],
    outputNames: ["p_out", "p_m", "p_l"],
    source: pagedDecodeSplitKSource,
    header: pagedAttnHeader
)

private let pagedDecodeReduceKernel = MLXFast.metalKernel(
    name: "paged_attn_decode_reduce",
    inputNames: ["p_out", "p_m", "p_l", "shapes"],
    outputNames: ["out"],
    source: pagedDecodeReduceSource
)
