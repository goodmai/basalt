import BasaltCore
import Foundation
import MLX

public enum AffineKVBits: Int, Sendable, Codable, CaseIterable, Equatable {
    case affine4 = 4
    case affine8 = 8

    public var signedMin: Int32 {
        switch self {
        case .affine4: -8
        case .affine8: -128
        }
    }

    public var signedMax: Int32 {
        switch self {
        case .affine4: 7
        case .affine8: 127
        }
    }

    public var codesPerWord: Int {
        switch self {
        case .affine4: 8
        case .affine8: 4
        }
    }

    public var span: Float { Float(signedMax - signedMin) }
}

public struct AffineKVQuantizedBuffer {
    public let packed: MLXArray
    public let scales: MLXArray
    public let biases: MLXArray
    public let bits: AffineKVBits
    public let groupSize: Int
    public let headDim: Int

    public init(
        packed: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        bits: AffineKVBits,
        groupSize: Int,
        headDim: Int
    ) {
        self.packed = packed
        self.scales = scales
        self.biases = biases
        self.bits = bits
        self.groupSize = groupSize
        self.headDim = headDim
    }

    public var tokenCount: Int { packed.dim(2) }
    public var kvHeads: Int { packed.dim(1) }
    public var arrays: [MLXArray] { [packed, scales, biases] }

    public func sliced(_ range: Range<Int>) -> AffineKVQuantizedBuffer {
        AffineKVQuantizedBuffer(
            packed: packed[.ellipsis, range, 0...],
            scales: scales[.ellipsis, range, 0...],
            biases: biases[.ellipsis, range, 0...],
            bits: bits,
            groupSize: groupSize,
            headDim: headDim
        )
    }

    public func appending(_ other: AffineKVQuantizedBuffer) -> AffineKVQuantizedBuffer {
        AffineKVQuantizedBuffer(
            packed: concatenated([packed, other.packed], axis: 2),
            scales: concatenated([scales, other.scales], axis: 2),
            biases: concatenated([biases, other.biases], axis: 2),
            bits: bits,
            groupSize: groupSize,
            headDim: headDim
        )
    }
}

public enum AffineTensorOpsKVMetal {
    public static let maxQueryRows = 24
    public static let maxHeadDim = 512
    public static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]

    public struct AttendInputs {
        public var queries: MLXArray
        public var sinkKeys: MLXArray?
        public var sinkValues: MLXArray?
        public var quantKeys: AffineKVQuantizedBuffer?
        public var quantValues: AffineKVQuantizedBuffer?
        public var tailKeys: MLXArray?
        public var tailValues: MLXArray?
        public var scale: Float
        public var causal: Bool

        public init(
            queries: MLXArray,
            quantKeys: AffineKVQuantizedBuffer? = nil,
            quantValues: AffineKVQuantizedBuffer? = nil,
            scale: Float,
            causal: Bool = false
        ) {
            self.queries = queries
            self.quantKeys = quantKeys
            self.quantValues = quantValues
            self.scale = scale
            self.causal = causal
        }
    }

    public static func resolvedGroupSize(requested: Int, headDim: Int) -> Int {
        let clamped = max(8, requested)
        if headDim.isMultiple(of: clamped) { return clamped }
        for candidate in [128, 64, 32, 16, 8] where headDim.isMultiple(of: candidate) {
            return candidate
        }
        return max(1, headDim)
    }

    public static func quantize(_ tensor: MLXArray, bits: AffineKVBits, groupSize: Int) -> AffineKVQuantizedBuffer {
        let b = tensor.dim(0)
        let h = tensor.dim(1)
        let s = tensor.dim(2)
        let d = tensor.dim(3)
        let effGroup = resolvedGroupSize(requested: groupSize, headDim: d)
        let groups = d / effGroup
        let xF32 = tensor.asType(.float32).reshaped(b, h, s, groups, effGroup)
        let minVal = xF32.min(axis: -1, keepDims: true)
        let maxVal = xF32.max(axis: -1, keepDims: true)
        let f16Max = Float(Float16.greatestFiniteMagnitude)
        let scale = clip((maxVal - minVal) / bits.span, min: Float(1e-6), max: f16Max).asType(.float16).asType(.float32)
        let qMinF = Float(bits.signedMin)
        let qMaxF = Float(bits.signedMax)
        let bias = clip(minVal - MLXArray(qMinF) * scale, min: -f16Max, max: f16Max).asType(.float16).asType(.float32)
        let qSigned = clip(round((xF32 - bias) / scale), min: qMinF, max: qMaxF)
        let qUnsigned = (qSigned - MLXArray(qMinF)).asType(.uint32).reshaped(b, h, s, d)
        let packed = packUnsignedCodes(qUnsigned, bits: bits)
        return AffineKVQuantizedBuffer(
            packed: packed,
            scales: scale.squeezed(axis: -1).asType(.float16),
            biases: bias.squeezed(axis: -1).asType(.float16),
            bits: bits,
            groupSize: effGroup,
            headDim: d
        )
    }

    public static func dequantize(_ buffer: AffineKVQuantizedBuffer, dtype: DType = .float32) -> MLXArray {
        let b = buffer.packed.dim(0)
        let h = buffer.packed.dim(1)
        let s = buffer.packed.dim(2)
        let d = buffer.headDim
        let groups = d / buffer.groupSize
        let codes = unpackUnsignedCodes(buffer.packed, bits: buffer.bits, headDim: d)
        let signed = codes.asType(.float32) + MLXArray(Float(buffer.bits.signedMin))
        let grouped = signed.reshaped(b, h, s, groups, buffer.groupSize)
        let scale = buffer.scales.asType(.float32).expandedDimensions(axis: -1)
        let bias = buffer.biases.asType(.float32).expandedDimensions(axis: -1)
        return (grouped * scale + bias).reshaped(b, h, s, d).asType(dtype)
    }

    public static func attend(_ inputs: AttendInputs) -> MLXArray {
        guard canRunMetal(inputs) else {
            return referenceAttend(inputs)
        }
        return runMetalAttend(inputs)
    }

    public static func referenceAttend(_ inputs: AttendInputs) -> MLXArray {
        let origType = inputs.queries.dtype
        var kParts: [MLXArray] = []
        var vParts: [MLXArray] = []
        if let sk = inputs.sinkKeys, let sv = inputs.sinkValues, sk.dim(2) > 0 {
            kParts.append(sk.asType(origType))
            vParts.append(sv.asType(origType))
        }
        if let qk = inputs.quantKeys, let qv = inputs.quantValues, qk.tokenCount > 0 {
            kParts.append(dequantize(qk, dtype: origType))
            vParts.append(dequantize(qv, dtype: origType))
        }
        if let tk = inputs.tailKeys, let tv = inputs.tailValues, tk.dim(2) > 0 {
            kParts.append(tk.asType(origType))
            vParts.append(tv.asType(origType))
        }
        guard !kParts.isEmpty else {
            return MLXArray.zeros(inputs.queries.shape, dtype: origType)
        }
        let fullK = kParts.count == 1 ? kParts[0] : concatenated(kParts, axis: 2)
        let fullV = vParts.count == 1 ? vParts[0] : concatenated(vParts, axis: 2)
        let qLen = inputs.queries.dim(2)
        let kLen = fullK.dim(2)
        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode
        if inputs.causal, qLen > 1 {
            let offset = max(0, kLen - qLen)
            let qPos = MLXArray(Int32(offset) ..< Int32(offset + qLen)).reshaped(1, 1, qLen, 1)
            let kPos = MLXArray(Int32(0) ..< Int32(kLen)).reshaped(1, 1, 1, kLen)
            maskMode = .array(kPos .<= qPos)
        } else {
            maskMode = .none
        }
        return MLXFast.scaledDotProductAttention(
            queries: inputs.queries,
            keys: fullK,
            values: fullV,
            scale: inputs.scale,
            mask: maskMode
        )
    }
}

extension AffineTensorOpsKVMetal {
    private static func canRunMetal(_ inputs: AttendInputs) -> Bool {
        guard Device.defaultDevice() == .gpu,
              inputs.queries.ndim == 4,
              inputs.queries.dim(0) == 1,
              (1 ... maxQueryRows).contains(inputs.queries.dim(2)),
              supportedDTypes.contains(inputs.queries.dtype),
              let qk = inputs.quantKeys,
              let qv = inputs.quantValues,
              qk.tokenCount > 0,
              qk.bits == qv.bits,
              qk.groupSize == qv.groupSize,
              qk.headDim == qv.headDim
        else { return false }
        let d = inputs.queries.dim(3)
        let hQ = inputs.queries.dim(1)
        let hKV = qk.kvHeads
        return d > 0 && d <= maxHeadDim && d == qk.headDim && d.isMultiple(of: qk.bits.codesPerWord)
            && hKV > 0 && hQ.isMultiple(of: hKV)
    }

    private static func runMetalAttend(_ inputs: AttendInputs) -> MLXArray {
        guard let qk = inputs.quantKeys, let qv = inputs.quantValues else {
            return referenceAttend(inputs)
        }
        let origType = inputs.queries.dtype
        let hQ = inputs.queries.dim(1)
        let qLen = inputs.queries.dim(2)
        let d = inputs.queries.dim(3)
        let hKV = qk.kvHeads
        let sSink = inputs.sinkKeys?.dim(2) ?? 0
        let sQuant = qk.tokenCount
        let sTail = inputs.tailKeys?.dim(2) ?? 0
        let dummyF = MLXArray.zeros([1, hKV, 1, d], dtype: origType)
        let sinkK = (sSink > 0 ? inputs.sinkKeys : nil)?.asType(origType) ?? dummyF
        let sinkV = (sSink > 0 ? inputs.sinkValues : nil)?.asType(origType) ?? dummyF
        let tailK = (sTail > 0 ? inputs.tailKeys : nil)?.asType(origType) ?? dummyF
        let tailV = (sTail > 0 ? inputs.tailValues : nil)?.asType(origType) ?? dummyF
        let meta = MLXArray([
            Int32(hQ), Int32(hKV), Int32(qLen), Int32(d),
            Int32(sSink), Int32(sQuant), Int32(sTail), Int32(inputs.causal ? 1 : 0),
            Int32(qk.groupSize), Int32(qk.packed.dim(3)), Int32(qk.scales.dim(3)), Int32(0),
        ])
        let scaleArr = MLXArray([inputs.scale, 0, 0, 0, 0, 0, 0, 0])
        let chunks = max(1, (d + 31) / 32)
        let outs = affineKVAttendKernel(
            [
                inputs.queries,
                sinkK, sinkV,
                qk.packed, qk.scales.asType(.float32), qk.biases.asType(.float32),
                qv.packed, qv.scales.asType(.float32), qv.biases.asType(.float32),
                tailK, tailV,
                meta, scaleArr,
            ],
            template: [
                ("T", origType),
                ("CHUNKS", chunks),
                ("BITS", qk.bits.rawValue),
            ],
            grid: (32, qLen, hQ),
            threadGroup: (32, 1, 1),
            outputShapes: [[1, hQ, qLen, d]],
            outputDTypes: [origType]
        )
        return outs[0]
    }

    private static func packUnsignedCodes(_ codes: MLXArray, bits: AffineKVBits) -> MLXArray {
        let perWord = bits.codesPerWord
        let b = codes.dim(0)
        let h = codes.dim(1)
        let s = codes.dim(2)
        let d = codes.dim(3)
        let words = d / perWord
        let grouped = codes.reshaped(b, h, s, words, perWord)
        let shifts = MLXArray((0 ..< perWord).map { UInt32($0 * bits.rawValue) }).reshaped(1, 1, 1, 1, perWord)
        return (grouped << shifts).sum(axis: -1).asType(.uint32)
    }

    private static func unpackUnsignedCodes(_ packed: MLXArray, bits: AffineKVBits, headDim: Int) -> MLXArray {
        let perWord = bits.codesPerWord
        let b = packed.dim(0)
        let h = packed.dim(1)
        let s = packed.dim(2)
        let maskVal = UInt32((1 << bits.rawValue) - 1)
        let shifts = MLXArray((0 ..< perWord).map { UInt32($0 * bits.rawValue) }).reshaped(1, 1, 1, 1, perWord)
        let shifted = packed.expandedDimensions(axis: -1) >> shifts
        return (shifted & MLXArray(maskVal)).reshaped(b, h, s, headDim)
    }
}

private let affineKVAttendHeader = """
    #include <metal_math>
    template <int BITS, typename PackPtr, typename ScalePtr, typename BiasPtr>
    static inline float affine_unpack_val(
        const ulong word_base,
        const ulong group_base,
        const int col,
        const int group_size,
        PackPtr packed,
        ScalePtr scales,
        BiasPtr biases
    ) {
        if constexpr (BITS == 4) {
            const uint word = packed[word_base + ulong(col >> 3)];
            const int code = int((word >> ((col & 7) << 2)) & 0xFu) - 8;
            const ulong g = group_base + ulong(col / group_size);
            return fma(float(code), scales[g], biases[g]);
        } else {
            const uint word = packed[word_base + ulong(col >> 2)];
            const int code = int((word >> ((col & 3) << 3)) & 0xFFu) - 128;
            const ulong g = group_base + ulong(col / group_size);
            return fma(float(code), scales[g], biases[g]);
        }
    }
    """

private let affineKVAttendSource = """
    const int HQ = int(meta[0]);
    const int HKV = int(meta[1]);
    const int QLEN = int(meta[2]);
    const int D = int(meta[3]);
    const int S_SINK = int(meta[4]);
    const int S_QUANT = int(meta[5]);
    const int S_TAIL = int(meta[6]);
    const bool CAUSAL = int(meta[7]) != 0;
    const int GROUP_SIZE = int(meta[8]);
    const int WORDS = int(meta[9]);
    const int GROUPS = int(meta[10]);

    const int lane = int(thread_index_in_simdgroup);
    const int q_row = int(threadgroup_position_in_grid.y);
    const int h_q = int(threadgroup_position_in_grid.z);
    if (q_row >= QLEN || h_q >= HQ) { return; }

    const int gqa = HQ / HKV;
    const int h_kv = h_q / gqa;
    const float attn_scale = scale_arr[0];
    const int total_k = S_SINK + S_QUANT + S_TAIL;
    const int max_pos = (CAUSAL && QLEN > 1) ? ((total_k - QLEN) + q_row) : (total_k - 1);

    const ulong q_base = (ulong(h_q) * ulong(QLEN) + ulong(q_row)) * ulong(D);
    float q_reg[CHUNKS];
    float o_acc[CHUNKS];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col = c * 32 + lane;
        q_reg[c] = (col < D) ? float(queries[q_base + ulong(col)]) : 0.0f;
        o_acc[c] = 0.0f;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;

    const ulong sink_head_base = ulong(h_kv) * ulong(max(S_SINK, 1)) * ulong(D);
    for (int t = 0; t < S_SINK; ++t) {
        if (t > max_pos) { break; }
        const ulong off = sink_head_base + ulong(t) * ulong(D);
        float dot_p = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col = c * 32 + lane;
            const float kv = (col < D) ? float(sink_k[off + ulong(col)]) : 0.0f;
            dot_p = fma(q_reg[c], kv, dot_p);
        }
        const float score = simd_sum(dot_p) * attn_scale;
        const bool bad = isnan(score) || isnan(m_run);
        const float m_new = bad ? NAN : max(m_run, score);
        const float alpha = bad ? NAN : ((m_new == -INFINITY) ? 0.0f : ((m_run == m_new) ? 1.0f : ((m_run > -INFINITY) ? exp(m_run - m_new) : 0.0f)));
        const float beta = bad ? NAN : ((m_new == -INFINITY) ? 0.0f : ((score == m_new) ? 1.0f : ((score > -INFINITY) ? exp(score - m_new) : 0.0f)));
        l_run = l_run * alpha + beta;
        m_run = m_new;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col = c * 32 + lane;
            const float vv = (col < D) ? float(sink_v[off + ulong(col)]) : 0.0f;
            o_acc[c] = fma(beta, vv, o_acc[c] * alpha);
        }
    }

    const ulong q_word_head = ulong(h_kv) * ulong(S_QUANT) * ulong(WORDS);
    const ulong q_grp_head = ulong(h_kv) * ulong(S_QUANT) * ulong(GROUPS);
    for (int t = 0; t < S_QUANT; ++t) {
        const int gpos = S_SINK + t;
        if (gpos > max_pos) { break; }
        const ulong w_base = q_word_head + ulong(t) * ulong(WORDS);
        const ulong g_base = q_grp_head + ulong(t) * ulong(GROUPS);
        float dot_p = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col = c * 32 + lane;
            const float kv = (col < D) ? affine_unpack_val<BITS>(w_base, g_base, col, GROUP_SIZE, qk_packed, qk_scales, qk_biases) : 0.0f;
            dot_p = fma(q_reg[c], kv, dot_p);
        }
        const float score = simd_sum(dot_p) * attn_scale;
        const bool bad = isnan(score) || isnan(m_run);
        const float m_new = bad ? NAN : max(m_run, score);
        const float alpha = bad ? NAN : ((m_new == -INFINITY) ? 0.0f : ((m_run == m_new) ? 1.0f : ((m_run > -INFINITY) ? exp(m_run - m_new) : 0.0f)));
        const float beta = bad ? NAN : ((m_new == -INFINITY) ? 0.0f : ((score == m_new) ? 1.0f : ((score > -INFINITY) ? exp(score - m_new) : 0.0f)));
        l_run = l_run * alpha + beta;
        m_run = m_new;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col = c * 32 + lane;
            const float vv = (col < D) ? affine_unpack_val<BITS>(w_base, g_base, col, GROUP_SIZE, qv_packed, qv_scales, qv_biases) : 0.0f;
            o_acc[c] = fma(beta, vv, o_acc[c] * alpha);
        }
    }

    const ulong tail_head_base = ulong(h_kv) * ulong(max(S_TAIL, 1)) * ulong(D);
    for (int t = 0; t < S_TAIL; ++t) {
        const int gpos = S_SINK + S_QUANT + t;
        if (gpos > max_pos) { break; }
        const ulong off = tail_head_base + ulong(t) * ulong(D);
        float dot_p = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col = c * 32 + lane;
            const float kv = (col < D) ? float(tail_k[off + ulong(col)]) : 0.0f;
            dot_p = fma(q_reg[c], kv, dot_p);
        }
        const float score = simd_sum(dot_p) * attn_scale;
        const bool bad = isnan(score) || isnan(m_run);
        const float m_new = bad ? NAN : max(m_run, score);
        const float alpha = bad ? NAN : ((m_new == -INFINITY) ? 0.0f : ((m_run == m_new) ? 1.0f : ((m_run > -INFINITY) ? exp(m_run - m_new) : 0.0f)));
        const float beta = bad ? NAN : ((m_new == -INFINITY) ? 0.0f : ((score == m_new) ? 1.0f : ((score > -INFINITY) ? exp(score - m_new) : 0.0f)));
        l_run = l_run * alpha + beta;
        m_run = m_new;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col = c * 32 + lane;
            const float vv = (col < D) ? float(tail_v[off + ulong(col)]) : 0.0f;
            o_acc[c] = fma(beta, vv, o_acc[c] * alpha);
        }
    }

    const float inv_l = (l_run > 0.0f) ? metal::precise::divide(1.0f, l_run) : 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col = c * 32 + lane;
        if (col < D) {
            out[q_base + ulong(col)] = T(o_acc[c] * inv_l);
        }
    }
    """

private let affineKVAttendKernel = MLXFast.metalKernel(
    name: "basalt_affine_kv_tensorops_attend",
    inputNames: [
        "queries",
        "sink_k", "sink_v",
        "qk_packed", "qk_scales", "qk_biases",
        "qv_packed", "qv_scales", "qv_biases",
        "tail_k", "tail_v",
        "meta", "scale_arr",
    ],
    outputNames: ["out"],
    source: affineKVAttendSource,
    header: affineKVAttendHeader
)
