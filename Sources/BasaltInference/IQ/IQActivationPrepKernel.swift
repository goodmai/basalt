import BasaltCore
import Foundation
import MLX

public struct IQPreparedActivations {
    public let xp: MLXArray
    public let s16: MLXArray
    public let tokens: Int
    public let columns: Int
    public let originalDType: DType

    public init(xp: MLXArray, s16: MLXArray, tokens: Int, columns: Int, originalDType: DType) {
        self.xp = xp
        self.s16 = s16
        self.tokens = tokens
        self.columns = columns
        self.originalDType = originalDType
    }

    public func plane(for type: GGMLType) -> MLXArray {
        xp[IQActivationPrepKernel.planeIndex(for: type)]
    }
}

public enum IQActivationPrepKernel {
    public static func planeIndex(for type: GGMLType) -> Int {
        switch type {
        case .q2_0: 1
        case .q4K, .q5K: 2
        case .q2K, .q3K, .q6K: 3
        default: 0
        }
    }

    private static let xprepKernel = MLXFast.metalKernel(
        name: "basalt_iq_xprep",
        inputNames: ["x", "dims"],
        outputNames: ["xp", "s16"],
        source: IQActivationPrepMSL.xprepSource,
        header: IQActivationPrepMSL.header
    )

    private static let swigluPrepKernel = MLXFast.metalKernel(
        name: "basalt_iq_swiglu_prep",
        inputNames: ["gate", "up", "dims"],
        outputNames: ["xp", "s16"],
        source: IQActivationPrepMSL.swigluPrepSource,
        header: IQActivationPrepMSL.header
    )

    public static func prepare(_ x: MLXArray, useMetal: Bool = true) -> IQPreparedActivations {
        let cols = x.ndim > 0 ? x.dim(-1) : 0
        let tokens = cols > 0 ? x.size / cols : 0
        guard tokens > 0, cols > 0, cols.isMultiple(of: 16) else {
            return IQPreparedActivations(
                xp: MLXArray.zeros([4, max(0, tokens), max(0, cols)], dtype: .float32),
                s16: MLXArray.zeros([max(0, tokens), max(0, cols / 16)], dtype: .float32),
                tokens: tokens, columns: cols, originalDType: x.dtype
            )
        }
        guard useMetal, Device.defaultDevice() == .gpu, x.dtype != .float64 else {
            return referencePrepare(x, tokens: tokens, columns: cols)
        }
        let per = cols / 16
        let total = tokens * per
        let dims = MLXArray([UInt32(cols), UInt32(tokens), UInt32(per), 0, 0, 0, 0, 0])
        let tg = min(256, max(1, total))
        let groups = (total + tg - 1) / tg
        let out = xprepKernel(
            [contiguous(x).reshaped(tokens, cols), dims],
            grid: (groups * tg, 1, 1), threadGroup: (tg, 1, 1),
            outputShapes: [[4, tokens, cols], [tokens, per]],
            outputDTypes: [.float32, .float32]
        )
        return IQPreparedActivations(xp: out[0], s16: out[1], tokens: tokens, columns: cols, originalDType: x.dtype)
    }

    public static func swigluPrepare(gate: MLXArray, up: MLXArray, useMetal: Bool = true) -> IQPreparedActivations {
        let cols = gate.ndim > 0 ? gate.dim(-1) : 0
        let tokens = cols > 0 ? gate.size / cols : 0
        guard tokens > 0, cols > 0, cols.isMultiple(of: 16), gate.shape == up.shape else {
            return prepare(gate, useMetal: useMetal)
        }
        guard useMetal, Device.defaultDevice() == .gpu, gate.dtype != .float64, up.dtype != .float64 else {
            let g = gate.asType(.float32)
            let act = (g / (Float(1.0) + exp(-g))) * up.asType(.float32)
            return referencePrepare(act, tokens: tokens, columns: cols, originalDType: gate.dtype)
        }
        let per = cols / 16
        let dims = MLXArray([UInt32(cols), UInt32(tokens), UInt32(per), 0, 0, 0, 0, 0])
        let out = swigluPrepKernel(
            [contiguous(gate).reshaped(tokens, cols), contiguous(up).reshaped(tokens, cols), dims],
            grid: (per * 16, tokens, 1), threadGroup: (16, 1, 1),
            outputShapes: [[4, tokens, cols], [tokens, per]],
            outputDTypes: [.float32, .float32]
        )
        return IQPreparedActivations(xp: out[0], s16: out[1], tokens: tokens, columns: cols, originalDType: gate.dtype)
    }

    public static func referencePrepare(
        _ x: MLXArray, tokens: Int? = nil, columns: Int? = nil, originalDType: DType? = nil
    ) -> IQPreparedActivations {
        let cols = columns ?? (x.ndim > 0 ? x.dim(-1) : 0)
        let toks = tokens ?? (cols > 0 ? x.size / cols : 0)
        let dtype = originalDType ?? x.dtype
        guard toks > 0, cols > 0, cols.isMultiple(of: 16) else {
            return IQPreparedActivations(
                xp: MLXArray.zeros([4, max(0, toks), max(0, cols)], dtype: .float32),
                s16: MLXArray.zeros([max(0, toks), max(0, cols / 16)], dtype: .float32),
                tokens: toks, columns: cols, originalDType: dtype
            )
        }
        let raw = x.asType(.float32).reshaped(toks, cols)
        let p1 = (raw.reshaped(toks, cols / 8, 8) * MLXArray((0 ..< 8).map { Foundation.pow(Float(4), -Float($0)) }).reshaped(1, 1, 8)).reshaped(toks, cols)
        let p2 = (raw.reshaped(toks, cols / 4, 4) * MLXArray((0 ..< 4).map { Foundation.pow(Float(2), -Float(8 * $0)) }).reshaped(1, 1, 4)).reshaped(toks, cols)
        let p3 = (raw.reshaped(toks, cols / 2, 2) * MLXArray([Float(1.0), Foundation.pow(Float(2), -8.0)]).reshaped(1, 1, 2)).reshaped(toks, cols)
        let xp = stacked([raw, p1, p2, p3], axis: 0)
        let s16 = sum(raw.reshaped(toks, cols / 16, 16), axis: -1)
        return IQPreparedActivations(xp: xp, s16: s16, tokens: toks, columns: cols, originalDType: dtype)
    }
}

private enum IQActivationPrepMSL {
    static let header = """
        #include <metal_math>
        template <typename P> inline float iqp_load_f(P ptr, ulong idx) { return float(ptr[idx]); }
        template <typename P> inline uint iqp_load_u(P ptr, ulong idx) { return uint(ptr[idx]); }
        """

    static let xprepSource = """
        const uint n = iqp_load_u(dims, 0ul);
        const uint n_tok = iqp_load_u(dims, 1ul);
        const uint per = iqp_load_u(dims, 2ul);
        const uint gid = thread_position_in_grid.x;
        if (gid >= per * n_tok) { return; }
        const uint t = gid / per, i = gid % per;
        const ulong base = ulong(t) * ulong(n) + ulong(16u * i);
        const ulong plane = ulong(n_tok) * ulong(n);
        float s0 = 0.0f, s1 = 0.0f;
        const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f, 0.00006103515625f};
        const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
        for (uint j = 0u; j < 16u; ++j) {
            const float v = iqp_load_f(x, base + ulong(j));
            if ((j & 1u) == 0u) { s0 += v; } else { s1 += v; }
            xp[base + ulong(j)] = v;
            xp[plane + base + ulong(j)] = v * q2s[j & 7u];
            xp[2ul * plane + base + ulong(j)] = v * p4s[j & 3u];
            xp[3ul * plane + base + ulong(j)] = ((j & 1u) != 0u) ? (v * 0.00390625f) : v;
        }
        s16[ulong(t) * ulong(per) + ulong(i)] = s0 + s1;
        """

    static let swigluPrepSource = """
        const uint n = iqp_load_u(dims, 0ul);
        const uint n_tok = iqp_load_u(dims, 1ul);
        const uint per = iqp_load_u(dims, 2ul);
        const uint t = threadgroup_position_in_grid.y;
        const uint bx = threadgroup_position_in_grid.x;
        const uint j = thread_index_in_threadgroup;
        if (t >= n_tok || bx >= per) { return; }
        const ulong d = ulong(bx) * 16ul + ulong(j);
        const ulong off = ulong(t) * ulong(n) + d;
        const ulong plane = ulong(n_tok) * ulong(n);
        const float gv = iqp_load_f(gate, off);
        const float h = (gv / (1.0f + exp(-gv))) * iqp_load_f(up, off);
        const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f, 0.00006103515625f};
        const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
        xp[off] = h;
        xp[plane + off] = h * q2s[j & 7u];
        xp[2ul * plane + off] = h * p4s[j & 3u];
        xp[3ul * plane + off] = ((j & 1u) != 0u) ? (h * 0.00390625f) : h;
        threadgroup float v_tg[16];
        v_tg[j] = h;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j == 0u) {
            float s0 = 0.0f, s1 = 0.0f;
            for (uint k = 0u; k < 16u; k += 2u) { s0 += v_tg[k]; s1 += v_tg[k + 1u]; }
            s16[ulong(t) * ulong(per) + ulong(bx)] = s0 + s1;
        }
        """
}
