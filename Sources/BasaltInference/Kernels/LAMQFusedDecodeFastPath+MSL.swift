import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public enum LAMQFusedMatrixKind: String, Sendable, Hashable, CaseIterable {
    case dense
    case affine
    case lloydMax
}

public struct LAMQFusedStageOutput {
    public let hidden: MLXArray?
    public let outputs: [MLXArray]
}

public struct LAMQFusedLayerCarry {
    public let hidden: MLXArray
    public let pleOutput: MLXArray
}

public struct LAMQFusedLayerContext {
    public let mask: MLXFast.ScaledDotProductAttentionMaskMode?
    public let cache: KVCache?
    public let perLayerInput: MLXArray?
    public let sharedKV: Gemma4SharedKVState?
    public let positionOffset: RoPEOffset?
}

public struct LAMQFusedLayerOutput {
    public let hidden: MLXArray?
    public let carry: LAMQFusedLayerCarry?
    public let kvState: Gemma4SharedKVState
    public let positionOffset: RoPEOffset?
}

public enum LAMQFusedStageMode: Sendable, Hashable {
    case plain
    case norm
    case resid(secondNorm: Bool, hasScale: Bool)
    case geglu

    public var hasSecondNorm: Bool {
        if case .resid(let secondNorm, _) = self { return secondNorm }
        return false
    }

    public var hasScale: Bool {
        if case .resid(_, let hasScale) = self { return hasScale }
        return false
    }

    public var emitsHidden: Bool {
        if case .resid = self { return true }
        return false
    }
}

public enum LAMQStageKind: String, Sendable, Hashable, CaseIterable {
    case qkv, oProj, gateUp, down, pleGate, pleProj
}

public struct LAMQStagePlanItem: Sendable, Equatable {
    public let kind: LAMQStageKind
    public let mode: LAMQFusedStageMode
    public let matrixNames: [String]
    public let usesRotation: Bool
    public let usesStride33SRAM: Bool
    public let uses64BitOffsets: Bool
    public let usesTemplatedConstantLoads: Bool
}

public struct LAMQLayerDecodePlan: Sendable, Equatable {
    public let layerIndex: Int
    public let hasKV: Bool
    public let hasPLE: Bool
    public let fusesPrecedingTail: Bool
    public let stages: [LAMQStagePlanItem]
    public let launchCount: Int

    public var linearStageCount: Int { stages.count }
    public var isWithinLaunchBudget: Bool { hasPLE ? launchCount <= 6 : launchCount <= 5 }
}

public enum LAMQDecodeStagePlanner {
    public static func planLayer(
        layerIndex: Int,
        hasKV: Bool,
        hasPLE: Bool,
        fusesPrecedingTail: Bool,
        usesRotation: Bool = true
    ) -> LAMQLayerDecodePlan {
        let qkvMode: LAMQFusedStageMode = fusesPrecedingTail ? .resid(secondNorm: true, hasScale: hasPLE) : .norm
        let qkvNames = hasKV ? ["q_proj", "k_proj", "v_proj"] : ["q_proj"]
        var stages: [LAMQStagePlanItem] = [
            makeItem(.qkv, mode: qkvMode, names: qkvNames, usesRotation: usesRotation),
            makeItem(.oProj, mode: .plain, names: ["o_proj"], usesRotation: usesRotation),
            makeItem(.gateUp, mode: .resid(secondNorm: true, hasScale: false), names: ["gate_proj", "up_proj"], usesRotation: usesRotation),
            makeItem(.down, mode: .geglu, names: ["down_proj"], usesRotation: usesRotation),
        ]
        if hasPLE {
            stages.append(makeItem(.pleGate, mode: .resid(secondNorm: false, hasScale: false), names: ["per_layer_input_gate"], usesRotation: usesRotation))
            stages.append(makeItem(.pleProj, mode: .geglu, names: ["per_layer_projection"], usesRotation: false))
        }
        return LAMQLayerDecodePlan(
            layerIndex: layerIndex, hasKV: hasKV, hasPLE: hasPLE,
            fusesPrecedingTail: fusesPrecedingTail, stages: stages,
            launchCount: hasPLE ? stages.count : (stages.count + 1)
        )
    }

    public static func planStack(
        kvOwningLayers: [Bool], hasPLE: Bool, usesRotation: Bool = true
    ) -> [LAMQLayerDecodePlan] {
        kvOwningLayers.enumerated().map { idx, hasKV in
            planLayer(layerIndex: idx, hasKV: hasKV, hasPLE: hasPLE, fusesPrecedingTail: idx > 0, usesRotation: usesRotation)
        }
    }

    private static func makeItem(
        _ kind: LAMQStageKind, mode: LAMQFusedStageMode, names: [String], usesRotation: Bool
    ) -> LAMQStagePlanItem {
        LAMQStagePlanItem(
            kind: kind, mode: mode, matrixNames: names, usesRotation: usesRotation,
            usesStride33SRAM: true, uses64BitOffsets: true, usesTemplatedConstantLoads: true
        )
    }
}

package struct LAMQStageKernelSpec: Hashable, Sendable {
    package let mode: LAMQFusedStageMode
    package let kinds: [LAMQFusedMatrixKind]
    package let rotate: Bool
    package let eps: Float
}

struct LAMQFusedRotationLayout {
    let r: Int
    let c: Int
    let maxJ: Int
    let pmFlat: [Float]

    static func build(for dimension: Int) -> LAMQFusedRotationLayout? {
        guard dimension >= 32, dimension.isMultiple(of: 32),
              let fact = SylvesterPaleyRHTCore.factorize(dimension)
        else { return nil }
        let a = fact.isPowerOfTwo ? dimension : (1 << fact.sylvesterOrder)
        let p = fact.isPowerOfTwo ? 1 : fact.bDim
        let pf = fact.isPowerOfTwo ? [Float(1.0)] : fact.bMatrix
        guard a >= 32, a * p == dimension else { return nil }
        var bestCost = (penalized: true, c: Int.max)
        var best = (r: 1, c: p, maxJ: 1, a2: 1)
        var a2 = 1
        while a / a2 >= 32 {
            let cVal = p * a2
            let rVal = (a / a2) / 32
            let maxJ = (cVal + LAMQFusedDecodeMSL.rowsPerTG - 1) / LAMQFusedDecodeMSL.rowsPerTG
            let penalized = (cVal < LAMQFusedDecodeMSL.rowsPerTG) || (rVal * maxJ > 48)
            let better = (penalized == bestCost.penalized) ? (cVal < bestCost.c) : (!penalized && bestCost.penalized)
            if bestCost.c == Int.max || better {
                bestCost = (penalized, cVal)
                best = (rVal, cVal, maxJ, a2)
            }
            a2 *= 2
        }
        guard best.r * 32 * best.c == dimension else { return nil }
        let syl = best.a2 > 1 ? sylvesterMatrix(orderSize: best.a2) : [Float(1.0)]
        return LAMQFusedRotationLayout(r: best.r, c: best.c, maxJ: best.maxJ, pmFlat: kronecker(syl, sizeA: best.a2, pf, sizeB: p))
    }

    private static func sylvesterMatrix(orderSize: Int) -> [Float] {
        var size = 1
        var vals: [Float] = [1.0]
        while size < orderSize {
            let next = size * 2
            var out = [Float](repeating: 0, count: next * next)
            for row in 0 ..< size {
                for col in 0 ..< size {
                    let v = vals[row * size + col]
                    out[row * next + col] = v
                    out[row * next + col + size] = v
                    out[(row + size) * next + col] = v
                    out[(row + size) * next + col + size] = -v
                }
            }
            vals = out
            size = next
        }
        return vals
    }

    private static func kronecker(_ a: [Float], sizeA: Int, _ b: [Float], sizeB: Int) -> [Float] {
        let total = sizeA * sizeB
        var out = [Float](repeating: 0, count: total * total)
        for r1 in 0 ..< sizeA {
            for c1 in 0 ..< sizeA {
                let av = a[r1 * sizeA + c1]
                for r2 in 0 ..< sizeB {
                    for c2 in 0 ..< sizeB {
                        out[(r1 * sizeB + r2) * total + (c1 * sizeB + c2)] = av * b[r2 * sizeB + c2]
                    }
                }
            }
        }
        return out
    }
}

enum LAMQFusedDecodeMSL {
    static let strideXP = 33
    static let rowsPerTG = 8
    static let maxSRAMBytes = 30_720

    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        inline float lamq_bf(float v) { return float(bfloat16_t(v)); }

        inline float lamq_gelu_bf16(float g) {
            const float g3 = lamq_bf(g * g * g);
            const float inner = lamq_bf(g + lamq_bf(0.044677734375f * g3));
            const float th = lamq_bf(metal::precise::tanh(lamq_bf(0.796875f * inner)));
            return lamq_bf(lamq_bf(0.5f * g) * lamq_bf(1.0f + th));
        }

        template <typename P>
        inline float lamq_load_f(P ptr, ulong idx) { return float(ptr[idx]); }

        template <typename P>
        inline uint lamq_load_u32(P ptr, ulong idx) { return uint(ptr[idx]); }

        template <uint ROWS, uint N, typename BUF, uint XP, typename PW, typename PY>
        inline void lamq_dense_rows(PW weights, uint m, const threadgroup BUF* xs, PY y, uint tg, uint ntg, uint simd, uint lane) {
            for (uint rb = tg; rb * ROWS < m; rb += ntg) {
                const uint row = rb * ROWS + simd;
                const bool live = row < m;
                const ulong rowBase = ulong(live ? row : 0u) * ulong(N);
                float acc = 0.0f;
                if (live) {
                    for (uint i = lane; i < N; i += 32u) {
                        acc = fma(lamq_load_f(weights, rowBase + ulong(i)), float(xs[i + (XP - 32u) * (i >> 5u)]), acc);
                    }
                }
                acc = simd_sum(acc);
                if (live && lane == 0u) { y[row] = bfloat16_t(acc); }
            }
        }

        template <uint BITS, uint GS, uint LPR, uint ROWS, uint N, typename BUF, uint XP, typename PC, typename PS, typename PB, typename PY>
        inline void lamq_affine_rows(PC codes, uint wpr, uint m, PS scales, PB biases, const threadgroup BUF* xs, PY y, uint tg, uint ntg, uint simd, uint lane) {
            const uint sub = lane / LPR, sl = lane % LPR;
            constexpr uint MASK = (1u << BITS) - 1u, RPT = ROWS * (32u / LPR), NG = N / 32u, NQG = N / GS;
            for (uint rb = tg; rb * RPT < m; rb += ntg) {
                const uint row = (rb * ROWS + simd) * (32u / LPR) + sub;
                const bool live = row < m;
                const ulong rowBase = ulong(live ? row : 0u) * ulong(wpr), scaleBase = ulong(live ? row : 0u) * ulong(NQG);
                const uint ngroups = live ? NG : 0u;
                float acc = 0.0f;
                for (uint g = sl; g < ngroups; g += LPR) {
                    uint w[BITS + 1];
                    #pragma unroll
                    for (uint i = 0u; i < BITS; i++) { w[i] = lamq_load_u32(codes, rowBase + ulong(g * BITS + i)); }
                    w[BITS] = 0u;
                    const uint qg = (g * 32u) / GS;
                    const float sc = lamq_load_f(scales, scaleBase + ulong(qg)), bi = lamq_load_f(biases, scaleBase + ulong(qg));
                    const threadgroup BUF* xg = xs + g * XP;
                    float dot = 0.0f, xsum = 0.0f;
                    #pragma unroll
                    for (uint k = 0u; k < 32u; k++) {
                        const uint bit = k * BITS, wi = bit >> 5u, off = bit & 31u;
                        uint c = w[wi] >> off;
                        if (off + BITS > 32u) { c |= w[wi + 1u] << (32u - off); }
                        const float xv = float(xg[k]);
                        dot = fma(float(c & MASK), xv, dot);
                        xsum += xv;
                    }
                    acc += fma(dot, sc, xsum * bi);
                }
                for (uint d = LPR / 2u; d > 0u; d /= 2u) { acc += simd_shuffle_xor(acc, ushort(d)); }
                if (live && sl == 0u) { y[row] = bfloat16_t(acc); }
            }
        }

        template <uint BITS, uint LPR, uint ROWS, uint N, typename BUF, uint XP, typename PC, typename PS, typename PY>
        inline void lamq_lm_rows(PC codes, uint wpr, uint m, PS scales, const threadgroup BUF* xs, const threadgroup float* lv, PY y, uint tg, uint ntg, uint simd, uint lane, float norm) {
            const uint sub = lane / LPR, sl = lane % LPR;
            constexpr uint MASK = (1u << BITS) - 1u, RPT = ROWS * (32u / LPR), NG = N / 32u;
            for (uint rb = tg; rb * RPT < m; rb += ntg) {
                const uint row = (rb * ROWS + simd) * (32u / LPR) + sub;
                const bool live = row < m;
                const ulong rowBase = ulong(live ? row : 0u) * ulong(wpr);
                const uint ngroups = live ? NG : 0u;
                float acc = 0.0f;
                uint nx[BITS];
                #pragma unroll
                for (uint i = 0u; i < BITS; i++) { nx[i] = (sl < ngroups) ? lamq_load_u32(codes, rowBase + ulong(sl * BITS + i)) : 0u; }
                for (uint g = sl; g < ngroups; g += LPR) {
                    uint w[BITS + 1];
                    #pragma unroll
                    for (uint i = 0u; i < BITS; i++) { w[i] = nx[i]; }
                    w[BITS] = 0u;
                    const uint gn = (g + LPR < ngroups) ? (g + LPR) : g;
                    #pragma unroll
                    for (uint i = 0u; i < BITS; i++) { nx[i] = lamq_load_u32(codes, rowBase + ulong(gn * BITS + i)); }
                    const threadgroup BUF* xg = xs + g * XP;
                    #pragma unroll
                    for (uint k = 0u; k < 32u; k++) {
                        const uint bit = k * BITS, wi = bit >> 5u, off = bit & 31u;
                        uint c = w[wi] >> off;
                        if (off + BITS > 32u) { c |= w[wi + 1u] << (32u - off); }
                        acc = fma(lv[c & MASK], float(xg[k]), acc);
                    }
                }
                for (uint d = LPR / 2u; d > 0u; d /= 2u) { acc += simd_shuffle_xor(acc, ushort(d)); }
                if (live && sl == 0u) { y[row] = bfloat16_t(acc * lamq_load_f(scales, ulong(row)) * norm); }
            }
        }
        """

    static func inputNames(for spec: LAMQStageKernelSpec) -> [String] {
        var names = ["x0"]
        switch spec.mode {
        case .plain: break
        case .norm: names.append("wa")
        case .resid(_, let hasScale):
            names.append(contentsOf: ["x1", "wa"])
            if spec.mode.hasSecondNorm { names.append("wb") }
            if hasScale { names.append("scl") }
        case .geglu: names.append("x1")
        }
        if spec.rotate { names.append(contentsOf: ["levels", "Pm"]) }
        names.append("dims")
        for (idx, kind) in spec.kinds.enumerated() {
            switch kind {
            case .dense: names.append("c\(idx)")
            case .affine: names.append(contentsOf: ["c\(idx)", "s\(idx)", "b\(idx)"])
            case .lloydMax: names.append(contentsOf: ["c\(idx)", "s\(idx)", "g\(idx)"])
            }
        }
        return names
    }

    static func outputNames(for spec: LAMQStageKernelSpec) -> [String] {
        var outs: [String] = []
        if case .resid = spec.mode { outs.append("hout") }
        for idx in spec.kinds.indices { outs.append("y\(idx)") }
        return outs
    }

    static func stageSource(for spec: LAMQStageKernelSpec) -> String {
        var lines = preambleLines(for: spec)
        lines.append(contentsOf: spec.rotate ? rotatedSetupLines(for: spec) : linearSetupLines(for: spec))
        lines.append(contentsOf: rowDispatchLines(for: spec))
        return lines.joined(separator: "\n")
    }
}

private extension LAMQFusedDecodeMSL {
    static func preambleLines(for spec: LAMQStageKernelSpec) -> [String] {
        var lines = [
            "const uint tg = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;",
            "const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;",
            "constexpr uint NT = ROWS * 32u, XS_GROUPS = (N + 31u) / 32u;",
            "threadgroup BUF xs[XS_GROUPS * XP];",
            "threadgroup float lv[LVN];",
            "threadgroup float red[2u * ROWS];",
            "threadgroup float pm[PM_SIZE];",
            "uint mi = 0u;",
        ]
        for idx in 1 ..< spec.kinds.count {
            lines.append("if (tg >= lamq_load_u32(dims, \(4 * idx + 2)ul)) { mi = \(idx)u; }")
        }
        lines.append("const uint TGL = tg - lamq_load_u32(dims, ulong(4u * mi + 2u)), NTG = lamq_load_u32(dims, ulong(4u * mi + 3u));")
        var bitsExpr = kindBitsExpr(spec.kinds.last!, index: spec.kinds.count - 1)
        for idx in stride(from: spec.kinds.count - 2, through: 0, by: -1) {
            bitsExpr = "(mi == \(idx)u ? \(kindBitsExpr(spec.kinds[idx], index: idx)) : \(bitsExpr))"
        }
        lines.append("const uint bits = \(bitsExpr);")
        if spec.rotate {
            lines.append("if (bits <= 8u) { for (uint i = tid; i < (1u << bits); i += NT) { lv[i] = lamq_load_f(levels, ulong(mi * 256u + i)); } }")
            lines.append("if (C > 1u) { for (uint i = tid; i < uint(C * C); i += NT) { pm[i] = lamq_load_f(Pm, ulong(i)); } }")
        }
        lines.append("#define XI(i) ((i) + (XP - 32u) * ((i) >> 5u))")
        return lines
    }

    static func kindBitsExpr(_ kind: LAMQFusedMatrixKind, index: Int) -> String {
        kind == .lloydMax ? "BITS\(index)" : "16u"
    }

    static func rsumLines(_ variable: String, slot: Int) -> [String] {
        [
            "\(variable) = simd_sum(\(variable));",
            "if (lane == 0u) { red[\(slot)u * ROWS + simd] = \(variable); }",
            "threadgroup_barrier(mem_flags::mem_threadgroup);",
            "{ float t_ = 0.0f; for (uint i = 0u; i < ROWS; i++) { t_ += red[\(slot)u * ROWS + i]; } \(variable) = t_; }",
        ]
    }

    static func invRMSExpr(_ sumVar: String, outVar: String, eps: Float) -> String {
        let epsLiteral = String(format: "%.9g", eps) + "f"
        return "{ const float d_ = \(sumVar) / float(N) + \(epsLiteral); \(outVar) = (d_ > 0.0f) ? metal::precise::rsqrt(d_) : 0.0f; }"
    }

    static func rotatedSetupLines(for spec: LAMQStageKernelSpec) -> [String] {
        var lines = [
            "float v[MAXJ][R], sv[MAXJ][R];",
            "#define IX(j, q) ((lane + 32u * (q)) * C + simd + ROWS * (j))",
            "#define OK(j) (simd + ROWS * (j) < C)",
            "for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { sv[j][q] = 1.0f; v[j][q] = 0.0f; } }",
        ]
        for (idx, kind) in spec.kinds.enumerated() where kind == .lloydMax {
            lines.append("if (mi == \(idx)u) { for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { if (OK(j)) { sv[j][q] = lamq_load_f(g\(idx), ulong(IX(j, q))); } } } }")
        }
        lines.append(contentsOf: rotatedModeLines(for: spec.mode, eps: spec.eps))
        lines.append(contentsOf: rotatedTransformLines())
        lines.append(contentsOf: ["#undef IX", "#undef OK"])
        return lines
    }

    static func rotatedModeLines(for mode: LAMQFusedStageMode, eps: Float) -> [String] {
        switch mode {
        case .plain:
            return ["for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { if (OK(j)) { v[j][q] = lamq_load_f(x0, ulong(IX(j, q))); } } }"]
        case .norm:
            var lines = [
                "float ss = 0.0f;",
                "for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { if (OK(j)) { v[j][q] = lamq_load_f(x0, ulong(IX(j, q))); ss = fma(v[j][q], v[j][q], ss); } } }",
            ]
            lines.append(contentsOf: rsumLines("ss", slot: 0))
            lines.append("float r_ = 0.0f; " + invRMSExpr("ss", outVar: "r_", eps: eps))
            lines.append("for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { if (OK(j)) { v[j][q] = lamq_bf(lamq_load_f(wa, ulong(IX(j, q))) * lamq_bf(v[j][q] * r_)); } } }")
            return lines
        case .resid(let secondNorm, let hasScale):
            return rotatedResidLines(secondNorm: secondNorm, hasScale: hasScale, eps: eps)
        case .geglu:
            return ["for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { if (OK(j)) { v[j][q] = lamq_bf(lamq_gelu_bf16(lamq_load_f(x0, ulong(IX(j, q)))) * lamq_load_f(x1, ulong(IX(j, q)))); } } }"]
        }
    }

    static func rotatedResidLines(secondNorm: Bool, hasScale: Bool, eps: Float) -> [String] {
        var lines = [
            "float ss = 0.0f;",
            "for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { if (OK(j)) { v[j][q] = lamq_load_f(x1, ulong(IX(j, q))); ss = fma(v[j][q], v[j][q], ss); } } }",
        ]
        lines.append(contentsOf: rsumLines("ss", slot: 0))
        lines.append("float r_ = 0.0f; " + invRMSExpr("ss", outVar: "r_", eps: eps) + " float ss2 = 0.0f;")
        lines.append("for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { if (OK(j)) {")
        lines.append("    float h = lamq_bf(lamq_load_f(x0, ulong(IX(j, q))) + lamq_bf(lamq_load_f(wa, ulong(IX(j, q))) * lamq_bf(v[j][q] * r_)));")
        if hasScale { lines.append("    h = lamq_bf(h * lamq_load_f(scl, 0ul));") }
        lines.append("    if (tg == 0u) { hout[IX(j, q)] = bfloat16_t(h); }")
        lines.append("    v[j][q] = h; ss2 = fma(h, h, ss2); } } }")
        if secondNorm {
            lines.append(contentsOf: rsumLines("ss2", slot: 1))
            lines.append("float r2_ = 0.0f; " + invRMSExpr("ss2", outVar: "r2_", eps: eps))
            lines.append("for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { if (OK(j)) { v[j][q] = lamq_bf(lamq_load_f(wb, ulong(IX(j, q))) * lamq_bf(v[j][q] * r2_)); } } }")
        }
        return lines
    }

    static func rotatedTransformLines() -> [String] {
        [
            "if (bits <= 8u) {",
            "    for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { v[j][q] *= sv[j][q]; } }",
            "    for (uint h = 1u; h < R; h <<= 1) { for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { if (!(q & h)) { const float u = v[j][q], w = v[j][q | h]; v[j][q] = u + w; v[j][q | h] = u - w; } } } }",
            "    for (uint h = 1u; h < 32u; h <<= 1) { const bool hi = (lane & h) != 0u; for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { const float o = simd_shuffle_xor(v[j][q], ushort(h)); v[j][q] = hi ? (o - v[j][q]) : (v[j][q] + o); } } }",
            "    const float na = rsqrt(float(32u * R));",
            "    for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { if (OK(j)) { xs[XI(IX(j, q))] = static_cast<BUF>(v[j][q] * na); } } }",
            "} else { for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { if (OK(j)) { xs[XI(IX(j, q))] = static_cast<BUF>(v[j][q]); } } } }",
            "threadgroup_barrier(mem_flags::mem_threadgroup);",
            "if (C > 1u) {",
            "    if (bits <= 8u) { const float nc = rsqrt(float(C)); for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { if (OK(j)) { const uint c = simd + ROWS * j, base = IX(j, q) - c; float acc = 0.0f; for (uint k = 0u; k < C; k++) { acc = fma(float(xs[XI(base + k)]), pm[c * C + k], acc); } v[j][q] = acc * nc; } } } }",
            "    threadgroup_barrier(mem_flags::mem_threadgroup);",
            "    if (bits <= 8u) { for (uint j = 0u; j < MAXJ; j++) { for (uint q = 0u; q < R; q++) { if (OK(j)) { xs[XI(IX(j, q))] = static_cast<BUF>(v[j][q]); } } } }",
            "    threadgroup_barrier(mem_flags::mem_threadgroup);",
            "}",
        ]
    }
}

private extension LAMQFusedDecodeMSL {
    static func linearSetupLines(for spec: LAMQStageKernelSpec) -> [String] {
        var lines: [String] = []
        switch spec.mode {
        case .plain:
            lines.append("for (uint i = tid; i < N; i += NT) { xs[XI(i)] = static_cast<BUF>(lamq_load_f(x0, ulong(i))); }")
        case .norm:
            lines.append("float ss = 0.0f; for (uint i = tid; i < N; i += NT) { const float xv = lamq_load_f(x0, ulong(i)); ss = fma(xv, xv, ss); }")
            lines.append(contentsOf: rsumLines("ss", slot: 0))
            lines.append("float r_ = 0.0f; " + invRMSExpr("ss", outVar: "r_", eps: spec.eps))
            lines.append("for (uint i = tid; i < N; i += NT) { const float xv = lamq_load_f(x0, ulong(i)); xs[XI(i)] = static_cast<BUF>(lamq_bf(lamq_load_f(wa, ulong(i)) * lamq_bf(xv * r_))); }")
        case .resid(let secondNorm, let hasScale):
            lines.append(contentsOf: linearResidLines(secondNorm: secondNorm, hasScale: hasScale, eps: spec.eps))
        case .geglu:
            lines.append("for (uint i = tid; i < N; i += NT) { const float g = lamq_load_f(x0, ulong(i)); xs[XI(i)] = static_cast<BUF>(lamq_bf(lamq_gelu_bf16(g) * lamq_load_f(x1, ulong(i)))); }")
        }
        lines.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        return lines
    }

    static func linearResidLines(secondNorm: Bool, hasScale: Bool, eps: Float) -> [String] {
        var lines = ["float ss = 0.0f; for (uint i = tid; i < N; i += NT) { const float xv = lamq_load_f(x1, ulong(i)); ss = fma(xv, xv, ss); }"]
        lines.append(contentsOf: rsumLines("ss", slot: 0))
        lines.append("float r_ = 0.0f; " + invRMSExpr("ss", outVar: "r_", eps: eps) + " float ss2 = 0.0f;")
        lines.append("for (uint i = tid; i < N; i += NT) {")
        lines.append("    float h = lamq_bf(lamq_load_f(x0, ulong(i)) + lamq_bf(lamq_load_f(wa, ulong(i)) * lamq_bf(lamq_load_f(x1, ulong(i)) * r_)));")
        if hasScale { lines.append("    h = lamq_bf(h * lamq_load_f(scl, 0ul));") }
        lines.append("    if (tg == 0u) { hout[i] = bfloat16_t(h); }")
        lines.append("    xs[XI(i)] = static_cast<BUF>(h); ss2 = fma(h, h, ss2); }")
        if secondNorm {
            lines.append(contentsOf: rsumLines("ss2", slot: 1))
            lines.append("float r2_ = 0.0f; " + invRMSExpr("ss2", outVar: "r2_", eps: eps))
            lines.append("for (uint i = tid; i < N; i += NT) {")
            lines.append("    float h = lamq_bf(lamq_load_f(x0, ulong(i)) + lamq_bf(lamq_load_f(wa, ulong(i)) * lamq_bf(lamq_load_f(x1, ulong(i)) * r_)));")
            if hasScale { lines.append("    h = lamq_bf(h * lamq_load_f(scl, 0ul));") }
            lines.append("    xs[XI(i)] = static_cast<BUF>(lamq_bf(lamq_load_f(wb, ulong(i)) * lamq_bf(h * r2_))); }")
        }
        return lines
    }

    static func rowDispatchLines(for spec: LAMQStageKernelSpec) -> [String] {
        var lines: [String] = ["#undef XI"]
        for (idx, kind) in spec.kinds.enumerated() {
            let prefix = idx == 0 ? "if" : "else if"
            switch kind {
            case .dense:
                lines.append("\(prefix) (mi == \(idx)u) { lamq_dense_rows<ROWS, N, BUF, XP>(c\(idx), lamq_load_u32(dims, \(4 * idx)ul), xs, y\(idx), TGL, NTG, simd, lane); }")
            case .affine:
                lines.append("\(prefix) (mi == \(idx)u) { lamq_affine_rows<BITS\(idx), GS\(idx), LPR, ROWS, N, BUF, XP>(c\(idx), lamq_load_u32(dims, \(4 * idx + 1)ul), lamq_load_u32(dims, \(4 * idx)ul), s\(idx), b\(idx), xs, y\(idx), TGL, NTG, simd, lane); }")
            case .lloydMax:
                lines.append("\(prefix) (mi == \(idx)u) { lamq_lm_rows<BITS\(idx), LPR, ROWS, N, BUF, XP>(c\(idx), lamq_load_u32(dims, \(4 * idx + 1)ul), lamq_load_u32(dims, \(4 * idx)ul), s\(idx), xs, lv, y\(idx), TGL, NTG, simd, lane, 1.0f); }")
            }
        }
        return lines
    }
}

extension LAMQFusedGemma4Stack {
    enum RopeScalar: Codable {
        case number(Float), text(String)
        var floatValue: Float? { if case .number(let v) = self { v } else { nil } }
        init(from decoder: Decoder) throws {
            let c = try decoder.singleValueContainer()
            if let d = try? c.decode(Float.self) { self = .number(d); return }
            self = .text(try c.decode(String.self))
        }
        func encode(to encoder: Encoder) throws {
            var c = encoder.singleValueContainer()
            switch self { case .number(let v): try c.encode(v); case .text(let s): try c.encode(s) }
        }
    }

    struct ConfigFields: Codable {
        var hiddenSize = 1536, numAttentionHeads = 8, headDim = 256, globalHeadDim = 512, numKeyValueHeads = 1
        var numKvSharedLayers = 20, hiddenSizePerLayerInput = 256, slidingWindow = 512, slidingWindowPattern = 5
        var numGlobalKeyValueHeads: Int?, layerTypes: [String]?, enableMoEBlock: Bool?
        var rmsNormEps: Float = 1e-6, finalLogitSoftcapping: Float = 30.0, globalPartialRotaryFactor: Float?
        var slidingRopeTheta: Float?, fullRopeTheta: Float?, fullPartialRotaryFactor: Float?
        var ropeParameters: [String: [String: RopeScalar]]?
        var attentionKeqV = false
        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size", numAttentionHeads = "num_attention_heads", headDim = "head_dim"
            case globalHeadDim = "global_head_dim", numKeyValueHeads = "num_key_value_heads"
            case numKvSharedLayers = "num_kv_shared_layers", hiddenSizePerLayerInput = "hidden_size_per_layer_input"
            case slidingWindow = "sliding_window", slidingWindowPattern = "sliding_window_pattern"
            case numGlobalKeyValueHeads = "num_global_key_value_heads", rmsNormEps = "rms_norm_eps"
            case finalLogitSoftcapping = "final_logit_softcapping", attentionKeqV = "attention_k_eq_v"
            case enableMoEBlock = "enable_moe_block", layerTypes = "layer_types"
            case globalPartialRotaryFactor = "global_partial_rotary_factor", ropeParameters = "rope_parameters"
            case slidingRopeTheta, fullRopeTheta, fullPartialRotaryFactor
        }
    }
}
