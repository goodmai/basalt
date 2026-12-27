import Foundation
import MLX
import MLXNN
import Synchronization

package struct Qwen4LoopKernelStatus: Sendable, Equatable {
    package let gpuAvailable: Bool
    package let loraMetalHits: UInt64
    package let loraFallbackHits: UInt64
    package let lastFallbackReason: String?
}

private enum Qwen4LoopDescriptorsA {
    static let mslHeader = """
        #include <metal_simdgroup>
        #include <metal_math>

        template <typename P>
        inline float q4lp_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename T>
        inline T q4lp_sat_impl(float v, T) { return static_cast<T>(v); }

        inline half q4lp_sat_impl(float v, half) { return half(clamp(v, -65504.0f, 65504.0f)); }

        template <typename T>
        inline T q4lp_sat(float v) { return q4lp_sat_impl(v, T{}); }

        inline float q4lp_tg_sum(float v, threadgroup float* sm, uint tid) {
            v = simd_sum(v);
            if ((tid & 31u) == 0u) { sm[tid >> 5] = v; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float t = (tid & 31u) < 8u ? sm[tid & 31u] : 0.0f;
            t = simd_sum(t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return t;
        }
        """

    static let loopGnormKernel = MLXFast.metalKernel(
        name: "qwen4_loop_gnorm",
        inputNames: ["x", "w"],
        outputNames: ["out", "rms"],
        source: """
            const uint c = uint(threadgroup_position_in_grid.x);
            const uint t = uint(threadgroup_position_in_grid.y);
            const uint tid = uint(thread_index_in_threadgroup);
            if (c >= uint(HC) || t >= uint(N_TOK)) { return; }
            threadgroup float sm[8];
            const ulong base = (ulong(t) * ulong(HC) + ulong(c)) * ulong(N_EMBD);
            if (base >= ulong(N)) { return; }
            const ulong wBase = ulong(c) * ulong(N_EMBD);
            const float eps = as_type<float>(uint(EPS_BITS));
            float s = 0.0f;
            for (uint i = tid; i < uint(N_EMBD); i += 256u) {
                const float v = q4lp_load_f(x, base + ulong(i));
                s += v * v;
            }
            s = q4lp_tg_sum(s, sm, tid);
            const float ms = s / float(N_EMBD) + eps;
            const float inv = rsqrt(ms);
            if (tid == 0u) { rms[ulong(t) * ulong(HC) + ulong(c)] = sqrt(ms); }
            for (uint i = tid; i < uint(N_EMBD); i += 256u) {
                const float xv = q4lp_load_f(x, base + ulong(i));
                const float wv = 1.0f + q4lp_load_f(w, wBase + ulong(i));
                out[base + ulong(i)] = xv * inv * wv;
            }
            """,
        header: mslHeader
    )

    static let loopStreamRMSKernel = MLXFast.metalKernel(
        name: "qwen4_loop_stream_rms",
        inputNames: ["x"],
        outputNames: ["out_rms"],
        source: """
            const uint c = uint(threadgroup_position_in_grid.x);
            const uint t = uint(threadgroup_position_in_grid.y);
            const uint tid = uint(thread_index_in_threadgroup);
            if (c >= uint(HC) || t >= uint(N_TOK)) { return; }
            threadgroup float sm[8];
            const ulong base = (ulong(t) * ulong(HC) + ulong(c)) * ulong(N_EMBD);
            if (base >= ulong(N)) { return; }
            const float eps = as_type<float>(uint(EPS_BITS));
            float s = 0.0f;
            for (uint i = tid; i < uint(N_EMBD); i += 256u) {
                const float v = q4lp_load_f(x, base + ulong(i));
                s += v * v;
            }
            s = q4lp_tg_sum(s, sm, tid);
            if (tid == 0u) {
                out_rms[ulong(t) * ulong(HC) + ulong(c)] = sqrt(s / float(N_EMBD) + eps);
            }
            """,
        header: mslHeader
    )

    static let loopWSAKernel = MLXFast.metalKernel(
        name: "qwen4_loop_ws_a",
        inputNames: ["ns", "na", "a"],
        outputNames: ["tmp"],
        source: """
            const uint r = uint(threadgroup_position_in_grid.x);
            const uint t = uint(threadgroup_position_in_grid.y);
            const uint tid = uint(thread_index_in_threadgroup);
            if (r >= uint(RANK) || t >= uint(N_TOK)) { return; }
            if (ulong(t) * ulong(RANK) + ulong(r) >= ulong(N)) { return; }
            threadgroup float sm[8];
            const ulong rowBase = ulong(t) * ulong(HC_DIM);
            float s = 0.0f;
            for (uint k = tid; k < uint(HC_DIM); k += 256u) {
                const float nsv = q4lp_load_f(ns, rowBase + ulong(k));
                const float nav = q4lp_load_f(na, rowBase + ulong(k));
                const float a0 = q4lp_load_f(a, ulong(k) * ulong(RANK) + ulong(r));
                const float a1 = q4lp_load_f(a, ulong(HC_DIM + k) * ulong(RANK) + ulong(r));
                s = fma(nsv, a0, s);
                s = fma(nav, a1, s);
            }
            s = q4lp_tg_sum(s, sm, tid);
            if (tid == 0u) { tmp[ulong(t) * ulong(RANK) + ulong(r)] = s; }
            """,
        header: mslHeader
    )

    static let loopGemmF32WSKernel = MLXFast.metalKernel(
        name: "qwen4_gemm_f32_ws_64_64_4",
        inputNames: ["ns", "na", "a"],
        outputNames: ["tmp"],
        source: """
            const uint r = uint(thread_position_in_grid.x);
            const uint t = uint(thread_position_in_grid.y);
            if (r >= uint(RANK) || t >= uint(N_TOK)) { return; }
            if (ulong(t) * ulong(RANK) + ulong(r) >= ulong(N)) { return; }
            const ulong rowBase = ulong(t) * ulong(HC_DIM);
            float acc = 0.0f;
            for (uint k = 0u; k < uint(HC_DIM); k += 4u) {
                const uint rem = min(4u, uint(HC_DIM) - k);
                for (uint u = 0u; u < rem; ++u) {
                    const uint ku = k + u;
                    acc = fma(q4lp_load_f(ns, rowBase + ulong(ku)), q4lp_load_f(a, ulong(ku) * ulong(RANK) + ulong(r)), acc);
                    acc = fma(q4lp_load_f(na, rowBase + ulong(ku)), q4lp_load_f(a, ulong(HC_DIM + ku) * ulong(RANK) + ulong(r)), acc);
                }
            }
            tmp[ulong(t) * ulong(RANK) + ulong(r)] = acc;
            """,
        header: mslHeader
    )
}

private enum Qwen4LoopDescriptorsB {
    static let loopWSBlendV4Kernel = MLXFast.metalKernel(
        name: "qwen4_loop_ws_blend_v4",
        inputNames: ["anchor", "ns", "delta", "rms_a", "rms_ns", "rms_d", "gs", "gm"],
        outputNames: ["out"],
        source: """
            const uint j = uint(thread_position_in_grid.x);
            const uint t = uint(thread_position_in_grid.y);
            if (j >= uint(HC_DIM) || t >= uint(N_TOK)) { return; }
            const ulong idx = ulong(t) * ulong(HC_DIM) + ulong(j);
            if (idx >= ulong(N)) { return; }
            const uint c = j / uint(N_EMBD);
            const ulong sc = ulong(t) * ulong(HC) + ulong(c);
            const float ra = q4lp_load_f(rms_a, sc);
            const float sScale = (uint(RMS_MODE) & 1u) ? (ra / q4lp_load_f(rms_ns, sc)) : ra;
            const float dScale = (uint(RMS_MODE) & 2u) ? (ra / q4lp_load_f(rms_d, sc)) : 1.0f;
            const float av = q4lp_load_f(anchor, idx);
            const float sHat = q4lp_load_f(ns, idx) * sScale;
            const uint gIdx = (uint(GATE_PER_STREAM) != 0u) ? c : j;
            const float gsv = q4lp_load_f(gs, ulong(gIdx));
            const float gmv = q4lp_load_f(gm, ulong(gIdx));
            out[idx] = av + gsv * (sHat - av) + gmv * (q4lp_load_f(delta, idx) * dScale);
            """,
        header: Qwen4LoopDescriptorsA.mslHeader
    )

    static let loopMixBlendV4Kernel = MLXFast.metalKernel(
        name: "qwen4_loop_mix_blend_v4",
        inputNames: ["x", "delta", "rms_x", "rms_d", "g", "dk"],
        outputNames: ["out"],
        source: """
            const uint j = uint(thread_position_in_grid.x);
            const uint t = uint(thread_position_in_grid.y);
            if (j >= uint(HC_DIM) || t >= uint(N_TOK)) { return; }
            const ulong idx = ulong(t) * ulong(HC_DIM) + ulong(j);
            if (idx >= ulong(N)) { return; }
            const uint c = j / uint(N_EMBD);
            const ulong sc = ulong(t) * ulong(HC) + ulong(c);
            const float dScale = (uint(RMS_MODE) & 2u) ? (q4lp_load_f(rms_x, sc) / q4lp_load_f(rms_d, sc)) : 1.0f;
            const float xv = q4lp_load_f(x, idx);
            const uint gIdx = (uint(GATE_PER_STREAM) != 0u) ? c : j;
            const float gv = q4lp_load_f(g, ulong(gIdx));
            const float dkv = q4lp_load_f(dk, ulong(gIdx));
            out[idx] = dkv * xv + gv * (q4lp_load_f(delta, idx) * dScale);
            """,
        header: Qwen4LoopDescriptorsA.mslHeader
    )

    static let loopCDHiddenPerTokKernel = MLXFast.metalKernel(
        name: "qwen4_loop_cd_hidden_per_tok",
        inputNames: ["m_cur", "m_ref", "omega_per_tok"],
        outputNames: ["out"],
        source: """
            const uint c = uint(threadgroup_position_in_grid.x);
            const uint t = uint(threadgroup_position_in_grid.y);
            const uint tid = uint(thread_index_in_threadgroup);
            if (c >= uint(HC) || t >= uint(N_TOK)) { return; }
            const ulong base = (ulong(t) * ulong(HC) + ulong(c)) * ulong(N_EMBD);
            if (base >= ulong(N)) { return; }
            const float omega = q4lp_load_f(omega_per_tok, ulong(t));
            if (omega == 0.0f) {
                for (uint i = tid; i < uint(N_EMBD); i += 256u) {
                    out[base + ulong(i)] = m_cur[base + ulong(i)];
                }
                return;
            }
            threadgroup float sm1[8];
            threadgroup float sm2[8];
            float sc = 0.0f;
            float sb = 0.0f;
            for (uint i = tid; i < uint(N_EMBD); i += 256u) {
                const float cv = q4lp_load_f(m_cur, base + ulong(i));
                const float rv = q4lp_load_f(m_ref, base + ulong(i));
                const float bv = cv + omega * (cv - rv);
                sc += cv * cv;
                sb += bv * bv;
            }
            sc = q4lp_tg_sum(sc, sm1, tid);
            sb = q4lp_tg_sum(sb, sm2, tid);
            const float scale = sqrt(sc / float(N_EMBD) + 1e-6f) / sqrt(sb / float(N_EMBD) + 1e-6f);
            for (uint i = tid; i < uint(N_EMBD); i += 256u) {
                const float cv = q4lp_load_f(m_cur, base + ulong(i));
                const float rv = q4lp_load_f(m_ref, base + ulong(i));
                out[base + ulong(i)] = static_cast<T>((cv + omega * (cv - rv)) * scale);
            }
            """,
        header: Qwen4LoopDescriptorsA.mslHeader
    )

    static let loopDualNormKernel = MLXFast.metalKernel(
        name: "qwen4_loop_dual_norm",
        inputNames: ["x", "m", "w"],
        outputNames: ["dn"],
        source: """
            const uint t = uint(threadgroup_position_in_grid.y);
            const uint tid = uint(thread_index_in_threadgroup);
            if (t >= uint(N_TOK)) { return; }
            const ulong base = ulong(t) * ulong(HC_DIM);
            if (base >= ulong(N)) { return; }
            threadgroup float sm[8];
            float s = 0.0f;
            for (uint k = tid; k < uint(HC_DIM); k += 256u) {
                const float d = q4lp_load_f(m, base + ulong(k)) - q4lp_load_f(x, base + ulong(k));
                s += d * d;
            }
            s = q4lp_tg_sum(s, sm, tid);
            const float eps = as_type<float>(uint(EPS_BITS));
            const float inv = rsqrt(s / float(HC_DIM) + eps);
            for (uint k = tid; k < uint(HC_DIM); k += 256u) {
                const float d = q4lp_load_f(m, base + ulong(k)) - q4lp_load_f(x, base + ulong(k));
                dn[base + ulong(k)] = d * inv * (1.0f + q4lp_load_f(w, ulong(k)));
            }
            """,
        header: Qwen4LoopDescriptorsA.mslHeader
    )

    static let loopLoRAAKernel = MLXFast.metalKernel(
        name: "qwen4_loop_lora_a",
        inputNames: ["x", "a"],
        outputNames: ["tmp"],
        source: """
            const uint r = uint(threadgroup_position_in_grid.x);
            const uint t = uint(threadgroup_position_in_grid.y);
            const uint tid = uint(thread_index_in_threadgroup);
            if (r >= uint(RANK) || t >= uint(N_TOK)) { return; }
            const ulong outIdx = ulong(t) * ulong(RANK) + ulong(r);
            if (outIdx >= ulong(N)) { return; }
            threadgroup float sm[8];
            const ulong xBase = ulong(t) * ulong(IN_DIM);
            const ulong aBase = ulong(r) * ulong(IN_DIM);
            float dot = 0.0f;
            for (uint k = tid; k < uint(IN_DIM); k += 256u) {
                dot = fma(q4lp_load_f(x, xBase + ulong(k)), q4lp_load_f(a, aBase + ulong(k)), dot);
            }
            dot = q4lp_tg_sum(dot, sm, tid);
            if (tid == 0u) { tmp[outIdx] = dot; }
            """,
        header: Qwen4LoopDescriptorsA.mslHeader
    )

    static let loopLoRABKernel = MLXFast.metalKernel(
        name: "qwen4_loop_lora_b",
        inputNames: ["tmp", "b_eff", "y", "gate_flags"],
        outputNames: ["out"],
        source: """
            const uint o = uint(thread_position_in_grid.x);
            const uint t = uint(thread_position_in_grid.y);
            if (o >= uint(OUT_DIM) || t >= uint(N_TOK)) { return; }
            const ulong outIdx = ulong(t) * ulong(OUT_DIM) + ulong(o);
            if (outIdx >= ulong(N)) { return; }
            const ulong tBase = ulong(t) * ulong(RANK);
            const ulong bBase = ulong(o) * ulong(RANK);
            float acc = 0.0f;
            for (uint r = 0u; r < uint(RANK); ++r) {
                acc = fma(q4lp_load_f(tmp, tBase + ulong(r)), q4lp_load_f(b_eff, bBase + ulong(r)), acc);
            }
            const float cd = as_type<float>(uint(CD_BITS));
            const float scale = (uint(GATED) != 0u && q4lp_load_f(gate_flags, ulong(t)) > 0.5f) ? cd : 1.0f;
            out[outIdx] = q4lp_sat<T>(q4lp_load_f(y, outIdx) + acc * scale);
            """,
        header: Qwen4LoopDescriptorsA.mslHeader
    )
}

enum Qwen4LoopMetalKernels {
    private struct CounterState: Sendable {
        var loraMetalHits: UInt64 = 0
        var loraFallbackHits: UInt64 = 0
        var lastFallbackReason: String?
    }

    private static let supportedFloatDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    private static let counters = Mutex<CounterState>(CounterState())

    static func nativeKernelStatus() -> Qwen4LoopKernelStatus {
        let gpu = Device.defaultDevice() == .gpu
        return counters.withLock { box in
            Qwen4LoopKernelStatus(
                gpuAvailable: gpu, loraMetalHits: box.loraMetalHits,
                loraFallbackHits: box.loraFallbackHits, lastFallbackReason: box.lastFallbackReason
            )
        }
    }

    static func resetKernelStatus() {
        counters.withLock { $0 = CounterState() }
    }

    static func groupedNormAndRMS(_ x: MLXArray, weight: MLXArray, hcCount: Int, hiddenSize: Int, eps: Float = 1e-6) -> (normed: MLXArray, rms: MLXArray)? {
        guard Device.defaultDevice() == .gpu, hcCount > 0, hiddenSize > 0, x.size > 0 else { return nil }
        let nTok = x.size / (hcCount * hiddenSize)
        guard nTok > 0, nTok * hcCount * hiddenSize == x.size, weight.size == hcCount * hiddenSize else { return nil }
        let outs = Qwen4LoopDescriptorsA.loopGnormKernel(
            [contiguous(x.asType(.float32).reshaped(nTok, hcCount * hiddenSize)), contiguous(weight.asType(.float32).reshaped(hcCount * hiddenSize))],
            template: [("HC", hcCount), ("N_EMBD", hiddenSize), ("N_TOK", nTok), ("EPS_BITS", Int(eps.bitPattern)), ("N", x.size)],
            grid: (256 * hcCount, nTok, 1), threadGroup: (256, 1, 1),
            outputShapes: [[nTok, hcCount * hiddenSize], [nTok, hcCount]], outputDTypes: [.float32, .float32], initValue: 0
        )
        return (outs[0], outs[1])
    }

    static func streamRMS(_ x: MLXArray, hcCount: Int, hiddenSize: Int, eps: Float = 1e-6) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, hcCount > 0, hiddenSize > 0, x.size > 0 else { return nil }
        let nTok = x.size / (hcCount * hiddenSize)
        guard nTok > 0, nTok * hcCount * hiddenSize == x.size else { return nil }
        return Qwen4LoopDescriptorsA.loopStreamRMSKernel(
            [contiguous(x.asType(.float32).reshaped(nTok, hcCount * hiddenSize))],
            template: [("HC", hcCount), ("N_EMBD", hiddenSize), ("N_TOK", nTok), ("EPS_BITS", Int(eps.bitPattern)), ("N", x.size)],
            grid: (256 * hcCount, nTok, 1), threadGroup: (256, 1, 1),
            outputShapes: [[nTok, hcCount]], outputDTypes: [.float32], initValue: 0
        )[0]
    }

    static func workspaceEntryV4GPU(
        bridge: Qwen4LoopBridge, anchor: MLXArray, previous: MLXArray,
        gates: Qwen4LoopBridge.WorkspacePass, rmsMode: Int
    ) -> MLXArray? {
        let (hcCount, hiddenSize) = (bridge.config.hcCount, bridge.config.hiddenSize)
        guard Device.defaultDevice() == .gpu, hcCount > 0, hiddenSize > 0, anchor.size > 0 else { return nil }
        let hcDim = hcCount * hiddenSize
        let nTok = anchor.size / hcDim
        let entryAT = bridge.entryAT.reshaped(bridge.entryAT.shape)
        let entryBT = bridge.entryBT.reshaped(bridge.entryBT.shape)
        let rank = entryAT.dim(1)
        guard nTok > 0, nTok * hcDim == anchor.size, previous.size == anchor.size,
              entryAT.ndim == 2, entryAT.dim(0) == 2 * hcDim, entryBT.shape == [rank, hcDim] else { return nil }
        let wS = bridge.normSWeight.size == hiddenSize ? tiled(bridge.normSWeight, repetitions: [hcCount]) : bridge.normSWeight
        let wA = bridge.normAWeight.size == hiddenSize ? tiled(bridge.normAWeight, repetitions: [hcCount]) : bridge.normAWeight
        guard let (ns, rmsNS) = groupedNormAndRMS(previous, weight: wS, hcCount: hcCount, hiddenSize: hiddenSize),
              let (naNormed, rmsA) = groupedNormAndRMS(anchor, weight: wA, hcCount: hcCount, hiddenSize: hiddenSize) else { return nil }
        let tmpNorm = projectWorkspaceA(ns: ns, na: naNormed, entryAT: entryAT, dims: (hcDim, nTok, rank))
        let delta = matmul(tmpNorm, entryBT.asType(.float32))
        guard let rmsD = streamRMS(delta, hcCount: hcCount, hiddenSize: hiddenSize) else { return nil }
        let perStream = gates.gsTanh.size == hcCount && gates.gmEff.size == hcCount ? 1 : 0
        guard perStream == 1 || (gates.gsTanh.size == hcDim && gates.gmEff.size == hcDim) else { return nil }
        let tgX = min(hcDim, 256)
        let gridX = ((hcDim + tgX - 1) / tgX) * tgX
        let out = Qwen4LoopDescriptorsB.loopWSBlendV4Kernel(
            [
                contiguous(anchor.asType(.float32).reshaped(nTok, hcDim)), ns, contiguous(delta),
                rmsA, rmsNS, rmsD,
                contiguous(gates.gsTanh.asType(.float32).reshaped(-1)),
                contiguous(gates.gmEff.asType(.float32).reshaped(-1)),
            ],
            template: [
                ("HC", hcCount), ("N_EMBD", hiddenSize), ("HC_DIM", hcDim),
                ("N_TOK", nTok), ("RMS_MODE", rmsMode), ("GATE_PER_STREAM", perStream), ("N", nTok * hcDim),
            ],
            grid: (gridX, nTok, 1), threadGroup: (tgX, 1, 1),
            outputShapes: [[nTok, hcDim]], outputDTypes: [.float32], initValue: 0
        )[0]
        return out.reshaped(anchor.shape).asType(anchor.dtype)
    }

    private static func projectWorkspaceA(
        ns: MLXArray, na: MLXArray, entryAT: MLXArray, dims: (hcDim: Int, nTok: Int, rank: Int)
    ) -> MLXArray {
        let (hcDim, nTok, rank) = dims
        if nTok >= 32 {
            let (tgX, tgY) = (min(rank, 64), min(nTok, 4))
            return Qwen4LoopDescriptorsA.loopGemmF32WSKernel(
                [ns, na, contiguous(entryAT.asType(.float32))],
                template: [("HC_DIM", hcDim), ("RANK", rank), ("N_TOK", nTok), ("N", nTok * rank)],
                grid: (((rank + tgX - 1) / tgX) * tgX, ((nTok + tgY - 1) / tgY) * tgY, 1),
                threadGroup: (tgX, tgY, 1), outputShapes: [[nTok, rank]], outputDTypes: [.float32], initValue: 0
            )[0]
        }
        return Qwen4LoopDescriptorsA.loopWSAKernel(
            [ns, na, contiguous(entryAT.asType(.float32))],
            template: [("HC_DIM", hcDim), ("RANK", rank), ("N_TOK", nTok), ("N", nTok * rank)],
            grid: (256 * rank, nTok, 1), threadGroup: (256, 1, 1),
            outputShapes: [[nTok, rank]], outputDTypes: [.float32], initValue: 0
        )[0]
    }
}

extension Qwen4LoopMetalKernels {
    static func mixerV4GPU(
        bridge: Qwen4LoopBridge, current: MLXArray, source: MLXArray,
        mixer: Qwen4LoopBridge.MixerLayer, gates: Qwen4LoopBridge.MixerPass
    ) -> MLXArray? {
        let (hcCount, hiddenSize, deltaRMSMatch) = (bridge.config.hcCount, bridge.config.hiddenSize, bridge.config.deltaRMSMatch)
        guard Device.defaultDevice() == .gpu, hcCount > 0, hiddenSize > 0, current.size > 0 else { return nil }
        let hcDim = hcCount * hiddenSize
        let nTok = current.size / hcDim
        guard nTok > 0, nTok * hcDim == current.size, source.size == current.size else { return nil }
        let wM = mixer.normWeight.size == hiddenSize ? tiled(mixer.normWeight, repetitions: [hcCount]) : mixer.normWeight
        guard let (uFlat, _) = groupedNormAndRMS(source, weight: wM, hcCount: hcCount, hiddenSize: hiddenSize),
              let rmsX = streamRMS(current, hcCount: hcCount, hiddenSize: hiddenSize) else { return nil }
        let delta = matmul(matmul(uFlat, mixer.mixAT.asType(.float32)), mixer.mixBT.asType(.float32))
        guard let rmsD = streamRMS(delta, hcCount: hcCount, hiddenSize: hiddenSize) else { return nil }
        let perStream = gates.gammaEff.size == hcCount && gates.onePlusDKappa.size == hcCount ? 1 : 0
        guard perStream == 1 || (gates.gammaEff.size == hcDim && gates.onePlusDKappa.size == hcDim) else { return nil }
        let tgX = min(hcDim, 256)
        let out = Qwen4LoopDescriptorsB.loopMixBlendV4Kernel(
            [
                contiguous(current.asType(.float32).reshaped(nTok, hcDim)), contiguous(delta), rmsX, rmsD,
                contiguous(gates.gammaEff.asType(.float32).reshaped(-1)),
                contiguous(gates.onePlusDKappa.asType(.float32).reshaped(-1)),
            ],
            template: [
                ("HC", hcCount), ("N_EMBD", hiddenSize), ("HC_DIM", hcDim),
                ("N_TOK", nTok), ("RMS_MODE", deltaRMSMatch ? 2 : 0), ("GATE_PER_STREAM", perStream), ("N", nTok * hcDim),
            ],
            grid: (((hcDim + tgX - 1) / tgX) * tgX, nTok, 1), threadGroup: (tgX, 1, 1),
            outputShapes: [[nTok, hcDim]], outputDTypes: [.float32], initValue: 0
        )[0]
        return out.reshaped(current.shape).asType(current.dtype)
    }

    static func dualCodaMixerGPU(
        current: MLXArray, source: MLXArray, dual: Qwen4LoopBridge.DualCodaMixer,
        hcCount: Int, hiddenSize: Int, eps: Float = 1e-6
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, hcCount > 0, hiddenSize > 0, current.size > 0 else { return nil }
        let hcDim = hcCount * hiddenSize
        let nTok = current.size / hcDim
        guard nTok > 0, nTok * hcDim == current.size, source.size == current.size, dual.normWeight.size == hcDim else { return nil }
        let dn = Qwen4LoopDescriptorsB.loopDualNormKernel(
            [
                contiguous(current.asType(.float32).reshaped(nTok, hcDim)),
                contiguous(source.asType(.float32).reshaped(nTok, hcDim)),
                contiguous(dual.normWeight.asType(.float32).reshaped(hcDim)),
            ],
            template: [("HC_DIM", hcDim), ("N_TOK", nTok), ("EPS_BITS", Int(eps.bitPattern)), ("N", nTok * hcDim)],
            grid: (256, nTok, 1), threadGroup: (256, 1, 1),
            outputShapes: [[nTok, hcDim]], outputDTypes: [.float32], initValue: 0
        )[0]
        let mid = silu(matmul(dn, dual.mixAT.asType(.float32)))
        let delta = matmul(mid, dual.mixBT.asType(.float32))
        let out = current.asType(.float32).reshaped(nTok, hcDim) + dual.gateSig.asType(.float32).reshaped(1, hcDim) * delta
        return out.reshaped(current.shape).asType(current.dtype)
    }
}

extension Qwen4LoopMetalKernels {
    static func loopCDHiddenPerTokGPU(
        current: MLXArray, reference: MLXArray, omegaPerToken: MLXArray, hcCount: Int, hiddenSize: Int
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, hcCount > 0, hiddenSize > 0, current.size > 0 else { return nil }
        let hcDim = hcCount * hiddenSize
        let nTok = current.size / hcDim
        guard nTok > 0, nTok * hcDim == current.size, reference.size == current.size,
              omegaPerToken.size == nTok else { return nil }
        let out = Qwen4LoopDescriptorsB.loopCDHiddenPerTokKernel(
            [
                contiguous(current.reshaped(nTok, hcDim)),
                contiguous(reference.asType(current.dtype).reshaped(nTok, hcDim)),
                contiguous(omegaPerToken.asType(.float32).reshaped(nTok)),
            ],
            template: [("T", current.dtype), ("HC", hcCount), ("N_EMBD", hiddenSize), ("N_TOK", nTok), ("N", nTok * hcDim)],
            grid: (256 * hcCount, nTok, 1), threadGroup: (256, 1, 1),
            outputShapes: [[nTok, hcDim]], outputDTypes: [current.dtype], initValue: 0
        )[0]
        return out.reshaped(current.shape)
    }

    private struct ValidatedLoRA {
        let a, bEff: MLXArray
        let rank, inDim, outDim, nTok: Int
        let cdScale: Float
    }

    private static func hasValidLoRADTypes(x: MLXArray, a: MLXArray, bEff: MLXArray, y: MLXArray) -> Bool {
        x.size > 0 && y.size > 0 && a.ndim == 2 && bEff.ndim == 2
            && supportedFloatDTypes.contains(x.dtype) && supportedFloatDTypes.contains(a.dtype)
            && supportedFloatDTypes.contains(bEff.dtype) && supportedFloatDTypes.contains(y.dtype)
    }

    private static func validateLoRA(
        x: MLXArray, hook: Qwen4LoopBridge.LoRAHook, y: MLXArray, gateFlags: MLXArray?
    ) -> ValidatedLoRA? {
        guard Device.defaultDevice() == .gpu else {
            counters.withLock { $0.loraFallbackHits &+= 1; $0.lastFallbackReason = "cpu_device" }
            return nil
        }
        let (a, bEff) = (hook.a.reshaped(hook.a.shape), hook.bEff.reshaped(hook.bEff.shape))
        guard hasValidLoRADTypes(x: x, a: a, bEff: bEff, y: y) else {
            counters.withLock { $0.loraFallbackHits &+= 1; $0.lastFallbackReason = "invalid_lora_inputs" }
            return nil
        }
        let (rank, inDim, outDim) = (a.dim(0), a.dim(1), bEff.dim(0))
        let nTok = inDim > 0 ? x.size / inDim : 0
        guard rank > 0, bEff.dim(1) == rank, inDim > 0, outDim > 0,
              nTok > 0, nTok * inDim == x.size, y.size == nTok * outDim,
              (gateFlags?.size ?? nTok) == nTok
        else {
            counters.withLock { $0.loraFallbackHits &+= 1; $0.lastFallbackReason = "invalid_lora_dims" }
            return nil
        }
        return ValidatedLoRA(a: a, bEff: bEff, rank: rank, inDim: inDim, outDim: outDim, nTok: nTok, cdScale: hook.codaOmega ?? 1.0)
    }

    static func loraAddGPU(
        x: MLXArray, hook: Qwen4LoopBridge.LoRAHook, y: MLXArray, gateFlags: MLXArray?
    ) -> MLXArray? {
        guard let v = validateLoRA(x: x, hook: hook, y: y, gateFlags: gateFlags) else { return nil }
        let tmp = Qwen4LoopDescriptorsB.loopLoRAAKernel(
            [contiguous(x.reshaped(v.nTok, v.inDim)), contiguous(v.a)],
            template: [("IN_DIM", v.inDim), ("RANK", v.rank), ("N_TOK", v.nTok), ("N", v.nTok * v.rank)],
            grid: (256 * v.rank, v.nTok, 1), threadGroup: (256, 1, 1),
            outputShapes: [[v.nTok, v.rank]], outputDTypes: [.float32], initValue: 0
        )[0]
        let flagsArr = gateFlags?.asType(.float32).reshaped(v.nTok) ?? MLXArray.zeros([v.nTok], dtype: .float32)
        let tgX = min(v.outDim, 256)
        let out = Qwen4LoopDescriptorsB.loopLoRABKernel(
            [tmp, contiguous(v.bEff), contiguous(y.reshaped(v.nTok, v.outDim)), contiguous(flagsArr)],
            template: [
                ("T", y.dtype), ("OUT_DIM", v.outDim), ("RANK", v.rank), ("N_TOK", v.nTok),
                ("GATED", gateFlags != nil ? 1 : 0), ("CD_BITS", Int(v.cdScale.bitPattern)), ("N", v.nTok * v.outDim),
            ],
            grid: (((v.outDim + tgX - 1) / tgX) * tgX, v.nTok, 1), threadGroup: (tgX, 1, 1),
            outputShapes: [[v.nTok, v.outDim]], outputDTypes: [y.dtype], initValue: 0
        )[0]
        counters.withLock { $0.loraMetalHits &+= 1 }
        return out.reshaped(y.shape)
    }
}
