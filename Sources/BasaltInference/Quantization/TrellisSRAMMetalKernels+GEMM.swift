import Foundation
import MLX

extension TrellisSRAMMetalKernels {
    static func dispatchTrellisGemmSimd(
        x: MLXArray,
        codes: MLXArray,
        scales: MLXArray,
        lut: MLXArray,
        format: LAMQFormat,
        options: LAMQMPPOptions = .init()
    ) -> MLXArray {
        let (inFeatures, outFeatures, leading) = (x.dim(-1), codes.dim(0), Array(x.shape.dropLast()))
        let tokens = x.size / inFeatures
        let outType = supportedDTypes.contains(x.dtype) ? x.dtype : .float32
        let xClean = contiguous(x.dtype == outType ? x : x.asType(outType)).reshaped(tokens, inFeatures)
        let scalesClean = contiguous(cleanFloat(scales).reshaped(outFeatures))
        let lutClean = contiguous(cleanFloat(lut).reshaped(-1))
        let codesClean = contiguous(codes.reshaped(-1))
        let ch = chunkWidth(inFeatures: inFeatures, groupSize: format.groupSize)
        let meta = MLXArray([UInt32(tokens), UInt32(outFeatures), 0, 0, 0, 0, 0, 0])
        let mTiles = (outFeatures + 31) / 32
        let tTiles = (tokens + 31) / 32
        let out = trellisGemmSimdKernel(
            [xClean, codesClean, scalesClean, lutClean, meta],
            template: [
                ("T", outType), ("TS", scalesClean.dtype), ("TL", lutClean.dtype),
                ("K", format.bitsPerWeight), ("G", format.groupSize), ("N", inFeatures),
                ("CH", ch), ("LUT_K", format.lutEntries), ("SHIFT", format.lutShift),
                ("USE_HASH", format.hashMultiplier != 0),
                ("HAS_RESIDUAL", options.splitResidual),
                ("TWO_LEVEL_SUM", options.twoLevelSum),
            ],
            grid: (mTiles * 128, tTiles, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[tokens, outFeatures]],
            outputDTypes: [outType]
        )[0]
        return (out.dtype == x.dtype ? out : out.asType(x.dtype)).reshaped(leading + [outFeatures])
    }
}

private let trellisGemmSimdHeader = TrellisSRAMMetalSource.trellisHeader + "\n#include <metal_simdgroup_matrix>\n"

private let trellisGemmSimdSource = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint rb = threadgroup_position_in_grid.x * 32u;
    const uint tb = threadgroup_position_in_grid.y * 32u;
    const uint t_rows = meta[0], m_rows = meta[1];
    const uint wpr = (uint(N) * uint(K)) >> 5u;
    const uint chunks_per_k32 = 32u / uint(CH);

    threadgroup half tg_lut[LUT_K * G];
    for (uint idx = tid; idx < uint(LUT_K * G); idx += 128u) { tg_lut[idx] = half(float(lut[idx])); }
    threadgroup half ws[32 * 32];
    threadgroup half xs[32 * 32];
    threadgroup half xs_lo[32 * 32];
    threadgroup float ys[32 * 32];
    static_assert(sizeof(tg_lut) + sizeof(ws) + sizeof(xs) + sizeof(xs_lo) + sizeof(ys) <= 32768, "TG > 32KB");
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;
    simdgroup_float8x8 acc[2][2];
    for (uint ti = 0u; ti < 2u; ++ti) {
        for (uint mi = 0u; mi < 2u; ++mi) {
            acc[ti][mi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint s = 0u; s < uint(N) / 32u; ++s) {
        for (uint idx = tid; idx < 32u * chunks_per_k32; idx += 128u) {
            const uint row_loc = idx / chunks_per_k32;
            const uint c_loc = idx % chunks_per_k32;
            const uint row = min(rb + row_loc, m_rows - 1u);
            const uint c = s * chunks_per_k32 + c_loc;
            uint w[4], o;
            trellis_load_words<K, N, CH>(codes, ulong(row) * ulong(wpr), c, w, o);
            const uint col_base = row_loc * 32u + c_loc * uint(CH);
            for (uint i = 0u; i < uint(CH); i += uint(G)) {
                const uint idx = trellis_lut_idx<K, G, CH, SHIFT, USE_HASH>(w, o, i);
                for (uint u = 0u; u < uint(G); ++u) {
                    ws[col_base + i + u] = tg_lut[idx * uint(G) + u];
                }
            }
        }
        for (uint j = tid; j < 256u; j += 128u) {
            const uint t_loc = j >> 3u;
            const uint k4 = (j & 7u) * 4u;
            const uint tg_row = tb + t_loc;
            const uint xs_base = t_loc * 32u + k4;
            if (tg_row < t_rows) {
                const ulong x_off = ulong(tg_row) * ulong(N) + ulong(s * 32u + k4);
                for (uint q = 0u; q < 4u; ++q) {
                    const float xv = float(x[x_off + ulong(q)]);
                    const half h = half(clamp(xv, -65504.0f, 65504.0f));
                    xs[xs_base + q] = h;
                    if (HAS_RESIDUAL) { xs_lo[xs_base + q] = half(clamp(xv - float(h), -65504.0f, 65504.0f)); }
                }
            } else {
                for (uint q = 0u; q < 4u; ++q) { xs[xs_base + q] = half(0.0h); if (HAS_RESIDUAL) { xs_lo[xs_base + q] = half(0.0h); } }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 step_acc[2][2];
        if (TWO_LEVEL_SUM) {
            for (uint ti = 0u; ti < 2u; ++ti) {
                for (uint mi = 0u; mi < 2u; ++mi) { step_acc[ti][mi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
            }
        }
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a_mat[2], b_mat[2];
            for (uint ti = 0u; ti < 2u; ++ti) {
                simdgroup_load(a_mat[ti], xs + (sg_t + ti * 8u) * 32u + ks, 32u, ulong2(0ul, 0ul), false);
            }
            for (uint mi = 0u; mi < 2u; ++mi) {
                simdgroup_load(b_mat[mi], ws + (sg_m + mi * 8u) * 32u + ks, 32u, ulong2(0ul, 0ul), true);
            }
            for (uint ti = 0u; ti < 2u; ++ti) {
                for (uint mi = 0u; mi < 2u; ++mi) {
                    if (TWO_LEVEL_SUM) {
                        simdgroup_multiply_accumulate(step_acc[ti][mi], a_mat[ti], b_mat[mi], step_acc[ti][mi]);
                    } else {
                        simdgroup_multiply_accumulate(acc[ti][mi], a_mat[ti], b_mat[mi], acc[ti][mi]);
                    }
                }
            }
            if (HAS_RESIDUAL) {
                for (uint ti = 0u; ti < 2u; ++ti) {
                    simdgroup_load(a_mat[ti], xs_lo + (sg_t + ti * 8u) * 32u + ks, 32u, ulong2(0ul, 0ul), false);
                }
                for (uint ti = 0u; ti < 2u; ++ti) {
                    for (uint mi = 0u; mi < 2u; ++mi) {
                        if (TWO_LEVEL_SUM) {
                            simdgroup_multiply_accumulate(step_acc[ti][mi], a_mat[ti], b_mat[mi], step_acc[ti][mi]);
                        } else {
                            simdgroup_multiply_accumulate(acc[ti][mi], a_mat[ti], b_mat[mi], acc[ti][mi]);
                        }
                    }
                }
            }
        }
        if (TWO_LEVEL_SUM) {
            for (uint ti = 0u; ti < 2u; ++ti) {
                for (uint mi = 0u; mi < 2u; ++mi) {
                    thread auto& a_el = acc[ti][mi].thread_elements();
                    thread auto& s_el = step_acc[ti][mi].thread_elements();
                    a_el[0] += s_el[0];
                    a_el[1] += s_el[1];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint ti = 0u; ti < 2u; ++ti) {
        for (uint mi = 0u; mi < 2u; ++mi) {
            simdgroup_store(acc[ti][mi], ys + (sg_t + ti * 8u) * 32u + (sg_m + mi * 8u), 32u, ulong2(0ul, 0ul), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = tid; j < 1024u; j += 128u) {
        const uint t_loc = j >> 5u;
        const uint row_loc = j & 31u;
        const uint t_global = tb + t_loc;
        const uint row = rb + row_loc;
        if (t_global < t_rows && row < m_rows) {
            const float sc = float(scales[row]);
            y[ulong(t_global) * ulong(m_rows) + ulong(row)] = static_cast<T>(ys[t_loc * 32u + row_loc] * sc);
        }
    }
    """

private let trellisGemmSimdKernel = MLXFast.metalKernel(
    name: "lamq_trellis_sram_gemm_simd",
    inputNames: ["x", "codes", "scales", "lut", "meta"],
    outputNames: ["y"],
    source: trellisGemmSimdSource,
    header: trellisGemmSimdHeader
)
