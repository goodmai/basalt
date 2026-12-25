import BasaltCore
import Foundation
import MLX

package enum GGUFMoEMetalKernels {
    private static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    private static let switchNR = 4
    private static let switchSG = 2
    private static let prefillBM = 8
    private static let prefillSG = 2
    private static let prefillRowsPerSG = 4

    package static func supportsSwitchLinear(type: GGMLType) -> Bool {
        GGUFMoEKernelSpec.spec(for: type) != nil
    }

    package static func supportsPrefillGEMM(type: GGMLType, rows: Int) -> Bool {
        rows > GGUFKernels.matvecRows.upperBound && GGUFMoEKernelSpec.spec(for: type) != nil
    }

    package static func dispatchSwitchLinear(
        x: MLXArray,
        indices: MLXArray,
        weights: MLXArray,
        spec: GSQRCOSwitchSpec,
        bias: MLXArray?
    ) -> MLXArray? {
        guard let mode = switchShapeMode(x: x, indices: indices),
              let raw = switchLinear(x: x, expertInds: indices, weights: weights, type: spec.type)
        else { return nil }
        let out = mode == .expandedAxisMinusTwo ? expandedDimensions(raw, axis: -2) : raw
        guard let bias, out.size > 0, bias.ndim == 2, bias.dim(0) == spec.numExperts else {
            return out
        }
        let idx64 = indices.asType(.int64)
        let valid = (idx64 .>= Int64(0)) .&& (idx64 .< Int64(spec.numExperts))
        let safeIdx = which(valid, idx64, Int64(0)).asType(.int32)
        let gathered = mode == .expandedAxisMinusTwo ? expandedDimensions(bias[safeIdx], axis: -2) : bias[safeIdx]
        let maskShape = mode == .expandedAxisMinusTwo ? Array(indices.shape) + [1, 1] : Array(indices.shape) + [1]
        let masked = which(valid.reshaped(maskShape), gathered, MLXArray.zeros(gathered.shape, dtype: gathered.dtype))
        return out + masked.asType(out.dtype)
    }

    private enum SwitchShapeMode {
        case flat
        case expandedAxisMinusTwo
    }

    private static func switchShapeMode(x: MLXArray, indices: MLXArray) -> SwitchShapeMode? {
        guard indices.ndim >= 1 else { return nil }
        if x.ndim == indices.ndim && Array(x.shape.dropLast()) == Array(indices.shape.dropLast()) {
            return .flat
        }
        if x.ndim == indices.ndim + 1 && Array(x.shape.dropLast()) == indices.shape {
            return .flat
        }
        if x.ndim == indices.ndim + 2 && x.dim(-2) == 1 {
            if x.dim(-3) == 1 && Array(x.shape.dropLast(3)) == Array(indices.shape.dropLast()) {
                return .expandedAxisMinusTwo
            }
            if Array(x.shape.dropLast(2)) == indices.shape {
                return .expandedAxisMinusTwo
            }
        }
        return nil
    }

    package static func switchLinear(
        x: MLXArray,
        expertInds: MLXArray,
        weights: MLXArray,
        type: GGMLType
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supportedDTypes.contains(x.dtype),
              weights.ndim == 3,
              weights.dtype == .uint8,
              expertInds.ndim >= 1,
              x.ndim >= 2
        else { return nil }
        let inFeatures = x.dim(-1)
        let experts = weights.dim(0)
        let outFeatures = weights.dim(1)
        let rowBytes = weights.dim(2)
        guard let plan = validatedPlan(
            type: type,
            experts: experts,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            rowBytes: rowBytes
        ) else { return nil }
        let topK = expertInds.dim(-1)
        let totalSlots = expertInds.size
        guard topK > 0, totalSlots > 0, totalSlots.isMultiple(of: topK) else { return nil }
        let rows = totalSlots / topK
        let xRows = x.size / inFeatures
        guard xRows == rows || xRows == totalSlots else { return nil }
        let xPerSlot: UInt32 = (xRows == totalSlots && topK > 1) ? 1 : 0
        let outDType = x.dtype
        let xClean = contiguous(x.reshaped(xRows, inFeatures))
        let indsClean = contiguous(expertInds.asType(.uint32).reshaped(totalSlots))
        let wClean = contiguous(weights)
        let meta = MLXArray([
            UInt32(rows), UInt32(topK), UInt32(experts),
            UInt32(outFeatures), UInt32(inFeatures), xPerSlot,
        ])
        let rowsPerTG = switchSG * switchNR
        let groupsN = (outFeatures + rowsPerTG - 1) / rowsPerTG
        let out = ggufMoeSwitchLinearKernel(
            [xClean, indsClean, wClean, meta],
            template: [
                ("Q", Int(type.rawValue)),
                ("BB", plan.spec.blockBytes),
                ("T", outDType),
            ],
            grid: (32, switchSG * groupsN, totalSlots),
            threadGroup: (32, switchSG, 1),
            outputShapes: [[totalSlots, outFeatures]],
            outputDTypes: [outDType]
        )[0]
        return out.reshaped(Array(expertInds.shape) + [outFeatures])
    }

    package static func prefillGEMM(
        x: MLXArray,
        weights: MLXArray,
        type: GGMLType,
        expertIndex: Int = 0
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supportedDTypes.contains(x.dtype),
              weights.dtype == .uint8,
              weights.ndim == 2 || weights.ndim == 3,
              x.ndim >= 2
        else { return nil }
        let experts = weights.ndim == 3 ? weights.dim(0) : 1
        let outFeatures = weights.ndim == 3 ? weights.dim(1) : weights.dim(0)
        let rowBytes = weights.ndim == 3 ? weights.dim(2) : weights.dim(1)
        let inFeatures = x.dim(-1)
        guard expertIndex >= 0, expertIndex < experts,
              let plan = validatedPlan(
                  type: type,
                  experts: experts,
                  outFeatures: outFeatures,
                  inFeatures: inFeatures,
                  rowBytes: rowBytes
              )
        else { return nil }
        let leading = Array(x.shape.dropLast())
        let tokens = x.size / inFeatures
        guard tokens > 0 else { return nil }
        let outDType = x.dtype
        let xClean = contiguous(x.reshaped(tokens, inFeatures))
        let wClean = contiguous(weights.ndim == 3 ? weights : weights.reshaped(1, outFeatures, rowBytes))
        let meta = MLXArray([
            UInt32(tokens), UInt32(outFeatures), UInt32(inFeatures),
            UInt32(experts), UInt32(expertIndex),
        ])
        let rowsPerTG = prefillSG * prefillRowsPerSG
        let groupsN = (outFeatures + rowsPerTG - 1) / rowsPerTG
        let groupsM = (tokens + prefillBM - 1) / prefillBM
        let out = ggufMoePrefillGemmKernel(
            [xClean, wClean, meta],
            template: [
                ("Q", Int(type.rawValue)),
                ("BB", plan.spec.blockBytes),
                ("T", outDType),
            ],
            grid: (32, prefillSG * groupsN, groupsM),
            threadGroup: (32, prefillSG, 1),
            outputShapes: [[tokens, outFeatures]],
            outputDTypes: [outDType]
        )[0]
        return out.reshaped(leading + [outFeatures])
    }

    private static func validatedPlan(
        type: GGMLType,
        experts: Int,
        outFeatures: Int,
        inFeatures: Int,
        rowBytes: Int
    ) -> GGUFMoELaunchPlan? {
        guard experts > 0, outFeatures > 0, inFeatures > 0, rowBytes > 0 else { return nil }
        let expMul = UInt64(outFeatures).multipliedReportingOverflow(by: UInt64(rowBytes))
        guard !expMul.overflow else { return nil }
        let totMul = UInt64(experts).multipliedReportingOverflow(by: expMul.partialValue)
        guard !totMul.overflow else { return nil }
        return try? GGUFMoEKernelSpecCore.validateWeights(
            type: type,
            experts: experts,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            actualWeightBytes: totMul.partialValue
        )
    }
}

private enum GGUFMoEDecodeMSL {
    static let helpersAndDecode: String = {
        let kvalues = ggmlValuesIQ4NL.map { "\($0).0f" }.joined(separator: ",")
        return """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        using namespace metal;

        constant float gguf_moe_kvalues[16] = {\(kvalues)};

        template <typename P>
        inline uint gguf_moe_meta(P ptr, uint idx) {
            return uint(ptr[idx]);
        }

        inline uint gguf_moe_u16(device const uchar* b, ulong o) {
            return uint(b[o]) | (uint(b[o + 1ul]) << 8u);
        }

        inline float gguf_moe_h16(device const uchar* b, ulong o) {
            return float(as_type<half>(ushort(gguf_moe_u16(b, o))));
        }

        inline void gguf_moe_scale_min_k(device const uchar* b, uint g, thread uint& sc, thread uint& mn) {
            if (g < 4u) {
                sc = uint(b[4u + g]) & 63u;
                mn = uint(b[8u + g]) & 63u;
            } else {
                sc = (uint(b[8u + g]) & 15u) | ((uint(b[g]) >> 6u) << 4u);
                mn = (uint(b[8u + g]) >> 4u) | ((uint(b[4u + g]) >> 6u) << 4u);
            }
        }

        inline float gguf_moe_q6k_val(device const uchar* b, ulong ql_base, ulong qh_base, ulong o, uint part, uint qh_shift) {
            const uint low = uint(b[ql_base + o]);
            const uint ql4 = (part < 2u) ? (low & 15u) : (low >> 4u);
            const uint qh2 = (uint(b[qh_base + o]) >> qh_shift) & 3u;
            return float(int(ql4 | (qh2 << 4u)) - 32);
        }

        template <int Q>
        inline void gguf_moe_decode32(device const uchar* b, uint g, thread float* y) {
            if (Q == 12) {
                uint sc = 0u, mn = 0u;
                gguf_moe_scale_min_k(b, g, sc, mn);
                const float dl = gguf_moe_h16(b, 0ul) * float(sc);
                const float ml = gguf_moe_h16(b, 2ul) * float(mn);
                const ulong base = 16ul + ulong(g >> 1u) * 32ul;
                const uint shift = (g & 1u) * 4u;
                for (uint l = 0u; l < 32u; ++l) {
                    const uint q = (uint(b[base + ulong(l)]) >> shift) & 15u;
                    y[l] = fma(dl, float(q), -ml);
                }
            } else if (Q == 13) {
                uint sc = 0u, mn = 0u;
                gguf_moe_scale_min_k(b, g, sc, mn);
                const float dl = gguf_moe_h16(b, 0ul) * float(sc);
                const float ml = gguf_moe_h16(b, 2ul) * float(mn);
                const ulong base = 48ul + ulong(g >> 1u) * 32ul;
                const uint shift = (g & 1u) * 4u;
                for (uint l = 0u; l < 32u; ++l) {
                    const uint ql = (uint(b[base + ulong(l)]) >> shift) & 15u;
                    const uint qh = (uint(b[16ul + ulong(l)]) >> g) & 1u;
                    y[l] = fma(dl, float(ql | (qh << 4u)), -ml);
                }
            } else if (Q == 14) {
                const float d = gguf_moe_h16(b, 208ul);
                const uint chunk = g >> 2u;
                const uint part = g & 3u;
                const ulong ql_base = ulong(chunk) * 64ul + ulong(part & 1u) * 32ul;
                const ulong qh_base = 128ul + ulong(chunk) * 32ul;
                const ulong sc_base = 192ul + ulong(chunk) * 8ul + ulong(part) * 2ul;
                const uint qh_shift = 2u * part;
                for (uint l = 0u; l < 32u; ++l) {
                    const float sc = float(as_type<char>(b[sc_base + ulong(l >> 4u)]));
                    y[l] = d * sc * gguf_moe_q6k_val(b, ql_base, qh_base, ulong(l), part, qh_shift);
                }
            } else if (Q == 23) {
                const uint high = gguf_moe_u16(b, 2ul);
                const uint ls = ((uint(b[4ul + ulong(g >> 1u)]) >> (4u * (g & 1u))) & 15u)
                              | (((high >> (2u * g)) & 3u) << 4u);
                const float dl = gguf_moe_h16(b, 0ul) * float(int(ls) - 32);
                const ulong base = 8ul + ulong(g) * 16ul;
                for (uint j = 0u; j < 16u; ++j) {
                    const uint q = uint(b[base + ulong(j)]);
                    y[j] = dl * gguf_moe_kvalues[q & 15u];
                    y[j + 16u] = dl * gguf_moe_kvalues[q >> 4u];
                }
            }
        }
        """
    }()
}

private enum GGUFMoEDotMSL {
    static let header: String = GGUFMoEDecodeMSL.helpersAndDecode + dotSource

    static let dotSource = """
        template <int Q>
        inline float gguf_moe_dot32(device const uchar* b, uint g, thread const float4* xv) {
            if (Q == 12) {
                uint sc = 0u, mn = 0u;
                gguf_moe_scale_min_k(b, g, sc, mn);
                const float dl = gguf_moe_h16(b, 0ul) * float(sc);
                const float ml = gguf_moe_h16(b, 2ul) * float(mn);
                const ulong base = 16ul + ulong(g >> 1u) * 32ul;
                const uint shift = (g & 1u) * 4u;
                float dotq = 0.0f;
                float sumx = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    const ulong o = base + ulong(j) * 4ul;
                    const float4 q = float4(
                        float((uint(b[o]) >> shift) & 15u),
                        float((uint(b[o + 1ul]) >> shift) & 15u),
                        float((uint(b[o + 2ul]) >> shift) & 15u),
                        float((uint(b[o + 3ul]) >> shift) & 15u)
                    );
                    const float4 xj = xv[j];
                    dotq += dot(q, xj);
                    sumx += (xj.x + xj.y) + (xj.z + xj.w);
                }
                return fma(dl, dotq, -ml * sumx);
            } else if (Q == 13) {
                uint sc = 0u, mn = 0u;
                gguf_moe_scale_min_k(b, g, sc, mn);
                const float dl = gguf_moe_h16(b, 0ul) * float(sc);
                const float ml = gguf_moe_h16(b, 2ul) * float(mn);
                const ulong base = 48ul + ulong(g >> 1u) * 32ul;
                const uint shift = (g & 1u) * 4u;
                float dotq = 0.0f;
                float sumx = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    const ulong o = ulong(j) * 4ul;
                    const ulong ql_o = base + o;
                    const ulong qh_o = 16ul + o;
                    const float4 q = float4(
                        float(((uint(b[ql_o]) >> shift) & 15u) | (((uint(b[qh_o]) >> g) & 1u) << 4u)),
                        float(((uint(b[ql_o + 1ul]) >> shift) & 15u) | (((uint(b[qh_o + 1ul]) >> g) & 1u) << 4u)),
                        float(((uint(b[ql_o + 2ul]) >> shift) & 15u) | (((uint(b[qh_o + 2ul]) >> g) & 1u) << 4u)),
                        float(((uint(b[ql_o + 3ul]) >> shift) & 15u) | (((uint(b[qh_o + 3ul]) >> g) & 1u) << 4u))
                    );
                    const float4 xj = xv[j];
                    dotq += dot(q, xj);
                    sumx += (xj.x + xj.y) + (xj.z + xj.w);
                }
                return fma(dl, dotq, -ml * sumx);
            } else if (Q == 14) {
                const float d = gguf_moe_h16(b, 208ul);
                const uint chunk = g >> 2u;
                const uint part = g & 3u;
                const ulong ql_base = ulong(chunk) * 64ul + ulong(part & 1u) * 32ul;
                const ulong qh_base = 128ul + ulong(chunk) * 32ul;
                const ulong sc_base = 192ul + ulong(chunk) * 8ul + ulong(part) * 2ul;
                const uint qh_shift = 2u * part;
                const float sc0 = float(as_type<char>(b[sc_base]));
                const float sc1 = float(as_type<char>(b[sc_base + 1ul]));
                float s0 = 0.0f;
                float s1 = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    const ulong o0 = ulong(j) * 4ul;
                    const ulong o1 = o0 + 16ul;
                    const float4 q0 = float4(
                        gguf_moe_q6k_val(b, ql_base, qh_base, o0, part, qh_shift),
                        gguf_moe_q6k_val(b, ql_base, qh_base, o0 + 1ul, part, qh_shift),
                        gguf_moe_q6k_val(b, ql_base, qh_base, o0 + 2ul, part, qh_shift),
                        gguf_moe_q6k_val(b, ql_base, qh_base, o0 + 3ul, part, qh_shift)
                    );
                    const float4 q1 = float4(
                        gguf_moe_q6k_val(b, ql_base, qh_base, o1, part, qh_shift),
                        gguf_moe_q6k_val(b, ql_base, qh_base, o1 + 1ul, part, qh_shift),
                        gguf_moe_q6k_val(b, ql_base, qh_base, o1 + 2ul, part, qh_shift),
                        gguf_moe_q6k_val(b, ql_base, qh_base, o1 + 3ul, part, qh_shift)
                    );
                    s0 += dot(q0, xv[j]);
                    s1 += dot(q1, xv[j + 4u]);
                }
                return d * fma(sc0, s0, sc1 * s1);
            } else if (Q == 23) {
                const uint high = gguf_moe_u16(b, 2ul);
                const uint ls = ((uint(b[4ul + ulong(g >> 1u)]) >> (4u * (g & 1u))) & 15u)
                              | (((high >> (2u * g)) & 3u) << 4u);
                const float dl = gguf_moe_h16(b, 0ul) * float(int(ls) - 32);
                const ulong base = 8ul + ulong(g) * 16ul;
                float s = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    const ulong o = base + ulong(j) * 4ul;
                    const uint b0 = uint(b[o]);
                    const uint b1 = uint(b[o + 1ul]);
                    const uint b2 = uint(b[o + 2ul]);
                    const uint b3 = uint(b[o + 3ul]);
                    const float4 lo = float4(gguf_moe_kvalues[b0 & 15u], gguf_moe_kvalues[b1 & 15u], gguf_moe_kvalues[b2 & 15u], gguf_moe_kvalues[b3 & 15u]);
                    const float4 hi = float4(gguf_moe_kvalues[b0 >> 4u], gguf_moe_kvalues[b1 >> 4u], gguf_moe_kvalues[b2 >> 4u], gguf_moe_kvalues[b3 >> 4u]);
                    s += dot(lo, xv[j]) + dot(hi, xv[j + 4u]);
                }
                return dl * s;
            }
            return 0.0f;
        }
        """
}

private enum GGUFMoEKernelMSL {

    static let switchLinearSource = """
        const uint rows = gguf_moe_meta(meta, 0u);
        const uint topK = gguf_moe_meta(meta, 1u);
        const uint E = gguf_moe_meta(meta, 2u);
        const ulong N = ulong(gguf_moe_meta(meta, 3u));
        const ulong K = ulong(gguf_moe_meta(meta, 4u));
        const uint x_per_slot = gguf_moe_meta(meta, 5u);
        const uint total_slots = rows * topK;
        const uint slot_idx = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;
        const ulong row0 = (ulong(threadgroup_position_in_grid.y) * 2ul + ulong(simdgroup_index_in_threadgroup)) * 4ul;
        if (slot_idx >= total_slots || row0 >= N || K == 0ul) return;
        const uint e = uint(expert_inds[ulong(slot_idx)]);
        if (e >= E) {
            if (lane == 0u) {
                for (uint r = 0u; r < 4u && row0 + ulong(r) < N; ++r) {
                    out[ulong(slot_idx) * N + row0 + ulong(r)] = static_cast<T>(0.0f);
                }
            }
            return;
        }
        const uint gpr = uint(K >> 5ul);
        const ulong row_bytes = ulong(K >> 8ul) * ulong(BB);
        const ulong e_base = ulong(e) * (N * row_bytes);
        const ulong x_row = (x_per_slot != 0u) ? ulong(slot_idx) : ulong(slot_idx / topK);
        device const T* xr = x + x_row * K;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint g = lane; g < gpr; g += 32u) {
            const ulong blk_off = ulong(g >> 3u) * ulong(BB);
            const uint sub_idx = g & 7u;
            device const T* xs = xr + ulong(g) * 32ul;
            float4 xv[8];
            for (uint j = 0u; j < 8u; ++j) {
                const ulong o = ulong(j) * 4ul;
                xv[j] = float4(float(xs[o]), float(xs[o + 1ul]), float(xs[o + 2ul]), float(xs[o + 3ul]));
            }
            for (uint r = 0u; r < 4u; ++r) {
                const ulong rn = row0 + ulong(r);
                if (rn < N) {
                    acc[r] += gguf_moe_dot32<Q>(w + e_base + rn * row_bytes + blk_off, sub_idx, xv);
                }
            }
        }
        for (uint r = 0u; r < 4u; ++r) {
            const float v = simd_sum(acc[r]);
            if (lane == 0u && row0 + ulong(r) < N) {
                out[ulong(slot_idx) * N + row0 + ulong(r)] = static_cast<T>(v);
            }
        }
        """

    static let prefillGemmSource = """
        const ulong M = ulong(gguf_moe_meta(meta, 0u));
        const ulong N = ulong(gguf_moe_meta(meta, 1u));
        const ulong K = ulong(gguf_moe_meta(meta, 2u));
        const ulong E = ulong(gguf_moe_meta(meta, 3u));
        const ulong expert_idx = ulong(gguf_moe_meta(meta, 4u));
        const uint blocks_per_row = uint(K >> 8ul);
        if (M == 0ul || N == 0ul || blocks_per_row == 0u || expert_idx >= E) return;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * 32u + lane;
        const uint m0 = threadgroup_position_in_grid.z * 8u;
        const uint lane_r = lane >> 3u;
        const uint lane_sub = lane & 7u;
        const ulong row = (ulong(threadgroup_position_in_grid.y) * 2ul + ulong(sg)) * 4ul + ulong(lane_r);
        const ulong row_bytes = ulong(blocks_per_row) * ulong(BB);
        const ulong e_base = expert_idx * (N * row_bytes);
        threadgroup float sm_x[8][264];
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const uint sm_base = lane_sub * 33u;
        for (uint blk = 0u; blk < blocks_per_row; ++blk) {
            const ulong c_base = ulong(blk) * 256ul;
            for (uint idx = tid; idx < 2048u; idx += 64u) {
                const uint lm = idx >> 8u;
                const uint lc = idx & 255u;
                const ulong gm = ulong(m0 + lm);
                const uint sm_c = lc + (lc >> 5u);
                sm_x[lm][sm_c] = (gm < M) ? float(x[gm * K + c_base + ulong(lc)]) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row < N) {
                float wy[32];
                const ulong w_off = e_base + row * row_bytes + ulong(blk) * ulong(BB);
                gguf_moe_decode32<Q>(w + w_off, lane_sub, wy);
                for (uint m = 0u; m < 8u; ++m) {
                    float s = 0.0f;
                    for (uint j = 0u; j < 32u; ++j) {
                        s = fma(wy[j], sm_x[m][sm_base + j], s);
                    }
                    acc[m] += s;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint m = 0u; m < 8u; ++m) {
            float sum = acc[m];
            sum += simd_shuffle_xor(sum, 4u);
            sum += simd_shuffle_xor(sum, 2u);
            sum += simd_shuffle_xor(sum, 1u);
            const ulong gm = ulong(m0 + m);
            if (lane_sub == 0u && gm < M && row < N) {
                out[gm * N + row] = static_cast<T>(sum);
            }
        }
        """
}

private let ggufMoeSwitchLinearKernel = MLXFast.metalKernel(
    name: "gguf_moe_switch_linear",
    inputNames: ["x", "expert_inds", "w", "meta"],
    outputNames: ["out"],
    source: GGUFMoEKernelMSL.switchLinearSource,
    header: GGUFMoEDotMSL.header
)

private let ggufMoePrefillGemmKernel = MLXFast.metalKernel(
    name: "gguf_moe_prefill_gemm",
    inputNames: ["x", "w", "meta"],
    outputNames: ["out"],
    source: GGUFMoEKernelMSL.prefillGemmSource,
    header: GGUFMoEDotMSL.header
)
