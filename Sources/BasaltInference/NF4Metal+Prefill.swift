import BasaltCore
import Foundation
import MLX
import Synchronization

public struct NF4PrefillPlan: Sendable, Equatable {
    public let rows: Int
    public let outputs: Int
    public let inputs: Int
    public let groupSize: Int
    public let tileM: Int
    public let mTiles: Int
    public let nTiles: Int
    public let dtype: DType

    public init(rows: Int, outputs: Int, inputs: Int, groupSize: Int, dtype: DType) {
        let tileM = rows <= 8 ? 8 : (rows <= 16 ? 16 : 32)
        self.rows = rows
        self.outputs = outputs
        self.inputs = inputs
        self.groupSize = groupSize
        self.tileM = tileM
        self.mTiles = rows > 0 ? (rows - 1) / tileM + 1 : 0
        self.nTiles = outputs > 0 ? (outputs - 1) / 64 + 1 : 0
        self.dtype = dtype
    }
}

private final class NF4TelemetryStore: Sendable {
    let prefillHits = Synchronization::Atomic<Int>(0)
    let decodeHits = Synchronization::Atomic<Int>(0)
    let registry: NativeKernelStatusRegistry

    init(registry: NativeKernelStatusRegistry) {
        self.registry = registry
    }
}

public extension NF4Metal {
    @TaskLocal private static var telemetry = NF4TelemetryStore(registry: .shared)

    package static func withTelemetryScope(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        performing body: @Sendable () async throws -> Void
    ) async rethrows {
        try await $telemetry.withValue(NF4TelemetryStore(registry: registry)) { try await body() }
    }

    static var nf4PrefillHits: Int {
        telemetry.prefillHits.load(ordering: .relaxed)
    }

    static var nf4DecodeHits: Int {
        telemetry.decodeHits.load(ordering: .relaxed)
    }

    static func resetTelemetryCounters() {
        let store = telemetry
        store.prefillHits.store(0, ordering: .relaxed)
        store.decodeHits.store(0, ordering: .relaxed)
    }
}

extension NF4Metal {
    static func recordDecodeHit() {
        let store = telemetry
        _ = store.decodeHits.wrappingAdd(1, ordering: .relaxed)
        store.registry.recordKernelHit("basalt_nf4_qmv", category: "nf4")
    }

    static func recordPrefillHit() {
        let store = telemetry
        _ = store.prefillHits.wrappingAdd(1, ordering: .relaxed)
        store.registry.recordKernelHit("basalt_nf4_prefill_gemm", category: "nf4")
    }

    static func isMetalMatmulEligible(
        x: MLXArray, codes: MLXArray, scales: MLXArray, groupSize: Int, training: Bool
    ) -> Bool {
        guard Device.defaultDevice() == .gpu, !training, groupSizes.contains(groupSize) else {
            return false
        }
        guard dtypes.contains(x.dtype), codes.dtype == .uint32, dtypes.contains(scales.dtype) else {
            return false
        }
        return codes.ndim == 2 && scales.ndim == 2 && scales.dim(0) == codes.dim(0)
    }

    static func prefillPlan(
        x2d: MLXArray, codes: MLXArray, scales: MLXArray, groupSize: Int
    ) -> NF4PrefillPlan? {
        guard hasValidPrefillMetadata(x2d: x2d, codes: codes, scales: scales, groupSize: groupSize) else {
            return nil
        }
        let rows = x2d.dim(0)
        let inputs = x2d.dim(1)
        let outputs = codes.dim(0)
        guard rows >= 2, outputs > 0, inputs >= groupSize, inputs.isMultiple(of: groupSize),
              codes.dim(1) == inputs / 8, scales.shape == [outputs, inputs / groupSize]
        else { return nil }
        guard validatedPrefillBounds(rows: rows, outputs: outputs, inputs: inputs, groupSize: groupSize) else {
            return nil
        }
        return NF4PrefillPlan(rows: rows, outputs: outputs, inputs: inputs, groupSize: groupSize, dtype: x2d.dtype)
    }

    static func dispatchPrefillGemm(
        _ x2d: MLXArray, codes: MLXArray, scales: MLXArray, groupSize: Int
    ) -> MLXArray? {
        guard let plan = prefillPlan(x2d: x2d, codes: codes, scales: scales, groupSize: groupSize) else {
            return nil
        }
        recordPrefillHit()
        return lookupPrefill(x2d, codes: codes, scales: scales, plan: plan, kernel: nf4PrefillGemmKernel)
    }

    static func lookupPrefill(
        _ x2d: MLXArray, codes: MLXArray, scales: MLXArray, plan: NF4PrefillPlan, kernel: MLXFast.MLXFastKernel
    ) -> MLXArray {
        let meta = MLXArray([
            UInt32(plan.rows), UInt32(plan.outputs), UInt32(plan.inputs), 0, 0, 0, 0, 0,
        ])
        return kernel(
            [contiguous(x2d), contiguous(codes), contiguous(scales), meta],
            template: [("T", plan.dtype), ("G", plan.groupSize), ("BM", plan.tileM)],
            grid: (plan.nTiles * 128, plan.mTiles, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[plan.rows, plan.outputs]],
            outputDTypes: [plan.dtype]
        )[0]
    }

    private static func hasValidPrefillMetadata(
        x2d: MLXArray, codes: MLXArray, scales: MLXArray, groupSize: Int
    ) -> Bool {
        guard x2d.ndim == 2, codes.ndim == 2, scales.ndim == 2 else { return false }
        guard groupSizes.contains(groupSize), codes.dtype == .uint32 else { return false }
        return dtypes.contains(x2d.dtype) && dtypes.contains(scales.dtype)
    }

    static func validatedPrefillBounds(rows: Int, outputs: Int, inputs: Int, groupSize: Int) -> Bool {
        guard rows > 0, outputs > 0, inputs > 0, groupSize > 0,
              rows <= Int(UInt32.max), outputs <= Int(UInt32.max), inputs <= Int(UInt32.max) else {
            return false
        }
        let tileM = rows <= 8 ? 8 : (rows <= 16 ? 16 : 32)
        let mTiles = (rows + tileM - 1) / tileM
        let nTiles = (outputs + 63) / 64
        guard mTiles <= Int(Int32.max), nTiles <= Int(Int32.max) / 128 else { return false }
        let words = UInt64(inputs / 8)
        let groups = UInt64(inputs / groupSize)
        let xOverflow = UInt64(rows).multipliedReportingOverflow(by: UInt64(inputs)).overflow
        let yOverflow = UInt64(rows).multipliedReportingOverflow(by: UInt64(outputs)).overflow
        let wOverflow = UInt64(outputs).multipliedReportingOverflow(by: words).overflow
        let sOverflow = UInt64(outputs).multipliedReportingOverflow(by: groups).overflow
        return !xOverflow && !yOverflow && !wOverflow && !sOverflow
    }
}

enum NF4MetalPrefillSource {
    private static let lut = """
        constant float NF4_PREFILL_LUT[16] = {
            -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
            -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
            0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
            0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
        };
        """

    private static let unpack = """
        inline void nf4_prefill_unpack8(uint word, float scale, threadgroup float* dst) {
            dst[0] = NF4_PREFILL_LUT[word & 15u] * scale;
            dst[1] = NF4_PREFILL_LUT[(word >> 4u) & 15u] * scale;
            dst[2] = NF4_PREFILL_LUT[(word >> 8u) & 15u] * scale;
            dst[3] = NF4_PREFILL_LUT[(word >> 12u) & 15u] * scale;
            dst[4] = NF4_PREFILL_LUT[(word >> 16u) & 15u] * scale;
            dst[5] = NF4_PREFILL_LUT[(word >> 20u) & 15u] * scale;
            dst[6] = NF4_PREFILL_LUT[(word >> 24u) & 15u] * scale;
            dst[7] = NF4_PREFILL_LUT[(word >> 28u) & 15u] * scale;
        }
        """

    static let header = makeHeader(lut: lut)

    static func makeHeader(lut: String, unpack8: String = unpack) -> String {
        BasaltMetalPrelude.header(
            features: [.stdlib, .simdgroup, .simdgroupMatrix, .math, .usingNamespaceMetal, .templatedLoads],
            extra: lut + "\n" + unpack8
        )
    }

    static let gemm = """
        constexpr uint BN = 64u;
        constexpr uint BK = 32u;
        constexpr uint SK = 36u;
        constexpr uint TM = (uint(BM) == 8u) ? 1u : 2u;
        constexpr uint TN = (uint(BM) == 32u) ? 4u : 2u;

        const ulong M = ulong(basalt_load_u32(meta, 0ul));
        const ulong N = ulong(basalt_load_u32(meta, 1ul));
        const ulong K = ulong(basalt_load_u32(meta, 2ul));
        if (M == 0ul || N == 0ul || K == 0ul || (K & 31ul) != 0ul) {
            return;
        }

        const ulong n_base = ulong(threadgroup_position_in_grid.x) * ulong(BN);
        const ulong m_base = ulong(threadgroup_position_in_grid.y) * ulong(BM);
        if (n_base >= N || m_base >= M) {
            return;
        }

        const ulong KW = K >> 3ul;
        const ulong KG = K / ulong(G);
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg_m = (uint(BM) == 32u) ? ((sg >> 1u) * 16u) : 0u;
        const uint sg_n = (uint(BM) == 32u) ? ((sg & 1u) * 32u) : (sg * 16u);

        threadgroup float xs[uint(BM) * SK];
        threadgroup float ws[BN * SK];
        threadgroup float ys[4u * 64u];
        static_assert(sizeof(xs) + sizeof(ws) + sizeof(ys) <= 32768, "TG > 32KB");

        simdgroup_float8x8 acc[TM][TN];
        for (uint ti = 0u; ti < TM; ++ti) {
            for (uint ni = 0u; ni < TN; ++ni) {
                acc[ti][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        const uint w_row_half = tid >> 2u;
        const uint w_word_loc = tid & 3u;
        const ulong ng0 = n_base + ulong(w_row_half);
        const ulong ng1 = ng0 + 32ul;
        const bool valid_n0 = ng0 < N;
        const bool valid_n1 = ng1 < N;
        const ulong w_base0 = valid_n0 ? (ng0 * KW + ulong(w_word_loc)) : 0ul;
        const ulong s_base0 = valid_n0 ? (ng0 * KG) : 0ul;
        const ulong w_base1 = valid_n1 ? (ng1 * KW + ulong(w_word_loc)) : 0ul;
        const ulong s_base1 = valid_n1 ? (ng1 * KG) : 0ul;
        threadgroup float* w_dst0 = ws + w_row_half * SK + w_word_loc * 8u;
        threadgroup float* w_dst1 = ws + (w_row_half + 32u) * SK + w_word_loc * 8u;

        for (uint idx = tid; idx < uint(BM) * 16u; idx += 128u) {
            const uint m_loc = idx >> 4u;
            if (m_base + ulong(m_loc) >= M) {
                const uint dst = m_loc * SK + (idx & 15u) * 2u;
                xs[dst] = 0.0f;
                xs[dst + 1u] = 0.0f;
            }
        }
        if (!valid_n0) {
            for (uint q = 0u; q < 8u; ++q) {
                w_dst0[q] = 0.0f;
            }
        }
        if (!valid_n1) {
            for (uint q = 0u; q < 8u; ++q) {
                w_dst1[q] = 0.0f;
            }
        }

        for (ulong k0 = 0ul; k0 < K; k0 += ulong(BK)) {
            for (uint idx = tid; idx < uint(BM) * 16u; idx += 128u) {
                const uint m_loc = idx >> 4u;
                const ulong mg = m_base + ulong(m_loc);
                if (mg < M) {
                    const uint k_loc = (idx & 15u) * 2u;
                    const uint dst = m_loc * SK + k_loc;
                    const ulong x_off = mg * K + k0 + ulong(k_loc);
                    xs[dst] = basalt_load_f32(x, x_off);
                    xs[dst + 1u] = basalt_load_f32(x, x_off + 1ul);
                }
            }
            const ulong k_word = k0 >> 3ul;
            const ulong k_group = (k0 + ulong(w_word_loc) * 8ul) / ulong(G);
            if (valid_n0) {
                const uint word0 = basalt_load_u32(w, w_base0 + k_word);
                const float sc0 = basalt_load_f32(scales, s_base0 + k_group);
                nf4_prefill_unpack8(word0, sc0, w_dst0);
            }
            if (valid_n1) {
                const uint word1 = basalt_load_u32(w, w_base1 + k_word);
                const float sc1 = basalt_load_f32(scales, s_base1 + k_group);
                nf4_prefill_unpack8(word1, sc1, w_dst1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < BK; ks += 8u) {
                simdgroup_float8x8 a_mat[TM];
                simdgroup_float8x8 b_mat[TN];
                for (uint ti = 0u; ti < TM; ++ti) {
                    simdgroup_load(a_mat[ti], xs + (sg_m + ti * 8u) * SK + ks, ulong(SK), ulong2(0ul, 0ul), false);
                }
                for (uint ni = 0u; ni < TN; ++ni) {
                    simdgroup_load(b_mat[ni], ws + (sg_n + ni * 8u) * SK + ks, ulong(SK), ulong2(0ul, 0ul), true);
                }
                for (uint ti = 0u; ti < TM; ++ti) {
                    for (uint ni = 0u; ni < TN; ++ni) {
                        simdgroup_multiply_accumulate(acc[ti][ni], a_mat[ti], b_mat[ni], acc[ti][ni]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sg_ys = ys + sg * 64u;
        const uint r0 = lane >> 3u;
        const uint r1 = r0 + 4u;
        const uint c = lane & 7u;
        for (uint ti = 0u; ti < TM; ++ti) {
            const ulong mg0 = m_base + ulong(sg_m + ti * 8u + r0);
            const ulong mg1 = m_base + ulong(sg_m + ti * 8u + r1);
            for (uint ni = 0u; ni < TN; ++ni) {
                simdgroup_store(acc[ti][ni], sg_ys, 8ul, ulong2(0ul, 0ul), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const ulong ng = n_base + ulong(sg_n + ni * 8u + c);
                if (ng < N) {
                    if (mg0 < M) {
                        out[mg0 * N + ng] = static_cast<T>(sg_ys[lane]);
                    }
                    if (mg1 < M) {
                        out[mg1 * N + ng] = static_cast<T>(sg_ys[lane + 32u]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        """
}

private let nf4PrefillGemmKernel = MLXFast.metalKernel(
    name: "basalt_nf4_prefill_gemm",
    inputNames: ["x", "w", "scales", "meta"],
    outputNames: ["out"],
    source: NF4MetalPrefillSource.gemm,
    header: NF4MetalPrefillSource.header,
    ensureRowContiguous: true
)
