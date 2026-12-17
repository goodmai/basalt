import BasaltCore
import Foundation

extension IQMetalShaders {
    static func smallMInterleavedSource(for type: GGMLType) -> String {
        let setup = smallMSetupSource(lutSetup: lutSetupBlock(for: type))
        let load = smallMLoadTileSource()
        let compute = smallMComputeSource(lutArgs: lutSetupExtraArgs(for: type))
        let store = smallMStoreSource(lutCleanupCode: lutCleanup(for: type))
        return "\(setup)\n\(load)\n\(compute)\n\(store)"
    }

    private static func smallMSetupSource(lutSetup: String) -> String {
        """
            constexpr uint GPR = uint(K) / 32u, SUB = uint(BE) / 32u;
            const size_t ROW = size_t(w_shape[HAS_HEADS ? 2 : 1]);
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint row0 = (threadgroup_position_in_grid.y * 2u + sg) * uint(ROWS_PER_SG);
            const uint head = HAS_HEADS ? threadgroup_position_in_grid.z : 0u;
            const size_t xHeadOff = size_t(head) * size_t(HEAD_X);
            device const uchar* wp = w + size_t(head) * size_t(HEAD_W);
            device T* yp = out + size_t(head) * size_t(HEAD_Y);
            threadgroup float4 x_tg[8 * 8 * 8];
            \(lutSetup)
            if (row0 >= uint(N)) { return; }
            float acc[4][8];
            for (uint r = 0u; r < uint(ROWS_PER_SG); ++r) {
                for (uint m = 0u; m < uint(M); ++m) { acc[r][m] = 0.0f; }
            }
            """
    }

    private static func smallMLoadTileSource() -> String {
        """
            for (uint gBase = 0u; gBase < GPR; gBase += 8u) {
                const uint tileG = min(8u, GPR - gBase);
                const uint totalLoad = uint(M) * tileG * 8u;
                for (uint vi = tid; vi < totalLoad; vi += 64u) {
                    const uint m = vi / (tileG * 8u);
                    const uint rem = vi - m * (tileG * 8u);
                    const uint gl = rem >> 3u;
                    const uint j = rem & 7u;
                    const size_t xOff = xHeadOff + size_t(m) * size_t(K) + size_t(gBase + gl) * size_t(32) + size_t(j * 4u);
                    const uint tgIdx = (gl * 8u + j) * uint(M) + m;
                    x_tg[tgIdx] = float4(float(x[xOff]), float(x[xOff + 1ul]), float(x[xOff + 2ul]), float(x[xOff + 3ul]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            """
    }

    private static func smallMComputeSource(lutArgs: String) -> String {
        """
                if (lane < tileG) {
                    const uint g = gBase + lane;
                    const size_t blkOff = size_t(g / SUB) * size_t(BB);
                    const uint sub = g % SUB;
                    if (HOIST_LOADS) {
                        float4 wv[4][8];
                        float scales[4];
                        for (uint r = 0u; r < uint(ROWS_PER_SG); ++r) {
                            const size_t wOff = size_t(min(row0 + r, uint(N) - 1u)) * ROW + blkOff;
                            scales[r] = iq_unpack32(wp + wOff, sub, wv[r]\(lutArgs));
                        }
                        for (uint m = 0u; m < uint(M); ++m) {
                            float4 xr[8];
                            for (uint j = 0u; j < 8u; ++j) { xr[j] = x_tg[(lane * 8u + j) * uint(M) + m]; }
                            for (uint r = 0u; r < uint(ROWS_PER_SG); ++r) {
                                float s = 0.0f;
                                for (uint j = 0u; j < 8u; ++j) { s += dot(wv[r][j], xr[j]); }
                                acc[r][m] += scales[r] * s;
                            }
                        }
                    } else {
                        for (uint r = 0u; r < uint(ROWS_PER_SG); ++r) {
                            float4 wv[8];
                            const size_t wOff = size_t(min(row0 + r, uint(N) - 1u)) * ROW + blkOff;
                            const float sc = iq_unpack32(wp + wOff, sub, wv\(lutArgs));
                            for (uint m = 0u; m < uint(M); ++m) {
                                float s = 0.0f;
                                for (uint j = 0u; j < 8u; ++j) {
                                    s += dot(wv[j], x_tg[(lane * 8u + j) * uint(M) + m]);
                                }
                                acc[r][m] += sc * s;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            """
    }

    private static func smallMStoreSource(lutCleanupCode: String) -> String {
        """
            for (uint r = 0u; r < uint(ROWS_PER_SG) && row0 + r < uint(N); ++r) {
                for (uint m = 0u; m < uint(M); ++m) {
                    const float sum = simd_sum(acc[r][m]);
                    if (lane == 0u) { yp[size_t(m) * size_t(N) + size_t(row0 + r)] = static_cast<T>(sum); }
                }
            }
            \(lutCleanupCode)
            """
    }
}
