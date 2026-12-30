import MLX
import Metal

enum CaleRawRouter {
    private static let apple9OrNewer = MTLCreateSystemDefaultDevice()?.supportsFamily(.apple9) ?? false
    static var supportsMetal: Bool { Device.defaultDevice() == .gpu && apple9OrNewer }

    static func logits(_ input: MLXArray, _ router: MLXArray) -> MLXArray {
        let x = input.asType(.float32), w = router.asType(.float32)
        guard supportsMetal, x.ndim == 2, (2 ... 12).contains(x.dim(0)), x.dim(1) == 2048, w.shape == [256, 2048] else {
            return matmul(x, w.T)
        }
        let tokens = x.dim(0), lanes = tokens <= 4 ? 32 : 16
        return shortPrefill([contiguous(x), contiguous(w)], template: [("L", lanes)],
                            grid: (lanes, 256, tokens), threadGroup: (lanes, 4, 1),
                            outputShapes: [[tokens, 256]], outputDTypes: [.float32])[0]
    }

    private static let shortPrefill = MLXFast.metalKernel(
        name: "cale_raw_router_fp32", inputNames: ["x", "w"], outputNames: ["result"], source: """
        uint lane = thread_position_in_grid.x;
        ulong expert = thread_position_in_grid.y;
        ulong token = thread_position_in_grid.z;
        auto row = reinterpret_cast<const device float4*>(w) + expert * 512;
        auto sample = reinterpret_cast<const device float4*>(x) + token * 512;
        float total = 0;
        for (uint start = lane; start < 512; start += 8 * L) {
            float part = 0;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) {
                uint k = start + j * L;
                part += dot(row[k], sample[k]);
            }
            total += part;
        }
        for (ushort delta = L / 2; delta; delta >>= 1) total += simd_shuffle_down(total, delta);
        if (!lane) result[token * 256 + expert] = total;
        """)
}
