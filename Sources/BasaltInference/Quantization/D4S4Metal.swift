import BasaltCore
import MLX

enum D4S4Metal {
    @TaskLocal static var registry: NativeKernelStatusRegistry = .shared

    private static let projection = MLXFast.metalKernel(
        name: "basalt_d4s4_projection",
        inputNames: ["x", "codes", "scales", "indices", "ladder", "centroids"],
        outputNames: ["out"],
        source: source,
        ensureRowContiguous: true
    )

    static func project(_ x: MLXArray, storage: D4S4Storage) -> MLXArray? {
        guard x.ndim > 0, x.size > 0, NF4Metal.dtypes.contains(x.dtype), storage.isValid else { return nil }
        let (outputs, inputs) = storage.shape
        let rows = x.size / inputs
        guard x.dim(-1) == inputs, rows <= Int(Int32.max) / outputs else { return nil }
        let tile = rows == 1 ? 1 : (rows <= 4 ? 2 : 8)
        let groups = (rows + tile - 1) / tile
        let label = rows == 1 ? "basalt_d4s4_qmv" : "basalt_d4s4_prefill"
        registry.recordKernelHit(label, category: "d4s4")
        let result = projection(
            [x.reshaped(rows, inputs), storage.codes, storage.rowScales, storage.indices, storage.ladder, storage.table],
            template: [("T", x.dtype), ("Tile", tile)],
            grid: (32, outputs, groups),
            threadGroup: (32, min(4, outputs), 1),
            outputShapes: [[rows, outputs]],
            outputDTypes: [x.dtype]
        )
        return result[0].reshaped(Array(x.shape.dropLast()) + [outputs])
    }

    private static let source = """
        const uint lane = uint(thread_index_in_simdgroup);
        const uint n = uint(thread_position_in_grid.y);
        const uint first = uint(thread_position_in_grid.z) * uint(Tile);
        const uint N = uint(codes_shape[0]);
        const uint M = uint(x_shape[0]);
        const uint K = uint(x_shape[1]);
        if (n >= N || first >= M) { return; }
        float acc[Tile] = {};
        const float rowScale = float(scales[n]);
        for (uint block = 0; block < K / 128u; ++block) {
            const size_t slot = size_t(n) * (K / 128u) + block;
            const uint level = (uint(indices[slot]) >> ((lane >> 4u) * 4u)) & 15u;
            const float scale = rowScale * float(ladder[level]);
            const uint code = uint(codes[slot * 32u + lane]);
            float w[4];
            for (uint j = 0; j < 4u; ++j) {
                w[j] = float(T(scale * float(centroids[code * 4u + j])));
            }
            for (uint r = 0; r < uint(Tile); ++r) {
                if (first + r >= M) { break; }
                const size_t offset = size_t(first + r) * K + block * 128u + lane * 4u;
                for (uint j = 0; j < 4u; ++j) {
                    acc[r] += float(x[offset + j]) * w[j];
                }
            }
        }
        for (uint r = 0; r < uint(Tile); ++r) {
            if (first + r >= M) { break; }
            const float total = simd_sum(acc[r]);
            if (lane == 0u) {
                out[size_t(first + r) * N + n] = T(total);
            }
        }
        """
}
