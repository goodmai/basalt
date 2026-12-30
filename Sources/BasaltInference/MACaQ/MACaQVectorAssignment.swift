import BasaltCore
import MLX

enum MACaQVectorAssignment {
    static func nearest(weighted: MLXArray, codebook: MLXArray, penalty: MLXArray) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, !VectorCodebookMetal.envDisabled,
              weighted.ndim == 2 || weighted.ndim == 3, weighted.dim(-1) == 4,
              weighted.dtype == .float32, codebook.dtype == .float32, penalty.dtype == .float32,
              codebook.shape == [256, 4], weighted.size > 0 else { return nil }
        let columns = weighted.ndim == 2 ? 1 : weighted.dim(1)
        let count = weighted.size / 4
        guard penalty.shape == [columns, 256], count <= Int(Int32.max) / 4 - 7,
              columns <= Int(Int32.max) / 256 else { return nil }
        let dims = MLXArray([UInt32(count), UInt32(columns)])
        return kernel(
            [weighted, codebook, penalty, dims],
            grid: (((count + 7) / 8) * 32, 1, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [Array(weighted.shape.dropLast())],
            outputDTypes: [.int32]
        )[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "basalt_macaq_nearest256x4",
        inputNames: ["weighted", "table", "bias", "dims"],
        outputNames: ["codes"],
        source: source,
        header: BasaltMetalPrelude.header(
            features: [.stdlib, .simdgroup, .simdgroupMatrix, .usingNamespaceMetal]),
        ensureRowContiguous: true
    )

    private static let source = """
    const uint lane = thread_index_in_simdgroup;
    const uint r = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
    const uint j = ((lane >> 1) & 4u) + ((lane & 1u) << 1);
    const uint i = (thread_position_in_grid.x >> 5) * 8u + r;
    const uint row = min(i, dims[0] - 1u);
    const uint offset = (row % dims[1]) * 256u;
    simdgroup_float8x8 q;
    q.thread_elements()[0] = j < 4u ? weighted[row * 4u + j] : 0.0f;
    q.thread_elements()[1] = j < 4u ? weighted[row * 4u + j + 1u] : 0.0f;
    uint key = 0xffffffffu;
    uint index = 256u;
    for (uint start = 0; start < 256u; start += 8u) {
        const uint col = start + j;
        simdgroup_float8x8 cb;
        cb.thread_elements()[0] = r < 4u ? table[col * 4u + r] : 0.0f;
        cb.thread_elements()[1] = r < 4u ? table[(col + 1u) * 4u + r] : 0.0f;
        simdgroup_float8x8 dotp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(dotp, q, cb, dotp);
        for (uint s = 0; s < 2; ++s) {
            const float score = bias[offset + col + s] - 2.0f * dotp.thread_elements()[s];
            const uint bits = as_type<uint>(score);
            const uint mag = bits & 0x7fffffffu;
            const uint order = mag > 0x7f800000u ? 0u :
                (bits >> 31 ? 0x80000000u - mag : 0x80000000u + mag);
            index = order < key ? col + s : index;
            key = min(key, order);
        }
    }
    for (ushort mask = 1; mask <= 8; mask *= 8) {
        const uint other = simd_shuffle_xor(key, mask);
        const uint peer = simd_shuffle_xor(index, mask);
        index = (other < key || (other == key && peer < index)) ? peer : index;
        key = min(key, other);
    }
    if (i < dims[0] && j == 0) codes[i] = int(index);
    """
}
