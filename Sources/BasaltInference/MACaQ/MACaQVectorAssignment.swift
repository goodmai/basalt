import BasaltCore
import MLX

enum MACaQVectorAssignment {
    static func nearest(weighted: MLXArray, codebook: MLXArray, penalty: MLXArray) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, !VectorCodebookMetal.envDisabled,
              weighted.ndim == 2 || weighted.ndim == 3, weighted.dim(-1) == 4,
              weighted.dtype == .float32, weighted.size > 0 else { return nil }
        let columns = weighted.ndim == 2 ? 1 : weighted.dim(1)
        let count = weighted.size / 4
        guard valid(codebook, penalty, columns: columns), count <= Int(Int32.max) / 4 - 7,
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

    static func residual(
        weighted: MLXArray, primary: MLXArray, primaryPenalty: MLXArray,
        secondary: MLXArray, secondaryPenalty: MLXArray, codebook: MLXArray
    ) -> (codes: MLXArray, unit: MLXArray)? {
        guard Device.defaultDevice() == .gpu, !VectorCodebookMetal.envDisabled,
              weighted.ndim == 2, weighted.dim(1) == 4, weighted.dtype == .float32,
              codebook.shape == [2, 256, 4], codebook.dtype == .float32,
              valid(primary, primaryPenalty, columns: 1), valid(secondary, secondaryPenalty, columns: 1) else {
            return nil
        }
        let count = weighted.dim(0)
        guard count > 0, count <= Int(Int32.max) / 4 - 7 else { return nil }
        let result = residualKernel(
            [weighted, primary, primaryPenalty, secondary, secondaryPenalty, codebook, MLXArray([UInt32(count)])],
            grid: (((count + 7) / 8) * 32, 1, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[count, 1], [count, 4]],
            outputDTypes: [.uint32, .float32]
        )
        return (result[0], result[1])
    }

    static func signed4(
        normalized: MLXArray, codebook: MLXArray, diagonal: MLXArray
    ) -> (codes: MLXArray, unit: MLXArray)? {
        guard Device.defaultDevice() == .gpu, !VectorCodebookMetal.envDisabled,
              normalized.ndim == 2, normalized.dim(1) == 4, normalized.dtype == .float32,
              codebook.shape == [256, 4], codebook.dtype == .float32,
              diagonal.shape == [4], diagonal.dtype == .float32 else { return nil }
        let count = normalized.dim(0)
        guard count > 0, count <= Int(Int32.max) / 4 - 7 else { return nil }
        let penalty = matmul(diagonal.reshaped(1, 4), (codebook * codebook).T)
        let result = signedKernel(
            [normalized, codebook, penalty, diagonal, MLXArray([UInt32(count)])],
            grid: (((count + 7) / 8) * 32, 1, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[count, 1], [count, 4]],
            outputDTypes: [.uint32, .float32]
        )
        return (result[0], result[1])
    }

    private static func valid(_ table: MLXArray, _ penalty: MLXArray, columns: Int) -> Bool {
        table.dtype == .float32 && penalty.dtype == .float32 && table.shape == [256, 4] && penalty.shape == [columns, 256]
    }

    private static let header = BasaltMetalPrelude.header(
        features: [.stdlib, .simdgroup, .simdgroupMatrix, .usingNamespaceMetal])

    private static let kernel = MLXFast.metalKernel(
        name: "basalt_macaq_nearest256x4",
        inputNames: ["weighted", "table", "bias", "dims"],
        outputNames: ["codes"],
        source: source,
        header: header,
        ensureRowContiguous: true
    )

    private static let residualKernel = MLXFast.metalKernel(
        name: "basalt_macaq_residual_unit256x4",
        inputNames: ["weighted", "tableA", "biasA", "tableB", "biasB", "codebook", "dims"],
        outputNames: ["codes", "unit"],
        source: residualSource,
        header: header,
        ensureRowContiguous: true
    )

    private static let signedKernel = MLXFast.metalKernel(
        name: "basalt_macaq_signed256x4",
        inputNames: ["weighted", "table", "bias", "diagonal", "dims"],
        outputNames: ["codes", "unit"],
        source: signedSource,
        header: header,
        ensureRowContiguous: true
    )

    private static let lanes = """
    const uint lane = thread_index_in_simdgroup;
    const uint r = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
    const uint j = ((lane >> 1) & 4u) + ((lane & 1u) << 1);
    const uint i = (thread_position_in_grid.x >> 5) * 8u + r;
    const uint row = min(i, dims[0] - 1u);
    const float x0 = j < 4u ? weighted[row * 4u + j] : 0.0f;
    const float x1 = j < 4u ? weighted[row * 4u + j + 1u] : 0.0f;
    simdgroup_float8x8 q;
    q.thread_elements()[0] = x0;
    q.thread_elements()[1] = x1;
    """

    private static let search = """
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
    """

    private static let source = """
    \(lanes)
    const uint offset = (row % dims[1]) * 256u;
    \(search)
    if (i < dims[0] && j == 0) codes[i] = int(index);
    """

    private static let signedSource = """
    \(lanes)
    const uint offset = 0u;
    q.thread_elements()[0] = j < 4u ? fabs(x0) * diagonal[j] : 0.0f;
    q.thread_elements()[1] = j < 4u ? fabs(x1) * diagonal[j + 1u] : 0.0f;
    \(search)
    const uint signs = uint(x0 < 0.0f) | (uint(x1 < 0.0f) << 1u);
    const uint upper = simd_shuffle_xor(signs, 1u);
    if (i < dims[0] && j == 0u) codes[i] = index | (signs << 8u) | (upper << 10u);
    if (i < dims[0] && j < 4u) {
        const float u0 = table[index * 4u + j];
        const float u1 = table[index * 4u + j + 1u];
        unit[i * 4u + j] = x0 < 0.0f ? -u0 : u0;
        unit[i * 4u + j + 1u] = x1 < 0.0f ? -u1 : u1;
    }
    """

    private static let residualSource = """
    \(lanes)
    const uint offset = 0u;
    uint primary = 0u;
    uint secondary = 0u;
    for (uint stage = 0; stage < 4u; ++stage) {
        const auto table = (stage & 1u) ? tableB : tableA;
        const auto bias = (stage & 1u) ? biasB : biasA;
        \(search)
        if (stage == 2u) primary = index;
        if (stage == 3u) secondary = index;
        if (stage < 3u && j < 4u) {
            q.thread_elements()[0] = x0 - table[index * 4u + j];
            q.thread_elements()[1] = x1 - table[index * 4u + j + 1u];
        }
    }
    if (i < dims[0] && j == 0u) codes[i] = primary | (secondary << 8u);
    if (i < dims[0] && j < 4u) {
        const uint a = primary * 4u + j;
        const uint b = (256u + secondary) * 4u + j;
        unit[i * 4u + j] = codebook[a] + codebook[b];
        unit[i * 4u + j + 1u] = codebook[a + 1u] + codebook[b + 1u];
    }
    """
}
