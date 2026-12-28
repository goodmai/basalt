import BasaltCore
import MLX

struct PackedLookup4: Sendable {
    let name: String
    let table: [Float]
    private let decode: MLXFast.MLXFastKernel
    private let prefill: MLXFast.MLXFastKernel

    init(name: String, table: [Float]) {
        self.name = name
        self.table = table
        let lut = table.map { String($0) + "f" }.joined(separator: ", ")
        let paired = table.count == 256
        let qmv = paired ? NF4MetalSource.makeQMV(index: "lamq_edge(word, uint(j))") : NF4MetalSource.qmv
        let edges = paired ? Self.edge : ""
        decode = MLXFast.metalKernel(
            name: "basalt_\(name)_qmv", inputNames: ["x", "w", "scales"], outputNames: ["out"],
            source: qmv, header: "#include <metal_simdgroup>\n\(edges)\nconstant float NF4_LUT[\(table.count)] = { \(lut) };"
        )
        let levels = "constant float NF4_PREFILL_LUT[\(table.count)] = { \(lut) };"
        let header = paired
            ? NF4MetalPrefillSource.makeHeader(lut: levels, unpack8: Self.edge + "\n" + Self.unpackEdges)
            : NF4MetalPrefillSource.makeHeader(lut: levels)
        prefill = MLXFast.metalKernel(
            name: "basalt_\(name)_prefill_gemm", inputNames: ["x", "w", "scales", "meta"], outputNames: ["out"],
            source: NF4MetalPrefillSource.gemm, header: header, ensureRowContiguous: true
        )
    }

    private static let edge = """
        inline uint lamq_edge(uint word, uint j) {
            uint shift = j * 4u;
            uint previous = ((word << 4u) >> shift) & 15u;
            return (previous << 4u) | ((word >> shift) & 15u);
        }
        """

    private static let unpackEdges = """
        inline void nf4_prefill_unpack8(uint word, float scale, threadgroup float* dst) {
            for (uint j = 0u; j < 8u; ++j) {
                dst[j] = NF4_PREFILL_LUT[lamq_edge(word, j)] * scale;
            }
        }
        """

    func project(
        _ x: MLXArray, codes: MLXArray, scales: MLXArray, groupSize: Int, training: Bool,
        registry: NativeKernelStatusRegistry
    ) -> MLXArray {
        guard !training, Device.defaultDevice() == .gpu,
              let plan = plan(x, codes: codes, scales: scales, groupSize: groupSize) else {
            if !training, Device.defaultDevice() == .gpu, table.count == 256 {
                let mode = x.ndim > 0 && x.dim(-1) == x.size ? "qmv" : "prefill_gemm"
                registry.recordKernelFallback("basalt_\(name)_\(mode)", category: name, reason: "unsupported packed projection layout")
            }
            let weights = NF4Metal.lookupValues(codes, scales: scales, groupSize: groupSize, dtype: x.dtype, table: table)
            return MLX.matmul(x, weights.T)
        }
        if plan.rows == 1 {
            registry.recordKernelHit("basalt_\(name)_qmv", category: name)
            return NF4Metal.lookupDecode(x, codes: codes, scales: scales, groupSize: groupSize, kernel: decode)
        }
        registry.recordKernelHit("basalt_\(name)_prefill_gemm", category: name)
        return NF4Metal.lookupPrefill(
            x.reshaped(plan.rows, plan.inputs), codes: codes, scales: scales, plan: plan, kernel: prefill
        ).reshaped(Array(x.shape.dropLast()) + [plan.outputs])
    }

    private func plan(_ x: MLXArray, codes: MLXArray, scales: MLXArray, groupSize: Int) -> NF4PrefillPlan? {
        guard x.ndim > 0, NF4Metal.dtypes.contains(x.dtype), codes.dtype == .uint32,
              codes.ndim == 2, scales.dtype == .float32, groupSize > 0,
              groupSize.isMultiple(of: 8), table.count == 16 || table.count == 256 else { return nil }
        let inputs = x.dim(-1)
        let outputs = codes.dim(0)
        guard inputs > 0, inputs.isMultiple(of: 32), inputs.isMultiple(of: groupSize),
              codes.dim(1) == inputs / 8, scales.shape == [outputs, inputs / groupSize] else { return nil }
        let rows = x.size / inputs
        guard NF4Metal.validatedPrefillBounds(rows: rows, outputs: outputs, inputs: inputs, groupSize: groupSize) else {
            return nil
        }
        return NF4PrefillPlan(rows: rows, outputs: outputs, inputs: inputs, groupSize: groupSize, dtype: x.dtype)
    }
}
