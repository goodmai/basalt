import BasaltCore
import Foundation
import MLX
import MLXNN

public struct LearnedLevelsWeights {
    public let codes: MLXArray
    public let scales: MLXArray
    public let biases: MLXArray?
    public let levels: MLXArray
    public let groupSize: Int

    public init(
        codes: MLXArray,
        scales: MLXArray,
        biases: MLXArray? = nil,
        levels: MLXArray,
        groupSize: Int = 64
    ) {
        self.codes = codes
        self.scales = scales
        self.biases = biases
        self.levels = levels
        self.groupSize = groupSize
    }
}

public enum LearnedLevelsMetal {
    public static let method = "macaq-lv"
    public static let groupSizes: Set<Int> = [32, 64, 128]
    public static let dtypes: Set<DType> = [.float16, .bfloat16, .float32]
    public static let levelCount = 16
    public static let maxKernelRows = 16

    private static func onCPUIfFloat64<T>(_ dtypes: [DType?], _ body: () -> T) -> T {
        Device.defaultDevice() == .gpu && dtypes.contains(.float64) ? Device.withDefaultDevice(.cpu, body) : body()
    }

    public static func quantized(
        _ weight: MLXArray,
        levels: MLXArray,
        groupSize: Int = 64
    ) -> LearnedLevelsWeights {
        onCPUIfFloat64([weight.dtype, levels.dtype]) {
            precondition(groupSizes.contains(groupSize), "LearnedLevels groupSize must be 32, 64, or 128")
            let columns = weight.dim(-1)
            precondition(weight.ndim >= 2 && columns % groupSize == 0, "LearnedLevels input dimension \(columns) must be divisible by \(groupSize)")
            precondition(levels.ndim == 1 && levels.dim(0) == levelCount, "LearnedLevels table must have shape [16]")
            let leading = Array(weight.shape.dropLast())
            let groups = weight.asType(.float32).reshaped(-1, groupSize)
            let lv = levels.asType(.float32)
            let lvMin = lv.min().item(Float.self)
            let lvMax = lv.max().item(Float.self)
            let lvSpan = max(lvMax - lvMin, 1e-6)
            let gMin = groups.min(axis: -1, keepDims: true)
            let gMax = groups.max(axis: -1, keepDims: true)
            let rawScale = (gMax - gMin) / lvSpan
            let scales = minimum(rawScale, Float(Float16.greatestFiniteMagnitude)).asType(.bfloat16)
            let scaleF = scales.asType(.float32)
            let biases = (gMin - scaleF * lvMin).asType(.bfloat16)
            let biasF = biases.asType(.float32)
            let safeScale = which(scaleF .> 1e-12, scaleF, 1)
            let normalized = (groups - biasF) / safeScale
            let totalGroups = groups.dim(0)
            let chunkGroups = 2048
            let lvTable = lv.reshaped(1, 1, levelCount)
            var codeChunks: [MLXArray] = []
            codeChunks.reserveCapacity((totalGroups + chunkGroups - 1) / chunkGroups)
            for start in stride(from: 0, to: totalGroups, by: chunkGroups) {
                let end = min(totalGroups, start + chunkGroups)
                let slice = normalized[start ..< end]
                let diff = abs(slice.expandedDimensions(axis: -1) - lvTable)
                codeChunks.append(argMin(diff, axis: -1).asType(.uint32))
            }
            let codes = codeChunks.count == 1 ? codeChunks[0] : concatenated(codeChunks, axis: 0)
            let shifts = MLXArray((0 ..< 8).map { UInt32(1) << UInt32(4 * $0) })
            let packed = (codes.reshaped(-1, 8) * shifts).sum(axis: -1).asType(.uint32)
            return LearnedLevelsWeights(
                codes: packed.reshaped(leading + [columns / 8]),
                scales: scales.reshaped(leading + [columns / groupSize]),
                biases: biases.reshaped(leading + [columns / groupSize]),
                levels: levels.asType(.bfloat16),
                groupSize: groupSize
            )
        }
    }

    public static func dequantized(_ weights: LearnedLevelsWeights, dtype: DType? = nil) -> MLXArray {
        onCPUIfFloat64([weights.codes.dtype, weights.scales.dtype, weights.biases?.dtype, weights.levels.dtype, dtype]) {
            let leading = weights.codes.ndim > 0 ? Array(weights.codes.shape.dropLast()) : []
            let words = weights.codes.ndim > 0 ? weights.codes.dim(-1) : 0
            let columns = words * 8
            guard weights.codes.size > 0, columns > 0, weights.groupSize > 0 else {
                return MLXArray.zeros(leading + [columns], dtype: dtype ?? weights.scales.dtype)
            }
            let groups = columns / weights.groupSize
            let shifts = MLXArray((0 ..< 8).map { UInt32(4 * $0) }).reshaped(Array(repeating: 1, count: weights.codes.ndim) + [8])
            let nibbles = ((weights.codes.expandedDimensions(axis: -1) >> shifts) & UInt32(15))
                .asType(.int32)
                .reshaped(leading + [groups, weights.groupSize])
            let table = weights.levels.asType(.float32)
            let values: MLXArray
            if table.ndim == 2, weights.codes.ndim == 3 {
                let experts = weights.codes.dim(0)
                let offsets = (MLXArray(0 ..< experts).asType(.int32) * Int32(levelCount)).reshaped(experts, 1, 1, 1)
                values = table.reshaped(-1).take(nibbles + offsets)
            } else {
                values = table.reshaped(-1).take(nibbles)
            }
            var restored = values * weights.scales.asType(.float32).expandedDimensions(axis: -1)
            if let biases = weights.biases {
                restored = restored + biases.asType(.float32).expandedDimensions(axis: -1)
            }
            return restored.reshaped(leading + [columns]).asType(dtype ?? weights.scales.dtype)
        }
    }

    public static func matmul(
        _ x: MLXArray,
        weights: LearnedLevelsWeights,
        training: Bool = false
    ) -> MLXArray {
        onCPUIfFloat64([x.dtype, weights.codes.dtype, weights.scales.dtype, weights.biases?.dtype, weights.levels.dtype]) {
            let inputs = weights.codes.ndim > 0 ? weights.codes.dim(-1) * 8 : 0
            let outputs = weights.codes.ndim > 0 ? weights.codes.dim(0) : 0
            let leading = x.ndim > 0 ? Array(x.shape.dropLast()) : []
            guard x.ndim >= 1, inputs > 0, outputs > 0, x.size > 0 else {
                return MLXArray.zeros(leading + [max(0, outputs)], dtype: x.dtype)
            }
            guard x.dim(-1) == inputs, weights.scales.ndim >= 2, weights.scales.dim(-1) * weights.groupSize == inputs else {
                return fallbackDenseMatmul(x, weights: weights)
            }
            let rows = x.size / inputs
            guard canUseDenseKernel(x: x, weights: weights, rows: rows, outputs: outputs, training: training) else {
                return fallbackDenseMatmul(x, weights: weights)
            }
            if rows > 8 {
                let x2d = x.reshaped(rows, inputs)
                let head = matmul(x2d[0 ..< 8], weights: weights, training: false)
                let tail = matmul(x2d[8 ..< rows], weights: weights, training: false)
                return concatenated([head, tail], axis: 0).reshaped(leading + [outputs])
            }
            return runDenseQmvKernel(x: x.reshaped(rows, inputs), weights: weights, rows: rows, outputs: outputs)
                .reshaped(leading + [outputs])
        }
    }

    public static func gatherMatmul(
        _ x: MLXArray,
        weights: LearnedLevelsWeights,
        rhsIndices: MLXArray,
        training: Bool = false
    ) -> MLXArray {
        onCPUIfFloat64([x.dtype, weights.codes.dtype, weights.scales.dtype, weights.biases?.dtype, weights.levels.dtype, rhsIndices.dtype]) {
            let xBatch = x.ndim >= 2 ? Array(x.shape.dropLast(2)) : []
            let batchShape = BasaltMetalSubstrate.broadcastShape(xBatch, rhsIndices.shape) ?? rhsIndices.shape
            let batch = batchShape.reduce(1, *)
            let inputs = weights.codes.ndim > 0 ? weights.codes.dim(-1) * 8 : 0
            let outputs = weights.codes.ndim >= 2 ? weights.codes.dim(1) : 0
            let rows = x.ndim >= 2 ? x.dim(-2) : 0
            guard batch > 0, x.size > 0, rhsIndices.size > 0, rows > 0, outputs > 0, inputs > 0,
                  BasaltMetalSubstrate.broadcastShape(xBatch, rhsIndices.shape) != nil,
                  weights.codes.ndim == 3, weights.scales.ndim == 3,
                  weights.codes.dim(0) > 0, x.dim(-1) == inputs, weights.scales.dim(-1) * weights.groupSize == inputs else {
                return MLXArray.zeros(batchShape + [max(0, rows), max(0, outputs)], dtype: x.dtype)
            }
            let xExpanded = x.shape == (batchShape + [rows, inputs]) ? x : broadcast(x, to: batchShape + [rows, inputs])
            let idxExpanded = rhsIndices.shape == batchShape ? rhsIndices : broadcast(rhsIndices, to: batchShape)
            guard canUseGatherKernel(x: x, weights: weights, rows: rows, outputs: outputs, training: training) else {
                return gatherMatmulFallback(xExpanded, weights: weights, rhsIndices: idxExpanded)
            }
            if rows > 8 {
                let x3d = xExpanded.reshaped(batch, rows, inputs)
                let head = runGatherQmvKernel(x: x3d[0..., 0 ..< 8, 0...], weights: weights, indices: idxExpanded, batch: batch, rows: 8)
                let tail = runGatherQmvKernel(x: x3d[0..., 8 ..< rows, 0...], weights: weights, indices: idxExpanded, batch: batch, rows: rows - 8)
                return concatenated([head, tail], axis: 1).reshaped(batchShape + [rows, outputs])
            }
            return runGatherQmvKernel(x: xExpanded.reshaped(batch, rows, inputs), weights: weights, indices: idxExpanded, batch: batch, rows: rows)
                .reshaped(batchShape + [rows, outputs])
        }
    }
}

private extension LearnedLevelsMetal {
    static func canUseDenseKernel(
        x: MLXArray, weights: LearnedLevelsWeights, rows: Int, outputs: Int, training: Bool
    ) -> Bool {
        guard Device.defaultDevice() == .gpu, !training, rows <= maxKernelRows,
              groupSizes.contains(weights.groupSize), dtypes.contains(x.dtype),
              weights.codes.dtype == .uint32, dtypes.contains(weights.scales.dtype),
              dtypes.contains(weights.levels.dtype), weights.codes.ndim == 2,
              weights.scales.ndim == 2, weights.scales.dim(0) == outputs,
              weights.levels.ndim == 1, weights.levels.dim(0) == levelCount else {
            return false
        }
        if let biases = weights.biases {
            return biases.ndim == 2 && biases.shape == weights.scales.shape && dtypes.contains(biases.dtype)
        }
        return true
    }

    static func canUseGatherKernel(
        x: MLXArray, weights: LearnedLevelsWeights, rows: Int, outputs: Int, training: Bool
    ) -> Bool {
        guard Device.defaultDevice() == .gpu, !training, rows <= maxKernelRows,
              groupSizes.contains(weights.groupSize), dtypes.contains(x.dtype),
              weights.codes.dtype == .uint32, dtypes.contains(weights.scales.dtype),
              dtypes.contains(weights.levels.dtype), weights.scales.dim(0) == weights.codes.dim(0),
              weights.scales.dim(1) == outputs else {
            return false
        }
        let levelsOK = (weights.levels.ndim == 1 && weights.levels.dim(0) == levelCount)
            || (weights.levels.ndim == 2 && weights.levels.dim(0) == weights.codes.dim(0) && weights.levels.dim(1) == levelCount)
        guard levelsOK else { return false }
        if let biases = weights.biases {
            return biases.ndim == 3 && biases.shape == weights.scales.shape && dtypes.contains(biases.dtype)
        }
        return true
    }

    static func runDenseQmvKernel(
        x: MLXArray, weights: LearnedLevelsWeights, rows: Int, outputs: Int
    ) -> MLXArray {
        let rowGroups = (outputs + 3) / 4
        let tgRows = min(max(1, rowGroups), 2)
        let paddedGroups = ((rowGroups + tgRows - 1) / tgRows) * tgRows
        let hasBias = weights.biases != nil ? 1 : 0
        let biasBuf = weights.biases ?? MLXArray.zeros([1, 1], dtype: weights.scales.dtype)
        return learnedLevelsQmvKernel(
            [x, weights.codes, weights.scales, biasBuf, weights.levels],
            template: [("T", x.dtype), ("G", weights.groupSize), ("M", rows), ("HAS_BIAS", hasBias)],
            grid: (32, paddedGroups, 1),
            threadGroup: (32, tgRows, 1),
            outputShapes: [[rows, outputs]],
            outputDTypes: [x.dtype]
        )[0]
    }

    static func runGatherQmvKernel(
        x: MLXArray, weights: LearnedLevelsWeights, indices: MLXArray, batch: Int, rows: Int
    ) -> MLXArray {
        let outputs = weights.codes.dim(1)
        let rowGroups = (outputs + 3) / 4
        let tgRows = min(max(1, rowGroups), 2)
        let paddedGroups = ((rowGroups + tgRows - 1) / tgRows) * tgRows
        let hasBias = weights.biases != nil ? 1 : 0
        let perExpertLevels = weights.levels.ndim == 2 ? 1 : 0
        let biasBuf = weights.biases ?? MLXArray.zeros([1, 1, 1], dtype: weights.scales.dtype)
        return learnedLevelsGatherQmvKernel(
            [x, weights.codes, weights.scales, biasBuf, weights.levels, indices.asType(.int64).reshaped(batch)],
            template: [
                ("T", x.dtype), ("G", weights.groupSize), ("M", rows),
                ("HAS_BIAS", hasBias), ("PER_EXPERT_LV", perExpertLevels),
            ],
            grid: (32, paddedGroups, batch),
            threadGroup: (32, tgRows, 1),
            outputShapes: [[batch, rows, outputs]],
            outputDTypes: [x.dtype]
        )[0]
    }

    static func fallbackDenseMatmul(_ x: MLXArray, weights: LearnedLevelsWeights) -> MLXArray {
        let inexact = x.dtype.isFloatingPoint || x.dtype.isComplex
        let cType: DType = inexact ? x.dtype : .float32
        let dense = dequantized(weights, dtype: cType)
        let out = MLX.matmul(inexact ? x : x.asType(.float32), dense.T)
        return inexact ? out : out.asType(x.dtype)
    }

    static func gatherMatmulFallback(
        _ xExpanded: MLXArray,
        weights: LearnedLevelsWeights,
        rhsIndices: MLXArray
    ) -> MLXArray {
        let batchShape = rhsIndices.shape
        let batch = rhsIndices.size
        let rows = xExpanded.dim(-2)
        let numExperts = weights.codes.dim(0)
        let outputs = weights.codes.dim(1)
        let inputs = weights.codes.dim(2) * 8
        let picks = rhsIndices.reshaped(batch).asType(.int64).asArray(Int64.self)
        let x3D = xExpanded.reshaped(batch, rows, inputs)
        let pieces = picks.enumerated().map { idx, expert -> MLXArray in
            guard expert >= 0, expert < Int64(numExperts) else {
                return MLXArray.zeros([1, rows, outputs], dtype: xExpanded.dtype)
            }
            let e = Int(expert)
            let lv = weights.levels.ndim == 2 ? weights.levels[e] : weights.levels
            let slice = LearnedLevelsWeights(
                codes: weights.codes[e],
                scales: weights.scales[e],
                biases: weights.biases.map { $0[e] },
                levels: lv,
                groupSize: weights.groupSize
            )
            return fallbackDenseMatmul(x3D[idx], weights: slice).expandedDimensions(axis: 0)
        }
        return concatenated(pieces, axis: 0).reshaped(batchShape + [rows, outputs])
    }
}

extension LearnedLevelsMetal {
    private static let logger = BasaltLogger(module: "learned-levels")

    static var envDisabled: Bool {
        ProcessInfo.processInfo.environment["BASALT_LEARNED_LEVELS_KERNEL"] == "0"
    }

    static func installIfEnabled(in model: Module, enabled: Bool = false) {
        let useKernel = enabled || !envDisabled
        let (count, downgradedActivations) = install(in: model, enabled: useKernel)
        guard count > 0 else { return }
        if useKernel {
            logger.info("Learned-levels Metal kernel (#929): \(count) MACaQ 4-bit learned-level layers use fused LUT qmv/qmm/gather kernels")
        } else {
            logger.warn("Learned-levels Metal kernel disabled via BASALT_LEARNED_LEVELS_KERNEL=0: \(count) layers will run through dequantized fallback")
        }
        if downgradedActivations > 0 {
            logger.warn("Learned-levels layers do not support w4a8/w4a4 activation quantization: \(downgradedActivations) layers run in fp16 activations")
        }
    }

    @discardableResult
    package static func install(in model: Module, enabled: Bool = true) -> (layers: Int, downgradedActivations: Int) {
        var count = 0
        var downgraded = 0
        let leaves = model.leafModules().flattened().map(\.1)
        for module in leaves.isEmpty ? [model] : leaves {
            if let layer = module as? MACaQQuantizedLinear, layer.levels != nil {
                layer.useLearnedLevelsKernel = enabled
                count += 1
                if layer.activationMode != .fp16 { downgraded += 1 }
            } else if let layer = module as? MACaQSwitchLinear, layer.levels != nil {
                layer.useLearnedLevelsKernel = enabled
                count += 1
            }
        }
        return (count, downgraded)
    }
}

private enum LearnedLevelsMetalSource {
    static let header = """
        #include <metal_simdgroup>
        template <typename T>
        inline float basalt_lv_dot8(uint32_t word, thread const float* x, const device T* lut) {
            return float(lut[word & 15u]) * x[0]
                + float(lut[(word >> 4) & 15u]) * x[1]
                + float(lut[(word >> 8) & 15u]) * x[2]
                + float(lut[(word >> 12) & 15u]) * x[3]
                + float(lut[(word >> 16) & 15u]) * x[4]
                + float(lut[(word >> 20) & 15u]) * x[5]
                + float(lut[(word >> 24) & 15u]) * x[6]
                + float(lut[word >> 28]) * x[7];
        }
        """

    static let qmv = """
        constexpr int R = 4;
        const uint lane = uint(thread_index_in_simdgroup);
        const uint n0 = uint(thread_position_in_grid.y) * uint(R);
        const uint K = uint(x_shape[1]);
        const uint N = uint(w_shape[0]);
        const uint KW = uint(w_shape[1]);
        const uint KW2 = KW >> 1;
        const uint KG = uint(scales_shape[1]);
        if (n0 >= N) { return; }
        const device uint2* w2ptr = reinterpret_cast<const device uint2*>(w);
        float acc[M][R];
        for (int m = 0; m < M; m++) {
            for (int r = 0; r < R; r++) { acc[m][r] = 0.0f; }
        }
        for (uint k16 = lane; k16 < KW2; k16 += 32u) {
            float xv[M][16];
            float xsum[M];
            for (int m = 0; m < M; m++) {
                const size_t xOff = size_t(m) * size_t(K) + size_t(k16) * 16u;
                float s16 = 0.0f;
                for (int j = 0; j < 16; j++) {
                    const float v = float(x[xOff + size_t(j)]);
                    xv[m][j] = v;
                    s16 += v;
                }
                xsum[m] = s16;
            }
            const uint g = (k16 * 16u) / uint(G);
            for (int r = 0; r < R; r++) {
                const uint n = n0 + uint(r);
                if (n >= N) { break; }
                const uint2 w2 = w2ptr[size_t(n) * size_t(KW2) + size_t(k16)];
                const size_t sgOff = size_t(n) * size_t(KG) + size_t(g);
                const float s = float(scales[sgOff]);
                const float b = HAS_BIAS ? float(biases[sgOff]) : 0.0f;
                for (int m = 0; m < M; m++) {
                    const float p = basalt_lv_dot8(w2.x, xv[m], levels) + basalt_lv_dot8(w2.y, xv[m] + 8, levels);
                    acc[m][r] += HAS_BIAS ? (p * s + xsum[m] * b) : (p * s);
                }
            }
        }
        for (int r = 0; r < R; r++) {
            const uint n = n0 + uint(r);
            if (n >= N) { break; }
            for (int m = 0; m < M; m++) {
                const float sum = simd_sum(acc[m][r]);
                if (lane == 0u) { out[size_t(m) * size_t(N) + size_t(n)] = T(sum); }
            }
        }
        """

    static let gatherQmv = """
        constexpr int R = 4;
        const uint lane = uint(thread_index_in_simdgroup);
        const uint n0 = uint(thread_position_in_grid.y) * uint(R);
        const uint bIdx = uint(thread_position_in_grid.z);
        const uint K = uint(x_shape[2]);
        const int64_t E = int64_t(w_shape[0]);
        const uint N = uint(w_shape[1]);
        const uint KW = uint(w_shape[2]);
        const uint KW2 = KW >> 1;
        const uint KG = uint(scales_shape[2]);
        if (n0 >= N) { return; }
        const int64_t expert = idx[bIdx];
        if (expert < 0 || expert >= E) {
            if (lane == 0u) {
                for (int r = 0; r < R; r++) {
                    const uint n = n0 + uint(r);
                    if (n >= N) { break; }
                    for (int m = 0; m < M; m++) {
                        out[(size_t(bIdx) * size_t(M) + size_t(m)) * size_t(N) + size_t(n)] = T(0.0f);
                    }
                }
            }
            return;
        }
        const auto lvPtr = levels + (PER_EXPERT_LV ? size_t(expert) * 16u : 0u);
        const device uint2* w2ptr = reinterpret_cast<const device uint2*>(w) + size_t(expert) * size_t(N) * size_t(KW2);
        const size_t sBase = size_t(expert) * size_t(N) * size_t(KG);
        const size_t xBase = size_t(bIdx) * size_t(M) * size_t(K);
        float acc[M][R];
        for (int m = 0; m < M; m++) {
            for (int r = 0; r < R; r++) { acc[m][r] = 0.0f; }
        }
        for (uint k16 = lane; k16 < KW2; k16 += 32u) {
            float xv[M][16];
            float xsum[M];
            for (int m = 0; m < M; m++) {
                const size_t xOff = xBase + size_t(m) * size_t(K) + size_t(k16) * 16u;
                float s16 = 0.0f;
                for (int j = 0; j < 16; j++) {
                    const float v = float(x[xOff + size_t(j)]);
                    xv[m][j] = v;
                    s16 += v;
                }
                xsum[m] = s16;
            }
            const uint g = (k16 * 16u) / uint(G);
            for (int r = 0; r < R; r++) {
                const uint n = n0 + uint(r);
                if (n >= N) { break; }
                const uint2 w2 = w2ptr[size_t(n) * size_t(KW2) + size_t(k16)];
                const size_t sgOff = sBase + size_t(n) * size_t(KG) + size_t(g);
                const float s = float(scales[sgOff]);
                const float b = HAS_BIAS ? float(biases[sgOff]) : 0.0f;
                for (int m = 0; m < M; m++) {
                    const float p = basalt_lv_dot8(w2.x, xv[m], lvPtr) + basalt_lv_dot8(w2.y, xv[m] + 8, lvPtr);
                    acc[m][r] += HAS_BIAS ? (p * s + xsum[m] * b) : (p * s);
                }
            }
        }
        for (int r = 0; r < R; r++) {
            const uint n = n0 + uint(r);
            if (n >= N) { break; }
            for (int m = 0; m < M; m++) {
                const float sum = simd_sum(acc[m][r]);
                if (lane == 0u) {
                    out[(size_t(bIdx) * size_t(M) + size_t(m)) * size_t(N) + size_t(n)] = T(sum);
                }
            }
        }
        """
}

private let learnedLevelsQmvKernel = MLXFast.metalKernel(
    name: "basalt_learned_levels_qmv",
    inputNames: ["x", "w", "scales", "biases", "levels"],
    outputNames: ["out"],
    source: LearnedLevelsMetalSource.qmv,
    header: LearnedLevelsMetalSource.header
)

private let learnedLevelsGatherQmvKernel = MLXFast.metalKernel(
    name: "basalt_learned_levels_gather_qmv",
    inputNames: ["x", "w", "scales", "biases", "levels", "idx"],
    outputNames: ["out"],
    source: LearnedLevelsMetalSource.gatherQmv,
    header: LearnedLevelsMetalSource.header
)
