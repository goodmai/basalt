import Foundation
import MLX
import MLXNN

public struct MoEWsumShortConv4Result {
    public let output: MLXArray
    public let convState: MLXArray

    public init(output: MLXArray, convState: MLXArray) {
        self.output = output
        self.convState = convState
    }
}

public struct MoEWsumShortConv4Spec {
    public let convState: MLXArray?
    public let convWeight: MLXArray
    public let convBias: MLXArray?
    public let residual: MLXArray?
    public let applySiLU: Bool

    public init(
        convState: MLXArray? = nil,
        convWeight: MLXArray,
        convBias: MLXArray? = nil,
        residual: MLXArray? = nil,
        applySiLU: Bool = false
    ) {
        self.convState = convState
        self.convWeight = convWeight
        self.convBias = convBias
        self.residual = residual
        self.applySiLU = applySiLU
    }
}

public enum WHT16ScaleMode: Sendable, Equatable {
    case none
    case preTransform
    case postTransform
}

private struct ParsedMoEConv4 {
    let batch: Int
    let steps: Int
    let experts: Int
    let channels: Int
    let outputShape: [Int]
    let dtypesEligible: Bool

    static func parse(
        expertOutputs: MLXArray,
        weights: MLXArray,
        spec: MoEWsumShortConv4Spec,
        supported: Set<DType>
    ) -> ParsedMoEConv4? {
        guard expertOutputs.ndim == 3 || expertOutputs.ndim == 4 else { return nil }
        let isSeq = expertOutputs.ndim == 4
        let batch = expertOutputs.dim(0)
        let steps = isSeq ? expertOutputs.dim(1) : 1
        let experts = isSeq ? expertOutputs.dim(2) : expertOutputs.dim(1)
        let channels = expertOutputs.dim(-1)
        let expectedWeights = isSeq ? [batch, steps, experts] : [batch, experts]
        let outputShape = isSeq ? [batch, steps, channels] : [batch, channels]
        guard weights.shape == expectedWeights,
              convWeightMatches(spec.convWeight, channels: channels),
              optionalShapesMatch(spec: spec, batch: batch, channels: channels, outputShape: outputShape)
        else { return nil }
        let dtypesEligible = allDTypesSupported(
            [
                expertOutputs.dtype, weights.dtype, spec.convWeight.dtype,
                spec.convState?.dtype, spec.convBias?.dtype, spec.residual?.dtype,
            ],
            supported: supported
        )
        return ParsedMoEConv4(
            batch: batch,
            steps: steps,
            experts: experts,
            channels: channels,
            outputShape: outputShape,
            dtypesEligible: dtypesEligible
        )
    }

    private static func convWeightMatches(_ convWeight: MLXArray, channels: Int) -> Bool {
        (convWeight.ndim == 2 && convWeight.shape == [channels, 4])
            || (convWeight.ndim == 3 && convWeight.shape == [channels, 4, 1])
    }

    private static func optionalShapesMatch(
        spec: MoEWsumShortConv4Spec,
        batch: Int,
        channels: Int,
        outputShape: [Int]
    ) -> Bool {
        let stateOK = spec.convState.map { $0.shape == [batch, 3, channels] } ?? true
        let biasOK = spec.convBias.map { $0.shape == [channels] } ?? true
        let resOK = spec.residual.map { $0.shape == outputShape } ?? true
        return stateOK && biasOK && resOK
    }

    private static func allDTypesSupported(_ dtypes: [DType?], supported: Set<DType>) -> Bool {
        dtypes.allSatisfy { $0.map { supported.contains($0) } ?? true }
    }

    var canDispatchMetal: Bool {
        batch > 0 && steps > 0 && experts > 0 && channels > 0
            && batch <= Int(Int32.max) && steps <= Int(Int32.max)
            && experts <= Int(Int32.max) && channels <= Int(Int32.max)
            && dtypesEligible
    }
}

private struct ParsedWHT16 {
    let rows: Int
    let width: Int
    let numBlocks: Int
    let scales: MLXArray?
    let scalePerRow: Bool
    let numGroups: Int
    let groupSize: Int
    let dtypesEligible: Bool

    static func parse(
        x: MLXArray,
        quantGroupScales: MLXArray?,
        scaleMode: WHT16ScaleMode,
        supported: Set<DType>
    ) -> ParsedWHT16? {
        guard x.ndim >= 1, x.size > 0 else { return nil }
        let width = x.dim(-1)
        guard width > 0, width.isMultiple(of: 16) else { return nil }
        let rows = x.size / width
        guard rows > 0 else { return nil }
        var resolvedScales: MLXArray?
        var perRow = false
        var numGroups = 1
        var groupSize = width
        if scaleMode != .none, let sc = quantGroupScales {
            if sc.ndim == 1 {
                numGroups = sc.dim(0)
            } else if (sc.ndim == 2 && sc.dim(0) == rows)
                || (sc.ndim == x.ndim && Array(sc.shape.dropLast()) == Array(x.shape.dropLast()))
            {
                perRow = true
                numGroups = sc.dim(-1)
            } else {
                return nil
            }
            guard numGroups > 0, width.isMultiple(of: numGroups) else { return nil }
            groupSize = width / numGroups
            resolvedScales = sc
        }
        let dtypesOK = supported.contains(x.dtype)
            && (resolvedScales.map { supported.contains($0.dtype) } ?? true)
        return ParsedWHT16(
            rows: rows,
            width: width,
            numBlocks: width / 16,
            scales: resolvedScales,
            scalePerRow: perRow,
            numGroups: numGroups,
            groupSize: groupSize,
            dtypesEligible: dtypesOK
        )
    }

    var canDispatchMetal: Bool {
        let totalBlocks = rows * numBlocks
        return rows <= Int(Int32.max) && width <= Int(Int32.max)
            && totalBlocks > 0 && totalBlocks <= Int(Int32.max / 16)
            && dtypesEligible
    }
}

public enum LAMQFusedMoEConvAndWHT16 {
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    public static let convKernelSize = 4
    public static let convStateSteps = 3
    public static let whtBlockSize = 16

    public static func moeWsumShortConv4Residual(
        expertOutputs: MLXArray,
        weights: MLXArray,
        spec: MoEWsumShortConv4Spec,
        useMetal: Bool = true
    ) -> MoEWsumShortConv4Result {
        guard useMetal,
              Device.defaultDevice() == .gpu,
              let parsed = ParsedMoEConv4.parse(
                  expertOutputs: expertOutputs,
                  weights: weights,
                  spec: spec,
                  supported: supportedDTypes
              ),
              parsed.canDispatchMetal
        else {
            return referenceMoEWsumShortConv4Residual(
                expertOutputs: expertOutputs,
                weights: weights,
                spec: spec
            )
        }
        let outType = expertOutputs.dtype
        let dummy = MLXArray.zeros([1], dtype: outType)
        let expIn = contiguous(expertOutputs).reshaped(parsed.batch, parsed.steps, parsed.experts, parsed.channels)
        let wIn = contiguous(weights).reshaped(parsed.batch, parsed.steps, parsed.experts)
        let stIn = spec.convState.map { contiguous($0).reshaped(parsed.batch, convStateSteps, parsed.channels) } ?? dummy
        let cwIn = contiguous(spec.convWeight).reshaped(parsed.channels, convKernelSize)
        let biasIn = spec.convBias.map { contiguous($0).reshaped(parsed.channels) } ?? dummy
        let resIn = spec.residual.map { contiguous($0).reshaped(parsed.batch, parsed.steps, parsed.channels) } ?? dummy
        let dims = MLXArray([
            Int32(parsed.batch), Int32(parsed.steps), Int32(parsed.experts), Int32(parsed.channels),
            spec.convState != nil ? 1 : 0, spec.convBias != nil ? 1 : 0,
            spec.residual != nil ? 1 : 0, spec.applySiLU ? 1 : 0,
        ])
        let threads = min(256, max(32, ((parsed.channels + 31) / 32) * 32))
        let groupsX = (parsed.channels + threads - 1) / threads
        let outputs = moeWsumShortConv4Kernel(
            [expIn, wIn, stIn, cwIn, biasIn, resIn, dims],
            template: [("T", outType)],
            grid: (groupsX * threads, parsed.batch, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[parsed.batch, parsed.steps, parsed.channels], [parsed.batch, convStateSteps, parsed.channels]],
            outputDTypes: [outType, outType]
        )
        return MoEWsumShortConv4Result(output: outputs[0].reshaped(parsed.outputShape), convState: outputs[1])
    }

    public static func referenceMoEWsumShortConv4Residual(
        expertOutputs: MLXArray,
        weights: MLXArray,
        spec: MoEWsumShortConv4Spec
    ) -> MoEWsumShortConv4Result {
        let dtypes = [
            expertOutputs.dtype, weights.dtype, spec.convWeight.dtype,
            spec.convState?.dtype, spec.convBias?.dtype, spec.residual?.dtype,
        ]
        if Device.defaultDevice() == .gpu, dtypes.contains(.float64) {
            return Device.withDefaultDevice(.cpu) {
                referenceMoEWsumShortConv4Residual(expertOutputs: expertOutputs, weights: weights, spec: spec)
            }
        }
        guard let parsed = ParsedMoEConv4.parse(
            expertOutputs: expertOutputs,
            weights: weights,
            spec: spec,
            supported: supportedDTypes
        ), parsed.batch > 0, parsed.steps > 0, parsed.channels > 0 else {
            return emptyMoEConv4Fallback(expertOutputs: expertOutputs, spec: spec)
        }
        let outType = expertOutputs.dtype
        let xF32: MLXArray
        if parsed.experts > 0 {
            let expF32 = expertOutputs.asType(.float32).reshaped(parsed.batch, parsed.steps, parsed.experts, parsed.channels)
            let wF32 = expandedDimensions(weights.asType(.float32).reshaped(parsed.batch, parsed.steps, parsed.experts), axis: -1)
            xF32 = sum(expF32 * wF32, axis: -2)
        } else {
            xF32 = MLXArray.zeros([parsed.batch, parsed.steps, parsed.channels], dtype: .float32)
        }
        let prevF32 = spec.convState?.asType(.float32).reshaped(parsed.batch, convStateSteps, parsed.channels)
            ?? MLXArray.zeros([parsed.batch, convStateSteps, parsed.channels], dtype: .float32)
        let window = concatenated([prevF32, xF32], axis: 1)
        let taps = spec.convWeight.asType(.float32).reshaped(parsed.channels, convKernelSize)
        var acc = window[0..., 0 ..< parsed.steps, 0...] * taps[0..., 0]
        for tap in 1 ..< convKernelSize {
            acc = acc + window[0..., tap ..< (tap + parsed.steps), 0...] * taps[0..., tap]
        }
        if let bias = spec.convBias {
            acc = acc + bias.asType(.float32).reshaped(1, 1, parsed.channels)
        }
        if spec.applySiLU {
            acc = MLXNN.silu(acc)
        }
        if let residual = spec.residual {
            acc = acc + residual.asType(.float32).reshaped(parsed.batch, parsed.steps, parsed.channels)
        }
        let nextState = window[0..., parsed.steps ..< (parsed.steps + convStateSteps), 0...].asType(outType)
        return MoEWsumShortConv4Result(output: acc.reshaped(parsed.outputShape).asType(outType), convState: nextState)
    }

    public static func registerOnlyWHT16(
        _ x: MLXArray,
        normalized: Bool = true,
        quantGroupScales: MLXArray? = nil,
        scaleMode: WHT16ScaleMode = .postTransform,
        useMetal: Bool = true
    ) -> MLXArray {
        guard useMetal,
              Device.defaultDevice() == .gpu,
              let parsed = ParsedWHT16.parse(
                  x: x,
                  quantGroupScales: quantGroupScales,
                  scaleMode: scaleMode,
                  supported: supportedDTypes
              ),
              parsed.canDispatchMetal
        else {
            return referenceWHT16(
                x,
                normalized: normalized,
                quantGroupScales: quantGroupScales,
                scaleMode: scaleMode
            )
        }
        let totalBlocks = parsed.rows * parsed.numBlocks
        let threads = totalBlocks <= 2 ? 32 : (totalBlocks <= 8 ? 128 : 256)
        let halfWarpsPerTG = threads / whtBlockSize
        let groups = (totalBlocks + halfWarpsPerTG - 1) / halfWarpsPerTG
        let dims = MLXArray([
            Int32(parsed.rows), Int32(parsed.width), Int32(parsed.numBlocks),
            Int32(parsed.scales != nil ? 1 : 0), Int32(parsed.scalePerRow ? 1 : 0),
            Int32(parsed.numGroups), Int32(parsed.groupSize),
            Int32(normalized ? 1 : 0), Int32(scaleMode == .preTransform ? 1 : 0),
        ])
        let scIn = parsed.scales.map { contiguous($0).reshaped(-1) } ?? MLXArray.zeros([1], dtype: .float32)
        let xIn = contiguous(x).reshaped(parsed.rows, parsed.width)
        let out = registerOnlyWHT16Kernel(
            [xIn, scIn, dims],
            template: [("T", x.dtype)],
            grid: (groups * threads, 1, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[parsed.rows, parsed.width]],
            outputDTypes: [x.dtype]
        )[0]
        return out.reshaped(x.shape)
    }

    public static func referenceWHT16(
        _ x: MLXArray,
        normalized: Bool = true,
        quantGroupScales: MLXArray? = nil,
        scaleMode: WHT16ScaleMode = .postTransform
    ) -> MLXArray {
        if Device.defaultDevice() == .gpu, (x.dtype == .float64 || quantGroupScales?.dtype == .float64) {
            return Device.withDefaultDevice(.cpu) {
                referenceWHT16(
                    x,
                    normalized: normalized,
                    quantGroupScales: quantGroupScales,
                    scaleMode: scaleMode
                )
            }
        }
        guard let parsed = ParsedWHT16.parse(
            x: x,
            quantGroupScales: quantGroupScales,
            scaleMode: scaleMode,
            supported: supportedDTypes
        ) else {
            return x
        }
        var cur = x.asType(.float32)
        if scaleMode == .preTransform, let sc = parsed.scales {
            cur = applyGroupScales(cur, scales: sc, parsed: parsed, outputShape: x.shape)
        }
        let h16 = hadamard16Matrix()
        var transformed = matmul(cur.reshaped(-1, whtBlockSize), h16)
        if normalized {
            transformed = transformed * Float(0.25)
        }
        transformed = transformed.reshaped(x.shape)
        if scaleMode == .postTransform, let sc = parsed.scales {
            transformed = applyGroupScales(transformed, scales: sc, parsed: parsed, outputShape: x.shape)
        }
        return transformed.asType(x.dtype)
    }
}

private extension LAMQFusedMoEConvAndWHT16 {
    static func emptyMoEConv4Fallback(
        expertOutputs: MLXArray,
        spec: MoEWsumShortConv4Spec
    ) -> MoEWsumShortConv4Result {
        guard expertOutputs.ndim >= 3 else {
            let emptyState = spec.convState ?? MLXArray.zeros([0, convStateSteps, 0], dtype: expertOutputs.dtype)
            return MoEWsumShortConv4Result(output: MLXArray.zeros([0], dtype: expertOutputs.dtype), convState: emptyState)
        }
        let isSeq = expertOutputs.ndim == 4
        let batch = max(0, expertOutputs.dim(0))
        let channels = max(0, expertOutputs.dim(-1))
        let outShape = isSeq ? [batch, max(0, expertOutputs.dim(1)), channels] : [batch, channels]
        let state = spec.convState ?? MLXArray.zeros([batch, convStateSteps, channels], dtype: expertOutputs.dtype)
        return MoEWsumShortConv4Result(output: MLXArray.zeros(outShape, dtype: expertOutputs.dtype), convState: state)
    }

    static func hadamard16Matrix() -> MLXArray {
        var values = [Float](repeating: 1.0, count: 256)
        for row in 0 ..< 16 {
            for col in 0 ..< 16 {
                if !((row & col).nonzeroBitCount.isMultiple(of: 2)) {
                    values[row * 16 + col] = -1.0
                }
            }
        }
        return MLXArray(values, [16, 16])
    }

    static func applyGroupScales(
        _ x: MLXArray,
        scales: MLXArray,
        parsed: ParsedWHT16,
        outputShape: [Int]
    ) -> MLXArray {
        let sc = scales.asType(.float32).reshaped(parsed.scalePerRow ? parsed.rows : 1, parsed.numGroups, 1)
        return (x.reshaped(parsed.rows, parsed.numGroups, parsed.groupSize) * sc).reshaped(outputShape)
    }
}

private enum LAMQFusedMoEConvAndWHT16MSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        template <typename P>
        inline float lamq_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline int lamq_load_i(P ptr, ulong idx) {
            return int(ptr[idx]);
        }

        inline float lamq_safe_silu(float x) {
            if (x >= 0.0f) {
                return x / (1.0f + metal::exp(-x));
            }
            if (x < -88.0f) {
                return 0.0f;
            }
            const float e = metal::exp(x);
            return x * (e / (1.0f + e));
        }

        inline float lamq_wht16_halfwarp(float v, int hl) {
            #pragma unroll
            for (int h = 1; h < 16; h <<= 1) {
                const float other = simd_shuffle_xor(v, ushort(h));
                v = other + (((hl & h) != 0) ? -v : v);
            }
            return v;
        }
        """

    static let moeConv4Source = """
        const ulong d = ulong(thread_position_in_grid.x);
        const ulong b = ulong(threadgroup_position_in_grid.y);
        const int S = lamq_load_i(dims, 1ul);
        const int K = lamq_load_i(dims, 2ul);
        const int D = lamq_load_i(dims, 3ul);
        if (d >= ulong(D)) { return; }

        const int has_state = lamq_load_i(dims, 4ul);
        const int has_bias = lamq_load_i(dims, 5ul);
        const int has_res = lamq_load_i(dims, 6ul);
        const int use_silu = lamq_load_i(dims, 7ul);

        const ulong D_u = ulong(D);
        const ulong K_u = ulong(K);
        const ulong S_u = ulong(S);
        const ulong st_base = b * 3ul * D_u + d;

        float p0 = (has_state != 0) ? lamq_load_f(conv_state, st_base) : 0.0f;
        float p1 = (has_state != 0) ? lamq_load_f(conv_state, st_base + D_u) : 0.0f;
        float p2 = (has_state != 0) ? lamq_load_f(conv_state, st_base + 2ul * D_u) : 0.0f;

        const ulong w_base = d * 4ul;
        const float cw0 = lamq_load_f(conv_w, w_base);
        const float cw1 = lamq_load_f(conv_w, w_base + 1ul);
        const float cw2 = lamq_load_f(conv_w, w_base + 2ul);
        const float cw3 = lamq_load_f(conv_w, w_base + 3ul);
        const float cb = (has_bias != 0) ? lamq_load_f(conv_bias, d) : 0.0f;

        const ulong t_base = b * S_u;
        for (int s = 0; s < S; ++s) {
            const ulong t = t_base + ulong(s);
            const ulong wk_base = t * K_u;
            float acc_sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                const ulong ku = ulong(k);
                const float wk = lamq_load_f(weights, wk_base + ku);
                if (wk != 0.0f) {
                    const float yv = lamq_load_f(experts, (wk_base + ku) * D_u + d);
                    acc_sum = fma(wk, yv, acc_sum);
                }
            }
            float conv_v = cb;
            conv_v = fma(p0, cw0, conv_v);
            conv_v = fma(p1, cw1, conv_v);
            conv_v = fma(p2, cw2, conv_v);
            conv_v = fma(acc_sum, cw3, conv_v);
            float act_v = (use_silu != 0) ? lamq_safe_silu(conv_v) : conv_v;
            const ulong out_idx = t * D_u + d;
            if (has_res != 0) {
                act_v += lamq_load_f(residual, out_idx);
            }
            out[out_idx] = static_cast<T>(act_v);
            p0 = p1;
            p1 = p2;
            p2 = acc_sum;
        }

        next_state[st_base] = static_cast<T>(p0);
        next_state[st_base + D_u] = static_cast<T>(p1);
        next_state[st_base + 2ul * D_u] = static_cast<T>(p2);
        """

    static let wht16Source = """
        const ulong tid_x = ulong(thread_position_in_grid.x);
        const ulong block_id = tid_x >> 4ul;
        const int lane = int(thread_index_in_simdgroup);
        const int hl = lane & 15;

        const int rows = lamq_load_i(dims, 0ul);
        const int width = lamq_load_i(dims, 1ul);
        const int num_blocks = lamq_load_i(dims, 2ul);
        const int has_scale = lamq_load_i(dims, 3ul);
        const int scale_per_row = lamq_load_i(dims, 4ul);
        const int num_groups = lamq_load_i(dims, 5ul);
        const int group_size = lamq_load_i(dims, 6ul);
        const int normalized = lamq_load_i(dims, 7ul);
        const int scale_pre = lamq_load_i(dims, 8ul);

        const ulong total_blocks = ulong(rows) * ulong(num_blocks);
        const bool active = block_id < total_blocks;

        float v = 0.0f;
        float sc = 1.0f;
        ulong elem_idx = 0ul;

        if (active) {
            const ulong nb_u = ulong(num_blocks);
            const ulong row = block_id / nb_u;
            const ulong blk = block_id - row * nb_u;
            const ulong col = blk * 16ul + ulong(hl);
            elem_idx = row * ulong(width) + col;
            v = lamq_load_f(inp, elem_idx);
            if (has_scale != 0) {
                const ulong grp = col / ulong(group_size);
                const ulong sc_idx = (scale_per_row != 0) ? (row * ulong(num_groups) + grp) : grp;
                sc = lamq_load_f(scales, sc_idx);
            }
            if (has_scale != 0 && scale_pre != 0) {
                v *= sc;
            }
        }

        v = lamq_wht16_halfwarp(v, hl);

        if (active) {
            const float norm_factor = (normalized != 0) ? 0.25f : 1.0f;
            v *= norm_factor;
            if (has_scale != 0 && scale_pre == 0) {
                v *= sc;
            }
            out[elem_idx] = static_cast<T>(v);
        }
        """
}

private let moeWsumShortConv4Kernel = MLXFast.metalKernel(
    name: "lamq_moe_wsum_short_conv4_residual",
    inputNames: ["experts", "weights", "conv_state", "conv_w", "conv_bias", "residual", "dims"],
    outputNames: ["out", "next_state"],
    source: LAMQFusedMoEConvAndWHT16MSL.moeConv4Source,
    header: LAMQFusedMoEConvAndWHT16MSL.header,
    ensureRowContiguous: true
)

private let registerOnlyWHT16Kernel = MLXFast.metalKernel(
    name: "lamq_register_only_wht16",
    inputNames: ["inp", "scales", "dims"],
    outputNames: ["out"],
    source: LAMQFusedMoEConvAndWHT16MSL.wht16Source,
    header: LAMQFusedMoEConvAndWHT16MSL.header,
    ensureRowContiguous: true
)
