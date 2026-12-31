import BasaltCore
import Foundation
import Metal
import MLX

public struct Q4KMSLAuditReport: Sendable, Equatable {
    public let uses64BitPointerArithmetic: Bool
    public let noDivergentBarriers: Bool
    public let validThreadgroupBounds: Bool
    public let hasNoComments: Bool
    public let violations: [String]

    public var isPassed: Bool {
        violations.isEmpty
            && uses64BitPointerArithmetic
            && noDivergentBarriers
            && validThreadgroupBounds
            && hasNoComments
    }

    public init(
        uses64BitPointerArithmetic: Bool,
        noDivergentBarriers: Bool,
        validThreadgroupBounds: Bool,
        hasNoComments: Bool,
        violations: [String]
    ) {
        self.uses64BitPointerArithmetic = uses64BitPointerArithmetic
        self.noDivergentBarriers = noDivergentBarriers
        self.validThreadgroupBounds = validThreadgroupBounds
        self.hasNoComments = hasNoComments
        self.violations = violations
    }
}

public enum Q4KMSLAuditor: Sendable {
    private static let nonUniformIdentifiers: Set<String> = [
        "tid", "lane", "sg", "row0",
        "thread_position_in_threadgroup",
        "thread_index_in_simdgroup",
        "simdgroup_index_in_threadgroup",
    ]

    public static func audit(
        source: String,
        threadgroupSize: Int,
        threadgroupMemoryBytes: Int
    ) -> Q4KMSLAuditReport {
        var violations: [String] = []
        let commentIssues = checkComments(in: source)
        let pointerIssues = check64BitPointerArithmetic(in: source)
        let barrierIssues = checkDivergentBarriers(in: source)
        let boundIssues = checkThreadgroupBounds(
            in: source,
            threadgroupSize: threadgroupSize,
            threadgroupMemoryBytes: threadgroupMemoryBytes
        )
        violations.append(contentsOf: commentIssues)
        violations.append(contentsOf: pointerIssues)
        violations.append(contentsOf: barrierIssues)
        violations.append(contentsOf: boundIssues)
        return Q4KMSLAuditReport(
            uses64BitPointerArithmetic: pointerIssues.isEmpty,
            noDivergentBarriers: barrierIssues.isEmpty,
            validThreadgroupBounds: boundIssues.isEmpty,
            hasNoComments: commentIssues.isEmpty,
            violations: violations
        )
    }

    private static func checkComments(in source: String) -> [String] {
        var issues: [String] = []
        for (idx, line) in source.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
            if line.contains("//") || line.contains("/*") {
                issues.append("line \(idx + 1): comment token found in MSL source")
            }
        }
        return issues
    }

    private static func check64BitPointerArithmetic(in source: String) -> [String] {
        var issues: [String] = []
        let lines = source.split(separator: "\n", omittingEmptySubsequences: false)
        for (idx, rawLine) in lines.enumerated() {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard !line.isEmpty else { continue }
            if has32BitDevicePointerOffset(line) {
                issues.append("line \(idx + 1): 32-bit device pointer arithmetic detected")
            }
        }
        return issues
    }

    private static func has32BitDevicePointerOffset(_ line: String) -> Bool {
        let hasDevicePtr = line.contains("w +") || line.contains("blk +") || line.contains("ptr +")
        if hasDevicePtr {
            if line.contains("uint(") || line.contains("int(") { return true }
            if containsBare32BitLiteralOffset(line) { return true }
        }
        let has32BitBlockMul = (line.contains("uint(") || line.contains("int("))
            && (line.contains("* 144") || line.contains("* 256"))
            && !line.contains("ulong(")
        return has32BitBlockMul
    }

    private static func containsBare32BitLiteralOffset(_ line: String) -> Bool {
        if line.contains("* 144)") || line.contains("* 144;") { return true }
        let patterns = ["+ 4u", "+ 8u", "+ 12u", "+ 16u", "+ 32u", "* 144u", "* 256u"]
        for pattern in patterns {
            var searchStart = line.startIndex
            while let range = line.range(of: pattern, range: searchStart ..< line.endIndex) {
                let after = range.upperBound
                if after == line.endIndex || (line[after] != "l" && line[after] != "L") {
                    return true
                }
                searchStart = after
            }
        }
        return false
    }

    private static func checkDivergentBarriers(in source: String) -> [String] {
        var issues: [String] = []
        var scopeDivergent: [Bool] = []
        var sawNonUniformReturn = false
        let lines = source.split(separator: "\n", omittingEmptySubsequences: false)
        for (idx, rawLine) in lines.enumerated() {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.contains("threadgroup_barrier(") || line.contains("simdgroup_barrier(") {
                if scopeDivergent.contains(true) || isDivergentScopeHeader(line) {
                    issues.append("line \(idx + 1): barrier inside divergent control-flow scope")
                }
                if sawNonUniformReturn {
                    issues.append("line \(idx + 1): barrier after non-uniform early return")
                }
            }
            if line.contains("return;"), line.contains("if"), referencesNonUniformIdentifier(line) {
                sawNonUniformReturn = true
            }
            updateScopeStack(for: line, stack: &scopeDivergent)
        }
        return issues
    }

    private static func updateScopeStack(for line: String, stack: inout [Bool]) {
        let isDivergent = isDivergentScopeHeader(line)
        for ch in line {
            if ch == "}" {
                if !stack.isEmpty { stack.removeLast() }
            } else if ch == "{" {
                stack.append(isDivergent)
            }
        }
    }

    private static func isDivergentScopeHeader(_ line: String) -> Bool {
        if line.hasPrefix("if") || line.contains("} else") || line.hasPrefix("else") || line.hasPrefix("switch") {
            return true
        }
        if line.hasPrefix("for") || line.hasPrefix("while") {
            return referencesNonUniformIdentifier(line)
        }
        return false
    }

    private static func referencesNonUniformIdentifier(_ line: String) -> Bool {
        let tokens = line.split { !($0.isLetter || $0.isNumber || $0 == "_") }.map(String.init)
        return tokens.contains { nonUniformIdentifiers.contains($0) }
    }

    private static func checkThreadgroupBounds(
        in source: String,
        threadgroupSize: Int,
        threadgroupMemoryBytes: Int
    ) -> [String] {
        var issues: [String] = []
        if threadgroupSize <= 0 || threadgroupSize > Q4KDispatchPolicy.maxThreadgroupThreads {
            issues.append("threadgroupSize \(threadgroupSize) outside 1...\(Q4KDispatchPolicy.maxThreadgroupThreads)")
        }
        if threadgroupSize > 0 && !threadgroupSize.isMultiple(of: 32) {
            issues.append("threadgroupSize \(threadgroupSize) is not a multiple of simdgroup width 32")
        }
        if threadgroupMemoryBytes < 0 || threadgroupMemoryBytes > Q4KDispatchPolicy.maxThreadgroupMemoryBytes {
            issues.append("threadgroupMemoryBytes \(threadgroupMemoryBytes) exceeds 32768-byte limit")
        }
        if source.contains("threadgroup "), !source.contains("<= 32768") {
            issues.append("threadgroup shared memory declaration missing <= 32768 static_assert")
        }
        return issues
    }
}

public enum Q4KMatrixRowsQMMKernel: Sendable {
    public static let decodeM1KernelName = "q4k_decode_m1_simdgroup"
    public static let matrixRowsQMMKernelName = "q4k_matrix_rows_qmm"
    public static let kernelCategory = "gguf_q4k"

    public static let detectedGPUFamily: AppleGPUFamily = {
        guard let device = MTLCreateSystemDefaultDevice() else { return .unknown }
        return AppleGPUFamily.resolve(
            supportsApple7: device.supportsFamily(.apple7),
            supportsApple8: device.supportsFamily(.apple8),
            supportsApple9: device.supportsFamily(.apple9),
            supportsApple10: device.supportsFamily(.apple10)
        )
    }()

    private static let decodeM1Kernel = MLXFast.metalKernel(
        name: decodeM1KernelName,
        inputNames: ["x", "w"],
        outputNames: ["out"],
        source: decodeM1Source,
        header: headerSource,
        ensureRowContiguous: true
    )

    private static let matrixRowsQMMKernel = MLXFast.metalKernel(
        name: matrixRowsQMMKernelName,
        inputNames: ["x", "w"],
        outputNames: ["out"],
        source: matrixRowsQMMSource,
        header: headerSource,
        ensureRowContiguous: true
    )

    public static func auditBuiltInShaders() -> (decodeM1: Q4KMSLAuditReport, matrixRowsQMM: Q4KMSLAuditReport) {
        let decodeReport = Q4KMSLAuditor.audit(
            source: headerSource + "\n" + decodeM1Source,
            threadgroupSize: 128,
            threadgroupMemoryBytes: 0
        )
        let maxQMMBytes = 8 * Q4KDispatchPolicy.stagedRowStrideFloats * 4
        let qmmReport = Q4KMSLAuditor.audit(
            source: headerSource + "\n" + matrixRowsQMMSource,
            threadgroupSize: 128,
            threadgroupMemoryBytes: maxQMMBytes
        )
        return (decodeReport, qmmReport)
    }

    public static func plan(
        for x: MLXArray,
        packedWeights: MLXArray,
        gpuFamily: AppleGPUFamily? = nil
    ) -> Q4KDispatchDecision {
        guard let precision = activationPrecision(for: x.dtype) else {
            return .fallback(.unsupportedPrecision)
        }
        if let reason = inputError(x, packedWeights) { return .fallback(reason) }
        let columns = x.dim(-1)
        let outputs = packedWeights.dim(0)
        let rows = x.size / columns
        let request = Q4KDispatchRequest(
            rows: rows,
            outputs: outputs,
            columns: columns,
            precision: precision,
            gpuFamily: gpuFamily ?? detectedGPUFamily
        ).withGPUAvailable(Device.defaultDevice() == .gpu)
        return Q4KDispatchPolicy.select(request)
    }

    public static func matmul(
        _ x: MLXArray,
        packedWeights: MLXArray,
        gpuFamily: AppleGPUFamily? = nil,
        registry: NativeKernelStatusRegistry? = nil
    ) throws -> (output: MLXArray, decision: Q4KDispatchDecision) {
        let outputs = packedWeights.ndim > 0 ? packedWeights.dim(0) : 0
        let leading = x.ndim > 0 ? Array(x.shape.dropLast()) : []
        let outShape = leading + [outputs]
        let decision = plan(for: x, packedWeights: packedWeights, gpuFamily: gpuFamily)
        guard let plan = decision.plan else {
            let output = try fallbackMatmul(x, packedWeights: packedWeights, outShape: outShape)
            if let reason = decision.fallbackReason {
                (registry ?? .shared).recordKernelFallback(matrixRowsQMMKernelName, category: kernelCategory, reason: reason.rawValue)
            }
            return (output, decision)
        }
        let x2d = contiguous(x.reshaped(plan.rows, plan.columns))
        let w2d = contiguous(packedWeights.reshaped(plan.outputs, Int(plan.strides.rowByteStride)))
        let rawOut: MLXArray
        switch decision.variant {
        case .decodeM1SimdgroupBF16, .decodeM1Scalar:
            rawOut = runDecodeM1(x2d, packed: w2d, plan: plan)
            (registry ?? .shared).recordKernelHit(decodeM1KernelName, category: kernelCategory, uses64BitOffsets: true)
        case .batchedMatrixRowsQMM:
            rawOut = runMatrixRowsQMM(x2d, packed: w2d, plan: plan)
            (registry ?? .shared).recordKernelHit(matrixRowsQMMKernelName, category: kernelCategory, uses64BitOffsets: true)
        case .fallbackDequantMatmul:
            return (try fallbackMatmul(x, packedWeights: packedWeights, outShape: outShape), decision)
        }
        return (rawOut.reshaped(outShape), decision)
    }

    public static func linear(
        _ x: MLXArray,
        packedWeights: MLXArray,
        gpuFamily: AppleGPUFamily? = nil
    ) throws -> MLXArray {
        try matmul(x, packedWeights: packedWeights, gpuFamily: gpuFamily).output
    }

    public static func referenceMatmul(_ x: MLXArray, packedWeights: MLXArray) throws -> MLXArray {
        let outputs = packedWeights.ndim > 0 ? packedWeights.dim(0) : 0
        let leading = x.ndim > 0 ? Array(x.shape.dropLast()) : []
        let outShape = leading + [outputs]
        return try fallbackMatmul(x, packedWeights: packedWeights, outShape: outShape)
    }
}

extension Q4KMatrixRowsQMMKernel {
    private static func activationPrecision(for dtype: DType) -> Q4KActivationPrecision? {
        switch dtype {
        case .bfloat16: .bfloat16
        case .float16: .float16
        case .float32: .float32
        default: nil
        }
    }

    private static func runDecodeM1(_ x2d: MLXArray, packed: MLXArray, plan: Q4KDispatchPlan) -> MLXArray {
        decodeM1Kernel(
            [x2d, packed],
            template: [("T", x2d.dtype)],
            grid: (plan.grid.gridX, plan.grid.gridY, plan.grid.gridZ),
            threadGroup: (plan.grid.threadgroupX, plan.grid.threadgroupY, 1),
            outputShapes: [[1, plan.outputs]],
            outputDTypes: [x2d.dtype]
        )[0]
    }

    private static func runMatrixRowsQMM(_ x2d: MLXArray, packed: MLXArray, plan: Q4KDispatchPlan) -> MLXArray {
        matrixRowsQMMKernel(
            [x2d, packed],
            template: [("T", x2d.dtype), ("MT", plan.grid.rowTile)],
            grid: (plan.grid.gridX, plan.grid.gridY, plan.grid.gridZ),
            threadGroup: (plan.grid.threadgroupX, plan.grid.threadgroupY, 1),
            outputShapes: [[plan.rows, plan.outputs]],
            outputDTypes: [x2d.dtype]
        )[0]
    }

    private static func inputError(_ x: MLXArray, _ weights: MLXArray) -> Q4KDispatchFallbackReason? {
        guard x.ndim > 0, weights.ndim == 2, weights.dtype == .uint8,
              x.dim(-1) > 0, weights.dim(0) > 0 else { return .invalidDimensions }
        let columns = x.dim(-1)
        guard columns.isMultiple(of: Q4KDispatchPolicy.blockElements) else { return .unalignedK }
        let rowBytes = columns / Q4KDispatchPolicy.blockElements * Q4KDispatchPolicy.blockBytes
        guard weights.dim(1) == rowBytes else { return .packedByteLengthMismatch }
        guard x.size / columns <= Int(Int32.max) else { return .gridOverflow }
        return nil
    }

    private static func fallbackMatmul(_ x: MLXArray, packedWeights: MLXArray, outShape: [Int]) throws -> MLXArray {
        guard activationPrecision(for: x.dtype) != nil else { throw Q4KDispatchFallbackReason.unsupportedPrecision }
        if let reason = inputError(x, packedWeights) { throw reason }
        if x.size == 0 { return MLXArray.zeros(outShape, dtype: x.dtype) }
        let columns = x.dim(-1)
        let outputs = packedWeights.dim(0)
        let rows = x.size / columns
        let rawBytes = contiguous(packedWeights).asArray(UInt8.self)
        guard let dense = Q4KCPUReference.dequantizeMatrix(
            packedBytes: rawBytes,
            outputs: outputs,
            columns: columns
        ) else {
            throw Q4KDispatchFallbackReason.packedByteLengthMismatch
        }
        let wDense = MLXArray(dense, [outputs, columns])
        let x2d = x.reshaped(rows, columns).asType(.float32)
        let prod = MLX.matmul(x2d, wDense.T)
        let narrowed = x.dtype == .float16
            ? clip(prod, min: Float(-65504.0), max: Float(65504.0)).asType(.float16)
            : prod.asType(x.dtype)
        return narrowed.reshaped(outShape)
    }
}

extension Q4KMatrixRowsQMMKernel {
    public static let headerSource = BasaltMetalPrelude.header(
        features: [.math, .simdgroup, .nanMath, .templatedLoads],
        extra: helperMSL
    )

    private static let helperMSL = """
        template <typename OutT>
        inline OutT q4k_narrow(float v) {
            return static_cast<OutT>(v);
        }

        template <>
        inline half q4k_narrow<half>(float v) {
            if (basalt_is_nan(v)) { return static_cast<half>(v); }
            return static_cast<half>(metal::clamp(v, -65504.0f, 65504.0f));
        }

        inline void q4k_pair_scale_min(
            device const uchar* blk,
            uint pair_idx,
            thread float& d0,
            thread float& m0,
            thread float& d1,
            thread float& m1
        ) {
            const uchar4 h0 = uchar4(*(device const packed_uchar4*)blk);
            const float d = float(as_type<half>(ushort(uint(h0.x) | (uint(h0.y) << 8u))));
            const float dm = float(as_type<half>(ushort(uint(h0.z) | (uint(h0.w) << 8u))));
            const uchar4 lo4 = uchar4(*(device const packed_uchar4*)(blk + 4ul));
            const uchar4 md4 = uchar4(*(device const packed_uchar4*)(blk + 8ul));
            const uchar4 hi4 = uchar4(*(device const packed_uchar4*)(blk + 12ul));
            uint s0 = 0u, s1 = 0u, mn0 = 0u, mn1 = 0u;
            if (pair_idx == 0u) {
                s0 = uint(lo4.x) & 63u;
                s1 = uint(lo4.y) & 63u;
                mn0 = uint(md4.x) & 63u;
                mn1 = uint(md4.y) & 63u;
            } else if (pair_idx == 1u) {
                s0 = uint(lo4.z) & 63u;
                s1 = uint(lo4.w) & 63u;
                mn0 = uint(md4.z) & 63u;
                mn1 = uint(md4.w) & 63u;
            } else if (pair_idx == 2u) {
                s0 = (uint(hi4.x) & 15u) | ((uint(lo4.x) & 192u) >> 2u);
                s1 = (uint(hi4.y) & 15u) | ((uint(lo4.y) & 192u) >> 2u);
                mn0 = (uint(hi4.x) >> 4u) | ((uint(md4.x) & 192u) >> 2u);
                mn1 = (uint(hi4.y) >> 4u) | ((uint(md4.y) & 192u) >> 2u);
            } else {
                s0 = (uint(hi4.z) & 15u) | ((uint(lo4.z) & 192u) >> 2u);
                s1 = (uint(hi4.w) & 15u) | ((uint(lo4.w) & 192u) >> 2u);
                mn0 = (uint(hi4.z) >> 4u) | ((uint(md4.z) & 192u) >> 2u);
                mn1 = (uint(hi4.w) >> 4u) | ((uint(md4.w) & 192u) >> 2u);
            }
            d0 = d * float(s0);
            m0 = -dm * float(mn0);
            d1 = d * float(s1);
            m1 = -dm * float(mn1);
        }
        """

    public static let decodeM1Source = """
        const ulong M = ulong(uint(x_shape[0]));
        const ulong N = ulong(uint(w_shape[0]));
        const ulong K = ulong(uint(x_shape[1]));
        const ulong blocks = K >> 8ul;
        if (M == 0ul || N == 0ul || blocks == 0ul) { return; }

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong row0 = (ulong(threadgroup_position_in_grid.y) * 4ul + ulong(sg)) * 4ul;
        if (row0 >= N) { return; }

        const uint pair_idx = lane >> 3u;
        const uint off = (lane & 7u) * 4u;
        const ulong q_off = 16ul + ulong(pair_idx) * 32ul + ulong(off);

        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (ulong block = 0ul; block < blocks; ++block) {
            const ulong col = block * 256ul + ulong(pair_idx) * 64ul + ulong(off);
            const float4 xl = basalt_load_f32x4(x, col);
            const float4 xh = basalt_load_f32x4(x, col + 32ul);

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const ulong n = metal::min(row0 + ulong(r), N - 1ul);
                device const uchar* blk = w + (n * blocks + block) * 144ul;
                float d0 = 0.0f, m0 = 0.0f, d1 = 0.0f, m1 = 0.0f;
                q4k_pair_scale_min(blk, pair_idx, d0, m0, d1, m1);
                const uchar4 q = uchar4(*(device const packed_uchar4*)(blk + q_off));
                const float4 wl = fma(float4(d0), float4(q & uchar(15)), float4(m0));
                const float4 wh = fma(float4(d1), float4(q >> uchar(4)), float4(m1));
                acc[r] += dot(wl, xl) + dot(wh, xh);
            }
        }

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const float sum = simd_sum(acc[r]);
            if (lane == 0u && row0 + ulong(r) < N) {
                out[row0 + ulong(r)] = q4k_narrow<T>(sum);
            }
        }
        """

    public static let matrixRowsQMMSource = """
        const ulong M = ulong(uint(x_shape[0]));
        const ulong N = ulong(uint(w_shape[0]));
        const ulong K = ulong(uint(x_shape[1]));
        const ulong blocks = K >> 8ul;
        static_assert(MT == 4 || MT == 8, "expected MT in {4, 8}");
        const ulong tg_row0 = ulong(threadgroup_position_in_grid.y) * 16ul;
        const ulong m_base = ulong(threadgroup_position_in_grid.z) * ulong(MT);
        if (M == 0ul || N == 0ul || blocks == 0ul || tg_row0 >= N || m_base >= M) { return; }

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        const ulong row0 = tg_row0 + ulong(sg) * 4ul;

        const uint pair_idx = lane >> 3u;
        const uint off = (lane & 7u) * 4u;
        const ulong q_off = 16ul + ulong(pair_idx) * 32ul + ulong(off);
        const uint col_lo = pair_idx * 64u + off;
        const uint col_hi = col_lo + 32u;

        threadgroup float xs[uint(MT) * 260u];
        static_assert(sizeof(xs) <= 32768, "TG > 32KB");

        float acc[MT][4];
        #pragma unroll
        for (uint t = 0u; t < uint(MT); ++t) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                acc[t][r] = 0.0f;
            }
        }

        for (ulong block = 0ul; block < blocks; ++block) {
            const ulong block_col = block * 256ul;
            for (uint i = tid; i < uint(MT) * 64u; i += 128u) {
                const uint rx = i >> 6u;
                const uint c4 = (i & 63u) << 2u;
                const ulong m_row = m_base + ulong(rx);
                const uint x_dst = rx * 260u + c4;
                if (m_row < M) {
                    const float4 xv = basalt_load_f32x4(x, m_row * K + block_col + ulong(c4));
                    xs[x_dst] = xv.x;
                    xs[x_dst + 1u] = xv.y;
                    xs[x_dst + 2u] = xv.z;
                    xs[x_dst + 3u] = xv.w;
                } else {
                    xs[x_dst] = 0.0f;
                    xs[x_dst + 1u] = 0.0f;
                    xs[x_dst + 2u] = 0.0f;
                    xs[x_dst + 3u] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const ulong n = metal::min(row0 + ulong(r), N - 1ul);
                device const uchar* blk = w + (n * blocks + block) * 144ul;
                float d0 = 0.0f, m0 = 0.0f, d1 = 0.0f, m1 = 0.0f;
                q4k_pair_scale_min(blk, pair_idx, d0, m0, d1, m1);
                const uchar4 q = uchar4(*(device const packed_uchar4*)(blk + q_off));
                const float4 wl = fma(float4(d0), float4(q & uchar(15)), float4(m0));
                const float4 wh = fma(float4(d1), float4(q >> uchar(4)), float4(m1));
                #pragma unroll
                for (uint t = 0u; t < uint(MT); ++t) {
                    const uint base_x = t * 260u;
                    const float4 xl = float4(
                        xs[base_x + col_lo],
                        xs[base_x + col_lo + 1u],
                        xs[base_x + col_lo + 2u],
                        xs[base_x + col_lo + 3u]
                    );
                    const float4 xh = float4(
                        xs[base_x + col_hi],
                        xs[base_x + col_hi + 1u],
                        xs[base_x + col_hi + 2u],
                        xs[base_x + col_hi + 3u]
                    );
                    acc[t][r] += dot(wl, xl) + dot(wh, xh);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint t = 0u; t < uint(MT); ++t) {
            const ulong out_m = m_base + ulong(t);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float sum = simd_sum(acc[t][r]);
                const ulong out_n = row0 + ulong(r);
                if (lane == 0u && out_m < M && out_n < N) {
                    out[out_m * N + out_n] = q4k_narrow<T>(sum);
                }
            }
        }
        """
}
