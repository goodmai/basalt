import BasaltCore
import Foundation
import MLX

package enum VectorCodebookV2Dispatch {
    package static let telemetryCategory = "macaq_vq_v2"
    package static let qmvKernelName = "basalt_vq_v2_qmv"
    package static let qmmKernelName = "basalt_vq_v2_qmm"
    package static let gatherQmvKernelName = "basalt_vq_v2_gather_qmv"
    package static let gatherQmmKernelName = "basalt_vq_v2_gather_qmm"

    @TaskLocal private static var scopedRegistry: NativeKernelStatusRegistry?

    package static func withStatusRegistry<R>(
        _ registry: NativeKernelStatusRegistry,
        _ body: () throws -> R
    ) rethrows -> R {
        try $scopedRegistry.withValue(registry, operation: body)
    }

    package static func withStatusRegistry<R>(
        _ registry: NativeKernelStatusRegistry,
        _ body: () async throws -> R
    ) async rethrows -> R {
        try await $scopedRegistry.withValue(registry) { try await body() }
    }

    struct DensePlan: Sendable, Equatable {
        let rows: Int
        let outputs: Int
        let columns: Int
        let wordsPerRow: Int
        let groups: Int
        let cbEntries: Int
        let layoutCode: Int
        let groupSize: Int
        let dtype: DType
        let lutF32: Bool
        let nTiles: Int
        let mTiles: Int
    }

    struct GatherPlan: Sendable, Equatable {
        let batch: Int
        let rows: Int
        let outputs: Int
        let columns: Int
        let experts: Int
        let wordsPerRow: Int
        let groups: Int
        let cbEntries: Int
        let cbStride: Int
        let perExpert: Bool
        let layoutCode: Int
        let groupSize: Int
        let dtype: DType
        let lutF32: Bool
        let nTiles: Int
        let mTiles: Int
    }

    struct GatherGeometry: Sendable, Equatable {
        let batchShape: [Int]
        let batch: Int
        let rows: Int
        let outputs: Int
        let inputs: Int
    }

    enum CommonCheck: Sendable {
        case ok(layoutCode: Int, wordsPerRow: Int, groups: Int)
        case fail(String?)
    }

    enum Admission<P: Sendable>: Sendable {
        case admitted(P)
        case rejected(String?)
    }

    private static func onCPUIfFloat64<T>(_ dtypes: [DType?], _ body: () -> T) -> T {
        Device.defaultDevice() == .gpu && dtypes.contains(.float64)
            ? Device.withDefaultDevice(.cpu, body)
            : body()
    }

    package static func matmul(
        _ x: MLXArray,
        weights: VectorCodebookV2Weights,
        training: Bool = false
    ) -> MLXArray {
        onCPUIfFloat64([x.dtype, weights.codes.dtype, weights.scales.dtype, weights.codebook.dtype]) {
            let leading = x.ndim > 0 ? Array(x.shape.dropLast()) : []
            let outputs = weights.codes.ndim >= 2 ? weights.codes.dim(0) : 0
            let inputs = weights.columns
            guard x.ndim >= 1, inputs > 0, outputs > 0, x.size > 0 else {
                return MLXArray.zeros(leading + [max(0, outputs)], dtype: x.dtype)
            }
            guard x.dim(-1) == inputs else {
                return fallbackDense(x, weights: weights, training: training, reason: "input_dim_mismatch")
            }
            if weights.layout == .singleU16 {
                guard let legacy = legacyWeights(weights, rank: 2) else {
                    return fallbackDense(x, weights: weights, training: training, reason: "legacy_shape_mismatch")
                }
                return VectorCodebookMetal.matmul(x, weights: legacy, training: training)
            }
            let rows = x.size / inputs
            switch evaluateDense(x: x, weights: weights, rows: rows, outputs: outputs, training: training) {
            case .admitted(let plan):
                return executeDense(x: x.reshaped(rows, inputs), weights: weights, plan: plan)
                    .reshaped(leading + [outputs])
            case .rejected(let reason):
                return fallbackDense(x, weights: weights, training: training, reason: reason)
            }
        }
    }

    package static func gatherMatmul(
        _ x: MLXArray,
        weights: VectorCodebookV2Weights,
        rhsIndices: MLXArray,
        training: Bool = false
    ) -> MLXArray {
        onCPUIfFloat64([x.dtype, weights.codes.dtype, weights.scales.dtype, weights.codebook.dtype, rhsIndices.dtype]) {
            if weights.layout == .singleU16, let legacy = legacyWeights(weights, rank: 3) {
                return VectorCodebookMetal.gatherMatmul(
                    x, weights: legacy, rhsIndices: rhsIndices, training: training)
            }
            let geo = gatherGeometry(x: x, weights: weights, rhsIndices: rhsIndices)
            guard let (xExpanded, idxExpanded) = prepareGatherInputs(
                x: x, weights: weights, rhsIndices: rhsIndices, geo: geo
            ) else {
                return MLXArray.zeros(geo.batchShape + [max(0, geo.rows), max(0, geo.outputs)], dtype: x.dtype)
            }
            switch evaluateGather(x: xExpanded, weights: weights, geo: geo, training: training) {
            case .admitted(let plan):
                return executeGather(
                    x: xExpanded.reshaped(geo.batch, geo.rows, geo.inputs),
                    weights: weights,
                    indices: idxExpanded,
                    plan: plan
                ).reshaped(geo.batchShape + [geo.rows, geo.outputs])
            case .rejected(let reason):
                return fallbackGather(
                    xExpanded, weights: weights, rhsIndices: idxExpanded, training: training, reason: reason
                )
            }
        }
    }
}

extension VectorCodebookV2Dispatch {
    private static func gatherGeometry(
        x: MLXArray,
        weights: VectorCodebookV2Weights,
        rhsIndices: MLXArray
    ) -> GatherGeometry {
        let xBatch = x.ndim >= 2 ? Array(x.shape.dropLast(2)) : []
        let batchShape = BasaltMetalSubstrate.broadcastShape(xBatch, rhsIndices.shape) ?? rhsIndices.shape
        let outputs = weights.codes.ndim >= 2 ? weights.codes.dim(1) : 0
        let rows = x.ndim >= 2 ? x.dim(-2) : 0
        return GatherGeometry(
            batchShape: batchShape,
            batch: batchShape.reduce(1, *),
            rows: rows,
            outputs: outputs,
            inputs: weights.columns
        )
    }

    private static func prepareGatherInputs(
        x: MLXArray,
        weights: VectorCodebookV2Weights,
        rhsIndices: MLXArray,
        geo: GatherGeometry
    ) -> (xExpanded: MLXArray, idxExpanded: MLXArray)? {
        let xBatch = x.ndim >= 2 ? Array(x.shape.dropLast(2)) : []
        guard geo.batch > 0, x.size > 0, rhsIndices.size > 0,
              geo.rows > 0, geo.outputs > 0, geo.inputs > 0,
              BasaltMetalSubstrate.broadcastShape(xBatch, rhsIndices.shape) != nil,
              weights.codes.ndim == 3, weights.scales.ndim == 3,
              weights.codes.dim(0) > 0, x.dim(-1) == geo.inputs else {
            return nil
        }
        let targetXShape = geo.batchShape + [geo.rows, geo.inputs]
        let xExpanded = x.shape == targetXShape ? x : broadcast(x, to: targetXShape)
        let idxExpanded = rhsIndices.shape == geo.batchShape ? rhsIndices : broadcast(rhsIndices, to: geo.batchShape)
        return (xExpanded, idxExpanded)
    }

    private static func layoutCode(for layout: MACaQVQLayout) -> Int? {
        switch layout {
        case .singleU16: nil
        case .singleU8: 0
        case .residual2x8: 1
        case .dim2U8: 2
        case .sign4U8: 3
        case .sign4U9: 4
        }
    }

    private static func denseCodebookEntries(for codebook: MLXArray, layout: MACaQVQLayout) -> Int? {
        switch layout {
        case .singleU16: nil
        case .singleU8, .sign4U8: codebook.shape == [256, 4] ? 256 : nil
        case .residual2x8: codebook.shape == [2, 256, 4] ? 256 : nil
        case .dim2U8: codebook.shape == [256, 2] ? 256 : nil
        case .sign4U9: codebook.shape == [512, 4] ? 512 : nil
        }
    }

    private static func gatherCodebookSpec(
        for codebook: MLXArray,
        layout: MACaQVQLayout,
        experts: Int
    ) -> (entries: Int, stride: Int, perExpert: Bool)? {
        if let entries = denseCodebookEntries(for: codebook, layout: layout) {
            return (entries, 0, false)
        }
        switch layout {
        case .singleU16: return nil
        case .singleU8, .sign4U8: return codebook.shape == [experts, 256, 4] ? (256, 1024, true) : nil
        case .residual2x8: return codebook.shape == [experts, 2, 256, 4] ? (256, 2048, true) : nil
        case .dim2U8: return codebook.shape == [experts, 256, 2] ? (256, 512, true) : nil
        case .sign4U9: return codebook.shape == [experts, 512, 4] ? (512, 2048, true) : nil
        }
    }

    private static func validateCommon(
        x: MLXArray,
        weights: VectorCodebookV2Weights,
        training: Bool
    ) -> CommonCheck {
        if training { return .fail(nil) }
        guard Device.defaultDevice() == .gpu else { return .fail("cpu_device") }
        guard !VectorCodebookMetal.envDisabled else { return .fail("env_disabled") }
        guard let code = layoutCode(for: weights.layout) else { return .fail("unsupported_layout") }
        guard VectorCodebookMetal.groupSizes.contains(weights.groupSize) else {
            return .fail("unsupported_group_size")
        }
        guard hasSupportedDTypes(x: x, weights: weights) else { return .fail("unsupported_dtype") }
        guard weights.columns > 0,
              weights.columns.isMultiple(of: weights.groupSize),
              weights.columns.isMultiple(of: weights.layout.vectorDim),
              let expectedWords = try? weights.layout.physicalWordsPerRow(columns: weights.columns) else {
            return .fail("invalid_column_alignment")
        }
        return .ok(layoutCode: code, wordsPerRow: expectedWords, groups: weights.columns / weights.groupSize)
    }

    private static func hasSupportedDTypes(x: MLXArray, weights: VectorCodebookV2Weights) -> Bool {
        VectorCodebookMetal.dtypes.contains(x.dtype)
            && weights.codes.dtype == .uint32
            && VectorCodebookMetal.dtypes.contains(weights.scales.dtype)
            && VectorCodebookMetal.dtypes.contains(weights.codebook.dtype)
    }
}

extension VectorCodebookV2Dispatch {
    private static func evaluateDense(
        x: MLXArray,
        weights: VectorCodebookV2Weights,
        rows: Int,
        outputs: Int,
        training: Bool
    ) -> Admission<DensePlan> {
        let code: Int, words: Int, groups: Int
        switch validateCommon(x: x, weights: weights, training: training) {
        case .ok(let c, let w, let g): (code, words, groups) = (c, w, g)
        case .fail(let reason): return .rejected(reason)
        }
        guard weights.codes.shape == [outputs, words],
              weights.scales.shape == [outputs, groups] else {
            return .rejected("shape_mismatch")
        }
        guard let cbEntries = denseCodebookEntries(for: weights.codebook, layout: weights.layout) else {
            return .rejected("codebook_shape_mismatch")
        }
        guard !hasDenseOverflow(
            rows: rows, outputs: outputs, columns: weights.columns, words: words, groups: groups
        ) else {
            return .rejected("offset_overflow")
        }
        let nTiles = (outputs + 15) / 16
        let mTiles = (rows + 15) / 16
        guard nTiles <= Int(Int32.max), mTiles <= Int(Int32.max) else {
            return .rejected("grid_overflow")
        }
        return .admitted(DensePlan(
            rows: rows, outputs: outputs, columns: weights.columns,
            wordsPerRow: words, groups: groups, cbEntries: cbEntries,
            layoutCode: code, groupSize: weights.groupSize,
            dtype: x.dtype, lutF32: weights.codebook.dtype == .float32,
            nTiles: nTiles, mTiles: mTiles
        ))
    }

    private static func evaluateGather(
        x: MLXArray,
        weights: VectorCodebookV2Weights,
        geo: GatherGeometry,
        training: Bool
    ) -> Admission<GatherPlan> {
        let code: Int, words: Int, groups: Int
        switch validateCommon(x: x, weights: weights, training: training) {
        case .ok(let c, let w, let g): (code, words, groups) = (c, w, g)
        case .fail(let reason): return .rejected(reason)
        }
        let experts = weights.codes.dim(0)
        guard weights.codes.shape == [experts, geo.outputs, words],
              weights.scales.shape == [experts, geo.outputs, groups] else {
            return .rejected("shape_mismatch")
        }
        guard let cbSpec = gatherCodebookSpec(for: weights.codebook, layout: weights.layout, experts: experts) else {
            return .rejected("codebook_shape_mismatch")
        }
        guard !hasGatherOverflow(
            geo: geo, experts: experts, words: words, groups: groups, cbStride: cbSpec.stride
        ) else {
            return .rejected("offset_overflow")
        }
        let nTiles = (geo.outputs + 15) / 16
        let mTiles = (geo.rows + 15) / 16
        let (zTiles, zOv) = geo.batch.multipliedReportingOverflow(by: mTiles)
        guard nTiles <= Int(Int32.max), geo.batch <= Int(Int32.max), !zOv, zTiles <= Int(Int32.max) else {
            return .rejected("grid_overflow")
        }
        return .admitted(GatherPlan(
            batch: geo.batch, rows: geo.rows, outputs: geo.outputs, columns: geo.inputs, experts: experts,
            wordsPerRow: words, groups: groups, cbEntries: cbSpec.entries,
            cbStride: cbSpec.stride, perExpert: cbSpec.perExpert,
            layoutCode: code, groupSize: weights.groupSize,
            dtype: x.dtype, lutF32: weights.codebook.dtype == .float32,
            nTiles: nTiles, mTiles: mTiles
        ))
    }

    private static func mulOverflows(_ a: Int, _ b: Int) -> Bool {
        a < 0 || b < 0 || UInt64(a).multipliedReportingOverflow(by: UInt64(b)).overflow
    }

    private static func mul3Overflows(_ a: Int, _ b: Int, _ c: Int) -> Bool {
        guard a >= 0, b >= 0, c >= 0 else { return true }
        let (ab, ov1) = UInt64(a).multipliedReportingOverflow(by: UInt64(b))
        return ov1 || ab.multipliedReportingOverflow(by: UInt64(c)).overflow
    }

    private static func hasDenseOverflow(
        rows: Int, outputs: Int, columns: Int, words: Int, groups: Int
    ) -> Bool {
        let uMax = Int(UInt32.max)
        guard rows <= uMax, outputs <= uMax, columns <= uMax, words <= uMax, groups <= uMax else {
            return true
        }
        return mulOverflows(rows, columns)
            || mulOverflows(rows, outputs)
            || mulOverflows(outputs, words)
            || mulOverflows(outputs, groups)
    }

    private static func hasGatherOverflow(
        geo: GatherGeometry, experts: Int, words: Int, groups: Int, cbStride: Int
    ) -> Bool {
        let uMax = Int(UInt32.max)
        guard geo.batch <= uMax, geo.rows <= uMax, geo.outputs <= uMax,
              experts <= uMax, geo.inputs <= uMax, words <= uMax, groups <= uMax else {
            return true
        }
        return mul3Overflows(geo.batch, geo.rows, geo.inputs)
            || mul3Overflows(geo.batch, geo.rows, geo.outputs)
            || mul3Overflows(experts, geo.outputs, words)
            || mul3Overflows(experts, geo.outputs, groups)
            || mulOverflows(experts, cbStride)
    }
}

extension VectorCodebookV2Dispatch {
    private static func executeDense(
        x: MLXArray,
        weights: VectorCodebookV2Weights,
        plan: DensePlan
    ) -> MLXArray {
        let meta = MLXArray([
            UInt32(plan.rows), UInt32(plan.outputs), UInt32(plan.columns),
            UInt32(plan.wordsPerRow), UInt32(plan.groups), UInt32(plan.cbEntries),
            0, 1, 1, UInt32(plan.mTiles),
        ])
        let inputs = [
            contiguous(x), contiguous(weights.codes), contiguous(weights.scales),
            contiguous(weights.codebook), meta,
        ]
        if plan.rows <= 7 {
            recordHit(qmvKernelName)
            return VectorCodebookV2MetalKernels.qmv(
                inputs,
                template: [
                    ("T", plan.dtype), ("G", plan.groupSize), ("LAYOUT", plan.layoutCode),
                    ("M_ROWS", plan.rows), ("LUT_F32", plan.lutF32),
                ],
                grid: (128, plan.nTiles, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[plan.rows, plan.outputs]],
                outputDTypes: [plan.dtype]
            )[0]
        }
        recordHit(qmmKernelName)
        return VectorCodebookV2MetalKernels.qmm(
            inputs,
            template: [
                ("T", plan.dtype), ("G", plan.groupSize), ("LAYOUT", plan.layoutCode),
                ("LUT_F32", plan.lutF32),
            ],
            grid: (64, plan.nTiles, plan.mTiles),
            threadGroup: (64, 1, 1),
            outputShapes: [[plan.rows, plan.outputs]],
            outputDTypes: [plan.dtype]
        )[0]
    }

    private static func executeGather(
        x: MLXArray,
        weights: VectorCodebookV2Weights,
        indices: MLXArray,
        plan: GatherPlan
    ) -> MLXArray {
        let meta = MLXArray([
            UInt32(plan.rows), UInt32(plan.outputs), UInt32(plan.columns),
            UInt32(plan.wordsPerRow), UInt32(plan.groups), UInt32(plan.cbEntries),
            UInt32(plan.cbStride), UInt32(plan.experts), UInt32(plan.batch), UInt32(plan.mTiles),
        ])
        let idxFlat = contiguous(indices.asType(.int64).reshaped(plan.batch))
        let inputs = [
            contiguous(x), contiguous(weights.codes), contiguous(weights.scales),
            contiguous(weights.codebook), idxFlat, meta,
        ]
        if plan.rows <= 7 {
            recordHit(gatherQmvKernelName)
            return VectorCodebookV2MetalKernels.gatherQmv(
                inputs,
                template: [
                    ("T", plan.dtype), ("G", plan.groupSize), ("LAYOUT", plan.layoutCode),
                    ("M_ROWS", plan.rows), ("LUT_F32", plan.lutF32), ("PER_EXPERT_CB", plan.perExpert),
                ],
                grid: (128, plan.nTiles, plan.batch),
                threadGroup: (128, 1, 1),
                outputShapes: [[plan.batch, plan.rows, plan.outputs]],
                outputDTypes: [plan.dtype]
            )[0]
        }
        recordHit(gatherQmmKernelName)
        return VectorCodebookV2MetalKernels.gatherQmm(
            inputs,
            template: [
                ("T", plan.dtype), ("G", plan.groupSize), ("LAYOUT", plan.layoutCode),
                ("LUT_F32", plan.lutF32), ("PER_EXPERT_CB", plan.perExpert),
            ],
            grid: (64, plan.nTiles, plan.batch * plan.mTiles),
            threadGroup: (64, 1, 1),
            outputShapes: [[plan.batch, plan.rows, plan.outputs]],
            outputDTypes: [plan.dtype]
        )[0]
    }

    private static func recordHit(_ name: String) {
        (scopedRegistry ?? .shared).recordKernelHit(name, category: telemetryCategory, uses64BitOffsets: true)
    }

    private static func recordFallback(_ name: String, reason: String) {
        (scopedRegistry ?? .shared).recordKernelFallback(name, category: telemetryCategory, reason: reason)
    }
}

extension VectorCodebookV2Dispatch {
    private static func legacyWeights(_ weights: VectorCodebookV2Weights, rank: Int) -> VectorCodebookWeights? {
        let codes = weights.codes
        let table = weights.codebook
        guard codes.ndim == rank, weights.groupSize > 0,
              weights.groupSize.isMultiple(of: weights.layout.vectorDim),
              weights.columns > 0, weights.columns.isMultiple(of: weights.groupSize),
              table.ndim >= 2, weights.layout.expectedCodebookEntries.contains(table.dim(-2)) else { return nil }
        let values = codes.dtype == .uint16 ? 4 : 8
        let experts = rank == 3 && table.ndim == 3 ? codes.dim(0) : nil
        guard codes.dtype == .uint16 || codes.dtype == .uint32,
              codes.dim(-1) * values == weights.columns,
              weights.scales.shape == Array(codes.shape.dropLast()) + [weights.columns / weights.groupSize],
              table.shape == weights.layout.codebookShape(entries: table.dim(-2), experts: experts) else { return nil }
        return VectorCodebookWeights(
            codes: codes, scales: weights.scales, codebook: table, groupSize: weights.groupSize)
    }

    private static func fallbackDense(
        _ x: MLXArray,
        weights: VectorCodebookV2Weights,
        training: Bool,
        reason: String?
    ) -> MLXArray {
        if !training, let reason {
            let rows = weights.columns > 0 ? (x.size / weights.columns) : 0
            recordFallback(rows <= 7 ? qmvKernelName : qmmKernelName, reason: reason)
        }
        let inexact = x.dtype.isFloatingPoint || x.dtype.isComplex
        let cType: DType = inexact ? x.dtype : .float32
        guard x.ndim >= 1, x.dim(-1) == weights.columns, weights.codes.ndim == 2,
              let dense = try? VectorCodebookV2Codec.dequantize(weights, dtype: cType) else {
            let leading = x.ndim > 0 ? Array(x.shape.dropLast()) : []
            let outputs = weights.codes.ndim >= 2 ? weights.codes.dim(0) : 0
            return MLXArray.zeros(leading + [max(0, outputs)], dtype: x.dtype)
        }
        let out = MLX.matmul(inexact ? x : x.asType(.float32), dense.T)
        return inexact ? out : out.asType(x.dtype)
    }

    private static func fallbackGather(
        _ xExpanded: MLXArray,
        weights: VectorCodebookV2Weights,
        rhsIndices: MLXArray,
        training: Bool,
        reason: String?
    ) -> MLXArray {
        let rows = xExpanded.dim(-2)
        if !training, let reason {
            recordFallback(rows <= 7 ? gatherQmvKernelName : gatherQmmKernelName, reason: reason)
        }
        let batchShape = rhsIndices.shape
        let batch = rhsIndices.size
        let numExperts = weights.codes.dim(0)
        let outputs = weights.codes.dim(1)
        let inputs = weights.columns
        let isPerExpert = weights.layout == .residual2x8
            ? weights.codebook.ndim == 4
            : weights.codebook.ndim == 3
        guard weights.scales.dim(0) == numExperts,
              !isPerExpert || weights.codebook.dim(0) == numExperts else {
            return MLXArray.zeros(batchShape + [rows, outputs], dtype: xExpanded.dtype)
        }
        let picks = rhsIndices.reshaped(batch).asType(.int64).asArray(Int64.self)
        let x3D = xExpanded.reshaped(batch, rows, inputs)
        let pieces = picks.enumerated().map { idx, expert -> MLXArray in
            guard expert >= 0, expert < Int64(numExperts) else {
                return MLXArray.zeros([1, rows, outputs], dtype: xExpanded.dtype)
            }
            let e = Int(expert)
            let cb = isPerExpert ? weights.codebook[e] : weights.codebook
            let slice = VectorCodebookV2Weights(
                codes: weights.codes[e],
                scales: weights.scales[e],
                codebook: cb,
                groupSize: weights.groupSize,
                columns: weights.columns,
                layout: weights.layout
            )
            return fallbackDense(x3D[idx], weights: slice, training: true, reason: nil)
                .expandedDimensions(axis: 0)
        }
        return concatenated(pieces, axis: 0).reshaped(batchShape + [rows, outputs])
    }
}
