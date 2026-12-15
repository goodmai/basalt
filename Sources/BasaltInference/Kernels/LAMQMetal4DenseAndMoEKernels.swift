import BasaltCore
import Foundation
import Metal
import MLX
import Synchronization

public struct LAMQSliceOffsets: Sendable, Equatable {
    public let code: UInt64
    public let scale: UInt64
    public let lut: Int
    public let out: Int
    public let xIndex: Int

    public init(code: UInt64 = 0, scale: UInt64 = 0, lut: Int = 0, out: Int = 0, xIndex: Int = 0) {
        (self.code, self.scale, self.lut, self.out, self.xIndex) = (code, scale, lut, out, xIndex)
    }
}

public struct LAMQDenseStageSlice: Sendable, Equatable {
    public let format: LAMQStageFormat
    public let rows: Int
    public let offsets: LAMQSliceOffsets

    public init(format: LAMQStageFormat, rows: Int, offsets: LAMQSliceOffsets = .init()) {
        (self.format, self.rows, self.offsets) = (format, rows, offsets)
    }
}

public struct LAMQDenseWeights {
    public let codes: MLXArray
    public let scales: MLXArray
    public let luts: MLXArray
    public let groupSize: Int

    public init(codes: MLXArray, scales: MLXArray, luts: MLXArray, groupSize: Int = 128) {
        (self.codes, self.scales, self.luts, self.groupSize) = (codes, scales, luts, groupSize)
    }
}

public struct LAMQDenseStageRequest {
    public let x: MLXArray
    public let weights: LAMQDenseWeights
    public let slices: [LAMQDenseStageSlice]
    public let inFeatures: Int
    public let totalOut: Int
    public let backend: LAMQDenseStageBackend

    public init(
        x: MLXArray, weights: LAMQDenseWeights, slices: [LAMQDenseStageSlice],
        inFeatures: Int, totalOut: Int, backend: LAMQDenseStageBackend = .automatic
    ) {
        self.x = x; self.weights = weights; self.slices = slices
        self.inFeatures = inFeatures; self.totalOut = totalOut; self.backend = backend
    }
}

public struct LAMQMoEWorkPlan {
    public let desc: MLXArray
    public let order: MLXArray
    public let capacity: Int
    public let bucketSpan: Int
    public let slotCount: Int

    public init(desc: MLXArray, order: MLXArray, capacity: Int, bucketSpan: Int, slotCount: Int) {
        (self.desc, self.order, self.capacity, self.bucketSpan, self.slotCount) = (desc, order, capacity, bucketSpan, slotCount)
    }
}

public struct LAMQMoEExpertMap {
    public let formatIDs: MLXArray
    public let codeOffsets: MLXArray
    public let scaleOffsets: MLXArray
    public let lutOffsets: MLXArray

    public init(formatIDs: MLXArray, codeOffsets: MLXArray, scaleOffsets: MLXArray, lutOffsets: MLXArray) {
        (self.formatIDs, self.codeOffsets, self.scaleOffsets, self.lutOffsets) = (formatIDs, codeOffsets, scaleOffsets, lutOffsets)
    }
}

public struct LAMQMoEGeometry: Sendable, Equatable {
    public let outFeatures: Int
    public let inFeatures: Int
    public let xDivisor: Int
    public let rowGroups: Int

    public init(outFeatures: Int, inFeatures: Int, xDivisor: Int = 1, rowGroups: Int = 1) {
        (self.outFeatures, self.inFeatures, self.xDivisor, self.rowGroups) = (outFeatures, inFeatures, xDivisor, rowGroups)
    }
}

public struct LAMQMoEDispatchOptions {
    public let plan: LAMQMoEWorkPlan?
    public let backend: LAMQDenseStageBackend

    public init(plan: LAMQMoEWorkPlan? = nil, backend: LAMQDenseStageBackend = .automatic) {
        (self.plan, self.backend) = (plan, backend)
    }
}

public struct LAMQUnifiedMoERequest {
    public let x: MLXArray
    public let expertIndices: MLXArray
    public let weights: LAMQDenseWeights
    public let expertMap: LAMQMoEExpertMap
    public let geometry: LAMQMoEGeometry
    public let options: LAMQMoEDispatchOptions

    public init(
        x: MLXArray, expertIndices: MLXArray, weights: LAMQDenseWeights,
        expertMap: LAMQMoEExpertMap, geometry: LAMQMoEGeometry, options: LAMQMoEDispatchOptions = .init()
    ) {
        self.x = x; self.expertIndices = expertIndices; self.weights = weights
        self.expertMap = expertMap; self.geometry = geometry; self.options = options
    }
}

public struct LAMQMetal4KernelTelemetry: Sendable, Equatable {
    public var u16ToH4Hits: UInt64 = 0
    public var denseStageMPPHits: UInt64 = 0
    public var denseStageDotHits: UInt64 = 0
    public var denseStageSIMDHits: UInt64 = 0
    public var denseStageFallbackHits: UInt64 = 0
    public var moePlanHits: UInt64 = 0
    public var moeDirectHits: UInt64 = 0
    public var moeGroupedHits: UInt64 = 0
    public var moeLargeMPPHits: UInt64 = 0
    public var moeLargeSIMDHits: UInt64 = 0
    public var moeFallbackHits: UInt64 = 0
}

public enum LAMQMetal4DenseAndMoEKernels {
    private static let telemetry = Mutex<LAMQMetal4KernelTelemetry>(LAMQMetal4KernelTelemetry())
    private static let cachedMetal4Available: Bool = isMetal4Supported(device: MTLCreateSystemDefaultDevice())

    private static let u16ToH4Kernel = MLXFast.metalKernel(
        name: "lamq_u16_to_h4_dequant", inputNames: ["codes", "scales", "meta"], outputNames: ["out"],
        source: LAMQMetal4MSL.u16ToH4DequantSource, header: LAMQMetal4MSL.commonHeader)
    private static let moePlan129Kernel = MLXFast.metalKernel(
        name: "lamq_moe_plan129", inputNames: ["ids", "meta"], outputNames: ["desc", "order"],
        source: LAMQMetal4MSL.moePlan129Source, header: LAMQMetal4MSL.commonHeader)
    private static let denseStageDotKernel = MLXFast.metalKernel(
        name: "lamq_dense_stage_dot", inputNames: ["x", "codes", "scales", "luts", "dims", "offsets", "meta"],
        outputNames: ["y"], source: LAMQMetal4MSL.denseStageDotSource, header: LAMQMetal4MSL.commonHeader)
    private static let denseStageMPPKernel = MLXFast.metalKernel(
        name: "lamq_dense_stage_mpp", inputNames: ["x", "codes", "scales", "luts", "dims", "offsets", "meta"],
        outputNames: ["y"], source: LAMQMetal4MSL.denseStageMPPSource, header: LAMQMetal4MSL.mppHeader)
    private static let denseStageSIMDKernel = MLXFast.metalKernel(
        name: "lamq_dense_stage_simd", inputNames: ["x", "codes", "scales", "luts", "dims", "offsets", "meta"],
        outputNames: ["y"], source: LAMQMetal4MSL.denseStageSIMDSource, header: LAMQMetal4MSL.commonHeader)
    private static let moeDirectKernel = MLXFast.metalKernel(
        name: "lamq_moe_direct",
        inputNames: ["x", "codes", "scales", "luts", "kf", "co", "so", "lo", "ids", "meta"],
        outputNames: ["y"], source: LAMQMetal4MSL.moeDirectSource, header: LAMQMetal4MSL.commonHeader)
    private static let moeGroupedKernel = MLXFast.metalKernel(
        name: "lamq_moe_grouped",
        inputNames: ["x", "codes", "scales", "luts", "kf", "co", "so", "lo", "desc", "order", "meta"],
        outputNames: ["y"], source: LAMQMetal4MSL.moeGroupedSource, header: LAMQMetal4MSL.commonHeader)
    private static let moeLargeMPPKernel = MLXFast.metalKernel(
        name: "lamq_moe_large_mpp",
        inputNames: ["x", "codes", "scales", "luts", "kf", "co", "so", "lo", "desc", "order", "meta"],
        outputNames: ["y"], source: LAMQMetal4MSL.moeLargeMPPSource, header: LAMQMetal4MSL.moeMPPHeader)
    private static let moeLargeSIMDKernel = MLXFast.metalKernel(
        name: "lamq_moe_large_simd",
        inputNames: ["x", "codes", "scales", "luts", "kf", "co", "so", "lo", "desc", "order", "meta"],
        outputNames: ["y"], source: LAMQMetal4MSL.moeLargeSIMDSource, header: LAMQMetal4MSL.commonHeader)

    public static var supportsMetal4: Bool { Device.defaultDevice() == .gpu && cachedMetal4Available }
    public static func isMetal4Supported(device: MTLDevice?) -> Bool { device?.supportsFamily(.metal4) ?? false }
    public static func telemetrySnapshot() -> LAMQMetal4KernelTelemetry { telemetry.withLock { $0 } }
    public static func resetTelemetry() { telemetry.withLock { $0 = LAMQMetal4KernelTelemetry() } }
    private static func record(_ update: (inout LAMQMetal4KernelTelemetry) -> Void) { telemetry.withLock { update(&$0) } }

    private static func padMin8(_ array: MLXArray, dtype: DType, fill: UInt32 = 0) -> MLXArray {
        let flat = contiguous(array.dtype == dtype ? array : array.asType(dtype)).reshaped(-1)
        guard flat.size < 8 else { return flat }
        let padCount = 8 - flat.size
        let padVal: MLXArray = switch dtype {
        case .float16: MLXArray.zeros([padCount], dtype: .float16)
        case .uint64: MLXArray.full([padCount], values: MLXArray(UInt64(fill)))
        default: MLXArray.full([padCount], values: MLXArray(fill))
        }
        return flat.size == 0 ? padVal : concatenated([flat, padVal], axis: 0)
    }
}

extension LAMQMetal4DenseAndMoEKernels {
    public static func packU4B8(_ weight: MLXArray, groupSize: Int = 128) -> (codes: MLXArray, scales: MLXArray) {
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        precondition(rows > 0 && cols > 0 && cols.isMultiple(of: groupSize) && groupSize.isMultiple(of: 16))
        let groups = cols / groupSize
        let grouped = weight.asType(.float32).reshaped(rows, groups, groupSize)
        let rawScales = maximum(abs(grouped).max(axis: -1, keepDims: true) / Float(7.0), Float(1e-6))
        let scales = minimum(rawScales, Float(Float16.greatestFiniteMagnitude))
            .asType(.float16).reshaped(rows, groups)
        let nibbles = clip(round(grouped / scales.asType(.float32).expandedDimensions(axis: -1)) + Float(8.0), min: 0.0, max: 15.0)
            .asType(.uint32).reshaped(rows, cols / 8, 8)
        let shifts = MLXArray((0 ..< 8).map { UInt32($0 * 4) })
        return ((nibbles << shifts).sum(axis: -1).asType(.uint32), scales)
    }

    public static func dequantizeU16ToH4(
        codes: MLXArray, scales: MLXArray, groupSize: Int = 128, useMetal: Bool = true
    ) -> MLXArray {
        let (rows, wpr) = (codes.dim(0), codes.dim(1))
        let cols = wpr * 8
        guard rows > 0, cols > 0 else { return MLXArray.zeros([max(0, rows), max(0, cols)], dtype: .float16) }
        guard useMetal, Device.defaultDevice() == .gpu, cols.isMultiple(of: 16) else {
            return referenceDequantizeU16ToH4(codes: codes, scales: scales, groupSize: groupSize)
        }
        let gpr = max(1, cols / max(groupSize, 16))
        let meta = MLXArray([UInt32(rows), UInt32(cols), UInt32(wpr), UInt32(gpr), UInt32(groupSize), 0, 0, 0])
        let out = u16ToH4Kernel(
            [padMin8(codes, dtype: .uint32), padMin8(scales, dtype: .float16), meta],
            grid: (cols / 4, rows, 1), threadGroup: (min(64, max(1, cols / 4)), 1, 1),
            outputShapes: [[rows, cols]], outputDTypes: [.float16]
        )[0]
        record { $0.u16ToH4Hits &+= 1 }
        return out
    }

    public static func referenceDequantizeU16ToH4(
        codes: MLXArray, scales: MLXArray, groupSize: Int = 128
    ) -> MLXArray {
        let (rows, cols) = (codes.dim(0), codes.dim(1) * 8)
        guard rows > 0, cols > 0 else { return MLXArray.zeros([max(0, rows), max(0, cols)], dtype: .float16) }
        let gs = max(groupSize, 16)
        let groups = cols / gs
        let shifts = MLXArray((0 ..< 8).map { UInt32($0 * 4) }).reshaped(1, 1, 8)
        let nibbles = ((codes.asType(.uint32).expandedDimensions(axis: -1) >> shifts) & UInt32(15))
            .asType(.float32).reshaped(rows, groups, gs) - Float(8.0)
        return (nibbles * scales.asType(.float16).asType(.float32).reshaped(rows, groups, 1))
            .reshaped(rows, cols).asType(.float16)
    }
}

extension LAMQMetal4DenseAndMoEKernels {
    private struct DenseTilePlan {
        let useDot: Bool, useMPP: Bool
        let mTile: Int, tTile: Int, kTile: Int, sg: Int, lanes: Int, rps: Int, limit: Int, splits: Int, blocks: Int
    }

    private static func selectDotPlan(_ req: LAMQDenseStageRequest, tokens: Int) -> DenseTilePlan {
        let large = req.totalOut >= 32768
        let sg = large ? 4 : 2
        let lanes = (large && tokens == 1) ? 8 : 16
        let rps = (large && tokens == 1) ? 4 : ((tokens == 1 || large) ? 2 : 1)
        let mTile = (sg * 32 / lanes) * rps
        let limit = large ? 640 : 0
        let blocks = req.slices.reduce(0) { $0 + (limit > 0 ? min(($1.rows + mTile - 1) / mTile, limit) : ($1.rows + mTile - 1) / mTile) }
        return DenseTilePlan(
            useDot: true, useMPP: false, mTile: mTile, tTile: tokens, kTile: 0,
            sg: sg, lanes: lanes, rps: rps, limit: limit, splits: 1, blocks: blocks)
    }

    private static func selectTiledPlan(_ req: LAMQDenseStageRequest, tokens: Int, useMPP: Bool) -> DenseTilePlan {
        guard useMPP else {
            let blocks = req.slices.reduce(0) { $0 + ($1.rows + 31) / 32 }
            return DenseTilePlan(
                useDot: false, useMPP: false, mTile: 32, tTile: 16, kTile: 32,
                sg: 4, lanes: 0, rps: 0, limit: 0, splits: 1, blocks: blocks)
        }
        let maxCap = req.slices.map { max(4, $0.format.lutEntries * max(1, $0.format.groupSize)) }.max() ?? 4
        let tTile = tokens <= 8 ? 8 : (tokens <= 16 ? 16 : (tokens <= 64 ? 32 : 64))
        let mTile = tokens >= 128 ? 128 : 64
        let sg = mTile == 128 ? 8 : 4
        let kTile = (req.inFeatures.isMultiple(of: 64) && 2 * (maxCap + (mTile + tTile) * 64) <= (mTile == 128 ? 32768 : 16384)) ? 64 : 32
        let blocks = req.slices.reduce(0) { $0 + ($1.rows + mTile - 1) / mTile }
        let splits = computeDenseSplits(req: req, tokens: tokens, groups: blocks * ((tokens + tTile - 1) / tTile), kTile: kTile)
        return DenseTilePlan(
            useDot: false, useMPP: true, mTile: mTile, tTile: tTile, kTile: kTile,
            sg: sg, lanes: 0, rps: 0, limit: 0, splits: splits, blocks: blocks)
    }

    private static func computeDenseSplits(req: LAMQDenseStageRequest, tokens: Int, groups: Int, kTile: Int) -> Int {
        guard req.totalOut < 32768 else { return 1 }
        var splits = 1
        let bound = tokens <= 16 ? 8 : 4
        let steps = req.inFeatures / kTile
        while splits < bound && groups * splits < 240
            && req.totalOut * tokens * (2 * splits) <= 4 * 1024 * 1024
            && steps.isMultiple(of: splits * 2) {
            splits *= 2
        }
        return splits
    }

    public static func denseStageMatmulEvolved(_ request: LAMQDenseStageRequest) -> MLXArray {
        let tokens = request.x.ndim == 3 ? request.x.dim(1) : (request.inFeatures > 0 ? request.x.size / request.inFeatures : 0)
        guard tokens > 0, request.totalOut > 0, !request.slices.isEmpty else {
            return MLXArray.zeros([max(0, tokens), max(0, request.totalOut)], dtype: .float32)
        }
        guard Device.defaultDevice() == .gpu, request.inFeatures >= 32,
              request.inFeatures.isMultiple(of: 32), request.backend != .reference
        else {
            record { $0.denseStageFallbackHits &+= 1 }
            return referenceDenseStage(request, tokens: tokens)
        }
        let useDot = request.backend != .metal4MPP && tokens <= 4
        let useMPP = !useDot && (request.backend == .metal4MPP || (request.backend == .automatic && supportsMetal4))
        if useMPP && !supportsMetal4 {
            record { $0.denseStageFallbackHits &+= 1 }
            return referenceDenseStage(request, tokens: tokens)
        }
        let plan = useDot ? selectDotPlan(request, tokens: tokens) : selectTiledPlan(request, tokens: tokens, useMPP: useMPP)
        return dispatchDenseStage(request, plan: plan, tokens: tokens)
    }
}

extension LAMQMetal4DenseAndMoEKernels {
    private static func buildDenseInputs(_ req: LAMQDenseStageRequest, tokens: Int) -> [MLXArray] {
        let dims = MLXArray(req.slices.flatMap { s in
            [
                s.format.rawValue, UInt32(s.rows), UInt32(s.format.wordsPerRow(inFeatures: req.inFeatures)),
                UInt32(s.offsets.lut), UInt32(s.offsets.out), UInt32(s.offsets.xIndex), 0, 0,
            ]
        })
        let offsets = padMin8(MLXArray(req.slices.flatMap { [$0.offsets.code, $0.offsets.scale] }), dtype: .uint64)
        let meta = MLXArray([UInt32(req.totalOut), UInt32(req.slices.count), UInt32(tokens), UInt32(req.weights.groupSize), 0, 0, 0, 0])
        return [
            contiguous(req.x.dtype == .float16 ? req.x : req.x.asType(.float16)).reshaped(-1),
            padMin8(req.weights.codes, dtype: .uint32),
            padMin8(req.weights.scales, dtype: .float16),
            padMin8(req.weights.luts, dtype: .float16),
            dims, offsets, meta,
        ]
    }

    private static func dispatchDenseStage(_ req: LAMQDenseStageRequest, plan: DenseTilePlan, tokens: Int) -> MLXArray {
        let inputs = buildDenseInputs(req, tokens: tokens)
        if plan.useDot {
            let nt = plan.sg * 32
            record { $0.denseStageDotHits &+= 1 }
            return denseStageDotKernel(
                inputs,
                template: [
                    ("N", req.inFeatures), ("T_TOK", tokens), ("M_TILE", plan.mTile),
                    ("LANES", plan.lanes), ("RPS", plan.rps), ("NT", nt), ("LIMIT", plan.limit),
                ],
                grid: (plan.blocks * nt, 1, 1), threadGroup: (nt, 1, 1),
                outputShapes: [[tokens, req.totalOut]], outputDTypes: [.float32])[0]
        }
        let ty = (tokens + plan.tTile - 1) / plan.tTile
        let outShape = plan.splits == 1 ? [tokens, req.totalOut] : [plan.splits, tokens, req.totalOut]
        let nt = plan.useMPP ? plan.sg * 32 : 128
        let kernel = plan.useMPP ? denseStageMPPKernel : denseStageSIMDKernel
        let template: [(String, any KernelTemplateArg)] = plan.useMPP
            ? [("N", req.inFeatures), ("M_TILE", plan.mTile), ("T_TILE", plan.tTile), ("K_TILE", plan.kTile), ("SG", plan.sg), ("SPLITS", plan.splits)]
            : [("N", req.inFeatures), ("SPLITS", plan.splits)]
        record { if plan.useMPP { $0.denseStageMPPHits &+= 1 } else { $0.denseStageSIMDHits &+= 1 } }
        let out = kernel(inputs, template: template, grid: (plan.blocks * nt, ty, plan.splits), threadGroup: (nt, 1, 1), outputShapes: [outShape], outputDTypes: [.float32])[0]
        return plan.splits == 1 ? out : out.sum(axis: 0)
    }

    public static func referenceDenseStage(_ request: LAMQDenseStageRequest, tokens: Int? = nil) -> MLXArray {
        let tok = tokens ?? (request.x.ndim == 3 ? request.x.dim(1) : (request.inFeatures > 0 ? request.x.size / request.inFeatures : 0))
        guard tok > 0, request.totalOut > 0 else { return MLXArray.zeros([max(0, tok), max(0, request.totalOut)], dtype: .float32) }
        let xAll = (request.x.dtype == .float16 ? request.x : request.x.asType(.float16)).reshaped(-1, tok, request.inFeatures)
        var acc = [Float](repeating: 0, count: tok * request.totalOut)
        for slice in request.slices {
            let mat = dequantizeMatrixReference(slice: slice, weights: request.weights, inFeatures: request.inFeatures)
            let prod = matmul(xAll[slice.offsets.xIndex].asType(.float32), mat.asType(.float32).T)
            eval(prod)
            let host = prod.asArray(Float.self)
            for t in 0 ..< tok {
                let (dstBase, srcBase) = (t * request.totalOut + slice.offsets.out, t * slice.rows)
                for r in 0 ..< slice.rows { acc[dstBase + r] = host[srcBase + r] }
            }
        }
        return MLXArray(acc, [tok, request.totalOut])
    }

    private static func dequantizeMatrixReference(
        slice: LAMQDenseStageSlice, weights: LAMQDenseWeights, inFeatures: Int
    ) -> MLXArray {
        let words = slice.rows * slice.format.wordsPerRow(inFeatures: inFeatures)
        let codeOff = Int(slice.offsets.code), scaleOff = Int(slice.offsets.scale)
        let codeSlice = weights.codes.reshaped(-1)[codeOff ..< (codeOff + words)].reshaped(slice.rows, -1)
        if slice.format == .u4b8 {
            let gpr = inFeatures / max(weights.groupSize, 16)
            let scSlice = weights.scales.reshaped(-1)[scaleOff ..< (scaleOff + slice.rows * gpr)].reshaped(slice.rows, gpr)
            return referenceDequantizeU16ToH4(codes: codeSlice, scales: scSlice, groupSize: weights.groupSize)
        }
        let lamq = slice.format.lamqFormat!
        let scSlice = weights.scales.reshaped(-1)[scaleOff ..< (scaleOff + slice.rows)]
        let lutSlice = weights.luts.reshaped(-1)[slice.offsets.lut ..< (slice.offsets.lut + lamq.lutEntries * lamq.groupSize)]
        return TrellisSRAMMetalKernels.cpuDequantizeTrellis(
            codes: codeSlice, scales: scSlice, lut: lutSlice, format: lamq, inFeatures: inFeatures, dtype: .float16)
    }
}

extension LAMQMetal4DenseAndMoEKernels {
    private static func sanitizeExpertIDs(_ expertIndices: MLXArray, numExperts: Int) -> MLXArray {
        let clampedLimit = Int32(min(max(1, numExperts), 128))
        let i32 = (expertIndices.dtype == .int32 ? expertIndices : expertIndices.asType(.int32)).reshaped(-1)
        return MLX.where((i32 .>= Int32(0)) .&& (i32 .< clampedLimit), i32.asType(.uint32), MLXArray(UInt32(128)))
    }

    public static func planUnifiedMoEEvolved(
        eidsFlat: MLXArray, numExperts: Int = 128, useMetal: Bool = true
    ) -> LAMQMoEWorkPlan? {
        let ns = eidsFlat.size
        guard ns > 8 else { return nil }
        let v = ns <= 256 ? 4 : 32
        let cap = min(ns, (ns + 129 * (v - 1)) / v)
        let safeIDs = sanitizeExpertIDs(eidsFlat, numExperts: numExperts)
        guard useMetal, Device.defaultDevice() == .gpu else {
            return cpuPlanUnifiedMoE(safeIDs: safeIDs, capacity: cap, bucketSpan: v, slotCount: ns)
        }
        let outputs = moePlan129Kernel(
            [safeIDs, MLXArray([UInt32(ns), 0, 0, 0, 0, 0, 0, 0])], template: [("V", v)],
            grid: (128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[cap + 1], [cap * v]], outputDTypes: [.uint32, .uint32])
        record { $0.moePlanHits &+= 1 }
        return LAMQMoEWorkPlan(desc: outputs[0], order: outputs[1], capacity: cap, bucketSpan: v, slotCount: ns)
    }

    private static func cpuPlanUnifiedMoE(
        safeIDs: MLXArray, capacity: Int, bucketSpan: Int, slotCount: Int
    ) -> LAMQMoEWorkPlan {
        eval(safeIDs)
        var buckets = [[UInt32]](repeating: [], count: 129)
        for (slot, raw) in safeIDs.asArray(UInt32.self).enumerated() { buckets[Int(min(raw, 128))].append(UInt32(slot)) }
        var desc = [UInt32](repeating: 0, count: capacity + 1)
        var order = [UInt32](repeating: 0, count: capacity * bucketSpan)
        var unit = 0
        for bucket in 0 ..< 129 {
            let slots = buckets[bucket]
            var start = 0
            while start < slots.count {
                let count = min(bucketSpan, slots.count - start)
                desc[1 + unit] = UInt32(bucket) | (UInt32(count) << 8)
                for j in 0 ..< count { order[unit * bucketSpan + j] = slots[start + j] }
                unit += 1
                start += bucketSpan
            }
        }
        desc[0] = UInt32(unit)
        return LAMQMoEWorkPlan(desc: MLXArray(desc), order: MLXArray(order), capacity: capacity, bucketSpan: bucketSpan, slotCount: slotCount)
    }

    public static func canUseUnifiedMoEEvolved(geometry: LAMQMoEGeometry, slotCount: Int) -> Bool {
        slotCount > 0 && geometry.outFeatures > 0 && geometry.inFeatures >= 32
            && geometry.inFeatures.isMultiple(of: 32)
            && geometry.rowGroups >= 1 && geometry.outFeatures.isMultiple(of: geometry.rowGroups)
            && geometry.xDivisor >= 1 && slotCount.isMultiple(of: geometry.xDivisor)
    }

    public static func unifiedMoEForwardEvolved(_ request: LAMQUnifiedMoERequest) -> MLXArray {
        let ns = request.expertIndices.size
        guard ns > 0, request.geometry.outFeatures > 0 else {
            return MLXArray.zeros([max(0, ns), max(0, request.geometry.outFeatures)], dtype: .float32)
        }
        guard Device.defaultDevice() == .gpu, request.options.backend != .reference,
              canUseUnifiedMoEEvolved(geometry: request.geometry, slotCount: ns)
        else {
            record { $0.moeFallbackHits &+= 1 }
            return referenceUnifiedMoE(request)
        }
        let v = ns <= 8 ? 1 : (ns <= 256 ? 4 : 32)
        if v == 32 && request.options.backend == .metal4MPP && !supportsMetal4 {
            record { $0.moeFallbackHits &+= 1 }
            return referenceUnifiedMoE(request)
        }
        return v == 1 ? dispatchMoEDirect(request, ns: ns) : dispatchMoEPlanned(request, ns: ns, v: v)
    }
}

extension LAMQMetal4DenseAndMoEKernels {
    private static func buildMoEBaseArgs(_ req: LAMQUnifiedMoERequest, ns: Int) -> (args: [MLXArray], meta: MLXArray, numExperts: Int) {
        let g = req.geometry
        let numExperts = max(1, req.expertMap.formatIDs.size / max(1, g.rowGroups))
        let meta = MLXArray([
            UInt32(g.outFeatures), UInt32(g.inFeatures), UInt32(g.xDivisor),
            UInt32(g.rowGroups), UInt32(req.weights.groupSize), UInt32(ns), 0, 0,
        ])
        let args = [
            contiguous(req.x.dtype == .float16 ? req.x : req.x.asType(.float16)).reshaped(-1),
            padMin8(req.weights.codes, dtype: .uint32), padMin8(req.weights.scales, dtype: .float16),
            padMin8(req.weights.luts, dtype: .float16), padMin8(req.expertMap.formatIDs, dtype: .uint32),
            padMin8(req.expertMap.codeOffsets, dtype: .uint64), padMin8(req.expertMap.scaleOffsets, dtype: .uint64),
            padMin8(req.expertMap.lutOffsets, dtype: .uint64),
        ]
        return (args, meta, numExperts)
    }

    private static func dispatchMoEDirect(_ req: LAMQUnifiedMoERequest, ns: Int) -> MLXArray {
        let g = req.geometry
        let rowsPerGroup = g.outFeatures / g.rowGroups
        let nt = g.rowGroups > 1 ? 256 : 128
        let lpr = g.inFeatures == 2304 ? 16 : 8
        let mt = rowsPerGroup < (nt / lpr) * 4 ? 32 : (nt / lpr) * 4
        let totalBlocks = ((rowsPerGroup + mt - 1) / mt) * g.rowGroups
        let (baseArgs, meta, numExperts) = buildMoEBaseArgs(req, ns: ns)
        let safeIDs = padMin8(sanitizeExpertIDs(req.expertIndices, numExperts: numExperts), dtype: .uint32, fill: 128)
        record { $0.moeDirectHits &+= 1 }
        return moeDirectKernel(
            baseArgs + [safeIDs, meta],
            template: [
                ("M", g.outFeatures), ("R", rowsPerGroup), ("N", g.inFeatures),
                ("DIV", g.xDivisor), ("GROUPS", g.rowGroups), ("NT", nt), ("MT", mt), ("LPR", lpr),
            ],
            grid: (totalBlocks * nt, ns, 1), threadGroup: (nt, 1, 1),
            outputShapes: [[ns, g.outFeatures]], outputDTypes: [.float32])[0]
    }

    private static func dispatchMoEPlanned(_ req: LAMQUnifiedMoERequest, ns: Int, v: Int) -> MLXArray {
        let g = req.geometry
        let (baseArgs, meta, numExperts) = buildMoEBaseArgs(req, ns: ns)
        let plan: LAMQMoEWorkPlan
        if let provided = req.options.plan, provided.bucketSpan == v, provided.slotCount == ns {
            plan = provided
        } else if let built = planUnifiedMoEEvolved(eidsFlat: req.expertIndices, numExperts: numExperts) {
            plan = built
        } else {
            record { $0.moeFallbackHits &+= 1 }
            return referenceUnifiedMoE(req)
        }
        let rowsPerGroup = g.outFeatures / g.rowGroups
        let nt = (g.rowGroups > 1 && v != 32 && g.xDivisor == 8) ? 256 : 128
        let mt = v == 32 ? 64 : (rowsPerGroup < (nt / 8) * 4 ? 32 : (nt / 8) * 4)
        let totalBlocks = ((rowsPerGroup + mt - 1) / mt) * g.rowGroups
        let args = baseArgs + [plan.desc, plan.order, meta]
        let template: [(String, any KernelTemplateArg)] = [
            ("M", g.outFeatures), ("R", rowsPerGroup), ("N", g.inFeatures),
            ("DIV", g.xDivisor), ("GROUPS", g.rowGroups),
        ]
        if v == 4 {
            record { $0.moeGroupedHits &+= 1 }
            return moeGroupedKernel(
                args, template: template + [("NT", nt), ("MT", mt), ("LPR", 8)],
                grid: (totalBlocks * nt, plan.capacity, 1), threadGroup: (nt, 1, 1),
                outputShapes: [[ns, g.outFeatures]], outputDTypes: [.float32])[0]
        }
        let useMPP = req.options.backend == .metal4MPP || (req.options.backend == .automatic && supportsMetal4)
        let kernel = useMPP ? moeLargeMPPKernel : moeLargeSIMDKernel
        record { if useMPP { $0.moeLargeMPPHits &+= 1 } else { $0.moeLargeSIMDHits &+= 1 } }
        return kernel(
            args, template: template, grid: (totalBlocks * 128, plan.capacity, 1), threadGroup: (128, 1, 1),
            outputShapes: [[ns, g.outFeatures]], outputDTypes: [.float32])[0]
    }

    public static func referenceUnifiedMoE(_ request: LAMQUnifiedMoERequest) -> MLXArray {
        let g = request.geometry, ns = request.expertIndices.size
        guard ns > 0, g.outFeatures > 0 else { return MLXArray.zeros([max(0, ns), max(0, g.outFeatures)], dtype: .float32) }
        let rowsPerGroup = g.outFeatures / g.rowGroups
        let numExperts = max(1, request.expertMap.formatIDs.size / max(1, g.rowGroups))
        let xF16 = (request.x.dtype == .float16 ? request.x : request.x.asType(.float16)).reshaped(-1, g.inFeatures)
        let eidArr = request.expertIndices.asType(.int32).reshaped(-1)
        let kfArr = request.expertMap.formatIDs.asType(.uint32).reshaped(-1)
        let coArr = request.expertMap.codeOffsets.asType(.uint64).reshaped(-1)
        let soArr = request.expertMap.scaleOffsets.asType(.uint64).reshaped(-1)
        let loArr = request.expertMap.lutOffsets.asType(.uint64).reshaped(-1)
        eval(xF16, eidArr, kfArr, coArr, soArr, loArr)
        let (eids, kfs) = (eidArr.asArray(Int32.self), kfArr.asArray(UInt32.self))
        let (cos, sos, los) = (coArr.asArray(UInt64.self), soArr.asArray(UInt64.self), loArr.asArray(UInt64.self))
        var cachedWeights: [Int: MLXArray] = [:]
        var out = [Float](repeating: 0, count: ns * g.outFeatures)
        for slot in 0 ..< ns {
            let e = Int(eids[slot])
            guard e >= 0 && e < numExperts && e < 128 else { continue }
            let xRow = xF16[slot / g.xDivisor].asType(.float32).reshaped(1, g.inFeatures)
            for rg in 0 ..< g.rowGroups {
                let idx = e * g.rowGroups + rg
                let w = cachedWeights[idx] ?? {
                    let fmt = LAMQStageFormat(rawValue: kfs[idx]) ?? .rtr4
                    let slice = LAMQDenseStageSlice(
                        format: fmt, rows: rowsPerGroup,
                        offsets: LAMQSliceOffsets(code: cos[idx], scale: sos[idx], lut: Int(los[idx])))
                    let mat = dequantizeMatrixReference(slice: slice, weights: request.weights, inFeatures: g.inFeatures).asType(.float32)
                    cachedWeights[idx] = mat
                    return mat
                }()
                let yPart = matmul(xRow, w.T).reshaped(-1)
                eval(yPart)
                let vals = yPart.asArray(Float.self)
                let dstBase = slot * g.outFeatures + rg * rowsPerGroup
                for r in 0 ..< rowsPerGroup { out[dstBase + r] = vals[r] }
            }
        }
        return MLXArray(out, [ns, g.outFeatures])
    }
}
