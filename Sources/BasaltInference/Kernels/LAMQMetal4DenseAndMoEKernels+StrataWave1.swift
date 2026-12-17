import BasaltCore
import Foundation
import Metal
import MLX
import Synchronization

public struct LAMQMPPOptions: Sendable, Equatable {
    public let useCooperativeTensor: Bool
    public let splitResidual: Bool
    public let twoLevelSum: Bool
    public let useRaggedSubtiles: Bool
    public let maxSubtilesPerTile: Int

    public init(
        useCooperativeTensor: Bool = true,
        splitResidual: Bool = false,
        twoLevelSum: Bool = false,
        useRaggedSubtiles: Bool = false,
        maxSubtilesPerTile: Int = 4
    ) {
        self.useCooperativeTensor = useCooperativeTensor
        self.splitResidual = splitResidual
        self.twoLevelSum = twoLevelSum
        self.useRaggedSubtiles = useRaggedSubtiles
        self.maxSubtilesPerTile = min(4, max(1, maxSubtilesPerTile))
    }
}

public struct LAMQRaggedMoEGeometry: Sendable, Equatable {
    public let numTiles: Int
    public let paddedRows: Int
    public let slotCount: Int
    public let maxSubtilesPerTile: Int
    public let numExperts: Int

    public init(
        numTiles: Int, paddedRows: Int, slotCount: Int, maxSubtilesPerTile: Int, numExperts: Int
    ) {
        self.numTiles = numTiles
        self.paddedRows = paddedRows
        self.slotCount = slotCount
        self.maxSubtilesPerTile = maxSubtilesPerTile
        self.numExperts = numExperts
    }
}

public struct LAMQRaggedMoEPlan {
    public let tiles: MLXArray
    public let slotToRow: MLXArray
    public let rowToSlot: MLXArray
    public let planMeta: MLXArray
    public let geometry: LAMQRaggedMoEGeometry

    public var numTiles: Int { geometry.numTiles }
    public var paddedRows: Int { geometry.paddedRows }
    public var slotCount: Int { geometry.slotCount }
    public var maxSubtilesPerTile: Int { geometry.maxSubtilesPerTile }
    public var numExperts: Int { geometry.numExperts }

    public init(
        tiles: MLXArray, slotToRow: MLXArray, rowToSlot: MLXArray,
        planMeta: MLXArray, geometry: LAMQRaggedMoEGeometry
    ) {
        self.tiles = tiles
        self.slotToRow = slotToRow
        self.rowToSlot = rowToSlot
        self.planMeta = planMeta
        self.geometry = geometry
    }
}

enum LAMQWave1KernelRegistry {
    static let cachedCoopK4: Bool = LAMQMetal4DenseAndMoEKernels.probeCoopK4()

    static let coopProbeKernel = MLXFast.metalKernel(
        name: "lamq_coop_probe", inputNames: [], outputNames: ["out"],
        source: LAMQMetal4Wave1MSL.coopProbeSource, header: LAMQMetal4Wave1MSL.coopHeader
    )
    static let splitResidualPrepKernel = MLXFast.metalKernel(
        name: "lamq_split_residual_prep", inputNames: ["x", "meta"], outputNames: ["out"],
        source: LAMQMetal4Wave1MSL.splitResidualPrepSource, header: LAMQMetal4MSL.commonHeader
    )
    static let denseStageCoopMPPKernel = MLXFast.metalKernel(
        name: "lamq_dense_stage_coop_mpp",
        inputNames: ["x", "codes", "scales", "luts", "dims", "offsets", "meta"],
        outputNames: ["y"],
        source: LAMQMetal4Wave1MSL.denseStageCoopMPPSource,
        header: LAMQMetal4Wave1MSL.coopHeader
    )
    static let moePlan1024Kernel = MLXFast.metalKernel(
        name: "lamq_moe_plan1024", inputNames: ["ids", "meta"], outputNames: ["desc", "order"],
        source: LAMQMetal4Wave1MSL.moePlan1024Source, header: LAMQMetal4Wave1MSL.coopHeader
    )
    static let moeRaggedScanKernel = MLXFast.metalKernel(
        name: "lamq_moe_ragged_scan6", inputNames: ["ids", "meta_in"],
        outputNames: ["tiles", "slot_to_row", "row_to_slot", "plan_meta"],
        source: LAMQMetal4Wave1MSL.moeRaggedScanSource, header: LAMQMetal4Wave1MSL.coopHeader
    )
    static let moeRaggedGatherKernel = MLXFast.metalKernel(
        name: "lamq_moe_ragged_gather", inputNames: ["x", "row_to_slot", "plan_meta", "meta"],
        outputNames: ["xs"], source: LAMQMetal4Wave1MSL.moeRaggedGatherSource, header: LAMQMetal4MSL.commonHeader
    )
    static let moeRaggedProjMPPKernel = MLXFast.metalKernel(
        name: "lamq_moe_ragged_proj_mpp",
        inputNames: ["xs", "codes", "scales", "luts", "kf", "co", "so", "lo", "tiles", "plan_meta", "meta"],
        outputNames: ["y"], source: LAMQMetal4Wave1MSL.moeRaggedProjMPPSource, header: LAMQMetal4Wave1MSL.coopHeader
    )
    static let moeRaggedScatterKernel = MLXFast.metalKernel(
        name: "lamq_moe_ragged_scatter", inputNames: ["y_padded", "slot_to_row", "meta"],
        outputNames: ["out"], source: LAMQMetal4Wave1MSL.moeRaggedScatterSource, header: LAMQMetal4MSL.commonHeader
    )
    static let moeRaggedSwiGLUPrepKernel = MLXFast.metalKernel(
        name: "lamq_moe_ragged_swiglu_prep", inputNames: ["gu", "plan_meta", "meta"],
        outputNames: ["hs"], source: LAMQMetal4Wave1MSL.moeRaggedSwiGLUPrepSource, header: LAMQMetal4MSL.commonHeader
    )
}

extension LAMQMetal4DenseAndMoEKernels {
    public static var supportsCoopK4: Bool {
        Device.defaultDevice() == .gpu && supportsMetal4 && LAMQWave1KernelRegistry.cachedCoopK4
    }

    public static func probeCoopK4(useMetal: Bool = true, override: Bool? = nil) -> Bool {
        if let override { return override }
        if let env = ProcessInfo.processInfo.environment["BASALT_COOP_K4"] {
            return env != "0"
        }
        guard useMetal, Device.defaultDevice() == .gpu, supportsMetal4 else { return false }
        let out = LAMQWave1KernelRegistry.coopProbeKernel(
            [], grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[32 * 128 * 4]], outputDTypes: [.int32]
        )[0]
        eval(out)
        let values = out.asArray(Int32.self)
        return validateCoopK4Layout(values)
    }

    static func validateCoopK4Layout(_ values: [Int32]) -> Bool {
        for lane in 0 ..< 32 {
            let base = lane * 128 * 4
            let cap = Int(values[base + 2])
            guard cap >= 8, cap <= 128, cap.isMultiple(of: 2) else { return false }
            let halfCap = cap / 2
            for i in stride(from: 0, to: cap - 3, by: 4) {
                let k0 = values[base + i * 4]
                let n0 = values[base + i * 4 + 1]
                for j in 1 ..< 4 where values[base + (i + j) * 4] != k0 + Int32(j) || values[base + (i + j) * 4 + 1] != n0 {
                    return false
                }
            }
            for i in stride(from: 0, to: halfCap, by: 4) {
                let k0 = values[base + i * 4]
                let n0 = values[base + i * 4 + 1]
                let k1 = values[base + (i + halfCap) * 4]
                let n1 = values[base + (i + halfCap) * 4 + 1]
                if k1 != k0 + 16 || n1 != n0 || (k0 & 31) >= 16 { return false }
            }
        }
        return true
    }

    public static func prepareSplitResidual(_ x: MLXArray) -> MLXArray {
        let total = x.size
        guard total > 0 else { return MLXArray.zeros([2, 0], dtype: .float16) }
        if x.ndim == 3 && x.dim(0) > 1 {
            let slices = (0 ..< x.dim(0)).map { prepareSplitResidual(x[$0]) }
            return concatenated(slices, axis: 0)
        }
        if Device.defaultDevice() == .gpu, x.dtype != .float64 {
            let flat = contiguous(x.dtype == .float32 ? x : x.asType(.float32)).reshaped(-1)
            let meta = MLXArray([UInt32(total), UInt32(total), 0, 0, 0, 0, 0, 0])
            let tg = min(256, max(1, total))
            let blocks = (total + tg - 1) / tg
            return LAMQWave1KernelRegistry.splitResidualPrepKernel(
                [padMin8(flat, dtype: .float32), meta],
                grid: (blocks * tg, 1, 1), threadGroup: (tg, 1, 1),
                outputShapes: [[2 * total]], outputDTypes: [.float16]
            )[0]
        }
        let f32 = x.asType(.float32).reshaped(-1)
        let hi = clip(f32, min: -65504.0, max: 65504.0).asType(.float16)
        let lo = clip(f32 - hi.asType(.float32), min: -65504.0, max: 65504.0).asType(.float16)
        return concatenated([hi, lo], axis: 0)
    }
}

extension LAMQMetal4DenseAndMoEKernels {
    static func dispatchDenseStageCoopMPP(
        _ req: LAMQDenseStageRequest, tokens: Int, splits: Int, useCoopK4: Bool? = nil
    ) -> MLXArray {
        let opts = req.mppOptions
        let xPrepared = opts.splitResidual ? prepareSplitResidual(req.x) : req.x
        let inputs = buildDenseInputs(
            LAMQDenseStageRequest(
                x: xPrepared, weights: req.weights, slices: req.slices,
                inFeatures: req.inFeatures, totalOut: req.totalOut, backend: req.backend
            ).withMPPOptions(opts),
            tokens: tokens
        )
        let tTile = tokens <= 8 ? 8 : (tokens <= 16 ? 16 : (tokens <= 32 ? 32 : 64))
        let sg = 4
        let tn = 16
        let groupRows = sg * tn
        let blocks = req.slices.reduce(0) { $0 + ($1.rows + groupRows - 1) / groupRows }
        let ty = (tokens + tTile - 1) / tTile
        let outShape = splits == 1 ? [tokens, req.totalOut] : [splits, tokens, req.totalOut]
        let coopK4 = useCoopK4 ?? supportsCoopK4
        record {
            $0.denseStageMPPHits &+= 1
            $0.denseStageCoopMPPHits &+= 1
            if opts.splitResidual { $0.splitResidualPasses &+= 1 }
            if opts.twoLevelSum { $0.twoLevelSumPasses &+= 1 }
        }
        let out = LAMQWave1KernelRegistry.denseStageCoopMPPKernel(
            inputs,
            template: [
                ("N", req.inFeatures), ("T_TILE", tTile), ("TN", tn), ("SG", sg),
                ("SPLITS", splits), ("COOP_K4", coopK4),
                ("HAS_RESIDUAL", opts.splitResidual), ("TWO_LEVEL_SUM", opts.twoLevelSum),
            ],
            grid: (blocks * sg * 32, ty, splits), threadGroup: (sg * 32, 1, 1),
            outputShapes: [outShape], outputDTypes: [.float32]
        )[0]
        return splits == 1 ? out : out.sum(axis: 0)
    }

    static func planUnifiedMoE1024(
        eidsFlat: MLXArray, numExperts: Int, v: Int, useMetal: Bool
    ) -> LAMQMoEWorkPlan {
        let ns = eidsFlat.size
        let cap = min(ns, (ns + (numExperts + 1) * (v - 1)) / v)
        let safeIDs = sanitizeExpertIDs(eidsFlat, numExperts: numExperts)
        guard useMetal, Device.defaultDevice() == .gpu else {
            return cpuPlanUnifiedMoE(safeIDs: safeIDs, numExperts: numExperts, capacity: cap, bucketSpan: v, slotCount: ns)
        }
        let sentinel = numExperts <= 128 ? 128 : 1024
        let outputs = LAMQWave1KernelRegistry.moePlan1024Kernel(
            [safeIDs, MLXArray([UInt32(ns), UInt32(numExperts), 0, 0, 0, 0, 0, 0])],
            template: [("V", v), ("SENTINEL", sentinel)],
            grid: (256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[cap + 1], [cap * v]], outputDTypes: [.uint32, .uint32]
        )
        record { $0.moePlanHits &+= 1 }
        return LAMQMoEWorkPlan(desc: outputs[0], order: outputs[1], capacity: cap, bucketSpan: v, slotCount: ns)
    }

    static func cpuPlanUnifiedMoE(
        safeIDs: MLXArray, numExperts: Int = 128, capacity: Int, bucketSpan: Int, slotCount: Int
    ) -> LAMQMoEWorkPlan {
        eval(safeIDs)
        let sentinel = numExperts <= 128 ? 128 : 1024
        var buckets = [[UInt32]](repeating: [], count: sentinel + 1)
        for (slot, raw) in safeIDs.asArray(UInt32.self).enumerated() { buckets[Int(min(raw, UInt32(sentinel)))].append(UInt32(slot)) }
        var desc = [UInt32](repeating: 0, count: capacity + 1)
        var order = [UInt32](repeating: 0, count: capacity * bucketSpan)
        var unit = 0
        let shift = sentinel <= 128 ? 8 : 12
        for bucket in 0 ... sentinel {
            let slots = buckets[bucket]
            var start = 0
            while start < slots.count {
                let count = min(bucketSpan, slots.count - start)
                desc[1 + unit] = UInt32(bucket) | (UInt32(count) << UInt32(shift))
                for j in 0 ..< count { order[unit * bucketSpan + j] = slots[start + j] }
                unit += 1; start += bucketSpan
            }
        }
        desc[0] = UInt32(unit)
        return LAMQMoEWorkPlan(desc: MLXArray(desc), order: MLXArray(order), capacity: capacity, bucketSpan: bucketSpan, slotCount: slotCount)
    }

    public static func planRaggedMoEMPP(
        eidsFlat: MLXArray, numExperts: Int, maxSubtilesPerTile: Int = 4, useMetal: Bool = true
    ) -> LAMQRaggedMoEPlan? {
        let ns = eidsFlat.size
        guard ns > 0, numExperts >= 1, numExperts <= 1024 else { return nil }
        let ms = min(4, max(1, maxSubtilesPerTile))
        let maxRows = ((ns + numExperts * 15) / 16 + 1) * 16
        let maxTiles = (maxRows / 16) + numExperts
        let safeIDs = sanitizeExpertIDs(eidsFlat, numExperts: numExperts)
        guard useMetal, Device.defaultDevice() == .gpu else {
            return cpuPlanRaggedMoE(safeIDs: safeIDs, numExperts: numExperts, ms: ms, slotCount: ns)
        }
        let out = LAMQWave1KernelRegistry.moeRaggedScanKernel(
            [safeIDs, MLXArray([UInt32(ns), UInt32(numExperts), UInt32(ms), 0, 0, 0, 0, 0])],
            grid: (256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[maxTiles, 2], [ns], [maxRows], [8]],
            outputDTypes: [.int32, .int32, .int32, .uint32],
            initValue: -1
        )
        eval(out[3])
        let meta = out[3].asArray(UInt32.self)
        let nTiles = Int(meta[0])
        let allRows = Int(meta[1])
        record { $0.moePlanHits &+= 1 }
        return LAMQRaggedMoEPlan(
            tiles: out[0][0 ..< max(1, nTiles)],
            slotToRow: out[1],
            rowToSlot: out[2][0 ..< max(1, allRows)],
            planMeta: out[3],
            geometry: LAMQRaggedMoEGeometry(
                numTiles: nTiles, paddedRows: allRows, slotCount: ns,
                maxSubtilesPerTile: ms, numExperts: numExperts
            )
        )
    }
}

extension LAMQMetal4DenseAndMoEKernels {
    private static func cpuPlanRaggedMoE(
        safeIDs: MLXArray, numExperts: Int, ms: Int, slotCount: Int
    ) -> LAMQRaggedMoEPlan {
        eval(safeIDs)
        var buckets = [[Int32]](repeating: [], count: numExperts)
        for (slot, raw) in safeIDs.asArray(UInt32.self).enumerated() {
            let e = Int(raw)
            if e < numExperts { buckets[e].append(Int32(slot)) }
        }
        var tiles: [Int32] = []
        var rowToSlot: [Int32] = []
        var slotToRow = [Int32](repeating: -1, count: slotCount)
        var curRow = 0
        for e in 0 ..< numExperts {
            let slots = buckets[e]
            let tot = slots.count
            let nsub = (tot + 15) / 16
            for (idx, s) in slots.enumerated() { slotToRow[Int(s)] = Int32(curRow + idx) }
            rowToSlot.append(contentsOf: slots)
            rowToSlot.append(contentsOf: repeatElement(Int32(-1), count: nsub * 16 - tot))
            let nt = (nsub + ms - 1) / ms
            for k in 0 ..< nt {
                let n = min(ms, nsub - k * ms)
                tiles.append(Int32(e | (n << 16)))
                tiles.append(Int32(curRow + k * ms * 16))
            }
            curRow += nsub * 16
        }
        let nTiles = tiles.count / 2
        let tilesArr = tiles.isEmpty ? MLXArray.zeros([1, 2], type: Int32.self) : MLXArray(tiles, [nTiles, 2])
        let rowArr = rowToSlot.isEmpty ? MLXArray([-1], [1]) : MLXArray(rowToSlot)
        let meta = MLXArray([UInt32(nTiles), UInt32(curRow), 0, 0, 0, 0, 0, 0])
        return LAMQRaggedMoEPlan(
            tiles: tilesArr, slotToRow: MLXArray(slotToRow), rowToSlot: rowArr, planMeta: meta,
            geometry: LAMQRaggedMoEGeometry(
                numTiles: nTiles, paddedRows: curRow, slotCount: slotCount,
                maxSubtilesPerTile: ms, numExperts: numExperts
            )
        )
    }

    static func dispatchRaggedMoEMPP(
        _ req: LAMQUnifiedMoERequest, ns: Int, useCoopK4: Bool? = nil
    ) -> MLXArray {
        let g = req.geometry
        let opts = req.options.mppOptions
        let (baseArgs, meta, numExperts) = buildMoEBaseArgs(req, ns: ns)
        guard let plan = planRaggedMoEMPP(
            eidsFlat: req.expertIndices, numExperts: numExperts, maxSubtilesPerTile: opts.maxSubtilesPerTile
        ) else {
            return referenceUnifiedMoE(req)
        }
        guard plan.numTiles > 0, plan.paddedRows > 0 else {
            return MLXArray.zeros([ns, g.outFeatures], dtype: .float32)
        }
        let xF32 = contiguous(req.x.dtype == .float32 ? req.x : req.x.asType(.float32)).reshaped(-1)
        let xs = LAMQWave1KernelRegistry.moeRaggedGatherKernel(
            [padMin8(xF32, dtype: .float32), padMin8(plan.rowToSlot, dtype: .int32), plan.planMeta,
             MLXArray([UInt32(g.inFeatures), UInt32(g.xDivisor), 0, 0, 0, 0, 0, 0])],
            template: [("HAS_RESIDUAL", opts.splitResidual)],
            grid: (plan.paddedRows * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[opts.splitResidual ? 2 * plan.paddedRows : plan.paddedRows, g.inFeatures]],
            outputDTypes: [.float16]
        )[0]
        let yPad = runRaggedProjMPP(
            xs: xs, req: req, baseArgs: (baseArgs, meta), plan: plan, useCoopK4: useCoopK4
        )
        let colBlocks = (g.outFeatures + 255) / 256
        return LAMQWave1KernelRegistry.moeRaggedScatterKernel(
            [yPad, padMin8(plan.slotToRow, dtype: .int32), MLXArray([UInt32(ns), UInt32(g.outFeatures), 0, 0, 0, 0, 0, 0])],
            grid: (colBlocks * 256, ns, 1), threadGroup: (256, 1, 1),
            outputShapes: [[ns, g.outFeatures]], outputDTypes: [.float32]
        )[0]
    }

    private static func runRaggedProjMPP(
        xs: MLXArray, req: LAMQUnifiedMoERequest, baseArgs: (args: [MLXArray], meta: MLXArray),
        plan: LAMQRaggedMoEPlan, useCoopK4: Bool?
    ) -> MLXArray {
        let g = req.geometry
        let opts = req.options.mppOptions
        let rowsPerGroup = g.outFeatures / g.rowGroups
        let sg = 4
        let tn = 16
        let groupRows = sg * tn
        let blocksPerRG = (rowsPerGroup + groupRows - 1) / groupRows
        let totalBlocks = blocksPerRG * g.rowGroups
        let coopK4 = useCoopK4 ?? supportsCoopK4
        record {
            $0.moeLargeMPPHits &+= 1
            $0.moeRaggedMPPHits &+= 1
            if opts.splitResidual { $0.splitResidualPasses &+= 1 }
            if opts.twoLevelSum { $0.twoLevelSumPasses &+= 1 }
        }
        let inputs = [xs] + Array(baseArgs.args.dropFirst()) + [plan.tiles.reshaped(-1), plan.planMeta, baseArgs.meta]
        return LAMQWave1KernelRegistry.moeRaggedProjMPPKernel(
            inputs,
            template: [
                ("M", g.outFeatures), ("R", rowsPerGroup), ("N", g.inFeatures), ("GROUPS", g.rowGroups),
                ("MS", plan.maxSubtilesPerTile), ("TN", tn), ("SG", sg),
                ("COOP_K4", coopK4), ("HAS_RESIDUAL", opts.splitResidual), ("TWO_LEVEL_SUM", opts.twoLevelSum),
            ],
            grid: (totalBlocks * sg * 32, plan.numTiles, 1), threadGroup: (sg * 32, 1, 1),
                outputShapes: [[plan.paddedRows, g.outFeatures]], outputDTypes: [.float32]
        )[0]
    }
}

extension LAMQMetal4DenseAndMoEKernels {
    private static func raggedMoESwiGLUReference(
        gateUpRequest: LAMQUnifiedMoERequest, downRequest: LAMQUnifiedMoERequest,
        routingWeights: MLXArray?, ns: Int
    ) -> MLXArray {
        let halfM = gateUpRequest.geometry.outFeatures / 2
        let gDN = downRequest.geometry
        let gu = referenceUnifiedMoE(gateUpRequest)
        let gate = gu[0..., ..<halfM]
        let up = gu[0..., halfM...]
        let act = (gate * sigmoid(gate)).asType(.float16)
        let dn = referenceUnifiedMoE(LAMQUnifiedMoERequest(
            x: act * up.asType(.float16), expertIndices: downRequest.expertIndices,
            weights: downRequest.weights, expertMap: downRequest.expertMap,
            geometry: LAMQMoEGeometry(
                outFeatures: gDN.outFeatures, inFeatures: gDN.inFeatures,
                xDivisor: 1, rowGroups: gDN.rowGroups
            ),
            options: downRequest.options
        ))
        guard let routingWeights else { return dn }
        let k = routingWeights.dim(-1)
        let tok = ns / max(1, k)
        return MoEWeightedSumKernel.combine(expertOutputs: dn.reshaped(tok, k, gDN.outFeatures), weights: routingWeights)
    }

    public static func raggedMoEGateUpSwiGLUMPP(
        gateUpRequest: LAMQUnifiedMoERequest, downRequest: LAMQUnifiedMoERequest,
        routingWeights: MLXArray? = nil, useCoopK4: Bool? = nil
    ) -> MLXArray {
        let ns = gateUpRequest.expertIndices.size
        let gGU = gateUpRequest.geometry
        let gDN = downRequest.geometry
        let halfM = gGU.outFeatures / 2
        let opts = gateUpRequest.options.mppOptions
        guard Device.defaultDevice() == .gpu, supportsMetal4,
              gateUpRequest.options.backend != .reference,
              canUseUnifiedMoEEvolved(geometry: gGU, slotCount: ns),
              canUseUnifiedMoEEvolved(geometry: gDN, slotCount: ns),
              gGU.outFeatures == halfM * 2, gDN.inFeatures == halfM,
              let plan = planRaggedMoEMPP(
                  eidsFlat: gateUpRequest.expertIndices,
                  numExperts: max(1, gateUpRequest.expertMap.formatIDs.size / max(1, gGU.rowGroups)),
                  maxSubtilesPerTile: opts.maxSubtilesPerTile
              )
        else {
            return raggedMoESwiGLUReference(
                gateUpRequest: gateUpRequest, downRequest: downRequest,
                routingWeights: routingWeights, ns: ns
            )
        }
        guard plan.numTiles > 0, plan.paddedRows > 0 else {
            return MLXArray.zeros([ns, gDN.outFeatures], dtype: .float32)
        }
        let xF32 = contiguous(gateUpRequest.x.dtype == .float32 ? gateUpRequest.x : gateUpRequest.x.asType(.float32)).reshaped(-1)
        let xs = LAMQWave1KernelRegistry.moeRaggedGatherKernel(
            [padMin8(xF32, dtype: .float32), padMin8(plan.rowToSlot, dtype: .int32), plan.planMeta,
             MLXArray([UInt32(gGU.inFeatures), UInt32(gGU.xDivisor), 0, 0, 0, 0, 0, 0])],
            template: [("HAS_RESIDUAL", opts.splitResidual)],
            grid: (plan.paddedRows * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[opts.splitResidual ? 2 * plan.paddedRows : plan.paddedRows, gGU.inFeatures]],
            outputDTypes: [.float16]
        )[0]
        let (guArgs, guMeta, _) = buildMoEBaseArgs(gateUpRequest, ns: ns)
        let guPad = runRaggedProjMPP(xs: xs, req: gateUpRequest, baseArgs: (guArgs, guMeta), plan: plan, useCoopK4: useCoopK4)
        let hs = LAMQWave1KernelRegistry.moeRaggedSwiGLUPrepKernel(
            [guPad, plan.planMeta, MLXArray([UInt32(halfM), 0, 0, 0, 0, 0, 0, 0])],
            template: [("HAS_RESIDUAL", opts.splitResidual)],
            grid: (plan.paddedRows * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[opts.splitResidual ? 2 * plan.paddedRows : plan.paddedRows, halfM]],
            outputDTypes: [.float16]
        )[0]
        let (dnArgs, dnMeta, _) = buildMoEBaseArgs(downRequest, ns: ns)
        let dnPad = runRaggedProjMPP(xs: hs, req: downRequest, baseArgs: (dnArgs, dnMeta), plan: plan, useCoopK4: useCoopK4)
        let scattered = LAMQWave1KernelRegistry.moeRaggedScatterKernel(
            [dnPad, padMin8(plan.slotToRow, dtype: .int32), MLXArray([UInt32(ns), UInt32(gDN.outFeatures), 0, 0, 0, 0, 0, 0])],
            grid: (((gDN.outFeatures + 255) / 256) * 256, ns, 1), threadGroup: (256, 1, 1),
            outputShapes: [[ns, gDN.outFeatures]], outputDTypes: [.float32]
        )[0]
        guard let routingWeights else { return scattered }
        let k = routingWeights.dim(-1)
        let tok = ns / max(1, k)
        return MoEWeightedSumKernel.combine(expertOutputs: scattered.reshaped(tok, k, gDN.outFeatures), weights: routingWeights)
    }
}
