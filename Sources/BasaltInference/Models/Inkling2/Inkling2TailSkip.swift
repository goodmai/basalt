import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Synchronization

public struct Inkling2TailSkipConfig: Sendable, Equatable, Codable {
    public static let totalVisits = 48
    public static let allVisitsMask: UInt64 = (UInt64(1) << 48) - 1

    public var enabled: Bool
    public var threshold: Float
    public var firstRank: Int
    public var visitMask: UInt64
    public var cap: Float
    public var renorm: Bool
    public var coldOnly: Bool

    public init(enabled: Bool = false, threshold: Float = 0.05, firstRank: Int = 7, visitMask: UInt64 = 0, renorm: Bool = true) {
        (self.enabled, self.threshold, self.firstRank, self.visitMask, self.cap, self.renorm, self.coldOnly) = (enabled, threshold, firstRank, visitMask, 0.0, renorm, false)
    }

    public static let off = Inkling2TailSkipConfig()
    public static let turbo = Inkling2TailSkipConfig(enabled: true, threshold: 0.08, firstRank: 7, visitMask: visitRangeMask(30 ... 41), renorm: false)
    public static let turboMax = Inkling2TailSkipConfig(enabled: true, threshold: 0.08, firstRank: 6, visitMask: allVisitsMask, renorm: true)

    public static func visitRangeMask(_ range: ClosedRange<Int>) -> UInt64 {
        var mask: UInt64 = 0
        for v in range where v >= 0 && v < totalVisits { mask |= (UInt64(1) << v) }
        return mask
    }

    public func applies(toVisit visit: Int) -> Bool {
        guard enabled, visit >= 0, visit < Self.totalVisits else { return false }
        return (visitMask & (UInt64(1) << visit)) != 0
    }

    public static func parse(_ specIn: String) throws(BasaltError) -> Inkling2TailSkipConfig {
        let trimmed = specIn.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed == "off" || trimmed == "0" { return .off }
        if trimmed == "turbo" { return .turbo }
        if trimmed == "turbo-max" || trimmed == "turbo_max" { return .turboMax }
        var cfg = Inkling2TailSkipConfig(enabled: true, threshold: 0.05, firstRank: 7, visitMask: visitRangeMask(18 ... 41), renorm: true)
        for part in trimmed.split(separator: ",", omittingEmptySubsequences: true) {
            let eq = part.firstIndex(of: "=")
            let key = String(eq.map { part[..<$0] } ?? part)
            let val = eq.map { String(part[part.index(after: $0)...]) } ?? ""
            try applyKey(key, value: val, to: &cfg)
        }
        guard (2 ... 8).contains(cfg.firstRank) else { throw .invalidRequestStructure(details: "inkling tail-skip rank must be 2..8, got \(cfg.firstRank)") }
        guard cfg.threshold >= 0 && cfg.threshold <= 0.5 else { throw .invalidRequestStructure(details: "inkling tail-skip thr must be 0..0.5, got \(cfg.threshold)") }
        guard cfg.cap >= 0 && cfg.cap <= 1.0 else { throw .invalidRequestStructure(details: "inkling tail-skip cap must be 0..1, got \(cfg.cap)") }
        return cfg
    }

    private static func applyKey(_ key: String, value: String, to cfg: inout Inkling2TailSkipConfig) throws(BasaltError) {
        switch key {
        case "thr":
            guard let v = Float(value) else { throw .invalidRequestStructure(details: "bad thr: \(value)") }
            cfg.threshold = v
        case "rank":
            guard let v = Int(value) else { throw .invalidRequestStructure(details: "bad rank: \(value)") }
            cfg.firstRank = v
        case "cap":
            guard let v = Float(value) else { throw .invalidRequestStructure(details: "bad cap: \(value)") }
            cfg.cap = v
        case "renorm": cfg.renorm = (Int(value) ?? 0) != 0
        case "cold": cfg.coldOnly = (Int(value) ?? 0) != 0
        case "visits": cfg.visitMask = try parseVisits(value)
        case "on": break
        default: throw .invalidRequestStructure(details: "unknown inkling tail-skip key: \(key)")
        }
    }

    public static func parseVisits(_ spec: String) throws(BasaltError) -> UInt64 {
        if spec == "all" { return allVisitsMask }
        var mask: UInt64 = 0
        for token in spec.split(separator: "+", omittingEmptySubsequences: true) {
            let bounds = token.split(separator: "-")
            let (start, end): (Int, Int)
            if bounds.count == 2, let a = Int(bounds[0]), let b = Int(bounds[1]) {
                (start, end) = (a, b)
            } else if bounds.count == 1, let a = Int(bounds[0]) {
                (start, end) = (a, a)
            } else {
                throw .invalidRequestStructure(details: "bad visits range: \(spec)")
            }
            guard start >= 0, end >= start, end < totalVisits else {
                throw .invalidRequestStructure(details: "visits out of 0..47: \(spec)")
            }
            mask |= visitRangeMask(start ... end)
        }
        guard mask != 0 else { throw .invalidRequestStructure(details: "empty visits mask: \(spec)") }
        return mask
    }
}

public struct Inkling2TailSkipStats: Sendable, Equatable {
    public var exactSlots: Int = 0
    public var keptSlots: Int = 0
    public var droppedSlots: Int = 0
    public var coldSlots: Int = 0
    public var coldSkippedSlots: Int = 0

    public mutating func merge(_ other: Inkling2TailSkipStats) {
        exactSlots += other.exactSlots
        keptSlots += other.keptSlots
        droppedSlots += other.droppedSlots
        coldSlots += other.coldSlots
        coldSkippedSlots += other.coldSkippedSlots
    }
}

public struct Inkling2TailSkipKernelStatus: Sendable, Equatable, Codable {
    public let gpuAvailable: Bool
    public let metalHits: UInt64
    public let fallbackHits: UInt64
    public let lastFallbackReason: String?

    public var isActive: Bool { gpuAvailable && metalHits > 0 }
}

private let tailSkipFilterHeader = """
    #include <metal_math>
    template <typename P> inline uint ink2_ts_u32(P ptr, ulong idx) { return uint(ptr[idx]); }
    template <typename P> inline int ink2_ts_i32(P ptr, ulong idx) { return int(ptr[idx]); }
    template <typename P> inline float ink2_ts_f32(P ptr, ulong idx) { return float(ptr[idx]); }
    template <typename P> inline uint ink2_ts_u8(P ptr, ulong idx) { return uint(ptr[idx]); }
    """

private let tailSkipFilterSource = """
    const uint rows = ink2_ts_u32(params, 0ul);
    const uint row = uint(thread_position_in_grid.x);
    if (row >= rows) { return; }
    const int top_k = int(ink2_ts_u32(params, 1ul));
    const int first_rank0 = int(ink2_ts_u32(params, 2ul));
    const float threshold = as_type<float>(ink2_ts_u32(params, 3ul));
    const float cap = as_type<float>(ink2_ts_u32(params, 4ul));
    const float route_scale = as_type<float>(ink2_ts_u32(params, 5ul));
    const uint flags = ink2_ts_u32(params, 6ul);
    const int mask_len = int(ink2_ts_u32(params, 7ul));
    const bool renorm = (flags & 1u) != 0u;
    const bool cold_only = (flags & 2u) != 0u;
    const bool has_mask = (flags & 4u) != 0u;
    const ulong base = ulong(row) * ulong(top_k);
    float sum_p = 0.0f;
    for (int r = 0; r < top_k; ++r) {
        const ulong pos = base + ulong(r);
        const float s_r = ink2_ts_f32(scores, pos);
        sum_p += s_r;
        out_idx[pos] = ink2_ts_i32(indices, pos);
        out_w[pos] = s_r;
    }
    float kept_sum = 0.0f;
    const int limit0 = min(first_rank0, top_k);
    for (int r = 0; r < limit0; ++r) { kept_sum += ink2_ts_f32(scores, base + ulong(r)); }
    float dropped_share = 0.0f;
    int dropped_cnt = 0, cold_cnt = 0, cold_skipped_cnt = 0;
    for (int r = first_rank0; r < top_k; ++r) {
        const ulong pos = base + ulong(r);
        const int exp_id = ink2_ts_i32(indices, pos);
        const bool is_cold = has_mask ? ((exp_id >= 0 && exp_id < mask_len) ? (ink2_ts_u8(res_mask, ulong(exp_id)) == 0u) : true) : false;
        if (is_cold) { cold_cnt += 1; }
        const float s_r = ink2_ts_f32(scores, pos);
        const float share = (sum_p > 0.0f) ? metal::precise::divide(s_r, sum_p) : 0.0f;
        const bool within_cap = (cap == 0.0f) || ((dropped_share + share) <= cap);
        if ((share <= threshold) && within_cap && (!cold_only || is_cold)) {
            out_idx[pos] = -1;
            out_w[pos] = 0.0f;
            dropped_share += share;
            dropped_cnt += 1;
            if (is_cold) { cold_skipped_cnt += 1; }
        } else {
            kept_sum += s_r;
        }
    }
    const float denom = renorm ? kept_sum : sum_p;
    const float scale = (denom > 0.0f) ? metal::precise::divide(route_scale, denom) : 0.0f;
    for (int r = 0; r < top_k; ++r) {
        const ulong pos = base + ulong(r);
        out_w[pos] = (denom > 0.0f) ? (out_w[pos] * scale) : 0.0f;
    }
    const ulong cbase = ulong(row) * 3ul;
    row_counts[cbase] = dropped_cnt;
    row_counts[cbase + 1ul] = cold_cnt;
    row_counts[cbase + 2ul] = cold_skipped_cnt;
    """

private let ink2TailSkipFilterKernel = MLXFast.metalKernel(
    name: "ink2_tail_skip_filter",
    inputNames: ["scores", "indices", "res_mask", "params"],
    outputNames: ["out_idx", "out_w", "row_counts"],
    source: tailSkipFilterSource,
    header: tailSkipFilterHeader
)

public enum Inkling2TailSkipRouter {
    private struct RowState {
        var outIdx: [Int32]
        var outW: [Float]
        var stats = Inkling2TailSkipStats()
    }

    private struct RowFilterContext {
        let topK: Int
        let routeScale: Float
        let config: Inkling2TailSkipConfig
        let residentMask: [Bool]?
    }

    public static func filterRows(
        selectedScores: [Float], selectedIndices: [Int32], topK: Int,
        routeScale: Float, config: Inkling2TailSkipConfig, residentMask: [Bool]? = nil
    ) -> (indices: [Int32], weights: [Float], stats: Inkling2TailSkipStats) {
        let rows = selectedIndices.count / max(1, topK)
        var state = RowState(outIdx: selectedIndices, outW: [Float](repeating: 0, count: selectedIndices.count))
        let context = RowFilterContext(topK: topK, routeScale: routeScale, config: config, residentMask: residentMask)
        for row in 0 ..< rows { filterSingleRow(base: row * topK, selectedScores: selectedScores, context: context, state: &state) }
        state.stats.keptSlots = state.stats.exactSlots - state.stats.droppedSlots
        return (state.outIdx, state.outW, state.stats)
    }

    private static func filterSingleRow(base: Int, selectedScores: [Float], context: RowFilterContext, state: inout RowState) {
        let (topK, cfg) = (context.topK, context.config)
        let firstRank0 = max(1, cfg.firstRank - 1)
        var rowProbs = Array(selectedScores[base ..< (base + topK)])
        let sumP = rowProbs.reduce(0, +)
        var droppedShare: Float = 0
        for r in firstRank0 ..< topK {
            let expertId = Int(state.outIdx[base + r])
            let isCold = isExpertCold(expertId, residentMask: context.residentMask)
            if isCold { state.stats.coldSlots += 1 }
            let share = sumP > 0 ? rowProbs[r] / sumP : 0
            if shouldDropSlot(share: share, droppedShare: droppedShare, isCold: isCold, config: cfg) {
                state.outIdx[base + r] = -1
                rowProbs[r] = 0
                droppedShare += share
                state.stats.droppedSlots += 1
                if isCold { state.stats.coldSkippedSlots += 1 }
            }
        }
        let denom: Float = cfg.renorm ? rowProbs.reduce(0, +) : sumP
        let scale = denom > 0 ? context.routeScale / denom : 0
        for r in 0 ..< topK { state.outW[base + r] = rowProbs[r] * scale }
        state.stats.exactSlots += topK
    }

    private static func isExpertCold(_ expertId: Int, residentMask: [Bool]?) -> Bool {
        guard let residentMask else { return false }
        return expertId >= 0 && expertId < residentMask.count ? !residentMask[expertId] : true
    }

    private static func shouldDropSlot(share: Float, droppedShare: Float, isCold: Bool, config: Inkling2TailSkipConfig) -> Bool {
        let withinThr = share <= config.threshold
        let withinCap = config.cap == 0 || (droppedShare + share) <= config.cap
        return withinThr && withinCap && (!config.coldOnly || isCold)
    }
}

extension Inkling2TailSkipRouter {
    private struct CounterState: Sendable {
        var metalHits: UInt64 = 0
        var fallbackHits: UInt64 = 0
        var lastFallbackReason: String?
    }

    private static let counters = Mutex<CounterState>(CounterState())

    public static func nativeKernelStatus() -> Inkling2TailSkipKernelStatus {
        let gpu = Device.defaultDevice() == .gpu
        return counters.withLock { box in
            Inkling2TailSkipKernelStatus(gpuAvailable: gpu, metalHits: box.metalHits, fallbackHits: box.fallbackHits, lastFallbackReason: box.lastFallbackReason)
        }
    }

    public static func resetKernelStatus() { counters.withLock { $0 = CounterState() } }

    public static func filterRowsGPU(
        selectedScores: MLXArray, selectedIndices: MLXArray, topK: Int,
        routeScale: Float, config: Inkling2TailSkipConfig, residentMask: [Bool]? = nil
    ) -> (indices: MLXArray, weights: MLXArray, counts: MLXArray) {
        let origShape = selectedIndices.shape
        let rows = topK > 0 ? selectedIndices.size / topK : 0
        guard rows > 0, topK > 0, selectedScores.size == selectedIndices.size, rows * topK == selectedIndices.size else {
            return (selectedIndices.asType(.int32), MLXArray.zeros(origShape, dtype: .float32), MLXArray.zeros([3], dtype: .int32))
        }
        guard Device.defaultDevice() == .gpu else {
            counters.withLock { box in box.fallbackHits &+= 1; box.lastFallbackReason = "cpu_device" }
            NativeKernelStatusRegistry.shared.recordKernelFallback("ink2_tail_skip_filter", category: "inkling2_moe", reason: "cpu_device")
            let cpu = filterRows(
                selectedScores: selectedScores.asType(.float32).asArray(Float.self),
                selectedIndices: selectedIndices.asType(.int32).asArray(Int32.self),
                topK: topK, routeScale: routeScale, config: config, residentMask: residentMask
            )
            let counts = MLXArray([Int32(cpu.stats.droppedSlots), Int32(cpu.stats.coldSlots), Int32(cpu.stats.coldSkippedSlots)])
            return (MLXArray(cpu.indices).reshaped(origShape), MLXArray(cpu.weights).reshaped(origShape), counts)
        }
        let scoresFlat = contiguous(selectedScores.asType(.float32).reshaped(rows, topK))
        let indicesFlat = contiguous(selectedIndices.asType(.int32).reshaped(rows, topK))
        let maskBytes = residentMask.map { $0.map { UInt8($0 ? 1 : 0) } } ?? [UInt8(1)]
        let maskArr = MLXArray(maskBytes.isEmpty ? [UInt8(0)] : maskBytes)
        let flags = UInt32((config.renorm ? 1 : 0) | (config.coldOnly ? 2 : 0) | (residentMask != nil ? 4 : 0))
        let params = MLXArray([
            UInt32(rows), UInt32(topK), UInt32(max(1, config.firstRank - 1)),
            config.threshold.bitPattern, config.cap.bitPattern, routeScale.bitPattern,
            flags, UInt32(residentMask?.count ?? 0), UInt32(0), UInt32(0), UInt32(0), UInt32(0),
        ])
        let tg = min(256, max(32, ((rows + 31) / 32) * 32))
        let gridX = ((rows + tg - 1) / tg) * tg
        counters.withLock { $0.metalHits &+= 1 }
        NativeKernelStatusRegistry.shared.recordKernelHit("ink2_tail_skip_filter", category: "inkling2_moe", uses64BitOffsets: true)
        let outs = ink2TailSkipFilterKernel(
            [scoresFlat, indicesFlat, maskArr, params], grid: (gridX, 1, 1), threadGroup: (tg, 1, 1),
            outputShapes: [[rows, topK], [rows, topK], [rows, 3]], outputDTypes: [.int32, .float32, .int32]
        )
        return (outs[0].reshaped(origShape), outs[1].reshaped(origShape), outs[2].sum(axis: 0))
    }

    static func statsFromCounts(exactSlots: Int, counts: MLXArray) -> Inkling2TailSkipStats {
        let raw = counts.asType(.int32).asArray(Int32.self)
        let (dropped, cold, coldSkipped) = (raw.count > 0 ? Int(raw[0]) : 0, raw.count > 1 ? Int(raw[1]) : 0, raw.count > 2 ? Int(raw[2]) : 0)
        return Inkling2TailSkipStats(exactSlots: exactSlots, keptSlots: exactSlots - dropped, droppedSlots: dropped, coldSlots: cold, coldSkippedSlots: coldSkipped)
    }
}

extension Inkling2Router {
    func routeWithTailSkipGPU(
        _ x: MLXArray, config: Inkling2TailSkipConfig, visit: Int, residentMask: [Bool]? = nil
    ) -> (indices: MLXArray, weights: MLXArray, counts: MLXArray?) {
        guard config.applies(toVisit: visit) else {
            let (indices, weights) = self(x)
            return (indices, weights, nil)
        }
        let scores = sigmoid(matmul(x.asType(.float32), weight.asType(.float32).transposed()))
        let biased = scores + correction.asType(.float32)
        let sortedTop = argSort(-biased, axis: -1)[.ellipsis, ..<topK].asType(.int32)
        let topScores = takeAlong(scores, sortedTop, axis: -1).asType(.float32)
        let filtered = Inkling2TailSkipRouter.filterRowsGPU(
            selectedScores: topScores, selectedIndices: sortedTop,
            topK: topK, routeScale: routeScale, config: config, residentMask: residentMask
        )
        return (filtered.indices, filtered.weights, filtered.counts)
    }

    func routeWithTailSkip(
        _ x: MLXArray, config: Inkling2TailSkipConfig, visit: Int, residentMask: [Bool]? = nil
    ) -> (indices: MLXArray, weights: MLXArray, stats: Inkling2TailSkipStats) {
        let routed = routeWithTailSkipGPU(x, config: config, visit: visit, residentMask: residentMask)
        let total = routed.indices.size
        guard let counts = routed.counts else {
            return (routed.indices, routed.weights, Inkling2TailSkipStats(exactSlots: total, keptSlots: total))
        }
        return (routed.indices, routed.weights, Inkling2TailSkipRouter.statsFromCounts(exactSlots: total, counts: counts))
    }
}

extension Inkling2SparseMoE {
    func forwardTailSkipGPU(_ x: MLXArray, probe: (any ForwardProbe)?, layer: Int, visitContext: Inkling2VisitContext) -> MLXArray {
        let routed = router.routeWithTailSkipGPU(x, config: visitContext.tailSkip, visit: visitContext.visit, residentMask: visitContext.residentMask)
        if let collector = visitContext.collector {
            if let counts = routed.counts {
                collector.recordDeferred(exactSlots: routed.indices.size, counts: counts)
            } else {
                let total = routed.indices.size
                collector.record(Inkling2TailSkipStats(exactSlots: total, keptSlots: total))
            }
        }
        probe?.routerTopK(layer: layer, indices: routed.indices, gates: routed.weights)
        return experts.forwardWithTailSkip(x, indices: routed.indices, weights: routed.weights)
    }
}

extension Inkling2Experts {
    func forwardWithTailSkip(_ x: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray {
        guard indices.dim(-1) > 0 else { return MLXArray.zeros(x.shape, dtype: x.dtype) }
        let activeMask = indices .>= Int32(0)
        let fallbackExpert = maximum(indices[.ellipsis, 0 ..< 1], MLXArray(Int32(0)))
        let safeIndices = MLX.where(activeMask, indices, fallbackExpert)
        let expertOut = self(x, indices: safeIndices)
        let safeWeights = MLX.where(activeMask, weights.asType(.float32), MLXArray(Float(0)))
        let weighted = MLX.where(activeMask.expandedDimensions(axis: -1), expertOut.asType(.float32) * safeWeights.expandedDimensions(axis: -1), MLXArray(Float(0)))
        return weighted.sum(axis: -2).asType(x.dtype)
    }
}

public final class Inkling2TailSkipCollector {
    private var accumulated = Inkling2TailSkipStats()
    private var pending: [(exactSlots: Int, counts: MLXArray)] = []

    public var stats: Inkling2TailSkipStats {
        get { materializePending(); return accumulated }
        set { pending.removeAll(); accumulated = newValue }
    }

    public init() {}
    public func record(_ step: Inkling2TailSkipStats) { accumulated.merge(step) }
    package func recordDeferred(exactSlots: Int, counts: MLXArray) { pending.append((exactSlots, counts)) }

    private func materializePending() {
        guard !pending.isEmpty else { return }
        let stackedCounts = stacked(pending.map(\.counts), axis: 0).sum(axis: 0)
        let totalExact = pending.reduce(0) { $0 + $1.exactSlots }
        pending.removeAll()
        accumulated.merge(Inkling2TailSkipRouter.statsFromCounts(exactSlots: totalExact, counts: stackedCounts))
    }
}

public struct Inkling2ForwardTailSkip {
    public let config: Inkling2TailSkipConfig
    public let residentMaskByVisit: [Int: [Bool]]
    public let collector: Inkling2TailSkipCollector?

    public init(config: Inkling2TailSkipConfig = .off, residentMaskByVisit: [Int: [Bool]] = [:], collector: Inkling2TailSkipCollector? = nil) {
        (self.config, self.residentMaskByVisit, self.collector) = (config, residentMaskByVisit, collector)
    }
}

public struct Inkling2VisitContext {
    public let visit: Int
    public let tailSkip: Inkling2TailSkipConfig
    public let residentMask: [Bool]?
    public let collector: Inkling2TailSkipCollector?
    public var probe: (any ForwardProbe)?

    public init(visit: Int = 0, tailSkip: Inkling2TailSkipConfig = .off, residentMask: [Bool]? = nil, collector: Inkling2TailSkipCollector? = nil, probe: (any ForwardProbe)? = nil) {
        (self.visit, self.tailSkip, self.residentMask, self.collector, self.probe) = (visit, tailSkip, residentMask, collector, probe)
    }

    public var isTailSkipActive: Bool { tailSkip.applies(toVisit: visit) }
}

public struct Inkling2TailKLMetrics: Sendable, Equatable {
    public let meanKL: Double
    public let maxKL: Double
    public let meanDeltaNLL: Double
    public let top1Agreement: Double
    public let rowCount: Int
    public let stats: Inkling2TailSkipStats
}

public enum Inkling2TailKLVerifier {
    public static func evaluate(
        model: Inkling2Model, tokens: [Int32], scoredPositions: [Int],
        config: Inkling2TailSkipConfig, residentMaskByVisit: [Int: [Bool]] = [:]
    ) -> Inkling2TailKLMetrics {
        let tokenArr = MLXArray(tokens).reshaped(1, tokens.count)
        let baseLogits = model.forwardForTailKL(tokenArr, tailSkip: .off, residentMaskByVisit: [:]).logits.asType(.float32)
        let candOut = model.forwardForTailKL(tokenArr, tailSkip: config, residentMaskByVisit: residentMaskByVisit)
        let candLogits = candOut.logits.asType(.float32)
        eval(baseLogits, candLogits)
        let vocab = baseLogits.dim(-1)
        let (baseFlat, candFlat) = (baseLogits.asArray(Float.self), candLogits.asArray(Float.self))
        var (sumKL, maxKL, sumDNLL, top1Hits, count) = (0.0, 0.0, 0.0, 0, 0)
        for pos in scoredPositions where pos >= 0 && pos + 1 < tokens.count {
            let row = scoreRow(base: baseFlat, cand: candFlat, offset: pos * vocab, vocab: vocab, target: Int(tokens[pos + 1]))
            sumKL += row.kl
            maxKL = max(maxKL, row.kl)
            sumDNLL += row.dNLL
            if row.top1Match { top1Hits += 1 }
            count += 1
        }
        let denom = Double(max(1, count))
        return Inkling2TailKLMetrics(
            meanKL: sumKL / denom, maxKL: maxKL, meanDeltaNLL: sumDNLL / denom,
            top1Agreement: Double(top1Hits) / denom, rowCount: count, stats: candOut.stats
        )
    }

    private static func scoreRow(base: [Float], cand: [Float], offset: Int, vocab: Int, target: Int) -> (kl: Double, dNLL: Double, top1Match: Bool) {
        let (pRef, refMaxIdx, refNLL) = softmaxStats(logits: base, offset: offset, vocab: vocab, target: target)
        let (qCand, candMaxIdx, candNLL) = softmaxStats(logits: cand, offset: offset, vocab: vocab, target: target)
        var kl = 0.0
        for v in 0 ..< vocab where pRef[v] > 0 { kl += pRef[v] * (Foundation.log(pRef[v]) - Foundation.log(max(qCand[v], 1e-30))) }
        return (max(0.0, kl), candNLL - refNLL, refMaxIdx == candMaxIdx)
    }

    private static func softmaxStats(logits: [Float], offset: Int, vocab: Int, target: Int) -> (probs: [Double], top1: Int, nll: Double) {
        var (maxVal, maxIdx) = (Double(logits[offset]), 0)
        for v in 1 ..< vocab {
            let val = Double(logits[offset + v])
            if val > maxVal { (maxVal, maxIdx) = (val, v) }
        }
        var sumExp = 0.0
        var exps = [Double](repeating: 0, count: vocab)
        for v in 0 ..< vocab {
            let e = Foundation.exp(Double(logits[offset + v]) - maxVal)
            exps[v] = e
            sumExp += e
        }
        let inv = sumExp > 0 ? 1.0 / sumExp : 0.0
        for v in 0 ..< vocab { exps[v] *= inv }
        return (exps, maxIdx, -Foundation.log(max(exps[target], 1e-30)))
    }
}

extension Inkling2Model: PrefillHeadAliasTarget {
    public var lmHeadByteSize: Int64 { Int64(lmHead.weight.nbytes) }
    public var isLMHeadLoaded: Bool { lmHead.weight.size > 0 }
    public func unloadLMHeadForPrefill() -> Int64 { lmHeadAliasSlot.unload(lmHead) }
    public func reloadLMHeadAfterPrefill() throws(BasaltError) { try lmHeadAliasSlot.reload(into: lmHead) }

    func forwardForTailKL(_ tokens: MLXArray, tailSkip: Inkling2TailSkipConfig, residentMaskByVisit: [Int: [Bool]]) -> (logits: MLXArray, stats: Inkling2TailSkipStats) {
        let collector = Inkling2TailSkipCollector()
        let out = model.languageModel.forward(
            tokens, cache: nil,
            tailSkip: Inkling2ForwardTailSkip(config: tailSkip, residentMaskByVisit: residentMaskByVisit, collector: collector)
        )
        return (logits(out.hidden), collector.stats)
    }
}
