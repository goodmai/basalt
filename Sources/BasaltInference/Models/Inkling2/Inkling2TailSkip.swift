import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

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

    public init(
        enabled: Bool = false,
        threshold: Float = 0.05,
        firstRank: Int = 7,
        visitMask: UInt64 = 0,
        renorm: Bool = true
    ) {
        self.enabled = enabled
        self.threshold = threshold
        self.firstRank = firstRank
        self.visitMask = visitMask
        self.cap = 0.0
        self.renorm = renorm
        self.coldOnly = false
    }

    public static let off = Inkling2TailSkipConfig()

    public static let turbo = Inkling2TailSkipConfig(
        enabled: true,
        threshold: 0.08,
        firstRank: 7,
        visitMask: visitRangeMask(30 ... 41),
        renorm: false
    )

    public static let turboMax = Inkling2TailSkipConfig(
        enabled: true,
        threshold: 0.08,
        firstRank: 6,
        visitMask: allVisitsMask,
        renorm: true
    )

    public static func visitRangeMask(_ range: ClosedRange<Int>) -> UInt64 {
        var mask: UInt64 = 0
        for v in range where v >= 0 && v < totalVisits {
            mask |= (UInt64(1) << v)
        }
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
        var cfg = Inkling2TailSkipConfig(
            enabled: true, threshold: 0.05, firstRank: 7,
            visitMask: visitRangeMask(18 ... 41), renorm: true
        )
        for part in trimmed.split(separator: ",", omittingEmptySubsequences: true) {
            let eq = part.firstIndex(of: "=")
            let key = String(eq.map { part[..<$0] } ?? part)
            let val = eq.map { String(part[part.index(after: $0)...]) } ?? ""
            try applyKey(key, value: val, to: &cfg)
        }
        guard (2 ... 8).contains(cfg.firstRank) else {
            throw .invalidRequestStructure(details: "inkling tail-skip rank must be 2..8, got \(cfg.firstRank)")
        }
        guard cfg.threshold >= 0 && cfg.threshold <= 0.5 else {
            throw .invalidRequestStructure(details: "inkling tail-skip thr must be 0..0.5, got \(cfg.threshold)")
        }
        guard cfg.cap >= 0 && cfg.cap <= 1.0 else {
            throw .invalidRequestStructure(details: "inkling tail-skip cap must be 0..1, got \(cfg.cap)")
        }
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
        case "renorm":
            cfg.renorm = (Int(value) ?? 0) != 0
        case "cold":
            cfg.coldOnly = (Int(value) ?? 0) != 0
        case "visits":
            cfg.visitMask = try parseVisits(value)
        case "on":
            break
        default:
            throw .invalidRequestStructure(details: "unknown inkling tail-skip key: \(key)")
        }
    }

    public static func parseVisits(_ spec: String) throws(BasaltError) -> UInt64 {
        if spec == "all" { return allVisitsMask }
        var mask: UInt64 = 0
        for token in spec.split(separator: "+", omittingEmptySubsequences: true) {
            let bounds = token.split(separator: "-")
            let start: Int
            let end: Int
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
        guard mask != 0 else {
            throw .invalidRequestStructure(details: "empty visits mask: \(spec)")
        }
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

public enum Inkling2TailSkipRouter {
    private struct RowState {
        var outIdx: [Int32]
        var outW: [Float]
        var stats = Inkling2TailSkipStats()
    }

    public static func filterRows(
        selectedScores: [Float],
        selectedIndices: [Int32],
        topK: Int,
        routeScale: Float,
        config: Inkling2TailSkipConfig,
        residentMask: [Bool]? = nil
    ) -> (indices: [Int32], weights: [Float], stats: Inkling2TailSkipStats) {
        let rows = selectedIndices.count / max(1, topK)
        var state = RowState(
            outIdx: selectedIndices,
            outW: [Float](repeating: 0, count: selectedIndices.count)
        )
        let context = RowFilterContext(topK: topK, routeScale: routeScale, config: config, residentMask: residentMask)
        for row in 0 ..< rows {
            filterSingleRow(base: row * topK, selectedScores: selectedScores, context: context, state: &state)
        }
        state.stats.keptSlots = state.stats.exactSlots - state.stats.droppedSlots
        return (state.outIdx, state.outW, state.stats)
    }

    private struct RowFilterContext {
        let topK: Int
        let routeScale: Float
        let config: Inkling2TailSkipConfig
        let residentMask: [Bool]?
    }

    private static func filterSingleRow(
        base: Int,
        selectedScores: [Float],
        context: RowFilterContext,
        state: inout RowState
    ) {
        let topK = context.topK
        let cfg = context.config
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

    private static func shouldDropSlot(
        share: Float,
        droppedShare: Float,
        isCold: Bool,
        config: Inkling2TailSkipConfig
    ) -> Bool {
        let withinThr = share <= config.threshold
        let withinCap = config.cap == 0 || (droppedShare + share) <= config.cap
        return withinThr && withinCap && (!config.coldOnly || isCold)
    }
}

extension Inkling2Router {
    func routeWithTailSkip(
        _ x: MLXArray,
        config: Inkling2TailSkipConfig,
        visit: Int,
        residentMask: [Bool]? = nil
    ) -> (indices: MLXArray, weights: MLXArray, stats: Inkling2TailSkipStats) {
        guard config.applies(toVisit: visit) else {
            let (indices, weights) = self(x)
            let total = indices.size
            return (indices, weights, Inkling2TailSkipStats(exactSlots: total, keptSlots: total))
        }
        let scores = sigmoid(matmul(x.asType(.float32), weight.asType(.float32).transposed()))
        let biased = scores + correction.asType(.float32)
        let sortedTop = argSort(-biased, axis: -1)[.ellipsis, ..<topK]
        let topScores = takeAlong(scores, sortedTop, axis: -1)
        eval(sortedTop, topScores)
        let flatScores = topScores.asArray(Float.self)
        let flatIndices = sortedTop.asArray(Int32.self)
        let filtered = Inkling2TailSkipRouter.filterRows(
            selectedScores: flatScores,
            selectedIndices: flatIndices,
            topK: topK,
            routeScale: routeScale,
            config: config,
            residentMask: residentMask
        )
        let outIdx = MLXArray(filtered.indices).reshaped(sortedTop.shape)
        let outW = MLXArray(filtered.weights).reshaped(sortedTop.shape)
        return (outIdx, outW, filtered.stats)
    }
}

extension Inkling2Experts {
    func forwardWithTailSkip(_ x: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray {
        let shape = Array(x.shape.dropLast())
        let hidden = x.dim(-1)
        let topK = indices.dim(-1)
        let xFlat = x.reshaped(-1, hidden)
        let tokens = xFlat.dim(0)
        let rawIndices = indices.asArray(Int32.self)
        if !rawIndices.contains(where: { $0 < 0 }) {
            let expertOut = self(x, indices: indices)
            return (expertOut.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(x.dtype)
        }
        if tokens == 1 {
            let keptPositions = rawIndices.enumerated().compactMap { $0.element >= 0 ? $0.offset : nil }
            guard !keptPositions.isEmpty else {
                return MLXArray.zeros(x.shape, dtype: x.dtype)
            }
            let posArr = MLXArray(keptPositions.map(Int32.init))
            let keptIdx = indices[.ellipsis, posArr]
            let keptW = weights[.ellipsis, posArr]
            let expertOut = self(x, indices: keptIdx)
            return (expertOut.asType(.float32) * keptW.expandedDimensions(axis: -1)).sum(axis: -2).asType(x.dtype)
        }
        let rawWeights = weights.asType(.float32).asArray(Float.self)
        var activeToks: [Int32] = []
        var activeExps: [Int32] = []
        var activeWs: [Float] = []
        for tok in 0 ..< tokens {
            for k in 0 ..< topK {
                let pos = tok * topK + k
                let expId = rawIndices[pos]
                if expId >= 0 {
                    activeToks.append(Int32(tok))
                    activeExps.append(expId)
                    activeWs.append(rawWeights[pos])
                }
            }
        }
        guard !activeToks.isEmpty else {
            return MLXArray.zeros(x.shape, dtype: x.dtype)
        }
        let tokIdxArr = MLXArray(activeToks)
        let expIdxArr = MLXArray(activeExps).reshaped(-1, 1)
        let wArr = MLXArray(activeWs).reshaped(-1, 1)
        let activeX = xFlat[tokIdxArr]
        let outActive = self(activeX, indices: expIdxArr).squeezed(axis: -2).asType(.float32) * wArr
        let summed = MLXArray.zeros([tokens, hidden], dtype: .float32).at[tokIdxArr].add(outActive)
        return summed.reshaped(shape + [hidden]).asType(x.dtype)
    }
}

public final class Inkling2TailSkipCollector {
    public var stats = Inkling2TailSkipStats()

    public init() {}

    public func record(_ step: Inkling2TailSkipStats) {
        stats.merge(step)
    }
}

public struct Inkling2ForwardTailSkip {
    public let config: Inkling2TailSkipConfig
    public let residentMaskByVisit: [Int: [Bool]]
    public let collector: Inkling2TailSkipCollector?

    public init(
        config: Inkling2TailSkipConfig = .off,
        residentMaskByVisit: [Int: [Bool]] = [:],
        collector: Inkling2TailSkipCollector? = nil
    ) {
        self.config = config
        self.residentMaskByVisit = residentMaskByVisit
        self.collector = collector
    }
}

public struct Inkling2VisitContext {
    public let visit: Int
    public let tailSkip: Inkling2TailSkipConfig
    public let residentMask: [Bool]?
    public let collector: Inkling2TailSkipCollector?
    public var probe: (any ForwardProbe)?

    public init(
        visit: Int = 0,
        tailSkip: Inkling2TailSkipConfig = .off,
        residentMask: [Bool]? = nil,
        collector: Inkling2TailSkipCollector? = nil,
        probe: (any ForwardProbe)? = nil
    ) {
        self.visit = visit
        self.tailSkip = tailSkip
        self.residentMask = residentMask
        self.collector = collector
        self.probe = probe
    }

    public var isTailSkipActive: Bool {
        tailSkip.applies(toVisit: visit)
    }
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
        model: Inkling2Model,
        tokens: [Int32],
        scoredPositions: [Int],
        config: Inkling2TailSkipConfig,
        residentMaskByVisit: [Int: [Bool]] = [:]
    ) -> Inkling2TailKLMetrics {
        let tokenArr = MLXArray(tokens).reshaped(1, tokens.count)
        let baseLogits = model.forwardForTailKL(tokenArr, tailSkip: .off, residentMaskByVisit: [:]).logits.asType(.float32)
        let candOut = model.forwardForTailKL(tokenArr, tailSkip: config, residentMaskByVisit: residentMaskByVisit)
        let candLogits = candOut.logits.asType(.float32)
        eval(baseLogits, candLogits)
        let vocab = baseLogits.dim(-1)
        let baseFlat = baseLogits.asArray(Float.self)
        let candFlat = candLogits.asArray(Float.self)
        var sumKL = 0.0
        var maxKL = 0.0
        var sumDNLL = 0.0
        var top1Hits = 0
        var count = 0
        for pos in scoredPositions where pos >= 0 && pos + 1 < tokens.count {
            let offset = pos * vocab
            let target = Int(tokens[pos + 1])
            let row = scoreRow(base: baseFlat, cand: candFlat, offset: offset, vocab: vocab, target: target)
            sumKL += row.kl
            maxKL = max(maxKL, row.kl)
            sumDNLL += row.dNLL
            if row.top1Match { top1Hits += 1 }
            count += 1
        }
        let denom = Double(max(1, count))
        return Inkling2TailKLMetrics(
            meanKL: sumKL / denom,
            maxKL: maxKL,
            meanDeltaNLL: sumDNLL / denom,
            top1Agreement: Double(top1Hits) / denom,
            rowCount: count,
            stats: candOut.stats
        )
    }

    private static func scoreRow(
        base: [Float],
        cand: [Float],
        offset: Int,
        vocab: Int,
        target: Int
    ) -> (kl: Double, dNLL: Double, top1Match: Bool) {
        let (pRef, refMaxIdx, refNLL) = softmaxStats(logits: base, offset: offset, vocab: vocab, target: target)
        let (qCand, candMaxIdx, candNLL) = softmaxStats(logits: cand, offset: offset, vocab: vocab, target: target)
        var kl = 0.0
        for v in 0 ..< vocab where pRef[v] > 0 {
            let qv = max(qCand[v], 1e-30)
            kl += pRef[v] * (Foundation.log(pRef[v]) - Foundation.log(qv))
        }
        return (max(0.0, kl), candNLL - refNLL, refMaxIdx == candMaxIdx)
    }

    private static func softmaxStats(
        logits: [Float],
        offset: Int,
        vocab: Int,
        target: Int
    ) -> (probs: [Double], top1: Int, nll: Double) {
        var maxVal = Double(logits[offset])
        var maxIdx = 0
        for v in 1 ..< vocab {
            let val = Double(logits[offset + v])
            if val > maxVal { maxVal = val; maxIdx = v }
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
        let nll = -Foundation.log(max(exps[target], 1e-30))
        return (exps, maxIdx, nll)
    }
}

extension Inkling2Model: PrefillHeadAliasTarget {
    public var lmHeadByteSize: Int64 { Int64(lmHead.weight.nbytes) }
    public var isLMHeadLoaded: Bool { lmHead.weight.size > 0 }

    public func unloadLMHeadForPrefill() -> Int64 {
        lmHeadAliasSlot.unload(lmHead)
    }

    public func reloadLMHeadAfterPrefill() throws(BasaltError) {
        try lmHeadAliasSlot.reload(into: lmHead)
    }

    func forwardForTailKL(
        _ tokens: MLXArray,
        tailSkip: Inkling2TailSkipConfig,
        residentMaskByVisit: [Int: [Bool]]
    ) -> (logits: MLXArray, stats: Inkling2TailSkipStats) {
        let collector = Inkling2TailSkipCollector()
        let out = model.languageModel.forward(
            tokens,
            cache: nil,
            tailSkip: Inkling2ForwardTailSkip(
                config: tailSkip,
                residentMaskByVisit: residentMaskByVisit,
                collector: collector
            )
        )
        return (logits(out.hidden), collector.stats)
    }
}
