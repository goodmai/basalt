import Foundation

public struct SpeculativeCostPolicy: Sendable, Equatable {
    public static let maxT = SpeculativeCostLearner.maxT
    public static let lookupBuckets = 4
    public static let ctxBuckets = SpeculativeCostLearner.ctxBuckets
    public static let probBins = 8
    public static let costAlpha = 0.1
    public static let tokAlpha = 0.05
    public static let calDecay = 0.995
    public static let lookupDecay = 0.97
    public static let priorN = 4.0
    public static let probes = 3
    public static let staleRounds = 300.0
    public static let lookupPriors: [Double] = [0.75, 0.88, 0.93, 0.96]
    public static let chainPriors: [Double] = [0.45, 0.65, 0.8, 0.9]

    public struct Pick: Sendable, Equatable {
        public var useLookup: Bool = false
        public var width: Int = 1
        public var pad: Int = 0
    }

    public struct ChainState: Sendable, Equatable {
        public var q: Double = 1.0
        public var expected: Double = 1.0
        public var bestValue: Double = 0.0
        public var bestRows: Int = 1
        public var kept: Int = 0

        public init() {}
    }

    public let maxT: Int
    public let margin: Double
    public private(set) var contextBucket: Int = 0
    public private(set) var fixed: Bool = false
    public var robust: Bool = true
    public var learning: Bool = false
    public var learner = SpeculativeCostLearner()
    private var allowedMask: UInt32 = 0xFFFF_FFFF
    private var cost: [[Double]]
    private var costCount: [[Double]]
    private var lastUsed: [[Double]]
    private var tried: [[Double]]
    private var okLookup = Array(repeating: 0.0, count: 4)
    private var badLookup = Array(repeating: 0.0, count: 4)
    private var cokChain = Array(repeating: 0.0, count: 4)
    private var cbadChain = Array(repeating: 0.0, count: 4)
    private var mtpTokens = Array(repeating: 0.0, count: 17)
    private var mtpCount = Array(repeating: 0.0, count: 17)
    private var paOk = Array(repeating: 0.0, count: 8)
    private var paCount = Array(repeating: 0.0, count: 8)
    public private(set) var rounds: Double = 0.0

    public init(maxT: Int = SpeculativeCostLearner.maxT, margin: Double = 0.03) {
        self.maxT = min(max(1, maxT), Self.maxT)
        self.margin = margin
        let zeroRow = Array(repeating: 0.0, count: Self.maxT + 1)
        self.cost = Array(repeating: zeroRow, count: Self.ctxBuckets)
        self.costCount = Array(repeating: zeroRow, count: Self.ctxBuckets)
        self.lastUsed = Array(repeating: zeroRow, count: Self.ctxBuckets)
        self.tried = Array(repeating: zeroRow, count: Self.ctxBuckets)
    }

    public static func matchBucket(_ matchLength: Int) -> Int {
        matchLength < 6 ? 0 : matchLength < 12 ? 1 : matchLength < 24 ? 2 : 3
    }

    public static func probabilityBin(_ probability: Double) -> Int {
        min(max(Int(probability * 8.0), 0), probBins - 1)
    }

    public func allowed(_ width: Int) -> Bool {
        width >= 1 && width <= maxT && ((allowedMask >> width) & 1) != 0
    }

    public mutating func setAllowedSizes(mask: UInt32) {
        allowedMask = mask | 2
    }

    public mutating func disable(width: Int) {
        if width > 1 && width <= maxT {
            allowedMask &= ~(UInt32(1) << width)
        }
    }

    public func fit(_ width: Int) -> Int {
        var t = min(width, maxT)
        while t > 1 {
            if allowed(t) { return t }
            t -= 1
        }
        return 1
    }

    public mutating func setContext(position: Int) {
        guard robust else { return }
        let nextBucket = SpeculativeContextBucket(position: position).rawValue
        guard nextBucket != contextBucket else { return }
        let hasData = (1 ... Self.maxT).contains { costCount[nextBucket][$0] > 0 }
        if !hasData {
            seedBucketFromNearest(nextBucket)
        }
        contextBucket = nextBucket
    }

    public mutating func setFixedCosts(_ ms: [Double], bucket: Int = 0) {
        fixed = true
        let b = min(max(bucket, 0), Self.ctxBuckets - 1)
        for t in 1 ... Self.maxT {
            let valid = t <= ms.count && ms[t - 1] > 0.0
            cost[b][t] = valid ? ms[t - 1] : 0.0
            costCount[b][t] = valid ? 1e6 : 0.0
        }
    }

    public mutating func seedCosts(_ ms: [Double], weight: Double, bucket: Int = 0) {
        let b = min(max(bucket, 0), Self.ctxBuckets - 1)
        for t in 1 ... min(ms.count, Self.maxT) where ms[t - 1] > 0.0 && costCount[b][t] == 0 {
            cost[b][t] = ms[t - 1]
            costCount[b][t] = weight
        }
    }

    public func costMs(_ width: Int) -> Double {
        let t = min(max(width, 1), Self.maxT)
        if costCount[contextBucket][t] > 0 { return cost[contextBucket][t] }
        var num = 0.0
        var den = 0.0
        for u in 1 ... Self.maxT where costCount[contextBucket][u] > 0 {
            let w = min(costCount[contextBucket][u], 20.0)
            num += w * cost[contextBucket][u] * SpeculativeCostLearner.priorShape[t] / SpeculativeCostLearner.priorShape[u]
            den += w
        }
        return den > 0 ? num / den : SpeculativeCostLearner.priorShape[t]
    }

    public func lookupRate(matchLength: Int) -> Double {
        let b = Self.matchBucket(matchLength)
        return (okLookup[b] + Self.priorN * Self.lookupPriors[b]) / (okLookup[b] + badLookup[b] + Self.priorN)
    }

    public func chainRate(matchLength: Int) -> Double {
        let b = Self.matchBucket(matchLength)
        return (cokChain[b] + Self.priorN * Self.chainPriors[b]) / (cokChain[b] + cbadChain[b] + Self.priorN)
    }

    public func draftRate(probability: Double) -> Double {
        let bin = Self.probabilityBin(probability)
        let center = min(max(probability, 0.0), 1.0)
        return (paOk[bin] + Self.priorN * center) / (paCount[bin] + Self.priorN)
    }

    public func expectedMTPTokens(_ width: Int) -> Double {
        let t = min(max(width, 1), Self.maxT)
        return mtpCount[t] > 0 ? mtpTokens[t] : (1.0 + 0.7 * Double(t - 1))
    }

    public mutating func observeProbs(_ probabilities: [Float], accepted: Int) {
        for j in probabilities.indices where j <= accepted {
            let bin = Self.probabilityBin(Double(probabilities[j]))
            paOk[bin] = Self.calDecay * paOk[bin] + (j < accepted ? 1.0 : 0.0)
            paCount[bin] = Self.calDecay * paCount[bin] + 1.0
        }
    }

    public func keepDraft(_ state: inout ChainState, index: Int, probability: Float, cap: Int) -> Bool {
        let capped = min(max(cap, 1), maxT)
        if index == 0 {
            state = ChainState()
            state.bestValue = 1.0 / costMs(1)
        }
        let a = draftRate(probability: Double(probability))
        state.q *= a
        state.expected += state.q
        let rows = index + 2
        if rows <= capped {
            let value = state.expected / costMs(rows)
            if value > state.bestValue * (1.0 + margin / 3.0) {
                state.bestValue = value
                state.bestRows = rows
            }
            if !fixed && costCount[contextBucket][rows] < Double(Self.probes) && state.q >= 0.15 {
                state.bestRows = rows
            }
        }
        state.kept = state.bestRows - 1
        guard rows + 1 <= capped else { return false }
        let v1 = (state.expected + state.q * a) / costMs(rows + 1)
        let v2 = rows + 2 <= capped ? (state.expected + state.q * a + state.q * a * a) / costMs(rows + 2) : 0.0
        return max(v1, v2) > state.bestValue * (1.0 + margin / 3.0)
            || (!fixed && costCount[contextBucket][rows + 1] < Double(Self.probes) && state.q * a >= 0.15)
    }
}

extension SpeculativeCostPolicy {
    public func choose(mtpWidth: Int, lookupCount: Int, matchLength: Int) -> Pick {
        var pick = Pick(useLookup: false, width: min(max(mtpWidth, 1), maxT), pad: 0)
        guard lookupCount > 0 else { return pick }
        let base = expectedMTPTokens(pick.width) / costMs(pick.width)
        let q = lookupRate(matchLength: matchLength)
        let (best, bestT) = bestLookupChoice(lookupCount: lookupCount, q: q)
        let tFull = fit(min(lookupCount, maxT - 1) + 1)
        if bestT > 0 && best > base * (1.0 + margin) {
            pick.useLookup = true
            pick.width = (bestT < tFull && q >= 0.85 && isStale(tFull)) ? tFull : bestT
            return pick
        }
        if shouldProbeLookupWidth(tFull: tFull, currentWidth: pick.width, q: q) {
            pick.useLookup = true
            pick.width = tFull
        }
        return pick
    }

    private func bestLookupChoice(lookupCount: Int, q: Double) -> (rate: Double, width: Int) {
        var expected = 1.0
        var qi = 1.0
        var best = 0.0
        var bestT = 0
        for k in 1 ... min(lookupCount, maxT - 1) {
            qi *= q
            expected += qi
            guard allowed(k + 1) else { continue }
            let rate = expected / costMs(k + 1)
            if rate > best { best = rate; bestT = k + 1 }
        }
        return (best, bestT)
    }

    private func shouldProbeLookupWidth(tFull: Int, currentWidth: Int, q: Double) -> Bool {
        guard !fixed, tFull > currentWidth, tFull > 1, q >= 0.85 else { return false }
        let total = costCount[contextBucket][tFull] + tried[contextBucket][tFull]
        return total < Double(Self.probes) || isStale(tFull)
    }

    public func chain(mtpWidth: Int, mtpJointProb: Double, suffixAvailable: Int, matchLength: Int) -> Int {
        let baseT = min(max(mtpWidth, 1), maxT)
        let kMax = min(suffixAvailable, maxT - baseT)
        guard kMax > 0 else { return 0 }
        let e0 = expectedMTPTokens(baseT)
        let base = e0 / costMs(baseT)
        let c = chainRate(matchLength: matchLength)
        let pMTP = min(max(mtpJointProb, 0.0), 1.0)
        var gain = 0.0
        var ci = 1.0
        var best = 0.0
        var bestK = 0
        for k in 1 ... kMax {
            ci *= c
            gain += ci
            guard allowed(baseT + k) else { continue }
            let rate = (e0 + pMTP * gain) / costMs(baseT + k)
            if rate > best { best = rate; bestK = k }
        }
        let tFull = fit(baseT + kMax)
        let kFull = tFull - baseT
        if bestK > 0 && best > base * (1.0 + margin) {
            return (bestK < kFull && pMTP * c >= 0.6 && isStale(tFull)) ? kFull : bestK
        }
        if !fixed && kFull > 0 && (costCount[contextBucket][tFull] < Double(Self.probes) || isStale(tFull)) && pMTP * c >= 0.6 {
            return kFull
        }
        return 0
    }
}

extension SpeculativeCostPolicy {
    public mutating func observe(lookup: Bool, width: Int, accepted: Int, matchLength: Int, roundMs: Double, busyAgeSeconds: Double = -1.0) {
        let t = min(max(width, 1), Self.maxT)
        recordCost(width: t, roundMs: roundMs, busyAgeSeconds: busyAgeSeconds)
        rounds += 1.0
        if lookup {
            let b = Self.matchBucket(matchLength)
            okLookup[b] = Self.lookupDecay * okLookup[b] + Double(accepted)
            badLookup[b] = Self.lookupDecay * badLookup[b] + (accepted < t - 1 ? 1.0 : 0.0)
        } else {
            let got = Double(accepted) + 1.0
            mtpTokens[t] = mtpCount[t] > 0 ? (1.0 - Self.tokAlpha) * mtpTokens[t] + Self.tokAlpha * got : got
            mtpCount[t] += 1.0
        }
    }

    public mutating func observeChain(mtpWidth: Int, suffixCount: Int, accepted: Int, matchLength: Int, roundMs: Double, busyAgeSeconds: Double = -1.0) {
        let tMTP = min(max(mtpWidth, 1), Self.maxT)
        let t = min(max(tMTP + suffixCount, 1), Self.maxT)
        recordCost(width: t, roundMs: roundMs, busyAgeSeconds: busyAgeSeconds)
        rounds += 1.0
        let mtpAcc = min(accepted, tMTP - 1)
        let got = Double(mtpAcc) + 1.0
        mtpTokens[tMTP] = mtpCount[tMTP] > 0 ? (1.0 - Self.tokAlpha) * mtpTokens[tMTP] + Self.tokAlpha * got : got
        mtpCount[tMTP] += 1.0
        guard accepted >= tMTP - 1 else { return }
        let b = Self.matchBucket(matchLength)
        let ok = accepted - (tMTP - 1)
        cokChain[b] = Self.lookupDecay * cokChain[b] + Double(ok)
        cbadChain[b] = Self.lookupDecay * cbadChain[b] + (ok < suffixCount ? 1.0 : 0.0)
    }

    public func costTableText() -> String {
        var parts: [String] = []
        for bucket in 0 ..< Self.ctxBuckets {
            let cols = (1 ... Self.maxT).compactMap { t -> String? in
                guard costCount[bucket][t] > 0 else { return nil }
                return String(format: "T%d:%.2f(n=%.0f)", t, cost[bucket][t], costCount[bucket][t])
            }
            guard !cols.isEmpty else { continue }
            let label = SpeculativeContextBucket(rawValue: bucket)?.label ?? "ctx"
            parts.append("\(label): " + cols.joined(separator: " "))
        }
        return parts.joined(separator: " | ")
    }

    private func isStale(_ width: Int) -> Bool {
        !fixed && costCount[contextBucket][width] > 0 && (rounds - lastUsed[contextBucket][width]) > Self.staleRounds
    }

    private mutating func recordCost(width: Int, roundMs: Double, busyAgeSeconds: Double) {
        if learning && roundMs > 0 {
            learner.add(bucket: contextBucket, width: width, ms: roundMs, busyAgeSeconds: busyAgeSeconds)
        }
        guard roundMs > 0, !fixed else { return }
        let clamped = clampSample(width: width, ms: roundMs)
        let n = costCount[contextBucket][width]
        let alpha = robust ? max(Self.costAlpha, 1.0 / (n + 1.0)) : Self.costAlpha
        cost[contextBucket][width] = n > 0 ? (1.0 - alpha) * cost[contextBucket][width] + alpha * clamped : clamped
        costCount[contextBucket][width] += 1.0
        lastUsed[contextBucket][width] = rounds
    }

    private func clampSample(width: Int, ms: Double) -> Double {
        guard robust else { return ms }
        let known = costMs(width)
        if costCount[contextBucket][width] == 0 {
            let hasOther = (1 ... Self.maxT).contains { costCount[contextBucket][$0] > 0 }
            return hasOther ? known : ms
        }
        return min(ms, 2.0 * known)
    }

    private mutating func seedBucketFromNearest(_ target: Int) {
        for distance in 1 ..< Self.ctxBuckets {
            for src in [target - distance, target + distance] where (0 ..< Self.ctxBuckets).contains(src) {
                var seeded = false
                for t in 1 ... Self.maxT where costCount[src][t] > 0 {
                    cost[target][t] = cost[src][t]
                    costCount[target][t] = 1.0
                    lastUsed[target][t] = rounds
                    seeded = true
                }
                if seeded { return }
            }
        }
    }
}

extension DrafterBackoffs {
    mutating func adaptiveLookupLimit(
        contextPosition: Int,
        availableLookup: Int,
        matchLength: Int,
        fallback: Int
    ) -> Int {
        guard availableLookup > 0, var policy = costPolicy else { return fallback }
        policy.setContext(position: contextPosition)
        let pick = policy.choose(mtpWidth: 1, lookupCount: availableLookup, matchLength: matchLength)
        costPolicy = policy
        return pick.useLookup ? max(1, min(fallback, pick.width - 1)) : 0
    }

    mutating func recordCostObservation(
        lookup: Bool,
        contextPosition: Int,
        drafted: Int,
        accepted: Int,
        matchLength: Int,
        roundMs: Double
    ) {
        guard var policy = costPolicy else { return }
        policy.setContext(position: contextPosition)
        policy.observe(
            lookup: lookup,
            width: max(1, drafted + 1),
            accepted: max(0, accepted),
            matchLength: matchLength,
            roundMs: roundMs
        )
        costPolicy = policy
    }
}

extension SpeculativeCostPolicy {
    public static func loadConfigured(
        path: String?,
        margin: Double,
        key: String = "default"
    ) -> SpeculativeCostPolicy {
        var policy = SpeculativeCostPolicy(margin: margin)
        if let path, !path.isEmpty {
            let url = URL(fileURLWithPath: path)
            if let loaded = try? SpeculativeCostFile.read(from: url, key: key) {
                for (b, row) in loaded.tables.enumerated() where !row.isEmpty {
                    policy.seedCosts(row, weight: 2.0, bucket: b)
                }
            }
        }
        return policy
    }
}
