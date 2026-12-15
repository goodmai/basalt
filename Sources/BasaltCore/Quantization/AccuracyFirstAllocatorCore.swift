import Foundation

public enum AccuracyFirstFormat: String, Sendable, Codable, CaseIterable, Hashable {
    case rtr1, rtr1p5, rtr2, rtr2p25, rtr2p5, rtr2p75, rtr3, rtr3p5, rtr4
    case lm4, lm5, lm6, lm8, fp16

    public var nominalRate: Double {
        let pair = rateFraction
        return Double(pair.numerator) / Double(pair.denominator)
    }

    public var rateFraction: (numerator: Int, denominator: Int) {
        switch self {
        case .rtr1: (1, 1); case .rtr1p5: (3, 2); case .rtr2: (2, 1); case .rtr2p25: (9, 4)
        case .rtr2p5: (5, 2); case .rtr2p75: (11, 4); case .rtr3: (3, 1); case .rtr3p5: (7, 2)
        case .rtr4, .lm4: (4, 1); case .lm5: (5, 1); case .lm6: (6, 1); case .lm8: (8, 1); case .fp16: (16, 1)
        }
    }

    public var isTrellis: Bool {
        switch self {
        case .lm4, .lm5, .lm6, .lm8, .fp16: false
        default: true
        }
    }

    public var isFP16: Bool { self == .fp16 }
}

public enum AccuracyFirstLayerKind: String, Sendable, Codable, Equatable {
    case fullAttn = "full_attn", linearAttn = "linear_attn", mlp, moe, ssm, other
}

public enum AccuracyFirstRoleFamily: String, Sendable, Codable, Equatable {
    case attnQ = "attn_q", attnK = "attn_k", attnV = "attn_v", attnO = "attn_o"
    case ssmOut = "ssm_out", mlpUp = "mlp_up", mlpGate = "mlp_gate", mlpDown = "mlp_down", other

    var isAttentionBoosted: Bool { self == .attnK || self == .attnV || self == .attnO }
    var isEmpiricalBoosted: Bool { isAttentionBoosted || self == .ssmOut }
}

public struct AccuracyFirstPackingLayout: Sendable, Codable, Equatable {
    public var scaleBytesPerRow = 2
    public var groupSize = 0
    public var hasBiases = false
    public var headerBytesPerMatrix = 64
    public var rowAlignmentBytes = 4
    public var tensorAlignmentBytes = 16
    public var includeInputSigns = true
    public var includeOutputSigns = false
    public var embeddedTableBytes = 0

    public init(
        scaleBytesPerRow: Int = 2, groupSize: Int = 0, hasBiases: Bool = false,
        headerBytesPerMatrix: Int = 64, rowAlignmentBytes: Int = 4, tensorAlignmentBytes: Int = 16
    ) {
        self.scaleBytesPerRow = max(1, scaleBytesPerRow); self.groupSize = max(0, groupSize)
        self.hasBiases = hasBiases; self.headerBytesPerMatrix = max(0, headerBytesPerMatrix)
        self.rowAlignmentBytes = max(1, rowAlignmentBytes); self.tensorAlignmentBytes = max(1, tensorAlignmentBytes)
    }

    public func packedBytes(rows: Int, cols: Int, format: AccuracyFirstFormat) -> Int {
        guard rows > 0, cols > 0 else { return 0 }
        if format.isFP16 { return Self.alignUp(rows * cols * 2, to: tensorAlignmentBytes) + headerBytesPerMatrix }
        let frac = format.rateFraction
        let bitsInRow = (cols * frac.numerator + frac.denominator - 1) / frac.denominator
        let wordBits = rowAlignmentBytes * 8
        let codeBytes = Self.alignUp(rows * ((bitsInRow + wordBits - 1) / wordBits) * rowAlignmentBytes, to: tensorAlignmentBytes)
        let scaleCols = groupSize > 0 ? (cols + groupSize - 1) / groupSize : 1
        let scaleBytes = Self.alignUp(rows * scaleCols * scaleBytesPerRow * (hasBiases ? 2 : 1), to: tensorAlignmentBytes)
        let signIn = includeInputSigns ? Self.alignUp(cols, to: tensorAlignmentBytes) : 0
        let signOut = includeOutputSigns ? Self.alignUp(rows, to: tensorAlignmentBytes) : 0
        return codeBytes + scaleBytes + signIn + signOut + (format.isTrellis ? embeddedTableBytes : 0) + headerBytesPerMatrix
    }

    public func packedByteCosts(
        rows: Int, cols: Int, formats: [AccuracyFirstFormat] = AccuracyFirstFormat.allCases
    ) -> [String: Int] {
        Dictionary(uniqueKeysWithValues: formats.map { ($0.rawValue, packedBytes(rows: rows, cols: cols, format: $0)) })
    }

    private static func alignUp(_ v: Int, to a: Int) -> Int { a > 1 ? ((v + a - 1) / a) * a : v }
}

public struct AccuracyFirstProbeMetrics: Sendable, Codable, Equatable {
    public var kl, forkFlip, marginErosion, closeDrift: Double
    public init(kl: Double = 0, forkFlip: Double = 0, marginErosion: Double = 0, closeDrift: Double = 0) {
        self.kl = kl; self.forkFlip = forkFlip; self.marginErosion = marginErosion; self.closeDrift = closeDrift
    }
}

public struct AccuracyFirstMatrixStats: Sendable, Codable, Equatable {
    public var probeKL2b, probeKL3b, probeForkFlip2b, probeMarginErosion2b, probeCloseDrift2b, fisherEnergy: Double
    public init(
        probeKL2b: Double = 0, probeKL3b: Double = 0, probeForkFlip2b: Double = 0,
        probeMarginErosion2b: Double = 0, probeCloseDrift2b: Double = 0, fisherEnergy: Double = 0
    ) {
        self.probeKL2b = probeKL2b; self.probeKL3b = probeKL3b; self.probeForkFlip2b = probeForkFlip2b
        self.probeMarginErosion2b = probeMarginErosion2b; self.probeCloseDrift2b = probeCloseDrift2b; self.fisherEnergy = fisherEnergy
    }
}

public struct AccuracyFirstMatrixSpec: Sendable, Codable, Equatable {
    public var key: String
    public var numel: Int
    public var relDepth: Double
    public var roleFamily: AccuracyFirstRoleFamily
    public var layerKind: AccuracyFirstLayerKind
    public var stats: AccuracyFirstMatrixStats
    public var probeCurves: [String: AccuracyFirstProbeMetrics] = [:]
    public init(
        key: String, numel: Int, relDepth: Double = 0,
        roleFamily: AccuracyFirstRoleFamily = .other, layerKind: AccuracyFirstLayerKind = .other,
        stats: AccuracyFirstMatrixStats = AccuracyFirstMatrixStats()
    ) {
        self.key = key; self.numel = numel; self.relDepth = relDepth
        self.roleFamily = roleFamily; self.layerKind = layerKind; self.stats = stats
    }
    public func withProbeCurves(_ curves: [String: AccuracyFirstProbeMetrics]) -> AccuracyFirstMatrixSpec {
        var copy = self; copy.probeCurves = curves; return copy
    }
}

public struct AccuracyFirstMenuOption: Sendable, Equatable {
    public var packedBytes: Int
    public var predictedLoss: Double
    public var format: String
}

public struct AccuracyFirstAllocationResult: Sendable, Codable, Equatable {
    public var allocations: [String: String]
    public var totalBytes, budgetBytes, remainingBytes: Int
    public var baselineLoss, finalLoss: Double
}

public enum AccuracyFirstAllocatorCore: Sendable {
    public static let defaultFormatRates: [String: Double] = Dictionary(
        uniqueKeysWithValues: AccuracyFirstFormat.allCases.map { ($0.rawValue, $0.nominalRate) }
    )

    public static func sensitivity(of spec: AccuracyFirstMatrixSpec) -> Double {
        let s = spec.stats
        var loss = 0.4 * max(0.0, s.probeKL2b) + max(0.0, s.probeKL3b)
            + 2.0 * max(0.0, s.probeForkFlip2b) + max(0.0, s.probeMarginErosion2b)
            + 0.5 * Foundation.sqrt(max(0.0, s.fisherEnergy)) + 1e-10 * Double(spec.numel)
        let depth = spec.relDepth
        if depth >= 0.25 && depth < 0.75 { loss *= 1.35 }
        if spec.layerKind == .fullAttn && spec.roleFamily.isAttentionBoosted { loss *= 1.5 }
        if spec.roleFamily == .ssmOut { loss *= 1.10 }
        loss *= 1.0 + 0.18 * depth * depth * depth * depth
        let close = abs(s.probeCloseDrift2b)
        if close.isFinite { loss += min(0.15 * loss, 0.30 * close) }
        return max(1e-12, loss)
    }

    public static func empiricalResidualCurve(
        spec: AccuracyFirstMatrixSpec, rates: [String: Double], logRatio: Double
    ) -> (xs: [Double], residuals: [Double], confidence: Double) {
        var points: [(Double, Double)] = []
        for (fmt, m) in spec.probeCurves where fmt != AccuracyFirstFormat.fp16.rawValue {
            guard let rate = rates[fmt] else { continue }
            let error = max(0.0, m.kl) + 2.0 * max(0.0, m.forkFlip)
                + 0.75 * max(0.0, m.marginErosion) + 1.25 * abs(m.closeDrift)
            if error.isFinite && error > 1e-12 { points.append((rate, Foundation.log(error))) }
        }
        guard points.count >= 2 else { return ([], [], 0.0) }
        points.sort { $0.0 < $1.0 || ($0.0 == $1.0 && $0.1 < $1.1) }
        guard let anchor = points.min(by: { abs($0.0 - 2.0) < abs($1.0 - 2.0) }),
              abs(anchor.0 - 2.0) <= 0.51 else { return ([], [], 0.0) }
        var reversals = 0
        var roughness = 0.0
        for idx in 1 ..< points.count {
            let slope = (points[idx].1 - points[idx - 1].1) / max(points[idx].0 - points[idx - 1].0, 1e-8)
            if slope > 0.0 { reversals += 1 }
            roughness += min(2.0, abs(slope - logRatio))
        }
        let intervals = Double(points.count - 1)
        let confidence = min(1.0, intervals / 3.0) / ((1.0 + 0.55 * Double(reversals)) * (1.0 + 0.18 * roughness / intervals))
        let base = anchor.1 + (2.0 - anchor.0) * logRatio
        let residuals = points.map { x, y in max(-1.1, min(1.1, y - base - (x - 2.0) * logRatio)) }
        return (points.map(\.0), residuals, confidence)
    }

    public static func curveCorrection(rate: Double, xs: [Double], residuals: [Double], confidence: Double) -> Double {
        guard confidence > 0.0, !xs.isEmpty else { return 0.0 }
        let correction: Double
        if rate <= xs[0] {
            correction = residuals[0]
        } else if rate >= xs[xs.count - 1] {
            correction = residuals[residuals.count - 1] / (1.0 + 0.4 * (rate - xs[xs.count - 1]))
        } else {
            let lo = binaryBound(xs, value: rate, strict: false)
            let t = (rate - xs[lo - 1]) / (xs[lo] - xs[lo - 1])
            correction = (1.0 - t) * residuals[lo - 1] + t * residuals[lo]
        }
        return confidence * correction
    }

    public static func formatMenu(
        spec: AccuracyFirstMatrixSpec, costs: [String: Int], rates: [String: Double] = defaultFormatRates
    ) throws(BasaltError) -> [AccuracyFirstMenuOption] {
        let importance = sensitivity(of: spec)
        let (k2, k3) = (max(0.0, spec.stats.probeKL2b), max(0.0, spec.stats.probeKL3b))
        let ratio = (k2 > 0.0 && k3 > 0.0) ? min(0.65, max(0.12, k3 / k2)) : 0.25
        let logRatio = Foundation.log(ratio)
        let curve = empiricalResidualCurve(spec: spec, rates: rates, logRatio: logRatio)
        let (fork, erosion) = (max(0.0, spec.stats.probeForkFlip2b), max(0.0, spec.stats.probeMarginErosion2b))
        let empiricalWeight = 0.38 - 0.13 * ((2.0 * fork + erosion) / (2.0 * fork + erosion + k2 + 1e-12))
            + (spec.roleFamily.isEmpiricalBoosted ? 0.08 : 0.0)
        var options: [AccuracyFirstMenuOption] = []
        for (fmt, size) in costs {
            guard let rate = rates[fmt], rate.isFinite else { continue }
            guard size >= 0 else {
                throw .invalidRequestStructure(details: "accuracy-first allocator: packed byte costs must be nonnegative")
            }
            let logLoss = (rate - 2.0) * logRatio + empiricalWeight * curveCorrection(
                rate: rate, xs: curve.xs, residuals: curve.residuals, confidence: curve.confidence)
            let loss = fmt == AccuracyFirstFormat.fp16.rawValue ? 0.0 : importance * Foundation.exp(logLoss)
            options.append(AccuracyFirstMenuOption(packedBytes: size, predictedLoss: loss, format: fmt))
        }
        guard !options.isEmpty else {
            throw .invalidRequestStructure(details: "accuracy-first allocator: no supported matrix format for '\(spec.key)'")
        }
        options.sort {
            ($0.packedBytes, $0.predictedLoss, $0.format != "rtr4" ? 1 : 0, $0.format)
                < ($1.packedBytes, $1.predictedLoss, $1.format != "rtr4" ? 1 : 0, $1.format)
        }
        return options.reduce(into: []) { acc, opt in
            if acc.isEmpty || opt.predictedLoss < acc[acc.count - 1].predictedLoss { acc.append(opt) }
        }
    }

    public static func allocate(
        specs: [AccuracyFirstMatrixSpec], shapes: [String: (rows: Int, cols: Int)],
        layout: AccuracyFirstPackingLayout = AccuracyFirstPackingLayout(),
        budgetBytes: Int, formats: [AccuracyFirstFormat] = AccuracyFirstFormat.allCases
    ) throws(BasaltError) -> AccuracyFirstAllocationResult {
        var costs: [String: [String: Int]] = [:]
        for spec in specs {
            guard let shape = shapes[spec.key] else {
                throw .invalidRequestStructure(details: "accuracy-first allocator: missing shape for '\(spec.key)'")
            }
            costs[spec.key] = layout.packedByteCosts(rows: shape.rows, cols: shape.cols, formats: formats)
        }
        return try allocate(specs: specs, budgetBytes: budgetBytes, formatCosts: costs)
    }

    public static func allocate(
        specs: [AccuracyFirstMatrixSpec], budgetBytes: Int,
        formatCosts: [String: [String: Int]], rates: [String: Double] = defaultFormatRates
    ) throws(BasaltError) -> AccuracyFirstAllocationResult {
        let keys = specs.map(\.key)
        guard Set(keys).count == keys.count else {
            throw .invalidRequestStructure(details: "accuracy-first allocator: matrix keys must be unique")
        }
        guard budgetBytes >= 0 else {
            throw .invalidRequestStructure(details: "accuracy-first allocator: byte budget \(budgetBytes) must be nonnegative")
        }
        guard !specs.isEmpty else {
            return AccuracyFirstAllocationResult(
                allocations: [:], totalBytes: 0, budgetBytes: budgetBytes,
                remainingBytes: budgetBytes, baselineLoss: 0, finalLoss: 0)
        }
        let menu = try specs.map { spec throws(BasaltError) in
            guard let rowCosts = formatCosts[spec.key] else {
                throw .invalidRequestStructure(details: "accuracy-first allocator: missing format costs for '\(spec.key)'")
            }
            return try formatMenu(spec: spec, costs: rowCosts, rates: rates)
        }
        var chosen = [Int](repeating: 0, count: menu.count)
        let minCost = menu.reduce(0) { $0 + $1[0].packedBytes }
        var remaining = budgetBytes - minCost
        guard remaining >= 0 else {
            throw .invalidRequestStructure(details: "accuracy-first allocator: byte budget \(budgetBytes) below minimum encoded size \(minCost)")
        }
        remaining = greedyFill(menu: menu, chosen: &chosen, remaining: remaining)
        remaining = exchangeRepair(menu: menu, chosen: &chosen, remaining: remaining)
        remaining = greedyFill(menu: menu, chosen: &chosen, remaining: remaining)
        let baseline = chosen
        for _ in 0 ..< (menu.count >= 24 ? 2 : 1) {
            let before = chosen
            remaining = frontierRepair(menu: menu, chosen: &chosen, remaining: remaining)
            if chosen == before { break }
            remaining = greedyFill(menu: menu, chosen: &chosen, remaining: remaining)
        }
        return finalizeAllocation(keys: keys, menu: menu, baseline: baseline, chosen: chosen, budgetBytes: budgetBytes, remaining: remaining)
    }

    private static func finalizeAllocation(
        keys: [String], menu: [[AccuracyFirstMenuOption]], baseline: [Int], chosen: [Int], budgetBytes: Int, remaining: Int
    ) -> AccuracyFirstAllocationResult {
        let cost = zip(menu, chosen).reduce(0) { $0 + $1.0[$1.1].packedBytes }
        let baselineLoss = zip(menu, baseline).reduce(0.0) { $0 + $1.0[$1.1].predictedLoss }
        var finalLoss = zip(menu, chosen).reduce(0.0) { $0 + $1.0[$1.1].predictedLoss }
        let improvement = baselineLoss - finalLoss
        let active = (cost > budgetBytes || budgetBytes - cost != remaining || !improvement.isFinite || improvement < 0.0) ? baseline : chosen
        if active == baseline { finalLoss = baselineLoss }
        let usedBytes = zip(menu, active).reduce(0) { $0 + $1.0[$1.1].packedBytes }
        let allocations = Dictionary(uniqueKeysWithValues: (0 ..< keys.count).map { (keys[$0], menu[$0][active[$0]].format) })
        return AccuracyFirstAllocationResult(
            allocations: allocations, totalBytes: usedBytes, budgetBytes: budgetBytes,
            remainingBytes: budgetBytes - usedBytes, baselineLoss: baselineLoss, finalLoss: finalLoss)
    }

    static func binaryBound<T: Comparable>(_ array: [T], value: T, strict: Bool) -> Int {
        var (lo, hi) = (0, array.count)
        while lo < hi {
            let mid = (lo + hi) >> 1
            if strict ? (array[mid] <= value) : (array[mid] < value) { lo = mid + 1 } else { hi = mid }
        }
        return lo
    }
}

extension AccuracyFirstAllocatorCore {
    private struct HeapItem: Comparable {
        let density: Double; let matrix: Int; let choice: Int
        static func < (l: HeapItem, r: HeapItem) -> Bool {
            (l.density, -l.matrix, -l.choice) < (r.density, -r.matrix, -r.choice)
        }
    }

    private struct UpgradeHeap {
        private var items: [HeapItem] = []

        mutating func push(_ entry: HeapItem) {
            items.append(entry)
            var idx = items.count - 1
            while idx > 0 {
                let p = (idx - 1) >> 1
                if items[idx] > items[p] { items.swapAt(idx, p); idx = p } else { break }
            }
        }

        mutating func pop() -> HeapItem? {
            guard !items.isEmpty else { return nil }
            let top = items[0]
            let last = items.removeLast()
            if !items.isEmpty { items[0] = last; siftDown(0) }
            return top
        }

        private mutating func siftDown(_ start: Int) {
            var idx = start
            while (idx << 1) + 1 < items.count {
                let left = (idx << 1) + 1
                let right = left + 1
                let best = (right < items.count && items[right] > items[left]) ? right : left
                if items[best] > items[idx] { items.swapAt(idx, best); idx = best } else { break }
            }
        }
    }

    @discardableResult
    static func greedyFill(menu: [[AccuracyFirstMenuOption]], chosen: inout [Int], remaining: Int) -> Int {
        var rem = remaining
        var heap = UpgradeHeap()
        func schedule(_ i: Int) {
            let cur = menu[i][chosen[i]]
            var (best, pick) = (0.0, chosen[i])
            for j in (chosen[i] + 1) ..< menu[i].count {
                let extra = menu[i][j].packedBytes - cur.packedBytes
                if extra > rem { break }
                guard extra > 0 else { continue }
                let density = (cur.predictedLoss - menu[i][j].predictedLoss) / Double(extra)
                if density > best { best = density; pick = j }
            }
            if pick != chosen[i] { heap.push(HeapItem(density: best, matrix: i, choice: pick)) }
        }
        for i in 0 ..< menu.count { schedule(i) }
        for _ in 0 ..< (2 * menu.reduce(0) { $0 + $1.count }) {
            guard let top = heap.pop() else { break }
            let delta = menu[top.matrix][top.choice].packedBytes - menu[top.matrix][chosen[top.matrix]].packedBytes
            if delta <= rem { rem -= delta; chosen[top.matrix] = top.choice }
            schedule(top.matrix)
        }
        return rem
    }
}

extension AccuracyFirstAllocatorCore {
    private struct ExchangeDonor { let delta: Int; let penalty: Double; let matrix: Int; let choice: Int }
    private struct ExchangeUpgrade { let extra: Int; let benefit: Double; let matrix: Int; let choice: Int }
    private struct DonorPrefixTable { let savings: [Int]; let pairs: [(first: ExchangeDonor?, second: ExchangeDonor?)] }
    private struct ExchangeMove { let matrix: Int; let choice: Int; let donor: ExchangeDonor?; let left: Int }

    @discardableResult
    static func exchangeRepair(menu: [[AccuracyFirstMenuOption]], chosen: inout [Int], remaining: Int) -> Int {
        var rem = remaining
        for _ in 0 ..< 5 {
            let (donors, upgrades) = collectExchangeMoves(menu: menu, chosen: chosen)
            guard !upgrades.isEmpty else { break }
            let table = buildDonorPrefixes(donors)
            guard let move = bestExchangeMove(upgrades: upgrades, table: table, remaining: rem) else { break }
            if let donor = move.donor { chosen[donor.matrix] = donor.choice }
            chosen[move.matrix] = move.choice
            rem = move.left
        }
        return rem
    }

    private static func collectExchangeMoves(menu: [[AccuracyFirstMenuOption]], chosen: [Int]) -> ([ExchangeDonor], [ExchangeUpgrade]) {
        var (donors, upgrades) = ([ExchangeDonor](), [ExchangeUpgrade]())
        for i in 0 ..< menu.count {
            let cur = menu[i][chosen[i]]
            for j in 0 ..< chosen[i] {
                donors.append(ExchangeDonor(delta: menu[i][j].packedBytes - cur.packedBytes, penalty: menu[i][j].predictedLoss - cur.predictedLoss, matrix: i, choice: j))
            }
            for j in (chosen[i] + 1) ..< menu[i].count {
                upgrades.append(ExchangeUpgrade(extra: menu[i][j].packedBytes - cur.packedBytes, benefit: cur.predictedLoss - menu[i][j].predictedLoss, matrix: i, choice: j))
            }
        }
        donors.sort { ($0.delta, $0.penalty, $0.matrix, $0.choice) < ($1.delta, $1.penalty, $1.matrix, $1.choice) }
        return (donors, upgrades)
    }

    private static func buildDonorPrefixes(_ donors: [ExchangeDonor]) -> DonorPrefixTable {
        var savings: [Int] = []
        var pairs: [(first: ExchangeDonor?, second: ExchangeDonor?)] = []
        var (first, second): (ExchangeDonor?, ExchangeDonor?) = (nil, nil)
        func less(_ a: ExchangeDonor, _ b: ExchangeDonor) -> Bool {
            (a.penalty, a.delta, a.matrix, a.choice) < (b.penalty, b.delta, b.matrix, b.choice)
        }
        for d in donors {
            if first == nil || less(d, first!) {
                if let prev = first, prev.matrix != d.matrix { second = prev }
                first = d
            } else if first!.matrix != d.matrix && (second == nil || less(d, second!)) { second = d }
            savings.append(d.delta); pairs.append((first, second))
        }
        return DonorPrefixTable(savings: savings, pairs: pairs)
    }

    private static func bestExchangeMove(upgrades: [ExchangeUpgrade], table: DonorPrefixTable, remaining: Int) -> ExchangeMove? {
        var (bestGain, bestLeft) = (0.0, -1)
        var bestMove: ExchangeMove?
        for u in upgrades {
            var (left, gain) = (remaining - u.extra, u.benefit)
            var donor: ExchangeDonor?
            if left < 0 {
                let pos = binaryBound(table.savings, value: left, strict: true) - 1
                guard pos >= 0 else { continue }
                let pair = table.pairs[pos]
                donor = (pair.first?.matrix != u.matrix) ? pair.first : pair.second
                guard let picked = donor else { continue }
                gain -= picked.penalty; left -= picked.delta
                if gain <= 0.025 * u.benefit { continue }
            }
            if gain > bestGain || (gain == bestGain && gain > 0.0 && left > bestLeft) {
                bestGain = gain; bestLeft = left; bestMove = ExchangeMove(matrix: u.matrix, choice: u.choice, donor: donor, left: left)
            }
        }
        return bestMove
    }
}

extension AccuracyFirstAllocatorCore {
    private struct Move: Hashable, Comparable {
        let delta: Int
        let gain: Double
        let choice: Int
        let density: Double
        static func < (l: Move, r: Move) -> Bool {
            (l.delta, l.gain, l.choice, l.density) < (r.delta, r.gain, r.choice, r.density)
        }
    }

    private struct FrontierGroup { let matrix: Int; let options: [Move] }
    private struct FrontierState { let used: Int; let score: Double; let path: [Int]; let gain: Double }

    @discardableResult
    static func frontierRepair(menu: [[AccuracyFirstMenuOption]], chosen: inout [Int], remaining: Int) -> Int {
        guard menu.count >= 2 else { return remaining }
        let (price, groups) = frontierGroups(menu: menu, chosen: chosen)
        guard groups.count >= 2,
              let best = runFrontierDP(groups: groups, price: price, remaining: remaining) else { return remaining }
        return commitFrontierTrade(menu: menu, groups: groups, best: best, chosen: &chosen, remaining: remaining)
    }

    private static func runFrontierDP(groups: [FrontierGroup], price: Double, remaining: Int) -> FrontierState? {
        let count = groups.count
        var suffix = [Int](repeating: 0, count: count + 1)
        for p in stride(from: count - 1, through: 0, by: -1) { suffix[p] = suffix[p + 1] + groups[p].options[0].delta }
        let cap = min(384, max(112, 8192 / count))
        var states = [FrontierState(used: 0, score: 0.0, path: [], gain: 0.0)]
        for (p, group) in groups.enumerated() {
            let limit = remaining - suffix[p + 1]
            var merged: [Int: FrontierState] = [:]
            for state in states {
                for move in group.options where state.used + move.delta <= limit {
                    let used = state.used + move.delta
                    let score = state.score + move.gain - 0.0125 * abs(move.gain)
                    if let existing = merged[used], existing.score >= score { continue }
                    merged[used] = FrontierState(used: used, score: score, path: state.path + [move.choice], gain: state.gain + move.gain)
                }
            }
            guard !merged.isEmpty else { return nil }
            states = pruneFrontier(merged: merged, cap: cap, price: price, remaining: remaining)
        }
        return states.filter { $0.used <= remaining && $0.score > 0.0 && $0.gain > 0.0 }.max { ($0.score, -$0.used) < ($1.score, -$1.used) }
    }

    private static func commitFrontierTrade(
        menu: [[AccuracyFirstMenuOption]], groups: [FrontierGroup],
        best: FrontierState, chosen: inout [Int], remaining: Int
    ) -> Int {
        var (cost, gain, gross) = (0, 0.0, 0.0)
        for idx in 0 ..< groups.count {
            let (old, new) = (menu[groups[idx].matrix][chosen[groups[idx].matrix]], menu[groups[idx].matrix][best.path[idx]])
            cost += new.packedBytes - old.packedBytes
            let dGain = old.predictedLoss - new.predictedLoss
            gain += dGain; gross += max(0.0, dGain)
        }
        guard cost == best.used, cost <= remaining, gain.isFinite, gain > 0.025 * gross else { return remaining }
        for idx in 0 ..< groups.count { chosen[groups[idx].matrix] = best.path[idx] }
        return remaining - cost
    }

    private static func frontierGroups(menu: [[AccuracyFirstMenuOption]], chosen: [Int]) -> (price: Double, groups: [FrontierGroup]) {
        var buyers: [(Double, Double, Int, Int)] = []
        var sellers: [(Double, Int, Int, Int)] = []
        var moves: [[Move]] = []
        for i in 0 ..< menu.count {
            let cur = menu[i][chosen[i]]
            let local = (0 ..< menu[i].count).compactMap { j -> Move? in
                guard j != chosen[i] else { return nil }
                let (delta, gain) = (menu[i][j].packedBytes - cur.packedBytes, cur.predictedLoss - menu[i][j].predictedLoss)
                let density = delta != 0 ? gain / Double(delta) : .nan
                return (density.isFinite && density > 0.0) ? Move(delta: delta, gain: gain, choice: j, density: density) : nil
            }
            moves.append(local)
            if let b = local.filter({ $0.delta > 0 }).min(by: { (-$0.density, -$0.gain, i, $0.choice) < (-$1.density, -$1.gain, i, $1.choice) }) {
                buyers.append((-b.density, -b.gain, i, b.choice))
            }
            if let s = local.filter({ $0.delta < 0 }).min(by: { ($0.density, -$0.delta, i, $0.choice) < ($1.density, -$1.delta, i, $1.choice) }) {
                sellers.append((s.density, -s.delta, i, s.choice))
            }
        }
        guard !buyers.isEmpty, !sellers.isEmpty else { return (0.0, []) }
        let width = min(12, max(4, Int(Double(menu.count).squareRoot()) + 2))
        let (topB, topS) = (buyers.sorted { $0 < $1 }.prefix(width), sellers.sorted { $0 < $1 }.prefix(width))
        let price = Foundation.sqrt((-topB[(topB.count - 1) / 3].0) * topS[(topS.count - 1) / 3].0)
        guard price.isFinite, price > 0.0 else { return (0.0, []) }
        let selected = selectFrontierMatrices(topBuyers: topB.map(\.2), topSellers: topS.map(\.2), moves: moves, price: price, width: width)
        return (price, buildGroupMoves(selected: selected, moves: moves, chosen: chosen, price: price))
    }

    private static func selectFrontierMatrices(
        topBuyers: [Int], topSellers: [Int], moves: [[Move]], price: Double, width: Int
    ) -> Set<Int> {
        var selected = Set(topBuyers + topSellers)
        var fillers: [(Int, Double, Int)] = []
        for i in 0 ..< moves.count where !selected.contains(i) {
            let nearby = moves[i].compactMap { m -> (Int, Double, Int)? in
                if m.delta > 0 && m.density >= 0.72 * price { return (m.delta, -m.density, i) }
                if m.delta < 0 && m.density <= 1.32 * price { return (-m.delta, m.density, i) }
                return nil
            }
            if let best = nearby.min(by: { $0 < $1 }) { fillers.append(best) }
        }
        selected.formUnion(fillers.sorted { $0 < $1 }.prefix(min(5, width)).map(\.2))
        return selected
    }

    private static func buildGroupMoves(selected: Set<Int>, moves: [[Move]], chosen: [Int], price: Double) -> [FrontierGroup] {
        var groups: [FrontierGroup] = []
        for i in selected {
            var candidates: Set<Move> = [Move(delta: 0, gain: 0.0, choice: chosen[i], density: 0.0)]
            for side in [moves[i].filter { $0.delta < 0 }, moves[i].filter { $0.delta > 0 }] where !side.isEmpty {
                if let bestRank = side.min(by: { (-($0.gain - price * Double($0.delta)), abs($0.delta), $0.choice) < (-($1.gain - price * Double($1.delta)), abs($1.delta), $1.choice) }) {
                    candidates.insert(bestRank)
                }
                if let shortest = side.min(by: { abs($0.delta) < abs($1.delta) }) { candidates.insert(shortest) }
            }
            groups.append(FrontierGroup(matrix: i, options: candidates.sorted()))
        }
        return groups.sorted { ($0.options[0].delta, $0.matrix) < ($1.options[0].delta, $1.matrix) }
    }

    private static func pruneFrontier(merged: [Int: FrontierState], cap: Int, price: Double, remaining: Int) -> [FrontierState] {
        var frontier: [FrontierState] = []
        for used in merged.keys.sorted() {
            if let state = merged[used], frontier.isEmpty || state.score > frontier[frontier.count - 1].score { frontier.append(state) }
        }
        guard frontier.count > cap else { return frontier }
        let ranked = (0 ..< frontier.count).sorted { a, b in
            (-(frontier[a].score - price * Double(frontier[a].used)), abs(frontier[a].used - remaining), a)
                < (-(frontier[b].score - price * Double(frontier[b].used)), abs(frontier[b].used - remaining), b)
        }
        var keep = Set(ranked.prefix((cap * 2) / 3))
        let spread = max(2, cap / 4)
        for k in 0 ..< spread { keep.insert(k * (frontier.count - 1) / (spread - 1)) }
        let pivot = binaryBound(frontier.map(\.used), value: remaining, strict: true)
        if pivot > 0 { keep.insert(pivot - 1) }
        if pivot < frontier.count { keep.insert(pivot) }
        return keep.sorted().map { frontier[$0] }
    }
}
