import Foundation

public enum MultimodalWorldModality: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case vision
    case language
    case action
    case state3D
}

public struct MultimodalJEPAWorldConfig: Sendable, Codable, Equatable {
    public var visionConfig: VisionJEPAConfiguration = VisionJEPAConfiguration()
    public var latentDim: Int = 192
    public var actionDim: Int = 16
    public var state3DDim: Int = 6
    public var predictorHiddenDim: Int = 128
    public var selectiveDecodeThreshold: Float = 0.15
    public var sigRegWeight: Float = 0.05
    public var minEffectiveRankRatio: Double = 0.80

    private enum CodingKeys: String, CodingKey {
        case visionConfig, latentDim, actionDim, state3DDim, predictorHiddenDim
        case selectiveDecodeThreshold, sigRegWeight, minEffectiveRankRatio
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        visionConfig = try c.decodeIfPresent(VisionJEPAConfiguration.self, forKey: .visionConfig) ?? VisionJEPAConfiguration()
        latentDim = try c.decodeIfPresent(Int.self, forKey: .latentDim) ?? 192
        actionDim = try c.decodeIfPresent(Int.self, forKey: .actionDim) ?? 16
        state3DDim = try c.decodeIfPresent(Int.self, forKey: .state3DDim) ?? 6
        predictorHiddenDim = try c.decodeIfPresent(Int.self, forKey: .predictorHiddenDim) ?? 128
        selectiveDecodeThreshold = try c.decodeIfPresent(Float.self, forKey: .selectiveDecodeThreshold) ?? 0.15
        sigRegWeight = try c.decodeIfPresent(Float.self, forKey: .sigRegWeight) ?? 0.05
        minEffectiveRankRatio = try c.decodeIfPresent(Double.self, forKey: .minEffectiveRankRatio) ?? 0.80
    }

    public func validated() throws(BasaltError) -> Self {
        _ = try visionConfig.validated()
        guard latentDim > 0, actionDim > 0, state3DDim > 0, predictorHiddenDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "MultimodalJEPAWorldConfig",
                reason: "latentDim, actionDim, state3DDim, and predictorHiddenDim must be positive"
            )
        }
        let maxInput = max(latentDim, actionDim, state3DDim)
        guard VisionJEPAConfiguration.fitsFloatMatrix(maxInput, predictorHiddenDim),
              VisionJEPAConfiguration.fitsFloatMatrix(max(latentDim, visionConfig.embedDim), latentDim) else {
            throw .modelConfigurationInvalid(
                path: "MultimodalJEPAWorldConfig", reason: "projection dimensions exceed tensor limits"
            )
        }
        guard selectiveDecodeThreshold.isFinite, selectiveDecodeThreshold >= 0.0, selectiveDecodeThreshold <= 2.0 else {
            throw .modelConfigurationInvalid(
                path: "MultimodalJEPAWorldConfig",
                reason: "selectiveDecodeThreshold must be finite and within [0, 2]"
            )
        }
        guard sigRegWeight.isFinite, sigRegWeight >= 0.0 else {
            throw .modelConfigurationInvalid(
                path: "MultimodalJEPAWorldConfig",
                reason: "sigRegWeight must be finite and non-negative"
            )
        }
        guard minEffectiveRankRatio.isFinite, minEffectiveRankRatio > 0.0, minEffectiveRankRatio <= 1.0 else {
            throw .modelConfigurationInvalid(
                path: "MultimodalJEPAWorldConfig",
                reason: "minEffectiveRankRatio must be finite and within (0, 1]"
            )
        }
        return self
    }
}

public struct MultimodalEpisodeSample: Sendable, Codable, Equatable {
    public let episodeID: String
    public let sourceAssetID: String
    public let frameCount: Int
    public let jointActionLabels: [String: Double]

    public init(episodeID: String, sourceAssetID: String, frameCount: Int, jointActionLabels: [String: Double] = [:]) {
        self.episodeID = episodeID
        self.sourceAssetID = sourceAssetID
        self.frameCount = frameCount
        self.jointActionLabels = jointActionLabels
    }
}

public struct MultimodalSplitWindow: Sendable, Codable, Equatable {
    public let episodeID: String
    public let sourceAssetID: String
    public let startIndex: Int
    public let windowLength: Int

    public init(episodeID: String, sourceAssetID: String, startIndex: Int, windowLength: Int) {
        self.episodeID = episodeID
        self.sourceAssetID = sourceAssetID
        self.startIndex = startIndex
        self.windowLength = windowLength
    }
}

public struct MultimodalDatasetSplit: Sendable, Codable, Equatable {
    public let train: [MultimodalSplitWindow]
    public let eval: [MultimodalSplitWindow]

    public init(train: [MultimodalSplitWindow], eval: [MultimodalSplitWindow]) {
        self.train = train
        self.eval = eval
    }
}

public enum MultimodalDatasetSplitter: Sendable {
    public static func split(
        episodes: [MultimodalEpisodeSample],
        windowLength: Int,
        stride: Int = 1,
        evalFraction: Double = 0.2,
        seed: UInt64 = 42
    ) throws(BasaltError) -> MultimodalDatasetSplit {
        try validateInputs(episodes: episodes, windowLength: windowLength, stride: stride, evalFraction: evalFraction)
        guard !episodes.isEmpty else { return MultimodalDatasetSplit(train: [], eval: []) }
        var components = connectedComponents(for: episodes)
        shuffleComponents(&components, seed: seed)
        let evalCount = components.count <= 1
            ? 0
            : max(1, min(components.count - 1, Int((Double(components.count) * evalFraction).rounded())))
        var evalIndices: [Int] = []
        var trainIndices: [Int] = []
        for (offset, group) in components.enumerated() {
            if offset < evalCount { evalIndices.append(contentsOf: group) } else { trainIndices.append(contentsOf: group) }
        }
        trainIndices.sort()
        evalIndices.sort()
        return MultimodalDatasetSplit(
            train: try windows(for: trainIndices, in: episodes, windowLength: windowLength, stride: stride),
            eval: try windows(for: evalIndices, in: episodes, windowLength: windowLength, stride: stride)
        )
    }

    public static func hasZeroLeakage(_ split: MultimodalDatasetSplit) -> Bool {
        let trainEpisodes = Set(split.train.map(\.episodeID))
        let evalEpisodes = Set(split.eval.map(\.episodeID))
        let trainAssets = Set(split.train.map(\.sourceAssetID))
        let evalAssets = Set(split.eval.map(\.sourceAssetID))
        return trainEpisodes.isDisjoint(with: evalEpisodes) && trainAssets.isDisjoint(with: evalAssets)
    }

    private static func validateInputs(
        episodes: [MultimodalEpisodeSample],
        windowLength: Int,
        stride: Int,
        evalFraction: Double
    ) throws(BasaltError) {
        guard windowLength > 0, stride > 0 else {
            throw .invalidRequestStructure(details: "multimodal_jepa: windowLength and stride must be positive")
        }
        guard evalFraction.isFinite, evalFraction > 0.0, evalFraction < 1.0 else {
            throw .invalidRequestStructure(details: "multimodal_jepa: evalFraction must be finite and strictly within (0, 1)")
        }
        for episode in episodes {
            guard !episode.episodeID.isEmpty, !episode.sourceAssetID.isEmpty, episode.frameCount >= 0 else {
                throw .invalidRequestStructure(details: "multimodal_jepa: episode IDs must be non-empty and frameCount >= 0")
            }
            for value in episode.jointActionLabels.values where !value.isFinite {
                throw .invalidRequestStructure(details: "multimodal_jepa: jointActionLabels must contain only finite values")
            }
        }
    }

    private static func connectedComponents(for episodes: [MultimodalEpisodeSample]) -> [[Int]] {
        var parent = Array(0 ..< episodes.count)
        var episodeFirst: [String: Int] = [:]
        var assetFirst: [String: Int] = [:]
        for (idx, sample) in episodes.enumerated() {
            if let existing = episodeFirst[sample.episodeID] { unionSets(&parent, idx, existing) } else { episodeFirst[sample.episodeID] = idx }
            if let existing = assetFirst[sample.sourceAssetID] { unionSets(&parent, idx, existing) } else { assetFirst[sample.sourceAssetID] = idx }
        }
        var grouped: [Int: [Int]] = [:]
        for idx in 0 ..< episodes.count {
            grouped[findRoot(&parent, idx), default: []].append(idx)
        }
        return grouped.keys.sorted().map { grouped[$0] ?? [] }
    }

    private static func findRoot(_ parent: inout [Int], _ index: Int) -> Int {
        var node = index
        while parent[node] != node {
            parent[node] = parent[parent[node]]
            node = parent[node]
        }
        return node
    }

    private static func unionSets(_ parent: inout [Int], _ lhs: Int, _ rhs: Int) {
        let rootA = findRoot(&parent, lhs)
        let rootB = findRoot(&parent, rhs)
        if rootA < rootB { parent[rootB] = rootA } else if rootB < rootA { parent[rootA] = rootB }
    }

    private static func shuffleComponents(_ components: inout [[Int]], seed: UInt64) {
        guard components.count > 1 else { return }
        var rng = SplitMix64(seed: seed)
        for index in stride(from: components.count - 1, through: 1, by: -1) {
            let swapIndex = Int(rng.next() % UInt64(index + 1))
            if swapIndex != index { components.swapAt(index, swapIndex) }
        }
    }

    private static func windows(
        for indices: [Int],
        in episodes: [MultimodalEpisodeSample],
        windowLength: Int,
        stride: Int
    ) throws(BasaltError) -> [MultimodalSplitWindow] {
        var result: [MultimodalSplitWindow] = []
        for idx in indices {
            let episode = episodes[idx]
            guard episode.frameCount >= windowLength else { continue }
            let count = (episode.frameCount - windowLength) / stride + 1
            guard count <= Int.max / MemoryLayout<MultimodalSplitWindow>.stride - result.count else {
                throw .invalidRequestStructure(details: "multimodal_jepa: split window storage exceeds Int capacity")
            }
            for position in 0 ..< count {
                result.append(MultimodalSplitWindow(
                    episodeID: episode.episodeID, sourceAssetID: episode.sourceAssetID,
                    startIndex: position * stride, windowLength: windowLength
                ))
            }
        }
        return result
    }
}

public struct EffectiveRankAuditReport: Sendable, Codable, Equatable {
    public var modality: MultimodalWorldModality = .vision
    public var embeddingDim: Int = 0
    public var sampleCount: Int = 0
    public var poolingRule: String = "mean_patch"
    public var centered: Bool = true
    public var effectiveRank: Double = 0.0
    public var rankRatio: Double = 0.0
    public var passed: Bool = false

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }
}

public enum MultimodalEffectiveRankGate: Sendable {
    public static func minimumRequiredSamples(
        embeddingDim: Int,
        minRatio: Double = 0.80,
        centered: Bool = true
    ) throws(BasaltError) -> Int {
        guard embeddingDim > 0 else {
            throw .invalidRequestStructure(details: "multimodal_jepa: embeddingDim must be positive")
        }
        guard minRatio.isFinite, minRatio > 0.0, minRatio <= 1.0 else {
            throw .invalidRequestStructure(details: "multimodal_jepa: minRatio must be finite and within (0, 1]")
        }
        let required = minRatio == 1 ? embeddingDim : Int(exactly: Foundation.ceil(minRatio * Double(embeddingDim)))
        guard let base = required, !centered || base < Int.max else {
            throw .invalidRequestStructure(details: "multimodal_jepa: sample count exceeds Int capacity")
        }
        return centered ? base + 1 : base
    }

    public static func evaluate(
        embeddings: [[Double]],
        modality: MultimodalWorldModality,
        poolingRule: String = "mean_patch",
        centered: Bool = true,
        minEffectiveRankRatio: Double = 0.80
    ) throws(BasaltError) -> EffectiveRankAuditReport {
        guard !poolingRule.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "multimodal_jepa: poolingRule must be non-empty")
        }
        guard let firstRow = embeddings.first, !firstRow.isEmpty else {
            throw .invalidRequestStructure(details: "multimodal_jepa: embeddings must be a non-empty [N, D] matrix")
        }
        let sampleCount = embeddings.count
        let embeddingDim = firstRow.count
        for row in embeddings where row.count != embeddingDim {
            throw .invalidRequestStructure(details: "multimodal_jepa: all embedding rows must have width \(embeddingDim)")
        }
        let required = try minimumRequiredSamples(embeddingDim: embeddingDim, minRatio: minEffectiveRankRatio, centered: centered)
        guard sampleCount >= required else {
            throw .invalidRequestStructure(
                details: "multimodal_jepa: under-sampled effective-rank matrix (N=\(sampleCount) < required \(required) for D=\(embeddingDim), centered=\(centered))"
            )
        }
        var report = EffectiveRankAuditReport {
            $0.modality = modality
            $0.embeddingDim = embeddingDim
            $0.sampleCount = sampleCount
            $0.poolingRule = poolingRule
            $0.centered = centered
        }
        guard let normalized = prepareMatrix(embeddings, centered: centered),
              let gram = symmetricGram(normalized),
              let eigenvalues = jacobiEigenvalues(matrix: gram.values, dim: gram.dim),
              let rank = entropyEffectiveRank(eigenvalues: eigenvalues, maxDim: embeddingDim) else {
            return report
        }
        let ratio = rank / Double(embeddingDim)
        guard rank.isFinite, ratio.isFinite else { return report }
        report.effectiveRank = rank
        report.rankRatio = ratio
        report.passed = ratio >= minEffectiveRankRatio
        return report
    }
}

extension MultimodalEffectiveRankGate {
    private static func computeColumnMeans(_ embeddings: [[Double]], cols: Int) -> [Double]? {
        var means = Array(repeating: 0.0, count: cols)
        for (rowIdx, row) in embeddings.enumerated() {
            let invCount = 1.0 / Double(rowIdx + 1)
            for col in 0 ..< cols {
                let value = row[col]
                guard value.isFinite else { return nil }
                means[col] += (value - means[col]) * invCount
                guard means[col].isFinite else { return nil }
            }
        }
        return means
    }

    private static func prepareMatrix(_ embeddings: [[Double]], centered: Bool) -> [[Double]]? {
        let rows = embeddings.count
        let cols = embeddings[0].count
        let means: [Double]
        if centered {
            guard let computed = computeColumnMeans(embeddings, cols: cols) else { return nil }
            means = computed
        } else {
            means = Array(repeating: 0.0, count: cols)
        }
        var work = embeddings
        var maxAbs = 0.0
        for rowIdx in 0 ..< rows {
            for col in 0 ..< cols {
                let raw = work[rowIdx][col]
                guard raw.isFinite else { return nil }
                let value = centered ? (raw - means[col]) : raw
                guard value.isFinite else { return nil }
                work[rowIdx][col] = value
                maxAbs = max(maxAbs, Swift.abs(value))
            }
        }
        guard maxAbs.isFinite, maxAbs > 0.0 else { return nil }
        let invScale = 1.0 / maxAbs
        for rowIdx in 0 ..< rows {
            for col in 0 ..< cols { work[rowIdx][col] *= invScale }
        }
        return work
    }

    private static func symmetricGram(_ matrix: [[Double]]) -> (values: [Double], dim: Int)? {
        let rows = matrix.count
        let cols = matrix[0].count
        if cols <= rows {
            var gram = Array(repeating: 0.0, count: cols * cols)
            for row in matrix {
                for i in 0 ..< cols {
                    let xi = row[i]
                    let base = i * cols
                    for j in i ..< cols { gram[base + j] += xi * row[j] }
                }
            }
            return mirrorUpperTriangle(&gram, dim: cols) ? (gram, cols) : nil
        }
        var gram = Array(repeating: 0.0, count: rows * rows)
        for i in 0 ..< rows {
            let rowI = matrix[i]
            let base = i * rows
            for j in i ..< rows {
                let rowJ = matrix[j]
                var dot = 0.0
                for k in 0 ..< cols { dot += rowI[k] * rowJ[k] }
                gram[base + j] = dot
            }
        }
        return mirrorUpperTriangle(&gram, dim: rows) ? (gram, rows) : nil
    }

    private static func mirrorUpperTriangle(_ gram: inout [Double], dim: Int) -> Bool {
        for i in 0 ..< dim {
            for j in i ..< dim {
                let value = gram[i * dim + j]
                guard value.isFinite else { return false }
                gram[j * dim + i] = value
            }
        }
        return true
    }
}

extension MultimodalEffectiveRankGate {
    private static func jacobiEigenvalues(matrix: [Double], dim: Int, maxSweeps: Int = 64) -> [Double]? {
        var a = matrix
        for _ in 0 ..< maxSweeps {
            var maxDiag = 0.0
            for i in 0 ..< dim {
                let d = Swift.abs(a[i * dim + i])
                guard d.isFinite else { return nil }
                maxDiag = max(maxDiag, d)
            }
            let scale = max(1.0, maxDiag)
            var maxOffDiag = 0.0
            for p in 0 ..< dim {
                for q in (p + 1) ..< dim {
                    let mag = Swift.abs(a[p * dim + q])
                    maxOffDiag = max(maxOffDiag, mag)
                    if mag <= 1e-15 * scale { continue }
                    guard applyJacobiStep(&a, dim: dim, p: p, q: q) else { return nil }
                }
            }
            if maxOffDiag <= 1e-13 * scale { break }
        }
        var values: [Double] = []
        values.reserveCapacity(dim)
        for i in 0 ..< dim {
            let diag = a[i * dim + i]
            guard diag.isFinite else { return nil }
            values.append(diag)
        }
        return values
    }

    private static func applyJacobiStep(_ a: inout [Double], dim: Int, p: Int, q: Int) -> Bool {
        let app = a[p * dim + p]
        let aqq = a[q * dim + q]
        let apq = a[p * dim + q]
        guard app.isFinite, aqq.isFinite, apq.isFinite, apq != 0.0 else { return false }
        let tau = (aqq - app) / (2.0 * apq)
        let root = Foundation.hypot(1.0, Swift.abs(tau))
        let t = tau >= 0.0 ? 1.0 / (tau + root) : -1.0 / (-tau + root)
        let c = 1.0 / Foundation.hypot(1.0, t)
        let s = t * c
        guard t.isFinite, c.isFinite, s.isFinite else { return false }
        a[p * dim + p] = app - t * apq
        a[q * dim + q] = aqq + t * apq
        a[p * dim + q] = 0.0
        a[q * dim + p] = 0.0
        for r in 0 ..< dim where r != p && r != q {
            let arp = a[r * dim + p]
            let arq = a[r * dim + q]
            let nrp = c * arp - s * arq
            let nrq = s * arp + c * arq
            a[r * dim + p] = nrp
            a[p * dim + r] = nrp
            a[r * dim + q] = nrq
            a[q * dim + r] = nrq
        }
        return true
    }

    private static func entropyEffectiveRank(eigenvalues: [Double], maxDim: Int) -> Double? {
        var peak = 0.0
        for value in eigenvalues {
            guard value.isFinite else { return nil }
            peak = max(peak, value)
        }
        guard peak > 0.0 else { return nil }
        let noiseFloor = peak * 1e-14
        var singular: [Double] = []
        singular.reserveCapacity(eigenvalues.count)
        var total = 0.0
        for value in eigenvalues where value > noiseFloor {
            let sigma = Foundation.sqrt(value)
            guard sigma.isFinite else { return nil }
            singular.append(sigma)
            total += sigma
        }
        guard total.isFinite, total > 0.0 else { return nil }
        var entropy = 0.0
        for sigma in singular {
            let p = sigma / total
            if p > 0.0 { entropy -= p * Foundation.log(p) }
        }
        guard entropy.isFinite else { return nil }
        let rank = Foundation.exp(max(0.0, entropy))
        guard rank.isFinite else { return nil }
        return min(Double(maxDim), max(0.0, rank))
    }
}

public struct SelectiveDecodingDecision: Sendable, Codable, Equatable {
    public let shouldDecode: Bool
    public let cosineChange: Double
    public let actionSurprise: Double
    public let triggerReason: String

    public init(shouldDecode: Bool, cosineChange: Double, actionSurprise: Double, triggerReason: String) {
        self.shouldDecode = shouldDecode
        self.cosineChange = cosineChange
        self.actionSurprise = actionSurprise
        self.triggerReason = triggerReason
    }
}

public struct SelectiveDecodingGate: Sendable, Codable, Equatable {
    public var cosineThreshold: Double
    public var actionSurpriseThreshold: Double

    public init(cosineThreshold: Double = 0.15, actionSurpriseThreshold: Double = 0.50) {
        self.cosineThreshold = cosineThreshold
        self.actionSurpriseThreshold = actionSurpriseThreshold
    }

    public init(config: MultimodalJEPAWorldConfig, actionSurpriseThreshold: Double = 0.50) {
        self.cosineThreshold = Double(config.selectiveDecodeThreshold)
        self.actionSurpriseThreshold = actionSurpriseThreshold
    }

    public func evaluate(
        previousLatent: [Double]?,
        currentLatent: [Double],
        actionSurprise: Double = 0.0
    ) throws(BasaltError) -> SelectiveDecodingDecision {
        guard cosineThreshold.isFinite, cosineThreshold >= 0.0, cosineThreshold <= 2.0 else {
            throw .invalidRequestStructure(details: "multimodal_jepa: cosineThreshold must be finite and within [0, 2]")
        }
        guard actionSurpriseThreshold.isFinite, actionSurpriseThreshold >= 0.0, actionSurprise.isFinite else {
            throw .invalidRequestStructure(details: "multimodal_jepa: actionSurprise and its threshold must be finite")
        }
        guard !currentLatent.isEmpty else {
            throw .invalidRequestStructure(details: "multimodal_jepa: currentLatent must be non-empty")
        }
        _ = try Self.maxFiniteAbs(currentLatent, label: "currentLatent")
        guard let previousLatent else {
            return SelectiveDecodingDecision(shouldDecode: true, cosineChange: 1.0, actionSurprise: actionSurprise, triggerReason: "initial_frame")
        }
        let change = try Self.cosineDistance(previousLatent, currentLatent)
        let cosineHit = change >= cosineThreshold
        let surpriseHit = actionSurprise >= actionSurpriseThreshold
        let reason = switch (cosineHit, surpriseHit) {
        case (true, true): "cosine_and_action_surprise"
        case (true, false): "cosine_change"
        case (false, true): "action_surprise"
        case (false, false): "below_threshold"
        }
        return SelectiveDecodingDecision(shouldDecode: cosineHit || surpriseHit, cosineChange: change, actionSurprise: actionSurprise, triggerReason: reason)
    }

    public static func cosineDistance(_ lhs: [Double], _ rhs: [Double]) throws(BasaltError) -> Double {
        guard !lhs.isEmpty, lhs.count == rhs.count else {
            throw .invalidRequestStructure(details: "multimodal_jepa: cosineDistance requires non-empty equal-length vectors")
        }
        let maxL = try maxFiniteAbs(lhs, label: "previousLatent")
        let maxR = try maxFiniteAbs(rhs, label: "currentLatent")
        if maxL == 0.0 && maxR == 0.0 { return 0.0 }
        if maxL == 0.0 || maxR == 0.0 { return 1.0 }
        var dot = 0.0
        var normSqL = 0.0
        var normSqR = 0.0
        for index in lhs.indices {
            let a = lhs[index] / maxL
            let b = rhs[index] / maxR
            dot += a * b
            normSqL += a * a
            normSqR += b * b
        }
        let denom = Foundation.sqrt(normSqL) * Foundation.sqrt(normSqR)
        guard denom.isFinite, denom > 0.0 else { return 1.0 }
        return 1.0 - min(1.0, max(-1.0, dot / denom))
    }

    private static func maxFiniteAbs(_ values: [Double], label: String) throws(BasaltError) -> Double {
        var peak = 0.0
        for value in values {
            guard value.isFinite else {
                throw .invalidRequestStructure(details: "multimodal_jepa: \(label) must contain only finite values")
            }
            peak = max(peak, Swift.abs(value))
        }
        return peak
    }
}
