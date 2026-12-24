import Foundation

public enum ShLoRAFEEDError: Error, Sendable, Equatable, LocalizedError {
    case invalidDimensions(label: String, values: [Int])
    case dimensionOverflow(label: String)
    case countMismatch(label: String, expected: Int, actual: Int)
    case invalidTenantIndex(position: Int, tenant: Int, numAdapters: Int)
    case nonFiniteInput(label: String, index: Int)
    case negativeValue(label: String, index: Int)
    case invalidQuantization(bits: Int, groupSize: Int, columns: Int)
    case invalidDType(label: String, dtype: String)
    case invalidConfig(reason: String)

    public var errorDescription: String? {
        switch self {
        case .invalidDimensions(let label, let values):
            "ShLoRA/FEED: invalid dimensions for \(label): \(values)"
        case .dimensionOverflow(let label):
            "ShLoRA/FEED: dimension multiplication overflow for \(label)"
        case .countMismatch(let label, let expected, let actual):
            "ShLoRA/FEED: element count mismatch for \(label) (expected \(expected), got \(actual))"
        case .invalidTenantIndex(let position, let tenant, let numAdapters):
            "ShLoRA/FEED: invalid tenant index \(tenant) at position \(position) for \(numAdapters) adapters"
        case .nonFiniteInput(let label, let index):
            "ShLoRA/FEED: non-finite value in \(label) at index \(index)"
        case .negativeValue(let label, let index):
            "ShLoRA/FEED: negative value in \(label) at index \(index)"
        case .invalidQuantization(let bits, let groupSize, let columns):
            "ShLoRA/FEED: invalid quantization bits=\(bits), groupSize=\(groupSize), columns=\(columns)"
        case .invalidDType(let label, let dtype):
            "ShLoRA/FEED: unsupported dtype \(dtype) for \(label)"
        case .invalidConfig(let reason):
            "ShLoRA/FEED: invalid config (\(reason))"
        }
    }
}

public struct ShLoRAConfig: Sendable, Codable, Equatable {
    public var numAdapters: Int
    public var rank: Int
    public var inDim: Int
    public var outDim: Int
    public var alpha: Double

    public init(
        numAdapters: Int,
        rank: Int,
        inDim: Int,
        outDim: Int,
        alpha: Double = 1.0
    ) {
        self.numAdapters = numAdapters
        self.rank = rank
        self.inDim = inDim
        self.outDim = outDim
        self.alpha = alpha
    }

    public func validate() throws(ShLoRAFEEDError) {
        guard numAdapters >= 0, rank > 0, inDim > 0, outDim > 0 else {
            throw .invalidDimensions(label: "ShLoRAConfig", values: [numAdapters, rank, inDim, outDim])
        }
        guard alpha.isFinite else {
            throw .nonFiniteInput(label: "alpha", index: 0)
        }
    }
}

public struct ShLoRABufferSpec: Sendable, Equatable {
    public let tokenCount: Int
    public let numAdapters: Int
    public let rank: Int
    public let inDim: Int
    public let outDim: Int
    public let xElements: Int
    public let aElements: Int
    public let bElements: Int
    public let outElements: Int
}

public struct ShLoRAForwardInput: Sendable, Equatable {
    public var config: ShLoRAConfig
    public var x: [Float]
    public var a: [Float]
    public var b: [Float]
    public var tenantIndices: [Int32]
    public var base: [Float]?
    public var adapterScales: [Double]?

    public var tokenCount: Int { tenantIndices.count }

    public init(
        config: ShLoRAConfig,
        x: [Float],
        a: [Float],
        b: [Float],
        tenantIndices: [Int32],
        base: [Float]? = nil
    ) {
        self.config = config
        self.x = x
        self.a = a
        self.b = b
        self.tenantIndices = tenantIndices
        self.base = base
        self.adapterScales = nil
    }
}

public struct ShLoRAAdapterGroup: Sendable, Equatable {
    public let adapterIndex: Int
    public let tokenPositions: [Int]

    public init(adapterIndex: Int, tokenPositions: [Int]) {
        self.adapterIndex = adapterIndex
        self.tokenPositions = tokenPositions
    }
}

public enum ShLoRACore {
    public static let noAdapterIndex: Int32 = -1

    public static func checkedMul(_ lhs: Int, _ rhs: Int, label: String = "tensor") throws(ShLoRAFEEDError) -> Int {
        guard lhs >= 0, rhs >= 0 else {
            throw .invalidDimensions(label: label, values: [lhs, rhs])
        }
        let (product, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else {
            throw .dimensionOverflow(label: label)
        }
        return product
    }

    public static func effectiveScale(
        alpha: Double,
        rank: Int,
        overrideScale: Double? = nil
    ) throws(ShLoRAFEEDError) -> Double {
        guard rank > 0 else {
            throw .invalidDimensions(label: "rank", values: [rank])
        }
        guard alpha.isFinite else {
            throw .nonFiniteInput(label: "alpha", index: 0)
        }
        if let overrideScale {
            guard overrideScale.isFinite else {
                throw .nonFiniteInput(label: "overrideScale", index: 0)
            }
            return overrideScale
        }
        let scale = alpha / Double(rank)
        guard scale.isFinite else {
            throw .nonFiniteInput(label: "effectiveScale", index: 0)
        }
        return scale
    }

    public static func resolveLayout(config: ShLoRAConfig, tokenCount: Int) throws(ShLoRAFEEDError) -> ShLoRABufferSpec {
        try config.validate()
        guard tokenCount >= 0 else {
            throw .invalidDimensions(label: "tokenCount", values: [tokenCount])
        }
        let xElements = try checkedMul(tokenCount, config.inDim, label: "x")
        let mr = try checkedMul(config.numAdapters, config.rank, label: "a")
        let aElements = try checkedMul(mr, config.inDim, label: "a")
        let md = try checkedMul(config.numAdapters, config.outDim, label: "b")
        let bElements = try checkedMul(md, config.rank, label: "b")
        let outElements = try checkedMul(tokenCount, config.outDim, label: "out")
        return ShLoRABufferSpec(
            tokenCount: tokenCount,
            numAdapters: config.numAdapters,
            rank: config.rank,
            inDim: config.inDim,
            outDim: config.outDim,
            xElements: xElements,
            aElements: aElements,
            bElements: bElements,
            outElements: outElements
        )
    }

    public static func validateForward(_ input: ShLoRAForwardInput) throws(ShLoRAFEEDError) -> ShLoRABufferSpec {
        let spec = try resolveLayout(config: input.config, tokenCount: input.tokenCount)
        try expectCount(input.x.count, expected: spec.xElements, label: "x")
        try expectCount(input.a.count, expected: spec.aElements, label: "a")
        try expectCount(input.b.count, expected: spec.bElements, label: "b")
        if let base = input.base {
            try expectCount(base.count, expected: spec.outElements, label: "base")
            try validateFinite(base, label: "base")
        }
        if let scales = input.adapterScales {
            try expectCount(scales.count, expected: spec.numAdapters, label: "adapterScales")
            for idx in scales.indices where !scales[idx].isFinite {
                throw .nonFiniteInput(label: "adapterScales", index: idx)
            }
        }
        try validateTenantIndices(input.tenantIndices, numAdapters: spec.numAdapters)
        try validateFinite(input.x, label: "x")
        try validateFinite(input.a, label: "a")
        try validateFinite(input.b, label: "b")
        return spec
    }

    public static func referenceForward(_ input: ShLoRAForwardInput) throws(ShLoRAFEEDError) -> [Double] {
        let spec = try validateForward(input)
        let defaultScale = try effectiveScale(alpha: input.config.alpha, rank: spec.rank)
        var output = [Double](repeating: 0.0, count: spec.outElements)
        for token in 0 ..< spec.tokenCount {
            let outBase = token * spec.outDim
            if let base = input.base {
                for o in 0 ..< spec.outDim {
                    output[outBase + o] = Double(base[outBase + o])
                }
            }
            let adapter = Int(input.tenantIndices[token])
            if adapter == Int(noAdapterIndex) {
                continue
            }
            let scale = input.adapterScales?[adapter] ?? defaultScale
            accumulateTokenDelta(
                input: input,
                spec: spec,
                token: token,
                adapter: adapter,
                scale: scale,
                into: &output
            )
        }
        return output
    }

    public static func planAdapterConsolidation(
        tenantIndices: [Int32],
        numAdapters: Int
    ) throws(ShLoRAFEEDError) -> [ShLoRAAdapterGroup] {
        guard numAdapters >= 0 else {
            throw .invalidDimensions(label: "numAdapters", values: [numAdapters])
        }
        try validateTenantIndices(tenantIndices, numAdapters: numAdapters)
        var buckets: [Int: [Int]] = [:]
        for pos in tenantIndices.indices {
            let tenant = Int(tenantIndices[pos])
            if tenant == Int(noAdapterIndex) {
                continue
            }
            buckets[tenant, default: []].append(pos)
        }
        return buckets.keys.sorted().map { ShLoRAAdapterGroup(adapterIndex: $0, tokenPositions: buckets[$0] ?? []) }
    }
}

extension ShLoRACore {
    private static func expectCount(_ actual: Int, expected: Int, label: String) throws(ShLoRAFEEDError) {
        guard actual == expected else {
            throw .countMismatch(label: label, expected: expected, actual: actual)
        }
    }

    private static func validateFinite(_ values: [Float], label: String) throws(ShLoRAFEEDError) {
        for idx in values.indices where !values[idx].isFinite {
            throw .nonFiniteInput(label: label, index: idx)
        }
    }

    private static func validateTenantIndices(_ indices: [Int32], numAdapters: Int) throws(ShLoRAFEEDError) {
        for pos in indices.indices {
            let raw = Int(indices[pos])
            if raw == Int(noAdapterIndex) {
                continue
            }
            guard raw >= 0, raw < numAdapters else {
                throw .invalidTenantIndex(position: pos, tenant: raw, numAdapters: numAdapters)
            }
        }
    }

    private static func accumulateTokenDelta(
        input: ShLoRAForwardInput,
        spec: ShLoRABufferSpec,
        token: Int,
        adapter: Int,
        scale: Double,
        into output: inout [Double]
    ) {
        let xRow = token * spec.inDim
        let aAdapterBase = adapter * spec.rank * spec.inDim
        let bAdapterBase = adapter * spec.outDim * spec.rank
        let outBase = token * spec.outDim
        var latent = [Double](repeating: 0.0, count: spec.rank)
        for k in 0 ..< spec.rank {
            let aRow = aAdapterBase + k * spec.inDim
            var acc = 0.0
            for i in 0 ..< spec.inDim {
                acc += Double(input.x[xRow + i]) * Double(input.a[aRow + i])
            }
            latent[k] = acc
        }
        for o in 0 ..< spec.outDim {
            let bRow = bAdapterBase + o * spec.rank
            var acc = 0.0
            for k in 0 ..< spec.rank {
                acc += latent[k] * Double(input.b[bRow + k])
            }
            output[outBase + o] += acc * scale
        }
    }
}

public struct FEEDCalibrationConfig: Sendable, Codable, Equatable {
    public var minRoutedTokens: Int
    public var priorStrength: Double
    public var damping: Float
    public var bits: Int
    public var groupSize: Int
    public var maxFlipIterations: Int

    public init(
        minRoutedTokens: Int = 4,
        priorStrength: Double = 1.0,
        damping: Float = 0.02,
        bits: Int = 3,
        groupSize: Int = 32,
        maxFlipIterations: Int = 96
    ) {
        self.minRoutedTokens = minRoutedTokens
        self.priorStrength = priorStrength
        self.damping = damping
        self.bits = bits
        self.groupSize = groupSize
        self.maxFlipIterations = maxFlipIterations
    }

    public func validate(columns: Int? = nil) throws(ShLoRAFEEDError) {
        guard minRoutedTokens >= 1 else {
            throw .invalidConfig(reason: "minRoutedTokens must be >= 1")
        }
        guard priorStrength.isFinite, priorStrength >= 0.0 else {
            throw .invalidConfig(reason: "priorStrength must be finite and >= 0")
        }
        guard damping.isFinite, damping >= 0.0 else {
            throw .invalidConfig(reason: "damping must be finite and >= 0")
        }
        guard maxFlipIterations >= 0 else {
            throw .invalidConfig(reason: "maxFlipIterations must be >= 0")
        }
        guard bits == 2 || bits == 3 || bits == 4, [32, 64, 128].contains(groupSize) else {
            throw .invalidQuantization(bits: bits, groupSize: groupSize, columns: columns ?? groupSize)
        }
        if let columns {
            guard columns > 0, columns.isMultiple(of: groupSize) else {
                throw .invalidQuantization(bits: bits, groupSize: groupSize, columns: columns)
            }
        }
    }
}

public struct FEEDExpertBlend: Sendable, Equatable {
    public let routedCount: Int
    public let observedWeight: Double
    public let priorWeight: Double
    public let usedRouterFallback: Bool

    public var usesRouterPrior: Bool { priorWeight > 0.0 }

    public init(
        routedCount: Int,
        observedWeight: Double,
        priorWeight: Double,
        usedRouterFallback: Bool
    ) {
        self.routedCount = routedCount
        self.observedWeight = observedWeight
        self.priorWeight = priorWeight
        self.usedRouterFallback = usedRouterFallback
    }
}

public enum FEEDCalibrationCore {
    public static func blendRatio(
        routedCount: Int,
        config: FEEDCalibrationConfig
    ) throws(ShLoRAFEEDError) -> FEEDExpertBlend {
        try config.validate()
        guard routedCount >= 0 else {
            throw .invalidDimensions(label: "routedCount", values: [routedCount])
        }
        if routedCount == 0 {
            return FEEDExpertBlend(
                routedCount: 0,
                observedWeight: 0.0,
                priorWeight: 1.0,
                usedRouterFallback: true
            )
        }
        let n = Double(routedCount)
        let denom = n + config.priorStrength * Double(config.minRoutedTokens)
        let obs = denom > 0.0 ? (n / denom) : 1.0
        return FEEDExpertBlend(
            routedCount: routedCount,
            observedWeight: obs,
            priorWeight: 1.0 - obs,
            usedRouterFallback: false
        )
    }

    public static func routerPriorWeights(
        probabilities: [Double],
        numExperts: Int,
        expertIndex: Int
    ) throws(ShLoRAFEEDError) -> [Double] {
        guard numExperts > 0, expertIndex >= 0, expertIndex < numExperts else {
            throw .invalidDimensions(label: "expertIndex", values: [expertIndex, numExperts])
        }
        guard probabilities.count.isMultiple(of: numExperts) else {
            throw .countMismatch(
                label: "probabilities",
                expected: (probabilities.count / numExperts) * numExperts,
                actual: probabilities.count
            )
        }
        let rows = probabilities.count / numExperts
        var out = [Double]()
        out.reserveCapacity(rows)
        for row in 0 ..< rows {
            let value = probabilities[row * numExperts + expertIndex]
            guard value.isFinite else {
                throw .nonFiniteInput(label: "probabilities", index: row * numExperts + expertIndex)
            }
            guard value >= 0.0 else {
                throw .negativeValue(label: "probabilities", index: row * numExperts + expertIndex)
            }
            out.append(value)
        }
        return out
    }

    public static func normalizeGatingWeights(_ weights: [Double]) throws(ShLoRAFEEDError) -> [Double] {
        var maxVal = 0.0
        for idx in weights.indices {
            let val = weights[idx]
            guard val.isFinite else {
                throw .nonFiniteInput(label: "gatingWeights", index: idx)
            }
            guard val >= 0.0 else {
                throw .negativeValue(label: "gatingWeights", index: idx)
            }
            if val > maxVal { maxVal = val }
        }
        guard !weights.isEmpty else { return [] }
        if maxVal > 0.0 {
            let scaled = weights.map { $0 / maxVal }
            let total = scaled.reduce(0.0, +)
            guard total.isFinite, total > 0.0 else {
                throw .nonFiniteInput(label: "gatingWeights", index: 0)
            }
            return scaled.map { $0 / total }
        }
        return [Double](repeating: 1.0 / Double(weights.count), count: weights.count)
    }
}
