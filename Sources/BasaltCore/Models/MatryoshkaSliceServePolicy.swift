import Foundation

public struct MatryoshkaQuantizationGeometry: Codable, Equatable, Sendable {
    public static let denseBF16 = MatryoshkaQuantizationGeometry(groupSize: 0, bits: 16, mode: "dense")
    public static let denseFP32 = MatryoshkaQuantizationGeometry(groupSize: 0, bits: 32, mode: "dense")

    private static let supportedDenseBits: Set<Int> = [8, 16, 32]
    private static let supportedQuantBits: Set<Int> = [2, 3, 4, 5, 6, 8]
    private static let supportedQuantModes: Set<String> = ["affine", "mxfp4", "nvfp4"]

    public let groupSize: Int
    public let bits: Int
    public let mode: String

    enum CodingKeys: String, CodingKey {
        case groupSize = "group_size", bits, mode
    }

    public init(groupSize: Int = 0, bits: Int = 16, mode: String = "dense") {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
    }

    public static func affine(bits: Int = 4, groupSize: Int = 64) -> Self {
        MatryoshkaQuantizationGeometry(groupSize: groupSize, bits: bits, mode: "affine")
    }

    public var isQuantized: Bool { groupSize > 0 }

    public func validated() throws(BasaltError) -> Self {
        guard groupSize >= 0 else {
            throw .invalidRequestStructure(details: "Quantization groupSize must be non-negative, got \(groupSize).")
        }
        let normalized = mode.lowercased()
        if groupSize == 0 {
            guard normalized == "dense", Self.supportedDenseBits.contains(bits) else {
                throw .invalidRequestStructure(details: "Dense geometry requires mode 'dense' and bits in [8, 16, 32].")
            }
            return MatryoshkaQuantizationGeometry(groupSize: 0, bits: bits, mode: normalized)
        }
        guard Self.supportedQuantModes.contains(normalized), Self.supportedQuantBits.contains(bits) else {
            throw .invalidRequestStructure(details: "Unsupported quantization mode='\(mode)', bits=\(bits), groupSize=\(groupSize).")
        }
        if normalized == "mxfp4", !(bits == 4 && groupSize == 32) {
            throw .invalidRequestStructure(details: "mxfp4 quantization requires bits=4 and groupSize=32.")
        }
        if normalized == "nvfp4", !(bits == 4 && groupSize == 16) {
            throw .invalidRequestStructure(details: "nvfp4 quantization requires bits=4 and groupSize=16.")
        }
        guard !groupSize.multipliedReportingOverflow(by: bits).overflow else {
            throw .invalidRequestStructure(details: "Quantization groupSize * bits overflows Int.")
        }
        return MatryoshkaQuantizationGeometry(groupSize: groupSize, bits: bits, mode: normalized)
    }

    public func validateInputDimension(_ dimension: Int, label: String) throws(BasaltError) {
        try validated().validatePacking(dimension, label: label)
    }

    private func validatePacking(_ dimension: Int, label: String) throws(BasaltError) {
        guard dimension >= 1 else {
            throw .invalidRequestStructure(details: "\(label) must be positive, got \(dimension).")
        }
        guard isQuantized else { return }
        guard dimension % groupSize == 0 else {
            throw .invalidRequestStructure(details: "\(label) (\(dimension)) must be divisible by groupSize (\(groupSize)).")
        }
        let (bitWidth, overflow) = dimension.multipliedReportingOverflow(by: bits)
        guard !overflow, bitWidth % 32 == 0 else {
            throw .invalidRequestStructure(details: "\(label) (\(dimension)) with \(bits)-bit packing is not 32-bit aligned.")
        }
    }

    public func linearStorageBytes(outDim: Int, inDim: Int) throws(BasaltError) -> UInt64 {
        guard outDim >= 1, inDim >= 1 else {
            throw .invalidRequestStructure(details: "Linear dimensions must be positive, got [\(outDim), \(inDim)].")
        }
        let format = try validated()
        if !format.isQuantized {
            let elements = try MatryoshkaSliceMath.checkedMul(UInt64(outDim), UInt64(inDim))
            return try MatryoshkaSliceMath.checkedMul(elements, UInt64(bits / 8))
        }
        try format.validatePacking(inDim, label: "linear inDim")
        let packedCols = UInt64((inDim * bits) / 32)
        let weightBytes = try MatryoshkaSliceMath.checkedMul(
            try MatryoshkaSliceMath.checkedMul(UInt64(outDim), packedCols), 4
        )
        let groupEntries = try MatryoshkaSliceMath.checkedMul(UInt64(outDim), UInt64(inDim / groupSize))
        let metaBytes = try MatryoshkaSliceMath.checkedMul(groupEntries, format.mode == "affine" ? 4 : 1)
        return try MatryoshkaSliceMath.checkedAdd(weightBytes, metaBytes)
    }
}

public struct MatryoshkaModelGeometry: Codable, Equatable, Sendable {
    public var numHiddenLayers: Int = 8
    public var hiddenSize: Int = 512
    public var intermediateSize: Int = 1024
    public var numAttentionHeads: Int = 8
    public var numKeyValueHeads: Int = 4
    public var headDim: Int = 64
    public var vocabSize: Int = 32_000
    public var tieWordEmbeddings: Bool = false
    public var quantization: MatryoshkaQuantizationGeometry = .denseBF16

    enum CodingKeys: String, CodingKey {
        case numHiddenLayers = "num_hidden_layers"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case vocabSize = "vocab_size"
        case tieWordEmbeddings = "tie_word_embeddings"
        case quantization
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(configuration: MatFormerConfiguration, quantization: MatryoshkaQuantizationGeometry = .denseBF16) {
        self.numHiddenLayers = configuration.numHiddenLayers
        self.hiddenSize = configuration.hiddenSize
        self.intermediateSize = configuration.intermediateSize
        self.numAttentionHeads = configuration.numAttentionHeads
        self.numKeyValueHeads = configuration.numKeyValueHeads
        self.headDim = configuration.resolvedHeadDim
        self.vocabSize = configuration.vocabSize
        self.tieWordEmbeddings = configuration.tieWordEmbeddings
        self.quantization = quantization
    }

    public func validated() throws(BasaltError) -> Self {
        let tensorDimensions = 1 ... Int(Int32.max)
        guard (1 ... KVCacheGeometry.maxDimension).contains(numHiddenLayers),
              [hiddenSize, intermediateSize, vocabSize, headDim].allSatisfy(tensorDimensions.contains) else {
            throw .modelConfigurationInvalid(path: "matryoshka_geometry", reason: "Layer count or tensor dimensions out of range.")
        }
        guard numAttentionHeads >= 1, numKeyValueHeads >= 1, numAttentionHeads % numKeyValueHeads == 0 else {
            throw .modelConfigurationInvalid(
                path: "matryoshka_geometry",
                reason: "numAttentionHeads (\(numAttentionHeads)) must be divisible by numKeyValueHeads (\(numKeyValueHeads))."
            )
        }
        let (qWidth, qOv) = numAttentionHeads.multipliedReportingOverflow(by: headDim)
        guard !qOv, tensorDimensions.contains(qWidth) else {
            throw .modelConfigurationInvalid(path: "matryoshka_geometry", reason: "Attention width exceeds tensor dimensions.")
        }
        let checkedQuant = try quantization.validated()
        if checkedQuant.isQuantized {
            try checkedQuant.validateInputDimension(hiddenSize, label: "hiddenSize")
            try checkedQuant.validateInputDimension(intermediateSize, label: "intermediateSize")
            try checkedQuant.validateInputDimension(qWidth, label: "qWidth")
        }
        var copy = self
        copy.quantization = checkedQuant
        return copy
    }
}

public struct MatryoshkaSliceRequest: Codable, Equatable, Sendable {
    public var mlpWidthRatio: Double
    public var keptLayers: [Int]?
    public var kvHeadRatio: Double
    public var hiddenDimSlice: Int?
    public var attentionHeadRatio: Double?

    enum CodingKeys: String, CodingKey {
        case mlpWidthRatio = "mlp_width_ratio", keptLayers = "kept_layers"
        case kvHeadRatio = "kv_head_ratio", hiddenDimSlice = "hidden_dim_slice"
        case attentionHeadRatio = "attention_head_ratio"
    }

    public init(
        mlpWidthRatio: Double = 1.0,
        keptLayers: [Int]? = nil,
        kvHeadRatio: Double = 1.0,
        hiddenDimSlice: Int? = nil,
        attentionHeadRatio: Double? = nil
    ) {
        self.mlpWidthRatio = mlpWidthRatio
        self.keptLayers = keptLayers
        self.kvHeadRatio = kvHeadRatio
        self.hiddenDimSlice = hiddenDimSlice
        self.attentionHeadRatio = attentionHeadRatio
    }
}

public struct MatryoshkaSliceDimensions: Codable, Equatable, Sendable {
    public let keptLayers: [Int]
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let attentionHeads: Int
    public let keyValueHeads: Int

    enum CodingKeys: String, CodingKey {
        case keptLayers = "kept_layers", hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size", attentionHeads = "attention_heads"
        case keyValueHeads = "key_value_heads"
    }

    public init(keptLayers: [Int], hiddenSize: Int, intermediateSize: Int, attentionHeads: Int, keyValueHeads: Int) {
        self.keptLayers = keptLayers
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.attentionHeads = attentionHeads
        self.keyValueHeads = keyValueHeads
    }
}

public struct MatryoshkaSliceMetrics: Codable, Equatable, Sendable {
    public let fullParameterCount: UInt64
    public let slicedParameterCount: UInt64
    public let fullWeightBytes: UInt64
    public let slicedWeightBytes: UInt64
    public let projectedDecodeSpeedup: Double
    public let kvCacheReductionPercent: Double

    enum CodingKeys: String, CodingKey {
        case fullParameterCount = "full_parameter_count", slicedParameterCount = "sliced_parameter_count"
        case fullWeightBytes = "full_weight_bytes", slicedWeightBytes = "sliced_weight_bytes"
        case projectedDecodeSpeedup = "projected_decode_speedup", kvCacheReductionPercent = "kv_cache_reduction_percent"
    }

    public init(
        fullParameterCount: UInt64,
        slicedParameterCount: UInt64,
        fullWeightBytes: UInt64,
        slicedWeightBytes: UInt64,
        projectedDecodeSpeedup: Double,
        kvCacheReductionPercent: Double
    ) {
        self.fullParameterCount = fullParameterCount
        self.slicedParameterCount = slicedParameterCount
        self.fullWeightBytes = fullWeightBytes
        self.slicedWeightBytes = slicedWeightBytes
        self.projectedDecodeSpeedup = projectedDecodeSpeedup
        self.kvCacheReductionPercent = kvCacheReductionPercent
    }

    public var parameterReductionPercent: Double {
        guard fullParameterCount > 0, fullParameterCount >= slicedParameterCount else { return 0.0 }
        return Double(fullParameterCount - slicedParameterCount) / Double(fullParameterCount) * 100.0
    }

    public var memorySavingsBytes: UInt64 {
        fullWeightBytes >= slicedWeightBytes ? fullWeightBytes - slicedWeightBytes : 0
    }
}

public struct MatryoshkaSliceServePlan: Codable, Equatable, Sendable {
    public let geometry: MatryoshkaModelGeometry
    public let request: MatryoshkaSliceRequest
    public let dimensions: MatryoshkaSliceDimensions
    public let metrics: MatryoshkaSliceMetrics

    public init(
        geometry: MatryoshkaModelGeometry,
        request: MatryoshkaSliceRequest,
        dimensions: MatryoshkaSliceDimensions,
        metrics: MatryoshkaSliceMetrics
    ) {
        self.geometry = geometry
        self.request = request
        self.dimensions = dimensions
        self.metrics = metrics
    }

    public var keptLayers: [Int] { dimensions.keptLayers }
    public var slicedHiddenSize: Int { dimensions.hiddenSize }
    public var slicedIntermediateSize: Int { dimensions.intermediateSize }
    public var slicedAttentionHeads: Int { dimensions.attentionHeads }
    public var slicedKeyValueHeads: Int { dimensions.keyValueHeads }
    public var fullParameterCount: UInt64 { metrics.fullParameterCount }
    public var slicedParameterCount: UInt64 { metrics.slicedParameterCount }
    public var parameterReductionPercent: Double { metrics.parameterReductionPercent }
    public var fullWeightBytes: UInt64 { metrics.fullWeightBytes }
    public var slicedWeightBytes: UInt64 { metrics.slicedWeightBytes }
    public var memorySavingsBytes: UInt64 { metrics.memorySavingsBytes }
    public var kvCacheReductionPercent: Double { metrics.kvCacheReductionPercent }
    public var projectedDecodeSpeedup: Double { metrics.projectedDecodeSpeedup }
    public var isContiguousLayerPrefix: Bool { dimensions.keptLayers == Array(0 ..< dimensions.keptLayers.count) }

    public var sliceSpec: MatryoshkaSliceSpec {
        MatryoshkaSliceSpec(
            width: dimensions.hiddenSize,
            heads: dimensions.attentionHeads,
            kvHeads: dimensions.keyValueHeads,
            intermediateWidth: dimensions.intermediateSize,
            depth: dimensions.keptLayers.count
        )
    }
}

public struct MatryoshkaSliceServePolicy: Codable, Equatable, Sendable {
    public static let `default` = MatryoshkaSliceServePolicy()

    public var allowNonContiguousLayers: Bool
    public var minMLPWidthRatio: Double
    public var minKVHeadRatio: Double
    public var minKeptLayerRatio: Double

    enum CodingKeys: String, CodingKey {
        case allowNonContiguousLayers = "allow_non_contiguous_layers"
        case minMLPWidthRatio = "min_mlp_width_ratio"
        case minKVHeadRatio = "min_kv_head_ratio"
        case minKeptLayerRatio = "min_kept_layer_ratio"
    }

    public init(
        allowNonContiguousLayers: Bool = true,
        minMLPWidthRatio: Double = 0.0,
        minKVHeadRatio: Double = 0.0,
        minKeptLayerRatio: Double = 0.0
    ) {
        self.allowNonContiguousLayers = allowNonContiguousLayers
        self.minMLPWidthRatio = minMLPWidthRatio
        self.minKVHeadRatio = minKVHeadRatio
        self.minKeptLayerRatio = minKeptLayerRatio
    }

    public static func plan(
        request: MatryoshkaSliceRequest,
        against geometry: MatryoshkaModelGeometry
    ) throws(BasaltError) -> MatryoshkaSliceServePlan {
        try Self.default.evaluate(request: request, against: geometry)
    }

    public func validated() throws(BasaltError) -> Self {
        let floors = [("minMLPWidthRatio", minMLPWidthRatio), ("minKVHeadRatio", minKVHeadRatio), ("minKeptLayerRatio", minKeptLayerRatio)]
        for (label, value) in floors {
            guard value.isFinite, value >= 0.0, value <= 1.0 else {
                throw .invalidRequestStructure(details: "\(label) must be finite and in [0, 1], got \(value).")
            }
        }
        return self
    }

    public func evaluate(
        request: MatryoshkaSliceRequest,
        against geometry: MatryoshkaModelGeometry
    ) throws(BasaltError) -> MatryoshkaSliceServePlan {
        _ = try validated()
        let g = try geometry.validated()
        let keptLayers = try resolveKeptLayers(request.keptLayers, layerCount: g.numHiddenLayers)
        let slicedHidden = try resolveHiddenSize(request.hiddenDimSlice, geometry: g)
        let slicedMLP = try resolveScaledDimension(
            full: g.intermediateSize, ratio: request.mlpWidthRatio, minRatio: minMLPWidthRatio, label: "mlpWidthRatio"
        )
        try g.quantization.validateInputDimension(slicedMLP, label: "slicedIntermediateSize")
        let slicedKV = try resolveScaledDimension(
            full: g.numKeyValueHeads, ratio: request.kvHeadRatio, minRatio: minKVHeadRatio, label: "kvHeadRatio"
        )
        let slicedHeads = try resolveAttentionHeads(ratio: request.attentionHeadRatio, slicedKVHeads: slicedKV, geometry: g)
        let slicedDims = MatryoshkaSliceDimensions(
            keptLayers: keptLayers, hiddenSize: slicedHidden, intermediateSize: slicedMLP,
            attentionHeads: slicedHeads, keyValueHeads: slicedKV
        )
        let fullDims = MatryoshkaSliceDimensions(
            keptLayers: Array(0 ..< g.numHiddenLayers), hiddenSize: g.hiddenSize, intermediateSize: g.intermediateSize,
            attentionHeads: g.numAttentionHeads, keyValueHeads: g.numKeyValueHeads
        )
        let metrics = try MatryoshkaSliceMath.computeMetrics(geometry: g, full: fullDims, sliced: slicedDims)
        return MatryoshkaSliceServePlan(geometry: g, request: request, dimensions: slicedDims, metrics: metrics)
    }
}

private extension MatryoshkaSliceServePolicy {
    func resolveKeptLayers(_ requested: [Int]?, layerCount: Int) throws(BasaltError) -> [Int] {
        let resolved: [Int]
        if let requested {
            guard !requested.isEmpty else {
                throw .invalidRequestStructure(details: "keptLayers must be non-empty.")
            }
            var previous = -1
            for index in requested {
                guard index >= 0, index < layerCount else {
                    throw .invalidRequestStructure(details: "keptLayers index \(index) out of range 0..<\(layerCount).")
                }
                guard index > previous else {
                    throw .invalidRequestStructure(details: "keptLayers must be strictly ascending without duplicates.")
                }
                previous = index
            }
            resolved = requested
        } else {
            resolved = Array(0 ..< layerCount)
        }
        if !allowNonContiguousLayers, resolved != Array(0 ..< resolved.count) {
            throw .invalidRequestStructure(details: "Policy requires contiguous prefix keptLayers starting at 0.")
        }
        let ratio = Double(resolved.count) / Double(layerCount)
        guard ratio + 1e-12 >= minKeptLayerRatio else {
            throw .invalidRequestStructure(details: "Kept layer ratio \(ratio) is below policy floor \(minKeptLayerRatio).")
        }
        return resolved
    }

    func resolveHiddenSize(_ requested: Int?, geometry: MatryoshkaModelGeometry) throws(BasaltError) -> Int {
        guard let requested else { return geometry.hiddenSize }
        guard requested >= 1, requested <= geometry.hiddenSize else {
            throw .invalidRequestStructure(details: "hiddenDimSlice (\(requested)) must be in 1...\(geometry.hiddenSize).")
        }
        try geometry.quantization.validateInputDimension(requested, label: "hiddenDimSlice")
        return requested
    }

    func resolveScaledDimension(full: Int, ratio: Double, minRatio: Double, label: String) throws(BasaltError) -> Int {
        guard ratio.isFinite, ratio > 0.0, ratio <= 1.0 else {
            throw .invalidRequestStructure(details: "\(label) must be finite and in (0, 1], got \(ratio).")
        }
        guard ratio + 1e-12 >= minRatio else {
            throw .invalidRequestStructure(details: "\(label) (\(ratio)) is below policy floor \(minRatio).")
        }
        let raw = Double(full) * ratio
        let rounded = raw.rounded()
        guard raw.isFinite, abs(raw - rounded) <= 1e-9 else {
            throw .invalidRequestStructure(details: "\(label) (\(ratio)) does not produce an exact integer slice of \(full).")
        }
        guard let result = Int(exactly: rounded), result >= 1, result <= full else {
            throw .invalidRequestStructure(details: "\(label) produced out-of-range dimension \(rounded).")
        }
        return result
    }

    func resolveAttentionHeads(ratio: Double?, slicedKVHeads: Int, geometry: MatryoshkaModelGeometry) throws(BasaltError) -> Int {
        let heads: Int
        if let ratio {
            heads = try resolveScaledDimension(full: geometry.numAttentionHeads, ratio: ratio, minRatio: 0.0, label: "attentionHeadRatio")
        } else {
            heads = geometry.numAttentionHeads
        }
        guard heads >= slicedKVHeads, heads % slicedKVHeads == 0 else {
            throw .invalidRequestStructure(details: "Sliced attention heads (\(heads)) must be divisible by KV heads (\(slicedKVHeads)).")
        }
        let (qOut, ov) = heads.multipliedReportingOverflow(by: geometry.headDim)
        guard !ov else {
            throw .invalidRequestStructure(details: "Sliced attention output width overflows Int.")
        }
        try geometry.quantization.validateInputDimension(qOut, label: "slicedQWidth")
        return heads
    }
}

private enum MatryoshkaSliceMath {
    struct CostSummary {
        let totalParams: UInt64
        let totalBytes: UInt64
        let decodeStepBytes: UInt64
    }

    static func checkedMul(_ lhs: UInt64, _ rhs: UInt64) throws(BasaltError) -> UInt64 {
        let (product, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else {
            throw .invalidRequestStructure(details: "Matryoshka slice accounting overflow (\(lhs) * \(rhs)).")
        }
        return product
    }

    static func checkedAdd(_ lhs: UInt64, _ rhs: UInt64) throws(BasaltError) -> UInt64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else {
            throw .invalidRequestStructure(details: "Matryoshka slice accounting overflow (\(lhs) + \(rhs)).")
        }
        return sum
    }

    static func computeMetrics(
        geometry: MatryoshkaModelGeometry,
        full: MatryoshkaSliceDimensions,
        sliced: MatryoshkaSliceDimensions
    ) throws(BasaltError) -> MatryoshkaSliceMetrics {
        let fullCost = try computeCost(geometry: geometry, dims: full)
        let slicedCost = try computeCost(geometry: geometry, dims: sliced)
        let fullKV = try checkedMul(UInt64(full.keptLayers.count), UInt64(full.keyValueHeads))
        let slicedKV = try checkedMul(UInt64(sliced.keptLayers.count), UInt64(sliced.keyValueHeads))
        let kvReduction = fullKV > 0 && fullKV >= slicedKV ? Double(fullKV - slicedKV) / Double(fullKV) * 100.0 : 0.0
        let speedup = Double(fullCost.decodeStepBytes) / Double(max(UInt64(1), slicedCost.decodeStepBytes))
        return MatryoshkaSliceMetrics(
            fullParameterCount: fullCost.totalParams,
            slicedParameterCount: slicedCost.totalParams,
            fullWeightBytes: fullCost.totalBytes,
            slicedWeightBytes: slicedCost.totalBytes,
            projectedDecodeSpeedup: max(1.0, speedup),
            kvCacheReductionPercent: kvReduction
        )
    }

    private static func computeCost(geometry: MatryoshkaModelGeometry, dims: MatryoshkaSliceDimensions) throws(BasaltError) -> CostSummary {
        let layerParams = try computeLayerParams(geometry: geometry, dims: dims)
        let layerBytes = try computeLayerBytes(geometry: geometry, dims: dims)
        let layers = UInt64(dims.keptLayers.count)
        let allLayerParams = try checkedMul(layers, layerParams)
        let allLayerBytes = try checkedMul(layers, layerBytes)
        let embedParams = try checkedMul(UInt64(geometry.vocabSize), UInt64(dims.hiddenSize))
        let lmHeadParams: UInt64 = geometry.tieWordEmbeddings ? 0 : embedParams
        let totalParams = try checkedAdd(try checkedAdd(allLayerParams, embedParams), try checkedAdd(lmHeadParams, UInt64(dims.hiddenSize)))
        let normElemBytes: UInt64 = geometry.quantization.isQuantized ? 2 : UInt64(max(2, geometry.quantization.bits / 8))
        let finalNormBytes = try checkedMul(UInt64(dims.hiddenSize), normElemBytes)
        let embedBytes = try geometry.quantization.linearStorageBytes(outDim: geometry.vocabSize, inDim: dims.hiddenSize)
        let lmHeadBytes: UInt64 = geometry.tieWordEmbeddings ? 0 : embedBytes
        let totalBytes = try checkedAdd(try checkedAdd(allLayerBytes, embedBytes), try checkedAdd(lmHeadBytes, finalNormBytes))
        let decodeStepBytes = try checkedAdd(try checkedAdd(allLayerBytes, embedBytes), finalNormBytes)
        return CostSummary(totalParams: totalParams, totalBytes: totalBytes, decodeStepBytes: decodeStepBytes)
    }

    private static func computeLayerParams(geometry: MatryoshkaModelGeometry, dims: MatryoshkaSliceDimensions) throws(BasaltError) -> UInt64 {
        let qWidth = try checkedMul(UInt64(dims.attentionHeads), UInt64(geometry.headDim))
        let kvWidth = try checkedMul(UInt64(dims.keyValueHeads), UInt64(geometry.headDim))
        let attnParams = try checkedMul(2, try checkedMul(UInt64(dims.hiddenSize), try checkedAdd(qWidth, kvWidth)))
        let mlpParams = try checkedMul(3, try checkedMul(UInt64(dims.hiddenSize), UInt64(dims.intermediateSize)))
        let normParams = try checkedMul(2, UInt64(dims.hiddenSize))
        return try checkedAdd(try checkedAdd(attnParams, mlpParams), normParams)
    }

    private static func computeLayerBytes(geometry: MatryoshkaModelGeometry, dims: MatryoshkaSliceDimensions) throws(BasaltError) -> UInt64 {
        let q = geometry.quantization
        let qWidth = dims.attentionHeads * geometry.headDim
        let kvWidth = dims.keyValueHeads * geometry.headDim
        let qBytes = try q.linearStorageBytes(outDim: qWidth, inDim: dims.hiddenSize)
        let kvBytes = try checkedMul(2, try q.linearStorageBytes(outDim: kvWidth, inDim: dims.hiddenSize))
        let oBytes = try q.linearStorageBytes(outDim: dims.hiddenSize, inDim: qWidth)
        let gateUpBytes = try checkedMul(2, try q.linearStorageBytes(outDim: dims.intermediateSize, inDim: dims.hiddenSize))
        let downBytes = try q.linearStorageBytes(outDim: dims.hiddenSize, inDim: dims.intermediateSize)
        let normElemBytes: UInt64 = q.isQuantized ? 2 : UInt64(max(2, q.bits / 8))
        let normBytes = try checkedMul(2, try checkedMul(UInt64(dims.hiddenSize), normElemBytes))
        return try checkedAdd(try checkedAdd(try checkedAdd(qBytes, kvBytes), oBytes), try checkedAdd(try checkedAdd(gateUpBytes, downBytes), normBytes))
    }
}
