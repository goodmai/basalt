import Foundation
import MLX

public enum UzuEmbeddingQuantMethod: Int, Sendable {
    case scaleBias = 0
    case scaleZeroPoint = 1
    case scaleSymmetric = 2
}

public struct UzuEmbeddingQuantSpec: Sendable {
    public let bits: Int
    public let signed: Bool
    public let groupSize: Int
    public let method: UzuEmbeddingQuantMethod

    public init(bits: Int, signed: Bool = false, groupSize: Int, method: UzuEmbeddingQuantMethod) {
        self.bits = bits
        self.signed = signed
        self.groupSize = groupSize
        self.method = method
    }
}

public enum UzuEmbeddingTable {
    case dense(weights: MLXArray)
    case quantized(
        weights: MLXArray,
        scales: MLXArray,
        biases: MLXArray? = nil,
        zeroPoints: MLXArray? = nil,
        spec: UzuEmbeddingQuantSpec
    )
}

public struct UzuEmbeddingLookupConfig: Sendable {
    public let rowPositions: MLXArray?
    public let firstRow: Int
    public let zeroBeyondRows: Bool
    public let inputScale: Float
    public let hadamardSize: Int
    public let useMetal: Bool

    public init(
        rowPositions: MLXArray? = nil,
        firstRow: Int = 0,
        zeroBeyondRows: Bool = true,
        inputScale: Float = 1.0,
        hadamardSize: Int = 0,
        useMetal: Bool = true
    ) {
        self.rowPositions = rowPositions
        self.firstRow = firstRow
        self.zeroBeyondRows = zeroBeyondRows
        self.inputScale = inputScale
        self.hadamardSize = hadamardSize
        self.useMetal = useMetal
    }
}

public enum UzuPoolingMode: Int, Sendable {
    case mean = 0
    case last = 1
    case cls = 2
}

struct NormalizedLookupMeta {
    let vocabSize: Int
    let modelDim: Int
    let outDType: DType
    let tableKind: Int
    let quantBits: Int
    let quantSigned: Int
    let quantMethod: Int
    let groupSize: Int
    let values: MLXArray
    let scales: MLXArray
    let biases: MLXArray
    let zeroPoints: MLXArray
}

public enum UzuEmbeddingPoolingKernel {
    public static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    public static let supportedIndexDTypes: Set<DType> = [.int32, .uint32]

    private static let lookupKernel = MLXFast.metalKernel(
        name: "uzu_input_embedding_lookup",
        inputNames: [
            "token_ids", "row_positions", "values", "scales", "biases",
            "zero_points", "hadamard_factors", "params", "dims",
        ],
        outputNames: ["output"],
        source: UzuEmbeddingPoolingMSL.embeddingLookupSource,
        header: UzuEmbeddingPoolingMSL.header,
        ensureRowContiguous: true
    )

    private static let mapTokenIDsKernel = MLXFast.metalKernel(
        name: "uzu_map_token_ids",
        inputNames: ["ids", "mapping", "dims"],
        outputNames: ["output"],
        source: UzuEmbeddingPoolingMSL.mapTokenIDsSource,
        header: UzuEmbeddingPoolingMSL.header,
        ensureRowContiguous: true
    )

    private static let gatherVocabKernel = MLXFast.metalKernel(
        name: "uzu_gather_vocabulary_logits",
        inputNames: ["packed", "row_positions", "bias", "dims"],
        outputNames: ["output"],
        source: UzuEmbeddingPoolingMSL.gatherVocabSource,
        header: UzuEmbeddingPoolingMSL.header,
        ensureRowContiguous: true
    )

    private static let poolingKernel = MLXFast.metalKernel(
        name: "uzu_sequence_pooling",
        inputNames: ["input", "mask", "dims"],
        outputNames: ["output"],
        source: UzuEmbeddingPoolingMSL.poolingSource,
        header: UzuEmbeddingPoolingMSL.header,
        ensureRowContiguous: true
    )

    private static func validateLookupInputs(
        tokenIDs: MLXArray,
        table: UzuEmbeddingTable,
        hadamardFactors: MLXArray?,
        config: UzuEmbeddingLookupConfig
    ) -> NormalizedLookupMeta? {
        guard config.useMetal,
              Device.defaultDevice() == .gpu,
              tokenIDs.size > 0,
              supportedIndexDTypes.contains(tokenIDs.dtype),
              config.firstRow >= 0,
              let meta = validateLookupTable(table, outHint: nil)
        else { return nil }
        if let rp = config.rowPositions {
            guard rp.ndim == 1, supportedIndexDTypes.contains(rp.dtype), rp.size > 0 else { return nil }
        }
        if config.hadamardSize != 0 {
            guard [32, 64, 128].contains(config.hadamardSize),
                  meta.modelDim.isMultiple(of: config.hadamardSize),
                  let hf = hadamardFactors, hf.ndim == 1, hf.dim(0) == meta.modelDim,
                  hf.dtype == .int32 || supportedDTypes.contains(hf.dtype)
            else { return nil }
        }
        return meta
    }

    public static func lookupEmbedding(
        tokenIDs: MLXArray,
        table: UzuEmbeddingTable,
        hadamardFactors: MLXArray? = nil,
        config: UzuEmbeddingLookupConfig = UzuEmbeddingLookupConfig()
    ) -> MLXArray {
        guard let meta = validateLookupInputs(
            tokenIDs: tokenIDs, table: table, hadamardFactors: hadamardFactors, config: config
        ) else {
            return referenceLookupEmbedding(tokenIDs: tokenIDs, table: table, hadamardFactors: hadamardFactors, config: config)
        }
        let batch = tokenIDs.size
        let params = MLXArray([config.inputScale, 0, 0, 0, 0, 0, 0, 0])
        let dims = MLXArray([
            Int32(batch), Int32(meta.vocabSize), Int32(config.firstRow),
            Int32(config.rowPositions?.dim(0) ?? 0), Int32(meta.modelDim), Int32(meta.groupSize), 0, 0,
        ])
        let dummyRP = MLXArray([Int32(0)])
        let dummyHF = MLXArray([Int32(0)])
        let workCols = config.hadamardSize != 0 ? (meta.modelDim / 4) : meta.modelDim
        let tgX = config.hadamardSize != 0
            ? min(256, max(32, ((workCols + 31) / 32) * 32))
            : min(256, max(1, workCols))
        let gridX = ((workCols + tgX - 1) / tgX) * tgX
        let out = lookupKernel(
            [
                tokenIDs.reshaped(batch),
                config.rowPositions ?? dummyRP,
                meta.values, meta.scales, meta.biases, meta.zeroPoints,
                hadamardFactors ?? dummyHF, params, dims,
            ],
            template: [
                ("T", meta.outDType),
                ("TABLE_KIND", meta.tableKind),
                ("QUANT_BITS", meta.quantBits),
                ("QUANT_SIGNED", meta.quantSigned),
                ("QUANT_METHOD", meta.quantMethod),
                ("HADAMARD_SIZE", config.hadamardSize),
                ("HAS_ROW_POSITIONS", config.rowPositions != nil),
                ("ZERO_BEYOND_ROWS", config.zeroBeyondRows),
            ],
            grid: (gridX, batch, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[batch, meta.modelDim]],
            outputDTypes: [meta.outDType]
        )[0]
        return out.reshaped(tokenIDs.shape + [meta.modelDim])
    }
}

extension UzuEmbeddingPoolingKernel {
    public static func mapTokenIDs(
        _ ids: MLXArray,
        mapping: MLXArray,
        vocabSize: Int? = nil,
        useMetal: Bool = true
    ) -> MLXArray {
        let effectiveVocab = vocabSize ?? (mapping.ndim == 1 ? mapping.dim(0) : 0)
        guard useMetal,
              Device.defaultDevice() == .gpu,
              ids.size > 0,
              mapping.ndim == 1, mapping.dim(0) >= effectiveVocab,
              effectiveVocab > 0,
              supportedIndexDTypes.contains(ids.dtype),
              supportedIndexDTypes.contains(mapping.dtype)
        else {
            return referenceMapTokenIDs(ids, mapping: mapping, vocabSize: effectiveVocab)
        }
        let count = ids.size
        let tgX = min(256, max(1, count))
        let gridX = ((count + tgX - 1) / tgX) * tgX
        let dims = MLXArray([Int32(count), Int32(effectiveVocab), 0, 0, 0, 0, 0, 0])
        let out = mapTokenIDsKernel(
            [ids.reshaped(count), mapping, dims],
            template: [("TOUT", mapping.dtype)],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[count]],
            outputDTypes: [mapping.dtype]
        )[0]
        return out.reshaped(ids.shape)
    }

    public static func gatherVocabularyLogits(
        packed: MLXArray,
        rowPositions: MLXArray,
        bias: MLXArray? = nil,
        biasIndexedByVocab: Bool? = nil,
        useMetal: Bool = true
    ) -> MLXArray {
        guard useMetal,
              Device.defaultDevice() == .gpu,
              packed.ndim >= 1, packed.size > 0,
              rowPositions.ndim == 1, rowPositions.dim(0) > 0,
              supportedDTypes.contains(packed.dtype),
              supportedIndexDTypes.contains(rowPositions.dtype)
        else {
            return referenceGatherVocabularyLogits(
                packed: packed, rowPositions: rowPositions, bias: bias, biasIndexedByVocab: biasIndexedByVocab
            )
        }
        let vocabSize = packed.dim(-1)
        let columns = rowPositions.dim(0)
        let batch = packed.size / vocabSize
        let byVocab = biasIndexedByVocab ?? (bias.map { $0.dim(0) != columns && $0.dim(0) == vocabSize } ?? false)
        if let bias {
            let expectedLen = byVocab ? vocabSize : columns
            guard bias.ndim == 1, bias.dim(0) == expectedLen, supportedDTypes.contains(bias.dtype) else {
                return referenceGatherVocabularyLogits(
                    packed: packed, rowPositions: rowPositions, bias: bias, biasIndexedByVocab: biasIndexedByVocab
                )
            }
        }
        let dummyBias = MLXArray.zeros([1], dtype: packed.dtype)
        let dims = MLXArray([Int32(vocabSize), Int32(columns), Int32(batch), 0, 0, 0, 0, 0])
        let tgX = min(256, max(1, columns))
        let gridX = ((columns + tgX - 1) / tgX) * tgX
        let out = gatherVocabKernel(
            [packed.reshaped(batch, vocabSize), rowPositions, bias ?? dummyBias, dims],
            template: [("T", packed.dtype), ("HAS_BIAS", bias != nil), ("BIAS_BY_VOCAB", byVocab)],
            grid: (gridX, batch, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[batch, columns]],
            outputDTypes: [packed.dtype]
        )[0]
        return out.reshaped(Array(packed.shape.dropLast()) + [columns])
    }

    public static func pool(
        _ input: MLXArray,
        mode: UzuPoolingMode,
        attentionMask: MLXArray? = nil,
        useMetal: Bool = true
    ) -> MLXArray {
        guard useMetal,
              Device.defaultDevice() == .gpu,
              input.ndim == 2 || input.ndim == 3,
              input.size > 0,
              supportedDTypes.contains(input.dtype)
        else {
            return referencePool(input, mode: mode, attentionMask: attentionMask)
        }
        let is2D = input.ndim == 2
        let x3D = is2D ? input.reshaped(1, input.dim(0), input.dim(1)) : input
        let batch = x3D.dim(0), seqLen = x3D.dim(1), hiddenDim = x3D.dim(2)
        guard batch > 0, seqLen > 0, hiddenDim > 0 else {
            return referencePool(input, mode: mode, attentionMask: attentionMask)
        }
        let mask2D: MLXArray?
        if let attentionMask {
            let candidate = is2D && attentionMask.ndim == 1 ? attentionMask.reshaped(1, attentionMask.dim(0)) : attentionMask
            guard candidate.ndim == 2, candidate.dim(0) == batch, candidate.dim(1) == seqLen else {
                return referencePool(input, mode: mode, attentionMask: attentionMask)
            }
            mask2D = candidate.dtype == .bool ? candidate.asType(.int32) : candidate
        } else {
            mask2D = nil
        }
        let dummyMask = MLXArray([Int32(1)])
        let dims = MLXArray([Int32(seqLen), Int32(hiddenDim), Int32(batch), 0, 0, 0, 0, 0])
        let tgX = min(256, max(1, hiddenDim))
        let gridX = ((hiddenDim + tgX - 1) / tgX) * tgX
        let out = poolingKernel(
            [x3D, mask2D ?? dummyMask, dims],
            template: [("T", input.dtype), ("POOL_MODE", mode.rawValue), ("HAS_MASK", mask2D != nil)],
            grid: (gridX, batch, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[batch, hiddenDim]],
            outputDTypes: [input.dtype]
        )[0]
        return is2D ? out.reshaped(hiddenDim) : out
    }
}
