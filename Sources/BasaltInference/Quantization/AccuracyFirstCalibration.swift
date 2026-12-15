import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct AccuracyFirstTokenMasks {
    public var attentionMask: MLXArray?
    public var isThink: MLXArray?
    public var isPostThink: MLXArray?
    public var isSpecialBoundary: MLXArray?
    public var isDigitOrCode: MLXArray?
    public var isResponse: MLXArray?

    public init(
        attentionMask: MLXArray? = nil,
        isThink: MLXArray? = nil,
        isPostThink: MLXArray? = nil,
        isSpecialBoundary: MLXArray? = nil,
        isDigitOrCode: MLXArray? = nil,
        isResponse: MLXArray? = nil
    ) {
        self.attentionMask = attentionMask
        self.isThink = isThink
        self.isPostThink = isPostThink
        self.isSpecialBoundary = isSpecialBoundary
        self.isDigitOrCode = isDigitOrCode
        self.isResponse = isResponse
    }
}

public struct AccuracyFirstTokenFeatures {
    public let entropy: MLXArray
    public let top1Prob: MLXArray
    public let margin12: MLXArray
    public let posFrac: MLXArray
    public let seqLenNorm: MLXArray
    public let isThink: MLXArray
    public let isPostThink: MLXArray
    public let isSpecialBoundary: MLXArray
    public let isDigitOrCode: MLXArray
    public let isResponse: MLXArray
    public let teacherNLL: MLXArray
    public let gradNorm: MLXArray

    public var allArrays: [MLXArray] {
        [
            entropy, top1Prob, margin12, posFrac, seqLenNorm,
            isThink, isPostThink, isSpecialBoundary, isDigitOrCode, isResponse, teacherNLL, gradNorm,
        ]
    }
}

public enum AccuracyFirstCalibration: Sendable {
    public static let defaultChunkSize = 128
    public static let defaultDigitOrCodeBoost: Float = 10.0

    public static func extractTokenFeatures(
        logits: MLXArray,
        masks: AccuracyFirstTokenMasks = AccuracyFirstTokenMasks(),
        chunkSize: Int = defaultChunkSize
    ) throws(BasaltError) -> AccuracyFirstTokenFeatures {
        guard logits.ndim >= 1 else {
            throw .invalidRequestStructure(details: "accuracy-first calibration: expected a vocabulary dimension")
        }
        let isSingle = logits.ndim == 1
        let work = isSingle ? logits.expandedDimensions(axis: 0) : logits
        let tokenShape = Array(work.shape.dropLast())
        let (width, vocab) = (work.dim(-2), work.dim(-1))
        let batchCount = tokenShape.dropLast().reduce(1, *)
        let maskFloat = (broadcastFeature(masks.attentionMask, shape: tokenShape, defaultValue: 1.0) .!= Float(0)).asType(.float32)
        let lengths = maximum(maskFloat.sum(axis: -1, keepDims: true), Float(1.0))
        let posFrac = maximum(cumsum(maskFloat, axis: -1) - Float(1.0), Float(0.0)) / maximum(lengths - Float(1.0), Float(1.0))
        let seqLenNorm = broadcast(lengths / Float(max(1, width)), to: tokenShape)
        let (entropy, top1Prob, margin12) = extractChunkedStats(
            work: work, tokenShape: tokenShape, batchCount: batchCount, width: width, vocab: vocab, chunkSize: max(1, chunkSize))
        let zeros = MLXArray.zeros(tokenShape, dtype: .float32)
        let features = AccuracyFirstTokenFeatures(
            entropy: entropy, top1Prob: top1Prob, margin12: margin12, posFrac: posFrac, seqLenNorm: seqLenNorm,
            isThink: broadcastFeature(masks.isThink, shape: tokenShape, defaultValue: 0.0),
            isPostThink: broadcastFeature(masks.isPostThink, shape: tokenShape, defaultValue: 0.0),
            isSpecialBoundary: broadcastFeature(masks.isSpecialBoundary, shape: tokenShape, defaultValue: 0.0),
            isDigitOrCode: broadcastFeature(masks.isDigitOrCode, shape: tokenShape, defaultValue: 0.0),
            isResponse: masks.isResponse.map { broadcastFeature($0, shape: tokenShape, defaultValue: 0.0) } ?? maskFloat,
            teacherNLL: zeros, gradNorm: zeros)
        return isSingle ? squeezeBatch(features) : features
    }

    public static func focusedContestTokenWeights(
        _ features: AccuracyFirstTokenFeatures,
        digitOrCodeBoost: Float = defaultDigitOrCodeBoost
    ) -> MLXArray {
        guard features.entropy.size > 0 else { return features.entropy.asType(.float32) }
        let margin = maximum(features.margin12.asType(.float32), Float(0.0))
        let entropy = maximum(features.entropy.asType(.float32), Float(0.0))
        let difficulty = Float(1.0) + Float(0.45) / maximum(Float(0.3) + margin, Float(0.3)) + Float(0.12) * entropy
        let phase = Float(1.0)
            + Float(0.4) * unitInterval(features.isThink)
            + Float(0.85) * unitInterval(features.isSpecialBoundary)
            + Float(0.14) * unitInterval(features.isPostThink)
        let precision = unitInterval(features.isDigitOrCode)
        let position = unitInterval(features.posFrac)
        let response = unitInterval(features.isResponse)
        let dependency = contestDependency(
            seqLenNorm: unitInterval(features.seqLenNorm), position: position,
            top1Prob: unitInterval(features.top1Prob), margin: margin)
        let continuity = Float(1.0)
            + Float(0.09) * precision / (Float(1.0) + margin)
            + Float(0.055) * response * position * position
            + dependency * (Float(0.28) + Float(0.12) * response + Float(0.08) * precision)
        let raw = difficulty * phase * continuity
        let sanitized = MLX.where(
            isNaN(raw), Float(1.0),
            MLX.where(raw .== Float.infinity, Float(8.0), MLX.where(raw .== -Float.infinity, Float(1.0), raw)))
        let baseWeights = clip(sanitized, min: Float(0.1), max: Float(12.0))
        let boost = max(Float(1.0), digitOrCodeBoost)
        let boosted = clip(baseWeights * (Float(1.0) + (boost - Float(1.0)) * precision), min: Float(0.1), max: Float(12.0) * boost)
        return boosted / maximum(boosted.mean(), Float(1e-8))
    }

    public static func calibrationWeights(
        logits: MLXArray,
        masks: AccuracyFirstTokenMasks = AccuracyFirstTokenMasks(),
        chunkSize: Int = defaultChunkSize,
        digitOrCodeBoost: Float = defaultDigitOrCodeBoost
    ) throws(BasaltError) -> MLXArray {
        let features = try extractTokenFeatures(logits: logits, masks: masks, chunkSize: chunkSize)
        return focusedContestTokenWeights(features, digitOrCodeBoost: digitOrCodeBoost)
    }

    public static func weightedKLLossArrays(
        _ model: any LanguageModel, inputs: MLXArray, ids: MLXArray, tLogp: MLXArray, weights: MLXArray
    ) -> MLXArray {
        let logits = model(LMInput.Text(tokens: inputs), cache: nil, state: nil).logits[0].asType(.float32)
        let lse = logSumExp(logits, axis: -1, keepDims: true)
        let sTop = takeAlong(logits, ids, axis: -1) - lse
        let pTop = exp(tLogp)
        let pTail = maximum(Float(0), Float(1) - pTop.sum(axis: -1))
        let qTail = maximum(Float(1e-7), Float(1) - exp(sTop).sum(axis: -1))
        let topKL = (pTop * (tLogp - sTop)).sum(axis: -1)
        let tailKL = MLX.where(pTail .> Float(1e-7), pTail * (MLX.log(maximum(pTail, Float(1e-7))) - MLX.log(qTail)), Float(0))
        let w = maximum(weights.asType(.float32), Float(0))
        return ((topKL + tailKL) * w).sum() / maximum(w.sum(), Float(1e-8))
    }

    public static func tokenMasks(
        tokenPieces: [[String]],
        attentionMask: [[Bool]]? = nil,
        responseMask: [[Bool]]? = nil
    ) -> AccuracyFirstTokenMasks {
        let batch = tokenPieces.count
        let seqLen = tokenPieces.map(\.count).max() ?? 0
        guard batch > 0, seqLen > 0 else { return AccuracyFirstTokenMasks() }
        var buffers = MaskBuffers(count: batch * seqLen)
        for (b, row) in tokenPieces.enumerated() {
            buffers.classifySequence(
                row: row, rowOffset: b * seqLen, seqLen: seqLen,
                attnRow: attentionMask?[b], respRow: responseMask?[b])
        }
        return buffers.toMasks(shape: [batch, seqLen])
    }
}

extension AccuracyFirstCalibration {
    private struct MaskBuffers {
        var attn: [Float]
        var think: [Float]
        var postThink: [Float]
        var boundary: [Float]
        var digitOrCode: [Float]
        var response: [Float]

        init(count: Int) {
            attn = [Float](repeating: 0, count: count)
            think = [Float](repeating: 0, count: count)
            postThink = [Float](repeating: 0, count: count)
            boundary = [Float](repeating: 0, count: count)
            digitOrCode = [Float](repeating: 0, count: count)
            response = [Float](repeating: 0, count: count)
        }

        mutating func classifySequence(
            row: [String], rowOffset: Int, seqLen: Int, attnRow: [Bool]?, respRow: [Bool]?
        ) {
            var state = (inThink: false, seenClose: false)
            for t in 0 ..< min(row.count, seqLen) {
                let idx = rowOffset + t
                let valid = attnRow.map { t < $0.count && $0[t] } ?? true
                attn[idx] = valid ? 1.0 : 0.0
                response[idx] = respRow.map { (t < $0.count && $0[t]) ? 1.0 : 0.0 } ?? attn[idx]
                if valid { classifyToken(piece: row[t], idx: idx, state: &state) }
            }
        }

        private mutating func classifyToken(piece: String, idx: Int, state: inout (inThink: Bool, seenClose: Bool)) {
            if piece == "<think>" || piece == "<|content_thinking|>" {
                state.inThink = true; boundary[idx] = 1.0; return
            }
            if piece == "</think>" || (state.inThink && piece == "<|end_message|>") {
                state.inThink = false; state.seenClose = true; boundary[idx] = 1.0; return
            }
            let special = isSpecialDelimiter(piece)
            if special {
                boundary[idx] = 1.0
                return
            }
            if state.inThink { think[idx] = 1.0 } else if state.seenClose { postThink[idx] = 1.0 }
            if containsDigitOrCodeToken(piece) { digitOrCode[idx] = 1.0 }
        }

        func toMasks(shape: [Int]) -> AccuracyFirstTokenMasks {
            AccuracyFirstTokenMasks(
                attentionMask: MLXArray(attn, shape), isThink: MLXArray(think, shape),
                isPostThink: MLXArray(postThink, shape), isSpecialBoundary: MLXArray(boundary, shape),
                isDigitOrCode: MLXArray(digitOrCode, shape), isResponse: MLXArray(response, shape))
        }
    }

    private static func isSpecialDelimiter(_ piece: String) -> Bool {
        (piece.hasPrefix("<|") && piece.hasSuffix("|>"))
            || piece == "<s>" || piece == "</s>" || piece == "<bos>" || piece == "<eos>"
            || piece == "<|im_start|>" || piece == "<|im_end|>"
    }

    private static func containsDigitOrCodeToken(_ piece: String) -> Bool {
        for scalar in piece.unicodeScalars {
            if (0x30 ... 0x39).contains(scalar.value) { return true }
            switch scalar {
            case "{", "}", "(", ")", "[", "]", ";", "=", "+", "-", "*", "/", "_", "\\", "`", "<", ">":
                return true
            default:
                continue
            }
        }
        return false
    }
}

extension AccuracyFirstCalibration {
    private static func extractChunkedStats(
        work: MLXArray, tokenShape: [Int], batchCount: Int, width: Int, vocab: Int, chunkSize: Int
    ) -> (entropy: MLXArray, top1: MLXArray, margin: MLXArray) {
        guard batchCount > 0, width > 0, vocab > 0 else {
            let empty = MLXArray.zeros(tokenShape, dtype: .float32)
            return (empty, empty, empty)
        }
        let flat = work.reshaped(batchCount, width, vocab)
        var entParts: [MLXArray] = []
        var top1Parts: [MLXArray] = []
        var marginParts: [MLXArray] = []
        for start in stride(from: 0, to: width, by: chunkSize) {
            let end = min(width, start + chunkSize)
            let stats = extractChunkStats(chunk: flat[0..., start ..< end, 0...], vocab: vocab)
            eval(stats.entropy, stats.top1, stats.margin)
            entParts.append(stats.entropy)
            top1Parts.append(stats.top1)
            marginParts.append(stats.margin)
        }
        let entropy = concatenated(entParts, axis: 1).reshaped(tokenShape)
        let top1 = concatenated(top1Parts, axis: 1).reshaped(tokenShape)
        let margin = concatenated(marginParts, axis: 1).reshaped(tokenShape)
        return (entropy, top1, margin)
    }

    private static func extractChunkStats(chunk: MLXArray, vocab: Int) -> (entropy: MLXArray, top1: MLXArray, margin: MLXArray) {
        let zRaw = chunk.asType(.float32)
        let negInf = MLXArray(-Float.infinity)
        let z = MLX.where(isNaN(zRaw), negInf, zRaw)
        let posInfMask = z .== Float.infinity
        let posInfCount = posInfMask.asType(.float32).sum(axis: -1, keepDims: true)
        let hasPosInf = posInfCount .> Float(0.0)
        let hasFiniteMax = isFinite(max(z, axis: -1, keepDims: true))
        let safeZ = MLX.where(hasPosInf .|| logicalNot(hasFiniteMax), MLXArray(Float(0.0)), z)
        let finiteLogp = safeZ - logSumExp(safeZ, axis: -1, keepDims: true)
        let posInfLogp = MLX.where(posInfMask, -MLX.log(maximum(posInfCount, Float(1.0))), negInf)
        let uniformLogp = MLXArray(-Float.log(Float(max(1, vocab))))
        let logp = MLX.where(hasPosInf, posInfLogp, MLX.where(hasFiniteMax, finiteLogp, uniformLogp))
        let p = exp(logp)
        let entropy = MLX.where(p .> Float(0.0), -(p * logp), MLXArray(Float(0.0))).sum(axis: -1)
        let top1 = max(p, axis: -1)
        let margin: MLXArray
        if vocab <= 1 {
            margin = MLXArray.full([z.dim(0), z.dim(1)], values: MLXArray(Float(40.0)))
        } else {
            let top2Idx = argPartition(-z, kth: 1, axis: -1)[0..., 0..., 0 ..< 2]
            let top2 = takeAlong(z, top2Idx, axis: -1)
            let rawMargin = maximum(top2[0..., 0..., 0], top2[0..., 0..., 1]) - minimum(top2[0..., 0..., 0], top2[0..., 0..., 1])
            margin = MLX.where(
                rawMargin .== Float.infinity, MLXArray(Float(40.0)),
                MLX.where(isFinite(rawMargin), maximum(rawMargin, Float(0.0)), MLXArray(Float(0.0))))
        }
        return (entropy, top1, margin)
    }

    private static func contestDependency(seqLenNorm: MLXArray, position: MLXArray, top1Prob: MLXArray, margin: MLXArray) -> MLXArray {
        let context = seqLenNorm * position
        let relative = exp(-minimum(margin, Float(40.0)))
        let runner = minimum(top1Prob * relative, Float(1.0) - top1Prob)
        let tail = maximum(Float(1.0) - top1Prob - runner, Float(0.0))
        let concentration = maximum(runner - tail, Float(0.0)) / (runner + tail + Float(1e-8))
        return context * context * (relative * concentration)
    }

    private static func broadcastFeature(_ value: MLXArray?, shape: [Int], defaultValue: Float) -> MLXArray {
        guard let value else { return MLXArray.full(shape, values: MLXArray(defaultValue)) }
        return broadcast(value.asType(.float32), to: shape)
    }

    private static func unitInterval(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        let cleaned = MLX.where(
            isNaN(xf), Float(0.0),
            MLX.where(xf .== Float.infinity, Float(1.0), MLX.where(xf .== -Float.infinity, Float(0.0), xf)))
        return clip(cleaned, min: Float(0.0), max: Float(1.0))
    }

    private static func squeezeBatch(_ f: AccuracyFirstTokenFeatures) -> AccuracyFirstTokenFeatures {
        AccuracyFirstTokenFeatures(
            entropy: f.entropy.squeezed(axis: 0), top1Prob: f.top1Prob.squeezed(axis: 0),
            margin12: f.margin12.squeezed(axis: 0), posFrac: f.posFrac.squeezed(axis: 0),
            seqLenNorm: f.seqLenNorm.squeezed(axis: 0), isThink: f.isThink.squeezed(axis: 0),
            isPostThink: f.isPostThink.squeezed(axis: 0), isSpecialBoundary: f.isSpecialBoundary.squeezed(axis: 0),
            isDigitOrCode: f.isDigitOrCode.squeezed(axis: 0), isResponse: f.isResponse.squeezed(axis: 0),
            teacherNLL: f.teacherNLL.squeezed(axis: 0), gradNorm: f.gradNorm.squeezed(axis: 0))
    }
}
