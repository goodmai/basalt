import BasaltCore
import Foundation
import MLX
import MLXNN

public enum MarlinManifoldProjection {
    private static let rmsChunkRows = 8192

    public static func referenceEmbeddingRMS(_ embeddings: MLXArray, eps: Float = 1e-12) -> MLXArray {
        let vocabSize = embeddings.dim(0)
        guard vocabSize > 0 else { return MLXArray(eps.squareRoot()) }
        if vocabSize <= rmsChunkRows * 2 {
            let e32 = embeddings.asType(.float32)
            let rowMeanSq = e32.square().mean(axis: -1)
            return MLX.sqrt(MLX.maximum(rowMeanSq, MLXArray(eps))).mean()
        }
        var total = MLXArray(Float(0))
        var start = 0
        while start < vocabSize {
            let end = min(start + rmsChunkRows, vocabSize)
            let slice = embeddings[start ..< end, 0...].asType(.float32)
            let rowRMS = MLX.sqrt(MLX.maximum(slice.square().mean(axis: -1), MLXArray(eps)))
            total = total + rowRMS.sum()
            start = end
        }
        return total / MLXArray(Float(vocabSize))
    }

    public static func referenceEmbeddingRMS(embedding: Embedding, eps: Float = 1e-12) -> MLXArray {
        let (vocabSize, hiddenDim) = embedding.shape
        guard vocabSize > 0 else { return MLXArray(eps.squareRoot()) }
        if !(embedding is QuantizedEmbedding),
           embedding.weight.ndim == 2,
           embedding.weight.dim(0) == vocabSize,
           embedding.weight.dim(1) == hiddenDim
        {
            return referenceEmbeddingRMS(embedding.weight, eps: eps)
        }
        var total = MLXArray(Float(0))
        var start = 0
        while start < vocabSize {
            let end = min(start + rmsChunkRows, vocabSize)
            let ids = MLX.arange(start, end, dtype: .int32)
            let rows = embedding(ids).asType(.float32)
            let rowRMS = MLX.sqrt(MLX.maximum(rows.square().mean(axis: -1), MLXArray(eps)))
            total = total + rowRMS.sum()
            start = end
        }
        return total / MLXArray(Float(vocabSize))
    }

    public static func softDecodeTopK(
        hidden: MLXArray,
        outputWeight: MLXArray,
        inputEmbeddings: MLXArray,
        options: MarlinSoftDecodeOptions = MarlinSoftDecodeOptions(),
        referenceRMS: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        let valid = try options.validated()
        guard hidden.ndim >= 1, outputWeight.ndim == 2, inputEmbeddings.ndim == 2 else {
            throw .invalidRequestStructure(details: "marlin softDecodeTopK expects hidden [..., D], outputWeight [V, D], inputEmbeddings [V, D]")
        }
        guard outputWeight.dim(0) == inputEmbeddings.dim(0),
              hidden.dim(-1) == outputWeight.dim(1)
        else {
            throw .invalidRequestStructure(details: "marlin softDecodeTopK dimension mismatch")
        }
        let logits = MLX.matmul(hidden.asType(.float32), outputWeight.asType(.float32).T)
        return try softDecodeTopK(
            logits: logits,
            inputEmbeddings: inputEmbeddings,
            targetDType: hidden.dtype,
            options: valid,
            referenceRMS: referenceRMS
        )
    }

    public static func softDecodeTopK(
        logits: MLXArray,
        inputEmbeddings: MLXArray,
        targetDType: DType? = nil,
        options: MarlinSoftDecodeOptions = MarlinSoftDecodeOptions(),
        referenceRMS: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        let valid = try options.validated()
        guard logits.ndim >= 1, inputEmbeddings.ndim == 2, logits.dim(-1) == inputEmbeddings.dim(0) else {
            throw .invalidRequestStructure(details: "marlin softDecodeTopK logits/embeddings shape mismatch")
        }
        let vocabSize = logits.dim(-1)
        let kEff = min(valid.topK, vocabSize)
        let logits32 = logits.asType(.float32)
        let z32: MLXArray
        if kEff >= vocabSize {
            let probs = softmax(logits32 / MLXArray(valid.temperature), axis: -1, precise: true)
            z32 = MLX.matmul(probs, inputEmbeddings.asType(.float32))
        } else {
            let topIndices = argPartition(-logits32, kth: kEff - 1, axis: -1)[.ellipsis, ..<kEff]
            let topLogits = takeAlong(logits32, topIndices, axis: -1)
            let probs = softmax(topLogits / MLXArray(valid.temperature), axis: -1, precise: true)
            let gathered = inputEmbeddings[topIndices.reshaped(-1).asType(.int32)].asType(.float32)
            let topEmb = gathered.reshaped(topIndices.shape + [inputEmbeddings.dim(1)])
            z32 = (probs.expandedDimensions(axis: -1) * topEmb).sum(axis: -2)
        }
        let outDType = targetDType ?? inputEmbeddings.dtype
        guard valid.matchEmbeddingRMS else { return z32.asType(outDType) }
        let ref = referenceRMS ?? valid.referenceRMS.map { MLXArray($0) } ?? referenceEmbeddingRMS(inputEmbeddings, eps: valid.eps)
        return applyRMSMatch(z32, referenceRMS: ref, eps: valid.eps, targetDType: outDType)
    }

    public static func softDecodeTopK(
        logits: MLXArray,
        embedding: Embedding,
        targetDType: DType,
        options: MarlinSoftDecodeOptions = MarlinSoftDecodeOptions(),
        referenceRMS: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        let valid = try options.validated()
        let (vocabSize, _) = embedding.shape
        guard logits.ndim >= 1, logits.dim(-1) == vocabSize else {
            throw .invalidRequestStructure(details: "marlin softDecodeTopK logits/embedding vocab mismatch")
        }
        let kEff = min(valid.topK, vocabSize)
        let logits32 = logits.asType(.float32)
        let z32: MLXArray
        if kEff >= vocabSize {
            let probs = softmax(logits32 / MLXArray(valid.temperature), axis: -1, precise: true)
            let embMatrix = embedding(MLX.arange(vocabSize, dtype: .int32)).asType(.float32)
            z32 = MLX.matmul(probs, embMatrix)
        } else {
            let topIndices = argPartition(-logits32, kth: kEff - 1, axis: -1)[.ellipsis, ..<kEff]
            let topLogits = takeAlong(logits32, topIndices, axis: -1)
            let probs = softmax(topLogits / MLXArray(valid.temperature), axis: -1, precise: true)
            let topEmb = embedding(topIndices.asType(.int32)).asType(.float32)
            z32 = (probs.expandedDimensions(axis: -1) * topEmb).sum(axis: -2)
        }
        guard valid.matchEmbeddingRMS else { return z32.asType(targetDType) }
        let ref = referenceRMS ?? valid.referenceRMS.map { MLXArray($0) } ?? referenceEmbeddingRMS(embedding: embedding, eps: valid.eps)
        return applyRMSMatch(z32, referenceRMS: ref, eps: valid.eps, targetDType: targetDType)
    }

    private static func applyRMSMatch(
        _ z32: MLXArray,
        referenceRMS: MLXArray,
        eps: Float,
        targetDType: DType
    ) -> MLXArray {
        let zMeanSq = z32.square().mean(axis: -1, keepDims: true)
        let zRMS = MLX.sqrt(MLX.maximum(zMeanSq, MLXArray(eps)))
        return (z32 * (referenceRMS.asType(.float32) / zRMS)).asType(targetDType)
    }
}

public enum MarlinVirtualPrefixMemory {
    public struct VirtualPrefixInjection {
        public let embeddings: MLXArray
        public let attentionMask: MLXArray?

        public init(embeddings: MLXArray, attentionMask: MLXArray?) {
            self.embeddings = embeddings
            self.attentionMask = attentionMask
        }
    }

    public static func injectVirtualPrefix(
        promptEmbeds: MLXArray,
        memorySlots: MLXArray,
        bosCount: Int = 1,
        attentionMask: MLXArray? = nil,
        leftPadding: Bool = false
    ) throws(BasaltError) -> VirtualPrefixInjection {
        guard promptEmbeds.ndim == 3, memorySlots.ndim == 3, bosCount >= 0 else {
            throw .invalidRequestStructure(details: "marlin injectVirtualPrefix expects 3D [B, T, D] and [B, M, D] with bosCount >= 0")
        }
        let batch = promptEmbeds.dim(0)
        let promptLen = promptEmbeds.dim(1)
        let hiddenDim = promptEmbeds.dim(2)
        let slotCount = memorySlots.dim(1)
        guard batch > 0, promptLen > 0, hiddenDim > 0, slotCount > 0,
              promptLen <= Int(Int32.max) - slotCount,
              memorySlots.dim(0) == batch, memorySlots.dim(2) == hiddenDim
        else {
            throw .invalidRequestStructure(details: "marlin injectVirtualPrefix batch or hidden dimension mismatch")
        }
        if let mask = attentionMask {
            guard mask.ndim == 2, mask.dim(0) == batch, mask.dim(1) == promptLen else {
                throw .invalidRequestStructure(details: "marlin injectVirtualPrefix attentionMask must have shape [B, T]")
            }
        }
        let slots = memorySlots.asType(promptEmbeds.dtype)
        if leftPadding, let mask = attentionMask {
            return injectLeftPadded(promptEmbeds: promptEmbeds, slots: slots, mask: mask, bosCount: bosCount)
        }
        let bos = min(bosCount, promptLen)
        var embedParts: [MLXArray] = []
        if bos > 0 { embedParts.append(promptEmbeds[0..., ..<bos, 0...]) }
        embedParts.append(slots)
        if bos < promptLen { embedParts.append(promptEmbeds[0..., bos..., 0...]) }
        let outEmbeds = concatenated(embedParts, axis: 1)
        let outMask = attentionMask.map { mask -> MLXArray in
            let slotMask = MLXArray.ones([batch, slotCount], dtype: mask.dtype)
            var maskParts: [MLXArray] = []
            if bos > 0 { maskParts.append(mask[0..., ..<bos]) }
            maskParts.append(slotMask)
            if bos < promptLen { maskParts.append(mask[0..., bos...]) }
            return concatenated(maskParts, axis: 1)
        }
        return VirtualPrefixInjection(embeddings: outEmbeds, attentionMask: outMask)
    }

    public static func overwriteRegisterSlots(
        currentPrefix: MLXArray,
        newSlots: MLXArray,
        bosCount: Int = 1,
        attentionMask: MLXArray? = nil,
        leftPadding: Bool = false
    ) throws(BasaltError) -> MLXArray {
        guard currentPrefix.ndim == 3, newSlots.ndim == 3, bosCount >= 0 else {
            throw .invalidRequestStructure(details: "marlin overwriteRegisterSlots expects 3D [B, L, D] and [B, M, D] with bosCount >= 0")
        }
        let batch = currentPrefix.dim(0)
        let prefixLen = currentPrefix.dim(1)
        let hiddenDim = currentPrefix.dim(2)
        let slotCount = newSlots.dim(1)
        guard batch > 0, prefixLen > 0, hiddenDim > 0, slotCount > 0,
              prefixLen <= Int(Int32.max), prefixLen >= slotCount,
              newSlots.dim(0) == batch, newSlots.dim(2) == hiddenDim
        else {
            throw .invalidRequestStructure(details: "marlin overwriteRegisterSlots shape mismatch")
        }
        let slots = newSlots.asType(currentPrefix.dtype)
        if let mask = attentionMask {
            guard mask.ndim == 2, mask.dim(0) == batch, mask.dim(1) == prefixLen else {
                throw .invalidRequestStructure(details: "marlin overwriteRegisterSlots attentionMask must have shape [B, L]")
            }
            if leftPadding {
                return overwriteLeftPadded(currentPrefix: currentPrefix, slots: slots, mask: mask, bosCount: bosCount)
            }
        }
        guard bosCount <= prefixLen - slotCount else {
            throw .invalidRequestStructure(
                details: "marlin overwriteRegisterSlots prefix length \(prefixLen) < bosCount \(bosCount) + slots \(slotCount)"
            )
        }
        var parts: [MLXArray] = []
        if bosCount > 0 { parts.append(currentPrefix[0..., ..<bosCount, 0...]) }
        parts.append(slots)
        if bosCount + slotCount < prefixLen { parts.append(currentPrefix[0..., (bosCount + slotCount)..., 0...]) }
        return parts.count == 1 ? slots : concatenated(parts, axis: 1)
    }

    private static func leftPaddedOffset(mask: MLXArray, bosCount: Int, limit: Int) -> MLXArray {
        let bos = min(bosCount, limit)
        let padding = (mask.asType(.int32).cumsum(axis: -1) .== Int32(0)).asType(.int32)
        let padLen = padding.sum(axis: -1).reshaped(mask.dim(0), 1)
        return MLX.minimum(padLen, Int32(limit - bos)) + Int32(bos)
    }

    private static func injectLeftPadded(
        promptEmbeds: MLXArray,
        slots: MLXArray,
        mask: MLXArray,
        bosCount: Int
    ) -> VirtualPrefixInjection {
        let promptLen = promptEmbeds.dim(1)
        let slotCount = slots.dim(1)
        let totalLen = promptLen + slotCount
        let insertAt = leftPaddedOffset(mask: mask, bosCount: bosCount, limit: promptLen)
        let pos = MLX.arange(totalLen, dtype: .int32).reshaped(1, totalLen)
        let isBefore = pos .< insertAt
        let isSlot = (pos .>= insertAt) .&& (pos .< (insertAt + Int32(slotCount)))
        let promptIdx = MLX.clip(MLX.where(isBefore, pos, pos - Int32(slotCount)), min: Int32(0), max: Int32(promptLen - 1))
        let slotIdx = MLX.clip(pos - insertAt, min: Int32(0), max: Int32(slotCount - 1))
        let gatheredPrompt = takeAlong(promptEmbeds, promptIdx.expandedDimensions(axis: -1), axis: 1)
        let gatheredSlot = takeAlong(slots, slotIdx.expandedDimensions(axis: -1), axis: 1)
        let outEmbeds = MLX.where(isSlot.expandedDimensions(axis: -1), gatheredSlot, gatheredPrompt)
        let gatheredMask = takeAlong(mask, promptIdx, axis: 1)
        let outMask = MLX.where(isSlot, MLXArray.ones([1, 1], dtype: mask.dtype), gatheredMask)
        return VirtualPrefixInjection(embeddings: outEmbeds, attentionMask: outMask)
    }

    private static func overwriteLeftPadded(
        currentPrefix: MLXArray,
        slots: MLXArray,
        mask: MLXArray,
        bosCount: Int
    ) -> MLXArray {
        let prefixLen = currentPrefix.dim(1)
        let slotCount = slots.dim(1)
        let slotStart = leftPaddedOffset(mask: mask, bosCount: bosCount, limit: prefixLen - slotCount)
        let pos = MLX.arange(prefixLen, dtype: .int32).reshaped(1, prefixLen)
        let isSlot = (pos .>= slotStart) .&& (pos .< (slotStart + Int32(slotCount)))
        let slotIdx = MLX.clip(pos - slotStart, min: Int32(0), max: Int32(slotCount - 1))
        let gatheredSlots = takeAlong(slots, slotIdx.expandedDimensions(axis: -1), axis: 1)
        return MLX.where(isSlot.expandedDimensions(axis: -1), gatheredSlots, currentPrefix)
    }
}
