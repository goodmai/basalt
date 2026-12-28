import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension PHOTONModel {
    var compressionRatio: Int {
        max(1, configuration.chunkFactors.reduce(1, *))
    }

    package func prefillVectorizedHierGen(
        text: LMInput.Text,
        total: Int,
        levelCaches: [PHOTONLevelCache],
        state: LMOutput.State?,
        prefill: PrefillParameters,
        releaseLowerEncoders: Bool = true
    ) throws -> PrepareResult {
        let topSpan = compressionRatio
        let levelCount = configuration.levels
        let alignedTop = ((total - 1) / topSpan) * topSpan
        let macroTarget = min(4096, max(topSpan, prefill.resolvedStepSize() * 4))
        let macroSpan = max(topSpan, (macroTarget / topSpan) * topSpan)
        let batchSize = text.tokens.ndim == 1 ? 1 : text.tokens.dim(0)
        if alignedTop > 0 {
            try runVectorizedMacroChunks(
                text: text,
                total: total,
                alignedTop: alignedTop,
                macroSpan: macroSpan,
                levelCaches: levelCaches,
                prefill: prefill
            )
            _ = runDownwardCascade(
                topCompleted: levelCount,
                topLevel: levelCount,
                batchSize: batchSize,
                caches: levelCaches,
                mode: .hierGen
            )
            for levelCache in levelCaches {
                levelCache.offset = alignedTop
            }
        }
        let tailSlice = slicedBatchTokens(text.tokens, range: alignedTop ..< total)
        let tailLogits = forwardStreaming(tailSlice, caches: levelCaches, mode: .hierGen)
        let lastLogits = tailLogits.dim(1) > 0 ? tailLogits[0..., (tailLogits.dim(1) - 1)..., 0...] : tailLogits
        if releaseLowerEncoders {
            releaseLowerEncoderCaches(in: levelCaches)
        }
        eval(levelCaches)
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: lastLogits, state: state))
    }

    private func runVectorizedMacroChunks(
        text: LMInput.Text,
        total: Int,
        alignedTop: Int,
        macroSpan: Int,
        levelCaches: [PHOTONLevelCache],
        prefill: PrefillParameters
    ) throws {
        var cursor = 0
        while cursor < alignedTop {
            try Task.checkCancellation()
            let end = min(alignedTop, cursor + macroSpan)
            let tokens = slicedBatchTokens(text.tokens, range: cursor ..< end)
            encodeMacroSpan(tokens, levelCaches: levelCaches)
            asyncEval(levelCaches)
            cursor = end
            prefill.progress?(end, total)
        }
        eval(levelCaches)
    }

    func forwardParallelUncached(_ tokens: MLXArray) -> MLXArray {
        let dtype = embedDType
        let encOutputs = encodeHierarchyLevels(tokens)
        let topIdx = configuration.levels - 1
        let batchSize = tokens.dim(0)
        let hidden = configuration.hiddenDim
        let startTop = broadcast(levels[topIdx].startLatent.asType(dtype), to: [batchSize, 1, hidden])
        var condLatents = concatenated([startTop, encOutputs[topIdx]], axis: 1)
        for lvl in stride(from: topIdx, through: 0, by: -1) {
            let targets = lvl > 0 ? encOutputs[lvl - 1] : scaledEmbeddings(decoderEmbedTokens(tokens))
            let stepOut = decodeHierarchyStep(
                levelIndex: lvl,
                condLatents: condLatents,
                targets: targets,
                dtype: dtype
            )
            if lvl == 0 {
                return projectLogits(applyingSparseCopy(stepOut, embeddings: targets, cache: nil))
            }
            let childStart = broadcast(levels[lvl - 1].startLatent.asType(dtype), to: [batchSize, 1, hidden])
            condLatents = concatenated([childStart, stepOut], axis: 1)
        }
        return projectLogits(condLatents)
    }

    private func encodeMacroSpan(_ tokens: MLXArray, levelCaches: [PHOTONLevelCache]) {
        if let sparseCopyBypass {
            let embeddings = scaledEmbeddings(decoderEmbedTokens(tokens))
            levelCaches[0].sparseCopyHistory = sparseCopyBypass.appending(embeddings, to: levelCaches[0].sparseCopyHistory)
        }
        var current = scaledEmbeddings(encoderEmbedTokens(tokens))
        for lvl in 0 ..< configuration.levels {
            let needBOS = levelCaches[lvl].encoderKVPositions == 0
            current = encodeSingleLevel(
                levels[lvl],
                chunkFactor: configuration.chunkFactors[lvl],
                input: current,
                caches: levelCaches[lvl].encoderCaches(),
                prependBOS: needBOS
            )
            let count = current.dim(1)
            levelCaches[lvl].lastEncoderOutput = current[0..., (count - 1) ..< count, 0...]
        }
    }
}

extension PHOTONModel {
    private func encodeHierarchyLevels(_ tokens: MLXArray) -> [MLXArray] {
        var current = scaledEmbeddings(encoderEmbedTokens(tokens))
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(configuration.levels)
        for lvl in 0 ..< configuration.levels {
            current = encodeSingleLevel(
                levels[lvl],
                chunkFactor: configuration.chunkFactors[lvl],
                input: current,
                caches: nil,
                prependBOS: true
            )
            outputs.append(current)
        }
        return outputs
    }

    private func encodeSingleLevel(
        _ level: PHOTONHierarchyLevel,
        chunkFactor _: Int,
        input: MLXArray,
        caches: [KVCache]?,
        prependBOS: Bool
    ) -> MLXArray {
        let batchSize = input.dim(0)
        let chunked = level.chunker(input)
        if prependBOS, let bos = level.bosLatent {
            let bosTensor = broadcast(bos.asType(embedDType), to: [batchSize, 1, configuration.hiddenDim])
            let encOut = level.encoder(concatenated([bosTensor, chunked], axis: 1), caches: caches)
            return encOut[0..., 1..., 0...]
        }
        return level.encoder(chunked, caches: caches)
    }

    private func decodeHierarchyStep(
        levelIndex: Int,
        condLatents: MLXArray,
        targets: MLXArray,
        dtype: DType
    ) -> MLXArray {
        let chunkFactor = configuration.chunkFactors[levelIndex]
        let condLen = configuration.conditioningLengths[levelIndex]
        let hidden = configuration.hiddenDim
        let batchSize = targets.dim(0)
        let nChunks = targets.dim(1) / chunkFactor
        let uAll = levels[levelIndex].converter(condLatents).reshaped(batchSize * (nChunks + 1), condLen, hidden)
        guard chunkFactor > 1 else {
            let decOut = levels[levelIndex].decoder(uAll, caches: nil).reshaped(batchSize, nChunks + 1, condLen, hidden)
            return decOut[0..., 1..., (condLen - 1) ..< condLen, 0...].reshaped(batchSize, nChunks, hidden)
        }
        let prefix = targets.reshaped(batchSize, nChunks, chunkFactor, hidden)[0..., 0..., ..<(chunkFactor - 1), 0...]
        let pad = MLXArray.zeros([batchSize, 1, chunkFactor - 1, hidden], dtype: dtype)
        let padded = concatenated([prefix, pad], axis: 1).reshaped(batchSize * (nChunks + 1), chunkFactor - 1, hidden)
        let decIn = concatenated([uAll, padded], axis: 1)
        let decOut = levels[levelIndex].decoder(decIn, caches: nil)
            .reshaped(batchSize, nChunks + 1, condLen + chunkFactor - 1, hidden)
        let intra = decOut[0..., 0 ..< nChunks, condLen ..< (condLen + chunkFactor - 1), 0...]
        let nextBound = decOut[0..., 1 ..< (nChunks + 1), (condLen - 1) ..< condLen, 0...]
        return concatenated([intra, nextBound], axis: 2).reshaped(batchSize, nChunks * chunkFactor, hidden)
    }
}
