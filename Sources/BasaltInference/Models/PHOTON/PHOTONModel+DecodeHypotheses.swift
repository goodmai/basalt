import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class PHOTONDecodeBoostRuntime {
    package let options: PHOTONDecodeBoostOptions
    package let shortlist: DraftShortlistVocabulary?
    package let trunkLayersReplaced: Int
    package let trunkBytesBefore: Int64
    package let trunkBytesAfter: Int64

    package private(set) var shortlistRequestsTotal = 0
    package private(set) var shortlistFallbackRequests = 0
    package private(set) var shortlistPromptOOVTokens = 0
    package private(set) var parallelChunksAttempted = 0
    package private(set) var parallelDraftedTokens = 0
    package private(set) var parallelAcceptedTokens = 0
    package private(set) var parallelVerifyPasses = 0

    package init(
        options: PHOTONDecodeBoostOptions,
        shortlist: DraftShortlistVocabulary?,
        trunkLayersReplaced: Int,
        trunkBytesBefore: Int64,
        trunkBytesAfter: Int64
    ) {
        self.options = options
        self.shortlist = shortlist
        self.trunkLayersReplaced = trunkLayersReplaced
        self.trunkBytesBefore = trunkBytesBefore
        self.trunkBytesAfter = trunkBytesAfter
    }

    package func prepareRequest(promptTokens: [Int], hasLogitProcessor: Bool) -> Bool {
        guard let shortlist, options.lmHeadShortlistSize != nil else { return false }
        shortlistRequestsTotal += 1
        if hasLogitProcessor || shortlist.isFullVocabulary {
            if hasLogitProcessor {
                shortlistFallbackRequests += 1
            }
            return !hasLogitProcessor && !shortlist.isFullVocabulary
        }
        let oov = shortlist.mask.missingTokenCount(in: promptTokens)
        shortlistPromptOOVTokens += oov
        let fits = promptTokens.isEmpty || shortlist.mask.coversPrompt(promptTokens)
        if !fits {
            shortlistFallbackRequests += 1
        }
        return fits
    }

    package func recordParallelChunk(drafted: Int, accepted: Int, verifyPasses: Int) {
        parallelChunksAttempted += 1
        parallelDraftedTokens += drafted
        parallelAcceptedTokens += accepted
        parallelVerifyPasses += verifyPasses
    }

    package func telemetrySnapshot() -> PHOTONDecodeBoostTelemetry {
        PHOTONDecodeBoostTelemetry(
            shortlist: .init(
                requestedSize: options.lmHeadShortlistSize,
                activeSize: shortlist?.shortlistVocabSize,
                requestsTotal: shortlistRequestsTotal,
                fallbackRequests: shortlistFallbackRequests,
                promptOOVTokens: shortlistPromptOOVTokens
            ),
            parallel: .init(
                mode: options.parallelL0,
                chunksAttempted: parallelChunksAttempted,
                draftedTokens: parallelDraftedTokens,
                acceptedTokens: parallelAcceptedTokens,
                verifyPasses: parallelVerifyPasses
            ),
            trunk: .init(
                mode: options.trunkQuant,
                layersReplaced: trunkLayersReplaced,
                bytesBefore: trunkBytesBefore,
                bytesAfter: trunkBytesAfter
            )
        )
    }
}

extension PHOTONModel {
    private static let boostLogger = BasaltLogger(module: "PHOTONDecodeBoost")

    package func installDecodeBoost(
        _ rawOptions: PHOTONDecodeBoostOptions,
        tokenizer: (any MLXLMCommon.Tokenizer)? = nil,
        modelDirectory: URL? = nil
    ) throws(BasaltError) {
        let options = try rawOptions.validated()
        guard options.isActive else {
            decodeBoostRuntime = nil
            return
        }
        var shortlist: DraftShortlistVocabulary?
        if let requestedSize = options.lmHeadShortlistSize {
            let prefixRows = min(requestedSize, vocabularySize)
            let mask: [Bool]
            if let tokenizer {
                mask = try DraftShortlistBuilder.buildPrefixKeepMask(
                    vocabSize: vocabularySize,
                    prefixRows: prefixRows,
                    tokenizer: tokenizer,
                    modelDirectory: modelDirectory
                )
            } else {
                mask = try DraftShortlistBuilder.buildPrefixKeepMask(
                    vocabSize: vocabularySize,
                    prefixRows: prefixRows
                )
            }
            if let head = lmHead {
                shortlist = try DraftShortlistVocabulary(head: head, keep: mask, sourcePath: "lm_head")
            } else {
                shortlist = try DraftShortlistVocabulary(
                    embedding: decoderEmbedTokens,
                    keep: mask,
                    sourcePath: "decoder_embed_tokens"
                )
            }
        }
        let trunk = options.trunkQuant == .lamqRTR2 ? quantizeTopLevelTrunkRTR2() : (0, Int64(0), Int64(0))
        let runtime = PHOTONDecodeBoostRuntime(
            options: options,
            shortlist: shortlist,
            trunkLayersReplaced: trunk.0,
            trunkBytesBefore: trunk.1,
            trunkBytesAfter: trunk.2
        )
        decodeBoostRuntime = runtime
        Self.boostLogger.info(
            "Installed PHOTON decode boost shortlist=\(shortlist?.shortlistVocabSize ?? 0)/\(vocabularySize) parallelL0=\(options.parallelL0.rawValue) trunkQuant=\(options.trunkQuant.rawValue) replaced=\(trunk.0)"
        )
    }

    package func projectBoostedLogits(_ hidden: MLXArray, useShortlist: Bool) -> MLXArray {
        guard useShortlist, let shortlist = decodeBoostRuntime?.shortlist else {
            return projectLogits(hidden)
        }
        var logits = shortlist.shortlistLogits(hidden)
        if let cap = configuration.gemma4.finalLogitSoftcapping, cap > 0 {
            logits = tanh(logits / cap) * cap
        }
        return logits
    }

    package func forwardSingleStepHidden(
        token: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        forwardSingleStepHidden(
            tokenArray: MLXArray([Int32(token)]).reshaped(1, 1),
            caches: caches,
            mode: mode
        )
    }

    package func forwardSingleStepHidden(
        tokenArray: MLXArray,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        ensureInitialized(caches: caches, batchSize: 1, dtype: embedDType)
        let span = tokenArray.reshaped(1, 1)
        let engramFeatures = lookupOneXEngram(for: span, cache0: caches[0])
        let previousOffset = caches[0].offset
        let buffered = previousOffset % configuration.chunkFactors[0]
        if (buffered + 1) < configuration.chunkFactors[0] {
            let decEmb = scaledEmbeddings(decoderEmbedTokens(span))
            let decOut = applyDecoderEngram(engramFeatures, to: levels[0].decoder(decEmb, caches: caches[0].decoderCaches()))
            if mode == .hierGen {
                caches[0].appendEncoderBuffer(applyEncoderEngram(engramFeatures, to: scaledEmbeddings(encoderEmbedTokens(span))))
            }
            advanceCacheOffsets(caches, by: 1)
            if engramBridge != nil {
                caches[0].appendProjectedHidden(decOut, previousOffset: previousOffset)
            }
            return decOut
        }
        if mode == .hierGen {
            caches[0].appendEncoderBuffer(applyEncoderEngram(engramFeatures, to: scaledEmbeddings(encoderEmbedTokens(span))))
        }
        let nextTotal = caches[0].offset + 1
        let transition = PHOTONChunkScheduleCore.stepTransition(configuration, processedTokenCount: nextTotal)
        let boundaryHidden = advanceHierarchyBoundary(
            topCompleted: transition.topCompletedLevel ?? 1,
            batchSize: 1,
            caches: caches,
            mode: mode
        )
        advanceCacheOffsets(caches, by: 1)
        let projected = applyDecoderEngramSuffix(engramFeatures, to: boundaryHidden)
        if engramBridge != nil {
            caches[0].setProjectedHiddenBoundary(projected)
        }
        return projected
    }
}

extension PHOTONModel {
    private func quantizeTopLevelTrunkRTR2() -> (Int, Int64, Int64) {
        guard let topLevel = levels.last else { return (0, 0, 0) }
        var replaced = 0
        var beforeTotal: Int64 = 0
        var afterTotal: Int64 = 0
        let encStats = quantizeTrunkSubtree(topLevel.encoder, seedBase: 0x5048_4F54)
        replaced += encStats.0
        beforeTotal += encStats.1
        afterTotal += encStats.2
        let decStats = quantizeTrunkSubtree(topLevel.decoder, seedBase: 0x4F4E_5254)
        replaced += decStats.0
        beforeTotal += decStats.1
        afterTotal += decStats.2
        if replaced > 0 {
            invalidateCompiledTraces()
        }
        return (replaced, beforeTotal, afterTotal)
    }

    private func quantizeTrunkSubtree(_ subtree: Module, seedBase: UInt64) -> (Int, Int64, Int64) {
        var updates: [(String, Module)] = []
        var beforeTotal: Int64 = 0
        var afterTotal: Int64 = 0
        let leaves = subtree.leafModules().flattened()
        for (idx, entry) in leaves.enumerated() {
            let (path, module) = entry
            let seed = seedBase ^ UInt64(idx &+ 1) &* 0x9E37_79B9_7F4A_7C15
            if let converted = convertTrunkLayerToRTR2(module, seed: seed) {
                updates.append((path, converted.layer))
                beforeTotal += converted.bytesBefore
                afterTotal += converted.bytesAfter
                eval(converted.layer.weight, converted.layer.scales, converted.layer.lut, converted.layer.signsIn)
                Memory.clearCache()
            }
        }
        if !updates.isEmpty {
            subtree.update(modules: ModuleChildren.unflattened(updates))
        }
        return (updates.count, beforeTotal, afterTotal)
    }

    private func convertTrunkLayerToRTR2(
        _ module: Module,
        seed: UInt64
    ) -> (layer: LAMQTrellisLinear, bytesBefore: Int64, bytesAfter: Int64)? {
        if let macaq = module as? MACaQQuantizedLinear {
            let (_, inFeatures) = macaq.shape
            guard SylvesterPaleyRHT.supports(inFeatures) else { return nil }
            let weight = macaq.unrotatedDenseWeight()
            let replaced = LAMQTrellisLinear.quantize(weight: weight, bias: macaq.bias, format: .rtr2, seed: seed)
            return (replaced, macaqLinearByteCount(macaq), trellisByteCount(replaced))
        }
        if let qLinear = module as? QuantizedLinear {
            let (_, inFeatures) = qLinear.shape
            guard SylvesterPaleyRHT.supports(inFeatures) else { return nil }
            let weight = MLX.dequantized(
                qLinear.weight, scales: qLinear.scales, biases: qLinear.biases,
                groupSize: qLinear.groupSize, bits: qLinear.bits, mode: qLinear.mode,
                globalScale: qLinear.globalScale, dtype: .float32
            )
            let replaced = LAMQTrellisLinear.quantize(weight: weight, bias: qLinear.bias, format: .rtr2, seed: seed)
            return (replaced, quantizedLinearByteCount(qLinear), trellisByteCount(replaced))
        }
        guard type(of: module) == Linear.self, let linear = module as? Linear else { return nil }
        guard linear.weight.ndim == 2, SylvesterPaleyRHT.supports(linear.weight.dim(1)) else { return nil }
        let replaced = LAMQTrellisLinear.quantize(linear, format: .rtr2, seed: seed)
        let bytesBefore = Int64(linear.weight.nbytes + (linear.bias?.nbytes ?? 0))
        return (replaced, bytesBefore, trellisByteCount(replaced))
    }

    private func macaqLinearByteCount(_ layer: MACaQQuantizedLinear) -> Int64 {
        quantizedLinearByteCount(layer)
            + Int64(layer.preScale.nbytes + (layer.rowScale?.nbytes ?? 0))
            + Int64((layer.levels?.nbytes ?? 0) + (layer.codebook?.nbytes ?? 0))
    }

    private func quantizedLinearByteCount(_ layer: QuantizedLinear) -> Int64 {
        Int64(
            layer.weight.nbytes
                + layer.scales.nbytes
                + (layer.biases?.nbytes ?? 0)
                + (layer.bias?.nbytes ?? 0)
                + (layer.globalScale?.nbytes ?? 0)
        )
    }

    private func trellisByteCount(_ layer: LAMQTrellisLinear) -> Int64 {
        Int64(
            layer.weight.nbytes
                + layer.scales.nbytes
                + layer.lut.nbytes
                + layer.signsIn.nbytes
                + (layer.signsOut?.nbytes ?? 0)
                + (layer.bias?.nbytes ?? 0)
        )
    }
}

extension PHOTONModel {
    package func decodeParallelL0ChunkDirect(
        token0: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode,
        useShortlist: Bool
    ) -> (emitted: [Int], nextPendingToken: Int) {
        ensureInitialized(caches: caches, batchSize: 1, dtype: embedDType)
        if engramBridge != nil {
            return decodeEngramLevel0Chunk(token0: token0, caches: caches, mode: mode, useShortlist: useShortlist)
        }
        let chunkSize = configuration.chunkFactors[0]
        let steps = chunkSize - 1
        let queries = parallelDraftQueries(token0: token0, count: steps, caches: caches)
        let decOut = levels[0].decoder(queries, caches: caches[0].decoderCaches())
        let predicted = sampleGreedyTokenIDs(hidden: decOut, useShortlist: useShortlist)
        if mode == .hierGen {
            appendTokensToLevel0Encoder([token0] + predicted, cache: caches[0])
        }
        let nextToken = completeChunkBoundary(chunkSize: chunkSize, caches: caches, mode: mode, useShortlist: useShortlist)
        decodeBoostRuntime?.recordParallelChunk(drafted: steps, accepted: steps, verifyPasses: 0)
        return (predicted, nextToken)
    }

    package func decodeParallelL0ChunkVerify(
        token0: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode,
        useShortlist: Bool
    ) -> (emitted: [Int], nextPendingToken: Int) {
        ensureInitialized(caches: caches, batchSize: 1, dtype: embedDType)
        if engramBridge != nil {
            return decodeEngramLevel0Chunk(token0: token0, caches: caches, mode: mode, useShortlist: useShortlist)
        }
        let chunkSize = configuration.chunkFactors[0]
        let steps = chunkSize - 1
        let savedKV = caches[0].decoderWindowPositions
        let draftQueries = parallelDraftQueries(token0: token0, count: steps, caches: caches)
        let draftHidden = levels[0].decoder(draftQueries, caches: caches[0].decoderCaches())
        let draftIDs = sampleGreedyTokenIDs(hidden: draftHidden, useShortlist: useShortlist)
        caches[0].trimDecoderKV(to: savedKV)
        let exactIDs: [Int]
        if steps == 1 {
            exactIDs = draftIDs
            let tok0Emb = scaledEmbeddings(decoderEmbedTokens(MLXArray([Int32(token0)]).reshaped(1, 1)))
            _ = levels[0].decoder(tok0Emb, caches: caches[0].decoderCaches())
        } else {
            let verifyInputIDs = [token0] + Array(draftIDs.prefix(steps - 1))
            let verifyEmb = scaledEmbeddings(decoderEmbedTokens(MLXArray(verifyInputIDs.map(Int32.init)).reshaped(1, steps)))
            let verifyHidden = levels[0].decoder(verifyEmb, caches: caches[0].decoderCaches())
            exactIDs = sampleGreedyTokenIDs(hidden: verifyHidden, useShortlist: useShortlist)
        }
        let accepted = matchedGreedyCount(drafts: draftIDs, targets: exactIDs)
        decodeBoostRuntime?.recordParallelChunk(drafted: steps, accepted: accepted, verifyPasses: steps == 1 ? 0 : 1)
        if accepted == steps {
            if mode == .hierGen {
                appendTokensToLevel0Encoder([token0] + exactIDs, cache: caches[0])
            }
            let nextToken = completeChunkBoundary(chunkSize: chunkSize, caches: caches, mode: mode, useShortlist: useShortlist)
            return (exactIDs, nextToken)
        }
        caches[0].trimDecoderKV(to: savedKV + accepted)
        if mode == .hierGen {
            let consumed = [token0] + Array(exactIDs.prefix(accepted - 1))
            appendTokensToLevel0Encoder(consumed, cache: caches[0])
        }
        advanceCacheOffsets(caches, by: accepted)
        return (Array(exactIDs.prefix(accepted - 1)), exactIDs[accepted - 1])
    }

    private func decodeEngramLevel0Chunk(
        token0: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode,
        useShortlist: Bool
    ) -> (emitted: [Int], nextPendingToken: Int) {
        let steps = max(0, configuration.chunkFactors[0] - 1)
        var emitted: [Int] = []
        emitted.reserveCapacity(steps)
        var current = token0
        for _ in 0 ..< steps {
            let hidden = forwardSingleStepHidden(token: current, caches: caches, mode: mode)
            let next = sampleGreedyTokenIDs(hidden: hidden, useShortlist: useShortlist)[0]
            emitted.append(next)
            current = next
        }
        let boundaryHidden = forwardSingleStepHidden(token: current, caches: caches, mode: mode)
        return (emitted, sampleGreedyTokenIDs(hidden: boundaryHidden, useShortlist: useShortlist)[0])
    }

    private func parallelDraftQueries(token0: Int, count: Int, caches: [PHOTONLevelCache]) -> MLXArray {
        let tok0 = scaledEmbeddings(decoderEmbedTokens(MLXArray([Int32(token0)]).reshaped(1, 1)))
        guard count > 1 else { return tok0 }
        let placeholder = caches[0].lastDecoderOutput ?? tok0
        let tail = broadcast(placeholder, to: [1, count - 1, configuration.hiddenDim]).asType(tok0.dtype)
        return concatenated([tok0, tail], axis: 1)
    }

    private func sampleGreedyTokenIDs(hidden: MLXArray, useShortlist: Bool) -> [Int] {
        let logits = projectBoostedLogits(hidden, useShortlist: useShortlist)
        let localIDs = MLX.argMax(logits, axis: -1)
        let globalIDs = (useShortlist ? decodeBoostRuntime?.shortlist?.mapShortlistIDsToGlobal(localIDs) : nil) ?? localIDs
        eval(globalIDs)
        return globalIDs.reshaped(-1).asArray(Int32.self).map(Int.init)
    }

    private func matchedGreedyCount(drafts: [Int], targets: [Int]) -> Int {
        var matched = 0
        let limit = min(drafts.count, targets.count) - 1
        while matched < limit && drafts[matched] == targets[matched] {
            matched += 1
        }
        return matched + 1
    }

    private func appendTokensToLevel0Encoder(_ tokens: [Int], cache: PHOTONLevelCache) {
        let arr = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
        cache.appendEncoderBuffer(scaledEmbeddings(encoderEmbedTokens(arr)))
    }

    private func completeChunkBoundary(
        chunkSize: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode,
        useShortlist: Bool
    ) -> Int {
        let nextTotal = caches[0].offset + chunkSize
        let transition = PHOTONChunkScheduleCore.stepTransition(configuration, processedTokenCount: nextTotal)
        let boundaryHidden = advanceHierarchyBoundary(
            topCompleted: transition.topCompletedLevel ?? 1,
            batchSize: 1,
            caches: caches,
            mode: mode
        )
        advanceCacheOffsets(caches, by: chunkSize)
        return sampleGreedyTokenIDs(hidden: boundaryHidden, useShortlist: useShortlist)[0]
    }
}
