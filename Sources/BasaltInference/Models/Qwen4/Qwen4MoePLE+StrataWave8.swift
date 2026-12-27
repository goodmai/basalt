import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum Qwen4PLEConvAddKernel {
    private static let supportedTypes: Set<DType> = [.float32, .float16, .bfloat16]

    private static let mslHeader = """
        #include <metal_math>

        template <typename P>
        inline float q4ple_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }
        """

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_ple_conv_add_window",
        inputNames: ["prior", "conv_in", "w", "gated", "residual", "slot_ids"],
        outputNames: ["out", "next_state"],
        source: """
            const uint ch = uint(thread_position_in_grid.x);
            const uint row = uint(thread_position_in_grid.y);
            if (ch >= uint(C) || row >= uint(ROWS)) { return; }
            const ulong outIdx = ulong(row) * ulong(C) + ulong(ch);
            if (outIdx >= ulong(N)) { return; }
            const uint b = uint(PLE_ROWS) != 0u ? 0u : (row / uint(SEQ_T));
            const uint t = uint(PLE_ROWS) != 0u ? row : (row - b * uint(SEQ_T));
            const uint slot = uint(PLE_ROWS) != 0u ? uint(slot_ids[t]) : b;
            const ulong stateSlotBase = ulong(slot) * ulong(STATE_LEN);
            const ulong bInBase = ulong(b) * ulong(SEQ_T);
            float acc = 0.0f;
            for (int k = 0; k < KS; ++k) {
                float sample = 0.0f;
                if (uint(PLE_ROWS) != 0u) {
                    if (k == KS - 1) {
                        sample = q4ple_load_f(conv_in, ulong(t) * ulong(C) + ulong(ch));
                    } else if (HAS_PRIOR) {
                        const int histIdx = STATE_LEN - (KS - 1 - k) * DILATION;
                        if (histIdx >= 0 && histIdx < STATE_LEN) {
                            sample = q4ple_load_f(prior, (stateSlotBase + ulong(histIdx)) * ulong(C) + ulong(ch));
                        }
                    }
                } else {
                    const int p = int(t) - (KS - 1 - k) * DILATION;
                    if (p >= 0) {
                        sample = q4ple_load_f(conv_in, (bInBase + ulong(p)) * ulong(C) + ulong(ch));
                    } else if (HAS_PRIOR) {
                        const int histIdx = STATE_LEN + p;
                        if (histIdx >= 0 && histIdx < STATE_LEN) {
                            sample = q4ple_load_f(prior, (stateSlotBase + ulong(histIdx)) * ulong(C) + ulong(ch));
                        }
                    }
                }
                acc = fma(sample, q4ple_load_f(w, ulong(ch) * ulong(KS) + ulong(k)), acc);
            }
            const float conv = acc / (1.0f + exp(-acc));
            const float base = q4ple_load_f(gated, outIdx) + (HAS_RESIDUAL ? q4ple_load_f(residual, outIdx) : 0.0f);
            out[outIdx] = static_cast<T>(base + conv);
            if (uint(PLE_ROWS) == 0u && t + 1u == uint(SEQ_T)) {
                for (int s = 0; s < STATE_LEN; ++s) {
                    const int srcT = int(SEQ_T) - STATE_LEN + s;
                    float sv = 0.0f;
                    if (srcT >= 0) {
                        sv = q4ple_load_f(conv_in, (bInBase + ulong(srcT)) * ulong(C) + ulong(ch));
                    } else if (HAS_PRIOR) {
                        const int histIdx = STATE_LEN + srcT;
                        if (histIdx >= 0 && histIdx < STATE_LEN) {
                            sv = q4ple_load_f(prior, (stateSlotBase + ulong(histIdx)) * ulong(C) + ulong(ch));
                        }
                    }
                    next_state[(ulong(b) * ulong(STATE_LEN) + ulong(s)) * ulong(C) + ulong(ch)] = static_cast<T>(sv);
                }
            }
            """,
        header: mslHeader
    )

    package struct WindowRequest {
        let prior: MLXArray?
        let convIn: MLXArray
        let gated: MLXArray
        let weight: MLXArray
        let kernelSize: Int
        let dilation: Int

        init(prior: MLXArray?, convIn: MLXArray, gated: MLXArray, weight: MLXArray, kernelSize: Int, dilation: Int) {
            self.prior = prior
            self.convIn = convIn
            self.gated = gated
            self.weight = weight
            self.kernelSize = kernelSize
            self.dilation = dilation
        }
    }

    private struct WindowDims {
        let batch: Int
        let seqLen: Int
        let channels: Int
        let stateLen: Int
    }

    package static func pleConvSiluAddWindowGPU(
        _ req: WindowRequest,
        slotIds: MLXArray? = nil,
        residual: MLXArray? = nil
    ) -> (out: MLXArray, nextState: MLXArray)? {
        let convIn = req.convIn
        let gated = req.gated
        let weight = req.weight
        guard Device.defaultDevice() == .gpu,
              supportedTypes.contains(convIn.dtype),
              convIn.dtype == gated.dtype,
              supportedTypes.contains(weight.dtype),
              convIn.ndim == 3,
              gated.shape == convIn.shape,
              req.kernelSize >= 2,
              req.dilation >= 1,
              convIn.size > 0 else { return nil }
        let (batch, seqLen, channels) = (convIn.dim(0), convIn.dim(1), convIn.dim(2))
        let rows = batch * seqLen
        let stateLen = (req.kernelSize - 1) * req.dilation
        guard batch > 0, seqLen > 0, channels > 0,
              weight.shape == [channels, req.kernelSize, 1] else { return nil }
        let isPleRows = slotIds != nil
        if isPleRows {
            guard slotIds?.shape == [rows] else { return nil }
        } else if let prior = req.prior {
            guard prior.shape == [batch, stateLen, channels], prior.dtype == convIn.dtype else { return nil }
        }
        return launchWindowKernel(
            req, slotIds: slotIds, residual: residual,
            dims: WindowDims(batch: batch, seqLen: seqLen, channels: channels, stateLen: stateLen)
        )
    }

    private static func launchWindowKernel(
        _ req: WindowRequest,
        slotIds: MLXArray?,
        residual: MLXArray?,
        dims: WindowDims
    ) -> (out: MLXArray, nextState: MLXArray) {
        let (batch, seqLen, channels, stateLen) = (dims.batch, dims.seqLen, dims.channels, dims.stateLen)
        let isPleRows = slotIds != nil
        let priorIn = req.prior ?? MLXArray.zeros([1, 1, channels], dtype: req.convIn.dtype)
        let residualIn = residual ?? MLXArray.zeros([1, 1, channels], dtype: req.convIn.dtype)
        let slotsIn = slotIds ?? MLXArray.zeros([1], dtype: .int32)
        let rows = batch * seqLen
        let tgX = min(channels, 256)
        let gridX = ((channels + tgX - 1) / tgX) * tgX
        let nextStateShape = isPleRows ? [1, 1, channels] : [batch, stateLen, channels]
        let outs = kernel(
            [
                contiguous(priorIn.reshaped(-1, channels)),
                contiguous(req.convIn.reshaped(rows, channels)),
                contiguous(req.weight.reshaped(channels, req.kernelSize)),
                contiguous(req.gated.reshaped(rows, channels)),
                contiguous(residualIn.reshaped(-1, channels)),
                contiguous(slotsIn.asType(.int32).reshaped(-1)),
            ],
            template: [
                ("T", req.convIn.dtype),
                ("C", channels),
                ("SEQ_T", seqLen),
                ("ROWS", rows),
                ("KS", req.kernelSize),
                ("DILATION", req.dilation),
                ("STATE_LEN", stateLen),
                ("HAS_PRIOR", req.prior != nil),
                ("HAS_RESIDUAL", residual != nil),
                ("PLE_ROWS", isPleRows ? 1 : 0),
                ("N", rows * channels),
            ],
            grid: (gridX, rows, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, channels], nextStateShape],
            outputDTypes: [req.convIn.dtype, req.convIn.dtype],
            initValue: 0
        )
        return (outs[0].reshaped(batch, seqLen, channels), outs[1])
    }
}

package final class Qwen4PLEChunkPrefetchSlot {
    package var expectedTokens: [Int64] = []
    package var expectedPreviousHistory: [Int64] = []
    package var nextHistory: [Int64]? = nil
    package var inFlight: NGramRowInFlight? = nil

    func clear() {
        inFlight = nil
        expectedTokens = []
        expectedPreviousHistory = []
        nextHistory = nil
    }
}

extension Qwen4MoePLEEmbedding {
    private func normalizedHistory(_ history: [Int64]) -> [Int64] {
        if history.count < contextLen {
            return Array(repeating: eosTokenId, count: contextLen - history.count) + history
        }
        if history.count > contextLen {
            return Array(history.suffix(contextLen))
        }
        return history
    }

    package func hostGlobalRowIDs(
        forTokens tokens: [Int64],
        initialHistory: [Int64]
    ) -> (globalRows: [Int], nextHistory: [Int64]) {
        var hist = normalizedHistory(initialHistory)
        var rows: [Int] = []
        rows.reserveCapacity(tokens.count * totalHeads)
        for tok in tokens {
            let fullWindow = hist + [tok]
            rows.append(contentsOf: hostGlobalRowIDs(history: fullWindow, current: tok))
            hist.append(tok)
            if hist.count > contextLen {
                hist.removeFirst(hist.count - contextLen)
            }
        }
        return (rows, hist)
    }

    package func startNextChunkPrefetch(
        tokens: [Int64],
        previousHistory: [Int64]
    ) -> [Int64] {
        let normPrev = normalizedHistory(previousHistory)
        let (rows, nextHistory) = hostGlobalRowIDs(forTokens: tokens, initialHistory: normPrev)
        pendingChunkPrefetch.clear()
        guard let rowStore, !tokens.isEmpty,
              let flight = try? rowStore.startPrefetch(rows) else {
            return nextHistory
        }
        pendingChunkPrefetch.expectedTokens = tokens
        pendingChunkPrefetch.expectedPreviousHistory = normPrev
        pendingChunkPrefetch.nextHistory = nextHistory
        pendingChunkPrefetch.inFlight = flight
        return nextHistory
    }

    package func readEngramHostHistory(cache: KVCache?) -> [Int64] {
        if let gdn = cache as? Qwen4GDNCache,
           let host = gdn.engramHostHistory,
           host.count == contextLen,
           gdn[3] != nil
        {
            return host
        }
        if let engramCache = Qwen4MoePLEEmbedding.engramArraysCache(cache),
           let cached = engramCache[3],
           cached.size == contextLen
        {
            eval(cached)
            let decoded = cached.asType(.int64).asArray(Int64.self).map { $0 ^ eosTokenId }
            if let gdn = cache as? Qwen4GDNCache {
                gdn.engramHostHistory = decoded
            }
            return decoded
        }
        return [Int64](repeating: eosTokenId, count: contextLen)
    }

    package func writeEngramHostHistory(_ nextHistory: [Int64], cache: KVCache?) {
        let encoded = MLXArray(nextHistory.map { $0 ^ eosTokenId }, [1, contextLen])
        if let gdn = cache as? Qwen4GDNCache {
            gdn.setEngramSlot(encoded, hostHistory: nextHistory)
        } else if let engramCache = Qwen4MoePLEEmbedding.engramArraysCache(cache) {
            engramCache[3] = encoded
        }
    }

    package func beginForwardPrefetch(tokenIds: MLXArray, cache: KVCache?) -> Bool {
        guard let rowStore,
              tokenIds.ndim == 2,
              tokenIds.dim(0) == 1,
              tokenIds.dim(1) > 0
        else { return false }
        let flat = tokenIds.asType(.int64)
        eval(flat)
        let tokens = flat.asArray(Int64.self)
        guard !tokens.isEmpty else { return false }
        let prev = normalizedHistory(readEngramHostHistory(cache: cache))
        if pendingChunkPrefetch.inFlight != nil {
            if pendingChunkPrefetch.expectedTokens == tokens
                && pendingChunkPrefetch.expectedPreviousHistory == prev
            {
                return true
            }
            pendingChunkPrefetch.clear()
        }
        let (rows, nextHist) = hostGlobalRowIDs(forTokens: tokens, initialHistory: prev)
        guard let flight = try? rowStore.startPrefetch(rows) else { return false }
        pendingChunkPrefetch.expectedTokens = tokens
        pendingChunkPrefetch.expectedPreviousHistory = prev
        pendingChunkPrefetch.nextHistory = nextHist
        pendingChunkPrefetch.inFlight = flight
        return true
    }

    package func consumeMatchingChunkPrefetch(tokenIds: MLXArray, cache: KVCache?) -> MLXArray? {
        guard let flight = pendingChunkPrefetch.inFlight,
              let rowStore,
              !pendingChunkPrefetch.expectedTokens.isEmpty,
              tokenIds.ndim == 2,
              tokenIds.dim(0) == 1
        else {
            return nil
        }
        let flat = tokenIds.asType(.int64)
        eval(flat)
        let actual = flat.asArray(Int64.self)
        let livePrev = normalizedHistory(readEngramHostHistory(cache: cache))
        guard actual == pendingChunkPrefetch.expectedTokens,
              livePrev == pendingChunkPrefetch.expectedPreviousHistory
        else {
            pendingChunkPrefetch.clear()
            return nil
        }
        let precomputedNext = pendingChunkPrefetch.nextHistory
        pendingChunkPrefetch.clear()
        guard let gathered = try? rowStore.consumePrefetch(flight) else { return nil }
        if Qwen4MoePLEEmbedding.engramArraysCache(cache) != nil {
            let nextHist: [Int64]
            if let precomputedNext, precomputedNext.count == contextLen {
                nextHist = precomputedNext
            } else {
                nextHist = Array((livePrev + actual).suffix(contextLen))
            }
            writeEngramHostHistory(nextHist, cache: cache)
        }
        return gathered.reshaped(1, actual.count, pleEmbedDim)
    }
}

extension Qwen4MoePLEBlock {
    package func forwardWindow(
        _ hyperStates: MLXArray,
        tokenIds: MLXArray,
        cache: KVCache?,
        slotIds: MLXArray? = nil,
        residual: MLXArray? = nil
    ) -> (hidden: MLXArray, convInput: MLXArray) {
        let (gated, convIn) = computeGatedAndConvIn(hyperStates, tokenIds: tokenIds, cache: cache)
        let engramCache = Qwen4MoePLEEmbedding.engramArraysCache(cache)
        if !training, shortConvStateLen > 0, conv1d.bias == nil, conv1d.groups == hcCount * hiddenSize,
           let fused = Qwen4PLEConvAddKernel.pleConvSiluAddWindowGPU(
               .init(
                   prior: engramCache?[2],
                   convIn: convIn,
                   gated: gated,
                   weight: conv1d.weight,
                   kernelSize: conv1d.weight.dim(1),
                   dilation: conv1d.dilation
               ),
               slotIds: slotIds,
               residual: residual
           ) {
            if slotIds == nil, let engramCache {
                engramCache[2] = fused.nextState
            }
            return (fused.out, convIn)
        }
        let convOut = applyDilatedShortConv(convIn, cache: cache)
        let added = Qwen4FusedOps.addSiluGPU(gated, convOut) ?? (gated + silu(convOut))
        return (residual.map { $0 + added } ?? added, convIn)
    }
}
