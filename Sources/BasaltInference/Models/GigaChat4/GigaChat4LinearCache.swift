import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class GigaChat4LinearCache: KVCache {
    package static let maximumRewind = 16

    private struct Checkpoint {
        let convState: MLXArray?
        let recurrentState: MLXArray?
        let offset: Int
    }

    private var slots: [MLXArray?] = [nil, nil]
    private var checkpoints: [Checkpoint] = []
    package var offset: Int = 0
    package var maxSize: Int? { nil }

    package init() {}

    package var isTrimmable: Bool { checkpoints.count > 1 }

    package func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        (keys, values)
    }

    package func isTrimmable(after positions: Int) -> Bool {
        positions >= 0 && positions <= Self.maximumRewind
    }

    package subscript(_ index: Int) -> MLXArray? {
        get { slots[index] }
        set { slots[index] = newValue }
    }

    package func advance(_ steps: Int) {
        offset += steps
    }

    package func recordCheckpoint(convState: MLXArray?, recurrentState: MLXArray?, offset newOffset: Int) {
        if checkpoints.isEmpty {
            checkpoints.append(Checkpoint(convState: slots[0], recurrentState: slots[1], offset: newOffset - 1))
        }
        checkpoints.append(Checkpoint(convState: convState, recurrentState: recurrentState, offset: newOffset))
        let maxCount = Self.maximumRewind + 1
        if checkpoints.count > maxCount {
            checkpoints.removeFirst(checkpoints.count - maxCount)
        }
    }

    @discardableResult
    package func trim(_ n: Int) -> Int {
        guard n > 0, checkpoints.count > n else { return 0 }
        checkpoints.removeLast(n)
        guard let restored = checkpoints.last else { return 0 }
        slots[0] = restored.convState
        slots[1] = restored.recurrentState
        offset = restored.offset
        return n
    }

    package func innerState() -> [MLXArray] {
        slots.compactMap { $0 }
    }

    package var state: [MLXArray] {
        get { slots.compactMap { $0 } }
        set {
            slots = [nil, nil]
            for index in 0 ..< min(2, newValue.count) {
                slots[index] = newValue[index]
            }
            checkpoints.removeAll(keepingCapacity: true)
        }
    }

    package var metaState: [String] {
        get { [String(offset)] }
        set {
            if let first = newValue.first, let parsed = Int(first) {
                offset = parsed
            }
        }
    }

    package func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        .none
    }

    package func copy() -> any KVCache {
        let copied = GigaChat4LinearCache()
        copied.slots = slots.map { $0.map { stopGradient(contiguous($0)) } }
        copied.offset = offset
        copied.checkpoints = checkpoints.map {
            Checkpoint(
                convState: $0.convState.map { stopGradient(contiguous($0)) },
                recurrentState: $0.recurrentState.map { stopGradient(contiguous($0)) },
                offset: $0.offset
            )
        }
        return copied
    }
}

struct GigaChat4RecurrentInputs {
    let q: MLXArray
    let k: MLXArray
    let v: MLXArray
    let a: MLXArray
    let b: MLXArray
    let prevRecState: MLXArray?
}

extension GigaChat4MLAAttention {
    package func appendContextKV(_ context: MLXArray, cache: KVCache) {
        let splitKV = split(kvAProjWithMqa(context), indices: [kvLoraRank], axis: -1)
        let kvLatent = expandedDimensions(kvALayerNorm(splitKV[0]), axis: 1)
        let batch = context.dim(0)
        let length = context.dim(1)
        let kPeRaw = splitKV[1].reshaped(batch, length, 1, qkRopeHeadDim).transposed(0, 2, 1, 3)
        let kPe = applyRotaryPosition(rope, to: kPeRaw, offset: cache.ropeOffset)
        _ = cache.update(keys: kvLatent, values: kPe)
    }
}

extension GigaChat4LinearAttention {
    func slotValue(_ cache: KVCache?, _ index: Int) -> MLXArray? {
        if let lc = cache as? GigaChat4LinearCache { return lc[index] }
        if let ac = cache as? ArraysCache { return ac[index] }
        return nil
    }

    func commitLinearCache(
        _ cache: KVCache?, convState: MLXArray, recState: MLXArray, steps: Int, recordCheckpoints: Bool
    ) {
        if let lc = cache as? GigaChat4LinearCache {
            if recordCheckpoints, steps == 1 || steps > GigaChat4LinearCache.maximumRewind {
                lc.recordCheckpoint(convState: convState, recurrentState: recState, offset: lc.offset + steps)
            }
            lc[0] = convState
            lc[1] = recState
            lc.advance(steps)
        } else if let ac = cache as? ArraysCache {
            ac[0] = convState
            ac[1] = recState
            ac.advance(steps)
        }
    }

    func convolveQKVSteps(
        _ qkvRaw: MLXArray,
        batch: Int,
        prevConvState: MLXArray?,
        mask: MLXArray?,
        captureSteps: Bool
    ) -> (convOut: MLXArray, newState: MLXArray, stepConvs: [MLXArray]) {
        var qkv = qkvRaw
        if let mask { qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, 0) }
        let history = max(convKernelSize - 1, 0)
        let prevConv = prevConvState ?? MLXArray.zeros([batch, history, convDim], dtype: qkv.dtype)
        let convInput = concatenated([prevConv, qkv], axis: 1)
        let newState = history == 0
            ? MLXArray.zeros([batch, 0, convDim], dtype: qkv.dtype)
            : contiguous(convInput[0..., (convInput.dim(1) - history)..., 0...])
        var stepConvs: [MLXArray] = []
        if captureSteps {
            let steps = qkv.dim(1)
            stepConvs.reserveCapacity(steps)
            for t in 0 ..< steps {
                let slice = history == 0
                    ? MLXArray.zeros([batch, 0, convDim], dtype: qkv.dtype)
                    : contiguous(convInput[0..., (t + 1) ..< (t + 1 + history), 0...])
                stepConvs.append(slice)
            }
        }
        return (silu(conv1d(convInput)), newState, stepConvs)
    }

    func runRecurrentUpdate(
        _ inputs: GigaChat4RecurrentInputs,
        linearCache: GigaChat4LinearCache?,
        stepConvs: [MLXArray],
        mask: MLXArray?
    ) -> (MLXArray, MLXArray) {
        let steps = inputs.q.dim(1)
        guard let linearCache, steps > 1, stepConvs.count == steps else {
            if !training, M5FullFP32ChunkGDN.supports(steps: steps) {
                return M5FullFP32ChunkGDN.chunkedUpdate(ChunkedGDNInputs(
                    q: inputs.q,
                    k: inputs.k,
                    v: inputs.v,
                    gates: ChunkedGDNGates(a: inputs.a, b: inputs.b, aLog: aLog, dtBias: dtBias),
                    state: inputs.prevRecState,
                    mask: mask
                ))
            }
            return gatedDeltaUpdate(
                q: inputs.q, k: inputs.k, v: inputs.v, a: inputs.a, b: inputs.b,
                aLog: aLog, dtBias: dtBias, state: inputs.prevRecState, mask: mask, useKernel: !training
            )
        }
        var currentState = inputs.prevRecState
        var outs: [MLXArray] = []
        outs.reserveCapacity(steps)
        let baseOffset = linearCache.offset
        for t in 0 ..< steps {
            let (stepOut, nextState) = gatedDeltaUpdate(
                q: inputs.q[0..., t ..< (t + 1), 0..., 0...],
                k: inputs.k[0..., t ..< (t + 1), 0..., 0...],
                v: inputs.v[0..., t ..< (t + 1), 0..., 0...],
                a: inputs.a[0..., t ..< (t + 1), 0...],
                b: inputs.b[0..., t ..< (t + 1), 0...],
                aLog: aLog, dtBias: dtBias, state: currentState, mask: nil, useKernel: !training
            )
            currentState = nextState
            linearCache.recordCheckpoint(convState: stepConvs[t], recurrentState: nextState, offset: baseOffset + t + 1)
            outs.append(stepOut)
        }
        return (concatenated(outs, axis: 1), currentState!)
    }
}
