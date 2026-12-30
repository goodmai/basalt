import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum Qwen4StateScrubber {
    public static func scrub(_ array: MLXArray) -> MLXArray {
        MLX.where(isFinite(array), array, MLXArray.zeros(array.shape, dtype: array.dtype))
    }

    public static func hasNonFinite(_ array: MLXArray) -> Bool {
        !all(isFinite(array)).item(Bool.self)
    }
}

public struct Qwen4GDNCheckpointPayload {
    public let convState: MLXArray
    public let recState: MLXArray
    public let offset: Int
    public let compressedToFloat16: Bool
}

extension Qwen4GDNCache {
    public static let fp16MaxFiniteMagnitude: Float = 65504.0

    public func compressedCheckpointPayload(fp16Enabled: Bool = true) -> Qwen4GDNCheckpointPayload? {
        guard let rawConv = self[0], let rawRec = self[1] else { return nil }
        let convFP32 = Qwen4StateScrubber.scrub(rawConv.asType(.float32))
        let recScrubbed = Qwen4StateScrubber.scrub(rawRec)
        let recFP32 = recScrubbed.asType(.float32)
        var usedFP16 = false
        let storedRec: MLXArray
        if fp16Enabled {
            let maxAbs = abs(recFP32).max().item(Float.self)
            if maxAbs.isFinite && maxAbs <= Self.fp16MaxFiniteMagnitude {
                storedRec = recFP32.asType(.float16)
                usedFP16 = true
            } else {
                storedRec = recFP32
            }
        } else {
            storedRec = recFP32
        }
        eval(convFP32, storedRec)
        return Qwen4GDNCheckpointPayload(
            convState: convFP32,
            recState: storedRec,
            offset: offset,
            compressedToFloat16: usedFP16
        )
    }

    public func restoreCompressedCheckpoint(_ payload: Qwen4GDNCheckpointPayload, recDType: DType = .float32) {
        let conv = Qwen4StateScrubber.scrub(payload.convState.asType(.float32))
        let rec = Qwen4StateScrubber.scrub(payload.recState.asType(recDType))
        eval(conv, rec)
        self[0] = conv
        self[1] = rec
        self.offset = payload.offset
        resetCheckpoints(savingCurrent: false)
    }

    public func scrubbedStateForSnapshot(fp16Enabled: Bool = true) -> [MLXArray] {
        var result: [MLXArray] = []
        if let conv = self[0] {
            result.append(Qwen4StateScrubber.scrub(conv.asType(.float32)))
        }
        if let rec = self[1] {
            let scrubbedRec = Qwen4StateScrubber.scrub(rec.asType(.float32))
            if fp16Enabled {
                let maxAbs = abs(scrubbedRec).max().item(Float.self)
                result.append(maxAbs.isFinite && maxAbs <= Self.fp16MaxFiniteMagnitude ? scrubbedRec.asType(.float16) : scrubbedRec)
            } else {
                result.append(scrubbedRec)
            }
        }
        for idx in 2 ..< 4 {
            if let extra = self[idx] {
                result.append(Qwen4StateScrubber.scrub(extra))
            }
        }
        return result
    }
}

extension Qwen4GatedDeltaNet {
    package func updateStateOnly(
        _ x: MLXArray,
        cache: (any KVCache)?,
        mask: MLXArray? = nil,
        useKernel: Bool? = nil
    ) {
        let (b, s, dtype) = (x.dim(0), x.dim(1), x.dtype)
        var qkv = inProjQKV(x)
        let aIn = inProjA(x)
        let betaIn = inProjB(x)
        let arraysCache = cache as? ArraysCache
        let gdnCache = cache as? Qwen4GDNCache
        let effectiveMask = mask ?? arraysCache?.makeMask(N: s)
        if let effectiveMask {
            qkv = MLX.where(effectiveMask[.ellipsis, .newAxis], qkv, 0)
        }
        let convState = gdnCache?[0] ?? arraysCache?[0]
        let (qNorm, kNorm, v, newConvState) = computeStateOnlyConvAndQKV(
            qkv: qkv,
            convState: convState,
            batch: b,
            seqLen: s,
            dtype: dtype
        )
        let allowKernel = (useKernel ?? !training) && Device.defaultDevice() == .gpu
        let newRecState = runStateOnlyRecurrence(
            Qwen4GDNChunkedInputs(
                q: qNorm, k: kNorm, v: v, a: aIn, b: betaIn,
                aLog: aLog, dtBias: dtBias, state: gdnCache?[1] ?? arraysCache?[1]
            ),
            steps: s,
            mask: effectiveMask,
            allowKernel: allowKernel
        )
        if let gdnCache {
            gdnCache[0] = newConvState
            gdnCache[1] = newRecState
            gdnCache.advance(s)
        } else if let arraysCache {
            arraysCache[0] = newConvState
            arraysCache[1] = newRecState
            arraysCache.offset += s
            arraysCache.advance(s)
        }
    }

    private func runStateOnlyRecurrence(
        _ inputs: Qwen4GDNChunkedInputs,
        steps: Int,
        mask: MLXArray?,
        allowKernel: Bool
    ) -> MLXArray {
        if steps > 1, mask == nil, allowKernel,
           let chunked = Qwen4GDNUzuKernels.chunkedPrefill(inputs)
        {
            return chunked.nextState
        }
        return gatedDeltaUpdate(
            q: inputs.q, k: inputs.k, v: inputs.v, a: inputs.a, b: inputs.b,
            aLog: inputs.aLog, dtBias: inputs.dtBias, state: inputs.state,
            mask: mask, useKernel: allowKernel
        ).1
    }

    private func computeStateOnlyConvAndQKV(
        qkv: MLXArray,
        convState: MLXArray?,
        batch b: Int,
        seqLen s: Int,
        dtype: DType
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray, nextState: MLXArray) {
        if !training, b == 1, s == 1, conv1d.bias == nil, conv1d.groups == convDim,
           conv1d.padding == 0, conv1d.stride == 1, conv1d.dilation == 1,
           let fused = Qwen4FusedOps.gdnConvL2NormStepGPU(
               prior: convState,
               qkv: qkv,
               weight: conv1d.weight,
               spec: Qwen4FusedOps.GDNConvNormSpec(
                   numKHeads: numKHeads,
                   headKDim: headKDim,
                   numVHeads: numVHeads,
                   headVDim: headVDim,
                   kernelSize: convKernelSize
               )
           )
        {
            return fused
        }
        let (convOut, newConvState) = applyStateOnlyConv(qkv: qkv, convState: convState, batch: b, dtype: dtype)
        let parts = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let qRaw = parts[0].reshaped(b, s, numKHeads, headKDim)
        let kRaw = parts[1].reshaped(b, s, numKHeads, headKDim)
        let v = parts[2].reshaped(b, s, numVHeads, headVDim)
        let qScale = pow(Float(headKDim), -0.5)
        let qNorm = Qwen4FusedOps.l2NormScaledGPU(qRaw, scale: qScale, outDType: dtype)
            ?? (stateOnlyL2Norm(qRaw) * qScale).asType(dtype)
        let kNorm = Qwen4FusedOps.l2NormScaledGPU(kRaw, scale: 1.0, outDType: dtype)
            ?? stateOnlyL2Norm(kRaw).asType(dtype)
        return (qNorm, kNorm, v, newConvState)
    }

    private func applyStateOnlyConv(
        qkv: MLXArray,
        convState: MLXArray?,
        batch: Int,
        dtype: DType
    ) -> (out: MLXArray, nextState: MLXArray) {
        let stateLen = max(0, convKernelSize - 1)
        guard stateLen > 0 else {
            return (silu(conv1d(qkv)), MLXArray.zeros([batch, 0, convDim], dtype: dtype))
        }
        if !training, qkv.dim(1) == 1, conv1d.bias == nil, conv1d.groups == convDim,
           conv1d.padding == 0, conv1d.stride == 1, conv1d.dilation == 1,
           let step = Qwen4FusedOps.depthwiseConv1dStepGPU(
               prior: convState,
               stepInput: qkv,
               weight: conv1d.weight,
               kernelSize: convKernelSize,
               dilation: 1,
               applySilu: true
           )
        {
            return (step.out, step.nextState)
        }
        let prior = convState ?? MLXArray.zeros([batch, stateLen, convDim], dtype: dtype)
        let combined = concatenated([prior, qkv], axis: 1)
        let nextState = contiguous(combined[0..., (combined.dim(1) - stateLen)..., 0...])
        return (silu(conv1d(combined)), nextState)
    }

    private func stateOnlyL2Norm(_ x: MLXArray) -> MLXArray {
        let fp = x.asType(.float32)
        return fp * rsqrt((fp * fp).sum(axis: -1, keepDims: true) + 1e-6)
    }
}
