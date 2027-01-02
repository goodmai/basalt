import BasaltCore
import Foundation
import Metal
import MLX
import MLXNN

public enum M5FullFP32Guard {
    private static let detectedAppleM5: Bool = {
        guard let name = MTLCreateSystemDefaultDevice()?.name.lowercased() else { return false }
        return name.contains("m5")
    }()

    public static func isAppleM5OrNewer() -> Bool {
        detectedAppleM5
    }

    public static func matmul(
        _ lhs: MLXArray,
        _ rhs: MLXArray,
        forceFullFP32: Bool = false
    ) -> MLXArray {
        let a = lhs.dtype == .float32 ? lhs : lhs.asType(.float32)
        let b = rhs.dtype == .float32 ? rhs : rhs.asType(.float32)
        let shouldGuard = (forceFullFP32 || detectedAppleM5)
            && Device.defaultDevice() == .gpu
            && a.ndim >= 2
            && b.ndim >= 2
        guard shouldGuard else { return MLX.matmul(a, b) }
        return guardedGatherMM(a, b)
    }

    private static func guardedGatherMM(_ lhs: MLXArray, _ rhs: MLXArray) -> MLXArray {
        let aBatch = Array(lhs.shape.dropLast(2))
        let bBatch = Array(rhs.shape.dropLast(2))
        guard let batchShape = BasaltMetalSubstrate.broadcastShape(aBatch, bBatch) else {
            return MLX.matmul(lhs, rhs)
        }
        let m = lhs.dim(-2)
        let k = lhs.dim(-1)
        let n = rhs.dim(-1)
        let totalBatch = batchShape.reduce(1, *)
        guard totalBatch > 0, m > 0, k > 0, n > 0 else {
            return MLXArray.zeros(batchShape + [m, n], dtype: lhs.dtype)
        }
        let aFull = aBatch == batchShape ? lhs : broadcast(lhs, to: batchShape + [m, k])
        let bFull = bBatch == batchShape ? rhs : broadcast(rhs, to: batchShape + [k, n])
        let aFlat = contiguous(aFull.reshaped(totalBatch, m, k))
        let bFlat = contiguous(bFull.reshaped(totalBatch, k, n))
        let idx = MLXArray((0 ..< totalBatch).map(UInt32.init), [totalBatch])
        let out = MLX.gatherMM(aFlat, bFlat, lhsIndices: idx, rhsIndices: idx, sortedIndices: true)
        return out.reshaped(batchShape + [m, n])
    }
}

public enum M5FullFP32ChunkGDN {
    public static let defaultChunkSize = 32

    private static let trilInvertKernel: MLXFast.MLXFastKernel = {
        let source = """
            constexpr int C = 32;
            uint batch_id = threadgroup_position_in_grid.x;
            uint tid = thread_index_in_threadgroup;
            threadgroup float L_smem[C][C + 1];
            const device float* a_ptr = a_in + ulong(batch_id) * ulong(C * C);
            device float* t_ptr = t_out + ulong(batch_id) * ulong(C * C);

            for (int r = 0; r < C; ++r) {
                L_smem[r][tid] = (r > int(tid)) ? a_ptr[r * C + tid] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float col[C];
            int j = int(tid);
            for (int i = 0; i < j; ++i) { col[i] = 0.0f; }
            col[j] = 1.0f;
            for (int i = j + 1; i < C; ++i) {
                #pragma clang fp contract(off)
                float acc = 0.0f;
                for (int m = j; m < i; ++m) {
                    acc -= L_smem[i][m] * col[m];
                }
                col[i] = acc;
            }
            for (int i = 0; i < C; ++i) {
                t_ptr[i * C + j] = col[i];
            }
        """
        return MLXFast.metalKernel(
            name: "m5_gdn_tril_invert_c32_fp32",
            inputNames: ["a_in"],
            outputNames: ["t_out"],
            source: source
        )
    }()

    public static func supports(steps: Int) -> Bool {
        steps >= defaultChunkSize
    }

    public static func invertUnitLowerTriangularFP32(_ a: MLXArray) -> MLXArray {
        let f = a.dtype == .float32 ? a : a.asType(.float32)
        guard f.size > 0 else { return MLXArray.zeros(f.shape, dtype: .float32) }
        let c = f.dim(-1)
        let batchDims = Array(f.shape.dropLast(2))
        let total = batchDims.reduce(1, *)
        if Device.defaultDevice() == .gpu && c == defaultChunkSize && total > 0 {
            let flat = contiguous(f.reshaped(total, c, c))
            let outputs = trilInvertKernel(
                [flat],
                grid: (32 * total, 1, 1),
                threadGroup: (32, 1, 1),
                outputShapes: [flat.shape],
                outputDTypes: [.float32]
            )
            return outputs[0].reshaped(batchDims + [c, c])
        }
        return doublingLowerInverse(f)
    }

    private static func doublingLowerInverse(_ a: MLXArray) -> MLXArray {
        let c = a.dim(-1)
        let eye = MLXArray.identity(c, dtype: .float32)
        let strict = tril(a, k: -1)
        var powL = strict
        var result = eye - strict
        var order = 2
        while order < c {
            powL = MLX.matmul(powL, powL)
            result = MLX.matmul(result, eye + powL)
            order *= 2
        }
        return result
    }
}

public struct ChunkedGDNGates {
    public let a: MLXArray
    public let b: MLXArray
    public let aLog: MLXArray
    public let dtBias: MLXArray

    public init(a: MLXArray, b: MLXArray, aLog: MLXArray, dtBias: MLXArray) {
        (self.a, self.b, self.aLog, self.dtBias) = (a, b, aLog, dtBias)
    }
}

public struct ChunkedGDNInputs {
    public let q: MLXArray
    public let k: MLXArray
    public let v: MLXArray
    public let gates: ChunkedGDNGates
    public let state: MLXArray?
    public let mask: MLXArray?

    public init(
        q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        gates: ChunkedGDNGates,
        state: MLXArray? = nil,
        mask: MLXArray? = nil
    ) {
        (self.q, self.k, self.v, self.gates, self.state, self.mask) = (q, k, v, gates, state, mask)
    }
}

private struct ChunkedGDNPrepared {
    let qChunks: MLXArray
    let kChunks: MLXArray
    let vChunks: MLXArray
    let gCum: MLXArray
    let betaChunks: MLXArray
    let batch: Int
    let steps: Int
    let hv: Int
    let dk: Int
    let dv: Int
    let numChunks: Int
    let initState: MLXArray
    let outDType: DType
}

private struct ChunkedWYFactors {
    let uTilde: MLXArray
    let w: MLXArray
    let intraQK: MLXArray
    let gEndExp: MLXArray
    let kEndDecay: MLXArray
}

extension M5FullFP32ChunkGDN {
    public static func chunkedUpdate(
        _ inputs: ChunkedGDNInputs,
        forceFullFP32: Bool = false
    ) -> (MLXArray, MLXArray) {
        let (batch, steps, dk) = (inputs.q.dim(0), inputs.q.dim(1), inputs.q.dim(3))
        let (hv, dv) = (inputs.v.dim(2), inputs.v.dim(3))
        guard batch > 0, steps > 0, hv > 0, dk > 0, dv > 0 else {
            let state = inputs.state?.asType(.float32) ?? MLXArray.zeros([batch, hv, dv, dk], dtype: .float32)
            return (MLXArray.zeros([batch, steps, hv, dv], dtype: inputs.q.dtype), state)
        }
        let prep = prepare(inputs)
        let factors = computeWY(prep, forceFullFP32: forceFullFP32)
        return scanChunks(prep: prep, factors: factors, forceFullFP32: forceFullFP32)
    }

    private static func prepare(_ inputs: ChunkedGDNInputs) -> ChunkedGDNPrepared {
        let (batch, steps, hk, dk) = (inputs.q.dim(0), inputs.q.dim(1), inputs.q.dim(2), inputs.q.dim(3))
        let (hv, dv) = (inputs.v.dim(2), inputs.v.dim(3))
        let c = defaultChunkSize
        let numChunks = max(1, (steps + c - 1) / c)
        let paddedT = numChunks * c
        let clampedALog = minimum(inputs.gates.aLog.asType(.float32), MLXArray(Float(80), dtype: .float32))
        let rawGLog = (-exp(clampedALog)
            * softplus(inputs.gates.a.asType(.float32) + inputs.gates.dtBias.asType(.float32)))
        var gLog = maximum(rawGLog, MLXArray(Float(-80), dtype: .float32))
        var beta = sigmoid(inputs.gates.b.asType(.float32))
        var qf = inputs.q.asType(.float32)
        var kf = inputs.k.asType(.float32)
        var vf = inputs.v.asType(.float32)
        if let mask = inputs.mask {
            let active = mask.asType(.bool)
            let mScalar = expandedDimensions(active, axis: -1)
            let mVec = expandedDimensions(active, axes: [-1, -2])
            gLog = MLX.where(mScalar, gLog, MLXArray(Float(0), dtype: .float32))
            beta = MLX.where(mScalar, beta, MLXArray(Float(0), dtype: .float32))
            qf = MLX.where(mVec, qf, MLXArray(Float(0), dtype: .float32))
            kf = MLX.where(mVec, kf, MLXArray(Float(0), dtype: .float32))
            vf = MLX.where(mVec, vf, MLXArray(Float(0), dtype: .float32))
        }
        if hk != hv {
            let rep = max(1, hv / max(1, hk))
            qf = repeated(qf, count: rep, axis: 2)
            kf = repeated(kf, count: rep, axis: 2)
        }
        let pad = paddedT - steps
        if pad > 0 {
            qf = concatenated([qf, MLXArray.zeros([batch, pad, hv, dk], dtype: .float32)], axis: 1)
            kf = concatenated([kf, MLXArray.zeros([batch, pad, hv, dk], dtype: .float32)], axis: 1)
            vf = concatenated([vf, MLXArray.zeros([batch, pad, hv, dv], dtype: .float32)], axis: 1)
            gLog = concatenated([gLog, MLXArray.zeros([batch, pad, hv], dtype: .float32)], axis: 1)
            beta = concatenated([beta, MLXArray.zeros([batch, pad, hv], dtype: .float32)], axis: 1)
        }
        return ChunkedGDNPrepared(
            qChunks: qf.reshaped(batch, numChunks, c, hv, dk).transposed(0, 1, 3, 2, 4),
            kChunks: kf.reshaped(batch, numChunks, c, hv, dk).transposed(0, 1, 3, 2, 4),
            vChunks: vf.reshaped(batch, numChunks, c, hv, dv).transposed(0, 1, 3, 2, 4),
            gCum: cumsum(gLog.reshaped(batch, numChunks, c, hv).transposed(0, 1, 3, 2), axis: -1),
            betaChunks: beta.reshaped(batch, numChunks, c, hv).transposed(0, 1, 3, 2),
            batch: batch, steps: steps, hv: hv, dk: dk, dv: dv, numChunks: numChunks,
            initState: inputs.state?.asType(.float32) ?? MLXArray.zeros([batch, hv, dv, dk], dtype: .float32),
            outDType: inputs.q.dtype
        )
    }

    private static func computeWY(_ p: ChunkedGDNPrepared, forceFullFP32: Bool) -> ChunkedWYFactors {
        let c = defaultChunkSize
        let causalBool = tril(MLXArray.ones([c, c], dtype: .float32), k: 0) .> Float(0)
        let strictBool = tril(MLXArray.ones([c, c], dtype: .float32), k: -1) .> Float(0)
        let zero = MLXArray(Float(0), dtype: .float32)
        let gDiff = p.gCum.expandedDimensions(axis: -1) - p.gCum.expandedDimensions(axis: -2)
        let expClamped = exp(minimum(gDiff, zero))
        let safeDecay = MLX.where(causalBool, expClamped, zero)
        let strictDecay = MLX.where(strictBool, expClamped, zero)

        let kKT = M5FullFP32Guard.matmul(p.kChunks, p.kChunks.transposed(0, 1, 2, 4, 3), forceFullFP32: forceFullFP32)
        let aStrict = p.betaChunks.expandedDimensions(axis: -1) * kKT * strictDecay
        let tMat = invertUnitLowerTriangularFP32(aStrict)

        let vScaled = p.vChunks * p.betaChunks.expandedDimensions(axis: -1)
        let uTilde = M5FullFP32Guard.matmul(tMat, vScaled, forceFullFP32: forceFullFP32)
        let gExp = exp(p.gCum)
        let kDecay = p.kChunks * (p.betaChunks * gExp).expandedDimensions(axis: -1)
        let w = M5FullFP32Guard.matmul(tMat, kDecay, forceFullFP32: forceFullFP32)

        let qKT = M5FullFP32Guard.matmul(p.qChunks, p.kChunks.transposed(0, 1, 2, 4, 3), forceFullFP32: forceFullFP32)
        let intraQK = qKT * safeDecay
        let gEnd = p.gCum[0..., 0..., 0..., (c - 1)...]
        let gEndDiff = minimum(gEnd - p.gCum, MLXArray(Float(0), dtype: .float32))
        let kEndDecay = p.kChunks * exp(gEndDiff).expandedDimensions(axis: -1)
        return ChunkedWYFactors(
            uTilde: uTilde,
            w: w,
            intraQK: intraQK,
            gEndExp: exp(gEnd).expandedDimensions(axis: -1),
            kEndDecay: kEndDecay
        )
    }

    private static func scanChunks(
        prep: ChunkedGDNPrepared,
        factors: ChunkedWYFactors,
        forceFullFP32: Bool
    ) -> (MLXArray, MLXArray) {
        let c = defaultChunkSize
        var state = prep.initState
        var outChunks: [MLXArray] = []
        outChunks.reserveCapacity(prep.numChunks)
        let gStartExp = exp(prep.gCum).expandedDimensions(axis: -1)
        for chunkIdx in 0 ..< prep.numChunks {
            let stateT = state.transposed(0, 1, 3, 2)
            let wC = factors.w[0..., chunkIdx, 0..., 0..., 0...]
            let uTildeC = factors.uTilde[0..., chunkIdx, 0..., 0..., 0...]
            let uC = uTildeC - M5FullFP32Guard.matmul(wC, stateT, forceFullFP32: forceFullFP32)

            let qC = prep.qChunks[0..., chunkIdx, 0..., 0..., 0...]
            let qScaled = qC * gStartExp[0..., chunkIdx, 0..., 0..., 0...]
            let oState = M5FullFP32Guard.matmul(qScaled, stateT, forceFullFP32: forceFullFP32)
            let intraM = factors.intraQK[0..., chunkIdx, 0..., 0..., 0...]
            let oIntra = M5FullFP32Guard.matmul(intraM, uC, forceFullFP32: forceFullFP32)
            outChunks.append(oState + oIntra)

            let kEndC = factors.kEndDecay[0..., chunkIdx, 0..., 0..., 0...]
            let updateS = M5FullFP32Guard.matmul(uC.transposed(0, 1, 3, 2), kEndC, forceFullFP32: forceFullFP32)
            state = state * factors.gEndExp[0..., chunkIdx, 0..., 0..., 0...] + updateS
        }
        let stacked = MLX.stacked(outChunks, axis: 1)
            .transposed(0, 1, 3, 2, 4)
            .reshaped(prep.batch, prep.numChunks * c, prep.hv, prep.dv)
        let trimmed = stacked.dim(1) == prep.steps ? stacked : stacked[0..., 0 ..< prep.steps, 0..., 0...]
        return (trimmed.asType(prep.outDType), state)
    }
}
