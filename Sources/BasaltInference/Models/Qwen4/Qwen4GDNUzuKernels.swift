import Foundation
import MLX

package struct Qwen4GDNUpdateInputs {
    package let q: MLXArray
    package let k: MLXArray
    package let v: MLXArray
    package let z: MLXArray
    package let a: MLXArray
    package let b: MLXArray
    package let aLog: MLXArray
    package let dtBias: MLXArray
    package let normWeight: MLXArray
    package let state: MLXArray?
    package var eps: Float = 1e-6
    package var useSigmoid: Bool = false
    package var normalizeQK: Bool = false
}

package struct Qwen4GDNChunkedInputs {
    package let q: MLXArray
    package let k: MLXArray
    package let v: MLXArray
    package let a: MLXArray
    package let b: MLXArray
    package let aLog: MLXArray
    package let dtBias: MLXArray
    package var state: MLXArray? = nil
}

package struct Qwen4GDNTreeVerifyInputs {
    package let qkv: MLXArray
    package let z: MLXArray
    package let a: MLXArray
    package let b: MLXArray
    package let convWeight: MLXArray
    package let aLog: MLXArray
    package let dtBias: MLXArray
    package let normWeight: MLXArray
    package let priorConv: MLXArray?
    package let recState: MLXArray?
    package let parents: MLXArray
    package let trieStart: MLXArray
    package let trieEnd: MLXArray
    package var eps: Float = 1e-6
    package var useSigmoid: Bool = false
}

package struct Qwen4GDNTreeVerifyResult {
    package let gated: MLXArray
    package let q: MLXArray
    package let k: MLXArray
    package let v: MLXArray
    package let beta: MLXArray
    package let logDecay: MLXArray
}

package struct Qwen4GDNStateAdvanceInputs {
    package let k: MLXArray
    package let v: MLXArray
    package let logDecay: MLXArray
    package let beta: MLXArray
    package let acceptedIndices: MLXArray
    package let recState: MLXArray?
    package let qkv: MLXArray
    package let convState: MLXArray?
    package let convKernelSize: Int
}

package enum Qwen4GDNUzuKernels {
    private static let supported: Set<DType> = [.float32, .float16, .bfloat16]

    package static func convPack(
        stateIn: MLXArray,
        x: MLXArray,
        tileTokens: Int,
        kernelSize: Int,
        outDType: DType = .float32
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(stateIn.dtype),
              supported.contains(x.dtype),
              supported.contains(outDType),
              stateIn.ndim == 3,
              x.ndim == 3,
              kernelSize >= 2,
              tileTokens >= 1
        else { return nil }
        let stateLen = kernelSize - 1
        let (batch, steps, rowStride) = (x.dim(0), x.dim(1), x.dim(2))
        let convDim = stateIn.dim(2)
        let numTiles = (steps + tileTokens - 1) / tileTokens
        guard batch > 0, steps > 0, convDim > 0, rowStride >= convDim,
              stateIn.shape == [batch, stateLen, convDim],
              batch <= 65_535, numTiles <= 65_535
        else { return nil }
        let params = MLXArray([
            UInt32(batch), UInt32(steps), UInt32(tileTokens), UInt32(rowStride),
            UInt32(convDim), UInt32(kernelSize), UInt32(stateLen), UInt32(numTiles),
        ])
        let gridX = ((convDim + 127) / 128) * 128
        return qwen4UzuGDNConvPackKernel(
            [contiguous(stateIn), contiguous(x), params],
            template: [("TS", stateIn.dtype), ("TX", x.dtype), ("TOUT", outDType)],
            grid: (gridX, numTiles, batch),
            threadGroup: (128, 1, 1),
            outputShapes: [[batch, numTiles, stateLen, convDim]],
            outputDTypes: [outDType]
        )[0]
    }

    package static func deltaNetUpdate(_ inp: Qwen4GDNUpdateInputs) -> (gated: MLXArray, nextState: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.q.dtype),
              inp.q.dtype == inp.k.dtype, inp.q.dtype == inp.v.dtype,
              inp.q.dtype == inp.z.dtype, inp.q.dtype == inp.a.dtype,
              inp.q.dtype == inp.b.dtype, inp.q.dtype == inp.normWeight.dtype,
              supported.contains(inp.aLog.dtype), supported.contains(inp.dtBias.dtype),
              inp.q.ndim == 4, inp.k.ndim == 4, inp.v.ndim == 4, inp.z.ndim == 4,
              inp.a.ndim == 3, inp.b.ndim == 3,
              inp.eps.isFinite, inp.eps >= 0
        else { return nil }
        let (batch, steps, hk, dk) = (inp.q.dim(0), inp.q.dim(1), inp.q.dim(2), inp.q.dim(3))
        let (hv, dv) = (inp.v.dim(2), inp.v.dim(3))
        guard steps == 1, batch > 0, hk > 0, hv > 0, hv.isMultiple(of: hk),
              dk >= 32, dk <= 256, dk.isMultiple(of: 32), dv > 0, dv <= 256,
              batch * hv <= 65_535,
              inp.k.shape == [batch, 1, hk, dk],
              inp.v.shape == [batch, 1, hv, dv],
              inp.z.shape == [batch, 1, hv, dv],
              inp.a.shape == [batch, 1, hv],
              inp.b.shape == [batch, 1, hv],
              inp.aLog.shape == [hv],
              inp.dtBias.shape == [hv],
              inp.normWeight.shape == [dv]
        else { return nil }
        if let st = inp.state, st.shape != [batch, hv, dv, dk] || !supported.contains(st.dtype) {
            return nil
        }
        let stateBuf = inp.state.map { $0.dtype == .float32 ? contiguous($0) : contiguous($0.asType(.float32)) }
            ?? MLXArray.zeros([8], dtype: .float32)
        let params = MLXArray([
            UInt32(batch), UInt32(hk), UInt32(hv), UInt32(dk),
            UInt32(dv), inp.eps.bitPattern, UInt32(inp.state != nil ? 1 : 0), 0,
        ])
        let outs = qwen4UzuDeltaNetUpdateKernel(
            [
                contiguous(inp.q), contiguous(inp.k), contiguous(inp.v), contiguous(inp.z),
                contiguous(inp.a), contiguous(inp.b), contiguous(inp.aLog), contiguous(inp.dtBias),
                contiguous(inp.normWeight), stateBuf, params,
            ],
            template: [
                ("T", inp.q.dtype),
                ("TAL", inp.aLog.dtype),
                ("TDT", inp.dtBias.dtype),
                ("DK", dk),
                ("USE_SIGMOID", inp.useSigmoid),
                ("NORMALIZE_QK", inp.normalizeQK),
            ],
            grid: (32, 16, batch * hv),
            threadGroup: (32, 16, 1),
            outputShapes: [[batch, 1, hv, dv], [batch, hv, dv, dk]],
            outputDTypes: [inp.q.dtype, .float32]
        )
        return (outs[0], outs[1])
    }

    package static func chunkedPrefill(_ inp: Qwen4GDNChunkedInputs) -> (output: MLXArray, nextState: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.q.dtype),
              inp.q.dtype == inp.k.dtype, inp.q.dtype == inp.v.dtype,
              inp.q.dtype == inp.a.dtype, inp.q.dtype == inp.b.dtype,
              supported.contains(inp.aLog.dtype), supported.contains(inp.dtBias.dtype),
              inp.q.ndim == 4, inp.k.ndim == 4, inp.v.ndim == 4, inp.a.ndim == 3, inp.b.ndim == 3
        else { return nil }
        let (batch, steps, hk, dk) = (inp.q.dim(0), inp.q.dim(1), inp.q.dim(2), inp.q.dim(3))
        let (hv, dv) = (inp.v.dim(2), inp.v.dim(3))
        let numChunks = (steps + 63) / 64
        let numVT = (dv + 31) / 32
        guard batch > 0, steps > 0, hk > 0, hv > 0, hv.isMultiple(of: hk),
              dk >= 16, dk <= 128, dk.isMultiple(of: 16),
              dv >= 16, dv <= 128, dv.isMultiple(of: 16),
              batch * numChunks * hk <= 65_535, batch * hv * numVT <= 65_535,
              inp.k.shape == [batch, steps, hk, dk],
              inp.v.shape == [batch, steps, hv, dv],
              inp.a.shape == [batch, steps, hv],
              inp.b.shape == [batch, steps, hv],
              inp.aLog.shape == [hv],
              inp.dtBias.shape == [hv]
        else { return nil }
        if let st = inp.state, st.shape != [batch, hv, dv, dk] || !supported.contains(st.dtype) {
            return nil
        }
        let qC = contiguous(inp.q)
        let kC = contiguous(inp.k)
        let params = MLXArray([
            UInt32(batch), UInt32(steps), UInt32(hk), UInt32(hv),
            UInt32(dk), UInt32(dv), UInt32(numChunks), UInt32(inp.state != nil ? 1 : 0),
        ])
        let pre = qwen4UzuGDNChunkPrecomputeKernel(
            [qC, kC, contiguous(inp.a), contiguous(inp.b), contiguous(inp.aLog), contiguous(inp.dtBias), params],
            template: [("T", inp.q.dtype), ("TAL", inp.aLog.dtype), ("TDT", inp.dtBias.dtype)],
            grid: (32, 4, batch * numChunks * hk),
            threadGroup: (32, 4, 1),
            outputShapes: [[batch, hv, steps, 4], [batch, numChunks, hv, 64, 64], [batch, numChunks, hv, 64, 64]],
            outputDTypes: [.float32, .float32, .float32]
        )
        let stateBuf = inp.state.map { $0.dtype == .float32 ? contiguous($0) : contiguous($0.asType(.float32)) }
            ?? MLXArray.zeros([8], dtype: .float32)
        let outAndState = qwen4UzuGDNChunkOutputStateKernel(
            [qC, kC, contiguous(inp.v), pre[0], pre[1], pre[2], stateBuf, params],
            template: [("T", inp.q.dtype), ("O", inp.q.dtype)],
            grid: (32, 4, batch * hv * numVT),
            threadGroup: (32, 4, 1),
            outputShapes: [[batch, steps, hv, dv], [batch, hv, dv, dk]],
            outputDTypes: [inp.q.dtype, .float32]
        )
        return (outAndState[0], outAndState[1])
    }
}

extension Qwen4GDNUzuKernels {
    private static func validateTreeVerify(_ inp: Qwen4GDNTreeVerifyInputs, geometry: Qwen4GDNGeometry) -> Bool {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.qkv.dtype),
              inp.qkv.dtype == inp.z.dtype, inp.qkv.dtype == inp.a.dtype,
              inp.qkv.dtype == inp.b.dtype, inp.qkv.dtype == inp.convWeight.dtype,
              inp.qkv.dtype == inp.normWeight.dtype,
              supported.contains(inp.aLog.dtype), supported.contains(inp.dtBias.dtype),
              inp.qkv.ndim == 3,
              geometry.numKHeads > 0, geometry.numVHeads > 0,
              geometry.numVHeads.isMultiple(of: geometry.numKHeads),
              geometry.headKDim >= 32, geometry.headKDim <= 128, geometry.headKDim.isMultiple(of: 32),
              geometry.headVDim > 0, geometry.headVDim <= 128,
              geometry.convKernelSize >= 2, geometry.convKernelSize <= 8,
              inp.eps.isFinite, inp.eps >= 0
        else { return false }
        let (batch, treeSize) = (inp.qkv.dim(0), inp.qkv.dim(1))
        let convDim = geometry.convDim
        guard batch > 0, treeSize >= 1, treeSize <= 16,
              batch * geometry.numVHeads <= 65_535,
              inp.qkv.dim(2) == convDim,
              inp.z.shape == [batch, treeSize, geometry.numVHeads, geometry.headVDim],
              inp.a.shape == [batch, treeSize, geometry.numVHeads],
              inp.b.shape == [batch, treeSize, geometry.numVHeads],
              inp.convWeight.shape == [convDim, geometry.convKernelSize, 1],
              inp.aLog.shape == [geometry.numVHeads],
              inp.dtBias.shape == [geometry.numVHeads],
              inp.normWeight.shape == [geometry.headVDim],
              inp.parents.size == treeSize, inp.trieStart.size == treeSize, inp.trieEnd.size == treeSize
        else { return false }
        if let p = inp.priorConv, p.shape != [batch, geometry.stateLen, convDim] || p.dtype != inp.qkv.dtype { return false }
        if let st = inp.recState, st.shape != [batch, geometry.numVHeads, geometry.headVDim, geometry.headKDim] || !supported.contains(st.dtype) {
            return false
        }
        return true
    }

    package static func treeVerify(
        _ inp: Qwen4GDNTreeVerifyInputs,
        geometry: Qwen4GDNGeometry
    ) -> Qwen4GDNTreeVerifyResult? {
        guard validateTreeVerify(inp, geometry: geometry) else { return nil }
        let (batch, treeSize) = (inp.qkv.dim(0), inp.qkv.dim(1))
        let priorBuf = inp.priorConv.map { contiguous($0) } ?? MLXArray.zeros([8], dtype: inp.qkv.dtype)
        let stateBuf = inp.recState.map { $0.dtype == .float32 ? contiguous($0) : contiguous($0.asType(.float32)) }
            ?? MLXArray.zeros([8], dtype: .float32)
        let flags: UInt32 = (inp.priorConv != nil ? 1 : 0) | (inp.recState != nil ? 2 : 0) | (inp.useSigmoid ? 4 : 0)
        let params = MLXArray([
            UInt32(batch), UInt32(treeSize), UInt32(geometry.numKHeads), UInt32(geometry.numVHeads),
            UInt32(geometry.headKDim), UInt32(geometry.headVDim), UInt32(geometry.convKernelSize),
            flags, inp.eps.bitPattern, 0,
        ])
        let outs = qwen4UzuGDNTreeVerifyKernel(
            [
                contiguous(inp.qkv), contiguous(inp.z), contiguous(inp.a), contiguous(inp.b),
                contiguous(inp.convWeight), priorBuf, contiguous(inp.aLog), contiguous(inp.dtBias),
                contiguous(inp.normWeight), stateBuf,
                contiguous(inp.parents.asType(.int32)), contiguous(inp.trieStart.asType(.uint32)),
                contiguous(inp.trieEnd.asType(.uint32)), params,
            ],
            template: [("T", inp.qkv.dtype), ("TAL", inp.aLog.dtype), ("TDT", inp.dtBias.dtype)],
            grid: (32, 16, batch * geometry.numVHeads),
            threadGroup: (32, 16, 1),
            outputShapes: [
                [batch, treeSize, geometry.numVHeads, geometry.headVDim],
                [batch, treeSize, geometry.numKHeads, geometry.headKDim],
                [batch, treeSize, geometry.numKHeads, geometry.headKDim],
                [batch, treeSize, geometry.numVHeads, geometry.headVDim],
                [batch, treeSize, geometry.numVHeads],
                [batch, treeSize, geometry.numVHeads],
            ],
            outputDTypes: [inp.qkv.dtype, inp.qkv.dtype, inp.qkv.dtype, inp.qkv.dtype, .float32, .float32]
        )
        return Qwen4GDNTreeVerifyResult(
            gated: outs[0], q: outs[1], k: outs[2], v: outs[3], beta: outs[4], logDecay: outs[5]
        )
    }

    package static func stateAdvance(
        _ inp: Qwen4GDNStateAdvanceInputs
    ) -> (nextRecState: MLXArray, nextConvState: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.k.dtype),
              inp.k.dtype == inp.v.dtype, inp.k.dtype == inp.qkv.dtype,
              inp.k.ndim == 4, inp.v.ndim == 4, inp.qkv.ndim == 3,
              inp.convKernelSize >= 2
        else { return nil }
        let (batch, treeSize, hk, dk) = (inp.k.dim(0), inp.k.dim(1), inp.k.dim(2), inp.k.dim(3))
        let (hv, dv) = (inp.v.dim(2), inp.v.dim(3))
        let convDim = hk * dk * 2 + hv * dv
        let stateLen = inp.convKernelSize - 1
        let accLen = inp.acceptedIndices.size
        guard batch > 0, treeSize >= 1, accLen >= 1,
              hk > 0, hv > 0, hv.isMultiple(of: hk),
              dk >= 32, dk <= 128, dk.isMultiple(of: 32), dv > 0, dv <= 128,
              batch * hv <= 65_535,
              inp.v.shape == [batch, treeSize, hv, dv],
              inp.logDecay.shape == [batch, treeSize, hv],
              inp.beta.shape == [batch, treeSize, hv],
              inp.qkv.shape == [batch, treeSize, convDim]
        else { return nil }
        if let st = inp.recState, st.shape != [batch, hv, dv, dk] || !supported.contains(st.dtype) { return nil }
        if let cs = inp.convState, cs.shape != [batch, stateLen, convDim] || cs.dtype != inp.qkv.dtype { return nil }
        let stateBuf = inp.recState.map { $0.dtype == .float32 ? contiguous($0) : contiguous($0.asType(.float32)) }
            ?? MLXArray.zeros([8], dtype: .float32)
        let convBuf = inp.convState.map { contiguous($0) } ?? MLXArray.zeros([8], dtype: inp.qkv.dtype)
        let params = MLXArray([
            UInt32(batch), UInt32(treeSize), UInt32(accLen), UInt32(hk),
            UInt32(hv), UInt32(dk), UInt32(dv), UInt32(inp.convKernelSize),
            UInt32(inp.recState != nil ? 1 : 0), UInt32(inp.convState != nil ? 1 : 0), UInt32(convDim), 0,
        ])
        let outs = qwen4UzuGDNStateAdvanceKernel(
            [
                contiguous(inp.k), contiguous(inp.v),
                contiguous(inp.logDecay.asType(.float32)), contiguous(inp.beta.asType(.float32)),
                contiguous(inp.acceptedIndices.reshaped(accLen).asType(.uint32)),
                stateBuf, contiguous(inp.qkv), convBuf, params,
            ],
            template: [("T", inp.k.dtype)],
            grid: (32, 16, batch * hv),
            threadGroup: (32, 16, 1),
            outputShapes: [[batch, hv, dv, dk], [batch, stateLen, convDim]],
            outputDTypes: [.float32, inp.qkv.dtype]
        )
        return (outs[0], outs[1])
    }
}

private let qwen4UzuGDNConvPackKernel = MLXFast.metalKernel(
    name: "qwen4_uzu_gdn_conv_pack",
    inputNames: ["state_in", "x", "params"],
    outputNames: ["packed"],
    source: Qwen4GDNUzuMSL.convPackSource,
    header: Qwen4GDNUzuMSL.header
)

private let qwen4UzuDeltaNetUpdateKernel = MLXFast.metalKernel(
    name: "qwen4_uzu_delta_net_update",
    inputNames: ["q", "k", "v", "z", "a", "b", "a_log", "dt_bias", "norm_w", "state_in", "params"],
    outputNames: ["out", "state_out"],
    source: Qwen4GDNUzuMSL.deltaNetUpdateSource,
    header: Qwen4GDNUzuMSL.header
)

private let qwen4UzuGDNChunkPrecomputeKernel = MLXFast.metalKernel(
    name: "qwen4_uzu_gdn_chunk_precompute",
    inputNames: ["q", "k", "a_in", "b_in", "a_log", "dt_bias", "params"],
    outputNames: ["token_scales", "qk_scaled", "t_out"],
    source: Qwen4GDNUzuMSL.chunkPrecomputeSource,
    header: Qwen4GDNUzuMSL.header
)

private let qwen4UzuGDNChunkOutputStateKernel = MLXFast.metalKernel(
    name: "qwen4_uzu_gdn_chunk_output_state",
    inputNames: ["q", "k", "v", "token_scales", "qk_scaled", "t_mat", "state_in", "params"],
    outputNames: ["out", "state_out"],
    source: Qwen4GDNUzuMSL.chunkOutputStateSource,
    header: Qwen4GDNUzuMSL.header
)

private let qwen4UzuGDNTreeVerifyKernel = MLXFast.metalKernel(
    name: "qwen4_uzu_gdn_tree_verify",
    inputNames: [
        "qkv", "z", "a_in", "b_in", "conv_w", "prior_conv", "a_log", "dt_bias",
        "norm_w", "h0", "parents", "trie_start", "trie_end", "params",
    ],
    outputNames: ["gated_out", "q_out", "k_out", "v_out", "beta_out", "log_decay_out"],
    source: Qwen4GDNUzuMSL.treeVerifySource,
    header: Qwen4GDNUzuMSL.header
)

private let qwen4UzuGDNStateAdvanceKernel = MLXFast.metalKernel(
    name: "qwen4_uzu_gdn_state_advance",
    inputNames: ["k", "v", "log_decay", "beta_in", "accepted_indices", "state_in", "in_proj", "conv_state_in", "params"],
    outputNames: ["state_out", "conv_state_out"],
    source: Qwen4GDNUzuMSL.stateAdvanceSource,
    header: Qwen4GDNUzuMSL.header
)
