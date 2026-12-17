import Foundation
import MLX

package struct Qwen4GDNFusedPrefillInputs {
    package let qkv: MLXArray
    package let z: MLXArray
    package let a: MLXArray
    package let b: MLXArray
    package var packedStride: Int = 0
    package let convWeight: MLXArray
    package let aLog: MLXArray
    package let dtBias: MLXArray
    package let normWeight: MLXArray
    package var priorConv: MLXArray? = nil
    package var recState: MLXArray? = nil
    package let eps: Float
    package let useSigmoid: Bool
}

package struct Qwen4GDNFusedPrefillResult {
    package let gated: MLXArray
    package let nextConvState: MLXArray
    package let nextRecState: MLXArray
}

package struct Qwen4GDNPreOutputs {
    package let qn: MLXArray
    package let kn: MLXArray
    package let vc: MLXArray
    package let gb: MLXArray
    package let kq: MLXArray
    package let nextConv: MLXArray
}

package struct Qwen4GDNFusedPrefillSpec: Sendable, Equatable {
    package let batch: Int
    package let steps: Int
    package let geometry: Qwen4GDNGeometry
    package let dtype: DType
    package let aLogDType: DType
    package let dtBiasDType: DType
    package let packedStride: Int
    package let epsBits: Int
    package let useSigmoid: Bool
    package let hasPrior: Bool
    package let hasState: Bool

    package var numChunksGC32: Int { (steps + 31) / 32 }
    package var numVT: Int { (geometry.headVDim + 31) / 32 }
    package var scanColBlocks: Int { (geometry.headVDim + 31) / 32 }
    package var scanSimdgroups: Int { scanColBlocks == 1 ? 4 : 8 }

    package static func resolve(
        _ inp: Qwen4GDNFusedPrefillInputs,
        geometry g: Qwen4GDNGeometry
    ) -> Qwen4GDNFusedPrefillSpec? {
        guard Device.defaultDevice() == .gpu,
              g.numKHeads > 0, g.numVHeads > 0, g.numVHeads.isMultiple(of: g.numKHeads),
              [32, 64, 128].contains(g.headKDim),
              g.headVDim > 0, g.headVDim <= 128,
              g.convKernelSize >= 2, g.convKernelSize <= 8,
              inp.eps.isFinite, inp.eps >= 0,
              Qwen4GDNDecodeSpec.supportedDTypes.contains(inp.qkv.dtype),
              Qwen4GDNDecodeSpec.supportedDTypes.contains(inp.aLog.dtype),
              Qwen4GDNDecodeSpec.supportedDTypes.contains(inp.dtBias.dtype),
              inp.convWeight.dtype == inp.qkv.dtype,
              inp.normWeight.dtype == inp.qkv.dtype,
              inp.qkv.ndim == 3
        else { return nil }
        let (batch, steps) = (inp.qkv.dim(0), inp.qkv.dim(1))
        guard batch > 0, steps > 0,
              validShapes(inp, batch: batch, steps: steps, geometry: g)
        else { return nil }
        return Qwen4GDNFusedPrefillSpec(
            batch: batch, steps: steps, geometry: g, dtype: inp.qkv.dtype,
            aLogDType: inp.aLog.dtype, dtBiasDType: inp.dtBias.dtype,
            packedStride: inp.packedStride, epsBits: Int(inp.eps.bitPattern),
            useSigmoid: inp.useSigmoid, hasPrior: inp.priorConv != nil, hasState: inp.recState != nil
        )
    }

    private static func validShapes(
        _ inp: Qwen4GDNFusedPrefillInputs,
        batch: Int,
        steps: Int,
        geometry g: Qwen4GDNGeometry
    ) -> Bool {
        if inp.packedStride > 0 {
            let minLD = g.convDim + g.valueDim + g.numVHeads * 2
            guard inp.packedStride >= minLD,
                  inp.qkv.dim(2) == inp.packedStride,
                  inp.z.shape == inp.qkv.shape, inp.a.shape == inp.qkv.shape, inp.b.shape == inp.qkv.shape
            else { return false }
        } else {
            guard inp.qkv.dim(2) == g.convDim,
                  inp.z.shape == [batch, steps, g.numVHeads, g.headVDim],
                  inp.a.shape == [batch, steps, g.numVHeads],
                  inp.b.shape == [batch, steps, g.numVHeads],
                  inp.z.dtype == inp.qkv.dtype, inp.a.dtype == inp.qkv.dtype, inp.b.dtype == inp.qkv.dtype
            else { return false }
        }
        guard inp.convWeight.shape == [g.convDim, g.convKernelSize, 1],
              inp.aLog.shape == [g.numVHeads], inp.dtBias.shape == [g.numVHeads],
              inp.normWeight.shape == [g.headVDim]
        else { return false }
        if let p = inp.priorConv, p.shape != [batch, g.stateLen, g.convDim] || p.dtype != inp.qkv.dtype { return false }
        if let s = inp.recState, s.shape != [batch, g.numVHeads, g.headVDim, g.headKDim]
            || !Qwen4GDNDecodeSpec.supportedDTypes.contains(s.dtype) { return false }
        return true
    }
}

extension Qwen4GDNUzuKernels {
    package static func prefillPre(
        _ inp: Qwen4GDNFusedPrefillInputs,
        spec: Qwen4GDNFusedPrefillSpec
    ) -> Qwen4GDNPreOutputs {
        let g = spec.geometry
        let isPacked = spec.packedStride > 0
        let zStride = isPacked ? spec.packedStride : 0
        let qkvSrc = contiguous(inp.qkv)
        let aSrc = isPacked ? qkvSrc : contiguous(inp.a)
        let bSrc = isPacked ? qkvSrc : contiguous(inp.b)
        let priorBuf = inp.priorConv.map { contiguous($0) } ?? MLXArray.zeros([8], dtype: spec.dtype)
        let outs = qwen4GDNPreKernel(
            [qkvSrc, priorBuf, contiguous(inp.convWeight), aSrc, bSrc, contiguous(inp.aLog), contiguous(inp.dtBias)],
            template: [
                ("T", spec.dtype), ("TAL", spec.aLogDType), ("TDT", spec.dtBiasDType),
                ("Dk", g.headKDim), ("Dv", g.headVDim), ("Hk", g.numKHeads), ("Hv", g.numVHeads),
                ("KS", g.convKernelSize), ("NTOK", spec.steps), ("GDN_LD", zStride),
                ("PACKED_LD", isPacked), ("HAS_PRIOR", spec.hasPrior),
            ],
            grid: ((g.numKHeads + (g.numVHeads + 1) / 2) * 256, spec.steps, spec.batch),
            threadGroup: (256, 1, 1),
            outputShapes: [
                [spec.batch, spec.steps, g.numKHeads, g.headKDim],
                [spec.batch, spec.steps, g.numKHeads, g.headKDim],
                [spec.batch, spec.steps, g.numVHeads, g.headVDim],
                [spec.batch, spec.steps, g.numVHeads, 2],
                [spec.batch, spec.steps, g.numKHeads],
                [spec.batch, g.stateLen, g.convDim],
            ],
            outputDTypes: [.float32, .float32, .float32, .float32, .float32, spec.dtype]
        )
        return Qwen4GDNPreOutputs(
            qn: outs[0], kn: outs[1], vc: outs[2], gb: outs[3], kq: outs[4], nextConv: outs[5]
        )
    }

    package static func scanFusedNorm(
        _ inp: Qwen4GDNFusedPrefillInputs,
        geometry: Qwen4GDNGeometry
    ) -> Qwen4GDNFusedPrefillResult? {
        guard let spec = Qwen4GDNFusedPrefillSpec.resolve(inp, geometry: geometry) else { return nil }
        let pre = prefillPre(inp, spec: spec)
        let g = spec.geometry
        let isPacked = spec.packedStride > 0
        let zSrc = isPacked ? contiguous(inp.qkv) : contiguous(inp.z)
        let stateBuf = inp.recState.map { $0.dtype == .float32 ? contiguous($0) : contiguous($0.asType(.float32)) }
            ?? MLXArray.zeros([8], dtype: .float32)
        let outs = qwen4GDNScanFusedKernel(
            [
                stateBuf, pre.qn, pre.kn, pre.vc, pre.gb, pre.kq, zSrc, contiguous(inp.normWeight),
            ],
            template: [
                ("T", spec.dtype), ("Dk", g.headKDim), ("Dv", g.headVDim), ("Hk", g.numKHeads), ("Hv", g.numVHeads),
                ("NSG", spec.scanSimdgroups), ("CB", spec.scanColBlocks), ("NTOK", spec.steps),
                ("GDN_LD", spec.packedStride), ("PACKED_LD", isPacked),
                ("HAS_STATE", spec.hasState), ("EPS_BITS", spec.epsBits), ("USE_SIGMOID", spec.useSigmoid),
            ],
            grid: (spec.batch * g.numVHeads * 32, spec.scanSimdgroups, 1),
            threadGroup: (32, spec.scanSimdgroups, 1),
            outputShapes: [
                [spec.batch, spec.steps, g.numVHeads, g.headVDim],
                [spec.batch, g.numVHeads, g.headVDim, g.headKDim],
            ],
            outputDTypes: [spec.dtype, .float32]
        )
        return Qwen4GDNFusedPrefillResult(
            gated: outs[0], nextConvState: pre.nextConv, nextRecState: outs[1]
        )
    }

    package static func chunkedPrefillGC32(
        _ inp: Qwen4GDNFusedPrefillInputs,
        geometry: Qwen4GDNGeometry
    ) -> Qwen4GDNFusedPrefillResult? {
        guard let spec = Qwen4GDNFusedPrefillSpec.resolve(inp, geometry: geometry) else { return nil }
        let g = spec.geometry
        guard spec.batch * g.numVHeads * spec.numVT <= 65_535,
              spec.batch * spec.numChunksGC32 * g.numVHeads <= 65_535
        else { return nil }
        let pre = prefillPre(inp, spec: spec)
        let nc = spec.numChunksGC32
        let prep = qwen4GDNChunkPrep2Kernel(
            [pre.qn, pre.kn, pre.vc, pre.gb],
            template: [
                ("Dk", g.headKDim), ("Dv", g.headVDim), ("Hk", g.numKHeads), ("Hv", g.numVHeads),
                ("NTOK", spec.steps),
            ],
            grid: (g.numVHeads * 256, nc, spec.batch),
            threadGroup: (256, 1, 1),
            outputShapes: [
                [spec.batch, g.numVHeads, nc, 32, g.headVDim],
                [spec.batch, g.numVHeads, nc, 32, g.headKDim],
                [spec.batch, g.numVHeads, nc, 32, 32],
                [spec.batch, g.numVHeads, nc, 32],
            ],
            outputDTypes: [.float32, .float32, .float32, .float32]
        )
        let stateBuf = inp.recState.map { $0.dtype == .float32 ? contiguous($0) : contiguous($0.asType(.float32)) }
            ?? MLXArray.zeros([8], dtype: .float32)
        let cstate = qwen4GDNChunkState2Kernel(
            [stateBuf, pre.qn, pre.kn, prep[0], prep[1], prep[3], prep[2]],
            template: [
                ("Dk", g.headKDim), ("Dv", g.headVDim), ("Hk", g.numKHeads), ("Hv", g.numVHeads),
                ("NTOK", spec.steps), ("HAS_STATE", spec.hasState),
            ],
            grid: (32, 4, spec.batch * g.numVHeads * spec.numVT),
            threadGroup: (32, 4, 1),
            outputShapes: [
                [spec.batch, spec.steps, g.numVHeads, g.headVDim],
                [spec.batch, g.numVHeads, g.headVDim, g.headKDim],
            ],
            outputDTypes: [.float32, .float32]
        )
        let gated = postGatedNorm(
            o: cstate[0], inp: inp, spec: spec
        )
        return Qwen4GDNFusedPrefillResult(
            gated: gated, nextConvState: pre.nextConv, nextRecState: cstate[1]
        )
    }

    package static func postGatedNorm(
        o: MLXArray,
        inp: Qwen4GDNFusedPrefillInputs,
        spec: Qwen4GDNFusedPrefillSpec
    ) -> MLXArray {
        let g = spec.geometry
        let isPacked = spec.packedStride > 0
        let zSrc = isPacked ? contiguous(inp.qkv) : contiguous(inp.z)
        return qwen4GDNPostKernel(
            [o, zSrc, contiguous(inp.normWeight)],
            template: [
                ("T", spec.dtype), ("Dk", g.headKDim), ("Dv", g.headVDim), ("Hk", g.numKHeads), ("Hv", g.numVHeads),
                ("NTOK", spec.steps), ("GDN_LD", spec.packedStride),
                ("PACKED_LD", isPacked), ("EPS_BITS", spec.epsBits), ("USE_SIGMOID", spec.useSigmoid),
            ],
            grid: (g.numVHeads * 128, spec.steps, spec.batch),
            threadGroup: (128, 1, 1),
            outputShapes: [[spec.batch, spec.steps, g.numVHeads, g.headVDim]],
            outputDTypes: [spec.dtype]
        )[0]
    }
}

private let qwen4GDNPreKernel = MLXFast.metalKernel(
    name: "qwen4_gdn_prefill_pre",
    inputNames: ["qkv_src", "prior_conv", "conv_w", "a_src", "b_src", "a_log", "dt_bias"],
    outputNames: ["qn", "kn", "vc", "gb", "kq", "next_conv"],
    source: Qwen4GDNGC32MSL.preSource,
    header: Qwen4GDNGC32MSL.header
)

private let qwen4GDNScanFusedKernel = MLXFast.metalKernel(
    name: "qwen4_gdn_scan_f",
    inputNames: ["state_in", "qn", "kn", "vc", "gb", "kq", "z_src", "norm_w"],
    outputNames: ["gated_out", "state_out"],
    source: Qwen4GDNGC32MSL.scanFusedSource,
    header: Qwen4GDNGC32MSL.header
)

private let qwen4GDNChunkPrep2Kernel = MLXFast.metalKernel(
    name: "qwen4_gdn_cprep2",
    inputNames: ["qn", "kn", "vc", "gb"],
    outputNames: ["U_out", "W_out", "Mo", "lgo"],
    source: Qwen4GDNGC32MSL.chunkPrep2Source,
    header: Qwen4GDNGC32MSL.header
)

private let qwen4GDNChunkState2Kernel = MLXFast.metalKernel(
    name: "qwen4_gdn_cstate2",
    inputNames: ["state_in", "qn", "kn", "U_in", "W_in", "lgo", "Mo"],
    outputNames: ["o_out", "state_out"],
    source: Qwen4GDNGC32MSL.chunkState2Source,
    header: Qwen4GDNGC32MSL.header
)

private let qwen4GDNPostKernel = MLXFast.metalKernel(
    name: "qwen4_gdn_prefill_post",
    inputNames: ["o_in", "z_src", "norm_w"],
    outputNames: ["gated_out"],
    source: Qwen4GDNGC32MSL.postSource,
    header: Qwen4GDNGC32MSL.header
)
