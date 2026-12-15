import BasaltCore
import Foundation
import MLX
import MLXNN

package final class Qwen4LAMQPackedMultiLinear {
    package let slices: [Qwen4LAMQMatrixSlice]
    package let sliceRanges: [Range<Int>]
    package let totalOutRows: Int
    package let hiddenSize: Int
    package let canDispatchGPU: Bool
    let codes: MLXArray
    let scales: MLXArray
    let biases: MLXArray
    let scaleDType: DType
    let bucketMeta: MLXArray
    let totalBlocks: Int
    let rowToGlobal: MLXArray?
    let headBias: MLXArray?
    let usesPerSliceInput: Bool
    private let dummyBias = MLXArray.zeros([8], dtype: .float32)
    private let dummyPerm = MLXArray.zeros([8], dtype: .int32)

    package init(slices: [Qwen4LAMQMatrixSlice], rowToGlobal: MLXArray? = nil, bias: MLXArray? = nil) {
        self.slices = slices
        self.hiddenSize = slices.first?.hiddenSize ?? 0
        self.rowToGlobal = rowToGlobal
        self.headBias = bias
        self.usesPerSliceInput = slices.contains { $0.rotation?.rhtBuffers != nil || $0.rotation?.preScale != nil }
        let packed = Self.buildPackedBuffers(slices: slices, hiddenSize: hiddenSize)
        self.sliceRanges = packed.ranges
        self.totalOutRows = packed.totalRows
        self.codes = packed.codes
        self.scales = packed.scales
        self.biases = packed.biases
        self.scaleDType = packed.scaleDType
        self.bucketMeta = packed.meta
        self.totalBlocks = packed.totalBlocks
        self.canDispatchGPU = packed.valid
        if packed.valid { eval(codes, scales, biases, bucketMeta, dummyBias, dummyPerm) }
    }

    package func project(_ x: MLXArray, maxSingleLaunchTokens: Int = 8) -> MLXArray {
        let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [totalOutRows]
        guard x.ndim >= 1, x.size > 0, hiddenSize > 0, x.dim(-1) == hiddenSize else {
            return MLXArray.zeros(outShape, dtype: x.dtype)
        }
        if Device.defaultDevice() == .gpu, x.dtype == .float64 {
            return Device.withDefaultDevice(.cpu) { project(x, maxSingleLaunchTokens: maxSingleLaunchTokens) }
        }
        let tokens = x.size / hiddenSize
        let supported = [DType.float16, .bfloat16, .float32].contains(x.dtype)
        guard Device.defaultDevice() == .gpu, canDispatchGPU, supported, tokens > 0, tokens <= maxSingleLaunchTokens else {
            return referenceProject(x)
        }
        return dispatchMetalProject(x, tokens: tokens, outShape: outShape)
    }

    package func referenceProject(_ x: MLXArray) -> MLXArray {
        let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [totalOutRows]
        guard x.ndim >= 1, x.size > 0, hiddenSize > 0, x.dim(-1) == hiddenSize else {
            return MLXArray.zeros(outShape, dtype: x.dtype)
        }
        let x2d = x.reshaped(x.size / hiddenSize, hiddenSize)
        let parts = slices.map { Self.projectSliceReference(x2d, slice: $0) }
        var concat = parts.count == 1 ? parts[0] : concatenated(parts, axis: -1)
        if let rowToGlobal { concat = Self.applyPermutation(concat, rowToGlobal: rowToGlobal, rows: totalOutRows) }
        if let headBias { concat = concat + headBias.asType(.float32) }
        return concat.reshaped(outShape).asType(x.dtype)
    }
}

private extension Qwen4LAMQPackedMultiLinear {
    struct PackedBuffers {
        let ranges: [Range<Int>]
        let totalRows: Int
        let codes: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        let scaleDType: DType
        let meta: MLXArray
        let totalBlocks: Int
        let valid: Bool
    }

    struct MetaPackState {
        var codeOff: UInt64 = 0
        var scaleOff: UInt64 = 0
        var rowOff: UInt64 = 0
        var blkOff: UInt64 = 0
    }

    struct SliceMetaResult {
        let words: [UInt32]
        let codesU32: MLXArray
        let scalesArr: MLXArray?
        let biasesArr: MLXArray?
        let rowStart: UInt64
    }

    static func buildPackedBuffers(slices: [Qwen4LAMQMatrixSlice], hiddenSize: Int) -> PackedBuffers {
        guard !slices.isEmpty, hiddenSize > 0, hiddenSize.isMultiple(of: 32),
              let scaleType = resolveScaleDType(slices: slices)
        else { return emptyPackedBuffers() }
        var (codeParts, scaleParts, biasParts) = ([MLXArray](), [MLXArray](), [MLXArray]())
        var (metaWords, ranges, state) = ([UInt32](), [Range<Int>](), MetaPackState())
        for (idx, slice) in slices.enumerated() {
            guard slice.hiddenSize == hiddenSize, slice.rowCount > 0,
                  let entry = encodeSliceMeta(slice: slice, idx: idx, scaleType: scaleType, state: &state)
            else { return emptyPackedBuffers() }
            ranges.append(Int(entry.rowStart) ..< Int(entry.rowStart + UInt64(slice.rowCount)))
            codeParts.append(entry.codesU32)
            if let sArr = entry.scalesArr, let bArr = entry.biasesArr {
                scaleParts.append(sArr)
                biasParts.append(bArr)
            }
            metaWords.append(contentsOf: entry.words)
        }
        return PackedBuffers(
            ranges: ranges, totalRows: Int(state.rowOff),
            codes: codeParts.count == 1 ? codeParts[0] : concatenated(codeParts, axis: 0),
            scales: scaleParts.isEmpty ? MLXArray.zeros([8], dtype: scaleType) : (scaleParts.count == 1 ? scaleParts[0] : concatenated(scaleParts, axis: 0)),
            biases: biasParts.isEmpty ? MLXArray.zeros([8], dtype: scaleType) : (biasParts.count == 1 ? biasParts[0] : concatenated(biasParts, axis: 0)),
            scaleDType: scaleType, meta: MLXArray(metaWords), totalBlocks: Int(state.blkOff), valid: true
        )
    }
}

private extension Qwen4LAMQPackedMultiLinear {
    static func emptyPackedBuffers() -> PackedBuffers {
        let (z, zs) = (MLXArray.zeros([8], dtype: .uint32), MLXArray.zeros([8], dtype: .float16))
        return PackedBuffers(ranges: [], totalRows: 0, codes: z, scales: zs, biases: zs, scaleDType: .float16, meta: z, totalBlocks: 0, valid: false)
    }

    static func resolveScaleDType(slices: [Qwen4LAMQMatrixSlice]) -> DType? {
        var resolved: DType?
        for s in slices where ![16, 17, 32].contains(s.bits) {
            guard let sc = s.scales, let bi = s.biases, sc.dtype == bi.dtype else { return nil }
            if let resolved, resolved != sc.dtype { return .float32 }
            resolved = sc.dtype
        }
        return resolved ?? .float16
    }

    static func encodeSliceMeta(
        slice: Qwen4LAMQMatrixSlice, idx: Int, scaleType: DType, state: inout MetaPackState
    ) -> SliceMetaResult? {
        let isDense = [16, 17, 32].contains(slice.bits)
        let (wpr, codesU32): (Int, MLXArray)
        if slice.bits == 32 {
            (wpr, codesU32) = (slice.hiddenSize, contiguous(slice.weight.asType(.float32)).view(dtype: .uint32).reshaped(-1))
        } else if slice.bits == 16 || slice.bits == 17 {
            let expected: DType = slice.bits == 16 ? .float16 : .bfloat16
            let wClean = slice.weight.dtype == expected ? slice.weight : slice.weight.asType(expected)
            (wpr, codesU32) = (slice.hiddenSize / 2, contiguous(wClean).view(dtype: .uint32).reshaped(-1))
        } else {
            guard [2, 3, 4, 5, 6, 8].contains(slice.bits), [32, 64, 128].contains(slice.groupSize),
                  slice.hiddenSize.isMultiple(of: slice.groupSize), slice.weight.dtype == .uint32
            else { return nil }
            (wpr, codesU32) = ((slice.hiddenSize * slice.bits) / 32, contiguous(slice.weight).reshaped(-1))
        }
        let spr = isDense ? 0 : (slice.hiddenSize / slice.groupSize)
        let rowStart = state.rowOff
        let words = packMetaWords(slice: slice, idx: idx, wpr: wpr, spr: spr, state: state)
        state.codeOff += UInt64(codesU32.size)
        state.scaleOff += UInt64(slice.rowCount) * UInt64(spr)
        state.rowOff += UInt64(slice.rowCount)
        state.blkOff += UInt64((slice.rowCount + 3) / 4)
        let sArr = isDense ? nil : contiguous(slice.scales!.asType(scaleType)).reshaped(-1)
        let bArr = isDense ? nil : contiguous(slice.biases!.asType(scaleType)).reshaped(-1)
        return SliceMetaResult(words: words, codesU32: codesU32, scalesArr: sArr, biasesArr: bArr, rowStart: rowStart)
    }

    static func packMetaWords(slice: Qwen4LAMQMatrixSlice, idx: Int, wpr: Int, spr: Int, state: MetaPackState) -> [UInt32] {
        let rc = UInt64(slice.rowCount)
        return [
            UInt32(slice.bits), UInt32(slice.groupSize), UInt32(wpr), UInt32(spr), UInt32(idx), 0,
            UInt32(truncatingIfNeeded: rc), UInt32(truncatingIfNeeded: rc >> 32),
            UInt32(truncatingIfNeeded: state.rowOff), UInt32(truncatingIfNeeded: state.rowOff >> 32),
            UInt32(truncatingIfNeeded: state.codeOff), UInt32(truncatingIfNeeded: state.codeOff >> 32),
            UInt32(truncatingIfNeeded: state.scaleOff), UInt32(truncatingIfNeeded: state.scaleOff >> 32),
            UInt32(truncatingIfNeeded: state.blkOff), UInt32(truncatingIfNeeded: state.blkOff >> 32),
        ]
    }

    func dispatchMetalProject(_ x: MLXArray, tokens: Int, outShape: [Int]) -> MLXArray {
        let x2d = contiguous(x.reshaped(tokens, hiddenSize))
        let xSlices: MLXArray = usesPerSliceInput
            ? contiguous(slices.count == 1 ? Self.transformInputForSlice(x2d, slice: slices[0]).reshaped(1, tokens, hiddenSize)
                : stacked(slices.map { Self.transformInputForSlice(x2d, slice: $0) }, axis: 0))
            : x2d.reshaped(1, tokens, hiddenSize)
        let ntg = max(1, min(512, totalBlocks))
        let params = MLXArray([UInt32(slices.count), UInt32(tokens), UInt32(hiddenSize), UInt32(totalOutRows),
                               UInt32(totalBlocks), UInt32(ntg), usesPerSliceInput ? 1 : 0, 4])
        let permBuf = rowToGlobal.flatMap { $0.size >= 8 ? contiguous($0.reshaped(-1)) : nil }
        let biasBuf = headBias.flatMap { $0.size >= 8 ? contiguous($0.reshaped(-1)) : nil }
        let (permArg, biasArg) = (permBuf ?? dummyPerm, biasBuf ?? dummyBias)
        var out = qwen4LAMQBucketHeadProjKernel(
            [xSlices, codes, scales, biases, bucketMeta, permArg, biasArg, params],
            template: [("TX", xSlices.dtype), ("TS", scaleDType), ("TO", x.dtype), ("TB", biasArg.dtype),
                       ("USE_PERM", permBuf != nil), ("HAS_BIAS", biasBuf != nil), ("SG", 4)],
            grid: (ntg * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[tokens, totalOutRows]], outputDTypes: [x.dtype]
        )[0]
        if permBuf == nil, let rowToGlobal { out = Self.applyPermutation(out, rowToGlobal: rowToGlobal, rows: totalOutRows) }
        if biasBuf == nil, let headBias { out = out + headBias.asType(out.dtype) }
        return out.reshaped(outShape)
    }

    static func applyPermutation(_ concat: MLXArray, rowToGlobal: MLXArray, rows: Int) -> MLXArray {
        var inv = [Int32](repeating: 0, count: rows)
        eval(rowToGlobal)
        for (pos, dst) in rowToGlobal.asArray(Int32.self).enumerated() where Int(dst) >= 0 && Int(dst) < rows { inv[Int(dst)] = Int32(pos) }
        return concat.take(MLXArray(inv), axis: -1)
    }

    static func transformInputForSlice(_ x2d: MLXArray, slice: Qwen4LAMQMatrixSlice) -> MLXArray {
        if let rht = slice.rotation?.rhtBuffers { return FusedKroneckerRHT.forward(x2d, buffers: rht, outputDType: x2d.dtype) }
        if let pre = slice.rotation?.preScale, let blk = slice.rotation?.hadamardBlock, blk > 0 {
            return MACaQFusedKernels.blockHadamard(x2d, scaleVector: pre, blockSize: blk)
        }
        return x2d
    }

    static func projectSliceReference(_ x2d: MLXArray, slice: Qwen4LAMQMatrixSlice) -> MLXArray {
        let xIn = transformInputForSlice(x2d, slice: slice)
        if [16, 17, 32].contains(slice.bits) {
            return matmul(xIn.dtype == slice.weight.dtype ? xIn : xIn.asType(slice.weight.dtype), slice.weight.T).asType(.float32)
        }
        let sc = slice.scales!
        let aligned = sc.dtype.isFloatingPoint && xIn.dtype != sc.dtype ? xIn.asType(sc.dtype) : xIn
        return quantizedMM(aligned, slice.weight, scales: sc, biases: slice.biases,
                           transpose: true, groupSize: slice.groupSize, bits: slice.bits, mode: .affine).asType(.float32)
    }
}

package enum Qwen4LAMQFusedStages {
    static let supportedTypes: Set<DType> = [.float32, .float16, .bfloat16]
    package typealias GDNPrepOutput = Qwen4LAMQGDNPrepOutput
    package typealias AttnPrepOutput = Qwen4LAMQAttnPrepOutput
    package typealias PLEStageOutput = Qwen4LAMQPLEStageOutput
    package typealias HCMixOutput = Qwen4LAMQHCMixOutput

    package static func packQKVZ(gdn: Qwen4GatedDeltaNet) -> Qwen4LAMQPackedMultiLinear? {
        guard let qkv = Qwen4LAMQMatrixSlice.fromLinear(gdn.inProjQKV),
              let z = Qwen4LAMQMatrixSlice.fromLinear(gdn.inProjZ) else { return nil }
        return Qwen4LAMQPackedMultiLinear(slices: [qkv, z])
    }

    package static func fusedQKVZLinear(
        x: MLXArray, gdn: Qwen4GatedDeltaNet, packed: Qwen4LAMQPackedMultiLinear? = nil
    ) -> (qkv: MLXArray, z: MLXArray) {
        let (b, s) = (x.dim(0), x.dim(1))
        if let stage = packed ?? packQKVZ(gdn: gdn), stage.canDispatchGPU {
            let combined = stage.project(x)
            let qkvEnd = stage.sliceRanges[0].upperBound
            return (combined[.ellipsis, ..<qkvEnd], combined[.ellipsis, qkvEnd...].reshaped(b, s, gdn.numVHeads, gdn.headVDim))
        }
        return (gdn.inProjQKV(x), gdn.inProjZ(x).reshaped(b, s, gdn.numVHeads, gdn.headVDim))
    }

    package static func fusedGDNSplitNormPrep(_ inp: Qwen4LAMQGDNPrepInputs, outDType: DType = .float32) -> GDNPrepOutput {
        let (b, t, cd) = (inp.mixedQKV.dim(0), inp.mixedQKV.dim(1), inp.mixedQKV.dim(2))
        let stLen = max(0, inp.kernelSize - 1)
        let stateOK = inp.convState.map { $0.shape == [b, stLen, cd] && $0.dtype == inp.mixedQKV.dtype } ?? true
        guard Device.defaultDevice() == .gpu, supportedTypes.contains(inp.mixedQKV.dtype),
              supportedTypes.contains(inp.convWeight.dtype), supportedTypes.contains(outDType),
              stateOK, b > 0, t > 0, stLen >= 1, inp.headKDim > 0, inp.headVDim > 0,
              cd == inp.numKHeads * inp.headKDim * 2 + inp.numVHeads * inp.headVDim,
              inp.convWeight.shape == [cd, inp.kernelSize, 1],
              inp.aIn.shape == [b, t, inp.numVHeads], inp.bIn.shape == [b, t, inp.numVHeads],
              inp.aExpNeg.size == inp.numVHeads, inp.dtBias.size == inp.numVHeads
        else { return fallbackGDNSplitNormPrep(inp, outDType: outDType) }
        let dims = MLXArray([UInt32(inp.numKHeads), UInt32(inp.numVHeads), UInt32(inp.headKDim), UInt32(inp.headVDim),
                             UInt32(inp.kernelSize), UInt32(cd), UInt32(b), UInt32(t)])
        let outs = qwen4LAMQGDNPreBatchKernel(
            [contiguous(inp.mixedQKV), inp.convState.map { contiguous($0) } ?? contiguous(inp.mixedQKV),
             contiguous(inp.convWeight.reshaped(cd, inp.kernelSize)), contiguous(inp.aIn), contiguous(inp.bIn),
             inp.aExpNeg, inp.dtBias, dims],
            template: [("T", inp.mixedQKV.dtype), ("TOUT", outDType), ("HAS_PRIOR", inp.convState != nil)],
            grid: (32, 2 * inp.numKHeads + inp.numVHeads, b * t), threadGroup: (32, 1, 1),
            outputShapes: [[b, t, inp.numKHeads, inp.headKDim], [b, t, inp.numKHeads, inp.headKDim],
                           [b, t, inp.numVHeads, inp.headVDim], [b, stLen, cd], [b, t, inp.numVHeads], [b, t, inp.numVHeads]],
            outputDTypes: [outDType, outDType, inp.mixedQKV.dtype, inp.mixedQKV.dtype, .float32, .float32]
        )
        return GDNPrepOutput(q: outs[0], k: outs[1], v: outs[2], nextConvState: outs[3], decayG: outs[4], beta: outs[5])
    }

    package static func fusedAttnQKVNormPrep(_ inp: Qwen4LAMQAttnPrepInputs) -> AttnPrepOutput {
        let (b, t) = (inp.qRaw.dim(0), inp.qRaw.dim(1))
        let vOut = inp.vRaw.reshaped(b, t, inp.numKVHeads, inp.headDim).transposed(0, 2, 1, 3)
        guard Device.defaultDevice() == .gpu, supportedTypes.contains(inp.qRaw.dtype),
              inp.qRaw.dtype == inp.kRaw.dtype, b > 0, t > 0, inp.headDim > 0,
              inp.qRaw.dim(2) == inp.numHeads * inp.headDim * 2, inp.kRaw.dim(2) == inp.numKVHeads * inp.headDim,
              inp.qNormWeight.size == inp.headDim, inp.kNormWeight.size == inp.headDim
        else { return fallbackAttnQKVNormPrep(inp, vOut: vOut) }
        let dims = MLXArray([UInt32(inp.numHeads), UInt32(inp.numKVHeads), UInt32(inp.headDim), UInt32(t), inp.eps.bitPattern, 0, 0, 0])
        let outs = qwen4LAMQAttnQKVNormKernel(
            [contiguous(inp.qRaw), contiguous(inp.kRaw), inp.qNormWeight, inp.kNormWeight, dims],
            template: [("T", inp.qRaw.dtype)], grid: (32, inp.numHeads + inp.numKVHeads, b * t), threadGroup: (32, 1, 1),
            outputShapes: [[b, inp.numHeads, t, inp.headDim], [b, inp.numKVHeads, t, inp.headDim], [b, t, inp.numHeads * inp.headDim]],
            outputDTypes: [inp.qRaw.dtype, inp.kRaw.dtype, inp.qRaw.dtype]
        )
        return AttnPrepOutput(q: outs[0], k: outs[1], v: vOut, gate: outs[2])
    }
}

extension Qwen4LAMQFusedStages {
    private static func fallbackGDNSplitNormPrep(_ inp: Qwen4LAMQGDNPrepInputs, outDType: DType) -> GDNPrepOutput {
        let (b, t, cd) = (inp.mixedQKV.dim(0), inp.mixedQKV.dim(1), inp.mixedQKV.dim(2))
        let stLen = max(0, inp.kernelSize - 1)
        let cat = stLen > 0 ? concatenated([inp.convState ?? MLXArray.zeros([b, stLen, cd], dtype: inp.mixedQKV.dtype), inp.mixedQKV], axis: 1) : inp.mixedQKV
        let nextState = stLen > 0 ? cat[0..., (cat.dim(1) - stLen)..., 0...] : MLXArray.zeros([b, 0, cd], dtype: inp.mixedQKV.dtype)
        let w = inp.convWeight.reshaped(cd, inp.kernelSize).asType(.float32)
        var acc = MLXArray.zeros([b, t, cd], dtype: .float32)
        for ki in 0 ..< inp.kernelSize { acc = acc + cat[0..., ki ..< (ki + t), 0...].asType(.float32) * w[0..., ki].reshaped(1, 1, cd) }
        let parts = MLX.split(silu(acc).asType(inp.mixedQKV.dtype), indices: [inp.numKHeads * inp.headKDim, 2 * inp.numKHeads * inp.headKDim], axis: -1)
        let qRaw = parts[0].reshaped(b, t, inp.numKHeads, inp.headKDim).asType(.float32)
        let kRaw = parts[1].reshaped(b, t, inp.numKHeads, inp.headKDim).asType(.float32)
        return GDNPrepOutput(
            q: (qRaw * rsqrt((qRaw * qRaw).sum(axis: -1, keepDims: true) + 1e-6) * pow(Float(inp.headKDim), -0.5)).asType(outDType),
            k: (kRaw * rsqrt((kRaw * kRaw).sum(axis: -1, keepDims: true) + 1e-6)).asType(outDType),
            v: parts[2].reshaped(b, t, inp.numVHeads, inp.headVDim), nextConvState: nextState,
            decayG: exp(inp.aExpNeg.asType(.float32) * softplus(inp.aIn.asType(.float32) + inp.dtBias.asType(.float32))),
            beta: sigmoid(inp.bIn.asType(.float32))
        )
    }

    private static func fallbackAttnQKVNormPrep(_ inp: Qwen4LAMQAttnPrepInputs, vOut: MLXArray) -> AttnPrepOutput {
        let (b, t) = (inp.qRaw.dim(0), inp.qRaw.dim(1))
        let qSplit = inp.qRaw.reshaped(b, t, inp.numHeads, inp.headDim * 2)
        let qNormed = rmsGroupRef(qSplit[.ellipsis, ..<inp.headDim], weight: inp.qNormWeight, groupSize: inp.headDim, eps: inp.eps).transposed(0, 2, 1, 3)
        let kNormed = rmsGroupRef(inp.kRaw.reshaped(b, t, inp.numKVHeads, inp.headDim), weight: inp.kNormWeight, groupSize: inp.headDim, eps: inp.eps).transposed(0, 2, 1, 3)
        return AttnPrepOutput(q: qNormed, k: kNormed, v: vOut, gate: qSplit[.ellipsis, inp.headDim...].reshaped(b, t, inp.numHeads * inp.headDim))
    }

    package static func packPLEKV(block: Qwen4MoePLEBlock) -> Qwen4LAMQPackedMultiLinear? {
        guard let kSlice = Qwen4LAMQMatrixSlice.fromLinear(block.keyProj),
              let vSlice = Qwen4LAMQMatrixSlice.fromLinear(block.valueProj) else { return nil }
        return Qwen4LAMQPackedMultiLinear(slices: [kSlice, vSlice])
    }

    package static func fusedPLEStage(
        hyperStates: MLXArray, embeddings: MLXArray, block: Qwen4MoePLEBlock,
        priorConvState: MLXArray?, kvPacked: Qwen4LAMQPackedMultiLinear? = nil
    ) -> PLEStageOutput {
        let emb = embeddings.dtype == hyperStates.dtype ? embeddings : embeddings.asType(hyperStates.dtype)
        let (kRaw, val): (MLXArray, MLXArray)
        if let stage = kvPacked ?? packPLEKV(block: block), stage.canDispatchGPU {
            let kv = stage.project(emb)
            let split = stage.sliceRanges[0].upperBound
            (kRaw, val) = (kv[.ellipsis, ..<split], kv[.ellipsis, split...])
        } else {
            (kRaw, val) = (block.keyProj(emb), block.valueProj(emb))
        }
        let mid = fusedPLENormGateNorm(Qwen4LAMQPLENormGateInputs(
            kRaw: kRaw, value: val, hyperStates: hyperStates,
            normKeyWeight: block.normKey.weight, normQueryWeight: block.normQuery.weight, normConvWeight: block.normConv.weight,
            hcCount: block.hcCount, hiddenSize: block.hiddenSize, eps: block.normKey.eps
        ))
        return fusedPLEDilatedConvSiluAdd(Qwen4LAMQPLEConvInputs(
            gated: mid.gated, convIn: mid.convIn, priorState: priorConvState,
            convWeight: block.conv1d.weight, kernelSize: block.conv1d.weight.dim(1), dilation: block.conv1d.dilation
        ))
    }

    package static func fusedPLENormGateNorm(_ inp: Qwen4LAMQPLENormGateInputs) -> (gated: MLXArray, convIn: MLXArray) {
        let (b, t, hcH) = (inp.hyperStates.dim(0), inp.hyperStates.dim(1), inp.hcCount * inp.hiddenSize)
        guard Device.defaultDevice() == .gpu, supportedTypes.contains(inp.hyperStates.dtype),
              b > 0, t > 0, inp.hcCount > 0, inp.hiddenSize > 0,
              inp.kRaw.shape == [b, t, hcH], inp.hyperStates.shape == [b, t, hcH], inp.value.shape == [b, t, inp.hiddenSize],
              inp.normKeyWeight.size == hcH, inp.normQueryWeight.size == hcH, inp.normConvWeight.size == hcH
        else { return fallbackPLENormGateNorm(inp) }
        let invSqrtH = Float(1.0 / Double(inp.hiddenSize).squareRoot())
        let dims = MLXArray([UInt32(b), UInt32(t), UInt32(inp.hcCount), UInt32(inp.hiddenSize), inp.eps.bitPattern, invSqrtH.bitPattern, 0, 0])
        let outs = qwen4LAMQPLENormGateNormKernel(
            [contiguous(inp.kRaw), contiguous(inp.value), contiguous(inp.hyperStates),
             inp.normKeyWeight, inp.normQueryWeight, inp.normConvWeight, dims],
            template: [("T", inp.hyperStates.dtype), ("TG", 128), ("NSG", 4)],
            grid: (128, b * t * inp.hcCount, 1), threadGroup: (128, 1, 1),
            outputShapes: [[b, t, hcH], [b, t, hcH]], outputDTypes: [inp.hyperStates.dtype, inp.hyperStates.dtype]
        )
        return (outs[0], outs[1])
    }

    package static func fusedPLEDilatedConvSiluAdd(_ inp: Qwen4LAMQPLEConvInputs) -> PLEStageOutput {
        let (b, t, c) = (inp.convIn.dim(0), inp.convIn.dim(1), inp.convIn.dim(2))
        let stLen = max(0, (inp.kernelSize - 1) * inp.dilation)
        let priorOK = inp.priorState.map { $0.shape == [b, stLen, c] } ?? true
        guard Device.defaultDevice() == .gpu, supportedTypes.contains(inp.convIn.dtype), priorOK,
              b > 0, t > 0, c > 0, inp.kernelSize >= 2, inp.dilation >= 1, stLen > 0,
              inp.gated.shape == [b, t, c], inp.convWeight.shape == [c, inp.kernelSize, 1]
        else { return fallbackPLEDilatedConvSiluAdd(inp) }
        let dims = MLXArray([UInt32(b), UInt32(t), UInt32(c), UInt32(inp.kernelSize), UInt32(inp.dilation), UInt32(stLen), inp.priorState != nil ? 1 : 0, 0])
        let tgX = min(256, max(32, ((c + 31) / 32) * 32))
        let outs = qwen4LAMQPLEConvSiluAddKernel(
            [contiguous(inp.gated), contiguous(inp.convIn), contiguous(inp.priorState ?? inp.convIn), inp.convWeight.reshaped(c, inp.kernelSize), dims],
            template: [("T", inp.convIn.dtype)], grid: (((c + tgX - 1) / tgX) * tgX, b * t, 1), threadGroup: (tgX, 1, 1),
            outputShapes: [[b, t, c], [b, stLen, c]], outputDTypes: [inp.convIn.dtype, inp.convIn.dtype]
        )
        return PLEStageOutput(output: outs[0], nextConvState: outs[1])
    }
}

extension Qwen4LAMQFusedStages {
    private static func fallbackPLENormGateNorm(_ inp: Qwen4LAMQPLENormGateInputs) -> (gated: MLXArray, convIn: MLXArray) {
        let (b, t, dtype) = (inp.hyperStates.dim(0), inp.hyperStates.dim(1), inp.hyperStates.dtype)
        let kNorm = rmsGroupRef(inp.kRaw, weight: inp.normKeyWeight, groupSize: inp.hiddenSize, eps: inp.eps).reshaped(b, t, inp.hcCount, inp.hiddenSize)
        let qNorm = rmsGroupRef(inp.hyperStates, weight: inp.normQueryWeight, groupSize: inp.hiddenSize, eps: inp.eps).reshaped(b, t, inp.hcCount, inp.hiddenSize)
        let gate = (kNorm.asType(.float32) * qNorm.asType(.float32)).sum(axis: -1, keepDims: true) / Float(inp.hiddenSize).squareRoot()
        let gated = (sigmoid(sqrt(maximum(abs(gate), Float(1e-6))) * sign(gate)) * inp.value.asType(.float32).expandedDimensions(axis: -2))
            .asType(dtype).reshaped(b, t, inp.hcCount * inp.hiddenSize)
        return (gated, rmsGroupRef(gated, weight: inp.normConvWeight, groupSize: inp.hiddenSize, eps: inp.eps))
    }

    private static func fallbackPLEDilatedConvSiluAdd(_ inp: Qwen4LAMQPLEConvInputs) -> PLEStageOutput {
        let (b, t, c) = (inp.convIn.dim(0), inp.convIn.dim(1), inp.convIn.dim(2))
        let stLen = max(0, (inp.kernelSize - 1) * inp.dilation)
        let cat = stLen > 0 ? concatenated([inp.priorState ?? MLXArray.zeros([b, stLen, c], dtype: inp.convIn.dtype), inp.convIn], axis: 1) : inp.convIn
        let nextState = stLen > 0 ? cat[0..., (cat.dim(1) - stLen)..., 0...] : MLXArray.zeros([b, 0, c], dtype: inp.convIn.dtype)
        let w = inp.convWeight.reshaped(c, inp.kernelSize).asType(.float32)
        var acc = MLXArray.zeros([b, t, c], dtype: .float32)
        for ki in 0 ..< inp.kernelSize { acc = acc + cat[0..., (ki * inp.dilation) ..< (ki * inp.dilation + t), 0...].asType(.float32) * w[0..., ki].reshaped(1, 1, c) }
        return PLEStageOutput(output: inp.gated + silu(acc).asType(inp.convIn.dtype), nextConvState: nextState)
    }

    private static func rmsGroupRef(_ x: MLXArray, weight: MLXArray, groupSize: Int, eps: Float) -> MLXArray {
        let groups = x.dim(-1) / groupSize
        let xf = x.asType(.float32).reshaped(Array(x.shape.dropLast()) + [groups, groupSize])
        return ((xf * rsqrt((xf * xf).mean(axis: -1, keepDims: true) + eps)).reshaped(x.shape) * (1.0 + weight.asType(.float32))).asType(x.dtype)
    }

    package static func fusedHCMix(
        _ hyperInput: MLXArray, hc: Qwen4GatedResidual,
        downPacked: Qwen4LAMQPackedMultiLinear? = nil, upPacked: Qwen4LAMQPackedMultiLinear? = nil
    ) -> HCMixOutput {
        let (b, t, hcCount, h) = (hyperInput.dim(0), hyperInput.dim(1), hc.hcCount, hc.hiddenSize)
        let invHC = 1.0 / Float(hcCount)
        let (normed, injDirect) = hcNormAndInject(hyperInput, hc: hc)
        let downIn = downPacked?.project(normed) ?? hc.inputMixWeightDown(normed)
        let mixW = Qwen4FusedOps.siluScaleGPU(downIn, scale: invHC) ?? silu(downIn * invHC)
        let upRaw = upPacked?.project(mixW) ?? hc.inputMixWeightUp(mixW)
        let mixed = hcMixReduce(upOut: upRaw, normed: normed, hcCount: hcCount, hiddenSize: h).reshaped(b, t, h)
        let inj: MLXArray? = injDirect ?? hc.blockInjectWeight.map {
            let raw = $0(normed)
            return Qwen4FusedOps.scaledTwoSigmoidGPU(raw, scale: invHC) ?? (2.0 * sigmoid(raw * invHC))
        }
        return HCMixOutput(mixed: mixed, injectionWeights: inj)
    }

    package static func fusedHCCombine(hyperInput: MLXArray, sublayerOutput: MLXArray, injectionWeights: MLXArray) -> MLXArray {
        Qwen4GatedResidual.combine(hyperInput: hyperInput, sublayerOutput: sublayerOutput, injectionWeights: injectionWeights)
    }

    private static func hcNormAndInject(_ hyperInput: MLXArray, hc: Qwen4GatedResidual) -> (MLXArray, MLXArray?) {
        let hcH = hc.hcCount * hc.hiddenSize
        let rows = hyperInput.size / max(1, hcH)
        let denseInj = hc.blockInjectWeight.flatMap { type(of: $0) == Linear.self && $0.bias == nil && $0.weight.shape == [hc.hcCount, hcH] ? $0.weight : nil }
        guard Device.defaultDevice() == .gpu, supportedTypes.contains(hyperInput.dtype),
              rows > 0, hc.hcCount >= 1, hc.hcCount <= 8, hc.hiddenSize > 0, hc.hcNorm.weight.size == hcH
        else { return (hc.hcNorm(hyperInput), nil) }
        let dims = MLXArray([UInt32(rows), UInt32(hc.hcCount), UInt32(hc.hiddenSize), hc.hcNorm.eps.bitPattern, (1.0 / Float(hc.hcCount)).bitPattern, denseInj != nil ? 1 : 0, 0, 0])
        let outs = qwen4LAMQHCNormInjectKernel(
            [contiguous(hyperInput.reshaped(rows, hcH)), hc.hcNorm.weight, denseInj ?? MLXArray.zeros([8], dtype: hyperInput.dtype), dims],
            template: [("T", hyperInput.dtype), ("TG", 128), ("NSG", 4)], grid: (128, rows, 1), threadGroup: (128, 1, 1),
            outputShapes: [[rows, hcH], [rows, hc.hcCount]], outputDTypes: [hyperInput.dtype, hyperInput.dtype]
        )
        let injOut = denseInj != nil ? outs[1].reshaped(Array(hyperInput.shape.dropLast()) + [hc.hcCount]) : nil
        return (outs[0].reshaped(hyperInput.shape), injOut)
    }

    private static func hcMixReduce(upOut: MLXArray, normed: MLXArray, hcCount: Int, hiddenSize: Int) -> MLXArray {
        let rows = normed.size / max(1, hcCount * hiddenSize)
        guard Device.defaultDevice() == .gpu, supportedTypes.contains(normed.dtype), rows > 0, hcCount > 0, hiddenSize > 0 else {
            return (sigmoid(upOut.asType(.float32)).reshaped(rows, hcCount, hiddenSize)
                * normed.asType(.float32).reshaped(rows, hcCount, hiddenSize)).mean(axis: -2).asType(normed.dtype)
        }
        let dims = MLXArray([UInt32(rows), UInt32(hcCount), UInt32(hiddenSize), (1.0 / Float(hcCount)).bitPattern, 0, 0, 0, 0])
        let tgX = min(256, max(32, ((hiddenSize + 31) / 32) * 32))
        return qwen4LAMQHCMixKernel(
            [contiguous(upOut.reshaped(rows, hcCount * hiddenSize)), contiguous(normed.reshaped(rows, hcCount * hiddenSize)), dims],
            template: [("T", normed.dtype)], grid: (((hiddenSize + tgX - 1) / tgX) * tgX, rows, 1), threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, hiddenSize]], outputDTypes: [normed.dtype]
        )[0]
    }
}

extension Qwen4LAMQFusedStages {
    private struct BatchedRHTSpec {
        let x: MLXArray
        let width: Int
        let nVec: Int
        let expertIds: MLXArray
        let signs: MLXArray
        let mask: MLXArray?
        let transpose: Bool
        let applySwiGLU: Bool
        let outShape: [Int]
    }

    package static func batchedExpertRHT(
        _ x: MLXArray, expertIds: MLXArray, signs: MLXArray, mask: MLXArray? = nil, transpose: Bool = false
    ) -> MLXArray {
        let n = x.dim(-1)
        let nVec = x.size / max(1, n)
        guard nVec > 0, n > 0 else { return x }
        return dispatchBatchedRHT(BatchedRHTSpec(
            x: x, width: n, nVec: nVec, expertIds: expertIds, signs: signs,
            mask: mask, transpose: transpose, applySwiGLU: false, outShape: x.shape
        ))
    }

    package static func fusedSwiGLUBatchedExpertRHT(
        _ gateUp: MLXArray, expertIds: MLXArray, signs: MLXArray, mask: MLXArray? = nil
    ) -> MLXArray {
        let twoN = gateUp.dim(-1)
        let n = twoN / 2
        let nVec = gateUp.size / max(1, twoN)
        let outShape = Array(gateUp.shape.dropLast()) + [n]
        guard nVec > 0, twoN == n * 2, n > 0 else { return MLXArray.zeros(outShape, dtype: gateUp.dtype) }
        return dispatchBatchedRHT(BatchedRHTSpec(
            x: gateUp, width: n, nVec: nVec, expertIds: expertIds, signs: signs,
            mask: mask, transpose: false, applySwiGLU: true, outShape: outShape
        ))
    }

    private static func canDispatchBatchedRHT(_ spec: BatchedRHTSpec, numExperts: Int) -> SylvesterPaleyFactorization? {
        let signsValid = spec.signs.ndim == 1 ? spec.signs.size == spec.width : (spec.signs.ndim == 2 && spec.signs.dim(1) == spec.width && numExperts > 0)
        let maskValid = spec.mask.map { $0.size >= numExperts } ?? true
        guard Device.defaultDevice() == .gpu, supportedTypes.contains(spec.x.dtype),
              signsValid, maskValid, spec.width <= 4096
        else { return nil }
        return SylvesterPaleyRHTCore.factorize(spec.width)
    }

    private static func dispatchBatchedRHT(_ spec: BatchedRHTSpec) -> MLXArray {
        if Device.defaultDevice() == .gpu, [spec.x.dtype, spec.signs.dtype].contains(.float64) {
            return Device.withDefaultDevice(.cpu) { dispatchBatchedRHT(spec) }
        }
        let numExperts = spec.signs.ndim >= 2 ? spec.signs.dim(0) : 1
        guard let fact = canDispatchBatchedRHT(spec, numExperts: numExperts) else { return fallbackBatchedRHT(spec) }
        let useExpIds = spec.signs.ndim >= 2 && spec.expertIds.size == spec.nVec
        let pmArr = fact.isPowerOfTwo ? MLXArray([Float](repeating: 1, count: 8)) : MLXArray(spec.transpose ? fact.bTranspose : fact.bMatrix)
        let maskArr = spec.mask.map { contiguous($0.asType(.uint32).reshaped(-1)) } ?? MLXArray([UInt32](repeating: 1, count: 8))
        let dims = MLXArray([
            UInt32(spec.width), UInt32(fact.isPowerOfTwo ? spec.width : fact.aDim), UInt32(fact.isPowerOfTwo ? 1 : fact.bDim),
            UInt32(numExperts), UInt32(spec.nVec), spec.mask != nil ? 1 : 0, spec.transpose ? 1 : 0, useExpIds ? 1 : 0
        ])
        let out = qwen4LAMQBatchedExpertRHTKernel(
            [contiguous(spec.x.reshaped(spec.nVec, spec.applySwiGLU ? 2 * spec.width : spec.width)),
             contiguous(spec.expertIds.asType(.int32).reshaped(-1)),
             contiguous(spec.signs.asType(.float32).reshaped(numExperts, spec.width)), pmArr, maskArr, dims],
            template: [("T", spec.x.dtype), ("TO", spec.x.dtype), ("SWIGLU", spec.applySwiGLU ? 1 : 0)],
            grid: (256, spec.nVec, 1), threadGroup: (256, 1, 1),
            outputShapes: [[spec.nVec, spec.width]], outputDTypes: [spec.x.dtype]
        )[0]
        return out.reshaped(spec.outShape)
    }

    private static func fallbackBatchedRHT(_ spec: BatchedRHTSpec) -> MLXArray {
        let baseX: MLXArray
        if spec.applySwiGLU {
            let split = spec.x.reshaped(spec.nVec, 2 * spec.width)
            baseX = (silu(split[0..., ..<spec.width].asType(.float32)) * split[0..., spec.width...].asType(.float32)).asType(spec.x.dtype)
        } else {
            baseX = spec.x.reshaped(spec.nVec, spec.width)
        }
        let numExperts = spec.signs.ndim >= 2 ? spec.signs.dim(0) : 1
        let signRows = spec.signs.asType(.float32).reshaped(numExperts, spec.width)
        let eids = spec.expertIds.asType(.int32).reshaped(spec.nVec)
        eval(eids)
        let eidHost = eids.asArray(Int32.self)
        let maskHost: [Bool]? = spec.mask.map { m in eval(m); return m.asType(.bool).reshaped(-1).asArray(Bool.self) }
        let rows = (0 ..< spec.nVec).map { v -> MLXArray in
            let eid = Int(eidHost[v])
            guard eid >= 0, eid < numExperts else { return MLXArray.zeros([1, spec.width], dtype: spec.x.dtype) }
            let row = baseX[v ..< (v + 1)]
            if let maskHost, eid < maskHost.count, !maskHost[eid] { return row }
            let s = signRows[eid]
            return spec.transpose ? SylvesterPaleyRHT.inverse(row, signs: s, outputDType: spec.x.dtype)
                : SylvesterPaleyRHT.forward(row, signs: s, outputDType: spec.x.dtype)
        }
        return (rows.count == 1 ? rows[0] : concatenated(rows, axis: 0)).reshaped(spec.outShape)
    }
}
