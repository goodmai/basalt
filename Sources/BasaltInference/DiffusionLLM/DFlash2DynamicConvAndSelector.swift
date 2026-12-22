import BasaltCore
import Foundation
import MLX
import MLXNN

public final class DFlash2DynamicConv2Tap: Module {
    public let hiddenSize: Int
    public let groupSize: Int
    public let numGroups: Int

    @ParameterInfo(key: "base_kernel") public var baseKernel: MLXArray
    @ModuleInfo(key: "kernel_projection") public var kernelProjection: Linear

    public init(hiddenSize: Int, groupSize: Int = 16) {
        let safeHidden = max(1, hiddenSize)
        let safeGroup = (groupSize > 0 && safeHidden.isMultiple(of: groupSize)) ? groupSize : 1
        let groups = safeHidden / safeGroup
        self.hiddenSize = safeHidden
        self.groupSize = safeGroup
        self.numGroups = groups
        var host = [Float](repeating: 0, count: 4 * safeHidden)
        for c in 0 ..< safeHidden {
            host[c] = 1.0
            host[2 * safeHidden + c] = 1.0
        }
        self._baseKernel.wrappedValue = MLXArray(host, [2, 2, safeHidden])
        self._kernelProjection.wrappedValue = Linear(safeHidden, 4 * groups, bias: false)
        super.init()
    }

    public func projectDynamicKernels(_ x: MLXArray) -> MLXArray {
        kernelProjection(x)
    }

    public func applyBranch(
        _ x: MLXArray,
        branch: Int,
        dyn: MLXArray,
        residual: MLXArray? = nil,
        useMetalKernel: Bool = true
    ) -> MLXArray {
        let branchBase = baseKernel[branch]
        if useMetalKernel,
           let gpuOut = DFlash2MetalKernels.conv(DFlash2MetalKernels.ConvInputs(
               x: x, dyn: dyn, base: branchBase, residual: residual, groupSize: groupSize, branch: branch
           )) {
            return gpuOut
        }
        return applyBranchReference(x, branch: branch, dyn: dyn, residual: residual)
    }

    public func applyBranchReference(
        _ x: MLXArray,
        branch: Int,
        dyn: MLXArray,
        residual: MLXArray? = nil
    ) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let branchOffset = branch == 0 ? 0 : 2 * numGroups
        let dynSlice = dyn[0..., 0..., branchOffset ..< (branchOffset + 2 * numGroups)]
            .reshaped(batch, length, 2, numGroups, 1)
        let expanded = MLX.broadcast(dynSlice, to: [batch, length, 2, numGroups, groupSize])
            .reshaped(batch, length, 2, hiddenSize)
        let k = baseKernel[branch].asType(.float32).reshaped(1, 1, 2, hiddenSize) + expanded.asType(.float32)
        let xF32 = x.asType(.float32)
        var acc = k[0..., 0..., 0, 0...] * xF32
        if length > 1 {
            let shifted = concatenated([
                MLXArray.zeros([batch, 1, hiddenSize], dtype: .float32),
                xF32[0..., ..<(length - 1), 0...],
            ], axis: 1)
            acc = acc + k[0..., 0..., 1, 0...] * shifted
        }
        let out = residual.map { $0.asType(.float32) + acc } ?? acc
        return out.asType(x.dtype)
    }
}

public final class DFlash2CandidateSelector: Module {
    public let vocabSize: Int
    public let rank: Int
    public let topK: Int
    public private(set) var q4CodebookEnabled: Bool = false

    @ParameterInfo(key: "predecessor_codebook") public var predecessorCodebook: MLXArray
    @ParameterInfo(key: "successor_codebook") public var successorCodebook: MLXArray
    @ModuleInfo(key: "hidden_projection") public var hiddenProjection: Linear

    public init(vocabSize: Int, hiddenSize: Int, rank: Int = 256, topK: Int = 16) {
        let safeVocab = max(1, vocabSize)
        let clampedRank = max(Self.rankAlignment, min(rank, Self.maxRank))
        let safeRank = ((clampedRank + 31) / 32) * 32
        self.vocabSize = safeVocab
        self.rank = safeRank
        self.topK = max(1, min(Self.maxTopK, min(topK, safeVocab)))
        self._predecessorCodebook.wrappedValue = MLXArray.zeros([safeVocab, safeRank], dtype: .bfloat16)
        self._successorCodebook.wrappedValue = MLXArray.zeros([safeVocab, safeRank], dtype: .bfloat16)
        self._hiddenProjection.wrappedValue = Linear(hiddenSize, safeRank, bias: false)
        super.init()
    }

    public func setQ4Codebooks(predecessorQ4: MLXArray, successorQ4: MLXArray) {
        update(parameters: ModuleParameters.unflattened([
            "predecessor_codebook": predecessorQ4,
            "successor_codebook": successorQ4
        ]))
        q4CodebookEnabled = true
    }

    public func select(
        seedToken: MLXArray,
        hidden: MLXArray,
        unaryLogits: MLXArray,
        vocabMap: MLXArray? = nil,
        useMetalKernel: Bool = true
    ) -> (tokens: MLXArray, probs: MLXArray) {
        let rows = unaryLogits.dim(1)
        let logits2D = unaryLogits[0]
        let k = min(topK, logits2D.dim(1))
        let topCandidates: (values: MLXArray, tokens: MLXArray)
        if useMetalKernel,
           let gpuTopK = DFlash2MetalKernels.topK16(logits: logits2D, vocabMap: vocabMap, k: k) {
            topCandidates = gpuTopK
        } else {
            topCandidates = referenceTopK(logits2D: logits2D.asType(.float32), vocabMap: vocabMap, k: k)
        }
        let hp = hiddenProjection(hidden[0])[0 ..< rows, 0...]
        let seedVal = seedToken.reshaped(1).asType(.int32)
        let isQ4 = q4CodebookEnabled || predecessorCodebook.dtype == .uint8
        if useMetalKernel,
           let gpuSel = DFlash2MetalKernels.selectCoupled(
               DFlash2MetalKernels.SelectCoupledRequest(
                   hiddenProj: hp,
                   unaryValues: topCandidates.values,
                   candidateTokens: topCandidates.tokens,
                   predecessorCodebook: predecessorCodebook,
                   successorCodebook: successorCodebook,
                   anchorToken: seedVal,
                   rank: rank,
                   isQ4: isQ4
               )
           ) {
            return (gpuSel.tokens.reshaped(1, rows), gpuSel.probs.reshaped(1, rows))
        }
        return selectReference(
            seedToken: seedVal,
            hiddenProj: hp,
            unaryValues: topCandidates.values,
            candidateTokens: topCandidates.tokens,
            isQ4: isQ4
        )
    }

    public func referenceTopK(
        logits2D: MLXArray,
        vocabMap: MLXArray?,
        k: Int
    ) -> (values: MLXArray, tokens: MLXArray) {
        let order = MLX.argSort(-logits2D, axis: -1)[0..., ..<k].asType(.int32)
        let vals = takeAlong(logits2D, order, axis: -1)
        let mapped = vocabMap.map { $0.take(order, axis: 0).asType(.int32) } ?? order
        return (vals, mapped)
    }

    public func selectReference(
        seedToken: MLXArray,
        hiddenProj: MLXArray,
        unaryValues: MLXArray,
        candidateTokens: MLXArray,
        isQ4: Bool
    ) -> (tokens: MLXArray, probs: MLXArray) {
        let predF32 = decodeCodebook(predecessorCodebook, isQ4: isQ4)
        let succF32 = decodeCodebook(successorCodebook, isQ4: isQ4)
        let rows = unaryValues.dim(0)
        let k = unaryValues.dim(1)
        eval(seedToken, hiddenProj, unaryValues, candidateTokens, predF32, succF32)
        let hpArr = hiddenProj.asType(.float32).asArray(Float.self)
        let unArr = unaryValues.asType(.float32).asArray(Float.self)
        let tokArr = candidateTokens.asType(.int32).asArray(Int32.self)
        let predArr = predF32.asArray(Float.self)
        let succArr = succF32.asArray(Float.self)
        var prev = Int(seedToken.asArray(Int32.self).first ?? 0)
        var outTok = [Int32](repeating: 0, count: rows)
        var outProb = [Float](repeating: 0, count: rows)
        for i in 0 ..< rows {
            var vp = [Float](repeating: 0, count: rank)
            for d in 0 ..< rank {
                vp[d] = predArr[prev * rank + d] * hpArr[i * rank + d]
            }
            var scores = [Float](repeating: 0, count: k)
            var bestJ = 0
            var bestV = -Float.infinity
            for j in 0 ..< k {
                let t = Int(tokArr[i * k + j])
                var dotVal: Float = 0
                for d in 0 ..< rank {
                    dotVal += succArr[t * rank + d] * vp[d]
                }
                let s = unArr[i * k + j] + dotVal
                scores[j] = s
                if s > bestV {
                    bestV = s
                    bestJ = j
                }
            }
            var z: Float = 0
            for j in 0 ..< k { z += Foundation.exp(scores[j] - bestV) }
            let chosen = tokArr[i * k + bestJ]
            outTok[i] = chosen
            outProb[i] = 1.0 / z
            prev = Int(chosen)
        }
        return (MLXArray(outTok, [1, rows]), MLXArray(outProb, [1, rows]))
    }

    private func decodeCodebook(_ cb: MLXArray, isQ4: Bool) -> MLXArray {
        guard isQ4 else { return cb.asType(.float32) }
        eval(cb)
        let bytes = cb.asArray(UInt8.self)
        let rows = cb.dim(0)
        let floats = GGUFDequant.q4_0Floats(Data(bytes).bytes, count: rows * rank)
        return MLXArray(floats, [rows, rank])
    }
}

extension DFlash2CandidateSelector {
    static let rankAlignment = 32
    static let maxRank = 2048
    static let maxVocabSize = 524_288
    static let maxTopK = 16
    static let maxHiddenSize = 65_536
    static let maxSelectorBytes = 512 * 1024 * 1024

    static func validateSpec(
        rank: Int,
        vocabSize: Int,
        topK: Int,
        hiddenSize: Int
    ) throws(MTPSidecarError) {
        guard rank >= rankAlignment, rank <= maxRank, rank.isMultiple(of: rankAlignment) else {
            throw .malformed("candidate_selector rank \(rank) must be a multiple of \(rankAlignment) in \(rankAlignment)...\(maxRank)")
        }
        guard vocabSize >= 1, vocabSize <= maxVocabSize else {
            throw .malformed("candidate_selector vocabSize \(vocabSize) must be in 1...\(maxVocabSize)")
        }
        guard topK >= 1, topK <= maxTopK, topK <= vocabSize else {
            throw .malformed("candidate_selector topK \(topK) must be in 1...\(min(maxTopK, vocabSize))")
        }
        guard hiddenSize >= 1, hiddenSize <= maxHiddenSize else {
            throw .malformed("candidate_selector hiddenSize \(hiddenSize) must be in 1...\(maxHiddenSize)")
        }
        let codebookElems = try checkedProduct(vocabSize, rank, label: "codebook elements")
        let codebookBytes = try checkedProduct(codebookElems, 4, label: "codebook bytes")
        let projElems = try checkedProduct(hiddenSize, rank, label: "projection elements")
        let projBytes = try checkedProduct(projElems, 2, label: "projection bytes")
        let (totalBytes, overflow) = codebookBytes.addingReportingOverflow(projBytes)
        guard !overflow, totalBytes <= maxSelectorBytes else {
            throw .malformed("candidate_selector allocation exceeds \(maxSelectorBytes) byte budget")
        }
    }

    private static func checkedProduct(_ lhs: Int, _ rhs: Int, label: String) throws(MTPSidecarError) -> Int {
        let (product, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else {
            throw .malformed("candidate_selector \(label) overflowed")
        }
        return product
    }
}
