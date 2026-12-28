import BasaltCore
import Foundation
import MLX
import MLXNN

extension UniversalSourceReader {
    static func decodeMACaQSwitch(_ msw: MACaQSwitchLinear, prefix: String, dtype: DType) -> [String: MLXArray]? {
        do {
            return try decodeMACaQSwitchChecked(msw, prefix: prefix, dtype: dtype)
        } catch {
            preconditionFailure("UniversalSourceReader MACaQSwitchLinear (\(msw.vqLayout.rawValue)) decode failed: \(error)")
        }
    }

    static func decodeMACaQSwitchChecked(
        _ msw: MACaQSwitchLinear, prefix: String, dtype: DType
    ) throws(BasaltError) -> [String: MLXArray]? {
        let p = Dictionary(uniqueKeysWithValues: msw.parameters().flattened())
        guard let wPack = p["weight"] else { return nil }
        let experts = wPack.dim(0)
        let pre = msw.preScale.asType(.float32)
        var pieces: [MLXArray] = []
        pieces.reserveCapacity(experts)
        for e in 0 ..< experts {
            let deq = try decodeMACaQExpertSlice(msw, wPack: wPack, expert: e)
            let unrot = MACaQMath.rotateBlocks(deq, blockSize: msw.hadamardBlock)
            let scaleVec = pre.ndim == 2 ? pre[e] : pre
            pieces.append((unrot * scaleVec.expandedDimensions(axis: 0)).asType(dtype))
        }
        let stackedW = stacked(pieces, axis: 0)
        var out: [String: MLXArray] = ["\(prefix)weight": stackedW]
        if let b = p["bias"] { out["\(prefix)bias"] = b.asType(dtype) }
        eval(Array(out.values))
        return out
    }

    private static func decodeMACaQExpertSlice(
        _ msw: MACaQSwitchLinear, wPack: MLXArray, expert e: Int
    ) throws(BasaltError) -> MLXArray {
        if let levels = msw.levels {
            let lv = levels.ndim == 2 ? levels[e] : levels
            let slice = LearnedLevelsWeights(
                codes: wPack[e], scales: msw.scales[e], biases: msw.biases?[e],
                levels: lv, groupSize: msw.groupSize)
            return LearnedLevelsMetal.dequantized(slice, dtype: .float32)
        }
        if let codebook = msw.codebook {
            let perExpertRank = msw.vqLayout.numCodebooks > 1 ? 4 : 3
            let cb = codebook.ndim == perExpertRank ? codebook[e] : codebook
            if msw.vqLayout != .singleU16 {
                let cols = msw.scales.dim(-1) * msw.groupSize
                let slice = VectorCodebookV2Weights(
                    codes: wPack[e], scales: msw.scales[e], codebook: cb,
                    groupSize: msw.groupSize, columns: cols, layout: msw.vqLayout)
                return try VectorCodebookV2Codec.dequantize(slice, dtype: .float32)
            }
            let slice = VectorCodebookWeights(codes: wPack[e], scales: msw.scales[e], codebook: cb, groupSize: msw.groupSize)
            return VectorCodebookMetal.dequantized(slice, dtype: .float32)
        }
        return dequantized(
            wPack[e], scales: msw.scales[e], biases: msw.biases?[e],
            groupSize: msw.groupSize, bits: msw.bits, mode: msw.mode).asType(.float32)
    }
}
