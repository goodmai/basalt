import BasaltCore
import Foundation
import MLX
import MLXNN

extension UniversalSourceReader {
    static func decodeMACaQSwitch(_ msw: MACaQSwitchLinear, prefix: String, dtype: DType) -> [String: MLXArray]? {
        let p = Dictionary(uniqueKeysWithValues: msw.parameters().flattened())
        guard let wPack = p["weight"] else { return nil }
        let experts = wPack.dim(0)
        let pre = msw.preScale.asType(.float32)
        var pieces: [MLXArray] = []
        for e in 0 ..< experts {
            let deq: MLXArray
            if let levels = msw.levels {
                let lv = levels.ndim == 2 ? levels[e] : levels
                let slice = LearnedLevelsWeights(
                    codes: wPack[e], scales: msw.scales[e], biases: msw.biases?[e],
                    levels: lv, groupSize: msw.groupSize)
                deq = LearnedLevelsMetal.dequantized(slice, dtype: .float32)
            } else if let codebook = msw.codebook {
                let cb = codebook.ndim == 3 ? codebook[e] : codebook
                let slice = VectorCodebookWeights(codes: wPack[e], scales: msw.scales[e], codebook: cb, groupSize: msw.groupSize)
                deq = VectorCodebookMetal.dequantized(slice, dtype: .float32)
            } else {
                deq = dequantized(
                    wPack[e], scales: msw.scales[e], biases: msw.biases?[e],
                    groupSize: msw.groupSize, bits: msw.bits, mode: msw.mode).asType(.float32)
            }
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
}
