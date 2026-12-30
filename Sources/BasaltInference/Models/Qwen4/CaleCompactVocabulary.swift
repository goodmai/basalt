import BasaltCore
import MLX
import MLXNN

final class CaleFactorizedLinear: Linear {
    let factor: MLXArray

    init(input: MLXArray, output: MLXArray) {
        factor = input
        super.init(weight: output)
    }

    override var shape: (Int, Int) { (weight.dim(0), factor.dim(1)) }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        matmul(matmul(x, factor.T), weight.T)
    }
}

final class CaleCompactEmbedding: Embedding {
    let lookup: MLXArray

    init(weight: MLXArray, lookup: MLXArray) {
        self.lookup = lookup
        super.init(weight: weight)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        weight[lookup[clip(x.asType(.int32), min: 0, max: lookup.size - 1)]]
    }
}

final class CaleCompactHead: Linear {
    let originalIDs: MLXArray
    let vocabularySize: Int

    init(weight: MLXArray, originalIDs: MLXArray, vocabularySize: Int) {
        self.originalIDs = originalIDs
        self.vocabularySize = vocabularySize
        super.init(weight: weight)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let compact = matmul(x.asType(weight.dtype), weight.T).asType(.float32)
        let shape = Array(compact.shape.dropLast()) + [vocabularySize]
        let result = MLXArray.full(shape, values: MLXArray(Float(-1e9)))
        result[.ellipsis, originalIDs] = compact
        return result
    }
}

extension CaleRawTensorStore {
    mutating func vocabulary(
        size: Int, compact: Int, hidden: Int
    ) throws(BasaltError) -> (CaleCompactEmbedding, CaleCompactHead) {
        guard compact > 0, compact <= size, size <= CaleRawManifest.maxVocabularySize else {
            throw corrupt("invalid core BPE vocabulary sizes \(compact)/\(size)")
        }
        let embed = try take("embed_corebpe_raw.weight", [compact, hidden])
        let head = try take("lm_head_corebpe_raw.weight", [compact, hidden])
        let inputIDs = try take("embed_corebpe_raw.sub_to_orig", [compact], .int64).asArray(Int64.self)
        let outputIDs = try take("lm_head_corebpe_raw.sub_to_orig", [compact], .int64).asArray(Int64.self)
        guard inputIDs == outputIDs, Set(inputIDs).count == compact else {
            throw corrupt("core BPE maps differ or contain duplicates")
        }
        var lookup = [Int32](repeating: 0, count: size)
        for (index, token) in inputIDs.enumerated() {
            guard token >= 0, token < Int64(size) else { throw corrupt("core BPE token outside vocabulary") }
            lookup[Int(token)] = Int32(index)
        }
        let ids = MLXArray(inputIDs.map { Int32($0) })
        return (
            CaleCompactEmbedding(weight: embed, lookup: MLXArray(lookup)),
            CaleCompactHead(weight: head, originalIDs: ids, vocabularySize: size)
        )
    }

    mutating func factorized(_ key: String, replacing layer: Linear) throws(BasaltError) -> CaleFactorizedLinear {
        let (output, input) = layer.shape
        let rank = try dimension("\(key).A", at: 0)
        let left = try take("\(key).A", [rank, input])
        let right = try take("\(key).B", [output, rank])
        return CaleFactorizedLinear(input: left, output: right)
    }
}
