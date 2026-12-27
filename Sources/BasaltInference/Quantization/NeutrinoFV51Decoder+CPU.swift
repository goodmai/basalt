import BasaltCore

extension NeutrinoFV51Decoder {
    public static func cpuApplyBasisRotation(
        x: [Float], tokens: Int, inFeatures: Int, sg: [Float], qMatrix: [Float], blocks: Int
    ) throws(NeutrinoFV51Error) -> [Float] {
        guard tokens >= 0, tokens <= Int32.max, inFeatures > 0, inFeatures <= Int32.max,
              blocks > 0, inFeatures.isMultiple(of: blocks),
              x.count == tokens * inFeatures, sg.count == inFeatures, qMatrix.count == blocks * blocks else {
            throw .invalidDimensions(name: "basis_rotation", shape: [tokens, inFeatures, blocks])
        }
        let width = inFeatures / blocks
        var scaled = [Float](repeating: 0, count: x.count)
        for t in 0 ..< tokens {
            for col in 0 ..< inFeatures { scaled[t * inFeatures + col] = x[t * inFeatures + col] * sg[col] }
        }
        var out = [Float](repeating: 0, count: x.count)
        for t in 0 ..< tokens {
            let base = t * inFeatures
            for b in 0 ..< blocks {
                for w in 0 ..< width {
                    var sum: Float = 0
                    for k in 0 ..< blocks { sum += qMatrix[b * blocks + k] * scaled[base + k * width + w] }
                    out[base + b * width + w] = sum
                }
            }
        }
        return out
    }

    public static func cpuReferenceMatmul(
        x: [Float], weight: [Float], tokens: Int, spec: NeutrinoFV51LinearSpec, bias: [Float]? = nil
    ) throws(NeutrinoFV51Error) -> [Float] {
        guard spec.hasValidDimensions, tokens >= 0, tokens <= Int32.max,
              tokens * spec.outFeatures <= Int.max / MemoryLayout<Float>.stride,
              x.count == tokens * spec.inFeatures, weight.count == spec.outFeatures * spec.inFeatures,
              bias == nil || bias?.count == spec.outFeatures else {
            throw .invalidDimensions(name: "matmul", shape: [tokens, spec.inFeatures, spec.outFeatures])
        }
        var out = [Float](repeating: 0, count: tokens * spec.outFeatures)
        for t in 0 ..< tokens {
            for o in 0 ..< spec.outFeatures {
                var acc: Float = 0
                for k in 0 ..< spec.inFeatures { acc += x[t * spec.inFeatures + k] * weight[o * spec.inFeatures + k] }
                out[t * spec.outFeatures + o] = acc + (bias?[o] ?? 0)
            }
        }
        return out
    }
}
