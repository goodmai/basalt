import BasaltCore
import Foundation
import MLX
import MLXNN

package final class SharedOpGraphRHTStage {
    package let factors: SylvesterPaleyRHTFactors
    private weak var lastInput: MLXArray?
    private var cachedRotated: MLXArray?
    private var memberCount = 0
    private var unconsumedMask = 0

    package init(factors: SylvesterPaleyRHTFactors) {
        self.factors = factors
    }

    package func registerMember() -> Int {
        let index = memberCount
        memberCount += 1
        return index
    }

    package func invalidate() {
        lastInput = nil
        cachedRotated = nil
        unconsumedMask = 0
    }

    package func forward(_ x: MLXArray, memberIndex: Int) -> MLXArray {
        if memberCount > 1, let cachedRotated, lastInput === x {
            unconsumedMask &= ~(1 << memberIndex)
            if unconsumedMask == 0 {
                invalidate()
            }
            return cachedRotated
        }
        let rotated = SylvesterPaleyRHT.forward(x, factors: factors, outputDType: x.dtype)
        if memberCount > 1 && memberCount <= 30 && memberIndex >= 0 && memberIndex < memberCount {
            lastInput = x
            cachedRotated = rotated
            unconsumedMask = ((1 << memberCount) - 1) & ~(1 << memberIndex)
        } else {
            invalidate()
        }
        return rotated
    }
}

extension LAMQOpGraphNativeLoader {
    static func buildQuantizedTableEmbedding(
        _ spec: OpGraphMatrixSpec,
        reader: OpGraphBlobReader
    ) throws(BasaltError) -> Embedding {
        guard spec.shape.count == 2 else {
            throw .modelConfigurationInvalid(path: "embed", reason: "invalid opgraph embed shape")
        }
        let (vocabSize, hiddenSize) = (spec.shape[0], spec.shape[1])
        let qGroupSize = [64, 32].first { hiddenSize.isMultiple(of: $0) }
        var rowOrder: [Int32] = []
        rowOrder.reserveCapacity(vocabSize)
        var denseChunks: [MLXArray] = []
        var qWeights: [MLXArray] = []
        var qScales: [MLXArray] = []
        var qBiases: [MLXArray] = []

        func appendChunk(_ rotChunk: MLXArray, signs: MLXArray) throws(BasaltError) {
            let unrotated = try LAMQRHT.applyBackward(rotChunk, signs: signs).asType(.bfloat16)
            guard let gs = qGroupSize else {
                eval(unrotated)
                denseChunks.append(unrotated)
                return
            }
            let (qw, qs, qb) = MLX.quantized(unrotated, groupSize: gs, bits: 8, mode: .affine)
            if let qb {
                eval(qw, qs, qb)
                qBiases.append(qb)
            } else {
                eval(qw, qs)
            }
            qWeights.append(qw)
            qScales.append(qs)
        }

        for bucket in spec.buckets ?? [] {
            guard let bSpec = bucket.matrix, let group = bSpec.groups.first, bSpec.groups.count == 1 else {
                throw .modelConfigurationInvalid(path: bucket.rows, reason: "unsupported multi-group embedding bucket")
            }
            rowOrder.append(contentsOf: try reader.readUInt32Array(bucket.rows).map(Int32.init))
            let signs = try reader.readArray(bSpec.signs, cacheAlias: true, castTo: .float32)
            if group.kind == "trellis" {
                guard let fmt = Self.trellisFormat(bits: group.bits) else {
                    throw .modelConfigurationInvalid(path: group.key, reason: "unsupported trellis bits \(group.bits)")
                }
                let codes = try reader.readArray("\(group.key).codes")
                let scales = try reader.readArray("\(group.key).scales", castTo: .float32)
                let lut = try reader.readArray("\(group.key).table", cacheAlias: true, castTo: .float16)
                for start in stride(from: 0, to: group.rows, by: 4096) {
                    let end = min(group.rows, start + 4096)
                    let decoded = TrellisSRAMMetalKernels.dequantizeTrellis(
                        codes: codes[start ..< end], scales: scales[start ..< end],
                        lut: lut, format: fmt, inFeatures: hiddenSize, dtype: .float32
                    )
                    try appendChunk(decoded, signs: signs)
                }
            } else {
                let dense = try Self.decodeScalarBucketDense(bSpec, reader: reader)
                if let gs = qGroupSize {
                    let unrot = dense.asType(.bfloat16)
                    let (qw, qs, qb) = MLX.quantized(unrot, groupSize: gs, bits: 8, mode: .affine)
                    if let qb {
                        eval(qw, qs, qb)
                        qBiases.append(qb)
                    } else {
                        eval(qw, qs)
                    }
                    qWeights.append(qw)
                    qScales.append(qs)
                } else {
                    eval(dense)
                    denseChunks.append(dense.asType(.bfloat16))
                }
            }
        }

        var invOrder = [Int32](repeating: 0, count: vocabSize)
        for (pos, dst) in rowOrder.enumerated() where dst >= 0 && Int(dst) < vocabSize {
            invOrder[Int(dst)] = Int32(pos)
        }
        let perm = MLXArray(invOrder, [vocabSize])
        eval(perm)
        if let gs = qGroupSize {
            let finalW = (qWeights.count == 1 ? qWeights[0] : MLX.concatenated(qWeights, axis: 0)).take(perm, axis: 0)
            let finalS = (qScales.count == 1 ? qScales[0] : MLX.concatenated(qScales, axis: 0)).take(perm, axis: 0)
            let finalB: MLXArray? = qBiases.isEmpty ? nil : (qBiases.count == 1 ? qBiases[0] : MLX.concatenated(qBiases, axis: 0)).take(perm, axis: 0)
            if let finalB { eval(finalW, finalS, finalB) } else { eval(finalW, finalS) }
            let emb = QuantizedEmbedding(weight: finalW, scales: finalS, biases: finalB, groupSize: gs, bits: 8, mode: .affine)
            emb.freeze()
            return emb
        }
        let dense = (denseChunks.count == 1 ? denseChunks[0] : MLX.concatenated(denseChunks, axis: 0)).take(perm, axis: 0)
        eval(dense)
        let emb = Embedding(weight: dense)
        emb.freeze()
        return emb
    }
}
