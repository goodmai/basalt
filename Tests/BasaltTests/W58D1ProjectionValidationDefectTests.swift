import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W58D1ProjectionValidationDefectTests", .serialized)
struct W58D1ProjectionValidationDefectTests {
    @Test("QuantizedEmbedding globalScale is validated against full vocab before gather across matching and mismatching gather sizes and preserves [V, 1] per-row parity")
    func quantizedEmbeddingGlobalScaleValidationAndPerRowParity() throws {
        let (vocab, dim) = (16, 32)
        let rawHead = (MLXRandom.normal([vocab, dim], key: MLXRandom.key(5840)) * Float(0.25)).asType(.bfloat16)
        let rawEmb = (MLXRandom.normal([vocab, dim], key: MLXRandom.key(5841)) * Float(0.25)).asType(.bfloat16)
        let validHead = Linear(weight: rawHead, bias: nil)
        let (ewq, esc, _) = MLX.quantized(rawEmb, groupSize: 16, bits: 4, mode: .nvfp4)
        let badGS = MLXArray([Float(1.5), Float(2.5)], [2])
        let badQEmb = QuantizedEmbedding(
            weight: ewq, scales: esc, biases: nil,
            groupSize: 16, bits: 4, mode: .nvfp4, globalScale: badGS
        )

        let hiddenOnePos = MLXRandom.normal([1, 1, dim], key: MLXRandom.key(5842)).asType(.float32)
        let hiddenTwoPos = MLXRandom.normal([1, 2, dim], key: MLXRandom.key(5843)).asType(.float32)
        let logitsOnePos = MLXRandom.normal([1, 1, vocab], key: MLXRandom.key(5844)).asType(.float32)
        let logitsTwoPos = MLXRandom.normal([1, 2, vocab], key: MLXRandom.key(5845)).asType(.float32)
        let top2 = MarlinSoftDecodeOptions(topK: 2, temperature: 1.0, matchEmbeddingRMS: true)

        for hidden in [hiddenOnePos, hiddenTwoPos] {
            #expect(throws: BasaltError.self) {
                _ = try Marlin9BProjectionBridge.softDecodeTopK(
                    hidden: hidden, lmHead: validHead, embedding: badQEmb,
                    options: Marlin9BProjectionOptions(softDecode: top2, targetDType: .float32)
                )
            }
        }
        for logits in [logitsOnePos, logitsTwoPos] {
            #expect(throws: BasaltError.self) {
                _ = try MarlinManifoldProjection.softDecodeTopK(
                    logits: logits, embedding: badQEmb, targetDType: .float32, options: top2
                )
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.referenceEmbeddingRMS(embedding: badQEmb)
        }
        let nonThrowingRMS = MarlinManifoldProjection.referenceEmbeddingRMS(embedding: badQEmb)
        eval(nonThrowingRMS)
        #expect(nonThrowingRMS.item(Float.self).isNaN)

        let perRowGS = MLXArray((1 ... vocab).map { Float($0) * 0.25 }, [vocab, 1])
        let perRowQEmb = QuantizedEmbedding(
            weight: ewq, scales: esc, biases: nil,
            groupSize: 16, bits: 4, mode: .nvfp4, globalScale: perRowGS
        )
        let deqEmb = TokenRowSurgery.dequantizedRows(of: perRowQEmb)
        for k in [1, 3] {
            let opts = MarlinSoftDecodeOptions(topK: k, temperature: 1.0, matchEmbeddingRMS: true)
            let gotBridge = try Marlin9BProjectionBridge.softDecodeTopK(
                hidden: hiddenTwoPos, lmHead: validHead, embedding: perRowQEmb,
                options: Marlin9BProjectionOptions(softDecode: opts, targetDType: .float32, vocabChunkRows: 5)
            )
            let refLogits = MLX.matmul(hiddenTwoPos.asType(.float32), rawHead.asType(.float32).T)
            let refBridge = try MarlinManifoldProjection.softDecodeTopK(
                logits: refLogits, inputEmbeddings: deqEmb, targetDType: .float32, options: opts
            )
            let gotDirect = try MarlinManifoldProjection.softDecodeTopK(
                logits: refLogits, embedding: perRowQEmb, targetDType: .float32, options: opts
            )
            eval(gotBridge, refBridge, gotDirect)
            #expect(MLX.abs(gotBridge - refBridge).max().item(Float.self) < 1e-3)
            #expect(MLX.abs(gotDirect - refBridge).max().item(Float.self) < 1e-3)
        }
    }

    @Test("Dense softDecodeTopK and plain Linear/Embedding reject non-real-float tables even with targetDType override while valid quantized wrappers succeed")
    func denseAndPlainTableDTypeGuards() throws {
        let (vocab, dim) = (16, 32)
        let hidden = MLXRandom.normal([1, 2, dim], key: MLXRandom.key(5850)).asType(.float32)
        let logits = MLXRandom.normal([1, 2, vocab], key: MLXRandom.key(5851)).asType(.float32)
        let floatTable = (MLXRandom.normal([vocab, dim], key: MLXRandom.key(5852)) * Float(0.2)).asType(.float32)
        let intTable = MLXArray(Array(repeating: Int32(7), count: vocab * dim), [vocab, dim])
        let f64Table = Device.withDefaultDevice(.cpu) {
            let arr = MLXArray(Array(repeating: Double(0.25), count: vocab * dim), [vocab, dim])
            eval(arr)
            return arr
        }

        for badTable in [intTable, f64Table] {
            #expect(throws: BasaltError.self) {
                _ = try MarlinManifoldProjection.softDecodeTopK(
                    logits: logits, inputEmbeddings: badTable, targetDType: .float32
                )
            }
            #expect(throws: BasaltError.self) {
                _ = try MarlinManifoldProjection.softDecodeTopK(
                    hidden: hidden, outputWeight: badTable, inputEmbeddings: floatTable
                )
            }
            #expect(throws: BasaltError.self) {
                _ = try MarlinManifoldProjection.softDecodeTopK(
                    hidden: hidden, outputWeight: floatTable, inputEmbeddings: badTable
                )
            }
            let rms = MarlinManifoldProjection.referenceEmbeddingRMS(badTable)
            eval(rms)
            #expect(rms.item(Float.self).isNaN)
        }

        let validHead = Linear(weight: floatTable, bias: nil)
        let validEmb = Embedding(weight: floatTable)
        let intHead = Linear(weight: intTable, bias: nil)
        let intEmb = Embedding(weight: intTable)
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.softDecodeTopK(hidden: hidden, lmHead: intHead, embedding: validEmb)
        }
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.softDecodeTopK(hidden: hidden, lmHead: validHead, embedding: intEmb)
        }
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.referenceEmbeddingRMS(embedding: intEmb)
        }

        let (wq, sc, bi) = MLX.quantized(floatTable.asType(.bfloat16), groupSize: 32, bits: 4, mode: .affine)
        let qHead = QuantizedLinear(weight: wq, bias: nil, scales: sc, biases: bi, groupSize: 32, bits: 4, mode: .affine)
        let qEmb = QuantizedEmbedding(weight: wq, scales: sc, biases: bi, groupSize: 32, bits: 4, mode: .affine)
        let okOut = try Marlin9BProjectionBridge.softDecodeTopK(hidden: hidden, lmHead: qHead, embedding: qEmb)
        eval(okOut)
        #expect(okOut.shape == [1, 2, dim] && MLX.all(MLX.isFinite(okOut)).item(Bool.self))
    }

    @Test("Rank-1 Embedding/Linear weights and short or non-1D Linear biases fail cleanly before .shape or bias slicing")
    func rankOneWeightsAndShortBiasGuards() throws {
        let (vocab, dim) = (16, 32)
        let hidden = MLXRandom.normal([1, 2, dim], key: MLXRandom.key(5860)).asType(.float32)
        let logits = MLXRandom.normal([1, 2, vocab], key: MLXRandom.key(5861)).asType(.float32)
        let validW = (MLXRandom.normal([vocab, dim], key: MLXRandom.key(5862)) * Float(0.2)).asType(.float32)
        let validHead = Linear(weight: validW, bias: nil)
        let validEmb = Embedding(weight: validW)

        let rank1Emb = Embedding(weight: MLXArray.zeros([vocab], dtype: .float32))
        let rank1Head = Linear(weight: MLXArray.zeros([vocab], dtype: .float32), bias: nil)
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.softDecodeTopK(hidden: hidden, lmHead: validHead, embedding: rank1Emb)
        }
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.softDecodeTopK(hidden: hidden, lmHead: rank1Head, embedding: validEmb)
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinManifoldProjection.softDecodeTopK(logits: logits, embedding: rank1Emb, targetDType: .float32)
        }
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.referenceEmbeddingRMS(embedding: rank1Emb)
        }
        let rank1RMS = MarlinManifoldProjection.referenceEmbeddingRMS(embedding: rank1Emb)
        eval(rank1RMS)
        #expect(rank1RMS.item(Float.self).isNaN)

        let shortBiasHead = Linear(weight: validW, bias: MLXArray.zeros([vocab - 1], dtype: .float32))
        let bias2DHead = Linear(weight: validW, bias: MLXArray.zeros([1, vocab], dtype: .float32))
        for badHead in [shortBiasHead, bias2DHead] {
            #expect(throws: BasaltError.self) {
                _ = try Marlin9BProjectionBridge.softDecodeTopK(
                    hidden: hidden, lmHead: badHead, embedding: validEmb,
                    options: Marlin9BProjectionOptions(vocabChunkRows: 5)
                )
            }
        }

        let (wq, sc, bi) = MLX.quantized(validW.asType(.bfloat16), groupSize: 32, bits: 4, mode: .affine)
        let zeroBitsHead = QuantizedLinear(weight: wq, bias: nil, scales: sc, biases: bi, groupSize: 32, bits: 0, mode: .affine)
        let zeroBitsEmb = QuantizedEmbedding(weight: wq, scales: sc, biases: bi, groupSize: 32, bits: 0, mode: .affine)
        let badHeadModel = W58ZeroBitsUntiedModel(lmHead: zeroBitsHead, embedding: validEmb)
        let badEmbModel = W58ZeroBitsUntiedModel(lmHead: validHead, embedding: zeroBitsEmb)
        #expect(throws: BasaltError.self) { _ = try Marlin9BProjectionBridge.resolveUntiedSlots(in: badHeadModel) }
        #expect(throws: BasaltError.self) { _ = try Marlin9BProjectionBridge.resolveUntiedSlots(in: badEmbModel) }
        #expect(throws: BasaltError.self) { _ = try Marlin9BProjectionBridge.softDecodeTopK(hidden: hidden, in: badHeadModel) }
        #expect(throws: BasaltError.self) { _ = try Marlin9BProjectionBridge.softDecodeTopK(hidden: hidden, in: badEmbModel) }
    }
}

private final class W58ZeroBitsUntiedModel: Module {
    @ModuleInfo(key: "lm_head") var lmHead: Linear
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    init(lmHead: Linear, embedding: Embedding) {
        self._lmHead.wrappedValue = lmHead
        self._embedTokens.wrappedValue = embedding
        super.init()
    }
}
