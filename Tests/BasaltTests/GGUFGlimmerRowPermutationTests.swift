import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("GGUF Glimmer Q/K row inverse-permutation and #9599 nonzero-position RoPE probe (#1780)", .serialized)
struct GGUFGlimmerRowPermutationTests {
    @Test("inverseInterleavedQKRows preserves packed bytes byte-for-byte across 12 synthetic block and dtype layouts")
    func byteExactAcrossTwelveSyntheticLayouts() {
        let heads = 4
        let headDim = 16
        let rows = heads * headDim
        let packedTypes: [GGMLType] = [.q8_0, .q4K, .q6K, .q4_0, .iq4XS, .q5K, .q3K, .q2K]
        var checkedLayouts = 0
        for type in packedTypes {
            let rowBytes = (256 / type.block.elements) * type.block.bytes
            let bytes = (0 ..< rows * rowBytes).map { UInt8(($0 * 13 + Int(type.rawValue)) & 0xff) }
            let original = MLXArray(bytes, [rows, rowBytes])
            let interleaved = GGUFGlimmerRowPermutation.forwardInterleavedQKRows(original, heads: heads, headDim: headDim)
            let restored = GGUFGlimmerRowPermutation.inverseInterleavedQKRows(interleaved, heads: heads, headDim: headDim)
            eval(interleaved, restored)
            #expect(restored.dtype == .uint8 && restored.shape == original.shape)
            #expect(restored.asArray(UInt8.self) == bytes, "byte drift in \(type.name)")
            #expect(interleaved.asArray(UInt8.self) != bytes, "\(type.name) permutation was unexpectedly identity")
            checkedLayouts += 1
        }
        for denseDType in [DType.bfloat16, .float16, .float32] {
            let dense = MLXArray((0 ..< rows * 32).map { Float($0) * 0.01 }, [rows, 32]).asType(denseDType)
            let fwd = GGUFGlimmerRowPermutation.forwardInterleavedQKRows(dense, heads: heads, headDim: headDim)
            let inv = GGUFGlimmerRowPermutation.inverseInterleavedQKRows(fwd, heads: heads, headDim: headDim)
            #expect(inv.dtype == denseDType && abs(inv.asType(.float32) - dense.asType(.float32)).max().item(Float.self) == 0)
            checkedLayouts += 1
        }
        let affineSrc = MLXArray((0 ..< rows * 64).map { Float($0 % 29 - 14) * 0.05 }, [rows, 64]).asType(.bfloat16)
        let (wq, scales, biases) = quantized(affineSrc, groupSize: 32, bits: 4)
        let fwdW = GGUFGlimmerRowPermutation.forwardInterleavedQKRows(wq, heads: heads, headDim: headDim)
        let fwdS = GGUFGlimmerRowPermutation.forwardInterleavedQKRows(scales, heads: heads, headDim: headDim)
        let fwdB = biases.map { GGUFGlimmerRowPermutation.forwardInterleavedQKRows($0, heads: heads, headDim: headDim) }
        let invW = GGUFGlimmerRowPermutation.inverseInterleavedQKRows(fwdW, heads: heads, headDim: headDim)
        let invS = GGUFGlimmerRowPermutation.inverseInterleavedQKRows(fwdS, heads: heads, headDim: headDim)
        let invB = fwdB.map { GGUFGlimmerRowPermutation.inverseInterleavedQKRows($0, heads: heads, headDim: headDim) }
        #expect(invW.asArray(UInt32.self) == wq.asArray(UInt32.self))
        #expect(abs(invS.asType(.float32) - scales.asType(.float32)).max().item(Float.self) == 0)
        if let biases, let invB {
            #expect(abs(invB.asType(.float32) - biases.asType(.float32)).max().item(Float.self) == 0)
        }
        checkedLayouts += 1
        #expect(checkedLayouts == 12)
    }

    @Test("Exact #9599 nonzero-position RoPE probe: uncorrected GGUF gives 0.0 at p=1 and p=2048 while inverseInterleavedQKRows restores sin(1)=+0.84147098 and sin(2048)=-0.31305701")
    func nonzeroPositionRoPEProbeMatchesExactSinValues() {
        for headDim in [16, 128] {
            let heads = 2
            let inDim = 32
            let rows = heads * headDim
            var qHFData = [Float](repeating: 0, count: rows * inDim)
            var kHFData = [Float](repeating: 0, count: rows * inDim)
            for h in 0 ..< heads {
                qHFData[(h * headDim + 0) * inDim + 0] = 1.0
                kHFData[(h * headDim + headDim / 2) * inDim + 0] = 1.0
            }
            let qHF = MLXArray(qHFData, [rows, inDim])
            let kHF = MLXArray(kHFData, [rows, inDim])
            let qGGUF = GGUFGlimmerRowPermutation.forwardInterleavedQKRows(qHF, heads: heads, headDim: headDim)
            let kGGUF = GGUFGlimmerRowPermutation.forwardInterleavedQKRows(kHF, heads: heads, headDim: headDim)
            let qFixed = GGUFGlimmerRowPermutation.inverseInterleavedQKRows(qGGUF, heads: heads, headDim: headDim)
            let kFixed = GGUFGlimmerRowPermutation.inverseInterleavedQKRows(kGGUF, heads: heads, headDim: headDim)

            var xData = [Float](repeating: 0, count: inDim)
            xData[0] = 1.0
            let x = MLXArray(xData, [1, 1, inDim])
            let rope = RoPE(dimensions: headDim, traditional: false, base: 500_000.0)

            func ropeDot(wq: MLXArray, wk: MLXArray, position: Int) -> Float {
                let q = MLX.matmul(x, wq.T).reshaped(1, 1, heads, headDim).transposed(0, 2, 1, 3)
                let k = MLX.matmul(x, wk.T).reshaped(1, 1, heads, headDim).transposed(0, 2, 1, 3)
                let qRot = rope(q, offset: position)
                let kRot = rope(k, offset: 0)
                return sum(qRot[0, 0, 0] * kRot[0, 0, 0]).item(Float.self)
            }

            #expect(abs(ropeDot(wq: qGGUF, wk: kGGUF, position: 0)) < 1e-6)
            #expect(abs(ropeDot(wq: qFixed, wk: kFixed, position: 0)) < 1e-6)
            #expect(abs(ropeDot(wq: qGGUF, wk: kGGUF, position: 1)) < 1e-6)
            #expect(abs(ropeDot(wq: qGGUF, wk: kGGUF, position: 2048)) < 1e-6)

            let fixedP1 = ropeDot(wq: qFixed, wk: kFixed, position: 1)
            let fixedP2048 = ropeDot(wq: qFixed, wk: kFixed, position: 2048)
            let refP1 = ropeDot(wq: qHF, wk: kHF, position: 1)
            let refP2048 = ropeDot(wq: qHF, wk: kHF, position: 2048)
            #expect(abs(fixedP1 - 0.84147098) < 1e-5 && abs(fixedP1 - refP1) < 1e-6)
            #expect(abs(fixedP2048 - (-0.31305701)) < 2e-4 && abs(fixedP2048 - refP2048) < 1e-6)
        }
    }

    @Test("Negative controls: DFlash-2 draft tensors, non-QK tensors, and HF safetensors are never permuted")
    func negativeControlsNeverPermuteDraftOrHFWeights() throws {
        let layout = GGUFMuseGlimmerLayout(prefix: "model.", attentionHeads: 32, kvHeads: 2, headDim: 128, qkScaleFactor: 3.87)
        let qTensor = GGUFTensor(name: "blk.0.attn_q.weight", type: .q8_0, dims: [6656, 4096], offset: 0)
        let kTensor = GGUFTensor(name: "blk.0.attn_k.weight", type: .q8_0, dims: [6656, 256], offset: 0)
        let vTensor = GGUFTensor(name: "blk.0.attn_v.weight", type: .q8_0, dims: [6656, 256], offset: 0)
        let gateTensor = GGUFTensor(name: "blk.0.attn_gate.weight", type: .q8_0, dims: [6656, 4096], offset: 0)
        let dflashQ = GGUFTensor(name: "dflash-0.attn_q.weight", type: .q8_0, dims: [6656, 4096], offset: 0)
        let dflashK = GGUFTensor(name: "dflash.layers.0.self_attn.k_proj.weight", type: .q8_0, dims: [6656, 256], offset: 0)

        #expect(layout.plan(qTensor)?.rowPermutation == .inverseInterleavedQK(heads: 32, headDim: 128))
        #expect(layout.plan(kTensor)?.rowPermutation == .inverseInterleavedQK(heads: 2, headDim: 128))
        #expect(layout.plan(vTensor)?.rowPermutation == nil)
        #expect(layout.plan(gateTensor)?.rowPermutation == nil)
        #expect(layout.plan(dflashQ) == nil)
        #expect(layout.plan(dflashK) == nil)

        let config = try MuseGlimmerTextConfiguration.decodeFlexible(from: Data(TinyModel.Family.museGlimmerText.config.utf8))
        let model = MuseGlimmerTextModel(config)
        let hfQ = MLXArray((0 ..< 64 * 64).map { Float($0) }, [64, 64])
        let sanitized = model.sanitize(weights: ["language_model.model.layers.0.self_attn.q_proj.weight": hfQ])
        let kept = try #require(sanitized["model.layers.0.self_attn.q_proj.weight"])
        #expect(abs(kept - hfQ).max().item(Float.self) == 0)
    }

    @Test("Invalid Q/K geometry fails before constructing permutation indices")
    func rejectGeometryOutsideMLXLimits() {
        let q = GGUFTensor(name: "blk.0.attn_q.weight", type: .q4_0, dims: [256, 4096], offset: 0)
        let bad = GGUFMuseGlimmerLayout(attentionHeads: .max, kvHeads: 2, headDim: 128)
        #expect(bad.qkRowPermutation(for: "attn_q.weight", tensor: q) == nil)
        let inferred = GGUFMuseGlimmerLayout(headDim: 128)
        for out in [0, -128, 4097, Int(Int32.max) + 1] {
            let tensor = GGUFTensor(name: q.name, type: q.type, dims: [256, out], offset: 0)
            #expect(inferred.qkRowPermutation(for: "attn_q.weight", tensor: tensor) == nil)
        }
    }

    @Test("Importer rejects invalid template head counts, scale, and dimension products")
    func rejectInvalidGlimmerConfig() throws {
        let text: [String: Any] = ["num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128]
        let parsed = try GGUFImporter.museGlimmerLayout(text: text, path: "fixture")
        #expect(parsed.qkScaleFactor == 3.87)
        let invalid: [(String, Any)] = [
            ("num_attention_heads", true), ("num_key_value_heads", true), ("head_dim", false),
            ("num_attention_heads", Int.max), ("num_attention_heads", Int(Int32.max) - 1),
            ("num_key_value_heads", 3), ("num_key_value_heads", 0), ("num_attention_heads", 4.5),
            ("head_dim", 127), ("head_dim", -2), ("qk_scale_factor", true), ("qk_scale_factor", "3.87"),
            ("qk_scale_factor", Double.infinity), ("qk_scale_factor", 0),
        ]
        for (key, value) in invalid {
            var candidate = text
            candidate[key] = value
            #expect(throws: BasaltError.self) {
                try GGUFImporter.museGlimmerLayout(text: candidate, path: "fixture")
            }
        }
    }
}
