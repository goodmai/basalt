import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 Decode Hot Path, Cache Trim & DF2P Pack Loader (#228)")
struct Qwen4DecodeAndDFlash2PackTests {
    @Test("Qwen4Exp greedy parity and multi-step GDN/QSA rewind match sequential decode")
    func qwen4ExpParityAndCacheTrim() throws {
        let model = try #require(try TinyModel.make(.qwen4Exp) as? Qwen4ExpModel)
        model.dflashTargetLayerIds = [0]
        model.dflashTapStyle = .blockInput

        let prompt = [1, 4, 7, 11, 3]
        let seqCache = try model.newCache(parameters: nil)
        let seqTokens = Self.sequentialGreedy(model: model, cache: seqCache, prompt: prompt, steps: 10)

        let rewindCache = try model.newCache(parameters: nil)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let promptArr = MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count)
        let prefillOut = model(LMInput.Text(tokens: promptArr), cache: rewindCache, state: state)
        let firstPick = MLX.argMax(prefillOut.logits[0, -1, 0...], axis: -1)
        eval(firstPick)
        let firstTok = Int(firstPick.item(Int32.self))
        #expect(firstTok == seqTokens[0])
        #expect(prefillOut.state?[mtpLastHiddenStatesKey] != nil)
        #expect(rewindCache.allSatisfy { $0.isTrimmable(after: 4) })

        let verifyTokens = [firstTok, 99, 88, 77]
        let verifyArr = MLXArray(verifyTokens.map(Int32.init)).reshaped(1, verifyTokens.count)
        let verifyOut = model(LMInput.Text(tokens: verifyArr), cache: rewindCache, state: state)
        let nextPick = MLX.argMax(verifyOut.logits[0, 0, 0...], axis: -1)
        eval(nextPick)
        #expect(Int(nextPick.item(Int32.self)) == seqTokens[1])

        for entry in rewindCache {
            let trimmed = entry.trim(3)
            #expect(trimmed == 3)
        }
        let postTrimTokens = Self.continueGreedy(model: model, cache: rewindCache, seedToken: Int(nextPick.item(Int32.self)), steps: 9)
        #expect(postTrimTokens == Array(seqTokens.dropFirst()))
    }

    @Test("Qwen4Exp 2D multi-token DFlash blockInput tap and probe verifyWindow parity after trim")
    func qwen4ExpMultiTokenTapAndVerifyWindowProbe() throws {
        let model = try #require(try TinyModel.make(.qwen4Exp) as? Qwen4ExpModel)
        model.dflashTargetLayerIds = [0]
        model.dflashTapStyle = .blockInput

        let prompt = Array(1 ... 16).map { ($0 * 7) % 31 + 1 }
        let seqCache = try model.newCache(parameters: nil)
        let seqTokens = Self.sequentialGreedy(model: model, cache: seqCache, prompt: prompt, steps: 6)

        let rewindCache = try model.newCache(parameters: nil)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let prompt2D = MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count)
        let prefillOut = Qwen4Model.withPrefillGDNMode(rewindCache) {
            model(LMInput.Text(tokens: prompt2D), cache: rewindCache, state: state)
        }
        let aux = try #require(prefillOut.state?[mtpLastHiddenStatesKey])
        eval(aux, prefillOut.logits)
        #expect(aux.ndim == 3)
        #expect(aux.dim(0) == 1)
        #expect(aux.dim(1) == prompt.count)
        let auxFlat = aux.asType(.float32).asArray(Float.self)
        let auxFinite = auxFlat.allSatisfy(\.isFinite)
        #expect(auxFinite)

        let firstTok = Int(MLX.argMax(prefillOut.logits[0, -1, 0...], axis: -1).item(Int32.self))
        #expect(firstTok == seqTokens[0])

        let verifyArr = MLXArray([firstTok, 19, 23, 29, 31].map(Int32.init)).reshaped(1, 5)
        let verifyOut = model(LMInput.Text(tokens: verifyArr), cache: rewindCache, state: state)
        let nextTok = Int(MLX.argMax(verifyOut.logits[0, 0, 0...], axis: -1).item(Int32.self))
        eval(verifyOut.logits)
        #expect(nextTok == seqTokens[1])

        for entry in rewindCache {
            #expect(entry.trim(4) == 4)
        }
        let postTrimTokens = Self.continueGreedy(model: model, cache: rewindCache, seedToken: nextTok, steps: 5)
        #expect(postTrimTokens == Array(seqTokens.dropFirst()))
    }

    @Test("Q4_0 to MLX affine 4-bit conversion matches GGUFDequant reference")
    func q4ToAffineParity() throws {
        let rows = 8
        let cols = 64
        let rawBytes = Self.deterministicQ4Bytes(rows: rows, cols: cols)
        let rawData = Data(rawBytes)
        let affine = DFlash2PackLoader.convertQ4_0ToAffine4Bit(slice: rawData, rows: rows, cols: cols, scaleDType: .float16)
        let deq = MLX.dequantized(affine.weight, scales: affine.scales, biases: affine.biases, groupSize: 32, bits: 4, mode: .affine)
            .asType(.float32)
        eval(deq)
        let got = deq.asArray(Float.self)
        let expected = GGUFDequant.q4_0Floats(rawData.bytes, count: rows * cols)
        let maxDiff = zip(got, expected).map { abs($0 - $1) }.max() ?? 0
        #expect(maxDiff < 1e-4)
    }

    @Test("DF2P v1 synthetic binary pack loads DFlash2DraftModel with Q4 selector and dynamic conv")
    func syntheticDF2PPackLoadAndForward() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "df2p-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let packURL = dir.appending(component: "test.pack")
        try Self.writeSyntheticDF2PPack(to: packURL)

        let draft = try DFlash2PackLoader.loadDraftModel(from: packURL, targetHiddenSize: 64)
        #expect(draft.config.hiddenSize == 64)
        #expect(draft.config.numHiddenLayers == 1)
        #expect(draft.config.blockSize == 4)
        #expect(draft.config.convGroupSize == 16)
        #expect(draft.config.tapStyle == .blockInput)
        #expect(draft.candidateSelector?.q4CodebookEnabled == true)

        let io = TinyTargetIO(vocabSize: 64, hiddenSize: 64)
        let aux = MLXRandom.normal([1, 2, 64]) * Float(0.1)
        let proposal = draft.propose(anchorToken: 1, auxHidden: aux, targetIO: io, queryOffset: 0, draftCount: 4)
        #expect(proposal.tokens.count == 4)
        let inRange = proposal.tokens.allSatisfy { $0 >= 0 && $0 < 64 }
        #expect(inRange)
        eval(proposal.logits)
        let flat = proposal.logits.asType(.float32).asArray(Float.self)
        let allFinite = flat.allSatisfy(\.isFinite)
        #expect(allFinite)
    }

    @Test("Quantized DFlash2 ingestContext preserves signed float auxHidden and fixed-block invariance")
    func quantizedIngestAndFixedBlockInvariance() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "df2p-inv-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let packURL = dir.appending(component: "test.pack")
        try Self.writeSyntheticDF2PPack(to: packURL)
        let draft = try DFlash2PackLoader.loadDraftModel(from: packURL, targetHiddenSize: 64)
        #expect(draft.fc is QuantizedLinear)

        let io = TinyTargetIO(vocabSize: 64, hiddenSize: 64)
        let aux = MLXArray((0 ..< 128).map { Float($0 % 17 - 8) * Float(0.07) }, [1, 2, 64])
        let ring = draft.makeRingCache()
        draft.ingestContext(auxHidden: aux, startPos: 0, ringCache: ring)
        let anchor = MLXArray([Int32(2)]).reshaped(1, 1)
        let inc3 = draft.encodeDraftHiddenIncremental(anchorTokens: anchor, ringCache: ring, targetIO: io, queryOffset: 2, draftCount: 3)
        let inc1 = draft.encodeDraftHiddenIncremental(anchorTokens: anchor, ringCache: ring, targetIO: io, queryOffset: 2, draftCount: 1)
        let full3 = draft.encodeDraftHidden(anchorTokens: anchor, auxHidden: aux, targetIO: io, queryOffset: 2, draftCount: 3)
        eval(inc3, inc1, full3)

        let diffSlice = MLX.abs(inc1.asType(.float32) - inc3[0..., 0 ..< 1, 0...].asType(.float32)).max().item(Float.self)
        let diffFull = MLX.abs(inc3.asType(.float32) - full3.asType(.float32)).max().item(Float.self)
        #expect(diffSlice < 1e-4)
        #expect(diffFull < 2e-2)
    }
}

private extension Qwen4DecodeAndDFlash2PackTests {
    struct TinyTargetIO: DFlashSharedTargetIO {
        let embed: Embedding
        let head: Linear

        init(vocabSize: Int, hiddenSize: Int) {
            self.embed = Embedding(embeddingCount: vocabSize, dimensions: hiddenSize)
            self.head = Linear(hiddenSize, vocabSize, bias: false)
        }

        func embedTokens(_ tokens: MLXArray) -> MLXArray { embed(tokens) }
        func projectLogits(_ hidden: MLXArray) -> MLXArray { head(hidden) }
    }

    private static func sequentialGreedy(model: Qwen4ExpModel, cache: [any KVCache], prompt: [Int], steps: Int) -> [Int] {
        let p = MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count)
        let out = model(LMInput.Text(tokens: p), cache: cache, state: nil)
        let first = MLX.argMax(out.logits[0, -1, 0...], axis: -1)
        eval(first)
        return continueGreedy(model: model, cache: cache, seedToken: Int(first.item(Int32.self)), steps: steps)
    }

    private static func continueGreedy(model: Qwen4ExpModel, cache: [any KVCache], seedToken: Int, steps: Int) -> [Int] {
        var cur = seedToken
        var tokens: [Int] = []
        tokens.reserveCapacity(steps)
        for idx in 0 ..< steps {
            tokens.append(cur)
            if idx + 1 >= steps { break }
            let t = MLXArray([Int32(cur)]).reshaped(1, 1)
            let out = model(LMInput.Text(tokens: t), cache: cache, state: nil)
            let pick = MLX.argMax(out.logits[0, -1, 0...], axis: -1)
            eval(pick)
            cur = Int(pick.item(Int32.self))
        }
        return tokens
    }

    private static func deterministicQ4Bytes(rows: Int, cols: Int) -> [UInt8] {
        let blocksPerRow = cols / 32
        var bytes = [UInt8](repeating: 0, count: rows * blocksPerRow * 18)
        let scaleBits = Float16(0.125).bitPattern
        for r in 0 ..< rows {
            for b in 0 ..< blocksPerRow {
                let off = (r * blocksPerRow + b) * 18
                bytes[off] = UInt8(scaleBits & 0xFF)
                bytes[off + 1] = UInt8(scaleBits >> 8)
                for j in 0 ..< 16 {
                    bytes[off + 2 + j] = UInt8(((r * 13 + b * 7 + j * 5) & 0x0F) | (((r * 3 + j * 9) & 0x0F) << 4))
                }
            }
        }
        return bytes
    }

    private static func float32Bytes(count: Int, value: Float) -> Data {
        var data = Data(capacity: count * 4)
        var le = value.bitPattern.littleEndian
        for _ in 0 ..< count {
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        return data
    }

    private static func writeSyntheticDF2PPack(to url: URL) throws {
        var specs: [(name: String, dtype: String, rows: Int, cols: Int, data: Data)] = []
        func addQ4(_ name: String, _ rows: Int, _ cols: Int) {
            specs.append((name, "q4_0", rows, cols, Data(deterministicQ4Bytes(rows: rows, cols: cols))))
        }
        func addF32(_ name: String, _ rows: Int, _ cols: Int, _ val: Float = 1.0) {
            specs.append((name, "f32", rows, cols, float32Bytes(count: rows * cols, value: val)))
        }
        addQ4("fc.weight", 64, 64)
        addF32("hidden_norm.weight", 64, 1)
        addF32("norm.weight", 64, 1)
        addQ4("layers.0.self_attn.q_proj.weight", 64, 64)
        addQ4("layers.0.self_attn.k_proj.weight", 32, 64)
        addQ4("layers.0.self_attn.v_proj.weight", 32, 64)
        addQ4("layers.0.self_attn.o_proj.weight", 64, 64)
        addQ4("layers.0.mlp.gate_proj.weight", 128, 64)
        addQ4("layers.0.mlp.up_proj.weight", 128, 64)
        addQ4("layers.0.mlp.down_proj.weight", 64, 128)
        addQ4("layers.0.attention_conv.kernel_projection.weight", 16, 64)
        addQ4("layers.0.mlp_conv.kernel_projection.weight", 16, 64)
        addF32("layers.0.input_layernorm.weight", 64, 1)
        addF32("layers.0.post_attention_layernorm.weight", 64, 1)
        addF32("layers.0.self_attn.q_norm.weight", 16, 1)
        addF32("layers.0.self_attn.k_norm.weight", 16, 1)
        addF32("layers.0.attention_conv.base_kernel", 4, 64, 0.5)
        addF32("layers.0.mlp_conv.base_kernel", 4, 64, 0.5)
        addQ4("candidate_selector.hidden_projection.weight", 32, 64)
        addQ4("candidate_selector.predecessor_codebook", 64, 32)
        addQ4("candidate_selector.successor_codebook", 64, 32)

        var lines = [
            "cfg hidden 64", "cfg layers 1", "cfg heads 4", "cfg kv_heads 2", "cfg head_dim 16",
            "cfg inter 128", "cfg window 64", "cfg rope_theta 10000", "cfg eps 1e-06",
            "cfg block 4", "cfg conv_group 16", "cfg conv_kernel 2", "cfg mask_token 3",
            "cfg rank 32", "cfg top_k 4", "cfg taps 0", "cfg vocab 64",
        ]
        var body = Data()
        for spec in specs {
            let aligned = (body.count + 255) & ~255
            if aligned > body.count { body.append(Data(count: aligned - body.count)) }
            lines.append("t \(spec.name) \(spec.dtype) \(spec.rows) \(spec.cols) \(aligned) \(spec.data.count)")
            body.append(spec.data)
        }
        lines.append("end")
        var idxData = Data((lines.joined(separator: "\n") + "\n").utf8)
        let pad = ((12 + idxData.count + 255) & ~255) - (12 + idxData.count)
        if pad > 0 { idxData.append(Data(repeating: 0x20, count: pad)) }

        var out = Data(DFlash2PackLoader.magicBytes)
        var ver = UInt32(1).littleEndian
        var len = UInt32(idxData.count).littleEndian
        withUnsafeBytes(of: &ver) { out.append(contentsOf: $0) }
        withUnsafeBytes(of: &len) { out.append(contentsOf: $0) }
        out.append(idxData)
        out.append(body)
        try out.write(to: url, options: .atomic)
    }
}
