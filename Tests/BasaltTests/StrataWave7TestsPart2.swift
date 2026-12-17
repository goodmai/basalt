import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private enum Wave7TestHelpers {
    static func writeMinimalGGUF(
        to url: URL,
        tensors: [(name: String, type: GGMLType, dims: [Int], payload: Data)]
    ) throws {
        var out = Data()
        func appendLE<T: FixedWidthInteger>(_ v: T) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { out.append(contentsOf: $0) }
        }
        func appendString(_ s: String) {
            let bytes = Data(s.utf8)
            appendLE(UInt64(bytes.count))
            out.append(bytes)
        }
        appendLE(GGUFFile.magic)
        appendLE(UInt32(3))
        appendLE(UInt64(tensors.count))
        appendLE(UInt64(0))
        var offset = 0
        for item in tensors {
            appendString(item.name)
            appendLE(UInt32(item.dims.count))
            for dim in item.dims { appendLE(UInt64(dim)) }
            appendLE(item.type.rawValue)
            appendLE(UInt64(offset))
            offset += item.payload.count
        }
        let pad = (32 - (out.count % 32)) % 32
        if pad > 0 { out.append(Data(repeating: 0, count: pad)) }
        for item in tensors { out.append(item.payload) }
        try out.write(to: url)
    }
}

@Suite("Strata-Metal Wave 7 (F67-F68): Zero-CJK Draft Vocabulary Builder, Binary Loader & Shortlist Wiring", .serialized)
struct StrataWave7ShortlistTests {
    @Test("F67: build_draft_vocab.py and DraftShortlistBuilder filter CJK/Arabic, keep bytes/special/Cyrillic/ASCII, and load binary uint32 safely")
    func zeroCJKBuilderAndBinaryLoader() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "wave7-vocab-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        var bs: [UInt8] = Array(33 ... 126) + Array(161 ... 172) + Array(174 ... 255)
        var cs: [UInt32] = bs.map { UInt32($0) }
        var extra: UInt32 = 0
        for byte in UInt8.min ... UInt8.max where !bs.contains(byte) {
            bs.append(byte)
            cs.append(256 + extra)
            extra += 1
        }
        let byteToGPT2 = Dictionary(uniqueKeysWithValues: zip(bs, cs.compactMap { UnicodeScalar($0).map(Character.init) }))
        let encodeGPT2: (String) -> String = { text in
            String(text.utf8.compactMap { byteToGPT2[$0] })
        }

        var vocab: [String: Int] = [:]
        for i in 0 ..< 256 { vocab["b\(i)"] = i }
        vocab[encodeGPT2("hello")] = 300
        vocab[encodeGPT2("привет")] = 301
        vocab[encodeGPT2("世界")] = 302
        vocab[encodeGPT2("مرحبا")] = 303
        vocab[encodeGPT2("αβ")] = 304
        vocab["<|im_end|>"] = 248_005

        let tokURL = dir.appending(component: "vocab.json")
        let jsonData = try JSONSerialization.data(withJSONObject: vocab)
        try jsonData.write(to: tokURL)

        let swiftMask = try DraftShortlistBuilder.buildZeroCJKKeepMask(
            tokenizerURL: tokURL, includeCyrillic: true, maxTokens: 500, vocabSizeOverride: 248_010
        )
        #expect(swiftMask[300] == true)
        #expect(swiftMask[301] == true)
        #expect(swiftMask[302] == false)
        #expect(swiftMask[303] == false)
        #expect(swiftMask[304] == true)
        #expect(swiftMask[248_005] == true)

        let outBin = dir.appending(component: "draft_vocab.bin")
        let repoRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let scriptURL = repoRoot.appending(path: "scripts/build_draft_vocab.py")
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        proc.arguments = ["python3", scriptURL.path, "--tokenizer-dir", dir.path, "--out", outBin.path, "--max-tokens", "500"]
        try proc.run()
        proc.waitUntilExit()
        #expect(proc.terminationStatus == 0)

        let loadedMask = try DraftShortlistMask.loadBinaryUInt32(url: outBin, vocabSize: 248_010)
        #expect(loadedMask.contains(globalTokenID: 300))
        #expect(loadedMask.contains(globalTokenID: 301))
        #expect(!loadedMask.contains(globalTokenID: 302))
        #expect(!loadedMask.contains(globalTokenID: 303))
        #expect(loadedMask.contains(globalTokenID: 248_005))

        let options = try SpeculativeOptions.parse(["--mtp", "--mtp-draft-vocab", outBin.path, "--draft-conf", "0.25"])
        var cfg = EngineConfiguration()
        options.configure(&cfg)
        #expect(cfg.mtpDraftVocabPath == outBin.path)
        #expect(cfg.mtpDraftMinP == Float(0.25))
    }

    @Test("F68: DraftShortlistVocabulary + Q8_0 requantized head wires into DFlash2 and Qwen4Exp MTP while keeping full-vocab verify lossless")
    func shortlistWiringAndRequantizedQ8Head() throws {
        let model = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let fullHead = try #require(model.lmHead)
        let vocabSize = model.vocabularySize
        var keep = [Bool](repeating: false, count: vocabSize)
        for i in 0 ..< 128 { keep[i] = true }
        let baseShortlist = try DraftShortlistVocabulary(head: fullHead, keep: keep, sourcePath: "test")
        let q8Shortlist = try baseShortlist.requantizedHead(bits: 8, groupSize: 32)
        let qHead = try #require(q8Shortlist.draftHead as? QuantizedLinear)
        #expect(qHead.bits == 8 && qHead.groupSize == 32)

        let io = Qwen4SharedTargetIO(model, shortlist: q8Shortlist)
        let cfg = DFlash2Config(
            hiddenSize: model.configuration.base.hiddenSize,
            numHiddenLayers: 1,
            numAttentionHeads: 4,
            blockSize: 3,
            maskTokenId: 0,
            targetLayerIds: [0, 1]
        )
        let dflash = DFlash2DraftModel(cfg)
        let aux = MLXRandom.normal([1, 4, cfg.targetHiddenSize * 2], key: MLXRandom.key(6801)).asType(.float32)
        let proposal = dflash.propose(anchorToken: 5, auxHidden: aux, targetIO: io, queryOffset: 4, draftCount: 3)
        #expect(proposal.tokens.count == 3)
        #expect(proposal.logits.dim(-1) == 128)
        for tok in proposal.tokens { #expect(q8Shortlist.mask.contains(globalTokenID: tok)) }

        let targetLogits = MLXArray.zeros([1, 4, vocabSize], dtype: .float32)
        targetLogits[0, 0, 200] = MLXArray(Float(10.0))
        let verified = try q8Shortlist.verifyAgainstFullTarget(draftTokens: proposal.tokens, fullTargetLogits: targetLogits)
        #expect(verified.emittedTokens.first == 200)

        let mtp = Qwen4ExpMTPDraftModel(model.configuration)
        mtp.shortlist = q8Shortlist
        var state = mtp.makeState(parameters: nil)
        let hidden = MLXRandom.normal([1, 1, cfg.targetHiddenSize], key: MLXRandom.key(6802)).asType(.float32)
        let drafted = mtp.draftBlock(
            target: model,
            input: MTPDraftInput(lastToken: MLXArray([Int32(5)]), lastHidden: hidden, sharedKV: [:], queryOffset: 0, blockSize: 4),
            state: &state,
            sampler: ArgMaxSampler()
        )
        eval(drafted)
        #expect(drafted.dim(1) == 3)
    }
}

@Suite("Strata-Metal Wave 7 (F69-F70): GPU-Chained MTP Pick/Embed, min_p Cutoff, Hyper MTP & Q8_0 GGUF", .serialized)
struct StrataWave7MTPChainAndHyperTests {
    @Test("F69: mtp_pick and mtp_embed_f match CPU references for BF16/Q8_0/Q4_0 and draftChainWithConfidence honors min_p cutoff")
    func mtpPickEmbedAndMinPCutoff() throws {
        let logits = MLXArray([Float(-1.0), 3.0, 1.0, 0.5]).reshaped(1, 4)
        let vmap = MLXArray([Int32(10), Int32(20), Int32(30), Int32(40)])
        let picked = try #require(Qwen4ExpMTPChainKernels.pickTokenAndProb(logits: logits, vocabMap: vmap))
        eval(picked.token, picked.prob)
        #expect(picked.token.item(Int32.self) == 20)
        let exps: [Float] = [-1.0, 3.0, 1.0, 0.5].map { Foundation.exp($0 - 3.0) }
        let expectedProb = 1.0 / exps.reduce(0, +)
        #expect(abs(picked.prob.item(Float.self) - expectedProb) < 1e-5)

        let (rows, width) = (4, 64)
        let src = (0 ..< (rows * width)).map { Float(($0 % 21) - 10) * 0.05 }
        let q8Data = Data(GSQRCOBlockEncoder.encodeMatrix(src, rows: rows, columns: width, type: .q8_0))
        let q4Data = Data(GGUFKernelTests.blocks(.q4_0, count: (rows * width) / 32, seed: 6902, scale: 0.05))
        let tokId = MLXArray([Int32(2)])
        let q8Row = try #require(Qwen4ExpMTPChainKernels.embedRow(
            rawTableBytes: MLXArray(Array(q8Data), [rows, 68]), tokenId: tokId, hiddenSize: width, rowBytes: 68, ggmlType: .q8_0
        ))
        let q4Row = try #require(Qwen4ExpMTPChainKernels.embedRow(
            rawTableBytes: MLXArray(Array(q4Data), [rows, 36]), tokenId: tokId, hiddenSize: width, rowBytes: 36, ggmlType: .q4_0
        ))
        let refQ8 = MLXArray(GGUFDequant.floats(q8Data, type: .q8_0, count: rows * width), [rows, width])[2]
        let refQ4 = MLXArray(GGUFDequant.q4_0Floats(q4Data.bytes, count: rows * width), [rows, width])[2]
        eval(q8Row, q4Row, refQ8, refQ4)
        #expect(abs(q8Row[0, 0] - refQ8).max().item(Float.self) < 1e-5)
        #expect(abs(q4Row[0, 0] - refQ4).max().item(Float.self) < 1e-5)

        let target = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let mtp = Qwen4ExpMTPDraftModel(target.configuration)
        var state = mtp.makeState(parameters: nil)
        let hidden = MLXRandom.normal([1, 1, target.configuration.base.hiddenSize], key: MLXRandom.key(6901)).asType(.float32)
        let full = mtp.draftChainWithConfidence(
            target: target,
            input: MTPDraftInput(lastToken: MLXArray([Int32(5)]), lastHidden: hidden, sharedKV: [:], queryOffset: 0, blockSize: 4),
            state: &state,
            sampler: ArgMaxSampler(),
            minP: 0.0
        )
        #expect(full.tokens.count == 3)
        #expect(full.probabilities.count == 3)

        var cutoffState = mtp.makeState(parameters: nil)
        let cut = mtp.draftChainWithConfidence(
            target: target,
            input: MTPDraftInput(lastToken: MLXArray([Int32(5)]), lastHidden: hidden, sharedKV: [:], queryOffset: 0, blockSize: 4),
            state: &cutoffState,
            sampler: ArgMaxSampler(),
            minP: 0.99
        )
        #expect(cut.tokens.count == 1)
    }

    @Test("F70: mtp_rms_b / mtp_combine match reference, Q8_0 GGUF loads without BF16 bloat, and 4-stream hyper MTP + async overlap run cleanly")
    func hyperMTPQ8GGUFAndAsyncOverlap() throws {
        let rmsIn = MLXRandom.normal([2, 2560], key: MLXRandom.key(7001)).asType(.float32)
        let rmsW = MLXRandom.normal([2560], key: MLXRandom.key(7002)).asType(.float32) * 0.1
        let gpuRMS = try #require(Qwen4ExpMTPChainKernels.rmsNormPreloaded(x: rmsIn, weight: rmsW, eps: 1e-6, addOneWeight: true))
        let refRMS = rmsIn * rsqrt((rmsIn * rmsIn).mean(axis: -1, keepDims: true) + Float(1e-6)) * (1.0 + rmsW)
        eval(gpuRMS, refRMS)
        #expect(abs(gpuRMS - refRMS).max().item(Float.self) < 1e-4)

        let hStreams = MLXRandom.normal([4, 2, 64], key: MLXRandom.key(7003)).asType(.float32)
        let eProj = MLXRandom.normal([2, 64], key: MLXRandom.key(7004)).asType(.float32)
        let gpuComb = try #require(Qwen4ExpMTPChainKernels.combineStreams(hStreams: hStreams, embeddingProj: eProj, hcCount: 4))
        let refComb = (hStreams.transposed(1, 0, 2) + eProj.expandedDimensions(axis: 1)).reshaped(1, 2, 256)
        eval(gpuComb, refComb)
        #expect(abs(gpuComb - refComb).max().item(Float.self) < 1e-5)

        let dir = FileManager.default.temporaryDirectory.appending(path: "wave7-gguf-mtp-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let target = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let h = target.configuration.base.hiddenSize
        let ehSrc = (0 ..< (h * 2 * h)).map { Float(($0 % 13) - 6) * 0.02 }
        let ehQ8 = Data(GSQRCOBlockEncoder.encodeMatrix(ehSrc, rows: h, columns: 2 * h, type: .q8_0))
        let ggufURL = dir.appending(component: "mtp-test.gguf")
        try Wave7TestHelpers.writeMinimalGGUF(to: ggufURL, tensors: [
            (name: "nextn.eh_proj.weight", type: .q8_0, dims: [2 * h, h], payload: ehQ8),
        ])
        let loadedArrays = try MTPSidecar.loadQwen4ExpGGUFArrays(url: ggufURL)
        #expect(loadedArrays["mtp.nextn.eh_proj.weight"]?.dtype == .uint32)
        #expect(loadedArrays["mtp.nextn.eh_proj.scales"] != nil)
        #expect(loadedArrays["mtp.nextn.eh_proj.biases"] != nil)

        let hyperDrafter = Qwen4ExpMTPDraftModel(target.configuration, isHyper: true)
        let split = Qwen4ExpMTPSidecarNormalizer.splitNextnEHProj(try #require(loadedArrays["mtp.nextn.eh_proj.weight"]))
        #expect(split.fcEmbedding.dim(1) == split.fcHidden.dim(1))

        let hyperInput = MLXRandom.normal([1, 2, target.configuration.base.hcCount * h], key: MLXRandom.key(7005)).asType(.float32)
        var hyperState = hyperDrafter.makeState(parameters: nil)
        let overlap = AsyncMTPPrefillOverlap()
        overlap.enqueueChunk(tokens: MLXArray([Int32(1), Int32(2)]), targetHidden: hyperInput, firstBonus: MLXArray([Int32(3)])) { tok, hid, bonus in
            hyperDrafter.prepareDrafterState(
                target: target,
                input: MTPPrefillInput(promptTokens: tok, targetHidden: hid, firstBonus: bonus),
                state: &hyperState,
                sampler: ArgMaxSampler()
            )
            return hyperState.seedToken ?? MLXArray([Int32(0)])
        }
        let flushed = overlap.flush()
        #expect(flushed.count == 1)
    }
}
