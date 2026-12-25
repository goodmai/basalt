import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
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

private final class TinyGGUFTargetModel: Module, LanguageModel {
    @ModuleInfo(key: "embed_tokens") var embedTokens: GGUFEmbedding

    override init() {
        _embedTokens.wrappedValue = GGUFEmbedding(type: .q4K, count: 32, dimensions: 256, dtype: .bfloat16)
        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray { inputs }
    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        LMOutput(logits: input.tokens, state: state)
    }
    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters) throws -> PrepareResult {
        .tokens(input.text)
    }
    func newCache(parameters: GenerateParameters?) throws -> [KVCache] { [] }
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
}

extension Qwen4DecodeAndDFlash2PackTests {
    @Test("DF2P loader rejects mismatched fc shape with modelConfigurationInvalid instead of weight apply error")
    func mismatchedFCShapeRejectedCleanly() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "df2p-shape-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let packURL = dir.appending(component: "test.pack")
        try Self.writeSyntheticDF2PPack(to: packURL)

        var caught: BasaltError?
        do {
            _ = try DFlash2PackLoader.loadDraftModel(from: packURL, targetHiddenSize: 128)
        } catch {
            caught = error
        }
        guard case .modelConfigurationInvalid(_, let reason) = caught else {
            Issue.record("Expected modelConfigurationInvalid, got \(String(describing: caught))")
            return
        }
        #expect(reason.contains("incompatible with target hidden_size=128"))
    }

    @Test("DF2P target hidden inference reads embedding width and rejects mismatched target packs")
    func inferredHiddenSizeAndSidecarMismatch() throws {
        let tinyTarget = try TinyModel.make(.qwen3Small)
        #expect(DFlash2PackLoader.inferredHiddenSize(for: tinyTarget) == 64)

        let wideJSON = TinyModel.Family.qwen3Small.config
            .replacingOccurrences(of: "\"hidden_size\": 64", with: "\"hidden_size\": 128")
        let wideTarget = Qwen3Model(try JSONDecoder.json5().decode(Qwen3Configuration.self, from: Data(wideJSON.utf8)))
        #expect(DFlash2PackLoader.inferredHiddenSize(for: wideTarget) == 128)

        let dir = FileManager.default.temporaryDirectory.appending(path: "df2p-target-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let packURL = dir.appending(component: "test.pack")
        try Self.writeSyntheticDF2PPack(to: packURL)
        var caught: BasaltError?
        do {
            _ = try DFlash2PackLoader.loadSidecarDrafter(packURL: packURL, target: wideTarget)
        } catch {
            caught = error
        }
        guard case .modelConfigurationInvalid(_, let reason) = caught else {
            Issue.record("Expected modelConfigurationInvalid, got \(String(describing: caught))")
            return
        }
        #expect(reason.contains("hidden_size=128"))
    }

    @Test("DF2P loader rejects missing fc, duplicate fc entries in both orders, and fc alias duplicates")
    func missingOrDuplicateFCRejected() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "df2p-fc-dup-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let validFC = Data(Self.deterministicQ4Bytes(rows: 64, cols: 64))
        let badFC = Data(Self.deterministicQ4Bytes(rows: 64, cols: 128))
        let cases: [(String, [SyntheticDF2PTensorSpec])] = [
            ("missing", []),
            ("valid_then_bad", [.init(name: "fc.weight", dtype: "q4_0", rows: 64, cols: 64, data: validFC), .init(name: "fc.weight", dtype: "q4_0", rows: 64, cols: 128, data: badFC)]),
            ("bad_then_valid", [.init(name: "fc.weight", dtype: "q4_0", rows: 64, cols: 128, data: badFC), .init(name: "fc.weight", dtype: "q4_0", rows: 64, cols: 64, data: validFC)]),
            ("alias_dup", [.init(name: "fc", dtype: "q4_0", rows: 64, cols: 64, data: validFC), .init(name: "fc.weight", dtype: "q4_0", rows: 64, cols: 64, data: validFC)]),
            ("alias_f32", [.init(name: "fc", dtype: "f32", rows: 64, cols: 64, data: Self.float32Bytes(count: 64 * 64, value: 0.1))]),
        ]
        for (label, fcSpecs) in cases {
            let url = dir.appending(component: "\(label).pack")
            try Self.writeSyntheticDF2PPack(to: url, options: .init(fcOverride: fcSpecs))
            var caught: BasaltError?
            do {
                _ = try DFlash2PackLoader.loadDraftModel(from: url, targetHiddenSize: 64)
            } catch {
                caught = error
            }
            guard case .weightsCorrupted = caught else {
                Issue.record("Case \(label): expected weightsCorrupted, got \(String(describing: caught))")
                return
            }
        }
    }

    @Test("DF2P loader rejects non-positive or overflowing targetHiddenSize and malformed tensor payloads")
    func overflowAndPayloadValidation() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "df2p-ov-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let twoTapURL = dir.appending(component: "twotap.pack")
        try Self.writeSyntheticDF2PPack(to: twoTapURL, options: .init(taps: "0,1"))
        for badHidden in [0, -8, Int.max] {
            var caught: BasaltError?
            do {
                _ = try DFlash2PackLoader.loadDraftModel(from: twoTapURL, targetHiddenSize: badHidden)
            } catch {
                caught = error
            }
            guard case .modelConfigurationInvalid = caught else {
                Issue.record("hidden=\(badHidden): expected modelConfigurationInvalid, got \(String(describing: caught))")
                return
            }
        }

        let shortPayloadURL = dir.appending(component: "short.pack")
        try Self.writeSyntheticDF2PPack(
            to: shortPayloadURL,
            options: .init(fcOverride: [.init(name: "fc.weight", dtype: "q4_0", rows: 64, cols: 64, data: Data(count: 18))])
        )
        let unalignedURL = dir.appending(component: "unaligned.pack")
        try Self.writeSyntheticDF2PPack(
            to: unalignedURL,
            options: .init(fcOverride: [.init(name: "fc.weight", dtype: "q4_0", rows: 64, cols: 48, data: Data(count: 64 * 18))])
        )
        for url in [shortPayloadURL, unalignedURL] {
            var caught: BasaltError?
            do {
                _ = try DFlash2PackLoader.loadDraftModel(from: url, targetHiddenSize: 64)
            } catch {
                caught = error
            }
            guard case .weightsCorrupted = caught else {
                Issue.record("\(url.lastPathComponent): expected weightsCorrupted, got \(String(describing: caught))")
                return
            }
        }
    }

    @Test("DF2P target hidden inference returns logical dimensions for GGUFEmbedding")
    func inferredHiddenSizeForGGUFEmbedding() {
        let ggufTarget = TinyGGUFTargetModel()
        #expect(ggufTarget.embedTokens.weight.dim(-1) == 144)
        #expect(DFlash2PackLoader.inferredHiddenSize(for: ggufTarget) == 256)
    }
}

extension Qwen4DecodeAndDFlash2PackTests {
    @Test("DF2P metadata preflight rejects overflowed omitted hidden/inter, extreme window, and extreme heads before makeConfig")
    func metadataPreflightRejectsOverflow() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "df2p-meta-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let omittedURL = dir.appending(component: "omitted.pack")
        try Self.writeSyntheticDF2PPack(to: omittedURL, options: .init(cfgOverrides: ["hidden": nil, "inter": nil], taps: "0,1"))
        let windowURL = dir.appending(component: "window.pack")
        try Self.writeSyntheticDF2PPack(to: windowURL, options: .init(cfgOverrides: ["window": "\(Int.max)"]))
        let hiddenURL = dir.appending(component: "hidden.pack")
        try Self.writeSyntheticDF2PPack(to: hiddenURL, options: .init(cfgOverrides: ["hidden": "\(Int.max)"]))
        let headsURL = dir.appending(component: "heads.pack")
        try Self.writeSyntheticDF2PPack(to: headsURL, options: .init(cfgOverrides: ["heads": "\(Int.max)"]))
        let layersURL = dir.appending(component: "layers.pack")
        try Self.writeSyntheticDF2PPack(to: layersURL, options: .init(cfgOverrides: ["layers": "\(Int.max)"]))
        let interURL = dir.appending(component: "inter.pack")
        try Self.writeSyntheticDF2PPack(to: interURL, options: .init(cfgOverrides: ["inter": "\(Int.max)"]))

        let cases: [(URL, Int)] = [
            (omittedURL, Int.max),
            (windowURL, 64),
            (hiddenURL, 64),
            (headsURL, 64),
            (layersURL, 64),
            (interURL, 64),
        ]
        for (url, targetHidden) in cases {
            var caught: BasaltError?
            do {
                _ = try DFlash2PackLoader.loadDraftModel(from: url, targetHiddenSize: targetHidden)
            } catch {
                caught = error
            }
            guard case .modelConfigurationInvalid = caught else {
                Issue.record("\(url.lastPathComponent): expected modelConfigurationInvalid, got \(String(describing: caught))")
                return
            }
        }
    }

    @Test("DF2P loader rejects colliding emitted scale/bias keys in both tensor orders")
    func collidingEmittedKeysRejected() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "df2p-collide-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let validFC = Data(Self.deterministicQ4Bytes(rows: 64, cols: 64))
        let fakeScales = Data(count: 64 * 2 * 4)
        let orders: [(String, [SyntheticDF2PTensorSpec])] = [
            ("fc_then_scales", [.init(name: "fc.weight", dtype: "q4_0", rows: 64, cols: 64, data: validFC), .init(name: "fc.scales", dtype: "f32", rows: 64, cols: 2, data: fakeScales)]),
            ("scales_then_fc", [.init(name: "fc.scales", dtype: "f32", rows: 64, cols: 2, data: fakeScales), .init(name: "fc.weight", dtype: "q4_0", rows: 64, cols: 64, data: validFC)]),
            ("fc_then_biases", [.init(name: "fc.weight", dtype: "q4_0", rows: 64, cols: 64, data: validFC), .init(name: "fc.biases", dtype: "f32", rows: 64, cols: 2, data: fakeScales)]),
        ]
        for (label, fcSpecs) in orders {
            let url = dir.appending(component: "\(label).pack")
            try Self.writeSyntheticDF2PPack(to: url, options: .init(fcOverride: fcSpecs))
            var caught: BasaltError?
            do {
                _ = try DFlash2PackLoader.loadDraftModel(from: url, targetHiddenSize: 64)
            } catch {
                caught = error
            }
            guard case .weightsCorrupted(_, let reason) = caught else {
                Issue.record("\(label): expected weightsCorrupted, got \(String(describing: caught))")
                return
            }
            #expect(reason.contains("colliding output tensor key"))
        }
    }

    @Test("DF2P geometry validation accepts two canonical layers and rejects decoy gate_proj replacing layer 1")
    func canonicalGateProjLayerMatching() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "df2p-gates-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let validTwoURL = dir.appending(component: "two_valid.pack")
        try Self.writeSyntheticDF2PPack(to: validTwoURL, options: .init(cfgOverrides: ["layers": "2"], extraLayer1: true))
        let loaded = try DFlash2PackLoader.loadDraftModel(from: validTwoURL, targetHiddenSize: 64)
        #expect(loaded.config.numHiddenLayers == 2)

        let decoyURL = dir.appending(component: "two_decoy.pack")
        try Self.writeSyntheticDF2PPack(
            to: decoyURL,
            options: .init(
                fcOverride: [
                    .init(name: "fc.weight", dtype: "q4_0", rows: 64, cols: 64, data: Data(Self.deterministicQ4Bytes(rows: 64, cols: 64))),
                    .init(name: "extra.mlp.gate_proj.weight", dtype: "q4_0", rows: 128, cols: 64, data: Data(Self.deterministicQ4Bytes(rows: 128, cols: 64))),
                ],
                cfgOverrides: ["layers": "2"],
                extraLayer1: true,
                includeLayer1Gate: false
            )
        )
        var caught: BasaltError?
        do {
            _ = try DFlash2PackLoader.loadDraftModel(from: decoyURL, targetHiddenSize: 64)
        } catch {
            caught = error
        }
        guard case .modelConfigurationInvalid = caught else {
            Issue.record("Expected modelConfigurationInvalid for decoy gate_proj, got \(String(describing: caught))")
            return
        }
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

    struct SyntheticDF2PTensorSpec {
        let name: String
        let dtype: String
        let rows: Int
        let cols: Int
        let data: Data
    }

    struct SyntheticDF2POptions {
        var fcOverride: [SyntheticDF2PTensorSpec]?
        var cfgOverrides: [String: String?] = [:]
        var taps: String = "0"
        var extraLayer1: Bool = false
        var includeLayer1Gate: Bool = true
    }

    private static func layerSpecs(_ index: Int, includeGate: Bool) -> [SyntheticDF2PTensorSpec] {
        let p = "layers.\(index)"
        let q4: (String, Int, Int) -> SyntheticDF2PTensorSpec = { name, r, c in
            .init(name: name, dtype: "q4_0", rows: r, cols: c, data: Data(deterministicQ4Bytes(rows: r, cols: c)))
        }
        let f32: (String, Int, Int, Float) -> SyntheticDF2PTensorSpec = { name, r, c, v in
            .init(name: name, dtype: "f32", rows: r, cols: c, data: float32Bytes(count: r * c, value: v))
        }
        var out = [
            q4("\(p).self_attn.q_proj.weight", 64, 64),
            q4("\(p).self_attn.k_proj.weight", 32, 64),
            q4("\(p).self_attn.v_proj.weight", 32, 64),
            q4("\(p).self_attn.o_proj.weight", 64, 64),
        ]
        if includeGate { out.append(q4("\(p).mlp.gate_proj.weight", 128, 64)) }
        out.append(contentsOf: [
            q4("\(p).mlp.up_proj.weight", 128, 64),
            q4("\(p).mlp.down_proj.weight", 64, 128),
            q4("\(p).attention_conv.kernel_projection.weight", 16, 64),
            q4("\(p).mlp_conv.kernel_projection.weight", 16, 64),
            f32("\(p).input_layernorm.weight", 64, 1, 1.0),
            f32("\(p).post_attention_layernorm.weight", 64, 1, 1.0),
            f32("\(p).self_attn.q_norm.weight", 16, 1, 1.0),
            f32("\(p).self_attn.k_norm.weight", 16, 1, 1.0),
            f32("\(p).attention_conv.base_kernel", 4, 64, 0.5),
            f32("\(p).mlp_conv.base_kernel", 4, 64, 0.5),
        ])
        return out
    }

    private static func writeSyntheticDF2PPack(
        to url: URL,
        options: SyntheticDF2POptions = .init()
    ) throws {
        var specs = options.fcOverride ?? [.init(name: "fc.weight", dtype: "q4_0", rows: 64, cols: 64, data: Data(deterministicQ4Bytes(rows: 64, cols: 64)))]
        specs.append(.init(name: "hidden_norm.weight", dtype: "f32", rows: 64, cols: 1, data: float32Bytes(count: 64, value: 1.0)))
        specs.append(.init(name: "norm.weight", dtype: "f32", rows: 64, cols: 1, data: float32Bytes(count: 64, value: 1.0)))
        specs.append(contentsOf: layerSpecs(0, includeGate: true))
        if options.extraLayer1 { specs.append(contentsOf: layerSpecs(1, includeGate: options.includeLayer1Gate)) }
        specs.append(.init(name: "candidate_selector.hidden_projection.weight", dtype: "q4_0", rows: 32, cols: 64, data: Data(deterministicQ4Bytes(rows: 32, cols: 64))))
        specs.append(.init(name: "candidate_selector.predecessor_codebook", dtype: "q4_0", rows: 64, cols: 32, data: Data(deterministicQ4Bytes(rows: 64, cols: 32))))
        specs.append(.init(name: "candidate_selector.successor_codebook", dtype: "q4_0", rows: 64, cols: 32, data: Data(deterministicQ4Bytes(rows: 64, cols: 32))))

        var lines = [
            "cfg hidden 64", "cfg layers 1", "cfg heads 4", "cfg kv_heads 2", "cfg head_dim 16",
            "cfg inter 128", "cfg window 64", "cfg rope_theta 10000", "cfg eps 1e-06",
            "cfg block 4", "cfg conv_group 16", "cfg conv_kernel 2", "cfg mask_token 3",
            "cfg rank 32", "cfg top_k 4", "cfg taps \(options.taps)", "cfg vocab 64",
        ].compactMap { line -> String? in
            let parts = line.split(separator: " ", maxSplits: 2)
            guard parts.count == 3, parts[0] == "cfg", let rep = options.cfgOverrides[String(parts[1])] else { return line }
            return rep.map { "cfg \(parts[1]) \($0)" }
        }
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
