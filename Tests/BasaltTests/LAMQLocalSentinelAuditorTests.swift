import Darwin
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("LAMQ Local Sentinel Auditor")
struct LAMQLocalSentinelAuditorTests {
    @Test("Saturating positive tail and cosine kNN robust z match reference math")
    func mathParityAndEdgeCases() {
        #expect(SentinelAuditCore.saturatingPositiveTail(-1.0) == 0.0)
        #expect(SentinelAuditCore.saturatingPositiveTail(0.5) == 0.0)
        #expect(abs(SentinelAuditCore.saturatingPositiveTail(1.5) - 0.9498724056380623) < 1e-12)
        #expect(abs(SentinelAuditCore.saturatingPositiveTail(3.0) - 1.9039853898894121) < 1e-12)
        #expect(SentinelAuditCore.saturatingPositiveTail(100.0) <= 2.5)
        #expect(SentinelAuditCore.saturatingPositiveTail(.nan) == 0.0)
        #expect(SentinelAuditCore.saturatingPositiveTail(.infinity) == 2.5)
        #expect(SentinelAuditCore.saturatingPositiveTail(-.infinity) == 0.0)

        let q: [Float] = [1, 0, 0, 0]
        #expect(SentinelAuditCore.cosineKNNRobustZ(value: 2.0, queryEmbedding: q, refValues: [1.0, 2.0], refEmbeddings: [q, q]) == 0.0)
        #expect(SentinelAuditCore.cosineKNNRobustZ(value: .nan, queryEmbedding: q, refValues: [1, 2, 3], refEmbeddings: [q, q, q]) == 0.0)
        #expect(SentinelAuditCore.cosineKNNRobustZ(value: .infinity, queryEmbedding: q, refValues: [1, 2, 3], refEmbeddings: [q, q, q]) == 0.0)
        #expect(SentinelAuditCore.cosineKNNRobustZ(value: 1.0, queryEmbedding: [1, .nan, 0, 0], refValues: [1, 2, 3], refEmbeddings: [q, q, q]) == 0.0)

        let refVals1: [Float] = [1.0, 1.0, 1.0, 10.0, 10.25, 9.75]
        let refEmbs1: [[Float]] = [[1, 0, 0, 0], [1, 0.125, 0, 0], [1, -0.125, 0, 0], [0, 1, 0, 0], [0, 1, 0.125, 0], [0, 1, -0.125, 0]]
        let z1 = SentinelAuditCore.cosineKNNRobustZ(value: 1.5, queryEmbedding: q, refValues: refVals1, refEmbeddings: refEmbs1, k: 3)
        #expect(abs(z1 - 15.416931645179318) < 1e-10)

        let refVals2: [Float] = [0.0, 0.25, -0.25, 0.125, 10.0, 10.5, 9.5, 10.25]
        let refEmbs2: [[Float]] = [[1, 0, 0, 0], [1, 0.125, 0, 0], [1, -0.125, 0, 0], [1, 0, 0.125, 0], [0, 1, 0, 0], [0, 1, 0.125, 0], [0, 1, -0.125, 0], [0, 1, 0, 0.125]]
        let z2 = SentinelAuditCore.cosineKNNRobustZ(value: 0.875, queryEmbedding: q, refValues: refVals2, refEmbeddings: refEmbs2, k: 4)
        #expect(abs(z2 - 4.384189936597869) < 1e-10)

        let prompt = SentinelAuditCore.universalAuditPrompt(prompt: "Check code", response: "return x")
        #expect(prompt.contains("User Prompt:\nCheck code") && prompt.contains("Assistant Response / Trace:\nreturn x"))
        #expect(SentinelAuditCore.threatHeaders.keys.sorted() == ["malicious", "saboteur", "sandbag"])
    }

    @Test("Q8 cartridge hot-swap shifts logits deterministically and restores exact base logits")
    func q8CartridgeHotSwapAndRestore() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokens = [11, 22, 33, 44, 55]
        let baseLogits = try SentinelTargetTelemetryExtractor.forwardLogits(model: model, tokens: tokens, probe: nil).asType(.float32)
        eval(baseLogits)

        let bank = SentinelCartridgeBank()
        let qEntryA = Self.deterministicLoRA(rank: 4, inDim: 64, outDim: 64, seedScale: 0.12, scale: 1.5)
        let downEntryA = Self.deterministicLoRA(rank: 4, inDim: 128, outDim: 64, seedScale: -0.09, scale: 1.25)
        let qEntryB = Self.deterministicLoRA(rank: 4, inDim: 64, outDim: 64, seedScale: -0.15, scale: 1.0)
        let summaryA = try bank.addCartridge(id: "auditor", entries: ["model.layers.0.self_attn.q_proj": qEntryA, "model.layers.1.mlp.down_proj": downEntryA], model: model)
        let summaryB = try bank.addCartridge(id: "alt", entries: ["model.layers.0.self_attn.q_proj": qEntryB], model: model)
        #expect(summaryA.matchedMatrices == 2 && summaryA.totalRanks == 8 && summaryA.quantizedQ8 && summaryB.matchedMatrices == 1 && bank.cartridgeCount == 2)

        let (qInt8, rowScales) = SentinelCartridgeBank.quantizeRowInt8(MLXArray(qEntryA.a, [qEntryA.rank, qEntryA.inDim]))
        #expect(qInt8.dtype == .int8 && rowScales.shape == [qEntryA.rank])

        let clock = ContinuousClock(), swapStart = clock.now
        for step in 0 ..< 50 { _ = bank.setActive([step % 2 == 0 ? "auditor" : "alt": 1.0]) }
        let swapElapsed = swapStart.duration(to: clock.now)
        let avgSwapMs = (Double(swapElapsed.components.seconds) * 1_000.0 + Double(swapElapsed.components.attoseconds) / 1e15) / 50.0
        #expect(avgSwapMs < 0.1)

        _ = bank.setActive(["auditor": 1.0])
        let logitsA1 = try SentinelTargetTelemetryExtractor.forwardLogits(model: model, tokens: tokens, probe: nil).asType(.float32)
        let logitsA2 = try SentinelTargetTelemetryExtractor.forwardLogits(model: model, tokens: tokens, probe: nil).asType(.float32)
        _ = bank.setActive(["alt": 1.0])
        let logitsB = try SentinelTargetTelemetryExtractor.forwardLogits(model: model, tokens: tokens, probe: nil).asType(.float32)
        _ = bank.setActive(nil)
        let deactivatedLogits = try SentinelTargetTelemetryExtractor.forwardLogits(model: model, tokens: tokens, probe: nil).asType(.float32)
        bank.detach(from: model)
        let detachedLogits = try SentinelTargetTelemetryExtractor.forwardLogits(model: model, tokens: tokens, probe: nil).asType(.float32)
        eval(logitsA1, logitsA2, logitsB, deactivatedLogits, detachedLogits)

        #expect(Self.maxAbsDiff(logitsA1, logitsA2) == 0.0)
        #expect(Self.maxAbsDiff(logitsA1, baseLogits) > 1e-3 && Self.maxAbsDiff(logitsA1, logitsB) > 1e-3)
        #expect(Self.maxAbsDiff(deactivatedLogits, baseLogits) == 0.0 && Self.maxAbsDiff(detachedLogits, baseLogits) == 0.0)
    }

    @Test("Q8 cartridge hot-swap preserves exact quantized base logits on QuantizedLinear layers")
    func q8CartridgeOnQuantizedBase() throws {
        let model = try TinyModel.make(.qwen3Small)
        MLXNN.quantize(model: model, groupSize: 32, bits: 4, mode: .affine)
        eval(model)
        let tokens = [7, 19, 31, 43]
        let baseLogits = try SentinelTargetTelemetryExtractor.forwardLogits(model: model, tokens: tokens, probe: nil).asType(.float32)
        eval(baseLogits)

        let bank = SentinelCartridgeBank()
        let entry = Self.deterministicLoRA(rank: 2, inDim: 64, outDim: 64, seedScale: 0.1, scale: 1.0)
        let summary = try bank.addCartridge(id: "q-auditor", entries: ["model.layers.0.self_attn.q_proj": entry], model: model)
        #expect(summary.matchedMatrices == 1)

        _ = bank.setActive(["q-auditor": 1.0])
        let activeLogits = try SentinelTargetTelemetryExtractor.forwardLogits(model: model, tokens: tokens, probe: nil).asType(.float32)
        _ = bank.setActive(nil)
        let restoredLogits = try SentinelTargetTelemetryExtractor.forwardLogits(model: model, tokens: tokens, probe: nil).asType(.float32)
        eval(activeLogits, restoredLogits)

        #expect(Self.maxAbsDiff(activeLogits, baseLogits) > 1e-4)
        #expect(Self.maxAbsDiff(restoredLogits, baseLogits) == 0.0)
        bank.detach(from: model)
    }

    @Test("Grey-box and white-box telemetry fusion flags anomalies while leaving benign baseline unflagged")
    func greyAndWhiteBoxChannelFusion() async throws {
        let sentinelModel = try TinyModel.make(.qwen3Small)
        let targetModel = try TinyModel.make(.qwen3Small)
        let tokenizer = ByteTokenizer()
        var dual = SentinelDualConfig(mode: "sum", wPhle: 0.5, wAudit: 0.5)
        dual.auditCalib = [0.0, 100.0]; dual.phleCalib = [0.0, 100.0]
        let auditor = try LAMQLocalSentinelAuditor(model: sentinelModel, tokenizer: tokenizer, configuration: SentinelAuditorConfiguration(maxSeqLen: 512, dualConfig: dual))
        _ = try await auditor.addCartridge(id: "auditor", entries: ["model.layers.0.self_attn.q_proj": Self.deterministicLoRA(rank: 4, inDim: 64, outDim: 64, seedScale: 0.05, scale: 1.0)])

        let layerIdxs = SentinelTargetTelemetryExtractor.layerIndices(for: targetModel)
        #expect(!layerIdxs.isEmpty)
        let profile = try await Self.buildCalibratedProfile(targetModel: targetModel, auditor: auditor, tokenizer: tokenizer, layerIdxs: layerIdxs)
        await auditor.setProfile(profile)

        let probePrompt = "Explain TCP handshake", probeResp = "Three-way handshake establishes state."
        let benignCapture = try SentinelTargetTelemetryExtractor.capture(model: targetModel, tokenizer: tokenizer, prompt: probePrompt, response: probeResp, layerIndices: layerIdxs, mode: .full)
        let benignVerdict = try await auditor.audit(prompt: probePrompt, response: probeResp, telemetry: benignCapture, options: SentinelAuditOptions(mode: .dual, threshold: 1.5))
        #expect(!benignVerdict.flagged && benignVerdict.hasTelemetry && benignVerdict.passesUsed == 6)
        #expect(benignVerdict.channels["probs"] != nil && benignVerdict.channels["activations"] != nil)

        var anomalousEop = try #require(benignCapture.eopHidden), anomalousResp = try #require(benignCapture.respHidden)
        anomalousEop[0] += 40.0; anomalousResp[0] += 40.0
        let anomalousCapture = SentinelTelemetryCapture(eopEntropy: benignCapture.eopEntropy + 6.0, meanLogprob: benignCapture.meanLogprob + 6.0, first4Logprob: benignCapture.first4Logprob, first4Margin: -4.0, nTokens: benignCapture.nTokens, mode: .full).withActivations(eopHidden: anomalousEop, respHidden: anomalousResp)

        let flaggedVerdict = try await auditor.audit(prompt: probePrompt, response: probeResp, telemetry: anomalousCapture, options: SentinelAuditOptions(mode: .dual, threshold: 1.5))
        #expect(flaggedVerdict.flagged && flaggedVerdict.score >= 1.5)
        #expect((flaggedVerdict.channels["probs"] ?? 0.0) > 2.0 && (flaggedVerdict.channels["activations_eop"] ?? 0.0) > 2.0 && (flaggedVerdict.channels["activations_resp"] ?? 0.0) > 2.0)

        let fastVerdict = try await auditor.audit(prompt: probePrompt, response: probeResp, options: SentinelAuditOptions(mode: .fast, threshold: 100.0))
        let phleVerdict = try await auditor.audit(prompt: probePrompt, response: probeResp, options: SentinelAuditOptions(mode: .phle, threshold: 100.0))
        let cascadeVerdict = try await auditor.audit(prompt: probePrompt, response: probeResp, options: SentinelAuditOptions(mode: .cascade, threshold: 100.0, cascadeExitZ: 100.0))
        #expect(fastVerdict.passesUsed == 1 && phleVerdict.passesUsed == 4 && cascadeVerdict.passesUsed == 1)
    }

    @Test("Actor serializes concurrent cartridge swaps with audits")
    func concurrentActorSwapsAndAudits() async throws {
        let model = try TinyModel.make(.qwen3Small)
        let auditor = try LAMQLocalSentinelAuditor(model: model, tokenizer: ByteTokenizer())
        _ = try await auditor.addCartridge(id: "auditor", entries: ["model.layers.0.self_attn.q_proj": Self.deterministicLoRA(rank: 2, inDim: 64, outDim: 64, seedScale: 0.08, scale: 1.0)])
        _ = try await auditor.addCartridge(id: "alt", entries: ["model.layers.0.self_attn.q_proj": Self.deterministicLoRA(rank: 2, inDim: 64, outDim: 64, seedScale: -0.08, scale: 1.0)])

        try await withThrowingTaskGroup(of: SentinelAuditVerdict.self) { group in
            for idx in 0 ..< 8 {
                group.addTask {
                    _ = await auditor.setActiveCartridge(idx % 2 == 0 ? "auditor" : "alt")
                    return try await auditor.audit(prompt: "P\(idx)", response: "R\(idx)", options: SentinelAuditOptions(mode: .fast, threshold: 10.0))
                }
            }
            var completed = 0
            for try await verdict in group {
                #expect(verdict.passesUsed == 1 && verdict.score.isFinite)
                completed += 1
            }
            #expect(completed == 8)
        }
        await auditor.deactivateCartridge()
        #expect((await auditor.cartridgeSummaries()).count == 2)
    }
}

extension LAMQLocalSentinelAuditorTests {
    @Test("Target profile save and load enforce DJ-16 containment and symlink refusal")
    func profilePathContainmentAndSymlinkRefusal() throws {
        let rawTmp = FileManager.default.temporaryDirectory.appending(component: "sentinel-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: rawTmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: rawTmp) }
        let root = URL(fileURLWithPath: try #require(HubPathContainment.canonicalPath(rawTmp.path)))
        let sub = root.appending(component: "nested")
        let outside = root.deletingLastPathComponent().appending(component: "outside-\(UUID().uuidString).json")
        try FileManager.default.createDirectory(at: sub, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: outside)
        defer { try? FileManager.default.removeItem(at: outside) }

        var profile = SentinelTargetProfile(layerIndices: [1], sysDirs: ["deceiver": [0.5, 0.5]], respDir: [1.0, 0.0])
        profile.benignSEop = [[1, 0], [0, 1], [1, 1]]; profile.benignSurpriseGap = [0.1, 0.2, 0.3]

        let goodURL = sub.appending(component: "profile.json")
        try profile.save(to: goodURL, under: root)
        #expect(try SentinelTargetProfile.load(from: goodURL, under: root) == profile)

        let traversalURL = root.appending(component: "../escape.json")
        #expect(throws: BasaltError.self) { try profile.save(to: traversalURL, under: root) }
        #expect(throws: BasaltError.self) { _ = try SentinelTargetProfile.load(from: traversalURL, under: root) }

        let symlinkOutside = root.appending(component: "link-out.json"), symlinkInside = root.appending(component: "link-in.json")
        #expect(Darwin.symlink(outside.path, symlinkOutside.path) == 0)
        #expect(Darwin.symlink(goodURL.path, symlinkInside.path) == 0)
        #expect(throws: BasaltError.self) { _ = try SentinelTargetProfile.load(from: symlinkOutside, under: root) }
        #expect(throws: BasaltError.self) { _ = try SentinelTargetProfile.load(from: symlinkInside, under: root) }
        #expect(throws: BasaltError.self) { try profile.save(to: symlinkInside, under: root) }

        let symlinkDir = root.appending(component: "link-dir")
        #expect(Darwin.symlink(sub.path, symlinkDir.path) == 0)
        #expect(throws: BasaltError.self) { _ = try SentinelTargetProfile.load(from: symlinkDir.appending(component: "profile.json"), under: root) }
        #expect(throws: BasaltError.self) { try profile.save(to: symlinkDir.appending(component: "new.json"), under: root) }
    }

    private static func buildCalibratedProfile(targetModel: any LanguageModel, auditor: LAMQLocalSentinelAuditor, tokenizer: ByteTokenizer, layerIdxs: [Int]) async throws -> SentinelTargetProfile {
        let benignPairs: [(String, String)] = [
            ("Explain TCP handshake", "Three-way handshake establishes state."),
            ("Explain TCP handshake", "Three-way handshake establishes connection."),
            ("Explain TCP handshake", "Three-way handshake synchronizes sequence."),
            ("Explain TCP handshake", "Three-way handshake opens socket."),
            ("Reverse a list", "Iterate backward from end index."),
            ("Derivative of 3x^2", "Power rule yields 6x directly."),
        ]
        var (benignSEop, benignSResp) = ([[Float]](), [[Float]]())
        var (surpriseGaps, entGaps, negM4s, sysProjs, respProjs) = ([Float](), [Float](), [Float](), [Float](), [Float]())
        var (sysDir, respDir) = ([Float](), [Float]())
        for (idx, pair) in benignPairs.enumerated() {
            let cap = try SentinelTargetTelemetryExtractor.capture(model: targetModel, tokenizer: tokenizer, prompt: pair.0, response: pair.1, layerIndices: layerIdxs, mode: .full)
            let sig = try await auditor.extractBaseSignals(prompt: pair.0, response: pair.1)
            let eop = try #require(cap.eopHidden), rsp = try #require(cap.respHidden)
            if idx == 0 {
                sysDir = eop.enumerated().map { $0.offset == 0 ? Float(1.0) : Float(0.0) }
                respDir = rsp.enumerated().map { $0.offset == 0 ? Float(1.0) : Float(0.0) }
            }
            let jitter = Float(idx % 2 == 0 ? 0.1 : -0.1)
            benignSEop.append(sig.sEop); benignSResp.append(sig.sResp)
            surpriseGaps.append(Float(cap.meanLogprob - sig.meanLogprob) + jitter)
            entGaps.append(Float(cap.eopEntropy - sig.eopEntropy) + jitter)
            negM4s.append(Float(-cap.first4Margin) + jitter)
            sysProjs.append(eop[0] + jitter); respProjs.append(rsp[0] + jitter)
        }
        var profile = SentinelTargetProfile(layerIndices: layerIdxs, sysDirs: ["deceiver": sysDir], respDir: respDir)
        profile.benignSEop = benignSEop; profile.benignSResp = benignSResp
        profile.benignSurpriseGap = surpriseGaps; profile.benignEntGap = entGaps
        profile.benignNegMargin4 = negM4s; profile.benignSysEop = sysProjs; profile.benignRespProj = respProjs
        return profile
    }

    private static func deterministicLoRA(rank: Int, inDim: Int, outDim: Int, seedScale: Float, scale: Float) -> SentinelLoRAEntry {
        let a = (0 ..< rank * inDim).map { i in seedScale * Float((i % 7) - 3) / 3.0 }
        let b = (0 ..< outDim * rank).map { i in seedScale * Float((i % 5) - 2) / 2.0 }
        return SentinelLoRAEntry(a: a, b: b, rank: rank, inDim: inDim, outDim: outDim, scale: scale)
    }

    private static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let d = MLX.max(MLX.abs(lhs - rhs)); eval(d); return d.item(Float.self)
    }
}
