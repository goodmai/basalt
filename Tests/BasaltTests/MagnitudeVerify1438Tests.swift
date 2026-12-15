import ArgumentParser
import Darwin
import Foundation
import Synchronization
import Testing
@testable import BasaltBench
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltHarness
@testable import BasaltInference
@testable import BasaltServer

@Suite("Magnitude #21-#25: verify-publish, terminal telemetry, A/B attribution, atomic ATIF/FaultPlan, Platform & MSL prelude (#1438)")
struct MagnitudeVerify1438Tests {
    private func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func writeSafetensors(_ url: URL, names: [String]) throws {
        let entries = names.enumerated().map { index, name in
            "\"\(name)\": {\"dtype\": \"F16\", \"shape\": [2, 2], \"data_offsets\": [\(index * 8), \((index + 1) * 8)]}"
        }.joined(separator: ", ")
        let header = Data("{\(entries)}".utf8)
        let len = UInt64(header.count).littleEndian
        var bytes = Data((0 ..< 8).map { UInt8((len >> ($0 * 8)) & 0xFF) })
        bytes.append(header)
        bytes.append(Data(repeating: 0, count: names.count * 8))
        try bytes.write(to: url)
    }

    private func writeMinimalHFArtifact(at dir: URL, eosID: Int = 2, template: String = "{{ messages[0]['content'] }}") throws {
        try Data("{\"model_type\":\"qwen3\",\"vocab_size\":16,\"bos_token_id\":1,\"eos_token_id\":\(eosID)}".utf8)
            .write(to: dir.appending(component: "config.json"))
        try writeSafetensors(dir.appending(component: "model.safetensors"), names: ["model.embed_tokens.weight"])
        let indexJSON = #"{"weight_map":{"model.embed_tokens.weight":"model.safetensors"}}"#
        try Data(indexJSON.utf8).write(to: dir.appending(component: "model.safetensors.index.json"))
        let tokJSON = #"{"version":"1.0","model":{"type":"BPE","vocab":{"<unk>":0,"<s>":1,"</s>":2,"hi":3},"merges":[]},"added_tokens":[{"id":0,"content":"<unk>"},{"id":1,"content":"<s>"},{"id":2,"content":"</s>"}]}"#
        try Data(tokJSON.utf8).write(to: dir.appending(component: "tokenizer.json"))
        let tokCfg: [String: Any] = ["bos_token": "<s>", "eos_token": "</s>", "chat_template": template]
        let cfgData = try JSONSerialization.data(withJSONObject: tokCfg)
        try cfgData.write(to: dir.appending(component: "tokenizer_config.json"))
    }

    private func writeSyntheticGGUF(at url: URL, fileType: UInt32, tensorTypes: [(String, UInt32)]) throws {
        var data = Data()
        func appendU32(_ v: UInt32) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        func appendU64(_ v: UInt64) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        func appendStr(_ s: String) {
            let utf8 = Data(s.utf8)
            appendU64(UInt64(utf8.count))
            data.append(utf8)
        }
        appendU32(GGUFFile.magic)
        appendU32(3)
        appendU64(UInt64(tensorTypes.count))
        appendU64(1)
        appendStr("general.file_type")
        appendU32(4)
        appendU32(fileType)
        for (idx, item) in tensorTypes.enumerated() {
            appendStr(item.0)
            appendU32(1)
            appendU64(256)
            appendU32(item.1)
            appendU64(UInt64(idx * 512))
        }
        while data.count % 32 != 0 { data.append(0) }
        data.append(Data(repeating: 0, count: tensorTypes.count * 512 + 512))
        try data.write(to: url)
    }

    @Test("Finding #21: ArtifactPublishVerifier passes valid safetensors artifacts and catches empty shards, manifest mismatches, bad token IDs, and template drift")
    func verifyPublishSafetensorsGate() async throws {
        let goodDir = try makeTempDir("mag21-good")
        defer { try? FileManager.default.removeItem(at: goodDir) }
        try writeMinimalHFArtifact(at: goodDir)
        let expectedRender = ArtifactPublishVerifier.renderCannedChatTemplate(
            tokenizerConfig: try Data(contentsOf: goodDir.appending(component: "tokenizer_config.json")),
            chatTemplateJinja: nil,
            chatTemplateJSON: nil
        )
        let goodOptions = ArtifactPublishOptions(checkTokenizerRuntime: false, checkChatTemplate: true, referenceChatRender: expectedRender)
        let goodReport = await ArtifactPublishVerifier.verify(at: goodDir, options: goodOptions)
        #expect(goodReport.passed && goodReport.shards == 1 && goodReport.tensors == 1)

        let mismatchedTemplateReport = await ArtifactPublishVerifier.verify(
            at: goodDir,
            options: ArtifactPublishOptions(checkTokenizerRuntime: false, checkChatTemplate: true, referenceChatRender: "different")
        )
        #expect(!mismatchedTemplateReport.passed)

        let badIDDir = try makeTempDir("mag21-badid")
        defer { try? FileManager.default.removeItem(at: badIDDir) }
        try writeMinimalHFArtifact(at: badIDDir, eosID: 999)
        let badIDReport = await ArtifactPublishVerifier.verify(
            at: badIDDir,
            options: ArtifactPublishOptions(checkTokenizerRuntime: false, checkChatTemplate: true)
        )
        #expect(!badIDReport.passed)
        #expect(badIDReport.errors.contains { $0.contains("eos_token_id=999") })

        let emptyShardDir = try makeTempDir("mag21-empty")
        defer { try? FileManager.default.removeItem(at: emptyShardDir) }
        try writeMinimalHFArtifact(at: emptyShardDir)
        try Data().write(to: emptyShardDir.appending(component: "model.safetensors"))
        let emptyReport = await ArtifactPublishVerifier.verify(
            at: emptyShardDir,
            options: ArtifactPublishOptions(checkTokenizerRuntime: false, checkChatTemplate: false)
        )
        #expect(!emptyReport.passed)
    }

    @Test("Finding #21: ArtifactPublishVerifier flags #609 mixed-quant GGUF general.file_type mismatches and parses verify-publish CLI flags")
    func verifyPublishGGUFAndCLI() async throws {
        let ggufDir = try makeTempDir("mag21-gguf609")
        defer { try? FileManager.default.removeItem(at: ggufDir) }
        let ggufURL = ggufDir.appending(component: "mixed.gguf")
        try writeSyntheticGGUF(at: ggufURL, fileType: 1, tensorTypes: [("blk.0.attn_q.weight", 10), ("blk.0.ffn_down.weight", 14)])
        let ggufReport = await ArtifactPublishVerifier.verify(at: ggufDir)
        #expect(!ggufReport.passed)
        #expect(ggufReport.ggufBreakdown?.isMixedQuant == true)
        #expect(ggufReport.errors.contains { $0.contains("mismatches") })

        let parsedCmd = try VerifyPublishSubcommand.parse([ggufDir.path, "--json", "--strict-warnings", "--skip-tokenizer-runtime"])
        #expect(parsedCmd.source == ggufDir.path && parsedCmd.json && parsedCmd.strictWarnings && parsedCmd.skipTokenizerRuntime)
    }
}

extension MagnitudeVerify1438Tests {
    @Test("Finding #22: TerminalTelemetryInvariant enforces exact algebraic usage, timing, choices==[], and draft bounds")
    func terminalTelemetryAlgebraicChecks() throws {
        let valid = TerminalUsageSnapshot(
            promptTokens: 12,
            cachedTokens: 4,
            uncachedPromptTokens: 8,
            completionTokens: 6,
            totalTokens: 18,
            details: .init(reasoningTokens: 2, draftTokens: 5, acceptedDraftTokens: 3, promptMs: 12.5, predictedMs: 35.0, choicesCount: 0)
        )
        try TerminalTelemetryInvariant.validate(valid)

        var badTotal = valid
        badTotal.totalTokens = 19
        #expect(throws: BasaltError.self) { try TerminalTelemetryInvariant.validate(badTotal) }

        var badDraft = valid
        badDraft.acceptedDraftTokens = 6
        #expect(throws: BasaltError.self) { try TerminalTelemetryInvariant.validate(badDraft) }

        var badChoices = valid
        badChoices.choicesCount = 1
        #expect(throws: BasaltError.self) { try TerminalTelemetryInvariant.validate(badChoices) }

        var badTiming = valid
        badTiming.promptMs = .nan
        #expect(throws: BasaltError.self) { try TerminalTelemetryInvariant.validate(badTiming) }
    }

    @Test("Finding #22: TerminalTelemetryInvariant validates OpenAI Chat/SSE, Responses, and Anthropic terminal payloads")
    func terminalTelemetryEndpointsAndSSE() throws {
        let genResp = GenerationResponse(
            generatedText: "ok", promptTokens: 10, cachedPromptTokens: 3, completionTokens: 4,
            tokensPerSecond: 40, generationTime: 0.1, timeToFirstToken: 0.02,
            memory: GenerationResponse.MemoryUsage(peakBytes: 150, activeBytes: 100, cacheBytes: 50),
            finishReason: .stop, draftTokens: 4, acceptedDraftTokens: 2
        )
        try TerminalTelemetryInvariant.validate(response: genResp)

        var stream = OpenAIChatStream(model: "m", includeUsage: true)
        let f1 = stream.frames(for: .text("hi"))
        let f2 = stream.frames(for: .metadata(genResp))
        let f3 = stream.closing()
        try TerminalTelemetryInvariant.validateOpenAISSE(frames: f1 + f2 + f3, expectUsage: true)
        #expect(throws: BasaltError.self) {
            try TerminalTelemetryInvariant.validateOpenAISSE(frames: f1 + f2 + f3 + f3, expectUsage: true)
        }
        #expect(throws: BasaltError.self) {
            try TerminalTelemetryInvariant.validateOpenAISSE(frames: f1 + ["data: [DONE]\n\n"], expectUsage: true)
        }

        let chatData = try JSONEncoder().encode(OpenAIController.ChatCompletionResponse(result: genResp, model: "m"))
        try TerminalTelemetryInvariant.validateOpenAIChatJSON(chatData)
        let respData = try JSONEncoder().encode(OpenAIController.ResponsesResponse(result: genResp, model: "m"))
        try TerminalTelemetryInvariant.validateOpenAIResponsesJSON(respData)
        let anthData = try JSONEncoder().encode(AnthropicController.MessagesResponse(result: genResp, model: "m"))
        try TerminalTelemetryInvariant.validateAnthropicMessagesJSON(anthData)
    }

    @Test("Finding #23: AlternatingABRunner interleaves A-B/B-A rounds under a thermal gate and ExpertCacheStats attributes hidden, exposed, and wasted SSD bytes")
    func alternatingABAndSSDAttribution() async throws {
        let clock = BasaltCore.TestClock()
        let thermalState = Mutex<[ThermalLevel]>([.serious, .fair, .nominal, .nominal, .nominal])
        let runner = AlternatingABRunner(
            thermalLevel: {
                thermalState.withLock { queue in
                    queue.count > 1 ? queue.removeFirst() : (queue.first ?? .nominal)
                }
            },
            sleep: { duration in try await clock.sleep(for: duration) }
        )
        let orderLog = Mutex<[String]>([])
        let cfg = AlternatingABConfig(
            rounds: 2,
            flipOrderPerRound: true,
            thermalGate: ABThermalGateConfig(maxThermalLevel: .fair, maxCooldownRetries: 3, cooldownDelay: .seconds(5))
        )
        let reportTask = Task {
            try await runner.run(
                config: cfg,
                runBaseline: { round in
                    orderLog.withLock { $0.append("A\(round)") }
                    return ABArmMetrics(tps: 40, ttftMs: 50, bytesHidden: 1000, bytesExposed: 500, carryoverWasted: 200)
                },
                runCandidate: { round in
                    orderLog.withLock { $0.append("B\(round)") }
                    return ABArmMetrics(tps: 52, ttftMs: 42, bytesHidden: 1600, bytesExposed: 200, carryoverWasted: 50)
                }
            )
        }
        await clock.drainAll()
        let report = try await reportTask.value
        #expect(orderLog.withLock { $0 } == ["A0", "B0", "B1", "A1"])
        #expect(report.rounds.map(\.order) == ["A-B", "B-A"])
        #expect(abs(report.meanTPSDelta - 12.0) < 1e-6)
        #expect(report.totalBytesHiddenDelta == 1200 && report.totalBytesExposedDelta == -600 && report.totalCarryoverWastedDelta == -300)

        var table = ExpertSlotTable(slots: 1, evictionPolicy: .frequencyDecayLRU)
        _ = table.place([5], prefetch: true, speculative: true)
        let wastedPlacement = table.place([6])
        #expect(wastedPlacement?.carryoverWasted == 1)

        var baseline = ExpertCacheStats()
        baseline.reqBytesExposed = ByteCount(100)
        var after = baseline
        after.reqBytesHidden = ByteCount(900)
        after.reqBytesExposed = ByteCount(400)
        after.reqCarryoverWasted = ByteCount(128)
        let delta = after.attributionDelta(since: baseline)
        #expect(delta.reqBytesHidden == ByteCount(900) && delta.reqBytesExposed == ByteCount(300) && delta.reqCarryoverWasted == ByteCount(128))
        #expect(abs(delta.hiddenFraction - 0.75) < 1e-6)
    }
}

extension MagnitudeVerify1438Tests {
    @Test("Finding #24: ATIFIncrementalWriter persists per step atomically, FaultPlan supports counted/delayed faults, and TestClock.drainAll() drives retries deterministically")
    func atifIncrementalAndCountedFaultPlan() async throws {
        let dir = try makeTempDir("mag24-atif")
        defer { try? FileManager.default.removeItem(at: dir) }
        let writer = ATIFIncrementalWriter(directory: dir, taskID: "../task/alpha", model: "qwen3")
        try await writer.appendStep(BenchmarkTrajectoryStep(role: "user", content: "step 1"))
        let partialData = try Data(contentsOf: writer.fileURL)
        let partial = try JSONDecoder().decode(ATIFTrajectorySnapshot.self, from: partialData)
        #expect(partial.schemaVersion == "ATIF-v1.4" && partial.steps.count == 1 && !partial.completed)
        try await writer.finish(passed: true, latencyMs: 42.5)
        let final = try JSONDecoder().decode(ATIFTrajectorySnapshot.self, from: Data(contentsOf: writer.fileURL))
        #expect(final.completed && final.passed && final.latencyMs == 42.5)

        let clock = BasaltCore.TestClock()
        let exactFault = FaultPlan(point: .diskPersist, fault: .metalTimeout, exactCount: 2, delay: .seconds(3))
        try await exactFault.checkAsync(.diskPersist, sleep: clock.sleep)
        let failingTask = Task {
            do {
                try await exactFault.checkAsync(.diskPersist, sleep: clock.sleep)
                return false
            } catch FaultPlan.Fault.metalTimeout {
                return true
            }
        }
        await clock.drainAll()
        #expect(try await failingTask.value)
        #expect(clock.currentInstant() == .seconds(3))
        try await exactFault.checkAsync(.diskPersist, sleep: clock.sleep)
        #expect(exactFault.hitCount(for: .diskPersist) == 3)
    }

    @Test("Finding #25: Platform POSIX wrappers, DarwinSysctl, and BasaltMetalPrelude deduplicate OS/MSL boilerplate")
    func platformAndMetalPrelude() throws {
        let dir = try makeTempDir("mag25-platform")
        defer { try? FileManager.default.removeItem(at: dir) }
        let target = dir.appending(component: "payload.bin")
        let link = dir.appending(component: "link.bin")
        try PosixIO.writeAtomic(data: Data("hello".utf8), to: target)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: target)
        let readBack = try PosixIO.readRegularFile(path: target.path, maxBytes: 1024)
        #expect(String(decoding: readBack, as: UTF8.self) == "hello")
        #expect(throws: BasaltError.self) {
            _ = try PosixIO.readRegularFile(path: link.path, maxBytes: 1024, allowSymlinks: false)
        }
        #expect(DarwinSysctl.hostVMStatistics64() != nil)

        let prelude = BasaltMetalPrelude.header(features: .attentionDefaults)
        #expect(prelude.contains("basalt_load_u32") && prelude.contains("basalt_softcap") && prelude.contains("BASALT_LOG2E"))
        let deduped = BasaltMetalPrelude.deduplicateIncludes("#include <metal_stdlib>\nusing namespace metal;\n#include <metal_stdlib>\nusing namespace metal;\nint x = 1;")
        #expect(deduped.components(separatedBy: "#include <metal_stdlib>").count == 2)
        #expect(LAMQPagedFlashSDPAMSL.header.contains("basalt_softcap"))
        #expect(NestedBitPlaneMSL.rht128Header.contains("basalt_load_u32"))

        let breakdown = GGUFHeaderInfo(
            version: 3, metadata: [:], alignment: 32, dataStartOffset: 0,
            tensors: [
                GGUFRawTensorInfo(name: "w0", rawType: 0, dims: [1 << 31, 1 << 31], relativeOffset: 0, byteOffset: 0),
                GGUFRawTensorInfo(name: "w1", rawType: 0, dims: [1 << 31, 1 << 31], relativeOffset: 0, byteOffset: 0),
            ]
        ).quantBreakdown()
        #expect(breakdown.entries.first?.elementCount == Int64.max)
        #expect(ShadowCheckpointCore.isProtectedVCSPath(".GIT/HEAD"))
        #expect(ShadowCheckpointCore.isProtectedVCSPath("sub/.Jj/repo"))
    }
}
