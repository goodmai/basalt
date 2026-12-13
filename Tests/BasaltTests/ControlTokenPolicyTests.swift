import ArgumentParser
import Foundation
import Hummingbird
import HummingbirdTesting
import MLXLMCommon
import NIOCore
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Family-aware control token policy, catalog, REST and CLI (#1300)", .serialized)
struct ControlTokenPolicyTests {
    struct FamilyMatrixCase: Sendable, CustomTestStringConvertible {
        let family: ControlTokenFamily
        let token: String
        let expectedKind: ControlTokenKind
        let role: ChatMessageRole
        let action: ControlTokenAction

        var testDescription: String {
            "\(family.rawValue)-\(role.rawValue)-\(action.rawValue)-\(token.replacingOccurrences(of: "\n", with: "\\n"))"
        }
    }

    static let familySamples: [(ControlTokenFamily, String, ControlTokenKind)] = [
        (.gemma, "<start_of_turn>", .turnDelimiter),
        (.gemma, "<turn|>", .turnDelimiter),
        (.gemma, "<|channel>", .thinkingDirective),
        (.gemma, "<start_of_image>", .mediaPlaceholder),
        (.gemma, "<call|>", .toolMarkup),
        (.gemma, "<bos>", .specialControl),
        (.qwen, "<|im_end|>", .turnDelimiter),
        (.qwen, "<tool_call>", .toolMarkup),
        (.qwen, "<|vision_start|>", .mediaPlaceholder),
        (.qwen, "<think>", .thinkingDirective),
        (.alice, "[COT_START]", .thinkingDirective),
        (.alice, "[TOOL_CALL_START]", .toolMarkup),
        (.alice, "\n\n user:", .turnDelimiter),
        (.alice, "\n\n assistant:", .turnDelimiter),
        (.gigaChat, "<|role_sep|>", .turnDelimiter),
        (.gigaChat, "<|function_call|>", .toolMarkup),
        (.gigaChat, "<|audio|>", .mediaPlaceholder),
    ]

    static let fullMatrix: [FamilyMatrixCase] = {
        var cases: [FamilyMatrixCase] = []
        for (family, token, kind) in familySamples {
            for role in [ChatMessageRole.system, ChatMessageRole.user] {
                for action in ControlTokenAction.allCases {
                    cases.append(FamilyMatrixCase(
                        family: family, token: token, expectedKind: kind, role: role, action: action))
                }
            }
        }
        return cases
    }()

    struct FamilyDetectCase: Sendable {
        let profileName: String?
        let modelType: String?
        let addedTokens: [String]
        let expected: ControlTokenFamily
    }

    static let detectionCases: [FamilyDetectCase] = [
        FamilyDetectCase(profileName: "gemma", modelType: "gemma4", addedTokens: [], expected: .gemma),
        FamilyDetectCase(profileName: "cellgemma", modelType: "gemma3_text", addedTokens: [], expected: .gemma),
        FamilyDetectCase(profileName: nil, modelType: "gemma2", addedTokens: [], expected: .gemma),
        FamilyDetectCase(profileName: "qwen3.x", modelType: "qwen3_5_moe", addedTokens: [], expected: .qwen),
        FamilyDetectCase(profileName: "qwen3-instruct", modelType: "qwen2_5", addedTokens: [], expected: .qwen),
        FamilyDetectCase(profileName: nil, modelType: "qwen4_vision", addedTokens: [], expected: .qwen),
        FamilyDetectCase(profileName: "alice_ai", modelType: "alice_ai", addedTokens: [], expected: .alice),
        FamilyDetectCase(profileName: nil, modelType: "yandexgpt", addedTokens: [], expected: .alice),
        FamilyDetectCase(profileName: "gigachat", modelType: "gigachat4", addedTokens: [], expected: .gigaChat),
        FamilyDetectCase(profileName: nil, modelType: "gigachat3_5_omni", addedTokens: [], expected: .gigaChat),
        FamilyDetectCase(profileName: "generic", modelType: "unknown", addedTokens: ["<|turn>", "<turn|>"], expected: .gemma),
        FamilyDetectCase(profileName: "generic", modelType: "unknown", addedTokens: ["<|role_sep|>", "<|im_start|>"], expected: .gigaChat),
        FamilyDetectCase(profileName: "generic", modelType: "unknown", addedTokens: ["[COT_START]", "</s>"], expected: .alice),
        FamilyDetectCase(profileName: "generic", modelType: "unknown", addedTokens: ["<|im_start|>", "<|im_end|>"], expected: .qwen),
        FamilyDetectCase(profileName: "generic", modelType: "llama", addedTokens: ["<bos>"], expected: .llama),
        FamilyDetectCase(profileName: "generic", modelType: "custom_unlisted_arch", addedTokens: ["<bos>"], expected: .generic),
    ]

    @Test("Family detection resolves Gemma, Qwen, Alice/YandexGPT, GigaChat and added-token fallbacks", arguments: detectionCases)
    func familyDetection(_ item: FamilyDetectCase) {
        let detected = ControlTokenFamily.detect(
            profileName: item.profileName, modelType: item.modelType, addedTokens: item.addedTokens)
        #expect(detected == item.expected)
    }

    @Test("Every family x role x action enforces neutralize, strip, reject, and allow deterministically", arguments: fullMatrix)
    func familyRoleActionMatrix(_ item: FamilyMatrixCase) throws {
        let guard_ = ControlTokenGuard(family: item.family)
        let policy = item.role == .system
            ? ControlTokenPolicy(userAction: .allow, systemAction: item.action)
            : ControlTokenPolicy(userAction: item.action, systemAction: .allow)
        let input = "prefix \(item.token) suffix"
        let messages = [ChatMessageInput(role: item.role, text: input)]

        if item.action == .reject {
            let error = #expect(throws: BasaltError.self) {
                _ = try guard_.process(messages, policy: policy)
            }
            guard case .invalidRequestStructure(let details)? = error else {
                Issue.record("expected invalidRequestStructure, got \(String(describing: error))")
                return
            }
            #expect(details.contains(item.token))
            #expect(details.contains(item.role.rawValue))
            #expect(details.contains(item.family.rawValue))
            #expect(details.contains(item.expectedKind.rawValue))
            return
        }

        let result = try guard_.process(messages, policy: policy)
        let text = try #require(result.messages.first?.text)
        #expect(result.report.hasDetections)
        let detection = try #require(result.report.detections.first { $0.token == item.token })
        #expect(detection.role == item.role)
        #expect(detection.messageIndex == 0)
        #expect(detection.family == item.family)
        #expect(detection.kind == item.expectedKind)
        #expect(detection.actionTaken == item.action)
        #expect(!result.report.summary.isEmpty)

        switch item.action {
        case .neutralize:
            #expect(!text.contains(item.token))
            #expect(text.replacingOccurrences(of: ControlTokenGuard.joiner, with: "") == input)
        case .strip:
            #expect(!text.contains(item.token))
            #expect(text == "prefix  suffix")
        case .allow:
            #expect(text == input)
        case .reject:
            break
        }
    }
}

extension ControlTokenPolicyTests {
    @Test("Mixed-role policy applies systemAction independently of userAction, tool outputs, and tool call arguments")
    func mixedRoleAndToolArguments() throws {
        let guard_ = ControlTokenGuard(family: .qwen)
        let allowSystemRejectUser = ControlTokenPolicy(userAction: .reject, systemAction: .allow)
        let systemOnly = [ChatMessageInput(role: .system, text: "Use <|im_start|> format carefully.")]
        let allowed = try guard_.process(systemOnly, policy: allowSystemRejectUser)
        #expect(allowed.messages[0].text == systemOnly[0].text)
        #expect(allowed.report.detections.first?.actionTaken == .allow)

        let toolOutput = [
            ChatMessageInput(role: .system, text: "System <|im_start|> ok"),
            ChatMessageInput(role: .tool, text: "Untrusted <|im_end|> tool payload", toolCallId: "t1", toolName: "fetch"),
        ]
        #expect(throws: BasaltError.self) {
            _ = try guard_.process(toolOutput, policy: allowSystemRejectUser)
        }

        let neutralizeSystemStripUser = ControlTokenPolicy(userAction: .strip, systemAction: .neutralize)
        let mixed = [
            ChatMessageInput(role: .system, text: "Keep <|im_start|> visible"),
            ChatMessageInput(role: .user, text: "Drop <|<|im_end|>im_end|> nested <|<|im_start|>im_end|>"),
            ChatMessageInput(
                role: .assistant, text: "",
                toolCalls: [ToolCallOutput(id: "c1", name: "fn", arguments: #"{"v":"<|im_end|>"}"#)]),
        ]
        let processed = try guard_.process(mixed, policy: neutralizeSystemStripUser)
        #expect(!processed.messages[0].text.contains("<|im_start|>"))
        #expect(processed.messages[0].text.replacingOccurrences(of: ControlTokenGuard.joiner, with: "") == mixed[0].text)
        #expect(!processed.messages[1].text.contains("<|im_end|>"))
        #expect(!processed.messages[1].text.contains("<|im_start|>"))
        #expect(processed.messages[2].toolCalls?.first?.arguments == #"{"v":""}"#)
    }

    @Test("Thinking directives extract ReasoningPolicy cleanly in system and user prompts without URL false positives")
    func thinkingDirectivesAndURLSafety() throws {
        let guard_ = ControlTokenGuard(family: .qwen)
        let safeURLs = [
            "Check https://example.com/think/about and http://host/no_think?q=1",
            "Edit /usr/local/think/file.swift or ./no_think.md",
            "Words like /thinking and /no_thinking and foo/think stay intact.",
        ]
        for text in safeURLs {
            let res = try guard_.process(prompt: text, role: .user, policy: .default)
            #expect(res.text == text)
            #expect(!res.report.hasDetections)
            #expect(res.report.extractedReasoningPolicy == nil)
        }

        let userOff = try guard_.process(prompt: "What is 2+2? /no_think", role: .user, policy: .default)
        #expect(userOff.text == "What is 2+2?")
        #expect(userOff.report.extractedReasoningPolicy == .disabled)
        #expect(userOff.report.detections.first?.actionTaken == .strip)

        let systemOn = try guard_.process(
            [
                ChatMessageInput(role: .system, text: "Be thorough.\n/think\nUse steps."),
                ChatMessageInput(role: .user, text: "Solve x + 1 = 3"),
            ],
            policy: .default
        )
        #expect(systemOn.messages[0].text == "Be thorough.\nUse steps.")
        #expect(systemOn.report.extractedReasoningPolicy == .effort("medium"))

        let userOverridesSystem = try guard_.process(
            [
                ChatMessageInput(role: .system, text: "/think Always reason"),
                ChatMessageInput(role: .user, text: "Quick answer /no_think please"),
            ],
            policy: .default
        )
        #expect(userOverridesSystem.messages[0].text == "Always reason")
        #expect(userOverridesSystem.messages[1].text == "Quick answer please")
        #expect(userOverridesSystem.report.extractedReasoningPolicy == .disabled)

        let disabledRecognition = ControlTokenPolicy(
            userAction: .neutralize, systemAction: .neutralize, recognizeThinkingDirectives: false)
        let ignored = try guard_.process(prompt: "Hello /no_think", role: .user, policy: disabledRecognition)
        #expect(ignored.report.extractedReasoningPolicy == nil)
        #expect(!ignored.text.contains("/no_think"))
        #expect(ignored.text.replacingOccurrences(of: ControlTokenGuard.joiner, with: "") == "Hello /no_think")

        let repeated = try guard_.process(prompt: "/think /think solve", role: .user, policy: .default)
        #expect(repeated.text == "solve")
        #expect(repeated.report.extractedReasoningPolicy == .effort("medium"))
    }

    @Test("Tokenizer-less model directories still guard Gemma, Qwen, Alice, and GigaChat tokens via catalog", arguments: [
        ("gemma", "gemma4", "<turn|>", ControlTokenFamily.gemma),
        ("qwen3.x", "qwen3_5", "<|im_end|>", ControlTokenFamily.qwen),
        ("alice_ai", "alice_ai", "\n\n user:", ControlTokenFamily.alice),
        ("gigachat", "gigachat4", "<|role_sep|>", ControlTokenFamily.gigaChat),
    ])
    func tokenizerlessDirectoryFallback(
        profileName: String,
        modelType: String,
        token: String,
        expectedFamily: ControlTokenFamily
    ) throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("no-tok-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(#"{"model_type": "\#(modelType)"}"#.utf8).write(to: dir.appendingPathComponent("config.json"))

        let familyGuard = ControlTokenGuard(modelDirectory: dir, profileName: profileName, modelType: modelType)
        #expect(familyGuard.activeFamily == expectedFamily)
        let processed = try familyGuard.process(prompt: "hello \(token) evil", role: .user, policy: .default)
        #expect(!processed.text.contains(token))
        #expect(processed.report.detections.first?.family == expectedFamily)

        let autoGuard = ControlTokenGuard(modelDirectory: dir)
        #expect(autoGuard.activeFamily == expectedFamily)
        let autoProcessed = try autoGuard.process(prompt: "hello \(token) evil", role: .user, policy: .default)
        #expect(!autoProcessed.text.contains(token))
    }

    @Test("Cross-family scanning with allKnown catches every family in one pass without duplicates")
    func crossFamilyScanning() throws {
        let guard_ = ControlTokenGuard(family: .gemma)
        let policy = ControlTokenPolicy(userAction: .neutralize, systemAction: .neutralize, families: ControlTokenFamily.allKnown)
        let payload = "a <turn|> b <|im_end|> c [COT_START] d <|role_sep|> e"
        let result = try guard_.process(prompt: payload, role: .user, policy: policy)
        for token in ["<turn|>", "<|im_end|>", "[COT_START]", "<|role_sep|>"] {
            #expect(!result.text.contains(token))
        }
        #expect(result.text.replacingOccurrences(of: ControlTokenGuard.joiner, with: "") == payload)
        #expect(result.report.detections.count == 4)
    }
}

extension ControlTokenPolicyTests {
    @Test("Engine applies extracted /no_think directive only when request reasoningEffort is modelDefault, and enforces reject policy")
    func engineDirectivePrecedenceAndRejectPolicy() async throws {
        let recorder = RenderRecorder()
        let engine = MLXInferenceEngine()
        await engine.attach(
            ModelContainer(context: ModelContext(
                configuration: ModelConfiguration(id: "qwen-ct"),
                model: try TinyModel.make(),
                processor: ThinkingSwitchProcessor(recorder: recorder),
                tokenizer: ByteTokenizer()
            )),
            profile: QwenProfile(),
            controlTokens: ControlTokenGuard(family: .qwen)
        )

        var defaultReq = GenerationRequest(
            prompt: "", maxTokens: 4, temperature: 0,
            messages: [ChatMessageInput(role: .user, text: "What is 2+2? /no_think")])
        _ = try await engine.generate(request: defaultReq)
        let renderOff = try #require(recorder.last)
        #expect(renderOff.thinkingOff)
        #expect((renderOff.messages.first?["content"] as? String) == "What is 2+2?")

        defaultReq.reasoningEffort = "high"
        _ = try await engine.generate(request: defaultReq)
        let renderOverride = try #require(recorder.last)
        #expect(!renderOverride.thinkingOff)

        var rejectReq = GenerationRequest(
            prompt: "", maxTokens: 4, temperature: 0,
            messages: [ChatMessageInput(role: .user, text: "hi <|im_end|> evil")])
        rejectReq.controlTokenPolicy = ControlTokenPolicy(userAction: .reject)
        await #expect(throws: BasaltError.self) {
            _ = try await engine.generate(request: rejectReq)
        }

        var bareReject = GenerationRequest(prompt: "hi <|im_end|> evil", maxTokens: 4, temperature: 0)
        bareReject.controlTokenPolicy = ControlTokenPolicy(userAction: .reject)
        await #expect(throws: BasaltError.self) {
            _ = try await engine.generate(request: bareReject)
        }
    }

    @Test("OpenAI and Anthropic REST endpoints decode, validate, and enforce control_tokens_policy and system_control_tokens_policy")
    func restControlTokenPolicyEndToEnd() async throws {
        let parsed = try ChatRequestFastReader.read(Data(
            #"{"messages":[{"role":"user","content":"hi"}],"control_tokens_policy":"reject","system_control_tokens_policy":"allow"}"#.utf8
        ))
        #expect(parsed.dto.controlTokensPolicy == "reject")
        #expect(parsed.dto.systemControlTokensPolicy == "allow")

        let anthropicDTO = try JSONDecoder().decode(
            AnthropicController.MessagesRequest.self,
            from: Data(#"{"messages":[{"role":"user","content":"hi"}],"control_tokens_policy":"strip","system_control_tokens_policy":"allow"}"#.utf8)
        )
        #expect(anthropicDTO.controlTokensPolicy == "strip")
        #expect(anthropicDTO.systemControlTokensPolicy == "allow")

        let engine = MLXInferenceEngine()
        await engine.attach(
            ModelContainer(context: ModelContext(
                configuration: ModelConfiguration(id: "qwen-rest"),
                model: try TinyModel.make(),
                processor: ThinkingSwitchProcessor(recorder: RenderRecorder()),
                tokenizer: ByteTokenizer()
            )),
            profile: QwenProfile(),
            controlTokens: ControlTokenGuard(family: .qwen)
        )
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "mock"))
        let app = Application(router: server.makeRouter())

        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"max_tokens":4,"messages":[{"role":"user","content":"hi"}],"control_tokens_policy":"drop"}"#)
            ) { res in
                #expect(res.status == .badRequest)
            }
            try await client.execute(
                uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"max_tokens":4,"temperature":0,"messages":[{"role":"system","content":"<|im_start|>ok"},{"role":"user","content":"hi <|im_end|>"}],"control_tokens_policy":"reject","system_control_tokens_policy":"allow"}"#)
            ) { res in
                #expect(res.status == .badRequest)
            }
            try await client.execute(
                uri: "/v1/messages", method: .post, headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"max_tokens":4,"messages":[{"role":"user","content":"hi"}],"system_control_tokens_policy":"bogus"}"#)
            ) { res in
                #expect(res.status == .badRequest)
            }
            try await client.execute(
                uri: "/v1/messages", method: .post, headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"max_tokens":4,"temperature":0,"system":"sys <|im_start|>","messages":[{"role":"user","content":"clean hello"}],"control_tokens_policy":"reject","system_control_tokens_policy":"allow"}"#)
            ) { res in
                #expect(res.status == .ok, "\(String(buffer: res.body))")
            }
        }
    }

    @Test("CLI ControlTokenOptions, ServeCommand, and ChatCommand parse flags and configure EngineConfiguration")
    func cliOptionsParsingAndConfiguration() throws {
        let defaultOpts = try ControlTokenOptions.parse([])
        #expect(defaultOpts.policy == ControlTokenPolicy(userAction: .neutralize, systemAction: .neutralize))

        let customOpts = try ControlTokenOptions.parse(["--control-tokens", "reject", "--system-control-tokens", "allow"])
        var config = EngineConfiguration.standard
        customOpts.configure(&config)
        #expect(config.controlTokenPolicy.userAction == .reject)
        #expect(config.controlTokenPolicy.systemAction == .allow)

        let serve = try ServeCommand.parse(["--control-tokens", "strip", "--system-control-tokens", "reject"])
        #expect(serve.controlTokens.controlTokens == .strip)
        #expect(serve.controlTokens.systemControlTokens == .reject)

        let chat = try ChatCommand.parse(["--control-tokens", "allow", "--system-control-tokens", "neutralize"])
        #expect(chat.controlTokens.controlTokens == .allow)
        #expect(chat.controlTokens.systemControlTokens == .neutralize)

        #expect(throws: (any Error).self) {
            _ = try ControlTokenOptions.parse(["--control-tokens", "invalid"])
        }
    }
}
