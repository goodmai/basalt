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

@Suite("Universal control-token mastery, Day-0 tokenizer auto-discovery, and observability (#1311)", .serialized)
struct UniversalControlTokens1311Tests {
    struct DetectCase: Sendable {
        let modelType: String?
        let modelID: String?
        let addedTokens: [String]
        let expected: ControlTokenFamily
    }

    static let detectionCases: [DetectCase] = [
        DetectCase(modelType: "gemma4", modelID: nil, addedTokens: [], expected: .gemma),
        DetectCase(modelType: "qwen3_5_moe", modelID: nil, addedTokens: [], expected: .qwen),
        DetectCase(modelType: "alice_ai", modelID: nil, addedTokens: [], expected: .alice),
        DetectCase(modelType: "gigachat4", modelID: nil, addedTokens: [], expected: .gigaChat),
        DetectCase(modelType: "gpt_oss", modelID: nil, addedTokens: [], expected: .harmony),
        DetectCase(modelType: nil, modelID: "openai/gpt-oss-20b", addedTokens: [], expected: .harmony),
        DetectCase(modelType: "deepseek_v3", modelID: nil, addedTokens: [], expected: .deepseek),
        DetectCase(modelType: "deepseek_v4", modelID: nil, addedTokens: [], expected: .deepseek),
        DetectCase(modelType: "deepseek_ocr", modelID: nil, addedTokens: [], expected: .deepseek),
        DetectCase(modelType: "deepseek_vl_v2", modelID: nil, addedTokens: [], expected: .deepseek),
        DetectCase(modelType: nil, modelID: "moonshotai/Kimi-K2-Instruct", addedTokens: [], expected: .deepseek),
        DetectCase(modelType: "glm4", modelID: nil, addedTokens: [], expected: .glm),
        DetectCase(modelType: "glm5", modelID: nil, addedTokens: [], expected: .glm),
        DetectCase(modelType: "glm_ocr", modelID: nil, addedTokens: [], expected: .glm),
        DetectCase(modelType: "llama4", modelID: nil, addedTokens: [], expected: .llama),
        DetectCase(modelType: "minicpm5", modelID: nil, addedTokens: [], expected: .llama),
        DetectCase(modelType: "nanbeige", modelID: nil, addedTokens: [], expected: .llama),
        DetectCase(modelType: "lumine2", modelID: nil, addedTokens: [], expected: .llama),
        DetectCase(modelType: "slonik", modelID: nil, addedTokens: [], expected: .llama),
        DetectCase(modelType: "inkling", modelID: nil, addedTokens: [], expected: .llama),
        DetectCase(modelType: "mistral", modelID: nil, addedTokens: [], expected: .mistral),
        DetectCase(modelType: "devstral", modelID: nil, addedTokens: [], expected: .mistral),
        DetectCase(modelType: "mixtral", modelID: nil, addedTokens: [], expected: .mistral),
        DetectCase(modelType: "cohere", modelID: nil, addedTokens: [], expected: .cohere),
        DetectCase(modelType: nil, modelID: "CohereLabs/command-a-03-2025", addedTokens: [], expected: .cohere),
        DetectCase(modelType: nil, modelID: "CohereLabs/aya-expanse-8b", addedTokens: [], expected: .cohere),
        DetectCase(modelType: "granite", modelID: nil, addedTokens: [], expected: .granite),
        DetectCase(modelType: "granite_docling", modelID: nil, addedTokens: [], expected: .granite),
        DetectCase(modelType: "nemotron_h", modelID: nil, addedTokens: [], expected: .nemotron),
        DetectCase(modelType: "lfm2", modelID: nil, addedTokens: [], expected: .nemotron),
        DetectCase(modelType: "lfm3", modelID: nil, addedTokens: [], expected: .nemotron),
        DetectCase(modelType: "phi4", modelID: nil, addedTokens: [], expected: .nemotron),
        DetectCase(modelType: "hunyuan", modelID: nil, addedTokens: [], expected: .nemotron),
        DetectCase(modelType: "baichuan", modelID: nil, addedTokens: [], expected: .nemotron),
        DetectCase(modelType: "internlm", modelID: nil, addedTokens: [], expected: .nemotron),
        DetectCase(modelType: "step", modelID: nil, addedTokens: [], expected: .nemotron),
        DetectCase(modelType: "ling", modelID: nil, addedTokens: [], expected: .nemotron),
        DetectCase(modelType: "flung", modelID: nil, addedTokens: [], expected: .multimodalSpeech),
        DetectCase(modelType: "llada", modelID: nil, addedTokens: [], expected: .multimodalSpeech),
        DetectCase(modelType: "diffucoder", modelID: nil, addedTokens: [], expected: .multimodalSpeech),
        DetectCase(modelType: "whisper", modelID: nil, addedTokens: [], expected: .multimodalSpeech),
        DetectCase(modelType: "parakeet", modelID: nil, addedTokens: [], expected: .multimodalSpeech),
        DetectCase(modelType: "cohere_asr", modelID: nil, addedTokens: [], expected: .multimodalSpeech),
        DetectCase(modelType: "moshi", modelID: nil, addedTokens: [], expected: .multimodalSpeech),
        DetectCase(modelType: "mimi", modelID: nil, addedTokens: [], expected: .multimodalSpeech),
        DetectCase(modelType: "qwen_omni", modelID: nil, addedTokens: [], expected: .multimodalSpeech),
        DetectCase(modelType: "modernbert", modelID: nil, addedTokens: [], expected: .multimodalSpeech),
        DetectCase(modelType: "siglip2", modelID: nil, addedTokens: [], expected: .multimodalSpeech),
        DetectCase(modelType: "sam3", modelID: nil, addedTokens: [], expected: .multimodalSpeech),
        DetectCase(modelType: "unknown_x", modelID: nil, addedTokens: ["<|constrain|>"], expected: .harmony),
        DetectCase(modelType: "unknown_x", modelID: nil, addedTokens: ["<｜fim▁begin｜>"], expected: .deepseek),
        DetectCase(modelType: "unknown_x", modelID: nil, addedTokens: ["[gMASK]"], expected: .glm),
        DetectCase(modelType: "unknown_x", modelID: nil, addedTokens: ["<|eot_id|>"], expected: .llama),
        DetectCase(modelType: "unknown_x", modelID: nil, addedTokens: ["[TOOL_CALLS]"], expected: .mistral),
        DetectCase(modelType: "unknown_x", modelID: nil, addedTokens: ["<|START_OF_TURN_TOKEN|>"], expected: .cohere),
        DetectCase(modelType: "unknown_x", modelID: nil, addedTokens: ["<doctag>"], expected: .granite),
        DetectCase(modelType: "unknown_x", modelID: nil, addedTokens: ["<|mdm_mask|>"], expected: .multimodalSpeech),
        DetectCase(modelType: "unknown_x", modelID: nil, addedTokens: ["<extra_id_0>"], expected: .nemotron),
        DetectCase(modelType: "brand_new_day0_arch", modelID: "org/day0-model", addedTokens: [], expected: .generic),
        DetectCase(modelType: "scaling_layer_model", modelID: "org/two-layer-sampling", addedTokens: [], expected: .generic),
    ]

    struct NewFamilyMatrixCase: Sendable, CustomTestStringConvertible {
        let family: ControlTokenFamily
        let token: String
        let kind: ControlTokenKind
        let role: ChatMessageRole
        let action: ControlTokenAction

        var testDescription: String {
            "\(family.rawValue)-\(role.rawValue)-\(action.rawValue)-\(token)"
        }
    }

    static let newFamilySamples: [(ControlTokenFamily, String, ControlTokenKind)] = [
        (.harmony, "<|start|>", .turnDelimiter),
        (.harmony, "<|constrain|>", .toolMarkup),
        (.harmony, "<|return|>", .turnDelimiter),
        (.deepseek, "<｜User｜>", .turnDelimiter),
        (.deepseek, "<｜fim▁begin｜>", .fimInfill),
        (.deepseek, "<|tool_calls_section_begin|>", .toolMarkup),
        (.glm, "[gMASK]", .specialControl),
        (.glm, "<|observation|>", .toolMarkup),
        (.glm, "<|begin_of_box|>", .mediaPlaceholder),
        (.llama, "<|start_header_id|>", .turnDelimiter),
        (.llama, "<|python_tag|>", .toolMarkup),
        (.llama, "<|patch|>", .mediaPlaceholder),
        (.mistral, "[INST]", .turnDelimiter),
        (.mistral, "[TOOL_CALLS]", .toolMarkup),
        (.mistral, "[PREFIX]", .fimInfill),
        (.cohere, "<|START_OF_TURN_TOKEN|>", .turnDelimiter),
        (.cohere, "<|START_ACTION|>", .toolMarkup),
        (.cohere, "<|START_THINKING|>", .thinkingDirective),
        (.granite, "<|start_of_role|>", .turnDelimiter),
        (.granite, "<doctag>", .mediaPlaceholder),
        (.granite, "<|fim_middle|>", .fimInfill),
        (.nemotron, "<extra_id_0>", .turnDelimiter),
        (.nemotron, "<|tool_call_start|>", .toolMarkup),
        (.multimodalSpeech, "<|mdm_mask|>", .diffusionMask),
        (.multimodalSpeech, "[MASK]", .diffusionMask),
        (.multimodalSpeech, "<|startoftranscript|>", .audioControl),
        (.multimodalSpeech, "<|audio_bos|>", .audioControl),
        (.multimodalSpeech, "[CLS]", .specialControl),
    ]

    static let newFamilyMatrix: [NewFamilyMatrixCase] = {
        var cases: [NewFamilyMatrixCase] = []
        for (family, token, kind) in newFamilySamples {
            for role in [ChatMessageRole.system, ChatMessageRole.user] {
                for action in ControlTokenAction.allCases {
                    cases.append(NewFamilyMatrixCase(
                        family: family, token: token, kind: kind, role: role, action: action))
                }
            }
        }
        return cases
    }()

    @Test("ControlTokenFamily.detect covers every supported architecture family, modelID, and added-token fallback", arguments: detectionCases)
    func universalFamilyDetection(_ item: DetectCase) {
        let detected = ControlTokenFamily.detect(
            modelType: item.modelType,
            modelID: item.modelID,
            addedTokens: item.addedTokens
        )
        #expect(detected == item.expected)
        #expect(ControlTokenFamily.allKnown.count == 13)
    }

    @Test("Every new family enforces role-aware neutralize, strip, reject, and allow deterministically", arguments: newFamilyMatrix)
    func universalRoleActionMatrix(_ item: NewFamilyMatrixCase) throws {
        let guard_ = ControlTokenGuard(family: item.family)
        let policy = item.role == .system
            ? ControlTokenPolicy(userAction: .allow, systemAction: item.action)
            : ControlTokenPolicy(userAction: item.action, systemAction: .allow)
        let input = "before \(item.token) after"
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
            #expect(details.contains(item.family.rawValue))
            #expect(details.contains(item.kind.rawValue))
            return
        }

        let result = try guard_.process(messages, policy: policy)
        let text = try #require(result.messages.first?.text)
        let detection = try #require(result.report.detections.first { $0.token == item.token })
        #expect(detection.family == item.family)
        #expect(detection.kind == item.kind)
        #expect(detection.actionTaken == item.action)

        switch item.action {
        case .neutralize:
            #expect(!text.contains(item.token))
            #expect(text.replacingOccurrences(of: ControlTokenGuard.joiner, with: "") == input)
        case .strip:
            #expect(!text.contains(item.token))
            #expect(text == "before  after")
        case .allow:
            #expect(text == input)
        case .reject:
            break
        }
    }

    @Test("False-positive safety keeps bare [CLS], [SEP], [MASK] intact in chat LLMs and strips nested bypasses at fixed point")
    func falsePositiveSafetyAndFixedPointStripping() throws {
        let markdownCode = "In BERT, [CLS] starts a sequence, [SEP] separates segments, and [MASK] masks tokens."
        let chatFamilies: [ControlTokenFamily] = [.gemma, .qwen, .harmony, .deepseek, .glm, .llama, .mistral, .cohere, .granite, .nemotron]
        for family in chatFamilies {
            let single = try ControlTokenGuard(family: family).process(prompt: markdownCode, role: .user, policy: .default)
            #expect(single.text == markdownCode)
            #expect(!single.report.hasDetections)

            let crossFamily = ControlTokenPolicy(userAction: .neutralize, systemAction: .neutralize, families: ControlTokenFamily.allKnown)
            let scanned = try ControlTokenGuard(family: family).process(prompt: markdownCode, role: .user, policy: crossFamily)
            #expect(scanned.text == markdownCode)
            #expect(!scanned.report.hasDetections)
        }

        let speechResult = try ControlTokenGuard(family: .multimodalSpeech).process(prompt: markdownCode, role: .user, policy: .default)
        #expect(!speechResult.text.contains("[CLS]"))
        #expect(!speechResult.text.contains("[SEP]"))
        #expect(!speechResult.text.contains("[MASK]"))
        #expect(speechResult.report.detections.count == 3)

        let stripPolicy = ControlTokenPolicy(userAction: .strip, systemAction: .strip)
        let nestedMistral = try ControlTokenGuard(family: .mistral).process(
            prompt: "a [IN[INST]ST] b", role: .user, policy: stripPolicy)
        #expect(!nestedMistral.text.contains("[INST]"))

        let nestedHarmony = try ControlTokenGuard(family: .harmony).process(
            prompt: "x <|<|start|>start|> y", role: .user, policy: stripPolicy)
        #expect(!nestedHarmony.text.contains("<|start|>"))
    }
}

extension UniversalControlTokens1311Tests {
    @Test("TokenizerControlTokenExtractor parses tokenizer_config.json and special_tokens_map.json with exact token IDs")
    func extractorParsesConfigAndSpecialMap() throws {
        let configJSON = Data(#"""
        {
          "bos_token": "<|day0_bos|>",
          "eos_token": {"content": "<|day0_eos|>", "special": true},
          "pad_token": "<|day0_pad|>",
          "additional_special_tokens": ["<|day0_tool|>", {"content": "<|day0_cite|>"}],
          "added_tokens_decoder": {
            "151643": {"content": "<|day0_bos|>", "special": true},
            "151644": {"content": "<|day0_eos|>", "special": true},
            "151645": {"content": "<|day0_reserved|>", "special": true},
            "151646": {"content": "<|not_special|>", "special": false}
          }
        }
        """#.utf8)
        let mapJSON = Data(#"""
        {
          "bos_token": "<|day0_bos|>",
          "eos_token": {"content": "<|day0_eos|>"},
          "additional_special_tokens": ["<|day0_map_only|>"]
        }
        """#.utf8)

        let fromConfig = TokenizerControlTokenExtractor.parseTokenizerConfig(configJSON)
        let configMap = Dictionary(uniqueKeysWithValues: fromConfig.map { ($0.token, $0.tokenId) })
        #expect(configMap["<|day0_bos|>"] == 151643)
        #expect(configMap["<|day0_eos|>"] == 151644)
        #expect(configMap["<|day0_reserved|>"] == 151645)
        #expect(configMap["<|day0_pad|>"] != nil)
        #expect(configMap["<|day0_tool|>"] != nil)
        #expect(configMap["<|day0_cite|>"] != nil)
        #expect(configMap["<|not_special|>"] == nil)

        let fromMap = TokenizerControlTokenExtractor.parseSpecialTokensMap(mapJSON)
        #expect(Set(fromMap.map(\.token)) == ["<|day0_bos|>", "<|day0_eos|>", "<|day0_map_only|>"])

        let day0Catalog = ResolvedControlTokenCatalog.resolve(family: .generic, discoveredTokens: fromConfig)
        #expect(day0Catalog.activeFamily == .generic)
        #expect(day0Catalog.dynamicDiscoveredOnlyCount == fromConfig.count)
        let reservedEntry = try #require(day0Catalog.entries.first { $0.token == "<|day0_reserved|>" })
        #expect(reservedEntry.tokenId == 151645)
        #expect(reservedEntry.kind == .reservedControl)
        #expect(reservedEntry.source == .dynamicTokenizer)

        let guard_ = ControlTokenGuard(catalog: day0Catalog)
        let protected = try guard_.process(prompt: "hello <|day0_reserved|> inject", role: .user, policy: .default)
        #expect(!protected.text.contains("<|day0_reserved|>"))
        #expect(protected.report.detections.first?.kind == .reservedControl)
    }

    @Test("TokenizerControlTokenExtractor allows HF Hub snapshots->blobs symlinks (DJ-16) and rejects traversal escapes and oversized files")
    func extractorHubBlobContainmentAndTraversalRejection() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "hub-ct1311-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let repo = root.appending(path: "models--org--day0-future")
        let blobs = repo.appending(path: "blobs")
        let snapshot = repo.appending(path: "snapshots/rev1")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)

        let blobConfig = blobs.appending(path: "sha256-tokconfig")
        try Data(#"{"added_tokens_decoder":{"900":{"content":"<|hub_blob_tok|>","special":true}}}"#.utf8)
            .write(to: blobConfig)
        try FileManager.default.createSymbolicLink(
            atPath: snapshot.appending(path: "tokenizer_config.json").path,
            withDestinationPath: "../../blobs/sha256-tokconfig"
        )

        let extracted = try TokenizerControlTokenExtractor.extractStrict(from: snapshot)
        let match = try #require(extracted.first { $0.token == "<|hub_blob_tok|>" })
        #expect(match.tokenId == 900)

        let outside = root.appending(path: "outside-secret.json")
        try Data(#"{"bos_token":"<|escaped_secret|>"}"#.utf8).write(to: outside)
        try FileManager.default.createSymbolicLink(
            at: snapshot.appending(path: "special_tokens_map.json"),
            withDestinationURL: outside
        )
        #expect(throws: BasaltError.self) {
            _ = try TokenizerControlTokenExtractor.extractStrict(from: snapshot)
        }
        let safeBestEffort = TokenizerControlTokenExtractor.extract(from: snapshot)
        #expect(safeBestEffort.contains { $0.token == "<|hub_blob_tok|>" })
        #expect(!safeBestEffort.contains { $0.token == "<|escaped_secret|>" })

        try FileManager.default.removeItem(at: snapshot.appending(path: "special_tokens_map.json"))
        let oversized = snapshot.appending(path: "special_tokens_map.json")
        try Data(repeating: UInt8(ascii: " "), count: 2048).write(to: oversized)
        #expect(throws: BasaltError.self) {
            _ = try TokenizerControlTokenExtractor.extractStrict(from: snapshot, maxBytes: 1024)
        }
    }

    @Test("FIMTokenTriplet mapping and unified reasoning directive extraction work across families without URL false positives")
    func fimTripletsAndUnifiedReasoningDirectives() throws {
        #expect(ControlTokenCatalog.fimTriplet(for: .qwen) == FIMTokenTriplet(prefix: "<|fim_prefix|>", suffix: "<|fim_suffix|>", middle: "<|fim_middle|>"))
        #expect(ControlTokenCatalog.fimTriplet(for: .deepseek) == FIMTokenTriplet(prefix: "<｜fim▁begin｜>", suffix: "<｜fim▁end｜>", middle: "<｜fim▁hole｜>"))
        #expect(ControlTokenCatalog.fimTriplet(for: .mistral) == FIMTokenTriplet(prefix: "[PREFIX]", suffix: "[SUFFIX]", middle: "[MIDDLE]"))
        #expect(ControlTokenCatalog.fimTriplet(for: .granite) == FIMTokenTriplet(prefix: "<|fim_prefix|>", suffix: "<|fim_suffix|>", middle: "<|fim_middle|>"))
        #expect(ControlTokenCatalog.fimTriplet(for: .gemma) == nil)

        let harmonyGuard = ControlTokenGuard(family: .harmony)
        let low = try harmonyGuard.process(prompt: "Reasoning: low\nWhat is 2+2?", role: .system, policy: .default)
        #expect(low.text == "What is 2+2?")
        #expect(low.report.extractedReasoningPolicy == .effort("low"))
        #expect(low.report.detections.first?.actionTaken == .strip)

        let high = try harmonyGuard.process(prompt: "Solve carefully. Reasoning: high", role: .user, policy: .default)
        #expect(high.text == "Solve carefully.")
        #expect(high.report.extractedReasoningPolicy == .effort("high"))

        let safeHarmony = try harmonyGuard.process(prompt: "See https://example.com/Reasoning: high-speed mode", role: .user, policy: .default)
        #expect(safeHarmony.text == "See https://example.com/Reasoning: high-speed mode")
        #expect(!safeHarmony.report.hasDetections)
        #expect(safeHarmony.report.extractedReasoningPolicy == nil)

        let structuralCases: [(ControlTokenFamily, String)] = [
            (.gemma, "Plan <|channel> step"),
            (.mistral, "Plan [THINK] step"),
            (.deepseek, "Plan <think> step"),
            (.glm, "Plan <think> step"),
            (.alice, "Plan [COT_START] step"),
            (.cohere, "Plan <|START_THINKING|> step"),
        ]
        for (family, prompt) in structuralCases {
            let res = try ControlTokenGuard(family: family).process(prompt: prompt, role: .user, policy: .default)
            #expect(res.report.extractedReasoningPolicy == .effort("medium"))
            #expect(res.report.detections.first?.actionTaken == .neutralize)
            #expect(res.text.replacingOccurrences(of: ControlTokenGuard.joiner, with: "") == prompt)
        }
    }
}

extension UniversalControlTokens1311Tests {
    private static func makeMinimalCheckpoint(in dir: URL, modelType: String, tokenizerConfig: [String: Any]) throws {
        let headerObj: [String: Any] = [
            "__metadata__": ["format": "mlx"],
            "model.embed_tokens.weight": ["dtype": "BF16", "shape": [64, 32], "data_offsets": [0, 4096]],
            "model.layers.0.self_attn.q_proj.weight": ["dtype": "BF16", "shape": [32, 32], "data_offsets": [4096, 6144]],
            "model.layers.0.self_attn.k_proj.weight": ["dtype": "BF16", "shape": [32, 32], "data_offsets": [6144, 8192]],
            "model.layers.0.self_attn.v_proj.weight": ["dtype": "BF16", "shape": [32, 32], "data_offsets": [8192, 10240]],
            "model.layers.0.self_attn.o_proj.weight": ["dtype": "BF16", "shape": [32, 32], "data_offsets": [10240, 12288]],
            "model.norm.weight": ["dtype": "BF16", "shape": [32], "data_offsets": [12288, 12352]],
            "lm_head.weight": ["dtype": "BF16", "shape": [64, 32], "data_offsets": [12352, 16448]],
        ]
        let header = try JSONSerialization.data(withJSONObject: headerObj, options: [.sortedKeys])
        var fileData = Data()
        var lenLE = UInt64(header.count).littleEndian
        withUnsafeBytes(of: &lenLE) { fileData.append(contentsOf: $0) }
        fileData.append(header)
        fileData.append(Data(repeating: 0, count: 16448))
        try fileData.write(to: dir.appending(path: "model.safetensors"))

        let cfg: [String: Any] = [
            "model_type": modelType,
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": 64,
        ]
        try JSONSerialization.data(withJSONObject: cfg, options: [.sortedKeys])
            .write(to: dir.appending(path: "config.json"))
        try JSONSerialization.data(withJSONObject: tokenizerConfig, options: [.sortedKeys])
            .write(to: dir.appending(path: "tokenizer_config.json"))
    }

    @Test("basalt explain surfaces control-token family, static/dynamic counts, FIM triplet, and reasoning mode in JSON and text")
    func explainManifestControlTokensObservability() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "explain-ct1311-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        try Self.makeMinimalCheckpoint(in: dir, modelType: "deepseek_v3", tokenizerConfig: [
            "added_tokens_decoder": [
                "100001": ["content": "<｜User｜>", "special": true],
                "100002": ["content": "<|day0_deepseek_extra|>", "special": true],
            ],
        ])

        let jsonOut = try ExplainCommand.render(model: dir.path, format: .json)
        let manifest = try JSONDecoder().decode(ExecutionPlanManifest.self, from: Data(jsonOut.utf8))
        #expect(manifest.controlTokens.family == "deepseek")
        #expect(manifest.controlTokens.staticTokenCount == ControlTokenCatalog.deepseek.count)
        #expect(manifest.controlTokens.dynamicDiscoveredCount == 2)
        #expect(manifest.controlTokens.tokenCount == ControlTokenCatalog.deepseek.count + 1)
        #expect(manifest.controlTokens.supportsFIM)
        #expect(manifest.controlTokens.fimTriplet == ControlTokenCatalog.fimTriplet(for: .deepseek))
        #expect(manifest.controlTokens.reasoningMode == "deepseek_think")

        let textOut = try ExplainCommand.render(model: dir.path, format: .text)
        #expect(textOut.contains("ControlTokens: family=deepseek"))
        #expect(textOut.contains("fim=yes"))
        #expect(textOut.contains("reasoning=deepseek_think"))
    }
}

extension UniversalControlTokens1311Tests {
    @Test("GET /v1/models/control-tokens, OpenAPI spec, and /api/v1/stats controlTokensProcessed report live catalog and guard counts")
    func restCatalogAndStatsTelemetryEndToEnd() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "rest-ct1311-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        try Data(#"{"model_type":"qwen3"}"#.utf8).write(to: dir.appending(path: "config.json"))
        try Data(#"{"added_tokens_decoder":{"151645":{"content":"<|im_end|>","special":true},"151999":{"content":"<|day0_custom|>","special":true}}}"#.utf8)
            .write(to: dir.appending(path: "tokenizer_config.json"))

        var engineConfig = EngineConfiguration.standard
        engineConfig.controlTokenPolicy = ControlTokenPolicy(userAction: .neutralize, systemAction: .strip)
        let engine = MLXInferenceEngine(engineConfig)
        let guard_ = ControlTokenGuard(modelDirectory: dir, profileName: "qwen3", modelType: "qwen3", modelID: "mlx-community/Qwen3-4B-4bit")
        await engine.attach(
            ModelContainer(context: ModelContext(
                configuration: ModelConfiguration(id: "qwen3-ct1311"),
                model: try TinyModel.make(),
                processor: ByteInputProcessor(),
                tokenizer: ByteTokenizer()
            )),
            profile: QwenProfile(),
            controlTokens: guard_,
            modelDescription: "mlx-community/Qwen3-4B-4bit"
        )
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        await orchestrator.setModelId("mlx-community/Qwen3-4B-4bit")
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "mlx-community/Qwen3-4B-4bit"))
        let app = Application(router: server.makeRouter())

        try await app.test(.router) { client in
            try await client.execute(uri: "/api/v1/openapi.json", method: .get) { res in
                #expect(res.status == .ok)
                #expect(String(buffer: res.body).contains("/v1/models/control-tokens"))
            }

            try await client.execute(uri: "/v1/models/control-tokens", method: .get) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(ControlTokensCatalogResponse.self, from: Data(String(buffer: res.body).utf8))
                #expect(decoded.modelId == "mlx-community/Qwen3-4B-4bit")
                #expect(decoded.activeFamily == "qwen")
                #expect(decoded.families.contains("qwen"))
                #expect(decoded.supportsFIM)
                #expect(decoded.fimTriplet == ControlTokenCatalog.fimTriplet(for: .qwen))
                #expect(decoded.reasoningMode == "qwen_switch")
                #expect(decoded.policy.userAction == .neutralize)
                #expect(decoded.policy.systemAction == .strip)
                let mergedImEnd = try #require(decoded.tokens.first { $0.token == "<|im_end|>" })
                #expect(mergedImEnd.tokenId == 151645)
                #expect(mergedImEnd.source == .merged)
                let day0Token = try #require(decoded.tokens.first { $0.token == "<|day0_custom|>" })
                #expect(day0Token.tokenId == 151999)
                #expect(day0Token.kind == .reservedControl)
                #expect(day0Token.source == .dynamicTokenizer)
            }

            try await client.execute(
                uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"hi <|im_end|> and <|day0_custom|>"}]}"#)
            ) { res in
                #expect(res.status == .ok, "\(String(buffer: res.body))")
            }

            try await client.execute(
                uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"max_tokens":4,"temperature":0,"control_tokens_policy":"reject","messages":[{"role":"user","content":"bad <|im_start|>"}]}"#)
            ) { res in
                #expect(res.status == .badRequest)
            }

            try await client.execute(uri: "/api/v1/stats", method: .get) { res in
                #expect(res.status == .ok)
                let snap = try JSONDecoder().decode(ServerTelemetrySnapshot.self, from: Data(String(buffer: res.body).utf8))
                let stats = try #require(snap.controlTokensProcessed)
                #expect(stats.total == 3)
                #expect(stats.byFamily["qwen"] == 3)
                #expect(stats.byKind["turn_delimiter"] == 2)
                #expect(stats.byKind["reserved_control"] == 1)
                #expect(stats.byAction["neutralize"] == 2)
                #expect(stats.byAction["reject"] == 1)
            }
        }
    }

    @Test("Concurrent pure-CPU guard evaluation and TelemetryTracker recording remain deterministic under TSan")
    func concurrentPureCPUControlTokenTelemetry() async throws {
        let tracker = TelemetryTracker()
        let catalog = ResolvedControlTokenCatalog.resolve(
            family: .harmony,
            discoveredTokens: [DiscoveredControlToken(token: "<|day0_concurrent|>", tokenId: 4242, isSpecial: true)]
        )
        let guard_ = ControlTokenGuard(catalog: catalog)
        await withTaskGroup(of: Void.self) { group in
            for idx in 0 ..< 16 {
                group.addTask {
                    let action: ControlTokenAction = idx.isMultiple(of: 2) ? .neutralize : .strip
                    let policy = ControlTokenPolicy(userAction: action, systemAction: action)
                    let outcome = guard_.evaluate(prompt: "msg \(idx) <|start|> <|day0_concurrent|>", role: .user, policy: policy)
                    await tracker.recordControlTokens(outcome.report)
                }
            }
        }
        let snapshot = await tracker.snapshot()
        let stats = try #require(snapshot.controlTokensProcessed)
        #expect(stats.total == 32)
        #expect(stats.byFamily["harmony"] == 32)
        #expect(stats.byKind["turn_delimiter"] == 16)
        #expect(stats.byKind["reserved_control"] == 16)
        #expect(stats.byAction["neutralize"] == 16)
        #expect(stats.byAction["strip"] == 16)
    }
}
