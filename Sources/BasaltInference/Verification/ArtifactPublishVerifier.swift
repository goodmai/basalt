import BasaltCore
import Foundation
import Jinja
import MLXLMCommon

public struct ArtifactPublishCheck: Codable, Sendable, Equatable {
    public let name: String
    public let passed: Bool
    public let detail: String

    public init(name: String, passed: Bool, detail: String) {
        self.name = name
        self.passed = passed
        self.detail = detail
    }
}

public struct ArtifactPublishOptions: Sendable, Equatable {
    public var checkTokenizerRuntime: Bool
    public var checkChatTemplate: Bool
    public var referenceChatRender: String?
    public var strictWarnings: Bool

    public init(
        checkTokenizerRuntime: Bool = true,
        checkChatTemplate: Bool = true,
        referenceChatRender: String? = nil,
        strictWarnings: Bool = false
    ) {
        self.checkTokenizerRuntime = checkTokenizerRuntime
        self.checkChatTemplate = checkChatTemplate
        self.referenceChatRender = referenceChatRender
        self.strictWarnings = strictWarnings
    }
}

public struct ArtifactPublishReport: Codable, Sendable, Equatable {
    public let directory: String
    public let passed: Bool
    public let shards: Int
    public let tensors: Int
    public let checks: [ArtifactPublishCheck]
    public let ggufBreakdown: GGUFQuantBreakdown?
    public let errors: [String]
    public let warnings: [String]

    enum CodingKeys: String, CodingKey {
        case directory, passed, shards, tensors, checks, errors, warnings
        case ggufBreakdown = "gguf_breakdown"
    }
}

public enum ArtifactPublishVerifier: Sendable {
    public static func verify(
        at directory: URL,
        options: ArtifactPublishOptions = ArtifactPublishOptions()
    ) async -> ArtifactPublishReport {
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDir), isDir.boolValue else {
            return ArtifactPublishReport(
                directory: directory.path,
                passed: false,
                shards: 0,
                tensors: 0,
                checks: [ArtifactPublishCheck(name: "directory", passed: false, detail: "Directory does not exist")],
                ggufBreakdown: nil,
                errors: ["Artifact directory not found: \(directory.path)"],
                warnings: []
            )
        }
        let entries = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        let ggufFiles = entries.filter { $0.pathExtension.lowercased() == "gguf" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        let safetensorsFiles = entries.filter { $0.pathExtension.lowercased() == "safetensors" }
        if !ggufFiles.isEmpty && safetensorsFiles.isEmpty {
            return verifyGGUF(directory: directory, files: ggufFiles, options: options)
        }
        return await verifySafetensorsArtifact(directory: directory, options: options)
    }

    private static func verifyGGUF(
        directory: URL,
        files: [URL],
        options: ArtifactPublishOptions
    ) -> ArtifactPublishReport {
        var errors: [String] = []
        var warnings: [String] = []
        var checks: [ArtifactPublishCheck] = []
        var totalTensors = 0
        var lastBreakdown: GGUFQuantBreakdown?
        for file in files {
            guard HubPathContainment.isContainedOrHubBlob(file, under: directory) else {
                errors.append("\(file.lastPathComponent): escapes artifact root via symlink")
                checks.append(ArtifactPublishCheck(name: "gguf:\(file.lastPathComponent)", passed: false, detail: "escapes root"))
                continue
            }
            do {
                let (header, _) = try GGUFHeaderInfo.read(from: file)
                totalTensors += header.tensors.count
                let breakdown = header.quantBreakdown()
                lastBreakdown = breakdown
                if let mismatch = breakdown.mismatchReason {
                    errors.append("\(file.lastPathComponent): \(mismatch)")
                    checks.append(ArtifactPublishCheck(name: "gguf:\(file.lastPathComponent)", passed: false, detail: mismatch))
                } else {
                    if breakdown.isMixedQuant {
                        warnings.append("\(file.lastPathComponent): mixed-quant GGUF (\(breakdown.entries.map(\.typeName).joined(separator: ", ")))")
                    }
                    checks.append(ArtifactPublishCheck(name: "gguf:\(file.lastPathComponent)", passed: true, detail: "\(header.tensors.count) tensors"))
                }
            } catch {
                let msg = "\(file.lastPathComponent): \(error.localizedDescription)"
                errors.append(msg)
                checks.append(ArtifactPublishCheck(name: "gguf:\(file.lastPathComponent)", passed: false, detail: msg))
            }
        }
        if options.strictWarnings { errors.append(contentsOf: warnings) }
        return ArtifactPublishReport(
            directory: directory.path,
            passed: errors.isEmpty,
            shards: files.count,
            tensors: totalTensors,
            checks: checks,
            ggufBreakdown: lastBreakdown,
            errors: errors,
            warnings: warnings
        )
    }

    private static func verifySafetensorsArtifact(
        directory: URL,
        options: ArtifactPublishOptions
    ) async -> ArtifactPublishReport {
        var errors: [String] = []
        var warnings: [String] = []
        var checks: [ArtifactPublishCheck] = []
        let inspectReport = await ModelInspector().inspect(modelIdOrPath: directory.path)
        let shardOutcome = verifyShardsAndManifest(directory: directory, inspectReport: inspectReport)
        errors.append(contentsOf: shardOutcome.errors)
        checks.append(shardOutcome.check)
        let configJSON = loadConfigJSON(in: directory)
        let tokOutcome = await verifyTokenizer(directory: directory, configJSON: configJSON, options: options)
        errors.append(contentsOf: tokOutcome.errors)
        warnings.append(contentsOf: tokOutcome.warnings)
        checks.append(tokOutcome.check)
        if options.checkChatTemplate {
            let tplOutcome = verifyChatTemplate(directory: directory, referenceRender: options.referenceChatRender)
            errors.append(contentsOf: tplOutcome.errors)
            checks.append(tplOutcome.check)
        }
        if options.strictWarnings { errors.append(contentsOf: warnings) }
        return ArtifactPublishReport(
            directory: directory.path,
            passed: errors.isEmpty,
            shards: inspectReport.totalShards,
            tensors: shardOutcome.tensorCount,
            checks: checks,
            ggufBreakdown: nil,
            errors: errors,
            warnings: warnings
        )
    }

    private static func verifyShardsAndManifest(
        directory: URL,
        inspectReport: ModelInspector.Report
    ) -> (check: ArtifactPublishCheck, errors: [String], tensorCount: Int) {
        var errors = inspectReport.errors
        var totalTensors = 0
        do throws(BasaltError) {
            let manifest = try SafetensorsIndexResolver.resolve(in: directory)
            var shardTensorsByFile: [String: Set<String>] = [:]
            for shardURL in manifest.shardURLs {
                let resolved = shardURL.resolvingSymlinksInPath()
                let size = (try? resolved.resourceValues(forKeys: [.fileSizeKey]).fileSize).map(Int64.init) ?? 0
                switch ModelInspector.readSafetensors(at: resolved, fileSize: size) {
                case .success(let header):
                    let keys = Set(header.tensors.keys)
                    shardTensorsByFile[shardURL.lastPathComponent] = keys
                    totalTensors += keys.count
                case .failure(let problem):
                    errors.append("\(shardURL.lastPathComponent): \(problem.message)")
                }
            }
            if let grouped = manifest.allowedKeysByShard {
                for (shardName, expectedKeys) in grouped.sorted(by: { $0.key < $1.key }) {
                    let actualKeys = shardTensorsByFile[shardName] ?? []
                    let missing = expectedKeys.subtracting(actualKeys).sorted()
                    if !missing.isEmpty {
                        errors.append("\(shardName): missing indexed tensor(s) \(missing.prefix(3).joined(separator: ", "))")
                    }
                }
            }
        } catch {
            errors.append(error.localizedDescription)
        }
        let uniqueErrors = Array(NSOrderedSet(array: errors).array.compactMap { $0 as? String })
        let check = ArtifactPublishCheck(
            name: "shards",
            passed: uniqueErrors.isEmpty,
            detail: uniqueErrors.isEmpty ? "\(inspectReport.totalShards) shard(s), \(totalTensors) tensor(s)" : uniqueErrors.joined(separator: "; ")
        )
        return (check, uniqueErrors, totalTensors)
    }

    private static func loadConfigJSON(in directory: URL) -> [String: Any]? {
        let url = directory.appending(component: "config.json")
        guard let data = try? HubPathContainment.readContainedFile(url, under: directory),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        return json
    }

    private static func verifyTokenizer(
        directory: URL,
        configJSON: [String: Any]?,
        options: ArtifactPublishOptions
    ) async -> (check: ArtifactPublishCheck, errors: [String], warnings: [String]) {
        var errors: [String] = []
        var warnings: [String] = []
        let tokJSONURL = directory.appending(component: "tokenizer.json")
        let tokCfgURL = directory.appending(component: "tokenizer_config.json")
        let hasTokJSON = FileManager.default.fileExists(atPath: tokJSONURL.path)
        let hasTokCfg = FileManager.default.fileExists(atPath: tokCfgURL.path)
        if !hasTokJSON && !hasTokCfg {
            errors.append("Missing tokenizer.json and tokenizer_config.json")
        }
        if hasTokJSON {
            errors.append(contentsOf: validateTokenizerJSONFile(tokJSONURL, under: directory, configJSON: configJSON))
        }
        if options.checkTokenizerRuntime && errors.isEmpty {
            do {
                let tokenizer = try await VerifyTokenizerWorker.loadTokenizer(at: directory)
                let vocabSize = (configJSON?["vocab_size"] as? Int) ?? max(1, tokenizer.unknownTokenId ?? 32_000)
                let opts = VerifyTokenizerChecker.CheckOptions(
                    bosTokenId: configJSON?["bos_token_id"] as? Int,
                    eosTokenId: configJSON?["eos_token_id"] as? Int,
                    isolated: false
                )
                let report = VerifyTokenizerChecker.check(tokenizer: tokenizer, vocabSize: vocabSize, documents: [], options: opts)
                if !report.passed { errors.append(contentsOf: report.failures) }
            } catch {
                errors.append("Tokenizer runtime load failed: \(error.localizedDescription)")
            }
        } else if !options.checkTokenizerRuntime {
            warnings.append("Tokenizer runtime round-trip skipped")
        }
        let check = ArtifactPublishCheck(
            name: "tokenizer",
            passed: errors.isEmpty,
            detail: errors.isEmpty ? "Tokenizer metadata and IDs verified" : errors.joined(separator: "; ")
        )
        return (check, errors, warnings)
    }
}

extension ArtifactPublishVerifier {
    private static func validateTokenizerJSONFile(
        _ url: URL,
        under directory: URL,
        configJSON: [String: Any]?
    ) -> [String] {
        var errors: [String] = []
        guard let data = try? HubPathContainment.readContainedFile(url, under: directory, maxBytes: 128 * 1_048_576),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return ["tokenizer.json is unreadable or invalid JSON"]
        }
        let modelDict = json["model"] as? [String: Any]
        let vocabCount = (modelDict?["vocab"] as? [String: Any])?.count ?? (modelDict?["vocab"] as? [Any])?.count ?? 0
        let addedCount = (json["added_tokens"] as? [[String: Any]])?.count ?? 0
        let totalEntries = max(vocabCount, addedCount)
        if totalEntries == 0 {
            errors.append("tokenizer.json has an empty vocabulary")
        }
        let vocabLimit = (configJSON?["vocab_size"] as? Int) ?? totalEntries
        for key in ["bos_token_id", "eos_token_id", "pad_token_id"] {
            if let tokenID = configJSON?[key] as? Int, vocabLimit > 0, !(0 ..< vocabLimit).contains(tokenID) {
                errors.append("config.json \(key)=\(tokenID) is outside [0, \(vocabLimit))")
            } else if let tokenIDs = configJSON?[key] as? [Int], vocabLimit > 0 {
                for tokenID in tokenIDs where !(0 ..< vocabLimit).contains(tokenID) {
                    errors.append("config.json \(key)=\(tokenID) is outside [0, \(vocabLimit))")
                }
            }
        }
        return errors
    }

    private static func verifyChatTemplate(
        directory: URL,
        referenceRender: String?
    ) -> (check: ArtifactPublishCheck, errors: [String]) {
        let tokCfg = try? HubPathContainment.readContainedFile(directory.appending(component: "tokenizer_config.json"), under: directory)
        let jinjaData = try? HubPathContainment.readContainedFile(directory.appending(component: "chat_template.jinja"), under: directory)
        let jsonData = try? HubPathContainment.readContainedFile(directory.appending(component: "chat_template.json"), under: directory)
        var errors = ModelDeepCheck.templateProblems(tokenizerConfig: tokCfg, chatTemplateJinja: jinjaData, chatTemplateJSON: jsonData)
        if errors.isEmpty, let expected = referenceRender {
            let rendered = renderCannedChatTemplate(tokenizerConfig: tokCfg, chatTemplateJinja: jinjaData, chatTemplateJSON: jsonData)
            if rendered != expected {
                errors.append("chat template render differs from reference output")
            }
        }
        let check = ArtifactPublishCheck(
            name: "chat_template",
            passed: errors.isEmpty,
            detail: errors.isEmpty ? "Chat template renders cleanly" : errors.joined(separator: "; ")
        )
        return (check, errors)
    }

    package static func renderCannedChatTemplate(
        tokenizerConfig: Data?,
        chatTemplateJinja: Data?,
        chatTemplateJSON: Data?
    ) -> String? {
        func obj(_ data: Data?) -> [String: Any] {
            data.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
        }
        var cfg = obj(tokenizerConfig)
        if let jinja = chatTemplateJinja.flatMap({ String(data: $0, encoding: .utf8) }) {
            cfg["chat_template"] = jinja
        } else if let fromJSON = obj(chatTemplateJSON)["chat_template"] {
            cfg["chat_template"] = fromJSON
        }
        let named = (cfg["chat_template"] as? [[String: Any]] ?? []).reduce(into: [String: String]()) { out, entry in
            if let n = entry["name"] as? String, let t = entry["template"] as? String { out[n] = t }
        }
        guard let template = cfg["chat_template"] as? String ?? named["tool_use"] ?? named["default"] else { return nil }
        let tools = MLXInferenceEngine.toolSpecs(ModelDeepCheck.cannedTools)
        let messages = DefaultMessageGenerator().generate(
            from: UserInput(chat: MLXInferenceEngine.chat(ModelDeepCheck.cannedTurns, lastText: ModelDeepCheck.cannedTurns.last?.text ?? ""), tools: tools)
        )
        do {
            let context: [String: Value] = [
                "messages": try Value(any: messages),
                "tools": try Value(any: tools),
                "add_generation_prompt": .boolean(true),
            ]
            return try Template(ChatTemplateCompatibility.compatible(template), with: .init(lstripBlocks: true, trimBlocks: true)).render(context)
        } catch {
            return nil
        }
    }
}
