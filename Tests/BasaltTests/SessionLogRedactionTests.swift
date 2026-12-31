import Testing
import Foundation
@testable import BasaltCore

@Suite("Session log: redaction and prefix de-duplication (#106, part 3)", .serialized)
struct SessionLogRedactionTests {
    static func privateKeyLine(_ kind: String, _ edge: String = "BEGIN") -> String {
        "-----\(edge) \(kind) " + "PRIV" + "ATE KEY-----"
    }

    static let pem = [
        privateKeyLine("RSA"),
        "MIIEpAIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7MbmP3Fzp0Qe0Xg",
        "Proc-Type: 4,ENCRYPTED",
        privateKeyLine("RSA", "END"),
    ].joined(separator: "\n")
    static let openAIKey = "sk-" + String(repeating: "a1B2", count: 10)
    static let googleKey = "AIza" + String(repeating: "Ab0_-", count: 7)
    static let jwt = "ey" + String(repeating: "A", count: 17) + ".ey" + String(repeating: "Z", count: 17)
        + "." + String(repeating: "S4_-", count: 11)

    @Test("Each secret class is replaced by its label", arguments: [
        ("key: \(pem) done", "[REDACTED:private_key]", "MIIEpAIBAAK"),
        ("use \(openAIKey) now", "[REDACTED:openai_key]", "a1B2a1B2"),
        ("value \(googleKey), ok", "[REDACTED:google_api_key]", "Ab0_-"),
        ("value \(jwt)!", "[REDACTED:jwt]", "S4_-"),
        ("ey" + String(repeating: "B", count: 18) + ".eyJ0IjoxfQ.", "[REDACTED:jwt]", "eyJ0IjoxfQ"),
        ("Authorization: Bearer \(jwt)", "[REDACTED:bearer]", "S4_-"),
        ("shortest sk-" + String(repeating: "q", count: 20), "[REDACTED:openai_key]", "qqqqqqqqqq"),
        ("sk-ant-api03-" + String(repeating: "x", count: 30), "[REDACTED:anthropic_key]", "api03"),
        ("token ghp_" + String(repeating: "Z9", count: 18), "[REDACTED:github_token]", "Z9Z9"),
        ("github_pat_" + String(repeating: "A", count: 45), "[REDACTED:github_token]", "AAAA"),
        ("gitlab glpat-" + String(repeating: "Q7", count: 10), "[REDACTED:gitlab_token]", "Q7Q7"),
        ("aws " + "AKIA" + "IOSFODNN7EXAMPLE x", "[REDACTED:aws_access_key]", "IOSFODNN"),
        ("slack " + "xox" + "b-1234567890-abcdefghij", "[REDACTED:slack_token]", "1234567890"),
        ("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload", "[REDACTED:bearer]", "eyJhbGci"),
        ("authorization: bearer eyJhbGciOiJIUzI1NiJ9.lower", "[REDACTED:bearer]", "eyJhbGci"),
    ] as [(String, String, String)])
    func redactsEachClass(input: String, marker: String, leaked: String) {
        let out = SecretRedactor.redact(input)
        #expect(out.contains(marker), "\(out)")
        #expect(!out.contains(leaked), "\(out)")
    }

    @Test("Ordinary text, short sk- words and a public key block are left alone")
    func leavesOrdinaryTextAlone() {
        for text in ["skip-list and sk-short", "-----BEGIN PUBLIC KEY-----\nMFkw\n-----END PUBLIC KEY-----",
                     "AIza-short", String(Self.googleKey.dropLast()), "eyJ.eyJ.placeholder",
                     "bearer of bad news", "AKIA is a prefix", "a - b -- c"] {
            #expect(SecretRedactor.redact(text) == text, "\(text)")
        }
        #expect(SecretRedactor.redact("a \(Self.pem) b").hasPrefix("a [REDACTED:private_key]"))
        #expect(SecretRedactor.redact("a \(Self.pem) b").hasSuffix(" b"))
        let publicBlock = "-----BEGIN PUBLIC KEY-----\nMFkwEwYHKoZIzj0CAQ\n-----END PUBLIC KEY-----"
        let mixed = SecretRedactor.redact(publicBlock + "\n" + Self.pem)
        #expect(mixed.hasPrefix(publicBlock))
        #expect(mixed.hasSuffix("[REDACTED:private_key]"))
    }

    @Test("A PEM header without its END line redacts to the end instead of leaking the key")
    func unterminatedPEM() {
        let out = SecretRedactor.redact("x " + Self.privateKeyLine("EC") + "\nMHcCAQEEIBkg secret")
        #expect(out == "x [REDACTED:private_key]")
    }

    @Test("A 1 MB adversarial prompt is redacted in linear time, under 2 s even on a loaded machine")
    func linearTime() {
        let chunks = [String(repeating: Self.privateKeyLine("RSA") + "\n", count: 8_000),
                      String(repeating: "sk-ab ", count: 60_000), String(repeating: "Bearer x ", count: 40_000),
                      String(repeating: "ey-", count: 120_000)]
        for adversarial in chunks {
            let input = String(adversarial.prefix(1_000_000))
            let start = ContinuousClock.now
            _ = SecretRedactor.redact(input)
            #expect(ContinuousClock.now - start < .seconds(2), "\(input.prefix(20))")
        }
    }

    static func lines(_ dir: URL) throws -> [[String: Any]] {
        try SessionLogTests.lines(in: dir)
    }

    @Test("full mode writes redacted prompts and replies; --session-log-redact off keeps them verbatim")
    func writerRedacts() async throws {
        for redacts in [true, false] {
            let dir = SessionLogTests.tempDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let writer = SessionLogWriter(mode: .full, directory: dir, redacts: redacts, defaultSession: "t")
            let request = GenerationRequest(prompt: "flat", messages: [ChatMessageInput(role: .user, text: "my key \(Self.openAIKey)")])
            await writer.logRequest(request, id: "r1", origin: .unspecified, modelRequested: nil)
            var result = SessionLogResult()
            result.absorb(.text("echo \(Self.openAIKey)"))
            await writer.logResponse(request, id: "r1", status: "ok", result: result, queueWait: .zero)
            await writer.flush()
            let text = SessionLogTests.rawText(in: dir)
            #expect(text.contains(Self.openAIKey) == !redacts)
            #expect(text.contains("[REDACTED:openai_key]") == redacts)
        }
    }

    static func turns(_ texts: [String]) -> [ChatMessageInput] {
        texts.enumerated().map { ChatMessageInput(role: $0.offset.isMultiple(of: 2) ? .user : .assistant, text: $0.element) }
    }

    static func rebuild(_ id: String, from requests: [String: [String: Any]]) throws -> [String] {
        let record = try #require(requests[id])
        let content = try #require(record["content"] as? [String: Any])
        let own = (content["messages"] as? [[String: Any]] ?? []).compactMap { $0["text"] as? String }
        guard let parent = content["parent"] as? String else { return own }
        let prefix = try rebuild(parent, from: requests)
        #expect(prefix.count >= content["prefix_count"] as? Int ?? -1)
        return Array(prefix.prefix(content["prefix_count"] as? Int ?? 0)) + own
    }

    @Test("A request that extends an earlier one stores only its new tail, a parent and a prefix count; the chain rebuilds it exactly")
    func prefixDeduplication() async throws {
        let dir = SessionLogTests.tempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let writer = SessionLogWriter(mode: .full, directory: dir, defaultSession: "t")
        let first = Self.turns(["hello", "hi"])
        let second = Self.turns(["hello", "hi", "how are you", "fine"])
        let third = Self.turns(["hello", "hi", "how are you", "fine", "bye"])
        let fork = Self.turns(["hello", "something else"])
        for (id, messages) in [("r1", first), ("r2", second), ("r3", third), ("r4", fork)] {
            await writer.logRequest(GenerationRequest(prompt: "", messages: messages), id: id, origin: .unspecified, modelRequested: nil)
        }
        await writer.flush()
        let requests = Dictionary(uniqueKeysWithValues: try Self.lines(dir).filter { $0["type"] as? String == "request" }
            .map { ($0["id"] as! String, $0) })
        let r3 = try #require(requests["r3"]?["content"] as? [String: Any])
        #expect(r3["parent"] as? String == "r2")
        #expect(r3["prefix_count"] as? Int == 4)
        #expect((r3["messages"] as? [[String: Any]])?.count == 1)
        #expect(try Self.rebuild("r3", from: requests) == third.map(\.text))
        #expect(try Self.rebuild("r2", from: requests) == second.map(\.text))
        let r4 = try #require(requests["r4"]?["content"] as? [String: Any])
        #expect(r4["parent"] == nil)
        #expect((r4["messages"] as? [[String: Any]])?.count == 2)
        #expect(requests["r1"]?["messages_count"] as? Int == 2)
        await writer.logRequest(GenerationRequest(prompt: "", messages: third), id: "r5", origin: .unspecified, modelRequested: nil)
        await writer.flush()
        let repeated = try #require(try Self.lines(dir).first { $0["id"] as? String == "r5" }?["content"] as? [String: Any])
        #expect(repeated["parent"] as? String == "r3")
        #expect(repeated["prefix_count"] as? Int == third.count)
        #expect((repeated["messages"] as? [[String: Any]])?.isEmpty == true)
        #expect(requests["r3"]?["messages_count"] as? Int == 5)
    }

    @Test("Only the last 8 conversations of a session are compared, and sessions do not share parents")
    func prefixWindowAndSessions() async throws {
        let dir = SessionLogTests.tempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let writer = SessionLogWriter(mode: .full, directory: dir, defaultSession: "t")
        func inT(_ messages: [ChatMessageInput]) -> GenerationRequest {
            GenerationRequest(prompt: "", messages: messages).withRouting(sessionId: "t", budgetKey: nil)
        }
        await writer.logRequest(inT(Self.turns(["base"])), id: "base", origin: .unspecified, modelRequested: nil)
        for i in 0..<SessionLogWriter.prefixWindow {
            await writer.logRequest(inT(Self.turns(["other \(i)"])), id: "o\(i)", origin: .unspecified, modelRequested: nil)
        }
        await writer.logRequest(inT(Self.turns(["base", "more"])), id: "late", origin: .unspecified, modelRequested: nil)
        await writer.logRequest(GenerationRequest(prompt: "", messages: Self.turns(["other 7", "x"])).withRouting(sessionId: "s2", budgetKey: nil),
                                id: "elsewhere", origin: .unspecified, modelRequested: nil)
        await writer.flush()
        let requests = Dictionary(uniqueKeysWithValues: try Self.lines(dir).filter { $0["type"] as? String == "request" }
            .map { ($0["id"] as! String, $0) })
        #expect((requests["late"]?["content"] as? [String: Any])?["parent"] == nil)
        #expect((requests["elsewhere"]?["content"] as? [String: Any])?["parent"] == nil)
    }
}

extension SessionLogRedactionTests {
    @Test("The app log and stderr share a redacted entry")
    func appLogEntry() {
        let marker = UUID().uuidString
        let message = "BASALT_API_KEY=\(marker) HF_TOKEN=\(marker)\nAuthorization: Token \(marker)\nCookie: client=\(marker)"
        let entry = BasaltLogger(module: "test").logEntry(.warn, message, file: "path/Client.swift", line: 42)
        #expect(entry.contains("[test] Client.swift:42"))
        #expect(entry.hasSuffix("\n"))
        #expect(!entry.contains(marker))
        #expect(entry.contains("[REDACTED:authorization]"))
        #expect(entry.contains("[REDACTED:auth_parameter]"))
        #expect(entry.contains("[REDACTED:cookie]"))
    }

    @Test("API and subscription fields retain JSON structure without retaining credential values")
    func protectedFields() throws {
        let marker = UUID().uuidString
        let fields = ["access_token", "refreshToken", "api_key", "sessionKey", "Cookie", "X-API-Key", "x-goog-api-key",
                      "Authorization", "subscriptionSession", "subscription_token", "auth_session",
                      "client_secret", "password", "bearerToken", "apiToken", "authjs.session-token",
                      "__Secure-next-auth.session-token.0", "CLAUDE_CODE_OAUTH_TOKEN"]
        var object = fields.reduce(into: [String: String]()) { $0[$1] = "prefix\" \(marker)" }
        object["sessionCount"] = "2"
        let data = try JSONEncoder().encode(object)
        let text = SecretRedactor.redact(String(decoding: data, as: UTF8.self))
        let result = try JSONDecoder().decode([String: String].self, from: Data(text.utf8))
        #expect(result["sessionCount"] == "2")
        #expect(fields.allSatisfy { result[$0] == "[REDACTED:auth_field]" })
        #expect(!text.contains(marker))
    }

    @Test("Environment keys are protected in structured and plain diagnostics")
    func environmentFields() throws {
        let fields = [
            "ANTHROPIC_AUTH_TOKEN", "ARC_PRIZE_API_KEY", "BASALT_API_KEY", "BASALT_TEACHER_API_KEY",
            "GEMINI_API_KEY", "GITEA_TOKEN", "GITHUB_TOKEN", "GITLAB_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
            "KAGGLE_API_TOKEN", "MODELSCOPE_API_TOKEN", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "PLAYSTRATEGY_TOKEN",
            "POSTIZ_API_KEY", "SWEBENCH_API_KEY", "WANDB_API_KEY",
        ]
        let value = UUID().uuidString
        let snapshot = Dictionary(uniqueKeysWithValues: fields.map { ($0, value) })
        let json = String(decoding: try JSONEncoder().encode(snapshot), as: UTF8.self)
        let plain = fields.map { "\($0)=\(value)" }.joined(separator: "\n")
        #expect(!SecretRedactor.redact(json).contains(value))
        #expect(!SecretRedactor.redact(plain).contains(value))
        let metadata = "FP8_PER_CHANNEL_PER_TOKEN=1 max_tokens=8 sessionCount=2"
        #expect(SecretRedactor.redact(metadata) == metadata)
    }

    @Test("Quoted credentials and subscription session IDs leave no visible suffix")
    func quotedCredentials() {
        let value = UUID().uuidString
        let samples = [
            "authSession=\"signed \\\"value\\\" \(value)\"",
            "refresh_token='signed \\'value\\' \(value)'",
            "subscription.session=\(value)",
            "subscription_session_id=\(value)",
            "subscriptionSessionID: \(value)",
            "auth.session=\(value)",
            "api_key: \"signed \(value)",
            "X-API-Key: custom \(value)",
            "X-Goog-Api-Key: custom \(value)",
        ]
        for sample in samples {
            let result = SecretRedactor.redact("\(sample)\nstatus=ok")
            #expect(!result.contains(value))
            #expect(result.hasSuffix("\nstatus=ok"))
        }
    }

    @Test("Session headers, cookies and key material are scrubbed before writing JSONL")
    func subscriptionLog() async throws {
        let dir = SessionLogTests.tempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let writer = SessionLogWriter(mode: .full, directory: dir, redacts: true, defaultSession: "test")
        let marker = String(repeating: "b2e3", count: 16)
        let prompt = "\(Self.googleKey)\n\(Self.jwt)\nCookie: other=1; client=\(marker)\r\nkept\nX-API-Key: \(marker)\nrefresh_token=\(marker)\nAuthorization: Basic \(marker)"
        let request = GenerationRequest(prompt: prompt)
        await writer.logRequest(request, id: "r1", origin: .unspecified, modelRequested: nil)
        var result = SessionLogResult()
        result.absorb(.text("hf_" + marker + " basalt_" + marker + " __Secure-next-auth.session-token.0=" + marker))
        await writer.logResponse(request, id: "r1", status: "ok", result: result, queueWait: .zero)
        await writer.flush()
        let text = SessionLogTests.rawText(in: dir)
        #expect(text.contains("kept"))
        #expect(!text.contains("Ab0_-"))
        #expect(!text.contains("S4_-"))
        for label in ["cookie", "auth_parameter", "huggingface_token", "basalt_key", "basic_auth", "google_api_key", "jwt"] {
            #expect(text.contains("[REDACTED:\(label)]"))
        }
        #expect(!text.contains(marker))
    }
}
