import Foundation
import Testing

private struct SubprocessResult {
    let status: Int32
    let stdout: String
    let stderr: String
}

private enum GovernanceTestHarness {
    static func repoRoot(from filePath: String = #filePath) -> URL {
        URL(fileURLWithPath: filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    static func run(_ executable: String, arguments: [String], cwd: URL) throws -> SubprocessResult {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [executable] + arguments
        process.currentDirectoryURL = cwd
        process.environment = [
            "PATH": ProcessInfo.processInfo.environment["PATH"] ?? "/usr/bin:/bin:/usr/local/bin",
            "HOME": ProcessInfo.processInfo.environment["HOME"] ?? NSTemporaryDirectory(),
            "DEVELOPER_DIR": ProcessInfo.processInfo.environment["DEVELOPER_DIR"] ?? "",
        ].filter { !$0.value.isEmpty }
        let outPipe = Pipe()
        let errPipe = Pipe()
        process.standardOutput = outPipe
        process.standardError = errPipe
        try process.run()
        let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        try? outPipe.fileHandleForReading.close()
        try? errPipe.fileHandleForReading.close()
        return SubprocessResult(
            status: process.terminationStatus,
            stdout: String(decoding: outData, as: UTF8.self),
            stderr: String(decoding: errData, as: UTF8.self)
        )
    }

    static func writeSyntheticSafetensors(
        to fileURL: URL,
        tensors: [(name: String, dtype: String, shape: [Int], payload: Data)],
        metadata: [String: String]
    ) throws {
        var header: [String: Any] = ["__metadata__": metadata]
        var cursor = 0
        var body = Data()
        for tensor in tensors {
            let end = cursor + tensor.payload.count
            header[tensor.name] = [
                "dtype": tensor.dtype,
                "shape": tensor.shape,
                "data_offsets": [cursor, end],
            ]
            body.append(tensor.payload)
            cursor = end
        }
        let headerJSON = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var lengthLE = UInt64(headerJSON.count).littleEndian
        var fileData = Data(bytes: &lengthLE, count: 8)
        fileData.append(headerJSON)
        fileData.append(body)
        try fileData.write(to: fileURL)
    }

    static func parseSafetensors(at fileURL: URL) throws -> (header: [String: Any], payload: Data) {
        let raw = try Data(contentsOf: fileURL)
        try #require(raw.count >= 8)
        let headerLen = raw.prefix(8).withUnsafeBytes { ptr in
            UInt64(littleEndian: ptr.loadUnaligned(as: UInt64.self))
        }
        let headerEnd = 8 + Int(headerLen)
        try #require(headerEnd <= raw.count)
        let headerData = raw.subdata(in: 8 ..< headerEnd)
        let obj = try JSONSerialization.jsonObject(with: headerData)
        let dict = try #require(obj as? [String: Any])
        return (dict, raw.subdata(in: headerEnd ..< raw.count))
    }

    static func writeTempFile(_ root: URL, relativePath: String, contents: String) throws {
        let target = root.appendingPathComponent(relativePath)
        try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        try contents.write(to: target, atomically: true, encoding: .utf8)
    }
}

@Suite("OSS Governance, slice-model, Centralized ENV Gate & DJ-23 (#1332)")
struct OSSGovernanceGates1332Tests {
    @Test("SECURITY.md documents supported versions, private advisories, and explicit threat boundaries")
    func securityPolicyDocumentsThreatModelAndReporting() throws {
        let root = GovernanceTestHarness.repoRoot()
        let content = try String(contentsOf: root.appendingPathComponent("SECURITY.md"), encoding: .utf8)
        #expect(content.contains("## Supported Versions"))
        #expect(content.contains("https://github.com/goodmai/basalt/security/advisories/new"))
        #expect(content.contains("### In-Scope Security Boundaries"))
        #expect(content.contains("### Out-of-Scope"))
        #expect(content.contains("DNS-Rebinding"))
        #expect(content.contains("O_NOFOLLOW"))
        #expect(content.contains("allowCodeSandbox"))
        #expect(content.contains("SSRF"))
        #expect(content.contains("KV & Cache Isolation"))
    }

    @Test("Issue templates define structured YAML forms for bugs, features, and config.yml")
    func issueTemplatesDefineStructuredYAMLFormsAndConfig() throws {
        let dir = GovernanceTestHarness.repoRoot().appendingPathComponent(".github/ISSUE_TEMPLATE")
        let bug = try String(contentsOf: dir.appendingPathComponent("bug_report.yml"), encoding: .utf8)
        let feat = try String(contentsOf: dir.appendingPathComponent("feature_request.yml"), encoding: .utf8)
        let config = try String(contentsOf: dir.appendingPathComponent("config.yml"), encoding: .utf8)

        #expect(bug.contains("name: Bug Report"))
        #expect(bug.contains("id: basalt_version"))
        #expect(bug.contains("id: install_method"))
        #expect(bug.contains("id: macos_version"))
        #expect(bug.contains("id: hardware"))
        #expect(bug.contains("id: model_quant"))
        #expect(bug.contains("id: repro_steps"))
        #expect(bug.contains("id: logs"))
        #expect(bug.contains("type: checkboxes"))

        #expect(feat.contains("name: Feature Request"))
        #expect(feat.contains("id: problem"))
        #expect(feat.contains("id: proposal"))

        #expect(config.contains("blank_issues_enabled: false"))
        #expect(config.contains("https://github.com/goodmai/basalt/discussions"))
        #expect(config.contains("https://github.com/goodmai/basalt/security/advisories/new"))
    }

    @Test("Split CI workflows exist and 100% of external GitHub Actions are 40-char SHA pinned")
    func splitWorkflowsExistAndPinAllThirdPartyActionsTo40CharSHA() throws {
        let root = GovernanceTestHarness.repoRoot()
        let workflowsDir = root.appendingPathComponent(".github/workflows")

        let tokenizerWF = try String(contentsOf: workflowsDir.appendingPathComponent("test-tokenizer.yml"), encoding: .utf8)
        let xgrammarWF = try String(contentsOf: workflowsDir.appendingPathComponent("test-xgrammar.yml"), encoding: .utf8)
        let autolabelWF = try String(contentsOf: workflowsDir.appendingPathComponent("issue-autolabel.yml"), encoding: .utf8)

        #expect(tokenizerWF.contains("TokenizerRegexCompatibilityTests"))
        #expect(tokenizerWF.contains("permissions:"))
        #expect(xgrammarWF.contains("GrammarFormatTests"))
        #expect(xgrammarWF.contains("permissions:"))
        #expect(autolabelWF.contains("issues: write"))
        #expect(autolabelWF.contains("ISSUE_TITLE:"))
        #expect(!autolabelWF.contains("echo \"${{ github.event.issue"))

        let usesRx = try NSRegularExpression(pattern: #"(?m)^\s*-?\s*uses:\s*([^\s#]+)"#)
        let shaRx = try NSRegularExpression(pattern: #"@[0-9a-f]{40}$"#)
        let files = try FileManager.default.contentsOfDirectory(at: workflowsDir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "yml" || $0.pathExtension == "yaml" }
        var checkedExternal = 0
        for file in files {
            let text = try String(contentsOf: file, encoding: .utf8)
            let range = NSRange(text.startIndex..., in: text)
            for match in usesRx.matches(in: text, range: range) {
                guard let r = Range(match.range(at: 1), in: text) else { continue }
                let ref = String(text[r])
                if ref.hasPrefix("./") { continue }
                checkedExternal += 1
                let refRange = NSRange(ref.startIndex..., in: ref)
                #expect(shaRx.firstMatch(in: ref, range: refRange) != nil, "Unpinned action \(ref) in \(file.lastPathComponent)")
            }
        }
        #expect(checkedExternal >= 20)
    }
}

extension OSSGovernanceGates1332Tests {
    @Test("slice_model.py slices local safetensors bit-for-bit, updates config.json, and supports dry-run")
    func sliceModelSlicesLocalSafetensorsAndUpdatesConfig() throws {
        let root = GovernanceTestHarness.repoRoot()
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-slice-test-\(UUID().uuidString)")
        let srcDir = tempDir.appendingPathComponent("src")
        let outDir = tempDir.appendingPathComponent("out")
        try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let layer1Bytes = Data([20, 21, 22, 23, 24, 25, 26, 27])
        try GovernanceTestHarness.writeSyntheticSafetensors(
            to: srcDir.appendingPathComponent("model.safetensors"),
            tensors: [
                ("model.embed_tokens.weight", "F32", [2], Data([1, 2, 3, 4, 5, 6, 7, 8])),
                ("model.layers.0.self_attn.q_proj.weight", "F32", [2], Data([10, 11, 12, 13, 14, 15, 16, 17])),
                ("model.layers.1.self_attn.q_proj.weight", "F32", [2], layer1Bytes),
                ("model.layers.2.self_attn.q_proj.weight", "F32", [16], Data(repeating: 30, count: 64)),
                ("model.layers.3.self_attn.q_proj.weight", "F32", [16], Data(repeating: 40, count: 64)),
                ("model.norm.weight", "F32", [1], Data([50, 51, 52, 53])),
            ],
            metadata: ["format": "mlx"]
        )
        try GovernanceTestHarness.writeTempFile(srcDir, relativePath: "config.json", contents: #"{"architectures":["LlamaForCausalLM"],"num_hidden_layers":4}"#)
        try GovernanceTestHarness.writeTempFile(srcDir, relativePath: "tokenizer_config.json", contents: #"{"bos_token":"<s>"}"#)

        let dryRun = try GovernanceTestHarness.run("python3", arguments: ["scripts/slice_model.py", "--local-dir", srcDir.path, "--num-layers", "2", "--dry-run", "--json"], cwd: root)
        #expect(dryRun.status == 0, "dry-run stderr: \(dryRun.stderr)")
        let dryObj = try #require(JSONSerialization.jsonObject(with: Data(dryRun.stdout.utf8)) as? [String: Any])
        #expect(dryObj["selected_tensors"] as? Int == 4)
        #expect(dryObj["dropped_tensors"] as? Int == 2)
        #expect(dryObj["sliced_bytes"] as? Int == 28)
        #expect(dryObj["original_bytes"] as? Int == 156)
        #expect(!FileManager.default.fileExists(atPath: outDir.path))

        let sliced = try GovernanceTestHarness.run("python3", arguments: ["scripts/slice_model.py", "--local-dir", srcDir.path, "--output", outDir.path, "--num-layers", "2", "--json"], cwd: root)
        #expect(sliced.status == 0, "slice stderr: \(sliced.stderr)")

        let parsed = try GovernanceTestHarness.parseSafetensors(at: outDir.appendingPathComponent("model.safetensors"))
        #expect(parsed.header["model.layers.0.self_attn.q_proj.weight"] != nil)
        #expect(parsed.header["model.layers.1.self_attn.q_proj.weight"] != nil)
        #expect(parsed.header["model.layers.2.self_attn.q_proj.weight"] == nil)
        #expect(parsed.header["model.layers.3.self_attn.q_proj.weight"] == nil)

        let meta = try #require(parsed.header["__metadata__"] as? [String: String])
        #expect(meta["basalt_sliced"] == "true")
        #expect(meta["basalt_num_layers"] == "2")
        #expect(meta["format"] == "mlx")

        let l1Info = try #require(parsed.header["model.layers.1.self_attn.q_proj.weight"] as? [String: Any])
        let l1Offsets = try #require(l1Info["data_offsets"] as? [Int])
        #expect(parsed.payload.subdata(in: l1Offsets[0] ..< l1Offsets[1]) == layer1Bytes)

        let outCfgRaw = try Data(contentsOf: outDir.appendingPathComponent("config.json"))
        let outCfg = try #require(JSONSerialization.jsonObject(with: outCfgRaw) as? [String: Any])
        #expect(outCfg["num_hidden_layers"] as? Int == 2)
        #expect(outCfg["basalt_sliced"] as? Bool == true)
        #expect(FileManager.default.fileExists(atPath: outDir.appendingPathComponent("tokenizer_config.json").path))
    }

    @Test("slice_model.py fails closed on traversal repo IDs and oversized safetensors headers")
    func sliceModelRejectsInvalidRepoAndOversizedHeader() throws {
        let root = GovernanceTestHarness.repoRoot()
        let badRepo = try GovernanceTestHarness.run(
            "python3",
            arguments: ["scripts/slice_model.py", "--repo", "../evil/model", "--dry-run"],
            cwd: root
        )
        #expect(badRepo.status != 0)

        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-slice-corrupt-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        var hugeHeaderLen = UInt64(128 * 1024 * 1024).littleEndian
        var corrupt = Data(bytes: &hugeHeaderLen, count: 8)
        corrupt.append(Data("{}".utf8))
        try corrupt.write(to: tempDir.appendingPathComponent("model.safetensors"))

        let corruptRun = try GovernanceTestHarness.run(
            "python3",
            arguments: ["scripts/slice_model.py", "--local-dir", tempDir.path, "--dry-run"],
            cwd: root
        )
        #expect(corruptRun.status != 0)
    }
}

extension OSSGovernanceGates1332Tests {
    @Test("check_env_readers.swift passes on repo and enforces shrinking allowlist ratchet")
    func checkEnvReadersPassesOnLiveRepoAndEnforcesShrinkingAllowlist() throws {
        let root = GovernanceTestHarness.repoRoot()
        let liveRun = try GovernanceTestHarness.run("swift", arguments: ["scripts/check_env_readers.swift"], cwd: root)
        #expect(liveRun.status == 0, "live env gate failed: \(liveRun.stdout) \(liveRun.stderr)")

        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-env-gate-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        try GovernanceTestHarness.writeTempFile(
            tempDir,
            relativePath: "Sources/BasaltCore/Config/BasaltEnvironment.swift",
            contents: "let live = ProcessInfo.processInfo.environment\n"
        )
        try GovernanceTestHarness.writeTempFile(
            tempDir,
            relativePath: "Sources/CleanStrings.swift",
            contents: "let note = \"ProcessInfo.processInfo.environment\"\n"
        )
        try GovernanceTestHarness.writeTempFile(tempDir, relativePath: "scripts/env-readers.allow", contents: "")

        let cleanRun = try GovernanceTestHarness.run(
            "swift",
            arguments: ["scripts/check_env_readers.swift", "--root", tempDir.path],
            cwd: root
        )
        #expect(cleanRun.status == 0, "\(cleanRun.stdout)")

        try GovernanceTestHarness.writeTempFile(
            tempDir,
            relativePath: "Sources/Legacy.swift",
            contents: "let a = ProcessInfo.processInfo.environment[\"A\"]\n"
        )
        let blockedRun = try GovernanceTestHarness.run(
            "swift",
            arguments: ["scripts/check_env_readers.swift", "--root", tempDir.path],
            cwd: root
        )
        #expect(blockedRun.status == 1)
        #expect(blockedRun.stdout.contains("Sources/Legacy.swift"))

        try GovernanceTestHarness.writeTempFile(
            tempDir,
            relativePath: "scripts/env-readers.allow",
            contents: "Sources/Legacy.swift:1: temporary migration entry\n"
        )
        let allowedRun = try GovernanceTestHarness.run(
            "swift",
            arguments: ["scripts/check_env_readers.swift", "--root", tempDir.path],
            cwd: root
        )
        #expect(allowedRun.status == 0, "\(allowedRun.stdout)")

        try GovernanceTestHarness.writeTempFile(
            tempDir,
            relativePath: "Sources/Legacy.swift",
            contents: "let a = 1\n"
        )
        let staleRun = try GovernanceTestHarness.run(
            "swift",
            arguments: ["scripts/check_env_readers.swift", "--root", tempDir.path],
            cwd: root
        )
        #expect(staleRun.status == 1)
        #expect(staleRun.stdout.contains("stale allowlist"))
    }

    @Test("defect_journal.swift exposes DJ-23 in rules/checklists within 600 LOC and SKILL.md mirrors it")
    func defectJournalContainsDJ23RuleAndChecklists() throws {
        let root = GovernanceTestHarness.repoRoot()
        let ruleRun = try GovernanceTestHarness.run(
            "swift",
            arguments: ["scripts/defect_journal.swift", "rules", "--id", "DJ-23", "--json"],
            cwd: root
        )
        #expect(ruleRun.status == 0, "\(ruleRun.stderr)")
        let rules = try #require(JSONSerialization.jsonObject(with: Data(ruleRun.stdout.utf8)) as? [[String: Any]])
        #expect(rules.count == 1)
        let prevention = try #require(rules.first?["prevention"] as? String)
        #expect(prevention.contains("AGENT_NAME"))
        #expect(prevention.contains("spec-review"))
        #expect(prevention.contains("busy-spin"))
        #expect(prevention.contains("PEM"))

        let checklistRun = try GovernanceTestHarness.run(
            "swift",
            arguments: ["scripts/defect_journal.swift", "checklist", "--stage", "spec-review", "--json"],
            cwd: root
        )
        #expect(checklistRun.status == 0, "\(checklistRun.stderr)")
        #expect(checklistRun.stdout.contains("\"DJ-23\""))

        let scriptText = try String(contentsOf: root.appendingPathComponent("scripts/defect_journal.swift"), encoding: .utf8)
        let lineCount = scriptText.filter { $0 == "\n" }.count
        #expect(lineCount <= 600)

        let skillText = try String(contentsOf: root.appendingPathComponent(".claude/skills/defect-journal/SKILL.md"), encoding: .utf8)
        #expect(skillText.contains("### `DJ-23`"))
        #expect(skillText.contains("AGENT_NAME"))
    }
}

extension OSSGovernanceGates1332Tests {
    @Test("Issue labels follow the request while security terms still cover the entire progress report")
    func progressDoesNotRelabelIssues() throws {
        let root = GovernanceTestHarness.repoRoot()
        let url = root.appendingPathComponent(".github/workflows/issue-autolabel.yml")
        let workflow = try String(contentsOf: url, encoding: .utf8)
        let start = try #require(workflow.range(of: "          haystack = ")?.lowerBound)
        let end = try #require(workflow.range(of: "          if not matched:", range: start ..< workflow.endIndex)?.lowerBound)
        let program = """
        import re, sys
        def classify(title, body):
        \(workflow[start ..< end])          return matched
        print("\\n".join(classify(*sys.argv[1:])))
        """
        func labels(_ body: String, title: String = "Model request") throws -> Set<String> {
            let result = try GovernanceTestHarness.run("python3", arguments: ["-I", "-c", program, title, body], cwd: root)
            try #require(result.status == 0, "Classification failed \(result.stderr)")
            return Set(result.stdout.split(separator: "\n").map(String.init))
        }

        let begin = "<!-- basalt-progress:begin -->"
        let endMarker = "<!-- basalt-progress:end -->"
        let status = "\(begin)\r\nCI passed the regression checks.\r\n\(endMarker)\r\n"
        #expect(try labels(status + "\r\nSupport for GGUF") == ["enhancement", "mlx"])
        #expect(try labels(status + "Metal", title: "[Bug]") == ["mlx", "bug"])
        #expect(try labels(status.replacingOccurrences(of: "CI", with: "Sandbox") + "Details") == ["security"])
        #expect(try labels(status + "The workflow fails") == ["release-ci"])
        #expect(try labels("Ordinary text\n" + status) == ["bug", "release-ci"])
        #expect(try labels(status + status + "Details") == ["bug", "release-ci"])
        #expect(try labels(status) == ["bug", "release-ci"])
        #expect(try labels(begin + "\nReport a crash") == ["bug"])
    }
}
