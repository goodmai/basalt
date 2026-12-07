#!/usr/bin/env swift
import Foundation

enum JournalStage: String, CaseIterable, Codable {
    case specReview = "spec-review"
    case codeReview = "code-review"
    case postModel = "post-model"
    case testMethods = "test-methods"
    case audit = "audit"
}

enum DefectSeverity: String, CaseIterable, Codable {
    case p0
    case p1
    case p2
}

enum ScanVCS: String, CaseIterable {
    case auto
    case jj
    case git
}

struct ProtocolRule: Codable {
    let id: String
    let title: String
    let prevention: String
    let badPattern: String
    let goodPattern: String
    let checkStages: [String]
}

struct ChecklistItem: Codable {
    let id: String
    let stage: String
    let ruleId: String
    let prompt: String
    let command: String
}

struct ScanFinding: Codable {
    let ruleId: String
    let file: String
    let line: Int
    let message: String
    let excerpt: String
}

struct JournalEntry: Codable {
    let timestamp: String
    let stage: String
    let ruleId: String
    let severity: String
    let title: String
    let files: [String]
    let problem: String
    let fix: String
    let rootCause: String
    let prevention: String
    let commit: String?
    let jjChangeId: String?
}

struct CLIError: Error, LocalizedError {
    let message: String
    let exitCode: Int32

    init(_ message: String, exitCode: Int32 = 1) {
        self.message = message
        self.exitCode = exitCode
    }

    var errorDescription: String? { message }
}

struct ShellResult {
    let status: Int32
    let stdout: String
    let stderr: String
}

enum ProcessRunner {
    static func run(_ arguments: [String], in directory: String? = nil) throws -> ShellResult {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = arguments
        if let directory {
            process.currentDirectoryURL = URL(fileURLWithPath: directory)
        }
        let outPipe = Pipe()
        let errPipe = Pipe()
        process.standardOutput = outPipe
        process.standardError = errPipe
        try process.run()
        let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        try outPipe.fileHandleForReading.close()
        try errPipe.fileHandleForReading.close()
        return ShellResult(
            status: process.terminationStatus,
            stdout: String(decoding: outData, as: UTF8.self),
            stderr: String(decoding: errData, as: UTF8.self)
        )
    }
}

enum RulesCatalog {
    static let all: [ProtocolRule] = [
        ProtocolRule(
            id: "DJ-1",
            title: "Combinatorial Format, Bias, Scale & Source-Precision Matrix",
            prevention: "Preserve quantization mode, bias, globalScale, directGlobalScale, non-unit scale, and precision == .source uniformly across converters, adapters, and mergers.",
            badPattern: "MLX.quantized(weight, groupSize: g, bits: b, mode: .nvfp4) or sparseValues * scale on export",
            goodPattern: "WeightConverter.encodeQuantizedTarget(..., packed: packed, base: base) and unscaled SparseCOO export",
            checkStages: ["spec-review", "code-review", "post-model", "test-methods"]
        ),
        ProtocolRule(
            id: "DJ-2",
            title: "Single Shared Helper & Bidirectional Key/Format Resolution",
            prevention: "Never copy-paste if linear.mode == .affine branches, asymmetric language_model. prefix lookups, or stale legacy converter paths; route all callers through one helper.",
            badPattern: "if linear.mode == .affine { super.init(..., bias: linear.bias) } else { super.init(...) }",
            goodPattern: "Unconditional super.init(..., bias: linear.bias, ..., globalScale: linear.globalScale) and symmetric key candidates",
            checkStages: ["spec-review", "code-review"]
        ),
        ProtocolRule(
            id: "DJ-3",
            title: "MLX-Swift, Foundation & SwiftNIO Runtime Contracts",
            prevention: "Avoid @ParameterInfo post-init .bias = mutation, clamp DoRA normSq >= 1e-16 inside stopGradient, force root.train(true) with defer, resolve HF symlinks, install injected biases in all native loaders, and use BasaltHTTPServer.http1().",
            badPattern: "layer.bias = linear.bias or FileManager.default.attributesOfItem(atPath: shardURL.path)",
            goodPattern: "StaticW4A8Linear(replacing: QuantizedLinear(..., bias: linear.bias), ...) and shardURL.resolvingSymlinksInPath()",
            checkStages: ["spec-review", "code-review", "post-model"]
        ),
        ProtocolRule(
            id: "DJ-4",
            title: "End-to-End Surface Wiring & Conflict Matrices (#546)",
            prevention: "Wire every option consistently across CLI, Compose, REST, MCP, BasaltApp/L10n, and Engine requests without hardcoded overrides like scale: 20.0, and test explicit mutual exclusions.",
            badPattern: "AdapterTemplate.lora(rank: rank, scale: 20.0)",
            goodPattern: "distributed.buildRequest(..., adapterScale: try adapter.resolvedLoRAScale(rank: rank))",
            checkStages: ["spec-review", "code-review", "post-model", "test-methods"]
        ),
        ProtocolRule(
            id: "DJ-5",
            title: "Step-0 Initialization, GradAccum & Floating-Point Numerics",
            prevention: "Guard lazy step-0 buffers with stepCount > 0, test gradAccumSteps > 1 parity, and accumulate normalization statistics in Double.",
            badPattern: "let hasEMA = config.emaDecay != nil",
            goodPattern: "let hasEMA = config.emaDecay != nil && stepCount > 0",
            checkStages: ["code-review", "test-methods"]
        ),
        ProtocolRule(
            id: "DJ-6",
            title: "Concurrency (#300), Cancellation & Deterministic Time",
            prevention: "Re-validate epoch/adapter/cacheFence after every await, wrap critical teardown in withTaskCancellationShield, release resources via consuming close(), inject Clock instead of Task.sleep, and run pure-CPU TSan.",
            badPattern: "try await Task.sleep(for: .milliseconds(25)) in Tests/ or unshielded release",
            goodPattern: "Injected Clock in Tests/, withTaskCancellationShield teardowns, and swift test --sanitize=thread",
            checkStages: ["code-review", "test-methods"]
        ),
        ProtocolRule(
            id: "DJ-7",
            title: "Jujutsu (jj) Audit & Consolidation Discipline",
            prevention: "Use isolated jj workspaces, account for detached git HEAD inside jj when scanning diffs, clean worker .build/ folders before Release consolidation, keep .basalt/defect-journal.jsonl gitignored, and exit early when a round hits zero defects.",
            badPattern: "git diff origin/main...HEAD inside jj workspace or committing local audit notes",
            goodPattern: "swift scripts/defect_journal.swift scan --vcs jj --base main@origin && swift scripts/defect_journal.swift verify-gitignore",
            checkStages: ["spec-review", "code-review"]
        )
    ]

    static func matching(id: String?) throws -> [ProtocolRule] {
        guard let id, !id.isEmpty else { return all }
        let matched = all.filter { $0.id.caseInsensitiveCompare(id) == .orderedSame }
        guard !matched.isEmpty else { throw CLIError("Unknown rule id '\(id)'") }
        return matched
    }
}

enum ChecklistsCatalog {
    static let items: [ChecklistItem] = [
        ChecklistItem(id: "SR-1", stage: "spec-review", ruleId: "DJ-1", prompt: "Specify exact support matrix across affine, mxfp4, nvfp4, macaq-lv, sinq, precision == .source, bias != nil, and scale != 1.0.", command: "swift scripts/defect_journal.swift rules --id DJ-1"),
        ChecklistItem(id: "SR-2", stage: "spec-review", ruleId: "DJ-2", prompt: "Freeze shared seam protocols and helpers up front so parallel workers do not diverge.", command: "swift scripts/defect_journal.swift rules --id DJ-2"),
        ChecklistItem(id: "SR-3", stage: "spec-review", ruleId: "DJ-4", prompt: "Enumerate every #546 surface (CLI, Compose, REST, MCP, BasaltApp EN/RU L10n) and invalid-flag refusals.", command: "swift scripts/defect_journal.swift rules --id DJ-4"),
        ChecklistItem(id: "SR-4", stage: "spec-review", ruleId: "DJ-3", prompt: "Define TinyModel (#228) parity tolerances and objective M4 Pro real-model GO/NO-GO gates.", command: "swift scripts/defect_journal.swift checklist --stage post-model"),
        ChecklistItem(id: "SR-5", stage: "spec-review", ruleId: "DJ-7", prompt: "Partition workspace ownership cleanly for parallel jj execution and consolidation.", command: "jj workspace list"),
        ChecklistItem(id: "CR-1", stage: "code-review", ruleId: "DJ-1", prompt: "Verify source precision, NVFP4 global_scale [E], biased non-affine, odd-width uint16 packs, SwitchLinear OOB bias masking, re-freezing Quantized after unfreeze(), no direct .weight on quantized Embeddings, NCHW/NHWC, and RTN && !qatRefine on fast paths.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-2", stage: "code-review", ruleId: "DJ-2", prompt: "Confirm zero copied mode == .affine branches, symmetric language_model. prefix/group_size handling, unified encodeWithBOS/fuseWeightNorm, and wired native loaders.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-3", stage: "code-review", ruleId: "DJ-3", prompt: "Verify zero @ParameterInfo .bias = traps, train(false) in kernel tests, slot-by-slot ArraysCache rollback, logical pathExtension before resolvingSymlinksInPath(), O_NOFOLLOW+fstat, startIndex-safe Data slicing + ensureRemainingBytes before reserveCapacity, streaming compaction, sidecar exclusion, and SafeHTTP1Server.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-4", stage: "code-review", ruleId: "DJ-4", prompt: "Verify CLI/Compose/MCP parity, adminExactPaths + inline xray_trace + bodyLimit(for:), caller preconditions before profile synthesis, fail-fast flags, 0o600 files, safe path/YAML/holdout isolation, and pending stream reasoning before metadata.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-5", stage: "code-review", ruleId: "DJ-5", prompt: "Check stepCount > 0, gradAccum > 1, finite Double stats, p>0 NaN-preserving KLD, float32 before l2Normalized/STFT/GRN, post-max log2(e), log_g clamp, maximum(sqrt(sumSq),1e-12), empty/NaN guards, pre-vjp eval(self), and pre-mutation residual argmax.", command: "swift scripts/defect_journal.swift rules --id DJ-5"),
        ChecklistItem(id: "CR-6", stage: "code-review", ruleId: "DJ-6", prompt: "Verify post-await epoch/adapter re-checks, shielded WiredMemoryTicket/lease/overlay/adapter rollback, shared drain Task for finish(), private-clone CoW, MambaCache replay hooks, and consuming close().", command: "swift scripts/check_concurrency_hatches.swift"),
        ChecklistItem(id: "CR-7", stage: "code-review", ruleId: "DJ-7", prompt: "Verify zero comments, size/CCN limits, local defect journal gitignore, jj workspace hygiene, and post-PR defect-journal skill/checklist update.", command: "swift scripts/defect_journal.swift verify-gitignore && swift scripts/check_no_new_comments.swift origin/main"),
        ChecklistItem(id: "PM-1", stage: "post-model", ruleId: "DJ-3", prompt: "Run sequential Release checks under GPU lock on >= 2 model families plus Gemma 4 with symlinked HF snapshots.", command: "swift build -c release -Xswiftc -warnings-as-errors"),
        ChecklistItem(id: "PM-2", stage: "post-model", ruleId: "DJ-1", prompt: "Exercise non-default recipes (dora+qad, qarl, biased mxfp4/nvfp4, scale != 1, sinq) and verify models inspect --json.", command: "swift scripts/defect_journal.swift rules --id DJ-1"),
        ChecklistItem(id: "PM-3", stage: "post-model", ruleId: "DJ-3", prompt: "Capture /api/v1/stats and /v1/telemetry/frontier confirming total_non_finite_count == 0 and no recurrent saturation.", command: "swift scripts/defect_journal.swift checklist --stage post-model"),
        ChecklistItem(id: "PM-4", stage: "post-model", ruleId: "DJ-4", prompt: "Verify negative HTTP/CLI paths return clean HTTP 400 or CLI exit 64 refusals without traps.", command: "swift scripts/defect_journal.swift rules --id DJ-4"),
        ChecklistItem(id: "TM-1", stage: "test-methods", ruleId: "DJ-1", prompt: "Include parameterized matrix cases for scale = 2.5, biased .mxfp4/.nvfp4, precision == .source, and symlinked shards.", command: "swift scripts/defect_journal.swift rules --id DJ-1"),
        ChecklistItem(id: "TM-2", stage: "test-methods", ruleId: "DJ-5", prompt: "Test step == 0 lazy initialization/rebalance, gradAccumSteps > 1, zero-row NaN safety, and narrow std normalization.", command: "swift scripts/defect_journal.swift rules --id DJ-5"),
        ChecklistItem(id: "TM-3", stage: "test-methods", ruleId: "DJ-6", prompt: "Avoid Task.sleep; use injected Clock, deterministic continuations, --maximum-repetitions, and pure-CPU --sanitize=thread.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "TM-4", stage: "test-methods", ruleId: "DJ-4", prompt: "Assert exact serialized config/artifact/telemetry values plus invalid-flag refusals, and verify changed coverage >= 60%.", command: "swift scripts/check_changed_coverage.swift \"$(swift test --show-codecov-path)\" origin/main")
    ]

    static func forStage(_ stage: String) throws -> [ChecklistItem] {
        if stage == "all" { return items }
        guard let parsed = JournalStage(rawValue: stage), parsed != .audit else {
            throw CLIError("Unknown checklist stage '\(stage)' (expected spec-review, code-review, post-model, test-methods, or all)")
        }
        return items.filter { $0.stage == parsed.rawValue }
    }
}

enum JournalScanner {
    static func runScan(vcs: ScanVCS, base: String?, explicitFiles: [String], in root: String) throws -> [ScanFinding] {
        let targets = explicitFiles.isEmpty ? try discoverFiles(vcs: vcs, base: base, in: root) : explicitFiles
        var findings: [ScanFinding] = []
        for relativePath in targets where relativePath.hasSuffix(".swift") {
            let fullPath = relativePath.hasPrefix("/") ? relativePath : URL(fileURLWithPath: root).appendingPathComponent(relativePath).path
            guard FileManager.default.fileExists(atPath: fullPath),
                  let content = try? String(contentsOfFile: fullPath, encoding: .utf8)
            else { continue }
            findings.append(contentsOf: scanFile(path: relativePath, content: content, isExplicit: !explicitFiles.isEmpty))
        }
        return findings
    }

    private static func discoverFiles(vcs: ScanVCS, base: String?, in root: String) throws -> [String] {
        let useJJ = vcs == .jj || (vcs == .auto && FileManager.default.fileExists(atPath: URL(fileURLWithPath: root).appendingPathComponent(".jj").path))
        let rawList: [String]
        if useJJ {
            let rev = base ?? "main@origin"
            let res = try ProcessRunner.run(["jj", "diff", "--from", rev, "--to", "@", "--name-only"], in: root)
            guard res.status == 0 else { throw CLIError("jj diff failed: \(res.stderr)") }
            rawList = res.stdout.split(whereSeparator: \.isNewline).map(String.init)
        } else {
            let rev = base ?? "origin/main"
            let diffRes = try ProcessRunner.run(["git", "-c", "core.quotePath=false", "diff", "--name-only", "--diff-filter=d", "\(rev)...HEAD", "--", "*.swift"], in: root)
            guard diffRes.status == 0 else { throw CLIError("git diff failed: \(diffRes.stderr)") }
            let untracked = try ProcessRunner.run(["git", "-c", "core.quotePath=false", "ls-files", "--others", "--exclude-standard", "--", "*.swift"], in: root)
            var set = Set(diffRes.stdout.split(whereSeparator: \.isNewline).map(String.init))
            for line in untracked.stdout.split(whereSeparator: \.isNewline) { set.insert(String(line)) }
            rawList = Array(set).sorted()
        }
        return rawList.filter { !$0.hasPrefix("scripts/defect_journal") }
    }

    private static func scanFile(path: String, content: String, isExplicit: Bool) -> [ScanFinding] {
        let lines = content.components(separatedBy: .newlines)
        let inSources = path.hasPrefix("Sources/") || (isExplicit && !path.contains("Tests/"))
        let inTests = path.hasPrefix("Tests/") || path.contains("/Tests/")
        let hasNVFP4 = content.contains(".nvfp4")
        var findings: [ScanFinding] = []
        for index in lines.indices {
            let trimmed = lines[index].trimmingCharacters(in: .whitespaces)
            let forwardWindow = lines[index ..< min(lines.count, index + 6)].joined(separator: " ")
            let surroundingWindow = lines[max(0, index - 6) ..< min(lines.count, index + 6)].joined(separator: " ")
            if inSources, let finding = scanSourceLine(path: path, lineNo: index + 1, trimmed: trimmed, forwardWindow: forwardWindow, surroundingWindow: surroundingWindow, hasNVFP4: hasNVFP4) {
                findings.append(finding)
            }
            if inTests && trimmed.contains("Task.sleep(") {
                findings.append(ScanFinding(ruleId: "DJ-6", file: path, line: index + 1, message: "Avoid Task.sleep in unit tests; inject Clock or deterministic continuations.", excerpt: trimmed))
            }
        }
        return findings
    }

    private static func scanSourceLine(
        path: String,
        lineNo: Int,
        trimmed: String,
        forwardWindow: String,
        surroundingWindow: String,
        hasNVFP4: Bool
    ) -> ScanFinding? {
        let checks: [(Bool, String, String)] = [
            (
                trimmed.contains("if linear.mode == .affine") && forwardWindow.contains("super.init("),
                "DJ-2",
                "Mode branching in QuantizedLinear init risks dropping bias/globalScale."
            ),
            (
                isBareNVFP4Quantize(path: path, trimmed: trimmed, forwardWindow: forwardWindow, hasNVFP4: hasNVFP4),
                "DJ-1",
                "Bare MLX.quantized alongside .nvfp4 may drop .global_scale or directGlobalScale."
            ),
            (
                isPostInitBiasMutation(path: path, trimmed: trimmed, forwardWindow: forwardWindow),
                "DJ-3",
                "Assigning @ParameterInfo layer.bias after init traps at runtime."
            ),
            (
                trimmed.contains("attributesOfItem(atPath:") && !surroundingWindow.contains("resolvingSymlinksInPath"),
                "DJ-3",
                "Resolve HF symlinks with resolvingSymlinksInPath() before statting shard files."
            ),
            (
                isHardcodedDistScale(path: path, trimmed: trimmed),
                "DJ-4",
                "Do not hardcode scale: 20.0 in distributed CLI builder; forward resolvedLoRAScale."
            ),
            (
                trimmed.contains("l2Normalized().asType(.float32)"),
                "DJ-5",
                "Cast embeddings to .float32 before l2Normalized() to prevent FP16 norm overflow/NaN."
            ),
            (
                trimmed.contains("positionEmbedding.weight."),
                "DJ-1",
                "Do not read positionEmbedding.weight directly; call positionEmbedding(indices) so QuantizedEmbedding dequantizes."
            ),
            (
                trimmed.contains("model.unfreeze()") && !forwardWindow.contains("Quantized"),
                "DJ-1",
                "Re-freeze Quantized modules after model.unfreeze() because QuantizedEmbedding does not override unfreeze()."
            )
        ]
        for (matched, ruleId, message) in checks where matched {
            return ScanFinding(ruleId: ruleId, file: path, line: lineNo, message: message, excerpt: trimmed)
        }
        return nil
    }

    private static func isBareNVFP4Quantize(path: String, trimmed: String, forwardWindow: String, hasNVFP4: Bool) -> Bool {
        guard hasNVFP4, trimmed.contains("MLX.quantized("), !path.hasSuffix("WeightConverter.swift") else { return false }
        return !forwardWindow.contains("globalScale") && !forwardWindow.contains("encodeQuantizedTarget")
    }

    private static func isPostInitBiasMutation(path: String, trimmed: String, forwardWindow: String) -> Bool {
        let relevantFile = path.contains("StaticW4A8") || path.contains("Linear.swift")
        guard relevantFile, trimmed.contains("layer.bias =") else { return false }
        return !forwardWindow.contains("bias:") && !forwardWindow.contains("MLXNN")
    }

    private static func isHardcodedDistScale(path: String, trimmed: String) -> Bool {
        let relevantFile = path.hasPrefix("Sources/BasaltCLI/") || path.contains("Distributed")
        return relevantFile && trimmed.contains(".lora(rank:") && trimmed.contains("scale: 20.0")
    }
}

enum JournalStore {
    static let defaultRelativePath = ".basalt/defect-journal.jsonl"

    static func verifyGitignore(journalPath: String, in root: String) throws -> String {
        let tracked = try ProcessRunner.run(["git", "ls-files", "--error-unmatch", journalPath], in: root)
        if tracked.status == 0 {
            throw CLIError("Refusing: journal path '\(journalPath)' is tracked in git!", exitCode: 2)
        }
        let ignored = try ProcessRunner.run(["git", "check-ignore", "-q", journalPath], in: root)
        if ignored.status != 0 {
            throw CLIError("Refusing: journal path '\(journalPath)' is NOT ignored by .gitignore!", exitCode: 2)
        }
        return resolvedPath(journalPath, in: root)
    }

    static func appendEntry(_ entry: JournalEntry, to journalPath: String, allowUnignored: Bool, in root: String) throws -> String {
        let fullPath = allowUnignored ? resolvedPath(journalPath, in: root) : try verifyGitignore(journalPath: journalPath, in: root)
        let url = URL(fileURLWithPath: fullPath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let lineData = try encoder.encode(entry)
        var line = String(decoding: lineData, as: UTF8.self) + "\n"
        if FileManager.default.fileExists(atPath: fullPath), let handle = FileHandle(forWritingAtPath: fullPath) {
            try handle.seekToEnd()
            try handle.write(contentsOf: Data(line.utf8))
            try handle.close()
        } else {
            if !line.hasSuffix("\n") { line += "\n" }
            try line.write(to: url, atomically: true, encoding: .utf8)
        }
        return fullPath
    }

    static func loadEntries(from journalPath: String, stage: String?, ruleId: String?, in root: String) throws -> [JournalEntry] {
        let fullPath = resolvedPath(journalPath, in: root)
        guard FileManager.default.fileExists(atPath: fullPath) else { return [] }
        let raw = try String(contentsOfFile: fullPath, encoding: .utf8)
        let decoder = JSONDecoder()
        let parsed = try raw.split(whereSeparator: \.isNewline).map { try decoder.decode(JournalEntry.self, from: Data($0.utf8)) }
        return parsed.filter { entry in
            (stage == nil || entry.stage == stage) && (ruleId == nil || entry.ruleId.caseInsensitiveCompare(ruleId ?? "") == .orderedSame)
        }
    }

    static func currentCommitAndJJChange(in root: String) -> (commit: String?, jjChange: String?) {
        let head = (try? ProcessRunner.run(["git", "rev-parse", "--short=12", "HEAD"], in: root))
        let sha = head.flatMap { $0.status == 0 ? $0.stdout.trimmingCharacters(in: .whitespacesAndNewlines) : nil }
        let jjCheck = FileManager.default.fileExists(atPath: URL(fileURLWithPath: root).appendingPathComponent(".jj").path)
        guard jjCheck, let jjOut = try? ProcessRunner.run(["jj", "log", "-r", "@", "--no-graph", "-T", "change_id.short()"], in: root), jjOut.status == 0 else {
            return (sha, nil)
        }
        return (sha, jjOut.stdout.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    static func resolvedPath(_ path: String, in root: String) -> String {
        path.hasPrefix("/") ? path : URL(fileURLWithPath: root).appendingPathComponent(path).path
    }
}

struct ParsedArgs {
    var options: [String: String] = [:]
    var flags: Set<String> = []
    var multi: [String: [String]] = [:]

    func required(_ key: String) throws -> String {
        guard let value = options[key], !value.isEmpty else { throw CLIError("Missing required option --\(key)") }
        return value
    }

    static func parse(_ args: [String], multiKeys: Set<String> = ["files"]) throws -> ParsedArgs {
        var result = ParsedArgs()
        var index = 0
        while index < args.count {
            let token = args[index]
            guard token.hasPrefix("--") else { throw CLIError("Unexpected positional argument '\(token)'") }
            let key = String(token.dropFirst(2))
            if ["json", "allow-unignored"].contains(key) {
                result.flags.insert(key)
                index += 1
                continue
            }
            if multiKeys.contains(key) && args.count > index + 1 && key == "files" && (args.first == nil || true) {
                var values: [String] = []
                index += 1
                while index < args.count && !args[index].hasPrefix("--") {
                    values.append(args[index])
                    index += 1
                }
                guard !values.isEmpty else { throw CLIError("Missing value for --\(key)") }
                result.multi[key, default: []].append(contentsOf: values)
                result.options[key] = values.joined(separator: ",")
                continue
            }
            guard index + 1 < args.count else { throw CLIError("Missing value for --\(key)") }
            result.options[key] = args[index + 1]
            index += 2
        }
        return result
    }
}

enum ProtocolCLI {
    static func run(_ argv: [String]) throws -> Int32 {
        let args = Array(argv.dropFirst())
        guard let subcommand = args.first else {
            printUsage()
            return 0
        }
        let rest = Array(args.dropFirst())
        let root = FileManager.default.currentDirectoryPath
        switch subcommand {
        case "checklist": return try handleChecklist(rest)
        case "rules": return try handleRules(rest)
        case "scan": return try handleScan(rest, root: root)
        case "record": return try handleRecord(rest, root: root)
        case "report": return try handleReport(rest, root: root)
        case "verify-gitignore": return try handleVerifyGitignore(rest, root: root)
        case "--help", "-h", "help":
            printUsage()
            return 0
        default: throw CLIError("Unknown subcommand '\(subcommand)'")
        }
    }

    private static func handleChecklist(_ args: [String]) throws -> Int32 {
        let parsed = try ParsedArgs.parse(args, multiKeys: [])
        let stage = parsed.options["stage"] ?? "all"
        let items = try ChecklistsCatalog.forStage(stage)
        if parsed.flags.contains("json") {
            try printJSON(items)
        } else {
            for item in items {
                print("[\(item.stage)] \(item.id) (\(item.ruleId)): \(item.prompt)\n  check: \(item.command)")
            }
        }
        return 0
    }

    private static func handleRules(_ args: [String]) throws -> Int32 {
        let parsed = try ParsedArgs.parse(args, multiKeys: [])
        let rules = try RulesCatalog.matching(id: parsed.options["id"])
        if parsed.flags.contains("json") {
            try printJSON(rules)
        } else {
            for rule in rules {
                print("\(rule.id): \(rule.title)\n  prevention: \(rule.prevention)\n  avoid: \(rule.badPattern)\n  do: \(rule.goodPattern)")
            }
        }
        return 0
    }

    private static func handleScan(_ args: [String], root: String) throws -> Int32 {
        let parsed = try ParsedArgs.parse(args)
        let vcsRaw = parsed.options["vcs"] ?? "auto"
        guard let vcs = ScanVCS(rawValue: vcsRaw) else { throw CLIError("Unknown --vcs '\(vcsRaw)'") }
        let findings = try JournalScanner.runScan(vcs: vcs, base: parsed.options["base"], explicitFiles: parsed.multi["files"] ?? [], in: root)
        if parsed.flags.contains("json") {
            try printJSON(findings)
        } else if findings.isEmpty {
            print("No defect-journal anti-patterns found.")
        } else {
            for finding in findings {
                print("\(finding.ruleId) \(finding.file):\(finding.line) - \(finding.message)\n  \(finding.excerpt)")
            }
        }
        return findings.isEmpty ? 0 : 1
    }

    private static func handleRecord(_ args: [String], root: String) throws -> Int32 {
        let parsed = try ParsedArgs.parse(args)
        let stageRaw = try parsed.required("stage")
        guard let stage = JournalStage(rawValue: stageRaw) else { throw CLIError("Invalid --stage '\(stageRaw)'") }
        let ruleId = try parsed.required("rule").uppercased()
        _ = try RulesCatalog.matching(id: ruleId)
        let sevRaw = try parsed.required("severity").lowercased()
        guard let severity = DefectSeverity(rawValue: sevRaw) else { throw CLIError("Invalid --severity '\(sevRaw)'") }
        let vcsInfo = JournalStore.currentCommitAndJJChange(in: root)
        let filesList = (try parsed.required("files")).split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        let entry = JournalEntry(
            timestamp: ISO8601DateFormatter().string(from: Date()),
            stage: stage.rawValue,
            ruleId: ruleId,
            severity: severity.rawValue,
            title: try parsed.required("title"),
            files: filesList,
            problem: try parsed.required("problem"),
            fix: try parsed.required("fix"),
            rootCause: try parsed.required("root-cause"),
            prevention: try parsed.required("prevention"),
            commit: parsed.options["commit"] ?? vcsInfo.commit,
            jjChangeId: vcsInfo.jjChange
        )
        let journalPath = parsed.options["journal"] ?? JournalStore.defaultRelativePath
        let fullPath = try JournalStore.appendEntry(entry, to: journalPath, allowUnignored: parsed.flags.contains("allow-unignored"), in: root)
        print("Recorded \(ruleId) entry to gitignored journal \(fullPath)")
        return 0
    }

    private static func handleReport(_ args: [String], root: String) throws -> Int32 {
        let parsed = try ParsedArgs.parse(args, multiKeys: [])
        let journalPath = parsed.options["journal"] ?? JournalStore.defaultRelativePath
        let entries = try JournalStore.loadEntries(from: journalPath, stage: parsed.options["stage"], ruleId: parsed.options["rule"], in: root)
        let format = parsed.options["format"] ?? "markdown"
        if format == "json" {
            try printJSON(entries)
            return 0
        }
        print("| # | Stage / Rule | Title & Files | Problem | Fix | Root Cause | Prevention |")
        print("|---|---|---|---|---|---|---|")
        for (idx, entry) in entries.enumerated() {
            let filesText = entry.files.joined(separator: ", ")
            let row = [
                "\(idx + 1)",
                "\(entry.stage) / \(entry.ruleId) (\(entry.severity))",
                "\(entry.title) [\(filesText)]",
                entry.problem,
                entry.fix,
                entry.rootCause,
                entry.prevention
            ].map { $0.replacingOccurrences(of: "|", with: "\\|") }
            print("| " + row.joined(separator: " | ") + " |")
        }
        return 0
    }

    private static func handleVerifyGitignore(_ args: [String], root: String) throws -> Int32 {
        let parsed = try ParsedArgs.parse(args, multiKeys: [])
        let journalPath = parsed.options["journal"] ?? JournalStore.defaultRelativePath
        let fullPath = try JournalStore.verifyGitignore(journalPath: journalPath, in: root)
        print("OK: '\(journalPath)' is gitignored and untracked (\(fullPath)).")
        return 0
    }

    private static func printJSON<T: Encodable>(_ value: T) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(value)
        print(String(decoding: data, as: UTF8.self))
    }

    private static func printUsage() {
        print("Usage: defect_journal.swift <checklist|rules|scan|record|report|verify-gitignore> [options]")
    }
}

do {
    exit(try ProtocolCLI.run(CommandLine.arguments))
} catch let error as CLIError {
    FileHandle.standardError.write(Data("Error: \(error.message)\n".utf8))
    exit(error.exitCode)
} catch {
    FileHandle.standardError.write(Data("Error: \(error)\n".utf8))
    exit(1)
}
