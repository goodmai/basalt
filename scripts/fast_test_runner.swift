#!/usr/bin/env swift
import Foundation

struct RunnerConfig {
    var scratchPath: String?, mlxShards = 4, cpuWidth = 0, enableCoverage = false
    var filterPattern: String?, skipPattern: String?, xunitOutput: String?
    var timingsIn: String?, timingsOut: String?, dryRun = false, selfTest = false
}
struct SuiteRecord: Codable, Equatable { let key: String; let isMLX: Bool; let weight: Double }
struct ShardPlan: Codable, Equatable { let id: String; let isCPU: Bool; let suites: [String]; let totalWeight: Double }
struct ShardResult { let plan: ShardPlan; let exitCode: Int32; let elapsedSeconds: Double; let logPath: String; let xunitPath: String? }
struct RunnerError: Error, LocalizedError { let message: String; var errorDescription: String? { message } }

enum CLIParser {
    static func parse(_ args: [String]) throws -> RunnerConfig {
        var config = RunnerConfig()
        var idx = 0
        while idx < args.count {
            let arg = args[idx]
            switch arg {
            case "--enable-code-coverage": config.enableCoverage = true; idx += 1
            case "--dry-run": config.dryRun = true; idx += 1
            case "--self-test": config.selfTest = true; idx += 1
            case "--scratch-path": config.scratchPath = try value(args, &idx, arg)
            case "--filter": config.filterPattern = try value(args, &idx, arg)
            case "--skip": config.skipPattern = try value(args, &idx, arg)
            case "--xunit-output": config.xunitOutput = try value(args, &idx, arg)
            case "--timings-in": config.timingsIn = try value(args, &idx, arg)
            case "--timings-out": config.timingsOut = try value(args, &idx, arg)
            case "--mlx-shards":
                let raw = try value(args, &idx, arg)
                guard let n = Int(raw), n >= 1 else { throw RunnerError(message: "Invalid --mlx-shards: \(raw)") }
                config.mlxShards = min(n, 6)
            case "--cpu-width":
                let raw = try value(args, &idx, arg)
                guard let n = Int(raw), n >= 0 else { throw RunnerError(message: "Invalid --cpu-width: \(raw)") }
                config.cpuWidth = n
            default:
                throw RunnerError(message: "Unknown argument: \(arg)")
            }
        }
        return config
    }

    private static func value(_ args: [String], _ idx: inout Int, _ flag: String) throws -> String {
        guard idx + 1 < args.count else { throw RunnerError(message: "Missing value for \(flag)") }
        let val = args[idx + 1]
        idx += 2
        return val
    }
}

enum EnvironmentBuilder {
    private static let allowedKeys: Set<String> = [
        "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE",
        "TERM", "DEVELOPER_DIR", "SDKROOT", "TOOLCHAINS", "CLANG_MODULE_CACHE_PATH",
        "SWIFT_MODULE_CACHE_PATH", "XDG_CACHE_HOME", "HF_HOME", "HUGGINGFACE_HUB_CACHE",
    ]

    static func scrubbed(extra: [String: String]) -> [String: String] {
        var env: [String: String] = [:]
        let parent = ProcessInfo.processInfo.environment
        for key in allowedKeys {
            if let val = parent[key] { env[key] = val }
        }
        if env["PATH"] == nil { env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin" }
        for (k, v) in extra { env[k] = v }
        return env
    }
}

enum ShellExec {
    static func runToLog(
        arguments: [String],
        cwd: String,
        env: [String: String],
        logPath: String
    ) throws -> Int32 {
        FileManager.default.createFile(atPath: logPath, contents: nil)
        guard let handle = FileHandle(forWritingAtPath: logPath) else {
            throw RunnerError(message: "Cannot open log file: \(logPath)")
        }
        defer { try? handle.close() }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = arguments
        process.currentDirectoryURL = URL(fileURLWithPath: cwd)
        process.environment = env
        process.standardOutput = handle
        process.standardError = handle
        process.standardInput = FileHandle.nullDevice
        try process.run()
        process.waitUntilExit()
        return process.terminationStatus
    }

    static func tail(path: String, maxLines: Int = 40) -> String {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else { return "" }
        let lines = String(decoding: data, as: UTF8.self).split(separator: "\n", omittingEmptySubsequences: false)
        return lines.suffix(maxLines).joined(separator: "\n")
    }
}

enum SuiteClassifier {
    private static let heavyWeights: [String: Double] = [
        "FeatureMatrixTests": 1200,
        "PromptLookupDecodingTests": 900,
        "SpeculativeWidthParityTests": 850,
        "RingAttentionWiringTests": 700,
        "TinyModelFixtureTests": 650,
        "ModelOptConverterWiringTests": 500,
        "ChessDeepSearchTests": 450,
        "PromptCacheDiskTests": 350,
        "HybridPrefixSnapshotTests": 300,
        "IQMetalKernelsTests": 300,
        "UniversalConverterTests": 280,
    ]

    private static let mlxMarkers = [
        "import MLX", "import MLXNN", "import MLXLMCommon", "import MLXLLM", "import MLXVLM",
        "import BasaltInference", "TinyModel.", "MLXInferenceEngine", "ModelContainer",
    ]

    private static let typeDeclRx = #/(?m)^(?:\s*)(?:public|internal|private|fileprivate|package)?\s*(?:final\s+)?(?:struct|class|actor|enum)\s+([A-Za-z_][A-Za-z0-9_]*)/#

    static func scanMLXSuiteNames(testsRoot: URL) -> Set<String> {
        guard let enumerator = FileManager.default.enumerator(at: testsRoot, includingPropertiesForKeys: [.isRegularFileKey]) else { return [] }
        var mlxSuites: Set<String> = []
        for case let fileURL as URL in enumerator where fileURL.pathExtension == "swift" {
            guard let text = try? String(contentsOf: fileURL, encoding: .utf8), mlxMarkers.contains(where: { text.contains($0) }) else { continue }
            for match in text.matches(of: typeDeclRx) { mlxSuites.insert(String(match.output.1)) }
        }
        return mlxSuites
    }

    static func isMLXSuite(key: String, mlxNames: Set<String>, knownCPUNames: Set<String>) -> Bool {
        let shortName = suiteShortName(key)
        if mlxNames.contains(shortName) { return true }
        if knownCPUNames.contains(shortName) { return false }
        return true
    }

    static func suiteShortName(_ key: String) -> String {
        let parts = key.split(separator: ".", maxSplits: 1)
        return parts.count == 2 ? String(parts[1]) : key
    }

    static func scanCPUSuiteNames(testsRoot: URL, excluding mlxNames: Set<String>) -> Set<String> {
        guard let enumerator = FileManager.default.enumerator(at: testsRoot, includingPropertiesForKeys: [.isRegularFileKey]) else { return [] }
        var cpuSuites: Set<String> = []
        for case let fileURL as URL in enumerator where fileURL.pathExtension == "swift" {
            guard let text = try? String(contentsOf: fileURL, encoding: .utf8), !mlxMarkers.contains(where: { text.contains($0) }) else { continue }
            for match in text.matches(of: typeDeclRx) {
                let name = String(match.output.1)
                if !mlxNames.contains(name) { cpuSuites.insert(name) }
            }
        }
        return cpuSuites
    }

    static func weight(for key: String, overrides: [String: Double]) -> Double {
        if let val = overrides[key], val > 0 { return val }
        let short = suiteShortName(key)
        if let val = overrides[short], val > 0 { return val }
        return heavyWeights[short] ?? 1.0
    }
}

enum ShardPlanner {
    static func extractSuites(
        fromSpecifiers lines: [String],
        filter: String?,
        skip: String?
    ) throws -> [String] {
        let filterRx = try filter.map { try NSRegularExpression(pattern: $0) }
        let skipRx = try skip.map { try NSRegularExpression(pattern: $0) }
        var seen: Set<String> = []
        for raw in lines {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, trimmed.contains(".") else { continue }
            if let rx = filterRx, !matches(rx, trimmed) { continue }
            if let rx = skipRx, matches(rx, trimmed) { continue }
            if let topKey = topLevelSuiteKey(from: trimmed) {
                seen.insert(topKey)
            }
        }
        return seen.sorted()
    }

    static func topLevelSuiteKey(from specifier: String) -> String? {
        let beforeSlash = specifier.split(separator: "/", maxSplits: 1).first.map(String.init) ?? specifier
        let parts = beforeSlash.split(separator: ".")
        guard parts.count >= 2 else { return nil }
        return "\(parts[0]).\(parts[1])"
    }

    static func buildPlans(
        suites: [String],
        mlxNames: Set<String>,
        cpuNames: Set<String>,
        mlxShardCount: Int,
        weightOverrides: [String: Double]
    ) -> [ShardPlan] {
        let records = suites.map { key in
            SuiteRecord(
                key: key,
                isMLX: SuiteClassifier.isMLXSuite(key: key, mlxNames: mlxNames, knownCPUNames: cpuNames),
                weight: SuiteClassifier.weight(for: key, overrides: weightOverrides)
            )
        }
        let cpuSuites = records.filter { !$0.isMLX }.map(\.key).sorted()
        let mlxRecords = records.filter(\.isMLX).sorted { lhs, rhs in
            if lhs.weight != rhs.weight { return lhs.weight > rhs.weight }
            return lhs.key < rhs.key
        }
        var plans: [ShardPlan] = []
        if !cpuSuites.isEmpty {
            let weight = records.filter { !$0.isMLX }.reduce(0.0) { $0 + $1.weight }
            plans.append(ShardPlan(id: "cpu", isCPU: true, suites: cpuSuites, totalWeight: weight))
        }
        let bucketCount = max(1, min(mlxShardCount, max(1, mlxRecords.count)))
        if !mlxRecords.isEmpty {
            var buckets: [[String]] = Array(repeating: [], count: bucketCount)
            var loads: [Double] = Array(repeating: 0.0, count: bucketCount)
            for rec in mlxRecords {
                let target = loads.indices.min { loads[$0] < loads[$1] } ?? 0
                buckets[target].append(rec.key)
                loads[target] += rec.weight
            }
            for idx in buckets.indices where !buckets[idx].isEmpty {
                plans.append(ShardPlan(
                    id: "mlx-\(idx + 1)", isCPU: false,
                    suites: buckets[idx].sorted(), totalWeight: loads[idx]
                ))
            }
        }
        return plans
    }

    static func filterRegexChunks(for suites: [String], maxBytes: Int = 60_000) -> [String] {
        guard !suites.isEmpty else { return [] }
        var chunks: [String] = []
        var current: [String] = []
        var size = 8
        for suite in suites {
            let escaped = NSRegularExpression.escapedPattern(for: suite)
            if !current.isEmpty && size + escaped.utf8.count + 1 > maxBytes {
                chunks.append("^(" + current.joined(separator: "|") + ")(/|$)")
                current = []
                size = 8
            }
            current.append(escaped)
            size += escaped.utf8.count + 1
        }
        if !current.isEmpty {
            chunks.append("^(" + current.joined(separator: "|") + ")(/|$)")
        }
        return chunks
    }

    private static func matches(_ rx: NSRegularExpression, _ text: String) -> Bool {
        let range = NSRange(text.startIndex ..< text.endIndex, in: text)
        return rx.firstMatch(in: text, range: range) != nil
    }
}

enum XUnitMerger {
    static func merge(paths: [String], into outputPath: String) throws {
        let outDoc = XMLDocument()
        outDoc.version = "1.0"
        outDoc.characterEncoding = "UTF-8"
        let root = XMLElement(name: "testsuites")
        let suite = XMLElement(name: "testsuite")
        if let a = XMLNode.attribute(withName: "name", stringValue: "ShardedResults") as? XMLNode { suite.addAttribute(a) }
        var totalTests = 0, totalFailures = 0
        for path in paths {
            for candidate in [path, companionPath(path)] where FileManager.default.fileExists(atPath: candidate) {
                guard let data = try? Data(contentsOf: URL(fileURLWithPath: candidate)), !data.isEmpty,
                      let doc = try? XMLDocument(data: data, options: []),
                      let nodes = try? doc.nodes(forXPath: "//testcase") else { continue }
                for case let tc as XMLElement in nodes {
                    totalTests += 1
                    if ((try? tc.nodes(forXPath: "failure | error"))?.isEmpty == false) { totalFailures += 1 }
                    if let copied = tc.copy() as? XMLNode { suite.addChild(copied) }
                }
            }
        }
        if let a = XMLNode.attribute(withName: "tests", stringValue: "\(totalTests)") as? XMLNode { suite.addAttribute(a) }
        if let a = XMLNode.attribute(withName: "failures", stringValue: "\(totalFailures)") as? XMLNode { suite.addAttribute(a) }
        root.addChild(suite)
        outDoc.setRootElement(root)
        try outDoc.xmlData(options: [.nodePrettyPrint]).write(to: URL(fileURLWithPath: outputPath))
    }

    static func companionPath(_ path: String) -> String {
        if path.hasSuffix(".xml") { return String(path.dropLast(4)) + "-swift-testing.xml" }
        return path + "-swift-testing.xml"
    }
}

enum CoverageMerger {
    static func merge(codecovJSONPath: String, workDir: String, cwd: String) throws {
        let codecovURL = URL(fileURLWithPath: codecovJSONPath)
        let codecovDir = codecovURL.deletingLastPathComponent()
        let items = (try? FileManager.default.contentsOfDirectory(at: codecovDir, includingPropertiesForKeys: nil)) ?? []
        let profraws = items.filter { $0.pathExtension == "profraw" }.sorted { $0.path < $1.path }
        let productsDir = codecovDir.deletingLastPathComponent()
        let binaries = testBinaries(in: productsDir)
        guard !profraws.isEmpty, let first = binaries.first else {
            throw RunnerError(message: "Coverage merge missing profraws (\(profraws.count)) or binaries (\(binaries.count))")
        }
        let profdata = codecovDir.appendingPathComponent("default.profdata")
        let mergeLog = URL(fileURLWithPath: workDir).appendingPathComponent("profdata.log").path
        let env = EnvironmentBuilder.scrubbed(extra: [:])
        let mergeArgs = ["xcrun", "llvm-profdata", "merge", "-sparse"] + profraws.map(\.path) + ["-o", profdata.path]
        let mergeRC = try ShellExec.runToLog(arguments: mergeArgs, cwd: cwd, env: env, logPath: mergeLog)
        guard mergeRC == 0 else {
            throw RunnerError(message: "llvm-profdata merge failed:\n\(ShellExec.tail(path: mergeLog))")
        }
        var exportArgs = [
            "xcrun", "llvm-cov", "export", "--skip-expansions", "--ignore-filename-regex=/.build/",
            "-instr-profile=\(profdata.path)", first.path,
        ]
        for extra in binaries.dropFirst() { exportArgs += ["-object", extra.path] }
        let exportRC = try ShellExec.runToLog(arguments: exportArgs, cwd: cwd, env: env, logPath: codecovURL.path)
        guard exportRC == 0 else {
            try? FileManager.default.removeItem(at: codecovURL)
            throw RunnerError(message: "llvm-cov export failed (exit \(exportRC))")
        }
    }

    private static func testBinaries(in productsDir: URL) -> [URL] {
        let fm = FileManager.default
        let items = (try? fm.contentsOfDirectory(at: productsDir, includingPropertiesForKeys: nil)) ?? []
        return items.filter { $0.pathExtension == "xctest" }.sorted { $0.path < $1.path }.compactMap { bundle in
            let name = bundle.deletingPathExtension().lastPathComponent
            let candidate = bundle.appendingPathComponent("Contents/MacOS/\(name)")
            return fm.isExecutableFile(atPath: candidate.path) ? candidate : nil
        }
    }
}

enum ShardExecutor {
    static func runAll(
        plans: [ShardPlan],
        config: RunnerConfig,
        cwd: String,
        workDir: String,
        codecovDir: String?
    ) async -> [ShardResult] {
        await withTaskGroup(of: ShardResult.self) { group in
            for plan in plans {
                group.addTask {
                    await runOne(plan: plan, config: config, cwd: cwd, workDir: workDir, codecovDir: codecovDir)
                }
            }
            var collected: [ShardResult] = []
            for await res in group { collected.append(res) }
            return collected.sorted { $0.plan.id < $1.plan.id }
        }
    }

    private static func waitExit(
        arguments: [String],
        cwd: String,
        env: [String: String],
        logPath: String
    ) async throws -> Int32 {
        FileManager.default.createFile(atPath: logPath, contents: nil)
        guard let handle = FileHandle(forWritingAtPath: logPath) else {
            throw RunnerError(message: "Cannot open log file: \(logPath)")
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = arguments
        process.currentDirectoryURL = URL(fileURLWithPath: cwd)
        process.environment = env
        process.standardOutput = handle
        process.standardError = handle
        process.standardInput = FileHandle.nullDevice
        let status = try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Int32, any Error>) in
            process.terminationHandler = { finished in
                cont.resume(returning: finished.terminationStatus)
            }
            do {
                try process.run()
            } catch {
                process.terminationHandler = nil
                cont.resume(throwing: error)
            }
        }
        try? handle.close()
        return status
    }

    private static func runOne(
        plan: ShardPlan,
        config: RunnerConfig,
        cwd: String,
        workDir: String,
        codecovDir: String?
    ) async -> ShardResult {
        let start = Date()
        let fm = FileManager.default
        let tmpDir = URL(fileURLWithPath: workDir).appendingPathComponent("tmp-\(plan.id)").path
        let logPath = URL(fileURLWithPath: workDir).appendingPathComponent("shard-\(plan.id).log").path
        try? fm.createDirectory(atPath: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(atPath: tmpDir) }
        let chunks = ShardPlanner.filterRegexChunks(for: plan.suites)
        var extra: [String: String] = ["TMPDIR": tmpDir]
        if plan.isCPU {
            if config.cpuWidth > 0 { extra["SWT_EXPERIMENTAL_MAXIMUM_PARALLELIZATION_WIDTH"] = "\(config.cpuWidth)" }
        } else {
            extra["SWT_EXPERIMENTAL_MAXIMUM_PARALLELIZATION_WIDTH"] = "4"
        }
        var lastXUnit: String?
        var rc: Int32 = 0
        for (cIdx, regex) in chunks.enumerated() {
            if let codecovDir {
                extra["LLVM_PROFILE_FILE"] = URL(fileURLWithPath: codecovDir)
                    .appendingPathComponent("shard-\(plan.id)-\(cIdx)-%p.profraw").path
            }
            var args = ["swift", "test", "--skip-build", "--parallel"]
            if let sp = config.scratchPath { args += ["--scratch-path", sp] }
            if config.enableCoverage { args.append("--enable-code-coverage") }
            if config.xunitOutput != nil {
                let xp = URL(fileURLWithPath: workDir).appendingPathComponent("xunit-\(plan.id)-\(cIdx).xml").path
                args += ["--xunit-output", xp]
                lastXUnit = xp
            }
            args += ["--filter", regex]
            let env = EnvironmentBuilder.scrubbed(extra: extra)
            do {
                let code = try await waitExit(arguments: args, cwd: cwd, env: env, logPath: logPath)
                if code != 0 { rc = code; break }
            } catch {
                try? "Shard \(plan.id) error: \(error)\n".write(toFile: logPath, atomically: true, encoding: .utf8)
                rc = 1
                break
            }
        }
        return ShardResult(
            plan: plan, exitCode: rc,
            elapsedSeconds: Date().timeIntervalSince(start),
            logPath: logPath, xunitPath: lastXUnit
        )
    }
}

enum FastTestRunnerApp {
    static func run(_ argv: [String]) async throws -> Int32 {
        let config = try CLIParser.parse(Array(argv.dropFirst()))
        let cwd = FileManager.default.currentDirectoryPath
        if config.selfTest { return try runSelfTest(argv[0], cwd: cwd) }
        let workDir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-fast-tests-\(UUID().uuidString)").path
        try FileManager.default.createDirectory(atPath: workDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: workDir) }
        let env = EnvironmentBuilder.scrubbed(extra: [:])
        let suites = try buildAndListSuites(config: config, cwd: cwd, env: env, workDir: workDir)
        guard let suites else { return 1 }
        let testsRoot = URL(fileURLWithPath: cwd).appendingPathComponent("Tests")
        let mlxNames = SuiteClassifier.scanMLXSuiteNames(testsRoot: testsRoot)
        let cpuNames = SuiteClassifier.scanCPUSuiteNames(testsRoot: testsRoot, excluding: mlxNames)
        let plans = ShardPlanner.buildPlans(
            suites: suites, mlxNames: mlxNames, cpuNames: cpuNames,
            mlxShardCount: config.mlxShards, weightOverrides: loadTimings(path: config.timingsIn)
        )
        printPlan(plans, totalSuites: suites.count)
        if config.dryRun { return 0 }
        let codecovInfo = try prepareCoverage(config: config, cwd: cwd, env: env, workDir: workDir)
        let wallStart = Date()
        let results = await ShardExecutor.runAll(plans: plans, config: config, cwd: cwd, workDir: workDir, codecovDir: codecovInfo?.dir)
        printSummary(results, wallSeconds: Date().timeIntervalSince(wallStart))
        try finalizeOutputs(results: results, config: config, codecovInfo: codecovInfo, workDir: workDir, cwd: cwd)
        return results.contains { $0.exitCode != 0 } ? 1 : 0
    }

    private static func runSelfTest(_ selfPath: String, cwd: String) throws -> Int32 {
        let script = URL(fileURLWithPath: selfPath).deletingLastPathComponent().appendingPathComponent("fast_test_runner_test.swift").path
        let log = FileManager.default.temporaryDirectory.appendingPathComponent("ftr-selftest-\(UUID().uuidString).log").path
        defer { try? FileManager.default.removeItem(atPath: log) }
        let rc = try ShellExec.runToLog(arguments: ["swift", script], cwd: cwd, env: EnvironmentBuilder.scrubbed(extra: [:]), logPath: log)
        print(ShellExec.tail(path: log, maxLines: 200))
        return rc
    }

    private static func buildAndListSuites(config: RunnerConfig, cwd: String, env: [String: String], workDir: String) throws -> [String]? {
        if !config.dryRun {
            var buildArgs = ["swift", "build", "--build-tests", "-Xswiftc", "-warnings-as-errors"]
            if let sp = config.scratchPath { buildArgs += ["--scratch-path", sp] }
            if config.enableCoverage { buildArgs.append("--enable-code-coverage") }
            let buildLog = URL(fileURLWithPath: workDir).appendingPathComponent("build.log").path
            let rc = try ShellExec.runToLog(arguments: buildArgs, cwd: cwd, env: env, logPath: buildLog)
            if rc != 0 {
                FileHandle.standardError.write(Data("Build failed (exit \(rc)):\n\(ShellExec.tail(path: buildLog, maxLines: 60))\n".utf8))
                return nil
            }
        }
        var listArgs = ["swift", "test", "--skip-build", "list"]
        if let sp = config.scratchPath { listArgs += ["--scratch-path", sp] }
        let listLog = URL(fileURLWithPath: workDir).appendingPathComponent("list.log").path
        let rc = try ShellExec.runToLog(arguments: listArgs, cwd: cwd, env: env, logPath: listLog)
        if rc != 0 {
            FileHandle.standardError.write(Data("swift test list failed:\n\(ShellExec.tail(path: listLog, maxLines: 40))\n".utf8))
            return nil
        }
        let specifiers = (try String(contentsOfFile: listLog, encoding: .utf8)).components(separatedBy: .newlines)
        return try ShardPlanner.extractSuites(fromSpecifiers: specifiers, filter: config.filterPattern, skip: config.skipPattern)
    }

    private static func finalizeOutputs(
        results: [ShardResult], config: RunnerConfig, codecovInfo: (jsonPath: String, dir: String)?, workDir: String, cwd: String
    ) throws {
        if let xout = config.xunitOutput { try XUnitMerger.merge(paths: results.compactMap(\.xunitPath), into: xout) }
        if let info = codecovInfo {
            try CoverageMerger.merge(codecovJSONPath: info.jsonPath, workDir: workDir, cwd: cwd)
            print("Merged coverage JSON: \(info.jsonPath)")
        }
        if let tout = config.timingsOut {
            let map = Dictionary(uniqueKeysWithValues: results.map { ($0.plan.id, $0.elapsedSeconds) })
            try JSONEncoder().encode(map).write(to: URL(fileURLWithPath: tout))
        }
    }

    private static func loadTimings(path: String?) -> [String: Double] {
        guard let path, let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
              let dict = try? JSONDecoder().decode([String: Double].self, from: data) else { return [:] }
        return dict
    }

    private static func prepareCoverage(config: RunnerConfig, cwd: String, env: [String: String], workDir: String) throws -> (jsonPath: String, dir: String)? {
        guard config.enableCoverage else { return nil }
        var args = ["swift", "test", "--skip-build", "--show-codecov-path"]
        if let sp = config.scratchPath { args += ["--scratch-path", sp] }
        let log = URL(fileURLWithPath: workDir).appendingPathComponent("codecov-path.log").path
        let rc = try ShellExec.runToLog(arguments: args, cwd: cwd, env: env, logPath: log)
        guard rc == 0 else { throw RunnerError(message: "Failed to resolve --show-codecov-path") }
        let jsonPath = (try String(contentsOfFile: log, encoding: .utf8)).trimmingCharacters(in: .whitespacesAndNewlines)
        let dir = URL(fileURLWithPath: jsonPath).deletingLastPathComponent().path
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        if let old = try? FileManager.default.contentsOfDirectory(atPath: dir) {
            for f in old where f.hasSuffix(".profraw") {
                try? FileManager.default.removeItem(atPath: URL(fileURLWithPath: dir).appendingPathComponent(f).path)
            }
        }
        return (jsonPath, dir)
    }

    private static func printPlan(_ plans: [ShardPlan], totalSuites: Int) {
        print("Shard plan: \(plans.count) shard(s), \(totalSuites) top-level suite(s)")
        for plan in plans {
            print("  [\(plan.id)] suites=\(plan.suites.count) est_weight=\(Int(plan.totalWeight)) sample=\(plan.suites.prefix(3).joined(separator: ","))")
        }
    }

    private static func printSummary(_ results: [ShardResult], wallSeconds: Double) {
        print(String(format: "\nSharded run completed in %.1fs wall:", wallSeconds))
        for res in results {
            let status = res.exitCode == 0 ? "PASS" : "FAIL(\(res.exitCode))"
            let padded = res.plan.id.padding(toLength: 6, withPad: " ", startingAt: 0)
            print(String(format: "  [%@] %@ in %.1fs (%d suites)", padded, status, res.elapsedSeconds, res.plan.suites.count))
            if res.exitCode != 0 {
                print("--- Tail of \(res.plan.id) ---\n\(ShellExec.tail(path: res.logPath, maxLines: 50))")
            }
        }
    }
}

do {
    exit(try await FastTestRunnerApp.run(CommandLine.arguments))
} catch {
    FileHandle.standardError.write(Data("Error: \(error.localizedDescription)\n".utf8))
    exit(1)
}
