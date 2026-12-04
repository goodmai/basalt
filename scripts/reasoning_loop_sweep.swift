#!/usr/bin/env swift
import Foundation
import Synchronization

let usage = """
    Usage:
      caffeinate -dims ./scripts/reasoning_loop_sweep.swift --model <repo> [--binary path] [--port N]
        [--thresholds off,0.25,0.30,0.40] [--limit N] [--max-tokens N] [--thinking-budget N]
        [--temperature T] [--seed N] [--serve-arg ARG]... [--label text] [--log path] [--out dir]

    Measures #923 (--experimental-reasoning-loop-threshold) across a fixed checkable math + code
    prompt set on `basalt serve`, logging per-variant thinking tokens, n-gram loop rate,
    truncations, prompt-cache hits, wall time, and pass count to JSON and Markdown.
    """

struct SweepOptions {
    var model = ""
    var binary = ""
    var port = 8091
    var thresholds = ["off", "0.25", "0.30", "0.40"]
    var limit = 20
    var maxTokens = 4096
    var thinkingBudget = 8192
    var temperature = 0.0
    var seed = 1
    var serveArgs: [String] = []
    var label = "loop-sweep"
    var log: String?
    var out: String?
}

func parseOptions(_ arguments: [String]) -> SweepOptions? {
    var options = SweepOptions()
    var rest = arguments[...]
    while let flag = rest.popFirst() {
        if flag == "-h" || flag == "--help" { return nil }
        guard let value = rest.popFirst() else { return nil }
        switch flag {
        case "--model": options.model = value
        case "--binary": options.binary = value
        case "--port": guard let p = Int(value), (1 ... 65535).contains(p) else { return nil }; options.port = p
        case "--thresholds":
            let parts = value.split(separator: ",").map(String.init).filter { !$0.isEmpty }
            guard !parts.isEmpty, parts.allSatisfy({ $0 == "off" || (Double($0).map { $0 > 0 && $0 <= 1 } ?? false) }) else { return nil }
            options.thresholds = parts
        case "--limit": guard let n = Int(value), (1 ... 24).contains(n) else { return nil }; options.limit = n
        case "--max-tokens": guard let n = Int(value), n > 0 else { return nil }; options.maxTokens = n
        case "--thinking-budget": guard let n = Int(value), n > 0 else { return nil }; options.thinkingBudget = n
        case "--temperature": guard let t = Double(value), t >= 0 else { return nil }; options.temperature = t
        case "--seed": guard let s = Int(value) else { return nil }; options.seed = s
        case "--serve-arg": options.serveArgs += value.split(separator: " ").map(String.init)
        case "--label": guard !value.isEmpty, !value.contains("/"), !value.contains(" ") else { return nil }; options.label = value
        case "--log": options.log = value
        case "--out": options.out = value
        default: return nil
        }
    }
    return options.model.isEmpty ? nil : options
}

guard let options = parseOptions(Array(CommandLine.arguments.dropFirst())) else {
    print(usage)
    exit(CommandLine.arguments.contains("-h") || CommandLine.arguments.contains("--help") ? 0 : 2)
}

struct EvalPrompt {
    let id: String
    let category: String
    let text: String
    let expectedInt: Int?
    let expectedSymbol: String?
}

final class SweepState: Sendable {
    let lockHeld = Mutex(false)
    let server = Mutex<Process?>(nil)
    let logLock = Mutex(())
    let failures = Atomic(0)
}

struct PromptResult {
    let id: String
    let category: String
    let correct: Bool
    let reasoningTokens: Int
    let completionTokens: Int
    let cachedTokens: Int
    let reasoningTruncated: Bool
    let wall: Double
}

let repo = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL
    .deletingLastPathComponent().deletingLastPathComponent().path
let binary = options.binary.isEmpty ? repo + "/.build/release/basalt" : URL(fileURLWithPath: options.binary).path
let lockDirectory = "/private/tmp/basalt-gpu.lock"
let pid = String(ProcessInfo.processInfo.processIdentifier)
let started = Date()
let stamp = ISO8601DateFormatter().string(from: started).replacingOccurrences(of: ":", with: "")
let logPath = options.log.map { URL(fileURLWithPath: $0).path } ?? repo + "/logs/reasoning-loop-sweep-\(stamp.prefix(10)).log"
let outDir = options.out.map { URL(fileURLWithPath: $0).path } ?? repo + "/logs/reasoning-loop-sweep/\(options.label)-\(stamp)"
let state = SweepState()

try FileManager.default.createDirectory(atPath: (logPath as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
if !FileManager.default.fileExists(atPath: logPath) { FileManager.default.createFile(atPath: logPath, contents: nil) }
guard let logHandle = FileHandle(forWritingAtPath: logPath) else {
    fputs("FAIL log cannot open \(logPath)\n", stderr)
    exit(1)
}
_ = try? logHandle.seekToEnd()

func trimmed(_ text: String) -> String { text.trimmingCharacters(in: .whitespacesAndNewlines) }

func log(_ step: String, _ detail: String) {
    let line = "\(ISO8601DateFormatter().string(from: Date())) \(step) \(detail)"
    state.logLock.withLock { _ in
        print(line)
        try? logHandle.write(contentsOf: Data((line + "\n").utf8))
    }
}

func fail(_ step: String, _ reason: String) {
    state.failures.add(1, ordering: .relaxed)
    log("FAIL", "\(step) \(reason)")
}

func runTool(_ executable: String, _ arguments: [String]) -> (status: Int32, output: String) {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: executable)
    process.arguments = arguments
    process.currentDirectoryURL = URL(fileURLWithPath: repo)
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = pipe
    do { try process.run() } catch { return (127, "\(error)") }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    return (process.terminationStatus, String(decoding: data, as: UTF8.self))
}

func inspectModel() -> String? {
    guard FileManager.default.isExecutableFile(atPath: binary) else {
        fail("binary", "missing executable \(binary)")
        return nil
    }
    let res = runTool(binary, ["models", "inspect", options.model, "--json"])
    guard res.status == 0,
          let data = res.output.data(using: .utf8),
          let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          json["intact"] as? Bool == true
    else {
        fail("inspect", "intact=false for \(options.model)")
        return nil
    }
    return (json["revision"] as? String).map(trimmed) ?? "unknown"
}

func lockOwner() -> String {
    trimmed((try? String(contentsOfFile: lockDirectory + "/owner", encoding: .utf8)) ?? "")
}

func acquireLock() async -> Bool {
    var last = ""
    while true {
        if mkdir(lockDirectory, 0o755) == 0 {
            state.lockHeld.withLock { $0 = true }
            do {
                try pid.write(toFile: lockDirectory + "/owner", atomically: true, encoding: .utf8)
                log("lock", "acquired pid=\(pid)")
                return true
            } catch {
                state.lockHeld.withLock { $0 = false }
                rmdir(lockDirectory)
                fail("lock", "\(error)")
                return false
            }
        }
        let owner = lockOwner()
        if let holder = Int32(owner), kill(holder, 0) != 0, errno == ESRCH {
            unlink(lockDirectory + "/owner")
            rmdir(lockDirectory)
            continue
        }
        if owner != last { log("lock", "waiting owner=\(owner.isEmpty ? "unknown" : owner)") }
        last = owner
        try? await Task.sleep(for: .seconds(15))
    }
}

func releaseLock() {
    guard state.lockHeld.withLock({ held in defer { held = false }; return held }) else { return }
    guard lockOwner() == pid else { return }
    unlink(lockDirectory + "/owner")
    rmdir(lockDirectory)
    log("lock", "released")
}

func stopServer() {
    guard let process = state.server.withLock({ $0.take() }) else { return }
    if process.isRunning { process.terminate() }
    let deadline = Date().addingTimeInterval(10)
    while process.isRunning, Date() < deadline { usleep(200_000) }
    if process.isRunning { kill(process.processIdentifier, SIGKILL); process.waitUntilExit() }
}

func endpoint(_ path: String) -> URL { URL(string: "http://127.0.0.1:\(options.port)\(path)")! }

func startAndWait(threshold: String) async -> Bool {
    var args = ["serve", "--rest", "--model", options.model, "--port", String(options.port), "--seed", String(options.seed)]
    if threshold != "off" { args += ["--experimental-reasoning-loop-threshold", threshold] }
    args += options.serveArgs
    let process = Process()
    process.executableURL = URL(fileURLWithPath: binary)
    process.arguments = args
    process.currentDirectoryURL = URL(fileURLWithPath: repo)
    let logFile = "\(outDir)/serve-\(threshold).log"
    FileManager.default.createFile(atPath: logFile, contents: nil)
    let handle = FileHandle(forWritingAtPath: logFile)
    process.standardOutput = handle
    process.standardError = handle
    process.standardInput = FileHandle.nullDevice
    do { try process.run() } catch { fail("serve", "\(error)"); return false }
    state.server.withLock { $0 = process }
    let begin = Date()
    while Date().timeIntervalSince(begin) < 1200 {
        guard state.server.withLock({ $0?.isRunning ?? false }) else {
            fail("ready", "serve exited for \(threshold)")
            return false
        }
        if let (_, resp) = try? await URLSession.shared.data(from: endpoint("/v1/health/ready")),
           (resp as? HTTPURLResponse)?.statusCode == 200 {
            log("ready", "threshold=\(threshold) load=\(String(format: "%.1fs", Date().timeIntervalSince(begin)))")
            return true
        }
        try? await Task.sleep(for: .seconds(2))
    }
    fail("ready", "timeout for \(threshold)")
    return false
}

func buildPrompts(limit: Int) -> [EvalPrompt] {
    var state: UInt64 = 20260923
    func next(_ range: ClosedRange<Int>) -> Int {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return range.lowerBound + Int((state >> 33) % UInt64(range.count))
    }
    var list: [EvalPrompt] = []
    for index in 0 ..< 12 {
        let a = next(12 ... 48), b = next(6 ... 24), c = next(2 ... 9), d = next(30 ... 180)
        let answer = (a * b + c * d) - (a + b)
        let text = "A factory packs \(a) boxes of \(b) bolts and \(c) crates of \(d) nuts, then removes \(a + b) defective pieces. How many pieces remain? End with the single integer on its own line."
        list.append(EvalPrompt(id: "math-\(index + 1)", category: "math", text: text, expectedInt: answer, expectedSymbol: nil))
    }
    let codeSpecs: [(String, String)] = [
        ("isPalindrome", "func isPalindrome(_ s: String) -> Bool ignoring case and non-alphanumeric characters"),
        ("twoSum", "func twoSum(_ nums: [Int], _ target: Int) -> (Int, Int)? in O(n) time"),
        ("binarySearch", "func binarySearch(_ a: [Int], _ x: Int) -> Int? returning the index of x"),
        ("mergeIntervals", "func mergeIntervals(_ intervals: [[Int]]) -> [[Int]] merging overlapping intervals"),
        ("lengthOfLIS", "func lengthOfLIS(_ nums: [Int]) -> Int returning the longest strictly increasing subsequence length"),
        ("isValidBrackets", "func isValidBrackets(_ s: String) -> Bool validating (), [] and {}"),
        ("maxSubarraySum", "func maxSubarraySum(_ nums: [Int]) -> Int using Kadane's algorithm"),
        ("editDistance", "func editDistance(_ a: String, _ b: String) -> Int computing Levenshtein distance"),
        ("coinChange", "func coinChange(_ coins: [Int], _ amount: Int) -> Int returning min coins or -1"),
        ("topKFrequent", "func topKFrequent(_ nums: [Int], _ k: Int) -> [Int] returning the k most frequent values"),
        ("climbStairs", "func climbStairs(_ n: Int) -> Int counting distinct 1-or-2 step ways"),
        ("rotateArray", "func rotateArray(_ nums: inout [Int], _ k: Int) rotating right by k steps in place"),
    ]
    for (index, spec) in codeSpecs.enumerated() {
        let text = "Write a Swift function `\(spec.1)`. Reply with Swift code only."
        list.append(EvalPrompt(id: "code-\(index + 1)", category: "code", text: text, expectedInt: nil, expectedSymbol: "func \(spec.0)"))
    }
    return Array(list.prefix(limit))
}

let intPattern = try! Regex(#"-?\d[\d,]*"#)

func extractLastInt(_ text: String) -> Int? {
    let matches = text.matches(of: intPattern)
    return matches.last.flatMap { Int(text[$0.range].replacingOccurrences(of: ",", with: "")) }
}

func runPrompt(_ prompt: EvalPrompt) async throws -> PromptResult {
    let body: [String: Any] = [
        "model": options.model,
        "messages": [
            ["role": "system", "content": "Answer concisely. For integer questions end with the integer on its own line."],
            ["role": "user", "content": prompt.text],
        ],
        "max_tokens": options.maxTokens,
        "temperature": options.temperature,
        "seed": options.seed,
        "enable_thinking": true,
        "reasoning_effort": "high",
        "thinking_budget": options.thinkingBudget,
        "stream": true,
        "stream_options": ["include_usage": true],
    ]
    var request = URLRequest(url: endpoint("/v1/chat/completions"))
    request.httpMethod = "POST"
    request.timeoutInterval = 3600
    request.setValue("application/json", forHTTPHeaderField: "Content-Type")
    request.httpBody = try JSONSerialization.data(withJSONObject: body)
    let begin = Date()
    let (bytes, response) = try await URLSession.shared.bytes(for: request)
    var content = "", finish = "", reasoningTokens = 0, completionTokens = 0, cachedTokens = 0, truncated = false
    for try await line in bytes.lines {
        guard line.hasPrefix("data: "), line != "data: [DONE]",
              let frame = try JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any] else { continue }
        if let err = frame["error"] { throw NSError(domain: "sweep", code: 2, userInfo: [NSLocalizedDescriptionKey: "\(err)"]) }
        if let usage = frame["usage"] as? [String: Any] {
            completionTokens = usage["completion_tokens"] as? Int ?? completionTokens
            cachedTokens = (usage["prompt_tokens_details"] as? [String: Any])?["cached_tokens"] as? Int ?? cachedTokens
            let comp = usage["completion_tokens_details"] as? [String: Any] ?? [:]
            reasoningTokens = comp["reasoning_tokens"] as? Int ?? reasoningTokens
            truncated = comp["reasoning_truncated"] as? Bool ?? truncated
        }
        if let choice = (frame["choices"] as? [[String: Any]])?.first {
            if let f = choice["finish_reason"] as? String { finish = f }
            content += (choice["delta"] as? [String: Any])?["content"] as? String ?? ""
        }
    }
    guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw NSError(domain: "sweep", code: 1) }
    let ok = if let expected = prompt.expectedInt { extractLastInt(content) == expected }
        else if let symbol = prompt.expectedSymbol { finish != "length" && content.contains(symbol) }
        else { false }
    return PromptResult(id: prompt.id, category: prompt.category, correct: ok, reasoningTokens: reasoningTokens,
                        completionTokens: completionTokens, cachedTokens: cachedTokens, reasoningTruncated: truncated,
                        wall: Date().timeIntervalSince(begin))
}

func fetchJSON(_ path: String) async -> [String: Any] {
    guard let (data, _) = try? await URLSession.shared.data(from: endpoint(path)),
          let dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return [:] }
    return dict
}

func sweepVariant(threshold: String, prompts: [EvalPrompt]) async -> [String: Any] {
    defer { stopServer() }
    guard await startAndWait(threshold: threshold) else { return ["threshold": threshold, "error": "server_start_failed"] }
    var results: [PromptResult] = []
    for prompt in prompts {
        do {
            let res = try await runPrompt(prompt)
            results.append(res)
            log("prompt", "threshold=\(threshold) id=\(res.id) ok=\(res.correct) think=\(res.reasoningTokens) comp=\(res.completionTokens) trunc=\(res.reasoningTruncated) wall=\(String(format: "%.1fs", res.wall))")
        } catch {
            fail("\(threshold):\(prompt.id)", "\(error)")
        }
    }
    let stats = await fetchJSON("/api/v1/stats")
    let frontier = await fetchJSON("/v1/telemetry/frontier")
    let count = max(results.count, 1)
    let solved = results.filter(\.correct).count
    let meanThink = Double(results.map(\.reasoningTokens).reduce(0, +)) / Double(count)
    let maxThink = results.map(\.reasoningTokens).max() ?? 0
    let truncs = results.filter(\.reasoningTruncated).count
    let wallSum = results.map(\.wall).reduce(0, +)
    let loopRate = (frontier["reasoning"] as? [String: Any])?["meanNgramLoopRate"] as? Double ?? -1
    let cacheHits = (stats["cache"] as? [String: Any])?["hits"] as? Int ?? 0
    log("variant", "threshold=\(threshold) solved=\(solved)/\(results.count) mean_think=\(String(format: "%.1f", meanThink)) max_think=\(maxThink) truncs=\(truncs) loop_rate=\(String(format: "%.3f", loopRate)) cache_hits=\(cacheHits) wall=\(String(format: "%.1fs", wallSum))")
    return ["threshold": threshold, "prompts": results.count, "solved": solved, "mean_think_tokens": meanThink,
            "max_think_tokens": maxThink, "truncations": truncs, "mean_ngram_loop_rate": loopRate,
            "cache_hits": cacheHits, "wall_s": wallSum]
}

func writeReport(_ rows: [[String: Any]], revision: String) {
    let payload: [String: Any] = ["model": options.model, "revision": revision, "limit": options.limit, "temperature": options.temperature, "seed": options.seed, "variants": rows]
    if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys]) {
        try? data.write(to: URL(fileURLWithPath: "\(outDir)/summary.json"))
    }
    var md = ["| threshold | solved | mean think tok | max think tok | truncations | loop rate | wall s |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows {
        let th = row["threshold"] as? String ?? "?"
        let solved = "\(row["solved"] ?? 0)/\(row["prompts"] ?? 0)"
        let meanT = String(format: "%.1f", row["mean_think_tokens"] as? Double ?? 0)
        let maxT = "\(row["max_think_tokens"] ?? 0)"
        let truncs = "\(row["truncations"] ?? 0)"
        let loop = String(format: "%.3f", row["mean_ngram_loop_rate"] as? Double ?? -1)
        let wall = String(format: "%.1f", row["wall_s"] as? Double ?? 0)
        md.append("| \(th) | \(solved) | \(meanT) | \(maxT) | \(truncs) | \(loop) | \(wall) |")
    }
    try? md.joined(separator: "\n").write(toFile: "\(outDir)/summary.md", atomically: true, encoding: .utf8)
}

func finish(code: Int32) -> Never {
    stopServer()
    releaseLock()
    log("done", "failures=\(state.failures.load(ordering: .relaxed)) out=\(outDir)")
    exit(code)
}

signal(SIGPIPE, SIG_IGN)
let signalSources = [SIGINT, SIGTERM, SIGHUP].map { sig in
    signal(sig, SIG_IGN)
    let src = DispatchSource.makeSignalSource(signal: sig, queue: .global())
    src.setEventHandler { finish(code: 128 + sig) }
    src.resume()
    return src
}

guard let revision = inspectModel() else { finish(code: 1) }
guard await acquireLock() else { finish(code: 1) }
let prompts = buildPrompts(limit: options.limit)
var summaries: [[String: Any]] = []
for threshold in options.thresholds {
    summaries.append(await sweepVariant(threshold: threshold, prompts: prompts))
}
writeReport(summaries, revision: revision)
finish(code: state.failures.load(ordering: .relaxed) == 0 ? 0 : 1)
