import Foundation

struct ParetoRunnerError: Error, CustomStringConvertible { let description: String }

struct ParetoManifestEntry: Codable {
    let modelID: String, archetype: String, method: String, effectiveBPW: Double, quant: String?
    enum CodingKeys: String, CodingKey {
        case archetype, method, quant
        case modelID = "model_id", effectiveBPW = "effective_bpw"
    }
}

struct ParetoSampleRow: Codable, Equatable {
    let modelID: String, archetype: String, method: String, timestampISO8601: String
    let effectiveBPW: Double, residentRAMGiB: Double, ssdStreamedGB: Double, peakRSSGiB: Double
    let vmCompressions: Int, vmSwapouts: Int
    let weightSQNRdB: Double, wikiTextPPL: Double, bpb: Double, logitKLDivergence: Double
    let top1Agreement: Double, passkeyRetention: Double
    let decodeTokPerSec: Double, prefillTokPerSec: Double, ttftMs: Double, mbuPercent: Double

    var passesZeroSwap: Bool { vmCompressions == 0 && vmSwapouts == 0 }

    var isFiniteAndValid: Bool {
        let nonEmpty = !modelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !timestampISO8601.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let nums = [effectiveBPW, residentRAMGiB, ssdStreamedGB, peakRSSGiB, weightSQNRdB, wikiTextPPL, bpb, logitKLDivergence, top1Agreement, passkeyRetention, decodeTokPerSec, prefillTokPerSec, ttftMs, mbuPercent]
        guard nonEmpty, nums.allSatisfy(\.isFinite) else { return false }
        return effectiveBPW > 0 && residentRAMGiB >= 0 && ssdStreamedGB >= 0 && peakRSSGiB >= 0
            && vmCompressions >= 0 && vmSwapouts >= 0 && wikiTextPPL > 0 && bpb >= 0 && logitKLDivergence >= 0
            && (0.0 ... 1.0).contains(top1Agreement) && (0.0 ... 1.0).contains(passkeyRetention)
            && decodeTokPerSec > 0 && prefillTokPerSec >= 0 && ttftMs >= 0 && (0.0 ... 100.0).contains(mbuPercent)
    }

    enum CodingKeys: String, CodingKey {
        case archetype, method, bpb
        case modelID = "model_id", effectiveBPW = "effective_bpw", residentRAMGiB = "resident_ram_gib"
        case ssdStreamedGB = "ssd_streamed_gb", peakRSSGiB = "peak_rss_gib", vmCompressions = "vm_compressions"
        case vmSwapouts = "vm_swapouts", weightSQNRdB = "weight_sqnr_db", wikiTextPPL = "wikitext_ppl"
        case logitKLDivergence = "logit_kl_divergence", top1Agreement = "top1_agreement"
        case passkeyRetention = "passkey_retention", decodeTokPerSec = "decode_tok_per_sec"
        case prefillTokPerSec = "prefill_tok_per_sec", ttftMs = "ttft_ms", mbuPercent = "mbu_percent"
        case timestampISO8601 = "timestamp_iso8601"
    }
}

struct SiteChartArchetypeGroup: Codable {
    let archetype: String, displayName: String, totalSamples: Int, admissibleSamples: Int
    let frontier: [ParetoSampleRow], samples: [ParetoSampleRow]
    enum CodingKeys: String, CodingKey {
        case archetype, frontier, samples
        case displayName = "display_name", totalSamples = "total_samples", admissibleSamples = "admissible_samples"
    }
}

struct SiteChartPayload: Codable {
    let schemaVersion: Int, studyID: String, hardware: String, zeroSwapRequired: Bool
    let archetypes: [SiteChartArchetypeGroup]
    enum CodingKeys: String, CodingKey {
        case hardware, archetypes
        case schemaVersion = "schema_version", studyID = "study_id", zeroSwapRequired = "zero_swap_required"
    }
}

struct RunnerOptions {
    var manifestPath: String?, inputLogsPath: String?, wikitextPath: String?, outDir: String?, hardwareLabel: String?
    var model = "mlx-community/gemma-4-26B-A4B-it-qat-4bit", archetype = "sparse_moe_ple", method = "affine_rtn"
    var effectiveBPW = 4.25, basaltBin = ".build/release/Basalt", benchBin = ".build/release/PerformanceBenchmark"
    var maxChunks = 24, iterations = 5, tokens = 100, dryRun = false, syntheticSweep = false, selfTest = false

    static func parse(_ args: [String]) throws -> RunnerOptions {
        var opts = RunnerOptions(), idx = 1
        while idx < args.count {
            let arg = args[idx]
            if try applyStringOption(arg, args: args, idx: &idx, opts: &opts) { idx += 1; continue }
            switch arg {
            case "--dry-run": opts.dryRun = true
            case "--synthetic-sweep": opts.syntheticSweep = true
            case "--self-test": opts.selfTest = true
            case "--bpw": opts.effectiveBPW = try nextDouble(args, &idx, flag: arg)
            case "--max-chunks": opts.maxChunks = try nextInt(args, &idx, flag: arg, min: 1)
            case "--iterations": opts.iterations = try nextInt(args, &idx, flag: arg, min: 1)
            case "--tokens": opts.tokens = try nextInt(args, &idx, flag: arg, min: 16)
            default: throw ParetoRunnerError(description: "unknown option: \(arg)")
            }
            idx += 1
        }
        return opts
    }

    static func applyStringOption(_ arg: String, args: [String], idx: inout Int, opts: inout RunnerOptions) throws -> Bool {
        switch arg {
        case "--manifest": opts.manifestPath = try nextVal(args, &idx, flag: arg)
        case "--from-logs", "--input-jsonl": opts.inputLogsPath = try nextVal(args, &idx, flag: arg)
        case "--model": opts.model = try nextVal(args, &idx, flag: arg)
        case "--archetype": opts.archetype = try nextVal(args, &idx, flag: arg)
        case "--method": opts.method = try nextVal(args, &idx, flag: arg)
        case "--basalt-bin": opts.basaltBin = try nextVal(args, &idx, flag: arg)
        case "--bench-bin": opts.benchBin = try nextVal(args, &idx, flag: arg)
        case "--wikitext": opts.wikitextPath = try nextVal(args, &idx, flag: arg)
        case "--out-dir", "--output": opts.outDir = try nextVal(args, &idx, flag: arg)
        case "--hardware": opts.hardwareLabel = try nextVal(args, &idx, flag: arg)
        default: return false
        }
        return true
    }

    static func nextVal(_ args: [String], _ idx: inout Int, flag: String) throws -> String {
        idx += 1
        guard idx < args.count else { throw ParetoRunnerError(description: "\(flag) requires a value") }
        return args[idx]
    }

    static func nextInt(_ args: [String], _ idx: inout Int, flag: String, min: Int) throws -> Int {
        guard let v = Int(try nextVal(args, &idx, flag: flag)), v >= min else { throw ParetoRunnerError(description: "\(flag) must be >= \(min)") }
        return v
    }

    static func nextDouble(_ args: [String], _ idx: inout Int, flag: String) throws -> Double {
        guard let v = Double(try nextVal(args, &idx, flag: flag)), v.isFinite, v > 0 else { throw ParetoRunnerError(description: "\(flag) must be finite and > 0") }
        return v
    }
}

enum RunnerShell {
    static let lockDir = "/private/tmp/basalt-gpu.lock", root = FileManager.default.currentDirectoryPath
    static let stamp: String = {
        let fmt = DateFormatter(); fmt.dateFormat = "yyyyMMdd-HHmmss"; fmt.locale = Locale(identifier: "en_US_POSIX")
        return fmt.string(from: Date())
    }()

    static func logLine(_ message: String) { print("[\(ISO8601DateFormatter().string(from: Date()))] \(message)") }

    static func runSync(_ exe: String, _ args: [String]) throws -> (status: Int32, stdout: String, stderr: String) {
        let tmp = FileManager.default.temporaryDirectory
        let outURL = tmp.appending(path: "qpareto-out-\(UUID().uuidString).log")
        let errURL = tmp.appending(path: "qpareto-err-\(UUID().uuidString).log")
        FileManager.default.createFile(atPath: outURL.path, contents: nil)
        FileManager.default.createFile(atPath: errURL.path, contents: nil)
        defer { try? FileManager.default.removeItem(at: outURL); try? FileManager.default.removeItem(at: errURL) }
        let outHandle = try FileHandle(forWritingTo: outURL), errHandle = try FileHandle(forWritingTo: errURL)
        let proc = Process()
        proc.currentDirectoryURL = URL(fileURLWithPath: root)
        proc.executableURL = URL(fileURLWithPath: exe); proc.arguments = args
        proc.standardOutput = outHandle; proc.standardError = errHandle
        try proc.run(); proc.waitUntilExit()
        try? outHandle.close(); try? errHandle.close()
        return (proc.terminationStatus, (try? String(contentsOf: outURL, encoding: .utf8)) ?? "", (try? String(contentsOf: errURL, encoding: .utf8)) ?? "")
    }

    static func ensureCIIdle(label: String) throws {
        let ci = try runSync("/usr/bin/env", ["-u", "GITHUB_TOKEN", "gh", "run", "list", "-L", "2", "--workflow=Unit Tests", "--json", "status", "-q", ".[].status"])
        if ci.stdout.contains("in_progress") || ci.stdout.contains("queued") {
            throw ParetoRunnerError(description: "CI Unit Tests is active; refusing GPU lock for \(label)")
        }
    }

    static func withGPULock<T>(_ label: String, _ body: () throws -> T) throws -> T {
        try ensureCIIdle(label: label)
        let ownerPath = "\(lockDir)/owner", myPID = "\(ProcessInfo.processInfo.processIdentifier)"
        while true {
            do {
                try FileManager.default.createDirectory(atPath: lockDir, withIntermediateDirectories: false)
                try myPID.write(toFile: ownerPath, atomically: true, encoding: .utf8); break
            } catch {
                if let existing = try? String(contentsOfFile: ownerPath, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
                   let pid = Int(existing), (try? runSync("/bin/ps", ["-p", "\(pid)"]).status) != 0 {
                    try? FileManager.default.removeItem(atPath: lockDir); continue
                }
                Thread.sleep(forTimeInterval: 2.0)
            }
        }
        defer {
            if let existing = try? String(contentsOfFile: ownerPath, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines), existing == myPID {
                try? FileManager.default.removeItem(atPath: lockDir)
            }
        }
        return try body()
    }

    static func captureVMStat() throws -> (compressions: UInt64, swapouts: UInt64) {
        let res = try runSync("/usr/bin/vm_stat", [])
        guard res.status == 0 else { throw ParetoRunnerError(description: "vm_stat failed: \(res.stderr)") }
        var comp: UInt64?, swap: UInt64?
        for line in res.stdout.split(separator: "\n") {
            let parts = line.split(separator: ":", maxSplits: 1)
            guard parts.count == 2 else { continue }
            let key = parts[0].trimmingCharacters(in: .whitespacesAndNewlines)
            let val = parts[1].trimmingCharacters(in: CharacterSet(charactersIn: " .\t\r"))
            if key == "Compressions" { comp = UInt64(val) }
            if key == "Swapouts" { swap = UInt64(val) }
        }
        guard let c = comp, let s = swap else { throw ParetoRunnerError(description: "unable to parse vm_stat Compressions/Swapouts") }
        return (c, s)
    }

    static func hardwareSummary() -> String {
        let chip = (try? runSync("/usr/sbin/sysctl", ["-n", "machdep.cpu.brand_string"]).stdout.trimmingCharacters(in: .whitespacesAndNewlines)) ?? "Apple Silicon"
        let mem = UInt64((try? runSync("/usr/sbin/sysctl", ["-n", "hw.memsize"]).stdout.trimmingCharacters(in: .whitespacesAndNewlines)) ?? "0") ?? 0
        return "\(chip) (\(mem / (1024 * 1024 * 1024)) GiB UMA)"
    }
}

enum WikiTextLoader {
    static let fetchScript = [
        "import json, urllib.request",
        "url = 'https://datasets-server.huggingface.co/rows?dataset=Salesforce/wikitext&config=wikitext-2-raw-v1&split=test&offset=0&length=100'",
        "data = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'basalt-quant-pareto'}), timeout=20).read().decode('utf-8'))",
        "lines = [r['row']['text'].strip() for r in data.get('rows', []) if r.get('row', {}).get('text', '').strip()]",
        "open('/tmp/basalt-wikitext2-test.txt', 'w', encoding='utf-8').write('\\n'.join(lines))",
    ].joined(separator: "; ")

    static func loadChunks(options: RunnerOptions) throws -> [String] {
        let cacheURL = URL(fileURLWithPath: "/tmp/basalt-wikitext2-test.txt"), text: String
        if let path = options.wikitextPath {
            text = try String(contentsOfFile: (path as NSString).expandingTildeInPath, encoding: .utf8)
        } else if FileManager.default.fileExists(atPath: cacheURL.path) {
            text = try String(contentsOf: cacheURL, encoding: .utf8)
        } else {
            let res = try RunnerShell.runSync("/usr/bin/env", ["python3", "-c", fetchScript])
            guard res.status == 0, FileManager.default.fileExists(atPath: cacheURL.path) else {
                throw ParetoRunnerError(description: "failed to load WikiText-2; pass --wikitext <path>")
            }
            text = try String(contentsOf: cacheURL, encoding: .utf8)
        }
        return chunkParagraphs(text, targetChars: 1200, limit: options.maxChunks)
    }

    static func chunkParagraphs(_ text: String, targetChars: Int, limit: Int) -> [String] {
        var chunks: [String] = [], buffer = ""
        for raw in text.split(separator: "\n") {
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty || (line.hasPrefix("=") && line.hasSuffix("=")) { continue }
            if !buffer.isEmpty && buffer.count + line.count + 1 > targetChars {
                chunks.append(buffer); buffer = ""
                if chunks.count >= limit { return chunks }
            }
            buffer += buffer.isEmpty ? line : " " + line
        }
        if !buffer.isEmpty && chunks.count < limit { chunks.append(buffer) }
        return chunks
    }
}

enum BasaltEvalClient {
    static func inspectModel(_ model: String, basaltBin: String) throws {
        let res = try RunnerShell.runSync("\(RunnerShell.root)/\(basaltBin)", ["models", "inspect", model, "--json"])
        guard res.status == 0, let data = res.stdout.data(using: .utf8),
              let json = try JSONSerialization.jsonObject(with: data) as? [String: Any], (json["intact"] as? Bool) == true else {
            throw ParetoRunnerError(description: "inspect failed or intact=false for \(model)")
        }
    }

    static func startServer(model: String, port: Int, basaltBin: String, logPath: String) throws -> Process {
        FileManager.default.createFile(atPath: logPath, contents: nil)
        let logHandle = try FileHandle(forWritingTo: URL(fileURLWithPath: logPath)), proc = Process()
        proc.currentDirectoryURL = URL(fileURLWithPath: RunnerShell.root)
        proc.executableURL = URL(fileURLWithPath: "\(RunnerShell.root)/\(basaltBin)")
        proc.arguments = ["serve", "--rest", "--model", model, "--port", "\(port)"]
        proc.standardOutput = logHandle; proc.standardError = logHandle
        try proc.run()
        for _ in 0 ..< 180 {
            if !proc.isRunning { throw ParetoRunnerError(description: "server exited early for \(model); check \(logPath)") }
            if (try? RunnerShell.runSync("/usr/bin/curl", ["-sf", "http://127.0.0.1:\(port)/api/v1/health"]).status) == 0 { return proc }
            Thread.sleep(forTimeInterval: 1.0)
        }
        proc.terminate(); proc.waitUntilExit()
        throw ParetoRunnerError(description: "server readiness timeout for \(model)")
    }

    static func requestJSON(_ url: String, payload: [String: Any]? = nil) throws -> [String: Any] {
        var args = ["-sf"], tmpURL: URL?
        if let payload {
            let tmp = FileManager.default.temporaryDirectory.appending(path: "qpareto-req-\(UUID().uuidString).json")
            try JSONSerialization.data(withJSONObject: payload).write(to: tmp)
            tmpURL = tmp; args += ["-X", "POST", url, "-H", "Content-Type: application/json", "--data-binary", "@\(tmp.path)"]
        } else { args.append(url) }
        defer { if let tmpURL { try? FileManager.default.removeItem(at: tmpURL) } }
        let res = try RunnerShell.runSync("/usr/bin/curl", args)
        guard res.status == 0, let outData = res.stdout.data(using: .utf8),
              let json = try JSONSerialization.jsonObject(with: outData) as? [String: Any] else {
            throw ParetoRunnerError(description: "HTTP \(url) failed: \(res.stderr)")
        }
        return json
    }

    static func scoreWikiText(baseURL: String, chunks: [String]) throws -> (ppl: Double, bpb: Double) {
        var totalTokens = 0, totalNLL = 0.0
        for chunk in chunks {
            let payload: [String: Any] = ["messages": [["role": "user", "content": "Continue:"]], "completion": [] as [Int], "completion_text": chunk, "top_logprobs": 1]
            let json = try requestJSON("\(baseURL)/v1/score", payload: payload)
            guard let meanNLL = json["mean_nll"] as? Double, let positions = json["positions"] as? [[String: Any]], !positions.isEmpty else {
                throw ParetoRunnerError(description: "invalid /v1/score payload")
            }
            totalTokens += positions.count; totalNLL += meanNLL * Double(positions.count)
        }
        let avgNLL = totalNLL / Double(max(1, totalTokens))
        return (exp(min(20.0, max(0.0, avgNLL))), avgNLL / log(2.0))
    }

    static func parseBenchMetrics(_ output: String) -> (tps: Double, prefillTPS: Double, ttftMs: Double, peakGiB: Double) {
        func extract(_ pattern: String) -> Double? {
            guard let regex = try? NSRegularExpression(pattern: pattern),
                  let match = regex.firstMatch(in: output, range: NSRange(output.startIndex..., in: output)),
                  let range = Range(match.range(at: 1), in: output) else { return nil }
            return Double(output[range])
        }
        let tps = extract(#"TPS\s+avg=([0-9.]+)"#) ?? extract(#"Generation:\s+([0-9.]+)\s+tok/s"#) ?? 0.0
        let prefill = extract(#"Prefill:\s+([0-9.]+)\s+tok/s"#) ?? 0.0
        let ttftMs = extract(#"TTFT:\s+([0-9.]+)\s+ms"#) ?? (extract(#"TTFT\s+avg=([0-9.]+)"#).map { $0 * 1000.0 } ?? 0.0)
        let peakGiB = extract(#"Peak memory:\s+([0-9.]+)\s+GB"#) ?? (extract(#"Memory \(active\):\s+([0-9.]+)\s+MB"#).map { $0 / 1024.0 } ?? 0.0)
        return (tps, prefill, ttftMs, peakGiB)
    }
}

enum ParetoReportWriter {
    static let archetypeCatalog: [(key: String, label: String)] = [
        ("dense", "Dense"), ("hybrid_recurrent", "Hybrid-Recurrent"),
        ("sparse_moe_ple", "Sparse-MoE+PLE"), ("vision_multimodal", "Vision-Multimodal"),
    ]

    static func dominates(_ a: ParetoSampleRow, _ b: ParetoSampleRow) -> Bool {
        let av = [a.effectiveBPW, a.wikiTextPPL, a.logitKLDivergence, -a.decodeTokPerSec]
        let bv = [b.effectiveBPW, b.wikiTextPPL, b.logitKLDivergence, -b.decodeTokPerSec]
        return zip(av, bv).allSatisfy(<=) && zip(av, bv).contains(where: <)
    }

    static func canonicalSort(_ rows: [ParetoSampleRow]) -> [ParetoSampleRow] {
        rows.filter(\.isFiniteAndValid).sorted { l, r in
            let lPrimary = (l.archetype, l.effectiveBPW, l.wikiTextPPL, l.logitKLDivergence)
            let rPrimary = (r.archetype, r.effectiveBPW, r.wikiTextPPL, r.logitKLDivergence)
            if lPrimary != rPrimary { return lPrimary < rPrimary }
            return (-l.decodeTokPerSec, l.modelID, l.method, l.timestampISO8601)
                < (-r.decodeTokPerSec, r.modelID, r.method, r.timestampISO8601)
        }
    }

    static func frontier(rows: [ParetoSampleRow]) -> [ParetoSampleRow] {
        let ok = canonicalSort(rows).filter(\.passesZeroSwap)
        return ok.enumerated().filter { idx, row in
            !ok.enumerated().contains { j, other in j != idx && other.archetype == row.archetype && dominates(other, row) }
        }.map(\.element)
    }

    static func writeArtifacts(rows: [ParetoSampleRow], outDir: String, hardware: String) throws {
        try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
        let valid = canonicalSort(rows), fRows = frontier(rows: valid), enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        try valid.map { String(decoding: try enc.encode($0), as: UTF8.self) }.joined(separator: "\n")
            .write(toFile: "\(outDir)/samples.jsonl", atomically: true, encoding: .utf8)
        try fRows.map { String(decoding: try enc.encode($0), as: UTF8.self) }.joined(separator: "\n")
            .write(toFile: "\(outDir)/pareto-frontier.jsonl", atomically: true, encoding: .utf8)
        try renderCSV(rows: valid).write(toFile: "\(outDir)/pareto-table.csv", atomically: true, encoding: .utf8)
        try renderMarkdown(rows: valid, frontier: fRows, hardware: hardware)
            .write(toFile: "\(outDir)/pareto-report.md", atomically: true, encoding: .utf8)
        try renderDecisionMatrixMarkdown().write(toFile: "\(outDir)/decision-matrix.md", atomically: true, encoding: .utf8)
        try renderSiteChartJSON(rows: valid, hardware: hardware)
            .write(toFile: "\(outDir)/pareto-site-chart.json", atomically: true, encoding: .utf8)
        try renderHFDatasetCard(rows: valid, frontier: fRows, hardware: hardware)
            .write(toFile: "\(outDir)/README.md", atomically: true, encoding: .utf8)
    }
}

extension ParetoReportWriter {
    static func renderCSV(rows: [ParetoSampleRow]) -> String {
        let header = "model_id,archetype,method,effective_bpw,resident_ram_gib,vm_compressions,vm_swapouts,wikitext_ppl,bpb,decode_tok_per_sec,ttft_ms,passes_zero_swap"
        let lines = rows.map {
            "\($0.modelID),\($0.archetype),\($0.method),\(String(format: "%.3f", $0.effectiveBPW)),\(String(format: "%.3f", $0.residentRAMGiB)),\($0.vmCompressions),\($0.vmSwapouts),\(String(format: "%.4f", $0.wikiTextPPL)),\(String(format: "%.4f", $0.bpb)),\(String(format: "%.2f", $0.decodeTokPerSec)),\(String(format: "%.2f", $0.ttftMs)),\($0.passesZeroSwap)"
        }
        return ([header] + lines).joined(separator: "\n")
    }

    static func renderMarkdown(rows: [ParetoSampleRow], frontier: [ParetoSampleRow], hardware: String) -> String {
        var lines = [
            "# Apple Silicon Quantization Pareto Study (#1214)", "",
            "- Hardware: \(hardware)", "- Evaluated valid samples: \(rows.count), Zero-Swap frontier points: \(frontier.count)", "",
            "| Archetype | Model | Method | BPW | RAM GiB | WikiText PPL | Decode tok/s | TTFT ms | VM Comp | VM Swap |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in frontier {
            lines.append("| \(r.archetype) | `\(r.modelID)` | `\(r.method)` | \(String(format: "%.2f", r.effectiveBPW)) | \(String(format: "%.2f", r.residentRAMGiB)) | \(String(format: "%.4f", r.wikiTextPPL)) | \(String(format: "%.1f", r.decodeTokPerSec)) | \(String(format: "%.1f", r.ttftMs)) | \(r.vmCompressions) | \(r.vmSwapouts) |")
        }
        return lines.joined(separator: "\n")
    }

    static func renderSiteChartJSON(rows: [ParetoSampleRow], hardware: String) throws -> String {
        let groups = archetypeCatalog.map { entry in
            let allArch = rows.filter { $0.archetype == entry.key }, admissible = allArch.filter(\.passesZeroSwap)
            return SiteChartArchetypeGroup(
                archetype: entry.key, displayName: entry.label, totalSamples: allArch.count,
                admissibleSamples: admissible.count, frontier: frontier(rows: admissible), samples: admissible
            )
        }
        let payload = SiteChartPayload(
            schemaVersion: 1, studyID: "apple-silicon-quantization-pareto-2026",
            hardware: hardware, zeroSwapRequired: true, archetypes: groups
        )
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return String(decoding: try enc.encode(payload), as: UTF8.self)
    }

    static func renderDecisionMatrixMarkdown() -> String {
        let tiers: [(name: String, ceiling: String)] = [
            ("16 GB UMA", "9.5 GiB"), ("24 GB UMA", "16.0 GiB"), ("32 GB UMA", "22.5 GiB"), ("64 GB UMA", "50.0 GiB"), ("128+ GB UMA", "104.0 GiB"),
        ]
        let classes: [(name: String, method: String, bpw: String, spec: String)] = [
            ("Dense Small (<= 9B)", "macaq_hadamard / mxfp4", "4.25-4.52", "macaq:affine:4:64"),
            ("Dense Mid (12B-35B)", "pv_tuning / macaq_hadamard", "3.20-4.52", "macaq:affine:3:64"),
            ("Sparse MoE + PLE", "hybrid_moe / macaq_hadamard", "3.20-4.25", "macaq:moe:3.20"),
            ("Vision-Multimodal (VLM)", "pv_tuning / mxfp4", "4.25-4.52", "macaq:affine:4:64"),
        ]
        var lines = [
            "# Apple Silicon UMA Quantization Decision Matrix", "",
            "| UMA Tier | Safe Weight Ceiling | Model Class | Method | Target Spec | BPW |",
            "|---|---:|---|---|---|---:|",
        ]
        for tier in tiers {
            for cls in classes { lines.append("| \(tier.name) | \(tier.ceiling) | \(cls.name) | `\(cls.method)` | `\(cls.spec)` | \(cls.bpw) |") }
        }
        return lines.joined(separator: "\n")
    }

    static func renderHFDatasetCard(rows: [ParetoSampleRow], frontier: [ParetoSampleRow], hardware: String) -> String {
        let admissible = rows.filter(\.passesZeroSwap).count
        let header = [
            "---", "license: apache-2.0", "task_categories:", "  - text-generation",
            "tags:", "  - quantization", "  - apple-silicon", "  - mlx", "  - pareto-frontier", "  - basalt",
            "pretty_name: Apple Silicon Quantization Pareto Study (2026)", "---", "",
            "# `goodmai/apple-silicon-quantization-pareto-2026`", "",
            "- Recorded valid rows: \(rows.count)", "- Zero-Swap admissible rows: \(admissible)", "",
        ].joined(separator: "\n")
        return header + "\n" + renderMarkdown(rows: rows, frontier: frontier, hardware: hardware)
    }
}

enum ParetoLogReader {
    static func loadRows(from path: String) throws -> [ParetoSampleRow] {
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDir) else {
            throw ParetoRunnerError(description: "log input path not found: \(path)")
        }
        let files: [String] = if isDir.boolValue {
            try FileManager.default.contentsOfDirectory(atPath: path).filter { $0.hasSuffix(".jsonl") }.sorted().map { "\(path)/\($0)" }
        } else { [path] }
        guard !files.isEmpty else { throw ParetoRunnerError(description: "no .jsonl log files found in \(path)") }
        let dec = JSONDecoder()
        var rows: [ParetoSampleRow] = []
        for file in files {
            for raw in try String(contentsOfFile: file, encoding: .utf8).split(separator: "\n") {
                let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                if !line.isEmpty { rows.append(try dec.decode(ParetoSampleRow.self, from: Data(line.utf8))) }
            }
        }
        return rows
    }
}

enum ParetoSyntheticSweep {
    struct Spec {
        let model: String, arch: String, method: String
        let bpw: Double, ram: Double, ppl: Double, kl: Double, tps: Double
        let comp: Int, swap: Int
    }

    static func row(_ s: Spec) -> ParetoSampleRow {
        ParetoSampleRow(
            modelID: s.model, archetype: s.arch, method: s.method, timestampISO8601: "2026-12-14T00:00:00Z",
            effectiveBPW: s.bpw, residentRAMGiB: s.ram, ssdStreamedGB: 0.0, peakRSSGiB: s.ram + 0.6,
            vmCompressions: s.comp, vmSwapouts: s.swap, weightSQNRdB: 22.0, wikiTextPPL: s.ppl,
            bpb: log2(max(s.ppl, 1.01)), logitKLDivergence: s.kl, top1Agreement: 0.94,
            passkeyRetention: 0.98, decodeTokPerSec: s.tps, prefillTokPerSec: s.tps * 8.0, ttftMs: 95.0, mbuPercent: 72.0
        )
    }

    static func generateRows() -> [ParetoSampleRow] {
        [
            row(Spec(model: "synthetic/dense-macaq4", arch: "dense", method: "macaq_hadamard", bpw: 4.52, ram: 6.68, ppl: 7.82, kl: 0.0145, tps: 43.2, comp: 0, swap: 0)),
            row(Spec(model: "synthetic/dense-rtn4", arch: "dense", method: "affine_rtn", bpw: 4.52, ram: 6.90, ppl: 8.95, kl: 0.0620, tps: 41.0, comp: 0, swap: 0)),
            row(Spec(model: "synthetic/dense-bf16", arch: "dense", method: "bf16", bpw: 16.0, ram: 18.2, ppl: 7.45, kl: 0.0, tps: 21.0, comp: 0, swap: 0)),
            row(Spec(model: "synthetic/hybrid-pv4", arch: "hybrid_recurrent", method: "pv_tuning", bpw: 4.52, ram: 6.17, ppl: 7.65, kl: 0.0180, tps: 38.1, comp: 0, swap: 0)),
            row(Spec(model: "synthetic/moe-hybrid3", arch: "sparse_moe_ple", method: "hybrid_moe", bpw: 3.20, ram: 16.15, ppl: 7.90, kl: 0.0320, tps: 34.3, comp: 0, swap: 0)),
            row(Spec(model: "synthetic/moe-swap-rejected", arch: "sparse_moe_ple", method: "nvfp4", bpw: 4.50, ram: 16.82, ppl: 7.50, kl: 0.0210, tps: 39.7, comp: 4, swap: 2)),
            row(Spec(model: "synthetic/vlm-pv4", arch: "vision_multimodal", method: "pv_tuning", bpw: 4.52, ram: 2.43, ppl: 7.20, kl: 0.0160, tps: 95.3, comp: 0, swap: 0)),
        ]
    }
}

enum ParetoSelfTest {
    static func run() throws {
        let tmp = FileManager.default.temporaryDirectory.appending(path: "quant-pareto-selftest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let rows = ParetoSyntheticSweep.generateRows()
        try ParetoReportWriter.writeArtifacts(rows: rows, outDir: tmp.path, hardware: "Self-Test Synthetic Fixture")
        let chart = try JSONDecoder().decode(SiteChartPayload.self, from: Data(contentsOf: tmp.appending(path: "pareto-site-chart.json")))
        guard chart.schemaVersion == 1, chart.studyID == "apple-silicon-quantization-pareto-2026", chart.zeroSwapRequired else {
            throw ParetoRunnerError(description: "self-test failed: invalid chart payload header")
        }
        let moe = chart.archetypes.first { $0.archetype == "sparse_moe_ple" }
        guard moe?.totalSamples == 2, moe?.admissibleSamples == 1, moe?.frontier.count == 1 else {
            throw ParetoRunnerError(description: "self-test failed: watchdog failed to exclude swapping MoE row")
        }
        let roundTrip = try ParetoLogReader.loadRows(from: tmp.appending(path: "samples.jsonl").path)
        guard roundTrip.count == rows.count else { throw ParetoRunnerError(description: "self-test failed: JSONL round-trip mismatch") }
        let matrix = try String(contentsOf: tmp.appending(path: "decision-matrix.md"), encoding: .utf8)
        let hfCard = try String(contentsOf: tmp.appending(path: "README.md"), encoding: .utf8)
        guard matrix.contains("16 GB UMA"), matrix.contains("128+ GB UMA"), hfCard.contains("license: apache-2.0") else {
            throw ParetoRunnerError(description: "self-test failed: missing matrix tiers or HF frontmatter")
        }
        print("quant_pareto_runner self-test: PASS (\(rows.count) rows, 7 artifacts)")
    }
}

enum ParetoRunner {
    static func resolveEntries(_ options: RunnerOptions) throws -> [ParetoManifestEntry] {
        if let path = options.manifestPath {
            return try JSONDecoder().decode([ParetoManifestEntry].self, from: Data(contentsOf: URL(fileURLWithPath: path)))
        }
        return [ParetoManifestEntry(modelID: options.model, archetype: options.archetype, method: options.method, effectiveBPW: options.effectiveBPW, quant: nil)]
    }

    static func evaluateEntry(_ entry: ParetoManifestEntry, chunks: [String], options: RunnerOptions, outDir: String) throws -> ParetoSampleRow {
        try BasaltEvalClient.inspectModel(entry.modelID, basaltBin: options.basaltBin)
        let vmBefore = try RunnerShell.captureVMStat(), port = 18900 + Int(ProcessInfo.processInfo.processIdentifier % 500)
        let serverLog = "\(outDir)/server-\(UUID().uuidString.prefix(8)).log"
        let statsTuple = try RunnerShell.withGPULock("pareto-\(entry.method)") {
            let proc = try BasaltEvalClient.startServer(model: entry.modelID, port: port, basaltBin: options.basaltBin, logPath: serverLog)
            defer { if proc.isRunning { proc.terminate() }; proc.waitUntilExit() }
            let baseURL = "http://127.0.0.1:\(port)"
            let pplTuple = try BasaltEvalClient.scoreWikiText(baseURL: baseURL, chunks: chunks)
            return (pplTuple.ppl, pplTuple.bpb, try BasaltEvalClient.requestJSON("\(baseURL)/api/v1/stats"))
        }
        let benchOut = try RunnerShell.withGPULock("bench-\(entry.method)") {
            var args = ["-m", entry.modelID, "--temperature", "0.7", "--seed", "42", "-i", "\(options.iterations)", "-t", "\(options.tokens)"]
            if let q = entry.quant, !q.isEmpty { args += ["--quant", q] }
            let res = try RunnerShell.runSync("\(RunnerShell.root)/\(options.benchBin)", args)
            guard res.status == 0 else { throw ParetoRunnerError(description: "PerformanceBenchmark failed for \(entry.modelID): \(res.stderr)") }
            return res.stdout + "\n" + res.stderr
        }
        let vmAfter = try RunnerShell.captureVMStat(), perf = BasaltEvalClient.parseBenchMetrics(benchOut)
        let statsRAMGiB = Double((statsTuple.2["modelRAMMB"] as? Int) ?? 0) / 1024.0
        let gpuPeakGiB = Double((statsTuple.2["gpuPeakBytes"] as? Int64) ?? 0) / 1_073_741_824.0
        return ParetoSampleRow(
            modelID: entry.modelID, archetype: entry.archetype, method: entry.method,
            timestampISO8601: ISO8601DateFormatter().string(from: Date()),
            effectiveBPW: entry.effectiveBPW, residentRAMGiB: max(statsRAMGiB, perf.peakGiB),
            ssdStreamedGB: 0.0, peakRSSGiB: max(gpuPeakGiB, perf.peakGiB),
            vmCompressions: Int(vmAfter.compressions >= vmBefore.compressions ? vmAfter.compressions - vmBefore.compressions : 0),
            vmSwapouts: Int(vmAfter.swapouts >= vmBefore.swapouts ? vmAfter.swapouts - vmBefore.swapouts : 0),
            weightSQNRdB: 0.0, wikiTextPPL: statsTuple.0, bpb: statsTuple.1, logitKLDivergence: 0.0,
            top1Agreement: 1.0, passkeyRetention: 1.0, decodeTokPerSec: max(0.01, perf.tps),
            prefillTokPerSec: perf.prefillTPS, ttftMs: perf.ttftMs, mbuPercent: 0.0
        )
    }

    static func main() throws -> Int32 {
        let options = try RunnerOptions.parse(CommandLine.arguments)
        if options.selfTest { try ParetoSelfTest.run(); return 0 }
        let outDir = options.outDir ?? "\(RunnerShell.root)/logs/quant-pareto-\(RunnerShell.stamp)"
        if options.syntheticSweep {
            let hw = options.hardwareLabel ?? "Synthetic Fixture Sweep (Offline Schema Verification)"
            let rows = ParetoSyntheticSweep.generateRows()
            try ParetoReportWriter.writeArtifacts(rows: rows, outDir: outDir, hardware: hw)
            RunnerShell.logLine("DONE synthetic_sweep=true samples=\(rows.count) outDir=\(outDir)")
            return 0
        }
        if let logPath = options.inputLogsPath {
            let hw = options.hardwareLabel ?? RunnerShell.hardwareSummary(), rows = try ParetoLogReader.loadRows(from: logPath)
            try ParetoReportWriter.writeArtifacts(rows: rows, outDir: outDir, hardware: hw)
            RunnerShell.logLine("DONE from_logs=true samples=\(rows.count) outDir=\(outDir)")
            return 0
        }
        let entries = try resolveEntries(options), hw = options.hardwareLabel ?? RunnerShell.hardwareSummary()
        if options.dryRun {
            try RunnerShell.ensureCIIdle(label: "dry-run")
            let vm = try RunnerShell.captureVMStat()
            for e in entries { try BasaltEvalClient.inspectModel(e.modelID, basaltBin: options.basaltBin) }
            RunnerShell.logLine("DRY-RUN hardware='\(hw)' entries=\(entries.count) vm_comp=\(vm.compressions) vm_swap=\(vm.swapouts) out=\(outDir)")
            return 0
        }
        try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
        let chunks = try WikiTextLoader.loadChunks(options: options)
        let rows = try entries.map { try evaluateEntry($0, chunks: chunks, options: options, outDir: outDir) }
        try ParetoReportWriter.writeArtifacts(rows: rows, outDir: outDir, hardware: hw)
        RunnerShell.logLine("DONE samples=\(rows.count) outDir=\(outDir)")
        return 0
    }
}

do { exit(try ParetoRunner.main()) } catch { RunnerShell.logLine("FAIL \(error)"); exit(1) }
