#!/usr/bin/env swift
import CryptoKit
import Foundation

struct ShellOut { let status: Int32; let stdout, stderr: String }

struct CaseSpec {
    let cell, target, loaded, reply: String
    let tokens, lpCount: Int
    let stats: [String: Any]
    var frontier: [String: Any]? = nil
    var bareRefusalOK: Bool? = nil
    var promptTokens = 20
}

let runnerPath = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().appending(path: "quant_matrix_1779.swift").path

func runScript(_ args: [String], extraEnv: [String: String] = [:], directory: URL? = nil) throws -> ShellOut {
    let tmp = FileManager.default.temporaryDirectory
    let outURL = tmp.appending(path: "qm1779-test-out-\(UUID().uuidString).log")
    let errURL = tmp.appending(path: "qm1779-test-err-\(UUID().uuidString).log")
    FileManager.default.createFile(atPath: outURL.path, contents: nil)
    FileManager.default.createFile(atPath: errURL.path, contents: nil)
    defer { try? FileManager.default.removeItem(at: outURL); try? FileManager.default.removeItem(at: errURL) }
    let outH = try FileHandle(forWritingTo: outURL), errH = try FileHandle(forWritingTo: errURL)
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    proc.currentDirectoryURL = directory
    proc.arguments = ["swift", runnerPath] + args
    var env = ProcessInfo.processInfo.environment
    for (k, v) in extraEnv { env[k] = v }
    proc.environment = env
    proc.standardOutput = outH
    proc.standardError = errH
    try proc.run()
    proc.waitUntilExit()
    try? outH.close()
    try? errH.close()
    return ShellOut(
        status: proc.terminationStatus,
        stdout: (try? String(contentsOf: outURL, encoding: .utf8)) ?? "",
        stderr: (try? String(contentsOf: errURL, encoding: .utf8)) ?? "")
}

enum FixtureFactory {
    static func buildPayload() -> [String: Any] {
        let goodReply = "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\nprint(is_prime(17), is_prime(18))"
        let utf8Reply = "Unified memory avoids PCIe copies: объединённая память ускоряет декодирование, 统一内存减少拷贝."
        let specs: [CaseSpec] = [
            CaseSpec(cell: "mxfp6:e3m2", target: "/tmp/models/mxfp6_e3m2", loaded: "/private/tmp/models/mxfp6_e3m2", reply: goodReply, tokens: 5, lpCount: 5, stats: healthyStats(explicitNullStateHealth: true)),
            CaseSpec(cell: "kv:polar4", target: "/tmp/qwen35", loaded: "/tmp/qwen35", reply: utf8Reply, tokens: 4, lpCount: 4, stats: healthyStats(), frontier: recurrentFrontier(nonFinite: 0, saturated: 0), promptTokens: 1344),
            CaseSpec(cell: "kv:fp8_e5m2", target: "/tmp/qwen35", loaded: "/tmp/qwen35", reply: goodReply, tokens: 5, lpCount: 5, stats: healthyStats(), frontier: recurrentFrontier(nonFinite: 2, saturated: 1), promptTokens: 1344),
            CaseSpec(cell: "hifloat4", target: "/tmp/models/hifloat4", loaded: "AutisticAF/Huihui-Qwen3.8-27B", reply: goodReply, tokens: 5, lpCount: 5, stats: healthyStats()),
            CaseSpec(cell: "d4s4", target: "/tmp/models/d4s4", loaded: "/tmp/models/d4s4", reply: "def is_prime(n): \u{FFFD}\u{FFFD} broken", tokens: 4, lpCount: 4, stats: healthyStats()),
            CaseSpec(cell: "lamq:rtr4", target: "/tmp/models/lamq_rtr4", loaded: "/tmp/models/lamq_rtr4", reply: "the the the the the the the", tokens: 7, lpCount: 7, stats: healthyStats()),
            CaseSpec(cell: "qtip:3.0", target: "/tmp/models/qtip_3_0", loaded: "/tmp/models/qtip_3_0", reply: goodReply, tokens: 6, lpCount: 4, stats: healthyStats()),
            CaseSpec(cell: "macaq-vq:residual_2x8:64", target: "/tmp/models/vq_r2", loaded: "/tmp/models/vq_r2", reply: goodReply, tokens: 5, lpCount: 5, stats: badKernelStats()),
            CaseSpec(cell: "qpissa", target: "/tmp/models/qpissa_bad", loaded: "/tmp/models/qpissa_bad", reply: goodReply, tokens: 5, lpCount: 5, stats: healthyStats(), bareRefusalOK: false),
            CaseSpec(cell: "qpissa", target: "/tmp/models/qpissa_ok", loaded: "/tmp/models/qpissa_ok", reply: goodReply, tokens: 5, lpCount: 5, stats: healthyStats(), bareRefusalOK: true),
            CaseSpec(cell: "macaq-vq:sign4_u8:64", target: "/tmp/models/vq_s8", loaded: "/tmp/models/vq_s8", reply: goodReply, tokens: 5, lpCount: 5, stats: degenerateStats()),
        ]
        return ["commit_sha": "abc123def456", "source": "/tmp/qwen3-0.6b", "timestamp_utc": "2026-12-28T16:00:00Z", "cases": specs.map(encodeCase)]
    }
    static func kvCoverage() -> [[String: Any]] {
        ["kv:polar4", "kv:fp8_e5m2"].flatMap { cell in
            [(40, 94), (1343, 5), (1344, 5), (1345, 1), (2000, 2)].map { length, generated in
                encodeCase(CaseSpec(cell: cell, target: "/tmp/kv", loaded: "/tmp/kv", reply: "Valid output",
                                    tokens: generated, lpCount: generated, stats: healthyStats(), promptTokens: length))
            }
        }
    }

    private static func encodeCase(_ spec: CaseSpec) -> [String: Any] {
        let lpEntries = (0 ..< spec.lpCount).map { idx -> [String: Any] in ["token": "t\(idx)", "logprob": -0.1] }
        var row: [String: Any] = [
            "cell": spec.cell, "convert_seconds": 2.5, "inspect_intact": true, "expected_target": spec.target,
            "current_model": ["display_name": spec.loaded, "is_ready": true, "status": "ok"], "chat_elapsed": 0.25,
            "chat_response": [
                "choices": [["finish_reason": "stop", "message": ["content": spec.reply], "logprobs": ["content": lpEntries]]],
                "usage": ["prompt_tokens": spec.promptTokens, "completion_tokens": spec.tokens],
            ],
            "stats": spec.stats,
        ]
        if let frontier = spec.frontier { row["frontier"] = frontier }
        if let bare = spec.bareRefusalOK { row["bare_refusal_ok"] = bare }
        return row
    }

    static func healthyStats(explicitNullStateHealth: Bool = false) -> [String: Any] {
        var out: [String: Any] = [
            "nativeKernelStatus": [
                "metal_backend_active": true, "custom_kernel_hits": 12, "custom_kernel_fallbacks": 0,
                "fused_sdpa_hits": 4, "unfused_sdpa_fallbacks": 0, "silent_fallback_detected": false,
                "kernels": [["name": "basalt_vq_v2_qmv", "state": "loaded", "hit_count": 12, "fallback_count": 0, "uses_64bit_offsets": true]], "warnings": [],
            ],
            "health": ["degenerateOutputs": [:]],
        ]
        if explicitNullStateHealth { out["stateHealth"] = NSNull() }
        return out
    }

    private static func badKernelStats() -> [String: Any] {
        [
            "native_kernel_status": [
                "metal_backend_active": true, "custom_kernel_hits": 2, "custom_kernel_fallbacks": 3,
                "fused_sdpa_hits": 0, "unfused_sdpa_fallbacks": 0, "silent_fallback_detected": true,
                "kernels": [["name": "legacy_qmv", "state": "fallback", "hit_count": 2, "fallback_count": 3, "uses_64bit_offsets": false]],
                "warnings": ["32-bit offset fallback"],
            ],
        ]
    }

    private static func degenerateStats() -> [String: Any] {
        var base = healthyStats()
        base["health"] = ["degenerateOutputs": ["repetition": 1]]
        return base
    }

    private static func recurrentFrontier(nonFinite: Int, saturated: Int) -> [String: Any] {
        [
            "loaded": true,
            "stateHealth": [
                "layer_count": 32, "recurrent_layer_count": 24, "total_non_finite_count": nonFinite,
                "saturated_layer_count": saturated, "layers": [["layer_index": 0, "non_finite_count": nonFinite, "saturated": saturated > 0]],
            ],
        ]
    }
}

struct TestSuite {
    var failures = 0

    mutating func check(_ name: String, _ condition: Bool, _ detail: String = "") {
        if condition { print("ok   \(name)") } else { failures += 1; print("FAIL \(name)\(detail.isEmpty ? "" : ": \(detail)")") }
    }

    mutating func runCLIAndCatalogTests() throws {
        let help = try runScript(["--help"])
        let flags = ["--basalt", "--source", "--out-root", "--cells", "--port", "--max-tokens", "--convert-timeout", "--serve-timeout", "--json-out", "--markdown-out", "--skip-gpu-lock"]
        check("--help exits 0 and documents all CLI flags", help.status == 0 && flags.allSatisfy { help.stdout.contains($0) }, help.stdout + help.stderr)

        let validArgs = try runScript(["--check-args", "--cells", "v2-vq", "--port", "19010", "--max-tokens", "128", "--convert-timeout", "900", "--serve-timeout", "180", "--skip-gpu-lock"])
        check("--check-args accepts valid CLI flags", validArgs.status == 0 && validArgs.stdout.contains("\"cells\" : \"5\""), validArgs.stdout + validArgs.stderr)

        check("unknown flag fails closed", (try runScript(["--unknown-flag"])).status != 0)
        check("port out of range fails closed", (try runScript(["--check-args", "--port", "70000"])).status != 0)
        check("max-tokens too small fails closed", (try runScript(["--check-args", "--max-tokens", "2"])).status != 0)
        check("convert-timeout too small fails closed", (try runScript(["--check-args", "--convert-timeout", "1"])).status != 0)

        let listed = try runScript(["--list-cells"])
        let catalog = (try? JSONSerialization.jsonObject(with: Data(listed.stdout.utf8)) as? [[String: Any]]) ?? []
        let ids = catalog.compactMap { $0["id"] as? String }
        let expected = [
            "mxfp6:e2m3", "mxfp6:e3m2", "hifloat4", "lamq:nested4", "lamq:rtr4", "qtip:3.0", "qtip-budget:3.0",
            "d4s4", "gguf:q8_0", "gguf:q4_k_m", "gguf:iq4_xs", "autoround", "omniquant", "spinquant",
            "qpissa", "ir-qlora", "kv:fp8_e5m2", "kv:polar4",
            "macaq-vq:single_u8:64", "macaq-vq:residual_2x8:64", "macaq-vq:dim2_u8:64", "macaq-vq:sign4_u8:64", "macaq-vq:sign4_u9:64",
        ]
        check("built-in catalog contains all 23 #1779 and Wave 40 cells", listed.status == 0 && ids == expected, "got \(ids)")

        let v2 = try runScript(["--resolve-cells", "--cells", "v2-vq"])
        let v2IDs = (try? JSONSerialization.jsonObject(with: Data(v2.stdout.utf8)) as? [String]) ?? []
        check("--cells v2-vq resolves exact 5 MACaQ-VQ v2 targets", v2.status == 0 && v2IDs == Array(expected.suffix(5)), v2.stdout)

        let comma = try runScript(["--resolve-cells", "--cells", "mxfp6:e3m2,qpissa,kv:polar4,macaq:vq:r2,mxfp6:e3m2"])
        let commaIDs = (try? JSONSerialization.jsonObject(with: Data(comma.stdout.utf8)) as? [String]) ?? []
        check("comma list + alias resolution + dedup works", comma.status == 0 && commaIDs == ["mxfp6:e3m2", "qpissa", "kv:polar4", "macaq-vq:residual_2x8:64"], comma.stdout)

        check("unknown cell fails closed", (try runScript(["--resolve-cells", "--cells", "bogus_quant"])).status != 0)
    }

    mutating func runEvaluationAndReportTests(tempDir: URL) throws {
        let fakeBin = tempDir.appending(path: "Basalt-fake")
        let binBytes = Data("basalt-release-binary-v0.26.0".utf8)
        try binBytes.write(to: fakeBin)
        let expectedSHA = SHA256.hash(data: binBytes).map { String(format: "%02x", $0) }.joined()
        let fixtureURL = tempDir.appending(path: "fixture.json")
        let jsonOut = tempDir.appending(path: "report.json")
        let mdOut = tempDir.appending(path: "report.md")
        try JSONSerialization.data(withJSONObject: FixtureFactory.buildPayload(), options: [.prettyPrinted]).write(to: fixtureURL)

        let res = try runScript(["--basalt", fakeBin.path, "--eval-json", fixtureURL.path, "--json-out", jsonOut.path, "--markdown-out", mdOut.path])
        check("--eval-json exits 0", res.status == 0, res.stderr)
        let report = (try? JSONSerialization.jsonObject(with: (try? Data(contentsOf: jsonOut)) ?? Data()) as? [String: Any]) ?? [:]
        check("report header includes commit_sha, basalt_sha256, timestamp_utc",
              (report["commit_sha"] as? String) == "abc123def456" && (report["basalt_sha256"] as? String) == expectedSHA && (report["timestamp_utc"] as? String) == "2026-12-28T16:00:00Z")
        check("report summary counts 3 PASS / 7 FAIL / 1 PROVENANCE_FAIL",
              (report["passed"] as? Int) == 3 && (report["failed"] as? Int) == 7 && (report["provenance_failed"] as? Int) == 1,
              "got passed=\(report["passed"] ?? -1) failed=\(report["failed"] ?? -1) prov=\(report["provenance_failed"] ?? -1)")

        let rows = (report["results"] as? [[String: Any]]) ?? []
        guard rows.count == 11 else { check("11 fixture rows evaluated", false, "got \(rows.count)"); return }
        verifyStateHealthAndProvenance(rows)
        verifyCoherenceAndLogprobs(rows)
        verifyKernelAndQPiSSA(rows)
        verifyMarkdownReport((try? String(contentsOf: mdOut, encoding: .utf8)) ?? "", expectedSHA: expectedSHA)
    }

    private mutating func verifyStateHealthAndProvenance(_ rows: [[String: Any]]) {
        let denseSH = rows[0]["state_health"] as? [String: Any], denseChat = rows[0]["chat"] as? [String: Any]
        let denseOK = (rows[0]["verdict"] as? String) == "PASS" && (denseSH?["status"] as? String) == "na_dense"
            && (denseSH?["display"] as? String) == "N/A (dense attention)" && denseSH?["non_finite_count"] == nil
            && (denseChat?["logprobs_exact"] as? Bool) == true && (denseChat?["reply"] as? String)?.contains("return True") == true
        check("dense cell PASS with null stateHealth -> N/A (not 0), symlink provenance, exact logprobs", denseOK, "\(rows[0])")

        let recOKSH = rows[1]["state_health"] as? [String: Any]
        let recOK = (rows[1]["verdict"] as? String) == "PASS" && (recOKSH?["status"] as? String) == "finite"
            && (recOKSH?["non_finite_count"] as? Int) == 0 && (recOKSH?["display"] as? String) == "0 (24 recurrent layers finite)"
        check("recurrent cell PASS distinguishes finite 0 from N/A and allows valid UTF-8", recOK)

        let recBadSH = rows[2]["state_health"] as? [String: Any]
        check("recurrent non_finite > 0 fails cell",
              (rows[2]["verdict"] as? String) == "FAIL" && (recBadSH?["status"] as? String) == "unhealthy" && (recBadSH?["non_finite_count"] as? Int) == 2)
        check("provenance mismatch triggers PROVENANCE_FAIL",
              (rows[3]["verdict"] as? String) == "PROVENANCE_FAIL" && (rows[3]["provenance_ok"] as? Bool) == false)
    }

    private mutating func verifyCoherenceAndLogprobs(_ rows: [[String: Any]]) {
        let mojiChat = rows[4]["chat"] as? [String: Any]
        check("mojibake U+FFFD reply fails honestly",
              (rows[4]["verdict"] as? String) == "FAIL" && (mojiChat?["coherent"] as? Bool) == false && (mojiChat?["coherence_issue"] as? String)?.contains("mojibake") == true)

        let loopChat = rows[5]["chat"] as? [String: Any]
        check("degenerate repetition loop fails honestly",
              (rows[5]["verdict"] as? String) == "FAIL" && (loopChat?["coherent"] as? Bool) == false && (loopChat?["coherence_issue"] as? String)?.contains("degenerate") == true)

        let lpChat = rows[6]["chat"] as? [String: Any]
        check("logprobs count mismatch fails cell",
              (rows[6]["verdict"] as? String) == "FAIL" && (lpChat?["logprobs_exact"] as? Bool) == false && (rows[6]["error"] as? String)?.contains("logprobs mismatch") == true)
    }

    private mutating func verifyKernelAndQPiSSA(_ rows: [[String: Any]]) {
        let nk = rows[7]["native_kernel_status"] as? [String: Any]
        let nkFail = (rows[7]["verdict"] as? String) == "FAIL" && (nk?["silent_fallback"] as? Bool) == true
            && (nk?["uses_64bit_offsets"] as? Bool) == false && (nk?["fallback_count"] as? Int) == 3
        check("silent_fallback and 32-bit offsets fail cell", nkFail)
        check("qpissa bare refusal failure fails cell", (rows[8]["verdict"] as? String) == "FAIL" && (rows[8]["error"] as? String)?.contains("qpissa bare refusal") == true)
        check("qpissa bare refusal success passes cell", (rows[9]["verdict"] as? String) == "PASS")
        check("non-empty health.degenerateOutputs fails cell", (rows[10]["verdict"] as? String) == "FAIL" && (rows[10]["error"] as? String)?.contains("degenerateOutputs") == true)
    }

    private mutating func verifyMarkdownReport(_ md: String, expectedSHA: String) {
        check("markdown header has #1779, commit SHA, and basalt SHA256", md.contains("#1779") && md.contains("abc123def456") && md.contains(expectedSHA))
        check("markdown table distinguishes N/A (dense attention) vs 0 (24 recurrent layers finite)", md.contains("N/A (dense attention)") && md.contains("0 (24 recurrent layers finite)"))
        check("markdown shows PROVENANCE_FAIL, SILENT_FB, 32b!, and full uncollapsed reply",
              md.contains("PROVENANCE_FAIL") && md.contains("SILENT_FB") && md.contains("32b!") && md.contains("### Full Uncollapsed Replies") && md.contains("def is_prime(n):"))
    }

    mutating func runOutputTests(tempDir: URL) throws {
        let fm = FileManager.default, root = tempDir.appending(path: "prior-run")
        let source = root.appending(path: "models/d4s4"), marker = source.appending(path: "preserve")
        try fm.createDirectory(at: source, withIntermediateDirectories: true)
        try Data("source".utf8).write(to: marker)
        let flags = ["--basalt", "/usr/bin/false", "--source", source.path, "--cells", "d4s4", "--skip-gpu-lock"]
        let reused = try runScript(flags + ["--out-root", root.path])
        check("reject previous model output before conversion", reused.status != 0 && reused.stderr.contains("fresh output") && (try? Data(contentsOf: marker)) == Data("source".utf8))
        let aliased = tempDir.appending(path: "aliased")
        try fm.createDirectory(at: aliased, withIntermediateDirectories: false)
        try fm.createSymbolicLink(at: aliased.appending(path: "models"), withDestinationURL: root.appending(path: "models"))
        let linked = try runScript(flags + ["--out-root", aliased.path])
        check("models symlink leaves source intact", linked.status != 0 && linked.stderr.contains("fresh output") && (try? Data(contentsOf: marker)) == Data("source".utf8))
        let fixture = tempDir.appending(path: "fixture.json")
        let before = try Data(contentsOf: fixture)
        let overwrite = try runScript(["--eval-json", fixture.path, "--json-out", fixture.path])
        check("preserve fixture on aliased report path", overwrite.status != 0 && (try? Data(contentsOf: fixture)) == before)
    }

    mutating func runTelemetryBoundaryTests(tempDir: URL) throws {
        var stats = FixtureFactory.healthyStats()
        stats["stateHealth"] = ["total_non_finite_count": 0, "saturated_layer_count": 0, "layers": [["non_finite_count": Int.max], ["non_finite_count": 2]]]
        let input = FixtureFactory.buildPayload()["cases"] as? [[String: Any]]
        guard let row = input?.first else { throw CocoaError(.fileReadCorruptFile) }
        var badKernel = FixtureFactory.healthyStats()
        var kernel = badKernel["nativeKernelStatus"] as? [String: Any] ?? [:]
        kernel["custom_kernel_fallbacks"] = -1
        badKernel["nativeKernelStatus"] = kernel
        var unready = row
        unready["current_model"] = ["display_name": row["expected_target"] ?? ""]
        let cases = [stats, badKernel].map { item in var r = row; r["stats"] = item; return r } + [unready]
        let url = tempDir.appending(path: "limits.json")
        try JSONSerialization.data(withJSONObject: ["cases": cases]).write(to: url)
        let res = try runScript(["--eval-json", url.path])
        let data = try JSONSerialization.jsonObject(with: Data(res.stdout.utf8)) as? [String: Any]
        let rows = data?["results"] as? [[String: Any]]
        check("overflow, invalid counters and incomplete model identity fail closed", res.status == 0 && rows?.compactMap { $0["verdict"] as? String } == ["FAIL", "FAIL", "PROVENANCE_FAIL"], res.stderr)
    }

    mutating func runGPULockTests(tempDir: URL) throws {
        let lockDir = tempDir.appending(path: "test-gpu.lock").path
        let clean = try runScript(["--probe-gpu-lock"], extraEnv: ["BASALT_GPU_LOCK": lockDir, "BASALT_GPU_LOCK_TIMEOUT": "2"])
        check("atomic GPU lock acquires and cleans up via defer", clean.status == 0 && clean.stdout.contains("GPU_LOCK_OK") && !FileManager.default.fileExists(atPath: lockDir), clean.stderr)

        try FileManager.default.createDirectory(atPath: lockDir, withIntermediateDirectories: true)
        try "999999\n".write(toFile: "\(lockDir)/owner", atomically: true, encoding: .utf8)
        let stale = try runScript(["--probe-gpu-lock"], extraEnv: ["BASALT_GPU_LOCK": lockDir, "BASALT_GPU_LOCK_TIMEOUT": "2"])
        check("stale dead-PID GPU lock is recovered and cleaned up", stale.status == 0 && stale.stdout.contains("GPU_LOCK_OK") && !FileManager.default.fileExists(atPath: lockDir), stale.stderr)

        try FileManager.default.createDirectory(atPath: lockDir, withIntermediateDirectories: true)
        let myPID = "\(ProcessInfo.processInfo.processIdentifier)"
        try "\(myPID)\n".write(toFile: "\(lockDir)/owner", atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(atPath: lockDir) }
        let busy = try runScript(["--probe-gpu-lock"], extraEnv: ["BASALT_GPU_LOCK": lockDir, "BASALT_GPU_LOCK_TIMEOUT": "1"])
        let preserved = (try? String(contentsOfFile: "\(lockDir)/owner", encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)) == myPID
        check("live-PID GPU lock refuses acquisition and preserves owner", busy.status != 0 && preserved, busy.stderr)
        let marker = lockDir + "/data"
        try Data("keep".utf8).write(to: URL(fileURLWithPath: marker))
        try "999999\n".write(toFile: lockDir + "/owner", atomically: true, encoding: .utf8)
        let extra = try runScript(["--probe-gpu-lock"], extraEnv: ["BASALT_GPU_LOCK": lockDir, "BASALT_GPU_LOCK_TIMEOUT": "1"])
        check("stale PID in a non-lock directory preserves its files", extra.status != 0 && FileManager.default.fileExists(atPath: marker))
    }
}

extension TestSuite {
    private static func matrixCase(_ source: [String: Any], name: String, hits: Int, state: String = "loaded") -> [String: Any] {
        var row = source
        var stats = FixtureFactory.healthyStats()
        var native = stats["nativeKernelStatus"] as? [String: Any] ?? [:]
        let entry: [String: Any] = ["name": name, "hit_count": hits, "state": state, "uses_64bit_offsets": true, "fallback_count": 0]
        native["kernels"] = name.isEmpty ? [] : [entry]
        stats["nativeKernelStatus"] = native
        row["cell"] = "macaq-vq:sign4_u8:64"
        row["stats"] = stats
        return row
    }

    mutating func runKVAndReportTests(tempDir: URL) throws {
        let input = tempDir.appending(path: "kv-cases.json"), report = tempDir.appending(path: "report.json")
        let markdown = tempDir.appending(path: "report.md"), link = tempDir.appending(path: "linked.json")
        let original = try Data(contentsOf: report)
        try JSONSerialization.data(withJSONObject: ["cases": FixtureFactory.kvCoverage()]).write(to: input)
        let args = ["--eval-json", input.path, "--json-out"]
        let result = try runScript(args + [report.path, "--markdown-out", markdown.path])
        let updated = try Data(contentsOf: report)
        let json = try JSONSerialization.jsonObject(with: updated) as? [String: Any]
        let rows = json?["results"] as? [[String: Any]] ?? []
        let expected = ["FAIL", "FAIL", "PASS", "FAIL", "PASS"]
        check("both KV probes require migration and decode", rows.compactMap { $0["verdict"] as? String } == expected + expected)
        check("all short KV probes explain missing coverage", rows.compactMap { $0["error"] as? String }.filter { $0.contains("KV coverage") }.count == 6)
        let md = try String(contentsOf: markdown, encoding: .utf8)
        check("replace existing JSON and Markdown reports", result.status == 0 && original != updated && md.contains("**4 PASS**") && md.contains("**6 FAIL**"), result.stderr)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: report)
        let aliased = try runScript(args + [link.path])
        check("do not replace symlink or target", aliased.status != 0 && (try? FileManager.default.destinationOfSymbolicLink(atPath: link.path)) != nil && (try? Data(contentsOf: report)) == updated)
    }
    mutating func runKernelEvidenceTests(tempDir: URL) throws {
        let cases = FixtureFactory.buildPayload()["cases"] as? [[String: Any]]
        guard let source = cases?.first else { throw CocoaError(.fileReadCorruptFile) }
        let names = ["basalt_vq_v2_qmv", "basalt_vq_v2_qmm", "basalt_vq_v2_gather_qmv", "basalt_vq_v2_gather_qmm"]
        let valid = names.map { Self.matrixCase(source, name: $0, hits: 1) }
        let invalid = [
            Self.matrixCase(source, name: "", hits: 0),
            Self.matrixCase(source, name: "unrelated", hits: 9),
            Self.matrixCase(source, name: names[0] + "_alias", hits: 1),
            Self.matrixCase(source, name: names[0], hits: 0),
            Self.matrixCase(source, name: names[0], hits: 2, state: "pending"),
        ]
        let badValues: [Any] = [true, NSNull(), "-0.2", 0.1]
        let malformed = badValues.map { value in
            var row = source
            row["chat_response"] = [
                "choices": [["message": ["content": "valid text"], "logprobs": ["content": [["token": "v", "logprob": value]]]]],
                "usage": ["prompt_tokens": 2, "completion_tokens": 1],
            ] as [String: Any]
            return row
        }
        let url = tempDir.appending(path: "kernel-evidence.json")
        try JSONSerialization.data(withJSONObject: ["cases": valid + invalid + malformed]).write(to: url)
        let res = try runScript(["--eval-json", url.path])
        let data = try JSONSerialization.jsonObject(with: Data(res.stdout.utf8)) as? [String: Any]
        let results = data?["results"] as? [[String: Any]] ?? []
        let expected = Array(repeating: "PASS", count: valid.count) + Array(repeating: "FAIL", count: invalid.count + malformed.count)
        check("V2 requires a loaded, used matching QMV/QMM kernel", res.status == 0 && results.compactMap { $0["verdict"] as? String } == expected, res.stderr)
        let reasons = results.compactMap { $0["error"] as? String }
        check("missing native V2 evidence is reported independently", reasons.filter { $0.contains("missing native MACaQ-VQ v2") }.count == invalid.count)
        check("sampled logprobs must be valid numbers even with a matching count", reasons.filter { $0.contains("invalid token logprob") }.count == malformed.count)
    }
}
extension TestSuite {
    mutating func runRevisionTests(tempDir: URL) throws {
        let root = tempDir.appending(path: "revision fixture")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        let git = String(repeating: "a", count: 40), jj = String(repeating: "b", count: 40)
        let path = root.path + ":" + (ProcessInfo.processInfo.environment["PATH"] ?? "/usr/bin:/bin")
        func tool(_ name: String, _ body: String) throws {
            let url = root.appending(path: name)
            try Data("#!/bin/sh\n\(body)\n".utf8).write(to: url)
            try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
        }
        try tool("git", """
        case "$*" in
          'rev-parse --show-toplevel') pwd ;;
          'rev-parse HEAD') echo \(git) ;;
          'diff --quiet '* ) test ! -f dirty ;;
          'ls-files --others '* ) if test -f extra; then echo Sources/new.swift; fi ;;
          *) exit 2 ;;
        esac
        """)
        try tool("jj", """
        test "$*" = '--ignore-working-copy log -r @ --no-graph -T commit_id' || exit 1
        if test -f changed; then echo \(git); else echo \(jj); fi
        """)
        func probe(_ tool: String = "/usr/bin/false") throws -> String? {
            let out = root.appending(path: UUID().uuidString)
            let args = ["--cells", "d4s4", "--basalt", tool, "--out-root", out.path, "--source", root.path, "--skip-gpu-lock"]
            let result = try runScript(args, extraEnv: ["PATH": path], directory: root)
            guard result.status == 1 else { throw CocoaError(.fileReadCorruptFile) }
            let file = out.appending(path: "quant-matrix-1779.json")
            guard FileManager.default.fileExists(atPath: file.path) else { return nil }
            let report = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any]
            return report?["commit_sha"] as? String
        }
        check("plain Git records full HEAD", try probe() == git)
        try FileManager.default.createDirectory(at: root.appending(path: ".jj"), withIntermediateDirectories: false)
        check("jj records the workspace commit over detached Git HEAD", try probe() == jj)
        for flag in ["dirty", "extra"] {
            let file = root.appending(path: flag)
            try Data().write(to: file)
            check("source check rejects \(flag)", try probe() == nil)
            try FileManager.default.removeItem(at: file)
        }
        try tool("change", "touch changed; exit 1")
        check("no report on a revision change during conversion", try probe(root.appending(path: "change").path) == nil)
        try tool("jj", "exit 1")
        check("broken jj never falls back to detached Git HEAD", try probe() == nil)
    }
}
func runAllTests() throws -> Int32 {
    let tempDir = FileManager.default.temporaryDirectory.appending(path: "qm1779-suite-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tempDir) }
    var suite = TestSuite()
    try suite.runCLIAndCatalogTests()
    try suite.runRevisionTests(tempDir: tempDir)
    try suite.runEvaluationAndReportTests(tempDir: tempDir)
    try suite.runOutputTests(tempDir: tempDir)
    try suite.runTelemetryBoundaryTests(tempDir: tempDir)
    try suite.runKernelEvidenceTests(tempDir: tempDir)
        try suite.runKVAndReportTests(tempDir: tempDir)
    try suite.runGPULockTests(tempDir: tempDir)
    if suite.failures > 0 { print("\(suite.failures) failure(s)"); return 1 }
    print("All quant_matrix_1779 tests passed.")
    return 0
}

do { exit(try runAllTests()) } catch { FileHandle.standardError.write(Data("Fatal test error: \(error)\n".utf8)); exit(1) }
