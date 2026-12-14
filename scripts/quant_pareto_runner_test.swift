#!/usr/bin/env swift
import Foundation

let runner = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().appending(path: "quant_pareto_runner.swift").path

func runRunner(_ arguments: [String]) throws -> (status: Int32, output: String) {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = ["swift", runner] + arguments
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = pipe
    try process.run()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    return (process.terminationStatus, String(decoding: data, as: UTF8.self))
}

var failed = 0
func check(_ label: String, _ condition: Bool, _ detail: String = "") {
    if !condition {
        failed += 1
        print("FAIL \(label)\(detail.isEmpty ? "" : "\n\(detail)")")
    }
}

let selfTestResult = try runRunner(["--self-test"])
check("--self-test exits 0 and reports PASS", selfTestResult.status == 0 && selfTestResult.output.contains("PASS"), selfTestResult.output)

let root = FileManager.default.temporaryDirectory.appending(path: "qpareto-test-\(UUID().uuidString)")
try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
defer { try? FileManager.default.removeItem(at: root) }

let sweepDir = root.appending(path: "sweep")
let sweepResult = try runRunner(["--synthetic-sweep", "--output", sweepDir.path])
check("--synthetic-sweep exits 0", sweepResult.status == 0, sweepResult.output)

let expectedFiles = [
    "samples.jsonl", "pareto-frontier.jsonl", "pareto-table.csv",
    "pareto-report.md", "decision-matrix.md", "pareto-site-chart.json", "README.md",
]
for file in expectedFiles {
    check("synthetic sweep emits \(file)", FileManager.default.fileExists(atPath: sweepDir.appending(path: file).path))
}

if let chartData = try? Data(contentsOf: sweepDir.appending(path: "pareto-site-chart.json")),
   let json = try? JSONSerialization.jsonObject(with: chartData) as? [String: Any] {
    check("chart payload schema_version == 1", (json["schema_version"] as? Int) == 1)
    check("chart payload study_id matches", (json["study_id"] as? String) == "apple-silicon-quantization-pareto-2026")
    check("chart payload zero_swap_required == true", (json["zero_swap_required"] as? Bool) == true)
    let archetypes = (json["archetypes"] as? [[String: Any]]) ?? []
    check("chart payload includes all 4 archetypes", archetypes.count == 4)
    let moe = archetypes.first { ($0["archetype"] as? String) == "sparse_moe_ple" }
    check("watchdog excludes swapping MoE row", (moe?["total_samples"] as? Int) == 2 && (moe?["admissible_samples"] as? Int) == 1)
} else {
    check("chart payload parses as JSON", false)
}

let logsDir = root.appending(path: "logs-out")
let logInput = root.appending(path: "input.jsonl")
let sampleValid = #"{"archetype":"dense","bpb":2.967,"decode_tok_per_sec":43.2,"effective_bpw":4.52,"logit_kl_divergence":0.0145,"mbu_percent":70.0,"method":"macaq_hadamard","model_id":"goodmai/Qwen3.5-9B-PV-MACaQ-4bit","passkey_retention":0.98,"peak_rss_gib":7.1,"prefill_tok_per_sec":320.0,"resident_ram_gib":6.68,"ssd_streamed_gb":0.0,"timestamp_iso8601":"2026-12-14T00:00:00Z","top1_agreement":0.96,"ttft_ms":45.0,"vm_compressions":0,"vm_swapouts":0,"weight_sqnr_db":24.0,"wikitext_ppl":7.82}"#
let sampleSwap = #"{"archetype":"dense","bpb":2.8,"decode_tok_per_sec":55.0,"effective_bpw":4.25,"logit_kl_divergence":0.01,"mbu_percent":80.0,"method":"nvfp4","model_id":"test/swapped-dense","passkey_retention":0.99,"peak_rss_gib":18.5,"prefill_tok_per_sec":400.0,"resident_ram_gib":17.5,"ssd_streamed_gb":0.0,"timestamp_iso8601":"2026-12-14T00:00:00Z","top1_agreement":0.97,"ttft_ms":40.0,"vm_compressions":0,"vm_swapouts":3,"weight_sqnr_db":25.0,"wikitext_ppl":7.1,"# + "}"
let sampleBad = #"{"archetype":"dense","bpb":2.8,"decode_tok_per_sec":55.0,"effective_bpw":0.0,"logit_kl_divergence":0.01,"mbu_percent":80.0,"method":"sinq","model_id":"test/bad-bpw","passkey_retention":0.99,"peak_rss_gib":6.0,"prefill_tok_per_sec":400.0,"resident_ram_gib":5.0,"ssd_streamed_gb":0.0,"timestamp_iso8601":"2026-12-14T00:00:00Z","top1_agreement":0.97,"ttft_ms":40.0,"vm_compressions":0,"vm_swapouts":0,"weight_sqnr_db":25.0,"wikitext_ppl":7.1,"# + "}"
try [sampleValid, sampleSwap, sampleBad].joined(separator: "\n").write(to: logInput, atomically: true, encoding: .utf8)

let logsResult = try runRunner(["--from-logs", logInput.path, "--output", logsDir.path, "--hardware", "Apple M4 Pro (24 GiB UMA)"])
check("--from-logs exits 0", logsResult.status == 0, logsResult.output)
let frontierText = (try? String(contentsOf: logsDir.appending(path: "pareto-frontier.jsonl"), encoding: .utf8)) ?? ""
check("--from-logs keeps valid row and rejects swap/invalid rows from frontier", frontierText.contains("Qwen3.5-9B") && !frontierText.contains("swapped-dense") && !frontierText.contains("bad-bpw"), frontierText)

let badFlagResult = try runRunner(["--unknown-flag"])
check("unknown option fails closed", badFlagResult.status != 0, badFlagResult.output)

print(failed == 0 ? "quant_pareto_runner_test: all checks pass" : "quant_pareto_runner_test: \(failed) check(s) failed")
exit(failed == 0 ? 0 : 1)
