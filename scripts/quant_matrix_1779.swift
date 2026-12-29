#!/usr/bin/env swift
import CryptoKit
import Darwin
import Foundation
struct RunnerError: Error, CustomStringConvertible { let description: String }
enum CellKind: String, Codable, Equatable { case directory, gguf, qpissa, kvServe = "kv_serve" }
enum CellVerdict: String, Codable, Equatable { case pass = "PASS", fail = "FAIL", provenanceFail = "PROVENANCE_FAIL" }
enum RunMode: Equatable { case run, help, listCells, resolveCells, checkArgs, probeGPULock, evalJSON(String) }
struct CellSpec: Codable, Equatable { let id, safeName, group: String; let kind: CellKind; let convertArgs, serveArgs: [String] }
struct RunContext { let basalt, source: String; let options: CLIOptions; let modelsDir, logsDir: URL }
struct ProbeInput { let target: String; let convertSec: Double; let inspectOK, bareOK: Bool?; let portHint: Int }
struct StateHealthSummary: Codable, Equatable {
    let status, display: String
    let recurrentLayerCount, nonFiniteCount, saturatedLayerCount: Int?
    var isHealthy: Bool { status != "unhealthy" }
    enum CodingKeys: String, CodingKey { case status, display, recurrentLayerCount = "recurrent_layer_count", nonFiniteCount = "non_finite_count", saturatedLayerCount = "saturated_layer_count" }
}
struct NativeKernelSummary: Codable, Equatable {
    let metalBackendActive, uses64BitOffsets, silentFallback: Bool
    let hitCount, fallbackCount: UInt64
    let kernelCount: Int, v2KernelHit: Bool
    let warnings: [String]
    enum CodingKeys: String, CodingKey { case warnings, v2KernelHit = "v2_kernel_hit", metalBackendActive = "metal_backend_active", hitCount = "hit_count", fallbackCount = "fallback_count", uses64BitOffsets = "uses_64bit_offsets", silentFallback = "silent_fallback", kernelCount = "kernel_count" }
}
struct ChatProbeSummary: Codable, Equatable {
    let reply, finishReason: String
    let promptTokens, completionTokens, logprobsCount: Int, logprobsExact, coherent: Bool
    let elapsedSeconds, tokensPerSecond: Double
    let coherenceIssue: String?
    enum CodingKeys: String, CodingKey { case reply, coherent, finishReason = "finish_reason", promptTokens = "prompt_tokens", completionTokens = "completion_tokens", logprobsCount = "logprobs_count", logprobsExact = "logprobs_exact", elapsedSeconds = "elapsed_seconds", tokensPerSecond = "tokens_per_second", coherenceIssue = "coherence_issue" }
}
struct CellReport: Codable, Equatable {
    let cell, kind, expectedTarget, loadedDisplayName, error: String
    let verdict: CellVerdict, convertSeconds: Double, inspectIntact, bareRefusalOK: Bool?, provenanceOK: Bool
    let chat: ChatProbeSummary?
    let nativeKernelStatus: NativeKernelSummary?
    let stateHealth: StateHealthSummary, degenerateOutputs: [String: Int]
    enum CodingKeys: String, CodingKey { case cell, kind, verdict, chat, error, convertSeconds = "convert_seconds", inspectIntact = "inspect_intact", bareRefusalOK = "bare_refusal_ok", expectedTarget = "expected_target", loadedDisplayName = "loaded_display_name", provenanceOK = "provenance_ok", nativeKernelStatus = "native_kernel_status", stateHealth = "state_health", degenerateOutputs = "degenerate_outputs" }
}
struct MatrixReport: Codable, Equatable {
    let issue, commitSHA, basaltPath, basaltSHA256, source, timestampUTC: String
    let passed, failed, provenanceFailed: Int
    let results: [CellReport]
    enum CodingKeys: String, CodingKey { case issue, source, passed, failed, results, commitSHA = "commit_sha", basaltPath = "basalt_path", basaltSHA256 = "basalt_sha256", timestampUTC = "timestamp_utc", provenanceFailed = "provenance_failed" }
}
struct CLIOptions: Equatable {
    var basaltPath = ".build/release/Basalt", source = "", outRoot = "", cellsSpec = "all"
    var port = 18900, maxTokens = 96, convertTimeoutSec = 600, serveTimeoutSec = 300
    var jsonOut: String?, markdownOut: String?, skipGPULock = false, mode: RunMode = .run
}
struct CellEvaluationInput {
    let spec: CellSpec; let convertSeconds, chatElapsed: Double; let inspectIntact, bareRefusalOK: Bool?
    let expectedTarget: String; let currentJSON: [String: Any]; let chatJSON, statsJSON, frontierJSON: [String: Any]?
}
enum CellCatalog {
    private static func conversion(_ id: String, _ group: String = "quant", _ kind: CellKind = .directory) -> CellSpec {
        let safe = id.replacingOccurrences(of: ":", with: "_").replacingOccurrences(of: "-", with: "_").replacingOccurrences(of: ".", with: "_")
        let args = group == "recipe" ? ["--to", "affine:4:64", "--quant-recipe", id] : ["--to", id]
        return CellSpec(id: id, safeName: safe, group: group, kind: kind, convertArgs: args, serveArgs: [])
    }
    static let all: [CellSpec] = [
        conversion("mxfp6:e2m3"), conversion("mxfp6:e3m2"), conversion("hifloat4"), conversion("lamq:nested4"), conversion("lamq:rtr4"),
        conversion("qtip:3.0"), conversion("qtip-budget:3.0"), conversion("d4s4"),
        conversion("gguf:q8_0", "gguf", .gguf), conversion("gguf:q4_k_m", "gguf", .gguf), conversion("gguf:iq4_xs", "gguf", .gguf),
        conversion("autoround", "recipe"), conversion("omniquant", "recipe"), conversion("spinquant", "recipe"),
        conversion("qpissa", "recipe", .qpissa), conversion("ir-qlora", "recipe"),
        CellSpec(id: "kv:fp8_e5m2", safeName: "kv_fp8_e5m2", group: "kv", kind: .kvServe, convertArgs: [], serveArgs: ["--kv-bits", "fp8_e5m2", "--experimental-paged-kv"]),
        CellSpec(id: "kv:polar4", safeName: "kv_polar4", group: "kv", kind: .kvServe, convertArgs: [], serveArgs: ["--kv-bits", "polar4", "--kv-zones"]),
    ] + ["single_u8", "residual_2x8", "dim2_u8", "sign4_u8", "sign4_u9"].map { conversion("macaq-vq:\($0):64", "v2-vq") }
    static let aliases = [
        "macaq:vq:u8": "macaq-vq:single_u8:64", "macaq:vq:r2": "macaq-vq:residual_2x8:64",
        "macaq:vq:d2": "macaq-vq:dim2_u8:64", "macaq:vq:s8": "macaq-vq:sign4_u8:64", "macaq:vq:s9": "macaq-vq:sign4_u9:64",
    ]
    static func resolve(_ spec: String) throws -> [CellSpec] {
        let trimmed = spec.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !trimmed.isEmpty else { throw RunnerError(description: "--cells must not be empty") }
        if trimmed == "all" { return all }
        if trimmed == "v2-vq" { return all.filter { $0.group == "v2-vq" } }
        let byID = Dictionary(all.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        var picked: [CellSpec] = [], seen: Set<String> = []
        for raw in trimmed.split(separator: ",") {
            let token = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard let cell = byID[aliases[token] ?? token] else { throw RunnerError(description: "Unknown cell '\(token)'") }
            if seen.insert(cell.id).inserted { picked.append(cell) }
        }
        guard !picked.isEmpty else { throw RunnerError(description: "--cells resolved to zero cells") }
        return picked
    }
}
enum CLIParser {
    static func parse(_ args: [String]) throws -> CLIOptions {
        let modes: [String: RunMode] = ["--help": .help, "-h": .help, "--list-cells": .listCells, "--resolve-cells": .resolveCells, "--check-args": .checkArgs, "--probe-gpu-lock": .probeGPULock]
        var opts = CLIOptions(), idx = 1
        while idx < args.count {
            let flag = args[idx]
            if try applyValueOption(flag, args: args, idx: &idx, opts: &opts) { idx += 1; continue }
            if let mode = modes[flag] { opts.mode = mode }
            else if flag == "--skip-gpu-lock" { opts.skipGPULock = true }
            else if flag == "--eval-json" { opts.mode = .evalJSON(try nextValue(args, &idx, flag: flag)) }
            else { throw RunnerError(description: "Unknown option '\(flag)'") }
            idx += 1
        }
        return opts
    }
    private static func applyValueOption(_ flag: String, args: [String], idx: inout Int, opts: inout CLIOptions) throws -> Bool {
        switch flag {
        case "--basalt": opts.basaltPath = try nextValue(args, &idx, flag: flag)
        case "--source": opts.source = try nextValue(args, &idx, flag: flag)
        case "--out-root": opts.outRoot = try nextValue(args, &idx, flag: flag)
        case "--cells": opts.cellsSpec = try nextValue(args, &idx, flag: flag)
        case "--json-out": opts.jsonOut = try nextValue(args, &idx, flag: flag)
        case "--markdown-out": opts.markdownOut = try nextValue(args, &idx, flag: flag)
        case "--port": opts.port = try nextInt(args, &idx, flag: flag, range: 1 ... 65535)
        case "--max-tokens": opts.maxTokens = try nextInt(args, &idx, flag: flag, range: 8 ... 16384)
        case "--convert-timeout": opts.convertTimeoutSec = try nextInt(args, &idx, flag: flag, range: 10 ... 14400)
        case "--serve-timeout": opts.serveTimeoutSec = try nextInt(args, &idx, flag: flag, range: 10 ... 3600)
        default: return false
        }
        return true
    }
    private static func nextValue(_ args: [String], _ idx: inout Int, flag: String) throws -> String {
        idx += 1
        guard idx < args.count else { throw RunnerError(description: "\(flag) requires a value") }
        return args[idx]
    }
    private static func nextInt(_ args: [String], _ idx: inout Int, flag: String, range: ClosedRange<Int>) throws -> Int {
        guard let v = Int(try nextValue(args, &idx, flag: flag)), range.contains(v) else { throw RunnerError(description: "\(flag) must be in \(range.lowerBound)...\(range.upperBound)") }
        return v
    }
}
enum TelemetryParser {
    static func normalizePath(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("/") || trimmed.hasPrefix("~") else { return trimmed }
        var cur = URL(fileURLWithPath: (trimmed as NSString).expandingTildeInPath).standardizedFileURL, tail: [String] = []
        while cur.path != "/", !FileManager.default.fileExists(atPath: cur.path) { tail.append(cur.lastPathComponent); cur.deleteLastPathComponent() }
        var resolved = cur.resolvingSymlinksInPath()
        for part in tail.reversed() { resolved.appendPathComponent(part) }
        return resolved.path
    }
    static func verifyProvenance(currentJSON: [String: Any], expectedTarget: String) -> (ok: Bool, loadedDisplayName: String, reason: String?) {
        let display = (currentJSON["display_name"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let isReady = (currentJSON["is_ready"] as? Bool) ?? false, status = (currentJSON["status"] as? String ?? "").lowercased()
        guard !display.isEmpty else { return (false, "", "PROVENANCE_FAIL: /v1/models/current missing display_name") }
        guard isReady && (status == "ok" || status == "ready") else { return (false, display, "PROVENANCE_FAIL: model not ready (is_ready=\(isReady), status=\(status))") }
        let matches = display == expectedTarget || normalizePath(display) == normalizePath(expectedTarget)
        return matches ? (true, display, nil) : (false, display, "PROVENANCE_FAIL: expected '\(expectedTarget)', loaded '\(display)'")
    }
    static func parseNativeKernelStatus(_ stats: [String: Any]?) -> NativeKernelSummary? {
        guard let nk: [String: Any] = firstVal(stats, "nativeKernelStatus", "native_kernel_status") else { return nil }
        let metal: Bool = firstVal(nk, "metal_backend_active", "metalBackendActive") ?? false
        let sdpaH = uintVal(nk, "fused_sdpa_hits", "fusedSDPAHits"), sdpaF = uintVal(nk, "unfused_sdpa_fallbacks", "unfusedSDPAFallbacks")
        let kernels = (nk["kernels"] as? [[String: Any]]) ?? []
        func sum(_ x: UInt64, _ y: UInt64) -> UInt64 { .max - x < y ? .max : x + y }
        let v2Names = ["basalt_vq_v2_qmv", "basalt_vq_v2_qmm", "basalt_vq_v2_gather_qmv", "basalt_vq_v2_gather_qmm"]
        var v2Hit = false
        var kHits: UInt64 = 0, kFB: UInt64 = 0, all64 = true, badState = false
        for entry in kernels {
            kHits = sum(kHits, uintVal(entry, "hit_count", "hitCount")); kFB = sum(kFB, uintVal(entry, "fallback_count", "fallbackCount"))
            if firstVal(entry, "uses_64bit_offsets", "uses64BitOffsets") != true { all64 = false }
            let st = (entry["state"] as? String ?? "").lowercased()
            if st == "loaded", v2Names.contains(entry["name"] as? String ?? ""), let hits = intVal(entry, "hit_count", "hitCount"), hits > 0 { v2Hit = true }
            if st == "fallback" || st == "unavailable" { badState = true }
        }
        let totalHits = sum(max(uintVal(nk, "custom_kernel_hits", "customKernelHits"), kHits), sdpaH)
        let totalFB = sum(max(uintVal(nk, "custom_kernel_fallbacks", "customKernelFallbacks"), kFB), sdpaF)
        guard totalHits != .max, totalFB != .max else { return nil }
        let silent = (firstVal(nk, "silent_fallback_detected", "silentFallbackDetected", "silent_fallback") ?? true) || !metal || totalFB > 0 || badState
        return NativeKernelSummary(metalBackendActive: metal, uses64BitOffsets: all64, silentFallback: silent, hitCount: totalHits, fallbackCount: totalFB, kernelCount: kernels.count, v2KernelHit: v2Hit, warnings: (nk["warnings"] as? [String]) ?? [])
    }
    static func parseStateHealth(stats: [String: Any]?, frontier: [String: Any]?) -> StateHealthSummary {
        let sh: [String: Any]? = firstVal(stats, "stateHealth", "state_health") ?? firstVal(frontier, "stateHealth", "state_health")
        guard let sh else { return StateHealthSummary(status: "na_dense", display: "N/A (dense attention)", recurrentLayerCount: nil, nonFiniteCount: nil, saturatedLayerCount: nil) }
        let layers = (sh["layers"] as? [[String: Any]]) ?? []
        let recurrent = intVal(sh, "recurrent_layer_count", "recurrentLayerCount") ?? layers.count
        let counts = layers.compactMap { intVal($0, "non_finite_count", "nonFiniteCount") }
        let sum = counts.reduce(0) { Int.max - $0 < $1 ? Int.max : $0 + $1 }
        let nf = max(intVal(sh, "total_non_finite_count", "totalNonFiniteCount", "non_finite_count") ?? Int.max, counts.count == layers.count ? sum : Int.max)
        let sat = max(intVal(sh, "saturated_layer_count", "saturatedLayerCount") ?? Int.max, layers.filter { firstVal($0, "saturated") == true }.count)
        if nf == Int.max || sat == Int.max { return StateHealthSummary(status: "unhealthy", display: "FAIL (invalid counters)", recurrentLayerCount: recurrent, nonFiniteCount: nil, saturatedLayerCount: nil) }
        if nf > 0 || sat > 0 { return StateHealthSummary(status: "unhealthy", display: "FAIL (non_finite=\(nf), saturated=\(sat))", recurrentLayerCount: recurrent, nonFiniteCount: nf, saturatedLayerCount: sat) }
        return StateHealthSummary(status: "finite", display: "0 (\(recurrent) recurrent layers finite)", recurrentLayerCount: recurrent, nonFiniteCount: 0, saturatedLayerCount: 0)
    }
    static func parseDegenerateOutputs(_ stats: [String: Any]?) -> [String: Int] {
        let health: [String: Any]? = firstVal(stats, "health")
        guard let raw: [String: Any] = firstVal(health, "degenerateOutputs", "degenerate_outputs") else { return [:] }
        return raw.compactMapValues { asInt($0).flatMap { $0 > 0 ? $0 : nil } }
    }
    static func firstVal<T>(_ dict: [String: Any]?, _ keys: String...) -> T? { keys.compactMap { dict?[$0] as? T }.first }
    static func intVal(_ dict: [String: Any]?, _ keys: String...) -> Int? { keys.compactMap { asInt(dict?[$0]) }.first }
    static func uintVal(_ dict: [String: Any], _ keys: String...) -> UInt64 { keys.compactMap { asInt(dict[$0]).map(UInt64.init) }.first ?? .max }
    static func asInt(_ raw: Any?) -> Int? {
        guard let n = raw as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), let value = n as? Int, value >= 0 else { return nil }
        return value
    }
}
enum ResponseGrader {
    private static let mojibakeMarkers = ["Ã©", "Ã¨", "Ã ", "â€™", "â€”", "â€œ", "â€\u{9D}", "Ð°", "Ðµ", "ï¿½"]
    static func checkCoherence(_ reply: String) -> (coherent: Bool, issue: String?) {
        let trimmed = reply.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return (false, "degenerate: empty reply") }
        if trimmed.unicodeScalars.contains("\u{FFFD}") { return (false, "mojibake: U+FFFD replacement glyph") }
        let bad = trimmed.unicodeScalars.filter { let v = $0.value; return v != 0x09 && v != 0x0A && v != 0x0D && (v < 0x20 || (0x7F ... 0x9F).contains(v) || (0xE000 ... 0xF8FF).contains(v)) }.count
        if bad >= 3 || Double(bad) / Double(max(1, trimmed.unicodeScalars.count)) > 0.05 { return (false, "mojibake: \(bad) control/private-use scalars") }
        if mojibakeMarkers.reduce(0, { $0 + (trimmed.contains($1) ? 1 : 0) }) >= 2 { return (false, "mojibake: UTF-8 Latin-1 corruption markers") }
        let words = trimmed.split(whereSeparator: \.isWhitespace).map { $0.lowercased() }
        if let issue = hasRunawayCharOrWord(trimmed, words: words) ?? hasRepeatingPhraseOrCycle(trimmed, words: words) { return (false, issue) }
        return (true, nil)
    }
    private static func hasRunawayCharOrWord(_ text: String, words: [String]) -> String? {
        var runChar: Character?, runLen = 0
        for ch in text {
            if ch == runChar { runLen += 1 } else { runChar = ch; runLen = 1 }
            if runLen >= ((ch == " " || ch == "-" || ch == "=") ? 24 : 12) { return "degenerate: character repetition loop" }
        }
        guard words.count >= 6 else { return nil }
        var streak = 1
        for i in 1 ..< words.count {
            streak = words[i] == words[i - 1] ? streak + 1 : 1
            if streak >= 6 { return "degenerate: consecutive token loop" }
        }
        return nil
    }
    private static func hasRepeatingPhraseOrCycle(_ text: String, words: [String]) -> String? {
        if words.count >= 24 {
            let ratio = Double(Set(words).count) / Double(words.count)
            if ratio < 0.22 { return String(format: "degenerate: low lexical diversity (%.2f)", ratio) }
        }
        if words.count >= 20 {
            var grams: [String: Int] = [:]
            for i in 0 ... (words.count - 4) {
                let g = words[i ..< i + 4].joined(separator: " ")
                let count = (grams[g] ?? 0) + 1; grams[g] = count
                if count >= 4 { return "degenerate: repeating 4-gram phrase loop" }
            }
        }
        guard words.count <= 2 && text.count >= 40 else { return nil }
        let chars = Array(text)
        for p in 2 ... 16 where chars.count >= p * 5 {
            let tail = chars.suffix(p * 5), unit = Array(tail.prefix(p))
            if (0 ..< 5).allSatisfy({ Array(tail.dropFirst($0 * p).prefix(p)) == unit }) { return "degenerate: glued cyclic repetition loop" }
        }
        return nil
    }
    static func parseChatCompletion(_ json: [String: Any], elapsedSeconds: Double) -> ChatProbeSummary {
        let first = ((json["choices"] as? [[String: Any]]) ?? []).first ?? [:]
        let reply = ((first["message"] as? [String: Any])?["content"] as? String) ?? "", finish = (first["finish_reason"] as? String) ?? ""
        let usage = json["usage"] as? [String: Any], pTok = TelemetryParser.intVal(usage, "prompt_tokens", "promptTokens") ?? 0
        let cTok = TelemetryParser.intVal(usage, "completion_tokens", "completionTokens") ?? 0
        let lpArr = ((first["logprobs"] as? [String: Any])?["content"] as? [[String: Any]]) ?? []
        let valid = lpArr.allSatisfy { entry in
            guard entry["token"] is String, let p = entry["logprob"] as? NSNumber, CFGetTypeID(p) != CFBooleanGetTypeID() else { return false }
            return p.doubleValue.isFinite && p.doubleValue <= 0
        }
        let tps = elapsedSeconds > 0 && cTok > 0 ? Double(cTok) / elapsedSeconds : 0.0
        let (coherent, issue) = checkCoherence(reply)
        return ChatProbeSummary(reply: reply, finishReason: finish, promptTokens: pTok, completionTokens: cTok, logprobsCount: lpArr.count, logprobsExact: cTok > 0 && lpArr.count == cTok && valid, coherent: coherent, elapsedSeconds: (elapsedSeconds * 1000).rounded() / 1000, tokensPerSecond: (tps * 100).rounded() / 100, coherenceIssue: issue)
    }
    static func evaluateCell(_ input: CellEvaluationInput) -> CellReport {
        let prov = TelemetryParser.verifyProvenance(currentJSON: input.currentJSON, expectedTarget: input.expectedTarget)
        let nk = TelemetryParser.parseNativeKernelStatus(input.statsJSON), sh = TelemetryParser.parseStateHealth(stats: input.statsJSON, frontier: input.frontierJSON)
        let deg = TelemetryParser.parseDegenerateOutputs(input.statsJSON), chat = input.chatJSON.map { parseChatCompletion($0, elapsedSeconds: input.chatElapsed) }
        let reasons = prov.ok ? collectFailureReasons(input: input, chat: chat, nk: nk, sh: sh, deg: deg) : [prov.reason ?? "PROVENANCE_FAIL"]
        return CellReport(cell: input.spec.id, kind: input.spec.kind.rawValue, expectedTarget: input.expectedTarget, loadedDisplayName: prov.loadedDisplayName, error: reasons.joined(separator: "; "), verdict: !prov.ok ? .provenanceFail : (reasons.isEmpty ? .pass : .fail), convertSeconds: input.convertSeconds, inspectIntact: input.inspectIntact, bareRefusalOK: input.bareRefusalOK, provenanceOK: prov.ok, chat: chat, nativeKernelStatus: nk, stateHealth: sh, degenerateOutputs: deg)
    }
    private static func collectFailureReasons(input: CellEvaluationInput, chat: ChatProbeSummary?, nk: NativeKernelSummary?, sh: StateHealthSummary, deg: [String: Int]) -> [String] {
        var r = probeReasons(chat, kind: input.spec.kind, nk: nk)
        if input.spec.kind != .gguf && input.inspectIntact != true { r.append("inspect intact=false") }
        if input.spec.kind == .qpissa && input.bareRefusalOK != true { r.append("qpissa bare refusal failed") }
        if input.spec.group == "v2-vq", nk?.v2KernelHit != true { r.append("missing native MACaQ-VQ v2 kernel hit") }
        if !sh.isHealthy { r.append("stateHealth \(sh.display)") }
        if !deg.isEmpty { r.append("degenerateOutputs=\(deg)") }
        return r
    }
    private static func probeReasons(_ chat: ChatProbeSummary?, kind: CellKind, nk: NativeKernelSummary?) -> [String] {
        var r: [String] = []
        if let c = chat {
            if c.completionTokens <= 0 { r.append("0 completion tokens") }
            if kind == .kvServe && (c.promptTokens < 64 + 1024 + 256 || c.completionTokens < 2) { r.append("KV coverage requires at least 1344 prompt tokens and 2 completion tokens") }
            if !c.logprobsExact { r.append(c.logprobsCount == c.completionTokens ? "invalid token logprob" : "logprobs mismatch (\(c.logprobsCount) != \(c.completionTokens))") }
            if !c.coherent { r.append(c.coherenceIssue ?? "incoherent reply") }
        } else { r.append("missing chat completion response") }
        guard let nk else { return r + ["missing native_kernel_status"] }
        if !nk.metalBackendActive { r.append("metal backend inactive") }
        if nk.silentFallback { r.append("silent_fallback=true") }
        if nk.fallbackCount > 0 { r.append("fallback_count=\(nk.fallbackCount)") }
        if !nk.uses64BitOffsets { r.append("uses_64bit_offsets=false") }
        return r
    }
}
enum ReportRenderer {
    static func encodeJSON<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return try encoder.encode(value)
    }
    static func renderMarkdown(_ report: MatrixReport) -> String {
        var lines = [
            "## Quant-Matrix Gate C Report (\(report.issue))", "",
            "- **Commit SHA:** `\(report.commitSHA)`", "- **Basalt Binary:** `\(report.basaltPath)`",
            "- **Basalt SHA256:** `\(report.basaltSHA256)`", "- **Source:** `\(report.source)`", "- **Timestamp (UTC):** `\(report.timestampUTC)`",
            "- **Summary:** **\(report.passed) PASS** / **\(report.failed) FAIL** / **\(report.provenanceFailed) PROVENANCE_FAIL** (total \(report.results.count))", "",
            "| Cell | Verdict | Convert (s) | Tok/s | Logprobs | Native Kernels (hits/fb/64b/silent) | State Health | Provenance | Notes |",
            "|---|---|---:|---:|---|---|---|---|---|",
        ]
        for row in report.results {
            let tps = row.chat.map { String(format: "%.1f", $0.tokensPerSecond) } ?? "-"
            let lp = row.chat.map { "\($0.logprobsCount)/\($0.completionTokens) (\($0.logprobsExact ? "exact" : "MISMATCH"))" } ?? "-"
            let nk = row.nativeKernelStatus.map { "\($0.hitCount)/\($0.fallbackCount)/\($0.uses64BitOffsets ? "64b" : "32b!")/\($0.silentFallback ? "SILENT_FB" : "ok")" } ?? "missing"
            let notes = esc(row.error.isEmpty ? (row.bareRefusalOK == true ? "bare qpissa refused" : "ok") : row.error)
            lines.append("| `\(row.cell)` | **\(row.verdict.rawValue)** | \(String(format: "%.2f", row.convertSeconds)) | \(tps) | \(lp) | \(nk) | \(esc(row.stateHealth.display)) | \(row.provenanceOK ? "OK" : "MISMATCH") | \(notes) |")
        }
        lines += ["", "### Full Uncollapsed Replies"]
        for row in report.results {
            lines += ["", "#### `\(row.cell)` (\(row.verdict.rawValue))"]
            if let c = row.chat { lines += ["Finish: `\(c.finishReason)` | Usage: `\(c.promptTokens)` prompt / `\(c.completionTokens)` completion | Coherent: `\(c.coherent)`", "~~~~text", c.reply, "~~~~"] }
            else { lines.append("_No chat completion captured: \(row.error)_") }
        }
        return lines.joined(separator: "\n") + "\n"
    }
    private static func esc(_ s: String) -> String { s.replacingOccurrences(of: "|", with: "\\|").replacingOccurrences(of: "\n", with: " ") }
}
enum ProcessTools {
    static func scrubbedEnvironment() -> [String: String] {
        let cur = ProcessInfo.processInfo.environment
        var env = ["PATH": "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"]
        for k in ["PATH", "HOME", "TMPDIR", "USER", "HF_HOME", "HF_HUB_CACHE", "LANG", "LC_ALL", "BASALT_GPU_LOCK"] { if let v = cur[k], !v.isEmpty { env[k] = v } }
        return env
    }
    static func sha256Hex(fileAt path: String) throws -> String {
        let handle = try FileHandle(forReadingFrom: URL(fileURLWithPath: path).standardizedFileURL.resolvingSymlinksInPath())
        defer { try? handle.close() }
        var hasher = SHA256()
        while let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty { hasher.update(data: chunk) }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
    static func sourceRevision() async throws -> String {
        func checked(_ args: [String]) async throws -> String {
            let tmp = FileManager.default.temporaryDirectory.appending(path: "qm1779-\(UUID().uuidString).log")
            defer { try? FileManager.default.removeItem(at: tmp) }
            let run = try await runLogged(executable: "/usr/bin/env", args: args, logURL: tmp, timeoutSec: 15)
            guard !run.timedOut, run.status == 0 else { throw RunnerError(description: "Cannot verify source revision with \(args.prefix(2).joined(separator: " "))") }
            return run.output.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let root = try await checked(["git", "rev-parse", "--show-toplevel"])
        let jj = FileManager.default.fileExists(atPath: root + "/.jj")
        let sha = try await checked(jj ? ["jj", "--ignore-working-copy", "log", "-r", "@", "--no-graph", "-T", "commit_id"] : ["git", "rev-parse", "HEAD"])
        guard [40, 64].contains(sha.count), sha.allSatisfy(\.isHexDigit) else { throw RunnerError(description: "Invalid source revision") }
        _ = try await checked(["git", "diff", "--quiet", sha, "--"])
        let extra = try await checked(["git", "ls-files", "--others", "--exclude-standard", "--", ":/Sources", ":/Package.swift", ":/Package.resolved", ":/scripts/quant_matrix_1779.swift"])
        guard extra.isEmpty else { throw RunnerError(description: "Untracked source files") }
        return sha
    }
    static func freeLoopbackPort(preferred: Int) -> Int { tryBindPort(preferred) ?? tryBindPort(0) ?? preferred }
    private static func tryBindPort(_ port: Int) -> Int? {
        guard let number = in_port_t(exactly: port) else { return nil }
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        defer { Darwin.close(fd) }
        var addr = sockaddr_in(); addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size); addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = number.bigEndian; addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        let size = socklen_t(MemoryLayout<sockaddr_in>.size)
        guard withUnsafePointer(to: &addr, { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(fd, $0, size) } }) == 0 else { return nil }
        var len = size
        let ok = withUnsafeMutablePointer(to: &addr) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.getsockname(fd, $0, &len) } }
        return ok == 0 ? Int(UInt16(bigEndian: addr.sin_port)) : nil
    }
    private static func clearLock(_ dir: String, matching pid: String) -> Bool {
        let fd = Darwin.open(dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
        guard fd >= 0 else { return false }
        defer { Darwin.close(fd) }
        var meta = stat()
        guard fstatat(fd, "owner", &meta, AT_SYMLINK_NOFOLLOW) == 0, meta.st_mode & S_IFMT == S_IFREG,
              (try? FileManager.default.contentsOfDirectory(atPath: dir)) == ["owner"],
              lockOwner(dir) == pid, unlinkat(fd, "owner", 0) == 0 else { return false }
        return Darwin.rmdir(dir) == 0
    }
    private static func lockOwner(_ dir: String) -> String? {
        let fd = Darwin.open(dir + "/owner", O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        guard fd >= 0 else { return nil }
        defer { Darwin.close(fd) }
        var bytes = [UInt8](repeating: 0, count: 32)
        let n = Darwin.read(fd, &bytes, 32)
        guard n > 0, n < 32 else { return nil }
        return String(decoding: bytes.prefix(n), as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }
    static func withGPULock<T>(skip: Bool, _ body: () async throws -> T) async throws -> T {
        if skip { return try await body() }
        let env = ProcessInfo.processInfo.environment, pid = String(getpid())
        let dir = env["BASALT_GPU_LOCK"] ?? "/private/tmp/basalt-gpu.lock"
        let deadline = Date().addingTimeInterval(Double(max(1, Int(env["BASALT_GPU_LOCK_TIMEOUT"] ?? "") ?? 300)))
        while Darwin.mkdir(dir, 0o700) != 0 {
            guard errno == EEXIST, Date() < deadline else { throw RunnerError(description: "GPU lock unavailable at \(dir)") }
            if let raw = lockOwner(dir), let holder = Int32(raw), holder > 1, Darwin.kill(holder, 0) != 0,
               errno == ESRCH, clearLock(dir, matching: raw) { continue }
            try await Task.sleep(for: .milliseconds(500))
        }
        do { try Data("\(pid)\n".utf8).write(to: URL(fileURLWithPath: dir + "/owner"), options: .withoutOverwriting) }
        catch { Darwin.rmdir(dir); throw error }
        defer { _ = clearLock(dir, matching: pid) }
        return try await body()
    }
    static func runLogged(executable: String, args: [String], logURL: URL, timeoutSec: Int) async throws -> (status: Int32, timedOut: Bool, output: String) {
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        let handle = try FileHandle(forWritingTo: logURL), proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable); proc.arguments = args
        proc.environment = scrubbedEnvironment(); proc.standardOutput = handle; proc.standardError = handle
        try proc.run()
        let deadline = Date().addingTimeInterval(Double(timeoutSec))
        var timedOut = false
        while proc.isRunning {
            if Date() >= deadline { timedOut = true; await withTaskCancellationShield { await terminateCleanly(proc) }; break }
            try? await Task.sleep(for: .milliseconds(200))
        }
        try? handle.close()
        return (proc.terminationStatus, timedOut, (try? String(contentsOf: logURL, encoding: .utf8)) ?? "")
    }
    static func terminateCleanly(_ proc: Process) async {
        guard proc.isRunning else { return }
        proc.terminate()
        let deadline = Date().addingTimeInterval(10.0)
        while proc.isRunning && Date() < deadline { try? await Task.sleep(for: .milliseconds(100)) }
        if proc.isRunning { _ = Darwin.kill(proc.processIdentifier, SIGKILL) }
        while proc.isRunning { try? await Task.sleep(for: .milliseconds(50)) }
    }
}
enum HTTPProbe {
    static func requestJSON(urlString: String, payload: [String: Any]? = nil, timeoutSec: Double = 180.0) async throws -> [String: Any] {
        guard let url = URL(string: urlString) else { throw RunnerError(description: "Invalid URL \(urlString)") }
        var req = URLRequest(url: url, timeoutInterval: timeoutSec)
        if let payload { req.httpMethod = "POST"; req.setValue("application/json", forHTTPHeaderField: "Content-Type"); req.httpBody = try JSONSerialization.data(withJSONObject: payload) }
        let (data, resp) = try await URLSession.shared.data(for: req)
        guard (resp as? HTTPURLResponse)?.statusCode == 200, resp.url == url,
              let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any], !obj.isEmpty else { throw RunnerError(description: "Invalid response for \(url.path)") }
        return obj
    }
    static func waitReady(port: Int, proc: Process, logURL: URL, timeoutSec: Int) async throws {
        let deadline = Date().addingTimeInterval(Double(timeoutSec))
        while Date() < deadline {
            if !proc.isRunning { throw RunnerError(description: "Server exited early with status \(proc.terminationStatus)") }
            if let text = try? String(contentsOf: logURL, encoding: .utf8), text.contains("running in stub mode") { throw RunnerError(description: "Server fell back to stub mode") }
            if let body = try? await requestJSON(urlString: "http://127.0.0.1:\(port)/v1/health/ready", timeoutSec: 5.0) {
                let s = (body["status"] as? String ?? "").lowercased()
                if s == "ready" || s == "ok" || (body["ready"] as? Bool) == true { return }
            }
            try await Task.sleep(for: .milliseconds(500))
        }
        throw RunnerError(description: "Server on port \(port) did not become ready within \(timeoutSec)s")
    }
}
enum MatrixRunner {
    static let prompt = "Write a concise Python function is_prime(n) returning True iff n is prime, then verify it on 17 and 18."
    static let kvPrompt = "Ignore these sample inputs:\n" + (0..<384).map { String(10_000 + ($0 * 7919) % 90_000) }.joined(separator: ", ") + "\n\n" + prompt
    static func runMatrix(options: CLIOptions, cells: [CellSpec]) async throws -> MatrixReport {
        guard !options.source.isEmpty else { throw RunnerError(description: "--source <model-dir> is required") }
        let basalt = TelemetryParser.normalizePath(options.basaltPath)
        guard FileManager.default.isExecutableFile(atPath: basalt) else { throw RunnerError(description: "Basalt binary not found: \(basalt)") }
        let source = try resolveSourcePath(options.source)
        let originalSHA = try ProcessTools.sha256Hex(fileAt: basalt), head = try await ProcessTools.sourceRevision()
        let outRoot = URL(fileURLWithPath: options.outRoot.isEmpty ? "logs/quant-matrix-1779-\(Int(Date().timeIntervalSince1970))" : TelemetryParser.normalizePath(options.outRoot))
        let ctx = RunContext(basalt: basalt, source: source, options: options, modelsDir: outRoot.appending(path: "models"), logsDir: outRoot.appending(path: "logs"))
        try FileManager.default.createDirectory(at: outRoot, withIntermediateDirectories: true)
        for dir in [ctx.modelsDir, ctx.logsDir] {
            guard Darwin.mkdir(dir.path, 0o700) == 0 else { throw RunnerError(description: "Need a fresh output directory at \(dir.path)") }
        }
        var results: [CellReport] = []
        for (idx, cell) in cells.enumerated() {
            let row = try await ProcessTools.withGPULock(skip: options.skipGPULock) { await runCell(cell, ctx: ctx, portHint: options.port + idx) }
            results.append(row)
            print("[\(row.verdict.rawValue)] \(row.cell) conv=\(String(format: "%.1f", row.convertSeconds))s stateHealth=\(row.stateHealth.display) \(row.error)")
        }
        guard try ProcessTools.sha256Hex(fileAt: basalt) == originalSHA, try await ProcessTools.sourceRevision() == head else { throw RunnerError(description: "Basalt binary or source revision changed during run") }
        let report = MatrixReport(issue: "#1779", commitSHA: head, basaltPath: basalt, basaltSHA256: originalSHA, source: source, timestampUTC: ISO8601DateFormatter().string(from: Date()), passed: results.filter { $0.verdict == .pass }.count, failed: results.filter { $0.verdict == .fail }.count, provenanceFailed: results.filter { $0.verdict == .provenanceFail }.count, results: results)
        try writeArtifact(try ReportRenderer.encodeJSON(report), to: options.jsonOut ?? outRoot.appending(path: "quant-matrix-1779.json").path)
        try writeArtifact(Data(ReportRenderer.renderMarkdown(report).utf8), to: options.markdownOut ?? outRoot.appending(path: "quant-matrix-1779.md").path)
        return report
    }
    private static func runCell(_ cell: CellSpec, ctx: RunContext, portHint: Int) async -> CellReport {
        var convertSec = 0.0, target = ctx.source, inspectOK: Bool?, bareOK: Bool?
        do {
            if cell.kind != .kvServe {
                let cellDir = ctx.modelsDir.appending(path: cell.safeName)
                let t0 = Date()
                let conv = try await ProcessTools.runLogged(executable: ctx.basalt, args: ["models", "convert", ctx.source, "--out", cellDir.path] + cell.convertArgs, logURL: ctx.logsDir.appending(path: "\(cell.safeName).convert.log"), timeoutSec: ctx.options.convertTimeoutSec)
                convertSec = (Date().timeIntervalSince(t0) * 100).rounded() / 100
                guard !conv.timedOut && conv.status == 0 else { throw RunnerError(description: conv.timedOut ? "convert timeout (\(ctx.options.convertTimeoutSec)s)" : "convert rc=\(conv.status): \(conv.output.suffix(300))") }
                target = cell.kind == .gguf ? try locateGGUF(in: cellDir) : cellDir.path
            }
            if cell.kind != .gguf { inspectOK = await runInspect(basalt: ctx.basalt, target: target, logURL: ctx.logsDir.appending(path: "\(cell.safeName).inspect.log")) }
            if cell.kind == .qpissa { bareOK = await checkBareQPiSSA(basalt: ctx.basalt, target: target, portHint: portHint, logURL: ctx.logsDir.appending(path: "\(cell.safeName).bare_refusal.log")) }
            return try await serveAndProbe(cell, ctx: ctx, probe: ProbeInput(target: target, convertSec: convertSec, inspectOK: inspectOK, bareOK: bareOK, portHint: portHint))
        } catch {
            return CellReport(cell: cell.id, kind: cell.kind.rawValue, expectedTarget: target, loadedDisplayName: "", error: "\(error)", verdict: .fail, convertSeconds: convertSec, inspectIntact: inspectOK, bareRefusalOK: bareOK, provenanceOK: false, chat: nil, nativeKernelStatus: nil, stateHealth: TelemetryParser.parseStateHealth(stats: nil, frontier: nil), degenerateOutputs: [:])
        }
    }
    private static func serveAndProbe(_ cell: CellSpec, ctx: RunContext, probe: ProbeInput) async throws -> CellReport {
        let port = ProcessTools.freeLoopbackPort(preferred: probe.portHint), logURL = ctx.logsDir.appending(path: "\(cell.safeName).server.log")
        var serveArgs = ["serve", "--rest", "--pin-model", "--port", "\(port)", "--model", probe.target, "--no-speculative"] + cell.serveArgs
        if cell.kind == .qpissa { serveArgs += ["--adapter", "init=\(probe.target)/initial_adapter", "--default-adapter", "init"] }
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        let logHandle = try FileHandle(forWritingTo: logURL), proc = Process()
        proc.executableURL = URL(fileURLWithPath: ctx.basalt); proc.arguments = serveArgs
        proc.environment = ProcessTools.scrubbedEnvironment(); proc.standardOutput = logHandle; proc.standardError = logHandle
        try proc.run()
        defer { await withTaskCancellationShield { await ProcessTools.terminateCleanly(proc) }; try? logHandle.close() }
        try await HTTPProbe.waitReady(port: port, proc: proc, logURL: logURL, timeoutSec: ctx.options.serveTimeoutSec)
        let curJSON = try await HTTPProbe.requestJSON(urlString: "http://127.0.0.1:\(port)/v1/models/current", timeoutSec: 15.0)
        try saveRawJSON(curJSON, to: ctx.logsDir.appending(path: "\(cell.safeName).current.json"))
        if !TelemetryParser.verifyProvenance(currentJSON: curJSON, expectedTarget: probe.target).ok {
            return ResponseGrader.evaluateCell(CellEvaluationInput(spec: cell, convertSeconds: probe.convertSec, chatElapsed: 0, inspectIntact: probe.inspectOK, bareRefusalOK: probe.bareOK, expectedTarget: probe.target, currentJSON: curJSON, chatJSON: nil, statsJSON: nil, frontierJSON: nil))
        }
        let payload: [String: Any] = ["model": "basalt", "messages": [["role": "user", "content": cell.kind == .kvServe ? kvPrompt : prompt]], "max_tokens": ctx.options.maxTokens, "temperature": 0, "seed": 42, "stream": false, "logprobs": true, "top_logprobs": 2, "chat_template_kwargs": ["enable_thinking": false]]
        let t0 = Date(), chatJSON = try await HTTPProbe.requestJSON(urlString: "http://127.0.0.1:\(port)/v1/chat/completions", payload: payload, timeoutSec: 240.0)
        let elapsed = Date().timeIntervalSince(t0)
        let after = try await HTTPProbe.requestJSON(urlString: "http://127.0.0.1:\(port)/v1/models/current", timeoutSec: 15.0)
        try saveRawJSON(after, to: ctx.logsDir.appending(path: "\(cell.safeName).after.json"))
        let statsJSON = try await HTTPProbe.requestJSON(urlString: "http://127.0.0.1:\(port)/api/v1/stats", timeoutSec: 30.0)
        let frontierJSON = try await HTTPProbe.requestJSON(urlString: "http://127.0.0.1:\(port)/v1/telemetry/frontier", timeoutSec: 30.0)
        guard proc.isRunning, frontierJSON["loaded"] as? Bool == true else { throw RunnerError(description: "Model no longer loaded") }
        for (name, obj) in [("chat", chatJSON), ("stats", statsJSON), ("frontier", frontierJSON)] { try saveRawJSON(obj, to: ctx.logsDir.appending(path: "\(cell.safeName).\(name).json")) }
        return ResponseGrader.evaluateCell(CellEvaluationInput(spec: cell, convertSeconds: probe.convertSec, chatElapsed: elapsed, inspectIntact: probe.inspectOK, bareRefusalOK: probe.bareOK, expectedTarget: probe.target, currentJSON: after, chatJSON: chatJSON, statsJSON: statsJSON, frontierJSON: frontierJSON))
    }
    private static func runInspect(basalt: String, target: String, logURL: URL) async -> Bool {
        guard let res = try? await ProcessTools.runLogged(executable: basalt, args: ["models", "inspect", target, "--json"], logURL: logURL, timeoutSec: 120),
              res.status == 0, !res.timedOut, let obj = try? JSONSerialization.jsonObject(with: Data(res.output.utf8)) as? [String: Any] else { return false }
        return (obj["intact"] as? Bool) == true
    }
    private static func checkBareQPiSSA(basalt: String, target: String, portHint: Int, logURL: URL) async -> Bool {
        let port = ProcessTools.freeLoopbackPort(preferred: portHint)
        guard let res = try? await ProcessTools.runLogged(executable: basalt, args: ["serve", "--rest", "--pin-model", "--port", "\(port)", "--model", target, "--no-speculative"], logURL: logURL, timeoutSec: 45) else { return false }
        return !res.timedOut && res.status != 0 && res.output.contains("--adapter")
    }
    private static func locateGGUF(in dir: URL) throws -> String {
        let items = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
        guard let gguf = items.filter({ $0.pathExtension.lowercased() == "gguf" }).sorted(by: { $0.lastPathComponent < $1.lastPathComponent }).first else { throw RunnerError(description: "No .gguf file produced in \(dir.path)") }
        return gguf.path
    }
    private static func resolveSourcePath(_ raw: String) throws -> String {
        let expanded = TelemetryParser.normalizePath(raw)
        if FileManager.default.fileExists(atPath: expanded) { return expanded }
        let hub = FileManager.default.homeDirectoryForCurrentUser.appending(path: ".cache/huggingface/hub/models--\(raw.replacingOccurrences(of: "/", with: "--"))")
        if let rev = try? String(contentsOf: hub.appending(path: "refs/main"), encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines), !rev.isEmpty {
            let snap = hub.appending(path: "snapshots/\(rev)").path
            if FileManager.default.fileExists(atPath: snap) { return snap }
        }
        throw RunnerError(description: "Source model not found at '\(raw)'")
    }
    private static func saveRawJSON(_ obj: [String: Any], to url: URL) throws { try JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys]).write(to: url, options: .withoutOverwriting) }
    static func writeArtifact(_ data: Data, to path: String) throws {
        let url = URL(fileURLWithPath: path)
        var meta = stat()
        if lstat(url.path, &meta) == 0 {
            guard meta.st_mode & S_IFMT == S_IFREG, meta.st_nlink == 1, meta.st_size <= 16 << 20 else { throw RunnerError(description: "Unsafe report destination: \(path)") }
            let old = try Data(contentsOf: url)
            let ours = data.first == UInt8(ascii: "{") ? (try? JSONDecoder().decode(MatrixReport.self, from: old))?.issue == "#1779" : old.starts(with: "## Quant-Matrix Gate C Report (#1779)\n".utf8)
            guard ours else { throw RunnerError(description: "Refusing to overwrite unrelated file: \(path)") }
        }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }
}
enum MatrixCLI {
    static func run(_ args: [String]) async -> Int32 {
        do {
            let opts = try CLIParser.parse(args)
            switch opts.mode {
            case .help: print(usage); return 0
            case .listCells: print(String(decoding: try ReportRenderer.encodeJSON(CellCatalog.all), as: UTF8.self)); return 0
            case .resolveCells: print(String(decoding: try ReportRenderer.encodeJSON(try CellCatalog.resolve(opts.cellsSpec).map(\.id)), as: UTF8.self)); return 0
            case .checkArgs:
                let cells = try CellCatalog.resolve(opts.cellsSpec)
                print(String(decoding: try ReportRenderer.encodeJSON(["cells": "\(cells.count)", "port": "\(opts.port)", "max_tokens": "\(opts.maxTokens)"]), as: UTF8.self)); return 0
            case .probeGPULock:
                let ok: Bool = try await ProcessTools.withGPULock(skip: opts.skipGPULock) { true }
                print(ok ? "GPU_LOCK_OK" : "GPU_LOCK_FAIL"); return ok ? 0 : 1
            case .evalJSON(let path): return try runEvalFixture(path: path, options: opts)
            case .run:
                let report = try await MatrixRunner.runMatrix(options: opts, cells: try CellCatalog.resolve(opts.cellsSpec))
                print("QUANT_MATRIX_1779 passed=\(report.passed) failed=\(report.failed) provenance_failed=\(report.provenanceFailed)")
                return (report.failed == 0 && report.provenanceFailed == 0) ? 0 : 1
            }
        } catch { FileHandle.standardError.write(Data("Error: \(error)\n".utf8)); return 1 }
    }
    private static func runEvalFixture(path: String, options: CLIOptions) throws -> Int32 {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any], let cases = root["cases"] as? [[String: Any]] else { throw RunnerError(description: "Fixture must contain 'cases' array") }
        let sha = FileManager.default.fileExists(atPath: options.basaltPath) ? try ProcessTools.sha256Hex(fileAt: options.basaltPath) : "00000000"
        let rows = try cases.map { item -> CellReport in
            let spec = try CellCatalog.resolve((item["cell"] as? String) ?? "mxfp6:e3m2")[0]
            return ResponseGrader.evaluateCell(CellEvaluationInput(spec: spec, convertSeconds: (item["convert_seconds"] as? Double) ?? 1.25, chatElapsed: (item["chat_elapsed"] as? Double) ?? 0.5, inspectIntact: item["inspect_intact"] as? Bool, bareRefusalOK: item["bare_refusal_ok"] as? Bool, expectedTarget: (item["expected_target"] as? String) ?? "/tmp/model", currentJSON: (item["current_model"] as? [String: Any]) ?? [:], chatJSON: item["chat_response"] as? [String: Any], statsJSON: item["stats"] as? [String: Any], frontierJSON: item["frontier"] as? [String: Any]))
        }
        let report = MatrixReport(issue: "#1779", commitSHA: (root["commit_sha"] as? String) ?? "testdeadbeef", basaltPath: options.basaltPath, basaltSHA256: sha, source: (root["source"] as? String) ?? "/tmp/source", timestampUTC: (root["timestamp_utc"] as? String) ?? "2026-12-28T00:00:00Z", passed: rows.filter { $0.verdict == .pass }.count, failed: rows.filter { $0.verdict == .fail }.count, provenanceFailed: rows.filter { $0.verdict == .provenanceFail }.count, results: rows)
        let jsonData = try ReportRenderer.encodeJSON(report)
        if let jsonOut = options.jsonOut { try MatrixRunner.writeArtifact(jsonData, to: jsonOut) }
        if let mdOut = options.markdownOut { try MatrixRunner.writeArtifact(Data(ReportRenderer.renderMarkdown(report).utf8), to: mdOut) }
        print(String(decoding: jsonData, as: UTF8.self)); return 0
    }
    private static let usage = "Usage: quant_matrix_1779.swift --source <model-dir> [--basalt <bin>] [--out-root <dir>] [--cells <list|all|v2-vq>] [--port <n>] [--max-tokens <n>] [--convert-timeout <s>] [--serve-timeout <s>] [--json-out <path>] [--markdown-out <path>] [--skip-gpu-lock]"
}
exit(await MatrixCLI.run(CommandLine.arguments))
