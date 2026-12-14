#!/usr/bin/env swift
import Foundation

struct RuleSpec: Sendable {
    let id: String
    let category: String
    let pattern: String
    let excludeForkConvergence: Bool
}

struct HitRecord: Codable, Sendable {
    let id: String
    let category: String
    let fileCount: Int
    let matchCount: Int
    let files: [String]
}

struct PackagePinStatus: Codable, Sendable {
    let mlxSwiftLine: String?
    let mlxSwiftLmLine: String?
    let usesForkURL: Bool
    let usesRevisionPin: Bool
}

struct ForkDeltaReport: Codable, Sendable {
    let packagePins: PackagePinStatus
    let absorbedRegressions: [HitRecord]
    let remainingBlockers: [HitRecord]
    let upstreamedInMain: [HitRecord]
    let totalSourceFilesScanned: Int
    let passed: Bool
}

let absorbedRules: [RuleSpec] = [
    RuleSpec(id: "prefillAllButTail", category: "absorbed", pattern: #"(?<!\.)\bprefillAllButTail\b"#, excludeForkConvergence: true),
    RuleSpec(id: "sigmoidBiasRouterTopK", category: "absorbed", pattern: #"\bsigmoidBiasRouterTopK\b"#, excludeForkConvergence: false),
    RuleSpec(id: "legacyUserInfoKeys", category: "absorbed", pattern: #"\"basalt\.(?:mtpDrafter|batch|ringSession)\""#, excludeForkConvergence: false),
    RuleSpec(id: "directModelContextUserInfo", category: "absorbed", pattern: #"\buserInfo\["#, excludeForkConvergence: true),
]

let blockerRules: [RuleSpec] = [
    RuleSpec(id: "performEvaluating", category: "concurrency_eval", pattern: #"\bperformEvaluating\b"#, excludeForkConvergence: false),
    RuleSpec(id: "performSending", category: "concurrency_eval", pattern: #"\bperformSending\b"#, excludeForkConvergence: false),
    RuleSpec(id: "SelfSerializingTokenIterator", category: "concurrency_eval", pattern: #"\bSelfSerializingTokenIterator\b"#, excludeForkConvergence: false),
    RuleSpec(id: "languageModelEvaluating", category: "concurrency_eval", pattern: #"\.evaluating\s*\{"#, excludeForkConvergence: false),
    RuleSpec(id: "ForwardProbe", category: "forward_probe", pattern: #"\bForwardProbe\b"#, excludeForkConvergence: false),
    RuleSpec(id: "withForwardProbe", category: "forward_probe", pattern: #"\bwithForwardProbe\b"#, excludeForkConvergence: false),
    RuleSpec(id: "currentForwardProbe", category: "forward_probe", pattern: #"\bcurrentForwardProbe\b"#, excludeForkConvergence: false),
    RuleSpec(id: "UntracedModule", category: "compiled_trace", pattern: #"\bUntracedModule\b"#, excludeForkConvergence: false),
    RuleSpec(id: "KVCacheStorage", category: "kv_cache_and_rounds", pattern: #"\bKVCacheStorage\b"#, excludeForkConvergence: false),
    RuleSpec(id: "KVCacheRound", category: "kv_cache_and_rounds", pattern: #"\bKVCacheRound\b"#, excludeForkConvergence: false),
    RuleSpec(id: "requiresAttentionThroughCache", category: "kv_cache_and_rounds", pattern: #"\brequiresAttentionThroughCache\b"#, excludeForkConvergence: false),
    RuleSpec(id: "MTPDrafterModel", category: "mtp_speculative", pattern: #"\bMTPDrafterModel\b"#, excludeForkConvergence: false),
    RuleSpec(id: "MTPDraftInput", category: "mtp_speculative", pattern: #"\bMTPDraftInput\b"#, excludeForkConvergence: false),
    RuleSpec(id: "MTPPrefillInput", category: "mtp_speculative", pattern: #"\bMTPPrefillInput\b"#, excludeForkConvergence: false),
    RuleSpec(id: "MTPCommitInput", category: "mtp_speculative", pattern: #"\bMTPCommitInput\b"#, excludeForkConvergence: false),
    RuleSpec(id: "draftWidthCost", category: "mtp_speculative", pattern: #"\bdraftWidthCost\b"#, excludeForkConvergence: false),
    RuleSpec(id: "maximumBlockSize", category: "mtp_speculative", pattern: #"\bmaximumBlockSize\b"#, excludeForkConvergence: false),
    RuleSpec(id: "useDraftHead", category: "mtp_speculative", pattern: #"\buseDraftHead\b"#, excludeForkConvergence: false),
    RuleSpec(id: "maximumNativeTargetCacheRewind", category: "mtp_speculative", pattern: #"\bmaximumNativeTargetCacheRewind\b"#, excludeForkConvergence: false),
    RuleSpec(id: "BasaltModelContextSeam", category: "model_context_seams", pattern: #"\bBasaltModelContextSeam\b"#, excludeForkConvergence: false),
    RuleSpec(id: "modelContextProbe", category: "model_context_seams", pattern: #"(?:context\.probe(?:\s*[!=]=|\s*\))|\bmodelContext\.probe\b)"#, excludeForkConvergence: false),
    RuleSpec(id: "lastRowLogitsOnly", category: "prefill_and_user_input", pattern: #"\blastRowLogitsOnly\b"#, excludeForkConvergence: false),
    RuleSpec(id: "maxSoftTokens", category: "prefill_and_user_input", pattern: #"\bmaxSoftTokens\b"#, excludeForkConvergence: false),
    RuleSpec(id: "beforeMicroBatch", category: "prefill_and_user_input", pattern: #"\bbeforeMicroBatch\b"#, excludeForkConvergence: false),
    RuleSpec(id: "MLAConfig", category: "quantization_and_mla", pattern: #"\bMLAConfig\b"#, excludeForkConvergence: false),
    RuleSpec(id: "MLAProjections", category: "quantization_and_mla", pattern: #"\bMLAProjections\b"#, excludeForkConvergence: false),
    RuleSpec(id: "MultiLinear", category: "quantization_and_mla", pattern: #"\bMultiLinear\b"#, excludeForkConvergence: false),
    RuleSpec(id: "QuantizedSwitchLinearGlobalScale", category: "quantization_and_mla", pattern: #"QuantizedSwitchLinear\([^)]*globalScale"#, excludeForkConvergence: false),
    RuleSpec(id: "latentKVCache", category: "quantization_and_mla", pattern: #"\blatentKVCache\b"#, excludeForkConvergence: false),
    RuleSpec(id: "perLayerIgnoredKeys", category: "quantization_and_mla", pattern: #"\bignoredKeys\b"#, excludeForkConvergence: false),
    RuleSpec(id: "LFM3Audio", category: "fork_only_models", pattern: #"\bLFM3(?:Audio|AudioConfiguration|AudioFeatureExtractor|Omni|OmniConfiguration)\b"#, excludeForkConvergence: false),
]

let upstreamedRules: [RuleSpec] = [
    RuleSpec(id: "LFM3Text", category: "upstreamed_in_main", pattern: #"\bLFM3(?:Model|Configuration)\b"#, excludeForkConvergence: false),
    RuleSpec(id: "ConvolutionStatesCache", category: "upstreamed_in_main", pattern: #"\bConvolutionStatesCache\b"#, excludeForkConvergence: false),
    RuleSpec(id: "inklingFormat", category: "upstreamed_in_main", pattern: #"\.inkling\b"#, excludeForkConvergence: false),
]

func parsePackagePins(at root: URL) -> PackagePinStatus {
    let packageURL = root.appending(path: "Package.swift")
    guard let text = try? String(contentsOf: packageURL, encoding: .utf8) else {
        return PackagePinStatus(mlxSwiftLine: nil, mlxSwiftLmLine: nil, usesForkURL: false, usesRevisionPin: false)
    }
    let lines = text.split(whereSeparator: \.isNewline).map(String.init)
    let swiftLine = lines.first { $0.contains("mlx-swift\"") || $0.contains("mlx-swift.git") }?
        .trimmingCharacters(in: .whitespaces)
    let lmLine = lines.first { $0.contains("mlx-swift-lm") }?
        .trimmingCharacters(in: .whitespaces)
    let usesFork = [swiftLine, lmLine].compactMap { $0 }.contains { $0.contains("goodmai/mlx-") }
    let usesRev = [swiftLine, lmLine].compactMap { $0 }.contains { $0.contains("revision:") }
    return PackagePinStatus(mlxSwiftLine: swiftLine, mlxSwiftLmLine: lmLine, usesForkURL: usesFork, usesRevisionPin: usesRev)
}

func swiftFiles(under directory: URL) -> [URL] {
    let fm = FileManager.default
    guard let enumerator = fm.enumerator(at: directory, includingPropertiesForKeys: [.isRegularFileKey]) else {
        return []
    }
    var urls: [URL] = []
    for case let url as URL in enumerator where url.pathExtension == "swift" {
        urls.append(url)
    }
    return urls.sorted { $0.path < $1.path }
}

func evaluateRules(
    _ rules: [RuleSpec],
    files: [(relativePath: String, content: String)],
    includeZeroMatches: Bool
) -> [HitRecord] {
    var records: [HitRecord] = []
    for rule in rules {
        let regex = try! NSRegularExpression(pattern: rule.pattern)
        var matchedFiles: [String] = []
        var totalMatches = 0
        for file in files {
            if rule.excludeForkConvergence, file.relativePath.contains("/ForkConvergence/") {
                continue
            }
            let ns = file.content as NSString
            let count = regex.numberOfMatches(in: file.content, range: NSRange(location: 0, length: ns.length))
            if count > 0 {
                matchedFiles.append(file.relativePath)
                totalMatches += count
            }
        }
        if includeZeroMatches || totalMatches > 0 {
            records.append(HitRecord(
                id: rule.id,
                category: rule.category,
                fileCount: matchedFiles.count,
                matchCount: totalMatches,
                files: matchedFiles
            ))
        }
    }
    return records
}

func importsMlxSwiftLM(_ sourceText: String) -> Bool {
    sourceText.contains("import MLXLMCommon")
        || sourceText.contains("import MLXLLM")
        || sourceText.contains("import MLXVLM")
        || sourceText.contains("import MLXEmbedders")
        || sourceText.contains("import MLXRerankers")
        || sourceText.contains("import MLXGuidedGeneration")
        || sourceText.contains("import MLXHuggingFace")
}

func auditWorkspace(root: URL, requireUpstreamPackage: Bool) -> ForkDeltaReport {
    let pins = parsePackagePins(at: root)
    let sourcesDir = root.appending(path: "Sources")
    let urls = swiftFiles(under: sourcesDir)
    let rootPath = root.standardizedFileURL.path
    let allFiles: [(String, String)] = urls.compactMap { url in
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
        let full = url.standardizedFileURL.path
        let rel = full.hasPrefix(rootPath + "/") ? String(full.dropFirst(rootPath.count + 1)) : url.lastPathComponent
        return (rel, text)
    }
    let mlxFiles = allFiles.filter { importsMlxSwiftLM($0.1) }
    let absorbed = evaluateRules(absorbedRules, files: allFiles, includeZeroMatches: false)
    let blockers = evaluateRules(blockerRules, files: mlxFiles, includeZeroMatches: true)
    let upstreamed = evaluateRules(upstreamedRules, files: mlxFiles, includeZeroMatches: true)
    let packageOK = !requireUpstreamPackage || (!pins.usesForkURL && !pins.usesRevisionPin)
    let passed = absorbed.isEmpty && packageOK
    return ForkDeltaReport(
        packagePins: pins,
        absorbedRegressions: absorbed,
        remainingBlockers: blockers,
        upstreamedInMain: upstreamed,
        totalSourceFilesScanned: allFiles.count,
        passed: passed
    )
}

func printHumanReport(_ report: ForkDeltaReport) {
    print("mlx-swift-lm Fork Convergence Audit (\(report.totalSourceFilesScanned) source file(s) scanned)")
    print("  Package.swift mlx-swift-lm: \(report.packagePins.mlxSwiftLmLine ?? "<missing>")")
    print("  Fork URL present: \(report.packagePins.usesForkURL) | Revision pin present: \(report.packagePins.usesRevisionPin)")
    if report.absorbedRegressions.isEmpty {
        print("  Absorbed fork symbols in Sources/: 0 regressions")
    } else {
        print("  ABSORBED SYMBOL REGRESSIONS:")
        for hit in report.absorbedRegressions {
            print("    - \(hit.id): \(hit.matchCount) hit(s) in \(hit.files.joined(separator: ", "))")
        }
    }
    let activeBlockers = report.remainingBlockers.filter { $0.fileCount > 0 }
    print("  Remaining fork-only blockers in Sources/: \(activeBlockers.count) active symbol rule(s)")
    for hit in activeBlockers {
        print("    - [\(hit.category)] \(hit.id): \(hit.fileCount) file(s), \(hit.matchCount) hit(s)")
    }
    let activeUpstreamed = report.upstreamedInMain.filter { $0.fileCount > 0 }
    print("  Already upstream on ml-explore/mlx-swift-lm main: \(activeUpstreamed.count) symbol rule(s)")
    for hit in activeUpstreamed {
        print("    - \(hit.id): \(hit.fileCount) file(s), \(hit.matchCount) hit(s)")
    }
}

func runSelfTest() -> Int32 {
    let fm = FileManager.default
    let temp = fm.temporaryDirectory.appending(path: "fork-delta-selftest-\(UUID().uuidString)")
    defer { try? fm.removeItem(at: temp) }
    let sources = temp.appending(path: "Sources/BasaltInference")
    let forkDir = sources.appending(path: "ForkConvergence")
    try! fm.createDirectory(at: forkDir, withIntermediateDirectories: true)
    try! """
    .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.33.0"),
    .package(url: "https://github.com/ml-explore/mlx-swift-lm", from: "3.33.0"),
    """.write(to: temp.appending(path: "Package.swift"), atomically: true, encoding: .utf8)
    try! "let x = BasaltChunkedPrefill.prefillAllButTail\n".write(
        to: sources.appending(path: "Clean.swift"), atomically: true, encoding: .utf8)
    try! "extension ModelContext { var v: Int? { get { userInfo[\"k\"] as? Int } set { userInfo[\"k\"] = newValue } } }\n".write(
        to: forkDir.appending(path: "Seam.swift"), atomically: true, encoding: .utf8)
    let cleanReport = auditWorkspace(root: temp, requireUpstreamPackage: true)
    guard cleanReport.passed, cleanReport.absorbedRegressions.isEmpty else {
        fputs("FAIL self-test clean workspace\n", stderr)
        return 1
    }
    try! "let bad = sigmoidBiasRouterTopK(x)\n".write(
        to: sources.appending(path: "Dirty.swift"), atomically: true, encoding: .utf8)
    let dirtyReport = auditWorkspace(root: temp, requireUpstreamPackage: true)
    guard !dirtyReport.passed, dirtyReport.absorbedRegressions.map(\.id) == ["sigmoidBiasRouterTopK"] else {
        fputs("FAIL self-test dirty workspace\n", stderr)
        return 1
    }
    print("check_fork_delta self-test passed.")
    return 0
}

let args = Array(CommandLine.arguments.dropFirst())
if args.contains("--self-test") {
    exit(runSelfTest())
}

var rootPath = FileManager.default.currentDirectoryPath
var jsonOutput = false
var requireUpstream = false
var index = 0
while index < args.count {
    switch args[index] {
    case "--root":
        index += 1
        if index < args.count { rootPath = args[index] }
    case "--json":
        jsonOutput = true
    case "--require-upstream-package":
        requireUpstream = true
    default:
        break
    }
    index += 1
}

let report = auditWorkspace(root: URL(fileURLWithPath: rootPath), requireUpstreamPackage: requireUpstream)
if jsonOutput {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(report)
    print(String(decoding: data, as: UTF8.self))
} else {
    printHumanReport(report)
}
exit(report.passed ? 0 : 1)
