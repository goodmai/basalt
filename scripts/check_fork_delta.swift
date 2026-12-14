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

struct PRBucketSpec: Sendable {
    let id: String
    let title: String
    let action: String
    let ruleIDs: [String]
    let upstreamTargetFiles: [String]
    let stagedBranch: String?
    let defaultBlockedReason: String?
}

struct ForkConvergenceShimStatus: Codable, Sendable {
    let presentShims: [String]
    let hasMLAShim: Bool
    let hasCacheRoundAdapter: Bool
    let hasEvalAndTraceSeam: Bool
}

struct PRBucketReport: Codable, Sendable {
    let id: String
    let title: String
    let action: String
    let status: String
    let readinessReason: String
    let stagedBranch: String?
    let upstreamTargetFiles: [String]
    let ruleIDs: [String]
    let basaltFiles: [String]
    let nonShimBasaltFiles: [String]
    let fileCount: Int
    let nonShimFileCount: Int
    let matchCount: Int
    let nonShimMatchCount: Int
}

struct PRReadinessReport: Codable, Sendable {
    let packagePins: PackagePinStatus
    let forkConvergenceShims: ForkConvergenceShimStatus
    let prBuckets: [PRBucketReport]
    let readyCount: Int
    let blockedCount: Int
    let totalActiveBlockerMatches: Int
    let unmappedBlockerRules: [String]
    let absorbedRegressions: [HitRecord]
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

let prBucketSpecs: [PRBucketSpec] = [
    PRBucketSpec(id: "untraced-module", title: "PR-1: CompiledTrace UntracedModule eager fallback", action: "upstream_pr",
                 ruleIDs: ["UntracedModule"], upstreamTargetFiles: ["Libraries/MLXLMCommon/CompiledTrace.swift"],
                 stagedBranch: "origin/upstream/untraced-module", defaultBlockedReason: nil),
    PRBucketSpec(id: "rerank-microbatch-yield", title: "PR-2: RerankExecutionOptions.beforeMicroBatch cooperative yield", action: "upstream_pr",
                 ruleIDs: ["beforeMicroBatch"],
                 upstreamTargetFiles: ["Libraries/MLXLMCommon/Reranker.swift", "Libraries/MLXEmbedders/Reranker.swift"],
                 stagedBranch: "origin/upstream/rerank-microbatch-yield", defaultBlockedReason: nil),
    PRBucketSpec(id: "kv-public-rounds", title: "PR-3: Public KVCacheStorage & KVCacheRound staged round API", action: "upstream_or_absorb",
                 ruleIDs: ["KVCacheStorage", "KVCacheRound"],
                 upstreamTargetFiles: ["Libraries/MLXLMCommon/KVCachePlan.swift", "Libraries/MLXLMCommon/KVCacheRound.swift"],
                 stagedBranch: "origin/upstream/public-kv-rounds", defaultBlockedReason: nil),
    PRBucketSpec(id: "kv-attention-through-cache", title: "PR-4: KVCacheAttentionProtocol.requiresAttentionThroughCache", action: "upstream_pr",
                 ruleIDs: ["requiresAttentionThroughCache"],
                 upstreamTargetFiles: ["Libraries/MLXLMCommon/KVCache.swift", "Libraries/MLXLLM/Models/Gemma4Text.swift", "Libraries/MLXVLM/Models/Gemma4.swift"],
                 stagedBranch: nil, defaultBlockedReason: nil),
    PRBucketSpec(id: "eval-serialization", title: "PR-5: LanguageModel.evaluating, performSending & ModelContainer.performEvaluating", action: "upstream_pr",
                 ruleIDs: ["performEvaluating", "performSending", "SelfSerializingTokenIterator", "languageModelEvaluating"],
                 upstreamTargetFiles: ["Libraries/MLXLMCommon/Evaluate.swift", "Libraries/MLXLMCommon/ModelContainer.swift"],
                 stagedBranch: nil, defaultBlockedReason: nil),
    PRBucketSpec(id: "prefill-last-row-logits", title: "PR-6: PrefillParameters.lastRowLogitsOnly Gemma 4 shared-layer pruning", action: "upstream_pr",
                 ruleIDs: ["lastRowLogitsOnly"],
                 upstreamTargetFiles: ["Libraries/MLXLMCommon/PrefillParameters.swift", "Libraries/MLXLMCommon/Models/Gemma4.swift", "Libraries/MLXLLM/LLMModel.swift", "Libraries/MLXLLM/Models/Gemma4Text.swift", "Libraries/MLXVLM/Models/Gemma4.swift"],
                 stagedBranch: nil, defaultBlockedReason: nil),
    PRBucketSpec(id: "vlm-max-soft-tokens", title: "PR-7: UserInput.Processing.maxSoftTokens per-call VLM token budget", action: "upstream_pr",
                 ruleIDs: ["maxSoftTokens"],
                 upstreamTargetFiles: ["Libraries/MLXLMCommon/UserInput.swift", "Libraries/MLXVLM/Models/Gemma4.swift"],
                 stagedBranch: nil, defaultBlockedReason: nil),
    PRBucketSpec(id: "nvfp4-quant-and-config", title: "PR-8: NVFP4 globalScale, sparse quant update & BaseConfiguration.ignoredKeys", action: "upstream_pr",
                 ruleIDs: ["QuantizedSwitchLinearGlobalScale", "perLayerIgnoredKeys"],
                 upstreamTargetFiles: ["Libraries/MLXLMCommon/BaseConfiguration.swift", "Libraries/MLXLMCommon/Load.swift", "Libraries/MLXLMCommon/SwitchLayers.swift", "Libraries/MLXLMCommon/ModelFactory.swift"],
                 stagedBranch: nil, defaultBlockedReason: nil),
    PRBucketSpec(id: "model-context-seams", title: "PR-9: ModelContext.userInfo & ModelContext.probe extension slots", action: "upstream_or_absorb",
                 ruleIDs: ["BasaltModelContextSeam", "modelContextProbe"],
                 upstreamTargetFiles: ["Libraries/MLXLMCommon/ModelFactory.swift"], stagedBranch: nil,
                 defaultBlockedReason: "Coupled to ForwardProbe (ModelContext.probe) unless ModelContext.userInfo lands standalone or Basalt wraps ModelContainer in BasaltRuntimeContext"),
    PRBucketSpec(id: "forward-probe", title: "PR-10: ForwardProbe task-local residual, attention & MoE routing hooks", action: "upstream_or_narrow",
                 ruleIDs: ["ForwardProbe", "withForwardProbe", "currentForwardProbe"],
                 upstreamTargetFiles: [
                     "Libraries/MLXLMCommon/ForwardProbe.swift", "Libraries/MLXLMCommon/ModelContainer.swift", "Libraries/MLXLMCommon/ModelFactory.swift",
                     "Libraries/MLXLLM/Models/Qwen3.swift", "Libraries/MLXLLM/Models/Qwen3MoE.swift", "Libraries/MLXLLM/Models/Qwen35.swift",
                     "Libraries/MLXLLM/Models/Gemma4Text.swift", "Libraries/MLXLLM/Models/LFM2.swift", "Libraries/MLXLLM/Models/LFM2MoE.swift",
                     "Libraries/MLXLLM/Models/NemotronH.swift", "Libraries/MLXVLM/Models/Qwen3VL.swift", "Libraries/MLXVLM/Models/Qwen3VLMoE.swift",
                     "Libraries/MLXVLM/Models/LFM2VL.swift", "Libraries/MLXVLM/Models/Gemma4.swift", "Libraries/MLXVLM/Models/Qwen35.swift",
                 ],
                 stagedBranch: nil,
                 defaultBlockedReason: "Broad 15-file upstream model hook surface; requires upstream maintainer buy-in or narrowing probes to Basalt-owned models"),
    PRBucketSpec(id: "mtp-speculative-reconciliation", title: "PR-11: MTPDrafterModel value-input structs & block-depth policy reconciliation", action: "upstream_reconcile",
                 ruleIDs: ["MTPDrafterModel", "MTPDraftInput", "MTPPrefillInput", "MTPCommitInput", "draftWidthCost", "maximumBlockSize", "useDraftHead", "maximumNativeTargetCacheRewind"],
                 upstreamTargetFiles: [
                     "Libraries/MLXLMCommon/MTPDrafterModel.swift", "Libraries/MLXLMCommon/MTPSpeculativeTokenIterator.swift",
                     "Libraries/MLXLMCommon/MTPDraftDepthPolicy.swift", "Libraries/MLXLLM/Models/Qwen35MTP.swift", "Libraries/MLXLLM/Models/Qwen35.swift",
                     "Libraries/MLXVLM/Models/Qwen35MTP.swift", "Libraries/MLXVLM/Models/Gemma4Assistant.swift",
                     "Libraries/MLXLMCommon/Evaluate.swift", "Libraries/MLXLMCommon/KVCache.swift",
                 ],
                 stagedBranch: nil,
                 defaultBlockedReason: "API reconciliation required against upstream main #899 cost/acceptance MTP policy"),
    PRBucketSpec(id: "mla-shared-helpers", title: "PR-12: Shared MultiLatentAttention (MLAConfig, MLAProjections, MultiLinear, latentKVCache)", action: "absorb_at_unpin",
                 ruleIDs: ["MLAConfig", "MLAProjections", "MultiLinear", "latentKVCache"],
                 upstreamTargetFiles: ["Libraries/MLXLMCommon/MultiLatentAttention.swift", "Libraries/MLXLLM/Models/DeepseekV3.swift", "Libraries/MLXLLM/Models/DeepseekV1.swift"],
                 stagedBranch: nil,
                 defaultBlockedReason: "Collides with MLXLMCommon MultiLatentAttention symbols until unpinning or BasaltMLA* shim migration completes"),
    PRBucketSpec(id: "lfm3-audio-omni", title: "PR-13: LFM3-Audio & LFM3-Omni model family", action: "upstream_or_absorb",
                 ruleIDs: ["LFM3Audio"],
                 upstreamTargetFiles: [
                     "Libraries/MLXVLM/Models/LFM3Audio.swift", "Libraries/MLXVLM/Models/LFM3VL.swift",
                     "Libraries/MLXVLM/VLMModelFactory.swift", "Libraries/MLXVLM/VLMProcessorLoadingRegistry.swift",
                 ],
                 stagedBranch: nil,
                 defaultBlockedReason: "Large 1,983-line audio/omni model file; submit dedicated upstream VLM PR or absorb into BasaltInference/Models at unpin"),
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

func loadSourceFiles(at root: URL) -> [(relativePath: String, content: String)] {
    let sourcesDir = root.appending(path: "Sources")
    let urls = swiftFiles(under: sourcesDir)
    let rootPath = root.standardizedFileURL.path
    return urls.compactMap { url in
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
        let full = url.standardizedFileURL.path
        let rel = full.hasPrefix(rootPath + "/") ? String(full.dropFirst(rootPath.count + 1)) : url.lastPathComponent
        return (rel, text)
    }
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

func detectForkConvergenceShims(in allFiles: [(relativePath: String, content: String)]) -> ForkConvergenceShimStatus {
    let shims = allFiles
        .map(\.relativePath)
        .filter { $0.contains("/ForkConvergence/") }
        .map { URL(fileURLWithPath: $0).lastPathComponent }
        .sorted()
    return ForkConvergenceShimStatus(
        presentShims: shims,
        hasMLAShim: shims.contains { $0.hasPrefix("BasaltMLA") },
        hasCacheRoundAdapter: shims.contains { $0.hasPrefix("BasaltCacheRound") },
        hasEvalAndTraceSeam: shims.contains("BasaltEvalAndTraceSeam.swift")
    )
}

func auditWorkspace(root: URL, requireUpstreamPackage: Bool) -> ForkDeltaReport {
    let pins = parsePackagePins(at: root)
    let allFiles = loadSourceFiles(at: root)
    let mlxFiles = allFiles.filter { importsMlxSwiftLM($0.content) }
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

func classifyBucketReadiness(
    _ spec: PRBucketSpec,
    shims: ForkConvergenceShimStatus,
    nonShimFileCount: Int,
    nonShimMatchCount: Int
) -> (status: String, reason: String) {
    if spec.id == "mla-shared-helpers" {
        if shims.hasMLAShim && nonShimMatchCount == 0 {
            return ("ready", "Absorbed behind BasaltMLA* shim (0 non-shim callers; ready to drop fork MLA helpers at unpin)")
        }
        if shims.hasMLAShim {
            return ("blocked", "BasaltMLA* shim present, but \(nonShimFileCount) non-shim file(s) still reference fork MLA symbols")
        }
        return ("blocked", spec.defaultBlockedReason ?? "Blocked")
    }
    if spec.id == "kv-public-rounds" {
        if shims.hasCacheRoundAdapter && nonShimMatchCount == 0 {
            return ("ready", "Absorbed behind BasaltCacheRound* adapter (0 non-shim callers); origin/upstream/public-kv-rounds is also standalone")
        }
        if let branch = spec.stagedBranch {
            return ("ready", "Standalone 2-file visibility PR staged on \(branch) (\(nonShimFileCount) non-shim caller file(s))")
        }
    }
    if let blockedReason = spec.defaultBlockedReason {
        return ("blocked", blockedReason)
    }
    if let branch = spec.stagedBranch {
        return ("ready", "Standalone minimal PR staged on \(branch)")
    }
    if spec.id == "eval-serialization" && shims.hasEvalAndTraceSeam {
        return ("ready", "Standalone minimal PR; BasaltEvaluationSeam centralizes new callers")
    }
    if spec.id == "untraced-module" && shims.hasEvalAndTraceSeam {
        return ("ready", "Standalone minimal PR; BasaltUntracedModuleMarker centralizes marker")
    }
    return ("ready", "Standalone minimal upstream PR with zero unresolved upstream conflicts")
}

func buildBucketReport(
    _ spec: PRBucketSpec,
    shims: ForkConvergenceShimStatus,
    allHits: [String: HitRecord],
    nonShimHits: [String: HitRecord]
) -> PRBucketReport {
    var basaltFiles = Set<String>()
    var nonShimFiles = Set<String>()
    var totalMatches = 0
    var nonShimMatches = 0
    for ruleID in spec.ruleIDs {
        if let hit = allHits[ruleID] {
            basaltFiles.formUnion(hit.files)
            totalMatches += hit.matchCount
        }
        if let hit = nonShimHits[ruleID] {
            nonShimFiles.formUnion(hit.files)
            nonShimMatches += hit.matchCount
        }
    }
    let sortedFiles = basaltFiles.sorted()
    let sortedNonShim = nonShimFiles.sorted()
    let readiness = classifyBucketReadiness(
        spec, shims: shims, nonShimFileCount: sortedNonShim.count, nonShimMatchCount: nonShimMatches
    )
    return PRBucketReport(
        id: spec.id, title: spec.title, action: spec.action,
        status: readiness.status, readinessReason: readiness.reason,
        stagedBranch: spec.stagedBranch, upstreamTargetFiles: spec.upstreamTargetFiles,
        ruleIDs: spec.ruleIDs, basaltFiles: sortedFiles, nonShimBasaltFiles: sortedNonShim,
        fileCount: sortedFiles.count, nonShimFileCount: sortedNonShim.count,
        matchCount: totalMatches, nonShimMatchCount: nonShimMatches
    )
}

func buildPRReadinessReport(root: URL, requireUpstreamPackage: Bool) -> PRReadinessReport {
    let pins = parsePackagePins(at: root)
    let allFiles = loadSourceFiles(at: root)
    let shims = detectForkConvergenceShims(in: allFiles)
    let mlxFiles = allFiles.filter { importsMlxSwiftLM($0.content) }
    let mlxNonShimFiles = mlxFiles.filter { !$0.relativePath.contains("/ForkConvergence/") }
    let absorbed = evaluateRules(absorbedRules, files: allFiles, includeZeroMatches: false)
    let allHits = Dictionary(uniqueKeysWithValues: evaluateRules(blockerRules, files: mlxFiles, includeZeroMatches: true).map { ($0.id, $0) })
    let nonShimHits = Dictionary(uniqueKeysWithValues: evaluateRules(blockerRules, files: mlxNonShimFiles, includeZeroMatches: true).map { ($0.id, $0) })
    let buckets = prBucketSpecs.map { buildBucketReport($0, shims: shims, allHits: allHits, nonShimHits: nonShimHits) }
    let mappedRules = Set(prBucketSpecs.flatMap(\.ruleIDs))
    let unmapped = blockerRules.map(\.id).filter { !mappedRules.contains($0) }
    let packageOK = !requireUpstreamPackage || (!pins.usesForkURL && !pins.usesRevisionPin)
    return PRReadinessReport(
        packagePins: pins, forkConvergenceShims: shims, prBuckets: buckets,
        readyCount: buckets.filter { $0.status == "ready" }.count,
        blockedCount: buckets.filter { $0.status == "blocked" }.count,
        totalActiveBlockerMatches: allHits.values.reduce(0) { $0 + $1.matchCount },
        unmappedBlockerRules: unmapped, absorbedRegressions: absorbed,
        passed: absorbed.isEmpty && packageOK && unmapped.isEmpty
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

func printPRReadinessReport(_ report: PRReadinessReport) {
    print("mlx-swift-lm Upstream PR Readiness (\(report.readyCount) ready, \(report.blockedCount) blocked, \(report.totalActiveBlockerMatches) active blocker hit(s))")
    print("  Package.swift mlx-swift-lm: \(report.packagePins.mlxSwiftLmLine ?? "<missing>")")
    print("  ForkConvergence shims: \(report.forkConvergenceShims.presentShims.joined(separator: ", "))")
    print("  Shim status -> Eval&Trace: \(report.forkConvergenceShims.hasEvalAndTraceSeam) | MLA*: \(report.forkConvergenceShims.hasMLAShim) | CacheRound*: \(report.forkConvergenceShims.hasCacheRoundAdapter)")
    if !report.unmappedBlockerRules.isEmpty {
        print("  UNMAPPED BLOCKER RULES: \(report.unmappedBlockerRules.joined(separator: ", "))")
    }
    for bucket in report.prBuckets {
        print("  [\(bucket.status.uppercased())] \(bucket.title) (\(bucket.id), action=\(bucket.action))")
        print("    Hits: \(bucket.matchCount) across \(bucket.fileCount) file(s) (non-shim: \(bucket.nonShimMatchCount) hits / \(bucket.nonShimFileCount) files)")
        print("    Reason: \(bucket.readinessReason)")
        print("    Upstream targets: \(bucket.upstreamTargetFiles.joined(separator: ", "))")
        if !bucket.basaltFiles.isEmpty {
            let preview = bucket.basaltFiles.prefix(5).joined(separator: ", ")
            let suffix = bucket.basaltFiles.count > 5 ? " ... (+\(bucket.basaltFiles.count - 5) more)" : ""
            print("    Basalt files: \(preview)\(suffix)")
        }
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
    try! "import MLXLMCommon\nlet x = BasaltChunkedPrefill.prefillAllButTail\n".write(
        to: sources.appending(path: "Clean.swift"), atomically: true, encoding: .utf8)
    try! "import MLXLMCommon\nextension ModelContext { var v: Int? { get { userInfo[\"k\"] as? Int } set { userInfo[\"k\"] = newValue } } }\n".write(
        to: forkDir.appending(path: "Seam.swift"), atomically: true, encoding: .utf8)
    try! "import MLXLMCommon\nprotocol BasaltUntracedModuleMarker: UntracedModule {}\n".write(
        to: forkDir.appending(path: "BasaltEvalAndTraceSeam.swift"), atomically: true, encoding: .utf8)
    try! "import MLXLMCommon\nstruct BasaltMLAShim {}\n".write(
        to: forkDir.appending(path: "BasaltMLAShim.swift"), atomically: true, encoding: .utf8)
    try! "import MLXLMCommon\nstruct BasaltCacheRoundAdapter {}\n".write(
        to: forkDir.appending(path: "BasaltCacheRoundAdapter.swift"), atomically: true, encoding: .utf8)
    let cleanReport = auditWorkspace(root: temp, requireUpstreamPackage: true)
    guard cleanReport.passed, cleanReport.absorbedRegressions.isEmpty else {
        fputs("FAIL self-test clean workspace\n", stderr)
        return 1
    }
    let prReport = buildPRReadinessReport(root: temp, requireUpstreamPackage: true)
    guard prReport.passed,
          prReport.unmappedBlockerRules.isEmpty,
          prReport.forkConvergenceShims.hasMLAShim,
          prReport.forkConvergenceShims.hasCacheRoundAdapter,
          prReport.forkConvergenceShims.hasEvalAndTraceSeam,
          prReport.prBuckets.first(where: { $0.id == "mla-shared-helpers" })?.status == "ready"
    else {
        fputs("FAIL self-test pr-readiness workspace\n", stderr)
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
var prReadiness = false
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
    case "--pr-readiness":
        prReadiness = true
    default:
        break
    }
    index += 1
}

let rootURL = URL(fileURLWithPath: rootPath)
if prReadiness {
    let report = buildPRReadinessReport(root: rootURL, requireUpstreamPackage: requireUpstream)
    if jsonOutput {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(report)
        print(String(decoding: data, as: UTF8.self))
    } else {
        printPRReadinessReport(report)
    }
    exit(report.passed ? 0 : 1)
} else {
    let report = auditWorkspace(root: rootURL, requireUpstreamPackage: requireUpstream)
    if jsonOutput {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(report)
        print(String(decoding: data, as: UTF8.self))
    } else {
        printHumanReport(report)
    }
    exit(report.passed ? 0 : 1)
}
