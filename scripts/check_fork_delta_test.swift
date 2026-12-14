#!/usr/bin/env swift
import Foundation

let scriptPath = URL(fileURLWithPath: CommandLine.arguments[0])
    .deletingLastPathComponent()
    .appending(path: "check_fork_delta.swift")
    .path

func shell(_ arguments: [String], in directory: URL) -> (status: Int32, output: String) {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = arguments
    process.currentDirectoryURL = directory
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = pipe
    try! process.run()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    return (process.terminationStatus, String(decoding: data, as: UTF8.self))
}

func makeFixture(packageSwift: String, files: [String: String]) -> URL {
    let root = FileManager.default.temporaryDirectory.appending(path: "fork-delta-test-\(UUID().uuidString)")
    try! FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    try! packageSwift.write(to: root.appending(path: "Package.swift"), atomically: true, encoding: .utf8)
    for (relativePath, content) in files {
        let target = root.appending(path: relativePath)
        try! FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        try! content.write(to: target, atomically: true, encoding: .utf8)
    }
    return root
}

var failures = 0
func expect(_ condition: Bool, _ name: String, _ detail: String) {
    if condition {
        print("ok   \(name)")
    } else {
        failures += 1
        print("FAIL \(name)\n\(detail)")
    }
}

let selfTest = shell(["swift", scriptPath, "--self-test"], in: URL(fileURLWithPath: FileManager.default.currentDirectoryPath))
expect(selfTest.status == 0 && selfTest.output.contains("passed"), "built-in --self-test passes", selfTest.output)

let upstreamPkg = """
    .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.33.0"),
    .package(url: "https://github.com/ml-explore/mlx-swift-lm", from: "3.33.0"),
"""
let forkPkg = """
    .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.33.0"),
    .package(url: "https://github.com/goodmai/mlx-swift-lm", revision: "9beed38ca9d5f34bff3e5714045c960c405888d9"),
"""

let cleanDir = makeFixture(
    packageSwift: forkPkg,
    files: [
        "Sources/BasaltInference/Model.swift": "let a = BasaltChunkedPrefill.prefillAllButTail(model: self)\nlet b = BasaltSigmoidBiasRouter.route(g)\n",
        "Sources/BasaltInference/ForkConvergence/Seam.swift": "extension ModelContext { var v: Int? { userInfo[\"basalt.attachments\"] as? Int } }\n",
    ]
)
defer { try? FileManager.default.removeItem(at: cleanDir) }

let cleanRun = shell(["swift", scriptPath, "--root", cleanDir.path, "--json"], in: cleanDir)
expect(cleanRun.status == 0 && cleanRun.output.contains("\"passed\" : true") && cleanRun.output.contains("\"usesForkURL\" : true"),
       "clean sources pass default mode and report fork package pin in JSON", cleanRun.output)

let strictPkgRun = shell(["swift", scriptPath, "--root", cleanDir.path, "--require-upstream-package"], in: cleanDir)
expect(strictPkgRun.status == 1, "--require-upstream-package fails when Package.swift still pins fork", strictPkgRun.output)

let upstreamDir = makeFixture(packageSwift: upstreamPkg, files: ["Sources/Clean.swift": "let ok = 1\n"])
defer { try? FileManager.default.removeItem(at: upstreamDir) }
let upstreamStrictRun = shell(["swift", scriptPath, "--root", upstreamDir.path, "--require-upstream-package"], in: upstreamDir)
expect(upstreamStrictRun.status == 0, "--require-upstream-package passes when Package.swift uses ml-explore semver", upstreamStrictRun.output)

let regressedDir = makeFixture(
    packageSwift: forkPkg,
    files: [
        "Sources/BadPrefill.swift": "return .tokens(try prefillAllButTail(input, cache: cache, state: state, prefill: prefill))\n",
        "Sources/BadRouter.swift": "let x = sigmoidBiasRouterTopK(logits, bias: nil, k: 2, normalize: true, fused: true)\n",
        "Sources/BadUserInfo.swift": "let d = context.userInfo[\"basalt.mtpDrafter\"]\n",
    ]
)
defer { try? FileManager.default.removeItem(at: regressedDir) }
let regressedRun = shell(["swift", scriptPath, "--root", regressedDir.path], in: regressedDir)
expect(
    regressedRun.status == 1
        && regressedRun.output.contains("prefillAllButTail")
        && regressedRun.output.contains("sigmoidBiasRouterTopK")
        && regressedRun.output.contains("legacyUserInfoKeys")
        && regressedRun.output.contains("directModelContextUserInfo"),
    "detects all 4 absorbed-symbol regressions", regressedRun.output)

let prAbsorbedDir = makeFixture(
    packageSwift: forkPkg,
    files: [
        "Sources/BasaltInference/ForkConvergence/BasaltEvalAndTraceSeam.swift": """
        import MLXLMCommon
        protocol BasaltUntracedModuleMarker: UntracedModule {}
        """,
        "Sources/BasaltInference/ForkConvergence/BasaltMLAShim.swift": """
        import MLXLMCommon
        struct BasaltMLAShim { let cfg: MLAConfig? = nil }
        """,
        "Sources/BasaltInference/ForkConvergence/BasaltCacheRoundAdapter.swift": """
        import MLXLMCommon
        struct BasaltCacheRoundAdapter { let storage: KVCacheStorage? = nil }
        """,
        "Sources/BasaltInference/Runner.swift": """
        import MLXLMCommon
        final class Runner: BasaltUntracedModuleMarker {}
        func run(_ c: ModelContainer) async { _ = await c.performEvaluating(nonSendable: ()) { _, _ in 1 } }
        """,
    ]
)
defer { try? FileManager.default.removeItem(at: prAbsorbedDir) }

let prAbsorbedDefault = shell(["swift", scriptPath, "--root", prAbsorbedDir.path], in: prAbsorbedDir)
expect(prAbsorbedDefault.status == 0, "I6/I7 ForkConvergence shims do not break default mode", prAbsorbedDefault.output)

let prAbsorbedJSON = shell(["swift", scriptPath, "--root", prAbsorbedDir.path, "--pr-readiness", "--json"], in: prAbsorbedDir)
let prAbsorbedData = Data(prAbsorbedJSON.output.utf8)
let prAbsorbedObj = (try? JSONSerialization.jsonObject(with: prAbsorbedData) as? [String: Any]) ?? [:]
let shimsObj = (prAbsorbedObj["forkConvergenceShims"] as? [String: Any]) ?? [:]
let bucketsList = (prAbsorbedObj["prBuckets"] as? [[String: Any]]) ?? []
let mlaBucket = bucketsList.first { ($0["id"] as? String) == "mla-shared-helpers" } ?? [:]
let kvRoundBucket = bucketsList.first { ($0["id"] as? String) == "kv-public-rounds" } ?? [:]
let evalBucket = bucketsList.first { ($0["id"] as? String) == "eval-serialization" } ?? [:]
let unmapped = (prAbsorbedObj["unmappedBlockerRules"] as? [String]) ?? ["missing"]
expect(
    prAbsorbedJSON.status == 0
        && (shimsObj["hasMLAShim"] as? Bool) == true
        && (shimsObj["hasCacheRoundAdapter"] as? Bool) == true
        && (shimsObj["hasEvalAndTraceSeam"] as? Bool) == true
        && unmapped.isEmpty
        && (mlaBucket["status"] as? String) == "ready"
        && (mlaBucket["nonShimMatchCount"] as? Int) == 0
        && (kvRoundBucket["status"] as? String) == "ready"
        && (kvRoundBucket["nonShimMatchCount"] as? Int) == 0
        && (evalBucket["status"] as? String) == "ready"
        && (evalBucket["nonShimMatchCount"] as? Int) == 1,
    "--pr-readiness --json reports shim awareness, zero unmapped rules, and ready MLA/CacheRound buckets when non-shim hits are 0",
    prAbsorbedJSON.output)

let prPartialMLADir = makeFixture(
    packageSwift: forkPkg,
    files: [
        "Sources/BasaltInference/ForkConvergence/BasaltMLAShim.swift": "import MLXLMCommon\nstruct BasaltMLAShim {}\n",
        "Sources/BasaltInference/Models/DeepseekV3/Caller.swift": "import MLXLMCommon\nlet cfg: MLAConfig? = nil\n",
    ]
)
defer { try? FileManager.default.removeItem(at: prPartialMLADir) }

let prPartialRun = shell(["swift", scriptPath, "--root", prPartialMLADir.path, "--pr-readiness", "--json"], in: prPartialMLADir)
let prPartialObj = (try? JSONSerialization.jsonObject(with: Data(prPartialRun.output.utf8)) as? [String: Any]) ?? [:]
let prPartialBuckets = (prPartialObj["prBuckets"] as? [[String: Any]]) ?? []
let partialMla = prPartialBuckets.first { ($0["id"] as? String) == "mla-shared-helpers" } ?? [:]
expect(
    prPartialRun.status == 0
        && (partialMla["status"] as? String) == "blocked"
        && (partialMla["nonShimFileCount"] as? Int) == 1
        && (partialMla["nonShimMatchCount"] as? Int) == 1,
    "--pr-readiness keeps mla-shared-helpers blocked when non-shim Basalt callers still reference MLAConfig",
    prPartialRun.output)

let prHumanRun = shell(["swift", scriptPath, "--root", prAbsorbedDir.path, "--pr-readiness"], in: prAbsorbedDir)
expect(
    prHumanRun.status == 0
        && prHumanRun.output.contains("Upstream PR Readiness")
        && prHumanRun.output.contains("[READY]")
        && prHumanRun.output.contains("[BLOCKED]")
        && prHumanRun.output.contains("Libraries/MLXLMCommon/CompiledTrace.swift"),
    "--pr-readiness human output summarizes ready/blocked buckets and upstream target files",
    prHumanRun.output)

let prStrictFail = shell(["swift", scriptPath, "--root", prAbsorbedDir.path, "--pr-readiness", "--require-upstream-package"], in: prAbsorbedDir)
expect(prStrictFail.status == 1, "--pr-readiness --require-upstream-package fails while Package.swift pins fork", prStrictFail.output)

exit(failures == 0 ? 0 : 1)
