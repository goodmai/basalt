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

exit(failures == 0 ? 0 : 1)
