#!/usr/bin/env swift
import Foundation

let scriptPath = URL(fileURLWithPath: CommandLine.arguments[0])
    .deletingLastPathComponent()
    .appending(path: "math_repos_watch.swift")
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

var failures = 0
func expect(_ condition: Bool, _ name: String, _ detail: String) {
    if condition {
        print("ok   \(name)")
    } else {
        failures += 1
        print("FAIL \(name)\n\(detail)")
    }
}

func makeTempDir() -> URL {
    let dir = FileManager.default.temporaryDirectory.appending(path: "math-watch-test-\(UUID().uuidString)")
    try! FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    return dir
}

func writeJSON(_ object: Any, to url: URL) {
    let data = try! JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
    try! data.write(to: url)
}

func sampleSnapshotObject(capturedAt: String, openaiSHA: String, manuscripts: [String], aeBound: String, fetchError: String? = nil) -> [String: Any] {
    var openai: [String: Any] = [
        "id": "openai-math",
        "lab": "openai",
        "repo": "openai/math",
        "default_branch": "main",
        "head_sha": openaiSHA,
        "pushed_at": capturedAt,
        "top_level_entries": ["CONTENTS.md", "lean", "preprints"],
        "manuscript_titles": manuscripts,
    ]
    if let fetchError { openai["fetch_error"] = fetchError }
    let ae: [String: Any] = [
        "id": "deepmind-alphaevolve-problems",
        "lab": "google-deepmind",
        "repo": "google-deepmind/alphaevolve_repository_of_problems",
        "default_branch": "main",
        "head_sha": "bbbb2222cccc",
        "top_level_entries": ["README.md", "status.json"],
        "alphaevolve_problem_statuses": ["kissing_11": aeBound],
    ]
    let anthropic: [String: Any] = [
        "id": "anthropic-formal-math",
        "lab": "anthropic",
        "repo": "anthropics/formal-math",
        "default_branch": "main",
        "head_sha": "cccc3333dddd",
        "top_level_entries": ["Challenge.lean", "Solution.lean"],
    ]
    return ["schema_version": 1, "captured_at": capturedAt, "repos": [openai, ae, anthropic]]
}

let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
let selfTest = shell(["swift", scriptPath, "--self-test"], in: cwd)
expect(selfTest.status == 0 && selfTest.output.contains("passed"), "--self-test passes", selfTest.output)

let catalogRun = shell(["swift", scriptPath, "--catalog", "--json"], in: cwd)
let catalogData = Data(catalogRun.output.utf8)
let catalogArray = (try? JSONSerialization.jsonObject(with: catalogData) as? [[String: Any]]) ?? []
expect(catalogRun.status == 0 && catalogArray.count == 9, "--catalog --json outputs all 9 tracked repos", catalogRun.output)

let tempDir = makeTempDir()
defer { try? FileManager.default.removeItem(at: tempDir) }

let oldURL = tempDir.appending(path: "old.json")
let newURL = tempDir.appending(path: "new.json")
writeJSON(sampleSnapshotObject(capturedAt: "2026-12-10T00:00:00Z", openaiSHA: "1111aaaa", manuscripts: ["001. Spectral Gap"], aeBound: "improved:593"), to: oldURL)
writeJSON(sampleSnapshotObject(capturedAt: "2026-12-12T00:00:00Z", openaiSHA: "2222bbbb", manuscripts: ["001. Spectral Gap", "002. Zeta Bound"], aeBound: "improved:594"), to: newURL)

let snapRun = shell(["swift", scriptPath, "--snapshot", oldURL.path, "--json"], in: tempDir)
expect(snapRun.status == 0 && snapRun.output.contains("\"tracked_count\" : 3") && snapRun.output.contains("missing_catalog_repos"),
       "--snapshot --json inspects local snapshot without network", snapRun.output)

let diffJSONRun = shell(["swift", scriptPath, "--diff", oldURL.path, newURL.path, "--json"], in: tempDir)
expect(diffJSONRun.status == 0 && diffJSONRun.output.contains("\"changed_repo_count\" : 2") && diffJSONRun.output.contains("manuscripts_added") && diffJSONRun.output.contains("alphaevolve_status_changed"),
       "--diff --json detects commit, manuscript, and AlphaEvolve status updates", diffJSONRun.output)

let diffMDRun = shell(["swift", scriptPath, "--diff", oldURL.path, newURL.path, "--lab", "openai"], in: tempDir)
expect(diffMDRun.status == 0 && diffMDRun.output.contains("# Frontier Math Watch Report (#1310)") && diffMDRun.output.contains("openai/math") && !diffMDRun.output.contains("alphaevolve"),
       "--diff markdown respects --lab openai filter", diffMDRun.output)

let warnURL = tempDir.appending(path: "warn.json")
writeJSON(sampleSnapshotObject(capturedAt: "2026-12-13T00:00:00Z", openaiSHA: "2222bbbb", manuscripts: ["001. Spectral Gap"], aeBound: "improved:594", fetchError: "rate limited"), to: warnURL)
let warnDiffRun = shell(["swift", scriptPath, "--diff", oldURL.path, warnURL.path, "--json"], in: tempDir)
expect(warnDiffRun.status == 0 && warnDiffRun.output.contains("\"warning_count\" : 1") && warnDiffRun.output.contains("fetch_warning"),
       "--diff records fetch_warning cleanly", warnDiffRun.output)

let symlinkURL = tempDir.appending(path: "link.json")
try! FileManager.default.createSymbolicLink(at: symlinkURL, withDestinationURL: oldURL)
let symlinkRun = shell(["swift", scriptPath, "--snapshot", symlinkURL.path], in: tempDir)
expect(symlinkRun.status != 0 && symlinkRun.output.contains("regular non-symlink"), "rejects symlink snapshot path", symlinkRun.output)

let corruptURL = tempDir.appending(path: "corrupt.json")
try! "{not-json".write(to: corruptURL, atomically: true, encoding: .utf8)
let corruptRun = shell(["swift", scriptPath, "--snapshot", corruptURL.path], in: tempDir)
expect(corruptRun.status != 0, "rejects malformed JSON snapshot", corruptRun.output)

exit(failures == 0 ? 0 : 1)
