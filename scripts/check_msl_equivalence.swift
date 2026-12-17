#!/usr/bin/env swift
import CryptoKit
import Foundation

enum MSLEquivalenceTier: String {
    case raw
    case pp
    case air
    case different = "DIFFERENT"
    case missing = "MISSING"
    case error = "ERROR"
}

struct MSLDumpEntry {
    let filename: String
    let kernels: [String]
}

func sha256Hex(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

func readIndex(directory: URL) throws -> [MSLDumpEntry] {
    let indexURL = directory.appendingPathComponent("index.txt")
    let raw = try String(contentsOf: indexURL, encoding: .utf8)
    var entries: [MSLDumpEntry] = []
    for line in raw.split(whereSeparator: \.isNewline) {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty, let colon = trimmed.firstIndex(of: ":") else { continue }
        let name = String(trimmed[..<colon]).trimmingCharacters(in: .whitespaces)
        let rest = trimmed[trimmed.index(after: colon)...]
            .split(whereSeparator: \.isWhitespace)
            .map { URL(fileURLWithPath: String($0)).lastPathComponent }
        entries.append(MSLDumpEntry(filename: name, kernels: rest))
    }
    return entries
}

func stripSystemIncludes(_ source: String) -> String {
    source.split(separator: "\n", omittingEmptySubsequences: false).filter { line in
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        return !(trimmed.hasPrefix("#include") && trimmed.contains("<"))
    }.joined(separator: "\n")
}

func runTool(executable: String, arguments: [String]) -> (status: Int32, stdout: Data, stderr: String) {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: executable)
    process.arguments = arguments
    let outPipe = Pipe()
    let errPipe = Pipe()
    process.standardOutput = outPipe
    process.standardError = errPipe
    do {
        try process.run()
    } catch {
        return (-1, Data(), error.localizedDescription)
    }
    let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
    let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    return (process.terminationStatus, outData, String(decoding: errData, as: UTF8.self))
}

func preprocessMSL(at url: URL) -> (text: String?, error: String) {
    guard let raw = try? String(contentsOf: url, encoding: .utf8) else {
        return (nil, "unreadable file")
    }
    let stripped = stripSystemIncludes(raw)
    let tmpURL = FileManager.default.temporaryDirectory
        .appendingPathComponent("msl_pp_\(UUID().uuidString).cpp")
    defer { try? FileManager.default.removeItem(at: tmpURL) }
    do {
        try Data(stripped.utf8).write(to: tmpURL)
    } catch {
        return (nil, error.localizedDescription)
    }
    let res = runTool(
        executable: "/usr/bin/clang",
        arguments: ["-E", "-P", "-x", "c++", "-nostdinc", "-undef", tmpURL.path]
    )
    guard res.status == 0 else {
        return (nil, String(res.stderr.suffix(400)))
    }
    let text = String(decoding: res.stdout, as: UTF8.self)
    let normalized = text.split(whereSeparator: \.isNewline).compactMap { rawLine -> String? in
        let s = String(rawLine)
        if s.hasPrefix("#") { return nil }
        let collapsed = s.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        return collapsed.isEmpty ? nil : collapsed
    }.joined(separator: "\n")
    return (normalized, "")
}

func compileAIRDigest(at url: URL) -> (sha256: String?, error: String) {
    let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("msl_air_\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: tmpDir) }
    do {
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        let metalURL = tmpDir.appendingPathComponent("kernel.metal")
        let airURL = tmpDir.appendingPathComponent("kernel.air")
        let data = try Data(contentsOf: url)
        try data.write(to: metalURL)
        let res = runTool(
            executable: "/usr/bin/xcrun",
            arguments: ["-sdk", "macosx", "metal", "-std=metal3.2", "-c", metalURL.path, "-o", airURL.path]
        )
        guard res.status == 0 else { return (nil, String(res.stderr.suffix(400))) }
        let airData = try Data(contentsOf: airURL)
        return (sha256Hex(airData), "")
    } catch {
        return (nil, error.localizedDescription)
    }
}

func compareDirectories(dirA: URL, dirB: URL, checkAIR: Bool) throws -> Int32 {
    let listA = try readIndex(directory: dirA)
    let listB = try readIndex(directory: dirB)
    var usedB: Set<String> = []
    var mismatchCount = 0
    for entryA in listA {
        guard let matchB = listB.first(where: { !usedB.contains($0.filename) && $0.kernels == entryA.kernels }) else {
            print("\(MSLEquivalenceTier.missing.rawValue)  \(entryA.filename) \(entryA.kernels.joined(separator: " "))")
            mismatchCount += 1
            continue
        }
        usedB.insert(matchB.filename)
        let pathA = dirA.appendingPathComponent(entryA.filename)
        let pathB = dirB.appendingPathComponent(matchB.filename)
        let dataA = try Data(contentsOf: pathA)
        let dataB = try Data(contentsOf: pathB)
        if sha256Hex(dataA) == sha256Hex(dataB) {
            print("\(MSLEquivalenceTier.raw.rawValue)        \(entryA.filename) \(entryA.kernels.joined(separator: " ")) (\(dataA.count) bytes)")
            continue
        }
        let ppA = preprocessMSL(at: pathA)
        let ppB = preprocessMSL(at: pathB)
        guard let textA = ppA.text, let textB = ppB.text else {
            print("\(MSLEquivalenceTier.error.rawValue)      \(entryA.filename): \(ppA.error) \(ppB.error)")
            mismatchCount += 1
            continue
        }
        if textA == textB {
            print("\(MSLEquivalenceTier.pp.rawValue)         \(entryA.filename) \(entryA.kernels.joined(separator: " "))")
            continue
        }
        if checkAIR {
            let airA = compileAIRDigest(at: pathA)
            let airB = compileAIRDigest(at: pathB)
            if let shaA = airA.sha256, let shaB = airB.sha256, shaA == shaB {
                print("\(MSLEquivalenceTier.air.rawValue)        \(entryA.filename) \(entryA.kernels.joined(separator: " "))")
                continue
            }
        }
        let linesA = textA.split(separator: "\n", omittingEmptySubsequences: false)
        let linesB = textB.split(separator: "\n", omittingEmptySubsequences: false)
        let firstDiff = zip(linesA, linesB).enumerated().first { $0.element.0 != $0.element.1 }?.offset ?? min(linesA.count, linesB.count)
        print("\(MSLEquivalenceTier.different.rawValue)  \(entryA.filename) line \(firstDiff)")
        mismatchCount += 1
    }
    if mismatchCount > 0 { return 1 }
    return 0
}

func runSelfTest() throws -> Int32 {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("msl_equiv_selftest_\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    let dirA = root.appendingPathComponent("a")
    let dirB = root.appendingPathComponent("b")
    try FileManager.default.createDirectory(at: dirA, withIntermediateDirectories: true)
    try FileManager.default.createDirectory(at: dirB, withIntermediateDirectories: true)
    let srcA = """
    #include <metal_stdlib>
    #define VAL 42
    kernel void k0(device float* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
        out[id] = float(VAL);
    }
    """
    let srcB = """
    #include <metal_stdlib>
    kernel void k0(device float* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
        out[id] = float(42);
    }
    """
    try Data("000.msl: k0\n".utf8).write(to: dirA.appendingPathComponent("index.txt"))
    try Data("000.msl: k0\n".utf8).write(to: dirB.appendingPathComponent("index.txt"))
    try Data(srcA.utf8).write(to: dirA.appendingPathComponent("000.msl"))
    try Data(srcB.utf8).write(to: dirB.appendingPathComponent("000.msl"))
    let rc = try compareDirectories(dirA: dirA, dirB: dirB, checkAIR: false)
    print("self-test: \(rc == 0 ? "PASS" : "FAIL")")
    return rc
}

let args = Array(CommandLine.arguments.dropFirst())
if args.contains("--self-test") {
    exit(try runSelfTest())
}
guard args.count >= 2 else {
    fputs("Usage: check_msl_equivalence.swift <dirA> <dirB> [--air] | --self-test\n", stderr)
    exit(2)
}
let checkAIR = args.contains("--air")
let code = try compareDirectories(dirA: URL(fileURLWithPath: args[0]), dirB: URL(fileURLWithPath: args[1]), checkAIR: checkAIR)
exit(code)
