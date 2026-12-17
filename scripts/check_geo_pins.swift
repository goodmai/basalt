#!/usr/bin/env swift
import Foundation

let specificPins = [2560, 10240, 6144, 12288, 2051, 16480, 1280, 640, 320, 248320]
let ambigPins = [48, 36, 24, 33, 65, 258]

@discardableResult
func runGit(_ arguments: [String]) throws -> String {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = ["git", "-c", "core.quotePath=false"] + arguments
    let output = Pipe()
    process.standardOutput = output
    process.standardError = FileHandle.nullDevice
    try process.run()
    let data = output.fileHandleForReading.readDataToEndOfFile()
    try output.fileHandleForReading.close()
    process.waitUntilExit()
    guard process.terminationStatus == 0 else {
        throw CocoaError(.executableLoad)
    }
    return String(decoding: data, as: UTF8.self)
}

func targetFiles() -> [String] {
    let fm = FileManager.default
    var files: [String] = []
    if let enumerator = fm.enumerator(atPath: "Sources") {
        while let rel = enumerator.nextObject() as? String {
            guard rel.hasSuffix(".swift") else { continue }
            let full = "Sources/\(rel)"
            if (full.contains("/Models/") && full.contains("MSL"))
                || full.hasSuffix("MACaQStreamedSwitchLinear.swift")
                || full.hasSuffix("GSQRCOExpertKernel.swift")
                || full.hasSuffix("GSQRCOExpertKernel+Grouped.swift") {
                files.append(full)
            }
        }
    }
    return files.sorted()
}

func stripComments(_ text: String) -> String {
    var out = ""
    out.reserveCapacity(text.count)
    let chars = Array(text)
    var i = 0
    var inBlock = false
    while i < chars.count {
        if inBlock {
            if i + 1 < chars.count && chars[i] == "*" && chars[i + 1] == "/" {
                inBlock = false
                i += 2
            } else {
                if chars[i] == "\n" { out.append("\n") }
                i += 1
            }
        } else if i + 1 < chars.count && chars[i] == "/" && chars[i + 1] == "/" {
            while i < chars.count && chars[i] != "\n" { i += 1 }
        } else if i + 1 < chars.count && chars[i] == "/" && chars[i + 1] == "*" {
            inBlock = true
            i += 2
        } else {
            out.append(chars[i])
            i += 1
        }
    }
    return out
}

func stripSwiftStringsAndComments(_ text: String) -> String {
    let noComments = stripComments(text)
    let multiline = try! Regex(##""""[\s\S]*?""""##)
    let single = try! Regex(##""(?:\\.|[^"\\])*""##)
    return noComments.replacing(multiline, with: "\"\"").replacing(single, with: "\"\"")
}

func isWordOrDot(_ ch: Character?) -> Bool {
    guard let ch else { return false }
    return ch.isLetter || ch.isNumber || ch == "_" || ch == "."
}

func countPins(in source: String, path: String, numbers: [Int]) -> [(line: Int, value: Int, snippet: String)] {
    let prepared = path.contains("MSL") ? stripComments(source) : stripSwiftStringsAndComments(source)
    let wanted = Set(numbers)
    var hits: [(line: Int, value: Int, snippet: String)] = []
    let digitRun = try! Regex(#"\d+"#)
    for (idx, rawLine) in prepared.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
        let line = String(rawLine)
        for match in line.matches(of: digitRun) {
            let before = match.range.lowerBound > line.startIndex ? line[line.index(before: match.range.lowerBound)] : nil
            let after = match.range.upperBound < line.endIndex ? line[match.range.upperBound] : nil
            guard !isWordOrDot(before), !isWordOrDot(after),
                  let num = Int(line[match.range]),
                  wanted.contains(num) else { continue }
            hits.append((idx + 1, num, line.trimmingCharacters(in: .whitespaces)))
        }
    }
    return hits
}

let args = Array(CommandLine.arguments.dropFirst())
let listOnly = args.contains("--list")
let baseRef = args.first(where: { !$0.hasPrefix("-") }) ?? "origin/main"
let files = targetFiles()

if listOnly {
    for path in files {
        guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { continue }
        for hit in countPins(in: text, path: path, numbers: specificPins) {
            print("\(path):\(hit.line) [specific:\(hit.value)] \(hit.snippet)")
        }
        for hit in countPins(in: text, path: path, numbers: ambigPins) {
            print("\(path):\(hit.line) [ambiguous:\(hit.value)] \(hit.snippet)")
        }
    }
    exit(0)
}

var failed: [String] = []
for path in files {
    let headText = (try? String(contentsOfFile: path, encoding: .utf8)) ?? ""
    let baseText = (try? runGit(["show", "\(baseRef):\(path)"])) ?? ""
    let baseSpec = countPins(in: baseText, path: path, numbers: specificPins)
    let headSpec = countPins(in: headText, path: path, numbers: specificPins)
    let baseAmbig = countPins(in: baseText, path: path, numbers: ambigPins)
    let headAmbig = countPins(in: headText, path: path, numbers: ambigPins)
    if headSpec.count > baseSpec.count {
        failed.append("\(path): specific geometry pins increased \(baseSpec.count) -> \(headSpec.count)")
    }
    if baseSpec.count != headSpec.count || baseAmbig.count != headAmbig.count {
        print("\(path): specific \(baseSpec.count)->\(headSpec.count), ambiguous \(baseAmbig.count)->\(headAmbig.count)")
    }
}

if !failed.isEmpty {
    for msg in failed { fputs("ERROR: \(msg)\n", stderr) }
    exit(1)
}
print("check_geo_pins: OK across \(files.count) files (base \(baseRef))")
