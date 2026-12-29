#!/usr/bin/env swift
import CryptoKit
import Darwin
import Foundation
struct H2HError: Error, CustomStringConvertible { let description: String }
enum EngineID: String, CaseIterable, Codable, Sendable { case basalt, llamaServer = "llama-server", magnitude, strata }
enum QuantFormat: String, CaseIterable, Codable, Sendable {
    case ggufQ4KM = "gguf_q4_k_m", ggufIQ4XS = "gguf_iq4_xs", mlx4Bit = "mlx_4bit", pvMacaq3Bit = "pv_macaq_3bit", pvMacaq4Bit = "pv_macaq_4bit"
    var isPVMACaQ: Bool { self == .pvMacaq3Bit || self == .pvMacaq4Bit }
}
enum DraftMode: String, CaseIterable, Codable, Sendable { case plain, dflash2 }
enum SamplerMode: String, CaseIterable, Codable, Sendable {
    case greedy, temp07 = "temp_0.7"
    var temperature: Double { self == .greedy ? 0.0 : 0.7 }
}
enum CellVerdict: String, Codable, Sendable { case win = "WIN", loss = "LOSS", incomplete = "INCOMPLETE" }
struct PinnedArtifact: Codable { let repo, revision: String; let bytes: Int64; let hashes: [String] }
let pinnedArtifacts = [
    PinnedArtifact(repo: "ggml-org/Muse-Glimmer-1.5-30B-GGUF", revision: "4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa", bytes: 19246235712,
        hashes: ["46f1b94507d91fe7ffe943504e99e6c82dd763ba7cb380de85d9f6cbca16719a"]),
    PinnedArtifact(repo: "ggml-org/Muse-Glimmer-1.5-30B-GGUF", revision: "4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa", bytes: 1573620736,
        hashes: ["ade49be1cfe1eb9c697431ebd0c86533529207ce19bebc8b98d1ecabe755611a"]),
    PinnedArtifact(repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF", revision: "3fd47b689ebdc2e160b537717cae869a85e1811a", bytes: 15678766368,
        hashes: ["99ffe674d68fe1fa100f27b635cf7f75387f08a1660accad96a27609b89f412b"]),
    PinnedArtifact(repo: "seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit", revision: "03c162dc16156874f650680f91e345b187255772", bytes: 17376243248,
        hashes: ["5e8aa1a344f284c0c539ec71ad5d27e456029b896cff24ab6a24ea6cc1f737ce",
            "07b571e4883151995b76c57929ae8577795226a4bb7ab6df8f422c10a2d3c1ec",
            "5d6beb52423a8a512202c65492565fdf02e3f4c91cbf18f8d106ac774cbc88b1",
            "b960ec03045f79829ccf1f2c0cd57a66399a36a96ccad94033629c16b9521ee2"]),
    PinnedArtifact(repo: "seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit", revision: "dc2988fdaf882d71c08d2e9e3ec186c68cf1a207", bytes: 1870223971,
        hashes: ["d2093dd69a3d4150b9b879321303320604ec0844db907b2812658c35f7fd382e"])
]
extension QuantFormat {
    var target: PinnedArtifact { pinnedArtifacts[self == .ggufQ4KM ? 0 : self == .ggufIQ4XS ? 2 : 3] }
    var drafter: PinnedArtifact { pinnedArtifacts[gguf ? 1 : 4] }
    var gguf: Bool { self == .ggufQ4KM || self == .ggufIQ4XS }
}
struct Quality: Codable {
    let sourceRevision, corpusSHA256: String
    let sourcePPL, targetPPL: Double
    func passes(_ format: QuantFormat) -> Bool { targetPPL <= sourcePPL * (format == .pvMacaq4Bit ? 1.03 : 1.08) }
    var delta: Double? {
        guard sourceRevision == QuantFormat.mlx4Bit.target.revision, corpusSHA256.count == 64,
              corpusSHA256.allSatisfy(\.isHexDigit), min(sourcePPL, targetPPL) >= 1,
              sourcePPL.isFinite, targetPPL.isFinite else { return nil }
        return targetPPL / sourcePPL - 1
    }
}
struct Model: Codable {
    var path: String
    var nativePath: String?, draft: String?
    var magnitudeID: String?
    var strataProfiles: [String: String]?
    var weightsSHA256: [String]?
    var quality: Quality?
}
struct BenchOptions: Encodable {
    var basaltBin = "\(FileManager.default.currentDirectoryPath)/.build/out/Products/Release/Basalt"
    var llamaBin = "/opt/homebrew/bin/llama-server"
    var magnitudeBin = "\(FileManager.default.homeDirectoryForCurrentUser.path)/.local/bin/magnitude"
    var strataBin = "\(FileManager.default.homeDirectoryForCurrentUser.path)/.local/bin/strata"
    var modelPath: String?, nativePath: String?, draftPath: String?, manifest: String?
    var models = [String: Model]()
    let pins = pinnedArtifacts
    var outputDir = "\(FileManager.default.currentDirectoryPath)/logs/glimmer-h2h"
    var port = 18970, repeats = 5, maxTokens = 128
    var contexts = [128, 4096, 16384, 32768]
    var servedContexts: [Int] { contexts.map { $0 + (userTokensOnly ? chatTemplateTokens : 0) } }
    var formats: [QuantFormat] = [.ggufQ4KM, .ggufIQ4XS, .mlx4Bit, .pvMacaq3Bit, .pvMacaq4Bit]
    var samplers: [SamplerMode] = [.greedy, .temp07]
    var kvMode = "bf16", cachePolicy = "cold", offloadPolicy = "gpu_resident"
    var dryRun = false, showHelp = false, userTokensOnly = false
}
struct CapabilityRow: Codable, Sendable { let engine: EngineID; let format: QuantFormat; let draft: DraftMode; let binaryPresent: Bool; let status: String; let reason: String? }
let chatTemplateTokens = 152
struct PromptSpec: Sendable { let id, lead, filler, question: String; let baseTokens, lineTokens: Int }
let promptCorpus: [PromptSpec] = [
    PromptSpec(id: "glimmer_code_edit", lead: "Review the Swift 6.4 actor reducer below and preserve cancellation shields.", filler: "struct StepState { var epoch: UInt64; var offset: Int; var accepted: Int }", question: "List three concrete concurrency invariants this reducer must preserve.", baseTokens: 35, lineTokens: 23),
    PromptSpec(id: "glimmer_reasoning", lead: "Compute exact memory budgets for a 52-layer hybrid sliding-window transformer.", filler: "There are 39 sliding layers with window 2048 and 13 full attention layers with 2 KV heads.", question: "Compute the logical BF16 KV cache size in bytes at sequence length 32768.", baseTokens: 41, lineTokens: 26),
    PromptSpec(id: "glimmer_long_needle", lead: "Locate the verified calibration digest inside the report.", filler: "Telemetry row normal: bandwidth nominal, zero swapouts, finite activations across blocks.", question: "Repeat the exact calibration digest and explain why parity passed.", baseTokens: 30, lineTokens: 20),
]
let stopSequences = ["<|eot|>", "<|end_of_text|>"]
struct Telemetry: Codable {
    let peakGB: Double
    let kernelHits, draftTokens: Int
    let prefillTPS: Double?
}
struct Cell: Codable, Equatable {
    let draft: DraftMode, context: Int, sampler: SamplerMode
}
struct Entry: Codable, Equatable {
    let engine: EngineID, format: QuantFormat
}
struct Match: Codable {
    let target: QuantFormat, rival: Entry, cell: Cell, repeats: Int
    var candidate: Entry { Entry(engine: .basalt, format: target) }
}
struct Sample: Codable {
    var entry: Entry, cell: Cell, index: Int, promptID: String, promptSHA: String
    var outputSHA = "", promptTokens = 0, emitted = 0
    var ttft = 0.0, decodeTPS = 0.0, prefillSeconds = 0.0, draftTokens = 0
    var telemetry: Telemetry?, error: String?
    var prefillTPS: Double { Double(promptTokens) / prefillSeconds }
}
struct Decision: Codable {
    let match: Match
    var verdict: CellVerdict = .incomplete
    var reason: String
    var decodeRatioCI: PairedCI?, decodeDiffCI: PairedCI?, prefillRatio: Double?, peakGB: Double?, pplDelta: Double?
}
struct PairedCI: Codable, Sendable { let point, low95, high95: Double; let sampleCount: Int }
struct ServerHandle { let process: Process; let logHandle: FileHandle }
struct SplitMix64 {
    var state: UInt64
    mutating func nextIndex(upperBound: Int) -> Int {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = (state ^ (state >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return Int((z ^ (z >> 31)) % UInt64(upperBound))
    }
}
struct GPULockHandle {
    private let path = "/private/tmp/basalt-gpu.lock", owner = "\(getpid())\n"
    func acquire() throws {
        try FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: false)
        do { try owner.write(toFile: path + "/owner", atomically: true, encoding: .utf8) }
        catch { _ = rmdir(path); throw error }
    }
    func release() {
        let file = path + "/owner"
        guard (try? String(contentsOfFile: file, encoding: .utf8)) == owner else { return }
        _ = unlink(file)
        _ = rmdir(path)
    }
}
func runShortCommand(_ args: [String], timeoutSeconds: TimeInterval = 15) -> (status: Int32, output: String) {
    let tempPath = NSTemporaryDirectory() + "glimmer-cmd-\(UUID().uuidString).log"
    defer { try? FileManager.default.removeItem(atPath: tempPath) }
    guard let command = try? spawnServer(binary: "/usr/bin/env", arguments: args, port: 0, logPath: tempPath) else { return (127, "") }
    let deadline = ContinuousClock.now.advanced(by: .seconds(timeoutSeconds))
    while command.process.isRunning && ContinuousClock.now < deadline { usleep(50_000) }
    let timeout = command.process.isRunning
    stopServer(command)
    return (timeout ? 124 : command.process.terminationStatus, (try? String(contentsOfFile: tempPath, encoding: .utf8)) ?? "")
}
func stopServer(_ server: ServerHandle) {
    if server.process.isRunning {
        server.process.terminate()
        let deadline = Date().addingTimeInterval(5.0)
        while server.process.isRunning && Date() < deadline { usleep(50_000) }
        if server.process.isRunning { kill(server.process.processIdentifier, SIGKILL) }
    }
    server.process.waitUntilExit()
    try? server.logHandle.close()
}
func spawnServer(binary: String, arguments: [String], port: Int, logPath: String) throws -> ServerHandle {
    FileManager.default.createFile(atPath: logPath, contents: nil)
    guard let handle = FileHandle(forWritingAtPath: logPath) else { throw H2HError(description: "cannot open log file \(logPath)") }
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: binary)
    proc.arguments = arguments
    proc.standardOutput = handle
    proc.standardError = handle
    if arguments == ["serve"] {
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        proc.arguments = ["MAGNITUDE_PORT=\(port)", binary, "serve"]
    }
    do { try proc.run() } catch { try? handle.close(); throw error }
    return ServerHandle(process: proc, logHandle: handle)
}
func applyStringOption(_ flag: String, value: String, opts: inout BenchOptions) -> Bool {
    switch flag {
    case "--basalt-bin": opts.basaltBin = value
    case "--llama-bin": opts.llamaBin = value
    case "--magnitude-bin": opts.magnitudeBin = value
    case "--strata-bin": opts.strataBin = value
    case "--native-model": opts.nativePath = value
    case "--models-json": opts.manifest = value
    case "--model": opts.modelPath = value
    case "--draft": opts.draftPath = value
    case "--output-dir": opts.outputDir = value
    case "--kv-mode": opts.kvMode = value
    case "--cache-policy": opts.cachePolicy = value
    case "--offload-policy": opts.offloadPolicy = value
    default: return false
    }
    return true
}
func list<T: Hashable>(_ value: String, _ parse: (String) -> T?) throws -> [T] {
    let parts = value.components(separatedBy: ","), parsed = parts.compactMap(parse)
    guard !parsed.isEmpty, Set(parsed).count == parts.count else { throw H2HError(description: "Invalid or duplicate list item in \(value)") }
    return parsed
}
func applyTypedOption(_ flag: String, value: String, opts: inout BenchOptions) throws {
    if applyStringOption(flag, value: value, opts: &opts) { return }
    switch flag {
    case "--port": opts.port = Int(value) ?? 0
    case "--repeats": opts.repeats = Int(value) ?? 0
    case "--max-tokens": opts.maxTokens = Int(value) ?? 0
    case "--contexts": opts.contexts = try list(value) { Int($0) }
    case "--formats": opts.formats = try list(value, QuantFormat.init(rawValue:))
    default: throw H2HError(description: "Unknown option \(flag)")
    }
}
func parseOptions(_ args: [String]) throws -> BenchOptions {
    var opts = BenchOptions(), i = 1
    while i < args.count {
        let arg = args[i]
        if arg == "-h" || arg == "--help" { opts.showHelp = true; return opts }
        if arg == "--user-tokens" { opts.userTokensOnly = true; i += 1; continue }
        if arg == "--dry-run" { opts.dryRun = true; i += 1; continue }
        guard i + 1 < args.count else { throw H2HError(description: "\(arg) requires a value") }
        try applyTypedOption(arg, value: args[i + 1], opts: &opts)
        i += 2
    }
    guard (1...65535).contains(opts.port), (5...1000).contains(opts.repeats), (2...8192).contains(opts.maxTokens),
          opts.contexts.allSatisfy({ (1...131072).contains($0) }), opts.cachePolicy == "cold",
          opts.kvMode == "bf16", opts.offloadPolicy == "gpu_resident" else { throw H2HError(description: "Invalid workload or unsupported KV/cache/offload policy") }
    if let manifest = opts.manifest {
        guard opts.modelPath == nil, opts.nativePath == nil, opts.draftPath == nil else { throw H2HError(description: "Conflicting model sources") }
        opts.models = try JSONDecoder().decode([String: Model].self, from: Data(contentsOf: URL(fileURLWithPath: manifest)))
        guard opts.models.keys.allSatisfy({ QuantFormat(rawValue: $0) != nil }) else { throw H2HError(description: "Unknown model format") }
    } else if let model = opts.modelPath {
        guard opts.formats.count == 1 else { throw H2HError(description: "Use --formats with one format or provide --models-json") }
        opts.models[opts.formats[0].rawValue] = Model(path: model, nativePath: opts.nativePath, draft: opts.draftPath)
    } else if opts.draftPath != nil || opts.nativePath != nil { throw H2HError(description: "A draft needs a target") }
    return opts
}
func checkIdleCI() -> (idle: Bool, detail: String) {
    let res = runShortCommand(["gh", "run", "list", "-L", "100", "--workflow=Unit Tests", "--json", "status,databaseId"])
    guard res.status == 0, let rows = try? JSONSerialization.jsonObject(with: Data(res.output.utf8)) as? [[String: Any]] else { return (false, "gh run list unavailable (status=\(res.status))") }
    let busy = rows.filter { $0["status"] as? String != "completed" }
    return busy.isEmpty ? (true, "idle") : (false, "\(busy.count) Unit Tests run(s) active/queued")
}
func binaryPath(for engine: EngineID, opts: BenchOptions) -> String {
    switch engine {
    case .basalt: opts.basaltBin
    case .llamaServer: opts.llamaBin
    case .magnitude: opts.magnitudeBin
    case .strata: opts.strataBin
    }
}
func verify(_ path: String, hashes: [String]?, gguf: Bool, opts: BenchOptions) throws {
    let root = URL(fileURLWithPath: path), fm = FileManager.default
    let files = gguf ? [root] : try fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    guard !files.isEmpty, hashes == nil || files.count == hashes?.count else { throw H2HError(description: "Unexpected shards for \(path)") }
    for (file, hash) in zip(files, hashes ?? []) {
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        var state = SHA256()
        while let chunk = try handle.read(upToCount: 8 << 20), !chunk.isEmpty { state.update(data: chunk) }
        guard state.finalize().map({ String(format: "%02x", $0) }).joined() == hash else { throw H2HError(description: "Wrong SHA256 for \(file.lastPathComponent)") }
    }
    if gguf { return }
    let inspect = runShortCommand([opts.basaltBin, "models", "inspect", path, "--json"], timeoutSeconds: 30)
    let obj = try JSONSerialization.jsonObject(with: Data(inspect.output.utf8)) as? [String: Any]
    guard inspect.status == 0, obj?["intact"] as? Bool == true else { throw H2HError(description: "Snapshot failed inspection for \(path)") }
}
func provisioned(_ path: String?) -> Bool { path.map { FileManager.default.isReadableFile(atPath: $0) } ?? false }
func serverCommand(_ entry: Entry, _ opts: BenchOptions, _ cell: Cell) -> [String]? {
    guard let model = opts.models[entry.format.rawValue], provisioned(model.path) else { return nil }
    let draft = cell.draft == .dflash2 ? model.draft : nil, port = String(opts.port)
    if cell.draft == .dflash2 && !provisioned(draft) { return nil }
    if entry.engine != .basalt && !entry.format.gguf { return nil }
    switch entry.engine {
    case .basalt:
        guard let target = entry.format.gguf ? model.nativePath : model.path, provisioned(target) else { return nil }
        return ["serve", "--rest", "--model", target, "--port", port, "--prompt-cache-mb", "0", "--session-log", "off"] +
            (draft.map { ["--mtp", "--mtp-model", $0, "--mtp-block", "16"] } ?? ["--no-speculative"])
    case .llamaServer:
        let context = String(cell.context * 2 + opts.maxTokens + 256)
        return ["-m", model.path, "--port", port, "-c", context, "-np", "1", "-ngl", "999", "-fa", "on", "-ctk", opts.kvMode, "-ctv", opts.kvMode] +
            (draft.map { ["--spec-type", "draft-dflash", "-md", $0, "--spec-draft-n-max", "15"] } ?? ["--spec-type", "none"])
    case .magnitude:
        guard draft == nil, let id = model.magnitudeID, id == "hf:\(entry.format.target.repo)/\(URL(fileURLWithPath: model.path).lastPathComponent)" else { return nil }
        return ["serve"]
    case .strata:
        return strataCommand(model, cell: cell, draft: draft, opts: opts)
    }
}
func strataCommand(_ model: Model, cell: Cell, draft: String?, opts: BenchOptions) -> [String]? {
    guard let profile = model.strataProfiles?[cell.draft.rawValue],
          let data = try? Data(contentsOf: URL(fileURLWithPath: profile)),
          let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let args = json["args"] as? [String], draft.map(args.contains) ?? true,
          args.contains(["--model", model.path]), args.contains(["--kv", opts.kvMode]) else { return nil }
    return ["serve", "--profile", profile, "--port", String(opts.port), "--offline"]
}
func probe(_ opts: BenchOptions) -> [CapabilityRow] {
    let llama = runShortCommand([opts.llamaBin, "--help"]).output
    let strata = runShortCommand([opts.strataBin, "--version"]).output
    var rows = [CapabilityRow]()
    for format in opts.formats {
        for engine in EngineID.allCases {
            let present = FileManager.default.isExecutableFile(atPath: binaryPath(for: engine, opts: opts))
            for draft in DraftMode.allCases {
                let cell = Cell(draft: draft, context: 128, sampler: .greedy)
                let args = serverCommand(Entry(engine: engine, format: format), opts, cell)
                let supported = (engine != .llamaServer || draft == .plain || llama.components(separatedBy: ",").contains("draft-dflash"))
                    && (engine != .strata || strata.contains("0.2.44"))
                let ready = present && args != nil && supported
                rows.append(CapabilityRow(engine: engine, format: format, draft: draft, binaryPresent: present,
                    status: ready ? "READY" : "INCOMPLETE", reason: ready ? nil : "Unavailable binary, version, target, draft or profile"))
            }
        }
    }
    return rows
}
func buildPromptText(spec: PromptSpec, contextTokens: Int) -> String {
    let room = max(0, contextTokens - chatTemplateTokens - spec.baseTokens)
    let lines = (0..<(room / spec.lineTokens)).map { String(format: "[%03d] ", $0 % 1000) + spec.filler }
    let digestLine = String(repeating: "x ", count: room % spec.lineTokens) + "GLIMMER-1780-CANARY"
    return ([spec.lead] + lines + [digestLine, spec.question]).joined(separator: "\n")
}
func median(_ values: [Double]) -> Double {
    guard !values.isEmpty else { return 0 }
    let s = values.sorted(), mid = s.count / 2
    return s.count.isMultiple(of: 2) ? 0.5 * (s[mid - 1] + s[mid]) : s[mid]
}
func pairedBootstrapCI(basalt: [Double], baseline: [Double], isRatio: Bool, iterations: Int = 2000) -> PairedCI? {
    let n = basalt.count
    guard n == baseline.count, n >= 5, iterations > 0 else { return nil }
    let paired = zip(basalt, baseline).map { isRatio ? $0 / $1 : $0 - $1 }
    guard basalt.allSatisfy({ $0.isFinite && $0 > 0 }), baseline.allSatisfy({ $0.isFinite && $0 > 0 }),
          paired.allSatisfy(\.isFinite) else { return nil }
    var rng = SplitMix64(state: 1780), boots: [Double] = [], draw = [Double](repeating: 0, count: n)
    boots.reserveCapacity(iterations)
    for _ in 0 ..< iterations {
        for j in 0 ..< n { draw[j] = paired[rng.nextIndex(upperBound: n)] }
        boots.append(median(draw))
    }
    boots.sort()
    return PairedCI(point: median(paired), low95: boots[Int(Double(iterations) * 0.025)], high95: boots[min(iterations - 1, Int(Double(iterations) * 0.975))], sampleCount: n)
}
func complete(_ samples: [Sample], for entry: Entry, match: Match) -> Bool {
    guard match.repeats >= 5, samples.count == match.repeats else { return false }
    for (index, sample) in samples.enumerated() {
        guard sample.error == nil, sample.index == index, sample.cell == match.cell, sample.entry == entry,
              !sample.outputSHA.isEmpty, sample.promptTokens == match.cell.context, sample.emitted >= 2,
              (sample.draftTokens > 0) == (match.cell.draft == .dflash2),
              [sample.ttft, sample.decodeTPS, sample.prefillTPS].allSatisfy({ $0.isFinite && $0 > 0 }) else { return false }
        if entry.engine == .basalt {
            guard let t = sample.telemetry, t.peakGB > 0, t.peakGB.isFinite, t.kernelHits > 0 else { return false }
        }
    }
    return true
}
func matched(_ left: [Sample], _ right: [Sample], _ match: Match) -> Bool {
    complete(left, for: match.candidate, match: match) && complete(right, for: match.rival, match: match) &&
        zip(left, right).allSatisfy { $0.promptID == $1.promptID && $0.promptSHA == $1.promptSHA &&
            $0.promptTokens == $1.promptTokens && $0.emitted == $1.emitted }
}
func decide(_ match: Match, _ left: [Sample], _ right: [Sample], quality: Quality?, greedyParity: Bool) -> Decision {
    var out = Decision(match: match, reason: (left + right).compactMap(\.error).first ?? "Incomplete or unmatched repetitions")
    guard matched(left, right, match) else { return out }
    let a = left.map(\.decodeTPS), b = right.map(\.decodeTPS)
    guard let r = pairedBootstrapCI(basalt: a, baseline: b, isRatio: true),
          let d = pairedBootstrapCI(basalt: a, baseline: b, isRatio: false), let peak = left.compactMap({ $0.telemetry?.peakGB }).max() else { return out }
    out.decodeRatioCI = r
    out.decodeDiffCI = d
    out.peakGB = peak
    let prefill = median(left.map(\.prefillTPS)) / median(right.map(\.prefillTPS))
    out.prefillRatio = prefill
    let faster = min(r.point, r.low95, median(a) / median(b)) > 1 && d.low95 > 0
    var wins: Bool
    if match.target.isPVMACaQ {
        guard let quality, let delta = quality.delta else { out.reason = "Missing source INT4 perplexity comparison"; return out }
        out.pplDelta = delta
        wins = faster && min(r.point, median(a) / median(b)) >= 1.15 && peak <= 18.18 && quality.passes(match.target)
    } else {
        let parity = match.cell.sampler == .greedy ? left.map(\.outputSHA) == right.map(\.outputSHA) : greedyParity
        wins = faster && prefill >= 0.98 && parity
    }
    out.verdict = wins ? .win : .loss
    out.reason = wins ? "All gates passed" : "Speed, prefill, peak memory or quality outside gate"
    return out
}
func object(_ data: Data) throws -> [String: Any] {
    guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any], obj["error"] == nil else { throw H2HError(description: "Malformed server reply or stream error") }
    return obj
}
func telemetry(_ base: String, prefix: String) async throws -> Telemetry {
    var stats = [String: Any]()
    for (name, path) in [("frontier", "/v1/telemetry/frontier"), ("stats", "/api/v1/stats")] {
        let (data, response) = try await URLSession.shared.data(from: URL(string: base + path)!)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw H2HError(description: "Missing \(name)") }
        stats = try object(data)
        try data.write(to: URL(fileURLWithPath: "\(prefix).\(name).json"), options: .withoutOverwriting)
    }
    guard let nk = stats["nativeKernelStatus"] as? [String: Any], nk["silent_fallback_detected"] as? Bool == false,
          let hits = nk["custom_kernel_hits"] as? Int, let fused = nk["fused_sdpa_hits"] as? Int,
          nk["custom_kernel_fallbacks"] as? Int == 0, nk["unfused_sdpa_fallbacks"] as? Int == 0,
          let health = stats["health"] as? [String: Any], let issues = health["degenerateOutputs"] as? [String: Int],
          issues.values.allSatisfy({ $0 == 0 }), let bytes = stats["gpuPeakBytes"] as? Double else { throw H2HError(description: "Fallback, degenerate output or missing telemetry") }
    let slo = stats["servingSLO"] as? [String: Any]
    return Telemetry(peakGB: bytes / 1e9, kernelHits: max(hits, fused), draftTokens: stats["draftTokens"] as? Int ?? 0,
        prefillTPS: slo?["sample_count"] as? Int == 1 ? slo?["prefill_tokens_per_second"] as? Double : nil)
}
func digest(_ text: String) -> String { SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined() }
func parsePurePrefillSeconds(_ obj: [String: Any]) -> Double? {
    if let t = obj["timings"] as? [String: Any], let ms = (t["prompt_ms"] as? NSNumber)?.doubleValue, ms > 0 { return ms / 1000.0 }
    if let ns = (obj["prompt_eval_duration"] as? NSNumber)?.doubleValue, ns > 0 { return ns / 1e9 }
    if let u = obj["usage"] as? [String: Any] {
        if let sec = (u["prefill_seconds"] as? NSNumber)?.doubleValue, sec > 0 { return sec }
        if let ms = (u["prefill_ms"] as? NSNumber)?.doubleValue, ms > 0 { return ms / 1000.0 }
    }
    return nil
}
func waitUntilServerReady(baseURL: String, server: ServerHandle, timeoutSeconds: Int = 180) async -> Bool {
    let deadline = Date().addingTimeInterval(TimeInterval(timeoutSeconds))
    while Date() < deadline {
        if !server.process.isRunning { return false }
        for path in ["/api/v1/stats", "/health", "/v1/models"] {
            if let url = URL(string: "\(baseURL)\(path)"), let (_, resp) = try? await URLSession.shared.data(for: URLRequest(url: url, timeoutInterval: 2)),
               let code = (resp as? HTTPURLResponse)?.statusCode, (200 ..< 300).contains(code) { return true }
        }
        try? await Task.sleep(for: .milliseconds(500))
    }
    return false
}
func outputDigest(reasoning: String, answer: String) -> String { digest("\(reasoning.utf8.count):\(reasoning)\(answer)") }
func stream(_ baseURL: String, prompt: String, opts: BenchOptions, sample s: inout Sample) async throws {
    let model = s.entry.engine == .magnitude ? opts.models[s.entry.format.rawValue]?.magnitudeID : nil
    let sampler = s.cell.sampler, maxTokens = opts.maxTokens
    guard let url = URL(string: "\(baseURL)/v1/chat/completions") else { throw H2HError(description: "invalid chat URL") }
    var req = URLRequest(url: url)
    req.httpMethod = "POST"
    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
    req.timeoutInterval = 300
    req.httpBody = try JSONSerialization.data(withJSONObject: [
        "model": model ?? "muse-glimmer-1.5-30b", "stream": true, "stream_options": ["include_usage": true],
        "temperature": sampler.temperature, "seed": 42, "max_tokens": maxTokens,
        "stop": stopSequences, "messages": [["role": "user", "content": prompt]],
    ])
    let t0 = ContinuousClock.now
    var first: ContinuousClock.Instant?, last: ContinuousClock.Instant?, reasoning = "", answer = "", done = false
    let (bytes, response) = try await URLSession.shared.bytes(for: req)
    guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw H2HError(description: "HTTP request failed") }
    for try await line in bytes.lines where line.hasPrefix("data:") {
        let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
        if payload == "[DONE]" { done = true; break }
        let obj = try object(Data(payload.utf8)), usage = obj["usage"] as? [String: Any]
        let delta = (obj["choices"] as? [[String: Any]])?.first?["delta"] as? [String: Any]
        let thought = delta?["reasoning_content"] as? String ?? delta?["reasoning"] as? String ?? "", content = delta?["content"] as? String ?? ""
        s.prefillSeconds = parsePurePrefillSeconds(obj) ?? s.prefillSeconds
        s.promptTokens = usage?["prompt_tokens"] as? Int ?? s.promptTokens
        s.emitted = usage?["completion_tokens"] as? Int ?? s.emitted
        if let timing = obj["timings"] as? [String: Any] {
            guard timing["cache_n"] as? Int ?? 0 == 0 else { throw H2HError(description: "Unexpected cache reuse") }
            s.draftTokens = timing["draft_n"] as? Int ?? s.draftTokens
        }
        if !thought.isEmpty || !content.isEmpty { last = .now; first = first ?? last; reasoning += thought; answer += content }
    }
    guard done, let first, let last, last > first, (2...maxTokens).contains(s.emitted), s.promptTokens > 0 else {
        throw H2HError(description: "Incomplete stream or missing token counts")
    }
    guard s.promptTokens == s.cell.context else { throw H2HError(description: "Expected \(s.cell.context) prompt tokens, got \(s.promptTokens)") }
    s.ttft = (first - t0) / .seconds(1)
    s.decodeTPS = Double(s.emitted - 1) / ((last - first) / .seconds(1))
    s.outputSHA = outputDigest(reasoning: reasoning, answer: answer)
}
func save<T: Encodable>(_ value: T, _ path: String) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(value).write(to: URL(fileURLWithPath: path), options: .withoutOverwriting)
}
func measure(_ entry: Entry, _ match: Match, _ index: Int, _ opts: BenchOptions) async throws -> Sample {
    let spec = promptCorpus[index % promptCorpus.count], cell = match.cell
    let prompt = buildPromptText(spec: spec, contextTokens: cell.context)
    let pair = "\(match.target.rawValue)-vs-\(match.rival.engine.rawValue)-\(match.rival.format.rawValue)"
    let prefix = "\(opts.outputDir)/\(pair)-\(cell.context)-\(cell.sampler.rawValue)-\(cell.draft.rawValue)-r\(index)-\(entry.engine.rawValue)-\(entry.format.rawValue)"
    var sample = Sample(entry: entry, cell: cell, index: index, promptID: spec.id, promptSHA: digest(prompt))
    do {
        let base = "http://127.0.0.1:\(opts.port)"
        guard let args = serverCommand(entry, opts, cell) else { throw H2HError(description: "Unsupported command") }
        guard runShortCommand(["/usr/sbin/lsof", "-nP", "-iTCP:\(opts.port)", "-sTCP:LISTEN"]).status == 1 else { throw H2HError(description: "Port busy or unavailable") }
        let server = try spawnServer(binary: binaryPath(for: entry.engine, opts: opts), arguments: args, port: opts.port, logPath: prefix + ".server.log")
        defer { stopServer(server) }
        guard await waitUntilServerReady(baseURL: base, server: server) else { throw H2HError(description: "Server failed to start, check log") }
        try await stream(base, prompt: prompt, opts: opts, sample: &sample)
        if entry.engine == .basalt {
            let tel = try await telemetry(base, prefix: prefix)
            sample.telemetry = tel
            sample.draftTokens = tel.draftTokens
            if sample.prefillSeconds == 0, let rate = tel.prefillTPS, rate > 0 { sample.prefillSeconds = Double(sample.promptTokens) / rate }
        }
        guard server.process.isRunning else { throw H2HError(description: "Server exited during measurement") }
    } catch { sample.error = String(describing: error) }
    try save(sample, prefix + ".sample.json")
    return sample
}
func runPair(_ match: Match, opts: BenchOptions, greedy: inout Bool) async throws -> Decision {
    guard promptCorpus.allSatisfy({ match.cell.context >= chatTemplateTokens + $0.baseTokens }) else {
        return Decision(match: match, reason: "Context too short for the 152-token chat template plus user text. Try --user-tokens.")
    }
    var left = [Sample](), right = [Sample]()
    for index in 0..<match.repeats {
        let order = index.isMultiple(of: 2) ? [match.candidate, match.rival] : [match.rival, match.candidate]
        for engine in order {
            let sample = try await measure(engine, match, index, opts)
            if engine == match.candidate { left.append(sample) } else { right.append(sample) }
            if sample.error != nil { break }
        }
        if left.last?.error != nil || right.last?.error != nil { break }
    }
    let out = decide(match, left, right, quality: opts.models[match.target.rawValue]?.quality, greedyParity: greedy)
    if match.cell.sampler == .greedy { greedy = out.decodeRatioCI != nil && left.map(\.outputSHA) == right.map(\.outputSHA) }
    return out
}
func runMatrix(_ opts: BenchOptions, caps: [CapabilityRow]) async throws -> [Decision] {
    var results = [Decision]()
    for row in caps where row.engine == .basalt {
        let pv = row.format.isPVMACaQ
        let rivals = caps.filter { $0.draft == row.draft && (pv ? !$0.format.isPVMACaQ : $0.engine != .basalt && $0.format == row.format) }
        for rival in rivals {
            for length in opts.servedContexts {
                var greedy = false
                for sampler in opts.samplers {
                    let match = Match(target: row.format, rival: Entry(engine: rival.engine, format: rival.format),
                        cell: Cell(draft: row.draft, context: length, sampler: sampler), repeats: opts.repeats)
                    if let reason = row.reason ?? rival.reason { results.append(Decision(match: match, reason: reason)) }
                    else { results.append(try await runPair(match, opts: opts, greedy: &greedy)) }
                }
            }
        }
    }
    return results
}
func runSelfChecks() throws {
    let cell = Cell(draft: .plain, context: 280, sampler: .greedy)
    let rival = Entry(engine: .llamaServer, format: .ggufQ4KM)
    let match = Match(target: .ggufQ4KM, rival: rival, cell: cell, repeats: 5)
    var left = (0..<5).map { Sample(entry: match.candidate, cell: cell, index: $0, promptID: "p", promptSHA: "a", outputSHA: outputDigest(reasoning: "a", answer: "bc"),
        promptTokens: 280, emitted: 16, ttft: 0.1, decodeTPS: 20, prefillSeconds: 0.1, telemetry: Telemetry(peakGB: 18, kernelHits: 1, draftTokens: 0, prefillTPS: nil)) }
    var right = left.map { var s = $0; s.entry = rival; s.decodeTPS = 10; s.telemetry = nil; return s }
    func verdict() -> CellVerdict { decide(match, left, right, quality: nil, greedyParity: false).verdict }
    guard verdict() == .win else { throw H2HError(description: "Expected valid matched sample") }
    for mutate in [ { (s: inout Sample) in s.prefillSeconds = 0 }, { $0.emitted = 17 }, { $0.draftTokens = 1 },
                    { $0.cell = Cell(draft: .plain, context: 280, sampler: .temp07) }, { $0.index = 3 }, { $0.promptTokens = 279 }] {
        let saved = right[0]
        mutate(&right[0])
        guard verdict() == .incomplete else { throw H2HError(description: "Accepted invalid measurement") }
        right[0] = saved
    }
    let pv = Match(target: .pvMacaq4Bit, rival: rival, cell: cell, repeats: 5)
    let converted = left.map { var s = $0; s.entry = pv.candidate; return s }
    let quality = Quality(sourceRevision: QuantFormat.mlx4Bit.target.revision, corpusSHA256: digest("test"), sourcePPL: 10, targetPPL: 10.3)
    guard decide(pv, converted, right, quality: nil, greedyParity: true).verdict == .incomplete,
          decide(pv, converted, right, quality: quality, greedyParity: false).verdict == .win else { throw H2HError(description: "PV quality gate failed") }
    left[0].promptTokens = 279; right[0].promptTokens = 279
    guard verdict() == .incomplete else { throw H2HError(description: "Accepted equally short prompts") }
    left[0].promptTokens = 280; right[0].promptTokens = 280; right[0].outputSHA = outputDigest(reasoning: "ab", answer: "c")
    guard verdict() == .loss else { throw H2HError(description: "Missed reasoning/answer boundary mismatch") }
    right[0].emitted = 1
    guard verdict() == .incomplete else { throw H2HError(description: "Accepted single token") }
    right.removeFirst()
    guard verdict() == .incomplete else { throw H2HError(description: "Accepted incomplete pair") }
}
func main() async throws -> Int32 {
    let opts = try parseOptions(CommandLine.arguments)
    if opts.showHelp {
        print("swift scripts/bench_glimmer_h2h.swift [--dry-run] [--model PATH --formats FORMAT [--native-model DIR] [--draft PATH] | --models-json FILE] [--repeats N>=5] [--contexts 128,4096,16384,32768] [--user-tokens (add 152 framing tokens)] [--output-dir DIR]")
        return 0
    }
    try runSelfChecks()
    let caps = probe(opts), fm = FileManager.default, output = URL(fileURLWithPath: opts.outputDir)
    let need = opts.formats.map { $0.target.bytes + $0.drafter.bytes }.max() ?? 0
    let avail = (try? URL(fileURLWithPath: fm.currentDirectoryPath).resourceValues(forKeys: [.volumeAvailableCapacityKey]))?.volumeAvailableCapacity ?? 0
    if opts.dryRun {
        print("DRY-RUN SELF-CHECK PASSED | served contexts \(opts.servedContexts) | \(caps.count) cells, \(caps.filter { $0.status == "READY" }.count) ready | disk \(avail) / \(3 * need) bytes")
        for pin in pinnedArtifacts { print("\(pin.repo)@\(pin.revision) \(pin.bytes) B") }
        return 0
    }
    let ci = checkIdleCI()
    guard ci.idle, avail >= 3 * need, !opts.models.isEmpty else { throw H2HError(description: "Check models, disk and CI (\(ci.detail))") }
    try fm.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
    try fm.createDirectory(at: output, withIntermediateDirectories: false)
    try save(caps, output.path + "/capabilities.json")
    try save(opts, output.path + "/configuration.json")
    for format in opts.formats {
        guard let model = opts.models[format.rawValue] else { continue }
        try verify(model.path, hashes: format.isPVMACaQ ? model.weightsSHA256 ?? [] : format.target.hashes, gguf: format.gguf, opts: opts)
        if format.gguf, let native = model.nativePath {
            try verify(native, hashes: model.weightsSHA256, gguf: false, opts: opts)
            let config = try object(Data(contentsOf: URL(fileURLWithPath: native + "/config.json")))
            let layers = config["gguf_quantization"] as? [String: [String: Any]]
            guard layers?.values.contains(where: { $0["type"] as? String == (format == .ggufQ4KM ? "q4K" : "iq4XS") }) == true
            else { throw H2HError(description: "Missing native GGUF blocks in \(native)") }
        }
        if let draft = model.draft { try verify(draft, hashes: format.drafter.hashes, gguf: format.gguf, opts: opts) }
    }
    let lock = GPULockHandle()
    try lock.acquire()
    defer { lock.release() }
    let results = try await runMatrix(opts, caps: caps)
    try save(results, output.path + "/verdict.json")
    return !results.isEmpty && results.allSatisfy({ $0.verdict == .win }) ? 0 : 1
}
do { exit(try await main()) } catch { print("FAIL \(error)"); exit(1) }
