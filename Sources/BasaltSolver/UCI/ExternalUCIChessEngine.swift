import BasaltEnvs
import Foundation

public enum UCIChessOptionKind: String, Sendable, Codable, Equatable {
    case check, spin, combo, button, string
}

public struct UCIChessOption: Sendable, Codable, Equatable {
    public let name: String
    public let kind: UCIChessOptionKind
    public let defaultValue: String?
    public let minValue: Int?
    public let maxValue: Int?
    public let variants: [String]
}

public struct UCIChessIdentity: Sendable, Codable, Equatable {
    public let name: String
    public let author: String?
    public let options: [String: UCIChessOption]

    public func hasOption(_ key: String) -> Bool {
        options.keys.contains { $0.caseInsensitiveCompare(key) == .orderedSame }
    }

    public var supportsChess960: Bool { hasOption("UCI_Chess960") }
    public var supportsMultiPV: Bool { hasOption("MultiPV") }
    public var supportsWDL: Bool { hasOption("UCI_ShowWDL") }
    public var supportsLimitStrength: Bool { hasOption("UCI_LimitStrength") }
}

public enum UCIChessScoreBound: String, Sendable, Codable, Equatable {
    case exact, lowerbound, upperbound
}

public enum UCIChessScore: Sendable, Codable, Equatable {
    case cp(Int)
    case mate(Int)

    public func centipawnEquivalent(mateValue: Int = 30_000) -> Int {
        switch self {
        case .cp(let value):
            return value
        case .mate(let plies):
            let penalty = plies.magnitude > UInt(Int.max / 100) ? Int.max : Int(plies.magnitude) * 100
            let clamped = max(1, mateValue > penalty ? mateValue - penalty : 1)
            return plies >= 0 ? clamped : -clamped
        }
    }
}

public struct UCIChessWDL: Sendable, Codable, Equatable {
    public let win: Int
    public let draw: Int
    public let loss: Int

    public init(win: Int, draw: Int, loss: Int) {
        self.win = win
        self.draw = draw
        self.loss = loss
    }

    public var expectedScore: Double {
        let total = max(1, win + draw + loss)
        return (Double(win) + 0.5 * Double(draw)) / Double(total)
    }
}

public struct UCIChessInfoLine: Sendable, Codable, Equatable {
    public var depth: Int?
    public var selDepth: Int?
    public var multiPV: Int = 1
    public var score: UCIChessScore?
    public var scoreBound: UCIChessScoreBound = .exact
    public var wdl: UCIChessWDL?
    public var nodes: Int?
    public var nps: Int?
    public var timeMs: Int?
    public var pv: [String] = []
    public var rawString: String?

    public init() {}
}

public struct UCIChessBestMove: Sendable, Codable, Equatable {
    public let bestMove: String?
    public let ponderMove: String?
    public let infoLines: [UCIChessInfoLine]
    public let multiPVLines: [Int: UCIChessInfoLine]

    public var primaryInfo: UCIChessInfoLine? { multiPVLines[1] ?? infoLines.last }
}

public struct UCIChessSearchLimits: Sendable, Codable, Equatable {
    public var moveTimeMs: Int?
    public var depth: Int?
    public var nodes: Int?
    public var wtimeMs: Int?
    public var btimeMs: Int?
    public var wincMs: Int?
    public var bincMs: Int?
    public var movesToGo: Int?
    public var infinite: Bool

    public init(
        moveTimeMs: Int? = nil,
        depth: Int? = nil,
        nodes: Int? = nil,
        infinite: Bool = false
    ) {
        self.moveTimeMs = moveTimeMs
        self.depth = depth
        self.nodes = nodes
        self.infinite = infinite
    }

    public static func clock(
        wtimeMs: Int,
        btimeMs: Int,
        wincMs: Int = 0,
        bincMs: Int = 0,
        movesToGo: Int? = nil
    ) -> UCIChessSearchLimits {
        var limits = UCIChessSearchLimits()
        limits.wtimeMs = wtimeMs
        limits.btimeMs = btimeMs
        limits.wincMs = wincMs
        limits.bincMs = bincMs
        limits.movesToGo = movesToGo
        return limits
    }

    public func goCommand() -> String {
        if infinite { return "go infinite" }
        var parts = ["go"]
        if let moveTimeMs { parts.append("movetime \(max(1, moveTimeMs))") }
        if let depth { parts.append("depth \(max(1, depth))") }
        if let nodes { parts.append("nodes \(max(1, nodes))") }
        appendClockTokens(into: &parts)
        return parts.count == 1 ? "go movetime 50" : parts.joined(separator: " ")
    }

    private func appendClockTokens(into parts: inout [String]) {
        if let wtimeMs { parts.append("wtime \(max(1, wtimeMs))") }
        if let btimeMs { parts.append("btime \(max(1, btimeMs))") }
        if let wincMs { parts.append("winc \(max(0, wincMs))") }
        if let bincMs { parts.append("binc \(max(0, bincMs))") }
        if let movesToGo { parts.append("movestogo \(max(1, movesToGo))") }
    }
}

public enum UCIChessProtocolCodec: Sendable {
    public static func positionCommand(fen: String?, movesUCI: [String] = []) -> String {
        let base = fen.map { "position fen \($0)" } ?? "position startpos"
        return movesUCI.isEmpty ? base : "\(base) moves \(movesUCI.joined(separator: " "))"
    }

    public static func setOptionCommand(name: String, value: String?) -> String {
        if let value {
            return "setoption name \(name) value \(value)"
        }
        return "setoption name \(name)"
    }

    public static func parseBestMove(_ line: String) -> (bestMove: String?, ponderMove: String?)? {
        let tokens = line.split(whereSeparator: \.isWhitespace).map(String.init)
        guard tokens.first == "bestmove", tokens.count >= 2 else { return nil }
        let best = tokens[1] == "(none)" ? nil : tokens[1]
        var ponder: String?
        if tokens.count >= 4, tokens[2] == "ponder", tokens[3] != "(none)" {
            ponder = tokens[3]
        }
        return (best, ponder)
    }

    public static func parseOption(_ line: String) -> UCIChessOption? {
        let tokens = line.split(whereSeparator: \.isWhitespace).map(String.init)
        guard tokens.first == "option",
              let nameIdx = tokens.firstIndex(of: "name"),
              let typeIdx = tokens.firstIndex(of: "type"),
              typeIdx > nameIdx + 1,
              typeIdx + 1 < tokens.count,
              let kind = UCIChessOptionKind(rawValue: tokens[typeIdx + 1].lowercased())
        else { return nil }
        let name = tokens[(nameIdx + 1) ..< typeIdx].joined(separator: " ")
        return extractOptionMetadata(name: name, kind: kind, tail: Array(tokens.dropFirst(typeIdx + 2)))
    }

    public static func parseInfo(_ line: String) -> UCIChessInfoLine? {
        let tokens = line.split(whereSeparator: \.isWhitespace).map(String.init)
        guard tokens.first == "info" else { return nil }
        var info = UCIChessInfoLine()
        var idx = 1
        while idx < tokens.count {
            let key = tokens[idx]
            if key == "string" {
                info.rawString = tokens.dropFirst(idx + 1).joined(separator: " ")
                break
            }
            if key == "pv" {
                info.pv = Array(tokens.dropFirst(idx + 1))
                break
            }
            idx += advanceInfoToken(key: key, tokens: tokens, index: idx, info: &info)
        }
        return info
    }

    public static func validateMove(_ rawUCI: String, on position: Chess) throws(UCIChessError) -> String {
        do {
            let action = try position.action(uci: Substring(rawUCI))
            return position.uci(forAction: action) ?? rawUCI
        } catch { throw .illegalEngineMove(uci: rawUCI, fen: position.fen) }
    }

    private static func extractOptionMetadata(name: String, kind: UCIChessOptionKind, tail: [String]) -> UCIChessOption {
        var defaultVal: String?
        var minVal: Int?
        var maxVal: Int?
        var variants: [String] = []
        var idx = 0
        while idx < tail.count {
            let token = tail[idx]
            if token == "default", idx + 1 < tail.count {
                let end = nextKeywordIndex(in: tail, from: idx + 1)
                defaultVal = tail[(idx + 1) ..< end].joined(separator: " ")
                idx = end
            } else if token == "min", idx + 1 < tail.count {
                minVal = Int(tail[idx + 1]); idx += 2
            } else if token == "max", idx + 1 < tail.count {
                maxVal = Int(tail[idx + 1]); idx += 2
            } else if token == "var", idx + 1 < tail.count {
                let end = nextKeywordIndex(in: tail, from: idx + 1)
                variants.append(tail[(idx + 1) ..< end].joined(separator: " "))
                idx = end
            } else {
                idx += 1
            }
        }
        return UCIChessOption(name: name, kind: kind, defaultValue: defaultVal, minValue: minVal, maxValue: maxVal, variants: variants)
    }

    private static func nextKeywordIndex(in tokens: [String], from start: Int) -> Int {
        let keywords: Set<String> = ["default", "min", "max", "var"]
        var idx = start
        while idx < tokens.count && !keywords.contains(tokens[idx]) { idx += 1 }
        return idx
    }

    private static func advanceInfoToken(
        key: String,
        tokens: [String],
        index: Int,
        info: inout UCIChessInfoLine
    ) -> Int {
        if key == "score" { return parseScore(tokens: tokens, index: index, info: &info) }
        if key == "wdl", index + 3 < tokens.count,
           let w = Int(tokens[index + 1]), let d = Int(tokens[index + 2]), let l = Int(tokens[index + 3]) {
            info.wdl = UCIChessWDL(win: w, draw: d, loss: l)
            return 4
        }
        guard index + 1 < tokens.count, let value = Int(tokens[index + 1]) else { return 1 }
        switch key {
        case "depth": info.depth = value
        case "seldepth": info.selDepth = value
        case "multipv": info.multiPV = max(1, value)
        case "nodes": info.nodes = value
        case "nps": info.nps = value
        case "time": info.timeMs = value
        default: return 1
        }
        return 2
    }

    private static func parseScore(tokens: [String], index: Int, info: inout UCIChessInfoLine) -> Int {
        guard index + 2 < tokens.count, let val = Int(tokens[index + 2]) else { return 1 }
        switch tokens[index + 1] {
        case "cp": info.score = .cp(val)
        case "mate": info.score = .mate(val)
        default: return 1
        }
        var consumed = 3
        if index + 3 < tokens.count {
            if tokens[index + 3] == "lowerbound" { info.scoreBound = .lowerbound; consumed = 4 }
            else if tokens[index + 3] == "upperbound" { info.scoreBound = .upperbound; consumed = 4 }
        }
        return consumed
    }
}

public struct ExternalUCIChessConfig: Sendable, Codable, Equatable {
    public var engineName: String
    public var isChess960: Bool
    public var threads: Int = 1
    public var hashMB: Int = 64
    public var multiPV: Int
    public var showWDL: Bool = false
    public var limitStrength: Bool = false
    public var targetElo: Int?
    public var defaultLimits: UCIChessSearchLimits
    public var useRequestClock: Bool = false
    public var handshakeTimeoutMs: Int = 3_000
    public var searchTimeoutPaddingMs: Int = 1_500
    public var extraOptions: [String: String] = [:]

    public init(
        engineName: String = "stockfish", isChess960: Bool = false, multiPV: Int = 1,
        defaultLimits: UCIChessSearchLimits = UCIChessSearchLimits(moveTimeMs: 50)
    ) {
        self.engineName = engineName
        self.isChess960 = isChess960
        self.multiPV = max(1, multiPV)
        self.defaultLimits = defaultLimits
    }

    public func optionCommands(for identity: UCIChessIdentity) -> [String] {
        var cmds: [String] = []
        if isChess960 { cmds.append(UCIChessProtocolCodec.setOptionCommand(name: "UCI_Chess960", value: "true")) }
        if threads > 1, identity.options.isEmpty || identity.hasOption("Threads") {
            cmds.append(UCIChessProtocolCodec.setOptionCommand(name: "Threads", value: "\(threads)"))
        }
        if hashMB != 64, identity.options.isEmpty || identity.hasOption("Hash") {
            cmds.append(UCIChessProtocolCodec.setOptionCommand(name: "Hash", value: "\(hashMB)"))
        }
        if multiPV > 1, identity.options.isEmpty || identity.supportsMultiPV {
            cmds.append(UCIChessProtocolCodec.setOptionCommand(name: "MultiPV", value: "\(multiPV)"))
        }
        if showWDL, identity.options.isEmpty || identity.supportsWDL {
            cmds.append(UCIChessProtocolCodec.setOptionCommand(name: "UCI_ShowWDL", value: "true"))
        }
        if limitStrength {
            cmds.append(UCIChessProtocolCodec.setOptionCommand(name: "UCI_LimitStrength", value: "true"))
            if let targetElo { cmds.append(UCIChessProtocolCodec.setOptionCommand(name: "UCI_Elo", value: "\(targetElo)")) }
        }
        for key in extraOptions.keys.sorted() {
            cmds.append(UCIChessProtocolCodec.setOptionCommand(name: key, value: extraOptions[key]))
        }
        return cmds
    }
}

public actor ExternalUCIChessEngine: LichessMoveSelector {
    private let transport: any UCIChessLineTransport
    private let config: ExternalUCIChessConfig
    private var identity: UCIChessIdentity?
    private var initialized = false
    private var closed = false
    private var sessionEpoch: UInt64 = 1
    private var activeChess960: Bool
    private var ponderCandidates: [String: String] = [:]
    private var turnBusy = false
    private var turnWaiters: [CheckedContinuation<Void, Never>] = []
    private var needsReadySync = false

    public init(
        transport: any UCIChessLineTransport,
        config: ExternalUCIChessConfig = ExternalUCIChessConfig()
    ) {
        self.transport = transport
        self.config = config
        self.activeChess960 = config.isChess960
    }

    public init(
        executablePath: String, arguments: [String] = [], config: ExternalUCIChessConfig = ExternalUCIChessConfig(),
        policy: UCIChessSandboxPolicy = UCIChessSandboxPolicy(), clock: any Clock<Duration> = ContinuousClock()
    ) {
        self.transport = UCIChessProcessTransport(executablePath: executablePath, arguments: arguments, policy: policy, clock: clock)
        self.config = config
        self.activeChess960 = config.isChess960
    }

    public func start() async throws -> UCIChessIdentity {
        await acquireTurn()
        defer { releaseTurn() }
        try Task.checkCancellation()
        return try await startLocked()
    }

    private func startLocked() async throws -> UCIChessIdentity {
        if let identity, initialized { return identity }
        try checkActive(epoch: sessionEpoch)
        let epoch = sessionEpoch
        try await transport.start()
        try checkActive(epoch: epoch)
        try await transport.sendLine("uci")
        let id = try await readHandshake(epoch: epoch)
        try checkActive(epoch: epoch)
        for cmd in config.optionCommands(for: id) { try await transport.sendLine(cmd) }
        try await awaitReadyOK(epoch: epoch)
        try checkActive(epoch: epoch)
        self.identity = id
        self.initialized = true
        return id
    }

    public func newGame(isChess960: Bool? = nil) async throws {
        await acquireTurn()
        defer { releaseTurn() }
        try Task.checkCancellation()
        _ = try await startLocked()
        let epoch = sessionEpoch
        try await flushPendingSync(epoch: epoch)
        if let isChess960 { try await syncChess960(isChess960); try checkActive(epoch: epoch) }
        try await transport.sendLine("ucinewgame")
        try await awaitReadyOK(epoch: epoch)
    }

    public func analyze(position: Chess, movesUCI: [String] = [], limits: UCIChessSearchLimits? = nil) async throws -> UCIChessBestMove {
        await acquireTurn()
        defer { releaseTurn() }
        try Task.checkCancellation()
        _ = try await startLocked()
        let epoch = sessionEpoch
        try await flushPendingSync(epoch: epoch)
        try await syncChess960(position.isChess960)
        try checkActive(epoch: epoch)
        let posCmd = movesUCI.isEmpty
            ? UCIChessProtocolCodec.positionCommand(fen: position.fen)
            : UCIChessProtocolCodec.positionCommand(fen: nil, movesUCI: movesUCI)
        let resolvedLimits = limits ?? config.defaultLimits
        try await transport.sendLine(posCmd)
        try await transport.sendLine(resolvedLimits.goCommand())
        let rawReply = try await collectSearchReply(timeout: searchTimeout(for: resolvedLimits), epoch: epoch)
        guard let best = rawReply.bestMove else { return rawReply }
        let canonical = try UCIChessProtocolCodec.validateMove(best, on: position)
        return UCIChessBestMove(bestMove: canonical, ponderMove: rawReply.ponderMove, infoLines: rawReply.infoLines, multiPVLines: rawReply.multiPVLines)
    }

    public func selectMove(for request: LichessMoveRequest) async throws -> LichessMoveChoice {
        let startInstant = ContinuousClock.now
        guard !request.position.legalMask.isEmpty else {
            throw UCIChessError.illegalEngineMove(uci: "(none)", fen: request.position.fen)
        }
        let result = try await analyze(position: request.position, limits: resolvedLimits(for: request))
        guard let uci = result.bestMove else {
            throw UCIChessError.illegalEngineMove(uci: "(none)", fen: request.position.fen)
        }
        if let ponder = result.ponderMove { ponderCandidates[request.gameId] = ponder }
        else { ponderCandidates.removeValue(forKey: request.gameId) }
        return LichessMoveChoice(
            uci: uci, elapsedMs: LichessDeepChessSelector.elapsedMilliseconds(since: startInstant),
            searchScoreCp: Float(result.primaryInfo?.score?.centipawnEquivalent() ?? 0),
            depthBin: result.primaryInfo?.depth ?? 0, usedPreSearchOverride: false)
    }

    public func finishGame(gameId: String) async { ponderCandidates.removeValue(forKey: gameId) }
    public func lastPonderMove(for gameId: String) -> String? { ponderCandidates[gameId] }
    public func engineIdentity() -> UCIChessIdentity? { identity }

    public func close() async {
        await withTaskCancellationShield {
            closed = true
            initialized = false
            needsReadySync = false
            sessionEpoch &+= 1
            ponderCandidates.removeAll()
            await transport.close()
        }
    }

    public static func probe(
        executablePath: String,
        arguments: [String] = [],
        policy: UCIChessSandboxPolicy = UCIChessSandboxPolicy(),
        timeoutMs: Int = 3_000,
        clock: any Clock<Duration> = ContinuousClock()
    ) async throws -> UCIChessIdentity {
        var cfg = ExternalUCIChessConfig()
        cfg.handshakeTimeoutMs = max(10, timeoutMs)
        let engine = ExternalUCIChessEngine(executablePath: executablePath, arguments: arguments, config: cfg, policy: policy, clock: clock)
        defer { await engine.close() }
        return try await engine.start()
    }
}

private extension ExternalUCIChessEngine {
    func acquireTurn() async {
        guard turnBusy else { turnBusy = true; return }
        await withCheckedContinuation { turnWaiters.append($0) }
    }

    func releaseTurn() {
        if turnWaiters.isEmpty { turnBusy = false } else { turnWaiters.removeFirst().resume() }
    }

    func flushPendingSync(epoch: UInt64) async throws {
        guard needsReadySync else { return }
        try await awaitReadyOK(epoch: epoch)
        try checkActive(epoch: epoch)
        needsReadySync = false
    }

    func syncChess960(_ target: Bool) async throws {
        guard target != activeChess960 else { return }
        try await transport.sendLine(UCIChessProtocolCodec.setOptionCommand(name: "UCI_Chess960", value: target ? "true" : "false"))
        activeChess960 = target
    }

    func checkActive(epoch: UInt64) throws {
        guard !closed, epoch == sessionEpoch else { throw UCIChessError.closed }
    }

    func readHandshake(epoch: UInt64) async throws -> UCIChessIdentity {
        var name = config.engineName
        var author: String?
        var options: [String: UCIChessOption] = [:]
        let timeout = Duration.milliseconds(max(10, config.handshakeTimeoutMs))
        while let rawLine = try await transport.nextLine(timeout: timeout) {
            try checkActive(epoch: epoch)
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line == "uciok" { return UCIChessIdentity(name: name, author: author, options: options) }
            if line.hasPrefix("id name ") {
                name = String(line.dropFirst("id name ".count))
            } else if line.hasPrefix("id author ") {
                author = String(line.dropFirst("id author ".count))
            } else if let option = UCIChessProtocolCodec.parseOption(line) {
                options[option.name] = option
            }
        }
        throw UCIChessError.protocolViolation("EOF before uciok")
    }

    func awaitReadyOK(epoch: UInt64) async throws {
        try await transport.sendLine("isready")
        let timeout = Duration.milliseconds(max(10, config.handshakeTimeoutMs))
        while let rawLine = try await transport.nextLine(timeout: timeout) {
            try checkActive(epoch: epoch)
            if rawLine.trimmingCharacters(in: .whitespacesAndNewlines) == "readyok" { return }
        }
        throw UCIChessError.protocolViolation("EOF before readyok")
    }

    func collectSearchReply(timeout: Duration, epoch: UInt64) async throws -> UCIChessBestMove {
        var infos: [UCIChessInfoLine] = []
        var byMultiPV: [Int: UCIChessInfoLine] = [:]
        do {
            if let result = try await readUntilBestMove(timeout: timeout, epoch: epoch, infos: &infos, byMultiPV: &byMultiPV) {
                return result
            }
            throw UCIChessError.protocolViolation("EOF before bestmove")
        } catch is CancellationError {
            needsReadySync = true
            await withTaskCancellationShield { try? await transport.sendLine("stop") }
            throw UCIChessError.cancelled
        } catch let error as UCIChessError {
            if case .timeout = error {
                needsReadySync = true
                try checkActive(epoch: epoch)
                try? await transport.sendLine("stop")
                let grace = Duration.milliseconds(min(200, max(10, config.handshakeTimeoutMs)))
                if let graceful = try? await readUntilBestMove(timeout: grace, epoch: epoch, infos: &infos, byMultiPV: &byMultiPV) {
                    needsReadySync = false
                    return graceful
                }
            }
            throw error
        }
    }

    func readUntilBestMove(
        timeout: Duration,
        epoch: UInt64,
        infos: inout [UCIChessInfoLine],
        byMultiPV: inout [Int: UCIChessInfoLine]
    ) async throws -> UCIChessBestMove? {
        while let rawLine = try await transport.nextLine(timeout: timeout) {
            try checkActive(epoch: epoch)
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if let info = UCIChessProtocolCodec.parseInfo(line) {
                infos.append(info)
                byMultiPV[info.multiPV] = info
            } else if let parsed = UCIChessProtocolCodec.parseBestMove(line) {
                return UCIChessBestMove(
                    bestMove: parsed.bestMove, ponderMove: parsed.ponderMove, infoLines: infos, multiPVLines: byMultiPV)
            }
        }
        return nil
    }

    func searchTimeout(for limits: UCIChessSearchLimits) -> Duration {
        let baseMs = max(0, limits.moveTimeMs ?? config.defaultLimits.moveTimeMs ?? config.handshakeTimeoutMs)
        let (sum, overflow) = baseMs.addingReportingOverflow(max(20, config.searchTimeoutPaddingMs))
        return .milliseconds(overflow ? Int.max : max(25, sum))
    }

    func resolvedLimits(for request: LichessMoveRequest) -> UCIChessSearchLimits {
        guard config.useRequestClock, request.state.wtime > 0 || request.state.btime > 0 else {
            return config.defaultLimits
        }
        return UCIChessSearchLimits.clock(
            wtimeMs: max(10, request.state.wtime), btimeMs: max(10, request.state.btime),
            wincMs: max(0, request.state.winc), bincMs: max(0, request.state.binc))
    }
}
