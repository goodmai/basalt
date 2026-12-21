import Foundation

public enum LudiiRPCCommand: Sendable, Codable, Equatable {
    case loadGame(gameName: String, ludSource: String?)
    case legalMoves(stateHash: String)
    case applyMove(stateHash: String, moveKey: String)
    case evaluateState(request: LudiiParityRequest)
    case shutdown
}

public enum LudiiRPCResponse: Sendable, Codable, Equatable {
    case loaded(descriptor: LudiiGameDescriptor, initialStateHash: String)
    case legalMoves(stateHash: String, moves: [String])
    case moveApplied(stateHash: String, terminal: Bool, winner: Int?)
    case evaluated(response: LudiiParityResponse)
    case acknowledged
    case error(message: String)
}

public enum LudiiRPCError: Error, Sendable, Equatable {
    case sessionClosed
    case staleEpoch(expected: UInt64, actual: UInt64)
    case payloadTooLarge(bytes: Int, limit: Int)
    case invalidEncoding(String)
    case remoteError(String)
    case unexpectedResponse(expected: String)
    case gameNotLoaded
    case bridgeError(LudiiBridgeError)
    case transportFailure(String)
}

public protocol LudiiTransport: Sendable {
    func send(_ line: Data) async throws -> Data
    func close() async
}

public actor InMemoryLudiiTransport: LudiiTransport {
    private let rawHandler: @Sendable (Data) async throws -> Data
    private var sentPayloads: [Data] = []
    private var isClosed = false
    private var closeCount = 0
    private var closedWhileShielded = false

    public init(rawHandler: @escaping @Sendable (Data) async throws -> Data) {
        self.rawHandler = rawHandler
    }

    public init(handler: @escaping @Sendable (LudiiRPCCommand) async throws -> LudiiRPCResponse) {
        self.rawHandler = { line in
            let command = try JSONDecoder().decode(LudiiRPCCommand.self, from: LudiiRPCWire.trimLineEnding(line))
            var data = try JSONEncoder().encode(try await handler(command))
            data.append(0x0A)
            return data
        }
    }

    public func send(_ line: Data) async throws -> Data {
        guard !isClosed else { throw LudiiRPCError.sessionClosed }
        sentPayloads.append(line)
        return try await rawHandler(line)
    }

    public func close() async {
        if !isClosed { closedWhileShielded = !Task.isCancelled }
        isClosed = true
        closeCount += 1
    }

    public func recordedPayloads() -> [Data] { sentPayloads }

    public func stats() -> (sentCount: Int, isClosed: Bool, closeCount: Int, closedWhileShielded: Bool) {
        (sentPayloads.count, isClosed, closeCount, closedWhileShielded)
    }
}

public enum LudiiRPCWire {
    public static let defaultMaxPayloadBytes = 256 * 1024

    public static func trimLineEnding(_ data: Data) -> Data {
        var end = data.endIndex
        while end > data.startIndex {
            let prev = data.index(before: end)
            if data[prev] == 0x0A || data[prev] == 0x0D { end = prev } else { break }
        }
        return Data(data[data.startIndex ..< end])
    }

    public static func encodeLine(_ command: LudiiRPCCommand, maxPayloadBytes: Int = defaultMaxPayloadBytes) throws(LudiiRPCError) -> Data {
        let limit = max(64, maxPayloadBytes)
        var line: Data
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            line = try encoder.encode(command)
        } catch { throw LudiiRPCError.invalidEncoding(String(describing: error)) }
        line.append(0x0A)
        guard line.count <= limit else { throw .payloadTooLarge(bytes: line.count, limit: limit) }
        return line
    }

    public static func decodeLine(_ data: Data, maxPayloadBytes: Int = defaultMaxPayloadBytes) throws(LudiiRPCError) -> LudiiRPCResponse {
        let limit = max(64, maxPayloadBytes)
        guard data.count <= limit else { throw .payloadTooLarge(bytes: data.count, limit: limit) }
        let body = trimLineEnding(data)
        guard !body.isEmpty else { throw .invalidEncoding("Empty Ludii RPC response line") }
        do {
            return try JSONDecoder().decode(LudiiRPCResponse.self, from: body)
        } catch { throw LudiiRPCError.invalidEncoding(String(describing: error)) }
    }
}

public struct LudiiSessionState: Sendable, Equatable {
    public private(set) var epoch: UInt64 = 0
    public private(set) var isClosed = false
    public private(set) var descriptor: LudiiGameDescriptor?
    public private(set) var currentStateHash: String?
    public private(set) var moveHistory: [String] = []

    public init() {}

    public func checkOpenEpoch(_ expectedEpoch: UInt64) throws(LudiiRPCError) {
        guard !isClosed else { throw .sessionClosed }
        guard epoch == expectedEpoch else { throw .staleEpoch(expected: expectedEpoch, actual: epoch) }
    }

    public func requireLoadedContext() throws(LudiiRPCError) -> (descriptor: LudiiGameDescriptor, stateHash: String, epoch: UInt64) {
        guard !isClosed else { throw .sessionClosed }
        guard let descriptor, let currentStateHash else { throw .gameNotLoaded }
        return (descriptor, currentStateHash, epoch)
    }

    public mutating func applyLoaded(descriptor: LudiiGameDescriptor, initialStateHash: String, expectedEpoch: UInt64) throws(LudiiRPCError) {
        try checkOpenEpoch(expectedEpoch)
        epoch &+= 1
        self.descriptor = descriptor
        self.currentStateHash = initialStateHash
        self.moveHistory = []
    }

    public mutating func applyMove(moveKey: String, nextStateHash: String, expectedEpoch: UInt64) throws(LudiiRPCError) {
        try checkOpenEpoch(expectedEpoch)
        epoch &+= 1
        self.currentStateHash = nextStateHash
        self.moveHistory.append(moveKey)
    }

    public mutating func markClosed() -> Bool {
        guard !isClosed else { return false }
        isClosed = true
        epoch &+= 1
        return true
    }
}

public actor LudiiBridgeSessionActor {
    private let transport: any LudiiTransport
    private let maxPayloadBytes: Int
    private var state = LudiiSessionState()

    public init(transport: any LudiiTransport, maxPayloadBytes: Int = LudiiRPCWire.defaultMaxPayloadBytes) {
        self.transport = transport
        self.maxPayloadBytes = max(64, maxPayloadBytes)
    }

    public static func withSession<T: Sendable>(
        transport: any LudiiTransport,
        maxPayloadBytes: Int = LudiiRPCWire.defaultMaxPayloadBytes,
        operation: (LudiiBridgeSessionActor) async throws -> T
    ) async throws -> T {
        let session = LudiiBridgeSessionActor(transport: transport, maxPayloadBytes: maxPayloadBytes)
        defer { await withTaskCancellationShield { await session.shutdown() } }
        return try await operation(session)
    }

    public func snapshot() -> LudiiSessionState { state }

    public func loadGame(gameName: String, ludSource: String? = nil) async throws(LudiiRPCError) -> LudiiGameDescriptor {
        guard !state.isClosed else { throw .sessionClosed }
        if let ludSource {
            do { _ = try LudiiBridgeCore.parseLudHeader(ludSource) } catch { throw LudiiRPCError.bridgeError(error) }
        }
        let startEpoch = state.epoch
        let response = try await exchange(.loadGame(gameName: gameName, ludSource: ludSource), expectedEpoch: startEpoch)
        switch response {
        case let .loaded(descriptor, initialStateHash):
            do { try LudiiBridgeCore.validateDescriptor(descriptor) } catch { throw LudiiRPCError.bridgeError(error) }
            try state.applyLoaded(descriptor: descriptor, initialStateHash: initialStateHash, expectedEpoch: startEpoch)
            return descriptor
        case let .error(message):
            throw .remoteError(message)
        default:
            throw .unexpectedResponse(expected: "loaded")
        }
    }

    public func legalMoves(stateHash: String? = nil) async throws(LudiiRPCError) -> [String] {
        let ctx = try state.requireLoadedContext()
        let response = try await exchange(.legalMoves(stateHash: stateHash ?? ctx.stateHash), expectedEpoch: ctx.epoch)
        switch response {
        case let .legalMoves(_, moves): return moves
        case let .error(message): throw .remoteError(message)
        default: throw .unexpectedResponse(expected: "legalMoves")
        }
    }

    public func applyMove(_ moveKey: String, from stateHash: String? = nil) async throws(LudiiRPCError) -> (stateHash: String, terminal: Bool, winner: Int?) {
        let ctx = try state.requireLoadedContext()
        let response = try await exchange(.applyMove(stateHash: stateHash ?? ctx.stateHash, moveKey: moveKey), expectedEpoch: ctx.epoch)
        switch response {
        case let .moveApplied(nextHash, terminal, winner):
            try state.applyMove(moveKey: moveKey, nextStateHash: nextHash, expectedEpoch: ctx.epoch)
            return (nextHash, terminal, winner)
        case let .error(message):
            throw .remoteError(message)
        default:
            throw .unexpectedResponse(expected: "moveApplied")
        }
    }

    public func evaluateState(_ request: LudiiParityRequest) async throws(LudiiRPCError) -> LudiiParityResponse {
        let ctx = try state.requireLoadedContext()
        do { try LudiiBridgeCore.validateRequest(request, descriptor: ctx.descriptor) } catch { throw LudiiRPCError.bridgeError(error) }
        let response = try await exchange(.evaluateState(request: request), expectedEpoch: ctx.epoch)
        switch response {
        case let .evaluated(parityResponse): return parityResponse
        case let .error(message): throw .remoteError(message)
        default: throw .unexpectedResponse(expected: "evaluated")
        }
    }

    public func verifyParity(request: LudiiParityRequest, candidate: MultiGameEvaluation, tolerance: Float = 1e-4) async throws(LudiiRPCError) -> LudiiParityVerdict {
        let reference = try await evaluateState(request)
        do {
            let candidateResponse = try LudiiBridgeCore.parityResponse(from: candidate, legalMoves: request.legalMoves)
            return try LudiiBridgeCore.verifyParity(reference: reference, candidate: candidateResponse, tolerance: tolerance)
        } catch { throw LudiiRPCError.bridgeError(error) }
    }

    public func shutdown() async {
        guard state.markClosed() else { return }
        let payload = try? LudiiRPCWire.encodeLine(.shutdown, maxPayloadBytes: maxPayloadBytes)
        let transportRef = transport
        await withTaskCancellationShield {
            if let payload { _ = try? await transportRef.send(payload) }
            await transportRef.close()
        }
    }

    private func exchange(_ command: LudiiRPCCommand, expectedEpoch: UInt64) async throws(LudiiRPCError) -> LudiiRPCResponse {
        try state.checkOpenEpoch(expectedEpoch)
        let payload = try LudiiRPCWire.encodeLine(command, maxPayloadBytes: maxPayloadBytes)
        let rawReply: Data
        do {
            rawReply = try await transport.send(payload)
        } catch let rpcError as LudiiRPCError {
            throw rpcError
        } catch {
            throw LudiiRPCError.transportFailure(String(describing: error))
        }
        try state.checkOpenEpoch(expectedEpoch)
        return try LudiiRPCWire.decodeLine(rawReply, maxPayloadBytes: maxPayloadBytes)
    }
}

public enum MultiGameVariantKey: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case crazyhouse, atomic, antichess, horde, threeCheck, kingOfTheHill, racingKings
    case shogi, xiangqi, makruk, janggi, capablanca
    case othello, hex, connect4, havannah, amazons, breakthrough, linesOfAction, surakarta
}

public enum PlayStrategyMoveKind: String, Sendable, Codable, Equatable {
    case boardMove, dropCapableBoardMove, shogiBoardMove, singleSquare, columnOrSquare, tripleSquare
}

public struct PlayStrategyVariantRoute: Sendable, Codable, Equatable {
    public let variant: MultiGameVariantKey
    public let ecosystem: MultiGameEcosystem
    public let secondaryEcosystem: MultiGameEcosystem?
    public let geometry: BoardGeometry
    public let nnueSpec: VariantNNUESpec?
    public let moveKind: PlayStrategyMoveKind

    public init(
        variant: MultiGameVariantKey,
        ecosystem: MultiGameEcosystem,
        secondaryEcosystem: MultiGameEcosystem? = nil,
        geometry: BoardGeometry,
        nnueSpec: VariantNNUESpec?,
        moveKind: PlayStrategyMoveKind
    ) {
        self.variant = variant
        self.ecosystem = ecosystem
        self.secondaryEcosystem = secondaryEcosystem
        self.geometry = geometry
        self.nnueSpec = nnueSpec
        self.moveKind = moveKind
    }
}

public enum PlayStrategyAdapterError: Error, Sendable, Equatable {
    case unknownVariant(String)
    case missingVariant
    case invalidGameID(String)
    case unsupportedEventType(String)
    case illegalMoveCoordinate(variant: MultiGameVariantKey, move: String)
    case malformedPayload(String)
}

public struct PlayStrategyGameEvent: Sendable, Codable, Equatable {
    public let eventType: String
    public let gameID: String?
    public let variant: MultiGameVariantKey
    public let route: PlayStrategyVariantRoute
    public let initialFen: String?
    public let moves: [String]
    public let whiteTimeMs: Int?
    public let blackTimeMs: Int?
    public let status: String?
}

public struct PlayStrategyOutboundMove: Sendable, Codable, Equatable {
    public let type: String
    public let gameID: String
    public let variant: MultiGameVariantKey
    public let move: String

    public init(type: String, gameID: String, variant: MultiGameVariantKey, move: String) {
        self.type = type; self.gameID = gameID; self.variant = variant; self.move = move
    }
}

public enum PlayStrategyVariantSessionAdapter {
    private static let standardChessNNUE = VariantNNUESpec(
        geometry: .chess,
        halfKADim: 128,
        stack: VariantNNUEStackDims(l1Dim: 256, l2Dim: 16, l3Dim: 32),
        options: VariantNNUEFeatureOptions(kingBucketCount: 16, pieceTypeCount: 6, maxPocketCount: 1, mirrorHorizontal: true)
    )

    private static let antichessNNUE = VariantNNUESpec(
        geometry: .chess,
        halfKADim: 128,
        stack: VariantNNUEStackDims(l1Dim: 256, l2Dim: 16, l3Dim: 32),
        options: VariantNNUEFeatureOptions(kingBucketCount: 1, pieceTypeCount: 6, maxPocketCount: 1, mirrorHorizontal: true)
    )

    private static let routes: [MultiGameVariantKey: PlayStrategyVariantRoute] = [
        .crazyhouse: PlayStrategyVariantRoute(variant: .crazyhouse, ecosystem: .fairyStockfish, secondaryEcosystem: .crazyAra, geometry: .crazyhouse, nnueSpec: .crazyhouse(), moveKind: .dropCapableBoardMove),
        .atomic: PlayStrategyVariantRoute(variant: .atomic, ecosystem: .fairyStockfish, secondaryEcosystem: .crazyAra, geometry: .chess, nnueSpec: standardChessNNUE, moveKind: .boardMove),
        .antichess: PlayStrategyVariantRoute(variant: .antichess, ecosystem: .fairyStockfish, secondaryEcosystem: .crazyAra, geometry: .chess, nnueSpec: antichessNNUE, moveKind: .boardMove),
        .horde: PlayStrategyVariantRoute(variant: .horde, ecosystem: .fairyStockfish, secondaryEcosystem: .crazyAra, geometry: .chess, nnueSpec: standardChessNNUE, moveKind: .boardMove),
        .threeCheck: PlayStrategyVariantRoute(variant: .threeCheck, ecosystem: .fairyStockfish, secondaryEcosystem: .crazyAra, geometry: .chess, nnueSpec: standardChessNNUE, moveKind: .boardMove),
        .kingOfTheHill: PlayStrategyVariantRoute(variant: .kingOfTheHill, ecosystem: .fairyStockfish, secondaryEcosystem: .crazyAra, geometry: .chess, nnueSpec: standardChessNNUE, moveKind: .boardMove),
        .racingKings: PlayStrategyVariantRoute(variant: .racingKings, ecosystem: .fairyStockfish, secondaryEcosystem: .crazyAra, geometry: .chess, nnueSpec: standardChessNNUE, moveKind: .boardMove),
        .shogi: PlayStrategyVariantRoute(variant: .shogi, ecosystem: .fairyStockfish, secondaryEcosystem: .crazyAra, geometry: .shogi, nnueSpec: .shogi(), moveKind: .shogiBoardMove),
        .xiangqi: PlayStrategyVariantRoute(variant: .xiangqi, ecosystem: .fairyStockfish, geometry: .xiangqi, nnueSpec: .xiangqi(), moveKind: .boardMove),
        .makruk: PlayStrategyVariantRoute(variant: .makruk, ecosystem: .fairyStockfish, geometry: .chess, nnueSpec: standardChessNNUE, moveKind: .boardMove),
        .janggi: PlayStrategyVariantRoute(variant: .janggi, ecosystem: .fairyStockfish, geometry: .xiangqi, nnueSpec: .xiangqi(), moveKind: .boardMove),
        .capablanca: PlayStrategyVariantRoute(variant: .capablanca, ecosystem: .fairyStockfish, geometry: .capablanca, nnueSpec: .capablanca(), moveKind: .boardMove),
        .othello: PlayStrategyVariantRoute(variant: .othello, ecosystem: .polygames, secondaryEcosystem: .ludii, geometry: BoardGeometry(width: 8, height: 8), nnueSpec: nil, moveKind: .singleSquare),
        .hex: PlayStrategyVariantRoute(variant: .hex, ecosystem: .polygames, secondaryEcosystem: .ludii, geometry: .hex(size: 11), nnueSpec: nil, moveKind: .singleSquare),
        .connect4: PlayStrategyVariantRoute(variant: .connect4, ecosystem: .polygames, secondaryEcosystem: .ludii, geometry: BoardGeometry(width: 7, height: 6), nnueSpec: nil, moveKind: .columnOrSquare),
        .havannah: PlayStrategyVariantRoute(variant: .havannah, ecosystem: .polygames, secondaryEcosystem: .ludii, geometry: .hex(size: 8), nnueSpec: nil, moveKind: .singleSquare),
        .amazons: PlayStrategyVariantRoute(variant: .amazons, ecosystem: .polygames, secondaryEcosystem: .ludii, geometry: BoardGeometry(width: 10, height: 10), nnueSpec: nil, moveKind: .tripleSquare),
        .breakthrough: PlayStrategyVariantRoute(variant: .breakthrough, ecosystem: .polygames, secondaryEcosystem: .ludii, geometry: BoardGeometry(width: 8, height: 8), nnueSpec: nil, moveKind: .boardMove),
        .linesOfAction: PlayStrategyVariantRoute(variant: .linesOfAction, ecosystem: .ludii, geometry: BoardGeometry(width: 8, height: 8), nnueSpec: nil, moveKind: .boardMove),
        .surakarta: PlayStrategyVariantRoute(variant: .surakarta, ecosystem: .ludii, geometry: BoardGeometry(width: 6, height: 6), nnueSpec: nil, moveKind: .boardMove),
    ]

    private static let normalizedAliases: [String: MultiGameVariantKey] = [
        "crazyhouse": .crazyhouse, "atomic": .atomic, "antichess": .antichess, "giveaway": .antichess,
        "horde": .horde, "threecheck": .threeCheck, "3check": .threeCheck,
        "kingofthehill": .kingOfTheHill, "koth": .kingOfTheHill, "racingkings": .racingKings,
        "shogi": .shogi, "xiangqi": .xiangqi, "makruk": .makruk, "janggi": .janggi,
        "capablanca": .capablanca, "othello": .othello, "reversi": .othello, "hex": .hex,
        "connect4": .connect4, "connectfour": .connect4, "havannah": .havannah,
        "amazons": .amazons, "breakthrough": .breakthrough,
        "linesofaction": .linesOfAction, "loa": .linesOfAction, "surakarta": .surakarta,
    ]

    public static func resolveVariant(_ rawKey: String) throws(PlayStrategyAdapterError) -> MultiGameVariantKey {
        let trimmed = rawKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if let direct = MultiGameVariantKey(rawValue: trimmed) { return direct }
        let normalized = trimmed.lowercased().filter { $0.isLetter || $0.isNumber }
        if let alias = normalizedAliases[normalized] { return alias }
        throw .unknownVariant(rawKey)
    }

    public static func route(for variant: MultiGameVariantKey, preferNeuralMCTS: Bool = false) -> PlayStrategyVariantRoute {
        let base = routes[variant] ?? PlayStrategyVariantRoute(variant: variant, ecosystem: .ludii, geometry: .chess, nnueSpec: nil, moveKind: .boardMove)
        guard preferNeuralMCTS, let secondary = base.secondaryEcosystem else { return base }
        return PlayStrategyVariantRoute(
            variant: base.variant,
            ecosystem: secondary,
            secondaryEcosystem: base.ecosystem,
            geometry: base.geometry,
            nnueSpec: secondary == .fairyStockfish ? base.nnueSpec : nil,
            moveKind: base.moveKind
        )
    }

    public static func route(forRawKey rawKey: String, preferNeuralMCTS: Bool = false) throws(PlayStrategyAdapterError) -> PlayStrategyVariantRoute {
        route(for: try resolveVariant(rawKey), preferNeuralMCTS: preferNeuralMCTS)
    }

    public static func validateMove(_ move: String, for variant: MultiGameVariantKey) throws(PlayStrategyAdapterError) {
        let trimmed = move.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw .illegalMoveCoordinate(variant: variant, move: move) }
        let info = route(for: variant)
        let valid: Bool
        switch info.moveKind {
        case .boardMove: valid = isValidBoardMove(trimmed, geometry: info.geometry, allowDrops: false, allowUSI: false)
        case .dropCapableBoardMove: valid = isValidBoardMove(trimmed, geometry: info.geometry, allowDrops: true, allowUSI: false)
        case .shogiBoardMove: valid = isValidBoardMove(trimmed, geometry: info.geometry, allowDrops: true, allowUSI: true)
        case .singleSquare: valid = isValidSingleSquareMove(trimmed, geometry: info.geometry)
        case .columnOrSquare: valid = isValidColumnOrSquareMove(trimmed, geometry: info.geometry)
        case .tripleSquare: valid = isValidTripleSquareMove(trimmed, geometry: info.geometry)
        }
        guard valid else { throw .illegalMoveCoordinate(variant: variant, move: move) }
    }
}

extension PlayStrategyVariantSessionAdapter {
    private enum RawVariantField: Decodable {
        case key(String)
        private enum CodingKeys: String, CodingKey { case key }

        init(from decoder: Decoder) throws {
            if let single = try? decoder.singleValueContainer(), let raw = try? single.decode(String.self) {
                self = .key(raw)
                return
            }
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self = .key(try container.decode(String.self, forKey: .key))
        }

        var rawValue: String {
            switch self { case let .key(value): value }
        }
    }

    private struct RawPlayStrategyState: Decodable {
        let moves: String?
        let wtime: Int?
        let btime: Int?
        let status: String?
    }

    private struct RawPlayStrategyEvent: Decodable {
        let type: String
        let id: String?
        let variant: RawVariantField?
        let initialFen: String?
        let state: RawPlayStrategyState?
        let moves: String?
        let wtime: Int?
        let btime: Int?
        let status: String?
    }

    public static func parseStreamEvent(_ data: Data, fallbackVariant: MultiGameVariantKey? = nil) throws(PlayStrategyAdapterError) -> PlayStrategyGameEvent {
        guard !data.isEmpty else { throw .malformedPayload("Empty stream event payload") }
        let raw: RawPlayStrategyEvent
        do { raw = try JSONDecoder().decode(RawPlayStrategyEvent.self, from: data) } catch { throw PlayStrategyAdapterError.malformedPayload(String(describing: error)) }
        guard raw.type == "gameFull" || raw.type == "gameState" else { throw .unsupportedEventType(raw.type) }
        let variant = try resolveEventVariant(raw: raw, fallbackVariant: fallbackVariant)
        let stateBlock = extractStateBlock(from: raw)
        let moveTokens = try parseValidatedMoves(stateBlock?.moves ?? "", for: variant)
        return PlayStrategyGameEvent(
            eventType: raw.type,
            gameID: raw.id,
            variant: variant,
            route: route(for: variant),
            initialFen: raw.initialFen,
            moves: moveTokens,
            whiteTimeMs: stateBlock?.wtime,
            blackTimeMs: stateBlock?.btime,
            status: stateBlock?.status
        )
    }

    public static func emitMoveEvent(gameID: String, variant: MultiGameVariantKey, move: String) throws(PlayStrategyAdapterError) -> Data {
        let trimmedID = gameID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedID.isEmpty else { throw .invalidGameID(gameID) }
        try validateMove(move, for: variant)
        let outbound = PlayStrategyOutboundMove(type: "move", gameID: trimmedID, variant: variant, move: move.trimmingCharacters(in: .whitespacesAndNewlines))
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            return try encoder.encode(outbound)
        } catch { throw PlayStrategyAdapterError.malformedPayload(String(describing: error)) }
    }

    private static func extractStateBlock(from raw: RawPlayStrategyEvent) -> RawPlayStrategyState? {
        if raw.type == "gameFull" { return raw.state }
        return RawPlayStrategyState(moves: raw.moves, wtime: raw.wtime, btime: raw.btime, status: raw.status)
    }

    private static func resolveEventVariant(raw: RawPlayStrategyEvent, fallbackVariant: MultiGameVariantKey?) throws(PlayStrategyAdapterError) -> MultiGameVariantKey {
        if let field = raw.variant { return try resolveVariant(field.rawValue) }
        if let fallbackVariant { return fallbackVariant }
        throw .missingVariant
    }

    private static func parseValidatedMoves(_ movesString: String, for variant: MultiGameVariantKey) throws(PlayStrategyAdapterError) -> [String] {
        let rawTokens = movesString.split(whereSeparator: \.isWhitespace)
        var validated: [String] = []
        validated.reserveCapacity(rawTokens.count)
        for token in rawTokens {
            let move = String(token)
            try validateMove(move, for: variant)
            validated.append(move)
        }
        return validated
    }
}

extension PlayStrategyVariantSessionAdapter {
    private static func consumeAlgebraicSquare(_ text: Substring, from start: String.Index, geometry: BoardGeometry) -> String.Index? {
        guard start < text.endIndex, let fileASCII = text[start].asciiValue else { return nil }
        let lowerFile = fileASCII >= 65 && fileASCII <= 90 ? fileASCII + 32 : fileASCII
        guard lowerFile >= 97, Int(lowerFile - 97) < geometry.width else { return nil }
        var idx = text.index(after: start)
        guard idx < text.endIndex, let firstDigit = text[idx].asciiValue, firstDigit >= 49, firstDigit <= 57 else { return nil }
        var rank = 0
        var digits = 0
        while idx < text.endIndex, let digit = text[idx].asciiValue, digit >= 48, digit <= 57 {
            rank = rank * 10 + Int(digit - 48)
            digits += 1
            if digits > 2 { return nil }
            idx = text.index(after: idx)
        }
        return (1 ... geometry.height).contains(rank) ? idx : nil
    }

    private static func consumeUSISquare(_ text: Substring, from start: String.Index, geometry: BoardGeometry) -> String.Index? {
        guard start < text.endIndex, let fileDigit = text[start].asciiValue, fileDigit >= 49, fileDigit <= 57 else { return nil }
        guard Int(fileDigit - 49) < geometry.width else { return nil }
        let next = text.index(after: start)
        guard next < text.endIndex, let rankASCII = text[next].asciiValue, rankASCII >= 97 else { return nil }
        guard Int(rankASCII - 97) < geometry.height else { return nil }
        return text.index(after: next)
    }

    private static func consumeSquare(_ text: Substring, from start: String.Index, geometry: BoardGeometry, allowUSI: Bool) -> String.Index? {
        if let idx = consumeAlgebraicSquare(text, from: start, geometry: geometry) { return idx }
        return allowUSI ? consumeUSISquare(text, from: start, geometry: geometry) : nil
    }

    private static func isValidDropMove(_ move: Substring, geometry: BoardGeometry, allowUSI: Bool) -> Bool {
        guard move.count >= 4 else { return false }
        let first = move.startIndex
        let second = move.index(after: first)
        let third = move.index(after: second)
        guard move[first].isASCII && move[first].isLetter && (move[second] == "@" || move[second] == "*") else { return false }
        return consumeSquare(move, from: third, geometry: geometry, allowUSI: allowUSI) == move.endIndex
    }

    private static func isValidBoardMove(_ move: String, geometry: BoardGeometry, allowDrops: Bool, allowUSI: Bool) -> Bool {
        let sub = move[...]
        if allowDrops, isValidDropMove(sub, geometry: geometry, allowUSI: allowUSI) { return true }
        guard let mid = consumeSquare(sub, from: sub.startIndex, geometry: geometry, allowUSI: allowUSI),
              let end = consumeSquare(sub, from: mid, geometry: geometry, allowUSI: allowUSI) else { return false }
        if end == sub.endIndex { return true }
        guard sub.index(after: end) == sub.endIndex else { return false }
        return ["q", "r", "b", "n", "k", "a", "c", "+"].contains(sub[end].lowercased())
    }

    private static func isValidSingleSquareMove(_ move: String, geometry: BoardGeometry) -> Bool {
        let lower = move.lowercased()
        if lower == "pass" || lower == "swap" { return true }
        let sub = move[...]
        return consumeAlgebraicSquare(sub, from: sub.startIndex, geometry: geometry) == sub.endIndex
    }

    private static func isValidColumnOrSquareMove(_ move: String, geometry: BoardGeometry) -> Bool {
        let sub = move[...]
        if sub.count == 1, let ch = sub.first?.asciiValue {
            let lower = ch >= 65 && ch <= 90 ? ch + 32 : ch
            if lower >= 97, Int(lower - 97) < geometry.width { return true }
            return ch >= 49 && Int(ch - 49) < geometry.width
        }
        return consumeAlgebraicSquare(sub, from: sub.startIndex, geometry: geometry) == sub.endIndex
    }

    private static func isValidTripleSquareMove(_ move: String, geometry: BoardGeometry) -> Bool {
        let sub = move[...]
        guard let afterFrom = consumeAlgebraicSquare(sub, from: sub.startIndex, geometry: geometry),
              let afterTo = consumeAlgebraicSquare(sub, from: afterFrom, geometry: geometry),
              afterTo < sub.endIndex else { return false }
        let sep = sub[afterTo]
        let arrowStart = (sep == "/" || sep == "-") ? sub.index(after: afterTo) : afterTo
        return consumeAlgebraicSquare(sub, from: arrowStart, geometry: geometry) == sub.endIndex
    }
}
