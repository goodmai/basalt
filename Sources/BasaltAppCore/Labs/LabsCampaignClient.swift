import BasaltCore
import Foundation
import Observation

public enum LabsCampaignClientError: Error, Equatable, Sendable {
    case unauthorized(status: Int)
    case illegalMove(String)
    case conflict(String)
    case unavailable(String)
    case badRequest(String)
    case http(status: Int, message: String)
    case invalidPayload
    case transport(String)

    public var isAuthLoss: Bool {
        if case .unauthorized = self { return true }
        return false
    }
}

public struct LabsCampaignTransport: Sendable {
    public var send: @Sendable (URLRequest) async throws -> (Data, Int)

    public init(send: @escaping @Sendable (URLRequest) async throws -> (Data, Int)) {
        self.send = send
    }

    public static func live(session: URLSession = .engine) -> LabsCampaignTransport {
        LabsCampaignTransport { request in
            try Task.checkCancellation()
            let (bytes, response) = try await session.bytes(for: request, delegate: NoRedirects())
            defer { bytes.task.cancel() }
            guard let http = response as? HTTPURLResponse else { throw LabsCampaignClientError.invalidPayload }
            guard http.url == request.url else { throw LabsCampaignClientError.unauthorized(status: 403) }
            var data = Data()
            for try await byte in bytes {
                guard data.count < 512 * 1024 else { throw LabsCampaignClientError.http(status: 413, message: "response_too_large") }
                data.append(byte)
            }
            try Task.checkCancellation()
            return (data, http.statusCode)
        }
    }
}

public struct LabsCampaignClient: Sendable {
    public let endpoint: EngineEndpoint
    public let transport: LabsCampaignTransport

    public init(endpoint: EngineEndpoint, transport: LabsCampaignTransport = .live()) {
        (self.endpoint, self.transport) = (endpoint, transport)
    }

    public func fetchState() async throws(LabsCampaignClientError) -> LabsCampaignStateSnapshot {
        try await execute(path: "admin/api/labs/campaigns/state", method: "GET", body: nil as Data?)
    }

    public func submitBoardMove(_ move: LabsBoardMoveRequest) async throws(LabsCampaignClientError) -> LabsBoardMoveResponse {
        let body = try encode(move)
        return try await execute(path: "admin/api/labs/campaigns/board/move", method: "POST", body: body)
    }

    public func runArena(_ request: LabsArenaRunRequest) async throws(LabsCampaignClientError) -> LabsArenaScoreboard {
        let body = try encode(request)
        return try await execute(path: "admin/api/labs/campaigns/arena/run", method: "POST", body: body)
    }

    public func recordStep(_ request: LabsStepRecordRequest) async throws(LabsCampaignClientError) -> LabsStepRecordResponse {
        let body = try encode(request)
        return try await execute(path: "admin/api/labs/campaigns/steps/record", method: "POST", body: body)
    }

    private func encode<T: Encodable>(_ value: T) throws(LabsCampaignClientError) -> Data {
        do { return try JSONEncoder().encode(value) } catch { throw .invalidPayload }
    }

    private func execute<T: Decodable>(path: String, method: String, body: Data?) async throws(LabsCampaignClientError) -> T {
        var request = endpoint.request(path, method: method, body: body)
        request.timeoutInterval = 30
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        let data: Data
        let status: Int
        do {
            (data, status) = try await transport.send(request)
        } catch let clientError as LabsCampaignClientError {
            throw clientError
        } catch {
            throw .transport(error.localizedDescription)
        }
        guard status == 200 else { throw Self.mapHTTPStatus(status, data: data) }
        guard let decoded = try? JSONDecoder().decode(T.self, from: data) else { throw .invalidPayload }
        return decoded
    }

    private static func mapHTTPStatus(_ status: Int, data: Data) -> LabsCampaignClientError {
        let message = Self.extractMessage(data)
        switch status {
        case 401, 403: return .unauthorized(status: status)
        case 400: return .badRequest(message)
        case 409: return .conflict(message)
        case 422: return .illegalMove(message)
        case 503: return .unavailable(message)
        default: return .http(status: status, message: message)
        }
    }

    private static func extractMessage(_ data: Data) -> String {
        if let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
           let errorText = json["error"] as? String, !errorText.isEmpty {
            return errorText
        }
        return String(decoding: data.prefix(160), as: UTF8.self)
    }
}

@MainActor
public final class LabsCampaignJournalVault {
    public private(set) var currentOwner: String?
    private var currentEndpointBase: String?
    private var entriesByOwner: [String: [LabsJournalEntry]] = [:]

    public init() {}

    public func bind(owner: String, endpointBase: String?) {
        if let currentOwner, currentOwner != owner {
            entriesByOwner.removeAll()
        } else if let currentEndpointBase, currentEndpointBase != endpointBase {
            entriesByOwner.removeAll()
        } else if currentOwner == nil, let localEntries = entriesByOwner.removeValue(forKey: "local") {
            entriesByOwner[owner] = localEntries
        }
        currentOwner = owner
        currentEndpointBase = endpointBase
    }

    public func upsert(_ entry: LabsJournalEntry, owner: String?) {
        let key = owner ?? "local"
        if let currentOwner, let owner, currentOwner != owner {
            entriesByOwner.removeAll()
            self.currentOwner = owner
        }
        var owned = entriesByOwner[key] ?? []
        if let idx = owned.firstIndex(where: { $0.id == entry.id }) { owned[idx] = entry } else { owned.append(entry) }
        entriesByOwner[key] = owned
    }

    public func entries(for owner: String?) -> [LabsJournalEntry] {
        entriesByOwner[owner ?? "local"] ?? []
    }

    public func clear() {
        entriesByOwner.removeAll()
        currentOwner = nil
        currentEndpointBase = nil
    }
}

@Observable @MainActor
public final class LabsCampaignBoardStore {
    public private(set) var snapshot: LabsCampaignStateSnapshot?
    public var selectedTrack: LabsCampaignTrackID = .grandmastersForge
    public private(set) var board: LabsBoardSession
    public private(set) var latestArena: LabsArenaScoreboard?
    public private(set) var ribbonPartition = LabsRibbonPartitionState()
    public private(set) var lastError: LabsCampaignClientError?
    public private(set) var boardError: LabsBoardError?
    public private(set) var solverError: String?
    public private(set) var isLoading = false
    public private(set) var isAuthorized = true
    public private(set) var connectionEpoch: UInt64 = 0
    public private(set) var boardGeneration: UInt64 = 0
    private var refreshGeneration: UInt64 = 0
    private var activeRefreshGeneration: UInt64?
    private var reconnectGeneration: UInt64 = 0
    private var hasLoadedCurrentConnection = false
    public private(set) var activePrincipalID: String?
    public var hypothesisDraft = ""
    public var runSummaryDraft = ""
    public var takeawayDraft = ""
    public private(set) var journalEntries: [LabsJournalEntry] = []
    public private(set) var recordedStepIDs: Set<String> = []
    public private(set) var operationReceipts: [String: LabsStepOperationReceipt] = [:]
    public private(set) var pendingGraduationHandoff: LabsSimpleGraduationHandoff?

    @ObservationIgnored private let journalVault: LabsCampaignJournalVault
    @ObservationIgnored private var client: LabsCampaignClient?

    public init(client: LabsCampaignClient? = nil, initialKind: LabsBoardKind = .chess, journalVault: LabsCampaignJournalVault? = nil) {
        self.client = client
        self.journalVault = journalVault ?? LabsCampaignJournalVault()
        self.board = LabsBoardSession(sessionID: "labs-\(initialKind.rawValue)-0-0", kind: initialKind)
    }

    public var routingFeed: TokenRoutingRibbonFeed? { ribbonPartition.currentFeed }
    public var ribbonSubscriptionEpoch: UInt64 { ribbonPartition.subscriptionEpoch }
    public var endpointKey: String { "\(client?.endpoint.base.absoluteString ?? "offline"):\(connectionEpoch)" }
    public var autoLoadKey: String { "\(client?.endpoint.base.absoluteString ?? "offline"):\(reconnectGeneration)" }
    public var activeJournalStepID: String {
        switch selectedTrack {
        case .grandmastersForge: board.kind == .draughts ? "gf-draughts-solver" : "gf-chess-solver"
        case .loraDoraBTX: LabsCampaignTrackCatalog.steps(in: .loraDoraBTX).first?.id ?? "ldb-train-adapter"
        case .compressionAlchemy: LabsCampaignTrackCatalog.steps(in: .compressionAlchemy).first?.id ?? "ca-quant-compare"
        case .surgeonAndShield: LabsCampaignTrackCatalog.steps(in: .surgeonAndShield).first?.id ?? "ss-routing-surgery"
        }
    }

    public func isTrackAvailable(_ track: LabsCampaignTrackID) -> Bool {
        guard isAuthorized else { return false }
        return snapshot?.trackAvailability.first { $0.trackID == track }?.available ?? false
    }

    public func trackUnavailableReason(_ track: LabsCampaignTrackID) -> String? {
        snapshot?.trackAvailability.first { $0.trackID == track }?.unavailableReason
    }

    public func switchBoardKind(_ kind: LabsBoardKind) {
        boardGeneration &+= 1
        board = LabsBoardSession(sessionID: "labs-\(kind.rawValue)-\(connectionEpoch)-\(boardGeneration)", kind: kind)
        boardError = nil
        solverError = nil
    }

    @discardableResult
    public func handleBoardKey(_ key: LabsBoardKey) -> LabsBoardMove? {
        do {
            let move = try board.handleKey(key)
            boardError = nil
            return move
        } catch let failure {
            boardError = failure
            return nil
        }
    }

    public func handleEnterIntent(requestSolverReply: Bool = true) async {
        do {
            guard let move = try board.planEnterMove() else { boardError = nil; return }
            boardError = nil
            guard client != nil, isTrackAvailable(.grandmastersForge) else { return }
            await submitMove(move, requestSolverReply: requestSolverReply)
        } catch let failure {
            boardError = failure
        }
    }

    public func handleSquareTap(_ coord: LabsBoardCoord, requestSolverReply: Bool = true) async {
        guard coord.isInside(board.kind) else { return }
        board.moveCursor(to: coord)
        await handleEnterIntent(requestSolverReply: requestSolverReply)
    }

    @discardableResult
    public func registerOperationReceipt(_ receipt: LabsStepOperationReceipt) -> Bool {
        guard let principalID = activePrincipalID,
              let quality = snapshot?.modelQuality,
              let spec = LabsCampaignTrackCatalog.step(id: receipt.stepID),
              receipt.matches(spec: spec, principalID: principalID, modelID: quality.modelID, modelGeneration: quality.modelGeneration) else {
            return false
        }
        operationReceipts[spec.id] = receipt
        return true
    }

    public func stepRecordRequest(for spec: LabsCampaignStepSpec) -> LabsStepRecordRequest? {
        guard isTrackAvailable(spec.trackID),
              let principalID = activePrincipalID,
              let quality = snapshot?.modelQuality else { return nil }
        if let registered = operationReceipts[spec.id],
           registered.matches(spec: spec, principalID: principalID, modelID: quality.modelID, modelGeneration: quality.modelGeneration) {
            return LabsStepRecordRequest(campaignID: spec.trackID, stepID: spec.id, receiptKind: spec.requiredReceiptKind, receiptID: registered.receiptID)
        }
        switch spec.requiredReceiptKind {
        case .boardSession:
            guard spec.expectedBoardKind == nil || board.kind == spec.expectedBoardKind else { return nil }
            let id = board.sessionID.trimmingCharacters(in: .whitespacesAndNewlines)
            return id.isEmpty ? nil : LabsStepRecordRequest(campaignID: spec.trackID, stepID: spec.id, receiptKind: .boardSession, receiptID: id)
        case .arenaRun:
            guard let arena = latestArena, !arena.aborted, arena.resolvedCount > 0,
                  arena.candidateModelID == quality.modelID else { return nil }
            let id = arena.runID.trimmingCharacters(in: .whitespacesAndNewlines)
            return id.isEmpty ? nil : LabsStepRecordRequest(campaignID: spec.trackID, stepID: spec.id, receiptKind: .arenaRun, receiptID: id)
        case .trainingJob, .compressionMeasurement, .surgeryInspection, .auditEvaluation:
            return nil
        }
    }

    @discardableResult
    public func saveJournalEntry(stepID: String? = nil, timestampMs: Int64) throws(LabsBoardError) -> LabsJournalEntry {
        let resolvedStepID = stepID ?? activeJournalStepID
        let entry: LabsJournalEntry
        do {
            entry = try board.recordJournalEntry(
                campaignID: selectedTrack.rawValue, stepID: resolvedStepID,
                hypothesis: hypothesisDraft, runSummary: runSummaryDraft, takeaway: takeawayDraft, timestampMs: timestampMs
            )
        } catch let failure {
            boardError = failure
            throw failure
        }
        journalVault.upsert(entry, owner: activePrincipalID)
        journalEntries = mergedJournal(server: board.journal)
        (hypothesisDraft, runSummaryDraft, takeawayDraft) = ("", "", "")
        boardError = nil
        return entry
    }

    @discardableResult
    public func ingestRoutingFeed(_ feed: TokenRoutingRibbonFeed, principalID: String, subscriptionEpoch: UInt64) -> Bool {
        ribbonPartition.ingest(feed, principalID: principalID, subscriptionEpoch: subscriptionEpoch)
    }
}

extension LabsCampaignBoardStore {
    private struct RefreshBoardCapture: Sendable {
        let boardKind: LabsBoardKind
        let boardGeneration: UInt64
        let sessionID: String
        let revision: UInt64
        let ribbonEpoch: UInt64
    }

    public func loadIfNeeded() async {
        guard isAuthorized, !hasLoadedCurrentConnection, !isLoading else { return }
        await refresh()
    }

    public func refresh() async {
        guard let client else { return }
        hasLoadedCurrentConnection = true
        let epoch = connectionEpoch
        refreshGeneration &+= 1
        let capturedRefresh = refreshGeneration
        let captured = RefreshBoardCapture(
            boardKind: board.kind, boardGeneration: boardGeneration,
            sessionID: board.sessionID, revision: board.revision, ribbonEpoch: ribbonPartition.subscriptionEpoch
        )
        activeRefreshGeneration = capturedRefresh
        isLoading = true
        defer { if activeRefreshGeneration == capturedRefresh { activeRefreshGeneration = nil; isLoading = false } }
        do {
            let fetched = try await client.fetchState()
            guard epoch == connectionEpoch, capturedRefresh == refreshGeneration, !Task.isCancelled else { return }
            applySnapshot(fetched, captured: captured)
        } catch let error {
            guard epoch == connectionEpoch, capturedRefresh == refreshGeneration, !Task.isCancelled else { return }
            handleClientError(error)
        }
    }

    public func reconnect(client: LabsCampaignClient) async {
        self.client = client
        reconnectGeneration &+= 1
        clearSessionData(authorized: true)
        lastError = nil
        await refresh()
    }

    public func submitMove(_ move: LabsBoardMove, requestSolverReply: Bool = false) async {
        guard let client else { return }
        let epoch = connectionEpoch
        refreshGeneration &+= 1
        let boardGen = boardGeneration
        let sessionID = board.sessionID
        let req = LabsBoardMoveRequest(
            sessionID: sessionID, kind: board.kind, move: move,
            expectedRevision: board.revision, requestSolverReply: requestSolverReply
        )
        do {
            let response = try await client.submitBoardMove(req)
            guard epoch == connectionEpoch, boardGen == boardGeneration, board.sessionID == sessionID,
                  response.session.sessionID == sessionID, response.session.revision >= board.revision, !Task.isCancelled else { return }
            board = response.session
            journalEntries = mergedJournal(server: response.session.journal)
            solverError = response.solverError
            lastError = nil
            boardError = nil
        } catch let error {
            guard epoch == connectionEpoch, boardGen == boardGeneration, !Task.isCancelled else { return }
            handleClientError(error)
        }
    }

    public func runArena(_ request: LabsArenaRunRequest) async {
        guard let client else { return }
        let epoch = connectionEpoch
        refreshGeneration &+= 1
        do {
            let result = try await client.runArena(request)
            guard epoch == connectionEpoch, !Task.isCancelled else { return }
            latestArena = result
            lastError = nil
        } catch let error {
            guard epoch == connectionEpoch, !Task.isCancelled else { return }
            handleClientError(error)
        }
    }

    @discardableResult
    public func recordStep(for spec: LabsCampaignStepSpec) async -> LabsStepRecordResponse? {
        guard let request = stepRecordRequest(for: spec) else { return nil }
        return await recordVerifiedStep(request)
    }

    @discardableResult
    public func recordVerifiedStep(_ request: LabsStepRecordRequest) async -> LabsStepRecordResponse? {
        guard let client else { return nil }
        let epoch = connectionEpoch
        refreshGeneration &+= 1
        do {
            let response = try await client.recordStep(request)
            guard epoch == connectionEpoch, !Task.isCancelled else { return nil }
            recordedStepIDs.formUnion(response.completedStepIDs)
            lastError = nil
            await refresh()
            return response
        } catch let error {
            guard epoch == connectionEpoch, !Task.isCancelled else { return nil }
            handleClientError(error)
            return nil
        }
    }
}

extension LabsCampaignBoardStore {
    private func applySnapshot(_ fetched: LabsCampaignStateSnapshot, captured: RefreshBoardCapture) {
        let accountSwitched = activePrincipalID != nil && activePrincipalID != fetched.principal.principalID
        if accountSwitched {
            clearAccountScopedFields()
            boardGeneration &+= 1
        }
        activePrincipalID = fetched.principal.principalID
        journalVault.bind(owner: fetched.principal.principalID, endpointBase: client?.endpoint.base.absoluteString)
        snapshot = fetched
        isAuthorized = true
        lastError = nil
        recordedStepIDs = Set(fetched.completedStepIDs)
        latestArena = fetched.modelQuality.arenaRuns.last
        pendingGraduationHandoff = fetched.graduationTarget
        if shouldApplyBoard(fetched.activeBoard, captured: captured, accountSwitched: accountSwitched) {
            if let serverBoard = fetched.activeBoard {
                if board.sessionID != serverBoard.sessionID || board.kind != serverBoard.kind {
                    boardGeneration &+= 1
                }
                board = serverBoard
            } else {
                boardGeneration &+= 1
                board = LabsBoardSession(sessionID: "labs-\(board.kind.rawValue)-\(connectionEpoch)-\(boardGeneration)", kind: board.kind)
                boardError = nil
            }
        }
        journalEntries = mergedJournal(server: board.journal)
        reconcileRibbon(fetched, capturedRibbonEpoch: captured.ribbonEpoch)
    }

    private func shouldApplyBoard(_ serverBoard: LabsBoardSession?, captured: RefreshBoardCapture, accountSwitched: Bool) -> Bool {
        if accountSwitched { return true }
        guard boardGeneration == captured.boardGeneration,
              board.kind == captured.boardKind,
              board.sessionID == captured.sessionID else { return false }
        guard let serverBoard else { return board.revision == captured.revision }
        if serverBoard.sessionID == board.sessionID {
            return serverBoard.revision >= board.revision && serverBoard.revision >= captured.revision
        }
        return board.revision == captured.revision
    }

    private func reconcileRibbon(_ fetched: LabsCampaignStateSnapshot, capturedRibbonEpoch: UInt64) {
        let ownerPartition = LabsRibbonPartitionKey(
            principalID: fetched.principal.principalID, sessionID: fetched.principal.serverSessionID,
            modelID: fetched.modelQuality.modelID, modelGeneration: fetched.modelQuality.modelGeneration
        )
        let ribbonEpochToUse: UInt64
        if ribbonPartition.activePartition != ownerPartition {
            if capturedRibbonEpoch == ribbonPartition.subscriptionEpoch {
                ribbonPartition.setActivePartition(ownerPartition)
                ribbonEpochToUse = ribbonPartition.subscriptionEpoch
            } else {
                ribbonEpochToUse = capturedRibbonEpoch
            }
        } else {
            ribbonEpochToUse = capturedRibbonEpoch
        }
        if let feed = fetched.routingFeed {
            _ = ribbonPartition.ingest(feed, principalID: fetched.principal.principalID, subscriptionEpoch: ribbonEpochToUse)
        }
    }

    private func mergedJournal(server: [LabsJournalEntry]) -> [LabsJournalEntry] {
        var combined = server
        for local in journalVault.entries(for: activePrincipalID) {
            if let idx = combined.firstIndex(where: { $0.id == local.id }) {
                if local.updatedAtMs >= combined[idx].updatedAtMs { combined[idx] = local }
            } else {
                combined.append(local)
            }
        }
        return combined
    }

    private func handleClientError(_ error: LabsCampaignClientError) {
        lastError = error
        if error.isAuthLoss {
            clearSessionData(authorized: false)
        }
    }

    private func clearAccountScopedFields() {
        latestArena = nil
        pendingGraduationHandoff = nil
        journalEntries.removeAll()
        journalVault.clear()
        operationReceipts.removeAll()
        recordedStepIDs.removeAll()
        (hypothesisDraft, runSummaryDraft, takeawayDraft) = ("", "", "")
        boardError = nil
        solverError = nil
    }

    private func clearSessionData(authorized: Bool) {
        connectionEpoch &+= 1
        boardGeneration &+= 1
        activeRefreshGeneration = nil
        hasLoadedCurrentConnection = false
        isLoading = false
        isAuthorized = authorized
        activePrincipalID = nil
        snapshot = nil
        clearAccountScopedFields()
        ribbonPartition.reset()
        board = LabsBoardSession(sessionID: "cleared-\(connectionEpoch)", kind: board.kind)
    }
}
