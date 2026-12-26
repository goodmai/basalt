import BasaltAppCore
import BasaltCore
import Foundation
import SwiftUI

public enum LabsBoardAccessibility {
    public static func pieceDisplaySymbol(for piece: LabsBoardPiece) -> String {
        piece.side == .first ? piece.piece.uppercased() : piece.piece.lowercased()
    }

    public static func sideNameKey(for side: LabsBoardSide) -> String {
        side == .first ? "labs.board.side.first" : "labs.board.side.second"
    }

    public static func pieceNameKey(for code: String, kind: LabsBoardKind) -> String {
        switch code.uppercased() {
        case "K": return kind == .draughts ? "labs.board.piece.draughtsKing" : "labs.board.piece.king"
        case "Q": return "labs.board.piece.queen"
        case "R": return "labs.board.piece.rook"
        case "B": return "labs.board.piece.bishop"
        case "N": return "labs.board.piece.knight"
        case "P": return "labs.board.piece.pawn"
        case "M": return "labs.board.piece.man"
        case "X": return "labs.board.piece.x"
        case "O": return "labs.board.piece.o"
        case "S": return "labs.board.piece.stone"
        default: return "labs.board.piece.unknown"
        }
    }

    private static func pieceNameFallback(for code: String, kind: LabsBoardKind) -> String {
        switch code.uppercased() {
        case "K": return kind == .draughts ? "King (crowned)" : "King"
        case "Q": return "Queen"
        case "R": return "Rook"
        case "B": return "Bishop"
        case "N": return "Knight"
        case "P": return "Pawn"
        case "M": return "Man"
        default: return code
        }
    }

    public static func cellAccessibilityValue(
        coord: LabsBoardCoord,
        kind: LabsBoardKind,
        piece: LabsBoardPiece?,
        bundle: Bundle = .main
    ) -> String {
        let square = coord.notation(in: kind)
        guard let piece else {
            let empty = bundle.localizedString(forKey: "labs.board.cell.empty", value: "empty", table: nil)
            return "\(square), \(empty)"
        }
        let sideFallback = piece.side == .first ? "Side 1" : "Side 2"
        let side = bundle.localizedString(forKey: sideNameKey(for: piece.side), value: sideFallback, table: nil)
        let pieceFallback = pieceNameFallback(for: piece.piece, kind: kind)
        let pieceName = bundle.localizedString(forKey: pieceNameKey(for: piece.piece, kind: kind), value: pieceFallback, table: nil)
        return "\(square), \(side) \(pieceName)"
    }
}

public struct LabsCampaignBoardView: View {
    @Bindable var store: LabsCampaignBoardStore
    let model: AppModel?
    let onSelectGraduation: @MainActor (LabsSimpleGraduationHandoff) -> Void

    public init(
        store: LabsCampaignBoardStore,
        model: AppModel? = nil,
        onSelectGraduation: @escaping @MainActor (LabsSimpleGraduationHandoff) -> Void = { _ in }
    ) {
        self.store = store
        self.model = model
        self.onSelectGraduation = onSelectGraduation
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                headerRow
                if !store.isAuthorized { authLossBanner }
                if let error = store.lastError, !error.isAuthLoss {
                    Label(String(describing: error), systemImage: "exclamationmark.triangle.fill")
                        .font(.callout)
                        .foregroundStyle(.red)
                }
                if let solverError = store.solverError {
                    HStack(spacing: 6) {
                        Image(systemName: "exclamationmark.bubble")
                        Text(LocalizedStringKey("labs.board.solverError"))
                        Text(verbatim: solverError).monospaced()
                    }
                    .font(.caption)
                    .foregroundStyle(.orange)
                }
                trackTabBar
                trackContent
                graduationCard
            }
            .frame(maxWidth: 820, alignment: .leading)
            .padding(20)
            .frame(maxWidth: .infinity)
        }
        .accessibilityElement(children: .contain)
        .task(id: store.autoLoadKey) {
            await store.loadIfNeeded()
        }
    }

    private var headerRow: some View {
        HStack(spacing: 12) {
            Label("Labs Campaigns", systemImage: "checkerboard.rectangle")
                .font(.title2.bold())
            Spacer()
            let xp = store.snapshot?.totalXP ?? 0
            let level = store.snapshot?.level ?? 1
            HStack(spacing: 6) {
                Text(verbatim: "\(xp) XP").font(.callout.weight(.semibold)).monospacedDigit()
                Text(verbatim: "L\(level)").font(.caption.bold()).foregroundStyle(.secondary).monospacedDigit()
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .adaptiveGlass(.chromeRegular, in: .capsule)
            .accessibilityElement(children: .combine)
            .accessibilityLabel("Campaign experience")
            .accessibilityValue(Text(verbatim: "\(xp) XP, L\(level)"))
        }
    }

    private var authLossBanner: some View {
        HStack(spacing: 10) {
            Image(systemName: "lock.shield")
            Text("Session authorization lost; privileged campaign state cleared.")
                .font(.callout)
            Spacer()
        }
        .foregroundStyle(.red)
        .padding(12)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 12))
    }

    private var trackTabBar: some View {
        HStack(spacing: 8) {
            ForEach(LabsCampaignTrackID.allCases) { track in
                let availability = store.snapshot?.trackAvailability.first { $0.trackID == track }
                let selected = store.selectedTrack == track
                Button {
                    store.selectedTrack = track
                } label: {
                    HStack(spacing: 6) {
                        Text(verbatim: track.displayTitle).font(.callout.weight(selected ? .semibold : .regular))
                        if availability?.available == false {
                            Image(systemName: "slash.circle").font(.caption)
                        }
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .adaptiveGlass(selected ? .chromeInteractive : .subtleClear, in: .capsule)
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(selected ? .isSelected : [])
            }
        }
    }

    @ViewBuilder
    private var trackContent: some View {
        switch store.selectedTrack {
        case .grandmastersForge:
            LabsInteractiveBoardGridView(store: store)
            LabsTrackStepListView(track: .grandmastersForge, store: store)
            LabsJournalPanelView(store: store)
        case .loraDoraBTX:
            LabsTrackStepListView(track: .loraDoraBTX, store: store)
            Button {
                let modelID = store.snapshot?.modelQuality.modelID ?? "local"
                let req = LabsArenaRunRequest(boardKind: store.board.kind, candidateModelID: modelID, baselineModelID: "baseline", positionIDs: ["opening-1"])
                Task { await store.runArena(req) }
            } label: {
                Text(LocalizedStringKey("labs.board.action.runArena"))
            }
            .buttonStyle(WorkspaceActionStyle(prominent: true))
            .disabled(!store.isTrackAvailable(.loraDoraBTX))
            if let arena = store.latestArena { LabsArenaScoreboardView(scoreboard: arena) }
        case .compressionAlchemy:
            LabsTrackStepListView(track: .compressionAlchemy, store: store)
        case .surgeonAndShield:
            LabsTrackStepListView(track: .surgeonAndShield, store: store)
            if let feed = store.routingFeed { LabsRedactedRoutingRibbonView(feed: feed) }
        }
    }

    @ViewBuilder
    private var graduationCard: some View {
        if let handoff = store.pendingGraduationHandoff {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Ready for Simple Selection Graduation").font(.headline)
                    Text(verbatim: "\(handoff.endpointPath) · \(handoff.targetID)")
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                }
                Spacer()
                if let model {
                    let payload = LabsGraduationPayload(
                        campaign: handoff.campaignID.legacyCampaignID,
                        presetID: handoff.targetID,
                        targetModeRawValue: "simple",
                        quantizationTag: "macaq-4bit",
                        artifactTags: handoff.verifiedStepIDs,
                        totalXP: store.snapshot?.totalXP ?? 0
                    ).bound(toModelID: handoff.modelID)
                    SimplePromotionButton(model: model, source: .labs(payload))
                        .buttonStyle(WorkspaceActionStyle(prominent: true))
                } else {
                    Button("Graduate via Simple Selection") { onSelectGraduation(handoff) }
                        .buttonStyle(WorkspaceActionStyle(prominent: true))
                }
            }
            .padding(14)
            .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 14))
        }
    }
}

private struct LabsInteractiveBoardGridView: View {
    @Bindable var store: LabsCampaignBoardStore

    var body: some View {
        let displayed = store.board.displayedSnapshot()
        let available = store.isTrackAvailable(.grandmastersForge)
        VStack(alignment: .leading, spacing: 12) {
            boardControls(displayed: displayed)
            if !available {
                Text(LocalizedStringKey("labs.board.unavailable"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            boardGrid(displayed: displayed, available: available)
                .disabled(!available)
            replayControls
                .disabled(!available)
            if let boardError = store.boardError {
                Text(verbatim: String(describing: boardError)).font(.caption).foregroundStyle(.red)
            }
        }
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 14))
        .focusable(available)
        .onKeyPress { handleKeyPress($0, available: available) }
    }

    private func boardControls(displayed: LabsBoardSnapshot) -> some View {
        HStack(spacing: 8) {
            Picker("Board", selection: Binding(get: { store.board.kind }, set: { store.switchBoardKind($0) })) {
                ForEach(LabsBoardKind.allCases) { kind in Text(verbatim: kind.displayTitle).tag(kind) }
            }
            .pickerStyle(.segmented)
            Spacer()
            Text(LocalizedStringKey(LabsBoardAccessibility.sideNameKey(for: displayed.sideToMove)))
                .font(.caption.weight(.semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(.quaternary, in: .capsule)
            Text(verbatim: displayed.outcome.rawValue)
                .font(.caption.monospaced())
                .foregroundStyle(displayed.outcome.isTerminal ? .primary : .secondary)
        }
    }

    private func boardGrid(displayed: LabsBoardSnapshot, available: Bool) -> some View {
        VStack(spacing: 2) {
            ForEach(0..<displayed.kind.rows, id: \.self) { row in
                HStack(spacing: 2) {
                    ForEach(0..<displayed.kind.columns, id: \.self) { col in
                        cellView(coord: LabsBoardCoord(row: row, col: col), displayed: displayed, available: available)
                    }
                }
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text(verbatim: "\(displayed.kind.displayTitle) board"))
    }

    private func cellView(coord: LabsBoardCoord, displayed: LabsBoardSnapshot, available: Bool) -> some View {
        let piece = displayed.piece(at: coord)
        let isCursor = store.board.cursor == coord
        let isOrigin = store.board.selectedOrigin == coord
        let darkSquare = (coord.row + coord.col) % 2 == 1
        let symbol = piece.map(LabsBoardAccessibility.pieceDisplaySymbol) ?? ""
        return Button {
            guard available else { return }
            Task { await store.handleSquareTap(coord, requestSolverReply: available) }
        } label: {
            ZStack {
                if let piece {
                    pieceBadge(piece: piece, symbol: symbol)
                }
            }
            .frame(width: 28, height: 28)
            .background(darkSquare ? Color.secondary.opacity(0.22) : Color.secondary.opacity(0.08), in: .rect(cornerRadius: 4))
            .overlay {
                if isCursor || isOrigin {
                    RoundedRectangle(cornerRadius: 4)
                        .strokeBorder(isOrigin ? Color.orange : Color.accentColor, lineWidth: 2)
                }
            }
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(Text(verbatim: coord.notation(in: displayed.kind)))
        .accessibilityValue(Text(verbatim: LabsBoardAccessibility.cellAccessibilityValue(coord: coord, kind: displayed.kind, piece: piece)))
    }

    @ViewBuilder
    private func pieceBadge(piece: LabsBoardPiece, symbol: String) -> some View {
        if piece.side == .first {
            RoundedRectangle(cornerRadius: 5)
                .fill(Color.primary.opacity(0.14))
                .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(Color.primary, lineWidth: 1.5))
                .padding(3)
                .overlay(Text(verbatim: symbol).font(.caption.monospaced().bold()).foregroundStyle(.primary))
        } else {
            Circle()
                .fill(Color.secondary.opacity(0.18))
                .overlay(Circle().strokeBorder(Color.primary, style: StrokeStyle(lineWidth: 1.5, dash: [3, 2])))
                .padding(3)
                .overlay(Text(verbatim: symbol).font(.caption.monospaced().bold()).foregroundStyle(.primary))
        }
    }

    private var replayControls: some View {
        HStack(spacing: 8) {
            Button { _ = store.handleBoardKey(.replayStart) } label: { Text(verbatim: "|<") }.buttonStyle(WorkspaceActionStyle())
            Button { _ = store.handleBoardKey(.stepBack) } label: { Text(verbatim: "<") }.buttonStyle(WorkspaceActionStyle())
            Text(verbatim: "Ply \(store.board.replayIndex) / \(max(0, store.board.history.count - 1))")
                .font(.caption.monospacedDigit())
            Button { _ = store.handleBoardKey(.stepForward) } label: { Text(verbatim: ">") }.buttonStyle(WorkspaceActionStyle())
            Button { _ = store.handleBoardKey(.replayEnd) } label: { Text(verbatim: ">|") }.buttonStyle(WorkspaceActionStyle())
            Spacer()
            Text(verbatim: "Cursor \(store.board.cursor.notation(in: store.board.kind))")
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
        }
    }

    private func handleKeyPress(_ press: KeyPress, available: Bool) -> KeyPress.Result {
        guard available, let mapped = Self.mapKey(press) else { return .ignored }
        if mapped == .enter {
            Task { await store.handleEnterIntent(requestSolverReply: available) }
            return .handled
        }
        _ = store.handleBoardKey(mapped)
        return .handled
    }

    private static func mapKey(_ press: KeyPress) -> LabsBoardKey? {
        switch press.key {
        case .upArrow: return .up
        case .downArrow: return .down
        case .leftArrow: return .left
        case .rightArrow: return .right
        case .return: return .enter
        case .escape: return .escape
        default:
            switch press.characters.lowercased() {
            case "w": return .w
            case "a": return .a
            case "s": return .s
            case "d": return .d
            case "[": return .stepBack
            case "]": return .stepForward
            default: return nil
            }
        }
    }
}

private struct LabsJournalPanelView: View {
    @Bindable var store: LabsCampaignBoardStore

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Hypothesis, Run & Takeaway Journal").font(.headline)
                Spacer()
                Text(verbatim: store.activeJournalStepID).font(.caption.monospaced()).foregroundStyle(.secondary)
            }
            TextField("Hypothesis", text: $store.hypothesisDraft).textFieldStyle(.roundedBorder)
            TextField("Run Summary", text: $store.runSummaryDraft).textFieldStyle(.roundedBorder)
            TextField("Takeaway", text: $store.takeawayDraft).textFieldStyle(.roundedBorder)
            if let error = store.boardError {
                Text(verbatim: String(describing: error)).font(.caption).foregroundStyle(.red)
            }
            Button("Save Journal Entry") {
                _ = try? store.saveJournalEntry(stepID: store.activeJournalStepID, timestampMs: Int64(Date().timeIntervalSince1970 * 1000))
            }
            .buttonStyle(WorkspaceActionStyle(prominent: true))
            ForEach(store.journalEntries) { entry in
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: "\(entry.stepID): \(entry.hypothesis)").font(.callout.weight(.medium))
                    Text(verbatim: "\(entry.runSummary) · \(entry.takeaway)").font(.caption).foregroundStyle(.secondary)
                }
            }
        }
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 14))
    }
}

private struct LabsTrackStepListView: View {
    let track: LabsCampaignTrackID
    @Bindable var store: LabsCampaignBoardStore

    var body: some View {
        let available = store.isTrackAvailable(track)
        VStack(alignment: .leading, spacing: 8) {
            Text(verbatim: track.displayTitle).font(.headline)
            ForEach(LabsCampaignTrackCatalog.steps(in: track)) { step in
                let recordRequest = store.stepRecordRequest(for: step)
                HStack(spacing: 8) {
                    Image(systemName: store.recordedStepIDs.contains(step.id) ? "checkmark.circle.fill" : "circle")
                    VStack(alignment: .leading, spacing: 2) {
                        Text(verbatim: step.title).font(.callout.weight(.medium))
                        Text(verbatim: step.summary).font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Text(verbatim: "+\(step.rewardXP) XP").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    Button {
                        guard let recordRequest else { return }
                        Task { _ = await store.recordVerifiedStep(recordRequest) }
                    } label: {
                        Text(LocalizedStringKey("labs.board.action.recordStep"))
                    }
                    .buttonStyle(WorkspaceActionStyle())
                    .disabled(!available || store.recordedStepIDs.contains(step.id) || recordRequest == nil)
                }
            }
        }
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 14))
    }
}

private struct LabsArenaScoreboardView: View {
    let scoreboard: LabsArenaScoreboard

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Local Arena Evaluation").font(.headline)
                Spacer()
                if scoreboard.aborted {
                    Text("Aborted").font(.caption.bold()).foregroundStyle(.red)
                }
            }
            HStack(spacing: 12) {
                metricPill("Wins", value: scoreboard.wins)
                metricPill("Draws", value: scoreboard.draws)
                metricPill("Losses", value: scoreboard.losses)
                metricPill("Unresolved", value: scoreboard.unresolvedCount)
            }
        }
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 14))
    }

    private func metricPill(_ label: String, value: Int) -> some View {
        VStack(spacing: 2) {
            Text(verbatim: "\(value)").font(.title3.bold()).monospacedDigit()
            Text(verbatim: label).font(.caption).foregroundStyle(.secondary)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .adaptiveGlass(.subtleClear, in: .rect(cornerRadius: 8))
    }
}

private struct LabsRedactedRoutingRibbonView: View {
    let feed: TokenRoutingRibbonFeed

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("Redacted Routing Ribbon", systemImage: "point.3.connected.trianglepath.dotted").font(.headline)
                Spacer()
                Text(verbatim: "gen \(feed.modelGeneration) · int \(feed.intervalID)").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
            if !feed.available {
                Text(verbatim: feed.unavailableReason ?? "routing_feed_unavailable").font(.caption).foregroundStyle(.secondary)
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(feed.samples) { sample in
                            VStack(alignment: .leading, spacing: 4) {
                                Text(verbatim: "S\(sample.step)·L\(sample.layer)").font(.caption.monospaced().bold())
                                Text(verbatim: sample.activeExpertIDs.map(String.init).joined(separator: ","))
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                            .padding(8)
                            .adaptiveGlass(.subtleClear, in: .rect(cornerRadius: 8))
                        }
                    }
                }
            }
        }
        .padding(14)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 14))
    }
}
