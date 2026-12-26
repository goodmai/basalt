import BasaltCore
import Foundation
import Hummingbird
import SwiftUI
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltServer

@Suite("Four-mode workspace audit regressions: L10n, WebAdmin offline parity, body limits, Labs tap play, and visual renders (#1597)", .serialized)
struct WorkspaceFourModesAudit1597Tests {
    private struct StubDistillationTransport: DistillationRunTransport {
        func fetchConnectors() async throws(DistillationClientError) -> [DistillationConnectorStatus] {
            DistillationConnectorStatus.libraryOnlyStatuses(localAvailable: true)
        }
        func validate(_ spec: DistillationRunSpec) async throws(DistillationClientError) -> DistillationValidationPreview {
            throw .hostUnavailable
        }
        func launch(_ request: DistillationLaunchRequest) async throws(DistillationClientError) -> DistillationRunReceipt {
            throw .hostUnavailable
        }
        func lookupLaunch(requestID: String, launchConfirmDigest: String) async throws(DistillationClientError) -> DistillationRunReceipt {
            throw .notFound
        }
        func fetchRun(runID: String) async throws(DistillationClientError) -> DistillationRunReceipt {
            throw .notFound
        }
        func cancelRun(runID: String) async throws(DistillationClientError) -> DistillationRunReceipt {
            throw .notFound
        }
        func pullRun(_ confirmation: DistillationPullConfirmation) async throws(DistillationClientError) -> DistillationRunReceipt {
            throw .notFound
        }
        func publishRun(_ confirmation: DistillationPublishConfirmation) async throws(DistillationClientError) -> DistillationRunReceipt {
            throw .notFound
        }
    }

    private static func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private static func parseLocalizableKeys(locale: String) throws -> Set<String> {
        let url = repoRoot().appending(path: "Localization/\(locale).lproj/Localizable.strings")
        let content = try String(contentsOf: url, encoding: .utf8)
        let regex = try NSRegularExpression(pattern: #"^\s*"((?:[^"\\]|\\.)*)"\s*="#)
        var keys = Set<String>()
        for line in content.components(separatedBy: .newlines) {
            let range = NSRange(line.startIndex..., in: line)
            guard let match = regex.firstMatch(in: line, range: range),
                  let keyRange = Range(match.range(at: 1), in: line) else { continue }
            keys.insert(String(line[keyRange]))
        }
        return keys
    }

    @Test("Every data-i18n key in Web Admin dashboard and chat exists in EN and RU catalogs and passes parity")
    func webAdminDataI18nCompleteAndOffline() throws {
        #expect(WebAdminI18n.verifyParity().isEmpty)
        let en = try #require(WebAdminI18n.locales["en"])
        let ru = try #require(WebAdminI18n.locales["ru"])
        let attrRegex = try NSRegularExpression(pattern: #"data-i18n="([^"]+)""#)
        for html in [WebAdminAssets.dashboardHTML, WebAdminAssets.chatHTML] {
            let nsRange = NSRange(html.startIndex..., in: html)
            for match in attrRegex.matches(in: html, range: nsRange) {
                guard let r = Range(match.range(at: 1), in: html) else { continue }
                let key = String(html[r])
                #expect(en[key]?.isEmpty == false, "Missing EN WebAdmin key: \(key)")
                #expect(ru[key]?.isEmpty == false, "Missing RU WebAdmin key: \(key)")
            }
        }
        let externalURLRegex = try NSRegularExpression(pattern: #"https?://"#)
        for asset in [
            WebAdminAssets.dashboardHTML,
            WebAdminAssets.chatHTML,
            WebAdminAssets.stylesheetCSS,
            WebAdminAssets.dashboardJS,
            WebAdminAssets.chatJS,
        ] {
            let matches = externalURLRegex.numberOfMatches(in: asset, range: NSRange(asset.startIndex..., in: asset))
            #expect(matches == 0)
        }
    }

    @Test("Every Pro observability and Distillation error/status/counter key exists in both EN and RU Localizable.strings")
    func nativeFourModeL10nKeysComplete() throws {
        let en = try Self.parseLocalizableKeys(locale: "en")
        let ru = try Self.parseLocalizableKeys(locale: "ru")
        let obsErrors: [ProObservabilityClientError] = [
            .unauthorized, .forbidden("x"), .researchToolsDisabled, .hostUnavailable,
            .conflict("x"), .invalidRequest("x"), .notFound("x"), .malformed, .transport("x"), .cancelled,
        ]
        let distillErrors: [DistillationClientError] = [
            .unauthorized, .forbidden, .hostUnavailable, .invalidRequest, .incompatibleRecipe,
            .confirmationRequired, .duplicateRequestMismatch, .corpusDrift, .notFound,
            .conflict, .integrityMismatch, .transportLostAck, .malformedResponse, .unavailable,
        ]
        let extraKeys = [
            "Model RAM", "Unified Memory", "Decode Throughput", "GPU Temperature",
            "pro.observability.status.refreshed",
            "pro.observability.status.planned",
            "pro.observability.status.applied",
            "pro.observability.status.gate_passed",
            "pro.observability.status.gate_failed_reversible",
            "pro.observability.status.undone",
            "pro.observability.status.reconciled",
        ]
        let allKeys = Set(obsErrors.map(\.errorKey) + distillErrors.map(\.localizationKey) + extraKeys)
        for key in allKeys.sorted() {
            #expect(en.contains(key), "Missing EN Localizable.strings key: \(key)")
            #expect(ru.contains(key), "Missing RU Localizable.strings key: \(key)")
        }
    }

    @Test("JSONNestingLimitMiddleware body limits match all four-mode Web Admin and Wave 21 controllers")
    func middlewareBodyLimitsMatchFourModeControllers() {
        typealias Limit = JSONNestingLimitMiddleware<BasicRequestContext>
        #expect(Limit.bodyLimit(for: "/admin/api/pro/audit/runs") == AuditRecords.maxBytes)
        #expect(Limit.bodyLimit(for: "/admin/api/pro/audit/runs/") == AuditRecords.maxBytes)
        #expect(Limit.bodyLimit(for: "/admin/api/pro/audit/export") == ProObservabilityController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/admin/api/pro/surgery/plan") == ProObservabilityController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/admin/api/labs/campaigns/board/move") == LabsCampaignsController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/api/v1/datasets/inspect") == DatasetsCatalogController.maxBodyBytes)
        #expect(Limit.bodyLimit(for: "/admin/api/simple/selection") == SimpleSelectionController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/admin/api/settings") == WebAdminController.bodyLimit)
    }

    @Test("DistillationRunsWindowContent defaultSpec targets live local-studio connector")
    @MainActor
    func distillationDefaultSpecMatchesLiveConnector() {
        let spec = DistillationRunsWindowContent.defaultSpec(modelID: "mlx-community/gemma-4-12B-it-qat-4bit")
        #expect(spec.connectorID == LiveDistillationRunHost.localConnectorID)
        #expect(spec.connectorKind == .local)
    }

    private actor RecordedMoveRequests {
        var items: [LabsBoardMoveRequest] = []
        func append(_ item: LabsBoardMoveRequest) { items.append(item) }
    }

    @Test("LabsBoardSession moveCursor and LabsCampaignBoardStore handleSquareTap select, submit legal move, and update revision")
    @MainActor
    func labsBoardSquareTapSelectsAndMoves() async throws {
        var session = LabsBoardSession(sessionID: "tap-test", kind: .chess)
        let origin = LabsBoardCoord(row: 6, col: 4)
        let dest = LabsBoardCoord(row: 4, col: 4)
        session.moveCursor(to: LabsBoardCoord(row: 99, col: 99))
        #expect(session.cursor != LabsBoardCoord(row: 99, col: 99))
        session.moveCursor(to: origin)
        #expect(session.cursor == origin)

        let offlineStore = LabsCampaignBoardStore(client: nil, initialKind: .chess)
        await offlineStore.handleSquareTap(origin, requestSolverReply: false)
        #expect(offlineStore.board.cursor == origin && offlineStore.board.selectedOrigin == origin)
        await offlineStore.handleSquareTap(origin, requestSolverReply: false)
        #expect(offlineStore.board.selectedOrigin == nil)

        let recorded = RecordedMoveRequests()
        let snap = LabsCampaignStateSnapshot(
            principal: LabsServerPrincipal(principalID: "pTap", serverSessionID: "sTap"),
            progress: LabsCampaignProgressSummary(
                totalXP: 0, completedStepIDs: [],
                trackAvailability: LabsCampaignTrackID.allCases.map { LabsCampaignTrackAvailability(trackID: $0, available: true) }
            ),
            activeBoard: LabsBoardSession(sessionID: "tap-live", kind: .chess),
            modelQuality: LabsModelQualitySummary(modelID: "m", modelGeneration: 1, arenaRuns: [], qualityMetricsByStep: [:]),
            routingFeed: nil, graduationTarget: nil
        )
        let client = LabsCampaignClient(
            endpoint: .loopback(port: 8080, token: "audit-token"),
            transport: LabsCampaignTransport { req in
                if req.url?.path.hasSuffix("/state") == true {
                    return (try JSONEncoder().encode(snap), 200)
                }
                let moveReq = try JSONDecoder().decode(LabsBoardMoveRequest.self, from: req.httpBody ?? Data())
                await recorded.append(moveReq)
                var next = LabsBoardSession(sessionID: moveReq.sessionID, kind: .chess)
                let applied = try next.applyMove(moveReq.move, expectedRevision: moveReq.expectedRevision)
                return (try JSONEncoder().encode(LabsBoardMoveResponse(session: next, appliedMove: applied)), 200)
            }
        )
        let liveStore = LabsCampaignBoardStore(client: client, initialKind: .chess)
        await liveStore.refresh()
        #expect(liveStore.isTrackAvailable(.grandmastersForge))
        await liveStore.handleSquareTap(origin, requestSolverReply: true)
        #expect(liveStore.board.selectedOrigin == origin && liveStore.board.revision == 0)
        await liveStore.handleSquareTap(dest, requestSolverReply: true)
        let sent = await recorded.items
        try #require(sent.count == 1)
        let moveReq = try #require(sent.first)
        #expect(moveReq.move.notation == "e2e4" && moveReq.expectedRevision == 0 && moveReq.requestSolverReply)
        #expect(liveStore.board.revision == 1 && liveStore.board.moves.map(\.notation) == ["e2e4"])
    }
}

extension WorkspaceFourModesAudit1597Tests {
    private static func makePopulatedObservabilityClient() -> ProObservabilityClient {
        let identity = ProObservabilityIdentity(
            principalID: "principal-fixture",
            sessionID: "session-fixture",
            intervalID: 12,
            intervalMs: 1000,
            timestampMs: 1_765_621_500_000
        )
        let model = ProObservabilityModelState(
            modelID: "mlx-community/gemma-4-12B-it-qat-4bit",
            modelLoaded: true,
            modelGeneration: 3,
            baseWeightRevision: String(repeating: "a", count: 64),
            currentOverlayID: nil,
            activeOverlays: []
        )
        let counters: [ObservabilityCounter] = [
            .measured(id: "model_ram_mb", category: .memoryTraffic, labelKey: "Model RAM", value: 9_840, unit: "MB"),
            .measured(id: "total_ram_gb", category: .memoryTraffic, labelKey: "Unified Memory", value: 24, unit: "GB"),
            .measured(id: "decode_tok_s", category: .roofline, labelKey: "Decode Throughput", value: 64.2, unit: "tok/s"),
            .unavailable(id: "gpu_temp_c", category: .roofline, labelKey: "GPU Temperature", unit: "C", reason: "hardware_counter_unavailable"),
        ]
        let header = RibbonFeedHeader(sessionID: identity.sessionID, intervalID: 12, modelID: model.modelID, modelGeneration: 3)
        let snapshot = ProObservabilitySnapshot(
            identity: identity,
            model: model,
            counters: counters,
            routingFeed: .unavailable(header: header, reason: "routing_trace_not_active", principalID: identity.principalID),
            capabilities: ProObservabilityCapabilities(
                redactedCLIMirror: "basalt xray inspect --model mlx-community/gemma-4-12B-it-qat-4bit",
                researchToolsEnabled: true,
                surgeryAvailable: true
            )
        )
        let read = ProObservabilityReadEndpoints(
            fetchSnapshot: { _ throws(ProObservabilityClientError) in snapshot },
            streamEvents: { _ in AsyncThrowingStream { $0.finish() } }
        )
        let surgery = ProObservabilitySurgeryEndpoints(
            planSurgery: { _ throws(ProObservabilityClientError) in throw .hostUnavailable },
            applySurgery: { _ throws(ProObservabilityClientError) in throw .hostUnavailable },
            gateSurgery: { _ throws(ProObservabilityClientError) in throw .hostUnavailable },
            undoSurgery: { _ throws(ProObservabilityClientError) in throw .hostUnavailable },
            surgeryStatus: { _, _ throws(ProObservabilityClientError) in throw .notFound("none") }
        )
        return ProObservabilityClient(read: read, surgery: surgery)
    }

    @Test("Four-mode native views render cleanly across Light, Dark, Light RU, and Dark RU",
          arguments: [TraitVariant.lightStandard, .darkStandard, Wave17StudioVisualTests.lightRussian, .darkRussian])
    @MainActor
    func fourModePanelsVisualRender(variant: TraitVariant) async throws {
        let exportDir = Wave17StudioVisualTests.exportDirectory
        if let exportDir {
            try FileManager.default.createDirectory(at: exportDir, withIntermediateDirectories: true)
        }
        let model = try AppViewRenderTests.model()
        var libraryState = LibraryState()
        _ = LibraryReducer.reduce(&libraryState, .listed([
            LibraryModel(id: "org/fits", sizeBytes: 4 << 30, isLoaded: false),
            LibraryModel(id: "org/stream", sizeBytes: 24 << 30, isLoaded: false),
            LibraryModel(id: "org/unavail", sizeBytes: 8 << 30, isLoaded: false),
        ]))
        _ = LibraryReducer.reduce(&libraryState, .fitted("org/fits", ModelFit(fits: true, level: "comfortable", requiredBytes: 4 << 30, availableBytes: 24 << 30)))
        _ = LibraryReducer.reduce(&libraryState, .fitted("org/stream", ModelFit(fits: true, level: FitLevel.moeTieredStreaming.rawValue, requiredBytes: 24 << 30, availableBytes: 24 << 30)))
        _ = LibraryReducer.reduce(&libraryState, .fitFailed("org/unavail", "offline"))
        let library = Store(libraryState, reduce: LibraryReducer.reduce, handle: { _ in .none })

        try renderAndSave(WorkspaceLauncher(model: model, presets: false), spec: VisualSceneSpec(id: VisualSceneID("audit1597.mode1_simple_launcher"), width: 640, height: 480, scale: 2), variant: variant, exportDir: exportDir)
        try renderAndSave(LibraryView(store: library), spec: VisualSceneSpec(id: VisualSceneID("audit1597.mode2_library_badges"), width: 720, height: 480, scale: 2), variant: variant, exportDir: exportDir)

        let distillVM = DistillationRunViewModel(
            spec: DistillationRunsWindowContent.defaultSpec(modelID: "mlx-community/gemma-4-12B-it-qat-4bit"),
            transport: StubDistillationTransport()
        )
        await distillVM.loadConnectors()
        try renderAndSave(DistillationRunPanelView(model: distillVM), spec: VisualSceneSpec(id: VisualSceneID("audit1597.mode2_distill_runs"), width: 760, height: 520, scale: 2), variant: variant, exportDir: exportDir)
        try renderAndSave(CorpusSelectorView(model: CorpusSelectorModel()), spec: VisualSceneSpec(id: VisualSceneID("audit1597.mode2_corpus_selector"), width: 760, height: 640, scale: 2), variant: variant, exportDir: exportDir)

        let obsVM = ProObservabilityViewModel(client: Self.makePopulatedObservabilityClient())
        await obsVM.refreshSnapshot()
        try renderAndSave(ProObservabilityPanelView(viewModel: obsVM), spec: VisualSceneSpec(id: VisualSceneID("audit1597.mode3_pro_observability"), width: 820, height: 640, scale: 2), variant: variant, exportDir: exportDir)

        let endpoint = EngineEndpoint.loopback(port: 8080, token: "fixture")
        let offlineAudit = AuditCenterClient(
            endpoint: endpoint,
            transport: AuditCenterTransport { _ in throw AuditCenterClientError.hostUnavailable }
        )
        try renderAndSave(AuditCenterPanelView(client: offlineAudit), spec: VisualSceneSpec(id: VisualSceneID("audit1597.mode3_pro_audit"), width: 820, height: 640, scale: 2), variant: variant, exportDir: exportDir)
        try renderAndSave(LabsCampaignBoardView(store: LabsCampaignBoardStore(client: nil, initialKind: .chess)), spec: VisualSceneSpec(id: VisualSceneID("audit1597.mode4_labs_board"), width: 860, height: 720, scale: 2), variant: variant, exportDir: exportDir)
    }

    @MainActor
    private func renderAndSave(
        _ view: some View,
        spec: VisualSceneSpec,
        variant: TraitVariant,
        exportDir: URL?
    ) throws {
        let bitmap = try OffscreenSceneRenderer.render(view, spec: spec, variant: variant)
        #expect(bitmap.width == spec.width * spec.scale && bitmap.height == spec.height * spec.scale)
        guard let exportDir else { return }
        try bitmap.png.write(to: exportDir.appending(component: "\(spec.id.rawValue)__\(variant.slug).png"), options: .atomic)
    }
}
