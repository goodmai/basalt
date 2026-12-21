import BasaltApp
import Foundation
import Testing
@testable import BasaltAppCore
@testable import BasaltCore

@Suite("Pro Workstation (#1597 Phase 4)")
struct ProWorkstation1597Tests {
    @Test("SurgeryOverlayLedger validates drafts before mutating state or advancing monotonic IDs")
    func validateBeforeApply() {
        var ledger = SurgeryOverlayLedger()
        let invalidDrafts: [(SurgeryDraft, SurgeryValidationError)] = [
            (SurgeryDraft(kind: .weightsDelta, target: "   ", scale: 1.0), .emptyTarget),
            (SurgeryDraft(kind: .adapterApply, target: "layers.0;rm -rf /", scale: 1.0), .invalidTarget),
            (SurgeryDraft(kind: .steerCommit, target: "layers/../0", scale: 1.0), .invalidTarget),
            (SurgeryDraft(kind: .weightsDelta, target: "model.layers.0", scale: 0), .invalidScale),
            (SurgeryDraft(kind: .weightsDelta, target: "model.layers.0", scale: .nan), .invalidScale),
            (SurgeryDraft(kind: .weightsDelta, target: "model.layers.0", scale: 150), .invalidScale),
            (SurgeryDraft(kind: .weightsDelta, target: "model.layers.0", scale: 0.5, note: String(repeating: "a", count: 241)), .noteTooLong),
        ]
        for (draft, expected) in invalidDrafts {
            #expect(throws: expected) {
                try ledger.apply(draft)
            }
        }
        #expect(ledger.entries.isEmpty)
        #expect(ledger.nextID == 1)
    }

    @Test("SurgeryOverlayLedger enforces monotonic UInt64 IDs and strict LIFO undo")
    func lifoUndoInvariants() throws {
        var ledger = SurgeryOverlayLedger()
        let first = try ledger.apply(SurgeryDraft(kind: .weightsDelta, target: "model.layers.0.q_proj", scale: 0.25))
        let second = try ledger.apply(SurgeryDraft(kind: .adapterApply, target: "model.layers.1.v_proj", scale: 0.5))
        let third = try ledger.apply(SurgeryDraft(kind: .steerCommit, target: "model.layers.2.o_proj", scale: -0.75))
        #expect(first.id == 1)
        #expect(second.id == 2)
        #expect(third.id == 3)

        #expect(throws: SurgeryValidationError.nonTopOverlay(expected: 3, requested: 1)) {
            try ledger.undo(id: first.id)
        }
        #expect(ledger.entries.count == 3)

        #expect(try ledger.undo(id: third.id).id == 3)
        #expect(try ledger.undoTop().id == 2)
        #expect(try ledger.undo(id: first.id).id == 1)
        #expect(ledger.undoneEntries.map(\.id) == [3, 2, 1])

        #expect(throws: SurgeryValidationError.emptyUndoStack) {
            try ledger.undoTop()
        }
    }

    @Test("Failed gate rolls back only on a matching undo acknowledgement")
    func gateCheckRollback() throws {
        var state = ProWorkstationState(mode: .pro)
        state.draft = SurgeryDraft(kind: .weightsDelta, target: "model.layers.4.mlp.down_proj", scale: 0.2)
        let applyEffects = ProWorkstationReducer.reduce(&state, .applySurgery)
        guard case .submitOverlay(let draft1, let gen1) = try #require(applyEffects.first) else {
            Issue.record("Expected submitOverlay effect")
            return
        }
        #expect(state.ledger.entries.isEmpty && state.isBusy && state.statusKey == "pro.status.submitting")
        _ = ProWorkstationReducer.reduce(&state, .overlaySubmitted(draft1, generation: gen1 &+ 9))
        #expect(state.ledger.entries.isEmpty)
        _ = ProWorkstationReducer.reduce(&state, .overlaySubmitted(draft1, generation: gen1))
        let appliedID = try #require(state.ledger.top?.id)
        #expect(state.statusKey == "pro.status.overlay_applied" && !state.isBusy)

        let gateReq = ProWorkstationReducer.reduce(&state, .requestGateCheck(id: appliedID))
        guard case .runGateCheck(_, _, let gateGen) = try #require(gateReq.first) else {
            Issue.record("Expected runGateCheck effect")
            return
        }
        let passEffects = ProWorkstationReducer.reduce(
            &state, .gateCheckCompleted(id: appliedID, maxKL: 0.02, summary: "within ceiling", generation: gateGen)
        )
        #expect(passEffects.isEmpty && state.ledger.top?.gate.status == .passed && state.statusKey == "pro.status.gate_passed")

        state.draft = SurgeryDraft(kind: .steerCommit, target: "model.layers.5.mlp.up_proj", scale: 0.8)
        let apply2 = ProWorkstationReducer.reduce(&state, .applySurgery)
        guard case .submitOverlay(let draft2, let gen2) = try #require(apply2.first) else {
            Issue.record("Expected second submitOverlay effect")
            return
        }
        _ = ProWorkstationReducer.reduce(&state, .overlaySubmitted(draft2, generation: gen2))
        let riskyID = try #require(state.ledger.top?.id)
        let gateReq2 = ProWorkstationReducer.reduce(&state, .requestGateCheck(id: riskyID))
        guard case .runGateCheck(_, _, let gateGen2) = try #require(gateReq2.first) else {
            Issue.record("Expected second runGateCheck effect")
            return
        }
        let failEffects = ProWorkstationReducer.reduce(
            &state, .gateCheckCompleted(id: riskyID, maxKL: 0.25, summary: "kl regression", generation: gateGen2)
        )
        guard case .undoOverlay(let undoID, let undoGen) = try #require(failEffects.first) else {
            Issue.record("Expected undoOverlay rollback effect")
            return
        }
        #expect(undoID == riskyID)
        #expect(state.isBusy && state.problemKey == nil && state.statusDetail == "#\(riskyID)")
        #expect(state.ledger.top?.id == riskyID && state.ledger.top?.gate.status == .failed)
        var failure = state
        _ = ProWorkstationReducer.reduce(&failure, .operationFailed(errorKey: "pro.error.operation_failed", generation: undoGen))
        #expect(!failure.isBusy && failure.problemKey == "pro.error.operation_failed")
        #expect(failure.ledger == state.ledger)
        _ = ProWorkstationReducer.reduce(&state, .overlayUndone(id: riskyID, generation: gateGen2))
        _ = ProWorkstationReducer.reduce(&state, .overlayUndone(id: appliedID, generation: undoGen))
        #expect(state.isBusy && state.ledger.undoneEntries.isEmpty)
        _ = ProWorkstationReducer.reduce(&state, .overlayUndone(id: riskyID, generation: undoGen))
        _ = ProWorkstationReducer.reduce(&state, .overlayUndone(id: riskyID, generation: undoGen))
        #expect(!state.isBusy && state.ledger.undoneEntries.count == 1)
        #expect(state.problemKey == "pro.error.gate_failed_rolled_back")
        #expect(state.ledger.top?.id == appliedID)
        #expect(state.ledger.undoneEntries.last?.id == riskyID)
        #expect(state.ledger.undoneEntries.last?.gate.status == .failed)
    }

    @Test("Compose apply requires matching generation, path, and content")
    func composeApplyAcknowledgement() throws {
        var state = ProWorkstationState(mode: .pro)
        _ = ProWorkstationReducer.reduce(&state, .updateComposeProfilePath("a.yaml"))
        _ = ProWorkstationReducer.reduce(&state, .updateComposeBuffer("version: 3\nname: demo\nmodels: {}\n"))
        let stalePathReq = ProWorkstationReducer.reduce(&state, .applyCompose)
        guard case .applyComposeYAML(let stalePath, let staleContent, let stalePathGen) = try #require(stalePathReq.first) else {
            Issue.record("Expected applyComposeYAML effect for path a.yaml")
            return
        }
        _ = ProWorkstationReducer.reduce(&state, .updateComposeProfilePath("b.yaml"))
        #expect(!state.isBusy && state.statusKey == nil)
        _ = ProWorkstationReducer.reduce(&state, .composeApplied(path: stalePath, content: staleContent, generation: stalePathGen))
        #expect(state.compose.diffSummary.hasChanges && !state.isBusy)

        let staleBufReq = ProWorkstationReducer.reduce(&state, .applyCompose)
        guard case .applyComposeYAML(let bufPath, let bufContent, let bufGen) = try #require(staleBufReq.first) else {
            Issue.record("Expected applyComposeYAML effect before buffer edit")
            return
        }
        _ = ProWorkstationReducer.reduce(&state, .updateComposeBuffer("version: 3\nname: edited\nmodels: {}\n"))
        #expect(!state.isBusy && state.statusKey == nil)
        _ = ProWorkstationReducer.reduce(&state, .composeApplied(path: bufPath, content: bufContent, generation: bufGen))
        #expect(state.compose.diffSummary.hasChanges && !state.isBusy)

        let revReq = ProWorkstationReducer.reduce(&state, .applyCompose)
        guard case .applyComposeYAML(let revPath, let revContent, let revGen) = try #require(revReq.first) else {
            Issue.record("Expected applyComposeYAML effect before revert")
            return
        }
        _ = ProWorkstationReducer.reduce(&state, .revertCompose)
        #expect(!state.isBusy)
        _ = ProWorkstationReducer.reduce(&state, .composeApplied(path: revPath, content: revContent, generation: revGen))
        #expect(!state.isBusy && state.statusKey == "pro.status.compose_reverted")

        _ = ProWorkstationReducer.reduce(&state, .updateComposeBuffer("version: 3\nname: demo\nmodels: {}\n"))
        let composeReq = ProWorkstationReducer.reduce(&state, .applyCompose)
        guard case .applyComposeYAML(let path1, let content, let composeGen) = try #require(composeReq.first) else {
            Issue.record("Expected applyComposeYAML effect")
            return
        }
        #expect(path1 == "b.yaml" && state.compose.diffSummary.hasChanges)
        _ = ProWorkstationReducer.reduce(&state, .operationFailed(errorKey: "pro.error.operation_failed", generation: composeGen))
        #expect(state.compose.diffSummary.hasChanges && state.problemKey == "pro.error.operation_failed" && !state.isBusy)

        let composeRetry = ProWorkstationReducer.reduce(&state, .applyCompose)
        guard case .applyComposeYAML(let path2, _, let composeGen2) = try #require(composeRetry.first) else {
            Issue.record("Expected retried applyComposeYAML effect")
            return
        }
        _ = ProWorkstationReducer.reduce(&state, .composeApplied(path: path2, content: content, generation: composeGen2))
        #expect(!state.compose.diffSummary.hasChanges && state.statusKey == "pro.status.compose_applied")
    }

    @Test("Editing compose profile path does not cancel an active surgery request (#1597 M3)")
    func composePathEditPreservesActiveSurgery() throws {
        var state = ProWorkstationState(mode: .pro)
        state.draft = SurgeryDraft(kind: .weightsDelta, target: "model.layers.0.q_proj", scale: 0.25)
        let fx = ProWorkstationReducer.reduce(&state, .applySurgery)
        guard case .submitOverlay(let draft, let gen) = try #require(fx.first) else {
            Issue.record("Expected submitOverlay effect")
            return
        }
        _ = ProWorkstationReducer.reduce(&state, .updateComposeProfilePath("other.yaml"))
        #expect(state.isBusy && state.activeRequestGeneration == gen)
        _ = ProWorkstationReducer.reduce(&state, .overlaySubmitted(draft, generation: gen))
        #expect(!state.isBusy && state.ledger.entries.count == 1 && state.statusKey == "pro.status.overlay_applied")
    }

    @Test("Gate check rejects non-finite KL scores without mutating overlay status")
    func invalidGateScoreRejected() throws {
        var ledger = SurgeryOverlayLedger()
        let entry = try ledger.apply(SurgeryDraft(kind: .weightsDelta, target: "model.layers.0.k_proj", scale: 0.1))
        #expect(throws: SurgeryValidationError.invalidGateScore) {
            try ledger.recordGateCheck(id: entry.id, maxKL: .infinity, threshold: 0.05, summary: "bad")
        }
        #expect(ledger.top?.gate.status == .pending)
    }
}

extension ProWorkstation1597Tests {
    @Test("RawComposeEditorState flags tabs, unclosed quotes, missing colons, and duplicate top keys")
    func composeDiagnostics() {
        let broken = [
            "version: 1",
            "note: 'unclosed value",
            "bad_line_without_colon",
            "server:",
            "\tport: 8080",
            "version: 2",
            "İndex: ok # don't flag apostrophe",
            "note_escaped: \"he said \\\"hi\\\"\"",
        ].joined(separator: "\n")
        let ide = RawComposeEditorState(buffer: broken)
        let codes = Set(ide.diagnostics.map(\.code))
        #expect(codes.contains("unclosed_quote"))
        #expect(codes.contains("missing_colon"))
        #expect(codes.contains("tab_indent"))
        #expect(codes.contains("duplicate_top_key"))
        #expect(!ide.diagnostics.contains { $0.line == 7 })
        #expect(!ide.diagnostics.contains { $0.line == 8 })
    }

    @Test("Revert is available after order-only and byte-only YAML edits")
    func reorderYAML() {
        let source = "models:\n  - café\n  - tea\n"
        var editor = RawComposeEditorState(buffer: source)
        #expect(!editor.isDirty)
        for edited in ["models:\n  - tea\n  - café\n", "models:\n  - cafe\u{301}\n  - tea\n"] {
            editor.buffer = edited
            #expect(!editor.diffSummary.hasChanges)
            #expect(editor.isDirty)
            editor.revertToApplied()
            #expect(!editor.isDirty)
            #expect(editor.buffer.utf8.elementsEqual(source.utf8))
        }
    }

    @Test("RawComposeEditorState tracks line diffs, gates apply on errors, and escapes CLI/MCP mirrors")
    func composeDiffAndShellEscaping() {
        var ide = RawComposeEditorState(
            buffer: "version: 1\nserver:\n  port: 8080\n",
            profilePath: "/tmp/it's $(id) `uname`;.yaml",
            modelName: "qwen'3"
        )
        ide.buffer = "version: 1\nserver:\n  port: 9090\n  host: 127.0.0.1\n"
        #expect(ide.diffSummary == ComposeLineDiffSummary(added: 2, removed: 1, unchanged: 2))
        let applied = ide.markApplied()
        #expect(applied)
        #expect(ide.diffSummary == ComposeLineDiffSummary(added: 0, removed: 0, unchanged: 4))

        ide.buffer += "\tbad: true\n"
        #expect(ide.hasErrors)
        let invalidApplied = ide.markApplied()
        #expect(!invalidApplied)
        ide.revertToApplied()
        #expect(!ide.hasErrors)

        let cli = ide.cliCommandMirror
        #expect(cli.hasPrefix("Basalt serve --compose "))
        #expect(cli.contains("'/tmp/it'\"'\"'s $(id) `uname`;.yaml'"))
        #expect(cli.contains("--model 'qwen'\"'\"'3'"))

        let mcp = ide.mcpCommandMirror
        #expect(mcp.contains("\"tool\":\"compose_apply\""))
        #expect(mcp.contains("\"model\":\"qwen'3\""))
    }
}

extension ProWorkstation1597Tests {
    @Test("AuditMethodCatalog exposes 60+ unique methods, binds AggregateAudit, and rolls up fail-closed verdicts")
    func auditCatalogAndRollup() throws {
        let all = AuditMethodCatalog.all
        #expect(all.count >= 60)
        #expect(Set(all.map(\.id)).count == all.count)

        let task = BenchmarkTaskSpec(
            adapter: AggregateAudit.adapter,
            params: [
                "method": .string("anomaly"),
                "revision": .string("rev-1597"),
                "budget": .int(10),
                "tp": .int(4),
                "tn": .int(4),
                "fp": .int(1),
                "fn": .int(1),
                "unreviewed": .int(0),
            ]
        )
        let aggregate = try #require(AggregateAudit(task))
        let merged = AuditCenterSummary.applying([aggregate], to: all, verdicts: ["anomaly": .passed])
        let anomaly = try #require(merged.first { $0.id == "anomaly" })
        #expect(anomaly.verdict == .passed)
        #expect(anomaly.revision == "rev-1597")
        #expect(anomaly.metric != nil)

        let fullSummary = AuditCenterSummary(records: merged)
        #expect(fullSummary.overallVerdict == .warn)

        let corePassed = AuditCenterSummary(
            records: merged, filter: AuditCenterFilter(category: .core, query: "anomaly")
        )
        #expect(corePassed.totalCount == 1)
        #expect(corePassed.overallVerdict == .passed)

        let criticalOnly = AuditCenterSummary(
            records: all, filter: AuditCenterFilter(minimumSeverity: .critical)
        )
        #expect(criticalOnly.totalCount > 0)
        #expect(criticalOnly.records.allSatisfy { $0.severity == .critical })
        #expect(criticalOnly.overallVerdict == .unrun)

        let failedRecords = [
            AuditMethodRecord(id: "harmbench", category: .reviewed, severity: .warning, verdict: .failed),
            AuditMethodRecord(id: "anomaly", category: .core, severity: .warning, verdict: .passed),
        ]
        #expect(AuditCenterSummary(records: failedRecords).overallVerdict == .failed)
    }

    @Test("ProWorkstationReducer strictly gates all sections and mutations to Pro mode", arguments: [
        UIExperienceMode.simple,
        UIExperienceMode.advanced,
        UIExperienceMode.labs,
    ])
    func strictProOnlyGating(_ mode: UIExperienceMode) {
        var state = ProWorkstationState(mode: mode)
        let baselineLedger = state.ledger
        let baselineBuffer = state.compose.buffer
        #expect(!state.canAccessWorkstation)

        let actions: [ProWorkstationAction] = [
            .selectSection(.rawCompose),
            .updateDraft(SurgeryDraft(kind: .weightsDelta, target: "model.layers.0", scale: 0.5)),
            .applySurgery,
            .updateComposeBuffer("version: 2\n"),
            .applyCompose,
            .setAuditVerdict(methodID: "anomaly", verdict: .passed),
        ]
        for action in actions {
            let effects = ProWorkstationReducer.reduce(&state, action)
            #expect(effects.isEmpty)
            #expect(state.problemKey == "pro.error.mode_required")
        }
        #expect(state.ledger == baselineLedger)
        #expect(state.compose.buffer == baselineBuffer)
        #expect(state.selectedSection == .weightSurgery)
        #expect(state.auditRecords.first { $0.id == "anomaly" }?.verdict == .unrun)
    }

    @Test("Store drives ProWorkstationReducer.handler acks and constructs ProWorkstationView on MainActor")
    @MainActor
    func storeAndViewConstruction() async {
        let client = ProWorkstationClient(
            submitOverlay: { _ in },
            runGateCheck: { _, _ in (0.01, "ok") },
            undoOverlay: { _ in },
            applyComposeYAML: { _, _ in }
        )
        let store = Store<ProWorkstationState, ProWorkstationAction, ProWorkstationEffect>(
            ProWorkstationState(mode: .pro),
            reduce: ProWorkstationReducer.reduce,
            handle: ProWorkstationReducer.handler(client: client)
        )
        store.send(.updateDraft(SurgeryDraft(kind: .adapterApply, target: "model.layers.0.q_proj", scale: 0.3)))
        store.send(.applySurgery)
        await store.settle()
        store.send(.selectSection(.auditCenter))
        #expect(store.state.ledger.entries.count == 1)
        #expect(store.state.selectedSection == .auditCenter)
        let view = ProWorkstationView(store: store)
        _ = view.body
    }
}
