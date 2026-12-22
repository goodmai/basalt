import BasaltCore
import Foundation
import Hummingbird
import HummingbirdTesting
import SwiftUI
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltServer

@Suite("Native Simple selection production panels", .serialized, .timeLimit(.minutes(1)))
@MainActor
struct SimpleNativePromotionVisualTests {
    @Test("Completed Labs, compiled Compose, HTTP preview and a failed chat opening",
          arguments: [TraitVariant.lightStandard, .darkStandard, Wave17StudioVisualTests.lightRussian, .darkRussian])
    func scenes(_ variant: TraitVariant) async throws {
        let model = try AppViewRenderTests.model()
        model.studioStores.syncMode(.advanced)
        let store = model.studioStores.composeBuilder
        store.send(.selectTab(.composeBuilder))
        store.send(.setPipelineName("live"))
        store.send(.updateNodeDetails(id: "primary_llm", label: "Answer", modelOrRef: "org/base"))
        let control = SimpleComposeControl(model: model, state: store.state, name: "live", title: "Test")
        let source = try #require(control.candidate)
        let target = try #require(source.preset)
        try render(
            DistillationAndComposeStudioView(store: store, model: model),
            variant, name: "compose", width: 980, height: 1100
        )
        let flow = try await Self.preview(target)
        guard case .preview(let ticket) = flow.phase else {
            Issue.record("The server did not issue a Compose preview")
            return
        }
        try #require(ticket.proposed?.kind == .compose && ticket.proposed?.revision.count == 64)
        try render(
            SimplePromotionPanel(source: source, flow: .constant(flow)),
            variant, name: "proposal", width: 380, height: 850
        )
        try renderLabs(model, variant)
        model.studioStores.syncMode(.simple)
        model.newConversation(mode: .simple)
        await model.simpleOpening.task?.value
        try #require(model.simpleOpening.failure == .offline)
        try render(SimpleChatFeedback(model: model), variant, name: "retry", width: 380, height: 200)
    }

    private func renderLabs(_ model: AppModel, _ variant: TraitVariant) throws {
        model.studioStores.syncMode(.labs)
        let labs = model.studioStores.labs
        for spec in LabsQuestCatalog.quests(in: .grandmastersForge) {
            labs.send(.selectQuest(spec.id))
            labs.send(.updateHypothesisDraft("Hypothesis for \(spec.id)"))
            labs.send(.lockHypothesis)
            labs.send(.completeRun(summary: spec.copy.defaultRunSummary))
            labs.send(.updateTakeawayDraft("Takeaway for \(spec.id)"))
            labs.send(.recordTakeaway)
        }
        try #require(labs.state.graduationReady)
        try render(
            LabsInteractiveView(store: labs, model: model),
            variant, name: "graduation", width: 760, height: 1150
        )
    }

    private nonisolated static func preview(_ target: SimplePromotionTarget) async throws -> SimplePromotion {
        let router = NativeSelectionFixture().router()
        return try await Application(router: router, server: BasaltHTTPServer.http1()).test(.live) { live in
            let port = try #require(live.port)
            let base = try #require(URL(string: "http://localhost:\(port)"))
            let endpoint = EngineEndpoint(base: base, token: "fixture")
            let session = URLSession.isolated
            defer { session.invalidateAndCancel() }
            let client = try #require(SimpleSelectionClient(endpoint, epoch: 1, session: session))
            var flow = SimplePromotion()
            let state = try await flow.execute(using: client)
            flow.receive(state, for: 0, scope: client.scope)
            flow.preview(target)
            let ticket = try await flow.execute(using: client)
            flow.receive(ticket, for: 1, scope: client.scope)
            return flow
        }
    }

    private func render(_ view: some View, _ variant: TraitVariant, name: String, width: Int, height: Int) throws {
        let spec = VisualSceneSpec(id: VisualSceneID("simple.live.\(name)"), width: width, height: height)
        let bitmap = try OffscreenSceneRenderer.render(view, spec: spec, variant: variant)
        try #require(bitmap.width == width * 2 && bitmap.height == height * 2)
        if let directory = Wave17StudioVisualTests.exportDirectory {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try bitmap.png.write(to: directory.appending(component: spec.goldenFilename(for: variant)), options: .atomic)
        }
    }
}

@Suite("Simple promotion panel receipts", .timeLimit(.minutes(1)))
struct SimpleSelectionReceiptTests {
    enum Fault: CaseIterable, Equatable, Sendable {
        case emptyRead, samePreview, reset, noUndo, missingPrevious, repeatedUndo, stalePrevious
    }

    private func response(_ fault: Fault, fixture: NativeSelectionFixture) -> (SimpleSelectionPreview, SimpleSelectionState) {
        let undo = fault == .repeatedUndo || fault == .stalePrevious || fault == .reset
        let proposal = undo || fault == .samePreview ? fixture.base : fixture.next
        let current = undo ? fixture.next : fixture.base
        let ticket = SimpleSelectionPreview(
            version: fault == .noUndo ? "empty" : fixture.snapshot.version, token: UUID().uuidString,
            current: fault == .noUndo ? nil : current, proposed: fault == .reset ? nil : proposal, rollback: undo
        )
        let next = SimpleSelectionState(
            version: fault == .reset || fault == .emptyRead ? "empty" : "ABCDEF00-0000-4000-8000-000000000002",
            current: ticket.proposed, previous: fault == .stalePrevious ? ticket.current : nil,
            canRollback: ![Fault.noUndo, .stalePrevious, .reset].contains(fault)
        )
        return (ticket, next)
    }

    @Test("The native client rejects contradictory state before showing a preview or a save", arguments: Fault.allCases)
    func invalid(_ fault: Fault) async throws {
        let fixture = NativeSelectionFixture()
        let (ticket, next) = response(fault, fixture: fixture)
        let router = Router(context: BasicRequestContext.self)
        router.get("/v1/models/current") { _, _ in
            WebAdminController.textResponse(
                #"{"display_name":"org/base","is_ready":true}"#, contentType: "application/json", cacheControl: "no-store"
            )
        }
        router.get(fixture.path) { _, _ in
            try WebAdminController.jsonResponse(.ok, next, cacheControl: "no-store")
        }
        router.post(fixture.path) { _, _ in
            if fault == .samePreview {
                return try WebAdminController.jsonResponse(.ok, ticket, cacheControl: "no-store")
            }
            return try WebAdminController.jsonResponse(.ok, next, cacheControl: "no-store")
        }
        try await Application(router: router, server: BasaltHTTPServer.http1()).test(.live) { live in
            let port = try #require(live.port)
            let base = try #require(URL(string: "http://localhost:\(port)"))
            let endpoint = EngineEndpoint(base: base, token: "fixture")
            try await URLSession.withIsolated { session in
                let client = try #require(SimpleSelectionClient(endpoint, epoch: 1, session: session))
                if fault == .emptyRead {
                    await #expect(throws: SimpleSelectionProblem.invalid) { _ = try await client.read() }
                } else if fault == .samePreview {
                    await #expect(throws: SimpleSelectionProblem.changed) { _ = try await client.preview(.model, from: fixture.snapshot) }
                } else {
                    await #expect(throws: SimpleSelectionProblem.changed) { _ = try await client.finish(ticket, confirm: true) }
                }
            }
        }
    }
}
