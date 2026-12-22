import BasaltCore
import Foundation
import Testing
@testable import BasaltAppCore

extension LocalStudioFixture {
    func preview(
        session: String? = nil, revision: String? = nil, count: Int = 1,
        validation: Int = 0, histogram: [Int]? = nil
    ) -> StudioInspection {
        StudioInspection(
            recipe: inspection.recipe, sessionID: session ?? start.sessionID, fingerprint: inspection.fingerprint,
            tokenizerRevision: revision ?? inspection.tokenizerRevision,
            counts: StudioCorpusCounts(
                accepted: count, malformed: 0, duplicates: 0, filtered: 0, trainCount: count, validationCount: validation
            ),
            histogram: histogram ?? [count, 0, 0, 0]
        )
    }

    func inspectionState(_ preview: StudioInspection) -> LocalStudioState {
        var state = LocalStudioState(mode: .advanced)
        state.dispatch(.bind(scope))
        state.dispatch(.intent(.inspect))
        state.reply(.inspected(preview))
        return state
    }
}

@Suite("Native Studio admits the same identifiers, weights and inspection metadata as the local engine")
struct LocalStudioAdmissionTests {
    @Test("Training-only corpora can be inspected and checked but cannot start without validation", arguments: [1, 8])
    func noValidation(count: Int) throws {
        let fixture = try LocalStudioFixture()
        let preview = fixture.preview(count: count)
        var state = fixture.inspectionState(preview)
        #expect(state.stage == .review(preview))
        state.dispatch(.intent(.validate))
        state.reply(.validated(preview.recipe.corpus))
        #expect(state.stage == .ready(preview))
        #expect(!preview.hasTrainingSplit)
        let effects = state.dispatch(.intent(.start(generation: state.generation, id: fixture.id)))
        #expect(effects.isEmpty && state.stage == .ready(preview))
    }

    @Test("Raw and prefixed tokenizer digests are shown, but unsafe revisions and inconsistent totals are refused")
    func metadata() throws {
        let fixture = try LocalStudioFixture()
        let recipe = fixture.start.recipe
        let sha = String(repeating: "abc0", count: 16)
        for value in [sha, "sha256:" + sha, "v1.beta-1_2"] {
            #expect(fixture.preview(revision: value).matches(recipe))
        }
        let requested = try #require(LocalStudioDraft().recipe(modelID: "local"))
        let tagged = try #require(LocalStudioDraft().recipe(modelID: "qwen3:4b"))
        let preview = StudioInspection(
            recipe: tagged, sessionID: fixture.start.sessionID, fingerprint: "sha256:v4", tokenizerRevision: "v1.2",
            counts: StudioCorpusCounts(accepted: 2, malformed: 0, duplicates: 0, filtered: 0, trainCount: 1, validationCount: 1),
            histogram: [2, 0, 0, 0]
        )
        #expect(preview.matches(requested))
        let marker = String(repeating: "a", count: 32)
        for value in ["", "/tmp/file", "../file", "bad:sk-" + marker, "hf_" + marker, "a\nb", "sha256:", sha + sha + sha + sha] {
            #expect(!fixture.preview(revision: value).matches(recipe))
        }
        for invalid in [
            fixture.preview(session: fixture.start.sessionID.lowercased()), fixture.preview(count: 0),
            fixture.preview(count: .max), fixture.preview(validation: -1), fixture.preview(validation: 2),
            fixture.preview(histogram: [0, 1, 0, 1]), fixture.preview(histogram: [1]), fixture.preview(histogram: [.max, 0, 0, 0])
        ] {
            #expect(!invalid.matches(recipe))
        }
    }

    @Test("Focus-loss writes preserve each preflight stage, and genuine edits cancel the old generation")
    func unchanged() throws {
        let fixture = try LocalStudioFixture()
        var state = LocalStudioState(mode: .advanced)
        state.dispatch(.bind(fixture.scope))
        state.dispatch(.intent(.inspect))
        let inspecting = state
        state.reply(.inspected(fixture.inspection))
        let review = state
        state.dispatch(.intent(.validate))
        let validating = state
        state.reply(.validated(fixture.start.recipe.corpus))
        for original in [inspecting, review, validating, state] {
            var copy = original
            let effects = copy.dispatch(.edit(original.draft))
            #expect(effects.isEmpty && copy.stage == original.stage && copy.generation == original.generation)
            var changed = original.draft
            changed.filename = "changed.jsonl"
            let cancellations = copy.dispatch(.edit(changed))
            #expect(copy.stage == .editing && cancellations.count == 1 && copy.generation != original.generation)
            copy.dispatch(.response(original.generation, .inspected(fixture.inspection)))
            #expect(copy.stage == .editing)
        }
    }

    @Test("No retry, edit or workspace switch bypasses a server-session limit")
    func exhausted() throws {
        let fixture = try LocalStudioFixture()
        var state = fixture.prepared()
        state.dispatch(.intent(.start(generation: state.generation, id: fixture.id)))
        state.reply(.failure(.unavailable))
        state.dispatch(.intent(.retry(generation: state.generation)))
        state.reply(.failure(.exhausted))
        let generation = state.generation
        var edited = state.draft
        edited.steps += 1
        let actions: [LocalStudioAction] = [
            .intent(.retry(generation: generation)), .reset, .mode(.simple), .mode(.pro),
            .bind(fixture.scope), .model("org/new"), .edit(edited), .intent(.inspect),
            .intent(.start(generation: generation, id: UUID()))
        ]
        for action in actions {
            let effects = state.dispatch(action)
            #expect(effects.isEmpty && state.stage == .exhausted && state.problem == .exhausted)
        }
        let previous = fixture.scope
        state.dispatch(.bind(LocalStudioScope(base: previous.base, epoch: previous.epoch + 1, account: previous.account)))
        #expect(state.stage == .editing && state.problem == nil)
        state.dispatch(.intent(.inspect))
        guard case .inspecting = state.stage else {
            Issue.record("A new engine epoch must re-enable inspection")
            return
        }
    }

    @Test("Native and server filename rules reject case-only aliases and reserved characters")
    func filenames() throws {
        var draft = LocalStudioDraft()
        draft.includeLean = true
        for invalid in ["Train.jsonl", ".hidden.jsonl", "a\u{7F}.jsonl", "à.jsonl", String(repeating: "a", count: 250) + ".jsonl"] {
            draft.leanFilename = invalid
            #expect(draft.recipe(modelID: "local") == nil)
        }
        draft.leanFilename = "lean-2.0_train.jsonl"
        let recipe = try #require(draft.recipe(modelID: "local"))
        #expect(recipe.corpus.entries.allSatisfy { StudioCorpus.safeName($0.locator) })
    }

    @Test("Rounding at sixteen ulps is tolerated, but a different mix or a different source is rejected")
    func normalization() throws {
        let entries = [0.1, 0.2, 0.3, 0.4].enumerated().map { index, weight in
            CorpusSourceEntry(id: "s\(index)", kind: .localJSONL, locator: "s\(index).jsonl", weight: weight)
        }
        let original = CorpusSourceMix(entries: entries)
        let normalized = try original.validatedAndNormalized()
        #expect(LocalStudioDraft.matches(normalized, original))
        var changed = original
        changed.entries[0].weight += 16 * Double.ulpOfOne
        changed.entries[1].weight -= 16 * Double.ulpOfOne
        #expect(LocalStudioDraft.matches(changed, original))
        changed.entries[0].weight += Double.ulpOfOne
        changed.entries[1].weight -= Double.ulpOfOne
        #expect(!LocalStudioDraft.matches(changed, original))
        changed = original
        changed.entries[0].id = "s1"
        #expect(!LocalStudioDraft.valid(changed))
        changed = original
        changed.entries[0].weight += 32 * Double.ulpOfOne
        #expect(!LocalStudioDraft.valid(changed))
    }
}
