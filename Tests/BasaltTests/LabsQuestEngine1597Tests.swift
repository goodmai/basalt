@testable import BasaltApp
import BasaltAppCore
import BasaltCore
import Foundation
import Testing

@Suite("Labs interactive quest engine (#1597 Phase 5)")
struct LabsQuestEngine1597Tests {
    @Test("Catalog defines three campaigns with valid acyclic prerequisite DAG")
    func catalogStructureAndDAG() {
        #expect(LabsCampaignID.allCases == [.grandmastersForge, .compressionAlchemy, .surgeonAndShield])
        #expect(LabsQuestCatalog.quests(in: .grandmastersForge).count == 6)
        #expect(LabsQuestCatalog.quests(in: .compressionAlchemy).count == 3)
        #expect(LabsQuestCatalog.quests(in: .surgeonAndShield).count == 3)
        let ids = LabsQuestCatalog.allQuests.map(\.id)
        #expect(Set(ids).count == ids.count)
        for spec in LabsQuestCatalog.allQuests {
            for prereq in spec.prerequisites {
                #expect(LabsQuestCatalog.quest(id: prereq) != nil)
                #expect(prereq != spec.id)
            }
        }
    }

    @Test("Only Grandmaster's Forge starts unlocked and completing it unlocks both follow-up campaigns")
    func campaignUnlockProgression() throws {
        var engine = LabsQuestEngineCore()
        #expect(engine.isCampaignUnlocked(.grandmastersForge))
        #expect(!engine.isCampaignUnlocked(.compressionAlchemy))
        #expect(!engine.isCampaignUnlocked(.surgeonAndShield))
        #expect(throws: LabsQuestError.campaignLocked(.compressionAlchemy)) {
            try engine.selectCampaign(.compressionAlchemy)
        }
        #expect(throws: LabsQuestError.campaignLocked(.surgeonAndShield)) {
            try engine.lockHypothesis("check", for: "ss-xray-head")
        }
        try completeGrandmastersForge(&engine)
        #expect(engine.isCampaignUnlocked(.compressionAlchemy))
        #expect(engine.isCampaignUnlocked(.surgeonAndShield))
        try engine.selectCampaign(.compressionAlchemy)
        #expect(engine.activeCampaign == .compressionAlchemy)
    }

    @Test("Prerequisites block out-of-order quests and report every missing dependency")
    func prerequisiteEnforcement() {
        var engine = LabsQuestEngineCore()
        #expect(throws: LabsQuestError.prerequisiteNotMet(questID: "gf-train-chess", missing: ["gf-baseline"])) {
            try engine.lockHypothesis("chess improves", for: "gf-train-chess")
        }
        let missingForge = engine.missingPrerequisites(for: "gf-adapter-forge")
        #expect(missingForge == ["gf-train-chess", "gf-train-draughts"])
        #expect(engine.phase(for: "gf-adapter-forge") == .locked)
        #expect(engine.totalXP == 0)
    }

    @Test("Hypothesis must be locked before run and takeaway completes quest exactly once")
    func hypothesisRunTakeawayGating() throws {
        var engine = LabsQuestEngineCore()
        #expect(throws: LabsQuestError.emptyInput(field: "hypothesis")) {
            try engine.lockHypothesis("   \n ", for: "gf-baseline")
        }
        #expect(throws: LabsQuestError.invalidPhase(questID: "gf-baseline", expected: .run, actual: .hypothesis)) {
            try engine.recordRun(summary: "early", for: "gf-baseline")
        }
        #expect(throws: LabsQuestError.invalidPhase(questID: "gf-baseline", expected: .takeaway, actual: .hypothesis)) {
            try engine.recordTakeaway("early", for: "gf-baseline")
        }
        try engine.lockHypothesis("Baseline separates chess and draughts", for: "gf-baseline")
        #expect(engine.phase(for: "gf-baseline") == .run)
        try engine.recordRun(summary: "Seed 0 scored", for: "gf-baseline")
        #expect(engine.phase(for: "gf-baseline") == .takeaway)
        try engine.recordTakeaway("Clear baseline gap recorded", for: "gf-baseline")
        #expect(engine.phase(for: "gf-baseline") == .completed)
        #expect(engine.totalXP == 100)
        #expect(throws: LabsQuestError.invalidPhase(questID: "gf-baseline", expected: .takeaway, actual: .completed)) {
            try engine.recordTakeaway("duplicate", for: "gf-baseline")
        }
        #expect(engine.totalXP == 100)
    }

    @Test("Rollback restores exact state, locks campaigns again, and rejects missing snapshots without mutation")
    func rollbackInvariance() throws {
        var engine = LabsQuestEngineCore()
        try completeQuest(&engine, id: "gf-baseline")
        let saved = engine.createSnapshot(id: "after-baseline", label: "After baseline")
        try completeGrandmastersForge(&engine)
        try engine.selectCampaign(.surgeonAndShield)
        #expect(engine.totalXP == 1200)
        #expect(engine.earnedBadges.contains(.grandmasterForged))
        let beforeFailedRollback = engine
        #expect(throws: LabsQuestError.snapshotNotFound("missing")) {
            try engine.rollback(to: "missing")
        }
        #expect(engine == beforeFailedRollback)
        try engine.rollback(to: saved.id)
        #expect(engine.totalXP == saved.totalXP)
        #expect(engine.earnedBadges == saved.earnedBadges)
        #expect(engine.progressByQuest == saved.progressByQuest)
        #expect(engine.completedQuestIDs == saved.completedQuestIDs)
        #expect(engine.activeCampaign == .grandmastersForge)
        #expect(!engine.isCampaignUnlocked(.surgeonAndShield))
    }

    @Test("XP math saturates safely on UInt64 overflow and awards campaign plus polymath badges")
    func xpOverflowAndBadgeMath() throws {
        #expect(LabsQuestEngineCore.saturatingAddXP(UInt64.max - 10, 50) == UInt64.max)
        let maxed = LabsQuestEngineCore(totalXP: UInt64.max)
        #expect(maxed.level == (UInt64.max / 250) + 1)
        var engine = LabsQuestEngineCore()
        try completeGrandmastersForge(&engine)
        #expect(engine.totalXP == 1200)
        #expect(engine.earnedBadges == [.grandmasterForged])
        for spec in LabsQuestCatalog.quests(in: .compressionAlchemy) {
            try completeQuest(&engine, id: spec.id)
        }
        #expect(engine.totalXP == 1840)
        #expect(engine.earnedBadges == [.grandmasterForged, .compressionAlchemist])
        for spec in LabsQuestCatalog.quests(in: .surgeonAndShield) {
            try completeQuest(&engine, id: spec.id)
        }
        #expect(engine.totalXP == 2480)
        #expect(engine.earnedBadges == Set(LabsBadge.allCases))
    }

    @Test("Graduation payload requires full campaign completion and reducer enforces .labs capability gate")
    func graduationPayloadAndReducerGate() throws {
        var state = LabsQuestState(mode: .simple)
        let blockedEffects = LabsQuestReducer.reduce(&state, .updateHypothesisDraft("x"))
        #expect(blockedEffects.isEmpty)
        #expect(state.problemKey == "labs.error.modeLocked")
        #expect(state.hypothesisDraft.isEmpty)

        _ = LabsQuestReducer.reduce(&state, .setMode(.labs))
        #expect(state.problemKey == nil)
        #expect(state.engine.graduationPayload(for: .grandmastersForge) == nil)
        _ = LabsQuestReducer.reduce(&state, .requestGraduation)
        #expect(state.problemKey == "labs.error.graduationLocked")

        for spec in LabsQuestCatalog.quests(in: .grandmastersForge) {
            _ = LabsQuestReducer.reduce(&state, .selectQuest(spec.id))
            _ = LabsQuestReducer.reduce(&state, .updateHypothesisDraft("Hypothesis for \(spec.id)"))
            _ = LabsQuestReducer.reduce(&state, .lockHypothesis)
            _ = LabsQuestReducer.reduce(&state, .completeRun(summary: spec.copy.defaultRunSummary))
            _ = LabsQuestReducer.reduce(&state, .updateTakeawayDraft("Takeaway for \(spec.id)"))
            _ = LabsQuestReducer.reduce(&state, .recordTakeaway)
        }

        let payload = try #require(state.engine.graduationPayload(for: .grandmastersForge))
        #expect(payload.presetID == "labs-grandmastersForge-macaq-4bit")
        #expect(payload.targetModeRawValue == "simple")
        #expect(payload.quantizationTag == "macaq-4bit")
        #expect(payload.artifactTags.count == 6)
        #expect(payload.totalXP == 1200)

        let effects = LabsQuestReducer.reduce(&state, .requestGraduation)
        #expect(effects == [.graduateToSimple(payload)])
        #expect(state.mode == .labs && state.graduatedPayload == nil)
        _ = LabsQuestReducer.reduce(&state, .graduationFailed(errorKey: "labs.error.graduationFailed"))
        #expect(state.mode == .labs && state.problemKey == "labs.error.graduationFailed")
        let ackEffects = LabsQuestReducer.reduce(&state, .graduationSucceeded(payload))
        #expect(ackEffects == [.notifyModeSwitch(.simple)])
        #expect(state.mode == .simple)
        #expect(state.graduatedPayload == payload)
        _ = LabsQuestReducer.reduce(&state, .setMode(.labs))
        #expect(state.graduatedPayload == nil)
        let repeatEffects = LabsQuestReducer.reduce(&state, .requestGraduation)
        #expect(repeatEffects == [.graduateToSimple(payload)])
        let repeated = LabsQuestReducer.reduce(&state, .graduationSucceeded(payload))
        #expect(repeated == [.notifyModeSwitch(.simple)])
        #expect(state.graduatedPayload == payload)
        #expect(LabsQuestCatalog.allQuests.allSatisfy { $0.copy.defaultRunSummary.hasPrefix("labs.quest.") })
    }

    @Test("Engine state and graduation payload round-trip through JSON coding")
    func codableRoundTrip() throws {
        var engine = LabsQuestEngineCore()
        try completeGrandmastersForge(&engine)
        let payload = try #require(engine.graduationPayload(for: .grandmastersForge))
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        let decodedEngine = try decoder.decode(LabsQuestEngineCore.self, from: encoder.encode(engine))
        let decodedPayload = try decoder.decode(LabsGraduationPayload.self, from: encoder.encode(payload))
        #expect(decodedEngine == engine)
        #expect(decodedPayload == payload)
    }

    @Test("Routing samples reject unsafe decoded probabilities and handle every integer slot")
    @MainActor
    func routingBounds() throws {
        let sample = LabsRoutingSample(id: "edge", token: "x", expertLabelKey: "labs.expert.chess", expertSlot: .min, weight: .nan)
        #expect(sample.weight == 0)
        let bytes = try JSONEncoder().encode(sample)
        let restored = try JSONDecoder().decode(LabsRoutingSample.self, from: bytes)
        #expect(restored == sample)
        let size = AppViewRenderTests.render(LabsRoutingRibbonView(samples: [restored]))
        #expect(size.width > 0 && size.height > 0)
        let corrupt = Data(#"{"id":"bad","token":"x","expertLabelKey":"x","expertSlot":0,"weight":1e300}"#.utf8)
        #expect(throws: DecodingError.self) { try JSONDecoder().decode(LabsRoutingSample.self, from: corrupt) }
    }

    @Test("Interactive Labs view renders Campaign 1 stepper and routing ribbon")
    @MainActor
    func rendersInteractiveView() {
        let store = LabsQuestStore(
            LabsQuestState(mode: .labs),
            reduce: LabsQuestReducer.reduce,
            handle: LabsQuestReducer.localHandler()
        )
        let size = AppViewRenderTests.render(LabsInteractiveView(store: store))
        #expect(size.width > 0 && size.height > 0)
    }
}

extension LabsQuestEngine1597Tests {
    private func completeQuest(_ engine: inout LabsQuestEngineCore, id: String) throws {
        if engine.phase(for: id) == .completed { return }
        try engine.lockHypothesis("Hypothesis \(id)", for: id)
        try engine.recordRun(summary: "Run \(id)", for: id)
        try engine.recordTakeaway("Takeaway \(id)", for: id)
    }

    private func completeGrandmastersForge(_ engine: inout LabsQuestEngineCore) throws {
        for spec in LabsQuestCatalog.quests(in: .grandmastersForge) {
            try completeQuest(&engine, id: spec.id)
        }
    }
}
