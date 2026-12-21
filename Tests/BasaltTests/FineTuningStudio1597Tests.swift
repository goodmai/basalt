import AppKit
import BasaltApp
import BasaltAppCore
import BasaltCore
import Foundation
import SwiftUI
import Testing

@Suite("Fine-Tuning and Corpus Mixer Studio (#1597)")
struct FineTuningStudio1597Tests {
    @Test("All ten methods and six corpus kinds expose unique IDs and title keys")
    func catalogCompleteness() {
        #expect(FineTuningMethod.allCases.count == 10)
        #expect(Set(FineTuningMethod.allCases.map(\.id)).count == 10)
        #expect(FineTuningMethod.allCases.allSatisfy { !$0.titleKey.isEmpty })
        #expect(!FineTuningMethod.fullSFT.usesAdapter)
        #expect(!FineTuningMethod.btx.usesAdapter)
        #expect(FineTuningMethod.qlora.isQuantizedBase)
        #expect(FineTuningMethod.qdora.isQuantizedBase)
        #expect(FineTuningMethod.qpissa.isQuantizedBase)
        #expect(FineTuningMethod.grpo.isPreferenceOrRL)
        #expect(CorpusSourceKind.allCases.count == 6)
        #expect(Set(CorpusSourceKind.allCases.map(\.id)).count == 6)
        #expect(CorpusSourceKind.leanMathRepo.isFormalMath)
        #expect(CorpusSourceKind.allCases.filter(\.isFormalMath) == [.leanMathRepo])
    }

    @Test("Presets return guardrailed hyperparameters tailored to each method")
    func presetsAndMethodGuardrails() throws {
        for preset in StudioPreset.allCases {
            for method in FineTuningMethod.allCases {
                let hp = preset.hyperparameters(for: method)
                try hp.validate(for: method)
                if method.usesAdapter {
                    #expect(hp.rank > 0 && hp.alpha > 0)
                } else {
                    #expect(hp.rank == 0 && hp.alpha == 0)
                }
            }
        }
        let safe = StudioPreset.safe.hyperparameters(for: .lora)
        let balanced = StudioPreset.balanced.hyperparameters(for: .lora)
        let quality = StudioPreset.quality.hyperparameters(for: .lora)
        #expect(safe.rank < balanced.rank && balanced.rank < quality.rank)
        #expect(safe.steps < balanced.steps && balanced.steps < quality.steps)
        #expect(StudioPreset.balanced.hyperparameters(for: .dpo).learningRate < balanced.learningRate)
    }

    @Test("Removing a source leaves a reusable ID even when a higher suffix is present")
    func reinsertSource() {
        let kind = CorpusSourceKind.localJSONL
        var state = FineTuningStudioState(workspaceMode: .advanced, corpus: CorpusSourceMix(entries: []))
        for _ in 0..<3 {
            let id = state.nextCorpusID(for: kind)
            let entry = CorpusSourceEntry(id: id, kind: kind, locator: "\(id).jsonl", weight: 1)
            _ = FineTuningStudioReducer.reduce(&state, .addCorpusEntry(entry))
        }
        let middle = "\(kind.rawValue)-2"
        _ = FineTuningStudioReducer.reduce(&state, .removeCorpusEntry(id: middle))
        let replacement = state.nextCorpusID(for: kind)
        #expect(replacement == middle)
        let entry = CorpusSourceEntry(id: replacement, kind: kind, locator: "other.jsonl", weight: 1)
        _ = FineTuningStudioReducer.reduce(&state, .addCorpusEntry(entry))
        #expect(Set(state.corpus.entries.map(\.id)).count == 3)
    }

    @Test("Corpus normalization scales arbitrary positive weights to unit sum without overflowing")
    func corpusNormalization() throws {
        let mix = CorpusSourceMix(
            entries: [
                CorpusSourceEntry(id: "a", kind: .localJSONL, locator: "a.jsonl", weight: 2.0),
                CorpusSourceEntry(id: "b", kind: .leanMathRepo, locator: "lean/pkg", weight: 3.0),
                CorpusSourceEntry(id: "c", kind: .pgn, locator: "games.pgn", weight: 5.0),
            ],
            deduplicate: false
        )
        let normalized = try mix.validatedAndNormalized()
        #expect(!normalized.deduplicate)
        let total = normalized.entries.map(\.weight).reduce(0.0, +)
        #expect(abs(total - 1.0) < 1e-9)
        #expect(abs(normalized.entries[0].weight - 0.2) < 1e-9)
        #expect(abs(normalized.entries[1].weight - 0.3) < 1e-9)
        #expect(abs(normalized.entries[2].weight - 0.5) < 1e-9)

        let hugeMix = CorpusSourceMix(entries: [
            CorpusSourceEntry(id: "h1", kind: .parquet, locator: "p1", weight: Double.greatestFiniteMagnitude),
            CorpusSourceEntry(id: "h2", kind: .pdn, locator: "p2", weight: Double.greatestFiniteMagnitude),
        ])
        let hugeNorm = try hugeMix.validatedAndNormalized()
        #expect(abs(hugeNorm.entries[0].weight - 0.5) < 1e-9)
        #expect(abs(hugeNorm.entries[1].weight - 0.5) < 1e-9)
    }

    @Test("Corpus validation rejects empty, zero-sum, negative, NaN, infinite, and blank sources")
    func corpusValidationErrors() {
        #expect(throws: FineTuningValidationError.emptyCorpus) {
            try CorpusSourceMix(entries: []).normalized()
        }
        #expect(throws: FineTuningValidationError.zeroTotalWeight) {
            try CorpusSourceMix(entries: [
                CorpusSourceEntry(id: "z1", kind: .localJSONL, locator: "a.jsonl", weight: 0.0),
                CorpusSourceEntry(id: "z2", kind: .parquet, locator: "b.parquet", weight: 0.0),
            ]).normalized()
        }
        #expect(throws: FineTuningValidationError.invalidWeight(id: "neg", value: -0.2)) {
            try CorpusSourceMix(entries: [
                CorpusSourceEntry(id: "neg", kind: .localJSONL, locator: "a.jsonl", weight: -0.2),
            ]).normalized()
        }
        #expect(throws: FineTuningValidationError.invalidWeight(id: "inf", value: .infinity)) {
            try CorpusSourceMix(entries: [
                CorpusSourceEntry(id: "inf", kind: .hfDataset, locator: "org/ds", weight: .infinity),
            ]).normalized()
        }
        do {
            _ = try CorpusSourceMix(entries: [
                CorpusSourceEntry(id: "nan", kind: .pgn, locator: "g.pgn", weight: .nan),
            ]).normalized()
            Issue.record("Expected invalidWeight for NaN")
        } catch let error {
            #expect(error.errorKey == "studio.finetune.error.invalidWeight")
        }
        #expect(throws: FineTuningValidationError.blankSourceLocator(id: "blank")) {
            try CorpusSourceMix(entries: [
                CorpusSourceEntry(id: "blank", kind: .leanMathRepo, locator: "   ", weight: 1.0),
            ]).validatedAndNormalized()
        }
    }

    @Test("Honest GiB estimator uses binary 1024^3 units and orders methods and presets sensibly")
    func honestGiBAndETAEstimates() throws {
        #expect(FineTuningEstimator.gib(fromBytes: 1_073_741_824) == 1.0)
        #expect(FineTuningEstimator.gib(fromBytes: 1_000_000_000) < 1.0)
        let hw = FineTuningHardwareProfile(availableUMAGiB: 32.0, wiredHeadroomFraction: 0.80, tokensPerSecondBaseline: 1800.0)
        let qloraReq = FineTuningResourceRequest(
            modelParametersBillions: 7.0,
            baseBitsPerWeight: 4.0,
            method: .qlora,
            hyperparameters: StudioPreset.balanced.hyperparameters(for: .qlora),
            hardware: hw,
            deduplicateCorpus: false
        )
        let fullReq = FineTuningResourceRequest(
            modelParametersBillions: 7.0,
            baseBitsPerWeight: 16.0,
            method: .fullSFT,
            hyperparameters: StudioPreset.balanced.hyperparameters(for: .fullSFT),
            hardware: hw,
            deduplicateCorpus: false
        )
        let qloraEst = try FineTuningEstimator.estimate(qloraReq)
        let fullEst = try FineTuningEstimator.estimate(fullReq)
        #expect(qloraEst.formattedTotalGiB.contains("GiB"))
        #expect(!qloraEst.formattedTotalGiB.contains("GB"))
        #expect(qloraEst.formattedUsableGiB.contains("GiB"))
        #expect(!qloraEst.formattedUsableGiB.contains("GB"))
        #expect(qloraEst.fitsInUMA)
        #expect(qloraEst.totalRequiredGiB < fullEst.totalRequiredGiB)
        #expect(fullEst.fitTier == .exceedsUMA)
        #expect(qloraEst.estimatedSeconds < fullEst.estimatedSeconds)

        var dedupReq = qloraReq
        dedupReq.deduplicateCorpus = true
        let dedupEst = try FineTuningEstimator.estimate(dedupReq)
        #expect(dedupEst.estimatedSeconds > qloraEst.estimatedSeconds)

        #expect(throws: FineTuningValidationError.insufficientMemory(requiredGiB: fullEst.totalRequiredGiB, availableGiB: fullEst.usableUMAGiB)) {
            try FineTuningEstimator.buildPlan(modelID: "org/7b", preset: .balanced, request: fullReq, corpus: .defaultMix)
        }
    }

    @Test("Fit tiers distinguish comfortable, tight, and exceedsUMA boundaries")
    func fitTierClassification() throws {
        let hp = StudioPreset.safe.hyperparameters(for: .qlora)
        let baseReq = FineTuningResourceRequest(
            modelParametersBillions: 7.0,
            baseBitsPerWeight: 4.0,
            method: .qlora,
            hyperparameters: hp,
            hardware: FineTuningHardwareProfile(availableUMAGiB: 64.0, wiredHeadroomFraction: 0.80, tokensPerSecondBaseline: 1800.0),
            deduplicateCorpus: true
        )
        let comfortable = try FineTuningEstimator.estimate(baseReq)
        #expect(comfortable.fitTier == .comfortable)

        var tightReq = baseReq
        tightReq.hardware.availableUMAGiB = comfortable.totalRequiredGiB / 0.80 * 1.1
        let tight = try FineTuningEstimator.estimate(tightReq)
        #expect(tight.fitTier == .tight)
        #expect(tight.fitsInUMA)

        var overReq = baseReq
        overReq.hardware.availableUMAGiB = comfortable.totalRequiredGiB * 0.5
        let over = try FineTuningEstimator.estimate(overReq)
        #expect(over.fitTier == .exceedsUMA)
        #expect(!over.fitsInUMA)
    }
}

extension FineTuningStudio1597Tests {
    @Test("Estimator validates model parameters, bits, hardware profile, and hyperparameters")
    func estimatorInputValidation() {
        let validHP = StudioPreset.balanced.hyperparameters(for: .lora)
        let validHW = FineTuningHardwareProfile.defaultProfile
        let badParams = FineTuningResourceRequest(
            modelParametersBillions: 0, baseBitsPerWeight: 4, method: .lora,
            hyperparameters: validHP, hardware: validHW, deduplicateCorpus: true
        )
        #expect(throws: FineTuningValidationError.invalidModelParameters(billions: 0)) {
            try FineTuningEstimator.estimate(badParams)
        }
        let badBits = FineTuningResourceRequest(
            modelParametersBillions: 7, baseBitsPerWeight: 64, method: .lora,
            hyperparameters: validHP, hardware: validHW, deduplicateCorpus: true
        )
        #expect(throws: FineTuningValidationError.invalidBitsPerWeight(bits: 64)) {
            try FineTuningEstimator.estimate(badBits)
        }
        let badHW = FineTuningResourceRequest(
            modelParametersBillions: 7, baseBitsPerWeight: 4, method: .lora,
            hyperparameters: validHP,
            hardware: FineTuningHardwareProfile(availableUMAGiB: 32, wiredHeadroomFraction: 1.5, tokensPerSecondBaseline: 1800),
            deduplicateCorpus: true
        )
        #expect(throws: FineTuningValidationError.invalidHardwareProfile(detail: "headroom fraction must be in (0, 1]")) {
            try FineTuningEstimator.estimate(badHW)
        }
        var badRankHP = validHP
        badRankHP.rank = 16
        #expect(throws: FineTuningValidationError.invalidHyperparameter(field: "rank", detail: "must be 0 for non-adapter method")) {
            try badRankHP.validate(for: .fullSFT)
        }
        var badEvalHP = validHP
        badEvalHP.evalEvery = badEvalHP.steps + 1
        #expect(throws: FineTuningValidationError.invalidHyperparameter(field: "evalEvery", detail: "must be in 1...steps")) {
            try badEvalHP.validate(for: .lora)
        }
        let validReq = FineTuningResourceRequest(
            modelParametersBillions: 7, baseBitsPerWeight: 4, method: .lora,
            hyperparameters: validHP, hardware: validHW, deduplicateCorpus: true
        )
        #expect(throws: FineTuningValidationError.blankModelID) {
            try FineTuningEstimator.buildPlan(modelID: "  ", preset: .balanced, request: validReq, corpus: .defaultMix)
        }
    }

    @Test("Mode gating blocks simple and labs while permitting advanced and pro", arguments: UIExperienceMode.allCases)
    func modeCapabilityGating(_ mode: UIExperienceMode) {
        var state = FineTuningStudioState(workspaceMode: mode)
        let expectedAllowed = mode == .advanced || mode == .pro
        #expect(state.canAccessStudio == expectedAllowed)
        let before = state
        let draftEffects = FineTuningStudioReducer.reduce(&state, .selectMethod(.dpo))
        let submitEffects = FineTuningStudioReducer.reduce(&state, .validateAndSubmit)
        if expectedAllowed {
            #expect(draftEffects.isEmpty)
            #expect(state.method == .dpo)
            #expect(submitEffects.count == 1)
            #expect(state.isSubmitting)
        } else {
            #expect(draftEffects.isEmpty && submitEffects.isEmpty)
            #expect(state == before)
            #expect(!state.canSubmit)
        }
    }
}

extension FineTuningStudio1597Tests {
    @Test("Reducer validates before mutating and manages Lean math repo and job lifecycle")
    func reducerLifecycleAndLeanToggle() throws {
        var state = FineTuningStudioState(workspaceMode: .advanced)
        #expect(!state.corpus.containsLeanMathRepo)
        _ = FineTuningStudioReducer.reduce(&state, .setLeanMathRepoEnabled(true, locator: "lean/mathlib4"))
        #expect(state.corpus.containsLeanMathRepo)
        _ = FineTuningStudioReducer.reduce(&state, .setCorpusWeight(id: "lean-math-1", weight: -1.0))
        #expect(!state.canSubmit)
        #expect(state.validationError == .invalidWeight(id: "lean-math-1", value: -1.0))
        let rejectedEffects = FineTuningStudioReducer.reduce(&state, .validateAndSubmit)
        #expect(rejectedEffects.isEmpty)
        #expect(!state.isSubmitting)

        _ = FineTuningStudioReducer.reduce(&state, .setCorpusWeight(id: "lean-math-1", weight: 0.25))
        _ = FineTuningStudioReducer.reduce(&state, .normalizeCorpus)
        let sum = state.corpus.entries.map(\.weight).reduce(0.0, +)
        #expect(abs(sum - 1.0) < 1e-9)

        _ = FineTuningStudioReducer.reduce(&state, .submissionSucceeded(jobID: "stale-job", generation: 999))
        #expect(state.activeJobID == nil)

        let effects = FineTuningStudioReducer.reduce(&state, .validateAndSubmit)
        guard case .submitPlan(let plan, let modelID, let genA) = try #require(effects.first) else {
            Issue.record("Expected submitPlan effect")
            return
        }
        #expect(modelID == state.modelId)
        #expect(plan.corpus.containsLeanMathRepo)
        #expect(state.isSubmitting)

        _ = FineTuningStudioReducer.reduce(&state, .cancelActiveJob)
        #expect(!state.isSubmitting)
        let resubmitEffects = FineTuningStudioReducer.reduce(&state, .validateAndSubmit)
        guard case .submitPlan(_, _, let genB) = try #require(resubmitEffects.first) else {
            Issue.record("Expected second submitPlan effect")
            return
        }
        #expect(genB != genA)
        _ = FineTuningStudioReducer.reduce(&state, .submissionSucceeded(jobID: "stale-A", generation: genA))
        #expect(state.activeJobID == nil && state.isSubmitting)
        _ = FineTuningStudioReducer.reduce(&state, .submissionSucceeded(jobID: "job-1597", generation: genB))
        #expect(state.activeJobID == "job-1597")
        #expect(!state.isSubmitting)

        let cancelEffects = FineTuningStudioReducer.reduce(&state, .cancelActiveJob)
        #expect(cancelEffects == [.cancelJob("job-1597")])
        #expect(state.activeJobID == nil)

        let switchEffects = FineTuningStudioReducer.reduce(&state, .validateAndSubmit)
        guard case .submitPlan(_, _, let genC) = try #require(switchEffects.first) else {
            Issue.record("Expected third submitPlan effect")
            return
        }
        _ = FineTuningStudioReducer.reduce(&state, .setWorkspaceMode(.simple))
        #expect(state.preparedPlan == nil)
        #expect(!state.canAccessStudio && !state.isSubmitting)
        _ = FineTuningStudioReducer.reduce(&state, .submissionSucceeded(jobID: "stale-C", generation: genC))
        #expect(state.activeJobID == nil)

        _ = FineTuningStudioReducer.reduce(&state, .setWorkspaceMode(.pro))
        _ = FineTuningStudioReducer.reduce(&state, .selectMethod(.fullSFT))
        #expect(state.hyperparameters.rank == 0)
        _ = FineTuningStudioReducer.reduce(&state, .selectPreset(.safe))
        #expect(state.preset == .safe)
        _ = FineTuningStudioReducer.reduce(&state, .setDeduplicate(false))
        #expect(!state.corpus.deduplicate)
        let extra = CorpusSourceEntry(id: "pgn-1", kind: .pgn, locator: "chess.pgn", weight: 0.4)
        _ = FineTuningStudioReducer.reduce(&state, .addCorpusEntry(extra))
        _ = FineTuningStudioReducer.reduce(&state, .setCorpusLocator(id: "pgn-1", locator: "lichess.pgn"))
        #expect(state.corpus.entries.first { $0.id == "pgn-1" }?.locator == "lichess.pgn")
        _ = FineTuningStudioReducer.reduce(&state, .removeCorpusEntry(id: "pgn-1"))
        #expect(!state.corpus.entries.contains { $0.id == "pgn-1" })
        _ = FineTuningStudioReducer.reduce(&state, .setModel(id: "org/small", parametersBillions: 1.5, bitsPerWeight: 4.0))
        _ = FineTuningStudioReducer.reduce(&state, .setAvailableUMAGiB(64.0))
        _ = FineTuningStudioReducer.reduce(&state, .setLeanMathRepoEnabled(false))
        #expect(!state.corpus.containsLeanMathRepo)
        _ = FineTuningStudioReducer.reduce(&state, .selectMethod(.lora))
        let failSubmit = FineTuningStudioReducer.reduce(&state, .validateAndSubmit)
        guard case .submitPlan(_, _, let genFail) = try #require(failSubmit.first) else {
            Issue.record("Expected submitPlan effect before failure")
            return
        }
        _ = FineTuningStudioReducer.reduce(&state, .submissionFailed(errorKey: "studio.finetune.error.server", detail: "network error", generation: genFail))
        #expect(!state.isSubmitting && state.serverError == "network error" && state.serverErrorKey == "studio.finetune.error.server")
        _ = FineTuningStudioReducer.reduce(&state, .resetValidation)
        #expect(state.serverError == nil && state.serverErrorKey == nil)
        var longHP = StudioPreset.quality.hyperparameters(for: .fullSFT)
        longHP.steps = 5000
        let longEst = try FineTuningEstimator.estimate(
            FineTuningResourceRequest(
                modelParametersBillions: 14.0, baseBitsPerWeight: 16.0, method: .fullSFT,
                hyperparameters: longHP, hardware: .defaultProfile, deduplicateCorpus: true
            )
        )
        #expect(longEst.formattedETA.contains("h"))
    }

    @Test("FineTuningStudioView renders in locked, valid, and error states across light and dark appearances")
    @MainActor
    func studioViewRenders() {
        let lockedStore = Store(
            FineTuningStudioState(workspaceMode: .simple),
            reduce: FineTuningStudioReducer.reduce,
            handle: { _ in .none }
        )
        let validStore = Store(
            FineTuningStudioState(workspaceMode: .advanced),
            reduce: FineTuningStudioReducer.reduce,
            handle: { _ in .none }
        )
        validStore.send(.setLeanMathRepoEnabled(true))
        let errorStore = Store(
            FineTuningStudioState(workspaceMode: .pro),
            reduce: FineTuningStudioReducer.reduce,
            handle: { _ in .none }
        )
        errorStore.send(.setCorpusWeight(id: "jsonl-1", weight: -0.5))

        for store in [lockedStore, validStore, errorStore] {
            for scheme in [ColorScheme.light, ColorScheme.dark] {
                let view = FineTuningStudioView(store: store)
                    .environment(\.colorScheme, scheme)
                    .environment(\.glassPolicyOverride, GlassSurfacePolicy(reduceTransparency: true, reduceMotion: true, increaseContrast: true))
                let host = NSHostingView(rootView: view)
                host.frame = NSRect(x: 0, y: 0, width: 760, height: 640)
                host.layoutSubtreeIfNeeded()
                #expect(host.fittingSize.width > 0 && host.fittingSize.height > 0)
            }
        }
    }

    @Test("Production AppModel workspace studio stores fail closed without leaving stuck pending flags")
    @MainActor
    func productionStudioStoreWiringFailsClosed() throws {
        let stores = try AppViewRenderTests.model().studioStores
        stores.syncMode(.pro)
        stores.fineTuning.send(.validateAndSubmit)
        #expect(!stores.fineTuning.state.isSubmitting)
        #expect(!stores.fineTuning.state.canSubmit)
        #expect(stores.fineTuning.state.serverErrorKey == "studio.finetune.error.backendUnavailable")

        stores.composeBuilder.send(.requestColabSync)
        #expect(stores.composeBuilder.state.compileError == "studio.error.backend_unavailable")
        stores.composeBuilder.send(.requestPromoteToSimple(presetID: "p", displayName: "P"))
        #expect(stores.composeBuilder.state.promotedPreset == nil)

        stores.proWorkstation.send(.updateDraft(SurgeryDraft(kind: .weightsDelta, target: "layers.0", scale: 0.2)))
        stores.proWorkstation.send(.applySurgery)
        #expect(!stores.proWorkstation.state.isBusy)
        #expect(stores.proWorkstation.state.ledger.entries.isEmpty)
        #expect(stores.proWorkstation.state.problemKey == "pro.error.backend_unavailable")
    }
}
