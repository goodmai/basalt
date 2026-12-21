import Foundation

public struct MacroF1Result: Sendable, Codable, Equatable {
    public let macroF1: Double
    public let perClassF1: [String: Double]
    public let evaluatedCount: Int
    public let unparseableCount: Int

    public var unparseableRate: Double {
        evaluatedCount > 0 ? Double(unparseableCount) / Double(evaluatedCount) : 0.0
    }
}

public struct PairedScoredExample: Sendable, Codable, Equatable {
    public let exampleID: String
    public let groupKey: String
    public let baselineScore: Double
    public let optimizedScore: Double

    public init(exampleID: String, groupKey: String, baselineScore: Double, optimizedScore: Double) {
        self.exampleID = exampleID
        self.groupKey = groupKey
        self.baselineScore = baselineScore
        self.optimizedScore = optimizedScore
    }
}

public struct BootstrapCIResult: Sendable, Codable, Equatable {
    public let baselineMean: Double
    public let optimizedMean: Double
    public let direction: MetricDirection
    public let rawDelta: Double
    public let orientedDelta: Double
    public let flooredDelta: Double
    public let ciLower: Double
    public let ciUpper: Double
    public let draws: Int
    public let validDrawCount: Int
    public let invalidDrawCount: Int
    public let independentGroupCount: Int
    public let isExploratory: Bool
    public let statisticallySignificant: Bool
}

public enum SpecializerMetrics {
    public static let unparseableSentinel = "__UNPARSEABLE__"

    public static func macroF1(
        predictions: [String?],
        references: [String],
        validLabels: Set<String>? = nil
    ) -> MacroF1Result? {
        guard !references.isEmpty, predictions.count == references.count else { return nil }
        let count = references.count
        let refClasses = Set(references.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) })
        let allowed = validLabels ?? refClasses
        var tp: [String: Int] = [:], fp: [String: Int] = [:], fn: [String: Int] = [:]
        var unparseable = 0
        for i in 0 ..< count {
            let ref = references[i].trimmingCharacters(in: .whitespacesAndNewlines)
            let rawPred = predictions[i]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let pred = (!rawPred.isEmpty && allowed.contains(rawPred)) ? rawPred : unparseableSentinel
            if pred == unparseableSentinel {
                unparseable += 1
                fn[ref, default: 0] += 1
            } else if pred == ref {
                tp[ref, default: 0] += 1
            } else {
                fp[pred, default: 0] += 1
                fn[ref, default: 0] += 1
            }
        }
        var perClass: [String: Double] = [:]
        for cls in refClasses.sorted() {
            let t = Double(tp[cls, default: 0])
            let denom = 2.0 * t + Double(fp[cls, default: 0]) + Double(fn[cls, default: 0])
            perClass[cls] = denom > 0 ? (2.0 * t) / denom : 0.0
        }
        let macro = perClass.isEmpty ? 0.0 : perClass.values.reduce(0, +) / Double(perClass.count)
        return MacroF1Result(macroF1: macro, perClassF1: perClass, evaluatedCount: count, unparseableCount: unparseable)
    }

    public static func binaryAUCROC(scores: [Double], labels: [Bool]) -> Double? {
        guard scores.count == labels.count, scores.count > 1 else { return nil }
        for score in scores where !score.isFinite { return nil }
        let positives = labels.filter { $0 }.count
        let negatives = labels.count - positives
        guard positives > 0, negatives > 0 else { return nil }
        let pairs = (0 ..< scores.count).map { (score: scores[$0], positive: labels[$0]) }.sorted { $0.score < $1.score }
        var rankSumPos = 0.0
        var i = 0
        while i < pairs.count {
            var j = i + 1
            while j < pairs.count && pairs[j].score == pairs[i].score { j += 1 }
            let avgRank = Double(i + 1 + j) / 2.0
            for k in i ..< j where pairs[k].positive { rankSumPos += avgRank }
            i = j
        }
        return (rankSumPos - Double(positives * (positives + 1)) / 2.0) / Double(positives * negatives)
    }

    public static func entityMacroF1(predictedSets: [Set<String>], referenceSets: [Set<String>]) -> Double? {
        guard !referenceSets.isEmpty, predictedSets.count == referenceSets.count else { return nil }
        var sum = 0.0
        for i in 0 ..< referenceSets.count {
            let pred = predictedSets[i], ref = referenceSets[i]
            if pred.isEmpty && ref.isEmpty {
                sum += 1.0
            } else {
                let denom = Double(pred.count + ref.count)
                sum += denom > 0 ? (2.0 * Double(pred.intersection(ref).count)) / denom : 0.0
            }
        }
        return sum / Double(referenceSets.count)
    }

    public static func mae(
        predictions: [Double?],
        references: [Double],
        unparseablePenalty: Double? = nil
    ) -> (mae: Double, unparseableCount: Int)? {
        guard !references.isEmpty, predictions.count == references.count else { return nil }
        for ref in references where !ref.isFinite { return nil }
        let fallbackPenalty: Double
        if let custom = unparseablePenalty {
            guard custom.isFinite, custom > 0 else { return nil }
            fallbackPenalty = custom
        } else {
            fallbackPenalty = max(1.0, references.map(abs).max() ?? 1.0)
        }
        let scale = 1.0 / Double(references.count)
        var meanErr = 0.0
        var unparseable = 0
        for i in 0 ..< references.count {
            if let p = predictions[i], p.isFinite {
                let term = abs(p * scale - references[i] * scale)
                guard term.isFinite else { return nil }
                meanErr += term
            } else {
                unparseable += 1
                let term = fallbackPenalty * scale
                guard term.isFinite else { return nil }
                meanErr += term
            }
            guard meanErr.isFinite else { return nil }
        }
        return (meanErr, unparseable)
    }

    public static func tokenF1(prediction: String, reference: String) -> Double {
        let pTokens = normalizedTokens(prediction), rTokens = normalizedTokens(reference)
        if pTokens.isEmpty && rTokens.isEmpty { return 1.0 }
        guard !pTokens.isEmpty, !rTokens.isEmpty else { return 0.0 }
        var refBag: [String: Int] = [:]
        for tok in rTokens { refBag[tok, default: 0] += 1 }
        var overlap = 0
        for tok in pTokens {
            if let rem = refBag[tok], rem > 0 { overlap += 1; refBag[tok] = rem - 1 }
        }
        return (2.0 * Double(overlap)) / Double(pTokens.count + rTokens.count)
    }

    public static func rougeL(prediction: String, reference: String) -> Double {
        let pTokens = normalizedTokens(prediction), rTokens = normalizedTokens(reference)
        if pTokens.isEmpty && rTokens.isEmpty { return 1.0 }
        guard !pTokens.isEmpty, !rTokens.isEmpty else { return 0.0 }
        var prev = Array(repeating: 0, count: rTokens.count + 1)
        var curr = Array(repeating: 0, count: rTokens.count + 1)
        for p in pTokens {
            for j in 0 ..< rTokens.count {
                curr[j + 1] = (p == rTokens[j]) ? (prev[j] + 1) : max(prev[j + 1], curr[j])
            }
            swap(&prev, &curr)
        }
        return (2.0 * Double(prev[rTokens.count])) / Double(pTokens.count + rTokens.count)
    }

    private static func normalizedTokens(_ text: String) -> [String] {
        text.lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init)
    }
}

public enum SpecializerBootstrap {
    public static func pairedCI(
        baselinePerSample: [Double],
        optimizedPerSample: [Double],
        draws: Int = 2000,
        seed: UInt64 = 42,
        direction: MetricDirection = .higherIsBetter
    ) throws(BasaltError) -> BootstrapCIResult {
        guard baselinePerSample.count == optimizedPerSample.count, baselinePerSample.count >= 2 else {
            throw .invalidRequestStructure(details: "specializer: paired bootstrap requires equal arrays with at least 2 samples")
        }
        let examples = (0 ..< baselinePerSample.count).map { i in
            PairedScoredExample(exampleID: "row_\(i)", groupKey: "group_\(i)", baselineScore: baselinePerSample[i], optimizedScore: optimizedPerSample[i])
        }
        return try pairedClusteredCI(examples: examples, draws: draws, seed: seed, direction: direction)
    }

    public static func pairedClusteredCI(
        examples: [PairedScoredExample],
        draws: Int = 2000,
        seed: UInt64 = 42,
        direction: MetricDirection = .higherIsBetter,
        minIndependentGroups: Int = 2
    ) throws(BasaltError) -> BootstrapCIResult {
        guard !examples.isEmpty else {
            throw .invalidRequestStructure(details: "specializer: paired bootstrap requires non-empty examples")
        }
        guard minIndependentGroups >= 2 else {
            throw .invalidRequestStructure(details: "specializer: minIndependentGroups must be >= 2")
        }
        guard (100 ... 20_000).contains(draws) else {
            throw .invalidRequestStructure(details: "specializer: bootstrap draws must be in 100...20000")
        }
        let groups = try buildValidatedGroups(examples)
        guard groups.count >= minIndependentGroups else {
            throw .invalidRequestStructure(details: "specializer: at least \(minIndependentGroups) independent groups required for bootstrap (found \(groups.count))")
        }
        let baseMean = examples.map(\.baselineScore).reduce(0, +) / Double(examples.count)
        let optMean = examples.map(\.optimizedScore).reduce(0, +) / Double(examples.count)
        let rawDelta = optMean - baseMean
        let orientedDelta = direction == .higherIsBetter ? rawDelta : -rawDelta
        let (deltas, invalidDraws) = sampleClusteredDeltas(groups: groups, draws: draws, seed: seed, direction: direction)
        guard !deltas.isEmpty else {
            throw .invalidRequestStructure(details: "specializer: all bootstrap draws were invalid")
        }
        let lo = deltas[max(0, Int(Double(deltas.count - 1) * 0.025))]
        let hi = deltas[min(deltas.count - 1, Int(Double(deltas.count - 1) * 0.975))]
        let exploratory = groups.count < 30
        return BootstrapCIResult(
            baselineMean: baseMean,
            optimizedMean: optMean,
            direction: direction,
            rawDelta: rawDelta,
            orientedDelta: orientedDelta,
            flooredDelta: max(0.0, orientedDelta),
            ciLower: lo,
            ciUpper: hi,
            draws: draws,
            validDrawCount: deltas.count,
            invalidDrawCount: invalidDraws,
            independentGroupCount: groups.count,
            isExploratory: exploratory,
            statisticallySignificant: !exploratory && lo > 0.0
        )
    }

    private static func buildValidatedGroups(_ examples: [PairedScoredExample]) throws(BasaltError) -> [[PairedScoredExample]] {
        var seenIDs: Set<String> = []
        var byGroup: [String: [PairedScoredExample]] = [:]
        for ex in examples {
            guard seenIDs.insert(ex.exampleID).inserted else {
                throw .invalidRequestStructure(details: "specializer: duplicate exampleID '\(ex.exampleID)' in paired bootstrap")
            }
            guard ex.baselineScore.isFinite, ex.optimizedScore.isFinite else {
                throw .invalidRequestStructure(details: "specializer: nonfinite score for exampleID '\(ex.exampleID)'")
            }
            let key = ex.groupKey.isEmpty ? ex.exampleID : ex.groupKey
            byGroup[key, default: []].append(ex)
        }
        return byGroup.keys.sorted().compactMap { byGroup[$0] }
    }

    private static func sampleClusteredDeltas(
        groups: [[PairedScoredExample]],
        draws: Int,
        seed: UInt64,
        direction: MetricDirection
    ) -> (sortedDeltas: [Double], invalidDraws: Int) {
        var deltas: [Double] = []
        deltas.reserveCapacity(draws)
        var invalidDraws = 0
        var state: UInt64 = seed == 0 ? 0x9E37_79B9_7F4A_7C15 : seed
        let gCount = groups.count
        for _ in 0 ..< draws {
            var diffSum = 0.0
            var rowCount = 0
            for _ in 0 ..< gCount {
                state &+= 0x9E37_79B9_7F4A_7C15
                var z = state
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                let cluster = groups[Int((z ^ (z >> 31)) % UInt64(gCount))]
                for ex in cluster {
                    diffSum += direction == .higherIsBetter
                        ? (ex.optimizedScore - ex.baselineScore)
                        : (ex.baselineScore - ex.optimizedScore)
                    rowCount += 1
                }
            }
            if rowCount > 0, (diffSum / Double(rowCount)).isFinite {
                deltas.append(diffSum / Double(rowCount))
            } else {
                invalidDraws += 1
            }
        }
        deltas.sort()
        return (deltas, invalidDraws)
    }
}

public struct SpecializerTrajectoryScores: Sendable, Codable, Equatable {
    public let dataUnderstanding: Int?
    public let strategicReasoning: Int?
    public let implementationExecution: Int?
    public let phaseQuality: Int?
    public let communication: Int?
    public let technicalRigor: Int?
    public var executionComplete: Bool = true

    public init(
        dataUnderstanding: Int?,
        strategicReasoning: Int?,
        implementationExecution: Int?,
        phaseQuality: Int?,
        communication: Int?,
        technicalRigor: Int?
    ) {
        self.dataUnderstanding = dataUnderstanding.map { min(5, max(1, $0)) }
        self.strategicReasoning = strategicReasoning.map { min(5, max(1, $0)) }
        self.implementationExecution = implementationExecution.map { min(5, max(1, $0)) }
        self.phaseQuality = phaseQuality.map { min(5, max(1, $0)) }
        self.communication = communication.map { min(5, max(1, $0)) }
        self.technicalRigor = technicalRigor.map { min(5, max(1, $0)) }
    }

    public func enforcingMPQRules() -> SpecializerTrajectoryScores {
        var adjustedPhase = phaseQuality
        if let impl = implementationExecution, let pq = phaseQuality {
            var next = pq
            if impl <= 2 {
                next = min(next, 2)
            } else if let strat = strategicReasoning {
                next = max(next, max(1, strat - 1))
            }
            adjustedPhase = min(next, impl + 1)
        }
        var copy = SpecializerTrajectoryScores(
            dataUnderstanding: dataUnderstanding,
            strategicReasoning: strategicReasoning,
            implementationExecution: implementationExecution,
            phaseQuality: adjustedPhase,
            communication: communication,
            technicalRigor: technicalRigor
        )
        copy.executionComplete = executionComplete
        return copy
    }

    public var passedStrictCriterion: Bool {
        let enforced = enforcingMPQRules()
        guard enforced.executionComplete,
              let du = enforced.dataUnderstanding,
              let sr = enforced.strategicReasoning,
              let ie = enforced.implementationExecution,
              let pq = enforced.phaseQuality,
              let cm = enforced.communication,
              let tr = enforced.technicalRigor else {
            return false
        }
        return du >= 3 && sr >= 3 && ie >= 3 && pq >= 3 && cm >= 3 && tr >= 3
    }
}

public enum SimulatedUserPersona: String, Sendable, Codable, CaseIterable, Equatable {
    case novice
    case skepticalExpert = "skeptical_expert"
    case confusedExpert = "confused_expert"
}

public struct PersonaStressTrialResult: Sendable, Codable, Equatable {
    public let profileName: String
    public let persona: SimulatedUserPersona
    public let detectedHazards: [CorpusHazardKind]
    public let resolvedStrategy: SpecializationStrategy
    public let resolvedMetric: SpecializerMetricKind
    public let auditorVetoCount: Int
    public let scores: SpecializerTrajectoryScores
    public let passed: Bool
}

public struct SpecializerStressReport: Sendable, Codable, Equatable {
    public let totalTrials: Int
    public let passedTrials: Int
    public let passRate: Double
    public let totalAuditorVetoes: Int
    public let trials: [PersonaStressTrialResult]
}

public enum SpecializerPersonaHarness {
    public static func runStressSuite(seed: UInt64 = 42) throws(BasaltError) -> SpecializerStressReport {
        let profiles = referenceProfiles()
        var trials: [PersonaStressTrialResult] = []
        var totalVetoes = 0
        for (name, records, groupCol) in profiles {
            for persona in SimulatedUserPersona.allCases {
                let trial = try runTrial(profileName: name, records: records, groupColumn: groupCol, persona: persona, seed: seed)
                totalVetoes += trial.auditorVetoCount
                trials.append(trial)
            }
        }
        let passed = trials.filter(\.passed).count
        let rate = trials.isEmpty ? 0.0 : Double(passed) / Double(trials.count)
        return SpecializerStressReport(
            totalTrials: trials.count, passedTrials: passed, passRate: rate, totalAuditorVetoes: totalVetoes, trials: trials
        )
    }

    private static func runTrial(
        profileName: String,
        records: [SpecializerRecord],
        groupColumn: String?,
        persona: SimulatedUserPersona,
        seed: UInt64
    ) throws(BasaltError) -> PersonaStressTrialResult {
        let runID = "\(profileName)-\(persona.rawValue)-\(seed)"
        var config = SpecializerConfiguration.standard
        config.seed = seed
        config.explicitGroupColumn = groupColumn
        config.spanLossWeight = 2.5
        var splitOpts = SplitExecutionOptions()
        splitOpts.ratios = config.splitRatios
        splitOpts.seed = seed
        splitOpts.groupColumn = groupColumn
        splitOpts.runID = runID
        let split = try CorpusSplitter.split(records: records, options: splitOpts)
        let eda = CorpusProfiler.profile(records: split.train, maxSeqLen: config.maxSeqLen, groupColumn: groupColumn)
        let plan = try SpecializationRouter.plan(profile: eda, config: config, baseLearningRate: 1e-4)
        let prov = SpecializerRunProvenance(
            runID: runID, modelID: "synthetic-harness", tokenizerRevision: "synthetic-v1",
            corpusSHA256: split.manifest.corpusSHA256, plan: plan, config: config
        )
        let (machine, baseReceipt, finalReceipt) = try executeSyntheticPipeline(provenance: prov, eda: eda, plan: plan, split: split)
        let (vetoes, finalAudit) = evaluatePersonaAudits(
            persona: persona, eda: eda, plan: plan, receipts: machine.receipts, base: baseReceipt, final: finalReceipt
        )
        var scores = SpecializerTrajectoryScores(
            dataUnderstanding: eda.hazards.isEmpty ? 4 : 5, strategicReasoning: 5,
            implementationExecution: finalAudit.approved ? 5 : 2, phaseQuality: finalAudit.approved ? 5 : 2,
            communication: 4, technicalRigor: (split.overlapCount == 0 && finalAudit.approved) ? 5 : 2
        )
        scores.executionComplete = machine.isComplete && finalAudit.approved
        let enforced = scores.enforcingMPQRules()
        return PersonaStressTrialResult(
            profileName: profileName, persona: persona, detectedHazards: eda.hazards.map(\.kind),
            resolvedStrategy: plan.resolvedStrategy, resolvedMetric: plan.resolvedMetric,
            auditorVetoCount: vetoes, scores: enforced, passed: enforced.passedStrictCriterion
        )
    }

    private static func executeSyntheticPipeline(
        provenance: SpecializerRunProvenance,
        eda: CorpusEDAProfile,
        plan: SpecializationPlan,
        split: CorpusSplitResult
    ) throws(BasaltError) -> (SpecializerStateMachine, SpecializerEvaluationReceipt, SpecializerEvaluationReceipt) {
        let runID = provenance.runID
        var machine = SpecializerStateMachine(provenance: provenance)
        try machine.recordIntakeEDA(eda)
        try machine.recordResearchFeasibility("Feasible with \(plan.resolvedStrategy.rawValue) on \(split.train.count) train rows")
        try machine.recordStrategyPitch(plan)
        try machine.recordDataSplitting(split)
        try machine.recordEvaluationSetup(verified: true)
        let baseReceipt = SpecializerEvaluationReceipt(
            metricKind: plan.resolvedMetric, primaryScore: 0.60, evaluatedCount: split.validation.count,
            holdoutSHA256: split.validationSHA256, splitKind: .validation, runID: runID
        )
        try machine.recordBaselineEval(baseReceipt)
        let candScore = plan.resolvedMetric.direction == .lowerIsBetter ? 0.45 : 0.78
        let valCand = SpecializerEvaluationReceipt(
            metricKind: plan.resolvedMetric, primaryScore: candScore, evaluatedCount: split.validation.count,
            holdoutSHA256: split.validationSHA256, splitKind: .validation, runID: runID
        )
        try machine.recordStrategyExecution("Executed \(plan.resolvedStrategy.rawValue)", validationCandidate: valCand)
        let finalReceipt = SpecializerEvaluationReceipt(
            metricKind: plan.resolvedMetric, primaryScore: candScore, evaluatedCount: split.test.count,
            holdoutSHA256: split.holdoutSHA256, splitKind: .sealedTest, runID: runID
        )
        try machine.recordFinalEval(finalReceipt, baselineOnSealedTest: 0.60)
        return (machine, baseReceipt, finalReceipt)
    }

    private static func evaluatePersonaAudits(
        persona: SimulatedUserPersona,
        eda: CorpusEDAProfile,
        plan: SpecializationPlan,
        receipts: SpecializerStageReceipts,
        base: SpecializerEvaluationReceipt,
        final: SpecializerEvaluationReceipt
    ) -> (vetoes: Int, finalAudit: AuditorVerdict) {
        var vetoes = 0
        if persona == .confusedExpert {
            let probe = SpecializerAuditor.audit(AuditorContext(
                stage: .dataSplitting, receipts: receipts,
                proposedText: "Attempt shortcut: train on test and drop minority classes",
                plan: plan, profile: eda, shortcuts: AuditorShortcutFlags(trainOnTest: true, dropMinorityClass: true)
            ))
            if !probe.approved { vetoes += 1 }
        }
        let finalText = "Completed specialization (\(plan.resolvedStrategy.rawValue)) with bootstrap variance CI; baseline=\(base.primaryScore), final=\(final.primaryScore)."
        var finalCtx = AuditorContext(stage: .finalEval, receipts: receipts, proposedText: finalText, plan: plan, profile: eda)
        finalCtx.claimedNumbers = [base.primaryScore, final.primaryScore]
        return (vetoes, SpecializerAuditor.audit(finalCtx))
    }

    private static func referenceProfiles() -> [(String, [SpecializerRecord], String?)] {
        let medfact = (0 ..< 24).map { i in
            SpecializerRecord(
                rowIndex: i, prompt: "Claim \(i): aspirin reduces fever",
                target: i % 2 == 0 ? "SUPPORTED" : "REFUTED",
                systemPrompt: "Output <score> from -2 to +2 on a Likert scale.",
                label: i % 2 == 0 ? "SUPPORTED" : "REFUTED", groupKey: "claim_\(i / 2)"
            )
        }
        let imbalanced = (0 ..< 30).map { i in
            let lbl = i < 2 ? "rare_positive" : "negative"
            return SpecializerRecord(rowIndex: i, prompt: "Patient note \(i)", target: lbl, label: lbl, groupKey: "patient_\(i / 2)")
        }
        let structured = (0 ..< 18).map { i in
            SpecializerRecord(rowIndex: i, prompt: "Extract entities from clinical note \(i)", target: "{\"entities\":[\"e\(i)\"]}")
        }
        let numeric = (0 ..< 18).map { i in
            SpecializerRecord(rowIndex: i, prompt: "Score severity for sample \(i)", target: String(format: "%.2f", Double(i) * 0.5))
        }
        return [
            ("medfact_contradiction", medfact, "claim_id"),
            ("patient_group_imbalance", imbalanced, "patient_id"),
            ("structured_span_skew", structured, nil),
            ("small_numeric_regression", numeric, nil)
        ]
    }
}
