import Foundation
import Testing
@testable import BasaltCore

@Suite("Specializer profiling, transitive splitting, FFD isolation, routing, and sealed-test state machine")
struct SpecializerCoreTests {
    @Test("SplitRatios and SpecializerConfiguration reject invalid bounds and Int overflow")
    func configurationValidationBounds() throws {
        let parsed = try SplitRatios.parse("70,15,15")
        #expect(parsed.trainPercent == 70 && parsed.validationPercent == 15 && parsed.testPercent == 15)
        #expect(throws: BasaltError.self) { _ = try SplitRatios.parse("80,10,5") }
        #expect(throws: BasaltError.self) { _ = try SplitRatios(trainPercent: Int.max, validationPercent: 1, testPercent: 1).validate() }
        var badSeq = SpecializerConfiguration.standard
        badSeq.maxSeqLen = 8
        #expect(throws: BasaltError.self) { _ = try badSeq.validated() }
        var badDraws = SpecializerConfiguration.standard
        badDraws.bootstrapDraws = 50
        #expect(throws: BasaltError.self) { _ = try badDraws.validated() }
        let ok = try SpecializerConfiguration.standard.validated()
        #expect(ok.bootstrapDraws == 2000)
    }

    @Test("CorpusProfiler detects MedFact contradiction, duplicates, corrupted targets, NA quirk, and refuses symlinks")
    func profilerHazardsAndSymlinkRefusal() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("spec-eda-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let lines = [
            #"{"id":"e1","patient_id":"p1","system_prompt":"Output <score> from -2 to +2","prompt":"q1","completion":"SUPPORTED","label":"SUPPORTED"}"#,
            #"{"id":"e2","patient_id":"p1","system_prompt":"Output <score> from -2 to +2","prompt":"q1","completion":"SUPPORTED","label":"SUPPORTED"}"#,
            #"{"id":"e3","patient_id":"p2","prompt":"q2","completion":"REFUTED","label":"REFUTED"}"#,
            #"{"id":"e4","patient_id":"p3","prompt":"q3","completion":"Unanswerable"}"#,
            #"{"id":"e5","patient_id":"p4","prompt":"q4","completion":"NA.","label":"NA."}"#,
            #"{"id":"e6","patient_id":"p5","prompt":"q5","completion":"NA.","label":"NA."}"#,
            #"{"id":"e7","patient_id":"p6","prompt":"q6","completion":"NA.","label":"NA."}"#
        ]
        let fileURL = dir.appendingPathComponent("corpus.jsonl")
        try PosixIO.writeAtomic(data: Data((lines.joined(separator: "\n") + "\n").utf8), to: fileURL, mode: 0o600)
        let (records, groupCol) = try CorpusProfiler.loadJSONL(at: fileURL)
        #expect(groupCol == "patient_id" && records.first?.exampleID == "e1")
        let eda = CorpusProfiler.profile(records: records, maxSeqLen: 16, groupColumn: groupCol)
        #expect(eda.corruptedTargetRows == 1 && eda.exactDuplicateRows == 1 && eda.promptTargetContradiction && eda.literalNullQuirk == "NA.")
        let linkURL = dir.appendingPathComponent("link.jsonl")
        try FileManager.default.createSymbolicLink(at: linkURL, withDestinationURL: fileURL)
        #expect(throws: BasaltError.self) { _ = try CorpusProfiler.loadJSONL(at: linkURL) }
    }

    @Test("CorpusSplitter resolves transitive A-B-C chains BEFORE dedup and refuses silent external holdout repartitioning")
    func transitiveGroupingBeforeDedupAndHoldoutPolicy() throws {
        var r0 = SpecializerRecord(rowIndex: 0, prompt: "Shared text X", target: "pos", label: "pos", groupKey: "ent_A")
        r0.preassignedSplit = "train"
        var r1 = SpecializerRecord(rowIndex: 1, prompt: "Shared text X", target: "pos", label: "pos", groupKey: "ent_B")
        r1.preassignedSplit = "test"
        var r2 = SpecializerRecord(rowIndex: 2, prompt: "Unique text Y", target: "pos", label: "pos", groupKey: "ent_B")
        r2.preassignedSplit = "train"
        var records = [r0, r1, r2]
        for i in 3 ..< 15 {
            var r = SpecializerRecord(rowIndex: i, prompt: "Unique \(i)", target: i % 2 == 0 ? "pos" : "neg", label: i % 2 == 0 ? "pos" : "neg", groupKey: "ent_\(i)")
            r.preassignedSplit = i < 12 ? "train" : "test"
            records.append(r)
        }
        var preserveOpts = SplitExecutionOptions()
        preserveOpts.externalHoldoutPolicy = .preserveImmutable
        preserveOpts.groupColumn = "patient_id"
        #expect(throws: BasaltError.self) { _ = try CorpusSplitter.split(records: records, options: preserveOpts) }

        var explicitOpts = SplitExecutionOptions()
        explicitOpts.externalHoldoutPolicy = .explicitResplitWithProvenance
        explicitOpts.groupColumn = "patient_id"
        let resplit = try CorpusSplitter.split(records: records, options: explicitOpts)
        #expect(resplit.overrodePreassignedSplits && resplit.overlapCount == 0)
        #expect(resplit.componentIDByExampleID["row_0"] == resplit.componentIDByExampleID["row_2"])

        var mixedNil = records
        for i in mixedNil.indices { mixedNil[i].preassignedSplit = i >= 12 ? "test" : nil }
        mixedNil[0].groupKey = mixedNil[12].groupKey
        #expect(throws: BasaltError.self) { _ = try CorpusSplitter.split(records: mixedNil, options: preserveOpts) }

        var cleanExt = (0 ..< 12).map { i in
            var r = SpecializerRecord(rowIndex: i, prompt: "clean \(i)", target: "A", label: "A", groupKey: "cg_\(i)")
            r.preassignedSplit = i >= 10 ? "test" : "train"
            return r
        }
        var extLengths: [String: Int] = Dictionary(uniqueKeysWithValues: cleanExt.map { ($0.exampleID, 64) })
        extLengths["row_11"] = 4096
        preserveOpts.maxSeqLen = 512
        #expect(throws: BasaltError.self) { _ = try CorpusSplitter.split(records: cleanExt, options: preserveOpts, tokenLengthsByID: extLengths) }
        cleanExt.removeAll()
    }

    @Test("CorpusSplitter rejects duplicate IDs, missing token lengths, missing explicit group keys, and excludes overlength before freeze")
    func admissionOverlengthAndMissingKeyGuards() throws {
        let records = (0 ..< 12).map { i in
            SpecializerRecord(rowIndex: i, prompt: "unique \(i)", target: i % 2 == 0 ? "A" : "B", label: i % 2 == 0 ? "A" : "B", groupKey: "g\(i)")
        }
        var missingKey = records
        missingKey[0].groupKey = nil
        var grpOpts = SplitExecutionOptions()
        grpOpts.groupColumn = "patient_id"
        #expect(throws: BasaltError.self) { _ = try CorpusSplitter.split(records: missingKey, options: grpOpts) }

        var badLengths: [String: Int] = Dictionary(uniqueKeysWithValues: records.map { ($0.exampleID, 64) })
        badLengths["row_0"] = 0
        #expect(throws: BasaltError.self) { _ = try CorpusSplitter.split(records: records, options: grpOpts, tokenLengthsByID: badLengths) }

        badLengths["row_0"] = 64
        badLengths["row_5"] = 4096
        grpOpts.maxSeqLen = 512
        let split = try CorpusSplitter.split(records: records, options: grpOpts, tokenLengthsByID: badLengths)
        #expect(split.manifest.excludedOverlengthIDs == ["row_5"] && !split.manifest.admittedTrainIDs.contains("row_5"))
    }

    @Test("FFDSequencePacker isolates packed segments, rejects under-capacity masks, and preserves requested vs effective LR")
    func ffdPackingIsolationAndBounds() throws {
        let binA = try #require(try FFDSequencePacker.pack(tokenLengths: [4, 3], capacity: 8).first)
        let binB = try #require(try FFDSequencePacker.pack(tokenLengths: [4, 2], capacity: 8).first)
        #expect(try binA.positionIDs(capacity: 8) == [0, 1, 2, 3, 0, 1, 2, 0])
        #expect(throws: BasaltError.self) { _ = try binA.positionIDs(capacity: -1) }
        let maskA = try binA.blockDiagonalCausalMask(capacity: 8)
        let maskB = try binB.blockDiagonalCausalMask(capacity: 8)
        for row in 0 ..< 4 {
            #expect(maskA[row] == maskB[row] && maskA[row][4 ..< 8].allSatisfy { !$0 })
        }
        #expect(try binA.shiftedLossMask(capacity: 8) == [true, true, true, false, true, true, false])
        #expect(throws: BasaltError.self) { _ = try binA.blockDiagonalCausalMask(capacity: 5000) }
        let twoThrees = try #require(try FFDSequencePacker.pack(tokenLengths: [3, 3], capacity: 6).first)
        #expect(throws: BasaltError.self) { _ = try twoThrees.positionIDs(capacity: 4) }
        #expect(throws: BasaltError.self) { _ = try twoThrees.blockDiagonalCausalMask(capacity: 4) }
        #expect(throws: BasaltError.self) { _ = try twoThrees.shiftedLossMask(capacity: 4) }
        #expect(throws: BasaltError.self) { _ = try twoThrees.weightedLossDenominator(capacity: 4) }
        let pos6 = try twoThrees.positionIDs(capacity: 6)
        let mask6 = try twoThrees.blockDiagonalCausalMask(capacity: 6)
        let loss6 = try twoThrees.shiftedLossMask(capacity: 6)
        #expect(pos6 == [0, 1, 2, 0, 1, 2] && loss6 == [true, true, false, true, true])
        #expect(try twoThrees.weightedLossDenominator(capacity: 6) == 4 && !mask6[3][2] && mask6[5][3])
        #expect(throws: BasaltError.self) { _ = try FFDSequencePacker.pack(tokenLengths: [9], capacity: 8) }
        #expect(throws: BasaltError.self) { _ = try FFDSequencePacker.pack(tokenLengths: [Int.max], capacity: Int.max) }
        let badOverlap = Data(#"{"segments":[{"itemIndex":0,"startOffset":0,"length":4},{"itemIndex":1,"startOffset":2,"length":3}],"totalTokens":7}"#.utf8)
        #expect(throws: Error.self) { _ = try JSONDecoder().decode(FFDPackBin.self, from: badOverlap) }
        let badNeg = Data(#"{"segments":[{"itemIndex":0,"startOffset":-1,"length":2}],"totalTokens":2}"#.utf8)
        #expect(throws: Error.self) { _ = try JSONDecoder().decode(FFDPackBin.self, from: badNeg) }
        #expect(FFDSequencePacker.effectivePackedLearningRate(5e-6, floor: 1e-5, applyFloor: true) == 1e-5)
        #expect(FFDSequencePacker.effectivePackedLearningRate(5e-6, floor: 1e-5, applyFloor: false) == 5e-6)
    }

    @Test("FFDPackSegment and FFDPackBin validate direct initializers, reject gaps/overlaps/overflow, and throw cleanly on 4097 dense mask")
    func ffdDirectInitAndOverDenseCapacityGuards() throws {
        let bin4097 = try #require(try FFDSequencePacker.pack(tokenLengths: [4097], capacity: 4097).first)
        #expect(throws: BasaltError.self) { _ = try bin4097.blockDiagonalCausalMask(capacity: 4097) }
        #expect(try bin4097.positionIDs(capacity: 4097).count == 4097)
        #expect(try bin4097.shiftedLossMask(capacity: 4097).count == 4096)

        #expect(throws: BasaltError.self) { _ = try FFDPackSegment(itemIndex: 0, startOffset: Int.max, length: 1) }
        #expect(throws: BasaltError.self) { _ = try FFDPackSegment(itemIndex: 0, startOffset: -1, length: 2) }
        #expect(throws: BasaltError.self) { _ = try FFDPackSegment(itemIndex: -1, startOffset: 0, length: 2) }
        let s0 = try FFDPackSegment(itemIndex: 0, startOffset: 0, length: 3)
        let sGap = try FFDPackSegment(itemIndex: 1, startOffset: 4, length: 2)
        let sOverlap = try FFDPackSegment(itemIndex: 1, startOffset: 2, length: 2)
        let sOk = try FFDPackSegment(itemIndex: 1, startOffset: 3, length: 2)
        #expect(throws: BasaltError.self) { _ = try FFDPackBin(segments: [s0, sGap], totalTokens: 5) }
        #expect(throws: BasaltError.self) { _ = try FFDPackBin(segments: [s0, sOverlap], totalTokens: 5) }
        #expect(throws: BasaltError.self) { _ = try FFDPackBin(segments: [s0, sOk], totalTokens: 4) }
        let valid = try FFDPackBin(segments: [s0, sOk], totalTokens: 5)
        #expect(valid.requiredCapacity == 5)
    }
}

@Suite("Specializer plan provenance binding, signed comparison direction, and validation-locked sealed test")
struct SpecializerProvenanceAndStateTests {
    @Test("SpecializerComparisonResult preserves signed failures across lowerIsBetter and higherIsBetter metrics")
    func comparisonDirectionAndNaNRefusal() throws {
        let maeWorse = try SpecializerComparisonResult.evaluate(baseline: 2.0, candidate: 5.0, direction: .lowerIsBetter)
        #expect(maeWorse.rawDelta == 3.0 && maeWorse.orientedDelta == -3.0 && maeWorse.retainedBaseline)
        let maeBetter = try SpecializerComparisonResult.evaluate(baseline: 5.0, candidate: 2.0, direction: .lowerIsBetter)
        #expect(maeBetter.orientedDelta == 3.0 && maeBetter.selectedCandidate)
        let f1Worse = try SpecializerComparisonResult.evaluate(baseline: 0.8, candidate: 0.6, direction: .higherIsBetter)
        #expect(abs(f1Worse.orientedDelta - (-0.2)) < 1e-9 && f1Worse.retainedBaseline)
        #expect(throws: BasaltError.self) { _ = try SpecializerComparisonResult.evaluate(baseline: .nan, candidate: 0.5, direction: .higherIsBetter) }
    }

    @Test("StateMachine binds immutable plan identity across LR, metric, and systemPromptOverride")
    func planIdentityDriftRejected() throws {
        let records = (0 ..< 20).map { i in
            SpecializerRecord(rowIndex: i, prompt: "p\(i)", target: i % 2 == 0 ? "A" : "B", label: i % 2 == 0 ? "A" : "B")
        }
        var opts = SplitExecutionOptions()
        opts.runID = "run-plan-bind"
        let split = try CorpusSplitter.split(records: records, options: opts)
        let trainEDA = CorpusProfiler.profile(records: split.train, maxSeqLen: 512)
        var cfg = SpecializerConfiguration.standard
        cfg.metric = .nll
        cfg.strategy = .sft
        let plan = try SpecializationRouter.plan(profile: trainEDA, config: cfg, baseLearningRate: 5e-6)
        let prov = SpecializerRunProvenance(
            runID: "run-plan-bind", modelID: "m", tokenizerRevision: "tok-1",
            corpusSHA256: split.manifest.corpusSHA256, plan: plan, config: cfg
        )
        var machine = SpecializerStateMachine(provenance: prov)
        try machine.recordIntakeEDA(trainEDA)
        try machine.recordResearchFeasibility("Feasible")
        let mismatchedLR = try SpecializationRouter.plan(profile: trainEDA, config: cfg, baseLearningRate: 1e-3)
        #expect(throws: BasaltError.self) { try machine.recordStrategyPitch(mismatchedLR) }
        var diffMetricCfg = cfg
        diffMetricCfg.metric = .macroF1
        let diffMetricPlan = try SpecializationRouter.plan(profile: trainEDA, config: diffMetricCfg, baseLearningRate: 5e-6)
        #expect(throws: BasaltError.self) { try machine.recordStrategyPitch(diffMetricPlan) }
        let diffPromptPlan = SpecializationPlan(
            requestedStrategy: plan.requestedStrategy, resolvedStrategy: plan.resolvedStrategy,
            resolvedMetric: plan.resolvedMetric, metricDirection: plan.metricDirection,
            useClassWeightedLoss: plan.useClassWeightedLoss, classWeights: plan.classWeights,
            requestedSpanLossWeight: plan.requestedSpanLossWeight, spanLossWeight: plan.spanLossWeight,
            requestedLearningRate: plan.requestedLearningRate, effectiveLearningRate: plan.effectiveLearningRate,
            packLRFloorApplied: plan.packLRFloorApplied, recommendedEpochs: plan.recommendedEpochs,
            applySystemPromptOverride: true, systemPromptOverride: "Tampered override",
            requireStatisticalVarianceDisclaimer: plan.requireStatisticalVarianceDisclaimer,
            rejectedRawAccuracy: plan.rejectedRawAccuracy, rationale: plan.rationale
        )
        #expect(throws: BasaltError.self) { try machine.recordStrategyPitch(diffPromptPlan) }
        #expect(machine.currentStage == .researchFeasibility)
        try machine.recordStrategyPitch(plan)
        #expect(machine.currentStage == .strategyPitch)
    }

    @Test("StateMachine locks selection strictly on validation before one-shot sealed test unseal")
    func validationLockedSelectionBeforeSealedTest() throws {
        let records = (0 ..< 20).map { i in
            SpecializerRecord(rowIndex: i, prompt: "p\(i)", target: i % 2 == 0 ? "A" : "B", label: i % 2 == 0 ? "A" : "B")
        }
        var opts = SplitExecutionOptions()
        opts.runID = "run-val-lock"
        let split = try CorpusSplitter.split(records: records, options: opts)
        let trainEDA = CorpusProfiler.profile(records: split.train, maxSeqLen: 512)
        var cfg = SpecializerConfiguration.standard
        cfg.metric = .nll
        cfg.strategy = .sft
        let plan = try SpecializationRouter.plan(profile: trainEDA, config: cfg, baseLearningRate: 5e-6)
        let prov = SpecializerRunProvenance(
            runID: "run-val-lock", modelID: "m", tokenizerRevision: "tok-1",
            corpusSHA256: split.manifest.corpusSHA256, plan: plan, config: cfg
        )
        var machine = SpecializerStateMachine(provenance: prov)
        try machine.recordIntakeEDA(trainEDA)
        try machine.recordResearchFeasibility("Feasible")
        try machine.recordStrategyPitch(plan)
        try machine.recordDataSplitting(split)
        try machine.recordEvaluationSetup(verified: true)
        let wrongMetricBase = SpecializerEvaluationReceipt(
            metricKind: .macroF1, primaryScore: 0.7, evaluatedCount: split.validation.count,
            holdoutSHA256: split.validationSHA256, splitKind: .validation, runID: "run-val-lock"
        )
        #expect(throws: BasaltError.self) { try machine.recordBaselineEval(wrongMetricBase) }
        let valBase = SpecializerEvaluationReceipt(
            metricKind: .nll, primaryScore: 1.5, evaluatedCount: split.validation.count,
            holdoutSHA256: split.validationSHA256, splitKind: .validation, runID: "run-val-lock"
        )
        try machine.recordBaselineEval(valBase)
        let valImproved = SpecializerEvaluationReceipt(
            metricKind: .nll, primaryScore: 1.0, evaluatedCount: split.validation.count,
            holdoutSHA256: split.validationSHA256, splitKind: .validation, runID: "run-val-lock"
        )
        try machine.recordStrategyExecution("SFT", validationCandidate: valImproved)
        #expect(!machine.receipts.retainedBaseline)
        let testRegressed = SpecializerEvaluationReceipt(
            metricKind: .nll, primaryScore: 1.6, evaluatedCount: split.test.count,
            holdoutSHA256: split.holdoutSHA256, splitKind: .sealedTest, runID: "run-val-lock"
        )
        try machine.recordFinalEval(testRegressed, baselineOnSealedTest: 1.2)
        #expect(!machine.receipts.retainedBaseline && (machine.receipts.orientedDelta ?? 0) < 0 && machine.receipts.testUnsealed)
        #expect(throws: BasaltError.self) { try machine.recordStrategyExecution("retry", validationCandidate: valImproved) }
    }
}
