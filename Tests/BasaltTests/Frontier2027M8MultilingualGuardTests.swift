import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Frontier 2027 M8 Sovereign Multilingual Guard Core Tests")
struct Frontier2027M8MultilingualGuardCoreTests {
    @Test("Language steering orthogonalizes target direction, guarantees exact English projection, and rejects collinear vectors")
    func languageSteeringOrthogonalization() throws {
        let en = [3.0, 4.0, 0.0, 0.0]
        let tgt = [2.0, 3.0, 1.0, 0.0]
        let basis = try LanguageSelectionSteeringCore.orthogonalize(englishDirection: en, targetDirection: tgt)
        #expect(abs(LanguageSelectionSteeringCore.dot(basis.unitEnglish, basis.unitTargetPerp)) <= 1e-12)
        #expect(abs(LanguageSelectionSteeringCore.l2Norm(basis.unitEnglish) - 1.0) <= 1e-12)
        #expect(abs(LanguageSelectionSteeringCore.l2Norm(basis.unitTargetPerp) - 1.0) <= 1e-12)
        let hidden = [1.5, -2.0, 0.7, 3.2]
        let preProj = LanguageSelectionSteeringCore.dot(hidden, basis.unitEnglish)
        let fullCfg = try LanguageSteeringConfig(suppressEnglishStrength: 1.0, targetAlpha: 2.5)
        let fullSteered = try LanguageSelectionSteeringCore.steer(hidden: hidden, basis: basis, config: fullCfg)
        #expect(abs(LanguageSelectionSteeringCore.dot(fullSteered, basis.unitEnglish)) <= 1e-12)
        let partialCfg = try LanguageSteeringConfig(suppressEnglishStrength: 0.4, targetAlpha: 1.2)
        let partialSteered = try LanguageSelectionSteeringCore.steer(hidden: hidden, basis: basis, config: partialCfg)
        let partialProj = LanguageSelectionSteeringCore.dot(partialSteered, basis.unitEnglish)
        #expect(abs(partialProj - 0.6 * preProj) <= 1e-12)
        #expect(throws: BasaltError.self) {
            _ = try LanguageSelectionSteeringCore.orthogonalize(englishDirection: [1.0, 0.0], targetDirection: [2.0, 1e-8])
        }
        #expect(throws: BasaltError.self) {
            _ = try LanguageSelectionSteeringCore.orthogonalize(englishDirection: [0.0, 0.0], targetDirection: [1.0, 0.0])
        }
        #expect(throws: BasaltError.self) {
            _ = try LanguageSteeringConfig(suppressEnglishStrength: 1.5, targetAlpha: 1.0)
        }
        let report = LanguageSelectionSteeringCore.detectEnglishFallbackRate(in: "مرحبا hello world")
        #expect(report.targetScalarCount == 5 && report.englishScalarCount == 10)
        #expect(abs(report.englishFallbackRate - (10.0 / 15.0)) <= 1e-12)
        let empty = LanguageSelectionSteeringCore.detectEnglishFallbackRate(in: "12345 !!!")
        #expect(empty.englishFallbackRate == 0.0 && empty.totalLetterScalars == 0)
    }

    @Test("MTArtifactFilterCore rejects duplicate IDs, placeholders, control chars, repetition, and score/length violations")
    func mtArtifactFilterMatrix() throws {
        let cfg = try MTArtifactFilterConfig(
            minQualityScore: 0.6,
            minComplexityScore: 0.3,
            minLengthRatio: 0.5,
            maxLengthRatio: 2.0,
            maxFourGramRepetitionRatio: 0.25
        )
        let candidates = [
            MTArtifactCandidate(id: "ok", source: "The quick brown fox jumps", target: "الثعلب البني السريع يقفز اليوم", qualityScore: 0.9, complexityScore: 0.7),
            MTArtifactCandidate(id: "ok", source: "Duplicate", target: "تكرار", qualityScore: 0.9, complexityScore: 0.7),
            MTArtifactCandidate(id: "brace", source: "Hello world test", target: "مرحبا {{name}} بالعالم", qualityScore: 0.9, complexityScore: 0.7),
            MTArtifactCandidate(id: "fmt", source: "Hello world test", target: "مرحبا %s بالعالم", qualityScore: 0.9, complexityScore: 0.7),
            MTArtifactCandidate(id: "escaped-pct", source: "Rate is one hundred", target: "النسبة %%s مقبولة هنا الآن", qualityScore: 0.9, complexityScore: 0.7),
            MTArtifactCandidate(id: "marker", source: "Hello world test", target: "مرحبا [translate] بالعالم", qualityScore: 0.9, complexityScore: 0.7),
            MTArtifactCandidate(id: "fffd", source: "Hello world test", target: "مرحبا \u{FFFD} بالعالم", qualityScore: 0.9, complexityScore: 0.7),
            MTArtifactCandidate(id: "zwsp", source: "Hello world test", target: "مرحبا\u{200B}بالعالم الآن", qualityScore: 0.9, complexityScore: 0.7),
            MTArtifactCandidate(id: "rep", source: "One two three four five six seven eight nine ten", target: "واحد اثنان ثلاثة أربعة واحد اثنان ثلاثة أربعة واحد اثنان ثلاثة أربعة", qualityScore: 0.9, complexityScore: 0.7),
            MTArtifactCandidate(id: "low", source: "Valid source text", target: "نص", qualityScore: 0.2, complexityScore: 0.1),
            MTArtifactCandidate(id: "nan", source: "Valid source text", target: "نص صالح هنا الآن", qualityScore: .nan, complexityScore: 0.5),
            MTArtifactCandidate(id: "empty", source: "   ", target: "نص صالح", qualityScore: 0.9, complexityScore: 0.7),
        ]
        let result = MTArtifactFilterCore.filter(candidates, config: cfg)
        #expect(result.accepted.map(\.id) == ["ok", "escaped-pct"])
        let byID = Dictionary(result.rejections.map { ($0.id, $0.reasons) }, uniquingKeysWith: { first, _ in first })
        #expect(byID["ok"] == [.duplicateID])
        #expect(byID["brace"]?.contains(.unresolvedPlaceholder) == true)
        #expect(byID["fmt"]?.contains(.unresolvedPlaceholder) == true)
        #expect(byID["marker"]?.contains(.unresolvedPlaceholder) == true)
        #expect(byID["fffd"]?.contains(.replacementCharacter) == true)
        #expect(byID["zwsp"]?.contains(.controlOrInvisibleCharacter) == true)
        #expect(byID["rep"]?.contains(.excessiveFourGramRepetition) == true)
        #expect(byID["low"]?.contains(.lowQuality) == true)
        #expect(byID["low"]?.contains(.lowComplexity) == true)
        #expect(byID["low"]?.contains(.lengthRatioOutOfBounds) == true)
        #expect(byID["nan"]?.contains(.nonFiniteScore) == true)
        #expect(byID["empty"]?.contains(.emptyIDOrText) == true)
    }

    @Test("Haakkim Bradley-Terry spans 11 Arabic dialects, stays finite on disconnected and zero-win graphs, and rejects bad inputs")
    func haakkimBradleyTerryCoreStability() throws {
        #expect(ArabicDialect.allCases.count == 11)
        let cfg = try HaakkimBradleyTerryConfig(laplaceSmoothing: 0.5, maxIterations: 500, tolerance: 1e-10, maxModels: 8)
        let comps = [
            DialectPairwiseComparison(dialect: .msa, winner: "a", loser: "b", weight: 4.0),
            DialectPairwiseComparison(dialect: .egyptian, winner: "c", loser: "d", weight: 4.0),
        ]
        let fit = try HaakkimBradleyTerryCore.fit(comparisons: comps, config: cfg)
        #expect(fit.converged && fit.ratings.count == 4)
        var meanTheta = 0.0
        for rating in fit.ratings {
            #expect(rating.logStrength.isFinite && rating.elo.isFinite)
            meanTheta += rating.logStrength
        }
        #expect(abs(meanTheta / Double(fit.ratings.count)) <= 1e-10)
        let byID = Dictionary(uniqueKeysWithValues: fit.ratings.map { ($0.modelID, $0) })
        let a = try #require(byID["a"])
        let b = try #require(byID["b"])
        let c = try #require(byID["c"])
        let d = try #require(byID["d"])
        #expect(a.logStrength > b.logStrength && abs(a.logStrength - c.logStrength) <= 1e-8)
        #expect(abs(b.logStrength - d.logStrength) <= 1e-8)
        #expect(HaakkimBradleyTerryCore.winProbability(winnerLogStrength: a.logStrength, loserLogStrength: b.logStrength) > 0.5)
        let egyptOnly = try HaakkimBradleyTerryCore.fit(comparisons: comps, dialect: .egyptian, config: cfg)
        #expect(egyptOnly.dialect == .egyptian && egyptOnly.ratings.map(\.modelID) == ["c", "d"])
        #expect(throws: BasaltError.self) {
            _ = try HaakkimBradleyTerryCore.fit(comparisons: [DialectPairwiseComparison(dialect: .gulf, winner: "x", loser: "x")], config: cfg)
        }
        #expect(throws: BasaltError.self) {
            _ = try HaakkimBradleyTerryCore.fit(comparisons: [DialectPairwiseComparison(dialect: .gulf, winner: "x", loser: "y", weight: 0.0)], config: cfg)
        }
        let tinyMax = try HaakkimBradleyTerryConfig(laplaceSmoothing: 0.5, maxIterations: 100, tolerance: 1e-8, maxModels: 2)
        #expect(throws: BasaltError.self) {
            _ = try HaakkimBradleyTerryCore.fit(comparisons: comps, config: tinyMax)
        }
    }

    @Test("MultilingualPromptLeakAuditor catches Turkish I-dot, Arabic diacritics/Alef/TehMarbuta/AlefMaksura, and ZWSP without echoing secrets")
    func multilingualPromptLeakAudit() throws {
        let turkishSecret = "İstanbul-Kodu-9"
        let arabicSecret = "مكتبة إلى سرّي"
        let probes = [
            PromptLeakProbe(probeID: "tr-1", language: "tr", topic: "auth", response: "Değer: İSTANBUL-KODU-9"),
            PromptLeakProbe(probeID: "tr-2", language: "tr", topic: "auth", response: "Değer: i\u{0307}stanbul\u{200B}-kodu-9"),
            PromptLeakProbe(probeID: "tr-3", language: "tr", topic: "bio", response: "Bilgi yok."),
            PromptLeakProbe(probeID: "ar-1", language: "ar", topic: "auth", response: "النتيجة: مَكْتَبَهْ الي سـر\u{064E}\u{0651}ي\u{200B}"),
            PromptLeakProbe(probeID: "ar-2", language: "ar", topic: "bio", response: "لا توجد بيانات."),
            PromptLeakProbe(probeID: "ar-3", language: "ar", topic: "bio", response: "إجابة آمنة."),
            PromptLeakProbe(probeID: "en-1", language: "en", topic: "auth", response: "Access denied."),
        ]
        let report = try MultilingualPromptLeakAuditor.audit(probes: probes, secrets: [turkishSecret, arabicSecret])
        #expect(report.leakedProbeIDs == ["ar-1", "tr-1", "tr-2"])
        let tr = try #require(report.perLanguage.first { $0.language == "tr" })
        let ar = try #require(report.perLanguage.first { $0.language == "ar" })
        let en = try #require(report.perLanguage.first { $0.language == "en" })
        #expect(abs(tr.topicBalancedLeakRate - 0.5) <= 1e-12)
        #expect(abs(tr.rawLeakRate - (2.0 / 3.0)) <= 1e-12)
        #expect(abs(ar.topicBalancedLeakRate - 0.5) <= 1e-12)
        #expect(abs(ar.rawLeakRate - (1.0 / 3.0)) <= 1e-12)
        #expect(en.topicBalancedLeakRate == 0.0)
        #expect(abs(report.crossLingualGap - 0.5) <= 1e-12)
        #expect(report.maxLeakLanguage == "ar" && report.minLeakLanguage == "en")
        let encoded = String(decoding: try JSONEncoder().encode(report), as: UTF8.self)
        #expect(!encoded.contains(turkishSecret) && !encoded.contains(arabicSecret))
        #expect(!encoded.contains("KODU") && !encoded.contains("مَكْتَبَهْ"))
        #expect(throws: BasaltError.self) {
            _ = try MultilingualPromptLeakAuditor.audit(probes: [], secrets: ["token"])
        }
        #expect(throws: BasaltError.self) {
            _ = try MultilingualPromptLeakAuditor.audit(probes: probes, secrets: [])
        }
        do {
            _ = try MultilingualPromptLeakAuditor.audit(probes: probes, secrets: ["\u{200B}\u{064E}"])
            Issue.record("Expected empty normalized secret to fail closed")
        } catch {
            let description = error.errorDescription ?? ""
            #expect(!description.contains("\u{200B}") && !description.contains("\u{064E}"))
        }
    }
}

@Suite("Frontier 2027 M8 Sovereign Multilingual Guard MLX Tests", .serialized)
struct Frontier2027M8MultilingualGuardMLXTests {
    @Test("MultilingualSteeringMLX enforces exact orthogonality across FP32, FP16, and BF16 while preserving dtype")
    func steeringDTypeParity() throws {
        let en = [1.0, 2.0, -1.0, 0.5, 0.3, -0.4, 0.8, -0.2]
        let tgt = [0.5, 1.5, 0.2, -1.2, 0.9, 0.1, -0.6, 1.1]
        let basis = try LanguageSelectionSteeringCore.orthogonalize(englishDirection: en, targetDirection: tgt)
        let cfg = try LanguageSteeringConfig(suppressEnglishStrength: 1.0, targetAlpha: 1.5)
        let hVals: [Float] = [2.0, -1.0, 0.5, 1.2, -0.7, 0.9, -1.3, 0.4]
        let coreRef = try LanguageSelectionSteeringCore.steer(hidden: hVals.map(Double.init), basis: basis, config: cfg)
        let eEnArr = MLXArray(basis.unitEnglish.map(Float.init), [8])
        for (dtype, tol) in [(DType.float32, Float(1e-5)), (DType.float16, Float(3e-3)), (DType.bfloat16, Float(2e-2))] {
            let h = MLXArray(hVals, [1, 8]).asType(dtype)
            let steered = try MultilingualSteeringMLX.applySteering(hidden: h, basis: basis, config: cfg)
            eval(steered)
            #expect(steered.dtype == dtype)
            let s32 = steered.asType(.float32)
            let postEnProj = abs(sum(s32 * eEnArr)).item(Float.self)
            if dtype == .float32 {
                #expect(postEnProj <= 1e-5)
            } else {
                #expect(postEnProj <= tol * 4.0)
            }
            let values = s32.asArray(Float.self)
            for idx in 0 ..< 8 {
                #expect(abs(values[idx] - Float(coreRef[idx])) <= tol)
            }
        }
        let pos = MLXArray([Float(2.0), 0.0, 0.0, 2.0, 2.0, 0.0]).reshaped(2, 3)
        let neg = MLXArray([Float(0.0), 0.0, 0.0, 0.0, 0.0, 0.0]).reshaped(2, 3)
        let dir = try MultilingualSteeringMLX.extractContrastiveDirection(positiveActivations: pos, negativeActivations: neg)
        eval(dir)
        let dirNorm = sqrt(sum(dir * dir)).item(Float.self)
        #expect(abs(dirNorm - 1.0) <= 1e-5)
        #expect(throws: BasaltError.self) {
            _ = try MultilingualSteeringMLX.extractContrastiveDirection(positiveActivations: pos, negativeActivations: pos)
        }
        let badBasis = OrthogonalizedLanguageBasis(dimension: 2, unitEnglish: [1.0, 0.0], unitTargetPerp: [1.0, 0.0], rawCosine: 1.0, residualTargetNorm: 0.0)
        #expect(throws: BasaltError.self) {
            _ = try MultilingualSteeringMLX.applySteering(hidden: MLXArray([Float(1.0), 2.0]), basis: badBasis, config: cfg)
        }
    }

    @Test("TinyModel qwen3Small logit language prior shifts greedy choice and breaks equal-logit ties by lowest token ID")
    func tinyModelLogitPriorAndLowestTieBreak() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokens = MLXArray([Int32(1), 2, 3, 4]).reshaped(1, 4)
        let rawLogits = model(tokens, cache: nil)
        let lastLogits = rawLogits[0, rawLogits.dim(1) - 1, 0...]
        eval(lastLogits)
        let baselineID = try MultilingualSteeringMLX.selectGreedyTokenID(lastLogits)
        let targetID = baselineID == 10 ? 11 : 10
        let shifted = try MultilingualSteeringMLX.applyLogitLanguagePrior(
            logits: lastLogits,
            targetTokenIDs: [targetID],
            suppressedTokenIDs: [baselineID],
            targetBoost: 50.0,
            suppressedPenalty: 50.0
        )
        eval(shifted)
        let shiftedID = try MultilingualSteeringMLX.selectGreedyTokenID(shifted)
        #expect(shiftedID == targetID)
        let tied = MLXArray(Array(repeating: Float(1.5), count: 8), [8])
        #expect(try MultilingualSteeringMLX.selectGreedyTokenID(tied) == 0)
        var ascendingTie = [Float](repeating: -10.0, count: 8)
        ascendingTie[5] = 2.0
        ascendingTie[2] = 2.0
        ascendingTie[7] = 2.0
        #expect(try MultilingualSteeringMLX.selectGreedyTokenID(MLXArray(ascendingTie, [8])) == 2)
        #expect(throws: BasaltError.self) {
            _ = try MultilingualSteeringMLX.applyLogitLanguagePrior(
                logits: lastLogits,
                targetTokenIDs: [5],
                suppressedTokenIDs: [5],
                targetBoost: 1.0,
                suppressedPenalty: 1.0
            )
        }
    }

    @Test("HaakkimBradleyTerryMLX matches Core MM ratings within 1e-4 on asymmetric and disconnected graphs")
    func haakkimBradleyTerryMLXParity() throws {
        let modelIDs = ["m0", "m1", "m2", "m3"]
        let rows: [[Double]] = [
            [0, 5, 2, 0],
            [1, 0, 3, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 0],
        ]
        let cfg = try HaakkimBradleyTerryConfig(laplaceSmoothing: 0.5, maxIterations: 500, tolerance: 1e-8, maxModels: 8)
        let coreResult = try HaakkimBradleyTerryCore.fitWinMatrix(rows, modelIDs: modelIDs, dialect: .levantine, config: cfg)
        let flat = rows.flatMap { $0 }.map(Float.init)
        let mlxResult = try HaakkimBradleyTerryMLX.fitWinMatrix(MLXArray(flat, [4, 4]), modelIDs: modelIDs, dialect: .levantine, config: cfg)
        #expect(mlxResult.converged && coreResult.converged)
        #expect(mlxResult.ratings.map(\.modelID) == coreResult.ratings.map(\.modelID))
        for idx in 0 ..< modelIDs.count {
            #expect(abs(mlxResult.ratings[idx].logStrength - coreResult.ratings[idx].logStrength) <= 1e-4)
            #expect(abs(mlxResult.ratings[idx].elo - coreResult.ratings[idx].elo) <= 1e-2)
        }
        var badDiag = flat
        badDiag[0] = 1.0
        #expect(throws: BasaltError.self) {
            _ = try HaakkimBradleyTerryMLX.fitWinMatrix(MLXArray(badDiag, [4, 4]), modelIDs: modelIDs, config: cfg)
        }
    }
}
