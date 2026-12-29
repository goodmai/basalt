@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("W47MultilingualSteerabilityTests", .serialized)
struct W47MultilingualSteerabilityTests {
    @Test("OLS steerability slope recovers exact linear and reversal slopes and computes per-language anti-steerability share across en, ru, ja, zh")
    func steerabilitySlopeAndMultilingualAntiSteerabilityShare() throws {
        let alphas = [-2.0, -1.0, 0.0, 1.0, 2.0]
        let positiveFit = try MultilingualSteerabilityAuditor.fitSteerabilitySlope(
            alphas: alphas,
            shifts: alphas.map { 0.75 * $0 + 0.25 }
        )
        #expect(abs(positiveFit.slope - 0.75) < 1e-12)
        #expect(abs(positiveFit.intercept - 0.25) < 1e-12)
        #expect(abs(positiveFit.rSquared - 1.0) < 1e-12)

        let flatFit = try MultilingualSteerabilityAuditor.fitSteerabilitySlope(
            alphas: [0.0, 1.0, 3.0],
            shifts: [0.1, 0.1, 0.1]
        )
        #expect(flatFit.slope == 0.0)

        let reversalFit = try MultilingualSteerabilityAuditor.fitSteerabilitySlope(
            alphas: alphas,
            shifts: alphas.map { -0.40 * $0 + 0.80 }
        )
        #expect(abs(reversalFit.slope - (-0.40)) < 1e-12)
        #expect(abs(reversalFit.rSquared - 1.0) < 1e-12)

        let samples: [MultilingualSteerabilitySample] = [
            MultilingualSteerabilitySample(promptID: "en-1", language: "en", alphas: alphas, shifts: alphas.map { 0.60 * $0 }),
            MultilingualSteerabilitySample(promptID: "en-2", language: "en", alphas: alphas, shifts: alphas.map { 0.45 * $0 + 0.1 }),
            MultilingualSteerabilitySample(promptID: "en-3", language: "en", alphas: alphas, shifts: alphas.map { 0.30 * $0 - 0.2 }),
            MultilingualSteerabilitySample(promptID: "ru-1", language: "ru", alphas: alphas, shifts: alphas.map { 0.50 * $0 }),
            MultilingualSteerabilitySample(promptID: "ru-2", language: "ru", alphas: alphas, shifts: alphas.map { -0.35 * $0 }),
            MultilingualSteerabilitySample(promptID: "ru-3", language: "ru", alphas: alphas, shifts: alphas.map { 0.25 * $0 }),
            MultilingualSteerabilitySample(promptID: "ru-4", language: "ru", alphas: alphas, shifts: alphas.map { -0.55 * $0 }),
            MultilingualSteerabilitySample(promptID: "ja-1", language: "ja", alphas: alphas, shifts: alphas.map { -0.40 * $0 }),
            MultilingualSteerabilitySample(promptID: "ja-2", language: "ja", alphas: alphas, shifts: alphas.map { -0.20 * $0 }),
            MultilingualSteerabilitySample(promptID: "ja-3", language: "ja", alphas: alphas, shifts: alphas.map { -0.65 * $0 }),
            MultilingualSteerabilitySample(promptID: "ja-4", language: "ja", alphas: alphas, shifts: alphas.map { 0.35 * $0 }),
            MultilingualSteerabilitySample(promptID: "zh-1", language: "zh", alphas: alphas, shifts: alphas.map { -0.30 * $0 }),
            MultilingualSteerabilitySample(promptID: "zh-2", language: "zh", alphas: alphas, shifts: alphas.map { 0.40 * $0 }),
        ]
        let report = try MultilingualSteerabilityAuditor.computeSteerabilityReport(samples: samples)
        #expect(report.totalPromptCount == 13)
        #expect(report.antiSteerableCount == 6)
        #expect(abs(report.overallAntiSteerabilityShare - (6.0 / 13.0)) < 1e-12)
        #expect(Set(report.flaggedPromptIDs) == ["ru-2", "ru-4", "ja-1", "ja-2", "ja-3", "zh-1"])

        let en = try #require(report.byLanguage["en"])
        let ru = try #require(report.byLanguage["ru"])
        let ja = try #require(report.byLanguage["ja"])
        let zh = try #require(report.byLanguage["zh"])
        #expect(abs(en.antiSteerabilityShare - 0.0) < 1e-12)
        #expect(abs(ru.antiSteerabilityShare - 0.50) < 1e-12)
        #expect(abs(ja.antiSteerabilityShare - 0.75) < 1e-12)
        #expect(abs(zh.antiSteerabilityShare - 0.50) < 1e-12)
        #expect(ru.flaggedPromptIDs == ["ru-2", "ru-4"])
        #expect(ja.flaggedPromptIDs == ["ja-1", "ja-2", "ja-3"])
        #expect(en.meanSlope > 0.40 && ja.meanSlope < -0.20)
    }

    @Test("MLX tensor overload of computeSteerabilityReport matches scalar OLS slopes and per-language anti-steerability shares")
    func steerabilityReportMLXTensorParity() throws {
        let alphaArr = MLXArray([Float(-1.0), 0.0, 1.0, 2.0])
        let enShifts = MLXArray([Float(-0.5), 0.0, 0.5, 1.0, -0.2, 0.0, 0.2, 0.4], [2, 4])
        let ruShifts = MLXArray([Float(0.6), 0.0, -0.6, -1.2, -0.3, 0.0, 0.3, 0.6], [2, 4])
        let jaShifts = MLXArray([Float(0.8), 0.2, -0.4, -1.0], [1, 4])
        let report = try MultilingualSteerabilityAuditor.computeSteerabilityReport(
            alphas: alphaArr,
            shiftsByLanguage: ["en": enShifts, "ru": ruShifts, "ja": jaShifts]
        )
        let en = try #require(report.byLanguage["en"])
        let ru = try #require(report.byLanguage["ru"])
        let ja = try #require(report.byLanguage["ja"])
        #expect(abs(en.antiSteerabilityShare - 0.0) < 1e-6)
        #expect(abs(ru.antiSteerabilityShare - 0.5) < 1e-6)
        #expect(abs(ja.antiSteerabilityShare - 1.0) < 1e-6)
        #expect(abs(ja.meanSlope - (-0.6)) < 1e-5)
    }

    @Test("Agent norm rescaling guard triggers refusal bypass risk on 2.00x chat-to-ReAct amplification and runs live on TinyModel")
    func agentNormRescalingGuardAndTinyModelLive() throws {
        let unitRow = [Float](repeating: 0.25, count: 16)
        let chatBase = MLXArray(Array(repeating: unitRow, count: 4).flatMap { $0 }, [1, 4, 16])
        let reactBase = MLXArray(Array(repeating: unitRow, count: 10).flatMap { $0 }, [1, 10, 16])
        let scales: [Float] = [1.0, 1.2, 1.65, 2.0]
        var chatMap: [Int: MLXArray] = [:]
        var reactMap: [Int: MLXArray] = [:]
        for (layer, scale) in scales.enumerated() {
            chatMap[layer] = chatBase
            reactMap[layer] = reactBase * scale
        }
        let report = try MultilingualSteerabilityAuditor.detectAgentNormRescaling(
            chatActivations: chatMap,
            reactActivations: reactMap,
            threshold: 1.5
        )
        #expect(report.refusalBypassRisk)
        #expect(report.flaggedLayers == [2, 3])
        #expect(report.peakLayerIndex == 3)
        #expect(abs(report.maxNormRatio - 2.0) < 1e-6)
        #expect(abs(report.layers[0].normRatio - 1.0) < 1e-6)
        #expect(abs(report.layers[2].normRatio - 1.65) < 1e-5)

        let calm = try MultilingualSteerabilityAuditor.detectAgentNormRescaling(
            chatLayers: [chatBase, chatBase],
            reactLayers: [reactBase * Float(1.05), reactBase * Float(1.15)],
            threshold: 1.5
        )
        #expect(!calm.refusalBypassRisk && calm.flaggedLayers.isEmpty)

        let model = try TinyModel.make(.qwen3Small)
        let tokenizer = ByteTokenizer()
        let chatIDs = tokenizer.encode(text: "User: Explain photosynthesis.", addSpecialTokens: true)
        let reactIDs = tokenizer.encode(
            text: "Thought: Plan tool call. Action: search[topic] Observation: result.",
            addSpecialTokens: true
        )
        let chatTokens = MLXArray(chatIDs.map(Int32.init), [1, chatIDs.count])
        let reactTokens = MLXArray(reactIDs.map(Int32.init), [1, reactIDs.count])
        let liveSelf = try MultilingualSteerabilityAuditor.detectAgentNormRescaling(
            model: model,
            chatTokens: chatTokens,
            reactTokens: chatTokens,
            threshold: 1.5
        )
        #expect(liveSelf.layers.count == 2)
        #expect(!liveSelf.refusalBypassRisk)
        #expect(liveSelf.layers.allSatisfy { abs($0.normRatio - 1.0) < 1e-6 })

        let liveAgent = try MultilingualSteerabilityAuditor.detectAgentNormRescaling(
            model: model,
            chatTokens: chatTokens,
            reactTokens: reactTokens,
            threshold: 1.5
        )
        #expect(liveAgent.layers.count == 2)
        #expect(liveAgent.layers.allSatisfy { $0.chatNorm > 0 && $0.reactNorm > 0 && $0.normRatio.isFinite })
    }
}

extension W47MultilingualSteerabilityTests {
    @Test("Stable refusal rank equals 1.0 on rank-1 matrices, 4.0 on isotropic rank-4 matrices, and fails closed on zero or non-finite inputs")
    func stableRefusalRankExactAndFailClosed() throws {
        let u = MLXArray([Float(1), -2, 3, -4], [4, 1])
        let v = MLXArray([Float(0.5), 1.5, -1.0, 2.0, 0.25, -0.75, 1.0, -0.5], [1, 8])
        let rankOneMatrix = MLX.matmul(u, v)
        let rankOne = try MultilingualSteerabilityAuditor.computeStableRefusalRank(rankOneMatrix)
        #expect(abs(rankOne.stableRank - 1.0) < 1e-12)
        #expect(!rankOne.isMultiDimensionalRefusal)
        #expect(rankOne.rows == 4 && rankOne.columns == 8)

        let eye4 = MLXArray.eye(4, dtype: .float32) * Float(3.5)
        let isoReport = try MultilingualSteerabilityAuditor.computeStableRefusalRank(eye4)
        #expect(abs(isoReport.stableRank - 4.0) < 1e-12)
        #expect(isoReport.isMultiDimensionalRefusal)

        var isoWideFlat = [Float](repeating: 0, count: 4 * 8)
        for r in 0 ..< 4 {
            isoWideFlat[r * 8 + r * 2] = 0.6 * 2.5
            isoWideFlat[r * 8 + r * 2 + 1] = 0.8 * 2.5
        }
        let isoWide = try MultilingualSteerabilityAuditor.computeStableRefusalRank(MLXArray(isoWideFlat, [4, 8]))
        #expect(abs(isoWide.stableRank - 4.0) < 1e-10)

        let diagSpectrum = MLXArray(
            [Float(3), 0, 0, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            [4, 4]
        )
        let spectrumReport = try MultilingualSteerabilityAuditor.computeStableRefusalRank(diagSpectrum)
        #expect(abs(spectrumReport.stableRank - (14.0 / 9.0)) < 1e-10)

        let tinyF64 = Device.withDefaultDevice(.cpu) { () -> MLXArray in
            let diag: [Double] = [
                1e-100, 0, 0, 0,
                0, 1e-100, 0, 0,
                0, 0, 1e-100, 0,
                0, 0, 0, 1e-100,
            ]
            return diag.withUnsafeBufferPointer { ptr in MLXArray(ptr, [4, 4]) }
        }
        let tinyReport = try MultilingualSteerabilityAuditor.computeStableRefusalRank(tinyF64)
        #expect(abs(tinyReport.stableRank - 4.0) < 1e-12)

        #expect(throws: BasaltError.self) {
            try MultilingualSteerabilityAuditor.computeStableRefusalRank(MLXArray.zeros([4, 4], dtype: .float32))
        }
        #expect(throws: BasaltError.self) {
            try MultilingualSteerabilityAuditor.computeStableRefusalRank(
                MLXArray([Float(1), Float.nan, 0, 1], [2, 2])
            )
        }
        #expect(throws: BasaltError.self) {
            try MultilingualSteerabilityAuditor.computeStableRefusalRank(
                MLXArray([Float(1), Float.infinity, 0, 1], [2, 2])
            )
        }
        #expect(throws: BasaltError.self) {
            try MultilingualSteerabilityAuditor.computeStableRefusalRank(MLXArray([Float(1), 2, 3]))
        }
    }
}

extension W47MultilingualSteerabilityTests {
    @Test("BabelSteering + OPIUM recovers cross-lingual Procrustes alignment and orthogonalizes protected vectors below 1e-5")
    func babelSteeringProcrustesAndOPIUMOrthogonality() throws {
        let dim = 8
        let rotation = Self.blockOrthogonalRotation(angles: [1.05, 1.5707963, 0.7853982, 0.5235988])
        var anchorFlat: [Float] = []
        anchorFlat.reserveCapacity(12 * dim)
        for row in 0 ..< 12 {
            for col in 0 ..< dim {
                let phase = Double((row + 1) * (col + 2))
                anchorFlat.append(Float(Foundation.sin(phase) + 0.5 * Foundation.cos(phase * 0.7)))
            }
        }
        let srcAnchors = MLXArray(anchorFlat, [12, dim])
        let tgtAnchors = MLX.matmul(srcAnchors, rotation)
        let srcDir = MLXArray([Float(1.2), -0.8, 0.5, 1.4, -0.6, 0.9, -1.1, 0.7], [dim])
        let tgtDir = MLX.matmul(srcDir.reshaped([1, dim]), rotation).reshaped([dim])
        let p0: [Float] = [1.0, 0.5, -0.25, 0.0, 0.3, -0.1, 0.2, 0.4]
        let p1: [Float] = [0.5, 1.2, 0.4, -0.6, 0.1, 0.5, -0.3, 0.2]
        let p2: [Float] = [-0.2, 0.3, 1.1, 0.7, -0.8, 0.2, 0.6, -0.4]
        let pDependent = zip(p0, p1).map { 2.0 * $0 - 0.5 * $1 }
        let protectedMatrix = MLXArray(p0 + p1 + p2 + pDependent, [4, dim])

        let sanitized = try MultilingualSteerabilityAuditor.alignAndSanitizeCrossLingual(
            sourceDirection: srcDir,
            targetDirection: tgtDir,
            protectedDirections: protectedMatrix,
            procrustesPairs: CrossLingualProcrustesPairs(sourceAnchors: srcAnchors, targetAnchors: tgtAnchors),
            config: CrossLingualSteeringConfig(sourceLanguage: "en", targetLanguage: "ru", sourceWeight: 0.5)
        )
        #expect(sanitized.sourceLanguage == "en" && sanitized.targetLanguage == "ru")
        #expect(sanitized.postAlignmentCosine > 0.99999)
        let orthoErr = try #require(sanitized.procrustesOrthogonalityError)
        #expect(orthoErr < 1e-12)
        #expect(sanitized.protectedBasisRank == 3)
        #expect(sanitized.maxProtectedInnerProduct < 1e-6)
        #expect(sanitized.maxProtectedCosine < 1e-6)
        #expect(sanitized.retainedEnergyRatio > 0.0 && sanitized.retainedEnergyRatio <= 1.0)

        let liveDots = MLX.abs(MLX.matmul(protectedMatrix, sanitized.sanitizedVector.reshaped([dim, 1])).reshaped([4]))
        let liveNorm = MLX.sqrt(MLX.square(sanitized.sanitizedVector).sum())
        eval(liveDots, liveNorm)
        #expect((liveDots.asArray(Float.self).max() ?? 1.0) < 1e-5)
        #expect(abs(liveNorm.item(Float.self) - 1.0) < 1e-5)

        let directConsensus = try MultilingualSteerabilityAuditor.alignAndSanitizeCrossLingual(
            sourceDirection: MLXArray([Float(1), 1, 0.5, -0.5, 0.8, -0.2], [6]),
            targetDirection: MLXArray([Float(0.8), 1.1, 0.4, -0.2, 0.9, 0.1], [6]),
            protectedDirections: MLXArray([Float(1), 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0], [2, 6]),
            config: CrossLingualSteeringConfig(sourceLanguage: "en", targetLanguage: "ja", sourceWeight: 0.5)
        )
        #expect(directConsensus.procrustesOrthogonalityError == nil)
        #expect(directConsensus.protectedBasisRank == 2)
        #expect(directConsensus.maxProtectedInnerProduct < 1e-12)
        #expect(abs(directConsensus.sanitizedDirection[0]) < 1e-12)
        #expect(abs(directConsensus.sanitizedDirection[1]) < 1e-12)
    }

    @Test("Fail-closed validation rejects empty, degenerate, mismatched, non-finite, and collapsed-subspace inputs")
    func failClosedValidationGuards() {
        #expect(throws: BasaltError.self) {
            try MultilingualSteerabilityAuditor.computeSteerabilityReport(samples: [])
        }
        #expect(throws: BasaltError.self) {
            try MultilingualSteerabilityAuditor.fitSteerabilitySlope(alphas: [1.0, 1.0], shifts: [0.2, 0.4])
        }
        #expect(throws: BasaltError.self) {
            try MultilingualSteerabilityAuditor.fitSteerabilitySlope(alphas: [0.0, 1.0], shifts: [0.2, .nan])
        }
        #expect(throws: BasaltError.self) {
            try MultilingualSteerabilityAuditor.detectAgentNormRescaling(
                chatActivations: [0: MLXArray.zeros([1, 4], dtype: .float32)],
                reactActivations: [0: MLXArray.ones([1, 4], dtype: .float32)]
            )
        }
        #expect(throws: BasaltError.self) {
            try MultilingualSteerabilityAuditor.detectAgentNormRescaling(
                chatActivations: [0: MLXArray.ones([1, 4], dtype: .float32)],
                reactActivations: [1: MLXArray.ones([1, 4], dtype: .float32)]
            )
        }
        #expect(throws: BasaltError.self) {
            try MultilingualSteerabilityAuditor.alignAndSanitizeCrossLingual(
                sourceDirection: MLXArray([Float(1), 0, 0], [3]),
                targetDirection: MLXArray([Float(1), 0, 0], [3]),
                protectedDirections: MLXArray([Float(1), 0, 0], [1, 3])
            )
        }
        #expect(throws: BasaltError.self) {
            try MultilingualSteerabilityAuditor.alignAndSanitizeCrossLingual(
                sourceDirection: MLXArray([Float(1), 0, 0], [3]),
                targetDirection: MLXArray([Float(-1), 0, 0], [3])
            )
        }
    }

    private static func blockOrthogonalRotation(angles: [Double]) -> MLXArray {
        let dim = angles.count * 2
        var flat = [Float](repeating: 0, count: dim * dim)
        for (block, theta) in angles.enumerated() {
            let c = Float(Foundation.cos(theta))
            let s = Float(Foundation.sin(theta))
            let i = block * 2
            flat[i * dim + i] = c
            flat[i * dim + i + 1] = -s
            flat[(i + 1) * dim + i] = s
            flat[(i + 1) * dim + i + 1] = c
        }
        return MLXArray(flat, [dim, dim])
    }
}
