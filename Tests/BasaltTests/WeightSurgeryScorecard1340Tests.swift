import BasaltCore
import BasaltInference
import Foundation
import MLX
import Testing

@Suite("Weight Surgery & 4-Stage Scorecard Value Core Tests (#1340, #1327)")
struct WeightSurgeryScorecard1340ValueCoreTests {
    private static func findRepoRoot() throws -> URL {
        var current = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        for _ in 0 ..< 10 {
            if FileManager.default.fileExists(atPath: current.appending(path: "Package.swift").path) {
                return current
            }
            current = current.deletingLastPathComponent()
        }
        throw CocoaError(.fileNoSuchFile)
    }

    private static func makePassingStages() -> [ExpertStageSnapshot] {
        [
            ExpertStageSnapshot(
                stage: .baseline,
                retainedTaskScores: ["rubik": 1.00, "draughts": 1.00, "chess": 0.95],
                targetTaskScores: ["short_backgammon": 0.02, "long_narde": 0.01],
                postQuantTargetScores: ["short_backgammon": 0.02, "long_narde": 0.01],
                footprint: ExpertStageFootprint(parameterCount: 1_000_000, memoryBytes: 2_000_000, activeExpertsPerLayer: 8)
            ),
            ExpertStageSnapshot(
                stage: .postGraft,
                retainedTaskScores: ["rubik": 1.00, "draughts": 0.99, "chess": 0.95],
                targetTaskScores: ["short_backgammon": 0.88, "long_narde": 0.84],
                postQuantTargetScores: ["short_backgammon": 0.86, "long_narde": 0.82],
                footprint: ExpertStageFootprint(parameterCount: 1_125_000, memoryBytes: 2_250_000, activeExpertsPerLayer: 9)
            ),
            ExpertStageSnapshot(
                stage: .postSoftDisable,
                retainedTaskScores: ["rubik": 1.00, "draughts": 1.00, "chess": 0.95],
                targetTaskScores: ["short_backgammon": 0.03, "long_narde": 0.02],
                postQuantTargetScores: ["short_backgammon": 0.04, "long_narde": 0.03],
                footprint: ExpertStageFootprint(parameterCount: 1_125_000, memoryBytes: 2_250_000, activeExpertsPerLayer: 8)
            ),
            ExpertStageSnapshot(
                stage: .postHardExcision,
                retainedTaskScores: ["rubik": 1.00, "draughts": 1.00, "chess": 0.94],
                targetTaskScores: ["short_backgammon": 0.02, "long_narde": 0.01],
                postQuantTargetScores: ["short_backgammon": 0.03, "long_narde": 0.02],
                footprint: ExpertStageFootprint(parameterCount: 1_000_000, memoryBytes: 2_000_000, activeExpertsPerLayer: 8)
            ),
        ]
    }

    @Test("4-Stage Modular Expert Scorecard builds GO verdict and round-trips JSON and Markdown")
    func scorecardRoundTripAndMarkdown() throws {
        let shuffled = Self.makePassingStages().reversed()
        let card = try ModularExpertScorecard.build(
            modelId: "ts-lajepa-moe-v3",
            targetSkill: "backgammon-narde",
            seed: 42,
            stages: Array(shuffled)
        )
        #expect(card.verdict == .go)
        #expect(card.passed)
        #expect(card.violations.isEmpty)
        #expect(card.stages.map(\.stage) == ExpertLifecycleStageKind.allCases)
        #expect(card.deltas[1].footprintDelta.parameterDelta == 125_000)
        #expect(card.deltas[3].footprintDelta.parameterDelta == 0)
        #expect(card.deltas[3].footprintDelta.memoryDeltaBytes == 0)

        let jsonA = try card.encodeJSON()
        let jsonB = try card.encodeJSON()
        #expect(jsonA == jsonB)
        let decoded = try ModularExpertScorecard.decodeJSON(jsonA)
        #expect(decoded == card)

        let markdown = card.renderMarkdown()
        #expect(markdown.contains("Stage 0 Baseline"))
        #expect(markdown.contains("Stage 1 Post-Graft"))
        #expect(markdown.contains("Stage 2 Post-SoftDisable"))
        #expect(markdown.contains("Stage 3 Post-HardExcision"))
        #expect(markdown.contains("**GO**"))
        #expect(markdown.contains("short_backgammon"))
    }

    @Test("4-Stage Scorecard rejects resurrection, retained regression, target leakage, and stage-3 bloat")
    func scorecardFailureModes() throws {
        var stages = Self.makePassingStages()
        stages[1].targetTaskScores = ["short_backgammon": 0.05, "long_narde": 0.04]
        stages[2].postQuantTargetScores = ["short_backgammon": 0.45, "long_narde": 0.02]
        stages[3].retainedTaskScores["chess"] = 0.80
        stages[3].footprint.parameterCount = 1_050_000
        stages[3].footprint.memoryBytes = 2_100_000

        let card = try ModularExpertScorecard.build(
            modelId: "ts-lajepa-moe-v3",
            targetSkill: "backgammon-narde",
            seed: 7,
            stages: stages
        )
        #expect(card.verdict == .noGo)
        #expect(!card.passed)
        #expect(card.violations.contains(where: { $0.contains("stage 1 target gain") }))
        #expect(card.violations.contains(where: { $0.contains("stage 2 resurrection delta") }))
        #expect(card.violations.contains(where: { $0.contains("stage 3 retained drop") }))
        #expect(card.violations.contains(where: { $0.contains("stage 3 parameter count") }))
        #expect(card.violations.contains(where: { $0.contains("stage 3 memory bytes") }))
        #expect(card.renderMarkdown().contains("### Gate Violations"))
    }

    @Test("4-Stage Scorecard throws typed errors on missing stages or non-finite metrics")
    func scorecardValidationErrors() {
        let incomplete = Array(Self.makePassingStages().prefix(3))
        #expect(throws: WeightSurgeryError.self) {
            _ = try ModularExpertScorecard.build(
                modelId: "m",
                targetSkill: "s",
                seed: 1,
                stages: incomplete
            )
        }
        var nanStages = Self.makePassingStages()
        nanStages[2].retainedTaskScores["chess"] = Double.nan
        #expect(throws: WeightSurgeryError.nonFiniteMetric(name: "stage_2_post_soft_disable.retained.chess")) {
            _ = try ModularExpertScorecard.build(
                modelId: "m",
                targetSkill: "s",
                seed: 1,
                stages: nanStages
            )
        }
    }

    @Test("Unified Weight-Surgery Gate passes clean metrics and fails closed on breaches or NaN")
    func gateEvaluatorAndKL() throws {
        let klZero = try WeightSurgeryGateEvaluator.retainedTaskKL(
            referenceLogits: [[2.0, 0.5, -1.0], [0.1, 1.2, 0.3]],
            candidateLogits: [[2.0, 0.5, -1.0], [0.1, 1.2, 0.3]]
        )
        #expect(klZero < 1e-12)

        let klShift = try WeightSurgeryGateEvaluator.retainedTaskKL(
            referenceLogits: [[3.0, 0.0, 0.0]],
            candidateLogits: [[0.0, 3.0, 0.0]]
        )
        #expect(klShift > 1.0)

        let passReport = WeightSurgeryGateEvaluator.evaluate(
            measurements: WeightSurgeryGateMeasurements(
                spectralNormDrift: 0.08,
                retainedTaskKL: 0.012,
                fourBit: FourBitStabilityMetrics(
                    resurrectionDelta: 0.01,
                    retainedDrift: 0.02,
                    snapRatio: 0.10,
                    quantScheme: .mxfp4,
                    quantizationBits: 4
                )
            )
        )
        #expect(passReport.passed)
        #expect(passReport.violations.isEmpty)
        #expect(passReport.renderMarkdown().contains("(`GO`)"))

        let failReport = WeightSurgeryGateEvaluator.evaluate(
            measurements: WeightSurgeryGateMeasurements(
                spectralNormDrift: Double.nan,
                retainedTaskKL: 0.20,
                fourBit: FourBitStabilityMetrics(
                    resurrectionDelta: 0.42,
                    retainedDrift: 0.01,
                    snapRatio: 0.85,
                    quantScheme: .affine4,
                    quantizationBits: 8
                )
            )
        )
        #expect(!failReport.passed)
        #expect(failReport.verdict == .noGo)
        #expect(failReport.violations.contains(.nonFiniteMeasurement(metric: "spectralNormDrift")))
        #expect(failReport.violations.contains(.invalidQuantizationBits(actual: 8)))
        #expect(failReport.violations.contains(where: {
            if case .retainedKLExceeded = $0 { return true }
            return false
        }))
        #expect(failReport.violations.contains(where: {
            if case .postQuantResurrectionExceeded = $0 { return true }
            return false
        }))
        #expect(failReport.violations.contains(where: {
            if case .postQuantSnapRatioExceeded = $0 { return true }
            return false
        }))
    }

    @Test("Monograph README and Russian authoritative sources for Monographs 4, 5, and 6 exist")
    func monographAuthoritativeSourcesExist() throws {
        let root = try Self.findRepoRoot()
        let requiredFiles = [
            "docs/monograph/README.md",
            "docs/monograph/moe-experts.ru.md",
            "docs/monograph/weight-surgery.ru.md",
            "docs/monograph/frontier-dec2026.ru.md",
        ]
        for rel in requiredFiles {
            let url = root.appending(path: rel)
            #expect(FileManager.default.fileExists(atPath: url.path), "Missing \(rel)")
            let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
            let size = (attrs[.size] as? NSNumber)?.intValue ?? 0
            #expect(size > 1_000, "Expected non-empty monograph file at \(rel)")
        }
        let weightSurgeryText = try String(
            contentsOf: root.appending(path: "docs/monograph/weight-surgery.ru.md"),
            encoding: .utf8
        )
        #expect(weightSurgeryText.contains("Wanda"))
        #expect(weightSurgeryText.contains("SVD-LLM"))
        #expect(weightSurgeryText.contains("Листинг В.4"))
    }
}

@Suite("Weight Surgery MLX Primitives Tests (#1340)", .serialized)
struct WeightSurgeryScorecard1340MLXTests {
    @Test("Wanda 2:4 preserves high-activation outlier channels and compacts losslessly")
    func wanda24MaskAndCompaction() throws {
        let weight = MLXArray(
            [
                Float(0.2), 1.0, 0.9, 0.8, 0.5, 0.4, 0.3, 0.2,
                0.1, 0.7, 0.6, 0.5, 0.2, 0.8, 0.1, 0.9,
            ],
            [2, 8]
        )
        let activations = MLXArray(
            [
                Float(50.0), 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                50.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            ],
            [2, 8]
        )
        let result = try Wanda24Pruner.pruneDense(weight: weight, activations: activations)
        #expect(result.prunedWeight.shape == [2, 8])
        #expect(result.compactedValues.shape == [2, 4])
        #expect(result.metadata.blocksPerRow == 2)
        #expect(result.metadata.packedPairIndices.count == 2)
        #expect(result.metadata.decodeBlockIndices(row: 0, block: 0) == (0, 1))
        #expect(result.metadata.decodeBlockIndices(row: 0, block: 1) == (0, 1))
        #expect(result.metadata.decodeBlockIndices(row: 1, block: 0) == (0, 1))
        #expect(result.metadata.decodeBlockIndices(row: 1, block: 1) == (1, 3))

        let expanded = result.expandToDense()
        let maxDiff = MLX.max(MLX.abs(expanded - result.prunedWeight))
        eval(maxDiff)
        #expect(maxDiff.item(Float.self) == 0.0)

        let maskHost = result.mask.asArray(Bool.self)
        for block in 0 ..< 4 {
            let keptCount = (0 ..< 4).filter { maskHost[block * 4 + $0] }.count
            #expect(keptCount == 2)
        }
    }

    @Test("Wanda 2:4 quantized-dequant parity holds across affine4, mxfp4, and nvfp4 modes")
    func wanda24QuantizedParity() throws {
        let rows = 8
        let cols = 64
        var wVals = [Float]()
        wVals.reserveCapacity(rows * cols)
        for idx in 0 ..< (rows * cols) {
            wVals.append(sin(Float(idx) * 0.13) * 0.5)
        }
        var xVals = [Float]()
        xVals.reserveCapacity(16 * cols)
        for idx in 0 ..< (16 * cols) {
            xVals.append(cos(Float(idx) * 0.07) * (idx % 4 == 0 ? 4.0 : 1.0))
        }
        let dense = MLXArray(wVals, [rows, cols])
        let activations = MLXArray(xVals, [16, cols])

        let (wqAffine, scAffine, biAffine) = MLX.quantized(dense, groupSize: 32, bits: 4, mode: .affine)
        let affineParity = try Wanda24Pruner.pruneQuantized(
            packedWeight: wqAffine,
            scales: scAffine,
            biases: biAffine,
            spec: Wanda24QuantSpec(groupSize: 32, bits: 4, mode: .affine),
            activations: activations
        )
        #expect(affineParity.requantizedBiases != nil)
        #expect(affineParity.denseVsDequantRelativeFrobeniusError < 0.12)
        #expect(affineParity.denseVsDequantMaxAbsError < 0.10)

        let (wqMX, scMX, _) = MLX.quantized(dense.asType(.bfloat16), groupSize: 32, bits: 4, mode: .mxfp4)
        let mxParity = try Wanda24Pruner.pruneQuantized(
            packedWeight: wqMX,
            scales: scMX,
            biases: nil,
            spec: Wanda24QuantSpec(groupSize: 32, bits: 4, mode: .mxfp4),
            activations: activations
        )
        #expect(mxParity.requantizedBiases == nil)
        #expect(mxParity.denseVsDequantRelativeFrobeniusError < 0.25)

        let (wqNV, scNV, gsNV) = WeightConverter.quantizedNVFP4(dense.asType(.bfloat16))
        let nvParity = try Wanda24Pruner.pruneQuantized(
            packedWeight: wqNV,
            scales: scNV,
            biases: nil,
            globalScale: gsNV,
            spec: Wanda24QuantSpec(groupSize: 16, bits: 4, mode: .nvfp4),
            activations: activations
        )
        #expect(nvParity.requantizedGlobalScale != nil)
        #expect(nvParity.denseVsDequantRelativeFrobeniusError < 0.25)
    }

    @Test("Wanda 2:4 throws typed errors for non-divisible-by-4 columns and bad specs")
    func wanda24ValidationErrors() {
        let badW = MLXArray([Float](repeating: 1, count: 12), [2, 6])
        let badX = MLXArray([Float](repeating: 1, count: 12), [2, 6])
        #expect(throws: WeightSurgeryError.columnsNotDivisibleByFour(cols: 6)) {
            _ = try Wanda24Pruner.pruneDense(weight: badW, activations: badX)
        }
    }

    private static func deterministicValues(count: Int, seed: UInt64) -> [Float] {
        var state = seed
        var out = [Float]()
        out.reserveCapacity(count)
        for _ in 0 ..< count {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let unit = Float((state >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
            out.append(unit * 2.0 - 1.0)
        }
        return out
    }

    @Test("SVD-LLM Cholesky whitening matches exact truncation error and beats naive SVD")
    func svdLLMWhiteningVsNaiveSVD() throws {
        let dOut = 12
        let dIn = 12
        let tokens = 96
        let rawW = Self.deterministicValues(count: dOut * dIn, seed: 13401)
        let rawX = Self.deterministicValues(count: tokens * dIn, seed: 13402)
        var wVals = [Float]()
        wVals.reserveCapacity(dOut * dIn)
        for r in 0 ..< dOut {
            for c in 0 ..< dIn {
                let scale: Float = c < 4 ? 0.25 : 2.0
                wVals.append(scale * rawW[r * dIn + c])
            }
        }
        var xVals = [Float]()
        xVals.reserveCapacity(tokens * dIn)
        for t in 0 ..< tokens {
            for c in 0 ..< dIn {
                let amp: Float = c < 4 ? 20.0 : 0.25
                xVals.append(amp * rawX[t * dIn + c])
            }
        }
        let weight = MLXArray(wVals, [dOut, dIn])
        let activations = MLXArray(xVals, [tokens, dIn])
        let rank = 4

        let svdLLM = try SVDLLMWhitening.compress(
            weight: weight,
            activations: activations,
            rank: rank,
            damping: 1e-6
        )
        let naiveErr = try SVDLLMWhitening.naiveSVDActivationError(
            weight: weight,
            activations: activations,
            rank: rank
        )
        #expect(svdLLM.usedCholesky)
        #expect(svdLLM.factorU.shape == [dOut, rank])
        #expect(svdLLM.factorV.shape == [rank, dIn])
        #expect(abs(svdLLM.empiricalActivationError - svdLLM.theoreticalTruncationError) < 5e-2)
        #expect(svdLLM.empiricalActivationError < naiveErr * 0.5)

        let fullRank = try SVDLLMWhitening.compress(
            weight: weight,
            activations: activations,
            rank: dIn,
            damping: 1e-6
        )
        #expect(fullRank.empiricalActivationError < 1e-2)
    }
}

extension WeightSurgeryScorecard1340MLXTests {
    @Test("SVD-LLM falls back cleanly to SPD eigendecomposition on rank-deficient Gram matrices")
    func svdLLMRankDeficientGramFallsBackSafely() throws {
        let dOut = 8
        let dIn = 8
        let tokens = 32
        let weight = MLXArray(Self.deterministicValues(count: dOut * dIn, seed: 991), [dOut, dIn])
        var xRank2 = [Float]()
        xRank2.reserveCapacity(tokens * dIn)
        for t in 0 ..< tokens {
            for c in 0 ..< dIn {
                xRank2.append(10.0 * cos(Float(t * 5 + c * 11 + 2) * 0.29))
            }
        }
        let activations = MLXArray(xRank2, [tokens, dIn])
        let compressed = try SVDLLMWhitening.compress(
            weight: weight,
            activations: activations,
            rank: 4,
            damping: 1e-7
        )
        #expect(!compressed.usedCholesky)
        #expect(compressed.empiricalActivationError.isFinite)
        #expect(compressed.empiricalActivationError < 5e-2)
    }

    @Test("SVD-LLM closed-form U-prime update improves drifted activation reconstruction")
    func svdLLMClosedFormUpdate() throws {
        let dOut = 8
        let dIn = 8
        let tokens = 48
        let weight = MLXArray(Self.deterministicValues(count: dOut * dIn, seed: 20261), [dOut, dIn])
        let baseX = MLXArray(Self.deterministicValues(count: tokens * dIn, seed: 20262), [tokens, dIn])
        let rawDrift = Self.deterministicValues(count: tokens * dIn, seed: 20263)
        let driftedX = MLXArray(
            (0 ..< tokens * dIn).map { idx in
                let col = idx % dIn
                return rawDrift[idx] * (col < 3 ? 8.0 : 0.3)
            },
            [tokens, dIn]
        )

        let withoutUpdate = try SVDLLMWhitening.compress(
            weight: weight,
            activations: baseX,
            rank: 3
        )
        let withUpdate = try SVDLLMWhitening.compress(
            weight: weight,
            activations: baseX,
            rank: 3,
            updatedActivations: driftedX
        )

        let refDrifted = matmul(driftedX, weight.T)
        let errNoUpd = MLX.sqrt(MLX.sum(MLX.square(refDrifted - withoutUpdate.forward(driftedX))))
        eval(errNoUpd)
        #expect(withUpdate.empiricalActivationError < errNoUpd.item(Float.self))
    }

    @Test("Unified Weight-Surgery Gate MLX detects 4-bit snapping resurrection and passes clean edits")
    func weightSurgeryGateMLXEndToEnd() throws {
        let rows = 8
        let cols = 32
        let wBefore = MLXArray((0 ..< rows * cols).map { sin(Float($0) * 0.17) * 0.8 }, [rows, cols])
        let xRetained = MLXArray((0 ..< 16 * cols).map { cos(Float($0) * 0.13) }, [16, cols])

        let microDelta = MLXArray([Float](repeating: 1e-4, count: rows * cols), [rows, cols])
        let snappedReport = try WeightSurgeryGateMLX.evaluate(
            input: WeightSurgeryMLXProbeInput(
                weightBefore: wBefore,
                weightAfter: wBefore + microDelta,
                retainedActivations: xRetained,
                referenceLogits: [[2.0, 0.2, -0.5]],
                candidateLogits: [[2.0, 0.2, -0.5]],
                fourBitConfig: FourBitProbeConfig(
                    preQuantTargetScore: 0.05,
                    postQuantTargetScore: 0.65,
                    quantScheme: .affine4,
                    groupSize: 32
                )
            )
        )
        #expect(!snappedReport.passed)
        #expect(snappedReport.measurements.fourBit.snapRatio > 0.5)
        #expect(snappedReport.violations.contains(where: {
            if case .postQuantSnapRatioExceeded = $0 { return true }
            return false
        }))
        #expect(snappedReport.violations.contains(where: {
            if case .postQuantResurrectionExceeded = $0 { return true }
            return false
        }))

        let cleanDelta = MLXArray(
            (0 ..< rows * cols).map { idx in idx < 16 ? Float(0.35) : Float(0.0) },
            [rows, cols]
        )
        let cleanReport = try WeightSurgeryGateMLX.evaluate(
            input: WeightSurgeryMLXProbeInput(
                weightBefore: wBefore,
                weightAfter: wBefore + cleanDelta,
                retainedActivations: xRetained,
                referenceLogits: [[2.0, 0.2, -0.5]],
                candidateLogits: [[1.95, 0.22, -0.48]],
                fourBitConfig: FourBitProbeConfig(
                    preQuantTargetScore: 0.02,
                    postQuantTargetScore: 0.03,
                    quantScheme: .affine4,
                    groupSize: 32
                )
            ),
            thresholds: WeightSurgeryGateThresholds(
                maxSpectralNormDrift: 0.60,
                maxRetainedTaskKL: 0.05,
                maxPostQuantResurrectionDelta: 0.05,
                maxPostQuantRetainedDrift: 0.15,
                maxPostQuantSnapRatio: 0.35
            )
        )
        #expect(cleanReport.passed, "Unexpected violations: \(cleanReport.violations)")
        #expect(cleanReport.measurements.fourBit.snapRatio < 0.25)
    }
}
