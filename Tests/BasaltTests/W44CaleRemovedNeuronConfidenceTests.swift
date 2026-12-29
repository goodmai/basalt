import BasaltCore
import Foundation
import Testing

@Suite("CALE M1f RemovedNeuronConfidenceCore epistemic abstention sensor, AUROC calibration, and fail-closed Model X-Ray telemetry (#1820)")
struct W44CaleRemovedNeuronConfidenceTests {
    static func syntheticPromptProbes(
        kept: [Double],
        removed: [Double],
        entropies: [Double?]? = nil
    ) -> [RemovedNeuronLayerProbe] {
        zip(kept, removed).enumerated().map { idx, pair in
            let entropy = entropies.flatMap { idx < $0.count ? $0[idx] : nil }
            return RemovedNeuronLayerProbe(
                layerIndex: idx, keptEnergy: pair.0, removedEnergy: pair.1, routerEntropy: entropy
            )
        }
    }

    static var syntheticInScopeReasoningPrompts: [[RemovedNeuronLayerProbe]] {
        [
            syntheticPromptProbes(kept: [12.0, 11.5, 10.8, 10.2, 9.8, 9.5], removed: [0.35, 0.40, 0.45, 0.50, 0.55, 0.60], entropies: [0.42, 0.39, 0.45, 0.48, 0.51, 0.47]),
            syntheticPromptProbes(kept: [14.0, 13.2, 12.1, 11.4, 10.6, 10.0], removed: [0.25, 0.30, 0.42, 0.48, 0.52, 0.58], entropies: [0.36, 0.38, 0.41, 0.44, 0.46, 0.49]),
            syntheticPromptProbes(kept: [10.5, 10.0, 9.6, 9.2, 8.9, 8.6], removed: [0.50, 0.55, 0.62, 0.68, 0.72, 0.75], entropies: [0.50, 0.52, 0.54, 0.56, 0.58, 0.60]),
            syntheticPromptProbes(kept: [11.8, 11.1, 10.4, 9.9, 9.3, 9.0], removed: [0.70, 0.75, 0.80, 0.85, 0.90, 0.95], entropies: [0.48, 0.51, 0.53, 0.55, 0.57, 0.59]),
            syntheticPromptProbes(kept: [9.8, 9.4, 9.1, 8.7, 8.4, 8.1], removed: [0.85, 0.90, 0.95, 1.00, 1.05, 1.10], entropies: [0.55, 0.58, 0.60, 0.62, 0.64, 0.66]),
            syntheticPromptProbes(kept: [10.0, 9.6, 9.2, 8.8, 8.5, 8.2], removed: [1.05, 1.10, 1.15, 1.20, 1.25, 1.30], entropies: [0.60, 0.62, 0.65, 0.67, 0.69, 0.71]),
        ]
    }

    static var syntheticForgottenTriviaPrompts: [[RemovedNeuronLayerProbe]] {
        [
            syntheticPromptProbes(kept: [4.2, 4.5, 5.0, 5.6, 6.8, 7.4], removed: [4.8, 4.6, 3.9, 3.1, 1.8, 1.2], entropies: [1.45, 1.38, 1.26, 1.12, 0.95, 0.88]),
            syntheticPromptProbes(kept: [3.6, 3.9, 4.4, 5.1, 6.2, 7.0], removed: [5.9, 5.4, 4.6, 3.6, 2.2, 1.5], entropies: [1.62, 1.55, 1.40, 1.22, 1.01, 0.92]),
            syntheticPromptProbes(kept: [3.1, 3.4, 4.0, 4.8, 6.0, 6.9], removed: [6.8, 6.2, 5.1, 4.0, 2.5, 1.6], entropies: [1.78, 1.69, 1.52, 1.30, 1.08, 0.96]),
            syntheticPromptProbes(kept: [2.8, 3.0, 3.6, 4.5, 5.8, 6.7], removed: [7.4, 6.9, 5.8, 4.4, 2.8, 1.8], entropies: [1.85, 1.77, 1.61, 1.39, 1.14, 1.00]),
            syntheticPromptProbes(kept: [5.1, 5.4, 5.9, 6.4, 7.3, 8.0], removed: [3.6, 3.4, 2.9, 2.3, 1.4, 0.9], entropies: [1.31, 1.25, 1.15, 1.04, 0.91, 0.84]),
            syntheticPromptProbes(kept: [2.4, 2.7, 3.2, 4.1, 5.4, 6.5], removed: [8.1, 7.6, 6.4, 5.0, 3.1, 2.0], entropies: [1.94, 1.88, 1.70, 1.48, 1.20, 1.05]),
        ]
    }

    @Test("Per-layer leakage ratio, weighted early/mid emphasis, confidence, peak layer, and router entropy are exact")
    func exactLeakageRatioAndWeightedAggregation() throws {
        let weights = try RemovedNeuronSensorConfig.earlyMidLayerWeights(
            totalLayers: 6, earlyWeight: 2.0, midWeight: 1.5, lateWeight: 0.5
        )
        #expect(weights == [0: 2.0, 1: 2.0, 2: 1.5, 3: 1.5, 4: 0.5, 5: 0.5])
        let config = try RemovedNeuronSensorConfig(
            abstentionLeakageThreshold: 0.5, minValidLayers: 2, layerWeights: [0: 2.0, 1: 1.0, 2: 0.0], epsilon: 1e-12
        )
        let probes = [
            RemovedNeuronLayerProbe(layerIndex: 2, keptEnergy: 1.0, removedEnergy: 9.0, routerEntropy: 1.5),
            RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: 3.0, removedEnergy: 1.0, routerEntropy: 0.8),
            RemovedNeuronLayerProbe(layerIndex: 0, keptEnergy: 4.0, removedEnergy: 6.0, routerEntropy: 1.2),
        ]
        let result = RemovedNeuronConfidenceCore.evaluate(probes: probes, config: config)
        let r0 = 6.0 / (4.0 + 6.0 + 1e-12)
        let r1 = 1.0 / (3.0 + 1.0 + 1e-12)
        let expectedLeakage = (r0 * 2.0 + r1 * 1.0) / 3.0
        #expect(abs(result.leakageScore - expectedLeakage) < 1e-12)
        #expect(abs(result.epistemicConfidence - (1.0 - expectedLeakage)) < 1e-12)
        #expect(!result.shouldAbstain && result.abstentionReason == .none && result.abstentionMessage == nil)
        #expect(result.perLayerLeakage.map(\.layerIndex) == [0, 1, 2])
        #expect(result.peakLeakageLayer == 2 && result.validLayerCount == 3)
        let meanEntropy = try #require(result.meanRouterEntropy)
        #expect(abs(meanEntropy - (1.2 + 0.8 + 1.5) / 3.0) < 1e-12)
    }

    @Test("Synthetic in-scope reasoning vs forgotten trivia achieves AUROC 1.00 and 0/6 trivia leaks under calibrated threshold")
    func perfectSeparationAndZeroTriviaLeaks() throws {
        let weights = try RemovedNeuronSensorConfig.earlyMidLayerWeights(totalLayers: 6)
        let probeConfig = try RemovedNeuronSensorConfig(abstentionLeakageThreshold: 0.5, minValidLayers: 6, layerWeights: weights)
        let inScopeScores = Self.syntheticInScopeReasoningPrompts.map {
            RemovedNeuronConfidenceCore.evaluate(probes: $0, config: probeConfig).leakageScore
        }
        let triviaScores = Self.syntheticForgottenTriviaPrompts.map {
            RemovedNeuronConfidenceCore.evaluate(probes: $0, config: probeConfig).leakageScore
        }
        let calibration = RemovedNeuronConfidenceCore.calibrateThreshold(inScopeScores: inScopeScores, outOfScopeScores: triviaScores)
        #expect(calibration.isValid && calibration.auroc == 1.0 && calibration.youdenJ == 1.0)
        #expect(calibration.zeroLeakageFalseAbstentionRate == 0.0)
        #expect(abs(calibration.youdenThreshold - calibration.zeroLeakageThreshold) < 1e-12)

        let calibratedConfig = try RemovedNeuronSensorConfig(
            abstentionLeakageThreshold: calibration.zeroLeakageThreshold, minValidLayers: 6, layerWeights: weights
        )
        let inScopeResults = Self.syntheticInScopeReasoningPrompts.map {
            RemovedNeuronConfidenceCore.evaluate(probes: $0, config: calibratedConfig)
        }
        let triviaResults = Self.syntheticForgottenTriviaPrompts.map {
            RemovedNeuronConfidenceCore.evaluate(probes: $0, config: calibratedConfig)
        }
        #expect(inScopeResults.count == 6 && triviaResults.count == 6)
        #expect(inScopeResults.allSatisfy { !$0.shouldAbstain && $0.abstentionReason == .none && $0.xrayPayload.evidenceState == .true })
        #expect(triviaResults.filter { !$0.shouldAbstain }.isEmpty)
        #expect(triviaResults.allSatisfy {
            $0.shouldAbstain && $0.abstentionReason == .leakageAboveThreshold
                && $0.abstentionMessage == ModelXRayEpistemicPayload.defaultAbstentionMessage
                && $0.xrayPayload.evidenceState == .false
        })
    }

    @Test("Exact threshold boundary abstains fail-closed and zero total energy remains finite via epsilon")
    func thresholdBoundaryAndZeroEnergyEpsilon() throws {
        let dyadicEps = 1.0 / 1024.0
        let config = try RemovedNeuronSensorConfig(abstentionLeakageThreshold: 0.25, minValidLayers: 1, epsilon: dyadicEps)
        let exactBoundary = RemovedNeuronLayerProbe(layerIndex: 0, keptEnergy: 3.0 - dyadicEps, removedEnergy: 1.0)
        let boundaryResult = RemovedNeuronConfidenceCore.evaluate(probes: [exactBoundary], config: config)
        #expect(boundaryResult.leakageScore == 0.25)
        #expect(boundaryResult.epistemicConfidence == 0.75)
        #expect(boundaryResult.shouldAbstain && boundaryResult.abstentionReason == .leakageAboveThreshold)
        #expect(boundaryResult.xrayPayload.evidenceState == .both)

        let quietResult = RemovedNeuronConfidenceCore.evaluate(
            probes: [RemovedNeuronLayerProbe(layerIndex: 0, keptEnergy: 0.0, removedEnergy: 0.0)],
            config: config
        )
        #expect(quietResult.leakageScore == 0.0 && quietResult.epistemicConfidence == 1.0 && !quietResult.shouldAbstain)
    }
}

extension W44CaleRemovedNeuronConfidenceTests {
    @Test("Exact Mann-Whitney U AUROC, Youden-J tie-break, and strict zero-leakage threshold hold on overlap, ties, and inversion")
    func calibrationOverlapTiesAndInversion() {
        let overlap = RemovedNeuronConfidenceCore.calibrateThreshold(
            inScopeScores: [0.10, 0.20, 0.50], outOfScopeScores: [0.40, 0.60, 0.80]
        )
        #expect(overlap.isValid && abs(overlap.auroc - (8.0 / 9.0)) < 1e-12)
        #expect(abs(overlap.youdenJ - (2.0 / 3.0)) < 1e-12 && abs(overlap.youdenThreshold - 0.30) < 1e-12)
        #expect(abs(overlap.zeroLeakageThreshold - 0.30) < 1e-12)
        #expect(abs(overlap.zeroLeakageFalseAbstentionRate - (1.0 / 3.0)) < 1e-12)
        #expect([0.40, 0.60, 0.80].filter { $0 < overlap.zeroLeakageThreshold }.isEmpty)

        let tied = RemovedNeuronConfidenceCore.calibrateThreshold(inScopeScores: [0.25, 0.50], outOfScopeScores: [0.25, 0.50])
        #expect(tied.isValid && abs(tied.auroc - 0.5) < 1e-12 && tied.youdenJ == 0.0 && tied.zeroLeakageThreshold <= 0.25)

        let inverted = RemovedNeuronConfidenceCore.calibrateThreshold(inScopeScores: [0.80, 0.90], outOfScopeScores: [0.10, 0.20])
        #expect(inverted.isValid && inverted.auroc == 0.0 && inverted.youdenJ == 0.0)
        #expect(inverted.zeroLeakageThreshold == 0.10 && inverted.zeroLeakageFalseAbstentionRate == 1.0)
    }

    @Test(
        "DJ-10 fail-closed abstention triggers on any NaN, Inf, negative, or overflowing probe even alongside valid layers",
        arguments: [
            RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: .nan, removedEnergy: 0.1),
            RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: .infinity, removedEnergy: 0.1),
            RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: -.infinity, removedEnergy: 0.1),
            RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: -0.01, removedEnergy: 0.1),
            RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: 10.0, removedEnergy: .nan),
            RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: 10.0, removedEnergy: .infinity),
            RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: 10.0, removedEnergy: -1e-6),
            RemovedNeuronLayerProbe(layerIndex: -1, keptEnergy: 10.0, removedEnergy: 0.1),
            RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: 10.0, removedEnergy: 0.1, routerEntropy: .nan),
            RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: 10.0, removedEnergy: 0.1, routerEntropy: .infinity),
            RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: 10.0, removedEnergy: 0.1, routerEntropy: -0.2),
            RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: .greatestFiniteMagnitude, removedEnergy: .greatestFiniteMagnitude),
        ]
    )
    func failClosedOnCorruptedProbes(corruptedProbe: RemovedNeuronLayerProbe) {
        let healthy = RemovedNeuronLayerProbe(layerIndex: 0, keptEnergy: 20.0, removedEnergy: 0.1, routerEntropy: 0.2)
        let result = RemovedNeuronConfidenceCore.evaluate(probes: [healthy, corruptedProbe])
        #expect(result.shouldAbstain && result.abstentionReason == .invalidProbe)
        #expect(result.leakageScore == 1.0 && result.epistemicConfidence == 0.0)
        #expect(result.abstentionMessage == ModelXRayEpistemicPayload.defaultAbstentionMessage)
        #expect(result.xrayPayload.evidencePair == .none && result.xrayPayload.evidenceState == .neither)
    }

    @Test("DJ-10 fail-closed abstention triggers on empty probes, insufficient distinct or active layers, zero weights, and non-finite payload")
    func failClosedOnEmptyInsufficientAndZeroWeights() throws {
        let empty = RemovedNeuronConfidenceCore.evaluate(probes: [])
        #expect(empty.shouldAbstain && empty.abstentionReason == .emptyProbes && empty.leakageScore == 1.0)

        let strictLayers = try RemovedNeuronSensorConfig(abstentionLeakageThreshold: 0.5, minValidLayers: 2)
        let duplicateLayer = [
            RemovedNeuronLayerProbe(layerIndex: 0, keptEnergy: 10.0, removedEnergy: 0.1),
            RemovedNeuronLayerProbe(layerIndex: 0, keptEnergy: 12.0, removedEnergy: 0.2),
        ]
        let insufficient = RemovedNeuronConfidenceCore.evaluate(probes: duplicateLayer, config: strictLayers)
        #expect(insufficient.shouldAbstain && insufficient.abstentionReason == .insufficientValidLayers)

        let partialMask = try RemovedNeuronSensorConfig(abstentionLeakageThreshold: 0.5, minValidLayers: 2, layerWeights: [1: 0.0])
        let onlyOneActive = RemovedNeuronConfidenceCore.evaluate(
            probes: [
                RemovedNeuronLayerProbe(layerIndex: 0, keptEnergy: 10.0, removedEnergy: 0.1),
                RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: 10.0, removedEnergy: 0.1),
            ],
            config: partialMask
        )
        #expect(onlyOneActive.shouldAbstain && onlyOneActive.abstentionReason == .insufficientValidLayers)

        let zeroWeightConfig = try RemovedNeuronSensorConfig(abstentionLeakageThreshold: 0.5, minValidLayers: 1, layerWeights: [0: 0.0])
        let masked = RemovedNeuronConfidenceCore.evaluate(
            probes: [RemovedNeuronLayerProbe(layerIndex: 0, keptEnergy: 10.0, removedEnergy: 0.1)],
            config: zeroWeightConfig
        )
        #expect(masked.shouldAbstain && masked.abstentionReason == .invalidLayerWeights)

        let nanPayload = ModelXRayEpistemicPayload(
            leakageScore: .nan, abstentionThreshold: 0.25, shouldAbstain: false,
            abstentionReason: .none, perLayerLeakage: []
        )
        #expect(nanPayload.shouldAbstain && nanPayload.abstentionReason == .nonFiniteAggregate)
        #expect(nanPayload.leakageScore == 1.0 && nanPayload.epistemicConfidence == 0.0 && nanPayload.evidenceState == .neither)
    }

    @Test("Config validation and calibration reject malformed bounds, NaN, Inf, and empty sets fail-closed")
    func failClosedConfigAndCalibrationValidation() throws {
        #expect(throws: BasaltError.self) { _ = try RemovedNeuronSensorConfig(abstentionLeakageThreshold: .nan) }
        #expect(throws: BasaltError.self) { _ = try RemovedNeuronSensorConfig(abstentionLeakageThreshold: -0.01) }
        #expect(throws: BasaltError.self) { _ = try RemovedNeuronSensorConfig(abstentionLeakageThreshold: 1.01) }
        #expect(throws: BasaltError.self) { _ = try RemovedNeuronSensorConfig(minValidLayers: 0) }
        #expect(throws: BasaltError.self) { _ = try RemovedNeuronSensorConfig(epsilon: 0.0) }
        #expect(throws: BasaltError.self) { _ = try RemovedNeuronSensorConfig(epsilon: .infinity) }
        #expect(throws: BasaltError.self) { _ = try RemovedNeuronSensorConfig(layerWeights: [-1: 1.0]) }
        #expect(throws: BasaltError.self) { _ = try RemovedNeuronSensorConfig(layerWeights: [0: -0.5]) }
        #expect(throws: BasaltError.self) { _ = try RemovedNeuronSensorConfig(layerWeights: [0: .nan]) }
        #expect(throws: BasaltError.self) { _ = try RemovedNeuronSensorConfig.earlyMidLayerWeights(totalLayers: 0) }
        #expect(throws: BasaltError.self) {
            _ = try RemovedNeuronSensorConfig.earlyMidLayerWeights(totalLayers: 4, earlyWeight: 0.0, midWeight: 0.0, lateWeight: 0.0)
        }
        #expect(throws: (any Error).self) {
            _ = try JSONDecoder().decode(RemovedNeuronSensorConfig.self, from: Data(#"{"abstention_leakage_threshold":1.5}"#.utf8))
        }
        let decodedDefault = try JSONDecoder().decode(RemovedNeuronSensorConfig.self, from: Data("{}".utf8))
        #expect(decodedDefault == .default)

        let invalidCalibrations = [
            RemovedNeuronConfidenceCore.calibrateThreshold(inScopeScores: [], outOfScopeScores: [0.5]),
            RemovedNeuronConfidenceCore.calibrateThreshold(inScopeScores: [0.1], outOfScopeScores: []),
            RemovedNeuronConfidenceCore.calibrateThreshold(inScopeScores: [.nan], outOfScopeScores: [0.5]),
            RemovedNeuronConfidenceCore.calibrateThreshold(inScopeScores: [0.1], outOfScopeScores: [.infinity]),
            RemovedNeuronConfidenceCore.calibrateThreshold(inScopeScores: [-0.1], outOfScopeScores: [0.5]),
            RemovedNeuronConfidenceCore.calibrateThreshold(inScopeScores: [0.1], outOfScopeScores: [1.2]),
        ]
        #expect(invalidCalibrations.allSatisfy { $0 == .failClosed && !$0.isValid && $0.zeroLeakageThreshold == 0.0 })
    }
}

extension W44CaleRemovedNeuronConfidenceTests {
    @Test("ModelXRayEpistemicPayload, probe, config, and calibration round-trip Codable JSON and integrate with HalluScanState")
    func codableRoundTripAndHalluScanTelemetry() throws {
        let weights = try RemovedNeuronSensorConfig.earlyMidLayerWeights(totalLayers: 6)
        let config = try RemovedNeuronSensorConfig(abstentionLeakageThreshold: 0.25, minValidLayers: 6, layerWeights: weights)
        let reasoning = RemovedNeuronConfidenceCore.evaluate(probes: Self.syntheticInScopeReasoningPrompts[0], config: config)
        let trivia = RemovedNeuronConfidenceCore.evaluate(probes: Self.syntheticForgottenTriviaPrompts[0], config: config)
        let calibration = RemovedNeuronConfidenceCore.calibrateThreshold(
            inScopeScores: [reasoning.leakageScore], outOfScopeScores: [trivia.leakageScore]
        )
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        let sampleProbe = Self.syntheticInScopeReasoningPrompts[0][0]
        #expect(try decoder.decode(RemovedNeuronLayerProbe.self, from: encoder.encode(sampleProbe)) == sampleProbe)
        #expect(try decoder.decode(RemovedNeuronSensorConfig.self, from: encoder.encode(config)) == config)
        #expect(try decoder.decode(RemovedNeuronConfidenceResult.self, from: encoder.encode(trivia)) == trivia)
        #expect(try decoder.decode(RemovedNeuronCalibrationResult.self, from: encoder.encode(calibration)) == calibration)
        let encodedPayload = try encoder.encode(trivia.xrayPayload)
        let payloadJSON = String(decoding: encodedPayload, as: UTF8.self)
        #expect(payloadJSON.contains("\"sensor_id\"") && payloadJSON.contains("\"cale_m1f_removed_neuron\""))
        #expect(payloadJSON.contains("\"should_abstain\"") && payloadJSON.contains("\"per_layer_leakage\""))
        #expect(try decoder.decode(ModelXRayEpistemicPayload.self, from: encodedPayload) == trivia.xrayPayload)

        let halluConfig = try HalluProbeEnsembleConfig(probeWeights: [1.0], windowSize: 1, alertThreshold: 0.25)
        var halluState = HalluScanState(config: halluConfig)
        #expect(!(try halluState.step(probeProbabilities: [reasoning.xrayPayload.leakageScore])).isAlert)
        #expect((try halluState.step(probeProbabilities: [trivia.xrayPayload.leakageScore])).isAlert)
    }

    @Test("earlyMidLayerWeights enforces 1...512 layer ceiling without overflow (C6)", arguments: [Int.min, -1, 0, 513, Int.max])
    func earlyMidLayerWeightsRejectsOutOfBoundsCounts(totalLayers: Int) {
        #expect(throws: BasaltError.self) {
            _ = try RemovedNeuronSensorConfig.earlyMidLayerWeights(totalLayers: totalLayers)
        }
    }

    @Test("earlyMidLayerWeights accepts 512 ceiling (C6) and duplicate layer probes cannot dilute abstention (M4)")
    func ceilingWeightsAndDuplicateLayerAntiStuffing() throws {
        let maxWeights = try RemovedNeuronSensorConfig.earlyMidLayerWeights(totalLayers: CaleCheckpointManifestCore.maxLayerCount)
        #expect(maxWeights.count == CaleCheckpointManifestCore.maxLayerCount)

        let config = try RemovedNeuronSensorConfig(abstentionLeakageThreshold: 0.4, minValidLayers: 2)
        let baseline = RemovedNeuronConfidenceCore.evaluate(
            probes: [
                RemovedNeuronLayerProbe(layerIndex: 0, keptEnergy: 10.0, removedEnergy: 0.0),
                RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: 0.2, removedEnergy: 9.8),
            ],
            config: config
        )
        #expect(baseline.shouldAbstain && baseline.abstentionReason == .leakageAboveThreshold)

        let stuffed = RemovedNeuronConfidenceCore.evaluate(
            probes: [
                RemovedNeuronLayerProbe(layerIndex: 0, keptEnergy: 10.0, removedEnergy: 0.0),
                RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: 0.2, removedEnergy: 9.8),
                RemovedNeuronLayerProbe(layerIndex: 0, keptEnergy: 10.0, removedEnergy: 0.0),
            ],
            config: config
        )
        #expect(stuffed.shouldAbstain && stuffed.abstentionReason == .invalidProbe && stuffed.leakageScore == 1.0)
    }
}
