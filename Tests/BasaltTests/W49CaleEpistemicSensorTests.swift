import BasaltCore
import BasaltInference
import BasaltServer
import Darwin
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import NIOCore
import Testing

@Suite("Wave 49 CALE M1f Removed-Neuron X-Ray Sensor, PHOTON Pivot-Recovery Bridge, and Epistemic REST Route (#1820)", .serialized)
struct W49CaleEpistemicSensorTests {
    private static func makeTempRoot() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appending(path: "basalt-w49-cale-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private static func makeSixLayerCaptures(
        keptMagnitudes: [Float],
        removedMagnitudes: [Float],
        maskAsInt32: Bool = false
    ) -> [RemovedNeuronLayerActivation] {
        let mask: MLXArray = maskAsInt32
            ? MLXArray([Int32(1), Int32(1), Int32(0), Int32(0)])
            : MLXArray([true, true, false, false])
        return zip(keptMagnitudes, removedMagnitudes).enumerated().map { layerIndex, pair in
            let row: [Float] = [pair.0, pair.0, pair.1, pair.1]
            let activations = MLXArray(row + row).reshaped([2, 4])
            let logits = MLXArray([Float(1.0), Float(0.0), Float(0.0), Float(0.0)]).reshaped([1, 4])
            return RemovedNeuronLayerActivation(
                layerIndex: layerIndex,
                activations: activations,
                keptMask: mask,
                routerLogits: logits
            )
        }
    }

    @Test("RemovedNeuronXRaySensor separates in-domain vs out-of-domain activations, matches Bool and Int32 masks, and promotes FP16 to FP32")
    func inDomainVersusOutOfDomainAndMaskParity() throws {
        let config = try RemovedNeuronSensorConfig(abstentionLeakageThreshold: 0.25, minValidLayers: 6)
        let inDomainBool = Self.makeSixLayerCaptures(
            keptMagnitudes: [4.0, 4.0, 3.5, 3.5, 3.0, 3.0],
            removedMagnitudes: [0.2, 0.2, 0.3, 0.3, 0.4, 0.4],
            maskAsInt32: false
        )
        let inDomainInt = Self.makeSixLayerCaptures(
            keptMagnitudes: [4.0, 4.0, 3.5, 3.5, 3.0, 3.0],
            removedMagnitudes: [0.2, 0.2, 0.3, 0.3, 0.4, 0.4],
            maskAsInt32: true
        )
        let boolReport = RemovedNeuronXRaySensor.evaluate(captures: inDomainBool, config: config)
        let intReport = RemovedNeuronXRaySensor.evaluate(captures: inDomainInt, config: config)

        #expect(!boolReport.shouldAbstain)
        #expect(boolReport.abstentionReason == .none)
        #expect(boolReport.leakageRatio < 0.05)
        #expect(boolReport.layerProbes.count == 6)
        #expect(abs(boolReport.leakageRatio - intReport.leakageRatio) < 1e-12)
        #expect(boolReport.layerProbes == intReport.layerProbes)

        let exps = [exp(1.0), 1.0, 1.0, 1.0]
        let sumExp = exps.reduce(0.0, +)
        let expectedEntropy = exps.reduce(0.0) { $0 - ($1 / sumExp) * log($1 / sumExp) }
        let firstEntropy = try #require(boolReport.layerProbes.first?.routerEntropy)
        #expect(abs(firstEntropy - expectedEntropy) < 1e-5)

        let outOfDomain = Self.makeSixLayerCaptures(
            keptMagnitudes: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            removedMagnitudes: [3.8, 3.6, 3.2, 2.8, 2.4, 2.0]
        )
        let oodReport = RemovedNeuronXRaySensor.evaluate(captures: outOfDomain, config: config)
        #expect(oodReport.shouldAbstain)
        #expect(oodReport.abstentionReason == .leakageAboveThreshold)
        #expect(oodReport.leakageRatio > 0.75)
        #expect(oodReport.xrayPayload.abstentionMessage == ModelXRayEpistemicPayload.defaultAbstentionMessage)

        let largeFP16 = MLXArray([Float(400.0), Float(400.0), Float(20.0), Float(20.0)]).asType(.float16)
        let fp16Probe = try RemovedNeuronXRaySensor.probeLayer(
            layerIndex: 0,
            activations: largeFP16,
            keptMask: MLXArray([true, true, false, false])
        )
        #expect(fp16Probe.keptEnergy.isFinite)
        #expect(abs(fp16Probe.keptEnergy - 320_000.0) < 1e-1)
        #expect(abs(fp16Probe.removedEnergy - 800.0) < 1e-1)

        let decoded = try JSONDecoder().decode(RemovedNeuronXRayReport.self, from: try JSONEncoder().encode(oodReport))
        #expect(decoded == oodReport)
    }

    @Test("Early/mid layer weighting amplifies early leakage above uniform average and matches explicit earlyMidLayerWeights config")
    func earlyMidLayerWeightingEmphasis() throws {
        let earlyHigh = Self.makeSixLayerCaptures(
            keptMagnitudes: [1.0, 1.0, 2.0, 2.0, 4.0, 4.0],
            removedMagnitudes: [3.0, 3.0, 1.0, 1.0, 0.2, 0.2]
        )
        let lateHigh = Self.makeSixLayerCaptures(
            keptMagnitudes: [4.0, 4.0, 2.0, 2.0, 1.0, 1.0],
            removedMagnitudes: [0.2, 0.2, 1.0, 1.0, 3.0, 3.0]
        )
        let uniformConfig = try RemovedNeuronSensorConfig(abstentionLeakageThreshold: 0.45, minValidLayers: 6)
        let earlyUniform = RemovedNeuronXRaySensor.evaluate(captures: earlyHigh, config: uniformConfig)
        let lateUniform = RemovedNeuronXRaySensor.evaluate(captures: lateHigh, config: uniformConfig)

        #expect(abs(earlyUniform.leakageRatio - lateUniform.leakageRatio) < 1e-6)
        #expect(earlyUniform.earlyMidWeightedLeakage > earlyUniform.leakageRatio)
        #expect(lateUniform.earlyMidWeightedLeakage < lateUniform.leakageRatio)
        #expect(earlyUniform.earlyMidWeightedLeakage > lateUniform.earlyMidWeightedLeakage)

        let weights = try RemovedNeuronSensorConfig.earlyMidLayerWeights(totalLayers: 6)
        let weightedConfig = try RemovedNeuronSensorConfig(
            abstentionLeakageThreshold: 0.45,
            minValidLayers: 6,
            layerWeights: weights
        )
        let earlyWeighted = RemovedNeuronXRaySensor.evaluate(captures: earlyHigh, config: weightedConfig)
        let lateWeighted = RemovedNeuronXRaySensor.evaluate(captures: lateHigh, config: weightedConfig)

        #expect(abs(earlyWeighted.leakageRatio - earlyWeighted.earlyMidWeightedLeakage) < 1e-12)
        #expect(earlyWeighted.shouldAbstain)
        #expect(!lateWeighted.shouldAbstain)
    }

    @Test("RemovedNeuronXRaySensor fails closed on NaN, Inf, empty tensors, mismatched shapes, invalid dtypes, and non-binary masks (DJ-10)")
    func sensorFailClosedOnCorruptedOrMismatchedTensors() throws {
        let healthy = RemovedNeuronLayerActivation(
            layerIndex: 0,
            activations: MLXArray([Float(4.0), Float(4.0), Float(0.1), Float(0.1)]),
            keptMask: MLXArray([true, true, false, false])
        )
        let emptyReport = RemovedNeuronXRaySensor.evaluate(captures: [])
        #expect(emptyReport.shouldAbstain)
        #expect(emptyReport.abstentionReason == .emptyProbes)
        #expect(emptyReport.leakageRatio == 1.0 && emptyReport.earlyMidWeightedLeakage == 1.0)

        let mask = MLXArray([true, true, false, false])
        let validAct = MLXArray([Float(1.0), 2.0, 3.0, 4.0])
        let corruptedCaptures: [RemovedNeuronLayerActivation] = [
            RemovedNeuronLayerActivation(layerIndex: 1, activations: MLXArray([Float.nan, 1.0, 1.0, 1.0]), keptMask: mask),
            RemovedNeuronLayerActivation(layerIndex: 1, activations: MLXArray([Float.infinity, 1.0, 1.0, 1.0]), keptMask: mask),
            RemovedNeuronLayerActivation(layerIndex: 1, activations: MLXArray([-Float.infinity, 1.0, 1.0, 1.0]), keptMask: mask),
            RemovedNeuronLayerActivation(layerIndex: 1, activations: validAct, keptMask: MLXArray([true, false, true])),
            RemovedNeuronLayerActivation(layerIndex: 1, activations: validAct, keptMask: MLXArray([Int32(1), Int32(2), Int32(0), Int32(0)])),
            RemovedNeuronLayerActivation(layerIndex: 1, activations: validAct, keptMask: MLXArray([Int32(-1), Int32(1), Int32(0), Int32(0)])),
            RemovedNeuronLayerActivation(layerIndex: 1, activations: validAct, keptMask: MLXArray([Float(1.0), 1.0, 0.0, 0.0])),
            RemovedNeuronLayerActivation(layerIndex: 1, activations: MLXArray([Int32(1), 2, 3, 4]), keptMask: mask),
            RemovedNeuronLayerActivation(layerIndex: 1, activations: validAct.asType(.float64, stream: .cpu), keptMask: mask),
            RemovedNeuronLayerActivation(layerIndex: 1, activations: MLXArray.zeros([0, 4], dtype: .float32), keptMask: mask),
            RemovedNeuronLayerActivation(layerIndex: 1, activations: validAct, keptMask: mask, routerLogits: MLXArray([Float.nan, 0.0])),
            RemovedNeuronLayerActivation(layerIndex: -1, activations: validAct, keptMask: mask),
        ]
        for bad in corruptedCaptures {
            #expect(throws: BasaltError.self) { _ = try RemovedNeuronXRaySensor.probeLayer(bad) }
            let report = RemovedNeuronXRaySensor.evaluate(captures: [healthy, bad])
            #expect(report.shouldAbstain && report.abstentionReason == .invalidProbe)
            #expect(report.leakageRatio == 1.0 && report.earlyMidWeightedLeakage == 1.0 && report.epistemicConfidence == 0.0)
        }

        let duplicate = RemovedNeuronXRaySensor.evaluate(captures: [healthy, healthy])
        #expect(duplicate.shouldAbstain && duplicate.abstentionReason == .invalidProbe)
        #expect(duplicate.leakageRatio == 1.0 && duplicate.earlyMidWeightedLeakage == 1.0)
    }
}

extension W49CaleEpistemicSensorTests {
    @Test("PivotRecoveryDaggerBridge MLX weights match PivotRecoveryDAggerCore, emphasize recovery turns, and compute exact FP32 weighted token loss")
    func pivotBridgeMLXLossWeightParity() throws {
        let kinds: [PivotTokenKind] = [
            .regular, .thinkTransition, .regular, .toolOpener, .regular, .recoveryCorrection,
        ]
        let baseConfig = try PivotLossWeightConfig(pivotMultiplier: 3.0, recoveryTurnMultiplier: 1.0, normalizeMean: true)
        let bridgeWeights = try PivotRecoveryDaggerBridge.computeLossWeights(tokenKinds: kinds, config: baseConfig)
        let coreWeights = PivotRecoveryDAggerCore.computePivotWeights(tokenKinds: kinds, pivotMultiplier: 3.0, normalizeMean: true)
        #expect(bridgeWeights.count == coreWeights.count)
        for (lhs, rhs) in zip(bridgeWeights, coreWeights) {
            #expect(abs(lhs - rhs) < 1e-12)
        }

        let recoveryMask = [false, false, false, true, true, true]
        let recConfig = try PivotLossWeightConfig(pivotMultiplier: 3.0, recoveryTurnMultiplier: 2.0, normalizeMean: true)
        let recWeights = try PivotRecoveryDaggerBridge.computeLossWeights(
            tokenKinds: kinds,
            recoveryMask: recoveryMask,
            config: recConfig
        )
        let meanWeight = recWeights.reduce(0.0, +) / Double(recWeights.count)
        #expect(abs(meanWeight - 1.0) < 1e-12)
        #expect(abs((recWeights[3] / recWeights[0]) - 6.0) < 1e-12)
        #expect(abs((recWeights[4] / recWeights[0]) - 2.0) < 1e-12)
        #expect(abs((recWeights[1] / recWeights[0]) - 3.0) < 1e-12)

        let weightTensor = try PivotRecoveryDaggerBridge.tokenWeightArray(
            tokenKinds: kinds,
            recoveryMask: recoveryMask,
            config: recConfig
        )
        #expect(weightTensor.shape == [kinds.count] && weightTensor.dtype == .float32)
        for (actual, expected) in zip(weightTensor.asArray(Float.self), recWeights) {
            #expect(abs(Double(actual) - expected) < 1e-6)
        }

        let losses1D: [Float] = [1.0, 2.0, 0.5, 4.0, 1.5, 3.0]
        let mlxLoss1D = try PivotRecoveryDaggerBridge.weightedTokenLoss(
            perTokenLoss: MLXArray(losses1D).asType(.bfloat16),
            tokenKinds: kinds,
            recoveryMask: recoveryMask,
            config: recConfig
        )
        let expected1D = zip(losses1D, recWeights).reduce(0.0) { $0 + Double($1.0) * $1.1 } / recWeights.reduce(0.0, +)
        #expect(abs(Double(mlxLoss1D.item(Float.self)) - expected1D) < 1e-2)

        let losses2D: [Float] = losses1D + [2.0, 1.0, 1.5, 2.0, 0.5, 1.0]
        let mlxLoss2D = try PivotRecoveryDaggerBridge.weightedTokenLoss(
            perTokenLoss: MLXArray(losses2D).reshaped([2, 6]),
            tokenKinds: kinds,
            recoveryMask: recoveryMask,
            config: recConfig
        )
        let row2Expected = zip(losses2D.dropFirst(6), recWeights).reduce(0.0) { $0 + Double($1.0) * $1.1 } / recWeights.reduce(0.0, +)
        #expect(abs(Double(mlxLoss2D.item(Float.self)) - 0.5 * (expected1D + row2Expected)) < 1e-5)
    }

    @Test("PivotRecoveryDaggerBridge rejects invalid configs, shape mismatches, non-finite losses, and empty sequences fail-closed")
    func pivotBridgeLossValidationRefusals() throws {
        let kinds: [PivotTokenKind] = [.regular, .toolOpener, .recoveryCorrection]
        #expect(throws: BasaltError.self) { _ = try PivotLossWeightConfig(pivotMultiplier: 0.5) }
        #expect(throws: BasaltError.self) { _ = try PivotLossWeightConfig(recoveryTurnMultiplier: .nan) }
        #expect(throws: BasaltError.self) { _ = try PivotLossWeightConfig(pivotMultiplier: .infinity) }
        #expect(throws: BasaltError.self) { _ = try PivotRecoveryDaggerBridge.computeLossWeights(tokenKinds: []) }
        #expect(throws: BasaltError.self) {
            _ = try PivotRecoveryDaggerBridge.computeLossWeights(tokenKinds: kinds, recoveryMask: [true, false])
        }
        #expect(throws: BasaltError.self) {
            _ = try PivotRecoveryDaggerBridge.weightedTokenLoss(
                perTokenLoss: MLXArray([Float.nan, 1.0, 1.0]),
                tokenKinds: kinds
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try PivotRecoveryDaggerBridge.weightedTokenLoss(
                perTokenLoss: MLXArray([Float(1.0), 2.0]),
                tokenKinds: kinds
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try PivotRecoveryDaggerBridge.weightedTokenLoss(
                perTokenLoss: MLXArray([Int32(1), 2, 3]),
                tokenKinds: kinds
            )
        }
    }
}

extension W49CaleEpistemicSensorTests {
    @Test("PivotRecoveryDaggerBridge filters dev overlaps and exports deterministic 0o600 PHOTON JSONL with exact round-trip")
    func pivotBridgeRecoveryJSONLRoundTrip() throws {
        let root = try Self.makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }

        let devHash = PivotRecoveryDAggerCore.canonicalTraceHash(tokens: [10, 20, 99, 98])
        let samples: [PivotRecoverySampleInput] = [
            PivotRecoverySampleInput(
                sampleID: "rec-001",
                prefixTokens: [1, 2, 3],
                studentErrorTokens: [50, 51],
                teacherRecoveryTokens: [1, 2, 3, 7, 8, 9],
                tokenKinds: [.regular, .regular, .thinkTransition, .toolOpener, .recoveryCorrection, .eosTransition]
            ),
            PivotRecoverySampleInput(
                sampleID: "rec-002-default-kinds",
                prefixTokens: [4, 5],
                studentErrorTokens: [4, 5, 80],
                teacherRecoveryTokens: [4, 5, 11, 12]
            ),
            PivotRecoverySampleInput(
                sampleID: "rec-dev-overlap",
                prefixTokens: [10, 20],
                studentErrorTokens: [70],
                teacherRecoveryTokens: [10, 20, 99, 98]
            ),
            PivotRecoverySampleInput(
                sampleID: "rec-identical",
                prefixTokens: [6, 7],
                studentErrorTokens: [15, 16],
                teacherRecoveryTokens: [6, 7, 15, 16]
            ),
        ]
        let batch = try PivotRecoveryDaggerBridge.buildRecoveryRecords(samples: samples, devHashes: [devHash])
        #expect(batch.accepted.count == 2 && batch.rejected.count == 2)
        #expect(batch.rejected[0].verdict.rejectionReason == .devSetOverlap)
        #expect(batch.rejected[1].verdict.rejectionReason == .identicalToStudentError)
        #expect(batch.accepted[1].tokenKinds == [.regular, .regular, .recoveryCorrection, .recoveryCorrection])

        let outA = root.appending(path: "photon/recovery_a.jsonl")
        let outB = root.appending(path: "photon/recovery_b.jsonl")
        try PivotRecoveryDaggerBridge.exportJSONL(batch.accepted, to: outA, allowedRoots: [root])
        try PivotRecoveryDaggerBridge.exportJSONL(batch.accepted, to: outB, allowedRoots: [root])

        let st = try #require(PosixIO.lstat(path: outA.path))
        #expect((st.st_mode & 0o777) == 0o600)
        let bytesA = try Data(contentsOf: outA)
        let bytesB = try Data(contentsOf: outB)
        #expect(bytesA == bytesB)
        let textA = String(decoding: bytesA, as: UTF8.self)
        #expect(textA.contains("\"input_ids\"") && textA.contains("\"loss_weights\"") && textA.contains("\"recovery_mask\""))
        let loaded = try PivotRecoveryDaggerBridge.loadJSONL(from: outA, allowedRoots: [root])
        #expect(loaded == batch.accepted)
    }

    @Test("PivotRecoveryDaggerBridge JSONL export and load reject escapes, empty allowlists, symlinks, and FIFOs (DJ-16, DJ-27)")
    func pivotBridgeJSONLSecurityControls() throws {
        let root = try Self.makeTempRoot()
        let outside = try Self.makeTempRoot()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        let sample = PivotRecoverySampleInput(
            sampleID: "rec-sec",
            prefixTokens: [1, 2],
            studentErrorTokens: [9],
            teacherRecoveryTokens: [1, 2, 3, 4]
        )
        let batch = try PivotRecoveryDaggerBridge.buildRecoveryRecords(samples: [sample])
        let validOut = root.appending(path: "valid.jsonl")
        try PivotRecoveryDaggerBridge.exportJSONL(batch.accepted, to: validOut, allowedRoots: [root])
        let originalBytes = try Data(contentsOf: validOut)

        #expect(throws: BasaltError.self) {
            try PivotRecoveryDaggerBridge.exportJSONL(batch.accepted, to: outside.appending(path: "x.jsonl"), allowedRoots: [root])
        }
        #expect(throws: BasaltError.self) {
            try PivotRecoveryDaggerBridge.exportJSONL(batch.accepted, to: validOut, allowedRoots: [])
        }
        #expect(throws: BasaltError.self) {
            try PivotRecoveryDaggerBridge.exportJSONL([], to: validOut, allowedRoots: [root])
        }
        let symlinkDest = root.appending(path: "link.jsonl")
        try FileManager.default.createSymbolicLink(at: symlinkDest, withDestinationURL: validOut)
        #expect(throws: BasaltError.self) {
            try PivotRecoveryDaggerBridge.exportJSONL(batch.accepted, to: symlinkDest, allowedRoots: [root])
        }
        #expect(throws: BasaltError.self) {
            _ = try PivotRecoveryDaggerBridge.loadJSONL(from: symlinkDest, allowedRoots: [root])
        }
        let fifoDest = root.appending(path: "pipe.jsonl")
        try #require(Darwin.mkfifo(fifoDest.path, 0o600) == 0)
        #expect(throws: BasaltError.self) {
            try PivotRecoveryDaggerBridge.exportJSONL(batch.accepted, to: fifoDest, allowedRoots: [root])
        }
        #expect(throws: BasaltError.self) {
            _ = try PivotRecoveryDaggerBridge.loadJSONL(from: fifoDest, allowedRoots: [root])
        }
        let afterBytes = try Data(contentsOf: validOut)
        #expect(afterBytes == originalBytes)
    }
}

extension W49CaleEpistemicSensorTests {
    @Test("CaleEpistemicController serves POST /v1/xray/epistemic/removed-neuron for in-domain and out-of-domain probes")
    func restControllerInDomainAndOutOfDomain() async throws {
        let router = Router(context: BasicRequestContext.self)
        CaleEpistemicController().add(to: router.group("/v1"))
        let app = Application(router: router)

        let inDomainReq = CaleEpistemicRemovedNeuronRequest(
            probes: [
                RemovedNeuronLayerProbe(layerIndex: 0, keptEnergy: 12.0, removedEnergy: 0.3, routerEntropy: 0.4),
                RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: 11.0, removedEnergy: 0.4, routerEntropy: 0.5),
                RemovedNeuronLayerProbe(layerIndex: 2, keptEnergy: 10.0, removedEnergy: 0.5, routerEntropy: 0.6),
            ],
            useEarlyMidWeights: true,
            totalLayers: 3
        )
        let oodReq = CaleEpistemicRemovedNeuronRequest(
            probes: [
                RemovedNeuronLayerProbe(layerIndex: 0, keptEnergy: 1.0, removedEnergy: 9.0, routerEntropy: 1.6),
                RemovedNeuronLayerProbe(layerIndex: 1, keptEnergy: 1.5, removedEnergy: 8.5, routerEntropy: 1.5),
                RemovedNeuronLayerProbe(layerIndex: 2, keptEnergy: 2.0, removedEnergy: 8.0, routerEntropy: 1.4),
            ],
            useEarlyMidWeights: true,
            totalLayers: 3
        )

        try await app.test(.router) { client in
            var headers = HTTPFields()
            headers[.contentType] = "application/json"

            let inBody = try JSONEncoder().encode(inDomainReq)
            try await client.execute(
                uri: CaleEpistemicController.fullPath,
                method: .post,
                headers: headers,
                body: ByteBuffer(bytes: inBody)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(CaleEpistemicRemovedNeuronResponse.self, from: Data(res.body.readableBytesView))
                #expect(!decoded.shouldAbstain && decoded.abstentionReason == .none)
                #expect(abs(decoded.leakageRatio - decoded.earlyMidWeightedLeakage) < 1e-12)
                #expect(decoded.layerProbes.count == 3)
            }

            let oodBody = try JSONEncoder().encode(oodReq)
            try await client.execute(
                uri: CaleEpistemicController.fullPath,
                method: .post,
                headers: headers,
                body: ByteBuffer(bytes: oodBody)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(CaleEpistemicRemovedNeuronResponse.self, from: Data(res.body.readableBytesView))
                #expect(decoded.shouldAbstain && decoded.abstentionReason == .leakageAboveThreshold)
                #expect(decoded.xrayPayload.abstentionMessage == ModelXRayEpistemicPayload.defaultAbstentionMessage)
            }
        }
    }

    @Test("CaleEpistemicController rejects malformed, duplicate-key, invalid-probe, conflicting, and oversized payloads")
    func restControllerValidationAndBodyCap() async throws {
        let router = Router(context: BasicRequestContext.self)
        CaleEpistemicController().add(to: router.group("/v1"))
        let app = Application(router: router)

        let probe = #"{"layer_index":0,"kept_energy":1.0,"removed_energy":0.2}"#
        let badPayloads = [
            "{not valid json",
            #"{"probes":[\#(probe)],"probes":[\#(probe)]}"#,
            #"{"probes":[{"layer_index":0,"kept_energy":1.0,"removed_energy":0.2,"removed_energy":0.2}]}"#,
            #"{"probes":[]}"#,
            #"{"probes":[{"layer_index":0,"kept_energy":-1.0,"removed_energy":0.2}]}"#,
            #"{"probes":[{"layer_index":0,"kept_energy":1.0,"removed_energy":0.2},{"layer_index":0,"kept_energy":2.0,"removed_energy":0.2}]}"#,
            #"{"probes":[{"layer_index":0,"kept_energy":1.0,"removed_energy":0.2}],"use_early_mid_weights":true,"config":{"layer_weights":[0,1.0]}}"#,
            #"{"probes":[{"layer_index":0,"kept_energy":1.0,"removed_energy":0.2}],"total_layers":0}"#,
            #"{"probes":[{"layer_index":512,"kept_energy":1.0,"removed_energy":0.2}]}"#,
        ]
        try await app.test(.router) { client in
            var headers = HTTPFields()
            headers[.contentType] = "application/json"
            try await client.execute(
                uri: CaleEpistemicController.fullPath,
                method: .post,
                headers: headers,
                body: ByteBuffer(string: #"{"probes":[\#(probe)]}"#)
            ) { res in
                #expect(res.status == .ok)
            }
            for bad in badPayloads {
                try await client.execute(
                    uri: CaleEpistemicController.fullPath,
                    method: .post,
                    headers: headers,
                    body: ByteBuffer(string: bad)
                ) { res in
                    #expect(res.status == .badRequest)
                }
            }
            let oversized = ByteBuffer(string: String(repeating: " ", count: CaleEpistemicController.bodyLimit + 64))
            try await client.execute(
                uri: CaleEpistemicController.fullPath,
                method: .post,
                headers: headers,
                body: oversized
            ) { res in
                #expect(res.status == .contentTooLarge)
            }
        }
    }

    @Test("CaleEpistemicController encodes non-conforming floats (+inf, -inf, nan) safely as JSON strings (DJ-16)")
    func restControllerNonConformingFloatSerialization() throws {
        struct NonConformingSample: Encodable {
            let posInf: Double
            let negInf: Double
            let nanVal: Double
        }
        let sample = NonConformingSample(posInf: .infinity, negInf: -.infinity, nanVal: .nan)
        let encoded = try CaleEpistemicController.encodeJSON(sample)
        let text = String(decoding: encoded, as: UTF8.self)
        #expect(text.contains("\"posInf\":\"inf\""))
        #expect(text.contains("\"negInf\":\"-inf\""))
        #expect(text.contains("\"nanVal\":\"nan\""))
        let response = CaleEpistemicController.jsonResponse(sample)
        #expect(response.status == .ok)
    }
}
