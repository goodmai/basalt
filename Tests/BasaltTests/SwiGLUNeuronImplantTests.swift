import Foundation
import Testing
import MLX
import MLXNN
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("SwiGLU/GeGLU conditional neuron implantation value core (#1302)")
struct SwiGLUNeuronImplantValueCoreTests {
    @Test("Sharpened read-gate k=4 suppresses negative lobe below 2% while preserving exact +1/0 response for SwiGLU and GeGLU")
    func sharpenedGateNegativeLobeSuppression() {
        let swigluNaiveNeg1 = MLPActivationKind.swiglu.normalizedResponse(projection: -1.0, gateSharpness: 1.0)
        let swigluSharpNeg1 = MLPActivationKind.swiglu.normalizedResponse(projection: -1.0, gateSharpness: 4.0)
        let swigluSharpNeg2 = MLPActivationKind.swiglu.normalizedResponse(projection: -2.0, gateSharpness: 4.0)
        #expect(swigluNaiveNeg1 > 0.35 && swigluNaiveNeg1 < 0.38)
        #expect(swigluSharpNeg1 > 0.0 && swigluSharpNeg1 < 0.02)
        #expect(swigluSharpNeg2 > 0.0 && swigluSharpNeg2 < 0.002)

        for kind in MLPActivationKind.allCases {
            let atOne = kind.normalizedResponse(projection: 1.0, gateSharpness: 4.0)
            let atZero = kind.normalizedResponse(projection: 0.0, gateSharpness: 4.0)
            let atNegOne = kind.normalizedResponse(projection: -1.0, gateSharpness: 4.0)
            #expect(abs(atOne - 1.0) < 1e-12)
            #expect(abs(atZero) < 1e-12)
            #expect(abs(atNegOne) < 0.02)
        }
    }

    @Test("Closed-form read-gate calibration yields exact z_off=0 and z_on=1 and rejects collinear vectors")
    func closedFormReadGateCalibration() throws {
        let on: [Float] = [2.0, 1.5, -0.5, 1.0]
        let off: [Float] = [1.0, 0.5, 0.5, -0.5]
        let cal = try SwiGLUNeuronImplantCore.calibrateReadGate(on: on, off: off)
        let zOn = zip(cal.readVector, on).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        let zOff = zip(cal.readVector, off).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        #expect(abs(zOn - 1.0) < 1e-5)
        #expect(abs(zOff) < 1e-5)
        #expect(cal.selectivityRatio > 1e4)

        #expect(throws: BasaltError.self) {
            _ = try SwiGLUNeuronImplantCore.calibrateReadGate(on: [2, 4, 6], off: [1, 2, 3])
        }
        #expect(throws: BasaltError.self) {
            _ = try SwiGLUNeuronImplantCore.calibrateReadGate(on: [1, 2], off: [1, 2])
        }
        #expect(throws: BasaltError.self) {
            _ = try SwiGLUNeuronImplantCore.calibrateReadGate(on: [0, 0], off: [0, 0])
        }
    }

    @Test("Multi-vector nullspace read-gate calibration zeros all protected directions while preserving z_on=1")
    func nullspaceReadGateCalibration() throws {
        let basis: [[Float]] = [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ]
        let nullspace = try CognitiveNullspace(dimension: 4, basis: basis, singularValues: [1.0, 1.0])
        let off: [Float] = [1.2, -0.7, 0.0, 0.0]
        let on: [Float] = [0.8, 0.4, 2.0, -1.0]
        let cal = try SwiGLUNeuronImplantCore.calibrateReadGate(
            on: on,
            off: off,
            nullspace: nullspace,
            offSamples: [off, basis[0], basis[1]]
        )
        let zOn = zip(cal.readVector, on).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        let zOff = zip(cal.readVector, off).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        let zP0 = zip(cal.readVector, basis[0]).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        let zP1 = zip(cal.readVector, basis[1]).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        #expect(abs(zOn - 1.0) < 1e-5)
        #expect(abs(zOff) < 1e-5)
        #expect(abs(zP0) < 1e-5)
        #expect(abs(zP1) < 1e-5)
    }

    @Test("SwiGLU and GeGLU gain compensation yields exact scale * unitWrite on z=1 and 0 on z=0",
          arguments: MLPActivationKind.allCases)
    func gainCompensationExactOutput(kind: MLPActivationKind) throws {
        let on: [Float] = [1.5, -0.5, 2.0, 0.5]
        let off: [Float] = [0.5, 1.0, -0.5, 0.25]
        let cal = try SwiGLUNeuronImplantCore.calibrateReadGate(on: on, off: off)
        let write: [Float] = [3.0, 4.0, 0.0, 0.0]
        let scale: Float = 2.5
        let plan = try SwiGLUNeuronImplantCore.buildNeuronWeights(
            read: cal.readVector,
            write: write,
            gateSharpness: 4.0,
            scale: scale,
            activation: kind
        )
        let gOn = zip(plan.gateRow, on).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        let uOn = zip(plan.upRow, on).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        let hiddenOn = kind.activation(gOn) * uOn
        let outOn = plan.downColumn.map { Float(hiddenOn * Double($0)) }
        let expected: [Float] = [1.5, 2.0, 0.0, 0.0]
        for (actual, exp) in zip(outOn, expected) {
            #expect(abs(actual - exp) < 1e-4)
        }
        let gOff = zip(plan.gateRow, off).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        let uOff = zip(plan.upRow, off).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        let hiddenOff = kind.activation(gOff) * uOff
        #expect(abs(hiddenOff) < 1e-6)
    }

    @Test("Donor ranking orders ascending by maxAbsActivation * downColumnNorm with deterministic ties")
    func weightedDonorRanking() {
        let acts = [0.1, 0.5, 0.02, 0.1, 0.05]
        let norms = [2.0, 0.1, 1.0, 2.0, 0.4]
        let ranked = SwiGLUNeuronImplantCore.rankDonorNeurons(
            maxAbsActivations: acts,
            downColumnNorms: norms,
            topK: 4
        )
        #expect(ranked.map(\.neuronIndex) == [2, 4, 1, 0])
        #expect(abs(ranked[0].weightedScore - 0.02) < 1e-12)
        #expect(abs(ranked[1].weightedScore - 0.02) < 1e-12)
        #expect(abs(ranked[2].weightedScore - 0.05) < 1e-12)
        #expect(abs(ranked[0].layerMedianScore - 0.05) < 1e-12)
        #expect(abs(ranked[0].relativeToMedian - 0.4) < 1e-12)
    }

    @Test("EditOp.implantNeuron, SteeringCommit, and OutlierProfileRequest round-trip through Codable and validate")
    func codableAndValidationRoundTrips() throws {
        let op = EditOp.implantNeuron(
            mlpModule: "model.layers.2.mlp",
            neuronIndex: 7,
            readKey: "read_v",
            writeKey: "write_v",
            gateSharpness: 4.0,
            scale: 1.5
        )
        let program = EditProgram(ops: [op])
        let encoded = try JSONEncoder().encode(program)
        let decoded = try JSONDecoder().decode(EditProgram.self, from: encoded)
        #expect(decoded == program)
        #expect(op.targetName == "model.layers.2.mlp")
        #expect(op.tensorKeys == ["read_v", "write_v"])

        try EditProgramValidator.validate(
            program,
            tensorShapes: ["model.layers.2.mlp.gate_proj.weight": [128, 64]],
            tensorValues: ["read_v": [1, 2], "write_v": [3, 4]]
        )
        #expect(throws: EditValidationError.self) {
            try EditProgramValidator.validate(
                EditProgram(ops: [.implantNeuron(mlpModule: "model.layers.2.mlp", neuronIndex: -1, readKey: "r", writeKey: "w", gateSharpness: 4, scale: 1)])
            )
        }
        #expect(throws: EditValidationError.self) {
            try EditProgramValidator.validate(
                EditProgram(ops: [.implantNeuron(mlpModule: "model.layers.2.mlp", neuronIndex: 0, readKey: "r", writeKey: "w", gateSharpness: 20, scale: 1)])
            )
        }
        #expect(throws: EditValidationError.self) {
            try EditProgramValidator.validate(
                EditProgram(ops: [.implantNeuron(mlpModule: "model.layers.2.mlp.switch_mlp", neuronIndex: 0, readKey: "r", writeKey: "w", gateSharpness: 4, scale: 1)])
            )
        }

        let spec = SwiGLUNeuronSpec(donorIndex: 3, gateSharpness: 6.0, autoScaleCandidates: [0.5, 1.0, 2.0])
        let commit = SteeringCommit(layer: 1, direction: [1, 0], scale: 1.5, gate: GateRequest(heldOut: ["a"]), mode: .swigluNeuron(spec))
        let decodedCommit = try JSONDecoder().decode(SteeringCommit.self, from: try JSONEncoder().encode(commit))
        #expect(decodedCommit == commit)

        let legacyOutlierJSON = Data(#"{"prompts":["hello"]}"#.utf8)
        let decodedOutlier = try JSONDecoder().decode(OutlierProfileRequest.self, from: legacyOutlierJSON)
        #expect(decodedOutlier.topDonorNeurons == 0)

        let topoExact = Gemma4TopologyGuard.exactness(of: op, on: .denseFloat)
        let topoQuant = Gemma4TopologyGuard.exactness(of: op, on: .affineQuantized)
        #expect(topoExact == .exact)
        #expect(topoQuant == .requantizationLossy)
        #expect(Gemma4TopologyGuard.opKindLabel(op) == "implant_neuron")
    }

    @Test("MCP parsers accept additive swiglu_neuron and top_donor_neurons arguments and reject invalid bounds")
    func mcpParsers() throws {
        let steerArgs: [String: Any] = [
            "layer": 2,
            "direction": [1.0, 0.0],
            "scale": 1.5,
            "positive": ["on prompt"],
            "heldOut": ["off prompt"],
            "mode": "swiglu_neuron",
            "donor_index": 5,
            "gate_sharpness": 6.0,
            "auto_scale_candidates": [0.5, 1.5],
        ]
        let parsedSteer = try SteeringCommit(mcp: steerArgs)
        guard case .swigluNeuron(let spec) = parsedSteer.mode else {
            Issue.record("expected swigluNeuron mode")
            return
        }
        #expect(spec.donorIndex == 5)
        #expect(spec.gateSharpness == 6.0)
        #expect(spec.autoScaleCandidates == [0.5, 1.5])

        #expect(throws: MCPFailure.self) {
            _ = try SteeringCommit(mcp: steerArgs.merging(["gate_sharpness": 32.0]) { $1 })
        }
        #expect(throws: MCPFailure.self) {
            _ = try SteeringCommit(mcp: steerArgs.merging(["mode": "bogus"]) { $1 })
        }

        let outlier = try OutlierProfileRequest(mcp: ["prompts": ["hello"], "top_donor_neurons": 4])
        #expect(outlier.topDonorNeurons == 4)
        #expect(throws: MCPFailure.self) {
            _ = try OutlierProfileRequest(mcp: ["prompts": ["hello"], "top_donor_neurons": 200])
        }
    }
}

@Suite("SwiGLU/GeGLU conditional neuron implantation MLX integration (#1302)", .serialized)
struct SwiGLUNeuronImplantIntegrationTests {
    @Test("OutlierProfile weighted donor ranking matches brute-force reference on TinyModel Qwen3 and Gemma4 (#228)",
          arguments: [TinyModel.Family.qwen3, TinyModel.Family.gemma4])
    func donorRankingParityOnTinyModels(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let batchA = MLXArray([Int32(1), 5, 9, 13, 17]).reshaped(1, 5)
        let batchB = MLXArray([Int32(2), 6, 10, 14, 18]).reshaped(1, 5)
        let batches = [batchA, batchB]

        let baselineReport = try MLXInferenceEngine.measureOutlierProfile(
            model: model, tokenBatches: batches, layerFilter: [1], topDonorNeurons: 0
        )
        #expect(baselineReport.layers.first?.donorNeurons.isEmpty == true)

        let donorReport = try MLXInferenceEngine.measureOutlierProfile(
            model: model, tokenBatches: batches, layerFilter: [1], topDonorNeurons: 8
        )
        let layer = try #require(donorReport.layers.first)
        #expect(layer.deadNeuronFraction == baselineReport.layers.first?.deadNeuronFraction)
        #expect(layer.donorNeurons.count == 8)

        let expected = try Self.bruteForceDonors(model: model, layerIndex: 1, batches: batches, topK: 8)
        #expect(layer.donorNeurons.map(\.neuronIndex) == expected.map(\.neuronIndex))
        for (actual, ref) in zip(layer.donorNeurons, expected) {
            #expect(abs(actual.weightedScore - ref.weightedScore) < 1e-4)
            #expect(abs(actual.maxAbsActivation - ref.maxAbsActivation) < 1e-4)
            #expect(abs(actual.downColumnNorm - ref.downColumnNorm) < 1e-4)
        }
    }

    @Test("Atomic 3-matrix EditOp.implantNeuron + WeightCopy undo restores bit-exact ParameterFingerprint on Qwen3 and Gemma4",
          arguments: [TinyModel.Family.qwen3, TinyModel.Family.gemma4])
    func atomicThreeMatrixAndBitExactUndo(family: TinyModel.Family) throws {
        let original = try TinyModel.make(family)
        var copy = try WeightCopy.makeSync(from: original) { try TinyModel.make(family) }

        let copyModel = try copy.model
        let beforeCopyFP = ParameterFingerprint.capture(of: copyModel)
        let found = try #require(MLXInferenceEngine.decoderLayer(1, in: copyModel))
        let mlpPath = "\(found.path).mlp"
        let triple = try EditOpExecutor.resolveMLPProjectionTriple(at: mlpPath, in: copyModel)
        let (_, hiddenIn) = triple.gate.shape
        let hiddenOut = triple.down.shape.0

        let readVec = (0 ..< hiddenIn).map { Float(($0 % 7) - 3) * 0.1 + 0.05 }
        let writeVec = (0 ..< hiddenOut).map { Float(($0 % 5) - 2) * 0.2 + 0.1 }
        let neuronIdx = 5
        let op = EditOp.implantNeuron(
            mlpModule: mlpPath,
            neuronIndex: neuronIdx,
            readKey: "r",
            writeKey: "w",
            gateSharpness: 4.0,
            scale: 1.25
        )
        let metrics = try copy.apply(
            EditProgram(ops: [op]),
            tensors: ["r": MLXArray(readVec), "w": MLXArray(writeVec)],
            verifying: original
        )
        #expect(metrics.count == 1)
        #expect(metrics[0].rmse == 0)

        let expectedPlan = try SwiGLUNeuronImplantCore.buildNeuronWeights(
            read: readVec, write: writeVec, gateSharpness: 4.0, scale: 1.25,
            activation: family == .gemma4 ? .geglu : .swiglu
        )
        try Self.expectImplantedVectors(mlpPath: mlpPath, neuronIndex: neuronIdx, plan: expectedPlan, in: copyModel)
        try copy.undoLast(verifying: original)
        #expect(ParameterFingerprint.capture(of: copyModel).aggregateHash == beforeCopyFP.aggregateHash)
        try copy.release(verifying: original)
    }

    @Test("MoE shared_expert succeeds with bit-exact undo while routed-only switch_mlp is rejected")
    func moeSharedExpertAndRoutedOnlyRejection() throws {
        let routedOnly = try TinyModel.make(.qwen3Moe)
        let routedLayer = try #require(MLXInferenceEngine.decoderLayer(0, in: routedOnly))
        #expect(throws: (any Error).self) {
            _ = try EditOpExecutor.resolveMLPProjectionTriple(at: "\(routedLayer.path).mlp", in: routedOnly)
        }

        let sharedMoe = try TinyModel.make(.qwen35Moe)
        let beforeFP = ParameterFingerprint.capture(of: sharedMoe)
        let sharedLayer = try #require(MLXInferenceEngine.decoderLayer(0, in: sharedMoe))
        let mlpPath = "\(sharedLayer.path).mlp"
        let triple = try EditOpExecutor.resolveMLPProjectionTriple(at: mlpPath, in: sharedMoe)
        let readVec = Array(repeating: Float(0.1), count: triple.gate.shape.1)
        let writeVec = Array(repeating: Float(0.2), count: triple.down.shape.0)
        var loraScales: [String: Float] = [:]
        let report = try EditOpExecutor.executeImplantNeuron(
            ImplantNeuronSpec(
                mlpModule: mlpPath, neuronIndex: 2, read: MLXArray(readVec), write: MLXArray(writeVec),
                gateSharpness: 4.0, scale: 0.5, maxCollateralRelativeError: 0.25, index: 0
            ),
            on: sharedMoe,
            loraScales: &loraScales
        )
        #expect(report.gatePath.contains("shared_expert"))
        for backup in report.backups.reversed() {
            try backup.restore(in: sharedMoe)
        }
        MLXInferenceEngine.settle(sharedMoe)
        #expect(ParameterFingerprint.capture(of: sharedMoe).aggregateHash == beforeFP.aggregateHash)
    }

    @Test("QuantizedLinear 4-bit path bounds collateral group error, leaves non-target rows/groups bit-exact, and restores exact fingerprint")
    func quantized4BitBoundedCollateralAndUndo() throws {
        let model = try TinyModel.make(.qwen3)
        let found = try #require(MLXInferenceEngine.decoderLayer(1, in: model))
        let mlpPath = "\(found.path).mlp"
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let tensor = "\(mlpPath).\(proj).weight"
            _ = try TensorPacker.pack(PackRequest(tensor: tensor, format: .affine(bits: 4, groupSize: 64)), in: model)
        }
        MLXInferenceEngine.settle(model)
        eval(model)

        let beforeFP = ParameterFingerprint.capture(of: model)
        let beforeTriple = try EditOpExecutor.resolveMLPProjectionTriple(at: mlpPath, in: model)
        let beforeGate = try #require(beforeTriple.gate as? QuantizedLinear)
        let beforeDown = try #require(beforeTriple.down as? QuantizedLinear)
        let beforeGateOtherRow = materialize(beforeGate.weight[0])
        let beforeDownOtherGroup = materialize(beforeDown.weight[0..., 8 ..< 16])

        let readVec = (0 ..< beforeTriple.gate.shape.1).map { Float(($0 % 5) - 2) * 0.05 }
        let writeVec = (0 ..< beforeTriple.down.shape.0).map { Float(($0 % 3) - 1) * 0.1 + 0.05 }
        var scales: [String: Float] = [:]
        let report = try EditOpExecutor.executeImplantNeuron(
            ImplantNeuronSpec(
                mlpModule: mlpPath, neuronIndex: 3, read: MLXArray(readVec), write: MLXArray(writeVec),
                gateSharpness: 4.0, scale: 0.2, maxCollateralRelativeError: 0.25, index: 0
            ),
            on: model,
            loraScales: &scales
        )
        #expect(report.collateral.exactness == .requantized(bits: 4, groupSize: 64))
        #expect(report.collateral.groupIndex == 0)
        #expect(report.collateral.collateralRelativeError <= 0.25)

        let afterTriple = try EditOpExecutor.resolveMLPProjectionTriple(at: mlpPath, in: model)
        let afterGate = try #require(afterTriple.gate as? QuantizedLinear)
        let afterDown = try #require(afterTriple.down as? QuantizedLinear)
        #expect(afterGate.weight[0].asArray(UInt32.self) == beforeGateOtherRow.asArray(UInt32.self))
        #expect(afterDown.weight[0..., 8 ..< 16].asArray(UInt32.self) == beforeDownOtherGroup.asArray(UInt32.self))

        for backup in report.backups.reversed() {
            try backup.restore(in: model)
        }
        MLXInferenceEngine.settle(model)
        #expect(ParameterFingerprint.capture(of: model).aggregateHash == beforeFP.aggregateHash)

        let postRestoreFP = ParameterFingerprint.capture(of: model)
        #expect(throws: WeightCopyError.self) {
            _ = try EditOpExecutor.executeImplantNeuron(
                ImplantNeuronSpec(
                    mlpModule: mlpPath, neuronIndex: 3, read: MLXArray(readVec), write: MLXArray(writeVec),
                    gateSharpness: 4.0, scale: 200.0, maxCollateralRelativeError: 0.001, index: 0
                ),
                on: model,
                loraScales: &scales
            )
        }
        try postRestoreFP.requireUnchanged(against: model)
    }
}

@Suite("SwiGLU/GeGLU conditional steering commit & overlay_undo (#1302)", .serialized)
struct SwiGLUNeuronCommitSteeringTests {
    @Test("commitSteering(mode: .swigluNeuron) shifts on prompts, satisfies AntiSteeringGuard, and overlay_undo restores exact baseline logits")
    func commitSteeringSwiGLUNeuronAndUndo() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let onPrompts = ["aaaa aaaa a", "a aaa aa aaaa"]
        let offPrompts = ["zzzz zzzz z", "z zzz zz zzzz"]
        let heldOut = ["the cat sat", "on the mat"]
        let baseOnLogits = try await SwiGLUNeuronImplantIntegrationTests.promptLogits(onPrompts[0], in: container)
        let baseOffLogits = try await SwiGLUNeuronImplantIntegrationTests.promptLogits(offPrompts[0], in: container)

        var contrast = ContrastRequest(positive: onPrompts, negative: offPrompts, heldOut: heldOut)
        contrast.topHeads = 0
        contrast.scales = [1]
        let found = try await engine.contrast(contrast)

        let spec = SwiGLUNeuronSpec(gateSharpness: 4.0)
        var commit = SteeringCommit(
            layer: found.bestLayer,
            direction: found.direction,
            scale: 2.0,
            gate: GateRequest(heldOut: heldOut, maxKL: 100, maxPerplexityRise: 100),
            mode: .swigluNeuron(spec)
        )
        commit.positive = onPrompts
        commit.negative = offPrompts
        commit.protectedPrompts = [offPrompts[0]]
        commit.maxAntiSteeringRate = 1.0

        let verdict = try await engine.commitSteering(commit)
        #expect(verdict.report?.passed == true, "\(verdict.report?.checks ?? [])")
        #expect(verdict.report?.checks.contains(where: { $0.name.lowercased().contains("anti") }) == true)
        let overlay = try #require(verdict.overlay)

        let steeredOnLogits = try await SwiGLUNeuronImplantIntegrationTests.promptLogits(onPrompts[0], in: container)
        let steeredOffLogits = try await SwiGLUNeuronImplantIntegrationTests.promptLogits(offPrompts[0], in: container)
        let onDiff = SwiGLUNeuronImplantIntegrationTests.maxAbsDiff(baseOnLogits, steeredOnLogits)
        let offDiff = SwiGLUNeuronImplantIntegrationTests.maxAbsDiff(baseOffLogits, steeredOffLogits)
        #expect(onDiff > 1e-4)
        #expect(offDiff < onDiff)

        try await engine.undo(overlay.id)
        let restoredOnLogits = try await SwiGLUNeuronImplantIntegrationTests.promptLogits(onPrompts[0], in: container)
        let restoredOffLogits = try await SwiGLUNeuronImplantIntegrationTests.promptLogits(offPrompts[0], in: container)
        #expect(restoredOnLogits == baseOnLogits)
        #expect(restoredOffLogits == baseOffLogits)
    }

    @Test("commitSteering(mode: .swigluNeuron) auto-scale sweep works on post-norm Gemma4 and undoes bit-exact")
    func commitSteeringGemma4AutoScaleAndUndo() async throws {
        let engine = try await TinyModel.engine(.gemma4)
        let container = try #require(await engine.container)
        let onPrompts = ["aaaa aaaa a", "a aaa aa aaaa"]
        let offPrompts = ["zzzz zzzz z", "z zzz zz zzzz"]
        let baseOnLogits = try await SwiGLUNeuronImplantIntegrationTests.promptLogits(onPrompts[0], in: container)

        var contrast = ContrastRequest(positive: onPrompts, negative: offPrompts, heldOut: ["the cat sat"])
        contrast.topHeads = 0
        contrast.scales = [1]
        let found = try await engine.contrast(contrast)

        let spec = SwiGLUNeuronSpec(gateSharpness: 4.0, autoScaleCandidates: [0.5, 2.0])
        var commit = SteeringCommit(
            layer: found.bestLayer,
            direction: found.direction,
            scale: 1.0,
            gate: GateRequest(heldOut: ["the cat sat"], maxKL: 100, maxPerplexityRise: 100),
            mode: .swigluNeuron(spec)
        )
        commit.positive = onPrompts
        commit.negative = offPrompts

        let verdict = try await engine.commitSteering(commit)
        #expect(verdict.report?.passed == true)
        let overlay = try #require(verdict.overlay)
        let steeredOnLogits = try await SwiGLUNeuronImplantIntegrationTests.promptLogits(onPrompts[0], in: container)
        #expect(steeredOnLogits != baseOnLogits)

        try await engine.undo(overlay.id)
        let restored = try await SwiGLUNeuronImplantIntegrationTests.promptLogits(onPrompts[0], in: container)
        #expect(restored == baseOnLogits)
    }
}

extension SwiGLUNeuronImplantIntegrationTests {
    static func promptLogits(_ prompt: String, in container: ModelContainer) async throws -> [Float] {
        try await container.performEvaluating(nonSendable: prompt) { context, prompt in
            let ids = ModelProbe.encoded(prompt, context.tokenizer)
            let logits = MLXInferenceEngine.forward(context, probe: nil, ids, cache: try context.model.newCache(parameters: nil))
            let last = logits[0, ids.count - 1].asType(.float32)
            eval(last)
            return last.asArray(Float.self)
        }
    }

    static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
    }

    private static func expectImplantedVectors(
        mlpPath: String,
        neuronIndex: Int,
        plan: NeuronImplantPlan,
        in model: Module
    ) throws {
        let afterTriple = try EditOpExecutor.resolveMLPProjectionTriple(at: mlpPath, in: model)
        let actualGateRow = afterTriple.gate.weight[neuronIndex].asType(.float32).asArray(Float.self)
        let actualUpRow = afterTriple.up.weight[neuronIndex].asType(.float32).asArray(Float.self)
        let actualDownCol = afterTriple.down.weight[0..., neuronIndex].asType(.float32).asArray(Float.self)
        for (a, e) in zip(actualGateRow, plan.gateRow) { #expect(abs(a - e) < 1e-3) }
        for (a, e) in zip(actualUpRow, plan.upRow) { #expect(abs(a - e) < 1e-3) }
        for (a, e) in zip(actualDownCol, plan.downColumn) { #expect(abs(a - e) < 1e-3) }
    }

    private static func bruteForceDonors(
        model: any LanguageModel,
        layerIndex: Int,
        batches: [MLXArray],
        topK: Int
    ) throws -> [DonorNeuronCandidate] {
        let found = try #require(MLXInferenceEngine.decoderLayer(layerIndex, in: model))
        let triple = try EditOpExecutor.resolveMLPProjectionTriple(at: "\(found.path).mlp", in: model)
        var captured: [MLXArray] = []
        let tap = FullSequenceInputTap(triple.gate) { captured.append($0) }
        try MLXInferenceEngine.replace(triple.gatePath, with: tap, in: model)
        defer { try? MLXInferenceEngine.replace(triple.gatePath, with: triple.gate, in: model) }
        for batch in batches {
            let cache = try model.newCache(parameters: nil)
            let out = model(batch, cache: cache)
            eval(out)
        }
        var maxAct: MLXArray?
        for x in captured {
            let g = triple.gate(x)
            let u = triple.up(x)
            let h = (triple.activation == .geglu ? MLXNN.geluApproximate(g) : MLXNN.silu(g)) * u
            let m = MLX.abs(h.asType(.float32)).max(axes: Array(0 ..< (h.ndim - 1)))
            maxAct = maxAct.map { MLX.maximum($0, m) } ?? m
        }
        let denseDown = TensorPacker.dense(triple.down).asType(.float32)
        let colNorms = sqrt(square(denseDown).sum(axis: 0))
        let unwrappedMax = try #require(maxAct)
        eval(unwrappedMax, colNorms)
        return SwiGLUNeuronImplantCore.rankDonorNeurons(
            maxAbsActivations: unwrappedMax.asArray(Float.self).map(Double.init),
            downColumnNorms: colNorms.asArray(Float.self).map(Double.init),
            topK: topK
        )
    }
}

private final class FullSequenceInputTap: Linear {
    private let original: (MLXArray) -> MLXArray
    private let record: (MLXArray) -> Void

    init(_ linear: Linear, record: @escaping (MLXArray) -> Void) {
        self.original = { linear($0) }
        self.record = record
        super.init(weight: linear.weight, bias: linear.bias)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        record(stopGradient(x))
        return original(x)
    }
}
