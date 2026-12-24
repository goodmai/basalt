import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltAppCore
@testable import BasaltCore
@testable import BasaltInference

@Suite("Frontier 2027 M8 Modality-Depth, Omni Skills, and PartGround Core Tests")
struct Frontier2027M8ModalityPartGroundCoreTests {
    @Test("Modality-depth routing handles single layer, exact formula, clamp, and freeze mask")
    func modalityDepthRoutingFormulasAndBounds() throws {
        #expect(try ModalityDepthRouterCore.depthRatio(layerIndex: 0, totalLayers: 1) == 0.0)
        let singleConfig = ModalityDepthRouteConfig(
            totalLayers: 1,
            basePerceptionWeight: 0.5,
            depthBias: 0.8,
            freezePerceptionThreshold: 0.9
        )
        let singleGate = try ModalityDepthRouterCore.routeWeights(layerIndex: 0, visualRatio: 0.5, config: singleConfig)
        #expect(abs(singleGate.perceptionWeight - 0.9) < 1e-12)
        #expect(abs(singleGate.reasoningWeight - 0.1) < 1e-12)
        #expect(abs((singleGate.perceptionWeight + singleGate.reasoningWeight) - 1.0) < 1e-12)
        #expect(singleGate.isFrozen)

        let clamped = try ModalityDepthRouterCore.routeWeights(layerIndex: 0, visualRatio: 1.0, config: singleConfig)
        #expect(clamped.perceptionWeight == 1.0)
        #expect(clamped.reasoningWeight == 0.0)

        let deepConfig = ModalityDepthRouteConfig(
            totalLayers: 5,
            basePerceptionWeight: 0.4,
            depthBias: 0.5,
            freezePerceptionThreshold: 0.75
        )
        let freezeMask = try ModalityDepthRouterCore.layerFreezeMask(visualRatio: 1.0, config: deepConfig)
        #expect(freezeMask == [true, true, false, false, false])
        #expect(try ModalityDepthRouterCore.layerFreezeMask(visualRatio: 0.0, config: deepConfig) == Array(repeating: false, count: 5))

        for layer in 0..<deepConfig.totalLayers {
            let gate = try ModalityDepthRouterCore.routeWeights(layerIndex: layer, visualRatio: 0.7, config: deepConfig)
            let d = Double(layer) / 4.0
            let expectedPerc = min(1.0, 0.4 + 0.5 * (1.0 - d) * 0.7)
            #expect(abs(gate.depthRatio - d) < 1e-12)
            #expect(abs(gate.perceptionWeight - expectedPerc) < 1e-12)
            #expect(abs((gate.perceptionWeight + gate.reasoningWeight) - 1.0) < 1e-12)
        }

        #expect(throws: ModalityPartGroundError.self) {
            try ModalityDepthRouterCore.depthRatio(layerIndex: 0, totalLayers: 0)
        }
        #expect(throws: ModalityPartGroundError.self) {
            try ModalityDepthRouterCore.routeWeights(layerIndex: 5, visualRatio: 0.5, config: deepConfig)
        }
        #expect(throws: ModalityPartGroundError.self) {
            try ModalityDepthRouterCore.routeWeights(layerIndex: 0, visualRatio: .nan, config: deepConfig)
        }
    }

    @Test("Omni skill tracker enforces bounded ring, monotonic turns, interruption epoch bump, and transfer")
    func omniSkillTrackerLifecycleAndGuards() throws {
        var state = try OmniSkillTrackerState(capacity: 3, initialEpoch: 1)
        let t0 = OmniInteractionTurn(turnIndex: 0, epoch: 1, modality: .image, skill: .grounding, alignmentScore: 0.6, succeeded: true)
        let t1 = OmniInteractionTurn(turnIndex: 2, epoch: 1, modality: .video, skill: .spatialTracking, alignmentScore: 0.8, succeeded: true)
        let t2 = OmniInteractionTurn(turnIndex: 3, epoch: 1, modality: .audio, skill: .audioVisualSync, alignmentScore: 0.4, succeeded: false)
        let t3 = OmniInteractionTurn(turnIndex: 4, epoch: 1, modality: .omni, skill: .sceneEditing, alignmentScore: 0.9, succeeded: true)
        state = try OmniInteractionSkillCore.recordTurn(t0, into: state)
        state = try OmniInteractionSkillCore.recordTurn(t1, into: state)
        state = try OmniInteractionSkillCore.recordTurn(t2, into: state)

        #expect(throws: ModalityPartGroundError.nonMonotonicTurn(expectedAfter: 3, actual: 3)) {
            try OmniInteractionSkillCore.recordTurn(
                OmniInteractionTurn(turnIndex: 3, epoch: 1, modality: .text, skill: .toolUse, alignmentScore: 0.5, succeeded: true),
                into: state
            )
        }
        #expect(throws: ModalityPartGroundError.nonMonotonicTurn(expectedAfter: 3, actual: 1)) {
            try OmniInteractionSkillCore.recordTurn(
                OmniInteractionTurn(turnIndex: 1, epoch: 1, modality: .text, skill: .toolUse, alignmentScore: 0.5, succeeded: true),
                into: state
            )
        }
        #expect(throws: ModalityPartGroundError.nonFiniteValue("alignmentScore")) {
            try OmniInteractionSkillCore.recordTurn(
                OmniInteractionTurn(turnIndex: 4, epoch: 1, modality: .text, skill: .toolUse, alignmentScore: .infinity, succeeded: true),
                into: state
            )
        }

        state = try OmniInteractionSkillCore.recordTurn(t3, into: state)
        #expect(state.turns.count == 3)
        #expect(state.turns.map(\.turnIndex) == [2, 3, 4])
        #expect(state.totalAcceptedTurns == 4)

        let transfer = try OmniInteractionSkillCore.evaluateTransfer(
            state: state,
            sourceSkill: .audioVisualSync,
            targetSkill: .sceneEditing,
            minSamples: 1
        )
        #expect(transfer.isPositiveTransfer)
        #expect(abs(transfer.transferDelta - 1.0) < 1e-12)

        let negative = try OmniInteractionSkillCore.evaluateTransfer(
            state: state,
            sourceSkill: .sceneEditing,
            targetSkill: .audioVisualSync,
            minSamples: 1
        )
        #expect(!negative.isPositiveTransfer)
        let insufficient = try OmniInteractionSkillCore.evaluateTransfer(
            state: state,
            sourceSkill: .audioVisualSync,
            targetSkill: .sceneEditing,
            minSamples: 2
        )
        #expect(!insufficient.isPositiveTransfer)
        #expect(throws: ModalityPartGroundError.invalidConfig("minSamples must be >= 1")) {
            try OmniInteractionSkillCore.evaluateTransfer(
                state: state,
                sourceSkill: .audioVisualSync,
                targetSkill: .sceneEditing,
                minSamples: 0
            )
        }

        let bumped = try OmniInteractionSkillCore.resetForInterruption(state)
        #expect(bumped.epoch == 2)
        try state.resetForInterruption()
        #expect(state.epoch == 2)
        #expect(state.turns.isEmpty)
        #expect(state.lastTurnIndex == nil)
        #expect(throws: ModalityPartGroundError.staleEpoch(expected: 2, actual: 1)) {
            try OmniInteractionSkillCore.recordTurn(
                OmniInteractionTurn(turnIndex: 0, epoch: 1, modality: .omni, skill: .interruptionRecovery, alignmentScore: 0.7, succeeded: true),
                into: state
            )
        }

        let recovered = OmniInteractionTurn(
            turnIndex: 0,
            epoch: 2,
            modality: .omni,
            skill: .interruptionRecovery,
            alignmentScore: 0.85,
            succeeded: true
        )
        state = try OmniInteractionSkillCore.recordTurn(recovered, into: state)
        #expect(state.turns.count == 1)
        #expect(state.turns[0].epoch == 2)
    }

    @Test("PartGround rejects injection IDs, cycles, overflows, and rolls back edits atomically")
    func partGroundValidationAndAtomicEdits() throws {
        for badID in ["", "0part", "part-1", "p0) | move(", "a\nb", "a;b", String(repeating: "x", count: 33), "п0"] {
            #expect(!PartGroundCore.isValidPartID(badID))
        }
        for goodID in ["a", "_root", "Base_Plate_12", String(repeating: "A", count: 32)] {
            #expect(PartGroundCore.isValidPartID(goodID))
        }

        let base = PartGroundPart(id: "base", primitive: .box, size: SIMD3(60, 30, 4), center: SIMD3(0, 0, 2))
        let column = PartGroundPart(id: "col", primitive: .cylinder, size: SIMD3(8, 8, 12), center: SIMD3(-20, 0, 10), parentID: "base")
        let cap = PartGroundPart(id: "cap", primitive: .ellipsoid, size: SIMD3(8, 8, 8), center: SIMD3(20, 0, 8), parentID: "col")
        let program = PartGroundProgram(parts: [base, column, cap])
        try PartGroundCore.validate(program)

        #expect(throws: ModalityPartGroundError.invalidPartID("p0) | move(")) {
            try PartGroundCore.apply(
                edits: [.add(PartGroundPart(id: "p0) | move(", primitive: .box, size: SIMD3(1, 1, 1), center: .zero))],
                to: program
            )
        }
        #expect(throws: ModalityPartGroundError.cyclicParentGraph(partID: "base")) {
            try PartGroundCore.apply(
                edits: [.reparent(id: "base", parentID: "cap")],
                to: program
            )
        }
        #expect(throws: ModalityPartGroundError.arithmeticOverflow(partID: "base", axis: "x")) {
            try PartGroundCore.apply(
                edits: [
                    .translate(id: "base", delta: SIMD3(10, 0, 0)),
                    .translate(id: "base", delta: SIMD3(Int.max, 0, 0)),
                ],
                to: program
            )
        }
        #expect(throws: ModalityPartGroundError.arithmeticOverflow(partID: "base", axis: "x")) {
            try PartGroundCore.apply(
                edits: [.translate(id: "base", delta: SIMD3(Int.min, 0, 0))],
                to: PartGroundProgram(parts: [PartGroundPart(id: "base", primitive: .box, size: SIMD3(1, 1, 1), center: SIMD3(-1, 0, 0))])
            )
        }
        #expect(throws: ModalityPartGroundError.invalidPartID("bad id")) {
            try PartGroundCore.apply(edits: [.reparent(id: "col", parentID: "bad id")], to: program)
        }
        #expect(throws: ModalityPartGroundError.unknownPartID("base")) {
            try PartGroundCore.apply(edits: [.remove(id: "base")], to: program)
        }
        #expect(program.parts[0].center == SIMD3(0, 0, 2))

        let edited = try PartGroundCore.apply(
            edits: [
                .translate(id: "col", delta: SIMD3(2, 0, 0)),
                .resize(id: "cap", size: SIMD3(10, 10, 10)),
                .replacePrimitive(id: "base", primitive: .cylinder),
                .reparent(id: "col", parentID: nil),
                .remove(id: "base"),
            ],
            to: program
        )
        #expect(edited.parts.count == 2)
        #expect(edited.parts[0].center == SIMD3(-18, 0, 10))
        #expect(edited.parts[1].size == SIMD3(10, 10, 10))

        let plan = try PartGroundCore.toScultaPlan(program)
        let jsonData = try PartGroundCore.renderScultaJSON(program)
        #expect(jsonData.count <= ScultaScene.planLimit)
        let reparsed = try ScultaScene.parse(jsonData)
        #expect(reparsed == plan)
        let roundTrip = try PartGroundCore.fromScultaPlan(reparsed)
        #expect(roundTrip.parts.count == 3)
        #expect(roundTrip.parts[0].id == "part0")
        #expect(ScultaMesh(reparsed).triangleCount == 636)
    }
}

@Suite("Frontier 2027 M8 PartGround Boundary Tests")
struct Frontier2027M8PartGroundBoundaryTests {
    @Test("PartGround enforces exact 1...32 count, size, and center boundaries")
    func partGroundNumericBoundaries() throws {
        #expect(throws: ModalityPartGroundError.partCountOutOfRange(0)) {
            try PartGroundCore.validate(PartGroundProgram(parts: []))
        }
        var maxList: [PartGroundPart] = []
        for i in 0..<PartGroundCore.maxParts {
            maxList.append(PartGroundPart(
                id: "p\(i)",
                primitive: .box,
                size: SIMD3(1, 1000, 1),
                center: SIMD3(-10_000, 0, 10_000)
            ))
        }
        let full = PartGroundProgram(parts: maxList)
        try PartGroundCore.validate(full)
        #expect(throws: ModalityPartGroundError.partCountOutOfRange(33)) {
            try PartGroundCore.apply(
                edits: [.add(PartGroundPart(id: "extra", primitive: .box, size: SIMD3(1, 1, 1), center: .zero))],
                to: full
            )
        }
        #expect(throws: ModalityPartGroundError.sizeOutOfRange(partID: "p0", axis: "y", value: 1001)) {
            try PartGroundCore.apply(edits: [.resize(id: "p0", size: SIMD3(1, 1001, 1))], to: full)
        }
        #expect(throws: ModalityPartGroundError.centerOutOfRange(partID: "p0", axis: "z", value: 10_001)) {
            try PartGroundCore.apply(edits: [.moveTo(id: "p0", center: SIMD3(0, 0, 10_001))], to: full)
        }
    }
}

@Suite("Frontier 2027 M8 Modality-Depth, Omni Skills, and PartGround MLX Tests", .serialized)
struct Frontier2027M8ModalityPartGroundMLXTests {
    @Test("ModalityDepthRoutedBlock keeps independent ModuleInfo weights and matches FP32 reference")
    func routedBlockIndependenceAndParity() throws {
        let cfg = ModalityDepthRouteConfig(totalLayers: 4, basePerceptionWeight: 0.45, depthBias: 0.5, freezePerceptionThreshold: 0.8)
        let block = try withRandomState(MLXRandom.RandomState(seed: 1730)) {
            let created = try ModalityDepthRoutedBlock(hiddenSize: 16, layerIndex: 0, config: cfg)
            eval(created)
            return created
        }
        let beforeReason = block.reasoningProj.weight.asType(.float32) + MLXArray(Float(0), dtype: .float32)
        eval(beforeReason)
        let bumpedPerc = block.perceptionProj.weight.asType(.float32) + MLXArray(Float(1.0), dtype: .float32)
        try block.perceptionProj.update(parameters: ModuleParameters.unflattened(["weight": bumpedPerc]), verify: [.noUnusedKeys])
        eval(block.perceptionProj.weight, block.reasoningProj.weight)
        #expect(arrayEqual(block.reasoningProj.weight.asType(.float32), beforeReason).item(Bool.self))
        #expect(!allClose(block.perceptionProj.weight.asType(.float32), block.reasoningProj.weight.asType(.float32)).item(Bool.self))

        let x = MLXRandom.normal([1, 5, 16], key: MLXRandom.key(1731))
        let (out, gate) = try block(x, visualRatio: 0.6)
        let expected = block.perceptionProj(x).asType(.float32) * Float(gate.perceptionWeight)
            + block.reasoningProj(x).asType(.float32) * Float(gate.reasoningWeight)
        #expect(allClose(out.asType(.float32), expected, rtol: 1e-5, atol: 1e-5).item(Bool.self))
        #expect(abs((gate.perceptionWeight + gate.reasoningWeight) - 1.0) < 1e-12)
    }

    @Test("OmniSkillGroundingMLX computes FP32 cosine safely and rejects stale epochs")
    func omniGroundingAlignmentAndTurnEval() throws {
        let a = MLXArray([Float(1), 0, 0, 0])
        let b = MLXArray([Float(0), 1, 0, 0])
        let neg = MLXArray([Float(-2), 0, 0, 0])
        let tiny = MLXArray([Float(1e-12), 0, 0, 0])
        let huge = MLXArray([Float(1e20), 0, 0, 0])
        #expect(abs(try OmniSkillGroundingMLX.scoreGroundingAlignment(textFeatures: a, visualFeatures: a) - 1.0) < 1e-5)
        #expect(abs(try OmniSkillGroundingMLX.scoreGroundingAlignment(textFeatures: a, visualFeatures: b)) < 1e-5)
        #expect(abs(try OmniSkillGroundingMLX.scoreGroundingAlignment(textFeatures: a, visualFeatures: neg) + 1.0) < 1e-5)
        #expect(try OmniSkillGroundingMLX.scoreGroundingAlignment(textFeatures: tiny, visualFeatures: a) == 0.0)
        #expect(abs(try OmniSkillGroundingMLX.scoreGroundingAlignment(textFeatures: huge, visualFeatures: huge) - 1.0) < 1e-5)
        #expect(throws: ModalityPartGroundError.nonFiniteValue("groundingFeatures")) {
            try OmniSkillGroundingMLX.scoreGroundingAlignment(textFeatures: MLXArray([Float.nan, 1]), visualFeatures: MLXArray([Float(1), 1]))
        }

        var state = try OmniSkillTrackerState(capacity: 4, initialEpoch: 0)
        let desc = OmniTurnDescriptor(turnIndex: 0, epoch: 0, modality: .image, skill: .grounding, minAlignmentThreshold: 0.7)
        let result = try OmniSkillGroundingMLX.evaluateOmniTurn(descriptor: desc, textFeatures: a, visualFeatures: a, state: state)
        state = result.state
        #expect(result.turn.succeeded)
        try state.resetForInterruption()
        #expect(throws: ModalityPartGroundError.staleEpoch(expected: 1, actual: 0)) {
            try OmniSkillGroundingMLX.evaluateOmniTurn(descriptor: desc, textFeatures: a, visualFeatures: a, state: state)
        }
        #expect(throws: ModalityPartGroundError.self) {
            _ = try OmniSkillTrackerState(capacity: 4, initialEpoch: UInt64.max)
        }
        let badJSON = Data(#"{"capacity":4,"epoch":18446744073709551615,"totalAcceptedTurns":9223372036854775807,"lastTurnIndex":null,"turns":[{"turnIndex":0,"epoch":0,"modality":"image","skill":"grounding","alignmentScore":42,"succeeded":true}]}"#.utf8)
        #expect(throws: (any Error).self) { _ = try JSONDecoder().decode(OmniSkillTrackerState.self, from: badJSON) }
        let staleLastJSON = Data(#"{"capacity":4,"epoch":1,"totalAcceptedTurns":5,"lastTurnIndex":null,"turns":[]}"#.utf8)
        #expect(throws: (any Error).self) { _ = try JSONDecoder().decode(OmniSkillTrackerState.self, from: staleLastJSON) }
        let badScoreJSON = Data(#"{"capacity":4,"epoch":0,"totalAcceptedTurns":1,"lastTurnIndex":0,"turns":[{"turnIndex":0,"epoch":0,"modality":"image","skill":"grounding","alignmentScore":42,"succeeded":true}]}"#.utf8)
        #expect(throws: (any Error).self) { _ = try JSONDecoder().decode(OmniSkillTrackerState.self, from: badScoreJSON) }
        let hugeTotalJSON = Data(#"{"capacity":4,"epoch":0,"totalAcceptedTurns":9223372036854775807,"lastTurnIndex":0,"turns":[{"turnIndex":0,"epoch":0,"modality":"image","skill":"grounding","alignmentScore":0.5,"succeeded":true}]}"#.utf8)
        #expect(throws: (any Error).self) { _ = try JSONDecoder().decode(OmniSkillTrackerState.self, from: hugeTotalJSON) }
        var nearMax = try OmniSkillTrackerState(capacity: 2, initialEpoch: UInt64.max - 1)
        #expect(throws: ModalityPartGroundError.self) { try nearMax.resetForInterruption() }
        let evictedGapJSON = Data(#"{"capacity":2,"epoch":0,"totalAcceptedTurns":10,"lastTurnIndex":9,"turns":[{"turnIndex":0,"epoch":0,"modality":"image","skill":"grounding","alignmentScore":0.5,"succeeded":true},{"turnIndex":9,"epoch":0,"modality":"image","skill":"grounding","alignmentScore":0.5,"succeeded":true}]}"#.utf8)
        #expect(throws: (any Error).self) { _ = try JSONDecoder().decode(OmniSkillTrackerState.self, from: evictedGapJSON) }
    }

    @Test("PartGroundMLX resolves tied primitive logits by lowest valid ID across candidate orders")
    func partGroundLowestIDTieBreakAndMesh() throws {
        let orders: [[Int]] = [[0, 1, 2], [2, 1, 0], [1, 2, 0], [99, 2, -1, 1, 0]]
        for order in orders {
            let tied = MLXArray(Array(repeating: Float(0.75), count: order.count), [1, order.count])
            let program = try PartGroundMLX.groundPartPredictions(
                partIDs: ["base"],
                primitiveLogits: tied,
                sizes: [SIMD3(20, 20, 10)],
                centers: [SIMD3(0, 0, 5)],
                candidateKindIDs: order
            )
            #expect(program.parts[0].primitive == .box)
        }

        let logits = MLXArray([
            Float(-1.0), 2.5, 2.5,
            Float(3.0), 3.5, 0.2,
            Float(4.0), 0.1, 0.2,
        ], [3, 3])
        let program = try PartGroundMLX.groundPartPredictions(
            partIDs: ["base", "stem", "dome"],
            primitiveLogits: logits,
            sizes: [SIMD3(20, 20, 6), SIMD3(10, 10, 20), SIMD3(14, 14, 14)],
            centers: [SIMD3(0, 0, 3), SIMD3(0, 0, 16), SIMD3(0, 0, 33)],
            candidateKindIDs: [2, 1, 0]
        )
        #expect(program.parts.map(\.primitive) == [.box, .cylinder, .ellipsoid])
        let plan = try PartGroundCore.toScultaPlan(program)
        let parsed = try ScultaScene.parse(try PartGroundCore.renderScultaJSON(program))
        #expect(parsed == plan)
        #expect(ScultaMesh(parsed).triangleCount == 636)
    }

    @Test("Parity on TinyModel gigachat35Omni matches stock multimodal forward and FP32 depth routing")
    func parityOnGigaChat35Omni() throws {
        let omni = try #require(try TinyModel.make(.gigachat35Omni) as? GigaChat35OmniModel)
        let cfg = omni.configuration
        let hiddenSize = cfg.textConfig.hiddenSize
        let img = MLXRandom.normal([1, 16, 16, 3], key: MLXRandom.key(1732)) * Float(0.2)
        let imgEmb = omni.encodeVision(img).reshaped(-1, hiddenSize)
        let tokens: [Int32] = [1, Int32(cfg.imageTokenId), Int32(cfg.imageTokenId), Int32(cfg.imageTokenId), Int32(cfg.imageTokenId), 9]
        let ids = MLXArray(tokens)[.newAxis]
        let mask = try OmniSkillGroundingMLX.visualTokenMask(tokenIDs: ids, visualTokenIDs: [Int32(cfg.imageTokenId), Int32(cfg.videoTokenId)])
        eval(mask)
        #expect(mask.reshaped(-1).asArray(Bool.self) == [false, true, true, true, true, false])

        let spliced = try omni.spliceMultimodalEmbeddings(textIds: ids, imageEmbeddings: imgEmb)
        let hidden = omni.languageModel.model.forwardHidden(spliced, cache: nil)
        let directLogits = omni.languageModel.projectLogits(hidden)[0, -1]
        let cache = try omni.newCache(parameters: nil)
        guard case .logits(let prepared) = try omni.prepare(
            LMInput(text: .init(tokens: ids), image: .init(pixels: img)),
            cache: cache,
            state: nil,
            prefill: PrefillParameters(stepSize: 16)
        ) else {
            Issue.record("Expected .logits from GigaChat35Omni prepare")
            return
        }
        #expect(allClose(directLogits, prepared.logits[0, -1], rtol: 1e-4, atol: 1e-4).item(Bool.self))

        let visualRatio = Double(mask.asType(.int32).sum().item(Int.self)) / Double(tokens.count)
        let routeCfg = ModalityDepthRouteConfig(totalLayers: cfg.textConfig.numHiddenLayers)
        let routedBlock = try ModalityDepthRoutedBlock(hiddenSize: hiddenSize, layerIndex: 0, config: routeCfg)
        let (routed, gate) = try routedBlock(hidden, visualRatio: visualRatio)
        let ref = routedBlock.perceptionProj(hidden).asType(.float32) * Float(gate.perceptionWeight)
            + routedBlock.reasoningProj(hidden).asType(.float32) * Float(gate.reasoningWeight)
        #expect(allClose(routed.asType(.float32), ref, rtol: 1e-5, atol: 1e-5).item(Bool.self))
        let selfAlign = try OmniSkillGroundingMLX.scoreGroundingAlignment(textFeatures: directLogits, visualFeatures: prepared.logits[0, -1])
        #expect(abs(selfAlign - 1.0) < 1e-4)
    }

    @Test("Parity on TinyModel lfm3VL matches stock logits and lowest-ID PartGround selection")
    func parityOnLFM3VL() throws {
        let vlm = try #require(try TinyModel.make(.lfm3VL) as? LFM3VL)
        let patchDim = 3 * 2 * 4 * 4
        let pixels = MLXRandom.normal([16, patchDim], key: MLXRandom.key(9712))
        let tokens: [Int32] = [1, 10, 238, 240, 240, 240, 240, 239, 12, 13, 14, 15, 16]
        let tokenArr = MLXArray(tokens)[.newAxis]
        let mask = try OmniSkillGroundingMLX.visualTokenMask(
            tokenIDs: tokenArr,
            visualTokenIDs: [Int32(vlm.config.imageTokenId), Int32(vlm.config.videoTokenId)]
        )
        eval(mask)
        #expect(mask.reshaped(-1).asArray(Bool.self) == [false, false, false, true, true, true, true, false, false, false, false, false, false])

        let input = LMInput(text: .init(tokens: tokenArr), image: .init(pixels: pixels, frames: [THW(1, 4, 4)]))
        let cache = try vlm.newCache(parameters: nil)
        guard case .logits(let out) = try vlm.prepare(input, cache: cache, state: nil, prefill: PrefillParameters(stepSize: 64)) else {
            Issue.record("Expected .logits from LFM3VL prepare")
            return
        }
        let hiddenSize = vlm.config.textConfiguration.hiddenSize
        let slice = out.logits[0, -1, 0..<hiddenSize].reshaped(1, 1, hiddenSize)
        let visualRatio = Double(mask.asType(.int32).sum().item(Int.self)) / Double(tokens.count)
        let routeCfg = ModalityDepthRouteConfig(totalLayers: vlm.config.textConfiguration.hiddenLayers)
        let routedBlock = try ModalityDepthRoutedBlock(hiddenSize: hiddenSize, layerIndex: 1, config: routeCfg)
        let (routed, gate) = try routedBlock(slice, visualRatio: visualRatio)
        let ref = routedBlock.perceptionProj(slice).asType(.float32) * Float(gate.perceptionWeight)
            + routedBlock.reasoningProj(slice).asType(.float32) * Float(gate.reasoningWeight)
        #expect(allClose(routed.asType(.float32), ref, rtol: 1e-5, atol: 1e-5).item(Bool.self))

        let primLogits = out.logits[0, -1, 0..<3].reshaped(1, 3)
        eval(primLogits)
        let stockWinner = argMax(primLogits, axis: -1).item(Int.self)
        let grounded = try PartGroundMLX.groundPartPredictions(
            partIDs: ["part0"],
            primitiveLogits: primLogits,
            sizes: [SIMD3(30, 30, 10)],
            centers: [SIMD3(0, 0, 5)]
        )
        #expect(grounded.parts[0].primitive.rawValue == stockWinner)
        let parsed = try ScultaScene.parse(try PartGroundCore.renderScultaJSON(grounded))
        #expect(ScultaMesh(parsed).triangleCount > 0)
    }
}
