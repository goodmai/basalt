import BasaltSolver
import BasaltSolverMLX
import Foundation
import MLX
import Testing

private struct DiamondTranspositionState: CrazyAraSearchState {
    let x: Int
    let y: Int
    let actions: [Int]
    let encoder: CrazyAraBoardTensorEncoder

    var ply: Int { x + y }

    var transpositionKey: UInt64 {
        UInt64((x & 0xFF) | ((y & 0xFF) << 8) | ((ply & 0xFF) << 16))
    }

    var terminalValue: Float? {
        guard ply >= 4 else { return nil }
        return x == y ? 0.5 : -0.25
    }

    func legalActionIndices() -> [Int] {
        guard ply < 4 else { return [] }
        var legal: [Int] = []
        if x < 2 { legal.append(actions[0]) }
        if y < 2 { legal.append(actions[1]) }
        if x < 2, y < 2, actions.count > 2 { legal.append(actions[2]) }
        return legal
    }

    func applying(actionIndex: Int) -> DiamondTranspositionState {
        if actionIndex == actions[0] {
            return DiamondTranspositionState(x: min(2, x + 1), y: y, actions: actions, encoder: encoder)
        }
        if actionIndex == actions[1] {
            return DiamondTranspositionState(x: x, y: min(2, y + 1), actions: actions, encoder: encoder)
        }
        return DiamondTranspositionState(x: min(2, x + 1), y: min(2, y + 1), actions: actions, encoder: encoder)
    }

    func encodePlanes() -> MLXArray {
        var pos = VariantBoardPosition(geometry: .chess, sideToMove: ply.isMultiple(of: 2) ? .first : .second)
        pos.squares[4] = VariantBoardPiece(side: .first, kind: 5)
        pos.squares[60] = VariantBoardPiece(side: .second, kind: 5)
        pos.squares[(y * 8) + x + 8] = VariantBoardPiece(side: .first, kind: 0)
        let state = CrazyAraBoardState(position: pos, repetitionCount: 0, variantIndex: 0)
        return (try? encoder.encode(state, layout: .nhwc)) ?? MLX.zeros([1, 8, 8, encoder.spec.channelCount])
    }
}

private struct TerminalSearchState: CrazyAraSearchState {
    let value: Float
    let channels: Int
    var transpositionKey: UInt64 { 0xCAFE }
    var terminalValue: Float? { value }
    func legalActionIndices() -> [Int] { [] }
    func applying(actionIndex: Int) -> TerminalSearchState { self }
    func encodePlanes() -> MLXArray { MLX.zeros([1, 8, 8, channels]) }
}

@Suite("CrazyAra Policy Codecs, Multi-Plane Board Encoder, and Batched DAG MCTS (#1365)")
struct CrazyAraPolicyCodecAndMCTSTests {
    @Test("Policy codecs enforce exact dimensions 1858, 2272, 4992 and deterministic encode-decode bijection")
    func policyCodecDimensionsAndBijection() throws {
        #expect(CrazyAraActionSpace.lc0_1858.policyDimension == 1858)
        #expect(CrazyAraActionSpace.classicAra_2272.policyDimension == 2272)
        #expect(CrazyAraActionSpace.crazyAra_4992.policyDimension == 4992)
        #expect(!CrazyAraActionSpace.lc0_1858.supportsDrops)
        #expect(CrazyAraActionSpace.classicAra_2272.supportsDrops)
        #expect(CrazyAraActionSpace.crazyAra_4992.supportsDrops)

        for space in [CrazyAraActionSpace.lc0_1858, .classicAra_2272] {
            let codec = CrazyAraPolicyCodec(actionSpace: space)
            var seen: Set<CrazyAraPolicyMove> = []
            seen.reserveCapacity(codec.policyDimension)
            for idx in 0 ..< codec.policyDimension {
                let move = try #require(codec.decode(idx))
                #expect(codec.encode(move) == idx)
                seen.insert(move)
            }
            #expect(seen.count == codec.policyDimension)
        }

        let mapCodec = CrazyAraPolicyCodec(actionSpace: .crazyAra_4992)
        var mapSeen: Set<CrazyAraPolicyMove> = []
        for idx in 0 ..< mapCodec.policyDimension {
            if let move = mapCodec.decode(idx) {
                #expect(mapCodec.encode(move) == idx)
                mapSeen.insert(move)
            }
        }
        #expect(mapSeen.count == 2228)
    }

    @Test("Policy codecs round-trip normal moves, underpromotions, Crazyhouse drops, and reject invalid inputs")
    func policyCodecMovesAndBoundsRejection() throws {
        let queenRay = CrazyAraPolicyMove.normal(from: 12, to: 28, promotion: nil)
        let knightJump = CrazyAraPolicyMove.normal(from: 1, to: 18, promotion: nil)
        let whiteUnderpromo = CrazyAraPolicyMove.normal(from: 52, to: 60, promotion: .knight)
        let blackUnderpromo = CrazyAraPolicyMove.normal(from: 8, to: 0, promotion: .rook)
        let pawnDrop = CrazyAraPolicyMove.drop(piece: .pawn, to: 28)
        let queenDrop = CrazyAraPolicyMove.drop(piece: .queen, to: 63)

        for space in CrazyAraActionSpace.allCases {
            let codec = CrazyAraPolicyCodec(actionSpace: space)
            for move in [queenRay, knightJump, whiteUnderpromo] {
                let idx = try codec.encodeStrict(move)
                #expect(idx >= 0 && idx < codec.policyDimension)
                #expect(try codec.decodeStrict(idx) == move)
            }
            #expect(codec.decode(-1) == nil)
            #expect(codec.decode(codec.policyDimension) == nil)
            #expect(codec.decode(codec.policyDimension + 50) == nil)
            #expect(codec.encode(.normal(from: 10, to: 10, promotion: nil)) == nil)
            #expect(codec.encode(.normal(from: -1, to: 8, promotion: nil)) == nil)
            #expect(codec.encode(.normal(from: 0, to: 64, promotion: nil)) == nil)
            #expect(codec.encode(.normal(from: 0, to: 11, promotion: nil)) == nil)
            #expect(throws: MultiGameModelError.self) { _ = try codec.decodeStrict(-5) }
            #expect(throws: MultiGameModelError.self) { _ = try codec.encodeStrict(.normal(from: 0, to: 11)) }
        }

        let lc0 = CrazyAraPolicyCodec(actionSpace: .lc0_1858)
        #expect(lc0.encode(pawnDrop) == nil)
        #expect(lc0.encode(queenDrop) == nil)

        for space in [CrazyAraActionSpace.classicAra_2272, .crazyAra_4992] {
            let codec = CrazyAraPolicyCodec(actionSpace: space)
            for move in [blackUnderpromo, pawnDrop, queenDrop] {
                let idx = try #require(codec.encode(move))
                #expect(codec.decode(idx) == move)
            }
            #expect(codec.encode(.drop(piece: .pawn, to: 0)) == nil)
            #expect(codec.encode(.drop(piece: .pawn, to: 63)) == nil)
        }
    }

    private static func makeRichCrazyhouseState() -> CrazyAraBoardState {
        var pos = VariantBoardPosition(
            geometry: .crazyhouse,
            pockets: [[2, 1, 0, 0, 1], [0, 4, 1, 0, 0]],
            sideToMove: .first,
            kingSquares: [4, 60]
        )
        pos.squares[4] = VariantBoardPiece(side: .first, kind: 5)
        pos.squares[28] = VariantBoardPiece(side: .first, kind: 4)
        pos.squares[60] = VariantBoardPiece(side: .second, kind: 5)
        var state = CrazyAraBoardState(
            position: pos,
            repetitionCount: 2,
            castlingRights: CrazyAraCastlingRights(firstKingside: true, firstQueenside: false, secondKingside: false, secondQueenside: true),
            enPassantSquare: 20,
            promotedSquares: [28],
            variantIndex: 3
        )
        state.noProgressCount = 20
        state.fullmoveCount = 40
        return state
    }

    @Test("Multi-plane board encoder produces 34..52 x 8 x 8 NCHW and NHWC tensors with exact feature placement")
    func multiPlaneBoardEncoderShapesAndFeatures() throws {
        let state = Self.makeRichCrazyhouseState()
        for channels in [34, 42, 52] {
            let spec = try CrazyAraPlaneEncodingSpec(channelCount: channels, layout: .nhwc, maxPocketNorm: 16.0)
            let encoder = CrazyAraBoardTensorEncoder(spec: spec)
            let nchw = try encoder.encode(state, layout: .nchw)
            let nhwc = try encoder.encode(state, layout: .nhwc)
            MLX.eval([nchw, nhwc])
            #expect(nchw.shape == [1, channels, 8, 8])
            #expect(nhwc.shape == [1, 8, 8, channels])

            let nchwVals = nchw.asArray(Float.self)
            let nhwcVals = nhwc.asArray(Float.self)
            let nchwFinite = nchwVals.allSatisfy { $0.isFinite }
            let nhwcFinite = nhwcVals.allSatisfy { $0.isFinite }
            #expect(nchwFinite && nhwcFinite)

            let transposed = nchw.transposed(0, 2, 3, 1)
            MLX.eval(transposed)
            #expect(transposed.asArray(Float.self) == nhwcVals)

            #expect(nchwVals[5 * 64 + 4] == 1.0 && nchwVals[4 * 64 + 28] == 1.0 && nchwVals[11 * 64 + 60] == 1.0)
            #expect(nchwVals[12 * 64] == 1.0 && nchwVals[13 * 64] == 1.0)
            #expect(abs(nchwVals[14 * 64] - (2.0 / 16.0)) <= 1e-6 && abs(nchwVals[20 * 64] - (4.0 / 16.0)) <= 1e-6)
            #expect(nchwVals[24 * 64 + 20] == 1.0 && nchwVals[25 * 64] == 1.0)
            #expect(nchwVals[26 * 64] == 1.0 && nchwVals[27 * 64] == 0.0 && nchwVals[28 * 64] == 0.0 && nchwVals[29 * 64] == 1.0)
            #expect(nchwVals[32 * 64 + 28] == 1.0)
            if channels >= 38 {
                #expect(nchwVals[37 * 64] == 1.0 && nchwVals[34 * 64] == 0.0)
            }
        }

        let batch = try CrazyAraBoardTensorEncoder(spec: .multiAra52).encodeBatch([state, state], layout: .nhwc)
        #expect(batch.shape == [2, 8, 8, 52])
        #expect(throws: MultiGameModelError.self) { _ = try CrazyAraPlaneEncodingSpec(channelCount: 33) }
        #expect(throws: MultiGameModelError.self) { _ = try CrazyAraPlaneEncodingSpec(channelCount: 53) }
        #expect(throws: MultiGameModelError.self) { _ = try CrazyAraPlaneEncodingSpec(channelCount: 34, maxPocketNorm: 0) }
        let shogiState = CrazyAraBoardState(position: VariantBoardPosition(geometry: .shogi))
        #expect(throws: MultiGameModelError.self) { _ = try CrazyAraBoardTensorEncoder().encode(shogiState) }
        #expect(throws: MultiGameModelError.self) { _ = try CrazyAraBoardTensorEncoder().encodeBatch([]) }
    }
}

extension CrazyAraPolicyCodecAndMCTSTests {
    @Test("Batched PUCT DAG MCTS with tiny CrazyAraRISEv2Model enforces virtual-loss symmetry, DAG reuse, legal support, and finite root Q")
    func batchedMCTSWithCrazyAraRISEv2() throws {
        let codec = CrazyAraPolicyCodec(actionSpace: .lc0_1858)
        let actionX = try codec.encodeStrict(.normal(from: 12, to: 20, promotion: nil))
        let actionY = try codec.encodeStrict(.normal(from: 12, to: 28, promotion: nil))
        let actionDiag = try codec.encodeStrict(.normal(from: 12, to: 21, promotion: nil))
        let encoder = CrazyAraBoardTensorEncoder(spec: .classic34)
        let rootState = DiamondTranspositionState(x: 0, y: 0, actions: [actionX, actionY, actionDiag], encoder: encoder)

        let riseConfig = CrazyAraRISEv2Config(
            geometry: .chess,
            inputChannels: 34,
            trunk: CrazyAraRISEBlockSpec(stemChannels: 8, numBlocks: 1, expansionFactor: 2, seDivisor: 4, kernelSize: 3),
            heads: CrazyAraHeadDims(
                policyChannels: 2,
                policyDim: CrazyAraActionSpace.lc0_1858.policyDimension,
                valueChannels: 2,
                valueHiddenDim: 8
            )
        )
        let riseModel = CrazyAraRISEv2Model(config: riseConfig)
        let mctsConfig = CrazyAraMCTSConfig(
            simulations: 32,
            batchSize: 4,
            exploration: CrazyAraExplorationSpec(
                cPuct: 2.0, fpuReduction: 0.2, virtualLoss: 1.0, dirichletAlpha: 0.3, dirichletEpsilon: 0.25
            ),
            temperature: 1.0,
            seed: 1365
        )
        let mcts = CrazyAraBatchedMCTS(config: mctsConfig)
        let evaluator = CrazyAraBatchedMCTS.evaluator(for: riseModel)
        let resultA = mcts.search(rootState: rootState, evaluateBatch: evaluator)
        let resultB = mcts.search(rootState: rootState, evaluateBatch: evaluator)

        #expect(resultA == resultB)
        #expect(resultA.totalSimulations == 32)
        #expect(resultA.batchEvaluations >= 1)
        #expect(resultA.virtualLossApplications > 0)
        #expect(resultA.virtualLossApplications == resultA.virtualLossReversions)
        #expect(resultA.maxRemainingVirtualLoss == 0)
        #expect(resultA.dagReuseHits > 0)
        #expect(resultA.dagNodeCount < 32)
        #expect(resultA.rootQValue.isFinite && abs(resultA.rootQValue) <= 1.0)

        let legalSet = Set(rootState.legalActionIndices())
        let policyKeysLegal = Set(resultA.policyDistribution.keys).isSubset(of: legalSet)
        let probsFiniteAndNonNegative = resultA.policyDistribution.values.allSatisfy { $0.isFinite && $0 >= 0 }
        let probSum = resultA.policyDistribution.values.reduce(Float(0), +)
        let selected = try #require(resultA.selectedAction)
        #expect(policyKeysLegal)
        #expect(probsFiniteAndNonNegative)
        #expect(abs(probSum - 1.0) <= 1e-4)
        #expect(legalSet.contains(selected))
    }

    @Test("Batched MCTS supports AlphaVile greedy mode, terminal roots, masked softmax, and SplitMix64 Dirichlet")
    func mctsAlphaVileGreedyAndHelpers() throws {
        var rngA = CrazyAraSplitMix64(seed: 777)
        var rngB = CrazyAraSplitMix64(seed: 777)
        let dirA = rngA.sampleDirichlet(alpha: 0.3, count: 6)
        let dirB = rngB.sampleDirichlet(alpha: 0.3, count: 6)
        #expect(dirA == dirB)
        let dirAllPositive = dirA.allSatisfy { $0.isFinite && $0 > 0 }
        #expect(dirAllPositive)
        #expect(abs(dirA.reduce(Float(0), +) - 1.0) <= 1e-4)

        let masked = CrazyAraBatchedMCTS.maskedSoftmax(logits: [1.0, .nan, 3.0, -Float.infinity, 2.0], legalActions: [0, 2, 4])
        #expect(masked.count == 3)
        let maskedValid = masked.allSatisfy { $0.isFinite && $0 > 0 }
        #expect(maskedValid)
        #expect(abs(masked.reduce(Float(0), +) - 1.0) <= 1e-5)
        #expect(masked[1] > masked[2] && masked[2] > masked[0])

        let avConfig = CrazyAraAlphaVileConfig(
            geometry: .chess,
            inputChannels: 34,
            transformer: CrazyAraTransformerSpec(
                stemChannels: 8, convBlocks: 1, dModel: 8, numHeads: 2, numTransformerLayers: 1, ffnDim: 16
            ),
            policyTokenDim: 2,
            policyDim: CrazyAraActionSpace.lc0_1858.policyDimension,
            valueHiddenDim: 8
        )
        let avModel = CrazyAraAlphaVileModel(config: avConfig, seed: 9)
        let codec = CrazyAraPolicyCodec(actionSpace: .lc0_1858)
        let actions = [
            try codec.encodeStrict(.normal(from: 12, to: 20)),
            try codec.encodeStrict(.normal(from: 12, to: 28)),
        ]
        let rootState = DiamondTranspositionState(x: 0, y: 0, actions: actions, encoder: CrazyAraBoardTensorEncoder(spec: .classic34))
        let greedyMCTS = CrazyAraBatchedMCTS(
            config: CrazyAraMCTSConfig(simulations: 12, batchSize: 3, temperature: 0.0, seed: 55)
        )
        let avResult = greedyMCTS.search(rootState: rootState, evaluateBatch: CrazyAraBatchedMCTS.evaluator(for: avModel))
        let chosen = try #require(avResult.selectedAction)
        #expect(avResult.policyDistribution[chosen] == 1.0)
        #expect(avResult.virtualLossApplications == avResult.virtualLossReversions)
        #expect(avResult.maxRemainingVirtualLoss == 0)

        let terminalResult = greedyMCTS.search(
            rootState: TerminalSearchState(value: -0.75, channels: 34),
            evaluateBatch: CrazyAraBatchedMCTS.evaluator(for: avModel)
        )
        #expect(terminalResult.selectedAction == nil)
        #expect(terminalResult.totalSimulations == 0)
        #expect(terminalResult.rootQValue == -0.75)
    }
}
