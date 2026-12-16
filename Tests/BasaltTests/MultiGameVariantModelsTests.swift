import BasaltSolver
import BasaltSolverMLX
import Foundation
import MLX
import Testing

@Suite("Multi-Game & Variant Models (Fairy-Stockfish, CrazyAra, Polygames, Ludii) (#1365)")
struct MultiGameVariantModelsTests {
    private static func makeBoardTensor(batch: Int, geometry: BoardGeometry, channels: Int) -> MLXArray {
        let count = batch * geometry.height * geometry.width * channels
        let values: [Float] = (0 ..< count).map { idx in
            Float((idx * 19 + 7) % 29) / 29.0 - 0.5
        }
        return MLXArray(values).reshaped(batch, geometry.height, geometry.width, channels)
    }

    private static func verifyMakeUnmakeLine(
        initial: VariantBoardPosition,
        deltas: [VariantMoveDelta],
        network: FairyStockfishVariantNNUENetwork
    ) {
        var pos = initial
        var acc = FairyStockfishVariantAccumulator()
        acc.reset(position: pos, network: network)
        #expect(acc.evaluateCentipawns(sideToMove: pos.sideToMove, network: network) == network.evaluateCentipawns(position: pos))
        #expect(network.evaluateCentipawns(position: pos) == network.evaluateScalarReference(position: pos))

        var undos: [VariantPositionUndo] = []
        for delta in deltas {
            undos.append(pos.apply(delta))
            acc.makeMove(delta: delta, positionAfter: pos, network: network)

            let incCp = acc.evaluateCentipawns(sideToMove: pos.sideToMove, network: network)
            let fullCp = network.evaluateCentipawns(position: pos)
            #expect(incCp == fullCp)
            #expect(fullCp == network.evaluateScalarReference(position: pos))

            var fresh = FairyStockfishVariantAccumulator()
            fresh.reset(position: pos, network: network)
            #expect(acc.firstAcc == fresh.firstAcc)
            #expect(acc.secondAcc == fresh.secondAcc)
            #expect(acc.firstPsqt == fresh.firstPsqt)
            #expect(acc.secondPsqt == fresh.secondPsqt)
        }

        for undo in undos.reversed() {
            pos.revert(undo)
            acc.unmakeMove(network: network)
            #expect(acc.evaluateCentipawns(sideToMove: pos.sideToMove, network: network) == network.evaluateCentipawns(position: pos))
            var fresh = FairyStockfishVariantAccumulator()
            fresh.reset(position: pos, network: network)
            #expect(acc.firstAcc == fresh.firstAcc)
            #expect(acc.secondAcc == fresh.secondAcc)
        }
    }

    private static func makeCrazyhouseSetup() -> (VariantBoardPosition, [VariantMoveDelta]) {
        var pos = VariantBoardPosition(
            geometry: .crazyhouse,
            pockets: [[1, 2, 0, 0, 0], [0, 1, 1, 0, 0]],
            sideToMove: .first,
            kingSquares: [4, 60]
        )
        pos.squares[4] = VariantBoardPiece(side: .first, kind: 5)
        pos.squares[1] = VariantBoardPiece(side: .first, kind: 1)
        pos.squares[12] = VariantBoardPiece(side: .first, kind: 0)
        pos.squares[60] = VariantBoardPiece(side: .second, kind: 5)
        pos.squares[52] = VariantBoardPiece(side: .second, kind: 0)
        pos.squares[57] = VariantBoardPiece(side: .second, kind: 1)
        let deltas: [VariantMoveDelta] = [
            VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 12, before: pos.squares[12], after: nil),
                    VariantBoardChange(square: 28, before: nil, after: VariantBoardPiece(side: .first, kind: 0)),
                ],
                nextSideToMove: .second
            ),
            VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 57, before: pos.squares[57], after: nil),
                    VariantBoardChange(square: 28, before: VariantBoardPiece(side: .first, kind: 0), after: VariantBoardPiece(side: .second, kind: 1)),
                ],
                pocketChanges: [VariantPocketChange(side: .second, pieceType: 0, beforeCount: 0, afterCount: 1)],
                nextSideToMove: .first
            ),
            VariantMoveDelta(
                boardChanges: [VariantBoardChange(square: 27, before: nil, after: VariantBoardPiece(side: .first, kind: 1))],
                pocketChanges: [VariantPocketChange(side: .first, pieceType: 1, beforeCount: 2, afterCount: 1)],
                nextSideToMove: .second
            ),
            VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 60, before: pos.squares[60], after: nil),
                    VariantBoardChange(square: 61, before: nil, after: VariantBoardPiece(side: .second, kind: 5)),
                ],
                nextSideToMove: .first,
                nextKingSquares: [4, 61]
            ),
            VariantMoveDelta(
                boardChanges: [VariantBoardChange(square: 35, before: nil, after: VariantBoardPiece(side: .first, kind: 1))],
                pocketChanges: [VariantPocketChange(side: .first, pieceType: 1, beforeCount: 1, afterCount: 0)],
                nextSideToMove: .second
            ),
        ]
        return (pos, deltas)
    }

    @Test("Fairy-Stockfish Crazyhouse 8x8 incremental SCReLU accumulator parity across drops, captures, and king moves")
    func fairyStockfishCrazyhouseIncrementalParity() throws {
        let spec = VariantNNUESpec.crazyhouse(halfKADim: 64, kingBucketCount: 8, l2Dim: 16, l3Dim: 16)
        let network = try FairyStockfishVariantNNUENetwork(
            weights: try FairyStockfishVariantNNUEWeights.synthetic(spec: spec, seed: 1365)
        )
        let (pos, deltas) = Self.makeCrazyhouseSetup()
        Self.verifyMakeUnmakeLine(initial: pos, deltas: deltas, network: network)
        let evalOut = network.evaluate(position: pos)
        #expect(evalOut.ecosystem == .fairyStockfish)
        #expect(evalOut.value.isFinite && abs(evalOut.value) <= 1.0)
    }

    @Test("Fairy-Stockfish Shogi 9x9 incremental and hand-drop parity")
    func fairyStockfishShogiParity() throws {
        let shogiSpec = VariantNNUESpec.shogi(halfKADim: 64, kingBucketCount: 9, l2Dim: 16, l3Dim: 16)
        let shogiNet = try FairyStockfishVariantNNUENetwork(
            weights: try FairyStockfishVariantNNUEWeights.synthetic(spec: shogiSpec, seed: 202)
        )
        var shogiPos = VariantBoardPosition(
            geometry: .shogi,
            pockets: [[2, 0, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0]],
            sideToMove: .first,
            kingSquares: [4, 76]
        )
        shogiPos.squares[4] = VariantBoardPiece(side: .first, kind: 7)
        shogiPos.squares[22] = VariantBoardPiece(side: .first, kind: 0)
        shogiPos.squares[76] = VariantBoardPiece(side: .second, kind: 7)
        shogiPos.squares[58] = VariantBoardPiece(side: .second, kind: 0)
        let shogiDeltas: [VariantMoveDelta] = [
            VariantMoveDelta(
                boardChanges: [VariantBoardChange(square: 40, before: nil, after: VariantBoardPiece(side: .first, kind: 0))],
                pocketChanges: [VariantPocketChange(side: .first, pieceType: 0, beforeCount: 2, afterCount: 1)],
                nextSideToMove: .second
            ),
            VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 58, before: shogiPos.squares[58], after: nil),
                    VariantBoardChange(square: 40, before: VariantBoardPiece(side: .first, kind: 0), after: VariantBoardPiece(side: .second, kind: 8)),
                ],
                pocketChanges: [VariantPocketChange(side: .second, pieceType: 0, beforeCount: 0, afterCount: 1)],
                nextSideToMove: .first
            ),
        ]
        Self.verifyMakeUnmakeLine(initial: shogiPos, deltas: shogiDeltas, network: shogiNet)
    }
}

extension MultiGameVariantModelsTests {
    @Test("Fairy-Stockfish Xiangqi 9x10, Capablanca 10x8, and pairwise SCReLU parity")
    func fairyStockfishXiangqiAndCapablancaParity() throws {
        let xiangqiSpec = VariantNNUESpec.xiangqi(halfKADim: 64, kingBucketCount: 9, l2Dim: 16, l3Dim: 16)
        let xiangqiNet = try FairyStockfishVariantNNUENetwork(
            weights: try FairyStockfishVariantNNUEWeights.synthetic(spec: xiangqiSpec, seed: 303)
        )
        var xiangqiPos = VariantBoardPosition(geometry: .xiangqi, sideToMove: .first, kingSquares: [4, 85])
        xiangqiPos.squares[4] = VariantBoardPiece(side: .first, kind: 0)
        xiangqiPos.squares[19] = VariantBoardPiece(side: .first, kind: 4)
        xiangqiPos.squares[85] = VariantBoardPiece(side: .second, kind: 0)
        xiangqiPos.squares[64] = VariantBoardPiece(side: .second, kind: 4)
        let xiangqiDeltas: [VariantMoveDelta] = [
            VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 19, before: xiangqiPos.squares[19], after: nil),
                    VariantBoardChange(square: 64, before: xiangqiPos.squares[64], after: VariantBoardPiece(side: .first, kind: 4)),
                ],
                nextSideToMove: .second
            ),
            VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 85, before: xiangqiPos.squares[85], after: nil),
                    VariantBoardChange(square: 76, before: nil, after: VariantBoardPiece(side: .second, kind: 0)),
                ],
                nextSideToMove: .first,
                nextKingSquares: [4, 76]
            ),
        ]
        Self.verifyMakeUnmakeLine(initial: xiangqiPos, deltas: xiangqiDeltas, network: xiangqiNet)

        let capaSpec = VariantNNUESpec(
            geometry: .capablanca,
            halfKADim: 64,
            stack: VariantNNUEStackDims(l1Dim: 64, l2Dim: 16, l3Dim: 16),
            options: VariantNNUEFeatureOptions(kingBucketCount: 10, pieceTypeCount: 8)
        )
        let capaNet = try FairyStockfishVariantNNUENetwork(
            weights: try FairyStockfishVariantNNUEWeights.synthetic(spec: capaSpec, seed: 404)
        )
        var capaPos = VariantBoardPosition(geometry: .capablanca, sideToMove: .first, kingSquares: [5, 75])
        capaPos.squares[5] = VariantBoardPiece(side: .first, kind: 7)
        capaPos.squares[12] = VariantBoardPiece(side: .first, kind: 6)
        capaPos.squares[75] = VariantBoardPiece(side: .second, kind: 7)
        let capaDeltas: [VariantMoveDelta] = [
            VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 12, before: capaPos.squares[12], after: nil),
                    VariantBoardChange(square: 34, before: nil, after: VariantBoardPiece(side: .first, kind: 6)),
                ],
                nextSideToMove: .second
            ),
        ]
        Self.verifyMakeUnmakeLine(initial: capaPos, deltas: capaDeltas, network: capaNet)
    }

    @Test("CrazyAra RISEv2 produces finite, properly shaped, deterministic Policy/Value/WDL/MovesLeft outputs")
    func crazyAraRISEv2Outputs() throws {
        let riseConfig = CrazyAraRISEv2Config(
            geometry: .crazyhouse,
            inputChannels: 24,
            trunk: CrazyAraRISEBlockSpec(stemChannels: 16, numBlocks: 2, expansionFactor: 2, seDivisor: 4, kernelSize: 3),
            heads: CrazyAraHeadDims(policyChannels: 4, policyDim: 128, valueChannels: 4, valueHiddenDim: 16)
        )
        let riseModel = CrazyAraRISEv2Model(config: riseConfig)
        let riseInput = Self.makeBoardTensor(batch: 2, geometry: .crazyhouse, channels: 24)
        let riseOutA = try riseModel.evaluate(boardPlanesNHWC: riseInput)
        let riseOutB = try riseModel.evaluate(boardPlanesNHWC: riseInput)
        #expect(riseOutA == riseOutB)
        #expect(riseOutA.count == 2)
        for item in riseOutA {
            #expect(item.ecosystem == .crazyAra)
            #expect(item.policyLogits.count == 128)
            #expect(item.policyLogits.allSatisfy { $0.isFinite })
            #expect(item.value.isFinite && abs(item.value) <= 1.0)
            let wdl = try #require(item.wdl)
            #expect(wdl.win >= 0 && wdl.draw >= 0 && wdl.loss >= 0)
            #expect(abs((wdl.win + wdl.draw + wdl.loss) - 1.0) <= 1e-4)
            let movesLeft = try #require(item.movesLeft)
            #expect(movesLeft.isFinite && movesLeft >= 0)
        }
    }

    @Test("CrazyAra AlphaVile produces finite, properly shaped, deterministic Policy and Value outputs")
    func crazyAraAlphaVileOutputs() throws {
        let avConfig = CrazyAraAlphaVileConfig(
            geometry: .chess,
            inputChannels: 20,
            transformer: CrazyAraTransformerSpec(
                stemChannels: 16, convBlocks: 1, dModel: 16, numHeads: 4, numTransformerLayers: 2, ffnDim: 32
            ),
            policyTokenDim: 4,
            policyDim: 96,
            valueHiddenDim: 16
        )
        let avModel = CrazyAraAlphaVileModel(config: avConfig, seed: 11)
        let avInput = Self.makeBoardTensor(batch: 2, geometry: .chess, channels: 20)
        let avOutA = try avModel.evaluate(boardPlanesNHWC: avInput)
        let avOutB = try avModel.evaluate(boardPlanesNHWC: avInput)
        #expect(avOutA == avOutB)
        #expect(avOutA.count == 2)
        for item in avOutA {
            #expect(item.ecosystem == .crazyAra)
            #expect(item.policyLogits.count == 96)
            #expect(item.policyLogits.allSatisfy { $0.isFinite })
            #expect(item.value.isFinite && abs(item.value) <= 1.0)
            #expect(item.wdl == nil && item.movesLeft == nil)
        }
    }
}

extension MultiGameVariantModelsTests {
    @Test("Polygames ResNet and Ludii Spatial Pattern models handle arbitrary boards and N-tuple patterns")
    func polygamesAndLudiiOutputs() throws {
        for boardSize in [7, 9] {
            let geom = BoardGeometry.hex(size: boardSize)
            let polyCfg = PolygamesResNetConfig(
                geometry: geom,
                inputChannels: 10,
                channels: 16,
                numBlocks: 2,
                heads: MultiGameConvHeadDims(policyChannels: 4, policyDim: geom.squareCount, valueChannels: 4, valueHiddenDim: 16)
            )
            let polyModel = PolygamesResNetModel(config: polyCfg)
            let polyIn = Self.makeBoardTensor(batch: 2, geometry: geom, channels: 10)
            let polyA = try polyModel.evaluate(boardPlanesNHWC: polyIn)
            let polyB = try polyModel.evaluate(boardPlanesNHWC: polyIn)
            #expect(polyA == polyB)
            #expect(polyA.count == 2)
            for item in polyA {
                #expect(item.ecosystem == .polygames)
                #expect(item.policyLogits.count == geom.squareCount)
                #expect(item.policyLogits.allSatisfy { $0.isFinite })
                #expect(item.value.isFinite && abs(item.value) <= 1.0)
            }
        }

        let ludGeom = BoardGeometry(width: 9, height: 5)
        let ludCfg = LudiiSpatialPatternConfig(
            geometry: ludGeom,
            inputChannels: 8,
            pattern: LudiiPatternSpec(tupleVocabSize: 64, patternEmbeddingDim: 16, convChannels: 16, convLayers: 2),
            heads: MultiGameConvHeadDims(policyChannels: 4, policyDim: 45, valueChannels: 4, valueHiddenDim: 16)
        )
        let ludModel = LudiiSpatialPatternModel(config: ludCfg)
        let ludBoard = Self.makeBoardTensor(batch: 2, geometry: ludGeom, channels: 8)
        let patternIDs = MLXArray([Int32(1), 5, 17, 63, 2, 9, 12, 31]).reshaped(2, 4)
        let withoutPatA = try ludModel.evaluate(boardPlanesNHWC: ludBoard)
        let withoutPatB = try ludModel.evaluate(boardPlanesNHWC: ludBoard)
        let withPatA = try ludModel.evaluate(boardPlanesNHWC: ludBoard, patternIDs: patternIDs)
        let withPatB = try ludModel.evaluate(boardPlanesNHWC: ludBoard, patternIDs: patternIDs)
        #expect(withoutPatA == withoutPatB)
        #expect(withPatA == withPatB)
        #expect(withPatA != withoutPatA)
        for item in withPatA {
            #expect(item.ecosystem == .ludii)
            #expect(item.policyLogits.count == 45)
            #expect(item.policyLogits.allSatisfy { $0.isFinite })
            #expect(item.value.isFinite && abs(item.value) <= 1.0)
        }
    }

    @Test("MultiGameEvaluatorRegistry routes all 4 ecosystems cleanly and rejects invalid inputs")
    func registryRoutingAllEcosystems() throws {
        let registry = MultiGameEvaluatorRegistry.default
        for ecosystem in MultiGameEcosystem.allCases {
            #expect(!registry.manifests(for: ecosystem).isEmpty)
        }

        for manifest in registry.allManifests() {
            let instance = try registry.buildEvaluator(id: manifest.id, seed: 7)
            #expect(instance.ecosystem == manifest.ecosystem)
            #expect(instance.geometry == manifest.geometry)

            let evalResult: MultiGameEvaluation
            switch manifest.architecture {
            case .fairyStockfishNNUE:
                let pos = VariantBoardPosition(geometry: manifest.geometry, sideToMove: .first)
                evalResult = try instance.evaluateSingle(input: .variantPosition(pos))
            case .crazyAraRISEv2, .crazyAraAlphaVile, .polygamesResNet, .ludiiSpatialPattern:
                let planes = Self.makeBoardTensor(batch: 1, geometry: manifest.geometry, channels: manifest.inputChannels)
                evalResult = try instance.evaluateSingle(input: .boardPlanesNHWC(planes))
            }
            #expect(evalResult.ecosystem == manifest.ecosystem)
            #expect(evalResult.value.isFinite)
        }

        #expect(throws: MultiGameModelError.unknownManifest("missing-model")) {
            _ = try registry.buildEvaluator(id: "missing-model")
        }

        let riseInstance = try registry.buildEvaluator(id: "crazyara-risev2-crazyhouse", seed: 1)
        let wrongPos = VariantBoardPosition(geometry: .crazyhouse)
        #expect(throws: MultiGameModelError.self) {
            _ = try riseInstance.evaluate(input: .variantPosition(wrongPos))
        }
        let wrongShape = Self.makeBoardTensor(batch: 1, geometry: .shogi, channels: 52)
        #expect(throws: MultiGameModelError.self) {
            _ = try riseInstance.evaluate(input: .boardPlanesNHWC(wrongShape))
        }

        let badManifest = MultiGameModelManifest(
            id: "bad-mismatch",
            ecosystem: .polygames,
            architecture: .crazyAraRISEv2,
            variantName: "invalid",
            geometry: .chess
        )
        #expect(throws: MultiGameModelError.self) {
            _ = try registry.buildEvaluator(for: badManifest)
        }
    }
}
