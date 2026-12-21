import BasaltSolver
import BasaltSolverMLX
import Foundation
import MLX
import Testing

private struct ToyGridGameState: PolygamesSearchState {
    let height: Int
    let width: Int
    let boardPlanes: Int
    var cells: [Int8]
    var currentPlayer: Int8
    var pliesRemaining: Int
    let blockedSquares: Set<Int>

    var isTerminal: Bool {
        pliesRemaining <= 0 || !legalMask.contains(true)
    }

    var terminalValue: Float {
        var balance: Float = 0
        for (idx, cell) in cells.enumerated() {
            let weight = Float((idx % width) + 1) / Float(width)
            balance += Float(cell) * weight
        }
        return Float(Foundation.tanh(Double(balance * Float(currentPlayer)) * 0.25))
    }

    var legalMask: [Bool] {
        (0 ..< (height * width)).map { cells[$0] == 0 && !blockedSquares.contains($0) }
    }

    func encodeBoardPlanes() -> [Float] {
        let spatial = height * width
        var planes = [Float](repeating: 0, count: boardPlanes * spatial)
        for idx in 0 ..< spatial {
            let cell = cells[idx]
            if cell == currentPlayer {
                planes[idx] = 1.0
            } else if cell == -currentPlayer {
                planes[spatial + idx] = 1.0
            } else if !blockedSquares.contains(idx) && boardPlanes > 2 {
                planes[2 * spatial + idx] = 1.0
            }
            if boardPlanes > 3 { planes[3 * spatial + idx] = currentPlayer > 0 ? 1.0 : 0.0 }
        }
        return planes
    }

    func stepping(action: Int) -> PolygamesStepOutcome<ToyGridGameState> {
        var next = self
        if action >= 0 && action < next.cells.count && next.cells[action] == 0 {
            next.cells[action] = currentPlayer
        }
        next.currentPlayer = -currentPlayer
        next.pliesRemaining = max(0, pliesRemaining - 1)
        return PolygamesStepOutcome(state: next, playerChanged: true)
    }
}

@Suite("Polygames Dilated-ResNet, U-Net, and D4-Symmetric Spatial PUCT (#1365)")
struct PolygamesDilatedUNetAndPUCTTests {
    private static func makeBoardTensor(batch: Int, height: Int, width: Int, channels: Int) -> MLXArray {
        let count = batch * height * width * channels
        let values: [Float] = (0 ..< count).map { Float(($0 * 17 + 5) % 31) / 31.0 - 0.5 }
        return MLXArray(values).reshaped(batch, height, width, channels)
    }

    private static func makeDistinctBoardPlanes(boardPlanes: Int, height: Int, width: Int) -> [Float] {
        (0 ..< (boardPlanes * height * width)).map { Float($0 + 1) * 0.125 }
    }

    private static func assertValidPUCTPair(
        runA: PolygamesPUCTResult, runB: PolygamesPUCTResult, legalMask: [Bool], simulations: Int
    ) {
        #expect(runA == runB)
        #expect(runA.actionProbabilities.count == legalMask.count)
        #expect(runA.visitCounts.count == legalMask.count)
        #expect(legalMask[runA.selectedAction])
        #expect(runA.rootValue.isFinite && abs(runA.rootValue) <= 1.0)
        #expect(runA.evaluationsRun >= 1)
        var probSum: Float = 0
        for idx in 0 ..< legalMask.count {
            let p = runA.actionProbabilities[idx]
            #expect(p.isFinite && p >= 0)
            probSum += p
            if !legalMask[idx] {
                #expect(p == 0)
                #expect(runA.visitCounts[idx] == 0)
            }
        }
        #expect(abs(probSum - 1.0) <= 1e-4)
        let totalVisits = runA.visitCounts.reduce(0, +)
        #expect(totalVisits == simulations)
    }

    @Test("PolygamesGameFamily exposes all nine canonical board families with positive metadata")
    func gameFamilyCanonicalMetadata() {
        #expect(PolygamesGameFamily.allCases.count == 9)
        for family in PolygamesGameFamily.allCases {
            let spec = family.spec
            #expect(spec.height >= 6 && spec.width >= 6)
            #expect(spec.boardPlanes >= 4 && spec.actionPlanes >= 1)
            #expect(family.geometry.height == spec.height && family.geometry.width == spec.width)
            #expect(family.policyDim == spec.height * spec.width * spec.actionPlanes)
        }
        #expect(PolygamesGameFamily.hex7.spec == PolygamesGameSpec(height: 7, width: 7, boardPlanes: 5, actionPlanes: 1))
        #expect(PolygamesGameFamily.hex11.spec == PolygamesGameSpec(height: 11, width: 11, boardPlanes: 5, actionPlanes: 1))
        #expect(PolygamesGameFamily.othello.spec == PolygamesGameSpec(height: 8, width: 8, boardPlanes: 4, actionPlanes: 1))
        #expect(PolygamesGameFamily.connect4.height == 6 && PolygamesGameFamily.connect4.width == 7)
    }

    @Test("PolygamesDilatedResNetModel produces finite, correctly shaped spatial outputs across 7x7, 8x8, 11x11, and 19x19")
    func dilatedResNetVariableBoardSizes() throws {
        let model = PolygamesDilatedResNetModel(config: PolygamesDilatedResNetConfig(
            inputChannels: 5, channels: 16, dilationSchedule: [1, 2, 1], kernelSize: 3,
            heads: PolygamesSpatialHeadConfig(actionPlanes: 1, policyChannels: 4, valueChannels: 4, valueHiddenDim: 16)
        ))
        for (h, w) in [(7, 7), (8, 8), (11, 11), (19, 19)] {
            let input = Self.makeBoardTensor(batch: 2, height: h, width: w, channels: 5)
            let outA = try model.evaluate(boardPlanesNHWC: input)
            let outB = try model.evaluate(boardPlanesNHWC: input)
            #expect(outA == outB)
            #expect(outA.count == 2)
            for item in outA {
                #expect(item.ecosystem == .polygames)
                #expect(item.policyLogits.count == h * w)
                let logitsFinite = item.policyLogits.allSatisfy { $0.isFinite }
                #expect(logitsFinite)
                #expect(item.value.isFinite && abs(item.value) <= 1.0)
            }
        }
    }

    @Test("PolygamesUNetModel handles odd and even spatial grids (7x7, 8x8, 11x11, 19x19) with finite outputs")
    func unetVariableBoardSizes() throws {
        let model = PolygamesUNetModel(config: PolygamesUNetConfig(
            inputChannels: 5, baseChannels: 8, depth: 2, channelMultiplier: 2,
            heads: PolygamesSpatialHeadConfig(actionPlanes: 1, policyChannels: 4, valueChannels: 4, valueHiddenDim: 16)
        ))
        for (h, w) in [(7, 7), (8, 8), (11, 11), (19, 19), (6, 7)] {
            let input = Self.makeBoardTensor(batch: 2, height: h, width: w, channels: 5)
            let outA = try model.evaluate(boardPlanesNHWC: input)
            let outB = try model.evaluate(boardPlanesNHWC: input)
            #expect(outA == outB)
            #expect(outA.count == 2)
            for item in outA {
                #expect(item.ecosystem == .polygames)
                #expect(item.policyLogits.count == h * w)
                let logitsFinite = item.policyLogits.allSatisfy { $0.isFinite }
                #expect(logitsFinite)
                #expect(item.value.isFinite && abs(item.value) <= 1.0)
            }
        }
    }

    @Test("D4 SpatialBoardSymmetry forward and inverse round-trip is exact for board planes, NHWC tensors, and policy grids")
    func d4SymmetryExactRoundTrip() throws {
        #expect(SpatialBoardSymmetry.allCases.count == 8)
        for (h, w) in [(7, 7), (8, 8), (6, 7)] {
            let planes = Self.makeDistinctBoardPlanes(boardPlanes: 4, height: h, width: w)
            let nhwc = try SpatialBoardEncoder.encodeNHWC(planes: planes, boardPlanes: 4, height: h, width: w)
            MLX.eval(nhwc)
            let originalNHWC = nhwc.asArray(Float.self)
            let policy = Self.makeDistinctBoardPlanes(boardPlanes: 1, height: h, width: w)
            var distinctPolicies: Set<[Float]> = []
            for sym in SpatialBoardSymmetry.allCases {
                let fwdPlanes = SpatialBoardEncoder.transformBoardPlanes(planes, boardPlanes: 4, height: h, width: w, symmetry: sym)
                let invPlanes = SpatialBoardEncoder.inverseTransformBoardPlanes(fwdPlanes, boardPlanes: 4, height: h, width: w, symmetry: sym)
                #expect(invPlanes == planes)
                let fwdPolicy = SpatialBoardEncoder.transformPolicy(policy, height: h, width: w, symmetry: sym)
                distinctPolicies.insert(fwdPolicy)
                #expect(SpatialBoardEncoder.inverseTransformPolicy(fwdPolicy, height: h, width: w, symmetry: sym) == policy)
                let fwdTensor = SpatialBoardEncoder.transformNHWC(nhwc, symmetry: sym)
                let outSize = sym.transformedSize(height: h, width: w)
                let expectedTensor = try SpatialBoardEncoder.encodeNHWC(
                    planes: fwdPlanes, boardPlanes: 4, height: outSize.height, width: outSize.width
                )
                let invTensor = SpatialBoardEncoder.inverseTransformNHWC(fwdTensor, symmetry: sym)
                MLX.eval(fwdTensor, expectedTensor, invTensor)
                #expect(fwdTensor.shape == [1, outSize.height, outSize.width, 4])
                #expect(fwdTensor.asArray(Float.self) == expectedTensor.asArray(Float.self))
                #expect(invTensor.asArray(Float.self) == originalNHWC)
            }
            #expect(distinctPolicies.count == 8)
        }
    }

    @Test("PolygamesSymmetricPUCTDriver enforces legal masks, simplex normalization, and seeded determinism across all three models")
    func symmetricPUCTDriverAcrossModels() throws {
        var initialCells = [Int8](repeating: 0, count: 49)
        initialCells[10] = 1
        initialCells[20] = -1
        let root = ToyGridGameState(
            height: 7, width: 7, boardPlanes: 5, cells: initialCells,
            currentPlayer: 1, pliesRemaining: 6, blockedSquares: [0, 1, 2, 12, 24, 48]
        )
        let puctConfig = PolygamesPUCTConfig(
            simulations: 16, batchSize: 4, cPuct: 1.5, virtualLoss: 1.0, temperature: 0.8,
            options: PolygamesPUCTOptions(rootSymmetryAveraging: true, leafSymmetryAveraging: false, dirichletAlpha: 0.3, dirichletEpsilon: 0.15, seed: 1365)
        )
        let dilated = PolygamesDilatedResNetModel(config: PolygamesDilatedResNetConfig(
            inputChannels: 5, channels: 12, dilationSchedule: [1, 2],
            heads: PolygamesSpatialHeadConfig(actionPlanes: 1, policyChannels: 4, valueChannels: 4, valueHiddenDim: 16)
        ))
        let unet = PolygamesUNetModel(config: PolygamesUNetConfig(
            inputChannels: 5, baseChannels: 8, depth: 2,
            heads: PolygamesSpatialHeadConfig(actionPlanes: 1, policyChannels: 4, valueChannels: 4, valueHiddenDim: 16)
        ))
        let resnet = PolygamesResNetModel(config: PolygamesResNetConfig(
            geometry: .hex(size: 7), inputChannels: 5, channels: 12, numBlocks: 2,
            heads: MultiGameConvHeadDims(policyChannels: 4, policyDim: 49, valueChannels: 4, valueHiddenDim: 16)
        ))
        let pairs: [(PolygamesPUCTResult, PolygamesPUCTResult)] = [
            (try PolygamesSymmetricPUCTDriver(evaluator: dilated, config: puctConfig).search(root: root),
             try PolygamesSymmetricPUCTDriver(evaluator: dilated, config: puctConfig).search(root: root)),
            (try PolygamesSymmetricPUCTDriver(evaluator: unet, config: puctConfig).search(root: root),
             try PolygamesSymmetricPUCTDriver(evaluator: unet, config: puctConfig).search(root: root)),
            (try PolygamesSymmetricPUCTDriver(evaluator: resnet, config: puctConfig).search(root: root),
             try PolygamesSymmetricPUCTDriver(evaluator: resnet, config: puctConfig).search(root: root)),
        ]
        for (runA, runB) in pairs {
            Self.assertValidPUCTPair(runA: runA, runB: runB, legalMask: root.legalMask, simulations: puctConfig.simulations)
        }
    }

    @Test("Dihedral symmetry averaging yields D4-equivariant policy logits and invariant values")
    func dihedralSymmetryAveragingEquivariance() throws {
        var cells = [Int8](repeating: 0, count: 49)
        cells[3] = 1
        cells[9] = -1
        cells[18] = 1
        let base = ToyGridGameState(height: 7, width: 7, boardPlanes: 5, cells: cells, currentPlayer: 1, pliesRemaining: 4, blockedSquares: [])
        let rotCells = SpatialBoardEncoder.transformPolicy(cells.map { Float($0) }, height: 7, width: 7, symmetry: .rot90).map { Int8($0) }
        let rotated = ToyGridGameState(height: 7, width: 7, boardPlanes: 5, cells: rotCells, currentPlayer: 1, pliesRemaining: 4, blockedSquares: [])
        let model = PolygamesDilatedResNetModel(config: PolygamesDilatedResNetConfig(
            inputChannels: 5, channels: 12, dilationSchedule: [1, 2],
            heads: PolygamesSpatialHeadConfig(actionPlanes: 1, policyChannels: 4, valueChannels: 4, valueHiddenDim: 16)
        ))
        let evals = try PolygamesSymmetricPUCTDriver(evaluator: model).evaluateStates([base, rotated], averageSymmetries: true)
        let expectedRotLogits = SpatialBoardEncoder.transformPolicy(evals[0].logits, height: 7, width: 7, symmetry: .rot90)
        #expect(abs(evals[0].value - evals[1].value) <= 1e-4)
        var maxDiff: Float = 0
        for i in 0 ..< 49 { maxDiff = max(maxDiff, abs(expectedRotLogits[i] - evals[1].logits[i])) }
        #expect(maxDiff <= 1e-4)
    }
}
