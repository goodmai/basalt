import BasaltCore
import MLX
import Testing
@testable import BasaltInference

@Suite("VQ centroid, EM and flip graph parity (#1800, #1802)", .serialized)
struct W49VQFlipSweepTests {
    private typealias Fixture = W40MACaQVQHessianRefinerTests
    private typealias Refiner = MACaQVQHessianRefiner

    private func initialWeights(layout: MACaQVQLayout, phase: Float) throws -> VectorCodebookV2Weights {
        let entries = layout == .singleU16 ? 1056 : layout.defaultCodebookSize
        let dim = layout.vectorDim
        let raw = Fixture.detWeight(rows: layout.numCodebooks * entries, cols: dim, seedOffset: phase)
        let table = layout == .residual2x8 ? raw.reshaped(2, entries, dim) : raw
        return try Refiner.quantizeInitial(
            weight: Fixture.detWeight(rows: 7, cols: 96, seedOffset: phase + 1),
            codebook: (layout.isSigned ? abs(table) : table).asType(.bfloat16),
            groupSize: 32, layout: layout)
    }

    @Test(arguments: MACaQVQLayout.allCases)
    func carriedAssignmentsMatchFreshIterations(layout: MACaQVQLayout) throws {
        let initial = try initialWeights(layout: layout, phase: 0.3)
        let weight = Fixture.detWeight(rows: 7, cols: 96, seedOffset: 0.2)
        let diagonal = Fixture.anisotropicDiag(cols: 96, highCols: 17)
        let correlated = Fixture.correlatedSPDHessian(cols: 96, rho: 0.55)
        for hessian in [diagonal, correlated] {
            var reference = initial
            for _ in 0 ..< 3 {
                reference = try Refiner.hessianWeightedEM(
                    weight: weight, hessian: hessian, initial: reference, steps: 1, allowCodebookRefit: false)
            }
            let candidate = try Refiner.hessianWeightedEM(
                weight: weight, hessian: hessian, initial: initial, steps: 3, allowCodebookRefit: false)
            #expect(candidate.codes.asArray(UInt32.self) == reference.codes.asArray(UInt32.self))
            #expect(candidate.scales.asArray(Float.self) == reference.scales.asArray(Float.self))
            #expect(candidate.codebook.asArray(Float.self) == reference.codebook.asArray(Float.self))
        }
    }

    @Test(arguments: [256, 512, 1024, 1056])
    func centroidChoicesMatchFullDistances(entries: Int) {
        let table = Fixture.detWeight(rows: entries, cols: 4).asType(.bfloat16).asType(.float32)
        let vectors = Fixture.detWeight(rows: 33, cols: 4, seedOffset: 0.11).asType(.bfloat16).asType(.float32)
        let weights = MLXArray([Float(1), 2, 4, 8])
        let delta = vectors.expandedDimensions(axis: 1) - table.expandedDimensions(axis: 0)
        let distances = (delta * delta * weights).sum(axis: -1)
        let ids = Refiner.assignHessianWeighted(
            vectors: vectors.reshaped(3, 11, 4), codebook: table, hVec: broadcast(weights, to: [11, 4]))
        let nearest = argMin(distances, axis: -1).asType(.int32)
        #expect(ids.asArray(Int32.self) == nearest.asArray(Int32.self))
        let top = Refiner.topKCentroidIndices(vectors: vectors, codebook: table, hWeight: weights, k: 8)
        let ranked = argSort(distances, axis: -1)[0..., ..<8].asType(.int32)
        let scores = takeAlong(distances, top, axis: -1)
        let ordered = takeAlong(scores, argSort(scores, axis: -1), axis: -1)
        #expect(ordered.asArray(Float.self) == takeAlong(distances, ranked, axis: -1).asArray(Float.self))
    }

    @Test(arguments: MACaQVQLayout.allCases)
    func packedDecisionsMatchEagerGraph(layout: MACaQVQLayout) throws {
        for phase in [Float(0), Float(0.7)] {
            let initial = try initialWeights(layout: layout, phase: phase)
            let weight = Fixture.detWeight(rows: 7, cols: 96, seedOffset: phase)
            let diagonal = Fixture.anisotropicDiag(cols: 96, highCols: 17)
            let correlated = Fixture.correlatedSPDHessian(cols: 96, rho: 0.55)
            for hessian in [diagonal, correlated] {
                let reference = try Refiner.flipRefine(
                    weight: weight, hessian: hessian, initial: initial, maxSweeps: 2, compiled: false)
                let candidate = try Refiner.flipRefine(
                    weight: weight, hessian: hessian, initial: initial, maxSweeps: 2)
                try #require(reference.res.flips > 0)
                #expect(candidate.weights.codes.shape == reference.weights.codes.shape)
                #expect(candidate.weights.codes.asArray(UInt32.self) == reference.weights.codes.asArray(UInt32.self))
                #expect(candidate.res == reference.res)
            }
        }
    }
}
