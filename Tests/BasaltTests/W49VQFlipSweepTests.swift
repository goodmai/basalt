import BasaltCore
import MLX
import Testing
@testable import BasaltInference

@Suite("VQ flip graph parity across block boundaries (#1802)", .serialized)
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
