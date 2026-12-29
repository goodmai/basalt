import BasaltCore
@testable import BasaltInference
import MLX
import Testing

@Suite("Bounded PTQ host solvers")
struct W39PTQRecipeTests {
    private static func matrix(_ rows: Int, _ cols: Int) -> [Float] {
        var values = (0 ..< rows * cols).map { Float(($0 &* 773 % 337) - 168) / 64 }
        for i in stride(from: 0, to: values.count, by: 97) { values[i] = -9 }
        return values
    }

    @Test(arguments: [QuantizationRecipe.autoRound, .omniQuant, .spinQuant])
    func tilesReassembleExactSerialWeights(_ recipe: QuantizationRecipe) async throws {
        let rows = recipe == .spinQuant ? 9 : 257
        let cols = recipe == .spinQuant ? 96 : 131
        let params = PTQGroupParams(bits: 4, groupSize: 64, iterations: 24)
        let values = Self.matrix(rows, cols)
        let expected = try PTQWeightPreprocessor.process(values, rows: rows, cols: cols, recipe: recipe, params: params)
        let plan = try PTQHostTiles(weights: values, rows: rows, cols: cols, recipe: recipe, params: params)
        #expect((1 ... 8).contains(plan.parallelism))
        let actual = try await plan.run()
        #expect(actual.count == expected.count)
        #expect(actual.elementsEqual(expected) { $0.bitPattern == $1.bitPattern })
    }

    @Test
    func cancelledBeforeFirstTile() async throws {
        let plan = try PTQHostTiles(
            weights: Self.matrix(513, 128), rows: 513, cols: 128, recipe: .autoRound,
            params: PTQGroupParams(bits: 4, groupSize: 64))
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await plan.run()
        }
        await #expect(throws: CancellationError.self) {
            _ = try await task.value
        }
    }

    @Test
    func invalidLayoutAndOversizedSquareThrowBeforeAllocation() {
        #expect(throws: BasaltError.self) {
            _ = try PTQHostTiles(weights: [0], rows: .max, cols: 3, recipe: .autoRound, params: PTQGroupParams())
        }
        #expect(throws: BasaltError.self) {
            _ = try PTQHostTiles(weights: [0], rows: 1, cols: 2, recipe: .omniQuant, params: PTQGroupParams())
        }
        #expect(throws: BasaltError.self) {
            _ = try SpinQuantRecipeCore.skewSymmetricMatrix(dim: 1 << 30, seed: 1)
        }
    }

    @Test
    func autoRoundKeepsFirstCandidateAndZeroCalibrationTies() throws {
        let weights = Self.matrix(3, 83)
        let first = try AutoRoundRecipeCore.optimize(
            weights: weights, rows: 3, cols: 83, params: PTQGroupParams(iterations: 0))
        let next = try AutoRoundRecipeCore.optimize(
            weights: weights, rows: 3, cols: 83, params: PTQGroupParams(iterations: 1))
        let ties = try AutoRoundRecipeCore.optimize(
            weights: weights, rows: 3, cols: 83, params: PTQGroupParams(iterations: 24),
            calibrationInputs: [Float](repeating: 0, count: 166))
        #expect(first == next)
        #expect(first == ties)
    }

    @Test("SpinQuant single-block, multi-block, and scalar-fallback paths match RTN and reassemble identically")
    func spinQuantBlockModesAndRTNFallback() async throws {
        let params = PTQGroupParams(bits: 4, groupSize: 64, iterations: 24)
        for (rows, cols) in [(5, 16), (9, 64), (7, 96)] {
            let values = Self.matrix(rows, cols)
            let serial = try PTQWeightPreprocessor.process(values, rows: rows, cols: cols, recipe: .spinQuant, params: params)
            let tiled = try await PTQHostTiles(weights: values, rows: rows, cols: cols, recipe: .spinQuant, params: params).run()
            #expect(serial.elementsEqual(tiled) { $0.bitPattern == $1.bitPattern })
        }

        let fallbackWeights = Self.matrix(4, 71)
        let fallbackOut = try PTQWeightPreprocessor.process(
            fallbackWeights, rows: 4, cols: 71, recipe: .spinQuant, params: params)
        let rtnRef = try AutoRoundRecipeCore.optimize(
            weights: fallbackWeights, rows: 4, cols: 71, params: PTQGroupParams(bits: 4, groupSize: 64, iterations: 0)).quantized
        #expect(fallbackOut.elementsEqual(rtnRef) { $0.bitPattern == $1.bitPattern })

        let constantWeights = [Float](repeating: 2.25, count: 4 * 71)
        let constantOut = try PTQWeightPreprocessor.process(
            constantWeights, rows: 4, cols: 71, recipe: .spinQuant, params: params)
        #expect(constantOut == constantWeights)

        #expect(throws: BasaltError.self) {
            _ = try PTQWeightPreprocessor.process(
                fallbackWeights, rows: 4, cols: 71, recipe: .spinQuant, params: PTQGroupParams(bits: 1, groupSize: 64))
        }
    }

    @Test
    func spinQuantChecksWholeMatrixBeforeSlicingColumns() {
        for (rows, cols, count) in [(1, 128, 127), (1, 128, 129), (0, 128, 0), (-1, 128, 1), (Int.max, 128, 1)] {
            let weights = [Float](repeating: 0, count: count)
            #expect(throws: BasaltError.self) {
                _ = try PTQWeightPreprocessor.process(
                    weights, rows: rows, cols: cols, recipe: .spinQuant, params: PTQGroupParams())
            }
        }
        for params in [PTQGroupParams(bits: .max), PTQGroupParams(groupSize: 0)] {
            #expect(throws: BasaltError.self) {
                _ = try PTQWeightPreprocessor.process(
                    Self.matrix(1, 128), rows: 1, cols: 128, recipe: .spinQuant, params: params)
            }
        }
    }

    @Test(arguments: [1, 64, 71, 128])
    func spinQuantRejectsNonFiniteInputAndArithmeticOverflow(_ cols: Int) {
        for value in [Float.nan, .infinity, -.infinity, .greatestFiniteMagnitude] {
            var weights = [Float](repeating: 0, count: cols)
            weights[cols - 1] = value
            let input = value.isFinite ? [Float](repeating: value, count: cols) : weights
            #expect(throws: BasaltError.self) {
                _ = try PTQWeightPreprocessor.process(
                    input, rows: 1, cols: cols, recipe: .spinQuant, params: PTQGroupParams())
            }
        }
    }

    @Test
    func spinQuantRejectsOverflowBeforeRestoringFP16() async throws {
        let values: [Float] = [-37_344, -26_864, -56_288, -64_000, -28_400, 7_176, 65_504, 23_392, 53_056]
        let processed = try PTQWeightPreprocessor.process(
            values, rows: 3, cols: 3, recipe: .spinQuant, params: PTQGroupParams())
        try #require(processed.allSatisfy { $0.isFinite })
        try #require(processed.contains { !Float16($0).isFinite })
        let input = MLXArray(values, [3, 3]).asType(.float16)
        await #expect(throws: BasaltError.self) {
            _ = try await PTQWeightPreprocessor.apply(weight: input, recipe: .spinQuant, bits: 4, groupSize: 64)
        }
    }
}
