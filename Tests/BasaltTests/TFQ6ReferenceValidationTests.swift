import BasaltCore
import Testing

@Suite("TFP6 reference matrix validation")
struct TFQ6ReferenceValidationTests {
    private func matrix(
        shape: TFQ6RefMatrix.Shape = .init(rows: 128, cols: 128),
        rates: [Int] = [6],
        words: Int = 1536,
        scales: [UInt16] = [0x3c00],
        equilibration: TFQ6RefMatrix.Equilibration = .none
    ) -> TFQ6RefMatrix {
        TFQ6RefMatrix(
            words: .init(repeating: 0, count: words), scales: scales, shape: shape,
            rowBlockRates: rates, equilibration: equilibration
        )
    }

    @Test("Reject invalid packed matrices before allocating a dense result")
    func invalidLayout() {
        let inputs = [
            matrix(shape: .init(rows: 0, cols: 128)),
            matrix(shape: .init(rows: 127, cols: 128)),
            matrix(shape: .init(rows: 128, cols: -128)),
            matrix(shape: .init(rows: 128, cols: 128, origRows: 129)),
            matrix(shape: .init(rows: 128, cols: 128, origCols: -1)),
            matrix(shape: .init(rows: 128, cols: 256, origCols: 128)),
            matrix(shape: .init(rows: 1 << 31, cols: 1 << 31)),
            matrix(rates: []), matrix(rates: [1, 2]), matrix(rates: [Int.max]),
            matrix(words: 1535), matrix(words: 1537),
        ]
        for input in inputs {
            #expect(throws: TFQ6FormatError.self) { try TFQ6ReferenceMath.decodeMatrixInt8(input) }
        }
    }

    @Test("Raw tile decode ignores scaling but all scaled entry points require complete finite vectors")
    func scalesAndVectors() throws {
        let inputs = [
            matrix(scales: []), matrix(scales: [0x7e00]), matrix(equilibration: .init(su: [])), matrix(equilibration: .init(sv: [])),
            matrix(equilibration: .init(su: .init(repeating: 0xfc00, count: 128))),
            matrix(equilibration: .init(sv: .init(repeating: 0x7c00, count: 128))),
        ]
        let x = [Float](repeating: 1, count: 128)
        for input in inputs {
            #expect(try TFQ6ReferenceMath.decodeMatrixInt8(input).count == 128 * 128)
            #expect(throws: TFQ6FormatError.self) { try TFQ6ReferenceMath.dequantizeMatrixF32(input) }
            #expect(throws: TFQ6FormatError.self) { try TFQ6ReferenceMath.gemmA8Reference(x: x, m: 1, matrix: input) }
            #expect(throws: TFQ6FormatError.self) { try TFQ6ReferenceMath.gemmA16Reference(x: x, m: 1, matrix: input) }
        }
    }

    @Test("GEMM requires finite inputs of exactly the cropped width for every row")
    func activationBounds() throws {
        let weights = matrix(shape: .init(rows: 128, cols: 128, origRows: 5, origCols: 2))
        let inputs: [(Int, [Float])] = [(1, [1]), (1, [1, 2, 3]), (1, [1, .nan]), (-1, []), (.max, [])]
        for (batch, x) in inputs {
            #expect(throws: TFQ6FormatError.self) { try TFQ6ReferenceMath.gemmA8Reference(x: x, m: batch, matrix: weights) }
            #expect(throws: TFQ6FormatError.self) { try TFQ6ReferenceMath.gemmA16Reference(x: x, m: batch, matrix: weights) }
        }
        let x: [Float] = [1, 2, 3, 4]
        #expect(try TFQ6ReferenceMath.gemmA8Reference(x: x, m: 2, matrix: weights).count == 10)
        #expect(try TFQ6ReferenceMath.gemmA16Reference(x: x, m: 2, matrix: weights).count == 10)
    }
}
