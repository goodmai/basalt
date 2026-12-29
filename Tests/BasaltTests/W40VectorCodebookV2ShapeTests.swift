import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Wave 40 VQ v2 dense and expert shape rejection (#1801)")
struct W40VectorCodebookV2ShapeTests {
    @Test(arguments: [DType.uint16, .uint32])
    func legacyScalarAndValidLayouts(dtype: DType) {
        Device.withDefaultDevice(.cpu) {
            let x = MLXArray.ones([2, 64], dtype: .float32)
            let scalar = VectorCodebookV2Weights(
                codes: MLXArray(UInt32(0)).asType(dtype), scales: .ones([1, 1], dtype: .float32),
                codebook: .ones([8, 4], dtype: .float32), columns: 64, layout: .singleU16)
            let ids = MLXArray([0])
            #expect(VectorCodebookMetal.matmulV2(x, weights: scalar).shape == [2, 0])
            #expect(VectorCodebookMetal.gatherMatmulV2(x, weights: scalar, rhsIndices: ids).shape == [1, 2, 0])
            let entries = dtype == .uint16 ? 16 : 8
            let dense = VectorCodebookV2Weights(
                codes: .zeros([1, entries], dtype: dtype), scales: scalar.scales,
                codebook: scalar.codebook, columns: 64, layout: .singleU16)
            let expert = VectorCodebookV2Weights(
                codes: .zeros([1, 1, entries], dtype: dtype), scales: .ones([1, 1, 1], dtype: .float32),
                codebook: scalar.codebook, columns: 64, layout: .singleU16)
            let a = VectorCodebookMetal.matmulV2(x, weights: dense)
            let b = VectorCodebookMetal.gatherMatmulV2(x, weights: expert, rhsIndices: ids)
            #expect(a.shape == [2, 1] && a.asArray(Float.self) == [64, 64])
            #expect(b.shape == [1, 2, 1] && b.asArray(Float.self) == [64, 64])
        }
    }

    @Test(arguments: MACaQVQLayout.allCases)
    func exportUsesIndexWidth(layout: MACaQVQLayout) throws {
        let shape = layout.codebookShape(entries: layout.defaultCodebookSize)
        var spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        let table = Device.withDefaultDevice(.cpu) { MLXArray.ones(shape, dtype: .bfloat16) }
        VectorCodebookMetal.applyV2SpecMetadata(&spec, layout: layout, codebook: table)
        #expect(spec.bits == layout.bitsPerCodeWord / layout.vectorDim)
        try MACaQNativeLoader.validateSpec(spec, path: "linear")
        spec.bits = 4
        try MACaQNativeLoader.validateSpec(spec, path: "legacy")
    }

    @Test(arguments: MACaQVQLayout.allCases)
    func invalidContractionAndExpertExtent(layout: MACaQVQLayout) throws {
        let words = try layout.physicalWordsPerRow(columns: 64)
        let entries = layout.expectedCodebookEntries.lowerBound
        Device.withDefaultDevice(.cpu) {
            let dense = VectorCodebookV2Weights(
                codes: .zeros([2, words], dtype: .uint32), scales: .ones([2, 1], dtype: .float32),
                codebook: .ones(layout.codebookShape(entries: entries), dtype: .float32), columns: 64, layout: layout)
            let out = VectorCodebookMetal.matmulV2(.ones([1, 63], dtype: .float32), weights: dense)
            #expect(out.shape == [1, 2] && out.asArray(Float.self) == [0, 0])
            for (scaleCount, tableCount) in [(1, 2), (2, 1)] {
                let shape = layout.codebookShape(entries: entries, experts: tableCount)
                let weights = VectorCodebookV2Weights(
                    codes: .zeros([2, 2, words], dtype: .uint32),
                    scales: .ones([scaleCount, 2, 1], dtype: .float32),
                    codebook: .ones(shape, dtype: .float32), columns: 64, layout: layout)
                let gathered = VectorCodebookMetal.gatherMatmulV2(
                    .ones([1, 64], dtype: .float32), weights: weights, rhsIndices: MLXArray([0, 1]))
                #expect(gathered.shape == [2, 1, 2] && gathered.asArray(Float.self) == [0, 0, 0, 0])
            }
        }
    }
}
