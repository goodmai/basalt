import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import Testing

@Suite("Elastic quantization row boundaries", .serialized)
struct W39ElasticQuantTests {
    private static let columns = 128

    @Test(arguments: [QuantAlignedTargetFormat.affine(bits: 4, groupSize: 64), .nf4(groupSize: 32)])
    func irregularTailPreservesEveryPackedByte(_ format: QuantAlignedTargetFormat) throws {
        let rows = 8_193
        let input = (MLXArray(0 ..< rows * Self.columns) % 211).asType(.float32)
        let weight = ((input - 105) / 113).reshaped([rows, Self.columns]).asType(.bfloat16)
        let whole = try IRQLoRAInitializer.elasticQuantize(weight: weight, format: format)
        let left = try IRQLoRAInitializer.elasticQuantize(weight: weight[..<3_781], format: format)
        let right = try IRQLoRAInitializer.elasticQuantize(weight: weight[3_781...], format: format)
        try compare(whole.wq, left.wq, right.wq)
        try compare(whole.scales, left.scales, right.scales)
        if case .affine = format {
            try compare(#require(whole.biases), #require(left.biases), #require(right.biases))
        } else {
            #expect(whole.biases == nil)
        }
        #expect(whole.format == format)
        #expect(whole.globalScale == nil)
        #expect(!whole.directGlobalScale)
    }

    private func compare(_ combined: MLXArray, _ first: MLXArray, _ second: MLXArray) throws {
        try #require(combined.shape == [first.dim(0) + second.dim(0), first.dim(1)])
        try #require(combined.dtype == first.dtype)
        let expected = first.asData(access: .copy).data + second.asData(access: .copy).data
        let identical = combined.asData(access: .copy).data == expected
        #expect(identical)
    }
}
