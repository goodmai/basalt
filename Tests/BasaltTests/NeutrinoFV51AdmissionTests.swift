import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

@Suite("Neutrino FV51MAC1 admission before allocation and weight replacement (#1783)")
struct NeutrinoFV51AdmissionTests {
    private typealias Decoder = NeutrinoFV51Decoder
    private typealias Spec = NeutrinoFV51LinearSpec

    @Test(arguments: ["{}", "[]"])
    func rejectsEmptyTensorTables(table: String) {
        let header = Data(#"{"format":"fermion_v51_mac_v1","tensors":\#(table)}"#.utf8)
        var bytes = Data(NeutrinoFV51Constants.magicBytes)
        withUnsafeBytes(of: UInt64(header.count).littleEndian) { bytes.append(contentsOf: $0) }
        bytes.append(header)
        #expect(throws: NeutrinoFV51Error.malformedHeader("empty tensor table")) {
            try NeutrinoFV51Container.parse(data: bytes)
        }
    }

    @Test func rejectsEmptyEncodeAndUnrepresentableShapes() {
        #expect(throws: NeutrinoFV51Error.malformedHeader("empty tensor table")) {
            try NeutrinoFV51Container.encode(metadata: .init(), tensors: [])
        }
        let limit = Int(Int32.max)
        for shape in [[], [0], [-1], [limit + 1], [limit, limit, 3], [limit, limit, limit]] {
            let entry = NeutrinoFV51TensorEntry(name: "a", offset: 0, nbytes: 0, dtype: .u8, shape: shape)
            #expect(throws: NeutrinoFV51Error.invalidDimensions(name: "a", shape: shape)) {
                try entry.expectedByteCount()
            }
        }
    }

    @Test func rejectsMismatchedSliceBeforeMLX() throws {
        for bytes in [0, 3, 5, 6] {
            #expect(throws: NeutrinoFV51Error.byteSizeMismatch(name: "array", expected: 4, actual: UInt64(bytes))) {
                try Decoder.makeMLXArray(from: Data(count: bytes), dtype: .u16, shape: [1, 2])
            }
        }
        let values = try Decoder.makeMLXArray(from: Data([2, 1, 4, 3]), dtype: .u16, shape: [1, 2])
        #expect(values.shape == [1, 2])
        #expect(values.asArray(UInt16.self) == [258, 772])
    }

    @Test func rejectsUnboundedBitstreamAndMatrixSizes() throws {
        let nf = Spec(outFeatures: Int.max, inFeatures: 8, scheme: .normalFloat(bits: 4, groupSize: 4))
        let trellis = Spec(outFeatures: Int.max, inFeatures: 8, scheme: .trellis(stepBits: 8))
        #expect(throws: NeutrinoFV51Error.self) {
            try Decoder.packNormalFloatBitstream(indices: [], spec: nf)
        }
        #expect(throws: NeutrinoFV51Error.self) {
            try Decoder.packTrellisBitstream(seeds: [], transitions: [], spec: trellis)
        }
        #expect(throws: NeutrinoFV51Error.self) {
            try Decoder.normalFloatBytesPerRow(inFeatures: Int.max, bits: 5, groupSize: 1)
        }
        #expect(throws: NeutrinoFV51Error.self) {
            try Decoder.trellisBytesPerRow(inFeatures: Int.max - 3, stepBits: 8)
        }
        #expect(NeutrinoFV51WeightScheme.trellis(stepBits: Int.max).quantBits == Int.max / 4 + 1)
        #expect(try Decoder.normalFloatBytesPerRow(inFeatures: 32, bits: 5, groupSize: 8) == 20)
        #expect(try Decoder.trellisBytesPerRow(inFeatures: 32, stepBits: 8) == 9)
    }

    @Test func rejectsMismatchedCPUBuffers() throws {
        let spec = Spec(outFeatures: 1, inFeatures: 2, scheme: .normalFloat(bits: 4, groupSize: 2))
        #expect(throws: NeutrinoFV51Error.self) {
            try Decoder.cpuApplyBasisRotation(x: [], tokens: Int.max, inFeatures: 2, sg: [], qMatrix: [], blocks: 1)
        }
        #expect(throws: NeutrinoFV51Error.self) {
            try Decoder.cpuReferenceMatmul(x: [], weight: [], tokens: Int.max, spec: spec)
        }
        #expect(throws: NeutrinoFV51Error.self) {
            try Decoder.cpuReferenceMatmul(x: [2, 3], weight: [4, 5], tokens: 1, spec: spec, bias: [])
        }
        #expect(try Decoder.cpuReferenceMatmul(x: [2, 3], weight: [4, 5], tokens: 1, spec: spec, bias: [1]) == [24])
    }

    @Test func rejectedParameterReplacementPreservesLiveLayer() throws {
        let spec = Spec(outFeatures: 1, inFeatures: 2, scheme: .normalFloat(bits: 4, groupSize: 2))
        let layer = try NeutrinoFV51Linear(
            packed: MLXArray([UInt8(0x10)], [1, 1]), scales: MLXArray([Float(1)], [1, 1]),
            codebook: MLXArray((0 ..< 16).map(Float.init)), spec: spec
        )
        let next = MLXArray([UInt8(0x32)], [1, 1])
        let valid = ModuleParameters(values: ["weight": .value(next)])
        let bad = ModuleParameters(values: ["weight": .value(next), "scales": .value(MLXArray([Float(2)]))])
        #expect(throws: NeutrinoFV51Error.self) { try layer.update(parameters: bad, verify: []) }
        #expect(layer.scales.shape == [1, 1])
        #expect(layer.weight.asArray(UInt8.self) == [0x10])
        #expect(throws: NeutrinoFV51Error.self) { try layer.update(parameters: valid, verify: .all) }
        #expect(layer.weight.asArray(UInt8.self) == [0x10])
        try layer.update(parameters: valid, verify: [])
        #expect(layer.weight.asArray(UInt8.self) == [0x32])
    }
}
