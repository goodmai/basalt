import BasaltCore
import Foundation
import Testing

@Suite("Alderson checkpoint dimensions (#1859)")
struct AldersonConfigurationValidationTests {
    @Test("Reject out-of-range dimensions before constructing any tensors")
    func extremeDimensions() {
        let fields: [WritableKeyPath<AldersonConfiguration, Int>] = [
            \.vocabSize, \.hiddenSize, \.intermediateSize, \.numAttentionHeads, \.headDim,
            \.numUpperLayers, \.spanStride, \.maxLength, \.attnPoolDim, \.headDeltaDim, \.ctxDim,
            \.stateHeads, \.assocKeyDim, \.assocValueDim, \.registerSlots, \.filmHiddenSize,
            \.preEventHiddenSize, \.fuseHidden1, \.fuseHidden2, \.numStages
        ]
        for field in fields {
            for value in [Int.max, Int.min, 0] {
                var config = AldersonConfiguration()
                config[keyPath: field] = value
                #expect(throws: BasaltError.self, "\(field) = \(value)") { try config.validated() }
            }
        }
    }

    @Test("Individually valid extents can exceed the element limit after projection or padding")
    func derivedDimensions() {
        var config = AldersonConfiguration()
        config.assocKeyDim = 32_768
        config.assocValueDim = 32_768
        #expect(throws: BasaltError.self) { try config.validated() }
        config = AldersonConfiguration()
        config.registerSlots = 32_768
        #expect(throws: BasaltError.self) { try config.validated() }
        config = AldersonConfiguration()
        config.maxLength = 23_169
        config.spanStride = 256
        #expect(throws: BasaltError.self) { try config.validated() }
        config = AldersonConfiguration()
        config.intermediateSize = Int(Int32.max) / 2 + 1
        #expect(throws: BasaltError.self) { try config.validated() }
    }

    @Test("A regular configuration with a partial final span retains its geometry")
    func validDimensions() throws {
        var config = AldersonConfiguration()
        config.maxLength = 257
        let valid = try config.validated()
        #expect(valid == config)
        #expect(valid.stateHeadDim == 256)
        #expect(valid.stepInputDim == 285)
        #expect(valid.fuseInputDim == 533)
    }

    @Test("Upstream manifests and native configs share the validation boundary")
    func fileInputs() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(#"{"num_heads":9223372036854775807}"#.utf8).write(to: root.appending(component: "manifest.json"))
        #expect(throws: BasaltError.self) { try AldersonConfiguration.load(from: root) }
        try Data(#"{"head_dim":9223372036854775806}"#.utf8).write(to: root.appending(component: "config.json"))
        #expect(throws: BasaltError.self) { try AldersonConfiguration.load(from: root) }
    }
}
