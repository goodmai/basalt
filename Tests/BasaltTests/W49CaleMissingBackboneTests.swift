import Foundation
import BasaltCore
@testable import BasaltInference
import Testing

extension W49CaleNativeLoaderTests {
    @Test(arguments: ["model.embed_tokens.weight", "model.layers.0.mlp.gate.weight"])
    func rejectsPartialBackbone(missing: String) throws {
        let dir = try W49CaleFixture.makeTempDir(tag: "missing-backbone")
        defer { try? FileManager.default.removeItem(at: dir) }
        let json = W49CaleFixture.tinyConfigJSON(
            numHiddenLayers: 3, layerTypes: ["linear_attention", "linear_attention", "indexed_attention"], pleEnabled: false
        )
        let cfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(json.utf8)).validated()
        try W49CaleFixture.writeSyntheticBF16RCMv2Checkpoint(in: dir, refModel: Qwen4ExpModel(cfg), omitting: missing)
        do {
            let result = try Qwen4ExpModel.loadCale(from: dir)
            result.payload.close()
            Issue.record("Loaded a standalone Cale checkpoint without \(missing)")
        } catch BasaltError.weightsCorrupted(_, let reason) {
            #expect(reason.contains(missing))
        }
    }
}
