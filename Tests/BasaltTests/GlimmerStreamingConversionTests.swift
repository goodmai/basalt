import Foundation
import MLX
import Testing
@testable import BasaltAppCore
@testable import BasaltCore
@testable import BasaltInference

@Suite("Muse Glimmer streaming conversion and post-processing (#1780)", .serialized)
struct GlimmerStreamingConversionTests {
    @Test func projectionGroupsBoundLiveSetAndPreserveSharedInputs() throws {
        let q = "model.layers.0.self_attn."
        let mlp = "model.layers.0.mlp."
        let attention = Set(["q_proj.weight", "k_proj.weight", "v_proj.weight", "gate_proj.weight", "q_proj.bias"].map { q + $0 })
        let expansion = Set(["gate_proj.weight", "up_proj.weight", "up_proj.bias"].map { mlp + $0 })
        let rest = ["model.layers.1.self_attn.q_proj.weight", mlp + "down_proj.weight", "model.embed_tokens.weight", "model.norm.weight"]
        let keys = attention.union(expansion).union(rest)
        var decoded = Set<String>(), seen = Set<String>()
        var groups: [Set<String>] = []
        try GlimmerProjectionGroups.forEach(keys: keys.sorted().reversed(), decode: { key in
            decoded.insert(key)
            return MLXArray.ones([2, 2])
        }, emit: { arrays in
            #expect(decoded == Set(arrays.keys))
            #expect(seen.isDisjoint(with: decoded))
            seen.formUnion(decoded)
            groups.append(decoded)
            decoded.removeAll()
        })
        #expect(groups.count == 6)
        #expect(groups.contains(attention) && groups.contains(expansion))
        #expect(seen == keys && decoded.isEmpty)
    }

    @Test func unsupportedTransformsAreNeverSilentlyPublishedAsRTN() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        let src = root.appending(component: "src")
        let out = root.appending(component: "converted")
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try MuseGlimmerMACaQTests.writeTinyGlimmerCheckpoint(family: .museGlimmerText, to: src)
        let request = ModelConversionRequest(source: src.path, outputId: "local/test", target: .macaqAffine(bits: 4, groupSize: 64))
        var sinq = request, cluster = request, expert = request, teacher = request
        sinq.recipe = "sinq"
        cluster.clusterPeers = ["unresolved"]
        expert.expertPack = true
        teacher.pvTune = true
        teacher.pvTeacher = root.appending(component: "missing-teacher").path
        for rejected in [sinq, cluster, expert, teacher] {
            await #expect(throws: BasaltError.self) {
                _ = try await UniversalModelConverter.convertToDirectory(
                    request: rejected, sourceURL: src, outputURL: out, cacheRoot: root
                ) { _ in }
            }
            #expect(!FileManager.default.fileExists(atPath: out.path))
        }
        let result = try await UniversalModelConverter.convertToDirectory(
            request: request, sourceURL: src, outputURL: out, cacheRoot: root
        ) { _ in }
        #expect(result.bytesAfter > 0 && result.pvTune == nil && result.qat == nil)
    }

    @Test func glimmerDraftDefaultsToSupportedRecipe() {
        let draft = ConversionDraft(sourceId: "meta-models/Muse-Glimmer-1.5-30B", sourceBytes: 123)
        #expect(draft.toRequest().recipe == QuantizationRecipe.rtn.rawValue)
        #expect(ConversionDraft(sourceId: "org/qwen3", sourceBytes: 123).recipe == "sinq")
    }
}

extension GlimmerStreamingConversionTests {
    @Test func validateLogicalPackedWidthAndAffineMetadataBeforeAllocation() {
        let base = "model.layers.0.self_attn.q_proj"
        let key = base + ".weight"
        let shape = [64, 256]
        let realScale = ModelInspector.Tensor(dtype: "BF16", shape: [64, 4], end: 512)
        let weight = ModelInspector.Tensor(dtype: "U32", shape: [64, 32], end: 8192)
        let valid = [key: weight, base + ".scales": realScale, base + ".biases": realScale]
        func matches(_ entries: [String: ModelInspector.Tensor]) -> Bool {
            let input = GlimmerPackedInput(entries: entries, kind: .safetensorsAffine(bits: 4, groupSize: 64), perLayer: nil)
            return input.matches(key, shape: shape)
        }
        #expect(matches(valid))
        #expect(!matches([key: weight, base + ".scales": realScale]))
        var bad = valid
        bad[key] = ModelInspector.Tensor(dtype: "U32", shape: [64, 31], end: 7936)
        #expect(!matches(bad))
        bad = valid
        bad[base + ".biases"] = ModelInspector.Tensor(dtype: "BF16", shape: [64, 3], end: 384)
        #expect(!matches(bad))
        bad = valid
        bad[base + ".global_scale"] = ModelInspector.Tensor(dtype: "F32", shape: [63], end: 252)
        #expect(!matches(bad))
        bad[base + ".global_scale"] = ModelInspector.Tensor(dtype: "F32", shape: [64, 1], end: 256)
        #expect(matches(bad))
    }

    @Test func ggufNativeBytesMustMatchLogicalWidthAndLayout() {
        let base = "model.layers.0.mlp.up_proj"
        let key = base + ".weight"
        let entry = GGUFNativeLoader.Entry(type: GGMLType.q4K.name)
        func matches(_ width: Int, _ layout: GGUFNativeLoader.Entry) -> Bool {
            let tensor = ModelInspector.Tensor(dtype: "U8", shape: [128, width], end: 128 * width)
            let input = GlimmerPackedInput(entries: [key: tensor], kind: .ggufNative(entries: [base: layout]), perLayer: nil)
            return input.matches(key, shape: [128, 256])
        }
        #expect(matches(144, entry))
        #expect(!matches(143, entry))
        #expect(!matches(288, entry))
        var reordered = entry
        reordered.inputOrder = true
        #expect(!matches(144, reordered))
    }
}
