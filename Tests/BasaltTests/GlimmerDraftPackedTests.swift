import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

@Suite("Muse Glimmer packed GGUF DFlash-2 projections (#1780)", .serialized)
struct GlimmerDraftPackedTests {
    private func writeDraft(_ type: GGMLType, at url: URL) throws -> [GGUFWriterTensor] {
        let overrides: [String: GGUFValue] = [
            "dflash.embedding_length": .uint(256), "dflash.feed_forward_length": .uint(256),
            "dflash.attention.key_length": .uint(64), "dflash.attention.value_length": .uint(64),
        ]
        let metadata = GlimmerDFlashFixtures.tinyGGUFMetadata(targetLayers: [1, 2, 3, 4])
            .filter { !$0.key.hasPrefix("dflash.selector_") && !$0.key.hasPrefix("dflash.conv_") }
            .map { (key: $0.key, value: overrides[$0.key] ?? $0.value) }
        let names = [
            "fc", "blk.0.attn_q", "blk.0.attn_k", "blk.0.attn_v", "blk.0.attn_output",
            "blk.0.ffn_gate", "blk.0.ffn_up", "blk.0.ffn_down",
        ]
        let matrices = names.enumerated().map { index, name in
            let rows = name == "blk.0.attn_k" || name == "blk.0.attn_v" ? 128 : 256
            let bytes = GGUFKernelTests.blocks(type, count: rows, seed: UInt64(index + 1), scale: 0.0009765625)
            return GGUFWriterTensor(name: name + ".weight", type: type, dims: [256, rows], payload: Data(bytes))
        }
        let norms = ["enc.output_norm", "output_norm", "blk.0.attn_norm", "blk.0.ffn_norm", "blk.0.attn_q_norm", "blk.0.attn_k_norm"]
            .map { name in
                let count = name.hasSuffix("_q_norm") || name.hasSuffix("_k_norm") ? 64 : 256
                let bytes = GlimmerDFlashFixtures.f32Bytes([Float](repeating: 1, count: count))
                return GGUFWriterTensor(name: name + ".weight", type: .f32, dims: [count], payload: bytes)
            }
        try GGUFWriterCore.encode(metadata: metadata, tensors: matrices + norms).write(to: url)
        return matrices
    }

    @Test(arguments: [GGMLType.q4K, .q6K, .iq4XS])
    func admissionMatchesResidentDraftAndEachLinearMatchesCPU(_ type: GGMLType) throws {
        let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appending(component: "dflash.gguf")
        let matrices = try writeDraft(type, at: url)
        let estimate = try GlimmerDraftAdmission(.gguf(url, root: root))
        #expect(estimate.weights == ByteCount(Int64(1792 * type.block.bytes + 2304)))
        let target = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        let loaded = try DFlash2GlimmerLoader.loadFromGGUF(url: url, rootDir: root, target: target, useSmallM: true)
        let adapter = try #require(DFlashAuxTargetModel.extractAdapter(from: loaded.drafter))
        let draft = adapter.draftModel
        let actualBytes = draft.parameters().flattened().reduce(0) { $0 + $1.1.nbytes }
        #expect(estimate.weights == ByteCount(Int64(actualBytes)))
        let leaves = Dictionary(uniqueKeysWithValues: draft.leafModules().flattened())
        for matrix in matrices {
            let path = try #require(DFlash2GlimmerLoader.mapGGUFTensorName(matrix.name))
            let layer = try #require(leaves[String(path.dropLast(".weight".count))] as? GGUFLinear)
            #expect(layer.type == type && layer.inputs == 256 && !layer.training)
            #expect(layer.weight.dtype == .uint8)
            #expect(layer.weight.shape == [matrix.dims[1], type.block.bytes])
            #expect(layer.weight.asArray(UInt8.self) == Array(matrix.payload))
            let dense = GGUFKernelTests.dense(Array(matrix.payload), type, rows: matrix.dims[1], columns: 256)
            for width in [1, 8, 16] {
                let x = MLXRandom.normal([1, width, 256], key: MLXRandom.key(UInt64(width))).asType(.bfloat16)
                let reference = matmul(x.asType(.float32), dense.T)
                #expect(GGUFKernelTests.relativeError(layer(x), reference) < 1e-2, "\(path), width \(width)")
            }
        }
    }

    @Test func unalignedRowsAndCodebooksDoNotEnterPackedProjectionPath() {
        let partial = GGUFTensor(name: "fc.weight", type: .q4K, dims: [128, 256], offset: 0)
        let table = GGUFTensor(name: "selector_successor.weight", type: .iq4XS, dims: [256, 256], offset: 0)
        #expect(!DFlash2GlimmerLoader.usesNativeProjection(partial, mapped: "fc.weight"))
        #expect(!DFlash2GlimmerLoader.usesNativeProjection(table, mapped: "candidate_selector.successor_codebook"))
    }
}
