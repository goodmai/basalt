import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

fileprivate struct NameMappingCase: Sendable {
    let hf: String
    let gguf: String
    let roundTripHF: String
}

@Suite("GGUF KL per-tensor compiler and --tensor-type recipe generator (#1406, #228)", .serialized)
struct GGUFKLTensorCompilerTests {
    @Test("HF <-> GGUF tensor name mapping handles embed, head, norms, attention, and MLP layers")
    func hfAndGGUFTensorNameMapping() {
        let cases: [NameMappingCase] = [
            NameMappingCase(hf: "model.embed_tokens.weight", gguf: "token_embd.weight", roundTripHF: "model.embed_tokens.weight"),
            NameMappingCase(hf: "embed_tokens.weight", gguf: "token_embd.weight", roundTripHF: "model.embed_tokens.weight"),
            NameMappingCase(hf: "lm_head.weight", gguf: "output.weight", roundTripHF: "lm_head.weight"),
            NameMappingCase(hf: "model.norm.weight", gguf: "output_norm.weight", roundTripHF: "model.norm.weight"),
            NameMappingCase(hf: "layers.0.self_attn.q_proj.weight", gguf: "blk.0.attn_q.weight", roundTripHF: "model.layers.0.self_attn.q_proj.weight"),
            NameMappingCase(hf: "model.layers.3.self_attn.k_proj.weight", gguf: "blk.3.attn_k.weight", roundTripHF: "model.layers.3.self_attn.k_proj.weight"),
            NameMappingCase(hf: "model.layers.3.self_attn.v_proj.weight", gguf: "blk.3.attn_v.weight", roundTripHF: "model.layers.3.self_attn.v_proj.weight"),
            NameMappingCase(hf: "model.layers.3.self_attn.o_proj.weight", gguf: "blk.3.attn_output.weight", roundTripHF: "model.layers.3.self_attn.o_proj.weight"),
            NameMappingCase(hf: "layers.1.mlp.gate_proj.weight", gguf: "blk.1.ffn_gate.weight", roundTripHF: "model.layers.1.mlp.gate_proj.weight"),
            NameMappingCase(hf: "layers.1.mlp.up_proj.weight", gguf: "blk.1.ffn_up.weight", roundTripHF: "model.layers.1.mlp.up_proj.weight"),
            NameMappingCase(hf: "layers.1.mlp.down_proj.weight", gguf: "blk.1.ffn_down.weight", roundTripHF: "model.layers.1.mlp.down_proj.weight"),
        ]
        for entry in cases {
            let mappedGGUF = GGUFKLTensorCompiler.ggufTensorName(fromHFParameter: entry.hf)
            #expect(mappedGGUF == entry.gguf)
            let mappedHF = GGUFKLTensorCompiler.hfParameterName(fromGGUFTensor: entry.gguf)
            #expect(mappedHF == entry.roundTripHF)
        }
        #expect(GGUFKLTensorCompiler.ggufTensorName(fromHFParameter: "unmapped_scalar") == nil)
        #expect(GGUFKLTensorCompiler.hfParameterName(fromGGUFTensor: "unknown.tensor") == nil)
    }

    @Test("Llama Q/K rotary unpermute(permute(W)) is an exact involution")
    func llamaRotaryPermutationInvolution() throws {
        for (rows, cols, heads) in [(64, 64, 4), (32, 64, 2)] {
            let values = (0 ..< (rows * cols)).map { Float($0) * 0.01 - 1.5 }
            let original = MLXArray(values, [rows, cols])
            let permuted = try GGUFKLTensorCompiler.permute(original, heads: heads)
            let restored = try GGUFKLTensorCompiler.unpermute(permuted, heads: heads)
            let roundBack = try GGUFKLTensorCompiler.permute(restored, heads: heads)
            let permDiff = abs(permuted - original).max()
            let err = abs(restored - original).max()
            let backErr = abs(roundBack - permuted).max()
            eval(permDiff, err, backErr)
            #expect(permDiff.item(Float.self) > 0.1)
            #expect(err.item(Float.self) == 0.0)
            #expect(backErr.item(Float.self) == 0.0)
        }
        #expect(throws: BasaltError.self) {
            _ = try GGUFKLTensorCompiler.unpermute(MLXArray.zeros([15, 64]), heads: 4)
        }
    }

    @Test("KL-guided knapsack assigns higher bits to sensitive layers and beats uniform baseline")
    func klKnapsackAndImatrixAllocation() throws {
        let records = Self.syntheticMenuRecords()
        let uniformQ4KL = records
            .filter { $0.option == .q4K }
            .reduce(0.0) { $0 + $1.klDivergence * $1.resolvedImportance(imatrixWeights: [:]) }
        let plan = try UniversalModelConverter.compileGGUFKLTensorPlan(
            records: records,
            targetAvgBPW: 4.5,
            imatrixWeights: [
                "token_embd.weight": 2.0,
                "output.weight": 2.0,
                "blk.0.attn_v.weight": 2.5,
                "blk.0.ffn_down.weight": 2.0,
            ],
            defaultType: .q4K
        )
        #expect(plan.achievedAvgBPW <= 4.5 + 1e-6)
        #expect(plan.totalBytes <= plan.budgetBytes)
        #expect(plan.totalWeightedKL < uniformQ4KL)
        let byItem = Dictionary(plan.selections.map { ($0.tensor.itemID, $0.selectedType) }, uniquingKeysWith: { _, latest in latest })
        let vType = try #require(byItem["0.self_attn.v_proj"])
        let qType = try #require(byItem["0.self_attn.q_proj"])
        let headType = try #require(byItem["head.0"])
        let gateType = try #require(byItem["0.mlp.gate_proj"])
        #expect(vType.nominalBitsPerWeight > qType.nominalBitsPerWeight)
        #expect(headType.nominalBitsPerWeight >= gateType.nominalBitsPerWeight)
        #expect(plan.embedType != nil && plan.headType != nil)
    }

    @Test("--tensor-type CLI escaping, build manifest export, and incompatible-shape/refused exclusion")
    func cliEscapingAndIneligibleExclusion() throws {
        let flag = GGUFKLTensorCompiler.tensorTypeFlagValue(ggufTensorName: "blk.0.attn_q.weight", type: .q5K)
        #expect(flag == "^blk\\.0\\.attn_q\\.weight$=q5_k")
        #expect(GGUFTensorQuantMenuType.parse("q5_k") == .q5K)
        #expect(GGUFTensorQuantMenuType.parse("IQ3_XXS") == .iq3XXS)
        #expect(!GGUFTensorQuantMenuType.q4K.isCompatible(shape: [64, 64]))
        #expect(GGUFTensorQuantMenuType.q80.isCompatible(shape: [64, 64]))
        #expect(GGUFTensorQuantMenuType.bf16.isCompatible(shape: [64, 50]))
        #expect(GGUFTensorQuantMenuType.resolveCompatibleType(preferred: .q4K, shape: [64, 64]) == .q80)
        #expect(GGUFTensorQuantMenuType.resolveCompatibleType(preferred: .q4K, shape: [64, 50]) == .bf16)
        #expect(GGUFTensorQuantMenuType.resolveCompatibleType(preferred: .iq3XXS, shape: [256, 256], isKVShared: true) == .q3K)

        let records = Self.recordsWithRefusedAndIneligible()
        let plan = try GGUFKLTensorCompiler.compilePlan(records: records, targetAvgBPW: 8.5, defaultType: .q4K)
        #expect(plan.skippedTensors == ["blk.9.attn_k.weight"])
        let qSel = try #require(plan.selections.first { $0.tensor.ggufTensorName == "blk.0.attn_q.weight" })
        #expect(qSel.selectedType == .q5K)
        let smallSel = try #require(plan.selections.first { $0.tensor.ggufTensorName == "blk.0.attn_v.weight" })
        #expect(smallSel.selectedType == .q80)
        let args = plan.compileLlamaQuantizeArguments()
        #expect(args.contains("^blk\\.0\\.attn_q\\.weight$=q5_k"))
        #expect(args.contains("^blk\\.0\\.attn_v\\.weight$=q8_0"))
        let cmd = plan.llamaQuantizeCommand(inputGGUFPath: "bf16.gguf", outputGGUFPath: "out.gguf", imatrixPath: "imatrix.gguf")
        #expect(cmd.prefix(3) == ["llama-quantize", "--imatrix", "imatrix.gguf"])
        #expect(cmd.suffix(3) == ["bf16.gguf", "out.gguf", "Q4_K"])

        let json = try plan.exportBuildManifestJSON()
        let decoded = try JSONDecoder().decode(GGUFKLBuildManifest.self, from: json)
        #expect(decoded.linears["0.self_attn.q_proj"] == "Q5_K")
        #expect(decoded.ggufTensors["blk.0.attn_q.weight"] == "Q5_K")
        #expect(decoded.skippedTensors == ["blk.9.attn_k.weight"])
    }

    @Test("TinyModel.make(.qwen3Small) layer sensitivity scan parity with real KL divergence (#228)")
    func tinyQwen3SmallSensitivityScanParity() throws {
        let model = try TinyModel.make(.qwen3Small)
        let batches = [
            MLXArray([Int32]([1, 5, 12, 24, 33, 47, 52, 61])).reshaped(1, 8),
            MLXArray([Int32]([3, 9, 17, 29, 41, 64, 72, 88])).reshaped(1, 8),
        ]
        let refBefore = batches.map { model(LMInput.Text(tokens: $0), cache: nil, state: nil).logits.asType(.float32) }
        eval(refBefore)

        let config = GGUFKLScanConfig(
            menu: [.q4K, .q80, .bf16],
            refusedTypes: [],
            kvSharedTensors: [],
            imatrixWeights: ["output.weight": 1.5],
            defaultType: .q80,
            includeEmbeddingsAndHead: true
        )
        let (records, plan) = try UniversalModelConverter.compileGGUFKLTensorPlan(
            model: model,
            calibrationBatches: batches,
            targetAvgBPW: 9.5,
            config: config
        )
        let postScan = batches.map { model(LMInput.Text(tokens: $0), cache: nil, state: nil).logits.asType(.float32) }
        eval(postScan)
        for idx in batches.indices {
            let drift = GGUFKLTensorCompiler.meanTokenKL(referenceLogits: refBefore[idx], candidateLogits: postScan[idx])
            #expect(drift < 1e-6)
        }

        let refusedQ4K = records.filter { $0.option == .q4K }
        #expect(!refusedQ4K.isEmpty && refusedQ4K.allSatisfy(\.isRefused))
        let q80Records = records.filter { $0.option == .q80 && !$0.isRefused }
        let bf16Records = records.filter { $0.option == .bf16 && !$0.isRefused }
        #expect(!q80Records.isEmpty && q80Records.count == bf16Records.count)
        #expect(q80Records.allSatisfy { $0.klDivergence.isFinite && $0.klDivergence >= 0 })
        #expect(q80Records.map(\.klDivergence).reduce(0, +) > 0)
        #expect(plan.achievedAvgBPW <= 9.5 + 1e-6)
        #expect(!plan.compileLlamaQuantizeArguments().isEmpty)
    }

    @Test("All 9 GGUF menu types quantize/dequantize 256-aligned weights with monotonic error")
    func allMenuTypesQuantizeDequantizeRoundtrip() throws {
        let count = 4 * 256
        let values = (0 ..< count).map { sin(Float($0) * 0.13) * 0.4 + cos(Float($0) * 0.07) * 0.2 }
        let weight = MLXArray(values, [4, 256])
        var errors: [Double] = []
        for option in GGUFTensorQuantMenuType.allCases {
            let restored = try GGUFKLTensorCompiler.quantizeDequantizeWeight(weight, as: option)
            eval(restored)
            #expect(restored.shape == weight.shape && restored.dtype == weight.dtype)
            let diff = sqrt(mean(square(restored - weight)))
            eval(diff)
            let rmse = Double(diff.item(Float.self))
            #expect(rmse.isFinite)
            errors.append(rmse)
        }
        #expect(errors.first! > errors.last!)
        #expect(errors[4] < errors[0])
    }
}

extension GGUFKLTensorCompilerTests {
    private static func syntheticMenuRecords() -> [GGUFTensorSensitivityRecord] {
        let specs: [(GGUFTensorSpec, Double)] = [
            (GGUFTensorSpec(itemID: "embed.0", ggufTensorName: "token_embd.weight", kind: .embed, role: "embed", shape: [256, 256]), 0.030),
            (GGUFTensorSpec(itemID: "head.0", ggufTensorName: "output.weight", kind: .head, role: "head", shape: [256, 256]), 0.040),
            (GGUFTensorSpec(itemID: "0.self_attn.q_proj", ggufTensorName: "blk.0.attn_q.weight", kind: .linear, role: "self_attn.q_proj", shape: [256, 256], layerIndex: 0), 0.002),
            (GGUFTensorSpec(itemID: "0.self_attn.k_proj", ggufTensorName: "blk.0.attn_k.weight", kind: .linear, role: "self_attn.k_proj", shape: [256, 256], layerIndex: 0), 0.003),
            (GGUFTensorSpec(itemID: "0.self_attn.v_proj", ggufTensorName: "blk.0.attn_v.weight", kind: .linear, role: "self_attn.v_proj", shape: [256, 256], layerIndex: 0), 0.025),
            (GGUFTensorSpec(itemID: "0.self_attn.o_proj", ggufTensorName: "blk.0.attn_output.weight", kind: .linear, role: "self_attn.o_proj", shape: [256, 256], layerIndex: 0), 0.012),
            (GGUFTensorSpec(itemID: "0.mlp.gate_proj", ggufTensorName: "blk.0.ffn_gate.weight", kind: .linear, role: "mlp.gate_proj", shape: [256, 256], layerIndex: 0), 0.002),
            (GGUFTensorSpec(itemID: "0.mlp.up_proj", ggufTensorName: "blk.0.ffn_up.weight", kind: .linear, role: "mlp.up_proj", shape: [256, 256], layerIndex: 0), 0.004),
            (GGUFTensorSpec(itemID: "0.mlp.down_proj", ggufTensorName: "blk.0.ffn_down.weight", kind: .linear, role: "mlp.down_proj", shape: [256, 256], layerIndex: 0), 0.022),
        ]
        let scales: [GGUFTensorQuantMenuType: Double] = [
            .q2K: 5.0, .iq3XXS: 2.5, .q3K: 1.8, .iq4XS: 1.2, .q4K: 1.0, .q5K: 0.35, .q6K: 0.12, .q80: 0.02, .bf16: 0.0,
        ]
        var out: [GGUFTensorSensitivityRecord] = []
        for (spec, baseKL) in specs {
            for option in GGUFTensorQuantMenuType.allCases {
                out.append(GGUFTensorSensitivityRecord(
                    tensor: spec, option: option, klDivergence: baseKL * (scales[option] ?? 1.0)
                ))
            }
        }
        return out
    }

    private static func recordsWithRefusedAndIneligible() -> [GGUFTensorSensitivityRecord] {
        let qSpec = GGUFTensorSpec(itemID: "0.self_attn.q_proj", ggufTensorName: "blk.0.attn_q.weight", kind: .linear, role: "self_attn.q_proj", shape: [256, 256], layerIndex: 0)
        var vSpec = GGUFTensorSpec(itemID: "0.self_attn.v_proj", ggufTensorName: "blk.0.attn_v.weight", kind: .linear, role: "self_attn.v_proj", shape: [64, 64], layerIndex: 0)
        vSpec.isKVShared = true
        let badSpec = GGUFTensorSpec(itemID: "9.self_attn.k_proj", ggufTensorName: "blk.9.attn_k.weight", kind: .linear, role: "self_attn.k_proj", shape: [64, 50], layerIndex: 9)
        return [
            GGUFTensorSensitivityRecord(tensor: qSpec, option: .q5K, klDivergence: 0.001),
            GGUFTensorSensitivityRecord(tensor: qSpec, option: .q80, klDivergence: 0.0001, isRefused: true),
            GGUFTensorSensitivityRecord(tensor: vSpec, option: .q4K, klDivergence: 0.02),
            GGUFTensorSensitivityRecord(tensor: vSpec, option: .iq3XXS, klDivergence: 0.03),
            GGUFTensorSensitivityRecord(tensor: vSpec, option: .q80, klDivergence: 0.002),
            GGUFTensorSensitivityRecord(tensor: badSpec, option: .q4K, klDivergence: 0.01),
            GGUFTensorSensitivityRecord(tensor: badSpec, option: .q80, klDivergence: 0.005, isRefused: true),
        ]
    }
}
