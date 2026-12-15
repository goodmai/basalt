import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum GGUFTensorQuantMenuType: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case q2K = "Q2_K", iq3XXS = "IQ3_XXS", q3K = "Q3_K", iq4XS = "IQ4_XS"
    case q4K = "Q4_K", q5K = "Q5_K", q6K = "Q6_K", q80 = "Q8_0", bf16 = "BF16"

    public var llamaQuantizeName: String { rawValue }
    public var llamaQuantizeCLIFlagValue: String { rawValue.lowercased() }

    public var ggmlType: GGMLType {
        switch self {
        case .q2K: .q2K; case .iq3XXS: .iq3XXS; case .q3K: .q3K
        case .iq4XS: .iq4XS; case .q4K: .q4K; case .q5K: .q5K
        case .q6K: .q6K; case .q80: .q8_0; case .bf16: .bf16
        }
    }

    public var blockElements: Int { ggmlType.block.elements }
    public var blockBytes: Int { ggmlType.block.bytes }
    public var nominalBitsPerWeight: Double { ggmlType.bitsPerWeight }

    public func isCompatible(shape: [Int]) -> Bool {
        guard !shape.isEmpty, shape.allSatisfy({ $0 > 0 }) else { return false }
        if self == .bf16 { return true }
        guard shape.count >= 2, let cols = shape.last else { return false }
        return cols.isMultiple(of: blockElements)
    }

    public func storedBytes(forShape shape: [Int]) -> Int64? {
        guard isCompatible(shape: shape) else { return nil }
        var total = 1
        for dim in shape {
            let (prod, ov) = total.multipliedReportingOverflow(by: dim)
            guard !ov else { return nil }
            total = prod
        }
        guard total % blockElements == 0 else { return nil }
        let (bytes, ov) = (total / blockElements).multipliedReportingOverflow(by: blockBytes)
        return ov ? nil : Int64(bytes)
    }

    public func storedBits(forShape shape: [Int]) -> Double? {
        storedBytes(forShape: shape).map { Double($0) * 8.0 }
    }

    public static func parse(_ raw: String) -> GGUFTensorQuantMenuType? {
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).uppercased().replacingOccurrences(of: "-", with: "_")
        if let exact = Self(rawValue: normalized) { return exact }
        let compact = normalized.replacingOccurrences(of: "_", with: "")
        return Self.allCases.first { $0.rawValue.replacingOccurrences(of: "_", with: "") == compact }
    }

    public static func resolveCompatibleType(
        preferred: GGUFTensorQuantMenuType,
        shape: [Int],
        refusedTypes: Set<GGUFTensorQuantMenuType> = [],
        isKVShared: Bool = false
    ) -> GGUFTensorQuantMenuType? {
        let eligible = Self.allCases.filter {
            !refusedTypes.contains($0) && $0.isCompatible(shape: shape) && !(isKVShared && $0 == .iq3XXS)
        }
        if eligible.contains(preferred) { return preferred }
        return eligible.first { $0.nominalBitsPerWeight >= preferred.nominalBitsPerWeight } ?? eligible.last
    }
}

public struct GGUFTensorSpec: Sendable, Codable, Equatable {
    public var itemID, ggufTensorName, role: String
    public var hfParameterName: String?
    public var kind: KLKnapsackItemKind
    public var layerIndex: Int?
    public var shape: [Int]
    public var isKVShared: Bool

    public var weightCount: Int64 { shape.isEmpty ? 0 : shape.reduce(Int64(1)) { $0 * Int64(max(0, $1)) } }

    public init(
        itemID: String, ggufTensorName: String, kind: KLKnapsackItemKind,
        role: String, shape: [Int], layerIndex: Int? = nil
    ) {
        (self.itemID, self.ggufTensorName, self.hfParameterName) = (itemID, ggufTensorName, nil)
        (self.kind, self.role, self.layerIndex, self.shape, self.isKVShared) = (kind, role, layerIndex, shape, false)
    }
}

public struct GGUFTensorSensitivityRecord: Sendable, Codable, Equatable {
    public var tensor: GGUFTensorSpec
    public var option: GGUFTensorQuantMenuType
    public var klDivergence: Double
    public var byteCount: Int64?
    public var imatrixImportance: Double?
    public var isRefused: Bool

    public init(
        tensor: GGUFTensorSpec, option: GGUFTensorQuantMenuType, klDivergence: Double,
        byteCount: Int64? = nil, imatrixImportance: Double? = nil, isRefused: Bool = false
    ) {
        (self.tensor, self.option, self.klDivergence) = (tensor, option, klDivergence)
        (self.byteCount, self.imatrixImportance, self.isRefused) = (byteCount, imatrixImportance, isRefused)
    }

    public var resolvedByteCount: Int64? {
        if let byteCount, byteCount > 0 { return byteCount }
        return option.storedBytes(forShape: tensor.shape)
    }

    public func isEligible(imatrixWeights: [String: Double]) -> Bool {
        guard !isRefused, option.isCompatible(shape: tensor.shape),
              klDivergence.isFinite, klDivergence >= 0,
              let bytes = resolvedByteCount, bytes > 0 else { return false }
        let importance = resolvedImportance(imatrixWeights: imatrixWeights)
        guard importance.isFinite, importance >= 0 else { return false }
        return !(option == .iq3XXS && (tensor.isKVShared || importance == 0))
    }

    public func resolvedImportance(imatrixWeights: [String: Double]) -> Double {
        imatrixWeights[tensor.ggufTensorName] ?? imatrixWeights[tensor.itemID] ?? imatrixImportance ?? (tensor.isKVShared ? 0.0 : 1.0)
    }
}

public struct GGUFKLScanConfig: Sendable, Equatable {
    public var menu: [GGUFTensorQuantMenuType]
    public var refusedTypes: Set<GGUFTensorQuantMenuType>
    public var kvSharedTensors: Set<String>
    public var imatrixWeights: [String: Double]
    public var defaultType: GGUFTensorQuantMenuType
    public var includeEmbeddingsAndHead: Bool

    public init(
        menu: [GGUFTensorQuantMenuType] = GGUFTensorQuantMenuType.allCases,
        refusedTypes: Set<GGUFTensorQuantMenuType> = [],
        kvSharedTensors: Set<String> = [],
        imatrixWeights: [String: Double] = [:],
        defaultType: GGUFTensorQuantMenuType = .q4K,
        includeEmbeddingsAndHead: Bool = true
    ) {
        (self.menu, self.refusedTypes, self.kvSharedTensors) = (menu, refusedTypes, kvSharedTensors)
        (self.imatrixWeights, self.defaultType, self.includeEmbeddingsAndHead) = (imatrixWeights, defaultType, includeEmbeddingsAndHead)
    }
}

public struct GGUFTensorSelection: Sendable, Codable, Equatable {
    public var tensor: GGUFTensorSpec
    public var selectedType: GGUFTensorQuantMenuType
    public var predictedKL, weightedKL, bitsPerWeight: Double
    public var byteCount, weightCount: Int64
}

public struct GGUFKLBuildManifest: Sendable, Codable, Equatable {
    public struct ProgramGroup: Sendable, Codable, Equatable {
        public var programs: [String]
        public init(programs: [String]) { self.programs = programs }
    }

    public var linears, ggufTensors: [String: String]
    public var embed, head, ple: ProgramGroup?
    public var defaultType: String
    public var targetAvgBPW, achievedAvgBPW: Double
    public var totalBytes, budgetBytes: Int64
    public var tensorTypeArgs, skippedTensors: [String]

    enum CodingKeys: String, CodingKey {
        case linears, embed, head, ple
        case ggufTensors = "gguf_tensors", defaultType = "default_type", targetAvgBPW = "target_avg_bpw"
        case achievedAvgBPW = "achieved_avg_bpw", totalBytes = "total_bytes", budgetBytes = "budget_bytes"
        case tensorTypeArgs = "tensor_type_args", skippedTensors = "skipped_tensors"
    }
}

public struct GGUFKLCompiledPlan: Sendable, Codable, Equatable {
    public var defaultType: GGUFTensorQuantMenuType
    public var targetAvgBPW, achievedAvgBPW, totalWeightedKL: Double
    public var budgetBytes, totalBytes, totalWeights: Int64
    public var selections: [GGUFTensorSelection]
    public var skippedTensors: [String]
    public var linears, tensorTypesByGGUFName: [String: String]
    public var embedType, headType, pleType: String?

    public func compileLlamaQuantizeArguments(includeDefaultMatches: Bool = true) -> [String] {
        selections.sorted { $0.tensor.ggufTensorName < $1.tensor.ggufTensorName }.flatMap { item -> [String] in
            if !includeDefaultMatches, item.selectedType == defaultType { return [] }
            return ["--tensor-type", GGUFKLTensorCompiler.tensorTypeFlagValue(ggufTensorName: item.tensor.ggufTensorName, type: item.selectedType)]
        }
    }

    public func llamaQuantizeCommand(
        inputGGUFPath: String, outputGGUFPath: String, imatrixPath: String? = nil, includeDefaultMatches: Bool = true
    ) -> [String] {
        var cmd = ["llama-quantize"]
        if let imatrixPath, !imatrixPath.isEmpty { cmd += ["--imatrix", imatrixPath] }
        cmd += compileLlamaQuantizeArguments(includeDefaultMatches: includeDefaultMatches)
        return cmd + [inputGGUFPath, outputGGUFPath, defaultType.llamaQuantizeName]
    }

    public func buildManifest(includeDefaultMatches: Bool = true) -> GGUFKLBuildManifest {
        GGUFKLBuildManifest(
            linears: linears,
            ggufTensors: tensorTypesByGGUFName,
            embed: embedType.map { GGUFKLBuildManifest.ProgramGroup(programs: [$0]) },
            head: headType.map { GGUFKLBuildManifest.ProgramGroup(programs: [$0]) },
            ple: pleType.map { GGUFKLBuildManifest.ProgramGroup(programs: [$0]) },
            defaultType: defaultType.llamaQuantizeName,
            targetAvgBPW: targetAvgBPW, achievedAvgBPW: achievedAvgBPW,
            totalBytes: totalBytes, budgetBytes: budgetBytes,
            tensorTypeArgs: compileLlamaQuantizeArguments(includeDefaultMatches: includeDefaultMatches),
            skippedTensors: skippedTensors
        )
    }

    public func exportBuildManifestJSON(prettyPrinted: Bool = true, includeDefaultMatches: Bool = true) throws(BasaltError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = prettyPrinted ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        do {
            return try encoder.encode(buildManifest(includeDefaultMatches: includeDefaultMatches))
        } catch {
            throw .invalidRequestStructure(details: "gguf kl compiler: failed to encode build manifest: \(error.localizedDescription)")
        }
    }
}

public enum GGUFKLTensorCompiler: Sendable {
    private static let hfToGGUFLayerRoles: [String: String] = [
        "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
        "self_attn.o_proj": "attn_output", "self_attn.qkv_proj": "attn_qkv",
        "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
        "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
        "mlp.gate_up_proj": "ffn_up", "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
        "mlp.switch_mlp.gate_proj": "ffn_gate_exps", "mlp.switch_mlp.up_proj": "ffn_up_exps",
        "mlp.switch_mlp.down_proj": "ffn_down_exps", "mlp.gate": "ffn_gate_inp",
    ]

    private static let ggufToHFLayerRoles: [String: String] = Dictionary(
        hfToGGUFLayerRoles.compactMap { $0.key == "mlp.gate_up_proj" ? nil : ($0.value, $0.key) },
        uniquingKeysWith: { first, _ in first }
    )

    public static func ggufTensorName(fromHFParameter name: String) -> String? {
        let trimmed = stripKnownModelPrefix(name)
        if trimmed == "embed_tokens.weight" || trimmed == "tok_embeddings.weight" { return "token_embd.weight" }
        if trimmed == "lm_head.weight" || trimmed == "output.weight" { return "output.weight" }
        if trimmed == "norm.weight" { return "output_norm.weight" }
        guard trimmed.hasPrefix("layers."), trimmed.hasSuffix(".weight") else { return nil }
        let body = String(trimmed.dropFirst("layers.".count).dropLast(".weight".count))
        guard let dot = body.firstIndex(of: "."), let idx = Int(body[..<dot]) else { return nil }
        let role = String(body[body.index(after: dot)...])
        return "blk.\(idx).\(hfToGGUFLayerRoles[role] ?? role).weight"
    }

    public static func hfParameterName(fromGGUFTensor name: String, prefix: String = "model.") -> String? {
        if name == "token_embd.weight" { return "\(prefix)embed_tokens.weight" }
        if name == "output.weight" {
            let headPrefix = prefix.hasSuffix("model.") ? String(prefix.dropLast("model.".count)) : prefix
            return "\(headPrefix)lm_head.weight"
        }
        if name == "output_norm.weight" { return "\(prefix)norm.weight" }
        guard name.hasPrefix("blk."), name.hasSuffix(".weight") else { return nil }
        let body = String(name.dropFirst("blk.".count).dropLast(".weight".count))
        guard let dot = body.firstIndex(of: "."), let idx = Int(body[..<dot]) else { return nil }
        let tail = String(body[body.index(after: dot)...])
        return "\(prefix)layers.\(idx).\(ggufToHFLayerRoles[tail] ?? tail).weight"
    }

    public static func unpermute(_ weight: MLXArray, heads: Int) throws(BasaltError) -> MLXArray {
        let (rows, cols, halfDim) = try validateRotaryShape(weight, heads: heads, op: "unpermute")
        return weight.reshaped(heads, halfDim, 2, cols).transposed(0, 2, 1, 3).reshaped(rows, cols)
    }

    public static func permute(_ weight: MLXArray, heads: Int) throws(BasaltError) -> MLXArray {
        let (rows, cols, halfDim) = try validateRotaryShape(weight, heads: heads, op: "permute")
        return weight.reshaped(heads, 2, halfDim, cols).transposed(0, 2, 1, 3).reshaped(rows, cols)
    }

    public static func escapedTensorTypeRegex(_ ggufTensorName: String) -> String {
        let metachars = Set("\\.+*?()[]{}^$|")
        return ggufTensorName.reduce(into: "^") { out, ch in
            if metachars.contains(ch) { out.append("\\") }
            out.append(ch)
        } + "$"
    }

    public static func tensorTypeFlagValue(ggufTensorName: String, type: GGUFTensorQuantMenuType) -> String {
        "\(escapedTensorTypeRegex(ggufTensorName))=\(type.llamaQuantizeCLIFlagValue)"
    }

    private static func stripKnownModelPrefix(_ name: String) -> String {
        for prefix in ["language_model.model.", "language_model.", "model."] where name.hasPrefix(prefix) {
            return String(name.dropFirst(prefix.count))
        }
        return name
    }

    private static func validateRotaryShape(_ weight: MLXArray, heads: Int, op: String) throws(BasaltError) -> (Int, Int, Int) {
        guard weight.ndim == 2, heads > 0 else {
            throw .invalidRequestStructure(details: "gguf \(op): expected 2D weight matrix and heads > 0")
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        guard rows > 0, cols > 0, rows.isMultiple(of: heads * 2) else {
            throw .invalidRequestStructure(details: "gguf \(op): rows \(rows) must be a positive multiple of 2 * heads (\(heads * 2))")
        }
        return (rows, cols, rows / (heads * 2))
    }
}

extension GGUFKLTensorCompiler {
    private struct EligibleOption {
        let record: GGUFTensorSensitivityRecord
        let bytes: Int64
        let bits: Double
        let weightedKL: Double
    }

    public static func compilePlan(
        records: [GGUFTensorSensitivityRecord], targetAvgBPW: Double,
        imatrixWeights: [String: Double] = [:], defaultType: GGUFTensorQuantMenuType = .q4K, cells: Int = 20_000
    ) throws(BasaltError) -> GGUFKLCompiledPlan {
        guard !records.isEmpty, targetAvgBPW.isFinite, targetAvgBPW > 0, cells >= 1 else {
            throw .invalidRequestStructure(details: "gguf kl compiler: invalid records, targetAvgBPW, or DP cells")
        }
        let grouped = groupEligibleRecords(records: records, imatrixWeights: imatrixWeights)
        guard !grouped.eligible.isEmpty else {
            throw .invalidRequestStructure(details: "gguf kl compiler: no eligible tensor options remain after filtering")
        }
        let totalWeights = grouped.eligible.reduce(Int64(0)) { $0 + $1[0].record.tensor.weightCount }
        guard totalWeights > 0 else {
            throw .invalidRequestStructure(details: "gguf kl compiler: total weight count must be > 0")
        }
        let budgetBits = Double(totalWeights) * targetAvgBPW
        let picked = try solveKnapsackDP(groups: grouped.eligible, budgetBits: budgetBits, cells: cells)
        return assemblePlan(
            groups: grouped.eligible, pickedIndices: picked, skippedTensors: grouped.skipped,
            targetAvgBPW: targetAvgBPW, budgetBits: budgetBits, defaultType: defaultType
        )
    }

    private static func groupEligibleRecords(
        records: [GGUFTensorSensitivityRecord], imatrixWeights: [String: Double]
    ) -> (eligible: [[EligibleOption]], skipped: [String]) {
        var byItem: [String: [GGUFTensorQuantMenuType: EligibleOption]] = [:]
        var tensorNames: [String: String] = [:]
        for record in records {
            let key = record.tensor.itemID.isEmpty ? record.tensor.ggufTensorName : record.tensor.itemID
            if tensorNames[key] == nil { tensorNames[key] = record.tensor.ggufTensorName }
            guard record.isEligible(imatrixWeights: imatrixWeights), let bytes = record.resolvedByteCount else { continue }
            let imp = record.resolvedImportance(imatrixWeights: imatrixWeights)
            let opt = EligibleOption(record: record, bytes: bytes, bits: Double(bytes) * 8.0, weightedKL: max(0.0, record.klDivergence) * imp)
            if let existing = byItem[key]?[record.option], existing.weightedKL <= opt.weightedKL { continue }
            byItem[key, default: [:]][record.option] = opt
        }
        var eligible: [[EligibleOption]] = [], skipped: [String] = []
        for key in Set(byItem.keys).union(tensorNames.keys).sorted() {
            if let map = byItem[key], !map.isEmpty {
                let sortedOpts = map.values.sorted { lhs, rhs in
                    lhs.bytes != rhs.bytes ? lhs.bytes < rhs.bytes : lhs.record.option.nominalBitsPerWeight < rhs.record.option.nominalBitsPerWeight
                }
                eligible.append(sortedOpts)
            } else if let ggufName = tensorNames[key] {
                skipped.append(ggufName)
            }
        }
        return (eligible, skipped)
    }

    private static func solveKnapsackDP(groups: [[EligibleOption]], budgetBits: Double, cells: Int) throws(BasaltError) -> [Int] {
        let lows = groups.map { $0.map(\.bits).min() ?? 0.0 }
        let room = budgetBits - lows.reduce(0.0, +)
        guard room >= -1e-6 else {
            throw .invalidRequestStructure(details: "gguf kl compiler: budget \(budgetBits) bits is \(-room) below minimum achievable")
        }
        let safeRoom = max(0.0, room)
        let effectiveCells = safeRoom > 0 ? cells : 0
        let unit = safeRoom > 0 ? safeRoom / Double(effectiveCells) : 1.0
        let strideLen = effectiveCells + 1
        var dp = [Double](repeating: 0.0, count: strideLen)
        var pick = [UInt8](repeating: 0, count: groups.count * strideLen)
        var stepsByItem: [[Int]] = []
        for idx in groups.indices {
            let steps = groups[idx].map { max(0, Int(ceil(($0.bits - lows[idx]) / unit))) }
            stepsByItem.append(steps)
            var nextDP = [Double](repeating: Double.infinity, count: strideLen)
            let rowOffset = idx * strideLen
            for optIdx in groups[idx].indices where steps[optIdx] <= effectiveCells {
                let (w, v, byte) = (steps[optIdx], groups[idx][optIdx].weightedKL, UInt8(optIdx))
                for c in w ... effectiveCells where dp[c - w] + v < nextDP[c] {
                    nextDP[c] = dp[c - w] + v
                    pick[rowOffset + c] = byte
                }
            }
            dp = nextDP
        }
        return backtrackDP(pick: pick, stepsByItem: stepsByItem, itemCount: groups.count, cells: effectiveCells)
    }

    private static func backtrackDP(pick: [UInt8], stepsByItem: [[Int]], itemCount: Int, cells: Int) -> [Int] {
        let strideLen = cells + 1
        var chosen = [Int](repeating: 0, count: itemCount), remaining = cells
        for idx in stride(from: itemCount - 1, through: 0, by: -1) {
            let opt = Int(pick[idx * strideLen + remaining])
            chosen[idx] = opt
            remaining = max(0, remaining - stepsByItem[idx][opt])
        }
        return chosen
    }
}

extension GGUFKLTensorCompiler {
    private struct ScanTarget {
        let path: String, original: MLXArray, spec: GGUFTensorSpec
    }

    private struct ScanCalibration {
        let batches: [MLXArray], refLogits: [MLXArray]
    }

    private static func assemblePlan(
        groups: [[EligibleOption]], pickedIndices: [Int], skippedTensors: [String],
        targetAvgBPW: Double, budgetBits: Double, defaultType: GGUFTensorQuantMenuType
    ) -> GGUFKLCompiledPlan {
        var selections: [GGUFTensorSelection] = [], linears: [String: String] = [:], byGGUF: [String: String] = [:]
        var embedType: String?, headType: String?, pleType: String?
        var totalBytes: Int64 = 0, totalWeights: Int64 = 0, totalWeightedKL = 0.0
        for idx in groups.indices {
            let opt = groups[idx][pickedIndices[idx]], t = opt.record.tensor
            totalBytes += opt.bytes; totalWeights += t.weightCount; totalWeightedKL += opt.weightedKL
            let typeName = opt.record.option.llamaQuantizeName
            byGGUF[t.ggufTensorName] = typeName
            switch t.kind {
            case .embed: embedType = typeName
            case .head: headType = typeName
            case .ple: pleType = typeName
            case .linear, .experts, .kv: linears[t.itemID] = typeName
            }
            selections.append(GGUFTensorSelection(
                tensor: t, selectedType: opt.record.option, predictedKL: opt.record.klDivergence,
                weightedKL: opt.weightedKL, bitsPerWeight: Double(opt.bytes) * 8.0 / Double(max(1, t.weightCount)),
                byteCount: opt.bytes, weightCount: t.weightCount
            ))
        }
        return GGUFKLCompiledPlan(
            defaultType: defaultType, targetAvgBPW: targetAvgBPW,
            achievedAvgBPW: totalWeights > 0 ? Double(totalBytes) * 8.0 / Double(totalWeights) : 0.0,
            totalWeightedKL: totalWeightedKL, budgetBytes: Int64((budgetBits / 8.0).rounded(.down)),
            totalBytes: totalBytes, totalWeights: totalWeights,
            selections: selections, skippedTensors: skippedTensors,
            linears: linears, tensorTypesByGGUFName: byGGUF,
            embedType: embedType, headType: headType, pleType: pleType
        )
    }

    public static func quantizeDequantizeWeight(_ weight: MLXArray, as option: GGUFTensorQuantMenuType) throws(BasaltError) -> MLXArray {
        guard option.isCompatible(shape: weight.shape) else {
            throw .invalidRequestStructure(details: "gguf kl compiler: shape \(weight.shape) is incompatible with \(option.llamaQuantizeName)")
        }
        if option == .bf16 { return weight.asType(.bfloat16).asType(weight.dtype) }
        let cols = weight.dim(-1), rows = weight.size / max(1, cols)
        if GSQRCOBlockEncoder.supports(option.ggmlType) {
            let packed = GSQRCOBlockEncoder.encodeMatrix(weight.asType(.float32).asArray(Float.self), rows: rows, columns: cols, type: option.ggmlType)
            let decoded = GGUFDequant.floats(Data(packed), type: option.ggmlType, count: rows * cols)
            return MLXArray(decoded, weight.shape).asType(weight.dtype)
        }
        let bits = option == .q5K ? 5 : 6
        let grouped = weight.asType(.float32).reshaped(-1, 32)
        let wMin = grouped.min(axis: -1, keepDims: true)
        let scale = maximum((grouped.max(axis: -1, keepDims: true) - wMin) / Float((1 << bits) - 1), Float(1e-12))
        return (MLX.round((grouped - wMin) / scale) * scale + wMin).reshaped(weight.shape).asType(weight.dtype)
    }

    public static func meanTokenKL(referenceLogits: MLXArray, candidateLogits: MLXArray) -> Double {
        let refLP = logSoftmax(referenceLogits.asType(.float32), axis: -1)
        let candLP = logSoftmax(candidateLogits.asType(.float32), axis: -1)
        let kl = maximum((exp(refLP) * (refLP - candLP)).sum(axis: -1), Float(0.0)).mean()
        eval(kl)
        return Double(kl.item(Float.self))
    }

    public static func scanModelSensitivity(
        model: any LanguageModel, calibrationBatches: [MLXArray], config: GGUFKLScanConfig = GGUFKLScanConfig()
    ) throws(BasaltError) -> [GGUFTensorSensitivityRecord] {
        guard !calibrationBatches.isEmpty else {
            throw .invalidRequestStructure(details: "gguf kl compiler: calibrationBatches must not be empty")
        }
        let refLogits = calibrationBatches.map { batch -> MLXArray in
            let logits = model(LMInput.Text(tokens: batch), cache: nil, state: nil).logits.asType(.float32)
            eval(logits)
            return logits
        }
        let calibration = ScanCalibration(batches: calibrationBatches, refLogits: refLogits)
        var records: [GGUFTensorSensitivityRecord] = []
        for (paramPath, spec) in scannableParameters(in: model, config: config) {
            let paramMap = Dictionary(model.parameters().flattened(), uniquingKeysWith: { _, latest in latest })
            guard let weight = paramMap[paramPath] else { continue }
            let original = weight + MLXArray(0).asType(weight.dtype)
            eval(original)
            defer { restoreWeight(model: model, path: paramPath, original: original) }
            records.append(contentsOf: try measureOptions(
                model: model, target: ScanTarget(path: paramPath, original: original, spec: spec), calibration: calibration, config: config
            ))
        }
        return records
    }

    private static func measureOptions(
        model: any LanguageModel, target: ScanTarget, calibration: ScanCalibration, config: GGUFKLScanConfig
    ) throws(BasaltError) -> [GGUFTensorSensitivityRecord] {
        var out: [GGUFTensorSensitivityRecord] = []
        for option in config.menu {
            let blocked = config.refusedTypes.contains(option) || !option.isCompatible(shape: target.spec.shape) || (target.spec.isKVShared && option == .iq3XXS)
            if blocked {
                out.append(GGUFTensorSensitivityRecord(
                    tensor: target.spec, option: option, klDivergence: 0.0,
                    imatrixImportance: config.imatrixWeights[target.spec.ggufTensorName], isRefused: true
                ))
                continue
            }
            let quantized = try quantizeDequantizeWeight(target.original, as: option)
            eval(quantized)
            restoreWeight(model: model, path: target.path, original: quantized)
            let klSum = calibration.batches.enumerated().reduce(0.0) { acc, pair in
                let cand = model(LMInput.Text(tokens: pair.element), cache: nil, state: nil).logits.asType(.float32)
                return acc + meanTokenKL(referenceLogits: calibration.refLogits[pair.offset], candidateLogits: cand)
            }
            out.append(GGUFTensorSensitivityRecord(
                tensor: target.spec, option: option, klDivergence: klSum / Double(calibration.batches.count),
                byteCount: option.storedBytes(forShape: target.spec.shape),
                imatrixImportance: config.imatrixWeights[target.spec.ggufTensorName], isRefused: false
            ))
        }
        return out
    }
}

extension GGUFKLTensorCompiler {
    private static func restoreWeight(model: any LanguageModel, path: String, original: MLXArray) {
        let _ = try? model.update(parameters: ModuleParameters.unflattened([(path, original)]), verify: .none)
        eval(model)
        model.invalidateCompiledTraces()
    }

    private static func scannableParameters(in model: any LanguageModel, config: GGUFKLScanConfig) -> [(String, GGUFTensorSpec)] {
        model.parameters().flattened().sorted { $0.0 < $1.0 }.compactMap { path, tensor in
            guard tensor.ndim == 2, tensor.dtype.isFloatingPoint,
                  let ggufName = ggufTensorName(fromHFParameter: path),
                  var spec = tensorSpec(hfPath: path, ggufName: ggufName, shape: tensor.shape) else { return nil }
            if !config.includeEmbeddingsAndHead, spec.kind == .embed || spec.kind == .head { return nil }
            spec.isKVShared = config.kvSharedTensors.contains(ggufName) || config.kvSharedTensors.contains(spec.itemID)
            return (path, spec)
        }
    }

    private static func tensorSpec(hfPath: String, ggufName: String, shape: [Int]) -> GGUFTensorSpec? {
        if ggufName == "token_embd.weight" || ggufName == "output.weight" {
            let isEmbed = ggufName == "token_embd.weight"
            var spec = GGUFTensorSpec(itemID: isEmbed ? "embed.0" : "head.0", ggufTensorName: ggufName, kind: isEmbed ? .embed : .head, role: isEmbed ? "embed" : "head", shape: shape)
            spec.hfParameterName = hfPath
            return spec
        }
        let stripped = stripKnownModelPrefix(hfPath)
        guard stripped.hasPrefix("layers."), stripped.hasSuffix(".weight") else { return nil }
        let body = String(stripped.dropFirst("layers.".count).dropLast(".weight".count))
        guard let dot = body.firstIndex(of: "."), let layerIdx = Int(body[..<dot]) else { return nil }
        let role = String(body[body.index(after: dot)...])
        var spec = GGUFTensorSpec(itemID: "\(layerIdx).\(role)", ggufTensorName: ggufName, kind: .linear, role: role, shape: shape, layerIndex: layerIdx)
        spec.hfParameterName = hfPath
        return spec
    }
}

extension UniversalModelConverter {
    package static func compileGGUFKLTensorPlan(
        records: [GGUFTensorSensitivityRecord], targetAvgBPW: Double,
        imatrixWeights: [String: Double] = [:], defaultType: GGUFTensorQuantMenuType = .q4K
    ) throws(BasaltError) -> GGUFKLCompiledPlan {
        try GGUFKLTensorCompiler.compilePlan(records: records, targetAvgBPW: targetAvgBPW, imatrixWeights: imatrixWeights, defaultType: defaultType)
    }

    package static func compileGGUFKLTensorPlan(
        model: any LanguageModel, calibrationBatches: [MLXArray],
        targetAvgBPW: Double, config: GGUFKLScanConfig = GGUFKLScanConfig()
    ) throws(BasaltError) -> (records: [GGUFTensorSensitivityRecord], plan: GGUFKLCompiledPlan) {
        let records = try GGUFKLTensorCompiler.scanModelSensitivity(model: model, calibrationBatches: calibrationBatches, config: config)
        let plan = try GGUFKLTensorCompiler.compilePlan(
            records: records, targetAvgBPW: targetAvgBPW, imatrixWeights: config.imatrixWeights, defaultType: config.defaultType
        )
        return (records, plan)
    }
}
