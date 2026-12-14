import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public enum Qwen3NextQuantVariant: String, Sendable, Equatable, Codable, CaseIterable {
    case pvMacaq2Bit = "pv-macaq-2bit"
    case pvMacaq3Bit = "pv-macaq-3bit"
    case pvMacaq4Bit = "pv-macaq-4bit"
    case mlx4Bit = "mlx-4bit"
    case ggufQ4KM = "gguf-q4_k_m"

    public var displayName: String {
        switch self {
        case .pvMacaq2Bit: "PV-MACaQ 2-bit"
        case .pvMacaq3Bit: "PV-MACaQ 3-bit"
        case .pvMacaq4Bit: "PV-MACaQ 4-bit"
        case .mlx4Bit: "MLX 4-bit"
        case .ggufQ4KM: "GGUF Q4_K_M"
        }
    }

    public var bitsPerWeight: Double {
        switch self {
        case .pvMacaq2Bit: 2.35
        case .pvMacaq3Bit: 3.25
        case .pvMacaq4Bit: 4.25
        case .mlx4Bit: 4.50
        case .ggufQ4KM: 4.85
        }
    }

    public var denseBytes: ByteCount {
        let gib: Double = switch self {
        case .pvMacaq2Bit: 2.2
        case .pvMacaq3Bit: 2.2
        case .pvMacaq4Bit: 2.4
        case .mlx4Bit: 2.5
        case .ggufQ4KM: 2.8
        }
        return Self.bytesFromGiB(gib)
    }

    public var routedExpertBytes: ByteCount {
        let gib: Double = switch self {
        case .pvMacaq2Bit: 22.5
        case .pvMacaq3Bit: 31.0
        case .pvMacaq4Bit: 41.5
        case .mlx4Bit: 42.5
        case .ggufQ4KM: 45.7
        }
        return Self.bytesFromGiB(gib)
    }

    public var totalWeightBytes: ByteCount { denseBytes + routedExpertBytes }

    private static func bytesFromGiB(_ gib: Double) -> ByteCount {
        ByteCount(Int64((gib * Double(ExpertArenaPlanner.gib)).rounded()))
    }
}

public struct Qwen3NextTierEstimate: Sendable, Equatable, Codable {
    public let ramGB: Int
    public let variant: Qwen3NextQuantVariant
    public let contextLength: Int
    public let kvCacheBytes: ByteCount
    public let arenaPlan: ExpertArenaPlan
    public let expertCacheCoverage: Double

    public init(
        ramGB: Int,
        variant: Qwen3NextQuantVariant,
        contextLength: Int,
        kvCacheBytes: ByteCount,
        arenaPlan: ExpertArenaPlan,
        expertCacheCoverage: Double
    ) {
        self.ramGB = ramGB
        self.variant = variant
        self.contextLength = contextLength
        self.kvCacheBytes = kvCacheBytes
        self.arenaPlan = arenaPlan
        self.expertCacheCoverage = expertCacheCoverage
    }

    public var mode: ExpertArenaPlan.Mode { arenaPlan.mode }
    public var fitsBudget: Bool { arenaPlan.fitsBudget }
    public var projectedWorkingSetBytes: ByteCount { arenaPlan.projectedFootprintBytes }
    public var workingSetCapBytes: ByteCount { arenaPlan.workingSetCapBytes }
    public var totalWeightBytes: ByteCount { variant.totalWeightBytes }
}

public struct Qwen3CoderXMLParameter: Sendable, Equatable {
    public let name: String
    public let value: String

    public init(name: String, value: String) {
        self.name = name
        self.value = value
    }
}

public struct Qwen3CoderParsedOutput: Sendable, Equatable {
    public let text: String
    public let toolCalls: [ToolCall.Function]
    public let rejectedCount: Int

    public init(text: String, toolCalls: [ToolCall.Function], rejectedCount: Int = 0) {
        self.text = text
        self.toolCalls = toolCalls
        self.rejectedCount = rejectedCount
    }
}

public struct Qwen3NextCoderProfile: ModelProfile, Equatable, Sendable {
    public static let modelType = "qwen3_next"
    public static let totalParametersBillions = 80.0
    public static let activeParametersBillions = 3.0
    public static let numHiddenLayers = 48
    public static let fullAttentionInterval = 4
    public static let gatedDeltaNetLayers = 36
    public static let gatedAttentionLayers = 12
    public static let numRoutedExperts = 512
    public static let numExpertsPerToken = 10
    public static let numSharedExperts = 1
    public static let attentionKVHeads = 2
    public static let attentionHeadDim = 256
    public static let maxContextLength = 262_144
    public static let isThinkingModel = false
    public static let toolParserType = "qwen3_coder"
    public static let toolCallFormat: ToolCallFormat = .xmlFunction
    public static let vendorSamplingDefaults = SamplingDefaults(temperature: 1.0, topP: 0.95, topK: 40)
    public static let supportedMacRAMTiersGB = [24, 36, 64, 128]
    public static let gdnRecurrentStateBytes = ByteCount(48 * 1_048_576)

    public let name = "qwen3-coder-next"

    public init() {}

    public func templateContext(for reasoning: ReasoningPolicy) -> [String: any Sendable] { [:] }

    public var thinkingMarkers: ThinkingMarkers { .none }

    public var defaultMaxTokens: Int { 8192 }

    public var defaultMinP: Float? { nil }

    public var samplingDefaults: SamplingDefaults { Self.vendorSamplingDefaults }

    public static func layerKind(for layerIndex: Int) -> GGUFQwen3NextLayout.LayerKind {
        GGUFQwen3NextLayout.layerKind(for: layerIndex, fullAttentionInterval: fullAttentionInterval)
    }

    public static func layerBreakdown() -> (gdn: Int, fullAttention: Int) {
        var gdn = 0
        var fullAttention = 0
        for layer in 0 ..< numHiddenLayers {
            if layerKind(for: layer) == .linearAttention { gdn += 1 } else { fullAttention += 1 }
        }
        return (gdn, fullAttention)
    }
}

extension Qwen3NextCoderProfile {
    public static func kvAndRecurrentStateBytes(contextLength: Int, bytesPerElement: Int = 2) -> ByteCount {
        let clampedTokens = Swift.max(0, Swift.min(contextLength, maxContextLength))
        let clampedElemBytes = Swift.max(1, bytesPerElement)
        let bytesPerToken = Int64(gatedAttentionLayers * 2 * attentionKVHeads * attentionHeadDim * clampedElemBytes)
        return ByteCount(bytesPerToken * Int64(clampedTokens)) + gdnRecurrentStateBytes
    }

    public static func scratchBytes(forRAMGB ramGB: Int) -> ByteCount {
        let gib: Double = if ramGB <= 24 {
            1.2
        } else if ramGB <= 36 {
            1.4
        } else if ramGB <= 64 {
            1.8
        } else {
            2.5
        }
        return ByteCount(Int64((gib * Double(ExpertArenaPlanner.gib)).rounded()))
    }

    public static func syntheticHost(ramGB: Int) -> ExpertArenaHost {
        let total = ByteCount(Int64(Swift.max(1, ramGB)) * ExpertArenaPlanner.gib)
        let reserve = ExpertArenaPlanner.macOSReserve(for: total)
        let available = total.rawValue > reserve.rawValue ? ByteCount(total.rawValue - reserve.rawValue) : .zero
        let metal = ByteCount(Int64((Double(total.rawValue) * 0.75).rounded(.towardZero)))
        return ExpertArenaHost(totalRAMBytes: total, availableMemoryBytes: available, metalWorkingSetBytes: metal)
    }

    public static func estimateTier(
        ramGB: Int,
        variant: Qwen3NextQuantVariant,
        contextLength: Int = 32_768
    ) -> Qwen3NextTierEstimate {
        let clampedContext = Swift.max(1, Swift.min(contextLength, maxContextLength))
        let kvBytes = kvAndRecurrentStateBytes(contextLength: clampedContext)
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: variant.denseBytes,
            kvCacheBytes: kvBytes,
            scratchOverheadBytes: scratchBytes(forRAMGB: ramGB),
            expertBytesTotal: variant.routedExpertBytes
        )
        let plan = ExpertArenaPlanner.plan(ExpertArenaInput(host: syntheticHost(ramGB: ramGB), workload: workload))
        let expertTotal = variant.routedExpertBytes.rawValue
        let coverage = expertTotal > 0
            ? Swift.min(1.0, Double(plan.arenaBytes.rawValue) / Double(expertTotal))
            : 1.0
        return Qwen3NextTierEstimate(
            ramGB: ramGB,
            variant: variant,
            contextLength: clampedContext,
            kvCacheBytes: kvBytes,
            arenaPlan: plan,
            expertCacheCoverage: coverage
        )
    }

    public static func compareVariants(ramGB: Int, contextLength: Int = 32_768) -> [Qwen3NextTierEstimate] {
        Qwen3NextQuantVariant.allCases.map { estimateTier(ramGB: ramGB, variant: $0, contextLength: contextLength) }
    }

    public static func recommendedVariant(ramGB: Int, contextLength: Int = 32_768) -> Qwen3NextTierEstimate {
        let priority: [Qwen3NextQuantVariant] = [.pvMacaq4Bit, .mlx4Bit, .pvMacaq3Bit, .pvMacaq2Bit, .ggufQ4KM]
        let estimates = priority.map { estimateTier(ramGB: ramGB, variant: $0, contextLength: contextLength) }
        if let bestResident = estimates.first(where: { $0.fitsBudget && $0.mode == .resident }) {
            return bestResident
        }
        let fitting = estimates.filter(\.fitsBudget)
        if let bestStreaming = fitting.max(by: { $0.expertCacheCoverage < $1.expertCacheCoverage }) {
            return bestStreaming
        }
        return estimateTier(ramGB: ramGB, variant: .pvMacaq2Bit, contextLength: contextLength)
    }
}

extension Qwen3NextCoderProfile {
    public static func formatXMLToolCall(name: String, parameters: [Qwen3CoderXMLParameter]) -> String {
        let body = parameters.map { "<parameter=\($0.name)>\n\($0.value)\n</parameter>\n" }.joined()
        return "<tool_call>\n<function=\(name)>\n\(body)</function>\n</tool_call>"
    }

    public static func parseXMLToolCalls(
        from text: String,
        tools: [ToolDefinition] = []
    ) -> Qwen3CoderParsedOutput {
        let specs = tools.isEmpty ? nil : MLXInferenceEngine.toolSpecs(tools)
        let processor = ToolCallProcessor(format: toolCallFormat, tools: specs, toolCallPolicy: ToolCallPolicy())
        let outputs = processor.processChunkOutputs(text) + processor.processEOSOutputs()
        var responseText = ""
        var calls: [ToolCall.Function] = []
        var rejected = 0
        for output in outputs {
            switch output {
            case .response(let chunk): responseText += chunk
            case .toolCall(let call): calls.append(call.function)
            case .rejectedToolCall: rejected += 1
            }
        }
        return Qwen3CoderParsedOutput(text: responseText, toolCalls: calls, rejectedCount: rejected)
    }
}

public enum Qwen3NextFusedRouter {
    public static let numExperts = Qwen3NextCoderProfile.numRoutedExperts
    public static let topK = Qwen3NextCoderProfile.numExpertsPerToken

    public static func supports(_ logits: MLXArray, topK: Int = Self.topK) -> Bool {
        logits.ndim >= 1 && logits.dim(-1) >= topK && FusedMoERouterKernel.supports(logits, k: topK)
    }

    public static func route(
        _ logits: MLXArray,
        topK: Int = Self.topK,
        normTopkProb: Bool = true,
        weightDType: DType? = nil
    ) -> FusedMoERouterOutput {
        FusedMoERouterKernel.route(
            logits,
            k: topK,
            normTopkProb: normTopkProb,
            softmaxBeforeTopK: true,
            weightDType: weightDType
        )
    }

    public static func combineRoutedExperts(expertOutputs: MLXArray, weights: MLXArray) -> MLXArray {
        let weighted = expertOutputs.asType(.float32) * weights.expandedDimensions(axis: -1).asType(.float32)
        return weighted.sum(axis: -2).asType(expertOutputs.dtype)
    }

    public static func combineWithSharedExpert(
        routedOutput: MLXArray,
        sharedGateLogits: MLXArray,
        sharedOutput: MLXArray
    ) -> MLXArray {
        let alignedGate = sharedGateLogits.ndim + 1 == sharedOutput.ndim
            ? sharedGateLogits.expandedDimensions(axis: -1)
            : sharedGateLogits
        let gate = MLX.sigmoid(alignedGate.asType(.float32))
        let combined = routedOutput.asType(.float32) + gate * sharedOutput.asType(.float32)
        return combined.asType(routedOutput.dtype)
    }

    public static func combineWithSharedExpert(
        input x: MLXArray,
        routedOutput: MLXArray,
        sharedGateWeight: MLXArray,
        sharedOutput: MLXArray
    ) -> MLXArray {
        let gateLogits = MLX.matmul(x.asType(.float32), sharedGateWeight.asType(.float32).transposed())
        return combineWithSharedExpert(routedOutput: routedOutput, sharedGateLogits: gateLogits, sharedOutput: sharedOutput)
    }
}

extension Qwen3NextFusedRouter {
    public static func referenceRoute(
        _ logits: MLXArray,
        topK: Int = Self.topK,
        normTopkProb: Bool = true,
        weightDType: DType? = nil
    ) -> FusedMoERouterOutput {
        let experts = logits.ndim > 0 ? logits.dim(-1) : 0
        let clampedK = Swift.min(Swift.max(0, topK), experts)
        let leading = Array(logits.shape.dropLast())
        let outShape = leading + [clampedK]
        let outType = weightDType ?? (FusedMoERouterKernel.dtypes.contains(logits.dtype) ? logits.dtype : .float32)
        guard experts > 0, clampedK > 0, logits.size > 0 else {
            return FusedMoERouterOutput(
                indices: MLXArray.zeros(outShape, type: Int32.self),
                weights: MLXArray.zeros(outShape, dtype: outType))
        }
        let rows = logits.size / experts
        let flat = contiguous(logits.asType(.float32)).reshaped([-1])
        eval(flat)
        let raw = flat.asArray(Float.self)
        var outIndices = [Int32](repeating: 0, count: rows * clampedK)
        var outWeights = [Float](repeating: 0, count: rows * clampedK)
        for row in 0 ..< rows {
            let (rowIdx, rowW) = scalarRouteRow(
                raw: raw, base: row * experts, experts: experts, topK: clampedK, normTopkProb: normTopkProb)
            let outBase = row * clampedK
            for slot in 0 ..< clampedK {
                outIndices[outBase + slot] = rowIdx[slot]
                outWeights[outBase + slot] = rowW[slot]
            }
        }
        return FusedMoERouterOutput(
            indices: MLXArray(outIndices, outShape),
            weights: MLXArray(outWeights, outShape).asType(outType))
    }

    public static func referenceCombineWithSharedExpert(
        routedOutput: MLXArray,
        sharedGateLogits: MLXArray,
        sharedOutput: MLXArray
    ) -> MLXArray {
        guard routedOutput.ndim >= 1, routedOutput.size > 0 else { return routedOutput }
        let hidden = routedOutput.dim(-1)
        guard hidden > 0 else { return routedOutput }
        let rows = routedOutput.size / hidden
        let rFlat = contiguous(routedOutput.asType(.float32)).reshaped([-1])
        let sFlat = contiguous(sharedOutput.asType(.float32)).reshaped([-1])
        let gFlat = contiguous(sharedGateLogits.asType(.float32)).reshaped([-1])
        eval(rFlat, sFlat, gFlat)
        let (rArr, sArr, gArr) = (rFlat.asArray(Float.self), sFlat.asArray(Float.self), gFlat.asArray(Float.self))
        let perElemGate = gArr.count == rArr.count
        var out = [Float](repeating: 0, count: rArr.count)
        for row in 0 ..< rows {
            let base = row * hidden
            for h in 0 ..< hidden {
                let gateVal = Double(gArr[perElemGate ? (base + h) : row])
                let sig = 1.0 / (1.0 + Foundation::exp(-gateVal))
                out[base + h] = Float(Double(rArr[base + h]) + sig * Double(sArr[base + h]))
            }
        }
        return MLXArray(out, routedOutput.shape).asType(routedOutput.dtype)
    }

    private static func scalarRouteRow(
        raw: [Float], base: Int, experts: Int, topK: Int, normTopkProb: Bool
    ) -> (indices: [Int32], weights: [Float]) {
        var clean = [Float](repeating: -Float.infinity, count: experts)
        var rowMax = -Float.infinity
        for col in 0 ..< experts {
            let v = raw[base + col]
            let c = v.isNaN ? -Float.infinity : v
            clean[col] = c
            if c > rowMax { rowMax = c }
        }
        let probs = scalarRowSoftmax(clean, rowMax: rowMax)
        var used = [Bool](repeating: false, count: experts)
        var indices = [Int32](repeating: 0, count: topK)
        var picked = [Double](repeating: 0, count: topK)
        for slot in 0 ..< topK {
            var bestVal = -Float.infinity
            var bestCol = experts
            for col in 0 ..< experts where !used[col] {
                if clean[col] > bestVal || (clean[col] == bestVal && col < bestCol) {
                    (bestVal, bestCol) = (clean[col], col)
                }
            }
            used[bestCol] = true
            indices[slot] = Int32(bestCol)
            picked[slot] = probs[bestCol]
        }
        if normTopkProb {
            let sumPicked = picked.reduce(0.0, +)
            picked = sumPicked > 0 ? picked.map { $0 / sumPicked } : [Double](repeating: 0, count: topK)
        }
        return (indices, picked.map(Float.init))
    }

    private static func scalarRowSoftmax(_ clean: [Float], rowMax: Float) -> [Double] {
        let count = clean.count
        if rowMax == .infinity {
            let infCount = Double(clean.reduce(0) { $0 + ($1 == .infinity ? 1 : 0) })
            return clean.map { $0 == .infinity ? (1.0 / infCount) : 0.0 }
        }
        guard rowMax > -.infinity else {
            return [Double](repeating: 1.0 / Double(count), count: count)
        }
        var exps = [Double](repeating: 0, count: count)
        var sumExp = 0.0
        for idx in 0 ..< count {
            let e = Foundation::exp(Double(clean[idx]) - Double(rowMax))
            exps[idx] = e
            sumExp += e
        }
        guard sumExp > 0 else { return [Double](repeating: 1.0 / Double(count), count: count) }
        return exps.map { $0 / sumExp }
    }
}
