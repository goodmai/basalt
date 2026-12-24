import BasaltCore
import Foundation
import MLX
import MLXNN

public struct BehaveFLLoRAGradient {
    public let gradA: MLXArray
    public let gradB: MLXArray

    public init(gradA: MLXArray, gradB: MLXArray) {
        self.gradA = gradA
        self.gradB = gradB
    }
}

public struct BehaveFLLoRAUpdate {
    public let peerID: String
    public let sampleCount: Int
    public let loraA: MLXArray
    public let loraB: MLXArray

    public init(peerID: String, sampleCount: Int, loraA: MLXArray, loraB: MLXArray) {
        self.peerID = peerID
        self.sampleCount = sampleCount
        self.loraA = loraA
        self.loraB = loraB
    }
}

public struct BehaveFLLoRAAggregationResult {
    public let aggregateA: MLXArray
    public let aggregateB: MLXArray
    public let acceptedPeerIDs: [String]
    public let quarantinedPeerIDs: [String]
    public let verdicts: [BehaveFLClientVerdict]
    public let totalAcceptedSamples: Int
}

public enum BehaveFLMLX {
    private struct LoRAShape {
        let inDim: Int
        let outDim: Int
        let rank: Int
    }

    public static func rankRProxyDot(
        gradient: BehaveFLLoRAGradient,
        loraA: MLXArray,
        loraB: MLXArray
    ) throws(BasaltError) -> Double {
        let gA = gradient.gradA.asType(.float32)
        let gB = gradient.gradB.asType(.float32)
        let a = loraA.asType(.float32)
        let b = loraB.asType(.float32)
        try validateGradientAndFactors(gA: gA, gB: gB, a: a, b: b, peerID: "proxy")
        let left = matmul(gA.T, a)
        let right = matmul(gB, b.T)
        let dotTensor = sum(left * right)
        eval(dotTensor)
        let dot = Double(dotTensor.item(Float.self))
        guard dot.isFinite else { throw .nonFiniteLogits }
        return dot
    }

    public static func screenAndAggregateLoRA(
        gradient: BehaveFLLoRAGradient,
        updates: [BehaveFLLoRAUpdate],
        config: BehaveFLConfig = BehaveFLConfig(),
        expectedRank: Int
    ) throws(BasaltError) -> BehaveFLLoRAAggregationResult {
        try config.validate()
        let gA = gradient.gradA.asType(.float32)
        let gB = gradient.gradB.asType(.float32)
        guard expectedRank > 0, gA.ndim == 2, gB.ndim == 2, gA.dim(1) == gB.dim(0), gA.dim(0) > 0, gB.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "behavefl-mlx: invalid gradient factor shapes or rank")
        }
        try ensureFinite(gA, label: "behavefl-mlx gradA")
        try ensureFinite(gB, label: "behavefl-mlx gradB")
        let inDim = gA.dim(0)
        let outDim = gB.dim(1)
        try validateUpdateHeaders(updates, inDim: inDim, outDim: outDim, rank: expectedRank)
        var accepted: [BehaveFLLoRAUpdate] = []
        var quarantinedIDs: [String] = []
        var verdicts: [BehaveFLClientVerdict] = []
        var totalSamples = 0
        for update in updates {
            let verdict = screenLoRAUpdate(gA: gA, gB: gB, update: update, config: config)
            verdicts.append(verdict)
            if verdict.accepted {
                let (nextTotal, overflow) = totalSamples.addingReportingOverflow(update.sampleCount)
                guard !overflow else {
                    throw .invalidRequestStructure(details: "behavefl-mlx: accepted sampleCount overflow")
                }
                totalSamples = nextTotal
                accepted.append(update)
            } else {
                quarantinedIDs.append(update.peerID)
            }
        }
        return aggregateAcceptedLoRA(accepted: accepted, totalSamples: totalSamples, shape: LoRAShape(inDim: inDim, outDim: outDim, rank: expectedRank), quarantinedIDs: quarantinedIDs, verdicts: verdicts)
    }

    private static func aggregateAcceptedLoRA(
        accepted: [BehaveFLLoRAUpdate],
        totalSamples: Int,
        shape: LoRAShape,
        quarantinedIDs: [String],
        verdicts: [BehaveFLClientVerdict]
    ) -> BehaveFLLoRAAggregationResult {
        guard !accepted.isEmpty, totalSamples > 0 else {
            return BehaveFLLoRAAggregationResult(
                aggregateA: MLXArray.zeros([shape.inDim, shape.rank], dtype: .float32),
                aggregateB: MLXArray.zeros([shape.rank, shape.outDim], dtype: .float32),
                acceptedPeerIDs: [],
                quarantinedPeerIDs: quarantinedIDs,
                verdicts: verdicts,
                totalAcceptedSamples: 0
            )
        }
        var aggA = MLXArray.zeros([shape.inDim, shape.rank], dtype: .float32)
        var aggB = MLXArray.zeros([shape.rank, shape.outDim], dtype: .float32)
        let denom = Double(totalSamples)
        for update in accepted {
            let w = Float(Double(update.sampleCount) / denom)
            aggA = aggA + update.loraA.asType(.float32) * w
            aggB = aggB + update.loraB.asType(.float32) * w
        }
        eval(aggA, aggB)
        return BehaveFLLoRAAggregationResult(
            aggregateA: stopGradient(aggA),
            aggregateB: stopGradient(aggB),
            acceptedPeerIDs: accepted.map(\.peerID),
            quarantinedPeerIDs: quarantinedIDs,
            verdicts: verdicts,
            totalAcceptedSamples: totalSamples
        )
    }

    private static func validateUpdateHeaders(
        _ updates: [BehaveFLLoRAUpdate],
        inDim: Int,
        outDim: Int,
        rank: Int
    ) throws(BasaltError) {
        var seen = Set<String>()
        seen.reserveCapacity(updates.count)
        for update in updates {
            let trimmed = update.peerID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seen.insert(trimmed).inserted else {
                throw .invalidRequestStructure(details: "behavefl-mlx: empty or duplicate peerID '\(trimmed)'")
            }
            guard update.sampleCount > 0 else {
                throw .invalidRequestStructure(details: "behavefl-mlx: peer '\(update.peerID)' sampleCount must be positive")
            }
            guard update.loraA.ndim == 2, update.loraB.ndim == 2,
                  update.loraA.dim(0) == inDim, update.loraA.dim(1) == rank,
                  update.loraB.dim(0) == rank, update.loraB.dim(1) == outDim else {
                throw .invalidRequestStructure(details: "behavefl-mlx: peer '\(update.peerID)' factor shape mismatch")
            }
        }
    }

    private static func validateGradientAndFactors(
        gA: MLXArray,
        gB: MLXArray,
        a: MLXArray,
        b: MLXArray,
        peerID: String
    ) throws(BasaltError) {
        guard gA.ndim == 2, gB.ndim == 2, a.ndim == 2, b.ndim == 2,
              gA.dim(0) == a.dim(0), gA.dim(1) == gB.dim(0),
              gB.dim(1) == b.dim(1), a.dim(1) == b.dim(0) else {
            throw .invalidRequestStructure(details: "behavefl-mlx: shape mismatch for '\(peerID)'")
        }
        try ensureFinite(gA, label: "behavefl-mlx gradA")
        try ensureFinite(gB, label: "behavefl-mlx gradB")
        try ensureFinite(a, label: "behavefl-mlx loraA")
        try ensureFinite(b, label: "behavefl-mlx loraB")
    }

    private static func screenLoRAUpdate(
        gA: MLXArray,
        gB: MLXArray,
        update: BehaveFLLoRAUpdate,
        config: BehaveFLConfig
    ) -> BehaveFLClientVerdict {
        let a = update.loraA.asType(.float32)
        let b = update.loraB.asType(.float32)
        let allFinite = MLX.all(MLX.isFinite(a)) .&& MLX.all(MLX.isFinite(b))
        let normSqTensor = sum(matmul(a.T, a) * matmul(b, b.T))
        let dotTensor = sum(matmul(gA.T, a) * matmul(gB, b.T))
        eval(allFinite, normSqTensor, dotTensor)
        guard allFinite.item(Bool.self) else {
            return BehaveFLClientVerdict(peerID: update.peerID, accepted: false, proxyDot: nil, l2Norm: nil, quarantineReason: .nonFiniteValue)
        }
        let normSq = Double(normSqTensor.item(Float.self))
        let dot = Double(dotTensor.item(Float.self))
        guard normSq.isFinite, dot.isFinite else {
            return BehaveFLClientVerdict(peerID: update.peerID, accepted: false, proxyDot: nil, l2Norm: nil, quarantineReason: .nonFiniteValue)
        }
        let norm = max(0.0, normSq).squareRoot()
        if norm > config.maxL2Norm {
            return BehaveFLClientVerdict(peerID: update.peerID, accepted: false, proxyDot: dot, l2Norm: norm, quarantineReason: .normExceeded)
        }
        if dot > config.maxProxyDot {
            return BehaveFLClientVerdict(peerID: update.peerID, accepted: false, proxyDot: dot, l2Norm: norm, quarantineReason: .adverseDirectionalProxy)
        }
        return BehaveFLClientVerdict(peerID: update.peerID, accepted: true, proxyDot: dot, l2Norm: norm, quarantineReason: nil)
    }
}

public final class WrenVADModule: Module {
    public let config: WrenVADConfig
    @ModuleInfo(key: "dw_conv1") public var dwConv1: Conv1d
    @ModuleInfo(key: "pw_proj1") public var pwProj1: Linear
    @ModuleInfo(key: "dw_conv2") public var dwConv2: Conv1d
    @ModuleInfo(key: "pw_proj2") public var pwProj2: Linear
    @ModuleInfo(key: "ffn_up") public var ffnUp: Linear
    @ModuleInfo(key: "ffn_down") public var ffnDown: Linear
    @ModuleInfo(key: "head") public var head: Linear

    public init(config: WrenVADConfig = WrenVADConfig()) throws(BasaltError) {
        try config.validate()
        self.config = config
        self._dwConv1.wrappedValue = Conv1d(
            inputChannels: config.numBands,
            outputChannels: config.numBands,
            kernelSize: config.kernelSize,
            groups: config.numBands,
            bias: true
        )
        self._pwProj1.wrappedValue = Linear(config.numBands, config.hiddenDim, bias: true)
        self._dwConv2.wrappedValue = Conv1d(
            inputChannels: config.hiddenDim,
            outputChannels: config.hiddenDim,
            kernelSize: config.kernelSize,
            groups: config.hiddenDim,
            bias: true
        )
        self._pwProj2.wrappedValue = Linear(config.hiddenDim, config.hiddenDim, bias: true)
        self._ffnUp.wrappedValue = Linear(config.hiddenDim, config.ffnDim, bias: true)
        self._ffnDown.wrappedValue = Linear(config.ffnDim, config.hiddenDim, bias: true)
        self._head.wrappedValue = Linear(config.hiddenDim, 1, bias: true)
        super.init()
    }

    public var parameterCount: Int {
        var total = 0
        for (_, array) in parameters().flattened() {
            total += array.size
        }
        return total
    }

    public func loadWeights(_ weights: WrenVADWeights, dtype: DType = .float32) throws(BasaltError) {
        try weights.validate(for: config)
        let k = config.kernelSize
        let flat: [String: MLXArray] = [
            "dw_conv1.weight": stopGradient(MLXArray(weights.block1.dwConv.weight, [config.numBands, k, 1]).asType(dtype)),
            "dw_conv1.bias": stopGradient(MLXArray(weights.block1.dwConv.bias, [config.numBands]).asType(dtype)),
            "pw_proj1.weight": stopGradient(MLXArray(weights.block1.pwProj.weight, [config.hiddenDim, config.numBands]).asType(dtype)),
            "pw_proj1.bias": stopGradient(MLXArray(weights.block1.pwProj.bias, [config.hiddenDim]).asType(dtype)),
            "dw_conv2.weight": stopGradient(MLXArray(weights.block2.dwConv.weight, [config.hiddenDim, k, 1]).asType(dtype)),
            "dw_conv2.bias": stopGradient(MLXArray(weights.block2.dwConv.bias, [config.hiddenDim]).asType(dtype)),
            "pw_proj2.weight": stopGradient(MLXArray(weights.block2.pwProj.weight, [config.hiddenDim, config.hiddenDim]).asType(dtype)),
            "pw_proj2.bias": stopGradient(MLXArray(weights.block2.pwProj.bias, [config.hiddenDim]).asType(dtype)),
            "ffn_up.weight": stopGradient(MLXArray(weights.ffnUp.weight, [config.ffnDim, config.hiddenDim]).asType(dtype)),
            "ffn_up.bias": stopGradient(MLXArray(weights.ffnUp.bias, [config.ffnDim]).asType(dtype)),
            "ffn_down.weight": stopGradient(MLXArray(weights.ffnDown.weight, [config.hiddenDim, config.ffnDim]).asType(dtype)),
            "ffn_down.bias": stopGradient(MLXArray(weights.ffnDown.bias, [config.hiddenDim]).asType(dtype)),
            "head.weight": stopGradient(MLXArray(weights.head.weight, [1, config.hiddenDim]).asType(dtype)),
            "head.bias": stopGradient(MLXArray(weights.head.bias, [1]).asType(dtype)),
        ]
        update(parameters: ModuleParameters.unflattened(flat))
        invalidateCompiledTraces()
    }

    public func exportWeights() throws(BasaltError) -> WrenVADWeights {
        guard let c1b = dwConv1.bias, let p1b = pwProj1.bias,
              let c2b = dwConv2.bias, let p2b = pwProj2.bias,
              let uB = ffnUp.bias, let dB = ffnDown.bias, let hB = head.bias else {
            throw .invalidRequestStructure(details: "wren-vad: missing layer bias parameter")
        }
        let tensors = [
            dwConv1.weight.asType(.float32), c1b.asType(.float32),
            pwProj1.weight.asType(.float32), p1b.asType(.float32),
            dwConv2.weight.asType(.float32), c2b.asType(.float32),
            pwProj2.weight.asType(.float32), p2b.asType(.float32),
            ffnUp.weight.asType(.float32), uB.asType(.float32),
            ffnDown.weight.asType(.float32), dB.asType(.float32),
            head.weight.asType(.float32), hB.asType(.float32),
        ]
        eval(tensors)
        return WrenVADWeights(
            block1: WrenConvBlockWeights(
                dwConv: WrenLinearWeights(weight: tensors[0].asArray(Float.self), bias: tensors[1].asArray(Float.self)),
                pwProj: WrenLinearWeights(weight: tensors[2].asArray(Float.self), bias: tensors[3].asArray(Float.self))
            ),
            block2: WrenConvBlockWeights(
                dwConv: WrenLinearWeights(weight: tensors[4].asArray(Float.self), bias: tensors[5].asArray(Float.self)),
                pwProj: WrenLinearWeights(weight: tensors[6].asArray(Float.self), bias: tensors[7].asArray(Float.self))
            ),
            ffnUp: WrenLinearWeights(weight: tensors[8].asArray(Float.self), bias: tensors[9].asArray(Float.self)),
            ffnDown: WrenLinearWeights(weight: tensors[10].asArray(Float.self), bias: tensors[11].asArray(Float.self)),
            head: WrenLinearWeights(weight: tensors[12].asArray(Float.self), bias: tensors[13].asArray(Float.self))
        )
    }

    public func predict(_ features: MLXArray) throws(BasaltError) -> MLXArray {
        guard features.ndim == 2 || features.ndim == 3, features.size > 0, features.dim(-1) == config.numBands else {
            throw .invalidRequestStructure(details: "wren-vad: expected features [T, \(config.numBands)] or [B, T, \(config.numBands)]")
        }
        let x32 = features.asType(.float32)
        try ensureFinite(x32, label: "wren-vad features")
        let batched = x32.ndim == 2 ? x32.expandedDimensions(axis: 0) : x32
        let probs = callAsFunction(batched)
        return x32.ndim == 2 ? probs.squeezed(axis: 0) : probs
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let c1 = causalDepthwiseConv(x.asType(.float32), layer: dwConv1)
        let h1 = MLXNN.silu(linearFP32(c1, layer: pwProj1))
        let c2 = causalDepthwiseConv(h1, layer: dwConv2)
        let h2 = MLXNN.silu(linearFP32(c2, layer: pwProj2))
        let ffn = linearFP32(MLXNN.silu(linearFP32(h2, layer: ffnUp)), layer: ffnDown)
        let logits = linearFP32(h2 + ffn, layer: head)
        return MLX.sigmoid(logits).squeezed(axis: -1)
    }

    private func causalDepthwiseConv(_ x: MLXArray, layer: Conv1d) -> MLXArray {
        let padLeft = max(0, config.kernelSize - 1)
        let input = padLeft > 0
            ? padded(x, widths: [IntOrPair((0, 0)), IntOrPair((padLeft, 0)), IntOrPair((0, 0))])
            : x
        var y = MLX.conv1d(input, layer.weight.asType(.float32), stride: 1, padding: 0, dilation: 1, groups: layer.groups)
        if let bias = layer.bias {
            y = y + bias.asType(.float32)
        }
        return y
    }

    private func linearFP32(_ x: MLXArray, layer: Linear) -> MLXArray {
        var y = matmul(x, layer.weight.asType(.float32).T)
        if let bias = layer.bias {
            y = y + bias.asType(.float32)
        }
        return y
    }
}

private func ensureFinite(_ tensor: MLXArray, label: String) throws(BasaltError) {
    let finite = MLX.all(MLX.isFinite(tensor))
    eval(finite)
    guard finite.item(Bool.self) else {
        throw .invalidRequestStructure(details: "\(label) contains non-finite values")
    }
}
