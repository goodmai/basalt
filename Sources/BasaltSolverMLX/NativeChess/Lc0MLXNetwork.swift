import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN

public struct MaiaSamplingConfig: Sendable, Equatable {
    public let temperature: Float
    public let eloTag: Int?
    public let seed: UInt64?

    public static let greedy = MaiaSamplingConfig(temperature: 0, eloTag: nil, seed: nil)

    public init(temperature: Float = 0, eloTag: Int? = nil, seed: UInt64? = nil) {
        self.temperature = temperature
        self.eloTag = eloTag
        self.seed = seed
    }
}

struct Lc0FoldedConv {
    let kernelSize: Int, outChannels: Int, inChannels: Int
    let weightsNCHW: [Float], biases: [Float]
    let weightOHWI: MLXArray, bias: MLXArray

    init(block: Lc0ConvBlockWeights, inChannels: Int, kernelSize: Int) throws(NativeChessModelError) {
        let folded = try block.foldedConv2d(inChannels: inChannels, kernelSize: kernelSize)
        (self.kernelSize, self.outChannels, self.inChannels) = (kernelSize, folded.outChannels, inChannels)
        (self.weightsNCHW, self.biases) = (folded.weightsNCHW, folded.biases)
        self.weightOHWI = MLXArray(folded.weightsNCHW).reshaped(folded.outChannels, inChannels, kernelSize, kernelSize).transposed(0, 2, 3, 1)
        self.bias = MLXArray(folded.biases)
    }
}

struct Lc0FoldedSE {
    let channels: Int, seK: Int
    let w1: [Float], b1: [Float], w2: [Float], b2: [Float]
    let w1T: MLXArray, b1Arr: MLXArray, w2T: MLXArray, b2Arr: MLXArray

    init(se: Lc0SEUnitWeights, channels: Int) throws(NativeChessModelError) {
        let seK = se.b1.count
        guard seK > 0, se.w1.count == seK * channels, se.w2.count == 2 * channels * seK, se.b2.count == 2 * channels else {
            throw .invalidTensor("Invalid SE unit dimensions for \(channels) channels")
        }
        (self.channels, self.seK) = (channels, seK)
        (self.w1, self.b1, self.w2, self.b2) = (se.w1, se.b1, se.w2, se.b2)
        self.w1T = MLXArray(se.w1).reshaped(seK, channels).transposed(); self.b1Arr = MLXArray(se.b1)
        self.w2T = MLXArray(se.w2).reshaped(2 * channels, seK).transposed(); self.b2Arr = MLXArray(se.b2)
    }
}

struct Lc0FoldedResidual {
    let conv1: Lc0FoldedConv, conv2: Lc0FoldedConv, se: Lc0FoldedSE?
}

struct Lc0EncoderArrays {
    let raw: Lc0AttentionEncoderLayer, dModel: Int, ffnDim: Int
    let qWT: MLXArray, qB: MLXArray, kWT: MLXArray, kB: MLXArray
    let vWT: MLXArray, vB: MLXArray, denseWT: MLXArray, denseB: MLXArray
    let ln1G: MLXArray, ln1B: MLXArray, ln2G: MLXArray, ln2B: MLXArray
    let ffn1WT: MLXArray, ffn1B: MLXArray, ffn2WT: MLXArray, ffn2B: MLXArray

    init(layer: Lc0AttentionEncoderLayer, dModel: Int) throws(NativeChessModelError) {
        guard !layer.ffn1B.isEmpty, layer.qW.count == dModel * dModel else {
            throw .invalidTensor("Invalid Lc0 encoder layer dimensions for dModel=\(dModel)")
        }
        (self.raw, self.dModel, self.ffnDim) = (layer, dModel, layer.ffn1B.count)
        self.qWT = MLXArray(layer.qW).reshaped(dModel, dModel).transposed(); self.qB = MLXArray(layer.qB)
        self.kWT = MLXArray(layer.kW).reshaped(dModel, dModel).transposed(); self.kB = MLXArray(layer.kB)
        self.vWT = MLXArray(layer.vW).reshaped(dModel, dModel).transposed(); self.vB = MLXArray(layer.vB)
        self.denseWT = MLXArray(layer.denseW).reshaped(dModel, dModel).transposed(); self.denseB = MLXArray(layer.denseB)
        (self.ln1G, self.ln1B) = (MLXArray(layer.ln1Gamma), MLXArray(layer.ln1Beta))
        (self.ln2G, self.ln2B) = (MLXArray(layer.ln2Gamma), MLXArray(layer.ln2Beta))
        self.ffn1WT = MLXArray(layer.ffn1W).reshaped(layer.ffn1B.count, dModel).transposed(); self.ffn1B = MLXArray(layer.ffn1B)
        self.ffn2WT = MLXArray(layer.ffn2W).reshaped(dModel, layer.ffn1B.count).transposed(); self.ffn2B = MLXArray(layer.ffn2B)
    }
}

public final class Lc0MLXNetwork {
    public let decoded: Lc0DecodedWeights
    public let family: NativeChessModelFamily

    let inputConv: Lc0FoldedConv?
    let residualBlocks: [Lc0FoldedResidual]
    let policy1Conv: Lc0FoldedConv?
    let policyConv: Lc0FoldedConv?
    let valueConv: Lc0FoldedConv?

    let ipEmbWT: MLXArray?, ipEmbB: MLXArray?
    let encoderBlocks: [Lc0EncoderArrays]
    let ipPolWT: MLXArray?, ipPolB: MLXArray?
    let ipPolQWT: MLXArray?, ipPolQB: MLXArray?, ipPolKWT: MLXArray?, ipPolKB: MLXArray?, ipPolPromWT: MLXArray?
    let ipValWT: MLXArray?, ipValB: MLXArray?
    let ip1ValWT: MLXArray, ip1ValB: MLXArray
    let ip2ValWT: MLXArray, ip2ValB: MLXArray

    public convenience init(url: URL, family: NativeChessModelFamily? = nil) throws {
        let decoded = try Lc0ProtobufDecoder.decode(from: url)
        let inferred: NativeChessModelFamily = family
            ?? (url.lastPathComponent.lowercased().contains("maia") ? .maia : .lc0Protobuf)
        try self.init(weights: decoded, family: inferred)
    }

    public init(weights: Lc0DecodedWeights, family: NativeChessModelFamily = .lc0Protobuf) throws {
        self.decoded = weights
        self.family = family
        let c = weights.residualChannels
        self.inputConv = try weights.input.map { try Lc0FoldedConv(block: $0, inChannels: weights.inputChannels, kernelSize: 3) }
        self.residualBlocks = try weights.residual.map { res in
            let c1 = try Lc0FoldedConv(block: res.conv1, inChannels: c, kernelSize: 3)
            let c2 = try Lc0FoldedConv(block: res.conv2, inChannels: c, kernelSize: 3)
            let se = try res.se.map { try Lc0FoldedSE(se: $0, channels: c) }
            return Lc0FoldedResidual(conv1: c1, conv2: c2, se: se)
        }
        self.policy1Conv = try weights.policy1.map { try Lc0FoldedConv(block: $0, inChannels: c, kernelSize: 3) }
        let polK = (weights.policy1 != nil || (weights.ipPolW.isEmpty && (weights.policy?.weights.count ?? 0) % (max(1, c) * 9) == 0)) ? 3 : 1
        self.policyConv = try weights.policy.map { try Lc0FoldedConv(block: $0, inChannels: c, kernelSize: polK) }
        self.valueConv = try weights.value.map { try Lc0FoldedConv(block: $0, inChannels: c, kernelSize: 1) }

        self.ipEmbWT = Self.optMat(weights.ipEmbW, out: c, inDim: weights.inputChannels)
        self.ipEmbB = Self.optVec(weights.ipEmbB)
        self.encoderBlocks = try weights.encoder.map { try Lc0EncoderArrays(layer: $0, dModel: c) }
        self.ipPolWT = Self.optMat(weights.ipPolW, out: Lc0BoardEncoder.policyMoveCount, inDim: max(1, weights.policyChannels) * 64)
        self.ipPolB = Self.optVec(weights.ipPolB)
        let polDim = max(1, weights.policyChannels)
        self.ipPolQWT = Self.optMat(weights.ipPolQW, out: polDim, inDim: c)
        self.ipPolQB = Self.optVec(weights.ipPolQB)
        self.ipPolKWT = Self.optMat(weights.ipPolKW, out: polDim, inDim: c)
        self.ipPolKB = Self.optVec(weights.ipPolKB)
        self.ipPolPromWT = Self.optMat(weights.ipPolPromW, out: 4, inDim: polDim)
        self.ipValWT = Self.optMat(weights.ipValW, out: max(1, weights.valueChannels), inDim: c)
        self.ipValB = Self.optVec(weights.ipValB)
        guard weights.ip1Hidden > 0, weights.valueOut > 0 else {
            throw NativeChessModelError.invalidTensor("Missing Lc0 value head dimensions")
        }
        let valIn = max(1, weights.valueChannels) * 64
        guard weights.ip1ValW.count == weights.ip1Hidden * valIn, weights.ip2ValW.count == weights.valueOut * weights.ip1Hidden else {
            throw NativeChessModelError.invalidTensor("Invalid Lc0 value head tensor lengths")
        }
        self.ip1ValWT = MLXArray(weights.ip1ValW).reshaped(weights.ip1Hidden, valIn).transposed()
        self.ip1ValB = MLXArray(weights.ip1ValB)
        self.ip2ValWT = MLXArray(weights.ip2ValW).reshaped(weights.valueOut, weights.ip1Hidden).transposed()
        self.ip2ValB = MLXArray(weights.ip2ValB)
    }

    private static func optMat(_ flat: [Float], out: Int, inDim: Int) -> MLXArray? {
        flat.isEmpty ? nil : MLXArray(flat).reshaped(out, inDim).transposed()
    }

    private static func optVec(_ flat: [Float]) -> MLXArray? {
        flat.isEmpty ? nil : MLXArray(flat)
    }

    public func evaluate(
        position: Chess,
        history: [Chess] = [],
        sampling: MaiaSamplingConfig = .greedy
    ) throws -> NativeChessEvaluation {
        let results = try evaluateBatch(positions: [position], histories: [history], sampling: sampling)
        guard let first = results.first else { throw NativeChessModelError.noLegalMoves }
        return first
    }

    public func evaluateBatch(
        positions: [Chess],
        histories: [[Chess]] = [],
        sampling: MaiaSamplingConfig = .greedy
    ) throws -> [NativeChessEvaluation] {
        guard !positions.isEmpty else { return [] }
        let b = positions.count
        var flatPlanes = [Float]()
        flatPlanes.reserveCapacity(b * Lc0BoardEncoder.planeCount * 64)
        for idx in 0 ..< b {
            let hist = idx < histories.count ? histories[idx] : []
            flatPlanes.append(contentsOf: Lc0BoardEncoder.encodePlanesCHW(position: positions[idx], recentHistoryFirst: hist))
        }
        let xNHWC = MLXArray(flatPlanes).reshaped(b, Lc0BoardEncoder.planeCount, 8, 8).transposed(0, 2, 3, 1)
        let (policyOut, promOut, valueOut) = try forwardMLX(xNHWC: xNHWC, batchSize: b)
        if let promOut { eval(policyOut, promOut, valueOut) } else { eval(policyOut, valueOut) }
        let polArr = policyOut.asArray(Float.self)
        let promArr = promOut?.asArray(Float.self) ?? []
        let valArr = valueOut.asArray(Float.self)
        return try buildEvaluations(positions: positions, polArr: polArr, promArr: promArr, valArr: valArr, sampling: sampling)
    }
}

extension Lc0MLXNetwork {
    private func forwardMLX(xNHWC: MLXArray, batchSize b: Int) throws(NativeChessModelError) -> (MLXArray, MLXArray?, MLXArray) {
        let act = decoded.format.defaultActivation
        let trunk: MLXArray
        if decoded.isAttentionNet {
            trunk = try forwardAttentionTrunk(xNHWC: xNHWC, batchSize: b, activation: act)
            let (pol64, prom) = try forwardAttentionPolicy(trunk: trunk, batchSize: b)
            let val = try forwardAttentionValue(trunk: trunk, batchSize: b, activation: act)
            return (pol64, prom, val)
        }
        guard let inputConv else { throw .invalidTensor("Missing input ConvBlock in residual Lc0 network") }
        var h = applyActivation(MLX.conv2d(xNHWC, inputConv.weightOHWI, padding: IntOrPair(1)) + inputConv.bias, act)
        for block in residualBlocks {
            h = forwardResidualBlock(h, block: block, batchSize: b, activation: act)
        }
        let pol = forwardResidualPolicy(h, batchSize: b, activation: act)
        let val = try forwardResidualValue(h, batchSize: b, activation: act)
        return (pol, nil, val)
    }

    private func forwardResidualBlock(_ x: MLXArray, block: Lc0FoldedResidual, batchSize b: Int, activation: Lc0Activation) -> MLXArray {
        var r = applyActivation(MLX.conv2d(x, block.conv1.weightOHWI, padding: IntOrPair(1)) + block.conv1.bias, activation)
        r = MLX.conv2d(r, block.conv2.weightOHWI, padding: IntOrPair(1)) + block.conv2.bias
        if let se = block.se {
            let pooled = MLX.mean(r, axes: [1, 2])
            let h = applyActivation(MLX.matmul(pooled, se.w1T) + se.b1Arr, activation)
            let out = MLX.matmul(h, se.w2T) + se.b2Arr
            let c = se.channels
            let scale = MLX.sigmoid(out[0..., 0 ..< c]).reshaped(b, 1, 1, c)
            let shift = out[0..., c ..< (2 * c)].reshaped(b, 1, 1, c)
            r = r * scale + shift
        }
        return applyActivation(x + r, activation)
    }

    private func forwardResidualPolicy(_ h: MLXArray, batchSize b: Int, activation: Lc0Activation) -> MLXArray {
        var p = h
        if let p1 = policy1Conv {
            p = applyActivation(MLX.conv2d(p, p1.weightOHWI, padding: IntOrPair(1)) + p1.bias, activation)
        }
        if let pConv = policyConv {
            p = MLX.conv2d(p, pConv.weightOHWI, padding: IntOrPair(pConv.kernelSize / 2)) + pConv.bias
            if let ipPolWT, let ipPolB {
                let pFlat = applyActivation(p, activation).transposed(0, 3, 1, 2).reshaped(b, pConv.outChannels * 64)
                return MLX.matmul(pFlat, ipPolWT) + ipPolB
            }
        }
        return p
    }

    private func forwardResidualValue(_ h: MLXArray, batchSize b: Int, activation: Lc0Activation) throws(NativeChessModelError) -> MLXArray {
        guard let valueConv else { throw .invalidTensor("Missing value ConvBlock in residual Lc0 network") }
        let v = applyActivation(MLX.conv2d(h, valueConv.weightOHWI, padding: IntOrPair(0)) + valueConv.bias, activation)
        let vFlat = v.transposed(0, 3, 1, 2).reshaped(b, valueConv.outChannels * 64)
        let v1 = applyActivation(MLX.matmul(vFlat, ip1ValWT) + ip1ValB, activation)
        let rawOut = MLX.matmul(v1, ip2ValWT) + ip2ValB
        return decoded.isWDL ? MLX.softmax(rawOut, axis: -1) : MLX.tanh(rawOut)
    }
}

extension Lc0MLXNetwork {
    private func forwardAttentionTrunk(
        xNHWC: MLXArray, batchSize b: Int, activation: Lc0Activation
    ) throws(NativeChessModelError) -> MLXArray {
        guard let ipEmbWT, let ipEmbB else { throw .invalidTensor("Missing ip_emb in attention Lc0 network") }
        let tokens = xNHWC.reshaped(b, 64, decoded.inputChannels)
        var h = applyActivation(MLX.matmul(tokens, ipEmbWT) + ipEmbB, activation)
        let ffnAct = decoded.format.ffnActivation
        for block in encoderBlocks {
            let heads = max(1, block.raw.headCount)
            let headDim = block.dModel / heads
            let q = (MLX.matmul(h, block.qWT) + block.qB).reshaped(b, 64, heads, headDim).transposed(0, 2, 1, 3)
            let k = (MLX.matmul(h, block.kWT) + block.kB).reshaped(b, 64, heads, headDim).transposed(0, 2, 1, 3)
            let v = (MLX.matmul(h, block.vWT) + block.vB).reshaped(b, 64, heads, headDim).transposed(0, 2, 1, 3)
            let att = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: 1.0 / Foundation.sqrt(Float(headDim)), mask: .none
            ).transposed(0, 2, 1, 3).reshaped(b, 64, block.dModel)
            let h1 = mlxLayerNorm(h + MLX.matmul(att, block.denseWT) + block.denseB, gamma: block.ln1G, beta: block.ln1B)
            let ffn = MLX.matmul(applyActivation(MLX.matmul(h1, block.ffn1WT) + block.ffn1B, ffnAct), block.ffn2WT) + block.ffn2B
            h = mlxLayerNorm(h1 + ffn, gamma: block.ln2G, beta: block.ln2B)
        }
        return h
    }

    private func forwardAttentionPolicy(trunk: MLXArray, batchSize b: Int) throws(NativeChessModelError) -> (MLXArray, MLXArray?) {
        if let qW = ipPolQWT, let qB = ipPolQB, let kW = ipPolKWT, let kB = ipPolKB {
            let polDim = decoded.policyChannels
            let q = MLX.matmul(trunk, qW) + qB
            let k = MLX.matmul(trunk, kW) + kB
            let logits = MLX.matmul(q, k.transposed(0, 2, 1)) / MLXArray(Foundation.sqrt(Float(polDim)))
            let prom = ipPolPromWT.map { MLX.matmul(k[0..., 56 ..< 64, 0...], $0) }
            return (logits, prom)
        }
        if let ipPolWT, let ipPolB {
            return (MLX.matmul(trunk.reshaped(b, 64 * decoded.residualChannels), ipPolWT) + ipPolB, nil)
        }
        throw .invalidTensor("Missing attention policy head weights")
    }

    private func forwardAttentionValue(trunk: MLXArray, batchSize b: Int, activation: Lc0Activation) throws(NativeChessModelError) -> MLXArray {
        guard let ipValWT, let ipValB else { return try forwardResidualValue(trunk.reshaped(b, 8, 8, decoded.residualChannels), batchSize: b, activation: activation) }
        let vTok = applyActivation(MLX.matmul(trunk, ipValWT) + ipValB, activation)
        let vFlat = vTok.transposed(0, 2, 1).reshaped(b, decoded.valueChannels * 64)
        let v1 = applyActivation(MLX.matmul(vFlat, ip1ValWT) + ip1ValB, activation)
        let rawOut = MLX.matmul(v1, ip2ValWT) + ip2ValB
        return decoded.isWDL ? MLX.softmax(rawOut, axis: -1) : MLX.tanh(rawOut)
    }

    private func mlxLayerNorm(_ x: MLXArray, gamma: MLXArray, beta: MLXArray) -> MLXArray {
        let mean = MLX.mean(x, axis: -1, keepDims: true)
        let diff = x - mean
        let variance = MLX.mean(diff * diff, axis: -1, keepDims: true)
        return diff * MLX.rsqrt(variance + MLXArray(Float(1e-5))) * gamma + beta
    }

    private func applyActivation(_ x: MLXArray, _ act: Lc0Activation) -> MLXArray {
        switch act {
        case .defaultActivation, .relu: return MLX.maximum(x, MLXArray(Float(0)))
        case .mish:
            let cap = MLXArray(Float(20))
            let sp = MLX.log(MLXArray(Float(1)) + MLX.exp(MLX.minimum(x, cap))) + MLX.maximum(x - cap, MLXArray(Float(0)))
            return x * MLX.tanh(sp)
        case .swish: return MLXNN.silu(x)
        case .tanh: return MLX.tanh(x)
        case .sigmoid: return MLX.sigmoid(x)
        case .reluSquared: let r = MLX.maximum(x, MLXArray(Float(0))); return r * r
        case .selu: return MLXArray(Float(1.050700987)) * MLX.where(x .> 0, x, MLXArray(Float(1.673263242)) * (MLX.exp(MLX.minimum(x, MLXArray(Float(20)))) - 1))
        case .none: return x
        }
    }
}

extension Lc0MLXNetwork {
    private func buildEvaluations(
        positions: [Chess], polArr: [Float], promArr: [Float], valArr: [Float], sampling: MaiaSamplingConfig
    ) throws(NativeChessModelError) -> [NativeChessEvaluation] {
        var out: [NativeChessEvaluation] = []
        out.reserveCapacity(positions.count)
        let valStride = decoded.isWDL ? 3 : 1
        let polStride: Int
        if decoded.isAttentionNet { polStride = decoded.ipPolQW.isEmpty ? Lc0BoardEncoder.policyMoveCount : 4096 }
        else { polStride = decoded.ipPolW.isEmpty ? 64 * decoded.policyChannels : Lc0BoardEncoder.policyMoveCount }
        for idx in 0 ..< positions.count {
            let pSlice = Array(polArr[idx * polStride ..< (idx + 1) * polStride])
            let prSlice = promArr.isEmpty ? [] : Array(promArr[idx * 32 ..< (idx + 1) * 32])
            let vSlice = Array(valArr[idx * valStride ..< (idx + 1) * valStride])
            let seed = sampling.seed.map { $0 &+ UInt64(idx) }
            out.append(try makeEvaluation(position: positions[idx], pol: pSlice, prom: prSlice, val: vSlice, sampling: MaiaSamplingConfig(temperature: sampling.temperature, eloTag: sampling.eloTag, seed: seed)))
        }
        return out
    }

    private func makeEvaluation(
        position: Chess, pol: [Float], prom: [Float], val: [Float], sampling: MaiaSamplingConfig
    ) throws(NativeChessModelError) -> NativeChessEvaluation {
        let legalLogits: [(action: Int, uci: String, logit: Float)]
        if decoded.isAttentionNet && !decoded.ipPolQW.isEmpty {
            legalLogits = try Lc0BoardEncoder.legalPolicyLogitsFromAttention(logits64x64: pol, promOffsets: prom, position: position)
        } else if !decoded.ipPolW.isEmpty {
            legalLogits = try Lc0BoardEncoder.legalPolicyLogitsFrom1858(pol, position: position)
        } else {
            legalLogits = try Lc0BoardEncoder.legalPolicyLogitsFromConvNHWC(pol, channels: decoded.policyChannels, position: position)
        }
        let chosen = try Lc0BoardEncoder.softmaxPolicyAndBest(logits: legalLogits, temperature: sampling.temperature, seed: sampling.seed)
        let wdl: NativeChessWDL
        if decoded.isWDL {
            wdl = NativeChessWDL(win: val[0], draw: val[1], loss: val[2])
        } else {
            let p = max(Float(0), min(Float(1), 0.5 * (val[0] + 1.0)))
            wdl = NativeChessWDL(win: p * p, draw: 2.0 * p * (1.0 - p), loss: (1.0 - p) * (1.0 - p))
        }
        return NativeChessEvaluation(
            family: family, scoreCentipawns: wdl.centipawns, wdl: wdl,
            policyByAction: chosen.policyByAction, bestUCI: chosen.bestUCI, evaluatedNodes: legalLogits.count
        )
    }

    public func evaluateReference(
        position: Chess, history: [Chess] = [], sampling: MaiaSamplingConfig = .greedy
    ) throws -> NativeChessEvaluation {
        let chw = Lc0BoardEncoder.encodePlanesCHW(position: position, recentHistoryFirst: history)
        let act = decoded.format.defaultActivation
        if decoded.isAttentionNet {
            let (pol64, prom, val) = try referenceAttention(chw: chw, activation: act)
            return try makeEvaluation(position: position, pol: pol64, prom: prom, val: val, sampling: sampling)
        }
        guard let inputConv else { throw NativeChessModelError.invalidTensor("Missing input conv") }
        var h = cpuConv2d(inputCHW: chw, conv: inputConv, activation: act)
        for block in residualBlocks {
            var r = cpuConv2d(inputCHW: h, conv: block.conv1, activation: act)
            r = cpuConv2d(inputCHW: r, conv: block.conv2, activation: .none)
            if let se = block.se { r = cpuSE(r, se: se, activation: act) }
            for i in 0 ..< h.count { h[i] = cpuAct(h[i] + r[i], act) }
        }
        var pol = h
        if let p1 = policy1Conv { pol = cpuConv2d(inputCHW: pol, conv: p1, activation: act) }
        let polOut: [Float]
        if let pConv = policyConv {
            pol = cpuConv2d(inputCHW: pol, conv: pConv, activation: ipPolWT != nil ? act : .none)
            polOut = ipPolWT != nil ? cpuLinear(pol, w: decoded.ipPolW, b: decoded.ipPolB, outDim: Lc0BoardEncoder.policyMoveCount) : chwToHWC(pol, channels: pConv.outChannels)
        } else { polOut = [] }
        guard let valueConv else { throw NativeChessModelError.invalidTensor("Missing value conv") }
        let v = cpuConv2d(inputCHW: h, conv: valueConv, activation: act)
        let valOut = cpuValueHead(vFlatCHW: v, activation: act)
        return try makeEvaluation(position: position, pol: polOut, prom: [], val: valOut, sampling: sampling)
    }
}

extension Lc0MLXNetwork {
    private func cpuConv2d(inputCHW: [Float], conv: Lc0FoldedConv, activation: Lc0Activation) -> [Float] {
        let cin = conv.inChannels, cout = conv.outChannels, k = conv.kernelSize, pad = k / 2
        var out = [Float](repeating: 0, count: cout * 64)
        for oc in 0 ..< cout {
            let bias = conv.biases[oc]
            for r in 0 ..< 8 {
                for c in 0 ..< 8 {
                    var sum = bias
                    for ic in 0 ..< cin {
                        let wBase = (oc * cin + ic) * k * k
                        let inBase = ic * 64
                        for kr in 0 ..< k {
                            let ir = r + kr - pad
                            guard (0 ..< 8).contains(ir) else { continue }
                            for kc in 0 ..< k {
                                let icCol = c + kc - pad
                                guard (0 ..< 8).contains(icCol) else { continue }
                                sum += inputCHW[inBase + ir * 8 + icCol] * conv.weightsNCHW[wBase + kr * k + kc]
                            }
                        }
                    }
                    out[oc * 64 + r * 8 + c] = cpuAct(sum, activation)
                }
            }
        }
        return out
    }

    private func cpuSE(_ chw: [Float], se: Lc0FoldedSE, activation: Lc0Activation) -> [Float] {
        let c = se.channels
        var pooled = [Float](repeating: 0, count: c)
        for ch in 0 ..< c {
            var s: Float = 0
            for sq in 0 ..< 64 { s += chw[ch * 64 + sq] }
            pooled[ch] = s / 64.0
        }
        let h = cpuLinear(pooled, w: se.w1, b: se.b1, outDim: se.seK).map { cpuAct($0, activation) }
        let out = cpuLinear(h, w: se.w2, b: se.b2, outDim: 2 * c)
        var res = chw
        for ch in 0 ..< c {
            let scale = 1.0 / (1.0 + Foundation.exp(-max(-60, min(60, out[ch]))))
            let shift = out[c + ch]
            for sq in 0 ..< 64 { res[ch * 64 + sq] = res[ch * 64 + sq] * scale + shift }
        }
        return res
    }

    private func referenceAttention(chw: [Float], activation: Lc0Activation) throws(NativeChessModelError) -> ([Float], [Float], [Float]) {
        let d = decoded.residualChannels, ffnAct = decoded.format.ffnActivation
        let tokens = chwToHWC(chw, channels: decoded.inputChannels)
        var h = [Float](repeating: 0, count: 64 * d)
        for t in 0 ..< 64 {
            let proj = cpuLinear(Array(tokens[t * 112 ..< (t + 1) * 112]), w: decoded.ipEmbW, b: decoded.ipEmbB, outDim: d).map { cpuAct($0, activation) }
            h.replaceSubrange(t * d ..< (t + 1) * d, with: proj)
        }
        for block in encoderBlocks { h = cpuEncoderLayer(h, block: block, ffnAct: ffnAct) }
        let (pol, prom) = cpuAttentionPolicy(h: h, d: d)
        let vc = decoded.valueChannels
        var vCHW = [Float](repeating: 0, count: vc * 64)
        for t in 0 ..< 64 {
            let vRow = cpuLinear(Array(h[t * d ..< (t + 1) * d]), w: decoded.ipValW, b: decoded.ipValB, outDim: vc).map { cpuAct($0, activation) }
            for c in 0 ..< vc { vCHW[c * 64 + t] = vRow[c] }
        }
        return (pol, prom, cpuValueHead(vFlatCHW: vCHW, activation: activation))
    }

    private func cpuAttentionPolicy(h: [Float], d: Int) -> ([Float], [Float]) {
        guard !decoded.ipPolQW.isEmpty else {
            return (cpuLinear(h, w: decoded.ipPolW, b: decoded.ipPolB, outDim: Lc0BoardEncoder.policyMoveCount), [])
        }
        let polDim = max(1, decoded.policyChannels)
        var q = [Float](repeating: 0, count: 64 * polDim), k = q, pol64 = [Float](repeating: 0, count: 4096), prom = [Float](repeating: 0, count: 32)
        for t in 0 ..< 64 {
            let row = Array(h[t * d ..< (t + 1) * d])
            q.replaceSubrange(t * polDim ..< (t + 1) * polDim, with: cpuLinear(row, w: decoded.ipPolQW, b: decoded.ipPolQB, outDim: polDim))
            k.replaceSubrange(t * polDim ..< (t + 1) * polDim, with: cpuLinear(row, w: decoded.ipPolKW, b: decoded.ipPolKB, outDim: polDim))
        }
        let invSqrt = 1.0 / Foundation.sqrt(Float(polDim))
        for i in 0 ..< 64 {
            for j in 0 ..< 64 {
                var dot: Float = 0
                for u in 0 ..< polDim { dot += q[i * polDim + u] * k[j * polDim + u] }
                pol64[i * 64 + j] = dot * invSqrt
            }
        }
        if !decoded.ipPolPromW.isEmpty {
            for file in 0 ..< 8 {
                let pr = cpuLinear(Array(k[(56 + file) * polDim ..< (57 + file) * polDim]), w: decoded.ipPolPromW, b: [], outDim: 4)
                prom.replaceSubrange(file * 4 ..< (file + 1) * 4, with: pr)
            }
        }
        return (pol64, prom)
    }
}

extension Lc0MLXNetwork {
    private func cpuEncoderLayer(_ x: [Float], block: Lc0EncoderArrays, ffnAct: Lc0Activation) -> [Float] {
        let d = block.dModel, attOut = cpuMHA(x, block: block)
        var h2 = [Float](repeating: 0, count: 64 * d)
        for t in 0 ..< 64 {
            let proj = cpuLinear(Array(attOut[t * d ..< (t + 1) * d]), w: block.raw.denseW, b: block.raw.denseB, outDim: d)
            let norm1 = cpuLayerNorm((0 ..< d).map { x[t * d + $0] + proj[$0] }, gamma: block.raw.ln1Gamma, beta: block.raw.ln1Beta)
            let mid = cpuLinear(norm1, w: block.raw.ffn1W, b: block.raw.ffn1B, outDim: block.ffnDim).map { cpuAct($0, ffnAct) }
            let ffn = cpuLinear(mid, w: block.raw.ffn2W, b: block.raw.ffn2B, outDim: d)
            h2.replaceSubrange(t * d ..< (t + 1) * d, with: cpuLayerNorm((0 ..< d).map { norm1[$0] + ffn[$0] }, gamma: block.raw.ln2Gamma, beta: block.raw.ln2Beta))
        }
        return h2
    }

    private func cpuMHA(_ x: [Float], block: Lc0EncoderArrays) -> [Float] {
        let d = block.dModel, heads = max(1, block.raw.headCount), hd = d / heads, scale = 1.0 / Foundation.sqrt(Float(hd))
        var q = [Float](repeating: 0, count: 64 * d), k = q, v = q, attOut = q
        for t in 0 ..< 64 {
            let row = Array(x[t * d ..< (t + 1) * d])
            q.replaceSubrange(t * d ..< (t + 1) * d, with: cpuLinear(row, w: block.raw.qW, b: block.raw.qB, outDim: d))
            k.replaceSubrange(t * d ..< (t + 1) * d, with: cpuLinear(row, w: block.raw.kW, b: block.raw.kB, outDim: d))
            v.replaceSubrange(t * d ..< (t + 1) * d, with: cpuLinear(row, w: block.raw.vW, b: block.raw.vB, outDim: d))
        }
        for hdIdx in 0 ..< heads {
            let off = hdIdx * hd
            for i in 0 ..< 64 {
                let scores = (0 ..< 64).map { j -> Float in
                    var dot: Float = 0
                    for u in 0 ..< hd { dot += q[i * d + off + u] * k[j * d + off + u] }
                    return dot * scale
                }
                let probs = cpuSoftmax(scores)
                for u in 0 ..< hd {
                    var sum: Float = 0
                    for j in 0 ..< 64 { sum += probs[j] * v[j * d + off + u] }
                    attOut[i * d + off + u] = sum
                }
            }
        }
        return attOut
    }

    private func cpuValueHead(vFlatCHW: [Float], activation: Lc0Activation) -> [Float] {
        let v1 = cpuLinear(vFlatCHW, w: decoded.ip1ValW, b: decoded.ip1ValB, outDim: decoded.ip1Hidden).map { cpuAct($0, activation) }
        let out = cpuLinear(v1, w: decoded.ip2ValW, b: decoded.ip2ValB, outDim: decoded.valueOut)
        return decoded.isWDL ? cpuSoftmax(out) : out.map { Foundation.tanh($0) }
    }

    private func cpuLinear(_ x: [Float], w: [Float], b: [Float], outDim: Int) -> [Float] {
        let inDim = x.count
        var out = [Float](repeating: 0, count: outDim)
        for o in 0 ..< outDim {
            var sum = o < b.count ? b[o] : 0
            let base = o * inDim
            for i in 0 ..< inDim { sum += x[i] * w[base + i] }
            out[o] = sum
        }
        return out
    }

    private func cpuLayerNorm(_ x: [Float], gamma: [Float], beta: [Float]) -> [Float] {
        let n = Float(x.count), mean = x.reduce(0, +) / n
        let variance = x.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / n
        let invStd = 1.0 / Foundation.sqrt(variance + 1e-5)
        return x.indices.map { (x[$0] - mean) * invStd * gamma[$0] + beta[$0] }
    }

    private func cpuSoftmax(_ x: [Float]) -> [Float] {
        let m = x.max() ?? 0
        let exps = x.map { Foundation.exp(max(-60, min(60, $0 - m))) }
        let sum = exps.reduce(0, +)
        return exps.map { $0 / sum }
    }

    private func chwToHWC(_ chw: [Float], channels: Int) -> [Float] {
        var hwc = [Float](repeating: 0, count: 64 * channels)
        for sq in 0 ..< 64 {
            for c in 0 ..< channels { hwc[sq * channels + c] = chw[c * 64 + sq] }
        }
        return hwc
    }

    private func cpuAct(_ x: Float, _ act: Lc0Activation) -> Float {
        switch act {
        case .defaultActivation, .relu: return max(0, x)
        case .mish: let sp = x > 20 ? x : Foundation.log(1 + Foundation.exp(x)); return x * Foundation.tanh(sp)
        case .swish: return x / (1 + Foundation.exp(-max(-60, min(60, x))))
        case .tanh: return Foundation.tanh(x)
        case .sigmoid: return 1 / (1 + Foundation.exp(-max(-60, min(60, x))))
        case .reluSquared: let r = max(0, x); return r * r
        case .selu: return 1.050700987 * (x > 0 ? x : 1.673263242 * (Foundation.exp(min(20, x)) - 1))
        case .none: return x
        }
    }
}
