import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN

public struct Maia2Config: Sendable, Codable, Equatable {
    public var boardChannels: Int = 18
    public var dModel: Int
    public var numHeads: Int
    public var numLayers: Int
    public var ffnDim: Int
    public var eloBuckets: Int
    public var policyDim: Int = 1858
    public var minElo: Int = 1000
    public var eloStep: Int = 100
    public var valueOut: Int

    public init(
        dModel: Int = 128,
        numHeads: Int = 4,
        numLayers: Int = 2,
        ffnDim: Int = 256,
        eloBuckets: Int = 11,
        valueOut: Int = 1
    ) {
        self.dModel = dModel
        self.numHeads = numHeads
        self.numLayers = numLayers
        self.ffnDim = ffnDim
        self.eloBuckets = eloBuckets
        self.valueOut = valueOut
    }

    public func eloBucket(for elo: Int) -> Int {
        max(0, min(eloBuckets - 1, (elo - minElo) / max(1, eloStep)))
    }
}

final class Maia2Attention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    let heads: Int
    let headDim: Int
    let scale: Float

    init(dimensions: Int, heads: Int) {
        self.heads = max(1, heads)
        self.headDim = dimensions / self.heads
        self.scale = 1.0 / Foundation.sqrt(Float(max(1, self.headDim)))
        _qProj.wrappedValue = Linear(dimensions, dimensions)
        _kProj.wrappedValue = Linear(dimensions, dimensions)
        _vProj.wrappedValue = Linear(dimensions, dimensions)
        _oProj.wrappedValue = Linear(dimensions, dimensions)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), l = x.dim(1)
        let q = qProj(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let att = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return oProj(att.transposed(0, 2, 1, 3).reshaped(b, l, heads * headDim))
    }
}

final class Maia2TransformerBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "attn") var attn: Maia2Attention
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "ffn1") var ffn1: Linear
    @ModuleInfo(key: "ffn2") var ffn2: Linear

    init(config: Maia2Config) {
        _norm1.wrappedValue = LayerNorm(dimensions: config.dModel, eps: 1e-5)
        _attn.wrappedValue = Maia2Attention(dimensions: config.dModel, heads: config.numHeads)
        _norm2.wrappedValue = LayerNorm(dimensions: config.dModel, eps: 1e-5)
        _ffn1.wrappedValue = Linear(config.dModel, config.ffnDim)
        _ffn2.wrappedValue = Linear(config.ffnDim, config.dModel)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + attn(norm1(x))
        return h + ffn2(MLXNN.gelu(ffn1(norm2(h))))
    }
}

final class Maia2Module: Module {
    @ModuleInfo(key: "board_proj") var boardProj: Linear
    @ParameterInfo(key: "pos_embed") var posEmbed: MLXArray
    @ModuleInfo(key: "elo_self_embed") var eloSelfEmbed: Embedding
    @ModuleInfo(key: "elo_opp_embed") var eloOppEmbed: Embedding
    @ModuleInfo(key: "blocks") var blocks: [Maia2TransformerBlock]
    @ModuleInfo(key: "final_norm") var finalNorm: LayerNorm
    @ModuleInfo(key: "policy_head") var policyHead: Linear
    @ModuleInfo(key: "value_head") var valueHead: Linear

    init(config: Maia2Config, seed: UInt64) {
        let key = MLXRandom.key(seed)
        _boardProj.wrappedValue = Linear(config.boardChannels, config.dModel)
        _posEmbed.wrappedValue = MLXRandom.normal([1, 64, config.dModel], dtype: .float32, key: key) * MLXArray(Float(0.02))
        _eloSelfEmbed.wrappedValue = Embedding(embeddingCount: config.eloBuckets, dimensions: config.dModel)
        _eloOppEmbed.wrappedValue = Embedding(embeddingCount: config.eloBuckets, dimensions: config.dModel)
        _blocks.wrappedValue = (0 ..< config.numLayers).map { _ in Maia2TransformerBlock(config: config) }
        _finalNorm.wrappedValue = LayerNorm(dimensions: config.dModel, eps: 1e-5)
        _policyHead.wrappedValue = Linear(config.dModel, config.policyDim)
        _valueHead.wrappedValue = Linear(config.dModel, config.valueOut)
        super.init()
    }

    func forward(board: MLXArray, selfBucket: MLXArray, oppBucket: MLXArray) -> (policy: MLXArray, value: MLXArray) {
        let b = board.dim(0)
        var h = boardProj(board).asType(.float32) + posEmbed
        h = h + eloSelfEmbed(selfBucket).expandedDimensions(axis: 1)
        h = h + eloOppEmbed(oppBucket).expandedDimensions(axis: 1)
        for block in blocks { h = block(h) }
        let pooled = MLX.mean(finalNorm(h), axis: 1)
        let pol = policyHead(pooled)
        let rawVal = valueHead(pooled)
        let val = rawVal.dim(-1) == 3 ? MLX.softmax(rawVal, axis: -1) : MLX.tanh(rawVal)
        return (pol.reshaped(b, policyHead.weight.dim(0)), val)
    }
}

public final class Maia2MLXNetwork {
    public let config: Maia2Config
    let model: Maia2Module

    public init(config: Maia2Config, seed: UInt64 = 1) {
        self.config = config
        self.model = Maia2Module(config: config, seed: seed)
    }

    public convenience init(url: URL, config: Maia2Config? = nil) throws {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw NativeChessModelError.fileNotFound(url.path)
        }
        let (arrays, meta) = try MLX.loadArraysAndMetadata(url: url)
        let resolved = try config ?? Self.resolveConfig(url: url, metadata: meta, arrays: arrays)
        self.init(config: resolved, seed: 1)
        for (key, _) in self.model.parameters().flattened() where arrays[key] == nil {
            throw NativeChessModelError.invalidTensor("Missing Maia-2 tensor '\(key)'")
        }
        self.model.update(parameters: ModuleParameters.unflattened(arrays))
    }

    public static func saveSyntheticSafetensors(
        to url: URL, config: Maia2Config = Maia2Config(dModel: 16, numHeads: 2, numLayers: 1, ffnDim: 32), seed: UInt64 = 7
    ) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let network = Maia2MLXNetwork(config: config, seed: seed)
        let tensors = Dictionary(uniqueKeysWithValues: network.model.parameters().flattened())
        let meta: [String: String] = [
            "d_model": String(config.dModel), "num_heads": String(config.numHeads),
            "num_layers": String(config.numLayers), "ffn_dim": String(config.ffnDim),
            "elo_buckets": String(config.eloBuckets), "policy_dim": String(config.policyDim),
            "min_elo": String(config.minElo), "elo_step": String(config.eloStep),
            "value_out": String(config.valueOut),
        ]
        try MLX.save(arrays: tensors, metadata: meta, url: url)
    }

    public func evaluate(position: Chess, selfElo: Int = 1500, oppElo: Int = 1500) throws -> NativeChessEvaluation {
        let batch = try evaluateBatch(positions: [position], selfElos: [selfElo], oppElos: [oppElo])
        guard let first = batch.first else { throw NativeChessModelError.noLegalMoves }
        return first
    }

    public func evaluateBatch(
        positions: [Chess], selfElos: [Int]? = nil, oppElos: [Int]? = nil
    ) throws -> [NativeChessEvaluation] {
        guard !positions.isEmpty else { return [] }
        let b = positions.count
        var flatBoard = [Float](), selfIds = [Int32](), oppIds = [Int32]()
        flatBoard.reserveCapacity(b * 64 * config.boardChannels)
        for i in 0 ..< b {
            flatBoard.append(contentsOf: Self.encodeBoard(position: positions[i], channels: config.boardChannels))
            selfIds.append(Int32(config.eloBucket(for: selfElos.map { i < $0.count ? $0[i] : 1500 } ?? 1500)))
            oppIds.append(Int32(config.eloBucket(for: oppElos.map { i < $0.count ? $0[i] : 1500 } ?? 1500)))
        }
        let boardArr = MLXArray(flatBoard).reshaped(b, 64, config.boardChannels)
        let out = model.forward(board: boardArr, selfBucket: MLXArray(selfIds), oppBucket: MLXArray(oppIds))
        eval(out.policy, out.value)
        let polArr = out.policy.asArray(Float.self), valArr = out.value.asArray(Float.self)
        let valStride = config.valueOut == 3 ? 3 : 1
        return try (0 ..< b).map { i in
            let pSlice = Array(polArr[i * config.policyDim ..< (i + 1) * config.policyDim])
            let vSlice = Array(valArr[i * valStride ..< (i + 1) * valStride])
            return try Self.makeEvaluation(position: positions[i], logits1858: pSlice, value: vSlice)
        }
    }
}

extension Maia2MLXNetwork {
    public static func encodeBoard(position: Chess, channels: Int = 18) -> [Float] {
        var out = [Float](repeating: 0, count: 64 * channels)
        let stmFlag: Float = position.whiteToMove ? 1.0 : 0.0
        let castleFlags: [Float] = [
            (position.castling & 1) != 0 ? 1.0 : 0.0,
            (position.castling & 2) != 0 ? 1.0 : 0.0,
            (position.castling & 4) != 0 ? 1.0 : 0.0,
            (position.castling & 8) != 0 ? 1.0 : 0.0,
        ]
        for sq in 0 ..< 64 {
            let base = sq * channels
            let raw = position.board[sq]
            if raw > 0 { out[base + Int(raw - 1)] = 1.0 }
            out[base + 12] = stmFlag
            for c in 0 ..< 4 { out[base + 13 + c] = castleFlags[c] }
            if Int(position.enPassantSquare) == sq { out[base + 17] = 1.0 }
        }
        return out
    }

    private static func makeEvaluation(
        position: Chess, logits1858: [Float], value: [Float]
    ) throws(NativeChessModelError) -> NativeChessEvaluation {
        let legalLogits = try Lc0BoardEncoder.legalPolicyLogitsFrom1858(logits1858, position: position)
        let chosen = try Lc0BoardEncoder.softmaxPolicyAndBest(logits: legalLogits, temperature: 0, seed: nil)
        let wdl: NativeChessWDL
        if value.count == 3 {
            wdl = NativeChessWDL(win: value[0], draw: value[1], loss: value[2])
        } else {
            let p = max(Float(0), min(Float(1), 0.5 * (value[0] + 1.0)))
            wdl = NativeChessWDL(win: p * p, draw: 2.0 * p * (1.0 - p), loss: (1.0 - p) * (1.0 - p))
        }
        return NativeChessEvaluation(
            family: .maia2, scoreCentipawns: wdl.centipawns, wdl: wdl,
            policyByAction: chosen.policyByAction, bestUCI: chosen.bestUCI, evaluatedNodes: legalLogits.count
        )
    }

    private static func resolveConfig(
        url: URL, metadata: [String: String], arrays: [String: MLXArray]
    ) throws(NativeChessModelError) -> Maia2Config {
        let sibling = url.deletingLastPathComponent().appendingPathComponent("config.json")
        if FileManager.default.fileExists(atPath: sibling.path),
           let data = try? Data(contentsOf: sibling),
           let decoded = try? JSONDecoder().decode(Maia2Config.self, from: data) {
            return decoded
        }
        if let metaCfg = configFromMetadata(metadata) { return metaCfg }
        return try inferConfigFromTensors(arrays)
    }

    private static func configFromMetadata(_ metadata: [String: String]) -> Maia2Config? {
        guard let dModel = metadata["d_model"].flatMap(Int.init) else { return nil }
        var cfg = Maia2Config(
            dModel: dModel,
            numHeads: metadata["num_heads"].flatMap(Int.init) ?? max(1, dModel / 16),
            numLayers: metadata["num_layers"].flatMap(Int.init) ?? 1,
            ffnDim: metadata["ffn_dim"].flatMap(Int.init) ?? dModel * 2,
            eloBuckets: metadata["elo_buckets"].flatMap(Int.init) ?? 11,
            valueOut: metadata["value_out"].flatMap(Int.init) ?? 1
        )
        cfg.policyDim = metadata["policy_dim"].flatMap(Int.init) ?? cfg.policyDim
        cfg.minElo = metadata["min_elo"].flatMap(Int.init) ?? cfg.minElo
        cfg.eloStep = metadata["elo_step"].flatMap(Int.init) ?? cfg.eloStep
        return cfg
    }

    private static func inferConfigFromTensors(_ arrays: [String: MLXArray]) throws(NativeChessModelError) -> Maia2Config {
        guard let bp = arrays["board_proj.weight"], let f1 = arrays["blocks.0.ffn1.weight"],
              let elo = arrays["elo_self_embed.weight"], let vh = arrays["value_head.weight"] else {
            throw .invalidTensor("Cannot infer Maia-2 config from safetensors metadata or tensors")
        }
        let dModel = bp.dim(0)
        var layers = 0
        while arrays["blocks.\(layers).norm1.weight"] != nil { layers += 1 }
        var cfg = Maia2Config(
            dModel: dModel, numHeads: max(1, dModel / 16), numLayers: max(1, layers),
            ffnDim: f1.dim(0), eloBuckets: elo.dim(0), valueOut: vh.dim(0)
        )
        if let ph = arrays["policy_head.weight"] { cfg.policyDim = ph.dim(0) }
        return cfg
    }
}

extension Maia2MLXNetwork {
    public func evaluateReference(position: Chess, selfElo: Int = 1500, oppElo: Int = 1500) throws -> NativeChessEvaluation {
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        func cpuArr(_ key: String) -> [Float] {
            guard let arr = flat[key] else { return [] }
            eval(arr)
            return arr.asArray(Float.self)
        }
        let d = config.dModel, board = Self.encodeBoard(position: position, channels: config.boardChannels)
        let bpW = cpuArr("board_proj.weight"), bpB = cpuArr("board_proj.bias"), pos = cpuArr("pos_embed")
        let sEmb = cpuArr("elo_self_embed.weight"), oEmb = cpuArr("elo_opp_embed.weight")
        let sb = config.eloBucket(for: selfElo), ob = config.eloBucket(for: oppElo)
        var h = [Float](repeating: 0, count: 64 * d)
        for sq in 0 ..< 64 {
            let proj = cpuLinear(Array(board[sq * config.boardChannels ..< (sq + 1) * config.boardChannels]), w: bpW, b: bpB, outDim: d)
            for c in 0 ..< d { h[sq * d + c] = proj[c] + pos[sq * d + c] + sEmb[sb * d + c] + oEmb[ob * d + c] }
        }
        for i in 0 ..< config.numLayers {
            h = cpuTransformerBlock(h, prefix: "blocks.\(i)", cpuArr: cpuArr)
        }
        let fn = cpuLayerNormSeq(h, gamma: cpuArr("final_norm.weight"), beta: cpuArr("final_norm.bias"), d: d)
        var pooled = [Float](repeating: 0, count: d)
        for sq in 0 ..< 64 { for c in 0 ..< d { pooled[c] += fn[sq * d + c] / 64.0 } }
        let logits = cpuLinear(pooled, w: cpuArr("policy_head.weight"), b: cpuArr("policy_head.bias"), outDim: config.policyDim)
        let rawVal = cpuLinear(pooled, w: cpuArr("value_head.weight"), b: cpuArr("value_head.bias"), outDim: config.valueOut)
        let val = config.valueOut == 3 ? cpuSoftmax(rawVal) : rawVal.map { Foundation.tanh($0) }
        return try Self.makeEvaluation(position: position, logits1858: logits, value: val)
    }

    private func cpuTransformerBlock(_ x: [Float], prefix: String, cpuArr: (String) -> [Float]) -> [Float] {
        let d = config.dModel, heads = max(1, config.numHeads), hd = d / heads, scale = 1.0 / Foundation.sqrt(Float(hd))
        let n1 = cpuLayerNormSeq(x, gamma: cpuArr("\(prefix).norm1.weight"), beta: cpuArr("\(prefix).norm1.bias"), d: d)
        var q = [Float](repeating: 0, count: 64 * d), k = q, v = q, attOut = q
        let (qw, qb) = (cpuArr("\(prefix).attn.q_proj.weight"), cpuArr("\(prefix).attn.q_proj.bias"))
        let (kw, kb) = (cpuArr("\(prefix).attn.k_proj.weight"), cpuArr("\(prefix).attn.k_proj.bias"))
        let (vw, vb) = (cpuArr("\(prefix).attn.v_proj.weight"), cpuArr("\(prefix).attn.v_proj.bias"))
        for t in 0 ..< 64 {
            let row = Array(n1[t * d ..< (t + 1) * d])
            q.replaceSubrange(t * d ..< (t + 1) * d, with: cpuLinear(row, w: qw, b: qb, outDim: d))
            k.replaceSubrange(t * d ..< (t + 1) * d, with: cpuLinear(row, w: kw, b: kb, outDim: d))
            v.replaceSubrange(t * d ..< (t + 1) * d, with: cpuLinear(row, w: vw, b: vb, outDim: d))
        }
        for hdIdx in 0 ..< heads {
            let off = hdIdx * hd
            for i in 0 ..< 64 {
                let probs = cpuSoftmax((0 ..< 64).map { j -> Float in
                    var dot: Float = 0
                    for u in 0 ..< hd { dot += q[i * d + off + u] * k[j * d + off + u] }
                    return dot * scale
                })
                for u in 0 ..< hd {
                    var s: Float = 0
                    for j in 0 ..< 64 { s += probs[j] * v[j * d + off + u] }
                    attOut[i * d + off + u] = s
                }
            }
        }
        let (ow, ob) = (cpuArr("\(prefix).attn.o_proj.weight"), cpuArr("\(prefix).attn.o_proj.bias"))
        var h1 = [Float](repeating: 0, count: 64 * d)
        for t in 0 ..< 64 {
            let proj = cpuLinear(Array(attOut[t * d ..< (t + 1) * d]), w: ow, b: ob, outDim: d)
            for c in 0 ..< d { h1[t * d + c] = x[t * d + c] + proj[c] }
        }
        let n2 = cpuLayerNormSeq(h1, gamma: cpuArr("\(prefix).norm2.weight"), beta: cpuArr("\(prefix).norm2.bias"), d: d)
        let (f1w, f1b) = (cpuArr("\(prefix).ffn1.weight"), cpuArr("\(prefix).ffn1.bias"))
        let (f2w, f2b) = (cpuArr("\(prefix).ffn2.weight"), cpuArr("\(prefix).ffn2.bias"))
        var h2 = h1
        for t in 0 ..< 64 {
            let mid = cpuLinear(Array(n2[t * d ..< (t + 1) * d]), w: f1w, b: f1b, outDim: config.ffnDim).map {
                0.5 * $0 * (1.0 + Foundation.erff($0 * 0.70710678))
            }
            let out = cpuLinear(mid, w: f2w, b: f2b, outDim: d)
            for c in 0 ..< d { h2[t * d + c] += out[c] }
        }
        return h2
    }

    private func cpuLayerNormSeq(_ x: [Float], gamma: [Float], beta: [Float], d: Int) -> [Float] {
        var out = [Float](repeating: 0, count: x.count)
        for t in 0 ..< 64 {
            let slice = Array(x[t * d ..< (t + 1) * d])
            let mean = slice.reduce(0, +) / Float(d)
            let varVal = slice.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(d)
            let invStd = 1.0 / Foundation.sqrt(varVal + 1e-5)
            for c in 0 ..< d { out[t * d + c] = (slice[c] - mean) * invStd * gamma[c] + beta[c] }
        }
        return out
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

    private func cpuSoftmax(_ x: [Float]) -> [Float] {
        let m = x.max() ?? 0
        let exps = x.map { Foundation.exp(max(-60, min(60, $0 - m))) }
        let sum = exps.reduce(0, +)
        return exps.map { $0 / sum }
    }
}
