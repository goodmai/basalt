import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN

public struct SearchlessChessConfig: Sendable, Codable, Equatable {
    public var vocabSize: Int = 128
    public var actionVocabSize: Int = 1968
    public var seqLen: Int = 78
    public var dModel: Int
    public var numHeads: Int
    public var numLayers: Int
    public var ffnDim: Int
    public var returnBuckets: Int
    public var policyTemperature: Float

    public init(
        dModel: Int = 128,
        numHeads: Int = 4,
        numLayers: Int = 2,
        ffnDim: Int = 256,
        returnBuckets: Int = 128,
        policyTemperature: Float = 0.05
    ) {
        self.dModel = dModel
        self.numHeads = numHeads
        self.numLayers = numLayers
        self.ffnDim = ffnDim
        self.returnBuckets = returnBuckets
        self.policyTemperature = policyTemperature
    }
}

public enum SearchlessChessTokenizer: Sendable {
    public static let fenSequenceLength = 77
    public static let actionCount = 1968

    private static let alphabet: [Character] = Array(".0123456789abcdefghKQRBNPkqrbnpw-")

    private static let charToID: [Character: Int32] = {
        var map: [Character: Int32] = [:]
        for (idx, ch) in alphabet.enumerated() { map[ch] = Int32(idx) }
        return map
    }()

    public static let actionMoveList: [String] = {
        var moves = Array(Lc0BoardEncoder.uciMoveList.prefix(1792))
        for (rankStart, targetOffset) in [(48, 8), (8, -8)] {
            for fromSq in rankStart ..< (rankStart + 8) {
                let file = fromSq % 8
                for df in -1 ... 1 where (0 ..< 8).contains(file + df) {
                    let base = Chess.squareName(fromSq) + Chess.squareName(fromSq + targetOffset + df)
                    for suffix in ["q", "r", "b", "n"] { moves.append(base + suffix) }
                }
            }
        }
        return moves
    }()

    private static let actionLookup: [String: Int32] = {
        var map: [String: Int32] = [:]
        map.reserveCapacity(actionMoveList.count)
        for (idx, uci) in actionMoveList.enumerated() { map[uci] = Int32(idx) }
        return map
    }()

    public static func fixedFEN77(_ fen: String) -> [Character] {
        let fields = fen.split(separator: " ")
        var chars: [Character] = []
        chars.reserveCapacity(fenSequenceLength)
        let placement = fields.isEmpty ? "" : String(fields[0])
        for ch in placement where ch != "/" {
            if let d = ch.wholeNumberValue, (1 ... 8).contains(d) {
                chars.append(contentsOf: repeatElement(Character("."), count: d))
            } else {
                chars.append(ch)
            }
        }
        padOrTrim(&chars, target: 64, fill: ".")
        chars.append(fields.count > 1 ? (fields[1].first ?? "w") : "w")
        let castling = fields.count > 2 && fields[2] != "-" ? String(fields[2]) : ""
        chars.append(contentsOf: castling)
        padOrTrim(&chars, target: 69, fill: ".")
        let ep = fields.count > 3 && fields[3] != "-" ? String(fields[3]) : "-."
        chars.append(contentsOf: ep)
        padOrTrim(&chars, target: 71, fill: ".")
        let hm = min(99, max(0, fields.count > 4 ? (Int(fields[4]) ?? 0) : 0))
        chars.append(contentsOf: String(format: "%02d", hm))
        let fm = min(9999, max(1, fields.count > 5 ? (Int(fields[5]) ?? 1) : 1))
        chars.append(contentsOf: String(format: "%04d", fm))
        padOrTrim(&chars, target: fenSequenceLength, fill: ".")
        return chars
    }

    public static func encodeFEN(_ position: Chess, vocabSize: Int = 128) -> [Int32] {
        let safeVocab = max(1, vocabSize)
        return fixedFEN77(position.fen).map { ch in
            if let id = charToID[ch] { return Int32(Int(id) % safeVocab) }
            let ascii = ch.asciiValue.map(Int.init) ?? 0
            return Int32((alphabet.count + ascii) % safeVocab)
        }
    }

    public static func actionToken(forUCI uci: String, fallbackAction: Int = 0, actionVocabSize: Int = 1968) -> Int32 {
        let safeVocab = max(1, actionVocabSize)
        let lower = uci.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let raw = actionLookup[lower].map(Int.init) ?? abs(fallbackAction)
        return Int32(raw % safeVocab)
    }

    private static func padOrTrim(_ chars: inout [Character], target: Int, fill: Character) {
        if chars.count > target { chars.removeLast(chars.count - target) }
        while chars.count < target { chars.append(fill) }
    }
}

final class SearchlessAttention: Module {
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
        let att = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .causal)
        return oProj(att.transposed(0, 2, 1, 3).reshaped(b, l, heads * headDim))
    }
}

final class SearchlessTransformerBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "attn") var attn: SearchlessAttention
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "ffn1") var ffn1: Linear
    @ModuleInfo(key: "ffn2") var ffn2: Linear

    init(config: SearchlessChessConfig) {
        _norm1.wrappedValue = LayerNorm(dimensions: config.dModel, eps: 1e-5)
        _attn.wrappedValue = SearchlessAttention(dimensions: config.dModel, heads: config.numHeads)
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

final class SearchlessChessModule: Module {
    @ModuleInfo(key: "token_embed") var tokenEmbed: Embedding
    @ModuleInfo(key: "action_embed") var actionEmbed: Embedding
    @ParameterInfo(key: "pos_embed") var posEmbed: MLXArray
    @ModuleInfo(key: "blocks") var blocks: [SearchlessTransformerBlock]
    @ModuleInfo(key: "final_norm") var finalNorm: LayerNorm
    @ModuleInfo(key: "value_head") var valueHead: Linear

    init(config: SearchlessChessConfig, seed: UInt64) {
        let key = MLXRandom.key(seed)
        _tokenEmbed.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.dModel)
        _actionEmbed.wrappedValue = Embedding(embeddingCount: config.actionVocabSize, dimensions: config.dModel)
        _posEmbed.wrappedValue = MLXRandom.normal([1, config.seqLen, config.dModel], dtype: .float32, key: key) * MLXArray(Float(0.02))
        _blocks.wrappedValue = (0 ..< config.numLayers).map { _ in SearchlessTransformerBlock(config: config) }
        _finalNorm.wrappedValue = LayerNorm(dimensions: config.dModel, eps: 1e-5)
        _valueHead.wrappedValue = Linear(config.dModel, config.returnBuckets)
        super.init()
    }

    func forward(fenTokens: MLXArray, actionTokens: MLXArray) -> MLXArray {
        let seq = concatenated([tokenEmbed(fenTokens), actionEmbed(actionTokens)], axis: 1).asType(.float32) + posEmbed
        var h = seq
        for block in blocks { h = block(h) }
        let lastH = finalNorm(h)[0..., h.dim(1) - 1, 0...]
        return MLX.softmax(valueHead(lastH), axis: -1)
    }
}

public final class SearchlessChessMLXNetwork {
    public let config: SearchlessChessConfig
    let model: SearchlessChessModule

    public init(config: SearchlessChessConfig, seed: UInt64 = 1) {
        self.config = config
        self.model = SearchlessChessModule(config: config, seed: seed)
    }

    public convenience init(url: URL, config: SearchlessChessConfig? = nil) throws {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw NativeChessModelError.fileNotFound(url.path)
        }
        let (arrays, meta) = try MLX.loadArraysAndMetadata(url: url)
        let resolved = try config ?? Self.resolveConfig(url: url, metadata: meta, arrays: arrays)
        self.init(config: resolved, seed: 1)
        for (key, _) in self.model.parameters().flattened() where arrays[key] == nil {
            throw NativeChessModelError.invalidTensor("Missing Searchless Chess tensor '\(key)'")
        }
        self.model.update(parameters: ModuleParameters.unflattened(arrays))
    }

    public static func saveSyntheticSafetensors(
        to url: URL, config: SearchlessChessConfig = SearchlessChessConfig(dModel: 16, numHeads: 2, numLayers: 1, ffnDim: 32), seed: UInt64 = 11
    ) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let network = SearchlessChessMLXNetwork(config: config, seed: seed)
        let tensors = Dictionary(uniqueKeysWithValues: network.model.parameters().flattened())
        let meta: [String: String] = [
            "vocab_size": String(config.vocabSize), "action_vocab_size": String(config.actionVocabSize),
            "seq_len": String(config.seqLen), "d_model": String(config.dModel),
            "num_heads": String(config.numHeads), "num_layers": String(config.numLayers),
            "ffn_dim": String(config.ffnDim), "return_buckets": String(config.returnBuckets),
            "policy_temperature": String(config.policyTemperature),
        ]
        try MLX.save(arrays: tensors, metadata: meta, url: url)
    }

    public func evaluate(position: Chess) throws -> NativeChessEvaluation {
        let legal = position.legalMovesUCI
        guard !legal.isEmpty else { throw NativeChessModelError.noLegalMoves }
        let fenIDs = SearchlessChessTokenizer.encodeFEN(position, vocabSize: config.vocabSize)
        var batchFEN = [Int32]()
        batchFEN.reserveCapacity(legal.count * SearchlessChessTokenizer.fenSequenceLength)
        var actionIDs = [Int32]()
        actionIDs.reserveCapacity(legal.count)
        for item in legal {
            batchFEN.append(contentsOf: fenIDs)
            actionIDs.append(SearchlessChessTokenizer.actionToken(forUCI: item.uci, fallbackAction: item.action, actionVocabSize: config.actionVocabSize))
        }
        let fenArr = MLXArray(batchFEN).reshaped(legal.count, SearchlessChessTokenizer.fenSequenceLength)
        let actArr = MLXArray(actionIDs).reshaped(legal.count, 1)
        let bucketProbs = model.forward(fenTokens: fenArr, actionTokens: actArr)
        let centers = MLXArray((0 ..< config.returnBuckets).map { (Float($0) + 0.5) / Float(config.returnBuckets) })
        let expectedWins = MLX.sum(bucketProbs * centers, axis: -1)
        eval(expectedWins)
        return try buildEvaluation(legal: legal, expectedWins: expectedWins.asArray(Float.self))
    }
}

extension SearchlessChessMLXNetwork {
    private func buildEvaluation(
        legal: [(action: Int, uci: String)], expectedWins: [Float]
    ) throws(NativeChessModelError) -> NativeChessEvaluation {
        let moveLogits = zip(legal, expectedWins).map { ($0.0.action, $0.0.uci, $0.1) }
        let chosen = try Lc0BoardEncoder.softmaxPolicyAndBest(logits: moveLogits, temperature: config.policyTemperature, seed: nil)
        let bestWin = max(Float(0), min(Float(1), expectedWins.max() ?? 0.5))
        let wdl = NativeChessWDL(win: bestWin * bestWin, draw: 2.0 * bestWin * (1.0 - bestWin), loss: (1.0 - bestWin) * (1.0 - bestWin))
        return NativeChessEvaluation(
            family: .searchlessChess, scoreCentipawns: wdl.centipawns, wdl: wdl,
            policyByAction: chosen.policyByAction, bestUCI: chosen.bestUCI, evaluatedNodes: legal.count
        )
    }

    private static func resolveConfig(
        url: URL, metadata: [String: String], arrays: [String: MLXArray]
    ) throws(NativeChessModelError) -> SearchlessChessConfig {
        let sibling = url.deletingLastPathComponent().appendingPathComponent("config.json")
        if FileManager.default.fileExists(atPath: sibling.path),
           let data = try? Data(contentsOf: sibling),
           let decoded = try? JSONDecoder().decode(SearchlessChessConfig.self, from: data) {
            return decoded
        }
        if let metaCfg = configFromMetadata(metadata) { return metaCfg }
        return try inferConfigFromTensors(arrays)
    }

    private static func configFromMetadata(_ metadata: [String: String]) -> SearchlessChessConfig? {
        guard let dModel = metadata["d_model"].flatMap(Int.init) else { return nil }
        var cfg = SearchlessChessConfig(
            dModel: dModel,
            numHeads: metadata["num_heads"].flatMap(Int.init) ?? max(1, dModel / 16),
            numLayers: metadata["num_layers"].flatMap(Int.init) ?? 1,
            ffnDim: metadata["ffn_dim"].flatMap(Int.init) ?? dModel * 2,
            returnBuckets: metadata["return_buckets"].flatMap(Int.init) ?? 128,
            policyTemperature: metadata["policy_temperature"].flatMap(Float.init) ?? 0.05
        )
        cfg.vocabSize = metadata["vocab_size"].flatMap(Int.init) ?? cfg.vocabSize
        cfg.actionVocabSize = metadata["action_vocab_size"].flatMap(Int.init) ?? cfg.actionVocabSize
        cfg.seqLen = metadata["seq_len"].flatMap(Int.init) ?? cfg.seqLen
        return cfg
    }

    private static func inferConfigFromTensors(_ arrays: [String: MLXArray]) throws(NativeChessModelError) -> SearchlessChessConfig {
        guard let tok = arrays["token_embed.weight"], let act = arrays["action_embed.weight"],
              let f1 = arrays["blocks.0.ffn1.weight"], let vh = arrays["value_head.weight"] else {
            throw .invalidTensor("Cannot infer Searchless Chess config from safetensors metadata or tensors")
        }
        let dModel = tok.dim(1)
        var layers = 0
        while arrays["blocks.\(layers).norm1.weight"] != nil { layers += 1 }
        var cfg = SearchlessChessConfig(
            dModel: dModel, numHeads: max(1, dModel / 16), numLayers: max(1, layers),
            ffnDim: f1.dim(0), returnBuckets: vh.dim(0)
        )
        cfg.vocabSize = tok.dim(0)
        cfg.actionVocabSize = act.dim(0)
        if let pos = arrays["pos_embed"] { cfg.seqLen = pos.dim(1) }
        return cfg
    }
}

extension SearchlessChessMLXNetwork {
    public func evaluateReference(position: Chess) throws -> NativeChessEvaluation {
        let legal = position.legalMovesUCI
        guard !legal.isEmpty else { throw NativeChessModelError.noLegalMoves }
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        func cpuArr(_ key: String) -> [Float] {
            guard let arr = flat[key] else { return [] }
            eval(arr)
            return arr.asArray(Float.self)
        }
        let d = config.dModel, seqLen = config.seqLen
        let fenIDs = SearchlessChessTokenizer.encodeFEN(position, vocabSize: config.vocabSize)
        let tokW = cpuArr("token_embed.weight"), actW = cpuArr("action_embed.weight"), pos = cpuArr("pos_embed")
        let fnG = cpuArr("final_norm.weight"), fnB = cpuArr("final_norm.bias")
        let vhW = cpuArr("value_head.weight"), vhB = cpuArr("value_head.bias")
        var expectedWins: [Float] = []
        expectedWins.reserveCapacity(legal.count)
        for item in legal {
            let actID = Int(SearchlessChessTokenizer.actionToken(forUCI: item.uci, fallbackAction: item.action, actionVocabSize: config.actionVocabSize))
            var h = [Float](repeating: 0, count: seqLen * d)
            for t in 0 ..< SearchlessChessTokenizer.fenSequenceLength {
                let tid = Int(fenIDs[t])
                for c in 0 ..< d { h[t * d + c] = tokW[tid * d + c] + pos[t * d + c] }
            }
            for c in 0 ..< d { h[(seqLen - 1) * d + c] = actW[actID * d + c] + pos[(seqLen - 1) * d + c] }
            for i in 0 ..< config.numLayers { h = cpuCausalBlock(h, prefix: "blocks.\(i)", cpuArr: cpuArr) }
            let normed = cpuLayerNormSeq(h, gamma: fnG, beta: fnB, seqLen: seqLen, d: d)
            let lastRow = Array(normed[(seqLen - 1) * d ..< seqLen * d])
            let probs = cpuSoftmax(cpuLinear(lastRow, w: vhW, b: vhB, outDim: config.returnBuckets))
            var win: Float = 0
            for bIdx in 0 ..< config.returnBuckets {
                win += probs[bIdx] * ((Float(bIdx) + 0.5) / Float(config.returnBuckets))
            }
            expectedWins.append(win)
        }
        return try buildEvaluation(legal: legal, expectedWins: expectedWins)
    }

    private func cpuCausalBlock(_ x: [Float], prefix: String, cpuArr: (String) -> [Float]) -> [Float] {
        let d = config.dModel, seqLen = config.seqLen, heads = max(1, config.numHeads), hd = d / heads
        let scale = 1.0 / Foundation.sqrt(Float(hd))
        let n1 = cpuLayerNormSeq(x, gamma: cpuArr("\(prefix).norm1.weight"), beta: cpuArr("\(prefix).norm1.bias"), seqLen: seqLen, d: d)
        var q = [Float](repeating: 0, count: seqLen * d), k = q, v = q, attOut = q
        let (qw, qb) = (cpuArr("\(prefix).attn.q_proj.weight"), cpuArr("\(prefix).attn.q_proj.bias"))
        let (kw, kb) = (cpuArr("\(prefix).attn.k_proj.weight"), cpuArr("\(prefix).attn.k_proj.bias"))
        let (vw, vb) = (cpuArr("\(prefix).attn.v_proj.weight"), cpuArr("\(prefix).attn.v_proj.bias"))
        for t in 0 ..< seqLen {
            let row = Array(n1[t * d ..< (t + 1) * d])
            q.replaceSubrange(t * d ..< (t + 1) * d, with: cpuLinear(row, w: qw, b: qb, outDim: d))
            k.replaceSubrange(t * d ..< (t + 1) * d, with: cpuLinear(row, w: kw, b: kb, outDim: d))
            v.replaceSubrange(t * d ..< (t + 1) * d, with: cpuLinear(row, w: vw, b: vb, outDim: d))
        }
        for hdIdx in 0 ..< heads {
            let off = hdIdx * hd
            for i in 0 ..< seqLen {
                let probs = cpuSoftmax((0 ... i).map { j -> Float in
                    var dot: Float = 0
                    for u in 0 ..< hd { dot += q[i * d + off + u] * k[j * d + off + u] }
                    return dot * scale
                })
                for u in 0 ..< hd {
                    var s: Float = 0
                    for j in 0 ... i { s += probs[j] * v[j * d + off + u] }
                    attOut[i * d + off + u] = s
                }
            }
        }
        let (ow, ob) = (cpuArr("\(prefix).attn.o_proj.weight"), cpuArr("\(prefix).attn.o_proj.bias"))
        var h1 = [Float](repeating: 0, count: seqLen * d)
        for t in 0 ..< seqLen {
            let proj = cpuLinear(Array(attOut[t * d ..< (t + 1) * d]), w: ow, b: ob, outDim: d)
            for c in 0 ..< d { h1[t * d + c] = x[t * d + c] + proj[c] }
        }
        let n2 = cpuLayerNormSeq(h1, gamma: cpuArr("\(prefix).norm2.weight"), beta: cpuArr("\(prefix).norm2.bias"), seqLen: seqLen, d: d)
        let (f1w, f1b) = (cpuArr("\(prefix).ffn1.weight"), cpuArr("\(prefix).ffn1.bias"))
        let (f2w, f2b) = (cpuArr("\(prefix).ffn2.weight"), cpuArr("\(prefix).ffn2.bias"))
        var h2 = h1
        for t in 0 ..< seqLen {
            let mid = cpuLinear(Array(n2[t * d ..< (t + 1) * d]), w: f1w, b: f1b, outDim: config.ffnDim).map {
                0.5 * $0 * (1.0 + Foundation.erff($0 * 0.70710678))
            }
            let out = cpuLinear(mid, w: f2w, b: f2b, outDim: d)
            for c in 0 ..< d { h2[t * d + c] += out[c] }
        }
        return h2
    }

    private func cpuLayerNormSeq(_ x: [Float], gamma: [Float], beta: [Float], seqLen: Int, d: Int) -> [Float] {
        var out = [Float](repeating: 0, count: x.count)
        for t in 0 ..< seqLen {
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
