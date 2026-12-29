import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum MACaQTargetMode: Sendable, Equatable {
    case affine(bits: Int, groupSize: Int)
    case learnedLevels(groupSize: Int)
    case vectorCodebook(codebookSize: Int, groupSize: Int)
    case vectorCodebookV2(layout: MACaQVQLayout)
    case mxfp4

    package var bits: Int {
        switch self {
        case .affine(let bits, _): bits
        case .learnedLevels, .vectorCodebook, .vectorCodebookV2, .mxfp4: 4
        }
    }

    package var groupSize: Int {
        switch self {
        case .affine(_, let groupSize), .learnedLevels(let groupSize), .vectorCodebook(_, let groupSize): groupSize
        case .vectorCodebookV2: 64
        case .mxfp4: 32
        }
    }

    package var quantizationMode: QuantizationMode {
        switch self {
        case .affine, .learnedLevels, .vectorCodebook, .vectorCodebookV2: .affine
        case .mxfp4: .mxfp4
        }
    }

    package var label: String {
        switch self {
        case .affine(let bits, let groupSize): "affine:\(bits):\(groupSize)"
        case .learnedLevels(let groupSize): "lv:4:\(groupSize)"
        case .vectorCodebook(let cbSize, let groupSize): "vq:\(cbSize):\(groupSize)"
        case .vectorCodebookV2(let layout): "vq:\(layout.rawValue)"
        case .mxfp4: "mxfp4"
        }
    }

    package static func parse(_ raw: String) throws(WeightConverter.Failure) -> MACaQTargetMode {
        if raw == "mxfp4" { return .mxfp4 }
        if raw == "lv" || raw == "macaq-lv" { return .learnedLevels(groupSize: 64) }
        if raw == "vq" || raw == "macaq-vq" { return .vectorCodebook(codebookSize: VectorCodebookMetal.defaultCodebookSize, groupSize: 64) }
        let parts = raw.split(separator: ":")
        if (parts.first == "lv" || parts.first == "macaq-lv"),
           (parts.count == 2 || (parts.count == 3 && parts[1] == "4")),
           let group = Int(parts.last!), [32, 64, 128].contains(group) {
            return .learnedLevels(groupSize: group)
        }
        if let vq = parseVectorCodebook(parts) { return vq }
        guard parts.count == 3, parts[0] == "affine",
              let bits = Int(parts[1]), [2, 3, 4].contains(bits),
              let group = Int(parts[2]), [32, 64, 128].contains(group)
        else {
            throw .options("--experimental-macaq takes affine:<2|3|4>:<32|64|128>, lv:4:<32|64|128>, vq:<codebook>:<32|64|128>, or mxfp4, got '\(raw)'")
        }
        return .affine(bits: bits, groupSize: group)
    }

    private static func parseVectorCodebook(_ parts: [Substring]) -> MACaQTargetMode? {
        if parts.count == 3, parts[0] == "macaq", parts[1] == "vq", let layout = parseV2Layout(parts[2]) {
            return .vectorCodebookV2(layout: layout)
        }
        guard parts.first == "vq" || parts.first == "macaq-vq" else { return nil }
        if parts.count == 2, let layout = parseV2Layout(parts[1]) {
            return .vectorCodebookV2(layout: layout)
        }
        if parts.count == 2, let val = Int(parts[1]) {
            if [32, 64, 128].contains(val) {
                return .vectorCodebook(codebookSize: VectorCodebookMetal.defaultCodebookSize, groupSize: val)
            }
            if (16 ... VectorCodebookMetal.maxCodebookSize).contains(val) {
                return .vectorCodebook(codebookSize: val, groupSize: 64)
            }
        }
        if parts.count == 3, let cb = Int(parts[1]), let group = Int(parts[2]),
           (16 ... VectorCodebookMetal.maxCodebookSize).contains(cb),
           [32, 64, 128].contains(group) {
            return .vectorCodebook(codebookSize: cb, groupSize: group)
        }
        return nil
    }

    private static func parseV2Layout(_ token: Substring) -> MACaQVQLayout? {
        switch token {
        case "u8", "single_u8": .singleU8
        case "r2", "residual_2x8": .residual2x8
        case "d2", "dim2_u8": .dim2U8
        case "s8", "sign4_u8": .sign4U8
        case "s9", "sign4_u9": .sign4U9
        case "u16", "single_u16": .singleU16
        default: nil
        }
    }
}

package struct MACaQConfig: Sendable, Equatable {
    package var calibrationBatches = 8
    package var calibrationSeqLen = 256
    package var blockGroupSize = 8
    package var maxHessianBytes = 2_400_000_000
    package var maxFlipIterations = 128
    package var pvPolishSteps = 2
    package var ridge: Float = 1.0
    package var alpha: Float = 0.75
    package var hadamardBlock = 64
    package var groupSize: Int? = nil
    package var minExpertTokens = 8
    package var maxSwitchSamples = 512
    package var screenMXFP4 = true

    package init() {}
}

package struct MACaQSummary: Sendable, Equatable {
    package var refinedLayers: Int
    package var totalFlips: Int
    package var calibrationTokens: Int
    package var meanLossRatio: Float
    package var rewrittenTensors: Int
    package var wallSeconds: Double

    package init(
        refinedLayers: Int,
        totalFlips: Int,
        calibrationTokens: Int,
        meanLossRatio: Float,
        rewrittenTensors: Int = 0,
        wallSeconds: Double
    ) {
        self.refinedLayers = refinedLayers
        self.totalFlips = totalFlips
        self.calibrationTokens = calibrationTokens
        self.meanLossRatio = meanLossRatio
        self.rewrittenTensors = rewrittenTensors
        self.wallSeconds = wallSeconds
    }
}

final class MACaQHessianBox {
    static let maxBufferedBytes = 64 * 1024 * 1024
    static let maxBufferedChunks = 128

    let inFeatures: Int
    private var chunks: [MLXArray] = []
    private var bufferedRows = 0
    private var accumulatedXXT: MLXArray?
    var tokenCount = 0

    var sumXXT: MLXArray {
        flush()
        return accumulatedXXT ?? MLXArray.zeros([inFeatures, inFeatures], dtype: .float32)
    }

    init(inFeatures: Int) {
        self.inFeatures = inFeatures
    }

    func record(_ x: MLXArray) {
        let rows = inFeatures > 0 ? x.size / inFeatures : 0
        guard rows > 0 else { return }
        let flat = x.reshaped(rows, inFeatures)
        chunks.append(flat)
        bufferedRows += rows
        tokenCount += rows
        let bytes = bufferedRows * inFeatures * flat.dtype.size
        if bytes >= Self.maxBufferedBytes || chunks.count >= Self.maxBufferedChunks {
            flush()
        }
    }

    func settlePendingChunks() {
        guard !chunks.isEmpty else { return }
        eval(chunks)
    }

    func meanHessian() -> MLXArray? {
        guard tokenCount > 0 else { return nil }
        flush()
        guard let sum = accumulatedXXT else { return nil }
        let meanH = sum * (Float(1.0) / Float(tokenCount))
        eval(meanH)
        return meanH
    }

    func reset() {
        chunks.removeAll(keepingCapacity: false)
        bufferedRows = 0
        accumulatedXXT = nil
    }

    private func flush() {
        guard !chunks.isEmpty else { return }
        let batch = chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 0)
        let xf = batch.asType(.float32)
        let contrib = matmul(xf.T, xf)
        let next = accumulatedXXT.map { $0 + contrib } ?? contrib
        eval(next)
        accumulatedXXT = next
        chunks.removeAll(keepingCapacity: false)
        bufferedRows = 0
    }
}

struct MACaQHessianCache {
    private var boxes: [String: MACaQHessianBox]
    private var remaining: [String: Int] = [:]
    private var materialized: [String: MLXArray] = [:]

    init(boxes: [String: MACaQHessianBox], targets: [MACaQRefiner.LinearEntry]) {
        self.boxes = boxes
        for item in targets {
            remaining[item.groupKey, default: 0] += 1
        }
    }

    mutating func resolve(for item: MACaQRefiner.LinearEntry) -> MLXArray? {
        if let existing = materialized[item.groupKey] {
            return existing
        }
        guard let box = boxes[item.groupKey], let h = box.meanHessian() else {
            return nil
        }
        materialized[item.groupKey] = h
        return h
    }

    mutating func release(_ item: MACaQRefiner.LinearEntry) {
        let left = (remaining[item.groupKey] ?? 1) - 1
        if left > 0 {
            remaining[item.groupKey] = left
            return
        }
        remaining.removeValue(forKey: item.groupKey)
        materialized.removeValue(forKey: item.groupKey)
        boxes[item.groupKey]?.reset()
        boxes.removeValue(forKey: item.groupKey)
        if item.inFeatures >= 8192 {
            Memory.clearCache()
        }
    }
}

final class MACaQLinearTap: Linear {
    let wrapped: Module
    let box: MACaQHessianBox

    init(wrapping module: Module, box: MACaQHessianBox) {
        self.wrapped = module
        self.box = box
        super.init(weight: MLXArray.zeros([1, 1], dtype: .float16), bias: nil)
        freeze()
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        box.record(x)
        if let nf4 = wrapped as? NF4Linear { return nf4(x) }
        if let ql = wrapped as? QuantizedLinear { return ql(x) }
        if let lin = wrapped as? Linear { return lin(x) }
        preconditionFailure("Unsupported MACaQ tapped Linear: \(type(of: wrapped))")
    }
}

final class MACaQSwitchReservoir {
    let inFeatures: Int
    let numExperts: Int
    let maxRows: Int
    var routedByExpert: [[MLXArray]]
    var countsByExpert: [Int]
    var pool: [MLXArray] = []
    var poolCount = 0

    init(inFeatures: Int, numExperts: Int, maxRows: Int) {
        self.inFeatures = inFeatures
        self.numExperts = numExperts
        self.maxRows = maxRows
        self.routedByExpert = Array(repeating: [], count: numExperts)
        self.countsByExpert = Array(repeating: 0, count: numExperts)
    }

    func record(_ x: MLXArray, indices: MLXArray) {
        guard inFeatures > 0, x.size >= inFeatures, indices.size > 0 else { return }
        let xRows = x.size / inFeatures
        let xFlat = x.reshaped(xRows, inFeatures).asType(.bfloat16)
        let idxFlat = indices.reshaped(-1).asType(.int32)
        eval(xFlat, idxFlat)
        if poolCount < 128 {
            let take = min(xRows, 128 - poolCount)
            pool.append(xFlat[0 ..< take])
            poolCount += take
        }
        let ids = idxFlat.asArray(Int32.self)
        if xRows == ids.count {
            appendDirect(xFlat: xFlat, ids: ids)
        } else if indices.ndim >= 2, xRows * indices.dim(-1) == ids.count {
            appendBroadcast(xFlat: xFlat, ids: ids, topK: indices.dim(-1))
        }
    }

    private func appendDirect(xFlat: MLXArray, ids: [Int32]) {
        for (rowIdx, rawExp) in ids.enumerated() {
            let e = Int(rawExp)
            guard e >= 0, e < numExperts, countsByExpert[e] < maxRows else { continue }
            routedByExpert[e].append(xFlat[rowIdx ..< (rowIdx + 1)])
            countsByExpert[e] += 1
        }
    }

    private func appendBroadcast(xFlat: MLXArray, ids: [Int32], topK: Int) {
        let tokens = ids.count / max(1, topK)
        for t in 0 ..< tokens {
            for k in 0 ..< topK {
                let e = Int(ids[t * topK + k])
                guard e >= 0, e < numExperts, countsByExpert[e] < maxRows else { continue }
                routedByExpert[e].append(xFlat[t ..< (t + 1)])
                countsByExpert[e] += 1
            }
        }
    }

    func expertHessian(expert: Int, minTokens: Int, routerWeight: MLXArray?) -> MLXArray? {
        if expert >= 0, expert < numExperts, countsByExpert[expert] >= minTokens {
            let cat = concatenated(routedByExpert[expert], axis: 0).asType(.float32)
            let h = matmul(cat.T, cat) * (Float(1.0) / Float(max(1, cat.dim(0))))
            eval(h)
            return h
        }
        guard !pool.isEmpty else { return nil }
        let xp = concatenated(pool, axis: 0).asType(.float32)
        let rows = xp.dim(0)
        if let rw = routerWeight, rw.ndim == 2, rw.dim(0) == numExperts, rw.dim(1) == inFeatures {
            let probs = softmax(matmul(xp, rw.asType(.float32).T), axis: -1)[0..., expert]
            let total = maximum(probs.sum(), Float(1e-12))
            let weights = sqrt(probs * (Float(rows) / total)).expandedDimensions(axis: 1)
            let xw = xp * weights
            let h = matmul(xw.T, xw) * (Float(1.0) / Float(max(1, rows)))
            eval(h)
            return h
        }
        let h = matmul(xp.T, xp) * (Float(1.0) / Float(max(1, rows)))
        eval(h)
        return h
    }
}

final class MACaQSwitchTap: SwitchLinear {
    let wrapped: Module
    let reservoir: MACaQSwitchReservoir

    init(wrapping module: Module, reservoir: MACaQSwitchReservoir) {
        self.wrapped = module
        self.reservoir = reservoir
        let dummy = MLXArray.zeros([1, 1, 1], dtype: .float16)
        super.init(inputDims: 1, outputDims: 1, numExperts: 1, weight: dummy, bias: nil)
        freeze()
    }

    override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        reservoir.record(x, indices: indices)
        if let nf4 = wrapped as? NF4SwitchLinear { return nf4(x, indices, sortedIndices: sortedIndices) }
        if let msw = wrapped as? MACaQSwitchLinear { return msw(x, indices, sortedIndices: sortedIndices) }
        if let qsw = wrapped as? QuantizedSwitchLinear { return qsw(x, indices, sortedIndices: sortedIndices) }
        if let sw = wrapped as? SwitchLinear { return sw(x, indices, sortedIndices: sortedIndices) }
        preconditionFailure("Unsupported MACaQ tapped SwitchLinear: \(type(of: wrapped))")
    }
}

package enum MACaQRefiner {
    struct BlockTargets {
        var linears: [LinearEntry]
        var switches: [SwitchEntry]
    }
    struct LinearEntry {
        var path: String
        var groupKey: String
        var module: Module
        var outFeatures: Int
        var inFeatures: Int
    }

    struct SwitchEntry {
        var path: String
        var routerPath: String
        var module: Module
        var numExperts: Int
        var outFeatures: Int
        var inFeatures: Int
    }

    static func blockKey(_ path: String) -> String? {
        guard !path.contains("vision"), !path.contains("audio") else { return nil }
        let parts = path.split(separator: ".")
        guard let at = parts.firstIndex(of: "layers") ?? parts.firstIndex(of: "blocks"),
              at + 1 < parts.count, Int(parts[at + 1]) != nil
        else { return nil }
        return parts[0 ... (at + 1)].joined(separator: ".")
    }

    private static func moduleInFeatures(_ mod: Module) -> Int? {
        if let ql = mod as? QuantizedLinear {
            return (ql.weight.dim(1) * 32) / max(1, ql.bits)
        }
        if let nf4 = mod as? NF4Linear {
            return nf4.shape.1
        }
        if let lin = mod as? Linear, type(of: mod) == Linear.self {
            return lin.shape.1
        }
        return nil
    }

    private static func blockKeySortOrder(_ lhs: String, _ rhs: String) -> Bool {
        let lParts = lhs.split(separator: ".")
        let rParts = rhs.split(separator: ".")
        let lNum = lParts.last.flatMap { Int($0) } ?? 0
        let rNum = rParts.last.flatMap { Int($0) } ?? 0
        let lPrefix = lParts.dropLast().joined(separator: ".")
        let rPrefix = rParts.dropLast().joined(separator: ".")
        if lPrefix != rPrefix { return lPrefix < rPrefix }
        if lNum != rNum { return lNum < rNum }
        return lhs < rhs
    }

    static func groupedBlockKeys(in root: Module, stepSize: Int, maxHessianBytes: Int = 3_600_000_000) -> [[String]] {
        var widthsByBlock: [String: Set<String>] = [:]
        var bufBytesByBlock: [String: Int] = [:]
        var peakByBlock: [String: Int] = [:]
        for (path, mod) in root.namedModules() {
            guard let bKey = blockKey(path), !isExcludedTargetPath(path),
                  let inF = moduleInFeatures(mod) else { continue }
            let gKey = QTIPQuantizer.sharedInputGroupKey(path: path, inFeatures: inF, sharedMoERHT: false)
            if widthsByBlock[bKey, default: []].insert(gKey).inserted {
                let hBytes = inF * inF * 4
                bufBytesByBlock[bKey, default: 0] += min(hBytes, MACaQHessianBox.maxBufferedBytes)
                peakByBlock[bKey] = max(peakByBlock[bKey] ?? 0, hBytes)
            }
        }
        let blocks = Array(Set(root.namedModules().compactMap { blockKey($0.0) }).sorted(by: blockKeySortOrder))
        let maxStep = max(1, stepSize)
        var groups: [[String]] = []
        var cur: [String] = []
        var curBufBytes = 0
        var curPeak = 0
        for b in blocks {
            let cost = bufBytesByBlock[b] ?? 0
            let nextPeak = max(curPeak, peakByBlock[b] ?? 0)
            if !cur.isEmpty, cur.count >= maxStep || (curBufBytes + cost + nextPeak > maxHessianBytes) {
                groups.append(cur)
                cur = []
                curBufBytes = 0
                curPeak = 0
            }
            cur.append(b)
            curBufBytes += cost
            curPeak = max(curPeak, peakByBlock[b] ?? 0)
        }
        if !cur.isEmpty { groups.append(cur) }
        return groups
    }

    static func groupedBlocks(in root: Module, stepSize: Int, maxHessianBytes: Int = 3_600_000_000) -> [[Int]] {
        var widthsByBlock: [Int: Set<String>] = [:]
        var bytesByBlock: [Int: Int] = [:]
        for (path, mod) in root.namedModules() {
            guard let bIdx = PVTuner.textBlockIndex(path), !isExcludedTargetPath(path),
                  let inF = moduleInFeatures(mod) else { continue }
            let gKey = QTIPQuantizer.sharedInputGroupKey(path: path, inFeatures: inF, sharedMoERHT: false)
            if widthsByBlock[bIdx, default: []].insert(gKey).inserted {
                bytesByBlock[bIdx, default: 0] += inF * inF * 4
            }
        }
        let blocks = Array(Set(root.namedModules().compactMap { PVTuner.textBlockIndex($0.0) }).sorted())
        let maxStep = max(1, stepSize)
        var groups: [[Int]] = []
        var cur: [Int] = []
        var curBytes = 0
        for b in blocks {
            let cost = bytesByBlock[b] ?? 0
            if !cur.isEmpty, cur.count >= maxStep || (curBytes + cost > maxHessianBytes) {
                groups.append(cur)
                cur = []
                curBytes = 0
            }
            cur.append(b)
            curBytes += cost
        }
        if !cur.isEmpty { groups.append(cur) }
        return groups
    }

    static func routerWeight(in root: Module, for switchPath: String) -> MLXArray? {
        let parts = switchPath.split(separator: ".")
        var candidates: [String] = []
        if let blockIdx = parts.lastIndex(where: { ["mlp", "moe", "feed_forward", "mixer"].contains($0) }) {
            let prefix = parts[0 ... blockIdx].joined(separator: ".")
            candidates.append(contentsOf: ["\(prefix).gate", "\(prefix).router"])
        }
        if let expIdx = parts.lastIndex(where: { $0 == "experts" }) {
            let parentPrefix = expIdx > 0 ? parts[0 ..< expIdx].joined(separator: ".") + "." : ""
            candidates.append(contentsOf: ["\(parentPrefix)router", "\(parentPrefix)gate"])
        }
        guard !candidates.isEmpty else { return nil }
        let named = Dictionary(root.namedModules(), uniquingKeysWith: { a, _ in a })
        for cand in candidates {
            guard let mod = named[cand] else { continue }
            if let nf4 = mod as? NF4Linear {
                return NF4Metal.dequantized(nf4.weight, scales: nf4.scales, groupSize: nf4.groupSize)
            }
            if let ql = mod as? QuantizedLinear {
                return QTIPQuantizer.extractDenseWeight(ql).weight
            }
            if type(of: mod) == Linear.self, let lin = mod as? Linear {
                return lin.weight
            }
            let flat = Dictionary(uniqueKeysWithValues: mod.parameters().flattened())
            if let w = flat["weight"], w.ndim == 2 { return w }
        }
        return nil
    }

    static func captureBlockHessians(
        model: any LanguageModel,
        root: Module,
        targets: BlockTargets,
        batches: [[Int32]],
        maxSwitchRows: Int
    ) throws -> (linear: [String: MACaQHessianBox], switches: [String: MACaQSwitchReservoir]) {
        var linearBoxes: [String: MACaQHessianBox] = [:]
        var switchBoxes: [String: MACaQSwitchReservoir] = [:]
        var swapped: [(String, Module)] = []
        defer {
            for (path, orig) in swapped { try? PVTuner.swapModule(path, with: orig, in: root) }
        }
        var tappedGroups: Set<String> = []
        for item in targets.linears where tappedGroups.insert(item.groupKey).inserted {
            let box = MACaQHessianBox(inFeatures: item.inFeatures)
            linearBoxes[item.groupKey] = box
            try PVTuner.swapModule(item.path, with: MACaQLinearTap(wrapping: item.module, box: box), in: root)
            swapped.append((item.path, item.module))
        }
        for item in targets.switches {
            let res = MACaQSwitchReservoir(
                inFeatures: item.inFeatures, numExperts: item.numExperts, maxRows: maxSwitchRows)
            switchBoxes[item.path] = res
            try PVTuner.swapModule(item.path, with: MACaQSwitchTap(wrapping: item.module, reservoir: res), in: root)
            swapped.append((item.path, item.module))
        }
        guard !swapped.isEmpty else { return ([:], [:]) }
        for tokens in batches where !tokens.isEmpty {
            let out = model(LMInput.Text(tokens: MLXArray(tokens)[.newAxis]), cache: nil, state: nil)
            eval(out.logits)
            for box in linearBoxes.values { box.settlePendingChunks() }
        }
        return (linearBoxes, switchBoxes)
    }
}

extension MACaQRefiner {
    private static let excludedLeafNames: Set<Substring> = [
        "a_proj", "b_proj", "rda_w_proj", "attn_res_proj", "mlp_res_proj", "res_proj",
        "shared_expert_gate", "in_proj_ba", "block_inject_weight",
        "expert_bias", "q_conv1d", "k_conv1d", "v_conv1d", "o_norm", "dt_bias", "A_log",
    ]

    private static let excludedInProjSuffixes = ["in_proj_b", "in_proj_a", "in_proj_ba"]
    private static let excludedPrefixes = [
        "visual.", "vision_tower.", "audio_tower.", "embed_vision.", "embed_audio.",
        "sparse_copy_bypass.", "l0_bridge.", "l1_bridge.", "loop_adaln.", "block_attn_res.",
        "encoder_engram_", "decoder_engram_", "hc_trunk_",
    ]
    private static let excludedContains = [
        ".ple_embedding.ngram_embedding", ".visual.", ".vision_tower.", ".audio_tower.",
        ".sparse_copy_bypass.", ".l0_bridge.", ".l1_bridge.",
        ".loop_adaln.", ".block_attn_res.", ".encoder_engram_", ".decoder_engram_", ".hc_trunk_",
    ]

    static func isExcludedTargetPath(_ path: String) -> Bool {
        let clean = path.hasSuffix(".weight") ? String(path.dropLast(".weight".count)) : path
        if HNetRoutingCore.isProtectedHNetWeightKey(clean)
            || HNetQuantizationPolicy.preservedSubstrings.contains(where: { clean.contains($0) }) {
            return true
        }
        if HYV4FlashConverterPolicyCore.isProtectedWeightKey(clean) { return true }
        if MoERWPipeline.isRouterPath(clean) || excludedInProjSuffixes.contains(where: clean.hasSuffix) {
            return true
        }
        if excludedPrefixes.contains(where: clean.hasPrefix) || excludedContains.contains(where: clean.contains) {
            return true
        }
        guard let leaf = clean.split(separator: ".").last else { return false }
        return excludedLeafNames.contains(leaf)
    }
}
