import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct DF2PTensorEntry: Sendable, Equatable {
    public let name: String
    public let dtype: String
    public let rows: Int
    public let cols: Int
    public let offset: Int
    public let bytes: Int
}

public struct DF2PIndex: Sendable, Equatable {
    public let metadata: [String: String]
    public let tensors: [DF2PTensorEntry]
    public let dataBaseOffset: Int
}

public enum DFlash2PackLoader {
    public static let magicBytes: [UInt8] = [0x44, 0x46, 0x32, 0x50]

    public static func defaultCachePackURL() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appending(component: ".cache")
            .appending(component: "basalt")
            .appending(component: "dflash2")
            .appending(component: "dflash2-q4_0-sel4.pack")
    }

    public static func defaultCacheDraftVocabURL() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appending(component: ".cache")
            .appending(component: "basalt")
            .appending(component: "dflash2")
            .appending(component: "qwen4-draft-vocab-85k.bin")
    }

    public static func parseIndex(data: Data) throws(BasaltError) -> DF2PIndex {
        guard data.count >= 12, Array(data.prefix(4)) == magicBytes else {
            throw .weightsCorrupted(path: "dflash2.pack", reason: "Not a valid DF2P binary pack")
        }
        let raw = data.bytes
        let version = UInt32(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: 4, as: UInt32.self))
        guard version == 1 else {
            throw .weightsCorrupted(path: "dflash2.pack", reason: "Unsupported DF2P version \(version)")
        }
        let indexLen = Int(UInt32(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: 8, as: UInt32.self)))
        guard indexLen > 0, 12 + indexLen <= data.count else {
            throw .weightsCorrupted(path: "dflash2.pack", reason: "Invalid DF2P index length \(indexLen)")
        }
        let textData = data[12 ..< (12 + indexLen)]
        guard let text = String(data: textData, encoding: .utf8) else {
            throw .weightsCorrupted(path: "dflash2.pack", reason: "DF2P index is not valid UTF-8")
        }
        var meta: [String: String] = [:]
        var tensors: [DF2PTensorEntry] = []
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let parts = rawLine.split(separator: " ", omittingEmptySubsequences: true)
            guard let tag = parts.first else { continue }
            if tag == "cfg", parts.count >= 3 {
                meta[String(parts[1])] = String(parts[2])
            } else if tag == "t", parts.count >= 7,
                      let rows = Int(parts[3]),
                      let cols = Int(parts[4]),
                      let off = Int(parts[5]),
                      let byteLen = Int(parts[6]) {
                tensors.append(DF2PTensorEntry(
                    name: String(parts[1]),
                    dtype: String(parts[2]),
                    rows: rows,
                    cols: cols,
                    offset: off,
                    bytes: byteLen
                ))
            }
        }
        return DF2PIndex(metadata: meta, tensors: tensors, dataBaseOffset: 12 + indexLen)
    }

    public static func makeConfig(from index: DF2PIndex, targetHiddenSize: Int) -> DFlash2Config {
        let m = index.metadata
        let hidden = Int(m["hidden"] ?? "") ?? max(64, targetHiddenSize)
        let layers = Int(m["layers"] ?? "") ?? 5
        let heads = Int(m["heads"] ?? "") ?? max(1, hidden / 128)
        let kvHeads = Int(m["kv_heads"] ?? "") ?? heads
        let inter = Int(m["inter"] ?? "") ?? (hidden * 3)
        let window = Int(m["window"] ?? "") ?? 2048
        let block = Int(m["block"] ?? "") ?? 8
        let maskToken = Int(m["mask_token"] ?? "") ?? 0
        let convGroup = Int(m["conv_group"] ?? "") ?? 0
        let rank = Int(m["rank"] ?? "") ?? 0
        let topK = Int(m["top_k"] ?? "") ?? 16
        let vocab = Int(m["vocab"] ?? "") ?? 0
        let taps = (m["taps"] ?? "").split(separator: ",").compactMap { Int($0) }
        var cfg = DFlash2Config(
            hiddenSize: hidden,
            numHiddenLayers: layers,
            numAttentionHeads: heads,
            blockSize: block,
            maskTokenId: maskToken,
            targetLayerIds: taps.isEmpty ? [0] : taps
        )
        cfg.targetHiddenSize = max(1, targetHiddenSize)
        cfg.numKeyValueHeads = max(1, kvHeads)
        cfg.intermediateSize = max(1, inter)
        cfg.attentionWindow = max(1, window)
        cfg.ringSize = max(cfg.attentionWindow + 16, 2064)
        if let eps = Float(m["eps"] ?? "") { cfg.rmsNormEps = eps }
        if let theta = Float(m["rope_theta"] ?? "") { cfg.ropeTheta = theta }
        cfg.tapStyle = .blockInput
        if convGroup > 0 {
            cfg.convGroupSize = convGroup
            cfg.useDynamicConv = true
        }
        if rank > 0, vocab > 0 {
            cfg.selectorRank = rank
            cfg.selectorTopK = topK
            cfg.selectorVocabSize = vocab
            cfg.useCandidateSelector = true
        }
        return cfg
    }

    private static func validatePackSelectorMetadata(
        index: DF2PIndex,
        config: DFlash2Config,
        url: URL
    ) throws(BasaltError) {
        let m = index.metadata
        let rawRank = m["rank"]
        let rawVocab = m["vocab"]
        let rawTopK = m["top_k"]
        guard rawRank != nil || rawVocab != nil || rawTopK != nil || config.useCandidateSelector else {
            return
        }
        let rank: Int
        if let rawRank {
            guard let parsed = Int(rawRank) else {
                throw .weightsCorrupted(path: url.path, reason: "Invalid DF2P selector rank '\(rawRank)'")
            }
            rank = parsed
        } else {
            rank = 0
        }
        let vocab: Int
        if let rawVocab {
            guard let parsed = Int(rawVocab) else {
                throw .weightsCorrupted(path: url.path, reason: "Invalid DF2P selector vocab '\(rawVocab)'")
            }
            vocab = parsed
        } else {
            vocab = 0
        }
        let topK: Int
        if let rawTopK {
            guard let parsed = Int(rawTopK) else {
                throw .weightsCorrupted(path: url.path, reason: "Invalid DF2P selector top_k '\(rawTopK)'")
            }
            topK = parsed
        } else {
            topK = config.selectorTopK
        }
        guard rank != 0 || vocab != 0 || config.useCandidateSelector else { return }
        do {
            try DFlash2CandidateSelector.validateSpec(
                rank: rank,
                vocabSize: vocab,
                topK: topK,
                hiddenSize: config.hiddenSize
            )
        } catch {
            throw .weightsCorrupted(path: url.path, reason: error.localizedDescription)
        }
    }
}

extension DFlash2PackLoader {
    public static func loadDraftModel(
        from url: URL,
        targetHiddenSize: Int,
        weightDType: DType = .bfloat16
    ) throws(BasaltError) -> DFlash2DraftModel {
        let data: Data
        do {
            data = try Data(contentsOf: url, options: [.mappedIfSafe])
        } catch {
            throw .weightsCorrupted(path: url.path, reason: error.localizedDescription)
        }
        let index = try parseIndex(data: data)
        try preflightPackMetadata(index: index, targetHiddenSize: targetHiddenSize, url: url)
        let config = makeConfig(from: index, targetHiddenSize: targetHiddenSize)
        try validatePackSelectorMetadata(index: index, config: config, url: url)
        try validatePackTensorsAndFC(index: index, config: config, targetHiddenSize: targetHiddenSize, dataCount: data.count, url: url)
        let draft = DFlash2DraftModel(config)
        let decoded = try decodePackTensors(index: index, data: data, weightDType: weightDType, url: url)
        FlintModel.quantizeModulesMatchingPackedWeights(in: draft, weights: decoded.weights)
        do {
            try draft.update(parameters: ModuleParameters.unflattened(decoded.weights), verify: [.noUnusedKeys])
        } catch {
            throw .weightsCorrupted(path: url.path, reason: "DF2P weight apply failed: \(error.localizedDescription)")
        }
        if let predQ4 = decoded.predQ4, let succQ4 = decoded.succQ4, let selector = draft.candidateSelector {
            selector.setQ4Codebooks(predecessorQ4: predQ4, successorQ4: succQ4)
        }
        eval(draft)
        let q4Codebooks = [decoded.predQ4, decoded.succQ4].compactMap { $0 }
        if !q4Codebooks.isEmpty { eval(q4Codebooks) }
        if !decoded.mmaMatrices.isEmpty {
            draft.installMMAPack(DFlash2MMAPack(layerMatrices: decoded.mmaMatrices))
        }
        Stream.defaultStream.synchronize()
        return draft
    }

    static func loadSidecarDrafter(
        packURL: URL,
        target: any LanguageModel,
        draftVocabURL: URL? = nil,
        useSmallM: Bool = false,
        draftMinConfidence: Float = 0.0
    ) throws(BasaltError) -> (drafter: any MTPDrafterModel, source: URL) {
        guard let targetHidden = inferredHiddenSize(for: target) else {
            throw .modelConfigurationInvalid(
                path: packURL.path,
                reason: "Unable to infer target hidden_size for DF2P pack \(packURL.lastPathComponent)"
            )
        }
        let draft = try loadDraftModel(from: packURL, targetHiddenSize: targetHidden)
        draft.draftMinConfidence = draftMinConfidence
        let shortlist = loadShortlist(packURL: packURL, draftVocabURL: draftVocabURL, target: target)
        let adapter = DFlashSidecarAdapter(draftModel: draft, targetHiddenSize: targetHidden, shortlist: shortlist)
        DFlashSidecarAdapter.attachTargetConfiguration(draft.config, to: target)
        if useSmallM && BasaltEnvironment.processValues["BASALT_DISABLE_SMALLM_KERNEL"] != "1" {
            SmallMQuantizedLinear.install(in: target)
            SmallMQuantizedLinear.install(in: draft)
            if let shortlistHead = shortlist?.draftHead { SmallMQuantizedLinear.install(in: shortlistHead) }
        }
        return (GreedyDraftingMTPDrafter(adapter), packURL)
    }

    private static func loadShortlist(
        packURL: URL,
        draftVocabURL: URL?,
        target: any LanguageModel
    ) -> DraftShortlistVocabulary? {
        let fallback = packURL.deletingLastPathComponent().appending(component: "qwen4-draft-vocab-85k.bin")
        let candidate = draftVocabURL ?? fallback
        guard FileManager.default.fileExists(atPath: candidate.path) else { return nil }
        return DFlashSidecarAdapter.loadShortlist(from: candidate, target: target, requantizeBits: 8)
    }
}

extension DFlash2PackLoader {
    private static func decodePackTensors(
        index: DF2PIndex, data: Data, weightDType: DType, url: URL
    ) throws(BasaltError) -> (weights: [String: MLXArray], predQ4: MLXArray?, succQ4: MLXArray?, mmaMatrices: [String: DFlash2FragmentMatrix]) {
        var weights: [String: MLXArray] = [:]
        weights.reserveCapacity(index.tensors.count * 3)
        var predQ4: MLXArray?
        var succQ4: MLXArray?
        var mmaMatrices: [String: DFlash2FragmentMatrix] = [:]
        for entry in index.tensors {
            let (start, sOv) = index.dataBaseOffset.addingReportingOverflow(entry.offset)
            let (end, eOv) = start.addingReportingOverflow(entry.bytes)
            guard !sOv, !eOv, start >= index.dataBaseOffset, entry.bytes >= 0, end <= data.count else {
                throw .weightsCorrupted(path: url.path, reason: "Out-of-bounds tensor \(entry.name)")
            }
            let slice = data[start ..< end]
            if entry.dtype == "q4_0", entry.name == "candidate_selector.predecessor_codebook" {
                predQ4 = rawQ4Array(slice: slice, rows: entry.rows, cols: entry.cols); continue
            }
            if entry.dtype == "q4_0", entry.name == "candidate_selector.successor_codebook" {
                succQ4 = rawQ4Array(slice: slice, rows: entry.rows, cols: entry.cols); continue
            }
            try insertTensor(slice: slice, entry: entry, weightDType: weightDType, into: &weights)
            try DFlash2MMALinear.repackEntryIfEligible(slice: slice, entry: entry, into: &mmaMatrices)
        }
        return (weights, predQ4, succQ4, mmaMatrices)
    }

    private static func rawQ4Array(slice: Data, rows: Int, cols: Int) -> MLXArray {
        let blockBytes = (cols / 32) * 18
        return MLXArray(Array(slice), [rows, blockBytes])
    }

    private static func insertTensor(
        slice: Data,
        entry: DF2PTensorEntry,
        weightDType: DType,
        into weights: inout [String: MLXArray]
    ) throws(BasaltError) {
        switch entry.dtype {
        case "f32":
            let arr = decodeFloat32(slice: slice, entry: entry)
            weights[entry.name] = entry.name.hasSuffix("norm.weight") ? arr.asType(weightDType) : arr
        case "bf16":
            weights[entry.name] = decodeBFloat16(slice: slice, entry: entry)
        case "q4_0":
            let prefix = entry.name.hasSuffix(".weight") ? String(entry.name.dropLast(".weight".count)) : entry.name
            let affine = convertQ4_0ToAffine4Bit(slice: slice, rows: entry.rows, cols: entry.cols, scaleDType: weightDType)
            weights["\(prefix).weight"] = affine.weight
            weights["\(prefix).scales"] = affine.scales
            weights["\(prefix).biases"] = affine.biases
        case "q8_0":
            let floats = GGUFDequant.floats(slice.bytes, type: .q8_0, count: entry.rows * entry.cols)
            weights[entry.name] = MLXArray(floats, [entry.rows, entry.cols]).asType(weightDType)
        default:
            throw .weightsCorrupted(path: entry.name, reason: "Unsupported DF2P tensor dtype \(entry.dtype)")
        }
    }

    private static func decodeFloat32(slice: Data, entry: DF2PTensorEntry) -> MLXArray {
        let count = entry.rows * entry.cols
        let raw = slice.bytes
        var vals = [Float](repeating: 0, count: count)
        for i in 0 ..< count {
            let bits = UInt32(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: i * 4, as: UInt32.self))
            vals[i] = Float(bitPattern: bits)
        }
        if entry.cols == 1 { return MLXArray(vals, [entry.rows]) }
        if entry.name.hasSuffix(".base_kernel"), entry.rows == 4 {
            return MLXArray(vals, [2, 2, entry.cols])
        }
        return MLXArray(vals, [entry.rows, entry.cols])
    }

    private static func decodeBFloat16(slice: Data, entry: DF2PTensorEntry) -> MLXArray {
        let count = entry.rows * entry.cols
        let raw = slice.bytes
        var vals = [Float](repeating: 0, count: count)
        for i in 0 ..< count {
            let bits = UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: i * 2, as: UInt16.self))
            vals[i] = Float(bitPattern: UInt32(bits) << 16)
        }
        let shape = entry.cols == 1 ? [entry.rows] : [entry.rows, entry.cols]
        return MLXArray(vals, shape).asType(.bfloat16)
    }

    static func convertQ4_0ToAffine4Bit(
        slice: Data,
        rows: Int,
        cols: Int,
        scaleDType: DType = .bfloat16
    ) -> (weight: MLXArray, scales: MLXArray, biases: MLXArray) {
        let blocksPerRow = cols / 32
        let wordsPerRow = cols / 8
        var packed = [UInt32](repeating: 0, count: rows * wordsPerRow)
        var scales = [Float](repeating: 0, count: rows * blocksPerRow)
        var biases = [Float](repeating: 0, count: rows * blocksPerRow)
        let raw = slice.bytes
        for r in 0 ..< rows {
            for b in 0 ..< blocksPerRow {
                let off = (r * blocksPerRow + b) * 18
                let dBits = UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: off, as: UInt16.self))
                let d = Float(Float16(bitPattern: dBits))
                let sbIdx = r * blocksPerRow + b
                scales[sbIdx] = d
                biases[sbIdx] = -8.0 * d
                let wBase = r * wordsPerRow + b * 4
                var w0: UInt32 = 0
                var w1: UInt32 = 0
                var w2: UInt32 = 0
                var w3: UInt32 = 0
                for j in 0 ..< 8 {
                    let b0 = raw[off + 2 + j]
                    let b1 = raw[off + 10 + j]
                    let sh = UInt32(j * 4)
                    w0 |= UInt32(b0 & 0x0F) << sh
                    w1 |= UInt32(b1 & 0x0F) << sh
                    w2 |= UInt32(b0 >> 4) << sh
                    w3 |= UInt32(b1 >> 4) << sh
                }
                packed[wBase] = w0
                packed[wBase + 1] = w1
                packed[wBase + 2] = w2
                packed[wBase + 3] = w3
            }
        }
        return (
            MLXArray(packed, [rows, wordsPerRow]),
            MLXArray(scales, [rows, blocksPerRow]).asType(scaleDType),
            MLXArray(biases, [rows, blocksPerRow]).asType(scaleDType)
        )
    }
}

enum DFlash2PackAttachResult {
    case loaded(any MTPDrafterModel)
    case stop
    case fallback
}

extension DFlash2PackLoader {
    private enum PackURLResolution {
        case resolved(URL)
        case explicitMissing(String)
        case none
    }

    static func resolveAndLoadPackDrafter(
        spec: EngineConfiguration,
        target: any LanguageModel,
        logger: BasaltLogger
    ) -> DFlash2PackAttachResult {
        let packURL: URL
        switch resolvedDFlashPackURL(spec: spec) {
        case .resolved(let url):
            packURL = url
        case .explicitMissing(let raw):
            logger.warn("--dflash-pack: '\(raw)' not found on disk or in local Hugging Face cache; refusing default pack fallback")
            return .stop
        case .none:
            return .fallback
        }
        do {
            let vocabURL = spec.mtpDraftVocabPath.flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0) }
            var isDir: ObjCBool = false
            if FileManager.default.fileExists(atPath: packURL.path, isDirectory: &isDir), isDir.boolValue {
                if let loaded = try DFlashSidecarAdapter.loadFromDirectory(
                    packURL, rootDir: packURL, target: target, draftVocabURL: vocabURL,
                    quantizeUnquantized: true, useSmallM: spec.smallMKernel
                ) {
                    DFlashAuxTargetModel.extractAdapter(from: loaded.drafter)?.draftModel.draftMinConfidence = spec.mtpDraftMinP
                    logger.info("DFlash directory drafter loaded from \(loaded.source.path)")
                    return .loaded(loaded.drafter)
                }
                logger.warn("--dflash-pack: \(packURL.path) has no config.json + safetensors; falling back")
                return spec.dflashPackPath != nil ? .stop : .fallback
            }
            let loaded = try loadSidecarDrafter(
                packURL: packURL,
                target: target,
                draftVocabURL: vocabURL,
                useSmallM: spec.smallMKernel,
                draftMinConfidence: spec.mtpDraftMinP
            )
            logger.info("DFlash2 DF2P pack loaded from \(loaded.source.path)")
            return .loaded(loaded.drafter)
        } catch {
            logger.warn("--dflash-pack: failed to load \(packURL.path) (\(error.localizedDescription)); falling back")
            return spec.dflashPackPath != nil ? .stop : .fallback
        }
    }

    private static func resolvedDFlashPackURL(spec: EngineConfiguration) -> PackURLResolution {
        if let raw = spec.dflashPackPath {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else {
                return .explicitMissing(raw)
            }
            let expanded = (trimmed as NSString).expandingTildeInPath
            if FileManager.default.fileExists(atPath: expanded) {
                return .resolved(URL(fileURLWithPath: expanded))
            }
            if let cachedRepo = resolveCachedHFRepo(trimmed) {
                return .resolved(cachedRepo)
            }
            return .explicitMissing(raw)
        }
        guard spec.dflash else { return .none }
        let cached = defaultCachePackURL()
        return FileManager.default.fileExists(atPath: cached.path) ? .resolved(cached) : .none
    }

    static func resolveCachedHFRepo(_ repoID: String, cacheRoot: URL = ModelCache.root) -> URL? {
        let parts = repoID.split(separator: "/")
        guard parts.count == 2 else { return nil }
        let preferred = ModelCache.cacheDir(for: repoID, root: cacheRoot)
        if isCompleteDFlashSnapshot(preferred) { return preferred }
        let snapshots = cacheRoot.appending(path: "models--\(parts[0])--\(parts[1])/snapshots")
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: snapshots, includingPropertiesForKeys: [.contentModificationDateKey], options: [.skipsHiddenFiles]
        ) else { return nil }
        let sorted = entries.sorted { lhs, rhs in
            let lDate = (try? lhs.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            let rDate = (try? rhs.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            if lDate != rDate { return lDate > rDate }
            return lhs.lastPathComponent > rhs.lastPathComponent
        }
        return sorted.first { isCompleteDFlashSnapshot($0) }
    }
}

extension DFlash2PackLoader {
    private enum ParsedShardName {
        case unnumbered
        case numbered(prefix: String, index: Int, total: Int)
        case invalid
    }

    private struct ShardGroup {
        let total: Int
        var count: Int
        var indices: Set<Int>
    }

    static func isCompleteDFlashSnapshot(_ dir: URL) -> Bool {
        guard ModelFitAnalyzer.isDirectory(at: dir),
              ModelFitAnalyzer.isRegularFile(at: dir.appending(component: "config.json")) else {
            return false
        }
        let indexURL = dir.appending(component: "model.safetensors.index.json")
        if PosixIO.lstat(path: indexURL.path) != nil {
            guard let data = try? PosixIO.readRegularFile(
                      path: indexURL.path,
                      maxBytes: ModelFitAnalyzer.maxIndexFileBytes,
                      allowSymlinks: true
                  ),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let map = obj["weight_map"] as? [String: String],
                  !map.isEmpty else { return false }
            let names = Set(map.values)
            guard names.contains(where: ModelFitAnalyzer.isPrimarySafetensorsShardName) else { return false }
            return names.allSatisfy { name in
                ModelFitAnalyzer.isIndexedSafetensorsShardName(name)
                    && ModelFitAnalyzer.isRegularFile(at: dir.appending(component: name))
            }
        }
        let shards = ModelFitAnalyzer.safetensorsShards(in: dir)
        return isCompleteUnindexedShardSet(shards.map(\.lastPathComponent))
    }

    static func isCompleteUnindexedShardSet(_ shardNames: [String]) -> Bool {
        guard !shardNames.isEmpty else { return false }
        var groups: [String: ShardGroup] = [:]
        for name in shardNames {
            guard ModelFitAnalyzer.isSafeShardName(name),
                  !ModelFitAnalyzer.isSidecarSafetensorsName(name) else {
                return false
            }
            switch parseNumberedShardName(name) {
            case .unnumbered:
                continue
            case .invalid:
                return false
            case .numbered(let prefix, let index, let total):
                var group = groups[prefix] ?? ShardGroup(total: total, count: 0, indices: [])
                guard group.total == total else { return false }
                group.count += 1
                group.indices.insert(index)
                groups[prefix] = group
            }
        }
        return groups.values.allSatisfy { isCompleteShardGroup($0) }
    }

    private static func isCompleteShardGroup(_ group: ShardGroup) -> Bool {
        guard group.count == group.total, group.indices.count == group.total,
              let minIndex = group.indices.min(), let maxIndex = group.indices.max() else {
            return false
        }
        return (minIndex == 1 && maxIndex == group.total)
            || (minIndex == 0 && maxIndex == group.total - 1)
    }

    private static func isASCIIDigits(_ slice: Substring) -> Bool {
        !slice.isEmpty && slice.utf8.allSatisfy { $0 >= UInt8(ascii: "0") && $0 <= UInt8(ascii: "9") }
    }

    private static func parseNumberedShardName(_ name: String) -> ParsedShardName {
        guard name.hasSuffix(".safetensors") else { return .invalid }
        let stem = name.dropLast(".safetensors".count)
        guard let ofRange = stem.range(of: "-of-", options: .backwards) else { return .unnumbered }
        let totalSlice = stem[ofRange.upperBound...]
        guard isASCIIDigits(totalSlice) else { return .unnumbered }
        let beforeOf = stem[..<ofRange.lowerBound]
        let prefix: String
        let indexSlice: Substring
        if let dashRange = beforeOf.range(of: "-", options: .backwards) {
            let head = beforeOf[..<dashRange.lowerBound]
            let tail = beforeOf[dashRange.upperBound...]
            guard isASCIIDigits(tail) else { return .unnumbered }
            guard !head.isEmpty else { return .invalid }
            prefix = String(head)
            indexSlice = tail
        } else {
            guard isASCIIDigits(beforeOf) else { return .unnumbered }
            prefix = ""
            indexSlice = beforeOf
        }
        guard let index = Int(indexSlice), let total = Int(totalSlice), total > 0, index <= total else {
            return .invalid
        }
        return .numbered(prefix: prefix, index: index, total: total)
    }
}
