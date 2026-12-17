import BasaltCore
import Darwin
import Foundation
import MLX
import MLXNN

extension DraftShortlistMask {
    public static func loadBinaryUInt32(url: URL, vocabSize: Int) throws(BasaltError) -> DraftShortlistMask {
        guard vocabSize > 0 else {
            throw .invalidRequestStructure(details: "draft shortlist vocabSize must be positive")
        }
        let data = try readRegularFile(at: url)
        guard !data.isEmpty, data.count.isMultiple(of: 4) else {
            throw .invalidRequestStructure(
                details: "draft shortlist binary '\(url.path)' must be a non-empty multiple of 4 bytes"
            )
        }
        var keep = [Bool](repeating: false, count: vocabSize)
        let count = data.count / 4
        let raw = data.bytes
        for index in 0 ..< count {
            let id = Int(UInt32(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: index * 4, as: UInt32.self)))
            if id >= 0 && id < vocabSize {
                keep[id] = true
            }
        }
        return try DraftShortlistMask(keep: keep)
    }

    public func saveBinaryUInt32(to url: URL) throws(BasaltError) {
        var bytes = Data(capacity: shortlistToGlobalIDs.count * 4)
        for id in shortlistToGlobalIDs {
            var le = UInt32(id).littleEndian
            withUnsafeBytes(of: &le) { bytes.append(contentsOf: $0) }
        }
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try bytes.write(to: url, options: .atomic)
        } catch {
            throw .invalidRequestStructure(details: "failed to write draft vocab '\(url.path)': \(error.localizedDescription)")
        }
    }

    private static func readRegularFile(at url: URL) throws(BasaltError) -> Data {
        let fd = Darwin.open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            let detail = errno == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(errno))
            throw .invalidRequestStructure(details: "cannot open draft vocab '\(url.path)': \(detail)")
        }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .invalidRequestStructure(details: "draft vocab '\(url.path)' must be a regular file")
        }
        guard st.st_size > 0, st.st_size <= 64 * 1024 * 1024 else {
            throw .invalidRequestStructure(details: "draft vocab '\(url.path)' size \(st.st_size) is invalid")
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
        do {
            return try handle.readToEnd() ?? Data()
        } catch {
            throw .invalidRequestStructure(details: "cannot read draft vocab '\(url.path)': \(error.localizedDescription)")
        }
    }
}

extension DraftShortlistBuilder {
    public static let defaultZeroCJKMaxTokens = 85_611
    public static let defaultCyrillicCap = 16_000

    public static func buildZeroCJKKeepMask(
        tokenizerURL: URL,
        includeCyrillic: Bool = true,
        maxTokens: Int = defaultZeroCJKMaxTokens,
        vocabSizeOverride: Int? = nil
    ) throws(BasaltError) -> [Bool] {
        let vocabFile = tokenizerURL.lastPathComponent == "vocab.json"
            ? tokenizerURL
            : tokenizerURL.appending(component: "vocab.json")
        let vocab = try loadVocabMap(at: vocabFile)
        guard let maxID = vocab.values.max() else {
            throw .invalidRequestStructure(details: "vocab.json at '\(vocabFile.path)' is empty")
        }
        let resolvedVocabSize = vocabSizeOverride ?? max(1, maxID + 1)
        let selected = selectZeroCJKTokenIDs(
            vocab: vocab,
            includeCyrillic: includeCyrillic,
            maxTokens: maxTokens
        )
        var keep = [Bool](repeating: false, count: resolvedVocabSize)
        for id in selected where id >= 0 && id < resolvedVocabSize {
            keep[id] = true
        }
        guard keep.contains(true) else {
            throw .invalidRequestStructure(details: "zero-CJK shortlist selected zero tokens")
        }
        return keep
    }

    public static func buildFromBinaryUInt32(
        url: URL,
        head: Linear
    ) throws(BasaltError) -> DraftShortlistVocabulary {
        let mask = try DraftShortlistMask.loadBinaryUInt32(url: url, vocabSize: head.weight.dim(0))
        return try DraftShortlistVocabulary(head: head, mask: mask, sourcePath: url.path)
    }

    static func selectZeroCJKTokenIDs(
        vocab: [String: Int],
        includeCyrillic: Bool,
        maxTokens: Int
    ) -> [Int] {
        let decoder = gpt2ByteDecoder()
        let ordered = vocab.sorted { $0.value < $1.value }
        var specials: [Int] = []
        var cyrillic: [Int] = []
        var ascii: [Int] = []
        for (token, tid) in ordered where tid >= 0 {
            if tid < 256 || tid >= 248_000 || (token.hasPrefix("<|") && token.hasSuffix("|>")) {
                specials.append(tid)
                continue
            }
            guard let text = decodeGPT2Token(token, decoder: decoder),
                  isAllowedDraftText(text, includeCyrillic: includeCyrillic) else {
                continue
            }
            if includeCyrillic && text.unicodeScalars.contains(where: { $0.value >= 0x0400 && $0.value <= 0x04FF }) {
                cyrillic.append(tid)
            } else {
                ascii.append(tid)
            }
        }
        if maxTokens > 0 {
            let ruKeep = includeCyrillic ? Array(cyrillic.prefix(defaultCyrillicCap)) : []
            let rem = max(0, maxTokens - specials.count - ruKeep.count)
            return Array(Set(specials + ruKeep + Array(ascii.prefix(rem)))).sorted()
        }
        return Array(Set(specials + cyrillic + ascii)).sorted()
    }

    private static func loadVocabMap(at url: URL) throws(BasaltError) -> [String: Int] {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw .invalidRequestStructure(details: "cannot read vocab.json at '\(url.path)': \(error.localizedDescription)")
        }
        guard let raw = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw .invalidRequestStructure(details: "vocab.json at '\(url.path)' is not a JSON object")
        }
        var out: [String: Int] = [:]
        out.reserveCapacity(raw.count)
        for (k, v) in raw {
            if let num = v as? NSNumber {
                out[k] = num.intValue
            }
        }
        return out
    }

    private static func gpt2ByteDecoder() -> [Character: UInt8] {
        var bs: [UInt8] = Array(33 ... 126) + Array(161 ... 172) + Array(174 ... 255)
        var cs: [UInt32] = bs.map { UInt32($0) }
        var extra: UInt32 = 0
        for byte in UInt8.min ... UInt8.max where !bs.contains(byte) {
            bs.append(byte)
            cs.append(256 + extra)
            extra += 1
        }
        var map: [Character: UInt8] = [:]
        map.reserveCapacity(256)
        for (b, c) in zip(bs, cs) {
            if let scalar = UnicodeScalar(c) {
                map[Character(scalar)] = b
            }
        }
        return map
    }

    private static func decodeGPT2Token(_ token: String, decoder: [Character: UInt8]) -> String? {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(token.count)
        for ch in token {
            guard let b = decoder[ch] else { return nil }
            bytes.append(b)
        }
        return String(bytes: bytes, encoding: .utf8)
    }

    private static let nonTargetScriptRanges: [ClosedRange<UInt32>] = [
        0x2E80 ... 0x2FFF, 0x3000 ... 0x33FF, 0x3400 ... 0x4DBF, 0x4E00 ... 0x9FFF,
        0xA000 ... 0xA4CF, 0xAC00 ... 0xD7AF, 0xF900 ... 0xFAFF, 0xFE30 ... 0xFE4F,
        0xFF00 ... 0xFFEF, 0x1B000 ... 0x1B2FF, 0x20000 ... 0x323AF,
        0x0590 ... 0x109F, 0x1200 ... 0x139F, 0x1700 ... 0x1AFF, 0xFB50 ... 0xFDFF,
        0xFE70 ... 0xFEFF,
    ]

    static func isCJKOrNonTargetScript(_ cp: UInt32) -> Bool {
        nonTargetScriptRanges.contains { $0.contains(cp) }
    }

    static func isAllowedDraftText(_ text: String, includeCyrillic: Bool) -> Bool {
        let extraSymbols: Set<Character> = Set("—–…«»“”‘’•·×÷±≤≥≠≈∞√∑∏∫→←↑↓⇒⇔°€£¥₽№§©®™")
        for ch in text {
            guard let scalar = ch.unicodeScalars.first, ch.unicodeScalars.count == 1 else {
                return false
            }
            let cp = scalar.value
            if isCJKOrNonTargetScript(cp) { return false }
            if cp < 0x0080 { continue }
            if includeCyrillic && (0x0400 ... 0x04FF).contains(cp) { continue }
            if (0x0370 ... 0x03FF).contains(cp) || extraSymbols.contains(ch) { continue }
            return false
        }
        return true
    }
}

extension DraftShortlistVocabulary {
    public func requantizedHead(bits: Int = 8, groupSize: Int = 32) throws(BasaltError) -> DraftShortlistVocabulary {
        let supportedBits = [2, 3, 4, 5, 6, 8]
        let supportedGroups = [32, 64, 128]
        guard supportedBits.contains(bits), supportedGroups.contains(groupSize) else {
            throw .invalidRequestStructure(details: "unsupported draft head quant bits=\(bits) groupSize=\(groupSize)")
        }
        if draftHead is MACaQQuantizedLinear {
            return self
        }
        let dense: MLXArray
        if let qHead = draftHead as? QuantizedLinear {
            dense = dequantized(
                qHead.weight, scales: qHead.scales, biases: qHead.biases,
                groupSize: qHead.groupSize, bits: qHead.bits, mode: qHead.mode
            )
        } else {
            dense = draftHead.weight
        }
        let cols = dense.dim(-1)
        guard cols > 0, cols.isMultiple(of: groupSize) else {
            throw .invalidRequestStructure(details: "draft head width \(cols) must be divisible by groupSize \(groupSize)")
        }
        let (wq, scales, biases) = quantized(dense.asType(.bfloat16), groupSize: groupSize, bits: bits, mode: .affine)
        let quantizedHead = QuantizedLinear(
            weight: wq, bias: draftHead.bias, scales: scales, biases: biases,
            groupSize: groupSize, bits: bits, mode: .affine
        )
        quantizedHead.freeze()
        quantizedHead.train(false)
        return DraftShortlistVocabulary(mask: mask, prebuiltHead: quantizedHead, sourcePath: sourcePath)
    }

    public func proposeTokensAndProbabilities(_ hiddenStates: MLXArray) -> (tokens: MLXArray, probs: MLXArray) {
        if hiddenStates.ndim >= 1, hiddenStates.size == 0 {
            let outShape = Array(hiddenStates.shape.dropLast())
            return (MLXArray.zeros(outShape, dtype: .int32), MLXArray.zeros(outShape, dtype: .float32))
        }
        let logits = shortlistLogits(hiddenStates).asType(.float32)
        let localArgMax = MLX.argMax(logits, axis: -1)
        let maxLogits = MLX.max(logits, axis: -1, keepDims: true)
        let expSum = MLX.sum(MLX.exp(logits - maxLogits), axis: -1)
        let probs = Float(1.0) / expSum
        return (mapShortlistIDsToGlobal(localArgMax), probs)
    }
}
