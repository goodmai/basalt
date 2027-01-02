import Foundation

public struct Qwen3AlignedWordTimestamp: Sendable, Codable, Equatable {
    public let word: String
    public let startMs: Double
    public let endMs: Double
    public let startClassIndex: Int
    public let endClassIndex: Int

    public init(
        word: String,
        startMs: Double,
        endMs: Double,
        startClassIndex: Int,
        endClassIndex: Int
    ) {
        self.word = word
        self.startMs = startMs
        self.endMs = endMs
        self.startClassIndex = startClassIndex
        self.endClassIndex = endClassIndex
    }
}

public enum Qwen3ForcedAlignmentCore {
    public static func timestampPositions(
        in inputIds: [Int],
        timestampTokenId: Int,
        expectedWordCount: Int
    ) throws(BasaltError) -> [Int] {
        guard expectedWordCount >= 0 else {
            throw .invalidRequestStructure(details: "qwen3 forced alignment expectedWordCount must be non-negative")
        }
        let (expectedTimestamps, overflow) = expectedWordCount.multipliedReportingOverflow(by: 2)
        guard !overflow else {
            throw .invalidRequestStructure(details: "qwen3 forced alignment expectedWordCount \(expectedWordCount) overflowed")
        }
        var positions: [Int] = []
        positions.reserveCapacity(min(expectedTimestamps, inputIds.count))
        for (index, tokenId) in inputIds.enumerated() where tokenId == timestampTokenId {
            positions.append(index)
        }
        guard positions.count == expectedTimestamps else {
            throw .invalidRequestStructure(
                details: "qwen3 forced alignment expected \(expectedTimestamps) timestamp tokens for \(expectedWordCount) words, got \(positions.count)"
            )
        }
        return positions
    }

    public static func decodeWordTimestamps(
        classIndices: [Int],
        words: [String],
        segmentTimeMs: Double = 80.0,
        maxDurationMs: Double? = nil,
        classifyNum: Int? = nil
    ) throws(BasaltError) -> [Qwen3AlignedWordTimestamp] {
        try validateDecodeInputs(
            classIndices: classIndices,
            words: words,
            segmentTimeMs: segmentTimeMs,
            maxDurationMs: maxDurationMs,
            classifyNum: classifyNum
        )
        guard !words.isEmpty else { return [] }
        let monotonic = repairMonotonic(classIndices)
        var aligned: [Qwen3AlignedWordTimestamp] = []
        aligned.reserveCapacity(words.count)
        for wordIndex in 0 ..< words.count {
            let startIdx = monotonic[2 * wordIndex]
            let endIdx = monotonic[2 * wordIndex + 1]
            var startMs = Double(startIdx) * segmentTimeMs
            var endMs = Double(endIdx) * segmentTimeMs
            guard startMs.isFinite, endMs.isFinite else {
                throw .invalidRequestStructure(details: "qwen3 forced alignment timestamp overflowed finite range")
            }
            if let maxDurationMs {
                startMs = min(startMs, maxDurationMs)
                endMs = min(endMs, maxDurationMs)
            }
            endMs = max(startMs, endMs)
            aligned.append(Qwen3AlignedWordTimestamp(
                word: words[wordIndex],
                startMs: startMs,
                endMs: endMs,
                startClassIndex: startIdx,
                endClassIndex: endIdx
            ))
        }
        return aligned
    }

    private static func validateDecodeInputs(
        classIndices: [Int],
        words: [String],
        segmentTimeMs: Double,
        maxDurationMs: Double?,
        classifyNum: Int?
    ) throws(BasaltError) {
        guard segmentTimeMs > 0, segmentTimeMs.isFinite else {
            throw .invalidRequestStructure(details: "qwen3 forced alignment segmentTimeMs must be finite and positive")
        }
        if let maxDurationMs {
            guard maxDurationMs >= 0, maxDurationMs.isFinite else {
                throw .invalidRequestStructure(details: "qwen3 forced alignment maxDurationMs must be finite and non-negative")
            }
        }
        if let classifyNum {
            guard classifyNum > 0 else {
                throw .invalidRequestStructure(details: "qwen3 forced alignment classifyNum must be positive")
            }
        }
        let (expectedCount, countOverflow) = words.count.multipliedReportingOverflow(by: 2)
        guard !countOverflow, classIndices.count == expectedCount else {
            throw .invalidRequestStructure(
                details: "qwen3 forced alignment expected \(expectedCount) class indices for \(words.count) words, got \(classIndices.count)"
            )
        }
        for idx in classIndices {
            guard idx >= 0 else {
                throw .invalidRequestStructure(details: "qwen3 forced alignment received negative class index \(idx)")
            }
            if let classifyNum, idx >= classifyNum {
                throw .invalidRequestStructure(details: "qwen3 forced alignment class index \(idx) exceeds classifyNum \(classifyNum)")
            }
        }
    }

    public static func repairMonotonic(_ values: [Int]) -> [Int] {
        let count = values.count
        guard count > 1 else { return values }
        let anchors = longestNonDecreasingAnchorIndices(values)
        guard anchors.count < count, let firstAnchor = anchors.first, let lastAnchor = anchors.last else {
            return values
        }
        var repaired = values
        for index in 0 ..< firstAnchor {
            repaired[index] = values[firstAnchor]
        }
        for index in (lastAnchor + 1) ..< count {
            repaired[index] = values[lastAnchor]
        }
        for pairIndex in 0 ..< (anchors.count - 1) {
            let left = anchors[pairIndex]
            let right = anchors[pairIndex + 1]
            let span = right - left
            guard span > 1 else { continue }
            let leftValue = Int128(values[left])
            let delta = Int128(values[right]) - leftValue
            let wideSpan = Int128(span)
            for offset in 1 ..< span {
                repaired[left + offset] = Int(leftValue + (delta * Int128(offset)) / wideSpan)
            }
        }
        return repaired
    }

    private static func longestNonDecreasingAnchorIndices(_ values: [Int]) -> [Int] {
        let count = values.count
        var dp = Array(repeating: 1, count: count)
        var prev = Array(repeating: -1, count: count)
        var bestEnd = 0
        for i in 0 ..< count {
            for j in 0 ..< i where values[j] <= values[i] {
                let candidate = dp[j] + 1
                if candidate >= dp[i] {
                    dp[i] = candidate
                    prev[i] = j
                }
            }
            if dp[i] > dp[bestEnd] || (dp[i] == dp[bestEnd] && values[i] < values[bestEnd]) {
                bestEnd = i
            }
        }
        var anchors: [Int] = []
        var cursor = bestEnd
        while cursor >= 0 {
            anchors.append(cursor)
            cursor = prev[cursor]
        }
        anchors.reverse()
        return anchors
    }
}

public enum Qwen3ASRWeightKeyMapper {
    private static let ignoredPrefixes = [
        "talker.", "token2wav.", "code2wav.", "thinker.visual.", "model.visual.", "visual.",
    ]

    private static let ignoredSuffixes = [
        ".rotary_emb.inv_freq", ".positional_embedding", ".num_batches_tracked",
    ]

    private static let audioTowerPrefixes = [
        "model.audio_tower.", "thinker.audio_tower.", "audio_tower.",
    ]

    private static let projectorPrefixes = [
        "model.multi_modal_projector.", "thinker.multi_modal_projector.", "multi_modal_projector.",
    ]

    private static let languageModelPrefixes = [
        "model.language_model.model.",
        "model.language_model.",
        "thinker.language_model.model.",
        "thinker.language_model.",
        "thinker.model.",
        "language_model.model.",
        "language_model.",
    ]

    public static func canonicalize(
        _ rawKey: String,
        taskMode: Qwen3ASRTaskMode = .transcribe,
        tieWordEmbeddings: Bool = true
    ) -> String? {
        if ignoredPrefixes.contains(where: { rawKey.hasPrefix($0) })
            || ignoredSuffixes.contains(where: { rawKey.hasSuffix($0) }) {
            return nil
        }
        if let mappedAudio = canonicalizeAudioKey(rawKey) {
            return mappedAudio
        }
        if let mappedHead = canonicalizeHeadKey(rawKey, taskMode: taskMode, tieWordEmbeddings: tieWordEmbeddings) {
            return mappedHead.isEmpty ? nil : mappedHead
        }
        for prefix in languageModelPrefixes where rawKey.hasPrefix(prefix) {
            return "language_model." + rawKey.dropFirst(prefix.count)
        }
        if rawKey.hasPrefix("model.") {
            let tail = String(rawKey.dropFirst("model.".count))
            if tail.hasPrefix("embed_tokens.") || tail.hasPrefix("layers.") || tail.hasPrefix("norm.") {
                return "language_model." + tail
            }
        }
        return rawKey
    }

    public static func inferConv2dOIHWLayout(
        shapesByCanonicalKey: [String: [Int]],
        audioConfig: Qwen3ASRAudioConfig
    ) -> Bool? {
        let c = audioConfig.downsampleHiddenSize
        if let shape = shapesByCanonicalKey["audio_tower.conv2d1.weight"], shape.count == 4 {
            if shape == [c, 1, 3, 3] { return true }
            if shape == [c, 3, 3, 1] { return false }
        }
        if c != 3 {
            for key in ["audio_tower.conv2d2.weight", "audio_tower.conv2d3.weight"] {
                if let shape = shapesByCanonicalKey[key], shape.count == 4 {
                    if shape == [c, c, 3, 3] { return true }
                    if shape == [c, 3, 3, c] { return false }
                }
            }
        }
        return nil
    }

    public static func needsConv2dOIHWToOHWITranspose(
        canonicalKey: String,
        tensorShape: [Int],
        audioConfig: Qwen3ASRAudioConfig,
        checkpointIsOIHW: Bool? = nil
    ) -> Bool {
        guard tensorShape.count == 4 else { return false }
        let c = audioConfig.downsampleHiddenSize
        if canonicalKey == "audio_tower.conv2d1.weight" {
            return tensorShape == [c, 1, 3, 3]
        }
        if canonicalKey == "audio_tower.conv2d2.weight" || canonicalKey == "audio_tower.conv2d3.weight" {
            guard tensorShape == [c, c, 3, 3] else { return false }
            if c != 3 { return true }
            return checkpointIsOIHW == true
        }
        return false
    }

    private static func canonicalizeAudioKey(_ rawKey: String) -> String? {
        for prefix in audioTowerPrefixes where rawKey.hasPrefix(prefix) {
            let suffix = String(rawKey.dropFirst(prefix.count))
            if suffix.hasPrefix("proj1.") {
                return "audio_tower.projector.linear_1." + suffix.dropFirst("proj1.".count)
            }
            if suffix.hasPrefix("proj2.") {
                return "audio_tower.projector.linear_2." + suffix.dropFirst("proj2.".count)
            }
            if suffix.hasPrefix("multi_modal_projector.") {
                return "audio_tower.projector." + suffix.dropFirst("multi_modal_projector.".count)
            }
            return "audio_tower." + suffix
        }
        for prefix in projectorPrefixes where rawKey.hasPrefix(prefix) {
            return "audio_tower.projector." + rawKey.dropFirst(prefix.count)
        }
        return nil
    }

    private static func canonicalizeHeadKey(
        _ rawKey: String,
        taskMode: Qwen3ASRTaskMode,
        tieWordEmbeddings: Bool
    ) -> String? {
        for prefix in ["score.", "thinker.score.", "model.score."] where rawKey.hasPrefix(prefix) {
            let suffix = rawKey.dropFirst(prefix.count)
            return taskMode == .forcedAlign ? ("score." + suffix) : ""
        }
        for prefix in ["lm_head.", "thinker.lm_head.", "model.lm_head.", "language_model.lm_head."] where rawKey.hasPrefix(prefix) {
            let suffix = rawKey.dropFirst(prefix.count)
            if taskMode == .forcedAlign {
                return "score." + suffix
            }
            return tieWordEmbeddings ? "" : ("lm_head." + suffix)
        }
        return nil
    }
}
