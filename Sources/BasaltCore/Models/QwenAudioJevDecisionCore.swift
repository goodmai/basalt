import Foundation

public enum QwenAudioJevDecisionMode: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case choice
    case noul
    case score
}

public enum QwenAudioJevQuestionKind: Sendable, Codable, Equatable, Hashable {
    case choice(options: [String])
    case noul
    case score(levels: Int, minValue: Double, maxValue: Double)

    public var mode: QwenAudioJevDecisionMode {
        switch self {
        case .choice: .choice
        case .noul: .noul
        case .score: .score
        }
    }
}

public struct QwenAudioJevDecisionResult: Sendable, Codable, Equatable {
    public let mode: QwenAudioJevDecisionMode
    public let selectedIndex: Int?
    public let selectedOption: String?
    public let verdict: Bool?
    public let probability: Double
    public let expectedScore: Double?
    public let probabilities: [Double]
    public let logits: [Double]
    public let optionProbabilities: [String: Double]
    public let audioFrameCount: Int

    enum CodingKeys: String, CodingKey {
        case mode
        case selectedIndex = "selected_index"
        case selectedOption = "selected_option"
        case verdict
        case probability
        case expectedScore = "expected_score"
        case probabilities
        case logits
        case optionProbabilities = "option_probabilities"
        case audioFrameCount = "audio_frame_count"
    }

    public static func makeChoice(
        selectedIndex: Int,
        options: [String],
        probabilities: [Double],
        logits: [Double],
        audioFrameCount: Int = 0
    ) -> Self {
        var map: [String: Double] = [:]
        map.reserveCapacity(options.count)
        for (option, prob) in zip(options, probabilities) {
            map[option] = prob
        }
        return QwenAudioJevDecisionResult(
            mode: .choice,
            selectedIndex: selectedIndex,
            selectedOption: options[selectedIndex],
            verdict: nil,
            probability: probabilities[selectedIndex],
            expectedScore: nil,
            probabilities: probabilities,
            logits: logits,
            optionProbabilities: map,
            audioFrameCount: audioFrameCount
        )
    }

    public static func makeNoul(
        probability: Double,
        logit: Double,
        audioFrameCount: Int = 0
    ) -> Self {
        let verdict = probability >= 0.5
        return QwenAudioJevDecisionResult(
            mode: .noul,
            selectedIndex: verdict ? 1 : 0,
            selectedOption: verdict ? "true" : "false",
            verdict: verdict,
            probability: probability,
            expectedScore: nil,
            probabilities: [1.0 - probability, probability],
            logits: [logit],
            optionProbabilities: [:],
            audioFrameCount: audioFrameCount
        )
    }

    public static func makeScore(
        selectedIndex: Int,
        expectedScore: Double,
        probabilities: [Double],
        logits: [Double],
        audioFrameCount: Int = 0
    ) -> Self {
        QwenAudioJevDecisionResult(
            mode: .score,
            selectedIndex: selectedIndex,
            selectedOption: nil,
            verdict: nil,
            probability: probabilities[selectedIndex],
            expectedScore: expectedScore,
            probabilities: probabilities,
            logits: logits,
            optionProbabilities: [:],
            audioFrameCount: audioFrameCount
        )
    }
}

public enum QwenAudioJevDecisionCore {
    public static let sampleRate: Int = 16_000
    public static let fftSize: Int = 400
    public static let hopLength: Int = 160
    private static let slaneyLinearStep: Double = 200.0 / 3.0
    private static let slaneyLogBreakHz: Double = 1_000.0
    private static let slaneyLogBreakMel: Double = 15.0
    private static let slaneyLogStep: Double = Foundation.log(6.4) / 27.0

    public static func audioFrameStride(config: QwenAudioJevAudioConfig) -> Int {
        config.totalFrameStride
    }

    public static func downsampledFrameCount(
        melFrames: Int,
        config: QwenAudioJevAudioConfig
    ) throws(BasaltError) -> Int {
        guard melFrames > 0, config.adaptorDownsampleRate > 0 else {
            throw .invalidRequestStructure(details: "qwen_audio_jev requires positive mel frame count and adaptor downsample rate")
        }
        let (stride, overflow) = config.adaptorDownsampleRate.multipliedReportingOverflow(by: 4)
        guard !overflow, stride > 0 else {
            throw .invalidRequestStructure(details: "qwen_audio_jev audio frame stride overflowed")
        }
        return (melFrames - 1) / stride + 1
    }

    public static func validate(
        question: QwenAudioJevQuestionKind,
        config: QwenAudioJevConfiguration
    ) throws(BasaltError) {
        switch question {
        case .choice(let options):
            try validateChoiceOptions(options, maxChoiceOptions: config.maxChoiceOptions)
        case .noul:
            return
        case .score(let levels, let minValue, let maxValue):
            try validateScoreSpec(levels: levels, minValue: minValue, maxValue: maxValue, maxScoreLevels: config.maxScoreLevels)
        }
    }

    public static func hertzToSlaneyMel(_ hertz: Double) -> Double {
        if hertz < slaneyLogBreakHz {
            return hertz / slaneyLinearStep
        }
        return slaneyLogBreakMel + Foundation.log(hertz / slaneyLogBreakHz) / slaneyLogStep
    }

    public static func slaneyMelToHertz(_ mel: Double) -> Double {
        if mel < slaneyLogBreakMel {
            return mel * slaneyLinearStep
        }
        return slaneyLogBreakHz * Foundation.exp(slaneyLogStep * (mel - slaneyLogBreakMel))
    }

    public static func slaneyMelFilterbank(
        numMelBins: Int,
        fftSize: Int = fftSize,
        sampleRate: Int = sampleRate,
        minFreq: Double = 0.0,
        maxFreq: Double? = nil
    ) throws(BasaltError) -> [Float] {
        guard numMelBins > 0, fftSize >= 2, fftSize.isMultiple(of: 2),
              AudioChunk.validSampleRateRange.contains(sampleRate) else {
            throw .invalidRequestStructure(details: "Slaney mel filterbank requires positive numMelBins, even fftSize >= 2, and sampleRate in \(AudioChunk.validSampleRateRange) Hz")
        }
        let nyquist = Double(sampleRate) / 2.0
        let upperFreq = maxFreq ?? nyquist
        guard minFreq.isFinite, upperFreq.isFinite, minFreq >= 0.0, upperFreq > minFreq, upperFreq <= nyquist else {
            throw .invalidRequestStructure(details: "Slaney mel frequency range [\(minFreq), \(upperFreq)] invalid for Nyquist \(nyquist)")
        }
        let bins = fftSize / 2 + 1
        let (totalWeights, weightOverflow) = numMelBins.multipliedReportingOverflow(by: bins)
        guard !weightOverflow, totalWeights > 0, totalWeights <= 16_777_216 else {
            throw .invalidRequestStructure(details: "Slaney mel filterbank dimensions \(numMelBins)x\(bins) exceed buffer cap")
        }
        let minMel = hertzToSlaneyMel(minFreq)
        let maxMel = hertzToSlaneyMel(upperFreq)
        let edges = (0 ..< (numMelBins + 2)).map { idx in
            slaneyMelToHertz(minMel + (maxMel - minMel) * Double(idx) / Double(numMelBins + 1))
        }
        var weights = [Float](repeating: 0, count: totalWeights)
        for filter in 0 ..< numMelBins {
            let (low, center, high) = (edges[filter], edges[filter + 1], edges[filter + 2])
            guard center > low, high > center else {
                throw .invalidRequestStructure(details: "Slaney mel filterbank edge resolution collapsed at bin \(filter)")
            }
            let enorm = 2.0 / (high - low)
            for bin in 0 ..< bins {
                let freq = nyquist * Double(bin) / Double(bins - 1)
                let rising = (freq - low) / (center - low)
                let falling = (high - freq) / (high - center)
                let value = max(0.0, min(rising, falling)) * enorm
                weights[filter * bins + bin] = Float(value)
            }
        }
        return weights
    }
}

extension QwenAudioJevDecisionCore {
    public static func decodeChoice(
        logits: [Double],
        options: [String],
        maxChoiceOptions: Int,
        audioFrameCount: Int = 0
    ) throws(BasaltError) -> QwenAudioJevDecisionResult {
        try validateChoiceOptions(options, maxChoiceOptions: maxChoiceOptions)
        guard logits.count >= options.count else {
            throw .invalidRequestStructure(details: "choice head returned \(logits.count) logits for \(options.count) options")
        }
        let sliced = Array(logits.prefix(options.count))
        let probs = try stableSoftmax(sliced)
        let bestIndex = argmaxIndex(probs)
        return .makeChoice(
            selectedIndex: bestIndex,
            options: options,
            probabilities: probs,
            logits: sliced,
            audioFrameCount: audioFrameCount
        )
    }

    public static func decodeNoul(
        logit: Double,
        audioFrameCount: Int = 0
    ) throws(BasaltError) -> QwenAudioJevDecisionResult {
        guard logit.isFinite else { throw .nonFiniteLogits }
        let prob = stableSigmoid(logit)
        guard prob.isFinite else { throw .nonFiniteLogits }
        return .makeNoul(probability: prob, logit: logit, audioFrameCount: audioFrameCount)
    }

    public static func decodeScore(
        logits: [Double],
        levels: Int,
        minValue: Double,
        maxValue: Double,
        maxScoreLevels: Int,
        audioFrameCount: Int = 0
    ) throws(BasaltError) -> QwenAudioJevDecisionResult {
        try validateScoreSpec(levels: levels, minValue: minValue, maxValue: maxValue, maxScoreLevels: maxScoreLevels)
        guard logits.count >= levels else {
            throw .invalidRequestStructure(details: "score head returned \(logits.count) logits for \(levels) levels")
        }
        let sliced = Array(logits.prefix(levels))
        let probs = try stableSoftmax(sliced)
        var expected = 0.0
        let span = maxValue - minValue
        let denom = Double(levels - 1)
        for index in 0 ..< levels {
            let levelValue = minValue + span * Double(index) / denom
            expected += probs[index] * levelValue
        }
        guard expected.isFinite else { throw .nonFiniteLogits }
        return .makeScore(
            selectedIndex: argmaxIndex(probs),
            expectedScore: expected,
            probabilities: probs,
            logits: sliced,
            audioFrameCount: audioFrameCount
        )
    }

    public static func decode(
        question: QwenAudioJevQuestionKind,
        choiceLogits: [Double]? = nil,
        noulLogit: Double? = nil,
        scoreLogits: [Double]? = nil,
        config: QwenAudioJevConfiguration,
        audioFrameCount: Int = 0
    ) throws(BasaltError) -> QwenAudioJevDecisionResult {
        switch question {
        case .choice(let options):
            guard let choiceLogits else {
                throw .invalidRequestStructure(details: "choice question requires choice_logits")
            }
            return try decodeChoice(
                logits: choiceLogits,
                options: options,
                maxChoiceOptions: config.maxChoiceOptions,
                audioFrameCount: audioFrameCount
            )
        case .noul:
            guard let noulLogit else {
                throw .invalidRequestStructure(details: "noul question requires noul_logit")
            }
            return try decodeNoul(logit: noulLogit, audioFrameCount: audioFrameCount)
        case .score(let levels, let minValue, let maxValue):
            guard let scoreLogits else {
                throw .invalidRequestStructure(details: "score question requires score_logits")
            }
            return try decodeScore(
                logits: scoreLogits,
                levels: levels,
                minValue: minValue,
                maxValue: maxValue,
                maxScoreLevels: config.maxScoreLevels,
                audioFrameCount: audioFrameCount
            )
        }
    }
}

extension QwenAudioJevDecisionCore {
    private static func validateChoiceOptions(_ options: [String], maxChoiceOptions: Int) throws(BasaltError) {
        guard maxChoiceOptions >= 2, (2 ... maxChoiceOptions).contains(options.count) else {
            throw .invalidRequestStructure(details: "choice question requires 2...\(maxChoiceOptions) options, got \(options.count)")
        }
        var seen = Set<String>()
        seen.reserveCapacity(options.count)
        for option in options {
            let trimmed = option.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else {
                throw .invalidRequestStructure(details: "choice options must be non-empty")
            }
            guard seen.insert(option).inserted else {
                throw .invalidRequestStructure(details: "choice options must be distinct; duplicate '\(option)'")
            }
        }
    }

    private static func validateScoreSpec(
        levels: Int,
        minValue: Double,
        maxValue: Double,
        maxScoreLevels: Int
    ) throws(BasaltError) {
        guard maxScoreLevels >= 2, (2 ... maxScoreLevels).contains(levels) else {
            throw .invalidRequestStructure(details: "score question requires 2...\(maxScoreLevels) levels, got \(levels)")
        }
        guard minValue.isFinite, maxValue.isFinite, maxValue > minValue, (maxValue - minValue).isFinite else {
            throw .invalidRequestStructure(details: "score range requires finite minValue < maxValue with finite span")
        }
    }

    private static func stableSoftmax(_ values: [Double]) throws(BasaltError) -> [Double] {
        guard !values.isEmpty else { throw .nonFiniteLogits }
        var maxVal = -Double.infinity
        for value in values {
            guard value.isFinite else { throw .nonFiniteLogits }
            if value > maxVal { maxVal = value }
        }
        var exps: [Double] = []
        exps.reserveCapacity(values.count)
        var sumExp = 0.0
        for value in values {
            let e = Foundation.exp(value - maxVal)
            guard e.isFinite else { throw .nonFiniteLogits }
            exps.append(e)
            sumExp += e
        }
        guard sumExp.isFinite, sumExp > 0 else { throw .nonFiniteLogits }
        var probs: [Double] = []
        probs.reserveCapacity(values.count)
        for e in exps {
            let p = e / sumExp
            guard p.isFinite else { throw .nonFiniteLogits }
            probs.append(p)
        }
        return probs
    }

    private static func stableSigmoid(_ x: Double) -> Double {
        if x >= 0.0 {
            return 1.0 / (1.0 + Foundation.exp(-x))
        }
        let e = Foundation.exp(x)
        return e / (1.0 + e)
    }

    private static func argmaxIndex(_ values: [Double]) -> Int {
        var bestIdx = 0
        var bestVal = values[0]
        for idx in 1 ..< values.count where values[idx] > bestVal {
            bestVal = values[idx]
            bestIdx = idx
        }
        return bestIdx
    }
}
