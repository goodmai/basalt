import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import BasaltCore

enum AudioEncoding: Sendable, Equatable {
    case rawPcm(samplesPerToken: Int, maxTokens: Int)
    case lfm3Mel(featureSize: Int, maxTokens: Int)
}

struct AudioPromptLayout: Sendable, Equatable {
    static let lfm3DefaultMaxTokens = 3_750

    private static let lfm3SamplesPerToken: Int = {
        let extractor = LFM3AudioFeatureExtractor()
        return extractor.hopLength * extractor.encoderStride
    }()

    let marker: String
    let token: Int
    let begin: Int?
    let end: Int?
    let encoding: AudioEncoding

    var samplesPerToken: Int {
        switch encoding {
        case .rawPcm(let samplesPerToken, _): samplesPerToken
        case .lfm3Mel: Self.lfm3SamplesPerToken
        }
    }

    var maxTokens: Int? {
        switch encoding {
        case .rawPcm(_, let maxTokens), .lfm3Mel(_, let maxTokens): maxTokens
        }
    }

    init?(_ config: Gemma4UnifiedConfiguration, marker: String?) {
        guard let audio = config.audioConfiguration, let token = config.audioTokenId, let marker, !marker.isEmpty,
              audio.audioSamplesPerToken > 0, audio.audioSamplesPerToken == audio.outputProjectionDimensions,
              config.audioSoftTokensPerImage > 0 else { return nil }
        self.marker = marker
        self.token = token
        begin = config.boaTokenId
        end = config.eoaTokenId
        encoding = .rawPcm(samplesPerToken: audio.audioSamplesPerToken, maxTokens: config.audioSoftTokensPerImage)
    }

    private init?(
        audioTokenId: Int, audioEncoder: LFM3AudioEncoderConfiguration, maxTokens: Int, marker: String?,
        begin: Int? = nil, end: Int? = nil
    ) {
        guard let marker, !marker.isEmpty,
              audioEncoder.numMelBins > 0, audioEncoder.numMelBins.isMultiple(of: 8),
              maxTokens > 0 else { return nil }
        self.marker = marker
        self.token = audioTokenId
        self.begin = begin
        self.end = end
        encoding = .lfm3Mel(featureSize: audioEncoder.numMelBins, maxTokens: maxTokens)
    }

    init?(_ config: LFM3AudioConfiguration, marker: String?, maxTokens: Int = Self.lfm3DefaultMaxTokens) {
        self.init(
            audioTokenId: config.audioTokenId, audioEncoder: config.audioEncoderConfiguration,
            maxTokens: maxTokens, marker: marker)
    }

    init?(_ config: LFM3OmniConfiguration, marker: String?, maxTokens: Int = Self.lfm3DefaultMaxTokens) {
        self.init(
            audioTokenId: config.audioTokenId, audioEncoder: config.audioEncoderConfiguration,
            maxTokens: maxTokens, marker: marker,
            begin: config.visionStartTokenId, end: config.visionEndTokenId)
    }

    static func of(_ context: ModelContext) -> AudioPromptLayout? {
        if let model = context.model as? Gemma4Unified, let token = model.config.audioTokenId {
            return AudioPromptLayout(model.config, marker: context.tokenizer.convertIdToToken(token))
        }
        if let model = context.model as? LFM3Audio {
            return AudioPromptLayout(model.config, marker: context.tokenizer.convertIdToToken(model.config.audioTokenId))
        }
        if let model = context.model as? LFM3Omni {
            return AudioPromptLayout(model.config, marker: context.tokenizer.convertIdToToken(model.config.audioTokenId))
        }
        return nil
    }

    private static func pcmTokenCount(_ samples: Int, perToken: Int) -> Int {
        (samples + perToken - 1) / perToken
    }

    private static func checkLimit(_ count: Int, maxTokens: Int, samplesPerToken: Int) throws(BasaltError) {
        guard count <= maxTokens else {
            let seconds = Double(maxTokens * samplesPerToken) / AudioClip.sampleRate
            throw .invalidRequestStructure(
                details: "an audio clip of \(count) audio tokens is over this model's limit of \(maxTokens) audio tokens (\(seconds) s) per clip")
        }
    }

    func tokenCounts(_ clips: [[Float]]) throws(BasaltError) -> [Int] {
        switch encoding {
        case .rawPcm(let samplesPerToken, let maxTokens):
            var counts: [Int] = []
            for clip in clips {
                guard !clip.isEmpty else { throw .invalidRequestStructure(details: "an audio clip holds no samples") }
                let count = Self.pcmTokenCount(clip.count, perToken: samplesPerToken)
                try Self.checkLimit(count, maxTokens: maxTokens, samplesPerToken: samplesPerToken)
                counts.append(count)
            }
            return counts
        case .lfm3Mel(let featureSize, let maxTokens):
            let extractor = LFM3AudioFeatureExtractor(featureSize: featureSize)
            var counts: [Int] = []
            for clip in clips {
                guard !clip.isEmpty else { throw .invalidRequestStructure(details: "an audio clip holds no samples") }
                let count = extractor.numEncoderTokens(forFrames: extractor.numFrames(for: clip.count))
                try Self.checkLimit(count, maxTokens: maxTokens, samplesPerToken: Self.lfm3SamplesPerToken)
                counts.append(count)
            }
            return counts
        }
    }

    func marked(_ messages: [ChatMessageInput]) -> [ChatMessageInput] {
        let typed = ControlTokenGuard(tokens: [marker])
        return messages.map { message in
            let text = typed.neutralize(message.text)
            guard !message.audios.isEmpty || text != message.text else { return message }
            return ChatMessageInput(
                role: message.role, text: message.audios.isEmpty ? text : placing(message.audios.count, in: text),
                toolCalls: message.toolCalls, toolCallId: message.toolCallId, toolName: message.toolName, images: message.images
            ).withAudios(message.audios)
        }
    }

    func placing(_ count: Int, in text: String) -> String {
        let pieces = text.components(separatedBy: AudioInput.slot)
        return String(repeating: marker, count: max(0, count - pieces.count + 1)) + pieces.joined(separator: marker)
    }

    func expanded(_ tokens: [Int], counts: [Int]) throws(BasaltError) -> [Int] {
        let markers = tokens.count { $0 == token }
        guard markers == counts.count else {
            throw .invalidRequestStructure(details: "the rendered prompt holds \(markers) audio markers for \(counts.count) audio clips")
        }
        var pending = counts.makeIterator()
        var out: [Int] = []
        out.reserveCapacity(tokens.count + counts.reduce(0, +) + 2 * counts.count)
        for id in tokens {
            guard id == token, let count = pending.next() else {
                out.append(id)
                continue
            }
            if let begin { out.append(begin) }
            out.append(contentsOf: repeatElement(token, count: count))
            if let end { out.append(end) }
        }
        return out
    }

    private func processedAudio(_ clips: [[Float]]) throws(BasaltError) -> LMInput.ProcessedAudio {
        switch encoding {
        case .rawPcm(let samplesPerToken, _):
            let rows = concatenated(clips.map { clip -> MLXArray in
                let count = Self.pcmTokenCount(clip.count, perToken: samplesPerToken)
                return padded(MLXArray(clip), width: IntOrPair((0, count * samplesPerToken - clip.count))).reshaped(count, samplesPerToken)
            })
            return LMInput.ProcessedAudio(features: rows)
        case .lfm3Mel(let featureSize, _):
            let extractor = LFM3AudioFeatureExtractor(featureSize: featureSize)
            do {
                let extracted = try extractor.extract(waveforms: clips.map { MLXArray($0) })
                return LMInput.ProcessedAudio(features: extracted.features, mask: extracted.attentionMask)
            } catch {
                throw BasaltError.invalidRequestStructure(details: "failed to extract LFM3 audio features: \(error.localizedDescription)")
            }
        }
    }

    func attach(_ clips: [[Float]], to input: LMInput) throws(BasaltError) -> LMInput {
        let counts = try tokenCounts(clips)
        let prompt = input.text.tokens
        let ids = try expanded(prompt.asArray(Int.self), counts: counts)
        let audio = try processedAudio(clips)
        let tokens = MLXArray(ids.map(Int32.init)).asType(prompt.dtype).reshaped(1, ids.count)
        return LMInput(
            text: LMInput.Text(tokens: tokens, mask: input.text.mask.map { ones(like: tokens).asType($0.dtype) }),
            image: input.image, video: input.video, audio: audio)
    }
}

extension MLXInferenceEngine {
    func checkAudio(_ messages: [ChatMessageInput]?, container: ModelContainer) async throws(BasaltError) -> AudioPromptLayout? {
        guard let messages, messages.contains(where: { !$0.audios.isEmpty }) else { return nil }
        try AudioInput.checkLimits(messages.flatMap(\.audios))
        let (name, layout) = await container.perform { context in (context.configuration.name, AudioPromptLayout.of(context)) }
        guard let layout else {
            let model = ModelCache.canonicalRepoId(from: modelFacts.description.isEmpty ? name : modelFacts.description)
            throw .invalidRequestStructure(details: "\(model) does not take audio input; input_audio needs a Gemma 4 unified or LFM3 Audio/Omni model")
        }
        return layout
    }
}

extension GenerationRequest {
    var withoutAudioSamples: GenerationRequest {
        guard let messages, messages.contains(where: { !$0.audios.isEmpty }) else { return self }
        return withMessages(messages.map { $0.withAudios($0.audios.map(\.withoutSamples)) })
    }
}
