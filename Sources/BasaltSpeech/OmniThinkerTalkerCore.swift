import Foundation
import BasaltCore

public enum OmniModelVariant: String, Sendable, Codable, Equatable, CaseIterable {
    case qwen25Omni = "qwen2_5_omni"
    case qwen3Omni = "qwen3_omni"
}

public enum OmniModality: String, Sendable, Codable, Equatable, CaseIterable {
    case text
    case audio
    case vision
}

public struct OmniThinkerTalkerSpec: Sendable, Codable, Equatable {
    public var variant: OmniModelVariant
    public var thinkerHiddenSize: Int
    public var talkerHiddenSize: Int
    public var textVocabSize: Int
    public var numCodebooks: Int
    public var codebookSize: Int
    public var sampleRate: Int
    public var samplesPerPacket: Int

    public init(
        variant: OmniModelVariant = .qwen3Omni,
        thinkerHiddenSize: Int = 32,
        talkerHiddenSize: Int = 24,
        textVocabSize: Int = 128,
        numCodebooks: Int = 4,
        codebookSize: Int = 32
    ) {
        self.variant = variant
        self.thinkerHiddenSize = thinkerHiddenSize
        self.talkerHiddenSize = talkerHiddenSize
        self.textVocabSize = textVocabSize
        self.numCodebooks = numCodebooks
        self.codebookSize = codebookSize
        self.sampleRate = SpeechRequest.defaultSampleRate
        self.samplesPerPacket = 240
    }

    public func validated(path: String) throws(BasaltError) -> OmniThinkerTalkerSpec {
        guard AudioChunk.validSampleRateRange.contains(sampleRate) else {
            throw .modelConfigurationInvalid(path: path, reason: "omni: sample_rate \(sampleRate) outside valid range")
        }
        guard thinkerHiddenSize > 0, talkerHiddenSize > 0, textVocabSize >= 2 else {
            throw .modelConfigurationInvalid(path: path, reason: "omni: hidden sizes and vocab_size must be positive")
        }
        guard numCodebooks >= 1, codebookSize >= 2, samplesPerPacket >= 16 else {
            throw .modelConfigurationInvalid(path: path, reason: "omni: invalid codebook or packet geometry")
        }
        return self
    }

    public var expectedShapes: [String: [Int]] {
        var shapes: [String: [Int]] = [
            "thinker_to_talker.weight": [talkerHiddenSize, thinkerHiddenSize],
            "thinker_to_talker.bias": [talkerHiddenSize],
            "talker.text_embed.weight": [textVocabSize, talkerHiddenSize],
            "talker.state_proj.weight": [talkerHiddenSize, talkerHiddenSize],
            "code2wav.wave_head.weight": [samplesPerPacket, talkerHiddenSize],
            "code2wav.wave_head.bias": [samplesPerPacket],
        ]
        for q in 0 ..< numCodebooks {
            shapes["talker.codebook_heads.\(q).weight"] = [codebookSize, talkerHiddenSize]
            shapes["code2wav.codebook_embeds.\(q).weight"] = [codebookSize, talkerHiddenSize]
        }
        return shapes
    }
}

public struct OmniThinkerStep: Sendable, Equatable {
    public let stepIndex: Int
    public let textToken: Int32
    public let textPiece: String
    public let hiddenState: [Float]
    public let modalities: [OmniModality]
    public let isFinal: Bool

    public init(
        stepIndex: Int,
        textToken: Int32,
        textPiece: String,
        hiddenState: [Float],
        modalities: [OmniModality] = [.text, .audio],
        isFinal: Bool = false
    ) {
        self.stepIndex = stepIndex
        self.textToken = textToken
        self.textPiece = textPiece
        self.hiddenState = hiddenState
        self.modalities = modalities
        self.isFinal = isFinal
    }
}

public struct OmniStreamPacket: Sendable, Equatable {
    public let packetIndex: Int
    public let textToken: Int32
    public let textPiece: String
    public let codecTokens: [Int32]
    public let pcmSamples: [Float]
    public let sampleRate: Int
    public let isFinal: Bool
    public let sessionEpoch: UInt64
}

public struct OmniThinkerTalkerState: Sendable, Equatable {
    public var talkerHidden: [Float]
    public var packetIndex: Int
    public var emittedTextTokens: [Int32]
    public var emittedCodecFrames: [[Int32]]
    public var sessionEpoch: UInt64

    public init(talkerHiddenSize: Int, sessionEpoch: UInt64 = 1) {
        self.talkerHidden = Array(repeating: 0, count: max(1, talkerHiddenSize))
        self.packetIndex = 0
        self.emittedTextTokens = []
        self.emittedCodecFrames = []
        self.sessionEpoch = sessionEpoch
    }

    public mutating func reset(bumpEpoch: Bool) {
        if bumpEpoch {
            sessionEpoch &+= 1
        }
        talkerHidden = Array(repeating: 0, count: talkerHidden.count)
        packetIndex = 0
        emittedTextTokens.removeAll()
        emittedCodecFrames.removeAll()
    }
}

public enum OmniKeyMapper {
    public static func isIgnoredThinkerKey(_ key: String) -> Bool {
        key.hasPrefix("thinker.model.")
            || key.hasPrefix("thinker.lm_head.")
            || key.hasPrefix("thinker.visual.")
            || key.hasPrefix("thinker.audio_tower.")
            || key == "initted"
            || key == "step"
    }

    public static func remap(_ raw: String) -> String {
        let prefixes: [(from: String, to: String)] = [
            ("talker.thinker_to_talker.", "thinker_to_talker."),
            ("talker.thinker_proj.", "thinker_to_talker."),
            ("thinker.proj.", "thinker_to_talker."),
            ("talker.model.embed_tokens.", "talker.text_embed."),
            ("talker.codec_head.", "talker.codebook_heads."),
            ("talker.mtp_heads.", "talker.codebook_heads."),
            ("token2wav.codebook_embeds.", "code2wav.codebook_embeds."),
            ("token2wav.wave_head.", "code2wav.wave_head."),
            ("token2wav.", "code2wav."),
        ]
        for pair in prefixes where raw.hasPrefix(pair.from) {
            return pair.to + raw.dropFirst(pair.from.count)
        }
        return raw
    }
}

public struct OmniThinkerTalkerBridge: Sendable {
    public let spec: OmniThinkerTalkerSpec
    public let loadReport: StrictWeightLoadReport
    private let weights: [String: SpeechTensor]

    public init(directory: URL, spec: OmniThinkerTalkerSpec) throws(BasaltError) {
        let validated = try spec.validated(path: directory.path)
        let (raw, sourcePath) = try SpeechSafetensorsStore.readDirectory(
            at: directory,
            preferredFiles: ["omni_talker.safetensors", "model.safetensors"],
            allowMultiShardFallback: true,
            family: validated.variant.rawValue
        )
        var mapped: [String: SpeechTensor] = [:]
        for key in raw.keys.sorted() {
            if OmniKeyMapper.isIgnoredThinkerKey(key) { continue }
            guard let tensor = raw[key] else { continue }
            let targetKey = OmniKeyMapper.remap(key)
            guard mapped[targetKey] == nil else {
                throw .weightsCorrupted(path: sourcePath, reason: "\(validated.variant.rawValue): duplicate mapped key '\(targetKey)'")
            }
            mapped[targetKey] = tensor
        }
        try SpeechSafetensorsStore.verifyStrict(
            expectedShapes: validated.expectedShapes,
            mapped: mapped,
            family: validated.variant.rawValue,
            path: sourcePath
        )
        self.spec = validated
        self.weights = mapped
        self.loadReport = StrictWeightLoadReport(
            family: validated.variant.rawValue,
            sourcePath: sourcePath,
            checkpointKeyCount: raw.count,
            loadedParameterCount: mapped.count
        )
    }

    public func step(
        _ thinkerStep: OmniThinkerStep,
        state: inout OmniThinkerTalkerState
    ) throws(BasaltError) -> OmniStreamPacket {
        guard thinkerStep.hiddenState.count == spec.thinkerHiddenSize else {
            throw .invalidRequestStructure(
                details: "omni: expected Thinker hidden dim \(spec.thinkerHiddenSize), got \(thinkerStep.hiddenState.count)"
            )
        }
        guard thinkerStep.hiddenState.allSatisfy(\.isFinite) else {
            throw .nonFiniteLogits
        }
        let projW = try requireWeight("thinker_to_talker.weight")
        let projB = try requireWeight("thinker_to_talker.bias")
        let textTable = try requireWeight("talker.text_embed.weight")
        let stateW = try requireWeight("talker.state_proj.weight")

        let projected = SpeechDenseMath.linear(thinkerStep.hiddenState, weight: projW, bias: projB)
        let textEmb = SpeechDenseMath.embeddingRow(textTable, index: thinkerStep.textToken)
        let recurrent = SpeechDenseMath.linear(state.talkerHidden, weight: stateW)
        let nextHidden = (0 ..< spec.talkerHiddenSize).map { i in
            Float(tanh(Double(projected[i]) + Double(textEmb[i]) + Double(recurrent[i])))
        }
        state.talkerHidden = nextHidden
        let (codes, pcm) = try decodeCodecTokensAndWave(hidden: nextHidden)
        let idx = state.packetIndex
        state.packetIndex += 1
        state.emittedTextTokens.append(thinkerStep.textToken)
        state.emittedCodecFrames.append(codes)
        return OmniStreamPacket(
            packetIndex: idx,
            textToken: thinkerStep.textToken,
            textPiece: thinkerStep.textPiece,
            codecTokens: codes,
            pcmSamples: pcm,
            sampleRate: spec.sampleRate,
            isFinal: thinkerStep.isFinal,
            sessionEpoch: state.sessionEpoch
        )
    }

    private func decodeCodecTokensAndWave(hidden: [Float]) throws(BasaltError) -> (codes: [Int32], pcm: [Float]) {
        var codes: [Int32] = []
        codes.reserveCapacity(spec.numCodebooks)
        var wavLatent = Array(repeating: Float(0), count: spec.talkerHiddenSize)
        for q in 0 ..< spec.numCodebooks {
            let head = try requireWeight("talker.codebook_heads.\(q).weight")
            let token = Self.argMax(SpeechDenseMath.linear(hidden, weight: head))
            codes.append(token)
            let embTable = try requireWeight("code2wav.codebook_embeds.\(q).weight")
            let emb = SpeechDenseMath.embeddingRow(embTable, index: token)
            let scale = Float(1.0 / Double(q + 1))
            for i in 0 ..< spec.talkerHiddenSize {
                wavLatent[i] += emb[i] * scale
            }
        }
        let waveHeadW = try requireWeight("code2wav.wave_head.weight")
        let waveHeadB = try requireWeight("code2wav.wave_head.bias")
        let pcm = SpeechDenseMath.linear(wavLatent, weight: waveHeadW, bias: waveHeadB)
            .map { Float(tanh(Double($0))) }
        return (codes, pcm)
    }

    private func requireWeight(_ key: String) throws(BasaltError) -> SpeechTensor {
        guard let tensor = weights[key] else {
            throw .weightsCorrupted(path: loadReport.sourcePath, reason: "omni: missing runtime tensor '\(key)'")
        }
        return tensor
    }

    private static func argMax(_ values: [Float]) -> Int32 {
        guard !values.isEmpty else { return 0 }
        var bestIdx = 0
        var bestVal = values[0]
        for idx in 1 ..< values.count where values[idx] > bestVal {
            bestVal = values[idx]
            bestIdx = idx
        }
        return Int32(bestIdx)
    }
}

public actor OmniThinkerTalkerSession {
    private let bridge: OmniThinkerTalkerBridge
    private var state: OmniThinkerTalkerState
    private var closed = false

    public init(bridge: OmniThinkerTalkerBridge) {
        self.bridge = bridge
        self.state = OmniThinkerTalkerState(talkerHiddenSize: bridge.spec.talkerHiddenSize)
    }

    public var snapshot: OmniThinkerTalkerState { state }

    public func step(_ thinkerStep: OmniThinkerStep) throws(BasaltError) -> OmniStreamPacket {
        guard !closed else { throw .modelNotLoaded }
        return try bridge.step(thinkerStep, state: &state)
    }

    public func stream(
        _ thinkerStream: AsyncThrowingStream<OmniThinkerStep, any Error>
    ) -> AsyncThrowingStream<OmniStreamPacket, any Error> {
        let startEpoch = state.sessionEpoch
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    for try await thinkerStep in thinkerStream {
                        try Task.checkCancellation()
                        guard let packet = try self.stepIfEpochMatches(thinkerStep, expectedEpoch: startEpoch) else {
                            break
                        }
                        continuation.yield(packet)
                        if packet.isFinal { break }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    public func interrupt() {
        guard !closed else { return }
        state.reset(bumpEpoch: true)
    }

    public func close() {
        withTaskCancellationShield {
            guard !closed else { return }
            closed = true
            state.reset(bumpEpoch: true)
        }
    }

    private func stepIfEpochMatches(
        _ thinkerStep: OmniThinkerStep,
        expectedEpoch: UInt64
    ) throws(BasaltError) -> OmniStreamPacket? {
        guard !closed, state.sessionEpoch == expectedEpoch else { return nil }
        return try bridge.step(thinkerStep, state: &state)
    }
}

extension OmniThinkerTalkerSpec {
    public func toMLXConfig(
        audioFeatureDim: Int? = nil,
        visionFeatureDim: Int? = nil
    ) -> QwenOmniThinkerTalkerConfig {
        var config = QwenOmniThinkerTalkerConfig(
            thinkerHiddenSize: thinkerHiddenSize,
            talkerHiddenSize: talkerHiddenSize,
            textVocabSize: textVocabSize,
            numCodebooks: numCodebooks,
            codebookSize: codebookSize,
            samplesPerPacket: samplesPerPacket
        )
        config.sampleRate = sampleRate
        config.audioFeatureDim = audioFeatureDim ?? thinkerHiddenSize
        config.visionFeatureDim = visionFeatureDim ?? thinkerHiddenSize
        return config
    }
}
