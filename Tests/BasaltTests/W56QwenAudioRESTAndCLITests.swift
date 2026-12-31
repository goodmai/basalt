import ArgumentParser
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import NIOCore
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private final class W56CallCounter: Sendable {
    private let state = Mutex<Int>(0)

    func increment() {
        state.withLock { $0 += 1 }
    }

    var value: Int {
        state.withLock { $0 }
    }
}

private final class W56StubTransport: QwenAudioHTTPTransport {
    let requests = Mutex<[(url: String, body: Data)]>([])
    let reply: @Sendable (URL, Data) -> QwenAudioHTTPResponse

    init(reply: @escaping @Sendable (URL, Data) -> QwenAudioHTTPResponse) {
        self.reply = reply
    }

    func post(url: URL, body: Data) async throws -> QwenAudioHTTPResponse {
        requests.withLock { $0.append((url.absoluteString, body)) }
        return reply(url, body)
    }
}

private enum W56AudioFixtures {
    static func sineWAV(frames: Int = 3_840, sampleRate: Int = 16_000, freqHz: Double = 440.0) -> Data {
        let samples = (0 ..< frames).map { idx in
            Float(sin(2.0 * Double.pi * freqHz * Double(idx) / Double(sampleRate))) * 0.25
        }
        return WAVEncoder.encode(samples: samples, sampleRate: sampleRate)
    }

    static func sineWAVBase64(frames: Int = 3_840, sampleRate: Int = 16_000, freqHz: Double = 440.0) -> String {
        sineWAV(frames: frames, sampleRate: sampleRate, freqHz: freqHz).base64EncodedString()
    }

    static func makeRouter(
        alignmentControl: QwenAudioAlignmentControl? = nil,
        decisionControl: QwenAudioDecisionControl? = nil
    ) -> Router<BasicRequestContext> {
        let router = Router(context: BasicRequestContext.self)
        QwenAudioDecisionAndAlignController(
            alignmentControl: alignmentControl,
            decisionControl: decisionControl
        ).add(to: router.group("/v1"))
        return router
    }

    static func writeTempWAV(_ data: Data) throws -> (dir: URL, file: URL) {
        let dir = FileManager.default.temporaryDirectory.appending(path: "w56-qwen-audio-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let file = dir.appending(path: "sample.wav")
        try data.write(to: file)
        return (dir, file)
    }
}

@Suite("W56QwenAudioRESTAndCLITests", .serialized)
struct W56QwenAudioRESTAndCLITests {
    @Test("QwenAudioTranscriptionOptions validates 153-language catalog, glossary limits, speaker bounds, and timestamp resolution")
    func transcriptionOptions153LanguagesGlossaryAndSpeakerBounds() throws {
        #expect(QwenAudioLanguageCatalog.supportedCodes.count == 153)
        #expect(QwenAudioTranscriptionOptions.supportedLanguageCount == 153)

        let valid = try QwenAudioTranscriptionOptions(
            language: "en-US",
            contextGlossary: ["Qwen3-ASR", "Basalt"],
            diarize: true,
            maxSpeakers: 4,
            wordTimestamps: true,
            timestampSegmentMs: 80
        ).validated()
        #expect(valid.language == "en-us")
        #expect(valid.contextGlossary == ["Qwen3-ASR", "Basalt"])
        #expect(valid.maxSpeakers == 4 && valid.timestampSegmentMs == 80)

        let autoLang = try QwenAudioTranscriptionOptions(language: "auto").validated()
        #expect(autoLang.language == nil)
        #expect(try QwenAudioTranscriptionOptions(language: "Chinese").validated().language == "zh")
        #expect(try QwenAudioTranscriptionOptions(language: "Cantonese").validated().language == "yue")
        #expect(try QwenAudioTranscriptionOptions(language: "Russian").validated().language == "ru")

        for badLang in ["", "   ", "zz", "klingon", "../en", "en-invalidtoolong", "en-US-extra-part"] {
            #expect(throws: BasaltError.self) {
                _ = try QwenAudioTranscriptionOptions(language: badLang).validated()
            }
        }
        let oversizedGlossary = (0 ..< 257).map { "term_\($0)" }
        let longTerm = String(repeating: "a", count: 129)
        let totalOverflowGlossary = (0 ..< 80).map { "term_\($0)_" + String(repeating: "x", count: 100) }
        for badGlossary in [[""], ["  "], ["a\nb"], ["dup", "DUP"], oversizedGlossary, [longTerm], totalOverflowGlossary] {
            #expect(throws: BasaltError.self) {
                _ = try QwenAudioTranscriptionOptions(contextGlossary: badGlossary).validated()
            }
        }
        for badSpeakers in [0, -1, 33] {
            #expect(throws: BasaltError.self) {
                _ = try QwenAudioTranscriptionOptions(diarize: true, maxSpeakers: badSpeakers).validated()
            }
        }
        for badSegmentMs in [0, 9, 1_001] {
            #expect(throws: BasaltError.self) {
                _ = try QwenAudioTranscriptionOptions(timestampSegmentMs: badSegmentMs).validated()
            }
        }
    }

    @Test("QwenAudio4ASRFormatter parses options, formats system prompt, canonicalizes glossary terms, and diarizes segments")
    func formatterGlossaryDiarizationAndVerboseJSON() throws {
        let parsed = try QwenAudio4ASRFormatter.parseOptions(from: [
            "language": "English",
            "context_glossary": #"["Qwen3-ASR","MLX"]"#,
            "diarize": "true",
            "max_speakers": "3",
            "word_timestamps": "true",
            "timestamp_segment_ms": "80",
        ])
        #expect(parsed.language == "en" && parsed.diarize && parsed.maxSpeakers == 3)
        #expect(parsed.contextGlossary == ["Qwen3-ASR", "MLX"])

        let prompt = try QwenAudio4ASRFormatter.systemPrompt(for: parsed)
        #expect(prompt.contains("language: en"))
        #expect(prompt.contains("glossary: Qwen3-ASR, MLX"))
        #expect(prompt.contains("diarize: true (max_speakers=3)"))

        let aligned = [
            Qwen3AlignedWordTimestamp(word: "qwen3-asr", startMs: 0, endMs: 240, startClassIndex: 0, endClassIndex: 3),
            Qwen3AlignedWordTimestamp(word: "runs", startMs: 260, endMs: 420, startClassIndex: 3, endClassIndex: 5),
            Qwen3AlignedWordTimestamp(word: "on", startMs: 1_300, endMs: 1_460, startClassIndex: 16, endClassIndex: 18),
            Qwen3AlignedWordTimestamp(word: "mlx.", startMs: 1_500, endMs: 1_760, startClassIndex: 18, endClassIndex: 22),
        ]
        let enriched = try QwenAudio4ASRFormatter.enrich(
            transcription: Transcription(text: "qwen3-asr runs on mlx.", language: "en"),
            options: parsed,
            model: "Qwen/Qwen-Audio-4-ASR",
            duration: 2.0,
            speakerLabels: ["host", "guest"],
            alignedWords: aligned
        )
        #expect(enriched.text == "Qwen3-ASR runs on MLX.")
        #expect(enriched.speakers == ["host", "guest"])
        #expect(enriched.segments.count == 2)
        #expect(enriched.segments[0].speaker == "host" && enriched.segments[0].text == "Qwen3-ASR runs")
        #expect(enriched.segments[1].speaker == "guest" && enriched.segments[1].text == "on MLX.")
        let words = try #require(enriched.words)
        #expect(words.count == 4 && words[0].word == "Qwen3-ASR" && words[3].word == "MLX.")

        let encoded = try QwenAudio4ASRFormatter.encodeJSON(enriched)
        let decoded = try JSONDecoder().decode(QwenAudioEnrichedTranscription.self, from: encoded)
        #expect(decoded == enriched)

        #expect(throws: BasaltError.self) {
            _ = try QwenAudio4ASRFormatter.parseOptions(from: ["diarize": "maybe"])
        }
        #expect(throws: BasaltError.self) {
            _ = try QwenAudio4ASRFormatter.parseOptions(from: ["context_glossary": "[broken"])
        }
    }
}

extension W56QwenAudioRESTAndCLITests {
    @Test("REST /v1/audio/alignments rejects malformed JSON, duplicate/unknown keys, bad audio/language/glossary/speakers, and oversized bodies BEFORE execution")
    func alignmentRESTFailClosedBeforeExecution() async throws {
        let counter = W56CallCounter()
        let control = QwenAudioAlignmentControl.fromClassIndexPredictor(modelName: "stub-aligner") { req throws(BasaltError) in
            counter.increment()
            return (0 ..< (req.words.count * 2)).map { $0 }
        }
        let app = Application(router: W56AudioFixtures.makeRouter(alignmentControl: control))
        let wav = W56AudioFixtures.sineWAVBase64()
        let headers: HTTPFields = [.contentType: "application/json"]
        let badPayloads: [String] = [
            "", "{broken", "[]",
            #"{"audio":"\#(wav)","audio":"\#(wav)","text":"hello"}"#,
            #"{"audio":"\#(wav)","text":"hello","extra_field":1}"#,
            #"{"audio":"not-base64!!!","text":"hello"}"#,
            #"{"audio":"\#(Data("not wav".utf8).base64EncodedString())","text":"hello"}"#,
            #"{"audio":"\#(wav)","text":"   "}"#,
            #"{"audio":"\#(wav)","text":"hello","format":"ogg"}"#,
            #"{"audio":"\#(wav)","text":"hello","sample_rate":44100}"#,
            #"{"audio":"\#(wav)","text":"hello","language":"klingon"}"#,
            #"{"audio":"\#(wav)","text":"hello","context_glossary":["dup","DUP"]}"#,
            #"{"audio":"\#(wav)","text":"hello","max_speakers":0}"#,
            #"{"audio":"\#(wav)","text":"hello","max_speakers":2,"speaker_labels":["a","b","c"]}"#,
            #"{"audio":"\#(wav)","text":"hello","timestamp_segment_ms":5}"#,
            #"{"audio":"\#(wav)","text":"hello","max_duration_ms":-1}"#,
        ]

        try await app.test(.router) { client in
            for payload in badPayloads {
                try await client.execute(
                    uri: "/v1/audio/alignments", method: .post, headers: headers, body: ByteBuffer(string: payload)
                ) { res in
                    #expect(res.status == .badRequest)
                }
            }
            let tooBig = ByteBuffer(repeating: UInt8(ascii: " "), count: QwenAudioDecisionAndAlignController.bodyLimit + 32)
            try await client.execute(uri: "/v1/audio/alignments", method: .post, headers: headers, body: tooBig) { res in
                #expect(res.status == .contentTooLarge)
            }
        }
        #expect(counter.value == 0)
    }

    @Test("REST /v1/audio/decisions enforces choice 2..64, noul binary, score 2..10, and validates BEFORE 503/execution")
    func decisionRESTFailClosedAnd503Order() async throws {
        let counter = W56CallCounter()
        let control = QwenAudioDecisionControl.fromLogitsPredictor(modelName: "stub-jev") { _ throws(BasaltError) in
            counter.increment()
            return QwenAudioJevRawLogits(choiceLogits: [1.0, 2.0], noulLogit: 1.0, scoreLogits: Array(repeating: 0.0, count: 10))
        }
        let wav = W56AudioFixtures.sineWAVBase64()
        let headers: HTTPFields = [.contentType: "application/json"]
        let sixtyFive = (0 ..< 65).map { "\"opt_\($0)\"" }.joined(separator: ",")
        let badPayloads: [String] = [
            "", "{broken",
            #"{"audio":"\#(wav)","prompt":"q","mode":"noul","mode":"noul"}"#,
            #"{"audio":"\#(wav)","prompt":"q","mode":"noul","unknown":true}"#,
            #"{"audio":"\#(wav)","prompt":"  ","mode":"noul"}"#,
            #"{"audio":"\#(wav)","prompt":"q","mode":"choice","options":["only_one"]}"#,
            "{\"audio\":\"\(wav)\",\"prompt\":\"q\",\"mode\":\"choice\",\"options\":[\(sixtyFive)]}",
            #"{"audio":"\#(wav)","prompt":"q","mode":"choice","options":["a","a"]}"#,
            #"{"audio":"\#(wav)","prompt":"q","mode":"choice","options":["a","b"],"score_levels":5}"#,
            #"{"audio":"\#(wav)","prompt":"q","mode":"noul","options":["yes","no"]}"#,
            #"{"audio":"\#(wav)","prompt":"q","mode":"noul","score_levels":5}"#,
            #"{"audio":"\#(wav)","prompt":"q","mode":"score","score_levels":1}"#,
            #"{"audio":"\#(wav)","prompt":"q","mode":"score","score_levels":11}"#,
            #"{"audio":"\#(wav)","prompt":"q","mode":"score","score_levels":5,"min_score":5,"max_score":1}"#,
            #"{"audio":"\#(wav)","prompt":"q","mode":"score","options":["a","b"]}"#,
            #"{"audio":"\#(wav)","prompt":"q","mode":"noul","decision_position":-1}"#,
        ]

        try await Application(router: W56AudioFixtures.makeRouter(decisionControl: control)).test(.router) { client in
            for payload in badPayloads {
                try await client.execute(
                    uri: "/v1/audio/decisions", method: .post, headers: headers, body: ByteBuffer(string: payload)
                ) { res in
                    #expect(res.status == .badRequest)
                }
            }
        }
        #expect(counter.value == 0)
    }
}

extension W56QwenAudioRESTAndCLITests {
    @Test("Unconfigured REST alignment and decision controllers validate 400 BEFORE returning 503")
    func unconfiguredControllersValidateBefore503() async throws {
        let wav = W56AudioFixtures.sineWAVBase64()
        let headers: HTTPFields = [.contentType: "application/json"]
        try await Application(router: W56AudioFixtures.makeRouter()).test(.router) { client in
            try await client.execute(
                uri: "/v1/audio/decisions", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"audio":"\#(wav)","prompt":"q","mode":"choice","options":["only_one"]}"#)
            ) { res in
                #expect(res.status == .badRequest)
            }
            try await client.execute(
                uri: "/v1/audio/alignments", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"audio":"\#(wav)","text":"hello","language":"klingon"}"#)
            ) { res in
                #expect(res.status == .badRequest)
            }
            try await client.execute(
                uri: "/v1/audio/decisions", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"audio":"\#(wav)","prompt":"Is speech?","mode":"noul"}"#)
            ) { res in
                #expect(res.status == .serviceUnavailable)
            }
            try await client.execute(
                uri: "/v1/audio/alignments", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"audio":"\#(wav)","text":"hello world"}"#)
            ) { res in
                #expect(res.status == .serviceUnavailable)
            }
        }
    }

    @Test("REST alignment and decision controllers wire Qwen3ForcedAlignmentCore and QwenAudioJevDecisionCore across all modes")
    func coreWiredControllersProduceExpectedOutputs() async throws {
        let alignControl = QwenAudioAlignmentControl.fromClassIndexPredictor(modelName: "qwen3-align", classifyNum: 32) { _ in
            [1, 2, 10, 4, 15, 18]
        }
        let decControl = QwenAudioDecisionControl.fromLogitsPredictor(modelName: "qwen-jev") { req in
            switch req.question {
            case .choice:
                return QwenAudioJevRawLogits(choiceLogits: [0.0, 3.0, 0.5], audioFrameCount: 4)
            case .noul:
                return QwenAudioJevRawLogits(noulLogit: 2.0, audioFrameCount: 4)
            case .score:
                return QwenAudioJevRawLogits(scoreLogits: Array(repeating: 0.0, count: 10), audioFrameCount: 4)
            }
        }
        let app = Application(router: W56AudioFixtures.makeRouter(alignmentControl: alignControl, decisionControl: decControl))
        let wav = W56AudioFixtures.sineWAVBase64(frames: 32_000)
        let headers: HTTPFields = [.contentType: "application/json"]

        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/audio/alignments", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"audio":"\#(wav)","text":"hello qwen world","context_glossary":["Qwen"],"diarize":true,"max_speakers":2,"speaker_labels":["host","guest"]}"#)
            ) { res in
                #expect(res.status == .ok)
                let out = try JSONDecoder().decode(QwenAudioAlignmentResponse.self, from: Data(res.body.readableBytesView))
                #expect(out.object == "audio.alignment" && out.words.count == 3)
                #expect(out.words[1].word == "Qwen" && out.words[1].startMs == 240.0 && out.words[1].endMs == 320.0)
                #expect(out.speakers == ["host", "guest"] && out.segments.count == 2)
            }
            try await client.execute(
                uri: "/v1/audio/decisions", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"audio":"\#(wav)","prompt":"Classify","mode":"choice","options":["speech","music","noise"]}"#)
            ) { res in
                #expect(res.status == .ok)
                let out = try JSONDecoder().decode(QwenAudioDecisionResponse.self, from: Data(res.body.readableBytesView))
                #expect(out.mode == .choice && out.selectedIndex == 1 && out.selectedOption == "music")
                #expect(out.audioFrameCount == 4)
            }
            try await client.execute(
                uri: "/v1/audio/decisions", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"audio":"\#(wav)","prompt":"Active voice?","mode":"noul"}"#)
            ) { res in
                #expect(res.status == .ok)
                let out = try JSONDecoder().decode(QwenAudioDecisionResponse.self, from: Data(res.body.readableBytesView))
                #expect(out.mode == .noul && out.verdict == true && out.probability > 0.85)
            }
            try await client.execute(
                uri: "/v1/audio/decisions", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"audio":"\#(wav)","prompt":"MOS","mode":"score"}"#)
            ) { res in
                #expect(res.status == .ok)
                let out = try JSONDecoder().decode(QwenAudioDecisionResponse.self, from: Data(res.body.readableBytesView))
                let expected = try #require(out.expectedScore)
                #expect(out.mode == .score && abs(expected - 5.5) < 1e-9)
            }
        }
    }
}

extension W56QwenAudioRESTAndCLITests {
    @Test("End-to-end TinyModel.make(.qwen3ForcedAligner) dispatches through /v1/audio/alignments deterministically (#228)")
    func tinyQwen3ForcedAlignerControllerDispatch() async throws {
        let model = try #require(try TinyModel.make(.qwen3ForcedAligner) as? Qwen3ASRModel)
        let session = Qwen3ForcedAlignerSession(model: model, modelName: "tiny-qwen3-forced-aligner")
        defer { await withTaskCancellationShield { await session.close() } }
        let app = Application(router: W56AudioFixtures.makeRouter(alignmentControl: session.makeControl()))
        let wav = W56AudioFixtures.sineWAVBase64(frames: 3_840)
        let payload = #"{"audio":"\#(wav)","text":"hello qwen basalt","language":"en","context_glossary":["Qwen","Basalt"],"diarize":true,"max_speakers":2,"speaker_labels":["host","guest"],"timestamp_segment_ms":80}"#
        let headers: HTTPFields = [.contentType: "application/json"]

        try await app.test(.router) { client in
            var firstDecoded: QwenAudioAlignmentResponse?
            for _ in 0 ..< 2 {
                try await client.execute(
                    uri: "/v1/audio/alignments", method: .post, headers: headers, body: ByteBuffer(string: payload)
                ) { res in
                    #expect(res.status == .ok)
                    let decoded = try JSONDecoder().decode(QwenAudioAlignmentResponse.self, from: Data(res.body.readableBytesView))
                    #expect(decoded.model == "tiny-qwen3-forced-aligner")
                    #expect(decoded.language == "en" && decoded.words.count == 3)
                    #expect(decoded.words.map(\.word) == ["hello", "Qwen", "Basalt"])
                    #expect(decoded.words[0].startMs <= decoded.words[0].endMs)
                    #expect(decoded.words[0].endMs <= decoded.words[1].startMs)
                    #expect(decoded.words[1].endMs <= decoded.words[2].startMs)
                    #expect(decoded.words[2].endMs <= 240.0 + 1e-6)
                    #expect(!decoded.segments.isEmpty && !decoded.speakers.isEmpty)
                    if let prev = firstDecoded {
                        #expect(decoded == prev)
                    } else {
                        firstDecoded = decoded
                    }
                }
            }
        }
    }

    @Test("End-to-end TinyModel.make(.qwenAudioJev) dispatches choice, noul, and score through /v1/audio/decisions (#228)")
    func tinyQwenAudioJevControllerDispatch() async throws {
        let model = try #require(try TinyModel.make(.qwenAudioJev) as? QwenAudioJevModel)
        let session = QwenAudioJevSession(model: model, modelName: "tiny-qwen-audio-jev")
        defer { await withTaskCancellationShield { await session.close() } }
        let app = Application(router: W56AudioFixtures.makeRouter(decisionControl: session.makeControl()))
        let wav = W56AudioFixtures.sineWAVBase64(frames: 3_840)
        let headers: HTTPFields = [.contentType: "application/json"]

        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/audio/decisions", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"audio":"\#(wav)","prompt":"Detect emotion","mode":"choice","options":["happy","sad","angry","neutral"]}"#)
            ) { res in
                #expect(res.status == .ok)
                let out = try JSONDecoder().decode(QwenAudioDecisionResponse.self, from: Data(res.body.readableBytesView))
                #expect(out.model == "tiny-qwen-audio-jev" && out.mode == .choice && out.audioFrameCount == 3)
                #expect(out.selectedOption != nil && out.probabilities.count == 4)
                #expect(abs(out.probabilities.reduce(0, +) - 1.0) < 1e-9)
            }
            try await client.execute(
                uri: "/v1/audio/decisions", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"audio":"\#(wav)","prompt":"Contains speech?","mode":"noul"}"#)
            ) { res in
                #expect(res.status == .ok)
                let out = try JSONDecoder().decode(QwenAudioDecisionResponse.self, from: Data(res.body.readableBytesView))
                #expect(out.mode == .noul && out.verdict != nil && out.audioFrameCount == 3)
                #expect(out.probability.isFinite && (0.0 ... 1.0).contains(out.probability))
            }
            try await client.execute(
                uri: "/v1/audio/decisions", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"audio":"\#(wav)","prompt":"Rate quality","mode":"score","score_levels":5,"min_score":1,"max_score":5}"#)
            ) { res in
                #expect(res.status == .ok)
                let out = try JSONDecoder().decode(QwenAudioDecisionResponse.self, from: Data(res.body.readableBytesView))
                let score = try #require(out.expectedScore)
                #expect(out.mode == .score && out.audioFrameCount == 3)
                #expect(score.isFinite && (1.0 ... 5.0).contains(score))
            }
            try await client.execute(
                uri: "/v1/audio/decisions", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"audio":"\#(wav)","prompt":"Rate quality 1-10","mode":"score"}"#)
            ) { res in
                #expect(res.status == .ok)
                let out = try JSONDecoder().decode(QwenAudioDecisionResponse.self, from: Data(res.body.readableBytesView))
                let score = try #require(out.expectedScore)
                #expect(out.mode == .score && out.probabilities.count == 10 && (1.0 ... 10.0).contains(score))
            }
        }
    }
}

extension W56QwenAudioRESTAndCLITests {
    @Test("CLI AudioAlignCommand and AudioDecideCommand parse flags, fail closed on invalid args, and execute against TinyModels and HTTP transport")
    func cliArgumentParsingValidationAndExecution() async throws {
        let (dir, wavFile) = try W56AudioFixtures.writeTempWAV(W56AudioFixtures.sineWAV(frames: 3_840))
        defer { try? FileManager.default.removeItem(at: dir) }

        let parsedAlign = try AudioAlignCommand.parse([
            wavFile.path, "--text", "hello qwen", "--language", "en", "--glossary", "Qwen",
            "--diarize", "--max-speakers", "2", "--speaker-label", "host", "guest", "--segment-ms", "80",
        ])
        #expect(parsedAlign.text == "hello qwen" && parsedAlign.diarize && parsedAlign.glossary == ["Qwen"])
        #expect(parsedAlign.speakerLabels == ["host", "guest"])

        let rootAlign = try QwenAudioCommand.parseAsRoot(["align", wavFile.path, "--text", "hello world"])
        #expect(rootAlign is AudioAlignCommand)
        let rootDecide = try QwenAudioCommand.parseAsRoot(["decide", wavFile.path, "--prompt", "ok?", "--mode", "noul"])
        #expect(rootDecide is AudioDecideCommand)

        let parsedDecide = try AudioDecideCommand.parse([
            wavFile.path, "--prompt", "Emotion?", "--mode", "choice", "--option", "happy", "sad",
        ])
        #expect(parsedDecide.mode == "choice" && parsedDecide.option == ["happy", "sad"])

        for badAlignArgs in [
            [wavFile.path, "--text", "  "],
            [wavFile.path, "--text", "hi", "--language", "klingon"],
            [wavFile.path, "--text", "hi", "--max-speakers", "0"],
            [wavFile.path, "--text", "hi", "--segment-ms", "5"],
            [wavFile.path, "--text", "hi", "--endpoint", "ftp://127.0.0.1:8080"],
        ] {
            #expect(throws: (any Error).self) {
                _ = try AudioAlignCommand.parse(badAlignArgs)
            }
        }
        for badDecideArgs in [
            [wavFile.path, "--prompt", "q", "--mode", "unknown"],
            [wavFile.path, "--prompt", "q", "--mode", "choice", "--option", "only_one"],
            [wavFile.path, "--prompt", "q", "--mode", "noul", "--option", "yes", "no"],
            [wavFile.path, "--prompt", "q", "--mode", "score", "--score-levels", "11"],
            [wavFile.path, "--prompt", "q", "--mode", "score", "--score-levels", "5", "--min-score", "5", "--max-score", "1"],
        ] {
            #expect(throws: (any Error).self) {
                _ = try AudioDecideCommand.parse(badDecideArgs)
            }
        }
    }

    @Test("CLI AudioAlignCommand and AudioDecideCommand execute end-to-end against TinyModels and HTTP transport")
    func cliExecutionAgainstTinyModelsAndTransport() async throws {
        let (dir, wavFile) = try W56AudioFixtures.writeTempWAV(W56AudioFixtures.sineWAV(frames: 3_840))
        defer { try? FileManager.default.removeItem(at: dir) }

        let parsedAlign = try AudioAlignCommand.parse([
            wavFile.path, "--text", "hello qwen", "--language", "en", "--glossary", "Qwen",
            "--diarize", "--max-speakers", "2", "--speaker-label", "host", "guest", "--segment-ms", "80",
        ])
        let parsedDecide = try AudioDecideCommand.parse([
            wavFile.path, "--prompt", "Emotion?", "--mode", "choice", "--option", "happy", "sad",
        ])

        let aligner = try #require(try TinyModel.make(.qwen3ForcedAligner) as? Qwen3ASRModel)
        let alignerSession = Qwen3ForcedAlignerSession(model: aligner, modelName: "cli-tiny-aligner")
        defer { await withTaskCancellationShield { await alignerSession.close() } }
        let alignJSON = try await parsedAlign.execute(using: alignerSession)
        let alignOut = try JSONDecoder().decode(QwenAudioAlignmentResponse.self, from: Data(alignJSON.utf8))
        #expect(alignOut.words.map(\.word) == ["hello", "Qwen"] && alignOut.model == "cli-tiny-aligner")

        let jev = try #require(try TinyModel.make(.qwenAudioJev) as? QwenAudioJevModel)
        let jevSession = QwenAudioJevSession(model: jev, modelName: "cli-tiny-jev")
        defer { await withTaskCancellationShield { await jevSession.close() } }
        let decideJSON = try await parsedDecide.execute(using: jevSession)
        let decideOut = try JSONDecoder().decode(QwenAudioDecisionResponse.self, from: Data(decideJSON.utf8))
        #expect(decideOut.mode == .choice && decideOut.model == "cli-tiny-jev" && decideOut.audioFrameCount == 3)

        let stubTransport = W56StubTransport { _, _ in
            QwenAudioHTTPResponse(statusCode: 200, body: Data(decideJSON.utf8))
        }
        let remoteJSON = try await parsedDecide.execute(transport: stubTransport)
        let remoteOut = try JSONDecoder().decode(QwenAudioDecisionResponse.self, from: Data(remoteJSON.utf8))
        #expect(remoteOut == decideOut)
        let sent = try #require(stubTransport.requests.withLock { $0.first })
        #expect(sent.url == "http://127.0.0.1:8080/v1/audio/decisions")
    }
}

@Suite("Qwen Audio HTTP privacy")
struct W56AudioHTTPPrivacyTests {
    @Test(arguments: [
        "https://opaque-marker@host", "https://me:opaque-marker@host",
        "https://host?key=opaque-marker", "https://host#opaque-marker", "ftp://opaque-marker"
    ])
    func rejectsSensitiveEndpoints(_ base: String) {
        do {
            _ = try QwenAudioCLIHelper.resolveEndpointURL(base, path: "/v1/audio/decisions")
            Issue.record("Accepted an invalid audio endpoint")
        } catch {
            #expect(error is ValidationError)
            #expect(!String(describing: error).contains("opaque-marker"))
        }
    }

    @Test(arguments: [307, 401, 503])
    func statusOnly(_ status: Int) async throws {
        let endpoint = try QwenAudioCLIHelper.resolveEndpointURL("https://host/proxy/", path: "/v1/audio/alignments")
        #expect(endpoint.absoluteString == "https://host/proxy/v1/audio/alignments")
        let stub = W56StubTransport { _, _ in
            QwenAudioHTTPResponse(statusCode: status, body: Data("opaque-marker".utf8))
        }
        do {
            let _: String = try await QwenAudioCLIHelper.postJSON("test", to: endpoint, label: "audio align", transport: stub)
            Issue.record("Accepted a failed audio request")
        } catch let BasaltError.inferenceError(message) {
            #expect(message == "audio align HTTP \(status)")
        }
    }

    @Test func malformedResponsePrivacy() async throws {
        let url = try QwenAudioCLIHelper.resolveEndpointURL("https://host", path: "/v1/audio/decisions")
        let stub = W56StubTransport { _, _ in
            QwenAudioHTTPResponse(statusCode: 200, body: Data("opaque-marker".utf8))
        }
        do {
            let _: String = try await QwenAudioCLIHelper.postJSON("test", to: url, label: "audio decide", transport: stub)
            Issue.record("Accepted a malformed response")
        } catch let BasaltError.inferenceError(message) {
            #expect(message == "audio decide invalid JSON response")
        }
    }

    @Test func isolatedSession() {
        let config = URLSessionQwenAudioTransport.configuration()
        #expect(!config.httpShouldSetCookies)
        #expect(config.httpCookieStorage == nil)
        #expect(config.urlCredentialStorage == nil)
        #expect(config.urlCache == nil)
    }

    @Test func transportErrorPrivacy() async throws {
        struct Failing: QwenAudioHTTPTransport {
            func post(url: URL, body: Data) async throws -> QwenAudioHTTPResponse {
                throw URLError(.timedOut, userInfo: [NSLocalizedDescriptionKey: "opaque-marker"])
            }
        }
        let url = try QwenAudioCLIHelper.resolveEndpointURL("http://[::1]:8080", path: "/v1/audio/decisions")
        do {
            let _: String = try await QwenAudioCLIHelper.postJSON("test", to: url, label: "audio decide", transport: Failing())
            Issue.record("Accepted a failed audio transport")
        } catch let BasaltError.inferenceError(message) {
            #expect(message.contains("audio decide"))
            #expect(!message.contains("opaque-marker"))
        }
    }
}
