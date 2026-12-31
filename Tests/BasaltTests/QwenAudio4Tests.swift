import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("QwenAudio4Tests", .serialized)
struct QwenAudio4Tests {
    @Test("Dual-brain QwenAudio4LiveDuplexCore handles standby/resume, simultaneous listen+speak, and non-blocking background job injection")
    func liveDuplexStandbyResumeSimultaneousAndBackgroundInjection() throws {
        var core = try QwenAudio4LiveDuplexCore()
        #expect(core.phase == .standby && core.epoch == 1)
        #expect(core.reduce(.foregroundFrame(QwenAudio4SpeechFrame(userVAD: 0.9, agentSpeaking: false))) == .none)
        if case .rejectedBackgroundJob = core.reduce(.enqueueBackgroundJob(jobID: "job-standby", kind: .reasoning, payload: "check")) {
        } else {
            Issue.record("Expected background job rejection while in standby")
        }

        let resumed = core.reduce(.resume)
        #expect(resumed == .phaseChanged(from: .standby, to: .resumed, epoch: 1))
        #expect(core.phase == .resumed)

        let speaking = core.reduce(.foregroundFrame(QwenAudio4SpeechFrame(userVAD: 0.1, agentSpeaking: true)))
        #expect(speaking == .phaseChanged(from: .resumed, to: .speaking, epoch: 1))

        let dispatched = core.reduce(.enqueueBackgroundJob(jobID: "tool-weather", kind: .toolCall, payload: #"{"city":"Tokyo"}"#))
        guard case .dispatchedBackgroundJob(let job) = dispatched else {
            Issue.record("Expected dispatchedBackgroundJob")
            return
        }
        #expect(job.epoch == 1 && core.phase == .speaking && core.pendingJobs.count == 1)

        let duplex = core.reduce(.foregroundFrame(QwenAudio4SpeechFrame(userVAD: 0.85, agentSpeaking: true, pauseDurationMs: 0, toneUrgency: 0.2)))
        #expect(duplex == .phaseChanged(from: .speaking, to: .duplexListeningWhileSpeaking, epoch: 1))
        #expect(core.phase == .duplexListeningWhileSpeaking && core.epoch == 1)

        let completion = QwenAudio4BackgroundCompletion(job: job, summaryText: "Tokyo is 18C and clear.", succeeded: true)
        let injected = core.reduce(.completeBackgroundJob(completion))
        #expect(injected == .injectedBackgroundResult(jobID: "tool-weather", summaryText: "Tokyo is 18C and clear.", epoch: 1))
        #expect(core.pendingJobs.isEmpty && core.injectedCompletions == [completion])
    }

    @Test("Retried completions cannot consume a reused job ID in the same frame and epoch")
    func staleResultAfterRedispatch() throws {
        var core = try QwenAudio4LiveDuplexCore()
        _ = core.reduce(.resume)
        let dispatch = QwenAudio4LiveEvent.enqueueBackgroundJob(jobID: "weather", kind: .toolCall, payload: "{}")
        _ = core.reduce(dispatch)
        let first = try #require(core.pendingJobs.first)
        let old = QwenAudio4BackgroundCompletion(job: first, summaryText: "old", succeeded: true)
        _ = core.reduce(.completeBackgroundJob(old))
        _ = core.reduce(dispatch)
        let second = try #require(core.pendingJobs.first)
        #expect(first.epoch == second.epoch)
        #expect(first.enqueuedFrame == second.enqueuedFrame)
        #expect(first.dispatchID != second.dispatchID)
        let retry = core.reduce(.completeBackgroundJob(old))
        #expect(retry == .rejectedStaleBackgroundResult(jobID: "weather", expectedEpoch: second.epoch, receivedEpoch: first.epoch))
        #expect(core.pendingJobs == [second])
        #expect(core.injectedCompletions == [old])
        #expect(core.rejectedStaleCompletions == 1)
        let current = QwenAudio4BackgroundCompletion(job: second, summaryText: "new", succeeded: true)
        _ = core.reduce(.completeBackgroundJob(current))
        #expect(core.injectedCompletions == [old, current])
        #expect(core.pendingJobs.isEmpty)
    }

    @Test("Dual-brain QwenAudio4LiveDuplexCore triggers tone, pause, and barge-in interjections and rejects stale-epoch completions")
    func liveDuplexInterjectionAndStaleEpochRejection() throws {
        var core = try QwenAudio4LiveDuplexCore(config: QwenAudio4LiveConfig(bargeInFrames: 2))
        _ = core.reduce(.resume)
        _ = core.reduce(.foregroundFrame(QwenAudio4SpeechFrame(userVAD: 0.9, agentSpeaking: false)))
        #expect(core.phase == .listening)

        let pauseJobEffect = core.reduce(.enqueueBackgroundJob(jobID: "reason-1", kind: .reasoning, payload: "summarize"))
        guard case .dispatchedBackgroundJob(let pauseJob) = pauseJobEffect else {
            Issue.record("Expected dispatched reasoning job")
            return
        }
        let pauseInterject = core.reduce(.foregroundFrame(QwenAudio4SpeechFrame(userVAD: 0.05, agentSpeaking: false, pauseDurationMs: 220, toneUrgency: 0.1)))
        #expect(pauseInterject == .triggeredInterjection(reason: .pauseOpportunity, epoch: 1))
        #expect(core.phase == .interjecting)
        #expect(core.reduce(.completeBackgroundJob(QwenAudio4BackgroundCompletion(job: pauseJob, summaryText: "Ready", succeeded: true)))
            == .injectedBackgroundResult(jobID: "reason-1", summaryText: "Ready", epoch: 1))

        #expect(core.reduce(.finishInterjection) == .phaseChanged(from: .interjecting, to: .resumed, epoch: 1))
        _ = core.reduce(.foregroundFrame(QwenAudio4SpeechFrame(userVAD: 0.1, agentSpeaking: true)))
        let staleJobEffect = core.reduce(.enqueueBackgroundJob(jobID: "tool-stale", kind: .toolCall, payload: "{}"))
        guard case .dispatchedBackgroundJob(let staleJob) = staleJobEffect else {
            Issue.record("Expected dispatched tool job before tone interjection")
            return
        }
        let toneInterject = core.reduce(.foregroundFrame(QwenAudio4SpeechFrame(userVAD: 0.9, agentSpeaking: true, toneUrgency: 0.9)))
        #expect(toneInterject == .triggeredInterjection(reason: .toneUrgency, epoch: 2))
        #expect(core.epoch == 2 && core.pendingJobs.isEmpty)

        let rejected = core.reduce(.completeBackgroundJob(QwenAudio4BackgroundCompletion(job: staleJob, summaryText: "Late", succeeded: true)))
        #expect(rejected == .rejectedStaleBackgroundResult(jobID: "tool-stale", expectedEpoch: 2, receivedEpoch: 1))
        #expect(core.rejectedStaleCompletions == 1)

        _ = core.reduce(.resume)
        _ = core.reduce(.foregroundFrame(QwenAudio4SpeechFrame(userVAD: 0.7, agentSpeaking: true, toneUrgency: 0.2)))
        let bargeIn = core.reduce(.foregroundFrame(QwenAudio4SpeechFrame(userVAD: 0.8, agentSpeaking: true, toneUrgency: 0.2)))
        #expect(bargeIn == .triggeredInterjection(reason: .bargeIn, epoch: 3))
        #expect(core.reduce(.enterStandby) == .phaseChanged(from: .interjecting, to: .standby, epoch: 4))
    }

    @Test("QwenAudio4LiveConfig fails closed on invalid thresholds, pause duration, or queue bounds")
    func liveConfigValidationFailsClosed() {
        #expect(throws: BasaltError.self) { _ = try QwenAudio4LiveDuplexCore(config: QwenAudio4LiveConfig(vadSpeechThreshold: .nan)) }
        #expect(throws: BasaltError.self) { _ = try QwenAudio4LiveDuplexCore(config: QwenAudio4LiveConfig(interjectionToneThreshold: 1.5)) }
        #expect(throws: BasaltError.self) { _ = try QwenAudio4LiveDuplexCore(config: QwenAudio4LiveConfig(interjectionPauseMs: 0)) }
        #expect(throws: BasaltError.self) { _ = try QwenAudio4LiveDuplexCore(config: QwenAudio4LiveConfig(bargeInFrames: 0)) }
        #expect(throws: BasaltError.self) { _ = try QwenAudio4LiveDuplexCore(config: QwenAudio4LiveConfig(maxPendingBackgroundJobs: 0)) }
    }
}

extension QwenAudio4Tests {
    @Test("QwenAudio4ASRContextAndDiarizationCore validates 153-language context plans and matches MLX vs CPU hotword logit bias parity (< 1e-6)")
    func asrContextBiasValidationAndMLXParity() throws {
        #expect(QwenAudio4ASRContextAndDiarizationCore.supportedLanguageCount == 153)
        let entries = [
            QwenAudio4ASRContextEntry(phrase: "  Basalt\u{0007} MLX  ", tokenIds: [7, 19], boost: 3.5, source: .glossary),
            QwenAudio4ASRContextEntry(phrase: "basalt mlx", tokenIds: [19, 42], boost: 4.25, source: .glossary),
            QwenAudio4ASRContextEntry(phrase: "Qwen-Audio-4", tokenIds: [128], boost: 2.0, source: .screen),
        ]
        let plan = try QwenAudio4ASRContextAndDiarizationCore.buildContextBiasPlan(
            entries: entries,
            maxContextEntries: 16,
            vocabSize: 256,
            languageTag: "zh-CN"
        )
        #expect(plan.languageTag == "zh-CN" && plan.entries.count == 2)
        #expect(plan.entries[0].phrase == "Basalt MLX" && plan.entries[0].boost == 4.25)
        #expect(plan.tokenLogitBoosts == [7: 3.5, 19: 4.25, 42: 4.25, 128: 2.0])

        let cpuLogits: [Float] = (0 ..< 256).map { Float($0) * 0.03 - 2.0 }
        let cpuBiased = try QwenAudio4ASRContextAndDiarizationCore.applyHotwordLogitBiasReference(
            logits: cpuLogits,
            boosts: plan.tokenLogitBoosts
        )
        let mlxBiased = try QwenAudio4Bridge.applyHotwordLogitBias(
            logits: MLXArray(cpuLogits, [1, 1, 256]),
            plan: plan
        )
        eval(mlxBiased)
        let actual = mlxBiased.reshaped(256).asArray(Float.self)
        var maxDiff: Float = 0
        for i in 0 ..< 256 {
            maxDiff = max(maxDiff, Swift.abs(actual[i] - cpuBiased[i]))
        }
        #expect(maxDiff < 1e-6)

        let asrModel = try #require(try TinyModel.make(.qwen3ASR) as? Qwen3ASRModel)
        let ids = MLXArray([Int32(10), 250, 250, 250, 20]).reshaped(1, 5)
        let mel = MLXRandom.normal([1, 16, 24], key: MLXRandom.key(186411))
        let rawModelLogits = try asrModel.forwardLogits(inputIds: ids, melFeatures: mel)
        let biasedModelLogits = try QwenAudio4Bridge.forwardBiasedLogits(model: asrModel, inputIds: ids, melFeatures: mel, biasPlan: plan)
        eval(rawModelLogits, biasedModelLogits)
        let lastRaw = rawModelLogits[0, -1].asType(.float32).asArray(Float.self)
        let lastRef = try QwenAudio4ASRContextAndDiarizationCore.applyHotwordLogitBiasReference(logits: lastRaw, boosts: plan.tokenLogitBoosts)
        let lastAct = biasedModelLogits[0, -1].asType(.float32).asArray(Float.self)
        let modelMaxDiff = zip(lastAct, lastRef).reduce(Float(0)) { max($0, Swift.abs($1.0 - $1.1)) }
        #expect(modelMaxDiff < 1e-6)
    }

    @Test("QwenAudio4ASRContextAndDiarizationCore fails closed on empty, oversized, out-of-vocab, or non-finite context biasing inputs")
    func asrContextBiasFailClosedValidation() throws {
        let validEntry = QwenAudio4ASRContextEntry(phrase: "Basalt", tokenIds: [1], boost: 2.0, source: .document)
        let plan = try QwenAudio4ASRContextAndDiarizationCore.buildContextBiasPlan(entries: [validEntry], vocabSize: 8)
        #expect(throws: BasaltError.self) {
            _ = try QwenAudio4ASRContextAndDiarizationCore.buildContextBiasPlan(entries: [])
        }
        #expect(throws: BasaltError.self) {
            _ = try QwenAudio4ASRContextAndDiarizationCore.buildContextBiasPlan(entries: [validEntry, validEntry], maxContextEntries: 1)
        }
        #expect(throws: BasaltError.self) {
            _ = try QwenAudio4ASRContextAndDiarizationCore.buildContextBiasPlan(
                entries: [QwenAudio4ASRContextEntry(phrase: "ok", tokenIds: [300], boost: 1.0)],
                vocabSize: 256
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try QwenAudio4Bridge.applyHotwordLogitBias(logits: MLXArray([Float.nan, 1.0, 2.0]), plan: plan)
        }
    }

    @Test("Multi-speaker cosine diarization assigns stable speaker roles, detects overlapping segments, and rejects invalid or non-finite embeddings")
    func multiSpeakerCosineDiarizationTracker() throws {
        var tracker = try QwenAudio4DiarizationTracker(
            config: QwenAudio4DiarizationConfig(embeddingDim: 4, maxSpeakers: 2, similarityThreshold: 0.75, prototypeEMAWeight: 0.2)
        )
        let seg0 = try tracker.assign(embedding: [1, 0, 0, 0], startMs: 0, endMs: 1200)
        #expect(seg0.speakerLabel == "speaker_0" && seg0.isNewSpeaker && !seg0.isOverlapping)

        let seg1 = try tracker.assign(embedding: [0, 1, 0, 0], startMs: 900, endMs: 2100)
        #expect(seg1.speakerLabel == "speaker_1" && seg1.isNewSpeaker && seg1.isOverlapping)

        let seg2 = try tracker.assign(embedding: [0.95, 0.05, 0, 0], startMs: 2100, endMs: 3000)
        #expect(seg2.speakerLabel == "speaker_0" && !seg2.isNewSpeaker && !seg2.isOverlapping && seg2.similarity > 0.9)
        #expect(tracker.activeSpeakerCount == 2 && tracker.segments.count == 3)

        let seg3 = try tracker.assign(embedding: [0.05, 0.95, 0.1, 0], startMs: 3050, endMs: 3600)
        #expect(seg3.speakerLabel == "speaker_1" && tracker.activeSpeakerCount == 2)

        #expect(throws: BasaltError.self) { _ = try tracker.assign(embedding: [1, 0], startMs: 3700, endMs: 4000) }
        #expect(throws: BasaltError.self) { _ = try tracker.assign(embedding: [Float.nan, 0, 0, 0], startMs: 3700, endMs: 4000) }
        #expect(throws: BasaltError.self) { _ = try tracker.assign(embedding: [0, 0, 0, 0], startMs: 3700, endMs: 4000) }
        #expect(throws: BasaltError.self) { _ = try tracker.assign(embedding: [1, 0, 0, 0], startMs: 3000, endMs: 3200) }
        #expect(throws: BasaltError.self) { _ = try tracker.assign(embedding: [1, 0, 0, 0], startMs: 3700, endMs: 3700) }
    }
}

extension QwenAudio4Tests {
    @Test("QwenAudio4TTSConfig round-trips delivery modes via Codable and fails closed on out-of-bounds rate, reference duration, or language")
    func ttsConfigCodableAndFailClosedBounds() throws {
        #expect(QwenAudio4TTSConfig.supportedLanguageCount == 138)
        #expect(QwenAudio4TTSConfig.supportedDialectCount == 24)
        for mode in QwenAudio4TTSDeliveryMode.allCases {
            let config = try QwenAudio4TTSConfig {
                $0.modelType = "qwen-audio-4-tts"
                $0.deliveryMode = mode
                $0.language = "zh-CN"
                $0.dialect = "Sichuanese"
                $0.speechRate = 1.15
                $0.referenceAudioDurationSeconds = 6.5
                $0.temperature = 0.6
                $0.pitchSemitones = -1.5
            }.validated()
            let encoded = try JSONEncoder().encode(config)
            let decoded = try JSONDecoder().decode(QwenAudio4TTSRequestConfig.self, from: encoded).validated()
            #expect(decoded == config && decoded.deliveryMode == mode)
        }
        #expect(try QwenAudio4TTSConfig.validateReferenceClip(sampleCount: 48_000, sampleRate: 24_000) == 2.0)

        let invalidConfigs: [QwenAudio4TTSConfig] = [
            QwenAudio4TTSConfig { $0.language = "   " },
            QwenAudio4TTSConfig { $0.language = "en"; $0.dialect = "" },
            QwenAudio4TTSConfig { $0.speechRate = 0.49 },
            QwenAudio4TTSConfig { $0.speechRate = 2.05 },
            QwenAudio4TTSConfig { $0.speechRate = .nan },
            QwenAudio4TTSConfig { $0.referenceAudioDurationSeconds = 0.9 },
            QwenAudio4TTSConfig { $0.referenceAudioDurationSeconds = 30.5 },
            QwenAudio4TTSConfig { $0.referenceAudioDurationSeconds = .infinity },
            QwenAudio4TTSConfig { $0.modelType = "unknown_tts" },
            QwenAudio4TTSConfig { $0.temperature = -0.1 },
        ]
        for bad in invalidConfigs {
            #expect(throws: BasaltError.self) { _ = try bad.validated() }
        }
        #expect(throws: BasaltError.self) {
            _ = try QwenAudio4TTSConfig.validateReferenceClip(sampleCount: 12_000, sampleRate: 24_000)
        }
    }

    @Test("Qwen4 AuT mmproj and o4_native SVE3 layer-2 contracts detect repos and validate Qwen4 hidden dimensions")
    func qwen4AuTAndO4NativeProjectorContractValidation() throws {
        let detectedAuT = try #require(Qwen4AudioProjectorContract.detect(
            repoID: Qwen4AudioProjectorContract.celsusOmniInputRepoID,
            filename: "Qwen4-35B-A3B-Omni-Input-Audio-Only-Q8_0.gguf"
        ))
        #expect(detectedAuT.kind == .autMMProj && detectedAuT.modalityLayout == .audioOnly && detectedAuT.precision == .q8_0)
        #expect(detectedAuT.openWeightStatus == .communityProjector && detectedAuT.graftLayerIndex == 0)
        _ = try detectedAuT.validated(againstTargetHiddenSize: 2048, targetLayerCount: 40)

        let detectedO4 = try #require(Qwen4AudioProjectorContract.detect(
            repoID: Qwen4AudioProjectorContract.o4NativePrepreviewRepoID,
            modelType: "o4_native"
        ))
        #expect(detectedO4.kind == .o4NativeSVE3 && detectedO4.graftLayerIndex == 2 && detectedO4.sve3ResidualDim == 2048)
        _ = try detectedO4.validated(againstTargetHiddenSize: 2048, targetLayerCount: 40)

        let full35B = try Qwen4AuTAudioProjectorConfig.qwen4_35B_A3B().validated(for: .qwen4Lite35B)
        #expect(full35B.audioConfig.dModel == 1280 && full35B.audioConfig.outputDim == 2048)
        let fullO4 = try Qwen4AuTAudioProjectorConfig.o4NativeLayer2Bridge(targetHiddenSize: 3584).validated(againstQwen4HiddenSize: 3584)
        #expect(fullO4.contract.graftLayerIndex == 2 && fullO4.audioConfig.outputDim == 3584)

        #expect(throws: BasaltError.self) {
            _ = try Qwen4AuTAudioProjectorConfig.qwen4_35B_A3B(targetHiddenSize: 2048).validated(againstQwen4HiddenSize: 4096)
        }
        var badO4 = detectedO4
        badO4.graftLayerIndex = 1
        #expect(throws: BasaltError.self) { _ = try badO4.validated() }
    }

    @Test("Tiny MLX Qwen4 AuT Qwen3ASRAudioTower runs finite forward pass targeting Qwen4 hidden dim with speaker embedding and weight sanitization parity")
    func qwen4AuTTinyMLXForwardAndWeightSanitization() throws {
        let tinyAuT = try Qwen4AuTAudioProjectorConfig.tiny(targetHiddenSize: 96, kind: .autMMProj).validated(againstQwen4HiddenSize: 96)
        let tower = try withRandomState(MLXRandom.RandomState(seed: 186412)) {
            try tinyAuT.makeAudioTower(againstQwen4HiddenSize: 96)
        }
        eval(tower)
        let mel = MLXRandom.normal([1, 16, 24], key: MLXRandom.key(186413))
        let projected = try QwenAudio4Bridge.encodeForQwen4(tower: tower, config: tinyAuT, melFeatures: mel, expectedQwen4HiddenSize: 96)
        #expect(projected.shape == [1, tinyAuT.audioConfig.outputTokenCount(forMelFrames: 24), 96])
        #expect(isFinite(projected).all().item(Bool.self))

        let embedding = try QwenAudio4Bridge.extractSpeakerEmbedding(audioTower: tower, melFeatures: mel)
        #expect(embedding.count == 96)
        var diarizer = try QwenAudio4DiarizationTracker(config: QwenAudio4DiarizationConfig(embeddingDim: 96, maxSpeakers: 4))
        let speakerSeg = try diarizer.assign(embedding: embedding, startMs: 0, endMs: 1000)
        #expect(speakerSeg.speakerLabel == "speaker_0")

        let rawWeights = Dictionary(uniqueKeysWithValues: tower.parameters().flattened().map { key, value in
            let ptVal = Qwen4AuTGGUFKeyMapper.isConv2dWeightKey(key)
                ? value.transposed(0, 3, 1, 2) : value
            let mapped = key.hasPrefix("projector.")
                ? "audio_projector." + key.dropFirst("projector.".count)
                : "audio_encoder." + key
            return (mapped, ptVal)
        })
        let reloaded = try tinyAuT.makeAudioTower(againstQwen4HiddenSize: 96)
        let sanitized = try QwenAudio4Bridge.sanitizeProjectorWeights(rawWeights, config: tinyAuT)
        try reloaded.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(reloaded)
        let projected2 = try QwenAudio4Bridge.encodeForQwen4(tower: reloaded, config: tinyAuT, melFeatures: mel, expectedQwen4HiddenSize: 96)
        #expect(MLX.abs(projected - projected2).max().item(Float.self) == 0)
    }

    @Test("Day-0 Qwen-Audio-4 aliases register cleanly across QwenAudio4Variant, LLMTypeRegistry, ModelCapabilities, SpeechRecognitionModel, and HFCoverage")
    func dayZeroAliasesRegistryAndCoverage() async throws {
        #expect(QwenAudio4Variant.live.openWeightStatus == .closedAPIOnly)
        #expect(QwenAudio4Variant.asr.effectiveOpenWeightStatus(hasLocalMLXWeights: true) == .openWeightsMLX)
        #expect(QwenAudio4Variant.qwen4AuTProjector.openWeightStatus == .communityProjector)
        #expect(QwenAudio4Variant.resolve(modelType: "qwen-audio-4-asr") == .asr)
        #expect(QwenAudio4Variant.resolve(modelType: "qwen4_tts") == .tts)
        #expect(QwenAudio4Variant.resolve(modelType: "qwen_audio_4_live") == .live)
        #expect(QwenAudio4Variant.resolve(modelType: "qwen4_omni") == .qwen4AuTProjector)
        #expect(QwenAudio4Variant.resolve(modelType: "o4_native") == .qwen4O4Bridge)

        await MLXInferenceEngine.registerAliases()
        for alias in QwenAudio4Variant.asrModelTypes {
            #expect(await LLMTypeRegistry.shared.contains(alias), "\(alias)")
            #expect(MLXInferenceEngine.transcribesAudio(modelType: alias), "\(alias)")
            #expect(ModelCapabilities.of(modelType: alias)?.allows(.promptCacheReuse) == true, "\(alias)")
            #expect(HFSupportedModalities.classify(pipelineTag: nil, modelType: alias) == .automaticSpeechRecognition, "\(alias)")
            let entry = HFRepoSnapshotEntry(
                id: "Qwen/\(alias)",
                downloads: 1000,
                metadata: HFRepoMetadata(pipelineTag: nil, modelType: alias, tags: ["safetensors"]),
                readiness: .blocked(reason: "pending")
            )
            #expect(HFReadinessClassifier.classify(entry: entry) == .go, "\(alias)")
        }
        for alias in QwenAudio4Variant.ttsModelTypes {
            #expect(HFSupportedModalities.classify(pipelineTag: nil, modelType: alias) == .textToSpeech)
            #expect(ModelCapabilities.of(modelType: alias)?.verified == [])
        }
        for alias in QwenAudio4Variant.liveModelTypes {
            #expect(HFSupportedModalities.classify(pipelineTag: nil, modelType: alias) == .audioTextToText)
            #expect(ModelCapabilities.of(modelType: alias)?.verified == [])
        }
    }
}
