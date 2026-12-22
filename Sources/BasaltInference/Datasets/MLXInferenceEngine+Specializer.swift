import BasaltCore
import Crypto
import Darwin
import Foundation
import MLX
import MLXLMCommon

extension MLXInferenceEngine {
    package func measureSpecializerTokenLengths(
        records: [SpecializerRecord],
        systemPromptOverride: String?
    ) async throws(BasaltError) -> [String: Int] {
        guard let container = state.attached?.container else { throw .modelNotLoaded }
        let expectedEpoch = modelEpoch
        let markers = profile.thinkingMarkers
        let examples = records.map { ($0.exampleID, Self.corpusExample(from: $0, systemPromptOverride: systemPromptOverride)) }
        let result: [String: Int]
        do {
            result = try await container.perform { context in
                var lengths: [String: Int] = [:]
                lengths.reserveCapacity(examples.count)
                for (id, example) in examples {
                    try Task.checkCancellation()
                    let row = try CorpusAdapterRunner.encodeExample(
                        example, includeReasoning: true, markers: markers, context: context
                    )
                    lengths[id] = row.tokens.count
                }
                return lengths
            }
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .inferenceError("specializer: tokenization failed: \(error.localizedDescription)")
        }
        guard modelEpoch == expectedEpoch else { throw .modelNotLoaded }
        return result
    }

    package func evaluateSpecializerSplitNLL(
        records: [SpecializerRecord],
        systemPromptOverride: String?,
        maxSeqLen: Int
    ) async throws(BasaltError) -> [String: Double] {
        guard let container = state.attached?.container else { throw .modelNotLoaded }
        let expectedEpoch = modelEpoch
        let markers = profile.thinkingMarkers
        let examples = records.map { ($0.exampleID, Self.corpusExample(from: $0, systemPromptOverride: systemPromptOverride)) }
        let scores: [String: Double]
        do {
            scores = try await container.performEvaluating(nonSendable: ()) { context, _ in
                var out: [String: Double] = [:]
                out.reserveCapacity(examples.count)
                for (id, example) in examples {
                    try Task.checkCancellation()
                    let row = try CorpusAdapterRunner.encodeExample(
                        example, includeReasoning: true, markers: markers, context: context
                    )
                    guard row.tokens.count <= maxSeqLen else {
                        throw BasaltError.invalidRequestStructure(
                            details: "specializer: admitted record '\(id)' (\(row.tokens.count) tokens) exceeds maxSeqLen \(maxSeqLen)"
                        )
                    }
                    let nll = Double(MLXInferenceEngine.nll([row], context.model))
                    guard nll.isFinite else {
                        throw BasaltError.inferenceError("specializer: nonfinite NLL for '\(id)'")
                    }
                    out[id] = nll
                }
                return out
            }
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .inferenceError("specializer: eval failed: \(error.localizedDescription)")
        }
        guard modelEpoch == expectedEpoch else { throw .modelNotLoaded }
        return scores
    }
}

extension MLXInferenceEngine {
    package func trainPreSplitSpecializer(
        _ request: CorpusTrainRequest,
        train: [SpecializerRecord],
        validation: [SpecializerRecord],
        systemPromptOverride: String?,
        lease: StepLease? = nil,
        sampler: @escaping UMAOracleTrainingHook.Sampler = UMAOracleTrainingHook.systemSampler
    ) async throws(BasaltError) -> CorpusTrainReport {
        try Self.validatePreSplitAdmitted(train: train, validation: validation)
        try Self.validateCorpusRequest(request)
        let expectedEpoch = modelEpoch
        var stagedReq = request
        stagedReq.applyOverlay = false
        var steps = try makeSpecializerAdapterSteps(request: stagedReq, lease: lease)
        steps.trainingSampler = sampler
        let trainExamples = train.map { Self.corpusExample(from: $0, systemPromptOverride: systemPromptOverride) }
        let valExamples = validation.map { Self.corpusExample(from: $0, systemPromptOverride: systemPromptOverride) }
        let split = PreparedCorpusSplit(train: trainExamples, heldOut: valExamples, rejected: [:])
        let fetched = FetchedCorpus(
            jsonl: "", rowCount: train.count + validation.count, repo: nil, subset: nil, split: "admitted", cacheFile: nil
        )
        let directory = try adapterDirectory(stagedReq.output)
        let report: CorpusTrainReport
        do {
            report = try await runCorpusTraining(stagedReq, fetched: fetched, split: split, directory: directory, steps: steps)
        } catch {
            throw AdapterCheckpoint.withResumeHint(error, in: directory)
        }
        guard modelEpoch == expectedEpoch else { throw .modelNotLoaded }
        return report
    }

    package func withScopedStagedAdapter<T: Sendable>(
        adapterDirectory: URL,
        request: CorpusTrainRequest,
        _ body: (OverlayInfo) async throws(BasaltError) -> T
    ) async throws(BasaltError) -> T {
        let expectedEpoch = modelEpoch
        let steps = try makeSpecializerAdapterSteps(request: request, lease: nil)
        let ticket = try await steps.enter()
        defer { await steps.leave(ticket) }
        guard modelEpoch == expectedEpoch else { throw .modelNotLoaded }
        let verdict = try await applyAdapter(.directory(adapterDirectory.path), gate: nil, defaultLifetime: nil)
        guard let overlay = verdict.overlay else {
            throw .inferenceError("specializer: staged adapter failed to mount overlay before sealed test evaluation")
        }
        var restored = false
        defer {
            if !restored {
                await withTaskCancellationShield { _ = try? await self.undo(overlay.id) }
            }
        }
        guard modelEpoch == expectedEpoch else { throw .modelNotLoaded }
        let result = try await body(overlay)
        try await withTaskCancellationShield { () async throws(BasaltError) in
            try await self.undo(overlay.id)
        }
        restored = true
        guard modelEpoch == expectedEpoch else { throw .modelNotLoaded }
        return result
    }

    package func evaluateStagedAdapterOnSealedSplit(
        adapterDirectory: URL,
        request: CorpusTrainRequest,
        sealedTest: [SpecializerRecord],
        systemPromptOverride: String?,
        maxSeqLen: Int
    ) async throws(BasaltError) -> [String: Double] {
        try await withScopedStagedAdapter(adapterDirectory: adapterDirectory, request: request) { _ async throws(BasaltError) in
            try await evaluateSpecializerSplitNLL(
                records: sealedTest, systemPromptOverride: systemPromptOverride, maxSeqLen: maxSeqLen
            )
        }
    }

    package static func tokenizerRevisionFingerprint(
        modelPath: String,
        maxBytes: Int = 64 * 1024 * 1024
    ) -> String {
        let dir = URL(fileURLWithPath: modelPath).standardizedFileURL
        let coreArtifacts: Set<String> = ["tokenizer.json", "tokenizer.model", "vocab.json"]
        let orderedArtifacts = ["tokenizer.json", "tokenizer.model", "vocab.json", "tokenizer_config.json", "merges.txt", "config.json"]
        var hasher = SHA256()
        var hashedCore = false
        for name in orderedArtifacts {
            let entry = dir.appendingPathComponent(name)
            var st = Darwin.stat()
            if Darwin.lstat(entry.path, &st) != 0 {
                guard errno == ENOENT else { return "unavailable" }
                continue
            }
            guard let data = try? HubPathContainment.readContainedFile(entry, under: dir, maxBytes: maxBytes) else {
                return "unavailable"
            }
            if coreArtifacts.contains(name) {
                guard !data.isEmpty else { return "unavailable" }
                hashedCore = true
            }
            hasher.update(data: Data("\(name):\(data.count):".utf8))
            hasher.update(data: data)
        }
        guard hashedCore else { return "unavailable" }
        return String(hasher.finalize().map { String(format: "%02x", $0) }.joined().prefix(16))
    }

    private func makeSpecializerAdapterSteps(
        request: CorpusTrainRequest,
        lease: StepLease?
    ) throws(BasaltError) -> AdapterSteps {
        let resolvedMethod = request.effectiveMethod
        let baseContext = PEFTBaseContext.detect(
            fromModelDirectory: resolvedSourceDirectory(),
            assumeResidualBase: request.assumeResidualBase ?? false
        )
        return try adapterSteps(
            layers: request.layers,
            method: resolvedMethod,
            lease: lease,
            what: "specializer corpus training",
            initial: AdapterInitialSource(url: nil, baseContext: baseContext),
            spectral: SpectralStepConfig(
                initMethod: request.adapterInit ?? .standard,
                options: request.spectralOptions ?? SpectralInitOptions()
            )
        )
    }

    private static func validatePreSplitAdmitted(
        train: [SpecializerRecord],
        validation: [SpecializerRecord]
    ) throws(BasaltError) {
        guard !train.isEmpty, !validation.isEmpty else {
            throw .invalidRequestStructure(details: "specializer: pre-split train and validation partitions must be non-empty")
        }
        let trainIDs = Set(train.map(\.exampleID))
        let valIDs = Set(validation.map(\.exampleID))
        guard trainIDs.count == train.count, valIDs.count == validation.count, trainIDs.isDisjoint(with: valIDs) else {
            throw .invalidRequestStructure(details: "specializer: pre-split train and validation exampleIDs must be unique and disjoint")
        }
    }

    static func corpusExample(from rec: SpecializerRecord, systemPromptOverride: String?) -> CorpusExample {
        var messages: [[String: String]] = []
        if let sys = systemPromptOverride ?? rec.systemPrompt, !sys.isEmpty {
            messages.append(["role": "system", "content": sys])
        }
        messages.append(["role": "user", "content": rec.prompt])
        return CorpusExample(contextMessages: messages, reasoning: nil, answer: rec.target, passRate: nil)
    }
}
