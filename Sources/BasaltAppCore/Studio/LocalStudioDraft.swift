import BasaltCore
import Foundation

package struct LocalStudioDraft: Sendable, Equatable {
    package var filename = "train.jsonl"
    package var includeLean = false
    package var leanFilename = "lean.jsonl"
    package var leanPercent = 20
    package var steps = 2

    package init() {}

    package func recipe(modelID: String) -> StudioTrainingRecipe? {
        let primary = includeLean ? 100 - Double(leanPercent) : 1
        var entries = [
            CorpusSourceEntry(id: "primary", kind: .localJSONL, locator: filename, weight: primary)
        ]
        if includeLean {
            guard (1...99).contains(leanPercent) else { return nil }
            entries.append(CorpusSourceEntry(
                id: "lean", kind: .leanMathRepo, locator: leanFilename, weight: Double(leanPercent)
            ))
        }
        let hp = StudioHyperparameters(
            learningRate: 0.0001, rank: 8, alpha: 16, steps: steps,
            batch: FineTuningBatch(size: 1, gradAccum: 1, evalEvery: steps, sequenceLength: 512)
        )
        guard StudioAdmission.validModel(modelID), steps <= 10_000, (try? hp.validate(for: .lora)) != nil,
              let corpus = try? CorpusSourceMix(entries: entries).validatedAndNormalized(),
              Self.valid(corpus) else { return nil }
        return StudioTrainingRecipe(modelID: modelID, method: .lora, hyperparameters: hp, corpus: corpus)
    }

    static func valid(_ mix: CorpusSourceMix) -> Bool {
        guard mix.deduplicate, (1...16).contains(mix.entries.count) else { return false }
        var files = Set<String>()
        var ids = Set<String>()
        for source in mix.entries {
            guard source.kind == .localJSONL || source.kind == .leanMathRepo,
                  source.weight.isFinite, source.weight > 0, source.weight <= 1,
                  StudioCorpus.safeName(source.id), ids.insert(source.id).inserted,
                  source.locator.hasSuffix(".jsonl"), StudioCorpus.safeName(source.locator),
                  files.insert(source.locator.lowercased()).inserted else { return false }
        }
        let sum = mix.entries.reduce(0.0) { $0 + $1.weight }
        return abs(sum - 1) <= 16 * Double.ulpOfOne
    }

    static func matches(_ received: CorpusSourceMix, _ expected: CorpusSourceMix) -> Bool {
        guard valid(received), expected.entries.count == received.entries.count else { return false }
        for (lhs, rhs) in zip(received.entries, expected.entries) {
            guard lhs.id == rhs.id, lhs.kind == rhs.kind, lhs.locator.utf8.elementsEqual(rhs.locator.utf8),
                  abs(lhs.weight - rhs.weight) <= 16 * Double.ulpOfOne else { return false }
        }
        return true
    }
}

func isCanonicalStudioUUID(_ value: String) -> Bool {
    UUID(uuidString: value)?.uuidString == value
}

extension StudioInspection {
    package var hasTrainingSplit: Bool { trainCount > 0 && validationCount > 0 }

    func matches(_ requested: StudioTrainingRecipe) -> Bool {
        guard requested.modelID == "local" || requested.modelID == recipe.modelID,
              StudioAdmission.validModel(recipe.modelID),
              recipe.method == requested.method, recipe.hyperparameters == requested.hyperparameters,
              LocalStudioDraft.matches(recipe.corpus, requested.corpus),
              isCanonicalStudioUUID(sessionID), StudioAdmission.validRevision(fingerprint),
              StudioAdmission.validRevision(tokenizerRevision),
              histogram.count == 4, trainCount > 0 else { return false }
        let counts = [accepted, malformed, duplicates, filtered, trainCount, validationCount] + histogram
        return counts.allSatisfy { (0...50_000).contains($0) }
            && trainCount + validationCount == accepted
            && accepted + malformed + duplicates + filtered <= 50_000
            && histogram.reduce(0, +) == accepted
    }
}

extension StudioJobSnapshot {
    func matches(_ request: StudioStart) -> Bool {
        sessionID == request.sessionID && requestID == request.requestID
            && totalSteps == request.recipe.hyperparameters.steps && sound
    }

    func follows(_ previous: StudioJobSnapshot, fullHistory: Bool = false) -> Bool {
        guard jobID == previous.jobID, requestID == previous.requestID, sessionID == previous.sessionID,
              totalSteps == previous.totalSteps, step >= previous.step, sequence >= previous.sequence,
              elapsedSeconds >= previous.elapsedSeconds, !previous.phase.isTerminal, sound else { return false }
        if !fullHistory, let first = events.first, !first.advances(previous.latest) { return false }
        if sequence == previous.sequence { return latest == previous.latest }
        return latest.advances(previous.latest)
    }

    private var latest: StudioJobEvent {
        StudioJobEvent(sequence: sequence, step: step, loss: loss, elapsedSeconds: elapsedSeconds, phase: phase)
    }

    var sound: Bool {
        guard isCanonicalStudioUUID(jobID), isCanonicalStudioUUID(requestID), isCanonicalStudioUUID(sessionID),
              (1...10_000).contains(totalSteps), latest.valid(totalSteps), historyIsValid else { return false }
        switch phase {
        case .succeeded:
            guard let artifactID else { return false }
            return step == totalSteps && Self.validArtifact(artifactID) && failure == nil
        case .failed:
            return artifactID == nil && failure != nil && failure != .cancelled
        case .cancelled:
            return artifactID == nil && (failure == nil || failure == .cancelled)
        case .queued, .running, .cancelling:
            return artifactID == nil && failure == nil
        }
    }

    private static func validArtifact(_ id: String) -> Bool {
        guard (1...255).contains(id.utf8.count) else { return false }
        if UUID(uuidString: id) != nil { return isCanonicalStudioUUID(id) }
        if id.allSatisfy(\.isASCII) { return StudioAdmission.validRevision(id) }
        return !id.hasPrefix(".") && id.allSatisfy { $0.isLetter || $0.isNumber || "._-".contains($0) }
            && !BenchmarkSecretGuard.looksLikeSecret(id)
            && id.firstMatch(of: /(?:hf_|wandb_|AIza)[A-Za-z0-9_-]{20,}/) == nil
    }

    private var historyIsValid: Bool {
        guard events.count <= 128 else { return false }
        var previous: StudioJobEvent?
        for event in events {
            guard event.valid(totalSteps) else { return false }
            if let previous, !event.advances(previous) { return false }
            previous = event
        }
        return previous == nil || previous == latest
    }
}

private extension StudioJobEvent {
    func valid(_ total: Int) -> Bool {
        guard sequence > 0, (0...total).contains(step), elapsedSeconds.isFinite, elapsedSeconds >= 0,
              loss?.isFinite != false else { return false }
        if sequence == 1 { return phase == .queued && step == 0 && loss == nil }
        return phase != .queued
    }

    func advances(_ previous: StudioJobEvent) -> Bool {
        guard !previous.phase.isTerminal, sequence > previous.sequence,
              step >= previous.step, elapsedSeconds >= previous.elapsedSeconds else { return false }
        return previous.phase != .cancelling || phase == .cancelling || phase.isTerminal
    }
}
