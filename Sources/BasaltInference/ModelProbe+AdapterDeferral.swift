import CryptoKit
import Foundation
import MLXLMCommon
import BasaltCore

enum ModelProbeDeferralContext {
    @TaskLocal static var deferBaseProbe = false
}

extension ModelProbe {
    package static func fingerprint(modelDirectory: URL, adapterNamespace: String? = nil) -> String {
        let base = PromptCacheDiskStore.fingerprint(modelDirectory: modelDirectory)
        guard let adapterNamespace, !adapterNamespace.isEmpty else { return base }
        var hasher = SHA256()
        hasher.update(data: Data("model-probe-adapter-v1\0".utf8))
        hasher.update(data: Data("\(base)\0\(adapterNamespace)\0".utf8))
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func loadOrRun(
        directory: URL,
        container: ModelContainer,
        adapterNamespace: String?
    ) async throws -> ModelProbe {
        let url = stored(fingerprint: fingerprint(modelDirectory: directory, adapterNamespace: adapterNamespace))
        if let data = try? Data(contentsOf: url), let probe = try? JSONDecoder().decode(ModelProbe.self, from: data) {
            return probe
        }
        let probe = try await run(container, family: ModelCache.config(at: directory)?["model_type"] as? String)
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? JSONEncoder().encode(probe).write(to: url, options: .atomic)
        return probe
    }
}

extension MLXInferenceEngine {
    public func load(modelPath: String, deferProbe: Bool) async throws(BasaltError) {
        guard deferProbe else {
            try await load(modelPath: modelPath)
            return
        }
        do {
            try await ModelProbeDeferralContext.$deferBaseProbe.withValue(true) {
                try await self.load(modelPath: modelPath)
            }
        } catch let error as BasaltError {
            throw error
        } catch {
            throw await Self.loadFailure(error, modelPath: modelPath)
        }
    }

    public func probeLoadedModel(adapterName: String?) async throws(BasaltError) {
        guard configuration.probesModel else { return }
        guard let initialContainer = container else { throw .modelNotLoaded }
        let epoch = modelEpoch
        let previousAdapter = activeAdapter
        if activeAdapter != adapterName {
            try await useAdapter(adapterName)
        }
        guard epoch == modelEpoch, let liveContainer = container, liveContainer === initialContainer else {
            throw .inferenceError("the model changed during the post-adapter probe")
        }
        guard activeAdapter == adapterName else {
            throw .inferenceError("adapter \(adapterName ?? "none") was not active for the post-adapter probe")
        }
        let modelPath = modelDescription
        let baseDirectory = resolvedSourceDirectory() ?? URL(fileURLWithPath: modelPath)
        let modelType = Self.resolveCheckpointLayout(at: baseDirectory).modelType
        let directory = ropeSource(baseDirectory, modelType: modelType, modelPath: modelPath)
        let namespace = adapterName.flatMap { modelFacts.adapters[$0]?.namespace }
        do throws(BasaltError) {
            try await executeProbe(
                liveContainer,
                directory: directory,
                modelPath: modelPath,
                adapterLabel: adapterName,
                adapterNamespace: namespace
            )
        } catch {
            if activeAdapter != previousAdapter, epoch == modelEpoch, container === initialContainer {
                await withTaskCancellationShield {
                    _ = try? await self.useAdapter(previousAdapter)
                }
            }
            throw error
        }
    }

    func executeProbe(
        _ container: ModelContainer,
        directory: URL,
        modelPath: String,
        adapterLabel: String?,
        adapterNamespace: String?
    ) async throws(BasaltError) {
        let epoch = modelEpoch
        guard await !container.perform({ Self.skipsTeacherForcedProbe($0.model) }) else {
            return ModelProbe.logger.info("Model probe skipped: non-autoregressive model has no teacher-forced next-token AR head to probe")
        }
        guard epoch == modelEpoch else { return }
        let started = ContinuousClock.now
        let probe: ModelProbe
        do {
            probe = try await ModelProbe.loadOrRun(
                directory: directory,
                container: container,
                adapterNamespace: adapterNamespace
            )
        } catch {
            if error is CancellationError { throw .cancelled }
            throw .modelProbeFailed(path: modelPath, check: "forward", reason: Self.briefly(error))
        }
        guard epoch == modelEpoch else { return }
        let context = adapterLabel.map { "post-adapter mount '\($0)'" }
        let prefix = context.map { "Model probe (\($0))" } ?? "Model probe"
        for finding in probe.findings {
            ModelProbe.logger.warn("\(prefix), \(finding.check.rawValue): \(finding.detail)")
        }
        if let failure = probe.failure {
            let reason = context.map { "\(failure.detail) (\($0))" } ?? failure.detail
            throw .modelProbeFailed(path: modelPath, check: failure.check.rawValue, reason: reason)
        }
        ModelProbe.logger.info("\(prefix): \(probe.verdict) in \(ContinuousClock.now - started) (--no-model-probe skips it)")
    }
}
