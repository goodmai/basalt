import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public enum RingWorkerRunner {
    public static let readyPrefix = "RING_WORKER_READY"

    public static func run(
        modelPath: String,
        shards: Int,
        hostfile: String,
        rank: Int,
        connectAttempts: Int = 12,
        onReady: (@Sendable (String) -> Void)? = nil
    ) async throws {
        let expandedHostfile = (hostfile as NSString).expandingTildeInPath
        let parsed = try RingHostfile.load(path: expandedHostfile)
        guard parsed.worldSize == shards else {
            throw BasaltError.invalidRequestStructure(
                details: "ring hostfile \(hostfile) defines \(parsed.worldSize) ranks, but --experimental-ring-attention asked for \(shards)"
            )
        }
        guard rank > 0, rank < shards else {
            throw BasaltError.invalidRequestStructure(
                details: "ring-worker rank must be in 1..<\(shards), got \(rank)"
            )
        }
        let fingerprint = try RingModelFingerprint.compute(directory: URL(fileURLWithPath: modelPath))
        let container = try await MLXInferenceEngine.loadWorkerContainer(modelPath: modelPath)
        let supports = try await container.perform { try ShardedKVCache.modelAttendsThroughShards($0.model) }
        guard supports else {
            throw BasaltError.invalidRequestStructure(
                details: "--experimental-ring-attention does not apply to \(modelPath): KV-shared, latent-cache, or non-sharded attention layers"
            )
        }
        let readyLine = "\(readyPrefix) rank=\(rank) world=\(shards)"
        onReady?(readyLine)
        try await container.performEvaluating(nonSendable: ()) { context, _ in
            let session = try DistributedRingSession(
                hostfile: expandedHostfile,
                rank: rank,
                expectedShards: shards,
                fingerprint: fingerprint,
                connectAttempts: connectAttempts)
            try driveLoop(model: context.model, session: session)
        }
    }

    private static func makeCaches(model: any LanguageModel, session: DistributedRingSession) throws -> [any KVCache] {
        ShardedKVCache.replacingFullAttention(
            try model.newCache(parameters: nil),
            shards: session.worldSize,
            localRank: session.rank,
            transport: session.transport)
    }

    private static func driveLoop(model: any LanguageModel, session: DistributedRingSession) throws {
        var caches = try makeCaches(model: model, session: session)
        var state: LMOutput.State?
        var loggedPrefill = false
        func logPrefillIfNeeded() {
            guard !loggedPrefill else { return }
            let summary = ShardedKVCache.fullAttentionSummary(caches)
            guard summary.totalTokens > 0 else { return }
            loggedPrefill = true
            BasaltLogger(module: "RingAttention").info(
                "rank \(session.rank)/\(session.worldSize) prefill complete: \(summary.layers) full-attention layers hold \(summary.localTokens)/\(summary.totalTokens) tokens (\(summary.localBytes) bytes local KV)"
            )
        }
        while true {
            let (command, tokens) = try session.receiveCommand()
            switch command.op {
            case .hello:
                session.markStepCompleted(command.step)
            case .stop:
                logPrefillIfNeeded()
                return
            case .reset:
                logPrefillIfNeeded()
                caches = try makeCaches(model: model, session: session)
                state = nil
                loggedPrefill = false
                Memory.clearCache()
                session.markStepCompleted(command.step)
            case .prefill, .decode:
                if command.op == .decode { logPrefillIfNeeded() }
                session.beginForwardStep(command.step)
                try autoreleasepool {
                    let input = LMInput.Text(tokens: MLXArray(tokens).reshaped(1, tokens.count))
                    let output = model(input, cache: caches, state: state)
                    state = output.state
                    let cacheArrays = caches.flatMap { $0.innerState() }
                    let targets = cacheArrays.isEmpty ? [output.logits[0..., -1, 0...]] : cacheArrays
                    try withError { try checkedEval(targets) }
                }
                if let reason = session.poisonedReason {
                    throw BasaltError.inferenceHardwareFailure(reason: "Ring Attention peer failed: \(reason)")
                }
                session.markStepCompleted(command.step)
            }
        }
    }
}
