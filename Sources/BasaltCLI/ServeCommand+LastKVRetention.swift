import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct LastKVRetentionOptions: ParsableArguments, Sendable {
    @Option(
        name: .customLong("lastkv-retention-budget"),
        help: "Maximum resident KV token budget for LastKV selective retention (enables selective retention when set)"
    )
    var budget: Int?

    @Option(
        name: .customLong("lastkv-sink-tokens"),
        help: "Leading attention-sink tokens permanently retained by LastKV selective retention (default: 4)"
    )
    var sinkTokens: Int = LastKVRetentionRuntimeOptions.defaultSinkTokens

    @Option(
        name: .customLong("lastkv-recent-window"),
        help: "Trailing recent tokens retained before selective middle eviction (requires --lastkv-retention-budget; defaults to model chunk size)"
    )
    var recentWindow: Int?

    @Option(
        name: .customLong("lastkv-observation-window"),
        help: "Recent query positions averaged when scoring middle tokens for LastKV selective retention (default: 1)"
    )
    var observationWindow: Int = LastKVRetentionRuntimeOptions.defaultObservationWindow

    func validate() throws {
        _ = try makeRuntimeOptions()
    }

    func makeRuntimeOptions() throws -> LastKVRetentionRuntimeOptions {
        let options = LastKVRetentionRuntimeOptions(
            budget: budget,
            sinkTokens: sinkTokens,
            recentWindow: recentWindow,
            observationWindow: observationWindow
        )
        do {
            try options.validateStandalone()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        return options
    }

    func resolvedConfig(for configuration: LastKVConfiguration) throws -> LastKVSelectiveRetentionConfig? {
        let options = try makeRuntimeOptions()
        do {
            return try options.validated(for: configuration)
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }
}

extension ServeCommand {
    func validateLastKVRetention(_ options: LastKVRetentionOptions) throws {
        try options.validate()
        guard options.budget != nil else { return }
        if experimental.pagedKV {
            throw ValidationError("--lastkv-retention-budget does not combine with --experimental-paged-kv")
        }
        if experimental.ringAttention != nil {
            throw ValidationError("--lastkv-retention-budget does not combine with --experimental-ring-attention")
        }
        if kvCache.bits != nil || kvCache.zoned || kvCache.headSplit != nil || kvCache.questTopK != nil || kvCache.attentionBackend != .standard || experimental.kvSharedRow || experimental.kvUnrotatedKey {
            throw ValidationError("--lastkv-retention-budget does not combine with --kv-bits, --kv-zones, --kv-head-split, --quest-top-k, --attention-backend, --experimental-kv-shared-row or --experimental-kv-unrotated-key")
        }
    }
}
