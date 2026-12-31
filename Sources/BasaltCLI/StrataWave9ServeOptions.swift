import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct StrataWave9ServeOptions: ParsableArguments {
    @Flag(
        name: .customLong("deterministic"),
        help: "Enable end-to-end deterministic mode (freeze expert swaps, disable prefill CPU share, fixed speculative window)"
    )
    var deterministic = false

    @Flag(
        name: .customLong("state-hash"),
        help: "With --deterministic: compute session KV/draft/logits SHA-256 state digest"
    )
    var stateHash = false

    @Flag(
        name: .customLong("batch-mtp"),
        help: "Enable multi-slot speculative batch decoding with shared drafter weights and private per-slot draft KV rings"
    )
    var batchMTP = false

    @Flag(
        name: .customLong("split-serve"),
        help: "Enable disaggregated prefill/decode split serving with fingerprinted session handover"
    )
    var splitServe = false

    @Option(
        name: .customLong("split-serve-prefill"),
        help: "Prefill worker URL for --split-serve"
    )
    var splitServePrefill: String?

    @Option(
        name: .customLong("split-serve-min-tokens"),
        help: "Minimum uncached prompt tokens to offload prefill in --split-serve (default: 2048)"
    )
    var splitServeMinTokens: Int = 2048

    @Option(
        name: .customLong("telemetry-key"),
        help: "Dedicated read-only bearer token restricted strictly to GET /v1/telemetry"
    )
    var telemetryKey: String?

    @OptionGroup var cale: CaleServeOptions
    @OptionGroup var alderson: AldersonServeOptions

    var determinismMode: DeterminismMode {
        let env = DeterminismMode.fromEnvironment()
        return DeterminismMode(
            enabled: deterministic || env.enabled,
            emitStateHash: stateHash || env.emitStateHash,
            logitsDumpPath: env.logitsDumpPath
        )
    }

    var batchMTPConfig: BatchMTPConfig {
        var config = BatchMTPConfig.fromEnvironment()
        if batchMTP { config.enabled = true }
        return config
    }

    var splitServeConfig: SplitServeConfig {
        SplitServeConfig(
            enabled: splitServe,
            prefillEndpoint: splitServePrefill,
            minPromptTokens: splitServeMinTokens
        )
    }

    func resolvedTelemetryKey(
        environment: [String: String] = BasaltEnvironment.processValues
    ) -> String? {
        telemetryKey ?? environment["BASALT_TELEMETRY_KEY"] ?? environment["STRATA_TELEMETRY_KEY"]
    }

    func apply(to config: inout ServerConfig) {
        config.deterministic = determinismMode.enabled
        config.splitServe = splitServeConfig
        config.telemetryKey = resolvedTelemetryKey()
    }
}
