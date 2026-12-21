import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

extension FWEMStatePrecision: ExpressibleByArgument {}

struct FWEMServeOptions: ParsableArguments {
    @Option(
        name: .customLong("fwem-adapter"),
        help: "Experimental (#1629): path to a Fast Weight External Memory (FWEM, fwem-safetensors-v1) adapter directory containing config.json and model.safetensors"
    )
    var adapterPath: String?

    @Option(
        name: .customLong("fwem-window"),
        help: "Active token window retained in backbone KV/GDN cache before chunk eviction into fast weights (default: 8192)"
    )
    var activeWindow: Int = 8192

    @Option(
        name: .customLong("fwem-chunk"),
        help: "Tokens per chunk written into FWEM fast weights when context exceeds --fwem-window (default: 4096)"
    )
    var evictChunkSize: Int = 4096

    @Option(
        name: .customLong("fwem-gate-threshold"),
        help: "FWEM read-gate logit threshold; reads fire when logit >= threshold (default: 0.0)"
    )
    var gateThreshold: Float = 0.0

    @Option(
        name: .customLong("fwem-max-reads"),
        help: "Override maximum consecutive FWEM memory reads per text token (default: adapter config max_reads)"
    )
    var maxReads: Int?

    @Option(
        name: .customLong("fwem-answer-reads"),
        help: "Override maximum total FWEM memory reads per response (default: adapter config answer_reads)"
    )
    var answerReads: Int?

    @Option(
        name: .customLong("fwem-dtype"),
        help: "Fast-weight memory state precision: bf16 (default) or fp32"
    )
    var statePrecision: FWEMStatePrecision = .bfloat16

    @Flag(
        name: .customLong("fwem-persist-sessions"),
        help: "Opt in to persisting FWEM fast-weight state across requests keyed by authenticated principal + explicit session ID (off by default: per-request ephemeral memory)"
    )
    var persistSessions = false

    func validate(dllm: Bool, dflash: Bool, ringAttention: Int? = nil) throws {
        guard let adapterPath else { return }
        if dllm {
            throw ValidationError("--fwem-adapter cannot be combined with --experimental-dllm")
        }
        if dflash {
            throw ValidationError("--fwem-adapter cannot be combined with --experimental-dflash")
        }
        if ringAttention != nil {
            throw ValidationError("--fwem-adapter cannot be combined with --experimental-ring-attention")
        }
        let options = makeRuntimeOptions(adapterPath: adapterPath)
        do {
            _ = try options.validated()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func configure(_ configuration: inout EngineConfiguration) throws {
        guard let adapterPath else { return }
        configuration.fwem = try makeRuntimeOptions(adapterPath: adapterPath).validated()
    }

    private func makeRuntimeOptions(adapterPath: String) -> FWEMRuntimeOptions {
        var options = FWEMRuntimeOptions(
            adapterPath: adapterPath,
            activeWindow: activeWindow,
            evictChunkSize: evictChunkSize,
            gateThreshold: gateThreshold,
            statePrecision: statePrecision
        )
        options.maxReadsOverride = maxReads
        options.answerReadsOverride = answerReads
        options.persistSessions = persistSessions
        return options
    }
}
