import ArgumentParser
import BasaltCore

struct ExpertStreamingOptions: ParsableArguments {
    @Flag(
        name: [.customLong("expert-streaming"), .customLong("experimental-expert-streaming")],
        help: "Load a mixture-of-experts model with only its non-expert weights resident and read routed experts from the safetensors shards (batched asynchronous reads, F_NOCACHE) straight into fixed expert slots; auto-enabled on local stacked SwitchLinear checkpoints in the Streaming fit tier (#225, #226); --experimental-expert-streaming is kept as an alias"
    )
    var enabled = false

    @Flag(
        name: .customLong("no-expert-streaming"),
        help: "Disable automatic SSD expert streaming on local stacked SwitchLinear checkpoints in the Streaming fit tier (same as BASALT_NO_EXPERT_STREAMING=1)"
    )
    var disabled = false

    @Option(
        name: .customLong("expert-cache-gb"),
        help: "With --expert-streaming: size of the expert cache in GB (default: 25% of the expert weights)"
    )
    var cacheGB: Double?

    @Option(
        name: .customLong("expert-resident-fraction"),
        help: "With --expert-streaming: fraction of MoE experts kept GPU-resident (0.05...0.95)"
    )
    var residentFraction: Double?

    @Option(
        name: .customLong("expert-eviction-policy"),
        help: "With --expert-streaming: expert cache eviction policy (frequency-decay-lru, lru, lfu, s3fifo)"
    )
    var evictionPolicy: String?

    @Flag(
        name: .customLong("no-wire-arena"),
        help: "Disable mlock wiring of hot expert arena slot buffers on 64 GB+ systems (#639)"
    )
    var noWireArena = false

    var setting: ExpertStreaming? {
        let resolvedPolicy = evictionPolicy.flatMap { ExpertEvictionPolicy(rawValue: $0.lowercased()) } ?? .frequencyDecayLRU
        return enabled && !disabled
            ? ExpertStreaming(
                cacheBytes: cacheGB.map { ByteCount(Int64($0 * 1_073_741_824)) },
                wireArena: !noWireArena,
                residentFraction: residentFraction,
                evictionPolicy: resolvedPolicy)
            : nil
    }

    func validate() throws {
        if enabled, disabled {
            throw ValidationError("--expert-streaming and --no-expert-streaming cannot be used together")
        }
        if let cacheGB {
            guard enabled, !disabled else { throw ValidationError("--expert-cache-gb needs --expert-streaming") }
            guard cacheGB > 0, cacheGB <= 65_536, cacheGB.isFinite else {
                throw ValidationError("--expert-cache-gb must be in (0, 65536], got \(cacheGB)")
            }
        }
        if let residentFraction {
            guard enabled, !disabled else { throw ValidationError("--expert-resident-fraction needs --expert-streaming") }
            guard residentFraction.isFinite,
                  residentFraction >= MoEFitToMemoryCalculator.minResidentFraction,
                  residentFraction <= MoEFitToMemoryCalculator.maxResidentFraction else {
                throw ValidationError(
                    "--expert-resident-fraction must be in \(MoEFitToMemoryCalculator.minResidentFraction)...\(MoEFitToMemoryCalculator.maxResidentFraction), got \(residentFraction)"
                )
            }
        }
        if let evictionPolicy {
            guard enabled, !disabled else { throw ValidationError("--expert-eviction-policy needs --expert-streaming") }
            guard ExpertEvictionPolicy(rawValue: evictionPolicy.lowercased()) != nil else {
                let choices = ExpertEvictionPolicy.allCases.map(\.rawValue).joined(separator: ", ")
                throw ValidationError("--expert-eviction-policy must be one of [\(choices)], got '\(evictionPolicy)'")
            }
        }
    }
}
