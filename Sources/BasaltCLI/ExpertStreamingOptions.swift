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
        help: "With --expert-streaming: expert cache eviction policy (frequency-decay-lru, lru, lfu, s3fifo, sieve)"
    )
    var evictionPolicy: String?

    @Option(
        name: .customLong("expert-route-prior"),
        help: "With --expert-streaming: additive logit prior biasing MoE routing toward resident experts"
    )
    var routePrior: Double?

    @Option(
        name: .customLong("expert-route-margin"),
        help: "With --expert-streaming: max logit gap allowing cached experts to displace uncached ones"
    )
    var routeMargin: Double?

    @Flag(
        name: [.customLong("expert-psr"), .customLong("expert-prefetch-steered")],
        help: "With --expert-streaming: enable deterministic Prefetch-Steered Routing (treat prefetched slots as cache-warm)"
    )
    var psr = false

    @Option(
        name: .customLong("expert-tail-skip"),
        help: "With --expert-streaming: skip uncached tail experts whose router probability falls below threshold in (0, 0.5)"
    )
    var tailSkip: Double?

    @Option(
        name: .customLong("expert-ram-tier-gb"),
        help: "With --expert-streaming: host RAM warm-slab size in GiB before spilling to SSD pread (0 disables)"
    )
    var ramTierGB: Double?

    @Option(
        name: .customLong("expert-prefetch-depth"),
        help: "With --expert-streaming: lookahead prefetch depth across upcoming MoE layers (1...4)"
    )
    var prefetchDepth: Int?

    @Flag(
        name: .customLong("no-wire-arena"),
        help: "Disable mlock wiring of hot expert arena slot buffers on 64 GB+ systems (#639)"
    )
    var noWireArena = false

    var setting: ExpertStreaming? {
        let resolvedPolicy = evictionPolicy.flatMap { ExpertEvictionPolicy(rawValue: $0.lowercased()) } ?? .frequencyDecayLRU
        let steering = ExpertRouteSteering(
            routePrior: routePrior ?? 0,
            routeMargin: routeMargin,
            prefetchSteeredRouting: psr,
            tailSkipThreshold: tailSkip,
            prefetchDepth: prefetchDepth ?? 1
        )
        guard enabled, !disabled else { return nil }
        var config = ExpertStreaming(
            cacheBytes: cacheGB.map { ByteCount(Int64($0 * 1_073_741_824)) },
            wireArena: !noWireArena,
            residentFraction: residentFraction,
            evictionPolicy: resolvedPolicy
        )
        config.ramTierBytes = ramTierGB.map { ByteCount(Int64($0 * 1_073_741_824)) }
        config.routingSteering = steering
        return config
    }

    func validate() throws {
        if enabled, disabled {
            throw ValidationError("--expert-streaming and --no-expert-streaming cannot be used together")
        }
        try validateCapacityOptions()
        try validateRoutingOptions()
    }

    private func validateCapacityOptions() throws {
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

    private func validateRoutingOptions() throws {
        if routePrior != nil || routeMargin != nil || psr || tailSkip != nil || ramTierGB != nil || prefetchDepth != nil {
            guard enabled, !disabled else {
                throw ValidationError("--expert-ram-tier-gb/--expert-prefetch-depth/--expert-route-prior/--expert-route-margin/--expert-psr/--expert-tail-skip need --expert-streaming")
            }
        }
        if let ramTierGB {
            guard ramTierGB > 0, ramTierGB <= 65_536, ramTierGB.isFinite else {
                throw ValidationError("--expert-ram-tier-gb must be in (0, 65536], got \(ramTierGB)")
            }
        }
        let steering = ExpertRouteSteering(
            routePrior: routePrior ?? 0,
            routeMargin: routeMargin,
            prefetchSteeredRouting: psr,
            tailSkipThreshold: tailSkip,
            prefetchDepth: prefetchDepth ?? 1
        )
        do { try steering.validate() } catch {
            throw ValidationError(error.localizedDescription)
        }
    }
}
