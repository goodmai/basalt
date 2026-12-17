import ArgumentParser
import BasaltCore
import BasaltInference

extension Inkling2KVMode: ExpressibleByArgument {}
extension KVAPrefillConfig.Mode: ExpressibleByArgument {}

struct StrataWave4ServeOptions: ParsableArguments {
    @Flag(
        name: .customLong("prefill-head-alias"),
        help: "Unload lm_head during long (>512 token) cold prefills when memory is tight and reload before decode"
    )
    var prefillHeadAlias = false

    @Flag(
        name: .customLong("kv-prefetch"),
        help: "Overlap next QSA layer cold KV prefix staging behind intervening GDN compute"
    )
    var kvPrefetch = false

    @Flag(
        name: .customLong("kva"),
        help: "Enable opt-in KVA late-layer state-only prefill for cold long prompts"
    )
    var kva = false

    @Option(
        name: .customLong("kva-split"),
        help: "First approximated layer index for KVA prefill (default: 36)"
    )
    var kvaSplit = 36

    @Option(
        name: .customLong("kva-suffix"),
        help: "Number of trailing exact tokens for KVA prefill (default: 2048)"
    )
    var kvaSuffix = 2048

    @Option(
        name: .customLong("kva-mode"),
        help: "KVA late-layer mode: state (state-only) or moe (skip MoE only)"
    )
    var kvaMode: KVAPrefillConfig.Mode = .stateOnly

    @Option(
        name: .customLong("inkling-kv"),
        help: "Inkling-2-Mini KV cache format: auto, fp16, or fp8"
    )
    var inklingKV: Inkling2KVMode = .auto

    @Flag(
        name: .customLong("turbo"),
        help: "Enable opt-in Inkling-2-Mini turbo router tail skip (Pass 2 ranks 7-8 <= 8% share)"
    )
    var turbo = false

    @Flag(
        name: .customLong("turbo-max"),
        help: "Enable opt-in Inkling-2-Mini turbo-max router tail skip (all visits ranks 6-8 <= 8% share, renorm)"
    )
    var turboMax = false

    @Option(
        name: .customLong("inkling-tail-skip"),
        help: "Custom Inkling-2-Mini router tail-skip spec (e.g. thr=0.08,rank=7,visits=30-41,cap=0,renorm=0)"
    )
    var inklingTailSkipSpec: String?

    func validate() throws {
        if turbo && turboMax {
            throw ValidationError("--turbo and --turbo-max cannot be combined")
        }
        if kvaSplit <= 0 {
            throw ValidationError("--kva-split must be positive, got \(kvaSplit)")
        }
        if kvaSuffix <= 0 {
            throw ValidationError("--kva-suffix must be positive, got \(kvaSuffix)")
        }
        if let spec = inklingTailSkipSpec {
            _ = try Inkling2TailSkipConfig.parse(spec)
        }
    }

    func configure(_ configuration: inout EngineConfiguration) throws {
        configuration.prefillHeadAlias = prefillHeadAlias
        configuration.kvPrefetch = kvPrefetch
        configuration.kvaConfig = KVAPrefillConfig(
            enabled: kva,
            splitLayer: kvaSplit,
            exactSuffix: kvaSuffix,
            mode: kvaMode
        )
        configuration.inklingKVMode = inklingKV
        if let spec = inklingTailSkipSpec {
            configuration.inklingTailSkip = try Inkling2TailSkipConfig.parse(spec)
        } else if turboMax {
            configuration.inklingTailSkip = .turboMax
        } else if turbo {
            configuration.inklingTailSkip = .turbo
        }
    }
}
