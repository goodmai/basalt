import ArgumentParser
import BasaltInference

extension SpeculativePolicy: ExpressibleByArgument {}

struct SpeculativeOptions: ParsableArguments {
    @Option(
        name: .customLong("speculative"),
        help: "Default speculative decoding policy for serving and chat: auto (default: auto-load MTP/DFlash sidecars when present and fit RAM, otherwise prompt-lookup + token recycling where supported), always, or off"
    )
    var speculative: SpeculativePolicy = .auto

    @Flag(
        name: .customLong("no-speculative"),
        help: "Disable automatic MTP/DFlash and prompt-lookup speculative decoding"
    )
    var noSpeculative = false

    @Flag(
        name: .customLong("no-mtp"),
        help: "Disable automatic MTP and DFlash drafter loading while leaving prompt lookup configurable"
    )
    var noMtp = false

    @Flag(
        name: .customLong("no-speculative-lookup"),
        help: "Disable automatic prompt-lookup and token-recycling drafting"
    )
    var noSpeculativeLookup = false

    @Flag(
        name: .customLong("speculative-lookup"),
        help: "Draft up to 16 tokens per step by matching the last 3-5 tokens against the prompt and output, verified in one forward pass (faster when the answer copies its context, slower on free prose; greedy output can differ at floating-point near-ties; attention-only models and dense recurrent hybrids such as Qwen3.5 or Nemotron-H, without --kv-bits)"
    )
    var speculativeLookup = false

    @Flag(
        name: .customLong("speculative-recycling"),
        help: "With speculative lookup on, draft up to 6 tokens from the model's own argmax successors (Token Recycling) when no n-gram matches; measured neutral to 1.2x over lookup alone on reasoning-style text, no gain on prose"
    )
    var speculativeRecycling = false

    @Flag(
        name: .customLong("mtp"),
        help: "Draft with the model's multi-token-prediction head (mtp.safetensors sidecars, e.g. MTPLX packs of Qwen3.5/3.8 and Bonsai 2, or in-shard mtp.* / language_model.mtp.* tensors with per-layer mixed-precision quantization, e.g. Slonik-27B oQ/PV-MACaQ packs; Gemma 4 drafts with a separate checkpoint, see --mtp-model), verified in one forward pass and exact at any temperature (greedy drafts, the target samples every token); requests without JSON constraints, speculative lookup, --kv-bits or --kv-zones and prompts up to 8192 tokens (prefilled in one forward; a follow-up turn reuses the stored prefix from the prompt cache and prefills only the new tail)"
    )
    var mtp = false

    @Option(
        name: .customLong("mtp-block"),
        help: "With --mtp, the largest verify round: one token the target already chose plus up to N-1 drafted by the MTP head. Qwen-style heads start at one drafted token, grow by one after four fully accepted rounds and drop back to one on a rejection; block drafters such as Inkling 2 DSpark pick each round's depth from their acceptance so far (default 4, or the block drafter's own block; Qwen3.5-family targets rewind up to 7 drafted tokens, others clamp to their limit; 2 drafts one token every round)"
    )
    var mtpBlock: Int?

    @Flag(
        name: .customLong("experimental-mtp-draft-head"),
        help: "With --mtp, draft through a 4-bit copy of the target's lm_head when that head is wider than 4 bits (fp16/bf16/8-bit targets; about 0.2 GB on 27B); verification keeps the original head, so output is unchanged and only acceptance can move"
    )
    var mtpDraftHead = false

    @Option(
        name: .customLong("experimental-mtp-draft-experts"),
        help: "With --mtp on MoE models (e.g. Qwen3.6-35B-A3B, AliceAI), prune the MTP draft layer's active routed experts per token to this count (typically 5 or 6); target verification stays exact"
    )
    var mtpDraftExperts: Int?

    @Option(
        name: .customLong("mtp-model"),
        help: "With --mtp on a Gemma 4 target, the drafter checkpoint: a repo id in the local cache or a directory (Google's google/gemma-4-{E2B,E4B,12B,26B-A4B,31B}-it-assistant, model_type gemma4_assistant or gemma4_unified_assistant). Without it basalt scans the local cache (config.json only) for an assistant whose backbone width, head dims and counts, vocab and sliding window fit the target, preferring <target repo>-assistant, then google/gemma-4-*-it-assistant, moves to the next when one fails to load, and decodes plainly, with a warning naming the repo to download, when none fits. The drafter's weights count in the memory fit. Gemma 4 targets loaded as VLMs (gemma4, gemma4_unified) only; other targets ignore it with a warning. Greedy drafts, so output is unchanged"
    )
    var mtpModel: String?

    @Flag(
        name: .customLong("grammar-jump-forward"),
        help: "Feed XGrammar-forced spans in one forward pass during constrained decoding (opt-in; JSON schema and forced tool calls)"
    )
    var grammarJumpForward = false

    @Option(
        name: .customLong("mtp-draft-vocab"),
        help: "Path to a sorted uint32 binary draft shortlist vocabulary (.bin) for DFlash 2 and Qwen4 MTP"
    )
    var mtpDraftVocab: String?

    @Option(
        name: .customLong("draft-conf"),
        help: "Minimum softmax confidence threshold (min_p) for early MTP draft cutoff (0.0...1.0)"
    )
    var draftConf: Float?

    @OptionGroup
    var draftPolicy: DraftPolicyOptions

    func validate() throws {
        try validateDraftOptions()
        try draftPolicy.validate()
        if noSpeculative && (mtp || speculativeLookup || speculativeRecycling) {
            throw ValidationError("--no-speculative cannot be combined with --mtp, --speculative-lookup or --speculative-recycling")
        }
        if noMtp && mtp {
            throw ValidationError("--no-mtp cannot be combined with --mtp")
        }
        if noSpeculativeLookup && speculativeLookup {
            throw ValidationError("--no-speculative-lookup cannot be combined with --speculative-lookup")
        }
        if speculative == .off && (mtp || speculativeLookup || speculativeRecycling) {
            throw ValidationError("--speculative off cannot be combined with --mtp, --speculative-lookup or --speculative-recycling")
        }
    }

    private func validateDraftOptions() throws {
        if let experts = mtpDraftExperts, experts < 1 {
            throw ValidationError("--experimental-mtp-draft-experts must be at least 1")
        }
        if let conf = draftConf, !conf.isFinite || !(0.0 ... 1.0).contains(conf) {
            throw ValidationError("--draft-conf must be between 0.0 and 1.0")
        }
    }

    func configure(_ configuration: inout EngineConfiguration, dflash: Bool = false) {
        let policy: SpeculativePolicy = noSpeculative ? .off : speculative
        let lookupDisabled = noSpeculative || noSpeculativeLookup
        let mtpDisabled = noSpeculative || noMtp
        configuration.speculativePolicy = policy
        configuration.disableSpeculativeLookup = lookupDisabled
        configuration.disableMTP = mtpDisabled
        if policy == .always {
            configuration.speculativeLookup = !lookupDisabled
            configuration.speculativeRecycling = !lookupDisabled
            configuration.mtp = !mtpDisabled
            configuration.dflash = !mtpDisabled
        } else {
            (configuration.speculativeLookup, configuration.speculativeRecycling) = (speculativeLookup, speculativeRecycling)
            (configuration.mtp, configuration.dflash, configuration.mtpBlockSize, configuration.mtpDraftHead) = (mtp || dflash, dflash, mtpBlock, mtpDraftHead)
        }
        configuration.mtpDraftExperts = mtpDraftExperts
        configuration.mtpModel = mtpModel
        configuration.grammarJumpForward = grammarJumpForward
        configuration.mtpDraftVocabPath = mtpDraftVocab
        if let draftConf {
            configuration.mtpDraftMinP = draftConf
        }
        draftPolicy.configure(&configuration)
    }
}
