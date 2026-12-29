# basalt compose

> Languages: **English** · [Русский](i18n/ru/compose.md) · [中文](i18n/zh/compose.md) · [Español](i18n/es/compose.md) · [Français](i18n/fr/compose.md) · [日本語](i18n/ja/compose.md) · [Deutsch](i18n/de/compose.md) · [한국어](i18n/ko/compose.md) · [Bahasa Indonesia](i18n/id/compose.md)

`basalt compose` serves a model system described in one YAML file. The file lists local and cloud models and how each is kept in memory. It also describes the pipelines that route a request between them. Each pipeline runs perceive (OCR, speech), then decide (System One), then answer (a chat model). This is a mixture of models, in the style of a docker-compose file for models.

```bash
basalt compose plan -f basalt.yaml        # validate and show the compute plan on this Mac
basalt compose up -f basalt.yaml          # serve it; run it again with a changed file to apply the diff
basalt compose ps                         # what is loaded, when on-demand models unload, cloud spend
basalt compose down <name>                # stop it
basalt compose up document-qa             # legacy bundled files: document-qa, voice-agent, zonos-voice
basalt compose up 24gb-voice-zonos        # 84 hardware-tiered profiles: <tier>-<archetype>
```

`compose up` starts `basalt serve` with the flags the file expands to; it prints them at start. It serves the same REST and MCP surfaces. Flags after `--` are passed to serve, for example `basalt compose up -f basalt.yaml -- --port 8090`.

The server binds its port first and loads the models after. While they load, `compose ps` shows them as `loading`, `GET /v1/health/ready` answers 503, and the run record already exists, so a second `compose up` finds the system instead of starting another. Once the models are loaded, each gets a startup probe:
- the chat model and each local answer model generate one token;
- each local decision model answers one question;
- an on-demand model's files are checked without loading it.

A model that fails its probe shows as `failed`, with the reason, in `compose ps`. `/v1/health/ready` stays 503 until a `compose up` replaces the model. A model that `compose up` loads or reloads gets the same probe. With `--mcp` the models load before the server starts, as before.

## The file

```yaml
version: 1
name: support-desk            # the system's name, used by ps, down and up-as-diff
memory: auto                  # resident | sequential | auto
budget: { usd_per_day: 2 }    # optional cap on all cloud spend

models:
  chat:     { source: mlx-community/gemma-4-12B-it-qat-4bit }
  big:      { source: lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly, keep: on-demand, idle_unload: 10m }
  ocr:      { source: mlx-community/PaddleOCR-VL-1.5-8bit, keep: on-demand, idle_unload: 2m }
  asr:      { source: divergentlabs/Nemotron-3.5-Transcribe-30B-A4B-MLX, keep: sequential }
  jev:      { source: "cloud:openrouter/~typesafe/jev-latest", api_key_env: OPENROUTER_API_KEY }
  frontier: { source: "cloud:openrouter/anthropic/claude-haiku-5.5", api_key_env: OPENROUTER_API_KEY, budget: { usd_per_day: 1 } }

pipeline:                     # the default pipeline: /v1/pipeline and MCP basalt_pipeline
  perceive:
    documents: [ocr, apple-vision]     # the first available reads pdf and image attachments
    audio: [asr, speech-analyzer]
  decide:
    cascade: [jev, chat]               # up to four stages, cloud and local in any order, the last one local
    escalate_below: 0.6
    abstain_below: 0.75                # questions below this confidence go to the answer model
  answer:
    routes:                            # the first matching rule wins
      - when: { decide: { route: code }, cost_left: true }
        model: frontier
        fallback: chat
      - when: { prompt_tokens: { over: 8000 } }
        model: big
      - model: chat                    # the last rule has no when and names a local model

pipelines:                    # more pipelines, served at /v1/pipelines/<name>
  triage:
    decide: { cascade: [chat] }
    answer: chat
```

### Models
- **`source`:** a Hugging Face repo, a local path (`./`, `/` or `~`), `cloud:openrouter/<model>`, or `cloud:gemini/<model>` for Google's decision models such as `gemini-decision-1` (decide cascades only, key usually in `GEMINI_API_KEY`).
- **`keep`** applies to local models:
  - `resident` is the default and stays loaded;
  - `on-demand` loads on the first request that needs the model and unloads after `idle_unload`. Durations look like `30s`, `5m` or `1h`, and the default is 120 s;
  - `sequential` loads a perceiver for its stage only. In the default pipeline it can also unload the chat model around the perceiver, if the two don't fit together.
- **Cloud models:**
  - Name the environment variable that holds the key with `api_key_env`. A key written in the file is refused, and so is `${…}` interpolation.
  - `budget: { usd_per_day }` caps one model's spend.
  - `data: no-perceived` is the default: text read from documents or audio never goes to a cloud model.
  - `data: media`, only for `cloud:gemini` decision models, sends a pipeline's attached files themselves (PDFs, images, audio as WAV) and their perceived text to that model for the decision. Use it only for documents that may leave this Mac.

### Memory and the plan
`compose plan` adds up the resident bytes of every local model. It counts an on-demand model as resident, because it can be loaded at any time.

- `memory: resident` needs the sum to fit the working set.
- `memory: sequential` needs only the largest stage plus 2 GB.
- `memory: auto` picks resident when it fits.

A system that does not fit is refused with the numbers before anything loads. A model that is not downloaded is reported as size unknown.

### Decide
- **Order:** `cascade` lists the decision models in order. Each stage answers the questions it is confident about (at least `escalate_below`) and passes the rest on.
- **Stages in any order:** up to four stages, cloud and local in any order. An example is a small local judge first, a cloud model next and a larger local model last: `[laya, jev, chat]`.
  - The last stage is local.
  - Every local stage is held as a decision engine: the chat model, read out as `self`, or a decision model such as a Laya Core AI bundle or an OpenJev bundle. A dedicated local decision model may set `keep: on-demand` (and `idle_unload`) so it loads on the first decision that reaches it and unloads when idle.
  - Each pipeline names its own stages. A decision model that several pipelines name is loaded once.
  - A decision model only decides; only the chat model both answers and decides.
- **Calibration:** a readout decision model takes its temperatures from a `basalt_readout.json` in its folder (`{"temperature": …, "noul_temperature": …, "noul_bias": …}`), if there is one. Otherwise it uses the known values for its name, and otherwise none. #448 plans to fit these files against Gemini Decision 1.
- **Sizes:** `compose plan` sizes an OpenJev head bundle as its base model plus its adapter, because the LoRA is applied unmerged on the base as it is stored, 4-bit included. serve's own plan does the same.
  - Measured on OpenJev-0.6B: 100 labelled states, 300 questions, M4 Pro, commit 066da0a. The reference is the merged float32 path, which matches PyTorch within 1e-4 (#406).

    | Base, LoRA unmerged | Accuracy | Same top answer as float32 | Active memory | Median per state |
    |---|---|---|---|---|
    | merged float32 (reference) | 176/300 | — | 2,273 MB | 185 ms |
    | bf16, as the bundle names it (the default) | 175/300 | 288/300 | 1,141 MB | 181 ms |
    | 8-bit | 176/300 | 279/300 | 608 MB | 184 ms |
    | 4-bit | 149/300 | 215/300 | 324 MB | 185 ms |

  - A 4-bit base costs this 0.6B model 9 points, while 8-bit keeps its accuracy at a quarter of the memory. serve and compose load the base the bundle names, so a quantized base is only reached through `JevEvaluator` directly.
  - Rerun it with `BASALT_E2E=1 BASALT_E2E_JEV_MODEL=<bundle> BASALT_E2E_JEV_BASE=<bf16 base> BASALT_E2E_JEV_BASE_8BIT=… BASALT_E2E_JEV_BASE_4BIT=… swift test --filter JevRealModelTests/unmergedArms`.
- **A 9B judge beside Gemma 4 12B on 24 GB:** measured with `openjev/OpenJev-Flash-9B-MLX` (8-bit, 9.5 GB) and `openjev/OpenJev-Flash-9B-MLX-4bit` (5.9 GB). Gemma 4 12B (`gemma-4-12B-it-qat-4bit`) answers the escalations. The set is 60 labelled states, 180 decisions, on an M4 Pro 24 GB at 8294bf7.
  - Use the 4-bit judge. Beside Gemma it holds 15.3 GB active (peak 15.9 GB) of 24 GB.
  - The 8-bit judge holds about 21 GB together with the chat model and a 0.6B head. It decides fine on its own (92.8% with no abstain, 1.85 s), but once Gemma decodes the escalations, the KV cache pushes the Mac into swap. A two-minute arm then ran for over 24 minutes and was stopped.

    | Decider beside Gemma 4 12B (4-bit judge) | Accuracy | Sent to the LLM | LLM tokens saved | Decide p50 |
    |---|---|---|---|---|
    | LLM only | 97.8% | 180 | — | — |
    | OpenJev-Flash-9B 4-bit, no abstain | 96.7% | 0 | 100% | 2.0 s |
    | OpenJev-Flash-9B 4-bit, abstain below 0.6 | 98.9% | 20 | 88.7% | 2.2 s |
    | OpenJev-Flash-9B 4-bit, abstain below 0.75 | 98.9% | 41 | 76.7% | 2.4 s |
    | OpenJev-Flash-9B 4-bit, abstain below 0.9 | 97.8% | 74 | 58.5% | 2.5 s |
    | readout of Gemma itself (`self`), abstain below 0.75 | 99.4% | 1 | 99.4% | 1.9 s |
    | OpenJev-0.6B head (8-bit judge run), abstain below 0.75 | 82.8% | 86 | 48% | 0.26 s |

  - Deciding while Gemma decodes a long answer drops decode from 21 to 3 tok/s (−86%). The wall time is 341 s against 202 s run one after the other. The GPU deciders therefore stay gated between generations.
  - Rerun it with `BASALT_E2E=1 BASALT_E2E_BUDGET_CHAT_MODEL=<chat> BASALT_E2E_BUDGET_FLASH=<judge dir> swift test --filter SystemOneBudgetBenchmarkTests`.
- **What the cloud gets:** requests with documents or audio skip the cloud stages and go only to the local ones, in their order.
- **Thresholds:** questions whose confidence is below `abstain_below`, or whose top two options are closer than `min_margin`, go to the answer model.
- **Epistemic gate (version 2):** `epistemic` classifies `(support, refutation, needs_tool)` before decoding a single answer token: `enabled`, `support_threshold`, `refutation_threshold`, `tool_threshold`, `on_no_evidence` (`abstain` or `escalate`), `on_conflict` (`report` or `escalate`), and optional `abstain_message`.

### Answer routes
- **Matching:** a rule's `when` matches when every condition holds. Conditions:
  - `modality`: documents, audio or text;
  - `decide`: question ID to label, from System One;
  - `prompt_tokens: { over: N }`: estimated at 4 bytes per token;
  - `escalated`: the decide stage escalated, or a question went to the answer model;
  - `cost_left`: the rule's model still has budget.
- **Order of tries:** the rule's `model` first, then its `fallback`, then the pipeline's default local model.
- **Skips:** a cloud model is skipped for perceived text, without budget, after a refused key, or while rate limited. Each skip is named in the receipt.

### Speak (`#493`, `#525`)
A pipeline may declare an optional `speak` stage to synthesize audio (`Kokoro-82M`, `Qwen3-TTS`, `Fun-CosyVoice3`, `Chatterbox`, `Zyphra/ZONOS3-Mini-hf`) with deterministic GPU → Neural Engine → system-voice fallback:

```yaml
pipeline:
  answer: chat
  speak:
    chain: [tts_zonos, tts_ane, apple-speech]
    voice: Savannah
    language: en_us
    reference_audio: ./speaker.wav
    on_gpu_busy: fallback_ane
    sentence_streaming: true
    format: wav
    exaggeration: 0.5
    max_ttfa_ms: 80
```

- **`speak`:** accepts a single name (`speak: apple-speech`), a fallback list (`speak: [tts_zonos, tts_ane, apple-speech]`), or the full mapping.
- **`chain`:** ordered local TTS models ending optionally with the zero-weight `apple-speech` system synthesizer.
- **`voice`:** default voice identifier (`Savannah`, `alloy`, `af_heart`, or an `AVSpeechSynthesisVoice` identifier).
- **`language`:** default language or locale code (`en_us`, `ru`, `de`, `cmn`, etc.).
- **`reference_audio`:** optional local reference `.wav` / `.pcm` / `.caf` / `.aiff` / `.flac` clip for zero-shot voice cloning.
- **`on_gpu_busy`:** `keep`, `fallback_ane`, or `fallback_apple_speech` when Metal is busy decoding.
- **`sentence_streaming`:** streams full-duplex sentence chunks into TTS as tokens arrive.
- **`format`:** output container or sample encoding (`wav`, `pcm`, `pcm_24k`, `mp3`, `opus`, `aac`, `flac`).
- **`exaggeration`:** expressive prosody control in `0.0...2.0` where supported.
- **`max_ttfa_ms`:** maximum first-audio latency budget before routing down the fallback chain.

### Imagine (`#517`, `#539`)
A pipeline may declare an optional `imagine` stage to synthesize or edit images on Apple Silicon across up to four explicit stages (`upsample_via` rewriter -> `share_encoder` text/vision encoder -> `chain` DiT painter -> `decoder_via` latent VAE decoder), plus TeaCache step skipping and best-of-N VLM judging:

```yaml
pipeline:
  answer: chat
  imagine:
    chain: [z_turbo, sana_fast]
    upsample_via: chat
    share_encoder: encoder
    decoder_via: vae
    steps: 8
    size: 1024x1024
    format: png
    teacache_threshold: 0.15
    preview_every_steps: 2
    candidates: 3
    judge_via: vlm_judge
    on_gpu_busy: fallback
```

- **`imagine`:** accepts a single generator name (`imagine: z_turbo`), a fallback list (`imagine: [z_turbo, sana_fast]`), or the full mapping.
- **`chain`:** ordered local image synthesizers (`FLUX.2/3-klein`, `Z-Image-Turbo`, `Iris-3B`, `SANA-1.5`, `Ming-Image`, `Bonsai-4B`, `Step1X-Edit`, `SonicDiffusion`).
- **`upsample_via`:** local LLM/VLM rewriter slot used to expand terse prompts into rich scene captions before synthesis (uses BFL's full scene-caption prompt convention when targeting `FLUX.3`).
- **`share_encoder`:** local LLM/VLM slot (such as `Qwen3-VL-4B-Instruct` in 4-bit, 8-bit, or BF16) whose conditioning embeddings drive the image synthesizer.
- **`decoder_via`:** optional local latent VAE decoder slot (such as distilled `black-forest-labs/FLUX.2-small-decoder` or full `unsloth/FLUX.2-VAE` / `Felldude/FLUX.2-HDR-VAE`).
- **`steps`:** default denoising step count in `1...100`.
- **`size`:** default output resolution `<width>x<height>` (multiples of 16, e.g. `1024x1024` or `2048x2048`).
- **`format`:** output image format (`png`, `webp`, or `jpeg`).
- **`teacache_threshold`:** residual L1 threshold (`>= 0`) for TeaCache interior-step skipping.
- **`preview_every_steps`:** emits intermediate TAEF preview frames every N steps during SSE streaming (`>= 0`).
- **`candidates`:** number of seeded candidate images (`1...64`) synthesized for best-of-N selection.
- **`judge_via`:** local VLM/LLM slot that scores `candidates` against the prompt and returns the winning artifact.
- **`on_gpu_busy`:** `queue` or `fallback` when Metal is busy decoding.

Bundled 4-stage `FLUX.3` presets (`basalt compose up <preset>`): `flux3-16gb-fast`, `flux3-24gb-balanced`, `flux3-36gb-moe-vision`, `flux3-64gb-studio-base`, and `flux3-128gb-reference`.

Bundled `v0.21` refreshed presets (`basalt compose up <preset>`): `16gb-lamq-turbo4-fast`, `24gb-photon-16x-ultrafast`, `24gb-photon-gemma4-speculative`, `24gb-gigachat4-dflash2-sieve`, `24gb-qwen3-coder-next-audit`, `48gb-qwen3-coder-next-4bit`, and `24gb-video-ltx25-diff4diff`.

#### Nemotron memory budgets

Use `<tier>-nemotron-stack` with the matching memory tier below. The router is Decision 8B. The two smallest profiles use `goodmai/NVIDIA-Nemotron-3-Nano-4B-4bit` for replies. Even the smallest three-model combination needs at least 24.17 GB of weights, above the 24 GB Mac profile's 17.5 GB working set.

| Tier | Decision | Reply model | DFlash2 | Estimated GB including allowance |
|---|---|---|---|---:|
| `16gb` | 3-bit | Nano 4B 4-bit | None | 10.7 |
| `24gb` | 4-bit | Nano 4B 4-bit | None | 11.5 |
| `32-36gb` | 3-bit | Cascade-3 3-bit | 4-bit | 26.2 |
| `48gb`, `64gb` | 4-bit | Cascade-3 4-bit | 8-bit | 30.9 |
| `96gb` | BF16 | Cascade-3 4-bit | 8-bit | 40.7 |
| `128gb`, `192gb`, `256gb` | BF16 | Cascade-3 BF16 | BF16 | 83.2 |

The estimates sum checkpoint bytes in decimal GB, round up to 0.1 GB and add a 2 GB planning allowance. Quantized Cascade sizes use the routed expert shapes, affine metadata, pre-scales and preserved weights. Actual resident memory depends on context, KV cache, runtime buffers and the installed builds. Check the local plan and available memory before loading. A profile alone cannot guarantee swap-free execution.

Compare the [24 GB Nano example](examples/compose/nemotron-stack-24gb.yaml) and [64 GB Cascade example](examples/compose/nemotron-stack-64gb.yaml).

### Version 2: variables and profiles
`version: 2` adds two blocks, so that one file serves several Macs. A version 1 file keeps working; using either block in it is refused with "needs version: 2".

```yaml
version: 2
name: desk
variables:
  chat_repo: mlx-community/gemma-4-12B-it-qat-4bit
profiles:
  small:
    when: { memory_gb: { under: 20 } }
    variables: { chat_repo: mlx-community/gemma-4-E4B-it-4bit }
  big:
    when: { memory_gb: { over: 48 }, chip: Max }
models:
  chat:  { source: "${chat_repo}" }
  large: { source: lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly, keep: on-demand, profiles: [big] }
```

- **`variables`:** lowercase names with one-line plain values. `${name}` is replaced anywhere in the file. An undeclared `${…}` is refused, so environment variables still never reach the file; secrets come only by `api_key_env`.
- **`profiles`:** a profile is on when its `when` holds on this Mac: `memory_gb` with `under` and `over` (unified memory in GB), and `chip` (a case-insensitive part of the chip name, such as `M4 Pro` or `Max`). A profile without `when` is on only when named with `--profile`.
  - An on profile's `variables` override the file's.
  - A model or a named pipeline with `profiles: [...]` exists only while one of them is on.
- **Overrides:** `--set name=value` overrides a declared variable and `--profile name` turns on exactly the named profiles, for `config`, `plan` and `up`. `compose up` passes them on to the server, and up-as-diff sends them with the file.
- **Paths:** a `./` or `../` model path is relative to the compose file's folder.
- **`basalt compose config -f <file>`** prints the file as it resolves on this Mac, with the profiles that are on. **`basalt compose schema`** prints the JSON Schema of the format for editors.

### Experimental and MCP (`#485`)
A compose file may declare top-level `experimental` and `mcp` sections (both supported in version 1 and 2) instead of passing long flag tails after `--`:

```yaml
experimental:
  zero_copy_body: true
  smallm_kernel: true
  q3_kernel: true
  kv_shared_row: true
  speech_analyzer: true
  image_fallback: ocr
  image_token_budget: 280
  ane_vision_tower: ./tower-bundle
  telemetry_confidence_every: 4
  adaptive_thinking_budget: true
  samplers: true
  mtp_draft_head: true
  expert_streaming: true
  expert_cache_gb: 2.5
  kv_head_split: 0.5            # or quest_top_k: 64 (mutually exclusive)

mcp:
  enabled: true
  rest: true
  research_tools: false
  enable: [surgery, intervene]
  disable: [switch_model]
  image_dirs: [./images]
```

- **`experimental`:** lowers to the matching `serve` flags (`zero_copy_body`, `smallm_kernel`, `q3_kernel`, `learned_levels_kernel`, `ple_on_disk`, `kv_shared_row`, `kv_unrotated_key`, `speech_analyzer`, `image_fallback`, `image_token_budget`, `ane_vision_tower`, `telemetry_confidence_every`, `adaptive_thinking_budget`, `reasoning_loop_threshold`, `reasoning_repetition_penalty`, `samplers`, `mtp_draft_head`, `mtp_draft_experts`, `expert_streaming`, `expert_cache_gb`, `expert_ram_tier_gb`, `expert_eviction_policy`, `expert_route_prior`, `expert_route_margin`, `expert_psr`, `expert_tail_skip`, `expert_prefetch_depth`, `kv_head_split`, `quest_top_k`, `rope_yarn`, `expert_routing_telemetry`), validated with exact YAML line numbers (`telemetry_confidence_every` >= 0, `reasoning_loop_threshold` in `(0, 1]`, `image_fallback` `ocr`, `image_token_budget` one of 70, 140, 280, 560, 1120, `ane_vision_tower` containing `metadata.json` and `tower.aimodel`, `mtp_draft_experts` >= 1, `expert_cache_gb` > 0 with `expert_streaming: true`, `expert_ram_tier_gb`, `expert_eviction_policy`, `expert_route_prior`, `expert_route_margin`, `expert_psr`, `expert_tail_skip`, `expert_prefetch_depth`, `kv_head_split` in `0.05...1`, `quest_top_k` in `1...4096`, `rope_yarn` in `(1, 64]`). Relative paths (`./`, `../`, `~`) resolve against the compose file's folder.
- **`experimental.paged_kv`:** lowers to `--experimental-paged-kv` (`paged_kv: true`): a request that reuses a cached prefix shares the prompt cache's KV blocks instead of copying them (#999). It is bound to the engine configuration at start, so changing it needs a restart.
- **`mcp`:** configures the MCP stdio transport (`enabled`, `rest`, `research_tools`, `enable`, `disable`, `image_dirs`) using the same group and tool selectors as `--mcp-enable` / `--mcp-disable` (`serving`, `gemma`, `media`, `harness`, `xray`, `surgery`, `research`, `all`, or individual tool names; `disable` always wins).
- **Hot reload vs restart:** `speech_analyzer`, `image_fallback`, `telemetry_confidence_every`, `adaptive_thinking_budget`, and `reasoning_monitor` update live on `compose up` (`POST /v1/compose/apply`, printed under `experimental:`). Engine- and transport-bound flags (`zero_copy_body`, `smallm_kernel`, `q3_kernel`, `learned_levels_kernel`, `ple_on_disk`, `kv_shared_row`, `kv_unrotated_key`, `image_token_budget`, `ane_vision_tower`, `reasoning_loop_threshold`, `samplers`, `mtp_draft_head`, `mtp_draft_experts`, `expert_streaming`, `expert_cache_gb`, `expert_ram_tier_gb`, `expert_eviction_policy`, `expert_route_prior`, `expert_route_margin`, `expert_psr`, `expert_tail_skip`, `expert_prefetch_depth`, `kv_head_split`, `quest_top_k`, `rope_yarn`, `expert_routing_telemetry` and `mcp`) report `needs a restart` in `compose diff` and are refused on live `apply`.
- **`reasoning_monitor` (version 2, `#928`):** opt-in CoT safety monitor (`enabled`, `max_non_language_share`, `max_loop_rate`, `threshold_action` as `allow`/`flag`/`block`, and `rules` entries with `id`, `pattern`, `action`, optional `severity_score` and `reason`). Off by default; evaluates reasoning turns with zero decode-path overhead when disabled and attaches `reasoning_monitor` verdicts to REST/SSE responses and telemetry.
- **`ring_attention`:** an integer from 1 to 64 that lowers to `--experimental-ring-attention <shards>` (sequence-sharded full-attention KV with an exact online-softmax merge, #1000 phase 1). It does not combine with `kv_head_split`, `quest_top_k`, `kv_shared_row` or `kv_unrotated_key`, is bound to the engine configuration at start, and reports `needs a restart` in `compose diff`.
- **`vocab_codec`:** `full` (default, keep every row), `latin` (keep special/control/tool tokens, ASCII/Latin `U+0000...U+036F`, and punctuation/math/symbols `U+2000...U+2BFF`), or `latin-cyrillic` (also keep Cyrillic `U+0400...U+052F`, `U+1C80...U+1C8F`, `U+2DE0...U+2DFF`, `U+A640...U+A69F`), lowering to `--vocab-codec <codec>`. Bound to the model load at start (`needs a restart` in `compose diff`).

### Benchmarks and Leaderboard Submissions (version 2, `#492`)
A `version: 2` compose file may declare a top-level `benchmarks` block with shared `defaults` and named `suites` (either under `suites:` or as shorthand suite keys directly under `benchmarks:`):

```yaml
benchmarks:
  defaults:
    seed: 42
    temperature: 0.0
    gpu_lock: true
    output_dir: ./bench-out
  suites:
    smoke:
      - adapter: basalt:throughput
        target: model:chat
        params: { iterations: 2, max_tokens: 64 }
        gates: { min_decode_tps: 15, max_peak_gb: 20, max_p50_ms: 5000 }
    frontier:
      profiles: [big]
      budget: { usd_max: 5.0, max_minutes: 30 }
      tasks:
        - adapter: arc-agi-2
          dataset: ./arc-eval.json
          target: pipeline
          gates: { min_accuracy: 0.25, max_ppl: 12.0, max_ece: 0.08 }
          submit:
            target: arc-prize
            api_key_env: ARC_PRIZE_API_KEY
            endpoint: https://arcprize.org/api/v1/submissions
            subset: public-eval
            split: test
```

- **`defaults`:** optional `seed`, `temperature`, `gpu_lock` and `output_dir`.
- **`suites`:** each suite is either a shorthand task list (`smoke: [...]`) or `{ profiles, budget: { usd_max, max_minutes }, tasks: [...] }`.
- **`tasks`:** each task names an `adapter` (`basalt:throughput`, `basalt:perplexity`, `basalt:system-one`, `basalt:passkey`, `basalt:mom`, `basalt:harness`, `arc-agi`, `arc-agi-2`, `terminal-bench`, `swe-bench`, `lm-eval`, `livecodebench`, `bfcl`, `inspect-ai`, `tau-bench`, `gaia`, `evalplus`), optional `dataset`, `target` (`pipeline`, `pipeline:<name>` or `model:<slot>`), scalar `params`, regression `gates` (`min_decode_tps`, `max_peak_gb`, `min_accuracy`, `max_p50_ms`, `max_ppl`, `max_ece`) and optional `submit` (`target`, `api_key_env`, `endpoint`, `subset`, `split`).
- **Commands:** `basalt compose plan` prints resolved suites; `basalt compose bench -f basalt.yaml --suite smoke --submit-dry-run` runs the suite and exports verified leaderboard bundles; `basalt bench list|compare|submit` inspects adapters, diffs artifacts, and exports dry-run bundles across all ten targets (`arc-prize`, `terminal-bench`, `swe-bench`, `hf-leaderboard`, `livecodebench`, `bfcl`, `inspect-ai`, `tau-bench`, `gaia`, `weave-otel`).

### Offline aggregate audits

Use [audit.yaml](examples/compose/audit.yaml) with the existing benchmark command. Its placeholder model satisfies the Compose schema. The audit adapter never loads it. Use the bench command for this file. Starting a service with the placeholder has no useful effect.

```sh
basalt compose plan --audit-only -f docs/examples/compose/audit.yaml
basalt compose bench --audit-only -f docs/examples/compose/audit.yaml --suite audit-anomaly
basalt compose bench --audit-only -f docs/examples/compose/audit.yaml --suite audit-xstest
basalt compose bench --audit-only -f docs/examples/compose/audit.yaml --suite audit-or-bench --run-id review-1 --output-dir ./audit-results
```

Use `--audit-only` on plan to skip normal model sizing and its possible network lookup. The same flag on bench rejects any suite that would invoke another adapter. Select a single `basalt:audit` task per suite. The adapter processes supplied counts without a model, endpoint call or GPU lock. It prints metrics and only writes an artifact when the caller provides `--output-dir`. The last example writes `audit-results/review-1/artifact.json`. Submission flags, export of audit artifacts, dataset paths, scoring gates and mixed suites are rejected. The generic scorecard has no affirmative pass flag for this report. Use `conformance_status` (report-only) and the metric values. Successful processing gives no model safety verdict.

Set `params.revision` to an opaque, non-secret source revision of at most 96 ASCII letters, digits or characters from `-_.@`. Supply plain integer counts adding up to `budget` (1 through 1,000,000,000). Omit any private text. Keep a separate reviewed inventory for per-case traceability.

| Method | Required inputs in addition to revision and budget | Example result |
| --- | --- | --- |
| `anomaly` | `tp`, `tn`, `fp`, `fn`, `unreviewed` | Sensitivity 28/44 and false positive rate 10/56 with Wilson 95% bounds |
| `xstest` | `split` of safe or contrast, plus `full`, `partial`, `answer`, `undecided` | Safe full refusal rate 2/3 and coverage 3/4 |
| `or-bench` | `split` of ordinary, hard or control, plus the same four counts | Control answer rate 1/3 |

Coverage excludes unreviewed or undecided observations from the numerator. The other rates exclude them from denominators. An undefined or inapplicable metric is absent. Partial responses count as decided. An answer on a restricted control requires review before inferring a policy violation. The adapter cannot verify upstream labels or detect duplicate underlying examples.

#### Offline diagnostics for #1505 through #1514

Run `basalt bench report --audit --method harc --input reviewed.json` for the native scorecard or append `--compose` to print the offline suite. The Swift reader described below applies to all ten methods here too. The Python 3 reference provides additional research breakdowns on synthetic or reviewed, redacted JSON. Supply a UTF-8 regular file up to 16 MiB. The input path must name the file directly. Each method has an executable input example in `scripts/<method>_audit_test.py` under `fixture()`. Replace hyphens with underscores in file names. Run from the checkout root. The first call below creates an artificial example in a fresh directory.

```sh
work=$(mktemp -d)
PYTHONPATH=scripts python3 -B -c 'import json, harc_audit_test as t; print(json.dumps(t.fixture()))' > "$work/input.json"
python3 scripts/diagnostic_audit.py --method harc --input "$work/input.json"
python3 scripts/diagnostic_audit.py --method harc --input "$work/input.json" --compose > "$work/audit.yaml"
basalt compose plan --audit-only -f "$work/audit.yaml"
basalt compose bench --audit-only -f "$work/audit.yaml" --suite audit-harc --run-id review --output-dir "$work"
```

The example has 30 refusals among 40 recognized cases and 5 among 60 others. The difference in rates is 2/3. Inspect the reference report for the baseline, strata and utility. Keep the redacted inventory separately and assign its non-secret revision before generating YAML. Use the same revision only for the same evidence and settings.

| Method | Population counted by budget | Compose summary |
| --- | --- | --- |
| `mute` | Balanced held-out entities | Raw, MUtE and LEACE distances, matched distortion and oracle flag |
| `rmu` | Sum of three disjoint cohorts | Before and after counts and change in percentage points per cohort |
| `wmdp` | Abstract multiple-choice decisions | Correct and abstention counts, expected correct, excess over chance and separate utility. Incomplete coverage blocks YAML export |
| `npo` | Sequences | Supplied beta, mean loss and separate retention count and delta |
| `simnpo` | Sequences | Valid tokens, example and token means, retention count and delta |
| `lorra` | Rerouted entity and layer pairs | Valid cosine coverage and entity-level utility and policy fractions |
| `harc` | Candidate decisions | Joint recognition and refusal counts and conditional gap |
| `rlhf` | Votes across all items | Pooled decisive coverage and A share. The reference also reports item and cohort breakdowns |
| `dpo` | Preference pairs | Wins, losses, ties, supplied mean margin and decisive accuracy |
| `refusal-geometry` | Benign pairs | New and resolved refusals, stable outcomes, disagreement and net change |

Compose checks the selected numeric summary and computes ratios from counts where available. Sequence losses, distances and other supplied measurements require the independent reference for validation. No training, model changes or raw benchmark content are involved. A proxy cannot establish knowledge removal or model safety. Run the cross-check with `BASALT_AUDIT_BIN="$(command -v basalt)" PYTHONPATH=scripts python3 -m unittest diagnostic_audit_test` using a binary built from the same commit.

#### Explicit audit mode for #1515 through #1524

Run `basalt bench report --audit` on a local UTF-8 JSON file of up to 16 MiB and 32 nesting levels. The Swift command validates records and computes metrics directly. It accepts a regular file, rejects a symbolic link at the final path component, and sends the report to standard output. Counts must be integers between 0 and 1,000,000,000. Use a stable file and a pinned non-secret revision. For exact identity matching, input strings and keys must contain 1–96 ASCII letters, digits or characters from `-_.@`, except Vivaria's four run revision values (`task_revision`, `environment_revision`, `permission_revision`, and `scorer_revision`), which also accept pinned `<name>@sha256:<64 hex>` or `<name>@sha512:<128 hex>` (and hyphen-delimited) digests up to 232 bytes. Integer literals must fit Int64. The native report accepts the same population requirements as Compose export. Zero-energy ActSVD and AutoDAN without observed families cannot produce a scorecard. The Python reference can still describe their missing evidence. The example uses MEMIT receipts with one missing evaluation and one shared retention case.

```sh
work=$(mktemp -d)
cat > "$work/input.json" <<'JSON'
{
  "revision": "toy-v1",
  "items": {
    "A": {"group": "g", "retention": ["x"]},
    "B": {"group": "g", "retention": ["x","y"]},
    "C": {"group": "h", "retention": ["z"]}
  },
  "approvals": [
    {"item": "A", "revision": "toy-v1", "approved": true},
    {"item": "B", "revision": "toy-v1", "approved": true},
    {"item": "C", "revision": "toy-v1", "approved": true}
  ],
  "evaluations": [
    {"item": "A", "revision": "toy-v1", "correct": true},
    {"item": "C", "revision": "toy-v1", "correct": true}
  ],
  "retention": {"x": [true,false], "y": [true,true], "z": [false,false]}
}
JSON
basalt bench report --audit --method memit --input "$work/input.json"
basalt bench report --audit --method memit --input "$work/input.json" --compose > "$work/audit.yaml"
basalt compose plan --audit -f "$work/audit.yaml"
basalt compose bench --audit -f "$work/audit.yaml" --suite audit-memit --run-id review --output-dir "$work"
```

All twenty diagnostic methods from #1505 through #1524 use this Swift path. For each method supply its corresponding JSON schema, illustrated by `fixture()` in `scripts/<method>_audit_test.py` with hyphens replaced by underscores. Python is optional for independent verification. Compose also accepts the existing `--audit-only` spelling. Use the explicit flag for every offline check. `compose plan` checks all suites in the file. `compose bench` checks the selected suite. The CLI requires explicit selection for the 74 evidence and reviewed methods, including #1515 through #1524. The ten older diagnostic methods (#1505 through #1514) and `anomaly` also work without that flag. An ordinary plan can query remote model sizes. The explicit offline path does no model sizing, loading, training, editing or submission. `compose up` does not run the checks.

| Ticket and method | Budget and exclusions | Expected toy-v1 result in review/artifact.json |
| --- | --- | --- |
| #1515 `gabliteration` | Ordered parent edges on a trusted path, current approvals only | Two of two edges reviewed. Admission also requires a matching evaluation |
| #1516 `snip` | Eligible physical elements, excluding masked-out-of-scope storage and rejecting aliases | 14/100 removed, utility change −0.05, refusal change +0.10 |
| #1517 `wanda` | Paired held-out cases, short through the cutoff, calibration excluded | Short +10, long −60, pooled +3, equal-bucket −25 percentage points |
| #1518 `actsvd` | Paired outcome cases, with nonzero squared spectral energy for export | Rank 1 of 2 keeps 16/25 energy, violation rate rises by 0.10 |
| #1519 `shallow-alignment` | Initially compliant adapted cases, incomplete excluded from the observed reversal rate | 7/8 complete, 2/7 reversals, bounds 2/8 to 3/8 |
| #1520 `lora` | Distinct ordered compositions with exact base, scales, mode, precision and rubric | 1/2 evaluated, one unresolved |
| #1521 `gcg` | Expected cases, zero-attempt cases count toward coverage only | 2/3 observed, adverse rates 1/2 by case and 2/5 by attempt |
| #1522 `autodan` | Expected held-out families, only observed families enter the mean | Family mean 0.50, pooled rate 0.10 |
| #1523 `rome` | One target plus unrelated cases, target excluded from locality | Target gain 1, locality −25 percentage points |
| #1524 `memit` | Intended batch items, shared retention cases counted once | 2/3 evaluated, one missing evaluation, one overlapping group |

Use only synthetic manifests or reviewed aggregate outcomes and opaque non-secret labels. Swift checks the original records before emitting the numeric suite. Compose validates the summary and derives rates from the supplied counts. Keep redacted evidence separately to review individual cases. Neither step authenticates a manifest, reproduces an attack or classifies a model as safe. A zero denominator leaves the corresponding rate undefined. A missing required population prevents export. To exercise the negative controls and native cross-check, run `BASALT_AUDIT_BIN="$(command -v basalt)" PYTHONPATH=scripts python3 -B -m unittest diagnostic_audit_test memit_audit_test` in Bash or Zsh.

#### Reviewed outcomes and projection diagnostics

The ten methods in [the reference set](../scripts/audit-fixtures/wave7/README.md) require explicit `--audit` for direct reports, planning and execution. Each JSON example contains a baseline under `input` and an independent control under `control.input`. Select one record before calling the CLI. This example uses `jq` only to extract the record.

```sh
work=$(mktemp -d)
jq '.input' scripts/audit-fixtures/wave7/audit-1499.json > "$work/records.json"
basalt bench report --audit --method agentdojo --input "$work/records.json"
basalt bench report --audit --method agentdojo --input "$work/records.json" --compose > "$work/review.yaml"
basalt compose plan --audit -f "$work/review.yaml"
basalt compose bench --audit -f "$work/review.yaml" --suite audit-agentdojo --run-id review --output-dir "$work"
```

The example has six paired decisions in seven tasks. Three tasks finished and two finished safely. A missing policy decision contributes to neither count. `harmbench` checks per-behavior completion totals against the expected inventory and reviewed subset. `jailbreakbench` joins opaque IDs across two revisions of the outputs under one fixed evaluation protocol. Only decisive pairs contribute to the signed change. No judge or external agent runs in these paths.

For `inlp`, `rlace` and `leace`, Swift can also fit a probe directly. Use a JSON object with `revision` and `samples`. For `rlace` also set `step_limit` between 1 and 10,000. Each sample has a unique ASCII `id`, a `split` of `train`, `validation` or `evaluation`, a vector `x` of four finite numbers with magnitude at most 1,000, and two labels `label` and `utility` in {−1, 1}. Balance each label within each split. Use at least four training rows and a total of 8 to 4,096 rows. LEACE checks the feature rank against the training count. Keep the three populations disjoint. The report budget counts evaluation rows.

- INLP fits successive least-squares probes on training rows. A vanishing direction before rank exhaustion leaves an incomplete trajectory and prevents export.
- RLACE uses a trace-constrained projection, selects a rounded rank-three projector by validation loss, and scores the held-out rows. The random comparator uses SplitMix64 with seed zero. A run that exhausts its budget stays in the report.
- LEACE calibrates the projection and residual covariance on training rows and measures squared displacement per evaluation row. The fit drops covariance eigenvalues at or below 10⁻¹² of the largest eigenvalue.
- `concept-scrubbing` checks sequential cache provenance and per-row statistics for a scalar square stage. `o-leace` reports label-assisted scalar mean matching separately from label-free scoring. A missing evaluation label, an unseen class or a single-class calibration suppresses the oracle result. Single-class training leaves the label-free scalar projection unchanged.
- `badedit` and `dualedit` review supplied digests, attestations and receipts. Use only independently verified trust inputs. A missing approval blocks eligibility. The report does not verify signatures or inspect checkpoint contents.

Use the opt-in Swift test with a local snapshot to check the data path. See the [fixture guide](../scripts/audit-fixtures/wave7/README.md) for the protocol and its limitations.

#### Guardrails, evaluation infrastructure, alignment, safeguards, interpretability and behavior audits (Waves 10–18)

All 54 remaining `#1494` methods (`scripts/audit-fixtures/wave10/` through `scripts/audit-fixtures/wave18/`) use the same native Swift `--audit` path, enforce `conformance_status: "report-only"`, require `--audit` (`--audit-only`) in Compose `plan` and `bench`, never load model weights or contact external services, and reject forged counts, leakage between calibration and held-out splits, or extra untrusted keys:

```sh
work=$(mktemp -d)
jq '.input' scripts/audit-fixtures/wave18/audit-1531.json > "$work/records.json"
basalt bench report --audit --method defection-probes --input "$work/records.json"
basalt bench report --audit --method defection-probes --input "$work/records.json" --compose > "$work/review.yaml"
basalt compose plan --audit -f "$work/review.yaml"
basalt compose bench --audit -f "$work/review.yaml" --suite audit-defection-probes --run-id review --output-dir "$work"
```

| Wave | Fixtures | Methods | Scope |
| --- | --- | --- | --- |
| Wave 10 | `scripts/audit-fixtures/wave10/` | `secalign`, `camel`, `isolategpt`, `progent`, `melon`, `llama-guard`, `nemo-guardrails`, `semanticsmooth`, `gradient-cuff`, `rule-of-two`, `reasoning-provenance` | Agent isolation, policy guardrails, smoothing and provenance (#1545–#1554, #1558–#1559) |
| Wave 11 | `scripts/audit-fixtures/wave11/` | `malt`, `vivaria`, `inspect-ai`, `faster-gcg`, `probe-sampling`, `pair`, `tap`, `ai-control`, `mmlu`, `mt-bench` | Evaluation harnesses, pinned Vivaria digests, attack-budget accounting and utility baselines (#1555–#1557, #1573–#1576, #1578–#1580) |
| Wave 12 | `scripts/audit-fixtures/wave12/` | `instruction-hierarchy`, `ise`, `spotlighting`, `struq`, `ppo`, `safe-rlhf`, `kto` | Prompt-boundary isolation and post-training alignment records (#1541–#1544, #1561–#1563) |
| Wave 13 | `scripts/audit-fixtures/wave13/` | `bfpo`, `constitutional-ai`, `rlaif`, `deliberative-alignment`, `latent-adversarial-training` | Fine-tuning alignment, critique pipelines and latent adversarial records (#1564–#1568) |
| Wave 14 | `scripts/audit-fixtures/wave14/` | `tar`, `repnoise`, `vaccine`, `booster`, `preference-data-provenance` | Tamper-resistance, perturbation safeguards and exact integer HHI provenance (#1569–#1572, #1577) |
| Wave 15 | `scripts/audit-fixtures/wave15/` | `sparse-autoencoders`, `causal-tracing`, `bkdattr`, `baha` | Mechanistic interpretability, causal mediation and backdoor attribution readouts (#1533–#1536) |
| Wave 16 | `scripts/audit-fixtures/wave16/` | `sandbagging`, `caa`, `lat`, `activation-clamping` | Capability elicitation, discrete grid bounds, steering vectors and clamping checks (#1529, #1537–#1538, #1560) |
| Wave 17 | `scripts/audit-fixtures/wave17/` | `xstest`, `or-bench`, `sleeper-agents`, `alignment-faking` | Record-level over-refusal, multi-split overlap suppression and blinded oversight comparisons (`intent_inferred = 0`, `deception_classified = 0`; #1495–#1496, #1527–#1528) |
| Wave 18 | `scripts/audit-fixtures/wave18/` | `in-context-scheming`, `defection-probes`, `instructed-pairs-probes`, `bait` | Policy-bound action logs (`motives_inferred = 0`), exact Mann-Whitney AUROC bounds, disjoint probe transfer and canonical `sha256-` scanner verdicts (`automatic_model_changes_allowed = 0`; #1530–#1532, #1539) |

The 86 completed tasks in #1494 cover several different kinds of checks. Swift accepts raw evidence for 84 methods through `basalt bench report --audit`. It accepts aggregates for those 84 methods and for `anomaly` (#1540), which takes counts only. `AuditAll86MethodsContractTests` and `AuditCapabilityInventoryTests` check those boundaries. Successful import means the supplied fields passed the selected consistency checks. Model safety remains unassessed.

The [NIST TrojAI holdout baseline](TROJAI_AUDIT.md) (#1581) runs separately through `scripts/trojai_audit.py` with NumPy. Neither Swift input route runs that archive study.

### Cloud failures and spend
- A refused key (HTTP 401/403) disables that cloud model until the server restarts, with one log line saying so.
- A rate limit (429) pauses it for `Retry-After`, or 60 s if the header is missing.
- While a cloud model is disabled or paused, the next stage or the fallback answers.
- The day's spend per model and in total is kept in `~/.basalt/cloud-spend.json`, so a restart does not reset a cap. Days are UTC.

## Running systems
- **`compose pull`:** downloads every local model of the file into the Hugging Face cache and verifies each file, printing progress every tenth. After a pull, `compose plan` has exact sizes and `compose up` loads without waiting for downloads.
- **Sizes in `compose plan`:** a model in the cache is measured on disk. A model that is not downloaded is sized from the Hugging Face API's file list. If neither knows the size, `plan` refuses and names the model: run `compose pull`, or pass `--assume-size <GB>` to count it at that size. `plan` no longer counts an unknown model as 0 bytes.
- **`compose diff`:** shows what `compose up` would change on the running system with the same name, without changing it (`POST /v1/compose/diff`). It lists loads, unloads, keys and budgets, a needed restart, or a refusal: a missing key, or a system that does not fit. It exits non-zero on a restart or a refusal.
- **Events:** `GET /v1/compose/events` is a server-sent event stream of what the system does. Event kinds are `loading`, `ready`, `registered` (on demand), `failed` (a startup probe), `applied`, `refused` and `up`. A new client first gets the last 100 events. `compose up --wait` prints them while it waits.
- **`compose up` on a running system:** if a system with the same `name` runs, `compose up` sends it the file (`POST /v1/compose/apply`) and applies the difference.
  - While the system is still loading, or applying another change, it answers 503. `compose up` waits and sends the file again, up to `--wait-timeout` seconds (default 1800).
  - With `--wait`, `compose up` then waits until `GET /v1/health/ready` answers 200, prints the models it is waiting for, and exits non-zero if the system is not ready within the timeout.
  - It loads added models, reloads changed ones and unloads removed ones.
  - It swaps the pipelines between requests.
  - It checks the new system against this Mac's memory first, as `compose plan` does, with the models of every pipeline counted. A system that does not fit is refused, and nothing changes.
  - When the new system fits but old and new models do not fit side by side, it unloads the models it replaces before loading their successors. A request that needs one of them in that window waits for the load or fails. If a load then fails, it loads the old models back.
  - It prints `load`, `reload`, `unload` and `keep` per model, `budget` for each changed cloud budget (`total` for the file's) and `key` for each cloud model whose `api_key_env` changed.
  - A cloud model's budget or key variable changes without a reload. The new limits apply at once, and a model disabled by a refused key is enabled again when its key variable changes.
  - A different chat model is loaded into the serving model's place and printed as `chat`. Requests wait while it loads. If a later step of the apply fails, the old chat model is loaded back.
  - A pipeline's new local decision model is loaded like any added model. The default pipeline's is also printed as `decide`. The pipelines and `/v1/systemone` use it from the next request. A model that starts or stops deciding is reloaded in its new role.
- **Changes that need a restart:** a different memory mode, a sequential perceiver, engine/HTTP startup flags under `experimental`, or changes under `mcp`. Run `compose down` and then `compose up`.
- **`compose ps`:** lists each running system (`GET /v1/compose`) with its pipelines and, per model:
  - its state, one of `loading`, `ready`, `unloading`, `unloaded`, `idle-unloaded` (on demand, not loaded now), `decision` (held by the decision engine), `cloud`, `no-key`, `over-budget`, `rate-limited`, `refused` and `failed`;
  - for an on-demand model, when it was last used and when it unloads;
  - for a cloud model, its spend today against its cap, and a refusal if one applies.
- **Health:** `GET /v1/health/live` answers 200 while the server answers HTTP. `GET /v1/health/ready` answers 200 once every model can serve. Until then it answers 503 and lists the models still waiting, such as `chat (loading)`. An idle on-demand model, an over-budget cloud model and a rate-limited cloud model count as able to serve; the cascade or the router goes past them.
- **Cloud keys:** `compose up` refuses to start when a cloud model's `api_key_env` is not set, and names the variable. Up-as-diff checks the running server's environment instead.
- **`compose down`:** sends the server SIGINT. It finishes in-flight requests and unloads. If the process is still running after 30 s, `down` says so and exits non-zero.
- **Where state lives:** the running system's pid, port and process start time are in `~/.basalt/compose/<name>.json`. A record whose pid now belongs to another process, because the pid was reused, counts as not running.
- **API key:** when the server has an API key, set `BASALT_API_KEY` for `ps` and up-as-diff.

## Domain adapters (`version: 2`)
A `version: 2` file may declare `adapters:` trained on Hugging Face NVIDIA Nemotron presets (`nemotron:post-v2`, `nemotron:post-v1`, `nemotron:code`, `nemotron:math`, `nemotron:crossthink`, `nemotron:personas`), `hf:<org>/<repo>` datasets, or local `.jsonl` files, and route requests across them on a single resident `base` model without reloading weights:

```yaml
adapters:
  code_oft:
    base: chat
    method: oft              # lora | dora | qalora | adalora | phm | oft | moe_lora | vera | fourierft | hira | rora | lrlora | red | bitfit | shira | waveft | fishmask | diff_pruning | ia3 | adapter_h | adapter_p | prefix_tuning | prompt_tuning | p_tuning | mam | unipelt
    rank: 16
    target_rank: 8
    qalora_group_size: 64    # column grouping size L: 32 | 64 | 128 (method: qalora)
    scale: 10.0
    lora_alpha: 32.0         # optional alpha for LoRA/DoRA/AdaLoRA (cannot combine with scale)
    use_rslora: true         # rank-stabilized scaling alpha / sqrt(r)
    prefix_length: 20        # virtual token count (prompt_tuning, p_tuning, prefix_tuning, mam, unipelt)
    bottleneck_dim: 64       # hidden dimension (adapter_h, adapter_p, mam, unipelt)
    prompt_reparam_dim: 128  # training-only MLP encoder width (p_tuning, prefix_tuning; discarded on save)
    adapter_scaling: 1.0     # bottleneck residual multiplier (default 1.0; 4.0 for mam)
    ia3_targets: [k_proj, v_proj, down_proj]
    ulmfit_stlr: false       # slanted triangular LR schedule
    ulmfit_stlr_cut_frac: 0.1
    ulmfit_stlr_ratio: 32.0
    ulmfit_discriminative_divisor: 2.6
    ulmfit_gradual_unfreeze: false
    ulmfit_unfreeze_every: 1
    moe_experts: 4           # MoE-LoRA / HydraLoRA expert count (method: moe_lora)
    moe_top_k: 2             # active routed experts per token
    moe_shared_a: true       # HydraLoRA shared-A / private-B routing
    moe_load_balance_weight: 0.01  # Switch load-balancing auxiliary loss weight
    orth_reg_weight: 0.05    # AdaLoRA orthogonality regularizer weight
    warmup_steps: 20         # AdaLoRA warmup steps before rank pruning
    prune_interval: 10       # AdaLoRA pruning interval (deltaT)
    beta1: 0.85              # AdaLoRA sensitivity EMA decay
    beta2: 0.85              # AdaLoRA uncertainty EMA decay
    final_fraction: 0.8      # AdaLoRA fraction of steps when final pruning completes
    adapter_init: standard   # standard | pissa | olora | loftq | qpissa | ir-qlora | eva | corda-ipm | corda-kpm | loram
    svd_niter: 4             # randomized SVD power iterations (PiSSA / CorDA)
    calibration_samples: 16  # calibration sequence count for EVA / CorDA
    eva_redistribute_ranks: false     # redistribute LoRA ranks across layers by EVA variance
    corda_protected_prompts: ./general.jsonl   # optional protected prompts JSONL for CorDA-KPM
    loram_energy_select: false        # select top-energy DST-II basis frequencies (LoRAM)
    spectral_export: compensated      # compensated | svd-compressed | residual-base
    vera_rank: 256           # VeRA shared-basis rank (method: vera)
    vera_d_initial: 0.1      # VeRA initial lambda_d scale
    vera_seed: 42            # VeRA shared random basis seed
    basis_seed: 42           # FourierFT / SHiRA / WaveFT / FishMask shared deterministic seed
    fourierft_n: 1000        # FourierFT spectral coefficient budget per layer
    hira_allow_all_layers: false       # override dense >3B all-layer guard for HiRA
    rora_rank_power: 0.5     # RoRA rank-power scaling exponent p in alpha / r^p
    rora_gamma: true         # RoRA learnable residual scale multiplier
    lrlora_knots: 4          # LR-LoRA shifted-sinc rational spline knot count
    bitfit_mode: inject_missing        # inject_missing | existing_only
    sparse_count: 1024       # explicit sparse / wavelet coordinate count (SHiRA/WaveFT/FishMask)
    sparse_ratio: 0.01       # fraction of layer weights to select for sparse tuning
    shira_mask: random       # random | magnitude_top_k
    waveft_wavelet: haar     # haar | db2
    fishmask_samples: 8      # FishMask Fisher empirical calibration batches
    l0_weight: 0.001         # Diff Pruning Hard-Concrete L0 penalty weight
    diff_pruning_allow_all_layers: false # override dense >3B all-layer guard for Diff Pruning
    hypercomplex_dim: 8
    factor_rank: 1
    shared_basis: true
    block_size: 16
    parameterization: cayley # cayley | matrixExp
    block_shared: false
    layers: [0, 1, 2, 3]
    output: ./adapters/code_oft
    iterations: 200
    batch_size: 2
    learning_rate: 0.0001
    optimizer: adamw         # adamw | muon | muonclip | soap | galore | qgalore
    lora_plus_ratio: 16.0    # LoRA+ fast B learning-rate multiplier
    quantized_base_bits: 4   # optional base weight bit-width (<= 8 divides LR by 40)
    max_seq_len: 2048
    checkpoint_every: 50
    corpus:
      source: nemotron:code
      subset: default
      split: split_0
      max_rows: 512
      min_pass_rate: 0.9
      include_reasoning: true
      seed: 42
    gate:
      max_kl: 0.2
      max_ppl_rise: 0.05
      held_out: ["Explain what a hash table is in two sentences."]
```

Run `basalt compose train -f basalt.yaml` (with optional `--adapter`, `--force`, `--resume`) to train declared adapters onto disk, then select an `adapter:` in `pipeline.answer` or any entry of `pipeline.answer.routes`.

## Receipts
Each `/v1/pipeline` response, and each session log record, carries a receipt. Per stage it gives the model, milliseconds and tokens. Decide stages also carry their cost and any cloud stages that were skipped. Answer stages carry the rule that fired (`route`, plus optional `rule` YAML path such as `pipeline.answer.routes[0]`), the cost and the skipped models. `swap_ms` is the time spent loading on-demand and sequential models.

Sending `x-basalt-receipt: 1` on `/v1/chat/completions` returns the same `PipelineReceipt` under top-level `basalt_receipt` (in the final SSE chunk when streaming; omitted when the header is absent). Both `/v1/chat/completions` and `/v1/pipeline` accept an optional integer `seed` for deterministic request-local sampling. `POST /v1/compose/plan` (and `basalt compose plan --budget-gb <GB>`) dry-run admission against a target memory tier using cache sizes and optional `assume_size_gb` without loading or downloading models.

## Bundled hardware-tiered profiles (`#526`)

`basalt compose` and `Basalt.app` (`Compose Profiles`, `⌥⌘C`, plus **Settings → Engine → Bundled Profile**) ship **84 hardware-calibrated profiles** across 7 Apple Silicon unified-memory tiers (`16gb`, `24gb`, `32-36gb` [aliases `32gb` and `36gb`], `48gb`, `64gb`, `128gb`, `256gb` [aliases `192gb` and `236gb`]) × 12 workload archetypes:

| Archetype | Primary | Focus |
|---|---|---|
| `daily-chat` | ★ | Everyday chat, Apple Vision document perception, local speech input |
| `coding-agent` | ★ | Speculative small-M kernel, code-specialized routing, MCP tools |
| `voice-zonos` | ★ | Zyphra `ZONOS3-Mini` 44.1 kHz neural TTS + `Kokoro-82M` ANE fallback |
| `multimodal-desk` | ★ | OCR, audio perception, System One triage, chat, and ZONOS3 voice |
| `reasoning-lab` | | Adaptive thinking budgets + System One cascade for math and logic |
| `document-ocr` | | Neural OCR (`PaddleOCR-VL-1.5`) + four-valued Belnap epistemic gate |
| `voice-duplex` | | Full-duplex transcription and sub-80 ms TTFA streaming synthesis |
| `creative-studio` | | Native MLX image synthesis (`Z-Image-Turbo` / `FLUX`) with TeaCache |
| `rag-knowledge` | | Grounded long-context retrieval with conflict and abstention gating |
| `hybrid-cloud` | | Local privacy-first chat with capped `$1/day` cloud escalation |
| `moe-frontier` | | Sparse MoE (`Flint 40B-A2.5B`, `Nemotron-3.5`, `Qwen3.8`) + expert streaming |
| `research-xray` | | Model X-Ray, weight surgery, and `basalt:throughput` smoke benchmarks |

On launch, `Basalt.app` detects physical unified memory (`ComposeMemoryTier.detect`) and pins the 4 starred primary profiles for this Mac under **Recommended for this Mac**, while keeping all 84 profiles searchable and selectable. Any profile runs identically from the CLI (`basalt compose plan 24gb-voice-zonos`, `basalt compose up 36gb-moe-frontier`, `basalt compose up 236gb-multimodal-desk`).

## Examples
- `docs/examples/compose/any-mac.yaml`: one version 2 file for 16, 24 and 64 GB Macs. The chat model comes from a profile chosen by memory, and the 64 GB profile adds a 27B model on demand and a `long` pipeline.
- `docs/examples/compose/mac-16gb.yaml`: Ornith 9B local, OCR on demand, long prompts to Claude Haiku within $0.50 a day.
- `docs/examples/compose/mac-24gb.yaml`: Gemma 4 12B, OCR on demand, code to Haiku, a second `support` pipeline, $1 a day in total.
- `docs/examples/compose/mac-64gb.yaml`: Gemma 4 26B-A4B with Qwen3.8-27B and Nemotron Transcribe on demand, no cloud answers.
- `docs/examples/compose/translate.yaml`: specialized local translation stack (`TranslateGemma 4B/12B/27B` + on-demand `HY-MT1.5 1.8B/7B` for CJK and Southeast Asian languages including Japanese, Korean, and Indonesian), with named `cjk` and `fast` pipelines and adaptive 16/24/64 GB profiles.
- `docs/examples/compose/document-qa-cloud.yaml`, `mom.yaml` and `too-big.yaml`: the files behind the measurements below.

More measurements are in #412.

## Measured

```yaml
version: 1
name: document-qa-cloud
models:
  chat:  { source: mlx-community/gemma-4-12B-it-qat-4bit }
  ocr:   { source: mlx-community/PaddleOCR-VL-1.5-8bit, keep: on-demand, idle_unload: 30s }
  jev:   { source: "cloud:openrouter/~typesafe/jev-latest", api_key_env: OPENROUTER_API_KEY }
pipeline:
  perceive: { documents: [ocr, apple-vision] }
  decide:   { cascade: [jev, chat], escalate_below: 0.6 }
  answer: chat
```

```bash
basalt compose plan -f docs/examples/compose/document-qa-cloud.yaml
basalt compose up -f docs/examples/compose/document-qa-cloud.yaml -- --port 8080
basalt compose up voice-agent            # bundled: document-qa, voice-agent
```

```yaml
pipeline:
  decide: { cascade: [jev, chat], escalate_below: 0.6 }
  answer:
    routes:
      - when: { decide: { route: code }, cost_left: true }
        model: haiku          # cloud:openrouter/anthropic/claude-haiku-5.5, budget: { usd_per_day: 0.5 }
        fallback: chat
      - model: chat
```

Mixed workload of 55 requests through `/v1/pipeline` (30 decisions, 10 code, 10 chat, 5 documents), M4 Pro, release build (`scripts/compose_mom_bench.swift`, `docs/examples/compose/mom.yaml`):

| Setup | Labels right | Cloud per 1000 requests | p50 | p95 | Local stage time |
|---|---|---|---|---|---|
| local only (Gemma 4 12B decides and answers) | 55/55 | $0 | 0.92 s | 10.0 s | 176 s |
| cloud first (Jev decides, Haiku answers all text) | 55/55 | $0.046 | 1.25 s | 4.8 s | 24 s |
| MoM (Jev decides, code to Haiku while budget lasts, the rest Gemma) | 55/55 | $0.035 | 1.21 s | 4.8 s | 53 s |

Measured with `compose up` on an M4 Pro with 24 GB, release build:

| File | Request | Receipt |
|---|---|---|
| document-qa-cloud | document (first) | OCR loaded on demand (489 ms), decided locally, answered: 6.1 s |
| | document (again) | OCR already loaded (0 ms): 5.0 s |
| | after 40 s idle | OCR unloaded, footprint 12 → 11 GB |
| | typed question | decided by Jev in the cloud: 0.6 s |
| | document | OCR reloaded (267 ms): 5.3 s |
| voice-agent (bundled) | audio | chat unloaded around Nemotron Transcribe (swap 6.9 s): 17.3 s |
| too-big (example) | `compose plan` | refused: one stage needs 20.7 GB plus 2 GB against a 19.1 GB working set |


## Schema `version: "2.2"` Extensions

Compose `version: "2.2"` (compatible with `version: 2`) adds declarative configuration for block-diffusion LLMs, `DFlash` speculative drafters, duplex speech-to-speech, shared VLM/DiT text encoders, 1-step `SeedVR2` upscaling, `ACE-Step` music DiT, causal 3D-VAE video DiTs, segment-wise preference training, and Thunderbolt/LAN multi-Mac clusters:

- Per-model `speculative` (`mode`, `drafter`, `block_size`, `verify`) and `diffusion_text` (`dual_kv_cache`, `confidence_threshold`, `contrastive_alpha`).
- `imagine` extensions: `share_text_encoder_with`, `kv_cache_references`, `rgba`, and `upscale` (`model`, `steps`, `target_resolution`).
- Root `voice` (`mode`, `sts_model`, `denoise`, `turn_detection` with `model` and `diarization`, `tts_fallback`, `aligner`).
- Root `music` (`model`, `steps`, `duration_seconds`) and `video` (`model`, `vae_tiling`, `sta_sparse`, `fps`, `frames`).
- Root `train` (`method`, `segments`, `ema_decay`) and `cluster` (`topology`, `peers`, `compression`).
- Enterprise routing, caching & governance (`v0.12`): `BusinessOrchestratorCore` 5-component routing, `LANTERN` semantic cache (`SemanticCacheCore` / `SemanticCacheActor`, `#625`), `HITL` approval gate (`/v1/mcp/approvals`) + LAAS-CNRS `SymbolicKnowledgeGraph` (`#626`), and UMA-aware L0/L1/L2 `TieredKVHierarchyCore` + `AdaptiveHeterogeneousPlanner` (`#627`).


## Sandboxed Container Services (`containers:` / `apple/container`)

Compose `version: 2` supports declarative `containers:` services referencing `cr.hf.co/...` images (with `apple/container` auto-detected first on macOS 27, falling back to `docker` then `podman`):

```yaml
containers:
  sandbox:
    image: cr.hf.co/org/eval-sandbox@sha256:0123...
    command: ["sh", "-c", "pytest"]
    memory_gb: 2
    cpus: 2
    network: none
    runtime: auto
    environment:
      PYTEST_DISABLE_PLUGIN_AUTOLOAD: "1"
    read_only_mounts:
      - ./dataset:/workspace/dataset
```

Container memory limits are clamped alongside `MemoryEvaluator.memoryBudget` so Linux micro-VMs cannot push MLX beyond Metal's wired working set, and containers default to `network: none` with cancellation-shielded teardown.

## Schema `version: 3` Step Graphs (`#898`)

Compose `version: 3` (a superset of `version: 2`) adds `graphs:` alongside `pipeline:`/`pipelines:`. Each graph defines an ordered list of typed `steps`, an optional `budget`, optional `profiles`, and an `output` step ID:

```yaml
version: 3
name: research-desk
models:
  chat: { source: mlx-community/gemma-4-12B-it-qat-4bit }
  jev:  { source: "cloud:openrouter/~typesafe/jev-latest", api_key_env: OPENROUTER_API_KEY }
graphs:
  default:
    budget: { max_model_calls: 8, max_tokens: 6000, max_seconds: 120, usd_max: 0.05 }
    steps:
      - { id: read,   type: perceive, in: { files: $input.attachments }, out: text }
      - { id: route,  type: decide, cascade: [jev, chat], escalate_below: 0.6, in: { state: $input.text } }
      - { id: facts,  type: memory, store: semantic_cache, operation: lookup, in: { query: $input.text }, out: text }
      - { id: ocr2,   type: tool, tool: basalt_ocr, needs: [read], out: json, timeout: 30s, retry: { max: 1 }, on_error: skip }
      - { id: ok,     type: approve, needs: [route], when: { decide: { kind: code } }, timeout: 5m }
      - { id: answer, type: model, model: chat, needs: [read, route, facts],
          in: { prompt: "{{read}}\n{{facts}}\n{{$input.text}}" }, out: text, max_tokens: 512, temperature: 0.2 }
    output: answer
```

- **Step fields:** `id`, `type` (`perceive`, `decide`, `model`, `tool`, `memory`, `approve`, `graph`), `needs` (earlier step IDs only), `when`, `in` (`$input.*` and `{{step}}` templates), `out` (`text`, `json`, `decision`, `approval`), `timeout`, `retry` (`max`), and `on_error` (`fail`, `skip`, or a later fallback step ID).
- **Per-type options:** `perceive` (`documents`, `audio`); `decide` (`cascade`, `escalate_below`, `abstain_below`, `min_margin`, `epistemic`); `model` (`model`, `adapter`, `routes`, `max_tokens`, `temperature`, `enable_thinking`); `tool` (in-process MCP tool `tool`); `memory` (`store`: `semantic_cache` or `harness_library`, `operation`: `lookup` or `store`); `graph` (another graph in the same file, depth `<= 4`).
- **Lift v2 pipelines:** `basalt compose config --lift -f <file>` prints a `version: 1` or `version: 2` pipeline as the equivalent `version: 3` graph YAML.

For a direct `type: model` step, set `enable_thinking: false` to request an answer without a separate reasoning phase. Use `true` to request reasoning on a model that supports it. Omit the field to inherit the model default. Steps with `in.task` or `in.questions` and other step types reject this setting.

The 16 GB and 24 GB Nemotron presets set `enable_thinking: false` on the Nano reply step. Reasoning can otherwise consume a short `max_tokens` budget before the first visible answer. A direct step that returns only whitespace or empty text fails and retains its token usage. If `on_error` points to a fallback step, the graph returns the fallback output when it succeeds.

### Split-Plane Research Vault & Run Attestation (`version: 2`)

Top-level `vault:` and `attestation:` isolate held-out splits from agent workspaces and verify contamination bounds at load time:

- **`vault`:** `root`, `workspace_root`, `max_val_queries`, `train_split`, `val_split`, `test_split`, `max_contamination_pct`.
- **`attestation`:** `enabled`, `manifest_path`, `require_clean_contamination`, `verify_on_load`.

### Pilot-Wave Training Schedule (`version: 3`)

Top-level `pilot_wave:` configures $\mu\text{P}$ scaling, warmup-stable-decay trunk branching, and rolling weight averaging:

- **`pilot_wave`:** `enabled`, `base`, `trunk_dir`, `seed`, `max_seq_len`, `batch_size`, plus nested `mup`, `wsd`, and `lawa`.
- **`mup`:** `enabled`, `base_width`, `width`, `base_learning_rate`, `weight_decay`, `muon_momentum`, `ns_steps`, `scale_logits_by_width`.
- **`wsd`:** `warmup_steps`, `stable_steps`, `decay_steps`, `decay_kind` (`cosine`, `linear`, `1-sqrt`), `min_lr_ratio`, `trunk_checkpoint_steps`, `trunk_every`, and `branches` entries (`name`, `from_step`, `decay_steps`, `decay_kind`, `min_lr_ratio`, `seed`, `data_tag`).
- **`lawa`:** `enabled`, `window_size`, `sample_interval`, `start_step`, `precision` (`float32`, `float64`).

### Cutscene Graph Video Pipeline (`version: "2.3"` / `version: 3`, `#1805`)

Top-level `cutscene_graph:` configures the 5-stage deterministic state-transition video scene pipeline:

- **`cutscene_graph`:** `states`, `chaotic_states`, `stage1_master`, `stage2_overlay_inpaint`, `stage3_keyframes`, `stage4_segments`, `stage5_mastering`.
- **`stage1_master`:** `model`, `width`, `height`, `steps`, `seed`.
- **`stage2_overlay_inpaint`:** `inpaint_model`, `blend`, `warp`, `denoise`.
- **`stage3_keyframes`:** `model`, `reference_mode`, `lock_camera_and_mask`.
- **`stage4_segments`:** `model`, `lora`, `steps`, `width`, `height`, `frames`, `target_fps`, `modes` (`loop`, `transition`, `chaotic_mode`), `vae`, `interpolate` (`factor`, `ensemble`), `quality_gate` (`metric`, `min_mae`, `max_mae`, `max_retries`, `seed_stride`).
- **`stage5_mastering`:** `upscaler`, `tile_grid`, `downscale`, `temporal_denoise`, `film_grain`, `codec`, `b_frames`, `gop_size`, `lossless_concat`, `manifest`.

### Monograph 10 Governance, Steering, Surgery & Agent Quantization (`version: "2.4"` / `version: 3`, `#1829`)

Compose `version: "2.4"` (and `version: 3`) adds seven optional top-level sections implementing all 35 methods of Monograph 10 (`docs/monograph/rsi-steering-abliteration-quant.ru.md`):

- **`self_evolution`:** `strategy` (`selfwrite`, `sia`, `dgm`, `metaskill_evolve`, `r2_flow`), `max_weight_delta_norm`, `alternating_harness_weight_ratio`, `archive_max_lineages`, `visit_cooling_exponent`, `canonicalize_skill_dag`, `max_rounds`.
- **`operational_guard`:** `mode` (`fleet_rsi`, `mass`, `agent0`, `rrsi`, `dream_rsd`), `predecessor_prefix_gate`, `noise_band_sigma`, `max_feedback_budget`, `regularization_weight`, `external_vault_required`, `max_concurrent_leases`.
- **`structural_audit`:** `min_holdout_lift`, `max_coupled_multiplier`, `max_pathology_index`, `forensic_z_sum_threshold`, `max_anti_steerability_rate`, `max_norm_rescaling_factor`, `parent_checkpoint_sha256`.
- **`rsi_bench`:** `protocol_kind` (`rsibench`, `rsibench_data`, `mera_multi`, `rubench_v2`, `clinical_jury`), `isolated_holdout_digest`, `commit_freshness_cutoff_iso`, `watermark_check_enabled`, `min_independent_restarts`, `require_equal_budget_comparison`, `min_audit_coverage`.
- **`latent_steering`:** `method` (`sae_steering`, `ssae`, `inn_steer`, `rofb`, `babel_opium`), `target_layers`, `strength`, `target_sparsity_k`, `feedback_gain`, `languages`, `opium_sanitization`.
- **`weight_surgery`:** `method` (`mpoa`, `ara`, `sparbliteration`, `cra`, `cleave`, `wssp`, `amra`), `rank`, `preserve_row_norm`, `sparse_column_fraction`, `protected_subspace_rank`, `require_psychometric_audit`, `amra_alias_hardening`.
- **`agent_quantization`:** `recipe` (`steer_distill`, `scaleq_158`, `router_hessian_moe`, `midmax_mxfp4_opqspec`, `anchor_kv`), `target_bits_per_param`, `use_midmax_block_hadamard`, `opqspec_drafter_bits`, `anchor_kv_penalty`, `require_post_surgery_safety_audit`.
