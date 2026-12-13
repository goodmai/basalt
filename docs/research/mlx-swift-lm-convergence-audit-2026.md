# `mlx-swift-lm` Fork Convergence Audit (Wave H6, #102 & #275)

## Executive Summary

- **Current `Package.swift` pins**:
  - `ml-explore/mlx-swift`: `from: "0.33.0"` (already on upstream semver).
  - `goodmai/mlx-swift-lm`: `revision: "9beed38ca9d5f34bff3e5714045c960c405888d9"` (`Package.swift:31`).
- **Checkout delta (`goodmai/mlx-swift-lm`)**: relative to upstream `ml-explore/mlx-swift-lm` commit `1830ae4f` (5 commits ahead of tag `3.32.3`), `9beed38` carries **69 fork commits** (`0a4c6dc` .. `9beed38`) modifying **92 files** (`+11,463 / -1,014` lines), including **65 files** under `Libraries/`.
- **Upstream movement**: `ml-explore/mlx-swift-lm` released `3.33.0` (`2026-11-17`) and `main` (`191bdfa7`, `2026-12-11`) has already landed several major fork models and primitives (`LFM3`, `LFM3VL`, `InklingStreamAdapter`, `ConvolutionStatesCache`, `KVCachePlan.beginRound`/`roundIsOpen`, `DoRA` `globalScale`, `NemotronH` `layers_block_type`, `Qwen35MTP.maximumBlockSize`).
- **Wave H6 reductions in `BasaltInference`**:
  1. Absorbed `LLMModel.prefillAllButTail` into `Sources/BasaltInference/ForkConvergence/BasaltChunkedPrefill.swift` and migrated `GigaChat35OmniModel.swift:431`.
  2. Absorbed `sigmoidBiasRouterTopK` into `Sources/BasaltInference/ForkConvergence/BasaltSigmoidBiasRouter.swift` and migrated `DynamicGraphKernelBinder.swift:190`.
  3. Consolidated `ModelContext.{mtpDrafter, batch, ringSession}` out of `MLXInferenceEngine+Loading.swift` into `Sources/BasaltInference/ForkConvergence/BasaltModelContextAttachments.swift` (`BasaltModelContextAttachments`, `BasaltModelContextSeam`, `BasaltRuntimeContext`), reducing 3 raw `userInfo` string keys to 1 typed seam.
  4. Added deterministic zero-network guardrail `scripts/check_fork_delta.swift` (`--json`, `--require-upstream-package`, `--self-test`) and `scripts/check_fork_delta_test.swift`.

---

## 1. Classification of `goodmai/mlx-swift-lm` (`1830ae4..9beed38`)

### 1A. Already Upstream on `ml-explore/mlx-swift-lm` `main` (`191bdfa7`)

| Fork Commit(s) | Fork File(s) | Upstream Status | Basalt `Sources/` Touchpoints |
|---|---|---|---|
| `39b6035` | `Libraries/MLXLLM/Models/LFM3.swift` | Upstream in `main` | `ModelCapabilities.swift` (1 file, 2 hits: `LFM3Model`, `LFM3Configuration`) |
| `30f313c` | `Libraries/MLXVLM/Models/LFM3VL.swift` | Upstream in `main` | 0 direct symbol refs (`vlmModelTypes` string only) |
| `70d0190` | `Libraries/MLXLMCommon/Tool/Parsers/InklingStreamAdapter.swift`, `ToolCallFormat.swift` | Upstream in `main` | `ModelDatabase.swift`, `MLXInferenceEngine+Launch.swift`, `Inkling2Model.swift` (`.inkling`) |
| `784bf58` | `Libraries/MLXLMCommon/KVCache.swift` (`ConvolutionStatesCache`, `restoreSpeculativeCheckpoint`) | Upstream in `main` | `Inkling2LoopExit.swift`, `Inkling2Model.swift`, `Inkling2Primitives.swift`, `RecurrentStateInspector.swift` (4 files, 6 hits) |
| `ab32ebc` | `Libraries/MLXLMCommon/KVCachePlan.swift` (`beginRound`, `roundIsOpen`) | Methods upstream; `KVCacheStorage` & `KVCacheRound` are `package` upstream | `PromptLookupTokenIterator.swift` (needs `public` or Basalt wrapper) |
| `9beed38` | `Libraries/MLXLMCommon/Adapters/LoRA/DoRA+Layers.swift` (`globalScale`) | `globalScale` upstream (`adaptedRowNorm` still fork-only) | Internal adapter behavior |
| `2fe7876` | `Libraries/MLXLLM/Models/NemotronH.swift` (`layers_block_type`) | `layers_block_type` upstream (`inputEmbeddings`/`embedTokens` still fork-only) | Runtime loading |
| `57d25a7`, `8a8e2ab` | `Libraries/MLXLLM/Models/Qwen35MTP.swift` (`maximumBlockSize`) | `maximumBlockSize` upstream (`useDraftHead` still fork-only) | `MTPSidecar.swift` |

### 1B. Absorbed into `Sources/BasaltInference/ForkConvergence/` (Zero Regressions Allowed)

| Fork Symbol | Fork Origin | Basalt Absorption | Migrated Caller(s) |
|---|---|---|---|
| `LLMModel.prefillAllButTail` | `Libraries/MLXLLM/LLMModel.swift` | `BasaltChunkedPrefill.prefillAllButTail` | `Sources/BasaltInference/Models/GigaChat35Omni/GigaChat35OmniModel.swift` |
| `sigmoidBiasRouterTopK` | `Libraries/MLXLMCommon/MoERouterTopK.swift` (`4477b9b`) | `BasaltSigmoidBiasRouter.route` | `Sources/BasaltInference/DynamicGraph/DynamicGraphKernelBinder.swift` |
| `ModelContext.userInfo["basalt.*"]` | `Libraries/MLXLMCommon/ModelFactory.swift` (`ee0cd47`) | `BasaltModelContextAttachments` + `BasaltModelContextSeam` + `BasaltRuntimeContext` | `Sources/BasaltInference/MLXInferenceEngine+Loading.swift` (extension moved) |

`swift scripts/check_fork_delta.swift` enforces **0 regressions** for these absorbed symbols across `Sources/` (2,263 files scanned).

### 1C. Fork-Only Test / Unused Symbols (`0` Direct References in `Sources/`)

- `Tests/MLXLMTests/BasaltContractTests.swift` (`e8d647f`) — fork-only contract tests; delete when dropping the fork.
- `Libraries/MLXLLM/Models/HYV3.swift` (`9c0924e`, `896e52c`, `b85dfa3`) — `0` symbol references in `Sources/`; used in `Tests/BasaltTests/HYV3Tests.swift`, `HyMT3CompletionTests.swift`, `Fixtures/TinyModels.swift`, plus `LLMModelFactory` registration (`"hy_v3"`). Can migrate cleanly into `Sources/BasaltInference/Models/` once the fork dependency is removed (avoiding symbol collision while `MLXLLM` still exports `HYV3Model`).
- `Libraries/MLXLLM/Models/DeepseekV1.swift` (`adfc75c`, `27668f5`) — `0` symbol references in `Sources/`; used in `Tests/BasaltTests/DeepseekV1Tests.swift`, `GigaChat4ModelTests.swift`, `Fixtures/TinyModels.swift`. Same migration path as `HYV3` once unpinned.
- `Libraries/MLXLMCommon/MTPDraftDepthPolicy.swift` (`0765288`, `97ec635`) — `0` references in `Sources/`; tested in `Tests/BasaltTests/InklingDSparkTests.swift`. Upstream `main` landed `#899` (`Choose each MTP round's block from measured cost and acceptance`).
- `Libraries/MLXLMCommon/Models/Gemma4.swift` (`Gemma4SharedLayerRows`), `Libraries/MLXVLM/Models/Gemma4.swift` (`aspectPreservingTargetSize`, `aspectRatioPreservingSize`), `Libraries/MLXLMCommon/RoPEUtils.swift` (`validateGemma4RopeParameters`) — `0` references in `Sources/` (internal to fork `mlx-swift-lm` models; `YarnScaling` is referenced in `Tests/BasaltTests/YarnRoPETests.swift`).

---

## 2. Exact Remaining Upstream Blockers in `Sources/`

Measured by `swift scripts/check_fork_delta.swift --json` across **2,263** Swift files in `Sources/`:

| Blocker Group | Symbol(s) | Files | Hits | Upstream PR / Absorption Path |
|---|---|---|---|---|
| **Concurrency & Eval** | `performEvaluating`, `SelfSerializingTokenIterator`, `LanguageModel.evaluating` | 35 / 2 / 4 | 57 / 3 / 12 | Upstream PR to `MLXLMCommon/Evaluate.swift` & `ModelContainer.swift` (lock must be shared with `MLXLMCommon.TokenIterator`) |
| **ForwardProbe Hooks** | `ForwardProbe`, `withForwardProbe`, `currentForwardProbe` | 78 / 13 / 1 | 238 / 13 / 1 | Upstream PR to `MLXLMCommon/ForwardProbe.swift` + decoder hooks, OR restrict probing to Basalt-owned models |
| **CompiledTrace Fallback** | `UntracedModule` | 6 | 7 | Small upstream PR to `MLXLMCommon/CompiledTrace.swift` |
| **KV Cache & Staged Rounds** | `requiresAttentionThroughCache`, `KVCacheStorage`, `KVCacheRound` | 15 / 1 / 1 | 25 / 3 / 1 | Upstream PR making `KVCacheStorage`/`KVCacheRound` `public` (methods already upstream) + `requiresAttentionThroughCache` on `KVCache` |
| **MTP Speculative API** | `MTPDrafterModel`, `MTPDraftInput`, `MTPPrefillInput`, `MTPCommitInput`, `draftWidthCost`, `maximumBlockSize`, `useDraftHead`, `maximumNativeTargetCacheRewind` | 8 / 7 / 7 / 6 / 4 / 9 / 1 / 2 | 35 / 17 / 8 / 7 / 12 / 26 / 1 / 2 | Reconcile `MTPDrafterModel` value-input structs with upstream `main` (`#899`) |
| **ModelContext Seams** | `BasaltModelContextSeam` (`userInfo`), `ModelContext.probe` | 1 / 6 | 11 / 8 | Upstream 2-field PR (`userInfo`, `probe`) OR wrap `ModelContainer` in Basalt-owned `BasaltRuntimeContext` actor |
| **Prefill / VLM / Rerank Hooks** | `lastRowLogitsOnly`, `maxSoftTokens`, `beforeMicroBatch` | 5 / 1 / 1 | 5 / 1 / 1 | 3 minimal upstream PRs (`PrefillParameters`, `UserInput.Processing`, `RerankExecutionOptions`) |
| **MLA & NVFP4 Quantization** | `MLAConfig`, `MLAProjections`, `MultiLinear`, `latentKVCache`, `QuantizedSwitchLinear(..., globalScale:)`, `BaseConfiguration.PerLayerQuantization.ignoredKeys` | 5 / 3 / 4 / 4 / 5 / 2 | 12 / 7 / 7 / 12 / 5 / 3 | Absorb `MLAConfig`/`MLAProjections`/`MultiLinear` into `BasaltInference` after unpinning; upstream `QuantizedSwitchLinear.globalScale` & `BaseConfiguration` fixes (`#677`, `#897`) |
| **Fork-Only Models (`Sources/`)** | `LFM3Audio`, `LFM3AudioConfiguration`, `LFM3AudioFeatureExtractor`, `LFM3Omni`, `LFM3OmniConfiguration` | 1 (`AudioPromptLayout.swift`) | 7 | Upstream `LFM3Audio.swift` PR or absorb into `BasaltInference/Models/` once unpinned |

---

## 3. Recommended Convergence Order

1. **Absorb remaining Basalt-only helpers** (`MLAConfig` / `MLAProjections` / `MultiLinear`, `HYV3`, `DeepseekV1`, `LFM3Audio` / `LFM3Omni`) into `Sources/BasaltInference/` at unpin time (moving them before unpinning would collide with `MLXLLM` / `MLXVLM` / `MLXLMCommon` exported types).
2. **Upstream the minimal non-model seams** to `ml-explore/mlx-swift-lm` `main`:
   - `ModelContainer.performEvaluating` / `LanguageModel.evaluating` / `SelfSerializingTokenIterator`
   - `CompiledTrace` `UntracedModule`
   - `PrefillParameters.lastRowLogitsOnly`, `UserInput.Processing.maxSoftTokens`, `RerankExecutionOptions.beforeMicroBatch`
   - `KVCache.requiresAttentionThroughCache` + `public` `KVCacheStorage` / `KVCacheRound`
   - `Load.swift` / `SwitchLayers.swift` / `BaseConfiguration.swift` (`#677`, `#897`)
   - `ForwardProbe` (or keep probing behind `BasaltInference` models only)
3. **Flip `Package.swift`** to `.package(url: "https://github.com/ml-explore/mlx-swift-lm", from: "<next-release>")` and enforce `swift scripts/check_fork_delta.swift --require-upstream-package` in CI.
