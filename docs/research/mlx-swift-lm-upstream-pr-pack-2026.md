# `mlx-swift-lm` Upstream PR Execution Blueprint (Wave I7, #275)

## 1. Baseline, Delta, and Convergence Targets

- **Basalt pin (`Package.swift:30-31`)**:
  - `ml-explore/mlx-swift`: `from: "0.33.0"` (upstream semver).
  - `goodmai/mlx-swift-lm`: `revision: "9beed38ca9d5f34bff3e5714045c960c405888d9"`.
- **Fork span**: `1830ae4..9beed38` (69 commits in `.build/checkouts/mlx-swift-lm` beyond upstream `1830ae4f`, modifying 92 files / 65 under `Libraries/`).
- **Already landed on `ml-explore/mlx-swift-lm` `main` (`191bdfa7`)**:
  - `LFM3Model` / `LFM3Configuration` (`39b6035` -> `Libraries/MLXLLM/Models/LFM3.swift`) and `LFM3VL` (`30f313c` -> `Libraries/MLXVLM/Models/LFM3VL.swift`).
  - `InklingStreamAdapter` & `.inkling` `ToolCallFormat` (`70d0190`).
  - `ConvolutionStatesCache` & `restoreSpeculativeCheckpoint` (`784bf58`).
  - `KVCachePlan.beginRound` / `roundIsOpen` (`ab32ebc` methods landed; visibility stayed `package` upstream).
  - `DoRA` `globalScale` (`9beed38` partial), `NemotronH` `layers_block_type` (`2fe7876` partial), `Qwen35MTP.maximumBlockSize` (`57d25a7`/`8a8e2ab` partial).
- **Already absorbed inside `Sources/BasaltInference/ForkConvergence/`**:
  - `BasaltChunkedPrefill.swift`: absorbs `LLMModel.prefillAllButTail`.
  - `BasaltSigmoidBiasRouter.swift`: absorbs `sigmoidBiasRouterTopK`.
  - `BasaltModelContextAttachments.swift`: consolidates 3 `ModelContext.userInfo` keys (`basalt.mtpDrafter`, `basalt.batch`, `basalt.ringSession`) into `BasaltModelContextAttachments` / `BasaltModelContextSeam` / `BasaltRuntimeContext`.
  - `BasaltEvalAndTraceSeam.swift` (Wave I7): centralizes `BasaltEvaluationSeam` (`ModelContainer.performEvaluating`, `performSending`, `LanguageModel.evaluating`, `SelfSerializingTokenIterator`), `BasaltUntracedModuleMarker` / `BasaltCompiledTraceSeam` (`UntracedModule`, `invalidateCompiledTraces`), and `BasaltPrefillCompatibility` (`PrefillParameters.lastRowLogitsOnly`, `UserInput.Processing.maxSoftTokens`, `RerankExecutionOptions.beforeMicroBatch`).
- **Live readiness snapshot (`swift scripts/check_fork_delta.swift --pr-readiness`)**:
  - `2,280` source files scanned; `0` absorbed regressions; `31` active blocker rules mapped with `0` unmapped rules (`583` active hits across **8 ready** and **5 blocked** PR buckets).

---

## 2. Ready-to-Submit Minimal Upstream PRs (PR-1 through PR-8)

### PR-1: `CompiledTrace: fall back to eager execution when a module tree contains UntracedModule`
- **Bucket / Status**: `untraced-module` (`READY`, staged on `origin/upstream/untraced-module` `db30e57`, derived from `8b13d83`).
- **Basalt Footprint**: 7 files, 9 hits (`UntracedModule`); 6 non-shim files (`DiskEmbedding.swift`, `Edge0PackReader.swift`, `MACaQStreamedSwitchLinear.swift`, `Qwen4ExpModel+CompiledDecode.swift`, `ResidentExpertRouting.swift`, `StreamedSwitchLinear.swift`) + `BasaltEvalAndTraceSeam.swift` (`BasaltUntracedModuleMarker`).
- **Upstream Target Files**:
  - `Libraries/MLXLMCommon/CompiledTrace.swift` (+12 lines)
- **Public Signature Needed**:
  ```swift
  public protocol UntracedModule: AnyObject {}
  ```
- **Zero-Overlap Rationale**: Touches only `CompiledTrace.swift`, where no other PR edits `CompiledTrace`.

### PR-2: `Rerankers: add beforeMicroBatch cooperative yield hook`
- **Bucket / Status**: `rerank-microbatch-yield` (`READY`, staged on `origin/upstream/rerank-microbatch-yield` `1363055`, `e3e228b`, derived from `d74ffe0`, `c71bae1`).
- **Basalt Footprint**: 2 files, 7 hits (`beforeMicroBatch`): `EmbeddingService.swift` + `BasaltEvalAndTraceSeam.swift`.
- **Upstream Target Files**:
  - `Libraries/MLXLMCommon/Reranker.swift`
  - `Libraries/MLXEmbedders/Reranker.swift`
  - `Tests/MLXLMTests/RerankerTests.swift`
- **Public Signatures Needed**:
  ```swift
  public struct RerankExecutionOptions: Sendable {
      public var beforeMicroBatch: (@Sendable () async -> Bool)?
      public init(
          maxBatchSize: Int = 16,
          maxBatchTokens: Int = 8_192,
          prefillStepSize: Int = 512,
          truncation: RerankTruncationPolicy = .truncate,
          beforeMicroBatch: (@Sendable () async -> Bool)? = nil
      )
  }
  ```
- **Zero-Overlap Rationale**: Isolated to the two `Reranker.swift` files; no overlap with any other PR.

### PR-3: `Make the staged KV cache round API public`
- **Bucket / Status**: `kv-public-rounds` (`READY`, staged on `origin/upstream/public-kv-rounds` `230318b`, derived from `ab32ebc`).
- **Basalt Footprint**: 1 file, 4 hits (`KVCacheStorage`: 3, `KVCacheRound`: 1) in `Sources/BasaltInference/PromptLookupTokenIterator.swift` (or 0 non-shim hits once wrapped behind `BasaltCacheRound*` in Wave I6).
- **Upstream Target Files**:
  - `Libraries/MLXLMCommon/KVCachePlan.swift`
  - `Libraries/MLXLMCommon/KVCacheRound.swift`
- **Public Signatures Needed**:
  - `public final class KVCacheStorage` (`public var cache: [KVCache]`, `public var roundIsOpen: Bool`, `public private(set) var processedTokenCount: Int`, `public convenience init(_ cache: [KVCache])`, `public func commitProcessedTokens(_ count: Int)`, `public func beginRound(maximumPositions: Int) -> KVCacheRound?`, `public func commit(_ round: KVCacheRound, retaining: Int) -> KVCacheRoundCommit`, `public func rollback(_ round: KVCacheRound) -> KVCacheRoundCommit`, `public func rewindLastRound(_ count: Int) -> Int`)
  - `public final class KVCacheRound` (`public let caches: [KVCache]`, `public let maximumPositions: Int`)
  - `public struct KVCacheRoundCommit` (`public let committedPositions: Int`, `public let discardedPositions: Int`, `public let emittedLengths: [Int]`)
- **Zero-Overlap Rationale**: Pure `package` -> `public` promotion on `KVCachePlan.swift` and `KVCacheRound.swift` (methods already landed in upstream `main`).

### PR-4: `Gemma 4: KVCacheAttentionProtocol.requiresAttentionThroughCache`
- **Bucket / Status**: `kv-attention-through-cache` (`READY`, fork commit `aeaa1ec`).
- **Basalt Footprint**: 15 files, 25 hits (`requiresAttentionThroughCache`) across custom KV caches (`SageMXKVCache`, `DualBlockKVCache`, `HeadSplitKVCache`, `AffineTensorOpsKVCache`, `BatchPagedKVCache`, `FusedPrefillD512KVCache`, `GaugeRoPEKVCache`, `Tucker3DGaugeRoPEKVCache`, `KEqVRowKVCache`, `KVarNKVCache`, `QuantizedKEqVRowKVCache`, `ShardedKVCache`, `QuestKVCache`, `ZonedKVCache`, `BatchedDecoder`).
- **Upstream Target Files**:
  - `Libraries/MLXLMCommon/KVCache.swift`
  - `Libraries/MLXLLM/Models/Gemma4Text.swift`
  - `Libraries/MLXVLM/Models/Gemma4.swift`
- **Public Signature Needed**:
  ```swift
  extension KVCacheAttentionProtocol {
      var requiresAttentionThroughCache: Bool { get }
  }
  extension KVCacheAttentionProtocol {
      public var requiresAttentionThroughCache: Bool { false }
  }
  ```
- **Zero-Overlap Rationale**: Only touches `requiresAttentionThroughCache` on `KVCacheAttentionProtocol` and the attention dispatch branch in `Gemma4Text.swift` / `MLXVLM/Models/Gemma4.swift` (disjoint hunks from PR-6's `callAsFunction(..., logitsToKeep:)` and PR-7's `Gemma4Processor`).

### PR-5: `Evaluate & ModelContainer: LanguageModel.evaluating, performSending & performEvaluating`
- **Bucket / Status**: `eval-serialization` (`READY`, fork commits `7ee4f7a`, `0ff3e17`, `041b5fa`, `15c3a4a`, `a64106b`).
- **Basalt Footprint**: 41 files, 79 hits (`performEvaluating`: 61 across 36 files, `performSending`: 2 in 1 file, `SelfSerializingTokenIterator`: 4 in 3 files, `languageModelEvaluating`: 12 in 4 files), including `BasaltEvalAndTraceSeam.swift`.
- **Upstream Target Files**:
  - `Libraries/MLXLMCommon/Evaluate.swift`
  - `Libraries/MLXLMCommon/ModelContainer.swift`
  - `Tests/MLXLMTests/ModelContainerPerformSendingTests.swift`
- **Public Signatures Needed**:
  ```swift
  extension LanguageModel {
      public func evaluating<R>(_ body: () throws -> R) rethrows -> R
  }
  public protocol SelfSerializingTokenIterator: TokenIteratorProtocol {}
  extension TokenIteratorProtocol {
      var evaluatedModel: (any LanguageModel)? { get }
  }
  extension ModelContainer {
      nonisolated(nonsending) public func performSending<V, R>(
          nonSendable values: consuming V, _ action: @Sendable (ModelContext, V) async throws -> R
      ) async rethrows -> sending R

      nonisolated(nonsending) public func performEvaluating<V, R>(
          nonSendable values: consuming V, _ action: @Sendable (ModelContext, V) throws -> R
      ) async rethrows -> sending R
  }
  ```
- **Zero-Overlap Rationale**: Omit the single `withForwardProbe(context.probe)` wrapper inside `performEvaluating` when submitting ahead of PR-10 (or keep it in `BasaltEvaluationSeam` / PR-10). `Evaluate.swift` changes only `TokenIteratorProtocol`, `ModelEvaluationLock`, `SelfSerializingTokenIterator`, and `generateLoopTask`.

### PR-6: `Gemma 4: PrefillParameters.lastRowLogitsOnly shared-layer pruning`
- **Bucket / Status**: `prefill-last-row-logits` (`READY`, fork commit `ecdfcb0`).
- **Basalt Footprint**: 6 files, 11 hits (`lastRowLogitsOnly` in `GenerationLaunch.swift`, `HybridPrefixSnapshot.swift`, `Qwen4ExpModel.swift`, `Qwen4MoeVision.swift`, `Raon1MiniModel.swift`, `BasaltEvalAndTraceSeam.swift`).
- **Upstream Target Files**:
  - `Libraries/MLXLMCommon/PrefillParameters.swift`
  - `Libraries/MLXLMCommon/Models/Gemma4.swift` (`Gemma4SharedLayerRows`)
  - `Libraries/MLXLLM/LLMModel.swift` (`prefillAllButTail`)
  - `Libraries/MLXLLM/Models/Gemma4Text.swift`
  - `Libraries/MLXVLM/Models/Gemma4.swift`
  - `Tests/MLXLMTests/Gemma4SharedLayerPruneTests.swift`, `Tests/MLXLMTests/Gemma4VLMSharedLayerPruneTests.swift`
- **Public Signatures Needed**:
  ```swift
  extension PrefillParameters {
      public var lastRowLogitsOnly = false
  }
  // On Gemma4TextModel (MLXLLM) and Gemma4 / Gemma4Unified language model call sites:
  public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?, logitsToKeep: Int?) -> MLXArray
  ```
- **Zero-Overlap Rationale**: Drop the `&& probe == nil` guard in `Gemma4Text.swift` / `Gemma4.swift` if PR-10 (`ForwardProbe`) is not yet upstream; PR-4 touches only attention's `requiresAttentionThroughCache` branch and PR-7 touches only `Gemma4Processor`.

### PR-7: `UserInput.Processing.maxSoftTokens per-call VLM soft-token budget`
- **Bucket / Status**: `vlm-max-soft-tokens` (`READY`, fork commit `8a3e1cb`).
- **Basalt Footprint**: 2 files, 9 hits (`MLXInferenceEngine+Tools.swift` + `BasaltEvalAndTraceSeam.swift`).
- **Upstream Target Files**:
  - `Libraries/MLXLMCommon/UserInput.swift`
  - `Libraries/MLXVLM/Models/Gemma4.swift` (processor preparation only)
- **Public Signature Needed**:
  ```swift
  extension UserInput.Processing {
      public var maxSoftTokens: Int?
      public init(
          resize: CGSize? = nil,
          video: VideoProcessing = VideoProcessing(),
          audio: AudioProcessing = AudioProcessing(),
          minPixels: Int? = nil,
          maxPixels: Int? = nil,
          maxSoftTokens: Int? = nil
      )
  }
  ```
- **Zero-Overlap Rationale**: Disjoint from PR-4 and PR-6 inside `MLXVLM/Models/Gemma4.swift` (processor section vs attention/prefill section).

### PR-8: `Quantization & Load: NVFP4 globalScale, sparse quant update & BaseConfiguration.ignoredKeys`
- **Bucket / Status**: `nvfp4-quant-and-config` (`READY`, fork commits `3e1c64b`, `08e84c0`, `8e76c2f`, `7950b43`).
- **Basalt Footprint**: 6 files, 8 hits (`QuantizedSwitchLinearGlobalScale`: 5 across `DynamicGraphKernelBinder.swift`, `QuantizedProjectionCodec.swift`, `FlintModel.swift`, `GroupLatentCalibration.swift`, `PerLayerQuantization+PrefixResolution.swift`; `perLayerIgnoredKeys`: 3 across `ModelDeepCheck.swift`, `PerLayerQuantization+PrefixResolution.swift`).
- **Upstream Target Files**:
  - `Libraries/MLXLMCommon/BaseConfiguration.swift`
  - `Libraries/MLXLMCommon/Load.swift` (`applyQuantizedModules`, pre-quantized skip, `ignoredKeys` error context)
  - `Libraries/MLXLMCommon/SwitchLayers.swift` (`QuantizedSwitchLinear.globalScale`)
  - `Libraries/MLXLMCommon/ModelFactory.swift` (`dataCorrupted` debugDescription propagation, `3e1c64b`)
  - `Tests/MLXLMTests/BaseConfigurationTests.swift`, `PrequantizedLoadTests.swift`, `SparseQuantizedUpdateTests.swift`
- **Public Signatures Needed**:
  ```swift
  // BaseConfiguration.Quantization
  public init(groupSize: Int, bits: Int, mode: QuantizationMode = .affine)
  public static func defaultGroupSize(for mode: QuantizationMode) -> Int

  // BaseConfiguration.PerLayerQuantization
  public var ignoredKeys: [String] = []
  public init(
      quantization: BaseConfiguration.Quantization? = nil,
      perLayerQuantization: [String: BaseConfiguration.QuantizationOption],
      ignoredKeys: [String] = []
  )

  // QuantizedSwitchLinear
  @ParameterInfo(key: "global_scale") public var globalScale: MLXArray?
  public init(
      _ other: SwitchLinear, groupSize: Int = 64, bits: Int = 4,
      mode: QuantizationMode = .affine, globalScale: MLXArray? = nil
  )
  public init(
      weight: MLXArray, scales: MLXArray, biases: MLXArray? = nil, bias: MLXArray? = nil,
      inputDims: Int, outputDims: Int, numExperts: Int,
      groupSize: Int = 64, bits: Int = 4, mode: QuantizationMode = .affine,
      globalScale: MLXArray? = nil
  )
  ```
- **Zero-Overlap Rationale**: All four commits form a single coherent NVFP4 / sparse-quant loader fix with no overlap against PR-1..PR-7.

---

## 3. Blocked / Reconciliation / Unpin-Time Buckets (PR-9 through PR-13)

| PR Bucket | Status & Action | Fork Commits | Upstream Target Files | Basalt Footprint | Unblock Strategy |
|---|---|---|---|---|---|
| **PR-9: `ModelContext` seams** (`model-context-seams`) | `BLOCKED` (`upstream_or_absorb`) | `ee0cd47`, `7a7b682` | `Libraries/MLXLMCommon/ModelFactory.swift` | 6 files, 19 hits (`BasaltModelContextSeam`: 11, `modelContextProbe`: 8) | Either submit `ModelContext.userInfo: [String: Any] = [:]` alone (without `probe`) or move per-model attachments into a Basalt-owned `BasaltRuntimeContext` actor wrapper around `ModelContainer`. |
| **PR-10: `ForwardProbe` hooks** (`forward-probe`) | `BLOCKED` (`upstream_or_narrow`) | `7a7b682`, `e231c90`, `fd58f55`, `3021659` | `ForwardProbe.swift`, `ModelContainer.swift`, `ModelFactory.swift`, 7 LLM models, 5 VLM models | 78 files, 252 hits (`ForwardProbe`: 238, `withForwardProbe`: 13, `currentForwardProbe`: 1) | Largest upstream surface (15 upstream files). Decide between upstreaming `ForwardProbe` as an opt-in zero-cost hook vs restricting layer probing to Basalt-owned model definitions. |
| **PR-11: MTP speculative API** (`mtp-speculative-reconciliation`) | `BLOCKED` (`upstream_reconcile`) | `0a4c6dc`, `d3cd614`, `42737a5`, `7f13cf0`, `57d25a7`, `8a8e2ab`, `0765288`, `97ec635` | `MTPDrafterModel.swift`, `MTPSpeculativeTokenIterator.swift`, `MTPDraftDepthPolicy.swift`, `Qwen35MTP.swift` (LLM/VLM), `Qwen35.swift`, `Gemma4Assistant.swift`, `Evaluate.swift`, `KVCache.swift` | 16 files, 115 hits (`MTPDrafterModel`, `MTPDraftInput`, `MTPPrefillInput`, `MTPCommitInput`, `draftWidthCost`, `maximumBlockSize`, `useDraftHead`, `maximumNativeTargetCacheRewind`) | Reconcile fork's `MTPDraftInput`/`MTPPrefillInput`/`MTPCommitInput` value structs, `draftWidthCost`, `useDraftHead`, and `maximumNativeTargetCacheRewind` with upstream `main` `#899`. |
| **PR-12: Shared MLA helpers** (`mla-shared-helpers`) | `BLOCKED` (`absorb_at_unpin`) | `b57749d`, `adfc75c`, `27668f5` | `MultiLatentAttention.swift`, `DeepseekV3.swift`, `DeepseekV1.swift` | 8 files, 38 hits (`MLAConfig`: 12, `MLAProjections`: 7, `MultiLinear`: 7, `latentKVCache`: 12) | Absorbed via `BasaltMLA*` shims or relocated into `Sources/BasaltInference/` at unpin time (cannot define identical public `MLAConfig`/`MultiLinear` symbols while pinned to fork `MLXLMCommon`). |
| **PR-13: `LFM3Audio` & `LFM3Omni`** (`lfm3-audio-omni`) | `BLOCKED` (`upstream_or_absorb`) | `9a4a62e`, `ddedcf3` | `LFM3Audio.swift`, `LFM3VL.swift`, `VLMModelFactory.swift`, `VLMProcessorLoadingRegistry.swift` | 1 file, 7 hits (`AudioPromptLayout.swift`) | Submit standalone upstream `LFM3Audio` VLM PR or absorb `LFM3Audio`/`LFM3Omni` (along with `HYV3` and `DeepseekV1`, which have 0 `Sources/` symbol hits) into `BasaltInference/Models/` at unpin time. |

---

## 4. Merge Order & Shared-File Coordination

1. **Zero-conflict batch (submit in parallel)**: PR-1 (`CompiledTrace.swift`), PR-2 (`Reranker.swift`), PR-3 (`KVCachePlan.swift` + `KVCacheRound.swift`), PR-5 (`Evaluate.swift` + `ModelContainer.swift`, omitting `withForwardProbe`), PR-7 (`UserInput.swift` + `Gemma4Processor` in `MLXVLM/Models/Gemma4.swift`), PR-8 (`BaseConfiguration.swift` + `Load.swift` + `SwitchLayers.swift`).
2. **Gemma 4 ordering**: Land PR-4 (`requiresAttentionThroughCache`) and PR-6 (`lastRowLogitsOnly`) sequentially on `Gemma4Text.swift` and `MLXVLM/Models/Gemma4.swift` (disjoint hunks: attention dispatch vs `callAsFunction(..., logitsToKeep:)`).
3. **Decision gate for PR-9 / PR-10 / PR-11**: Upstream `ForwardProbe` (PR-10 -> PR-9 `ModelContext.probe`) or narrow probes to Basalt-owned models; reconcile `MTPDrafterModel` against upstream `#899` (PR-11).
4. **Unpin-time absorption**: Move `MultiLatentAttention` helpers (or keep `BasaltMLA*` shims), `HYV3`, `DeepseekV1`, and `LFM3Audio` (if not upstreamed) into `Sources/BasaltInference/` in the same commit that flips `Package.swift`.

---

## 5. CI Flip Gate

Once upstream `ml-explore/mlx-swift-lm` cuts a release containing the required PRs (and unmerged fork-only models/helpers are absorbed into `BasaltInference`):

1. Update `Package.swift` from:
   ```swift
   .package(url: "https://github.com/goodmai/mlx-swift-lm",      revision: "9beed38ca9d5f34bff3e5714045c960c405888d9"),
   ```
   to:
   ```swift
   .package(url: "https://github.com/ml-explore/mlx-swift-lm",    from: "<next-release>"),
   ```
2. Enforce both deterministic zero-network CI gates:
   ```bash
   swift scripts/check_fork_delta.swift --require-upstream-package
   swift scripts/check_fork_delta.swift --pr-readiness --require-upstream-package
   swift scripts/check_fork_delta_test.swift
   ```
   Both `--require-upstream-package` commands exit `0` only when `Package.swift` uses the upstream `ml-explore` semver pin, zero absorbed regressions exist in `Sources/`, and zero blocker rules are unmapped.
