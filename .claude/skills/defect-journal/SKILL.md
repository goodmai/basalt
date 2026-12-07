---
name: defect-journal
description: Audit/fix defect journal and anti-recurrence protocol for basalt using jj and Swift CLI (`scripts/defect_journal.swift`). Records verified bugs/fixes into gitignored `.basalt/defect-journal.jsonl` (never committed), enforces engineering rules `DJ-1`..`DJ-7` with Swift 6.4 examples, and provides executable checklists for spec review, code/PR review, post-model Gate C checks, and test-method audits. Use when running audits, fixing regressions, reviewing specs or PRs, validating real models, or auditing tests.
---

# Defect Journal & Anti-Recurrence Protocol (`jj` + Swift CLI)

Use this skill during every defect hunt, regression fix, specification review, PR review, real-model Gate C check, and test-method audit.

The skill, `CONTRIBUTING.md` rules, `.gitignore` exclusions, and `scripts/defect_journal.swift` live in git. The recorded journal `.basalt/defect-journal.jsonl` stays **strictly local and gitignored** (never committed or pushed).

---

## 1. Mandatory `jj` Workflow

All audit, fix, and consolidation work MUST run through Jujutsu (`jj`) rather than raw `git checkout` or manual patch files:

1. **Isolate work per domain/round:**
   ```bash
   jj workspace add /Users/alexeiboklag/projects/mlx-audit-rN --name audit-rN -r main@origin
   ```
2. **Remember `jj` leaves `git HEAD` detached at `main@origin` inside workspaces:**
   Always run `swift scripts/defect_journal.swift scan --vcs jj --base main@origin` (and explicit file-based `lizard` / comment scans against the `jj` working copy `@`) rather than assuming `git diff origin/main...HEAD` sees `@`.
3. **Log every real bug before consolidating:**
   Verify `.basalt/defect-journal.jsonl` is gitignored, record the root cause and prevention rule into `.basalt/defect-journal.jsonl`, then consolidate workspace commits via `jj new <sha...>`, resolve seams cleanly, remove worker `.build/` directories before Release builds, flatten with `jj restore` + `jj abandon`, push with `jj bookmark set ... && jj git push --bookmark ...`, and confirm `jj status` shows zero `.basalt/` entries.
4. **Update this skill & checklists after every consolidated audit PR:**
   After merging each consolidated audit/wave PR, distill newly discovered bug classes into `.claude/skills/defect-journal/SKILL.md`, its mirror `.agents/skills/defect-journal/SKILL.md`, `scripts/defect_journal.swift` (checklists, rules, and static detectors), and `CONTRIBUTING.md` before launching the next wave so future agents do not repeat the same mistakes.

---

## 2. Swift Protocol CLI (`scripts/defect_journal.swift`)

Every stage of the engineering lifecycle calls the same executable Swift protocol:

```bash
chmod +x scripts/defect_journal.swift scripts/defect_journal_test.swift

# 1. Verify the local journal is untracked and gitignored (fail closed before logging)
swift scripts/defect_journal.swift verify-gitignore

# 2. Checklists per stage (or `all`; pass `--json` for machine parsing)
swift scripts/defect_journal.swift checklist --stage spec-review
swift scripts/defect_journal.swift checklist --stage code-review
swift scripts/defect_journal.swift checklist --stage post-model
swift scripts/defect_journal.swift checklist --stage test-methods
swift scripts/defect_journal.swift checklist --stage all

# 3. Inspect anti-recurrence rules (`DJ-1`..`DJ-7`)
swift scripts/defect_journal.swift rules
swift scripts/defect_journal.swift rules --id DJ-2 --json

# 4. Static anti-pattern scan over current jj diff (or explicit `--files ...`)
swift scripts/defect_journal.swift scan --vcs jj --base main@origin
swift scripts/defect_journal.swift scan --files Sources/BasaltInference/Adapters/OFTLinear.swift

# 5. Append an observed defect/fix entry to the gitignored local journal
swift scripts/defect_journal.swift record \
  --stage audit \
  --rule DJ-2 \
  --severity p1 \
  --title "Non-affine QuantizedLinear subclasses dropped bias and globalScale" \
  --files "Sources/BasaltInference/Adapters/OFTLinear.swift,Sources/BasaltInference/Adapters/PHMLinear.swift" \
  --problem "Branched if linear.mode == .affine omitted bias/globalScale in else branch for MXFP4" \
  --fix "Replaced branch with unconditional super.init(..., bias: linear.bias, ..., globalScale: linear.globalScale)" \
  --root-cause "Parallel workers copied a template tested only on affine layers without bias" \
  --prevention "Call shared BasisLayerSupport helpers and include biased MXFP4/NVFP4 cases in tests"

# 6. Render journal summary (`markdown` table or `json`)
swift scripts/defect_journal.swift report --format markdown
swift scripts/defect_journal.swift report --stage audit --rule DJ-1 --format json
```

---

## 3. Anti-Recurrence Rules (`DJ-1`..`DJ-7`) with Swift Examples

*(Remember `CONTRIBUTING.md`: production Swift files and Swift scripts contain zero `//`, `///`, or `/* */` comments.)*

### `DJ-1` — Combinatorial Format / Bias / Scale / Source-Precision Matrix
Parallel implementations frequently test only the default happy path (`affine:4:64`, `bias == nil`, `scale == 1.0`, `BF16 -> affine`). Every adapter, quantizer, and converter path must preserve `(mode, bias, globalScale, directGlobalScale, scale != 1.0, precision == .source)`.

**Avoid:**
```swift
if let q = MLX.quantized(weight, groupSize: groupSize, bits: bits, mode: mode) {
    saveRaw(q, globalScale: nil)
}
```
```swift
let exported = sparseValues * scale
```

**Do:**
```swift
let encoded = WeightConverter.encodeQuantizedTarget(
    mergedWeight,
    target: target,
    packed: packed,
    base: base
)
```
```swift
let exported = unscaledSparseDelta
```

### `DJ-2` — Single Shared Helper & Bidirectional Key/Format Resolution
Copy-pasted `if linear.mode == .affine` branches, duplicate `"language_model."` prefix stripping without insertion, and stale `lora?.legacy` converter paths diverge silently across waves. Extract one shared helper and route every caller through it.

**Avoid:**
```swift
if linear.mode == .affine {
    super.init(weight: linear.weight, bias: linear.bias, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: .affine)
} else {
    super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
}
```

**Do:**
```swift
super.init(
    weight: linear.weight,
    bias: linear.bias,
    scales: linear.scales,
    biases: linear.biases,
    groupSize: linear.groupSize,
    bits: linear.bits,
    mode: linear.mode,
    globalScale: linear.globalScale
)
```

### `DJ-3` — MLX-Swift, Foundation & SwiftNIO Runtime Contracts
Compiler checks alone do not catch `@ParameterInfo` mutation traps, zero-row DoRA `NaN`s, `CustomKernel` eval-mode `SIGTRAP`, unresolved Hugging Face snapshot symlinks, or `NIOAsyncWriter` `deinit` crashes.

**Avoid:**
```swift
let layer = StaticW4A8Linear(weight: linear.weight, bias: nil, scales: linear.scales, biases: linear.biases, actScales: actScales, groupSize: linear.groupSize, bits: linear.bits)
layer.bias = linear.bias
```
```swift
let attrs = try FileManager.default.attributesOfItem(atPath: shardURL.path)
```

**Do:**
```swift
let base = QuantizedLinear(
    weight: linear.weight,
    bias: linear.bias,
    scales: linear.scales,
    biases: linear.biases,
    groupSize: linear.groupSize,
    bits: linear.bits,
    mode: linear.mode,
    globalScale: linear.globalScale
)
let layer = StaticW4A8Linear(replacing: base, actScales: actScales)
```
```swift
let resolvedURL = shardURL.resolvingSymlinksInPath()
let attrs = try FileManager.default.attributesOfItem(atPath: resolvedURL.path)
```

Also enforce:
- `stopGradient(sqrt(maximum(normSq, Float(1e-16))))` in DoRA magnitude scaling.
- `root.train(true)` with `defer { root.train(wasTraining) }` around differentiable `CustomKernel` distill/training steps.
- Use `BasaltHTTPServer.http1()` (`SafeHTTP1ChildChannel`) instead of raw NIO async writer channels.
- Forward `InjectedBiasLoader.installIfPresent(in:model:)` across every native loader (`StaticW4A8`, `MACaQ`, `BasisTransform`, `QTIP`, `NF4`, `ExpertStreaming`).

### `DJ-4` — End-to-End Surface Wiring & Conflict Matrices (`#546`)
Never hardcode option defaults in one entrypoint (e.g., `.lora(rank: rank, scale: 20.0)` in distributed training or ignoring `--adapter-scale`/`--basis-seed` on VeRA). Every option must wire cleanly through `CLI -> Compose -> REST -> MCP -> Config -> Engine/Trainer` and test explicit mutual-exclusion errors.

**Avoid:**
```swift
let template = AdapterTemplate.lora(rank: rank, scale: 20.0)
```

**Do:**
```swift
let resolvedScale = try adapter.resolvedLoRAScale(rank: rank)
let req = try distributed.buildRequest(
    modelPath: model,
    corpusTemplate: template,
    adapterScale: resolvedScale
)
try distributed.validateDistributedConflicts(spectral: spectral)
try distributed.validateOptimizerAndLayerConflicts(optimizerOptions: optimizer, layers: layers)
```

### `DJ-5` — Step-0, Multi-Step Accumulation & Floating-Point Numerics
Unit tests running only `step == 1`, `gradAccumSteps == 1`, or large FP32 rewards miss initialization and precision hazards.

**Avoid:**
```swift
let hasEMA = config.emaDecay != nil
let scaleFloor = 1e-12
```

**Do:**
```swift
let hasEMA = config.emaDecay != nil && stepCount > 0
let std = sqrt(max(varianceSum / Double(count), 0.0))
guard std >= Double(floor) else { return zeros }
```

### `DJ-6` — `#300` Concurrency, Cancellation & Deterministic Time
Re-validate actor state (`container`, `adapter`, `epoch`, `cacheFence`, `sessionEpoch`) after every `await`, wrap teardown (`gate.release`, `finish`, `requestFinished`, `StepLease.leave`, `consuming close()`) in `withTaskCancellationShield`, release shared resources via `consuming close()` (never `deinit`), and inject `Clock` instead of `Task.sleep`.

**Avoid:**
```swift
try await Task.sleep(for: .milliseconds(25))
await finishRequest()
```

**Do:**
```swift
await withTaskCancellationShield {
    await drainInFlightTasks()
    closeDescriptorIfOpen()
}
```

### `DJ-7` — `jj` Audit & Consolidation Discipline
Keep worker workspaces isolated per domain, run `swift scripts/defect_journal.swift scan --vcs jj`, verify changed-line coverage and pure-CPU TSan (never `--sanitize=thread` on Metal kernels), delete finished `.build/` folders immediately to protect SSD headroom, and exit self-fixing audit loops as soon as a full round reports zero real defects.

---

## 4. Checklists by Stage

Run `swift scripts/defect_journal.swift checklist --stage <stage>` to print or emit JSON for any stage below.

### Stage 1: Spec / Issue Review (`spec-review`)
- [ ] **DJ-1**: Explicit support matrix for quantization modes (`affine`, `mxfp4`, `nvfp4`, `macaq-lv`, `sinq`, `precision: .source`), `bias != nil`, and non-unit `scale` / `loraAlpha`.
- [ ] **DJ-2**: Shared seam protocols/types frozen up front (single helper/format converter instead of per-worker copies).
- [ ] **DJ-4**: Complete `#546` surface list named (`QuantizationTarget`, CLI flags, Compose schema, REST, MCP, BasaltApp + EN/RU L10n, and conflict/refusal rules).
- [ ] **DJ-3 / #228**: Real acceptance criteria specify `TinyModel.Family` parity gates and objective M4 Pro real-model GO/NO-GO thresholds.
- [ ] **DJ-7**: Workspace ownership and file boundaries partition cleanly for `jj` parallel execution.

### Stage 2: Code / PR Review (`code-review`)
- [ ] **DJ-1**: All format/precision/bias/scale combinations handled uniformly (`encodeQuantizedTarget`, unscaled sparse export, non-affine `bias` + `globalScale` propagation, `dequantizeWithGlobalScale`, no direct `.weight` reads on potentially quantized `Embedding`, converter fast paths require `recipe == .rtn && !qatRefine`, odd-width `uint16` codebook packs preserve dtype, `SwitchLinear` masks `bias` on invalid expert indices, re-freeze `Quantized` modules after `model.unfreeze()`, validate `[numExperts]` `global_scale` & `0..<E` presence, handle both PyTorch NCHW and MLX NHWC checkpoints).
- [ ] **DJ-2**: Zero duplicate `if linear.mode == .affine` branches, bidirectional key/prefix resolution (`path`, stripped, `"language_model."` including `group_size` overrides), updated converter/native-loader paths, shared `encodeWithBOS` helper, and shared FP32 `fuseWeightNorm`.
- [ ] **DJ-3**: No `@ParameterInfo` direct assignment crashes, safe `stopGradient` sqrt epsilons, `train(true)` + `defer` (and `train(false)` in inference-kernel parity tests), pad `valueAndGrad` training sequence batches to width `>= 8` with `mask == 0` on padded slots (avoids MLX SDPA vector-kernel VJP fatal error on 2-token rows), keep new custom Metal kernels opt-in until real-model wall-time beats stock unfused on target GPU, preserve logical `.pathExtension` before `.resolvingSymlinksInPath()` on extensionless HF blobs, `O_NOFOLLOW` + `fstat(S_IFREG)` + safe path segments before reads/deletes, `startIndex`-safe `Data` slicing & `ensureRemainingBytes` before `reserveCapacity`, streaming shard compaction (no 2x RAM buffer), exclude `model-mtp.safetensors` sidecars, never restore sparse `ArraysCache` via `.state = ...`, EXIF + per-axis image bounds + per-image `eval`, `BasaltHTTPServer.http1()`.
- [ ] **DJ-4**: CLI/Compose/MCP options propagate resolved scales/seeds end-to-end; audit BOTH `APIKeyAuthenticator.adminExactPaths` and inline privileged fields (`xray_trace: true`); sync `JSONNestingLimitMiddleware.bodyLimit(for:)` with every controller; validate caller preconditions before profile prompt synthesis; fail-fast feature-flag checks before loading weights; `0o700` dirs / `0o600` regular files; validate safe path segments & YAML scalars; trim holdout IDs & check symlinks; local JSON editor turns preserve special tokens (`skipSpecialTokens: false`), strip `<think>` + `<|channel>thought`, and evaluate pending stream reasoning before `.metadata`/cancellation.
- [ ] **DJ-5**: Step-0 guards (`stepCount > 0`), `gradAccumSteps > 1` parity, `Double` stats precision (filtering non-finite inputs), `p > 0` + `NaN`-preserving KLD (`0 * -inf != 0.0`), cast to `.float32` BEFORE `l2Normalized()` and audio/STFT/GRN/AdaIN/causal-attention, apply `* log2(e)` only AFTER max-subtraction in Metal softmax, clamp non-NaN `log_g` (`[-120, 0]`) before subtraction in WY scan, use `maximum(sqrt(sumSq), 1e-12)` (not `sqrt(sumSq + 1e-12)`), guard empty `[0, K]` tensors, materialize (`eval`) random-init trainable modules with explicit `MLXRandom.key` before `vjp`, preserve pre-mutation argmax before in-place residual zeroing.
- [ ] **DJ-6**: Post-`await` state/epoch/adapter re-checks, `withTaskCancellationShield` teardown & rollback for `WiredMemoryTicket`/leases/admissions/overlays/adapters, share one shielded drain `Task` for concurrent `finish()`, `consuming close()`, never re-read shared source after `clonefile` (map private clone + `chmod 0o600`), keep speculative hooks open through `MambaCache` replay (`prepareSpeculativeReplay`), zero banned primitives (`#300`).
- [ ] **DJ-7**: Zero comments (`check_no_new_comments.swift`), size/CCN limits OK, `swift scripts/defect_journal.swift scan --vcs jj` clean, journal `.basalt/defect-journal.jsonl` gitignored, and skill/checklists updated after consolidated PR merge.

### Stage 3: Post-Model / Real-Model Gate C Checks (`post-model`)
- [ ] **DJ-1 / DJ-3 (`basalt-model-runs`)**: Run Release binary sequentially under GPU lock across >= 2 families + Gemma 4 (e.g. `GigaEdge-LLM`, `LFM3-1.7B-MLX-4bit`, `Raon-1-nano-mlx`, `Nemotron-3-Nano-4B`, `gemma-4-12B-it-qat-4bit`) using HF symlinks cleanly, verifying Gemma 4 explicit `<bos>` scoring and `<|channel>thought` / Qwen `<think>` stripping.
- [ ] **DJ-1 / DJ-4**: Exercise real non-default recipes (`--dora --qad`, `--qarl`, `mxfp4`/`nvfp4` with `bias != nil`, non-unit `--adapter-scale`, `--sinq`, `serve` + `X-Basalt-*` headers) and verify `models inspect --json` `intact: true`.
- [ ] **DJ-3 / Telemetry**: Capture `/api/v1/stats` and `/v1/telemetry/frontier` (`total_non_finite_count == 0`, no recurrent saturation, sane TTFT/tok/s), verify baseline vs method perplexity/metrics run on the identical forward kernel path (no batch-`qmm` vs single-token-`qmv` comparison drift on quantized checkpoints), and confirm new Metal kernels beat unfused wall-time before enabling by default.
- [ ] **DJ-4**: Verify negative paths (non-admin virtual keys on `/v1/models/compose` & `/v1/xray/tokens`, oversized bodies, disabled experimental flags) return clean HTTP 400/403/413 or CLI exit 64 refusals without traps or weight mutations.

### Stage 4: Test Methods Audit (`test-methods`)
- [ ] **DJ-1**: Parameterized matrix covers non-unit `scale` (`2.5`), `bias != nil` on `.mxfp4`/`.nvfp4`/StaticW4A8 + invalid MoE indices `[-1, E]`, `precision == .source`, quantized `Embedding` + `revert()` freeze state, odd-width `uint16` packing, both PyTorch NCHW and MLX NHWC layouts, extensionless HF symlink blobs, and read-only `0o400` CoW files.
- [ ] **DJ-5**: Includes `step == 0` initialization/rebalance tests, `gradAccumSteps > 1` parity, `train(false)` on inference-kernel parity suites, empty `[0, K]` & `NaN` inputs, zero-row gradient `NaN` checks, `0 * -inf` KLD edge cases, FP16 high-norm L2/audio/STFT overflow, `-Float.greatestFiniteMagnitude` Metal additive masks & `-INFINITY` `log_g`, non-zero `Data` slice `startIndex`, forged `.npy`/`BQRF` headers, and speculative residual collapse + sparse `ArraysCache` / `MambaCache` replay.
- [ ] **DJ-6**: Zero `Task.sleep` in `Tests/`; uses injected `Clock`, deterministic continuations, ST-0024 `--maximum-repetitions 5..10 --repeat-until fail`, concurrent `finish()` / cancellation rollback tests, and pure-CPU `--sanitize=thread` (never TSan on Metal kernels).
- [ ] **DJ-4**: Assert actual resolved config/telemetry/artifact values, admin middleware & inline-flag (`xray_trace`) refusals, path-traversal/YAML/holdout isolation refusals, and mutual-exclusion conflict matrices (not just exit `0`).
- [ ] **Coverage & Hygiene**: `check_changed_coverage.swift >= 60%`, 0 `XCTestCase`, 0 global `MLXRandom.seed`, 0 comments.
