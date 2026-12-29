---
name: defect-journal
description: Audit/fix defect journal and anti-recurrence protocol for basalt using jj and Swift CLI (`scripts/defect_journal.swift`). Records verified bugs/fixes into gitignored `.basalt/defect-journal.jsonl` (never committed), enforces engineering rules `DJ-1`..`DJ-30` with Swift 6.4 examples, and provides executable checklists for spec review, code/PR review, post-model Gate C checks, and test-method audits. Use when running audits, fixing regressions, reviewing specs or PRs, validating real models, or auditing tests.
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

# 3. Inspect anti-recurrence rules (`DJ-1`..`DJ-30`)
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

## 3. Anti-Recurrence Rules (`DJ-1`..`DJ-30`) with Swift Examples

*(Remember `CONTRIBUTING.md`: production Swift files and Swift scripts contain zero `//`, `///`, or `/* */` comments.)*

### `DJ-1` — Combinatorial Format / Bias / Scale / Source-Precision Matrix
Parallel implementations frequently test only the default happy path (`affine:4:64`, `bias == nil`, `scale == 1.0`, `BF16 -> affine`). Every adapter, quantizer, and converter path must preserve `(mode, bias, globalScale, directGlobalScale, scale != 1.0, precision == .source)` — including biased `.mxfp8` `QuantizedLinear` in `resolveBase` (never falling through to dense `Linear` on packed `uint32` weights) — and re-freeze `Quantized`, `NF4Linear`, and `NF4SwitchLinear` (neither NF4 type conforms to `Quantized`) via `reFreezeQuantizedModules(in: model)` after `model.unfreeze()`.

**Avoid:**
```swift
if let q = MLX.quantized(weight, groupSize: groupSize, bits: bits, mode: mode) {
    saveRaw(q, globalScale: nil)
}
```
```swift
model.unfreeze()
for (_, module) in model.namedModules() where module is Quantized { module.freeze(recursive: false) }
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
model.unfreeze()
reFreezeQuantizedModules(in: model)
```

### `DJ-2` — Single Shared Helper & Bidirectional Key/Format Resolution
Copy-pasted `if linear.mode == .affine` branches, duplicate `"language_model."` prefix stripping without insertion, unverified `config.json` keys (e.g., checking nonexistent `"qtip"`, `"static_w4a8"`, `"nf4_quantization"` instead of native loader keys `"qtip_quantization"`, `"qat_static_activations"`, `"quantization_config"`), and stale `lora?.legacy` converter paths diverge silently across waves. Extract one shared helper and verify every `config.json` key against the native loader that writes/reads it.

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
- Use `FlintModel.applyLeafModuleUpdates` / `quantizeModulesMatchingPackedWeights` instead of partial-layer `MLXNN.quantize(model:filter:)` on heterogeneous dense+MoE models (omitting layer 0 produces non-contiguous dictionary keys in `ModuleChildren.unflattened` and traps `UpdateError.unexpectedStructure(key: "layers")`).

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
Anchor CPU-only TSan filters to the full module and suite. For example, `--filter '^BasaltTests[.]CLITests/'` selects `CLITests` alone. An unanchored `CLITests` also selects `QTIPNativeLoaderAndCLITests`, which uses Metal. Check the actual suites and require a positive test count before reporting a pass. Investigate application races independently of driver diagnostics.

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
Keep worker workspaces isolated per domain, run `swift scripts/defect_journal.swift scan --vcs jj`, run `swift scripts/check_quality_metrics.swift` with no positional args (passing `origin/main` prints empty `0/0`), check before creating `+Extension.swift` files that the filename does not already exist on `main@origin`, re-run `check_size_limits.swift` after `jj new` wave merges (independent worker diffs within `< 600` LOC / `CCN 15` can cross limits once combined), verify changed-line coverage and pure-CPU TSan (never `--sanitize=thread` on Metal kernels), delete finished `.build/` folders immediately to protect SSD headroom, and exit self-fixing audit loops as soon as a full round reports zero real defects.

### `DJ-8` — Unicode-Safe String Slicing & Index Ownership
Never reuse a `String.Index` or `Range<String.Index>` obtained from `.lowercased()` (or any transformed `String`) to subscript the original `String`. Multi-scalar case folding (e.g. Turkish `İ` `U+0130` -> `i\u{0307}`) changes UTF-8 offsets and traps out-of-bounds, and fixed prefix offsets can invert ranges on short inputs (`"The of Mars is"`).

**Avoid:**
```swift
let lower = core.lowercased()
guard lower.hasPrefix("the "), let ofRange = lower.range(of: " of ") else { return nil }
let relStart = core.index(core.startIndex, offsetBy: 4)
let relation = String(core[relStart ..< ofRange.lowerBound])
```

**Do:**
```swift
guard let prefixRange = core.range(of: "the ", options: [.anchored, .caseInsensitive]),
      let ofRange = core.range(of: " of ", options: .caseInsensitive, range: prefixRange.upperBound ..< core.endIndex)
else { return nil }
let relation = String(core[prefixRange.upperBound ..< ofRange.lowerBound])
```

### `DJ-9` — Subprocess Pipe Safety for Spawned Servers
Never spawn a long-lived `Basalt serve` process in `scripts/` with undrained `subprocess.PIPE` or Foundation `Pipe()` (filling the 64 KB pipe buffer deadlocks the server), and never call `stderr.read()` or `availableData` before `terminate()` + `wait()` (blocks indefinitely until EOF).

**Avoid:**
```python
server = subprocess.Popen([basalt_bin, "serve", ...], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
if not ready:
    err = server.stderr.read()[-400:]
```

**Do:**
```python
with open(log_path, "wb") as log_file:
    server = subprocess.Popen([basalt_bin, "serve", ...], stdout=log_file, stderr=log_file)
    ...
    if not ready:
        server.terminate()
        server.wait(timeout=10)
```

### `DJ-10` — Fail-Closed Safety Guards & Cache Invalidation on Weight Swaps
Safety and collapse guards must fail closed: never let `try?` convert a thrown collapse/numerical error into `nil` that returns `false` ("OK"). Whenever training code temporarily swaps or restores trainable weights inside `withCachedInference` (e.g., `ADPOTrainer.restoreTrainable` / `withTrainableWeights` under `--qarl`), explicitly invalidate every `QATAdapterLinear` inference cache so KL/reference evaluations never read stale cached weights. Combine with `DJ-1` (`reFreezeQuantizedModules`) so `NF4Linear`/`NF4SwitchLinear` are never left unfrozen after `model.unfreeze()`.

**Avoid:**
```swift
guard let effectiveRank = try? computeEffectiveRank(representations) else {
    return false
}
```
```swift
model.update(parameters: savedTrainable)
```

**Do:**
```swift
guard let effectiveRank = try? computeEffectiveRank(representations) else {
    return true
}
```
```swift
model.update(parameters: savedTrainable)
QATAdapterLinear.invalidateAllInferenceCaches(in: model)
```

### `DJ-11` — Canonical Directory GPU Lock & No C `exit()` Inside `defer` Scopes
Acquire `/private/tmp/basalt-gpu.lock` via atomic directory `mkdir` plus an `owner` PID file (never `open("w")` + `flock`, which corrupts or collides with the canonical directory lock used by `GPULock` and sibling agents). When a gate script holding the lock spawns `swift test`, pass an isolated child `BASALT_GPU_LOCK` so child tests do not deadlock against their parent. Never call C `exit(...)` inside a scope that registered `defer` cleanup (`exit()` terminates immediately without running `defer`); return an exit code from `main()` and call `exit()` only outside every `defer` scope.

**Avoid:**
```python
GPU_LOCK_PATH = Path("/private/tmp/basalt-gpu.lock")
lock_file = open(GPU_LOCK_PATH, "w")
fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
```
```swift
try acquireGPULock()
defer { releaseGPULock() }
if failed { exit(1) }
```

**Do:**
```python
os.mkdir("/private/tmp/basalt-gpu.lock")
with open("/private/tmp/basalt-gpu.lock/owner", "w") as f:
    f.write(str(os.getpid()))
```
```swift
func run() throws -> Int32 {
    try acquireGPULock()
    defer { releaseGPULock() }
    return failed ? 1 : 0
}
exit(try run())
```

### `DJ-12` — No `Mirror` Closure Casts, No `ObjectIdentifier` Content Keys & Metal `constant` Address Space
Never cast reflected Swift function closures via `Mirror(reflecting:)` (`child.value as? (MLXArray) -> MLXArray` triggers a Swift 6.4 reabstraction thunk `SIGBUS`); expose a protocol or typed property instead. Never use `ObjectIdentifier` as an immutable content key on mutable cache nodes (pointer/identity stays constant across in-place mutations or address reuse — use monotonic `UInt64` generation IDs). In MLX `metal_kernel` C++ helpers, never hardcode `const device T*` for inputs that can have `< 8` elements: MLX binds `< 8`-element inputs to the `constant` address space, causing Metal shader compile/runtime mismatches — template pointer parameters (`template <typename P>`) or pass guaranteed `>= 8`-element contiguous buffers.

**Avoid:**
```swift
for child in Mirror(reflecting: module).children {
    if let fn = child.value as? (MLXArray) -> MLXArray { return fn }
}
```
```cpp
inline float load_param(const device float* p, int i) { return p[i]; }
```

**Do:**
```swift
if let provider = module as? any ActivationProvider { return provider.activation }
```
```cpp
template <typename Ptr>
inline float load_param(Ptr p, int i) { return p[i]; }
```

### `DJ-13` — `LMOutput.state` Threading, Path-Resolved Layer Swaps & Trace Invalidation + Live Freshness
Always thread `LMOutput.state` across prefill, warmup, and decode loops (`MLXVLM.Qwen35` traps when `ropeDeltas` in `LMOutput.state` is dropped). Never hold `[(_, Module)]` references across layer-swap loops on 26B–35B models; resolve each layer by `[String]` path per iteration so ARC releases replaced weights before `Memory.clearCache()`. Always call `root.invalidateCompiledTraces()` after `update(modules:)` swaps, and before any temporary module swap verify both live module identity (`current === originalModule`) and snapshotted tensor handles (`weight.ctx.ctx`, `scales?.ctx.ctx`, `biases?.ctx.ctx`, `globalScale?.ctx.ctx`) so stale wrappers fail safe without clobbering `owner`.

**Avoid:**
```swift
let layers = model.namedModules().filter { ... }
for (path, layer) in layers {
    layer.update(modules: ...)
    Memory.clearCache()
}
```

**Do:**
```swift
let layerPaths = collectLayerPaths(in: model)
for path in layerPaths {
    if let layer = resolveModule(at: path, in: model) {
        layer.update(modules: ...)
        model.invalidateCompiledTraces()
    }
    Memory.clearCache()
}
```

### `DJ-14` — Fail-Closed Code Execution, Subprocess Sandbox Isolation & Media Amplification Bounds
Untrusted code-execution endpoints and tools (`.code`, `rubric_score`, `/v1/models/rubric/score`) MUST default fail-closed (`allowCodeSandbox: Bool = false`) and be HITL-gated, forbid caller metadata overriding pinned container images, reject empty test harnesses, and enforce `--pull=never` plus container hardening (`--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit`, `--read-only`, `--init`). Production `Foundation.Process()` runners MUST set an explicit scrubbed `process.environment` (never `nil`), cap stdout/stderr buffers, trigger immediate container stop + `-pgid` `SIGTERM`/`SIGKILL` escalation on timeout or cancellation (never waiting inside `defer` after `execute`), and never block Swift concurrency threads in `readDataToEndOfFile()`. Audio/media endpoints MUST validate realistic sample-rate bounds (`8_000...192_000` Hz) and cap projected output samples before allocating buffers; empty allowlists MUST fail closed (never `if !allowed.isEmpty`), and route-limit middleware MUST check exact paths before prefix paths.

**Avoid:**
```swift
let process = Process()
process.executableURL = URL(fileURLWithPath: runtime)
process.arguments = ["run", "--rm", image]
try process.run()
let out = outPipe.fileHandleForReading.readDataToEndOfFile()
```
```swift
if !allowedOrigins.isEmpty, !allowedOrigins.contains(origin) { throw forbidden }
```

**Do:**
```swift
let process = Process()
process.executableURL = URL(fileURLWithPath: runtime)
process.arguments = [
    "run", "--rm", "--pull=never", "--network=none", "--read-only", "--init",
    "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=64", pinnedImage
]
process.environment = ContainerRuntimeCommandBuilder.scrubbedEnvironment()
```
```swift
guard !allowedOrigins.isEmpty, allowedOrigins.contains(origin) else { throw forbidden }
```

### `DJ-15` — Untrusted JSON/GraphQL Parsing, `OrderedJSON` Duplicates, Schema-to-`Decodable` Drops & Strict Weak Orders
Never pass arbitrary JSON scalars (`Bool`, `Double`, `NSNull`) to `JSONSerialization.data(withJSONObject:)` (`NSInvalidArgumentException` -> `SIGABRT`); verify `isValidJSONObject` and serialize scalars explicitly, and exclude `NSNull` (`!(rawMeta is NSNull)`) alongside missing keys when parsing optional JSON header objects such as safetensors `"__metadata__"`. Never construct `Dictionary(uniqueKeysWithValues:)` from `OrderedJSON.object` members or untrusted JSON key lists (`SIGTRAP` on duplicate keys); use `uniquingKeysWith:` and validate counts post-dedup. Bound recursive parsers/validators before parsing (GraphQL lexical nesting scan before `Parser.parse`, `InlineFragment` depth/field counting, `$ref`/combinator visit cap, regex length cap, mutation root-field cap, and never `(try? encoder.encode(...)) ?? Data()` returning empty HTTP 200). Never pair unconstrained JSON Schema `{"type": "object"}` with default `Decodable` on guard clauses (`when`, `routes`), and never pass intransitive `epsilon > 0` comparators to `.sort` (use an exact strict weak order for sorting and a separate monotone check for admission).

**Avoid:**
```swift
let dict = Dictionary(uniqueKeysWithValues: object.members)
let body = (try? encoder.encode(payload)) ?? Data()
items.sort { $0.score > $1.score + 1e-6 }
```

**Do:**
```swift
let dict = Dictionary(object.members, uniquingKeysWith: { _, latest in latest })
let body = try encoder.encode(payload)
items.sort { $0.score > $1.score }
```

### `DJ-16` — Pre-Open Root Containment (`O_NOFOLLOW | O_NONBLOCK`), Pre-Allocation Caps, Throwing Numeric Solvers & Non-Conforming Float JSON

At file admission (#1643), apply the same regular-file and nonblocking checks to bare open, Darwin.open and lock creation with O_CREAT. Check the flags on that exact call. A nearby nonblocking call cannot protect a different descriptor. Test disposable FIFO and symlink cases before entering a lock wait. Keep existing error types, optional missing-file semantics and live PID exclusion.

Never check path containment only after `open`/`Data(contentsOf:)` or open untrusted regular-file paths with blocking `O_RDONLY` (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `fstat` `S_IFREG` + parent symlink walk blocks FIFOs, symlinks, and directory escapes before allocation). Verify tensor dimensions and byte sizes against checkpoint headers BEFORE allocating dense weights/images (`CGImageSourceCopyPropertiesAtIndex` dimensions/EXIF before `CGContext`/`CGImage`, safetensors header dims/byte count against expected `inputDim`/`hiddenDim` and `<= 512 MiB` before copying data). Never wrap weighted least-squares / Shapley / explainability solvers in `try?` silent fallbacks, duplicate `weights_vec` kernel weights when importance-sampling, or drop `.nonConformingFloatEncodingStrategy` (`.convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")`) when REST/MCP/CLI responses encode log-probabilities, KL divergences, or severed circuit weights.

**Avoid:**
```swift
let raw = try Data(contentsOf: URL(fileURLWithPath: expanded))
let matrix = (try? solveWeightedLeastSquares(design, target, weights)) ?? fallback
encoder.encode(circuitResponse)
```

**Do:**
```swift
guard Policy.isContained(expanded, under: allowedRoots) else { throw BasaltError.invalidRequestStructure(details: "path outside allowed roots") }
let fd = Darwin.open(expanded, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
let matrix = try solveWeightedLeastSquares(design, target, weights)
encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
```

### `DJ-17` — MLX `@ParameterInfo` Aliasing, Empty-Tensor `ModelProbe` Guards, `withBasaltForwardProbe` & Contained HF Hub Symlinks
Never assign a single `MLXArray` instance to multiple `@ParameterInfo` properties (`Module.update(parameters:)` mutates parameter storage in-place, silently corrupting aliased weights as in `MirageHadamardMLP`), and always detach stored weight snapshots with `stopGradient` (`asType(dtype)` returns `self` on matching dtype). In `ModelProbe`, guard `text.count >= 2` and `rawLogits.size > 0` before every `reshaped(1, -1)` / `logSumExp` / entropy call and register every non-AR-text family (DiT, SAM3, Theta, Magenta, SR2) in `skipsTeacherForcedProbe` (`Set<ObjectIdentifier>`). Bind `withBasaltForwardProbe` (not `MLXLMCommon.withForwardProbe`) for Basalt-native `Model X-Ray (Glass-Box)` traces, include custom hybrid caches (`Qwen4GDNCache`) in `cacheIsHybrid`, never skip short-prompt snapshots (`minHeavySnapshotTokens`), and validate Hugging Face Hub `snapshots/<rev>/<file> -> ../../blobs/<hash>` symlinks remain contained within the cache/model root while capturing logical `.pathExtension` before `.resolvingSymlinksInPath()`.

**Avoid:**
```swift
let w = MLXArray.zeros([outDim, inDim])
self._w1 = ParameterInfo(wrappedValue: w)
self._w2 = ParameterInfo(wrappedValue: w)
withForwardProbe(probe) { _ = model(tokens, cache: cache) }
```

**Do:**
```swift
self._w1 = ParameterInfo(wrappedValue: MLXArray.zeros([outDim, inDim]))
self._w2 = ParameterInfo(wrappedValue: MLXArray.zeros([outDim, inDim]))
guard text.count >= 2, rawLogits.size > 0 else { return .skipped }
withBasaltForwardProbe(probe) { _ = model(tokens, cache: cache) }
```

### `DJ-18` — Checkpoint-Wide Conv2d Layout Inference, Metal Fast-Math E8M0 Pre-Scaling & Real-Task Visual/Domain Gate C
Never skip 4D `Conv2d`/`ConvTransposed2d` OIHW→OHWI transposition solely because `metadata["format"] == "mlx"`: packagers frequently tag quantized linears `"mlx"` while leaving unquantized 4D convolutions in PyTorch OIHW (and ambiguous shapes like `[128, 3, 3, 3]` require checkpoint-wide NCHW vs OHWI inference against expected MLX parameter shapes). Strip component prefixes (`vae.`) and remap/filter MACaQ manifests against replaceable `Linear`/`SwitchLinear` modules in `model.namedModules()` before `MACaQNativeLoader.install`. In Metal fast-math E8M0 scale kernels, pre-scale small normal `float32` values (`max_abs < 1.0f` by `16.0f`, adjusting `biased_exp` by `-4`) and divide directly (`v / sc`, never `1.0f / sc` reciprocal or unscaled `max_abs / 6.0f`), use exact IEEE/OCP round-half-to-even on all 7 E2M1 midpoints, round `pre_scale` to `saveDType` before dividing weights, untransform both 2D dense and 3D MoE MACaQ GGUFs, and route all `activationMode != .fp16` through activation-quantizing fallbacks. Never close model support on HTTP 200 load smoke alone — verify real-task outputs (image→scene-graph/OCR, real VAE decode, 3D video frames, audio waveform, SAM3 masks, U-Net topological layer order + non-zero `start_latent` + sparse cache round-trips, and 2-turn Glass-Box `kv_inspect` + `trace_run`).

**Avoid:**
```cpp
float sc = basalt_compute_e8m0(max_abs / 6.0f);
uint8_t q = basalt_quant_e2m1(v, 1.0f / sc);
```
```swift
if metadata["format"] == "mlx" { return weights }
```

**Do:**
```cpp
float scale_in = max_abs < 1.0f ? (max_abs * 16.0f) : max_abs;
int exp_adj = max_abs < 1.0f ? -4 : 0;
uint8_t q = basalt_quant_e2m1(v / sc, 1.0f);
```
```swift
let layout = inferCheckpointConvLayout(weights, expectedShapes: expected)
let transposed = transposeConv2dIfNeeded(weights, expectedShapes: expected, layout: layout)
```

### `DJ-19` — Production Apple Silicon Serving, Security & Non-Interactive Subprocess Hazards (`jundot/omlx` + Basalt Battle Scars)
Hard-won production invariants distilled from 6,300+ real Mac serving issues (`jundot/omlx`) and Basalt runs:
1. **Atomic Validate-Before-Mutate on Settings APIs (`omlx#6331`, `#6354`):** Every `PUT`/`POST` settings endpoint must fully validate the complete payload BEFORE mutating live state; a `400 Bad Request` must leave live runtime config and model types 100% unchanged.
2. **Clamp `thinking_budget <= request.max_tokens` (`omlx#6353`) & Multi-EOS Grammar (`omlx#5823`):** Never allow a configured thinking budget to exceed a request's smaller `max_tokens` (produces empty replies), and feed ALL `eos_token_id`s from `generation_config.json` into grammar-constrained generation (never just the tokenizer's single `eos_token_id`).
3. **Strict `Origin` Check on Local MCP / Admin / Realtime Routes (`omlx#6359`) & `X-Cache-Store: off` Completeness (`omlx#6300`):** Enforce `Origin` validation against browser DNS-rebinding on all local privileged/tool routes even when local auth is relaxed, and ensure no-store/privacy headers suppress ALL cache tiers (RAM prefix, SSD blocks, AND boundary snapshots).
4. **Non-Interactive Background Subprocesses (`ffmpeg -nostdin`, `zsh -c`, EOF-safe CLI `#6360`):** Never invoke `ffmpeg` without `-nostdin` or `zsh -ic` inside background/bus shells (triggers `SIGTTIN` `STAT=T` deadlocking the shared machine lock), and always exit cleanly on stdin `EOF` in interactive pickers.
5. **Metal GPU `log2` 1-ULP Tolerance (`omlx#5753`), Fused `gate_up_proj` TP Sharding (`omlx#5826`), MTP Pool Hygiene (`omlx#5973`) & Capped Backoff (`omlx#5968`):** Never use exact GPU float `log2` equality for FP8/E8M0 power-of-two checks (use bitmasks/ULP bounds); shard fused `gate_up_proj` symmetrically per `[gate | up]` half; release per-draft-cycle speculative row caches so MLX pool memory cannot balloon (`+38 GiB`); cap exponential backoff shift exponents (`min(attempt, 10)`) to avoid overflow; surface dead `MTLCompilerService` as actionable `503` (`omlx#5672`); never silently ignore `domain_adapters_config.json` when loading specialized solver checkpoints (`TS-20`), and never log per-decode-cycle `INFO` lines that bloat logs to `500 MB/day` (`omlx#5886`).

### `DJ-20` — Deep Production Serving & Accelerator Failure Modes (Mined from 3,000 Closed `jundot/omlx` Issues/PRs)
Quantitatively ranked failure modes (`25.2%` MoE/hybrid, `14.1%` speculative, `13.8%` KV/SSD cache, `13.1%` Metal/ANE/OOM, `12.1%` macOS/UI, `11.7%` API/security, `9.8%` tool-call/thinking, `9.8%` cluster):
1. **Tool-Call Stream Envelope Invariants (`#3442`, `#3153`, `#3794`, `#4909`):** Never emit `finish_reason == "tool_calls"` when `tool_calls` is empty; on EOF with an unclosed tool-call envelope, flush withheld characters safely instead of dropping them; never split normal assistant prose/code on bare XML markers without structural boundary validation.
2. **ANE Prefill Chip & Quality Gating (`#2779`, `#3069`, `#3233`, `#3305`, `#2908`):** Keep ANE prefill strictly opt-in, auto-disable on NAX/M5 silicon where GPU beats ANE, never route recurrent GDN `qkv` or multimodal prefix hits through approximate INT8 ANE, and evict calibration banks between tuning steps to prevent OOM.
3. **Batch-Size-1 Fast Path & Speculative Context Sweep (`#3882`, `#2689`, `#2978`, `#3494`):** Continuous batching must preserve a zero-overhead `B == 1` decode path (never slower than direct single-request decode); benchmark speculative/MTP/DFlash across `1K, 4K, 16K, 32K` contexts and assert accept-rate floors + clean priming-context handoff.
4. **Memory Guard Headroom & Post-Load Settlement (`#4561`, `#6350`):** Compute prefill headroom using `available + evictableHotCache` (never double-subtracting the full hot-cache reserve), and run `Memory.clearCache()` before enforcing post-load memory ceilings so transient `2×` load spikes do not kill freshly loaded models.
5. **Hybrid Cache Batch-Join & Prefix Retention (`#2876`, `#3245`) + Lifecycle Recovery (`#2701`, `#5166`, `#3502`):** Every custom hybrid/sparse cache must implement full batch-join (`extend`/merge) and avoid trailing-block walk-back prefix loss; queue requests arriving during model auto-load without wedging, cancel/reap disconnected client zombies immediately, treat post-sleep cluster SSH errors as transient reconnects (never permanent `error`), and free rank weights explicitly on cluster teardown.

### `DJ-21` — Cross-Engine Runtime, Memory, Security & Parser Invariants (Mined from 10,466 Closed Issues Across 10 Flagship OSS Inference Repos)
Distilled from `llama.cpp`, `vLLM`, `SGLang`, `Ollama`, `mlx-lm`, `mlx`, `TensorRT-LLM`, `LMDeploy`, `KTransformers`, and `Exo`:
1. **macOS `IOGPUMemory` Kernel-Panic & Allocator Guard (`mlx-lm#883`, `mlx-lm#887`, `ollama#16698`, `vllm#54775`, `lmdeploy#1298`):** Enforce a hard memory ceiling (`MemoryGuard <= 0.80 * iogpu.wired_limit_mb`), release per-request KV caches and call `MLX.Memory.clearCache()` on unload/swap, account for linear-attention/GDN chunked-scan scratch buffers in admission math (never let transient profiler spikes shrink residual KV budgets -> OOM `vllm#73864`), and test tight KV fractions (`16 MB` / `0.2`) for clean eviction/rejection — never garbled output.
2. **Cross-Prompt KV Isolation & Combined Cache+Speculation Parity (`TensorRT-LLM#8813`, `vllm#60174`, `mlx-lm#980`, `mlx-lm#1914`, `vllm#54906`):** Every Host/SSD/Prefix KV cache MUST pass a concurrent 2-secret isolation test (`SECRET_A` vs `SECRET_B`, zero cross-prompt token bleed); every speculative/MTP/DFlash path MUST pass a combined `PrefixCache Hit + Speculative + ThinkingBudget` parity test; `RotatingKVCache` MUST evict properly when `> 1` token arrives per call (SWA + speculative); hybrid SSM/SWA prefix caches MUST capture exact block-boundary recurrent state snapshots.
3. **Server Resilience, Fairness & Security Hardening (`sglang#36333`, `sglang#32549`, `llama.cpp#32280`, `vllm#64391`, `sglang#51701`, `llama.cpp#18988`, `sglang#39125`, `ktransformers#1056`, `sglang#56832`):** SSE client disconnect MUST cancel generation immediately with zero post-disconnect zombie tokens; preserve decode-priority Forward Fairness under sustained chunked prefill and run CPU->GPU cache restores asynchronously; enforce deny-by-default auth across ALL non-health routes; block unvalidated `file://`/private-IP SSRF URLs on multimodal endpoints; enforce recursion-depth, DFA state-count, and compile-timeout caps on GBNF/JSON-Schema grammars; keep `/metrics` & stats scraping off the hot inference actor loop; verify live TCP accept + HTTP `/health` in launcher readiness probes.
4. **Silent Correctness, Canonical Cache & Parser Guards (`ollama#12976`, `ollama#19765`, `ollama#20241`, `ollama#17065`, `ollama#16563`, `llama.cpp#20837`, `llama.cpp#33934`, `vllm#42426`, `ollama#586`, `ollama#15992`):** Never silently fall back Apple Silicon GPU -> CPU; never silently truncate prompts (`> 65K` returning `done_reason=stop`); never misclassify valid CJK/UTF-8 as binary; canonicalize lone text-blocks vs plain strings before prefix-cache hashing; test XML/JSON `tool_calls` both inside and outside `<think>` plus a degenerate-reasoning loop watchdog (`"!!!!!!!!!!"` with `content: null`); prove E2E that VLM image inputs alter logits and MLX `response_format` constrains logits; verify `temp == 0` repeatability and upstream SDK `/v1/models` capability compatibility (`check-api-compat`).

### `DJ-22` — Apple Silicon Metal Compiler, 64-Bit Offsets, Concurrency & Cluster Invariants (`mlx`, `llama.cpp`, `SGLang`, `Exo`)
1. **`metalfe` NAX Compiler Canary (`mlx#3586`):** Apple's `metalfe` shader compiler has shipped version-specific NAX GEMM miscompilations. Log macOS/Xcode/`metalfe` version in Gate C & `.basalt/metal-boost-memory.jsonl`, and run a 1-token NAX-vs-stock numeric parity canary on startup/CI.
2. **64-Bit Byte Offsets & Mandatory Fusion-Hit Telemetry (`llama.cpp#30610`, `llama.cpp#34079`, `mlx#3658`):** Use 64-bit (`ulong`/`size_t`) byte offsets in ALL Metal MoE and large-weight shaders (never `uint32` offsets that segfault on 74B+ MoE); assert fused SDPA and custom kernel hit rates via `native_kernel_status` in CI so buffer/allocator refactors cannot silently disable fusions.
3. **8-Way Concurrent Metal & Long-Step Quantized Stress (`sglang#37633`, `mlx#3216`, `mlx#2670`):** Gate C must include an `8+` concurrent request Metal stress run (catches concurrency-only IMA hidden at `B=1`) and a `> 2,048`-step quantized decode run (`QuantizedMatmul::eval_gpu`); validate tensor shapes/bounds BEFORE dispatching MLX eval so uncatchable C++ background-thread faults cannot crash the server.
4. **Multi-Mac Cluster Hygiene (`exo#1664`, `exo#1808`, `exo#732`, `exo#1050`, `exo#1641`):** Stream shards directly to target ranks (never load full unsharded weights into Node 0 RAM first), gracefully fall back RDMA -> TCP on Thunderbolt 5 when RDMA is unavailable, stress-test parallel sub-agent tool bursts across ranks, and run fast localhost stub-engine multi-node scenarios in CI.

### `DJ-23` — Parallel Worker `AGENT_NAME` Isolation, Frozen Cross-Slot Route/Type Contracts, Cooperative Async Tests & Dynamic Test PEMs
Hard-won multi-agent consolidation and CI safety invariants:
1. **Parallel worker identity.** Assign each worker its own `AGENT_NAME`. Each `bus run --claim` also owns a distinct `runID`. Exercise two concurrent claims from the same name on a scratch bus. Only the current run may renew or release its lease, including after expiry and reacquisition. A queued command must leave direct review requests unread for the recipient. Run `swift .claude/skills/agent-bus/bus.swift --self-test` after protocol changes.
2. **Frozen Cross-Slot REST Routes & Public Type Table in `spec-review`:** Before launching parallel slots that touch shared REST/MCP/Core seams, freeze an explicit table of exact HTTP routes, DTO field names, and public type signatures in `spec-review` so consolidation never breaks on duplicate routes or drifted signatures.
3. **Zero Busy-Spin Async Tests Without `await`/Timeout:** Never poll shared state in a tight synchronous `while` loop inside an `async` test; use deterministic continuations or bounded `await` iterations with explicit timeouts so Swift's cooperative thread pool cannot starve or hang CI.
4. **Dynamic PEM Header Construction for Security Audit:** Never commit literal PEM private-key header markers in unit-test fixtures (trips `scripts/security_audit.sh` hardcoded-secret checks); assemble synthetic PEM boundaries dynamically at runtime from separate tokens (e.g. `["-----BEGIN", "PRIVATE", "KEY-----"].joined(separator: " ")`).
5. **Single Consolidated Build, Test & Pre-Merge Real-Model Gate C (`Multi-Worker Waves`):** Never run `swift build` or `swift test` concurrently across N cold workspaces (`N × Cmlx` rebuilds saturate CPU, RAM, and SSD I/O). Always isolate wave workers via `jj workspace add` / `jj workspace forget` (never `git worktree`, and never touch pre-existing unrelated `jj` workspaces). Wave workers author code and `@Test` suites in their `jj` workspaces, run ONLY `check_no_new_comments.swift` and `check_size_limits.swift --impact`, commit cleanly, and return `{commit SHA, --filter suites}`. The coordinator merges all patches onto ONE branch reusing the main warm `.build` cache and executes ONE strict Debug build, ONE unified `swift test --parallel --filter ...`, ONE Release build, **mandatory pre-merge real-model Gate C directly from the consolidated branch HEAD** (fixing any real-model regressions, silent fallbacks, NaNs, or defects directly on the consolidated branch and re-verifying on the updated consolidated commit before merging), and ONE PR/CI cycle.
6. **Pre-Merge Real-Model Defect Fix Loop (Owner Rule 2026-12-27):** Never wait until after merge to discover live-model issues on a consolidated branch. Run real MLX models (`basalt serve --rest` with `/api/v1/stats` & `/v1/telemetry/frontier`) directly off the consolidated branch Release build before merge; if any real-model defect or regression appears (e.g., command-buffer caps, sampler/drafter divergence, fallback hits, memory spikes), fix it directly on that consolidated branch, record the finding in `.basalt/metal-boost-memory.jsonl` / `.basalt/defect-journal.jsonl`, and re-run Gate C on the final consolidated `HEAD` prior to merge.

**Avoid:**
```bash
bus run --claim "build" -- swift test
```
```swift
while !flag.load() {}
```

**Do:**
```bash
AGENT_NAME=agy-f7 "$HOME/Library/Application Support/basalt-agents/bin/bus" run --claim "F7 build/test" -- swift test
```
```swift
let pemHeader = ["-----BEGIN", "PRIVATE", "KEY-----"].joined(separator: " ")
await waiter.waitForSignal()
```

---

### `DJ-24` — Admission of model geometry and numeric limits

H-Net plans can use a valid batch maximum and still refer to the padding of a shorter row (#1631). Check topology, causal order, per-row counts, empty rows and canonical padded positions together before gathering. Check ratios after conversion to the precision the loss uses. Account for both sides of mirrored stacks and each actual projection before creating a model or cache (#1636). Bound every derived product, sum and increment, including the final answer and read budgets after configuration overrides (#1635). Use division to check positive products before multiplying.

For MLA (#1640), check rank before axis access, both logical dimensions, group packing, biases, scale dtype and a finite positive attention scale. MLX `isFloatingPoint` also admits complex64 and float64. Limit these real inference paths to FP16, BF16 and FP32. Test the final model admission path as well as the value validator. Keep a positive unrelated model control.

### `DJ-25` — Snapshot rejection, rollback and independent cache copies

Validate all nested stage, layer, batch, tensor, counter and cursor fields before replacing committed state or discarding rollback history (#1633, #1635). A rejected restore must leave both next-step logits and rollback usable. When two nonthrowing setters implement the snapshot protocol, pair state and metadata in either order. The latest same-kind write supersedes its predecessor. Discard a pending half on a normal mutation. Copy only committed state into independently writable array wrappers (#1634).

Check mixed empty rows, prefix sharing, ring wrap, K and V with different widths, page ownership and copy-on-write (#1638). Reserve position space for the next legal generation before converting rotary offsets to Int32. Fork a valid live cache after it starts using that reserve. Compare divergent next-token IDs with independent controls.

### `DJ-26` — Typed dispatch, defaults and safe error propagation

Use a typed projection for the forward pass. Check an erased module at binding time and propagate preparation failures from every model family that owns the projection (#1640). Checkpoint keys must survive quantization. Bind a scaled Raon layer once, apply the scale exactly once and test the ordinary fallback on incompatible layers. Keep development defaults loopback-only and redact the entire nonempty value if the complete pattern set cannot be compiled (#1634).

The README metric counts `fatalError`, `try!` and `as!` in Sources. A zero score still requires review of reachable preconditions, forced optionals, unchecked indexing and integer conversion. Exercise protocol operations on valid inputs and use safe negative controls for errors. Do not trade a counted trap for an uncounted trap or fabricated output.

### `DJ-27` — Stable inputs and atomic file publication

For resident shards (#1641), reject input aliases, nonregular destinations and output symlinks before publication. Preserve supported read-only and symlink inputs. Pin the source and output directory. Inspect and load the same bytes and check for size or modification changes through the last read (#1635). Stage privately beside the output, check permissions and payload, synchronize, then publish atomically. Cleanup may remove only the owned staging entry. A failed operation must preserve the previous output.

Test a disposable nonempty directory with a marker, same-file paths, a hard link, symlinks, a FIFO and a failed replacement. Preserve the source byte for byte. Never use downloaded checkpoints for negative filesystem tests.

### `DJ-28` — Session ownership, retries and mode compatibility

Keep learned memory request-local by default (#1629, #1635). Persistence requires explicit opt-in, a verified principal and session, and permission to store. Exclude no-store and service requests. Distinguish exact retry, extension, divergence and a shorter prompt with zero evictions. Commit after successful writes. A failed replacement leaves the old session intact. Count actual writes even when nothing is persisted.

Probe the capability before attaching to a backbone and undo partial changes on failure. Reject incompatible launch paths with an enabled adapter. A test with the feature disabled cannot demonstrate rejection. Check that the disabled path skips model traversal.

### `DJ-29` — Exact token ties and complete response scoring

Compare direct and dense greedy selection in vocabulary order. With tied logits, use the lowest valid token ID regardless of candidate order or padded slots (#1626). Measure verified target-token equality separately from draft recall, speed and architectural hit counters.

Score all typed fields in the complete REST result (#1627). Include long valid values, wrong keys and types, extra calls, missing calls and truncation. Run reasoning on and off without executing generated tools. Report the numerator, denominator and opt-in skips separately from the test process exit status.

### `DJ-30` — Gradient inputs and test-resource lifetime

Materialize lazy random inputs before tracing gradients. Include a deep deterministic random-state history and check the cooperative worker path as well as the isolated suite (#1628). Use the existing per-case `TrainingScratch` scope for generated adapters and checkpoints (#1632). Recursive Swift Testing traits used on suites and leaf tests must implement both `SuiteTrait` and `TestTrait`. Verify that collection completes, nested and throwing cases unwind, and ten repeats leave no new owned directories. Keep unrelated files and symlink targets untouched.

The scanner recognizes selected cache stubs, forced initialization and casts, pre-delete copies and anonymous persistence. It is a review aid. The semantic checks above require executable tests and, where applicable, model runs.

| Rule | Regression | Targeted suites |
| --- | --- | --- |
| DJ-24 | #1631, #1636, #1640 | `HNetSpatialPlanTests`, `HNetLayoutAdmissionTests`, `HNetConstructorAdmissionTests`, `MLAAdmissionTests` |
| DJ-25 | #1633, #1634, #1638 | `HNetCacheRestoreTests`, `BatchCacheSnapshotTests`, `BatchPagedKVCacheTests` |
| DJ-26 | #1634, #1640 | `CrashTrapCoreTests`, `CrashTrapProjectionTests`, `MLAAdmissionTests` |
| DJ-27 | #1641, #1635 | `ResidentShardPublicationTests`, `Qwen4ExpTSanSafeCoreTests` |
| DJ-28 | #1629, #1635 | `FWEMSecurityAndPolicyTests` |
| DJ-29 | #1626, #1627 | `ClusteredArgMaxTests`, `ToolReplayTests` |
| DJ-30 | #1628, #1632 | `TrainingScratchTests`, `KVCoDesignAuditRegressionTests`, `GaussianVAETests` |

### Regression controls for implementation and review

Use the row for the code being changed. For the MLX paths, compare a real checkpoint when changing runtime behavior. Record the reference, precision and input shape. The scanner can flag a suspicious call. The tests below check the actual behavior.

| Rule | Issue | Control and Swift suite |
| --- | --- | --- |
| DJ-16 | #1643 | Open and create locks with `O_NONBLOCK` and `O_CLOEXEC`. Check the regular-file type. Retain the owning `PosixFileDescriptor` through the final access, including cancellation and throwing paths. Run `RegularInputAdmissionTests`. |
| DJ-3 | #1644 | Apply the read limit to the opened file and check identity, bytes read and modification times after reading. Cover snapshot symlinks, disappearing shards and truncated samples with `OpenedFileIdentityTests`. |
| DJ-15 | #1645 | Return a structured HTTP 500 response if successful SplitServe output cannot be encoded. Exercise a nonfinite value through the router in `SplitServeResponseTests`. |
| DJ-29 | #1646 | Check full logits against stock MLX on multi-row prefill and one-row decode using fresh caches. Isolate projection grouping, sigmoid rounding and direct division. Run `DeepseekV3NumericsTests` and `MLAAdmissionModelTests` on a packed checkpoint. |
| DJ-9 | #1647 | Drain captured stdout before waiting, even after reaching the storage cap. Drain or redirect stderr independently. Send more output than a pipe holds in `UtilityOutputTests`. |
| DJ-14 | #1647 | Pass only the environment a helper needs. Run `UtilityOutputTests` with a synthetic variable and ensure it stays in the parent. |
| DJ-1 | #1648 | After unfreezing, restore packed exclusions for Quantized, NF4Linear and NF4SwitchLinear. Confirm a dense neighbour stays trainable in `AdapterFreezeTests`. |
| DJ-15 | #1649 | Validate every message and its owner before mutation. Reject a late encoding error, save an unrelated chat and reopen the first record in `ConversationWriteTests`. |
| DJ-4 | #1649 | Keep unsaved edits available on failure. Retry only the affected chat. Check stale completions and render the retry action and first message together at narrow widths with the built app's English and Russian strings in both themes. Run `ConversationSaveFeedbackTests`. |
| DJ-1 | #1650 | Compare deployed affine quantization with the training forward pass for 2, 3, 4, 5, 6 and 8 bits across all supported groups and real dtypes. Check the straight-through gradient separately in `QATGridParityTests`. |
| DJ-24 | #1651 | Check rank, dtype, packing, group and solver budgets before MLX. With two experts at different amplitudes, compare both NVFP4 scale conventions with independent slice packs in `QuantAlignedAdmissionTests`. |
| DJ-13 | #1656 | Warm the compiled path before replacing leaf, probe or backing modules. Check that the old trace is invalidated and no-op calls retain the trace. Run `ModuleSwapTraceTests` for the fused norm and audit other installers separately. |
| DJ-15 | #1663 | Keep JSON integer zero and one distinct from booleans. Reject lossy signed conversions before using dimensions. Run `ExactJSONNumberTests`. |
| DJ-6 | #1669 | Recheck model, cap and reserve generation after suspension. Finish an older request after a newer one and after unloading. Run `ElasticReserveTransitionTests`. |
| DJ-24 | #1670 | Compute the remaining cache budget after all prior reservations. Check bounded sums, scale factors and segment alignment against widened arithmetic. Run `MemoryBudgetBoundaryTests`. |
| DJ-24 | #1678 | Validate paired game counts and positive ply limits before file access. Compare opening ranks with widened arithmetic. Run `DraughtsH2H1358Tests`. |
| DJ-4 | #1667 | Verify the environment reader inventory when consolidating configuration reads. Test both additions and obsolete allowances. Run `OSSGovernanceGates1332Tests`. |
| DJ-4 | #1597 | Inspect bundled translations, enabled state, contrast and clipping in the actual native views for both languages and both themes. Check destructive icons independently from ordinary toolbar symbols. Run `Wave17StudioVisualTests`. |
| DJ-6 | #1597 | Keep only acknowledged edits in undo history. Test concurrent intents, stale replies and a failed acknowledgement. Run `ProWorkstation1597Tests`. |
| DJ-28 | #1612 | Bind selectors to the serving session and account. Replace the server with one reusing IDs, expire authorization and block delayed responses. Run `BenchmarkHistoryRouteTests`. |
| DJ-29 | #1612 | Present only the observed workload and serving identity as measured. Withhold comparisons for missing or incompatible data. Check signed deltas and percentage points. Run `BasaltAppBenchmarkHistoryTests`. |
| DJ-30 | #1668 | Inject deterministic VM samples per training request for numerical parity. Separately force a swap abort and verify rollback. Keep the system sampler in production. Run `FullRankMergeAndOverlayTests`. |
| DJ-29 | #1668 | Tie each diagnostic to the completed training step. Exercise accumulation, resumed steps and rollback with separately identifiable counters. Run `FullRankBatchTelemetryTests`. |
| DJ-27 | #1490 | Check shard identity on a retained expert hit and a reopen. Fail the complete selection if any component changed. Run `NemoChonkExpertStreamTests`. |
| DJ-25 | #1490 | Compare each ordered route to independent reads including duplicates, layer changes and eviction. Separate logical bytes and latency. Run `NemoChonkModelTests`. |
| DJ-29 | #1664 | Compare adapter throughput with equal prompt and token counts after warmup. Verify the active adapter on every switch, then recheck the base. Run `AdapterServingRealModelTests`. |
| DJ-27 | #1665 | Pair replay telemetry with a unique run. Verify loaded identity and snapshot. Preserve preexisting outputs and roll back only owned files on failure. Run `ToolReplayEvidenceTests`. |
| DJ-26 | #1665 | Fail a requested model gate when the actual serving loader rejects a checkpoint or its required assistant. Assert work ran. Run `ClusteredHeadAdmissionTests`. |
| DJ-29 | #1666 | Check corpus license at a pinned source revision and propagate validation exclusions across dependencies. Test aliases and unknown repositories. Run `FrontierMathLeanCorpusSplitAndCLITests`. |
| DJ-29 | #1358 | Require evidence of fair paired openings before promotion. Reject duplicate tiers regardless of order. Run `DraughtsSPRTLadder1358Tests`. |
| DJ-25 | #1367 | Stage each expert fold. If a later layer fails, compare every original weight and routing field after rollback. Run `SolverBTXUpcycling1367Tests`. |
| DJ-25 | #1420 | Include proposed write length in the rotating cache rollback decision. Compare branch rejection and continued decoding before and after wrap. Run `HybridDynamicTreeSpecTests`. |
| DJ-29 | #1421 | Count only visible tokens in reported acceptance after EOS. Keep raw attempted work separate and verify the serving path before claiming activation. Run `PHOTONSpeculativeStack1420Tests`. |
| DJ-24 | #1658 | Bound the expanded attention mask before allocation and validate span lengths, endpoints and ordering even through direct constructors. Run `SpecializerCoreTests`. |
| DJ-27 | #1658 | Bind tokenizer inputs to the pinned snapshot or its own blob directory. Test size limits with unrelated metadata below the cap. Run `SpecializerHardeningTests`. |
| DJ-29 | #1658 | Keep held-out documents distinct after normalization and segmentation. Require evidence for each reported gate. Run `SpecializerCoreTests`. |
| DJ-4 | #1597 | Compute free canvas positions for edges and nodes together. Check sparse deletions, additions, nonfinite coordinates and the minimum panel width. Run `ComposeCanvasLayoutTests`. |
| DJ-23 | #1597 | Await the actual store effects on success and failure. A fixed number of Task.yield calls cannot prove that the state has settled. Run `DistillationAndComposeStudio1597Tests`. |
| DJ-25 | #1670 | Probe the rendered prefix after control-token handling. Compare hit with hit and miss with miss across eviction. Measure same-shape greedy agreement and independently bound full-prefill KL. Run `PromptCacheRealModelParityTests`. |
| DJ-27 | #1665 | Keep account and directory names out of local run labels. Test the default initializer path and explicit replay identity with invalid revisions alongside a pinned hub snapshot. Run `ToolReplayEvidenceTests`. |
| DJ-6 | #1681 | Detach an old in-flight render on invalidation. An earlier completion must never clear a newer task. Assert that the first post-reset call misses and the next coalesces. Run `WaveH8AuditRegressionTests`. |
| DJ-23 | #1681 | Use buffered signals or one actor to register and release a waiting task. Check both orders around invalidation without a gap between observing and registering. Run `WaveH8AuditRegressionTests`. |
| DJ-23 | #474 | Save the actual parallel snapshots separately from the references. Replay the same binary in isolation, check shared application state and keep thresholds unchanged during triage. Run `AppVisualSnapshotTests`. |
| DJ-30 | #698 | Activate the same training suffix as the optimizer before differentiating MACaQ. Check each scale and bias gradient and restore inference mode. Run `PVContinuousUnfreezeTests`. |
| DJ-6 | #1658 | Check the scoped lifetime of the validation adapter through rollback and the expiration of an independent public overlay. Run `SpecializerTinyModelE2ETests`. |
| DJ-29 | #1658 | Verify seeded initialization with stable layer ordering in fresh processes. Compare every adapter tensor and the held-out decision. Run `CorpusAdapterSeedTests`. |
| DJ-24 | #1592 | Check H-Net dimensions, nested head counts, zero-width disabled MLPs and null defaults in both importers. Run `HNetLayoutAdmissionTests`. |
| DJ-1 | #1618 | Distinguish standard affine weights from learned codebooks, custom projections and unsupported scales before drawing a weight map. Run `ScultaMetalTests`. |
| DJ-4 | #1618 | Test relative model paths in direct and Compose commands with an overlapping cache entry. Run `ScultaTests`. |
| DJ-4 | #1619 | Make an attachment-only follow-up after an empty reply and keep the model ID given only in the first stream frame. Run `ScultaChatTests`. |
| DJ-6 | #1619 | Reject camera key repeat after resetting the view, losing focus or releasing Option until the next key press. Run `ScultaPreviewTests`. |
| DJ-3 | #1597 | Keep async/throwing calls out of `#expect` short-circuit RHS operands and always write the outer Testing `await` on async `#expect(throws:)`. Run `Vikado1688Tests`. |
| DJ-7 | #1597 | Guard against detached git `HEAD` size check blind spots inside `jj` workspaces by validating the real working-copy SHA and exact EN/RU `Localizable.strings` key parity (`plutil -lint`). Run `Wave17StudioVisualTests`. |
| DJ-27 | #1673 | Persist reservation and recovery receipts before dispatch, reject lexical active-checkpoint selection on restart, and verify verified receipt metadata. Run `DistillationRun1673Tests`. |
| DJ-6 | #1673 | Keep runs completed without manifest pollable and reconnectable (`isTerminalForPolling`), and reject stale provider updates to completed manifests. Run `DistillationRun1673Tests`. |
| DJ-6 | #1675 | Read atomic model epoch in telemetry and surgery, return `.uncertainReconcileRequired` after bounded retries on lost acks, and preserve lower-overlay undo metadata during gate checks. Run `ProObservability1675Tests`. |
| DJ-24 | #1675 | Use saturating arithmetic for dropped sample counts and probe worst-case serialized empty-feed budgets before activation. Run `ProObservability1675Tests`. |
| DJ-29 | #1676 | Require a reconciled evidence chain with revision-matched observed samples (no count-only or missing-history passes, no HARC-miss passes) and clear prior success when verification inputs change. Run `AuditCenter1676Tests`. |
| DJ-28 | #1677 | Reuse authoritative `BasaltEnvs` chess/draughts engines and require model-bound campaign receipts keyed by `(model, owner, sourceEpoch)`. Run `LabsCampaign1677Tests`. |
| DJ-6 | #1677 | Guard Labs refreshes with monotonic `refreshGeneration` and clear superseded fetch loading flags on invalidation without replacement or session reset. Run `LabsCampaign1677Tests`. |
| DJ-6 | #1687 | Preserve confirmed channel receipts (`.sent`/`.failed`) during concurrent reconciliation and merge recovery, distinguishing write errors from absent entries. Run `Postiz1687Tests`. |
| DJ-27 | #1687 | Validate ledger reservation headroom and receipt version arithmetic so reservations never break reads, and never `chmod` pre-existing parent directories. Run `Postiz1687Tests`. |
| DJ-24 | #1688 | Reject duplicate asset IDs without `Dictionary(uniqueKeysWithValues:)` traps, clamp progress before integer formatting, and handle nonfinite timeout and progress values safely. Run `Vikado1688Tests`. |
| DJ-27 | #1688 | Use a SHA-256 hashed staged filename to prevent identifier aliasing (`a.b` vs `ab`), isolate provider job IDs by owner, and verify local bytes before marking verified. Run `Vikado1688Tests`. |
| DJ-29 | #1690 | Seal remote corpora only against verified source identity and exact split/task columns, require identity for research-mode exclusions, and reset web corpus forms on account switch. Run `GlobalCorpus1690Tests`. |
| DJ-6 | #1777 | Enforce pre-handoff cache ownership so KVCache and GDN mutations finish strictly before speculative consumer handoff under TSan. Run `Wave31R2AuditRegressionTests`. |
| DJ-13 | #1777 | Enforce partial update trace invalidation by wrapping `Module.update(modules:)` overrides in `do/catch` calling `invalidateCompiledTraces()` on both return and throw paths. Run `Wave31R2AuditRegressionTests`. |
| DJ-17 | #1777 | Verify logits priming and nonzero drafts (`draft_tokens > 0`) on speculative and DFlash paths in unit tests and Pre-Merge Gate C. Run `Wave31R2AuditRegressionTests`. |
| DJ-16 | #1775 | Share one contained local inventory across cache listings, orchestrator, and REST so external symlinks cannot escape size/mtime aggregation and nested edits propagate. Run `LocalModelListTests`. |
| DJ-29 | #1831 | Enforce `max_tokens` and `max_completion_tokens` thinking budgets symmetrically across regular and SSE completions and verify visible stop within budget on real thinking models at Pre-Merge Consolidated Branch Gate C. Run `ChatCompletionsThinkingBudgetTests`. |
| DJ-24 | #1821 | Replay real safetensors shard headers before freezing model parameter shapes and bind `KVCacheGeometry` estimates directly to live `cache.state.nbytes` witnesses. Run `W45HYV4FlashDFlyCheckpointTests` and `KVCacheGeometryTests`. |
| DJ-25 | #1821 | Register custom `KVCache` wrappers across all 4 classification sites (`HybridPrefixSnapshot`, `PromptCacheDiskStore`, `HybridTailCheckpointSupport`, `RecurrentStateInspector`) and cache sparse indexer state across incremental decode with `#228` exact parity. Run `W45HYV4FlashCompressedIndexerTests` and `TinyModelFixtureTests`. |
| DJ-2 | #1779 | Derive distinct sorted `groupSizes` from physically present packed layers on mixed-group checkpoints (omitting misleading scalar `groupSize`) while keeping uniform models backward-compatible. Run `W46MACaQIndexInspectionTests`. |
| DJ-3 | #1802 | Replace KeyPath predicates inside `#expect(...allSatisfy(\.prop))` with explicit closures (`{ $0.prop }`) for Swift 6.4 strict Testing macro expansion. Run `W46MACaQVQHessianLDLQTests`. |
| DJ-29 | #1492 | Run the production writer into scratch, load with the pinned Python evaluator, compare all tensor keys/shapes/dtypes/digests, reject missing `scb_meta` `numel`, and assert positive post-shift targets (`act > 0`) per sampled row before launching GPU training. `PHOTONSpeculativeStack1420Tests` covers Swift speculative serving only. |

## 4. Checklists by Stage

Run `swift scripts/defect_journal.swift checklist --stage <stage>` to print or emit JSON for any stage below.

### Stage 1: Spec / Issue Review (`spec-review`)
- [ ] **DJ-1**: Explicit support matrix for quantization modes (`affine`, `mxfp4`, `mxfp8`, `nvfp4`, `nf4`, `macaq-lv`, `sinq`, `precision: .source`), `bias != nil`, and non-unit `scale` / `loraAlpha`.
- [ ] **DJ-2**: Shared seam protocols/types, native `config.json` keys, and `KVCacheGeometry` absorbed MLA/hybrid layer schedules frozen up front (single helper/format converter instead of per-worker copies).
- [ ] **DJ-4**: Complete `#546` surface list named (`QuantizationTarget`, CLI flags, Compose schema, REST, MCP, BasaltApp + EN/RU L10n, and conflict/refusal rules).
- [ ] **DJ-3 / #228**: Real acceptance criteria specify `TinyModel.Family` parity gates and objective M4 Pro real-model GO/NO-GO thresholds.
- [ ] **DJ-7**: Workspace ownership and file boundaries partition cleanly for `jj` parallel execution.
- [ ] **DJ-14**: Untrusted code-execution, subprocess sandboxing, container hardening (`--pull=never`, `--cap-drop=ALL`, scrubbed `environment`), audio sample-rate/amplification bounds, fail-closed allowlists, and exact-before-prefix route limits are specified up front.
- [ ] **DJ-15**: Untrusted JSON/GraphQL nesting/visit/field caps, duplicate-key handling (`OrderedJSON`), strict schema-to-`Decodable` guard contracts, and strict weak ordering comparators are specified up front.
- [ ] **DJ-16**: Allowed-root path containment, pre-decode image/header allocation bounds, throwing numerical solver contracts, and non-conforming `-inf`/`nan` JSON serialization are specified up front.
- [ ] **DJ-17 / DJ-18**: Non-AR-text `skipsTeacherForcedProbe` registration, `withBasaltForwardProbe` + `PromptCache` hybrid hooks, contained HF `snapshots->blobs` symlink validation, checkpoint-wide Conv2d NCHW/OHWI inference, and real-task visual/domain Gate C acceptance criteria are specified up front.
- [ ] **DJ-19..DJ-22**: Cross-prompt KV isolation, combined `PrefixCache + Speculative + ThinkingBudget` parity, deny-by-default auth & multimodal SSRF bounds, grammar DFA/recursion DoS caps, single-source CLI/config & centralized `ENV` reader, `64-bit` Metal MoE offsets, `metalfe` NAX canary, and shard-before-load cluster contracts are specified up front.
- [ ] **DJ-23**: Unique `AGENT_NAME` assigned per parallel worker for `bus run`, cross-slot REST routes and public type/signature table frozen before fan-out, cooperative async test synchronization (zero busy-spin loops), dynamic PEM header construction for test fixtures, and Consolidation-First plan (workers skip local cold `Cmlx` builds and run static scripts only; coordinator runs ONE consolidated build+test on warm `.build`).
- [ ] **DJ-24–30**. Specify admission budgets (verified against live `cache.state.nbytes`), real safetensors shard-header replay, 4-site custom `KVCache` registration, failure atomicity, model and session identities, actual score controls, Pre-Merge Consolidated Branch Gate C, ownership of test files, outer Testing `await` / closure-predicate rules, and verified remote-source identities.

### Stage 2: Code / PR Review (`code-review`)
- [ ] **DJ-1**: All format/precision/bias/scale combinations handled uniformly (`encodeQuantizedTarget`, unscaled sparse export, biased `.mxfp4`/`.mxfp8`/`.nvfp4` in `resolveBase`, `dequantizeWithGlobalScale`, no direct `.weight` reads on potentially quantized `Embedding`, converter fast paths require `recipe == .rtn && !qatRefine`, odd-width `uint16` codebook packs preserve dtype, `SwitchLinear` masks `bias` on invalid expert indices, re-freeze `Quantized` + `NF4Linear`/`NF4SwitchLinear` via `reFreezeQuantizedModules` after `model.unfreeze()`, validate `[numExperts]` `global_scale` & `0..<E` presence, handle both PyTorch NCHW and MLX NHWC checkpoints).
- [ ] **DJ-2**: Zero duplicate `if linear.mode == .affine` branches, bidirectional key/prefix resolution (`path`, stripped, `"language_model."` including `group_size` overrides), verified native loader `config.json` keys (`"qtip_quantization"`, `"qat_static_activations"`, `"quantization_config"`), `KVCacheGeometry` absorbed MLA + `full_attention_layers`/`linear_attention_type` layer schedules, updated converter/native-loader paths, shared `encodeWithBOS` helper, and shared FP32 `fuseWeightNorm`.
- [ ] **DJ-3**: No `@ParameterInfo` direct assignment crashes, safe `stopGradient` sqrt epsilons, `train(true)` + `defer` (and `train(false)` in inference-kernel parity tests), pad `valueAndGrad` training sequence batches to width `>= 8` with `mask == 0` on padded slots, enforce FP32 & head-aware sliding checks plus remainder scratch bounds on prefill (`stepSize=1024`), keep new custom Metal kernels opt-in until real-model wall-time beats stock unfused on target GPU, preserve logical `.pathExtension` before `.resolvingSymlinksInPath()` on extensionless HF blobs, `O_NOFOLLOW` + `fstat(S_IFREG)` + safe path segments before reads/deletes, `startIndex`-safe `Data` slicing & `ensureRemainingBytes` before `reserveCapacity`, streaming shard compaction (no 2x RAM buffer), exclude `model-mtp.safetensors` sidecars, never restore sparse `ArraysCache` via `.state = ...`, EXIF + per-axis image bounds + per-image `eval`, `BasaltHTTPServer.http1()`, and Swift Testing outer `await` on async `#expect(throws:)` (no `await`/`try` on short-circuit RHS of `#expect`).
- [ ] **DJ-4**: CLI/Compose/MCP options propagate resolved scales/seeds end-to-end without deprecated Optional `@Option` defaults (`var x: T? = ...`); audit BOTH `APIKeyAuthenticator.adminExactPaths` and inline privileged fields (`xray_trace: true`); sync `JSONNestingLimitMiddleware.bodyLimit(for:)` with every controller; validate caller preconditions before profile prompt synthesis; fail-fast feature-flag checks before loading weights; `0o700` dirs / `0o600` regular files; validate safe path segments & YAML scalars; trim holdout IDs & check symlinks; local JSON editor turns preserve special tokens (`skipSpecialTokens: false`), strip `<think>` + `<|channel>thought`, and evaluate pending stream reasoning before `.metadata`/cancellation.
- [ ] **DJ-5**: Step-0 guards (`stepCount > 0`), `gradAccumSteps > 1` parity, `Double` stats precision (filtering non-finite inputs), `p > 0` + `NaN`-preserving KLD (`0 * -inf != 0.0`), cast to `.float32` BEFORE `l2Normalized()` and audio/STFT/GRN/AdaIN/causal-attention, apply `* log2(e)` only AFTER max-subtraction in Metal softmax, clamp non-NaN `log_g` (`[-120, 0]`) before subtraction in WY scan, use `maximum(sqrt(sumSq), 1e-12)` (not `sqrt(sumSq + 1e-12)`), keep DKE anchor/threshold margins above background noise, suffix-match multi-token `endTokenSequences` without leaking closing nudge onto answer token 0, guard empty `[0, K]` tensors, materialize (`eval`) random-init trainable modules with explicit `MLXRandom.key` before `vjp`, preserve pre-mutation argmax before in-place residual zeroing.
- [ ] **DJ-6**: Post-`await` state/epoch/adapter re-checks, monotonic epoch/generation tokens on LRU/eviction stores (never `count`-only checks like `SemanticCacheStore.setCoarseIndex`), `withTaskCancellationShield` teardown & rollback for `WiredMemoryTicket`/leases/admissions/overlays/adapters, share one shielded drain `Task` for concurrent `finish()`, `consuming close()`, never re-read shared source after `clonefile` (map private clone + `chmod 0o600`), keep speculative hooks open through `MambaCache` replay (`prepareSpeculativeReplay`), atomic `modelEpoch` reads + bounded reconciliation retries, `isTerminalForPolling` for completed-without-manifest runs, `refreshGeneration` + `isLoading` cleanup on superseded fetches, confirmed channel receipt preservation on concurrent merge, and zero banned primitives (`#300`).
- [ ] **DJ-7**: Zero comments (`check_no_new_comments.swift`), size/CCN limits checked against the real `jj` working-copy SHA (never detached `git HEAD` at `@-`), exact EN/RU `Localizable.strings` key parity (`plutil -lint`), `swift scripts/defect_journal.swift scan --vcs jj` clean, journal `.basalt/defect-journal.jsonl` gitignored, and skill/checklists updated after consolidated PR merge.
- [ ] **DJ-8**: Unicode-safe String slicing — never reuse `Range<String.Index>` from `.lowercased()` on the original `String`; use `.caseInsensitive` `range(of:)` anchored on the original `String`.
- [ ] **DJ-9**: Spawned `Basalt serve` scripts redirect stdout/stderr to a log file or `/dev/null` (no undrained `subprocess.PIPE` or `Pipe()`) and call `terminate()` + `wait()` before reading diagnostics.
- [ ] **DJ-10**: Safety/collapse guards fail closed (never `try? -> nil` returning `false`/"OK"), and every parameter/adapter swap inside `withCachedInference` invalidates `QATAdapterLinear` inference caches.
- [ ] **DJ-11**: Benchmark/gate scripts use the canonical directory GPU lock (`/private/tmp/basalt-gpu.lock` via `mkdir` + `owner` PID file, never `open("w")` + `flock`), isolate child `BASALT_GPU_LOCK` when spawning `swift test`, and never call `exit(...)` inside a scope that registered `defer` cleanup.
- [ ] **DJ-12**: Zero `Mirror(reflecting:)` closure casts (`.value as? (...) -> ...`), monotonic `UInt64` generation IDs instead of `ObjectIdentifier` content keys on mutable cache nodes, and templated pointer params or guaranteed `>= 8`-element buffers in MLX `metal_kernel` C++ helpers.
- [ ] **DJ-13**: `LMOutput.state` threaded across prefill/warmup/decode loops (`MLXVLM.Qwen35`), per-layer `[String]` path resolution (no retained `[(_, Module)]` across 26B–35B layer swaps), `root.invalidateCompiledTraces()` after every `update(modules:)` swap, and live module + tensor handle freshness verification before temporary swaps.
- [ ] **DJ-14**: Code-execution endpoints/tools default fail-closed (`allowCodeSandbox: Bool = false`) + HITL-gated, reject caller image overrides and empty test harnesses, harden containers (`--pull=never`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit`, `--read-only`, `--init`), set scrubbed `process.environment` + bounded pipes + immediate stop/`-pgid` escalation on timeout/cancel (never blocking concurrency threads in `readDataToEndOfFile()`), bound audio sample rates (`8_000...192_000` Hz) & output samples, fail closed on empty allowlists, and check exact route limits before prefix paths.
- [ ] **DJ-15**: Never pass JSON scalars to `JSONSerialization.data(withJSONObject:)`, never call `Dictionary(uniqueKeysWithValues:)` on `OrderedJSON.object` members or untrusted keys, bound GraphQL/JSON/regex/combinator parsing before execution (including lexical nesting pre-scan, `InlineFragment` depth/field count, mutation root-field cap, and no `(try? encoder.encode(...)) ?? Data()` silent HTTP 200), match JSON Schema guard clauses to `Decodable` fields, and keep `.sort` comparators exact strict weak orders (no `epsilon > 0`).
- [ ] **DJ-16**: Enforce pre-open root containment + `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `fstat(S_IFREG)` on external artifact/head paths, pre-allocation header bounds on checkpoints (`<= 512 MiB`) and images (`CGImageSourceCopyPropertiesAtIndex` + EXIF orientation before decode), throwing numeric solvers without `try?` silent fallbacks or doubled IS kernel weights, and `.convertToString` non-conforming float encoding on log-prob/circuit JSON endpoints.
- [ ] **DJ-17**: Distinct `MLXArray` instances per `@ParameterInfo` (zero shared-instance aliasing), `stopGradient` weight snapshots, `ModelProbe` `text.count >= 2` / `rawLogits.size > 0` guards + `skipsTeacherForcedProbe`, `withBasaltForwardProbe` + `cacheIsHybrid` wiring, and contained HF Hub `snapshots->blobs` symlink validation.
- [ ] **DJ-18**: Checkpoint-wide 4D Conv2d NCHW/OHWI layout inference (never skipping transpose solely on `metadata["format"] == "mlx"`), component-scoped MACaQ/VAE manifest remapping, pre-scaled Metal E8M0 kernels (`max_abs < 1.0f` by `16.0f`, `v / sc` without `1.0f / sc`), exact E2M1 round-half-to-even, 3D MoE MACaQ GGUF untransform, `saveDType` `pre_scale` rounding, and `w4a4`/`w4a8` fallback coverage.
- [ ] **DJ-19..DJ-22**: Atomic validate-before-mutate settings, `thinking_budget <= max_tokens`, `Origin` check on local privileged routes, `ffmpeg -nostdin` / non-interactive shells, `MLX.Memory.clearCache()` on unload/swap + GDN scratch accounting, 2-secret KV isolation, SSE disconnect cancellation, deny-by-default auth + multimodal SSRF validation, GBNF/JSON-Schema DFA/depth/timeout caps, 64-bit Metal `ulong` offsets, and centralized `ENV` config reader (zero scattered `ProcessInfo.environment` lookups).
- [ ] **DJ-23**: Unique `AGENT_NAME` per parallel worker on `bus run`, cross-slot REST routes & public types match the frozen spec table, zero busy-spin async `while` loops without `await`/timeout, synthetic test PEM headers constructed dynamically so `scripts/security_audit.sh` passes cleanly, and consolidated multi-worker PR built/tested once on warm `.build` (zero N-way cold `Cmlx` thrashing).
- [ ] **DJ-24–30**. Trace every admission and restore path through failure; verify real safetensors header replay, live `cache.state.nbytes` geometry witnesses, 4-site custom `KVCache` registration (`HybridPrefixSnapshot`, `PromptCacheDiskStore`, `HybridTailCheckpointSupport`, `RecurrentStateInspector`), physical-tensor mixed-group `groupSizes` inspection, `#expect(allSatisfy)` explicit closures, symmetric `max_tokens`/`max_completion_tokens` thinking budgets (regular + SSE), typed errors, crash-safe reservation-before-dispatch and SHA-256 staged file publication, atomic model epoch and confirmed channel-receipt merges, session commits, tie order, reconciled evidence chains, complete response scoring and gradient inputs.

### Stage 3: Post-Model / Real-Model Gate C Checks (`post-model`)
- [ ] **DJ-1 / DJ-3 (`basalt-model-runs`)**: Run Release binary sequentially under GPU lock across >= 2 families + Gemma 4 (e.g. `GigaEdge-LLM`, `LFM3-1.7B-MLX-4bit`, `Raon-1-nano-mlx`, `Nemotron-3-Nano-4B`, `gemma-4-12B-it-qat-4bit`) using HF symlinks cleanly, verifying Gemma 4 explicit `<bos>` scoring and `<|channel>thought` / Qwen `<think>` stripping.
- [ ] **DJ-1 / DJ-4**: Exercise real non-default recipes (`--dora --qad`, `--qarl`, `mxfp4`/`mxfp8`/`nvfp4` with `bias != nil`, `nf4` revert, non-unit `--adapter-scale`, `--sinq`, `serve` + `X-Basalt-*` headers) and verify `models inspect --json` `intact: true`.
- [ ] **DJ-3 / Telemetry**: Capture `/api/v1/stats`, `/v1/telemetry/frontier`, and `models inspect --json` (`total_non_finite_count == 0`, no recurrent saturation, sane `kv_cache_bytes` matching absorbed MLA/linear geometry rather than falling back to multi-GiB full GQA, low `vm_stat` swapouts under streaming, sane TTFT/tok/s), verify baseline vs method perplexity/metrics run on the identical forward kernel path (no batch-`qmm` vs single-token-`qmv` comparison drift on quantized checkpoints), and confirm new Metal kernels beat unfused wall-time before enabling by default.
- [ ] **DJ-4**: Verify negative paths (non-admin virtual keys on `/v1/models/compose` & `/v1/xray/tokens`, oversized bodies, disabled experimental flags) return clean HTTP 400/403/413 or CLI exit 64 refusals without traps or weight mutations.
- [ ] **DJ-9 / DJ-11**: Confirm every benchmark/gate script launching `Basalt serve` redirects stdout/stderr to log files or `/dev/null`, acquires `/private/tmp/basalt-gpu.lock` as a directory (`mkdir` + `owner`), isolates child `BASALT_GPU_LOCK` when spawning `swift test`, and never calls `exit()` inside a `defer` cleanup scope.
- [ ] **DJ-14 / DJ-15**: Confirm code-sandbox endpoints remain fail-closed (`allowCodeSandbox == false`) by default, audio endpoints reject out-of-range sample rates and amplification bombs, and malformed/deeply-nested GraphQL/JSON payloads return clean 4xx refusals without traps or silent empty 200 responses.
- [ ] **DJ-16**: Verify SSD-streamed Engram PLE `[1]` placeholder views and `Qwen4GDNCache` checkpoints pass real-model Gate C, `/v1/xray/*` endpoints appear in `/api/v1/openapi.json` and serialize `-inf`/`nan` cleanly, and outside-root/oversized head paths return structured 400/413 errors.
- [ ] **DJ-17 / DJ-18**: Run real-task visual/domain Gate C (never HTTP 200 smoke alone): image→scene-graph/OCR (`Mirage`/VLMs), real VAE image decode (`Ideogram-4.6`, `Kandinsky-ImageSR-2.0`), 3D VAE video (`LTX-2.5`), audio waveform (`Magenta-RT3`), masks (`SAM3`/`SAM3DBody`), U-Net topological layer order + non-zero `start_latent` (`PHOTON`), and 2-turn `Model X-Ray (Glass-Box)` `kv_inspect` + `trace_run` on every new model family.
- [ ] **DJ-19..DJ-22**: Assert active Metal GPU execution + `native_kernel_status` fusion hits (zero silent CPU/unfused fallback), log macOS/Xcode/`metalfe` version + pass 1-token NAX-vs-stock parity canary, run `8+` concurrent request Metal stress + `> 2,048`-step quantized decode + `temp == 0` repeatability, verify `B == 1` fast-path parity and speculative context sweep (`1K..32K`), and confirm VLM image-logit impact + MLX structured output constraint.
- [ ] **DJ-24–26, DJ-28–29**. Run Pre-Merge Consolidated Branch Gate C on the consolidated Release build before merging any wave PR; verify both `max_tokens` and `max_completion_tokens` (regular + SSE) on thinking models, `basalt models inspect --json` on real converted mixed-group checkpoints, checkpoint round-trip through pinned evaluator loaders before GPU training, and record revision, compatible and refused paths, full logits or token IDs, independent fork behavior, stored and ephemeral writes, denominators and skips.

### Stage 4: Test Methods Audit (`test-methods`)
- [ ] **DJ-1**: Parameterized matrix covers non-unit `scale` (`2.5`), `bias != nil` on `.mxfp4`/`.mxfp8`/`.nvfp4`/StaticW4A8 + invalid MoE indices `[-1, E]`, `precision == .source`, quantized `Embedding` + `NF4Linear`/`NF4SwitchLinear` `revert()` freeze state, odd-width `uint16` packing, both PyTorch NCHW and MLX NHWC layouts, extensionless HF symlink blobs, and read-only `0o400` CoW files.
- [ ] **DJ-5 / DJ-8 / DJ-10 / DJ-12 / DJ-13**: Includes `step == 0` initialization/rebalance tests, `gradAccumSteps > 1` parity, `train(false)` on inference-kernel parity suites, empty `[0, K]` & `NaN` inputs, zero-row gradient `NaN` checks, `0 * -inf` KLD edge cases, FP16 high-norm L2/audio/STFT overflow, `-Float.greatestFiniteMagnitude` Metal additive masks & `-INFINITY` `log_g`, Unicode `İ` & `"The of ..."` slicing (`DJ-8`), fail-closed collapse errors & QAT inference-cache invalidation on weight swaps (`DJ-10`), monotonic `UInt64` cache generation IDs & `< 8`-element `metal_kernel` inputs (`DJ-12`), `LMOutput.state` threading & live module/tensor-handle bypass on module swap and in-place parameter update (`DJ-13`), non-zero `Data` slice `startIndex`, forged `.npy`/`BQRF` headers, and speculative residual collapse + sparse `ArraysCache` / `MambaCache` replay.
- [ ] **DJ-6**: Zero `Task.sleep` in `Tests/`; uses injected `Clock`, deterministic continuations, count-preserving LRU epoch invalidation tests, ST-0024 `--maximum-repetitions 5..10 --repeat-until fail`, concurrent `finish()` / cancellation rollback tests, and pure-CPU `--sanitize=thread` with anchored module and suite selectors. Verify the selected suites and a nonzero test count.
- [ ] **DJ-4**: Assert actual resolved config/telemetry/artifact values, admin middleware & inline-flag (`xray_trace`) refusals, path-traversal/YAML/holdout isolation refusals, and mutual-exclusion conflict matrices (not just exit `0`).
- [ ] **DJ-14 / DJ-15**: Test fail-closed code-sandbox defaults, empty-harness & image-override refusals, scrubbed `Process` env + timeout/cancel `-pgid` cleanup, audio sample-rate/amplification caps, empty-allowlist refusals, JSON scalar & duplicate-key (`OrderedJSON`) handling, deeply-nested/fragment/mutation-flood GraphQL refusals, guard-clause `Decodable` round-trips, and strict-weak-order sorting invariants.
- [ ] **DJ-16**: Test symlink/out-of-root/FIFO rejection before open, pre-decode `1x16385` image & EXIF 1..8 orientation bounds, non-finite WLS/Shapley error propagation, Pearl `do()` zero-weight branch normalization, non-conforming `-inf` JSON encoding, and SSD `[1]` placeholder + `Qwen4GDNCache` MTP parity on `TinyModel.make(.qwen4Moe)`.
- [ ] **DJ-17 / DJ-18**: Test distinct `@ParameterInfo` mutation isolation across `Module.update`, `ModelProbe` empty-logit guards, `withBasaltForwardProbe` + 2-turn `PromptCache` reuse, contained HF `snapshots->blobs` symlink resolution, ambiguous `[128, 3, 3, 3]` Conv2d layout inference under `format == "mlx"`, Metal E8M0 `1e-37`/`1e35` activations + all 7 E2M1 midpoints vs `MLX.quantized`, 3D MoE MACaQ GGUF parity, and sparse `PHOTONLevelCache` `state`/`metaState` round-trips.
- [ ] **DJ-19..DJ-22**: Test 2-secret concurrent KV cache isolation (`SECRET_A`/`SECRET_B`), combined `PrefixCache Hit + Speculative/MTP/DFlash + ThinkingBudget` parity, `RotatingKVCache` multi-token SWA eviction, SSE client-abort zero-zombie cancellation, tight KV-budget (`16 MB`) non-corruption, GBNF/JSON-Schema DoS depth/state/timeout refusals, deny-by-default auth + SSRF refusals, tool calls inside/outside `<think>`, canonical text-block vs string prompt-cache hash parity, and centralized env-reader gate test.
- [ ] **DJ-23**: Async tests use continuations or bounded `await`/timeout (zero busy-spin loops), synthetic PEM fixtures construct header markers dynamically without tripping `scripts/security_audit.sh`, and parallel `bus run` invocations use unique per-worker `AGENT_NAME`.
- [ ] **Coverage & Hygiene**: `check_changed_coverage.swift >= 60%`, 0 `XCTestCase`, 0 global `MLXRandom.seed`, 0 comments.
- [ ] **DJ-24–30**. Include malformed and positive controls, failed writes, retry and branch tests, duplicate-asset/nonfinite-timeout/SHA-256-filename isolation, outer `await` Swift Testing checks, complete responses and ten repetitions with a temporary-directory inventory.
