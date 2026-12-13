---
name: metal-kernel-boost
description: Roofline-first Apple Silicon Metal 3.2/4 optimization skill for basalt with the Computable Hardware Roofline Optimum Protocol (`metal_boost_memory.py roofline`), Mandatory 12-Round Adversarial Kernel Audit Gate, persistent local memory (`.basalt/metal-boost-memory.jsonl`), Swift 6.4 + MSL 3.2/4 + Python 3.9+ examples, and safety gates (`#228`, `DJ-12`, `DJ-13`, `DJ-18`). Use whenever profiling slow decode or prefill on Apple Silicon, computing exact hardware roofline ceilings and stopping criteria, classifying bottlenecks via `/api/v1/stats` and `/v1/telemetry/frontier`, writing or auditing fused `MLXFast.metalKernel` / `x2metal` shaders, eliminating per-layer host syncs, accelerating quantized GEMV / `switch_glu` / block-diffusion / DiT attention, or recording kernel wins and dead-ends.
---

# Apple Silicon Metal Kernel Boost Skill (Roofline-First + 12-Round Audit + Persistent Memory)

Use this skill whenever optimizing inference throughput (`decode_tokens_per_second`, `prefill_tokens_per_second`, TTFT/ITL) on Apple Silicon in `basalt`. It combines:
1. **Computable Hardware Roofline Optimum Protocol** (`T_mem`, `T_compute`, `T_launch`, `T_roofline`, `TPS_max`, efficiency `eta`, headroom `1 / eta`, and deterministic stopping rules) executable via `metal_boost_memory.py roofline`.
2. **Five proven 2×–5× Apple Silicon Metal 3.2/4 boost patterns** with copy-paste-ready Swift 6.4 + MSL templates.
3. **Mandatory Basalt safety gates** (`#228`, `DJ-12`, `DJ-13`, `DJ-18`, and Zero Prefill Regression) plus the **Mandatory 12-Round Adversarial Kernel Audit & Fix Gate** required before any custom or `x2metal`-imported kernel enters `basalt`.
4. **Persistent local optimization memory** in gitignored `.basalt/metal-boost-memory.jsonl` via `.claude/skills/metal-kernel-boost/metal_boost_memory.py` so future agents never repeat dead-end kernel experiments.
5. **Cross-architecture transpiler alignment** for `#1308` (`x2metal`).

---

## 1. Computable Hardware Roofline Optimum Protocol

**Golden Rule: Never write Metal blind — and know mathematically when to STOP.** Writing a custom shader for a host-sync-bound model yields 0% speedup, and chasing custom MSL on a model already at `>= 85%` of the hardware roofline burns engineering time for `< 15%` theoretical gain.

### 1.1 Exact Hardware Roofline Equations

Compute the single-token (or single-step) hardware lower bound from active weights read, KV cache bytes read, FLOPs, kernel dispatches, and synchronous host barriers:

$$T_{\text{mem}} = \frac{W_{\text{active}} + S_{\text{kv\_read}}}{B_{\text{peak}}}$$

$$T_{\text{compute}} = \frac{\text{FLOPs}}{F_{\text{peak}}}$$

$$T_{\text{launch}} = N_{\text{dispatches}} \cdot L_{\text{disp}} + N_{\text{host\_syncs}} \cdot L_{\text{sync}}$$

$$T_{\text{roofline}} = \max\!\left(T_{\text{mem}},\, T_{\text{compute}}\right) + T_{\text{min\_launch}}$$

$$\text{TPS}_{\max} = \frac{1}{T_{\text{roofline}}}, \qquad \eta = \frac{T_{\text{roofline}}}{T_{\text{measured}}}, \qquad \text{Headroom} = \frac{1}{\eta}$$

- **$W_{\text{active}}$ (GB)**: active weight bytes read per generated token (for MoE, count ONLY `top_k` active experts + shared attention/embed/lm_head layers, not total checkpoint size).
- **$S_{\text{kv\_read}}$ (GB)**: KV cache bytes read per step (converted from MB as `kv_read_mb / 1000`).
- **$\text{FLOPs}$ (GFLOP)**: arithmetic operations per token/step (`~2 × active_params` for dense/MoE linear decode plus attention).
- **$I = \frac{\text{FLOPs}}{W_{\text{active}} + S_{\text{kv\_read}}}$ (FLOP/B)** vs hardware ridge point **$I^* = \frac{F_{\text{peak}}}{B_{\text{peak}}}$ (FLOP/B)**: when $I < I^*$, $T_{\text{mem}} > T_{\text{compute}}$ (memory-bound); when $I > I^*$, $T_{\text{compute}} > T_{\text{mem}}$ (compute-bound).
- **Apple Silicon dispatch & sync constants**: $L_{\text{disp}} \approx 6\ \mu\text{s}$ per Metal kernel dispatch; $L_{\text{sync}} \approx 250\ \mu\text{s}$ per synchronous CPU/GPU barrier (`.item()`, `eval()`, host routing).
- **$T_{\text{min\_launch}}$**: irreducible fused dispatch floor with $N_{\text{host\_syncs}} = 0$ and minimal fused dispatches $N_{\min} = \min(N_{\text{dispatches}}, 64)$ ($\approx 2$ fused dispatches per layer; override with `--min-dispatches` when layer count differs). Using $T_{\text{min\_launch}}$ rather than raw $T_{\text{launch}}$ keeps `T_roofline` honest so host syncs and unfused dispatch bloat never disguise real headroom.

### 1.2 Apple Silicon Chip Roofline Reference Table

All values use $L_{\text{disp}} \approx 6\ \mu\text{s}$ and $L_{\text{sync}} \approx 250\ \mu\text{s}$:

| Chip | CLI Key | $B_{\text{peak}}$ (GB/s) | FP16 $F_{\text{peak}}$ (TFLOP/s) | Ridge Point $I^*$ (FLOP/B) | Practical `85%` BW Wall (GB/s) |
|---|---|---:|---:|---:|---:|
| **M3** (10-core) | `m3` | `100` | `8.2` | `82.0` | `85` |
| **M3 Pro** (18-core) | `m3-pro` | `150` | `14.8` | `98.7` | `128` |
| **M3 Max** (40-core) | `m3-max` | `400` | `32.8` | `82.0` | `340` |
| **M4** (10-core) | `m4` | `120` | `9.2` | `76.7` | `102` |
| **M4 Pro** (20-core) | `m4-pro` | `273` | `18.4` | `67.4` | `232` |
| **M4 Max** (40-core) | `m4-max` | `546` | `36.8` | `67.4` | `464` |
| **M5** (10-core) | `m5` | `153` | `12.0`\* | `78.4` | `130` |

*\*M5 FP16 ALU shader baseline is `~12.0 TFLOP/s`; Metal 4 per-core Neural Accelerators raise dense matrix prefill throughput well above ALU peak, while decode remains governed by `B_peak = 153 GB/s`. Legacy/Ultra SKUs (`m4-ultra` `819 GB/s`, `m2-ultra` `800 GB/s`, `m2-max`/`m1-max` `400 GB/s`) are also supported in `metal_boost_memory.py`.*

### 1.3 Deterministic Decision & Stopping Loop

Run `metal_boost_memory.py roofline` before every optimization round and follow the strict priority order below:

```bash
python3 .claude/skills/metal-kernel-boost/metal_boost_memory.py roofline \
  --chip m4-pro \
  --active-weight-gb 1.8 \
  --kv-read-mb 32 \
  --flops-g 3.6 \
  --dispatches 260 \
  --host-syncs 0 \
  --measured-tps 111.7 \
  --json
```

| Priority | Condition | Regime (`dominant_bottleneck`) | Deterministic Action |
|---:|---|---|---|
| **1** | $\eta \ge 0.85$ (`headroom <= 1.18×`) | **`at_wall`** | **STOP kernel work.** Change $W_{\text{active}}$ instead (lower-bit quant, KV compression, MoE/PHOTON sparsity, or speculative decoding). |
| **2** | $N_{\text{host\_syncs}} > 0$ | **`host_sync_bound`** | **Eliminate host syncs first** (Pattern 1: GPU-resident LUT / `expertToSlot` + `MLX.compile`, zero `.item()`/`eval()` in decode). |
| **3** | Multi-step diffusion / block-diffusion / DiT (`--recompute-steps > 1`) | **`recompute_bound`** | **DualCache / Prefix-KV reuse / TeaCache** (Pattern 4 & Pattern 5) to cut redundant step recomputation. |
| **4** | Unfused dispatch overhead dominates (`T_launch >= 0.35 * max(T_mem, T_compute)` or reducible launch `>= 40%` of gap) | **`launch_bound`** | **Fuse ops** into single-dispatch `MLXFast.metalKernel` shaders + `MLX.compile` (Pattern 2). |
| **5** | $T_{\text{compute}} > T_{\text{mem}}$ ($I > I^*$) | **`compute_bound`** | **L2 / `simdgroup_matrix` tiling**, online-softmax flash attention, fused AdaLN (Pattern 5). |
| **6** | $T_{\text{mem}} \ge T_{\text{compute}}$ and $\eta < 0.85$ | **`memory_bound`** | **Cut HBM round-trips** via in-register dequant/WHT + vectorized `uint4`/`half4` GEMV (Pattern 3). |

**Mandatory Stopping Rule (Hard Halt):**
- **STOP** when **$\eta \ge 0.85$** (`stop_recommended == true`), **OR**
- **STOP** when **2 consecutive targeted optimization moves yield `< 3%` (`< 1.03×`) measured gain** (`--consecutive-small-gains 2`). Record every dead-end in `.basalt/metal-boost-memory.jsonl` and pivot to reducing $W_{\text{active}}$.

**Reference Basalt Roofline Profiles (M4 Pro `273 GB/s`, verified in `--self-test`):**
- **Lumine2 (`6.50 GB` active, `38.13 tok/s`)** → $\eta = 92.9\%$, headroom `1.08×` → **`at_wall` (`STOP`)** — do not write custom kernels; shrink $W_{\text{active}}$.
- **Qwen4 Tier B2 (`2.0 GB` active, `40` host syncs, `30.2 tok/s`)** → $\eta = 23.7\%$, headroom `4.21×` → **`host_sync_bound`** — Pattern 1 GPU LUT + `MLX.compile` first.
- **GigaChat3.1-10B-A1.8B (`1.1 GB` active, `900` unfused dispatches, `83.5 tok/s`)** → $\eta = 37.5\%$, `T_launch = 5.40 ms > T_mem = 4.10 ms` → **`launch_bound`** — fuse ops first.
- **FLUNG-8B (`8.8 GB`, `32` flow steps, `3.31 tok/s`)** → $\eta = 10.9\%$, headroom `9.20×` → **`recompute_bound`** — DualCache / Prefix-KV reuse + TeaCache first.

### 1.4 Read Persistent Memory & Live Roofline Telemetry First
Before proposing any kernel:
```bash
python3 .claude/skills/metal-kernel-boost/metal_boost_memory.py summary --model "<model-name>"
python3 .claude/skills/metal-kernel-boost/metal_boost_memory.py query --kind dead_end --model "<model-name>"
```

Run a Release benchmark against `basalt serve` (under `bus run --claim`, one model loaded at a time) and query both stats endpoints:
```bash
curl -s http://127.0.0.1:8080/api/v1/stats | jq .
curl -s http://127.0.0.1:8080/v1/telemetry/frontier | jq '{
  regime: .slo.regime,
  decode_tok_s: .slo.decode_tokens_per_second,
  prefill_tok_s: .slo.prefill_tokens_per_second,
  achieved_bw_gbps: .slo.achieved_memory_bandwidth_gbps,
  peak_bw_gbps: .slo.peak_memory_bandwidth_gbps,
  bw_util: .slo.memory_bandwidth_utilization,
  ttft_p50_s: .slo.ttft_p50_seconds,
  itl_p50_s: .slo.itl_p50_seconds
}'
```

### 1.5 Check Stock Reference (`mlx_lm` / Unpatched MLX Graph) First
Before writing a custom kernel, measure the stock MLX graph (or `mlx_lm.generate`) on the exact same quantized checkpoint and prompt length.
- If stock MLX is **faster** than Basalt, you have an architectural overhead, host sync, missing `MLX.compile`, or suboptimal dtype/layout — fix that first before writing MSL.
- If stock MLX matches Basalt and sits below `eta = 0.85` (or wastes bandwidth on extra passes), proceed to Section 2.

### 1.6 Consolidation-First Multi-Worker Execution Architecture
When optimizing multiple model families or issues in parallel on a single Mac, **never** run full Release builds, full TSan suites, or multi-model Gate C sweeps independently inside every isolated worker workspace:
1. **Worker Phase (`<= 2` concurrent Swift-compiling workers):** Each worker runs `metal_boost_memory.py roofline`, implements strictly scoped code/kernels, and verifies **only** fast incremental Debug build (`-warnings-as-errors`), targeted `--filter` `#228` parity tests, a short (`<= 30s`) isolated micro-bench proving the win, and static gates (`check_no_new_comments.swift`, `check_size_limits.swift`, `defect_journal.swift scan`).
2. **Consolidation Phase (1 shared PR workspace & 1 warm `.build/`):** Rebase the completed worker commits onto a single consolidated branch off `main@origin` (preferring an existing warm `.build/` workspace to avoid cold 400–500s Release rebuilds). Run **one** combined Debug/TSan verification, **one** `swift build -c release -Xswiftc -warnings-as-errors --product Basalt`, and **one** unified Gate C real-model sweep across all touched models and HF packs before opening the consolidated PR.

---

## 2. The 5 Proven 2×–5× Apple Silicon Metal Boost Patterns

All Swift 6.4 snippets below follow Basalt's strict Swift 6 concurrency and zero-comment rules (`CONTRIBUTING.md`).

### Pattern 1: GPU-Side Routing & Zero Host Sync (`2×–2.6×`)
- **When to use:** MoE expert streaming, top-K routing, or dynamic cache indexing where per-layer `.item()`, `eval()`, or Swift `Dictionary<Int, Int>` lookups stall the GPU command stream.
- **Basalt precedent:** Qwen4 Tier B2 MoE decode (`~30 -> 75+ tok/s`) by replacing CPU slot maps with a GPU-resident `expertToSlot` table + `MLX.compile`.
- **Rule:** Update `expertToSlot` only when residency changes (never per layer during decode), keep `slotIndices = expertToSlot[expertIndices]` on-device, and call `model.invalidateCompiledTraces()` (`DJ-13`) whenever the table or weights swap.

```swift
import MLX

package struct GPURoutedSlotTable {
    package private(set) var expertToSlot: MLXArray
    package let residentCount: Int

    package init(numExperts: Int, slotMap: [Int32]) {
        precondition(slotMap.count == numExperts)
        self.expertToSlot = MLXArray(slotMap)
        self.residentCount = slotMap.filter { $0 >= 0 }.count
    }

    package func mapExpertsOnGPU(_ expertIndices: MLXArray) -> MLXArray {
        expertToSlot[expertIndices]
    }
}

package final class CompiledMoEDecodeStep {
    private var compiled: (([MLXArray]) -> [MLXArray])?

    package init() {}

    package func invalidate() {
        compiled = nil
    }

    package func run(
        hidden: MLXArray,
        routerWeights: MLXArray,
        expertIndices: MLXArray,
        expertToSlot: MLXArray,
        body: @escaping ([MLXArray]) -> [MLXArray]
    ) -> MLXArray {
        if compiled == nil {
            compiled = compile(shapeless: false, body)
        }
        let outputs = compiled!([hidden, routerWeights, expertIndices, expertToSlot])
        return outputs[0]
    }
}
```

### Pattern 2: Single-Dispatch Fused Recurrence & Elementwise Kernels (`1.8×–3×`)
- **When to use:** Linear-attention / SSM / Gated DeltaNet / ShortConv decode (`T == 1`) where separate conv1d, SiLU, gating, outer-product state update, and RMSNorm launch 6–12 tiny kernels per layer.
- **Basalt precedent:** `qwen4_gdn_decode_step` (`Sources/BasaltInference/Models/Qwen4/Qwen4GDNMetalKernel.swift`), Mamba-2 SSM, and ShortConv.
- **Rule:** Keep per-head vectors in `threadgroup` memory, reduce with `simd_sum`, template pointer helpers (`template <typename P>`) for `DJ-12`, and fall back cleanly to the stock MLX graph when `Device.defaultDevice() != .gpu` or shapes are out of bounds.

```swift
import MLX

private let fusedRecurrenceStepMSL = """
    const uint head = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = sg * 32 + lane;
    threadgroup float shared_norm[8];

    const uint base = head * uint(D);
    float acc_sq = 0.0f;
    for (uint i = tid; i < uint(D); i += uint(TG)) {
        const float x_val = float(x[base + i]);
        const float g_val = float(decay[head]);
        const float prev = float(state_in[base + i]);
        const float next_s = fma(g_val, prev, x_val);
        state_out[base + i] = T(next_s);
        const float gated = next_s / (1.0f + metal::exp(-next_s));
        out_buf[base + i] = T(gated);
        acc_sq = fma(gated, gated, acc_sq);
    }

    float sg_sum = simd_sum(acc_sq);
    if (lane == 0) {
        shared_norm[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    if (sg == 0) {
        total_sq = (lane < uint(NSG)) ? shared_norm[lane] : 0.0f;
        total_sq = simd_sum(total_sq);
        if (lane == 0) {
            shared_norm[0] = metal::rsqrt(total_sq / float(D) + load_scalar(eps_buf, 0));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = shared_norm[0];
    for (uint i = tid; i < uint(D); i += uint(TG)) {
        const float v = float(out_buf[base + i]) * inv_rms * float(norm_w[i]);
        out_buf[base + i] = T(v);
    }
    """

private let fusedRecurrenceHeader = """
    #include <metal_simdgroup>
    #include <metal_math>

    template <typename P>
    inline float load_scalar(P ptr, int idx) {
        return float(ptr[idx]);
    }
    """

private let fusedRecurrenceKernel = MLXFast.metalKernel(
    name: "basalt_fused_recurrence_norm",
    inputNames: ["x", "decay", "state_in", "norm_w", "eps_buf"],
    outputNames: ["out_buf", "state_out"],
    source: fusedRecurrenceStepMSL,
    header: fusedRecurrenceHeader
)

package func fusedRecurrenceDecodeStep(
    x: MLXArray,
    decay: MLXArray,
    stateIn: MLXArray,
    normWeight: MLXArray,
    eps: Float
) -> (output: MLXArray, nextState: MLXArray)? {
    guard Device.defaultDevice() == .gpu,
          x.ndim == 2,
          x.dim(1) >= 32,
          x.dim(1).isMultiple(of: 32)
    else { return nil }
    let heads = x.dim(0)
    let dim = x.dim(1)
    let numSG = min(8, max(1, dim / 32))
    let tg = numSG * 32
    let outputs = fusedRecurrenceKernel(
        [x, decay, stateIn, normWeight, MLXArray([eps])],
        template: [("T", x.dtype), ("D", dim), ("NSG", numSG), ("TG", tg)],
        grid: (tg, heads, 1),
        threadGroup: (tg, 1, 1),
        outputShapes: [x.shape, stateIn.shape],
        outputDTypes: [x.dtype, stateIn.dtype]
    )
    return (outputs[0], outputs[1])
}
```

### Pattern 3: Quantized Fused GEMV / `switch_glu` + SIMD-Group Reductions (`1.5×–3×`)
- **When to use:** Memory-bound decode (`M == 1..4`) where an activation transform (RMSNorm, SiLU*Up, or MACaQ Walsh-Hadamard + channel `pre_scale`) feeds a 3/4-bit quantized GEMV or MoE `switch_glu`.
- **Basalt precedent:** `FusedTransformerKernels.rmsNormQuantizedMatmul`, `Qwen4DecodeKernelMSL` (`q4d_wht32` + `q4d_dot32_u4_tg`), and `MACaQStreamedSwitchLinear`.
- **Rule:** Never dequantize packed weights into a temporary FP16/BF16 tensor in unified memory. Perform the 32-lane WHT with `simd_shuffle_xor`, cache the transformed activation in `threadgroup float[]`, stream packed weights via coalesced `uint4` (`128-bit`) loads, unpack nibbles in registers with `fma`, and reduce across the simdgroup with `simd_sum`.

```cpp
#include <metal_simdgroup>
#include <metal_math>

inline float wht32_lane(float v, int lane) {
    for (int h = 1; h < 32; h <<= 1) {
        const float other = simd_shuffle_xor(v, ushort(h));
        v = other + (((lane & h) != 0) ? -v : v);
    }
    return v * 0.176776695f;
}

inline float dot8_q4(uint word, threadgroup const float* xp, thread float& xsum) {
    const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const float x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    xsum += ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
    float acc = float(word & 0xFu) * x0;
    acc = fma(float((word >> 4) & 0xFu), x1, acc);
    acc = fma(float((word >> 8) & 0xFu), x2, acc);
    acc = fma(float((word >> 12) & 0xFu), x3, acc);
    acc = fma(float((word >> 16) & 0xFu), x4, acc);
    acc = fma(float((word >> 20) & 0xFu), x5, acc);
    acc = fma(float((word >> 24) & 0xFu), x6, acc);
    acc = fma(float((word >> 28) & 0xFu), x7, acc);
    return acc;
}

inline float dot32_q4_u4(uint4 packed, threadgroup const float* xp, float scale, float bias) {
    float xsum = 0.0f;
    float dot = dot8_q4(packed.x, xp, xsum)
              + dot8_q4(packed.y, xp + 8, xsum)
              + dot8_q4(packed.z, xp + 16, xsum)
              + dot8_q4(packed.w, xp + 24, xsum);
    return fma(dot, scale, xsum * bias);
}
```

```swift
import MLX

package func fusedWHTQuantizedGEMV(
    _ x: MLXArray,
    preScale: MLXArray,
    packedWeight: MLXArray,
    scales: MLXArray,
    biases: MLXArray,
    kernel: MLXFast.MLXFastKernel,
    groupSize: Int
) -> MLXArray {
    let inDim = x.dim(-1)
    let outDim = packedWeight.dim(0)
    return kernel(
        [x.reshaped(1, inDim), preScale, packedWeight, scales, biases],
        template: [("T", x.dtype), ("K", inDim), ("G", groupSize)],
        grid: (32, 4 * ((outDim + 7) / 8), 1),
        threadGroup: (32, 4, 1),
        outputShapes: [[1, outDim]],
        outputDTypes: [x.dtype]
    )[0]
}
```

### Pattern 4: Prefix-KV Reuse & Compiled Block-Diffusion Refinement (`3×–5×`)
- **When to use:** Block-diffusion LLMs (`FLUNG-8B`, `LLaDA`, `LoopMDM`) that run `S` denoising steps (`S = 8..32`) per block of `B_blk` tokens while attending to a frozen prefix of length `L_prefix`.
- **Why it wins `3×–5×`:** Without prefix caching, each step projects and attends over `L_prefix + B_blk` tokens (`O(S * (L_prefix + B_blk)^2)`). Caching prefix K/V once per block shrinks each step's QKV projection and attention compute to `O(B_blk * (L_prefix + B_blk))`, and compiling the fixed-shape denoising step eliminates graph-rebuild overhead.

```swift
import MLX

package struct BlockDiffusionPrefixKV {
    package var keys: MLXArray
    package var values: MLXArray

    package mutating func commitBlock(blockK: MLXArray, blockV: MLXArray) {
        keys = concatenated([keys, blockK], axis: 2)
        values = concatenated([values, blockV], axis: 2)
    }
}

package func compiledBlockRefinementStep(
    activeTokens: MLXArray,
    timestep: MLXArray,
    prefix: BlockDiffusionPrefixKV,
    stepFn: @escaping ([MLXArray]) -> [MLXArray]
) -> MLXArray {
    let compiledStep = compile(shapeless: false, stepFn)
    return compiledStep([activeTokens, timestep, prefix.keys, prefix.values])[0]
}
```

### Pattern 5: L2-Tiled Prefill & DiT Attention / AdaLN Fusion (`1.5×–3×`)
- **When to use:** Long-context prefill with large head dims (`D = 256..512`, `FlashAttentionD512Metal` `#768`) where materializing the full `[H, Q, K]` score matrix blows Apple Silicon L2 cache, or DiT video/image generators (`LTX-2.5`, `Flux`, `Ideogram-4.6`) running 20–50 steps with slow-varying residual deltas.
- **Basalt precedents:** `FlashAttentionD512Metal` (online softmax tiling with auto-tuned chunk threshold so short prompts keep stock SDPA latency) and `TeaCacheState.relativeL1Distance` in `PhasedVideoRunnerActor`.

```cpp
inline void online_softmax_merge(
    thread float& m_prev,
    thread float& l_prev,
    float tile_max,
    float tile_sum,
    thread float& alpha_prev,
    thread float& alpha_curr
) {
    const float m_new = metal::max(m_prev, tile_max);
    alpha_prev = metal::exp(m_prev - m_new);
    alpha_curr = metal::exp(tile_max - m_new);
    l_prev = fma(l_prev, alpha_prev, tile_sum * alpha_curr);
    m_prev = m_new;
}
```

```swift
import MLX

package struct TeaCacheGate {
    package let threshold: Double
    package private(set) var accumulatedDelta: Double = 0
    package private(set) var previousModulated: MLXArray?
    package private(set) var cachedResidual: MLXArray?

    package init(threshold: Double) {
        self.threshold = threshold
    }

    package mutating func evaluate(
        step: Int,
        totalSteps: Int,
        modulatedInput: MLXArray,
        relativeL1: (MLXArray, MLXArray) -> Double,
        computeBlock: () -> MLXArray
    ) -> MLXArray {
        let mustCompute = step == 0 || step == totalSteps - 1 || previousModulated == nil || cachedResidual == nil
        if !mustCompute, let prev = previousModulated, let cached = cachedResidual {
            let delta = relativeL1(modulatedInput, prev)
            if accumulatedDelta + delta < threshold {
                accumulatedDelta += delta
                previousModulated = modulatedInput
                return cached
            }
        }
        accumulatedDelta = 0
        previousModulated = modulatedInput
        let fresh = computeBlock()
        cachedResidual = fresh
        return fresh
    }
}
```

---

## 3. Non-Negotiable Metal & Basalt Safety Gates

Every kernel PR MUST clear all five gates below before merge.

1. **Kernel Admission Rule (`#228`)**:
   - Every custom kernel or decode fast path requires a parity `@Test` against the stock MLX graph on a tiny fixture from `TinyModel.make(_:)` (`Tests/BasaltTests/Fixtures/TinyModels.swift`).
   - Exact equality for sampled token IDs and routed expert indices; explicit float tolerance (`maxAbsDiff`) for logits/weights; `model.train(false)` set; no `MockInferenceEngine` below `BasaltServer`.
   ```swift
   import BasaltInference
   import MLX
   import Testing

   @Suite("Custom Kernel Parity")
   struct CustomKernelParityTests {
       @Test func fusedMatchesStockGraphOnTinyModel() throws {
           let x = MLXRandom.normal([4, 64]).asType(.bfloat16)
           let decay = MLXArray([Float](repeating: 0.9, count: 4)).asType(.bfloat16)
           let stateIn = MLXRandom.normal([4, 64]).asType(.bfloat16)
           let normW = MLXArray.ones([64]).asType(.bfloat16)
           let eps: Float = 1e-6

           let fused = try #require(
               fusedRecurrenceDecodeStep(x: x, decay: decay, stateIn: stateIn, normWeight: normW, eps: eps)
           )
           let refState = (decay.reshaped(4, 1) * stateIn + x).asType(.bfloat16)
           let refAct = refState * sigmoid(refState)
           let refRms = rsqrt(mean(refAct * refAct, axis: -1, keepDims: true) + eps)
           let refOut = (refAct * refRms * normW).asType(.bfloat16)

           let maxDiff = abs(fused.output.asType(.float32) - refOut.asType(.float32)).max().item(Float.self)
           #expect(maxDiff < 1e-2)
       }
   }
   ```

2. **`DJ-12` — Metal `constant` Address Space (`< 8` Elements)**:
   - MLX binds `metal_kernel` input buffers with `< 8` elements to the Metal `constant` address space and `>= 8` elements to `device`.
   - Hardcoding `const device float*` in an MSL helper fails Metal shader compilation or corrupts reads whenever a small buffer (`eps_buf`, single-head scale, `B=1` index) is passed.
   - **Always** use `template <typename P>` on MSL helper pointer parameters OR pass guaranteed `>= 8`-element buffers, and include a `< 8`-element unit test!

3. **`DJ-13` — Compiled Trace Invalidation & `LMOutput.state` Threading**:
   - Call `root.invalidateCompiledTraces()` after EVERY `update(modules:)`, LoRA/adapter attach, weight overlay, or MoE slot-table swap so compiled Metal graphs never read freed or stale buffers.
   - Always thread `LMOutput.state` across prefill, warmup, and decode loops (`MLXVLM.Qwen35` traps if `ropeDeltas` in `LMOutput.state` is dropped).

4. **`DJ-18` — Metal Fast-Math Numerical Safety & Real-Task Gate C**:
   - Metal enables fast-math by default: `1.0f / sc` overflows/underflows on subnormal/extreme E8M0 scales, and un-prescaled `max_abs / 6.0f` loses exponent bits for small normal floats (`max_abs < 1.0f`).
   - Always pre-scale `max_abs < 1.0f` by `16.0f` (exponent adjustment `-4`), divide directly (`v / sc`, never `1.0f / sc`), and implement exact IEEE/OCP round-half-to-even on all 7 E2M1 midpoints.
   - Never close a kernel PR on HTTP 200 smoke alone — verify real-task outputs (coherent generation, exact greedy token match or stated PPL delta, real image/video/audio decode where applicable).

5. **Zero Prefill Regression Rule**:
   - Measure **both decode AND prefill `tok/s`** on Release builds (`swift build -c release -Xswiftc -warnings-as-errors`) via `bus run --claim`, one model loaded at a time, comparing before vs after.
   - Any kernel tuned for `T == 1` decode MUST guard `seqLen == 1` (or an auto-tuned tile threshold) so `T > 1` prefill never regresses.

---

## 4. Mandatory 12-Round Adversarial Kernel Audit & Fix Gate

Before **any** custom MSL shader or `#1308` (`x2metal`)-imported kernel enters `basalt`, it MUST clear all 12 adversarial rounds below. A failure in any round blocks merge until fixed with a regression `@Test` and logged to `.basalt/defect-journal.jsonl`.

| Round | Adversarial Target | Exact Stress Case / Failure Mode | Required Fix & Pass Criterion |
|---:|---|---|---|
| **R1** | **Odd & Non-Tile Shapes** | `N = 1, 3, 7, 17, 33, 65, 129` across batch, seq, hidden, head, and output dims (non-power-of-two, non-warp-32, non-tile-aligned). | Bounds-guard every global load/store (`if (idx < N)`) and threadgroup reduction lane; fall back cleanly to stock MLX when alignment preconditions are not met; zero OOB reads/writes. |
| **R2** | **All-Masked `-inf` Softmax & Zero Rows** | Completely masked attention rows (every logit `-INFINITY`), empty KV segments, and all-zero RMSNorm/LayerNorm/DoRA rows. | Guard `tile_max == -INFINITY` (`exp` skipped, weight `0.0f`, denominator clamped) and add `eps` before `rsqrt`; assert **zero `NaN` / `Inf`** on output. |
| **R3** | **FP16 `±65504` Overflow & Underflow** | Extreme FP16/BF16 inputs (`±65504`, `±3e4`, `±1e-7`), large dot-product accumulations, and unscaled attention logits. | Accumulate dot products, online-softmax state `(m, l)`, and norms in `float32`; clamp/scale before narrowing back to `half`/`bfloat`. |
| **R4** | **`E8M0 = 0` (`2^-127`) & OCP/MXFP4 Midpoints** | `E8M0 == 0` (`2^-127`), `E8M0 == 255` (`NaN`), `max_abs < 1.0f`, and all 7 E2M1 round-half-to-even midpoints (`DJ-18`). | Pre-scale `max_abs < 1.0f` by `16.0f` (exponent adjustment `-4`), divide directly (`v / sc`, never `1.0f / sc`), and match exact IEEE/OCP tie-to-even rounding on every E2M1 midpoint. |
| **R5** | **`threadgroup_barrier` Divergent Branches** | `threadgroup_barrier(mem_flags::...)` or `simdgroup_barrier` placed inside `if (...)`, early `return`, or thread-dependent `for` bounds. | Zero barriers inside divergent control flow; every active thread in the threadgroup executes the exact same barrier sequence unconditionally (eliminates GPU hang/watchdog reset). |
| **R6** | **Bank Conflicts & Coalesced Memory Access** | 32-bank Apple Silicon `threadgroup` stride-32 conflicts (e.g. `float tile[32][32]`), unaligned weight loads, or `> 32 KB` threadgroup spill. | Pad shared tiles (`tile[32][33]`) or XOR-swizzle indices, load packed weights via coalesced `uint4` (`128-bit`) accesses, and stay within the 32 KB threadgroup memory budget. |
| **R7** | **`DJ-12` Small-Buffer `constant` Pointers (`< 8` elems)** | MLX binds `< 8`-element kernel inputs to Metal `constant` address space and `>= 8` elements to `device`. | Parameterize MSL helper pointer args with `template <typename P>` (never hardcoded `const device T*`), and include a `< 8`-element test (`len = 1, 4, 7`). |
| **R8** | **`DJ-18` Metal Fast-Math Numerical Traps** | Metal enables `-ffast-math` by default: `1.0f / x`, `rsqrt(0)`, `log(0)`, `exp(> 88.7f)`, and elided `isnan`/`isinf` checks. | Use direct division, explicit input clamping before `exp`/`log`/`rsqrt`, and integer bit-pattern checks (`as_type<uint>(x)`) where IEEE NaN/Inf detection is required. |
| **R9** | **`DJ-13` Trace Invalidation, `LMOutput.state` & Strides** | Stale compiled Metal traces after weight/adapter/slot swaps, dropped `ropeDeltas`, or transposed/sliced non-contiguous inputs. | Call `root.invalidateCompiledTraces()` on every mutation, thread `LMOutput.state` end-to-end, and enforce contiguous layout (or explicit strides) before dispatch. |
| **R10** | **`#228` `TinyModel.make(_:)` Parity & CPU Fallback** | Kernel drift vs stock MLX graph, missing `model.train(false)`, mocked engine below `BasaltServer`, or crash on CPU device. | Pass Swift Testing (`@Suite`/`@Test`) parity on `TinyModel.make(_:)` (exact token IDs/expert indices + stated `maxAbsDiff`) and verify clean fallback when `Device.defaultDevice() != .gpu`. |
| **R11** | **Release Roofline & Zero Prefill Regression** | Fast decode that slows prefill (`T > 1`), Debug-only benchmarks, or HTTP 200 smoke hiding garbage tokens. | Measure Release build (`swift build -c release -Xswiftc -warnings-as-errors`) under `bus run --claim` for both decode & prefill `tok/s`, re-run `metal_boost_memory.py roofline`, confirm `prefill_ratio >= 0.98`, and verify Gate C real-task coherence. |
| **R12** | **Defect Journal & Persistent Memory Logging** | Fixing a bug or hitting a dead-end without persisting the lesson for future waves/agents. | Run `verify-gitignore`, log every real bug/fix from R1–R11 to gitignored `.basalt/defect-journal.jsonl` (`swift scripts/defect_journal.swift record`), log baseline/win/dead-end + `eta` to `.basalt/metal-boost-memory.jsonl`, and confirm `jj status` shows zero `.basalt/` entries. |

---

## 5. Persistent Optimization Memory (`.basalt/metal-boost-memory.jsonl`)

The ledger lives at `.basalt/metal-boost-memory.jsonl` and is **strictly gitignored**. `metal_boost_memory.py` refuses to append if the target path is inside a git repository and not gitignored.

### Verify gitignore, roofline calculator & self-test
```bash
python3 .claude/skills/metal-kernel-boost/metal_boost_memory.py verify-gitignore
python3 .claude/skills/metal-kernel-boost/metal_boost_memory.py --self-test
python3 .claude/skills/metal-kernel-boost/metal_boost_memory.py roofline \
  --chip m4-pro --active-weight-gb 1.8 --kv-read-mb 32 --flops-g 3.6 \
  --dispatches 260 --host-syncs 0 --measured-tps 111.7 --json
```

### Record a baseline before editing code
```bash
python3 .claude/skills/metal-kernel-boost/metal_boost_memory.py record \
  --kind baseline \
  --model "Qwen4-27B-A3B" \
  --chip M4_Pro \
  --regime host_sync_bound \
  --pattern gpu_routing \
  --kernel "streamed_switch_linear" \
  --issue "#1307" \
  --summary "Release baseline before GPU slot LUT" \
  --metrics-json '{"decode_tok_s": 30.2, "prefill_tok_s": 410.0, "achieved_bw_gbps": 82.0}' \
  --tags "qwen4,moe,baseline"
```

### Record a verified win (or dead-end so no agent repeats it!)
```bash
python3 .claude/skills/metal-kernel-boost/metal_boost_memory.py record \
  --kind win \
  --model "Qwen4-27B-A3B" \
  --chip M4_Pro \
  --regime host_sync_bound \
  --pattern gpu_routing \
  --kernel "expert_to_slot_compiled" \
  --issue "#1307" \
  --parity-ok \
  --summary "GPU expertToSlot LUT + MLX.compile eliminated per-layer host sync" \
  --metrics-json '{"decode_tok_s": 76.4, "baseline_decode_tok_s": 30.2, "prefill_tok_s": 415.0, "baseline_prefill_tok_s": 410.0, "achieved_bw_gbps": 208.0, "max_abs_diff": 0.0}' \
  --tags "qwen4,moe,tier-b2"

python3 .claude/skills/metal-kernel-boost/metal_boost_memory.py record \
  --kind dead_end \
  --model "Qwen4-27B-A3B" \
  --chip M4_Pro \
  --regime memory_bound \
  --pattern quantized_gemv \
  --kernel "fp16_unpack_then_mm" \
  --issue "#1307" \
  --parity-ok \
  --summary "Unpacking Q4 weights to FP16 intermediate doubled HBM reads and regressed decode to 0.68x" \
  --metrics-json '{"decode_tok_s": 51.9, "baseline_decode_tok_s": 76.4}' \
  --tags "qwen4,anti-pattern"
```

### Query history before starting a new optimization
```bash
python3 .claude/skills/metal-kernel-boost/metal_boost_memory.py summary --model "Qwen4"
python3 .claude/skills/metal-kernel-boost/metal_boost_memory.py query --pattern quantized_gemv --kind dead_end
```

### Additional High-ROI Apple Silicon Kernel Patterns (`jundot/omlx` & Dec 2026 Frontier `#1329` / `#1331`)
- **`native_kernel_status()` Runtime Self-Audit (Zero Silent 30× Fallback):** Every custom Metal kernel family must expose its compile/load/active status so telemetry and CI immediately catch silent fallback to slow generic paths (e.g., `omlx#5798` 576-thread refusal hidden by fallback).
- **Small-M Speculative Verify GEMM (`verify_gemm`, `M = 2..16`):** Target the exact speculative-verification batch regime where GEMV (`M=1`) underutilizes SIMD tiles and large-M GEMM wastes tile area.
- **INT8 Activation Prefill (`oq_a8`) & Fused GPU Sampler:** Quantize activations to INT8 on-the-fly during long-prompt prefill matmuls, and fuse `temperature + top_p + top_k + penalties` into one Metal dispatch (`+12–20%` sampled decode).
- **Zero-Copy `pread` MoE Slab Staging & PLE SSD Offload:** Stream non-resident MoE experts and Qwen4 PLE tables directly from checkpoint `.safetensors` via `pread` (lazy-dropping stock expert modules before materialization so peak load memory stays under 24 GB UMA with bit-identical greedy output).
- **Sub-Cubic Prefill (`DropKS`, `arXiv:2612.03052`) & Precision-Aware 3-Way ANE+GPU+CPU Split:** Apply Strassen–Winograd matmuls on large prefill shapes (`+8.5–20%`), and when offloading linear projections to ANE on GatedDeltaNet hybrids, put ONLY the token-local `z` gate on INT8 ANE while keeping recurrent `qkv` at checkpoint precision on GPU.
- **Metal Numerics Guard (`omlx#5753`):** Never use exact GPU `log2` float equality for FP8/E8M0 power-of-two checks (Apple M2/M4 `mx.log2` can carry 1-ULP error); use integer exponent bitmasks or explicit ULP tolerances.
- **Cold-L2 Rotating-Buffer Microbenchmarking & 6-Field Experiment Log (`vLLM::kernel-microbenchmark`):** Microbenchmarks MUST rotate across `N` distinct buffer copies exceeding Apple Silicon SLC/L2 capacity (`> 48–96 MB`) so timings measure true DRAM roofline bandwidth instead of hot-cache illusions. Record every kernel experiment with the 6-field structure: `Question / Change / Correctness / Result / Observation / Next`.
- **Apple `metalfe` NAX Compiler Canary (`mlx#3586`) & 64-Bit MoE Offsets (`llama.cpp#30610`):** Log macOS/Xcode/`metalfe` versions in Gate C and `.basalt/metal-boost-memory.jsonl`, run a 1-token NAX-vs-stock numeric parity canary on startup/CI to catch version-specific Metal shader compiler miscompilations, and mandate 64-bit (`ulong`/`size_t`) byte offsets in ALL Metal MoE/large-weight shaders (never `uint32` offsets).
- **Fusion-Hit CI Assertions (`llama.cpp#34079`, `mlx#3658`) & Concurrency/Long-Step Stress (`sglang#37633`, `mlx#3216`):** Assert fused SDPA and custom Metal fusion hit rates via `native_kernel_status` in CI (allocator/buffer reuse must never silently disable fusions), and gate every new kernel with `8+` concurrent requests + `> 2,048`-step quantized decode stress tests.

---

## 6. Future Cross-Architecture Kernel Pipeline (`#1308` — `x2metal`)

Hand-tuned Metal kernels cover Basalt's hot paths today, while **`#1308`** tracks the separate **`x2metal`** cross-architecture lowering and transpiler roadmap for importing upstream accelerator kernels onto Apple Silicon MSL 3.2/4:

| Upstream Ecosystem | Key Lowering Target onto Apple Silicon MSL 3.2/4 |
|---|---|
| **CUDA / PTX / Triton** | Warp-32 → `simdgroup`-32, `__shared__` → `threadgroup`, `__shfl_xor_sync` → `simd_shuffle_xor`, block tiles → L2-sized threadgroup tiles |
| **ROCm / HIP** | Wavefront-64 → dual `simdgroup`-32 reduction via `threadgroup` scratch, MFMA → `simdgroup_matrix` |
| **MUSA** (Moore Threads) & **MACA** (MetaX) | CUDA-compatible SPMD IR lowered through the same warp-32 / `threadgroup` passes |
| **Ascend C** (CANN) | Cube/Vector stage split → `simdgroup_matrix` + fused elementwise epilogue |
| **BANG** (Cambricon MLU) | NRAM/WRAM explicit tile staging → Apple Silicon L2 / `threadgroup` double-buffered tiles |

**Consumer Contract:** Every transpiled kernel produced by `#1308` enters `basalt` through the exact same admission gates as hand-written MSL:
1. Justified first by `metal_boost_memory.py roofline` (`eta < 0.85` and regime matches the kernel's target bottleneck).
2. Wrapped in `MLXFast.metalKernel` with `Device.defaultDevice() == .gpu` guard and stock MLX fallback.
3. Clears the full **Mandatory 12-Round Adversarial Kernel Audit & Fix Gate** (Section 4): odd/non-tile shapes, `-inf` softmax, FP16 `±65504`, `E8M0=0`, barrier uniformity, bank conflicts, 64-bit `ulong` byte offsets (`llama.cpp#30610`), `metalfe` NAX parity canary (`mlx#3586`), `DJ-12`, `DJ-13`, `DJ-18`, `DJ-22`, and `#228` `TinyModel.make(_:)` parity.
4. Verified on Release builds via `bus run --claim` with Cold-L2 rotating-buffer microbenchmarks + real-model decode/prefill `tok/s` + `native_kernel_status` fusion assertions + 8-way concurrency stress, with defects logged to `.basalt/defect-journal.jsonl` and roofline measurements logged to `.basalt/metal-boost-memory.jsonl`.
