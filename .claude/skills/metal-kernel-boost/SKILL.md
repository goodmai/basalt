---
name: metal-kernel-boost
description: Roofline-first Apple Silicon Metal 3.2/4 optimization skill for basalt with persistent local memory (`.basalt/metal-boost-memory.jsonl`), Swift 6.4 + MSL 3.2/4 + Python 3.9+ examples, and safety gates (`#228`, `DJ-12`, `DJ-13`, `DJ-18`). Use whenever profiling slow decode or prefill on Apple Silicon, classifying bottlenecks via `/api/v1/stats` and `/v1/telemetry/frontier`, writing fused `MLXFast.metalKernel` shaders, eliminating per-layer host syncs, accelerating quantized GEMV / `switch_glu` / block-diffusion / DiT attention, or recording kernel wins and dead-ends.
---

# Apple Silicon Metal Kernel Boost Skill (Roofline-First + Persistent Memory)

Use this skill whenever optimizing inference throughput (`decode_tokens_per_second`, `prefill_tokens_per_second`, TTFT/ITL) on Apple Silicon in `basalt`. It combines:
1. **Roofline-first diagnosis** via `/api/v1/stats` and `/v1/telemetry/frontier` before writing a single line of MSL.
2. **Five proven 2×–5× Apple Silicon Metal 3.2/4 boost patterns** with copy-paste-ready Swift 6.4 + MSL templates.
3. **Mandatory Basalt safety gates** (`#228`, `DJ-12`, `DJ-13`, `DJ-18`, and Zero Prefill Regression).
4. **Persistent local optimization memory** in gitignored `.basalt/metal-boost-memory.jsonl` via `.claude/skills/metal-kernel-boost/metal_boost_memory.py` so future agents never repeat dead-end kernel experiments.
5. **Cross-architecture transpiler alignment** for `#1308` (`x2metal`).

---

## 1. Roofline-First Diagnosis Protocol

**Golden Rule: Never write Metal blind.** Writing a custom shader for a host-sync-bound model yields 0% speedup and adds maintenance burden.

### 1.1 Read Persistent Memory & Live Roofline Telemetry First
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

### 1.2 Apple Silicon Peak Unified Memory Bandwidth Reference

| Chip | Peak Unified Memory BW | Practical Decode Roofline (`~75–85%`) | Example 4-bit 4B Active (`~2.4 GB`) Ceiling |
|---|---:|---:|---:|
| **M4 Pro** | `273 GB/s` | `~205–232 GB/s` | `~85–96 tok/s` |
| **M4 Max** | `546 GB/s` | `~410–464 GB/s` | `~170–193 tok/s` |
| **M4 Ultra** | `819 GB/s` | `~615–696 GB/s` | `~255–290 tok/s` |
| **M3 Max** | `400 GB/s` | `~300–340 GB/s` | `~125–142 tok/s` |
| **M3 Pro** | `150 GB/s` | `~112–128 GB/s` | `~47–53 tok/s` |
| **M2 Ultra** | `800 GB/s` | `~600–680 GB/s` | `~250–283 tok/s` |
| **M2 Max / M1 Max** | `400 GB/s` | `~300–340 GB/s` | `~125–142 tok/s` |

Compute theoretical decode ceiling from **active weights read per token** (for MoE, count only `top_k` active experts + shared layers + KV cache read, not total parameter size):
$$\text{tok/s}_{\max} \approx \frac{\text{Peak BW (GB/s)}}{\text{Active Weight + KV Bytes per Step (GB)}}$$

### 1.3 Classify the Bottleneck Regime (Typed Python 3.9+ Classifier)

| Regime | Telemetry Signature | Root Cause | First Move |
|---|---|---|---|
| **`host_sync_bound`** | `bw_util < 0.35`, low GPU busy time, CPU spins between layers | Per-layer `.item()`, `eval()`, host routing dicts, or dynamic shapes breaking `MLX.compile` | **Pattern 1**: GPU-side LUT (`expertToSlot`) + `MLX.compile` (often `2×–3×`, zero MSL) |
| **`launch_bound`** | `bw_util < 0.50`, 6–15 tiny elementwise/recurrence kernels per layer | Metal command-encoder & kernel-launch latency dominates tiny decode tensors (`B=1, T=1`) | **Pattern 2**: Single-dispatch fused `MLXFast.metalKernel` |
| **`memory_bound`** | `bw_util >= 0.65`, decode near bandwidth ceiling | Redundant HBM round-trips (unpacked FP16 intermediates, separate RMSNorm/WHT + GEMV) | **Pattern 3**: In-register dequant/WHT + vectorized `uint4`/`half4` GEMV |
| **`recompute_bound`** | High FLOPs/step on multi-step diffusion/dLLM/DiT loops | Recomputing invariant prompt K/V or near-identical DiT velocities every step | **Pattern 4** (Prefix-KV reuse) & **Pattern 5** (L2 tiling + TeaCache) |

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Regime = Literal["host_sync_bound", "launch_bound", "memory_bound", "recompute_bound"]


@dataclass(frozen=True)
class RooflineDiagnosis:
    regime: Regime
    bw_utilization: float
    theoretical_max_tok_s: float
    gap_factor: float
    recommended_pattern: str


def diagnose_decode_roofline(
    *,
    decode_tok_s: float,
    achieved_bw_gbps: float,
    peak_bw_gbps: float,
    active_bytes_gb: float,
    dispatches_per_layer: int,
    has_host_sync_in_layer: bool,
    is_multistep_diffusion: bool = False,
) -> RooflineDiagnosis:
    bw_util = achieved_bw_gbps / max(peak_bw_gbps, 1e-6)
    max_tok_s = peak_bw_gbps / max(active_bytes_gb, 1e-6)
    gap = max_tok_s / max(decode_tok_s, 1e-6)
    if is_multistep_diffusion and gap > 2.0:
        return RooflineDiagnosis("recompute_bound", bw_util, max_tok_s, gap, "Pattern 4/5: Prefix-KV reuse + TeaCache")
    if has_host_sync_in_layer and bw_util < 0.45:
        return RooflineDiagnosis("host_sync_bound", bw_util, max_tok_s, gap, "Pattern 1: GPU LUT + MLX.compile")
    if bw_util < 0.55 and dispatches_per_layer >= 6:
        return RooflineDiagnosis("launch_bound", bw_util, max_tok_s, gap, "Pattern 2: Single-dispatch fused kernel")
    return RooflineDiagnosis("memory_bound", bw_util, max_tok_s, gap, "Pattern 3: Fused quantized GEMV / WHT")
```

### 1.4 Check Stock Reference (`mlx_lm` / Unpatched MLX Graph) First
Before writing a custom kernel, measure the stock MLX graph (or `mlx_lm.generate`) on the exact same quantized checkpoint and prompt length.
- If stock MLX is **faster** than Basalt, you have an architectural overhead, host sync, missing `MLX.compile`, or suboptimal dtype/layout — fix that first before writing MSL.
- If stock MLX matches Basalt and sits below `~70%` peak BW (or wastes bandwidth on extra passes), proceed to Section 2.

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

## 4. Persistent Optimization Memory (`.basalt/metal-boost-memory.jsonl`)

The ledger lives at `.basalt/metal-boost-memory.jsonl` and is **strictly gitignored**. `metal_boost_memory.py` refuses to append if the target path is inside a git repository and not gitignored.

### Verify gitignore & self-test
```bash
python3 .claude/skills/metal-kernel-boost/metal_boost_memory.py verify-gitignore
python3 .claude/skills/metal-kernel-boost/metal_boost_memory.py --self-test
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

---

## 5. Future Cross-Architecture Kernel Pipeline (`#1308` — `x2metal`)

Hand-tuned Metal kernels cover Basalt's hot paths today, while **`#1308`** tracks the separate **`x2metal`** cross-architecture lowering and transpiler roadmap for importing upstream accelerator kernels onto Apple Silicon MSL 3.2/4:

| Upstream Ecosystem | Key Lowering Target onto Apple Silicon MSL 3.2/4 |
|---|---|
| **CUDA / PTX / Triton** | Warp-32 → `simdgroup`-32, `__shared__` → `threadgroup`, `__shfl_xor_sync` → `simd_shuffle_xor`, block tiles → L2-sized threadgroup tiles |
| **ROCm / HIP** | Wavefront-64 → dual `simdgroup`-32 reduction via `threadgroup` scratch, MFMA → `simdgroup_matrix` |
| **MUSA** (Moore Threads) & **MACA** (MetaX) | CUDA-compatible SPMD IR lowered through the same warp-32 / `threadgroup` passes |
| **Ascend C** (CANN) | Cube/Vector stage split → `simdgroup_matrix` + fused elementwise epilogue |
| **BANG** (Cambricon MLU) | NRAM/WRAM explicit tile staging → Apple Silicon L2 / `threadgroup` double-buffered tiles |

**Consumer Contract:** Every transpiled kernel produced by `#1308` enters `basalt` through the exact same admission gates as hand-written MSL:
1. Wrapped in `MLXFast.metalKernel` with `Device.defaultDevice() == .gpu` guard and stock MLX fallback.
2. Passes `#228` `TinyModel.make(_:)` parity + `DJ-12` (`< 8`-element `constant` space) + `DJ-13` (trace invalidation) + `DJ-18` (fast-math numeric bounds).
3. Verified on Release builds via `bus run --claim` for both decode AND prefill `tok/s`, and recorded in `.basalt/metal-boost-memory.jsonl`.
