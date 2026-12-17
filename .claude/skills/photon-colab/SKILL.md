---
name: photon-colab
description: End-to-end PHOTON hierarchical upcycling, distillation, multi-metric evaluation, MLX export, and H100/A100/L4 orchestration on Google Colab with persistent local run memory (`.basalt/photon-colab-memory.jsonl`) and strictly typed Python 3.12+ and Swift 6.4 examples. Use whenever converting or distilling a donor LLM (e.g. Qwen3-4B, Qwen3.5/4, Ornith) into `PHOTONForCausalLM` on Colab, resuming a checkpoint, probing H100/A100 GPUs, auditing phase-sensitive eval metrics, or validating exported weights in basalt.
---

# PHOTON Colab Distillation & Conversion Skill (with Persistent Memory)

Use this skill for every **PHOTON (`arXiv:2512.20687`)** upcycling, distillation, and MLX export run on Google Colab. It combines:
1. **Persistent local run memory** in gitignored `.basalt/photon-colab-memory.jsonl` (never committed!) via `.claude/skills/photon-colab/photon_memory.py`.
2. **Zero-waste Colab GPU hunt ladder** (`H100` -> `A100` -> `L4`) with HF checkpoint persistence.
3. **Hard-won PHOTON architectural & optimizer invariants** from real Basalt runs.
4. **Multi-Metric Eval Suite** (beyond `val_ppl`, catching ICLR 2027 Periodic Weak Spots and autoregressive looping).
5. **Strictly typed Python 3.12+ and Swift 6.4 code templates** aligned with `Sources/BasaltCore/PHOTON/PHOTONConfiguration.swift` and `Sources/BasaltInference/Models/PHOTON/`.

---

## 1. Persistent Memory Protocol (`.basalt/photon-colab-memory.jsonl`)

The memory file is **strictly local and gitignored** (`.basalt/photon-colab-memory.jsonl`). Never `git add` or commit `.basalt/`.

### Before starting or resuming ANY Colab PHOTON run
Read existing checkpoints, GPU history, and pitfalls first:
```bash
python3 .claude/skills/photon-colab/photon_memory.py summary --donor "Qwen/Qwen3-4B-Instruct-2507"
```

### After every checkpoint push, GPU switch, or discovered pitfall
Append a structured, typed JSONL record:
```bash
python3 .claude/skills/photon-colab/photon_memory.py record \
  --kind checkpoint \
  --donor "Qwen/Qwen3-4B-Instruct-2507" \
  --target-repo "goodmai/Qwen3-4B-Instruct-2507-PHOTON-MLX" \
  --gpu H100 \
  --levels 1 \
  --chunk-factor 2 \
  --phase 3 \
  --step 2000 \
  --optimizer adamw_8bit \
  --summary "Phase 3 H100 8-bit AdamW checkpoint pushed to HF" \
  --metrics-json '{"val_ppl": 48.2, "ce_boundary": 4.02, "ce_interior": 3.74, "top1_agree_boundary": 0.64, "phase0_passkey_recall": 0.90, "phase1_passkey_recall": 0.88, "distinct_4": 0.91, "repeat_3gram_rate": 0.02, "tok_per_sec": 7800.0}' \
  --hf-commit "<sha>" \
  --resume-cmd "python3 photon_upcycle_distill.py --resume goodmai/Qwen3-4B-Instruct-2507-PHOTON-MLX --dataset-skip-tokens 65536000" \
  --tags "qwen3-4b,l1-c2,phase3"
```

Verify the helper anytime:
```bash
python3 .claude/skills/photon-colab/photon_memory.py --self-test
```

---

## 2. Hard-Won Invariants (Verified Pitfall Memory)

1. **U-Net Layer Order Is Non-Negotiable:**
   When upcycling a flat donor Transformer (`0 ..< N` layers) into a 1-level PHOTON model:
   - **Bottom encoder / pre-chunk blocks** receive the **earliest** donor layers (`0 ..< n_enc`).
   - **Upper compressed Context LM** receives the **middle** donor layers (`n_enc ..< n_enc + n_ctx`).
   - **Bottom local decoder / post-unfold blocks** receive the **top** donor layers (`n_enc + n_ctx ..< N`).
   - Inverting this mapping breaks residual-stream representation alignment and causes `val_ppl` to stall.
2. **Do Not Burn 35% of Wall Time on Frequent GaLore SVD:**
   - Measured on Colab L4 (`Qwen3-4B`, `rank=256`): `--galore-update-gap 100` costs `~320 s` every `100` steps (~35% wall-time loss).
   - On **H100 (80 GB)** or **A100 (40/80 GB)**: use **`adamw_8bit`** (`bitsandbytes.optim.AdamW8bit`) or full `AdamW` with `batch_size=8..16, seq_len=1024` — zero SVD pauses and full-rank updates (**5x–20x** higher `tok/s`).
   - On **L4 (24 GB)**: use `galore_8bit` with `galore_update_gap >= 300` and `torch.svd_lowrank` (or `DoRA+PiSSA` for bridge-heavy phases).
3. **Avoid Small-Corpus Overfitting Trap:**
   - `4,096 seqs × 512 tokens = 2.1M` unique tokens is exhausted in ~500–1,000 steps.
   - Always stream fresh unseen corpus tokens (`--dataset-skip-tokens` recorded in memory!) targeting `50M–100M+` tokens for coherent PoC (`val_ppl ~35–60`) and `300M–500M+` for usable chat/RAG (`val_ppl ~18–28`).
4. **Never Steer by `val_ppl` Alone (ICLR 2027 Periodic Weak Spots):**
   - Chunked compression exhibits up to **40 pp** fact-retrieval variance across chunk phases (`pos % C == 0` vs `pos % C != 0`), and teacher-forcing PPL is blind to autoregressive repetition loops.
   - Every checkpoint MUST log the **Multi-Metric Eval Suite** (Section 4.3).
5. **Colab Token Expiry, Idle-Reaper Keepalive & Zero-Waste GPU Hunt (`H100` -> `A100` -> `L4`):**
   - Colab runtime tokens expire periodically (`RuntimeError: Connection was lost.`), while the background Python process on the VM keeps running (`pid` alive). Reconnect/refresh before declaring failure!
   - **Idle-Reaper Keepalive:** `colab download` hits only the HTTP Contents API and does **not** reset Colab's kernel idle timer — a background training job monitored only via `colab download` can be reaped mid-run. Always pair background training with `--push-every 250` and a lightweight `colab exec` heartbeat (e.g., `colab exec 'date; tail -n 3 train.log'`) every 10–15 minutes.
   - Always probe **`H100` first**, then **`A100`**, falling back to **`L4`**. Never stop a live L4 training VM until an H100/A100 runtime is confirmed allocated and has pulled the latest HF checkpoint.
   - Never print `HF_TOKEN` in logs or memory files. Zero Mac GPU usage while running Colab.

---

## 3. Colab GPU Hunt Ladder (`G4 -> H100 -> A100 -> L4`)

```bash
# Probe priority ladder safely (G4 first; keep existing VM alive until higher tier succeeds; poll every 10-12 min)
colab --config /tmp/photon_colab/state.json sessions
for GPU in G4 A100 H100; do
  if colab --config /tmp/photon_colab/state.json new \
      -s "photon-${GPU:l}" --gpu "$GPU"; then
    echo "ACQUIRED_GPU=$GPU"
    break
  fi
done
```

| Tier | VRAM | Recommended Optimizer | Micro-Batch × SeqLen × Accum | Expected Throughput |
|---|---|---|---|---|
| **G4** (RTX PRO 6000 Blackwell) | **96 GB** GDDR7 | `adamw_8bit` / `DoRA r=128 + BF16 bridges` | `8–16 × 1024 × 2` (`16K–32K tok/step`) | **`~9,000–11,000 tok/s`** (`12B-16x`) |
| **H100** | 80 GB HBM3 | `adamw_8bit` / `QPiSSA+BF16-bridges` | `16 × 1024 × 2` (`32K tok/step`) | `~7,000–12,000 tok/s` |
| **A100** | 40 / 80 GB | `QPiSSA (NF4 backbone) + BF16 bridges` or `adamw_8bit` | `8–16 × 1024 × 2–4` (`32K tok/step`) | `~3,500–5,500 tok/s` |
| **L4** | 24 GB | **`QPiSSA/QDoRA (NF4 backbone) + full-BF16 bridges`** | `4–8 × 512–1024 × 2–4` (`16K tok/step`) | `~1,400–1,900 tok/s` (**3–4x** faster than BF16+GaLore!) |

### 3.1 Fast Quantized PHOTON Recipe (3–4x Faster, -50% VRAM — Monograph 2)

In PHOTON upcycling, **97% of weights are pretrained donor layers** that already know language/code, while **< 3% are new PHOTON bridges** (`chunker`, `converter`, norms, embeddings). Training the entire donor in BF16 with GaLore wastes VRAM (`~19 GB` on L4, forcing `batch=1`) and ~35% wall time on SVD refreshes.

Instead, apply the **Quantized Hybrid Fast-PHOTON** stack:
1. **4-bit NF4 Double-Quantized Donor Backbone** (`~2.1 GB` vs `~8.0 GB` BF16 for 4B) + **`QPiSSA` / `QDoRA` (`r=32..64`)** on attention/MLP projections — initializes adapters along the principal singular directions of the donor (`~2x` faster early convergence than vanilla LoRA, zero GaLore SVD pauses!).
2. **Full-Precision BF16/FP32 PHOTON Bridges** (`chunker`, `converter`, `encoder_embed_tokens`, `RMSNorm`) — never quantize the newly initialized hierarchical bridges!
3. **Chunked / Fused Cross-Entropy Loss** — avoids allocating `[B, T, 151936]` FP32 logits (`~5 GB` peak on Qwen3 vocab!) by computing CE+KL in token chunks (`chunk_tokens=256`).
4. **Decoupled Teacher Top-K Cache** — run donor teacher in large `batch=32` chunks (`torch.no_grad()`, 4-bit/BF16), save sparse `(top_k_ids, top_k_logprobs)` per shard, then unload the teacher from VRAM before student optimization.
5. **Lossless BF16 Merge on Export** — merge `QPiSSA`/`QDoRA` deltas back into the **original BF16 donor weights** (`W_bf16 + scale * B @ A`) before exporting MLX safetensors (or repacking directly into `PV-MACaQ 4-bit`), eliminating 4-bit merge degradation!

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import torch
import torch.nn as nn


@dataclass(frozen=True)
class FastPHOTONQuantPlan:
    backbone_bits: Literal[4, 8] = 4
    adapter_method: Literal["qpissa", "qdora"] = "qpissa"
    adapter_rank: int = 64
    adapter_alpha: float = 64.0
    keep_bridges_bf16: bool = True
    logit_loss_chunk_tokens: int = 256
    unload_teacher_after_cache: bool = True


def partition_photon_parameters(
    model: nn.Module,
    bridge_keywords: tuple[str, ...] = ("chunker", "converter", "encoder_embed", "norm"),
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    bridge_params: list[nn.Parameter] = []
    adapter_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(key in name for key in bridge_keywords):
            bridge_params.append(param)
        else:
            adapter_params.append(param)
    return bridge_params, adapter_params
```

### 3.2 Browser-Assisted `G4` / `H100` Allocation & `colab-cli` Attachment

When headless `colab new` hangs ~30.5s on `POST /tun/m/assign` with `HTTP 503 Service Unavailable`:

- **Why CLI fails while Browser succeeds:**
  1. **Unaccepted Colab ToS Modal:** New or updated Colab Terms of Service block CLI `/tun/m/assign` until `"Agree"` is clicked once in the web UI (`alertdialog "Review Terms of Service" -> Agree`).
  2. **Anti-Abuse Throttling (`outcome: 5`):** Polling every 1–2 min with `COLAB_CLI_ASSIGN_RETRIES=0` and deleting `colab_state.json` destroys delayed-allocation reconciliation on the persistent `notebook_hash` (`nbh`) and risks `outcome: 5` denylisting. Keep CLI probes at **10–12 min intervals**, `G4` first, do NOT set `COLAB_CLI_ASSIGN_RETRIES=0`, do NOT delete `colab_state.json`, and run `colab sessions` first every tick.
  3. **Post-24h Cooldown:** After a 24h continuous GPU session (`100%` utilization), Colab dynamically lowers high-tier priority for a short cooldown; release the old session ~25 min before the 24h cutoff rather than hitting hard eviction.

- **Exact Brave Browser (`playwright-brave` MCP) Flow:**
  1. `browser_navigate` to `https://colab.research.google.com/#create=true` and `browser_snapshot`. *(Safety rule: if Google prompts for login, 2FA, or CAPTCHA, stop immediately and ask the user to complete it directly — never bypass auth/CAPTCHAs.)*
  2. If `alertdialog "Review Terms of Service"` appears, click **`Agree`**.
  3. Click **`Additional connection options`** -> **`Change runtime type`** -> select **`G4 GPU`** (96 GB Blackwell) or **`H100 GPU`** / **`A100 GPU`** -> click **`Save`** -> click **`Connect <GPU> High RAM`**.
  4. **Step-Down Warmup Trick** (if direct connect hits capacity): connect briefly to `T4` or `CPU`, verify connected, then switch `Change runtime type -> G4 GPU -> Save -> Reconnect`. If switching to high-tier fails, **Disconnect and delete runtime** immediately so an unwanted session does not burn CU.
  5. Remove temporary `.playwright-mcp/` directory before any git commit.

- **Attach Browser-Allocated Session into `colab-cli` (`exec` / `upload` / `download`):**
  A browser-created VM shows as `[?] gpu-g4-...` in `colab sessions`, so `colab exec -s <endpoint>` returns `Session not found` until its `RuntimeProxyInfo` token is registered in `StateStore`:

```python
from colab_cli.common import state
from colab_cli.state import SessionState, StateStore

for a in state.client.list_assignments():
    s = SessionState(
        name="photon-v3",
        token=a.runtime_proxy_info.token,
        url=a.runtime_proxy_info.url,
        endpoint=a.endpoint,
        token_expires_at=a.runtime_proxy_info.expires_at(),
        variant=a.variant.name,
        accelerator=a.accelerator.value,
        machine_shape=a.machine_shape.name,
    )
    StateStore("/tmp/probe_g4_v3/colab_state.json").add(s)
    StateStore().add(s)
```

Verify immediately with the matching `colab-cli` Python binary:
```bash
echo "import subprocess; print(subprocess.check_output(['nvidia-smi','-L']).decode())" \
  | colab --config /tmp/probe_g4_v3/colab_state.json exec -s photon-v3
```

---

## 4. Strictly Typed Python 3.12+ Code Examples

### 4.1 Typed Hardware Profile & Training Config (Matches `PHOTONConfiguration.swift`)

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict

GPUKind = Literal["H100", "A100", "L4"]
ChunkerKind = Literal["concatenate", "linear", "mean_pool", "conv1d"]
ConverterKind = Literal["conv1d", "linear", "mlp"]
DecodingMode = Literal["hier_gen", "rec_gen"]
OptimizerKind = Literal["adamw_8bit", "adamw_bf16", "galore_8bit", "dora_pissa"]


@dataclass(frozen=True, slots=True)
class GPUTrainingRecipe:
    gpu: GPUKind
    optimizer: OptimizerKind
    batch_size: int
    seq_len: int
    grad_accum: int
    lr: float
    galore_rank: int | None = None
    galore_update_gap: int | None = None

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.seq_len * self.grad_accum


def select_gpu_recipe(gpu: GPUKind) -> GPUTrainingRecipe:
    if gpu == "H100":
        return GPUTrainingRecipe(
            gpu="H100", optimizer="adamw_8bit", batch_size=16, seq_len=1024, grad_accum=2, lr=8e-5
        )
    if gpu == "A100":
        return GPUTrainingRecipe(
            gpu="A100", optimizer="adamw_8bit", batch_size=8, seq_len=1024, grad_accum=4, lr=6e-5
        )
    return GPUTrainingRecipe(
        gpu="L4",
        optimizer="galore_8bit",
        batch_size=1,
        seq_len=512,
        grad_accum=8,
        lr=5e-5,
        galore_rank=256,
        galore_update_gap=300,
    )


class PHOTONLevelConfigJSON(TypedDict):
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    chunk_factor: int
    cond_length: int
    chunker_type: ChunkerKind
    converter_type: ConverterKind


class PHOTONConfigJSON(TypedDict):
    model_type: Literal["photon"]
    vocab_size: int
    hidden_size: int
    encoder_embed_dim: int
    decoding_mode: DecodingMode
    qk_norm: bool
    recursive_loss_alpha: float
    levels: list[PHOTONLevelConfigJSON]
```

### 4.2 Typed Distillation Step (Forward + Reverse Top-K KL + Boundary/Interior Breakdown)

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
import torch
import torch.nn.functional as F


@dataclass(frozen=True, slots=True)
class StepLossBreakdown:
    total: torch.Tensor
    ce_all: float
    ce_boundary: float
    ce_interior: float
    forward_kl: float
    reverse_kl: float
    top1_agree_boundary: float
    top1_agree_interior: float


class PHOTONForwardModel(Protocol):
    def __call__(self, tokens: torch.Tensor) -> torch.Tensor: ...


def compute_photon_distill_step(
    student: PHOTONForwardModel,
    tokens: torch.Tensor,
    teacher_top_ids: torch.Tensor,
    teacher_top_logprobs: torch.Tensor,
    *,
    chunk_factor: int,
    ce_weight: float = 0.5,
    kl_weight: float = 0.5,
    reverse_kl_ratio: float = 0.25,
) -> StepLossBreakdown:
    logits = student(tokens)
    shift_logits = logits[:, :-1, :].float()
    targets = tokens[:, 1:]
    bsz, length, vocab = shift_logits.shape

    per_tok_ce = F.cross_entropy(
        shift_logits.reshape(-1, vocab), targets.reshape(-1), reduction="none"
    ).reshape(bsz, length)

    positions = torch.arange(1, length + 1, device=tokens.device)
    boundary_mask = (positions % chunk_factor == 0).unsqueeze(0).expand(bsz, -1)
    interior_mask = ~boundary_mask

    log_probs = F.log_softmax(shift_logits, dim=-1)
    s_top_lp = torch.gather(log_probs, dim=-1, index=teacher_top_ids[:, :-1, :])
    t_top_lp = teacher_top_logprobs[:, :-1, :].float()
    t_probs = torch.softmax(t_top_lp, dim=-1)
    s_probs = torch.softmax(s_top_lp, dim=-1)

    fwd_kl = (t_probs * (torch.log(t_probs.clamp_min(1e-8)) - torch.log(s_probs.clamp_min(1e-8)))).sum(dim=-1).mean()
    rev_kl = (s_probs * (torch.log(s_probs.clamp_min(1e-8)) - torch.log(t_probs.clamp_min(1e-8)))).sum(dim=-1).mean()
    kl_loss = (1.0 - reverse_kl_ratio) * fwd_kl + reverse_kl_ratio * rev_kl
    ce_loss = per_tok_ce.mean()
    total = ce_weight * ce_loss + kl_weight * kl_loss

    with torch.no_grad():
        s_top1 = shift_logits.argmax(dim=-1)
        t_top1 = teacher_top_ids[:, :-1, 0]
        agree = (s_top1 == t_top1).float()
        top1_b = float(agree[boundary_mask].mean().item()) if boundary_mask.any() else 0.0
        top1_i = float(agree[interior_mask].mean().item()) if interior_mask.any() else 0.0
        ce_b = float(per_tok_ce[boundary_mask].mean().item()) if boundary_mask.any() else 0.0
        ce_i = float(per_tok_ce[interior_mask].mean().item()) if interior_mask.any() else 0.0

    return StepLossBreakdown(
        total=total,
        ce_all=float(ce_loss.detach().item()),
        ce_boundary=ce_b,
        ce_interior=ce_i,
        forward_kl=float(fwd_kl.detach().item()),
        reverse_kl=float(rev_kl.detach().item()),
        top1_agree_boundary=top1_b,
        top1_agree_interior=top1_i,
    )
```

### 4.3 Typed Multi-Metric Eval Suite (Phase-Sweep Passkey + Autoregressive Health)

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass(frozen=True, slots=True)
class PhasePasskeyProbe:
    phase: int
    prompt: str
    expected_code: str


@dataclass(frozen=True, slots=True)
class AutoregressiveHealth:
    distinct_4: float
    repeat_3gram_rate: float
    eos_rate: float


def measure_autoregressive_health(
    generations: Sequence[Sequence[int]],
    *,
    eos_token_id: int,
) -> AutoregressiveHealth:
    total_4, unique_4 = 0, set[tuple[int, int, int, int]]()
    total_3, repeated_3 = 0, 0
    eos_hits = 0
    for seq in generations:
        if eos_token_id in seq:
            eos_hits += 1
        seen_3: set[tuple[int, int, int]] = set()
        for i in range(len(seq) - 2):
            tri = (seq[i], seq[i + 1], seq[i + 2])
            total_3 += 1
            if tri in seen_3:
                repeated_3 += 1
            seen_3.add(tri)
        for i in range(len(seq) - 3):
            total_4 += 1
            unique_4.add((seq[i], seq[i + 1], seq[i + 2], seq[i + 3]))
    return AutoregressiveHealth(
        distinct_4=len(unique_4) / max(total_4, 1),
        repeat_3gram_rate=repeated_3 / max(total_3, 1),
        eos_rate=eos_hits / max(len(generations), 1),
    )


def evaluate_phase_passkey(
    probes: Sequence[PhasePasskeyProbe],
    generate_fn: Callable[[str], str],
) -> dict[int, float]:
    hits: dict[int, int] = {}
    counts: dict[int, int] = {}
    for probe in probes:
        output = generate_fn(probe.prompt)
        counts[probe.phase] = counts.get(probe.phase, 0) + 1
        if probe.expected_code in output:
            hits[probe.phase] = hits.get(probe.phase, 0) + 1
    return {phase: hits.get(phase, 0) / max(n, 1) for phase, n in sorted(counts.items())}
```

---

## 5. Strictly Typed Swift 6.4 Verification in `basalt`

After publishing a Colab PHOTON checkpoint to Hugging Face, verify it locally on Metal under `bus run --claim`:

```swift
import BasaltCore
import BasaltInference
import Foundation
import MLX

public struct PHOTONGateCCheckSummary: Sendable, Codable, Equatable {
    public let modelID: String
    public let levelCount: Int
    public let chunkFactors: [Int]
    public let crossEntropyLoss: Float
    public let recursiveLoss: Float
    public let finiteLogits: Bool
}

public func verifyExportedPHOTONModel(
    directory: URL,
    sampleTokens: [Int32]
) throws(BasaltError) -> PHOTONGateCCheckSummary {
    let configURL = directory.appendingPathComponent("config.json")
    let data: Data
    do {
        data = try Data(contentsOf: configURL)
    } catch {
        throw .modelConfigurationInvalid(path: configURL.path, reason: error.localizedDescription)
    }
    let decoded: PHOTONConfiguration
    do {
        decoded = try JSONDecoder().decode(PHOTONConfiguration.self, from: data)
    } catch {
        throw .modelConfigurationInvalid(path: configURL.path, reason: error.localizedDescription)
    }
    let validated = try decoded.validated()
    let model = PHOTONModel(validated)
    let tokenArray = MLXArray(sampleTokens).reshaped(1, sampleTokens.count)
    let loss = try PHOTONUpcycler.evaluateLoss(model: model, tokens: tokenArray)
    let isFinite = loss.totalLoss.isFinite && loss.crossEntropyLoss.isFinite && loss.recursiveLoss.isFinite
    return PHOTONGateCCheckSummary(
        modelID: directory.lastPathComponent,
        levelCount: validated.levels.count,
        chunkFactors: validated.levels.map(\.chunkFactor),
        crossEntropyLoss: loss.crossEntropyLoss,
        recursiveLoss: loss.recursiveLoss,
        finiteLogits: isFinite
    )
}
```

CLI real-model Gate C command (via `agent-bus` lock):
```bash
AGENT_NAME=agy "$HOME/Library/Application Support/basalt-agents/bin/bus" run \
  --claim "Gate C PHOTON MLX check" --minutes 10 --ref "#1255" -- \
  .build/release/basalt serve --rest --model goodmai/Qwen3-4B-Instruct-2507-PHOTON-MLX --pin-model
```
