# Inspecting Hy4.1-Flash mixed weights

The [Tencent INT4 checkpoint](https://huggingface.co/tencent/Hy4.1-flash-INT4/tree/511b3709fccd1889fbc2f5abb8b957fbdbaf1872) uses several quantization groups. The generic compressed-tensors importer stops at `config.json` because one integer layout cannot represent them. Keep the `mixed-precision` marker and all groups intact. Removing a group can cause the remaining decoder to interpret other tensors incorrectly.

| Layer 1 path below `model.layers.1` | Expected interpretation |
|---|---|
| `mlp.experts.gate_up_proj_packed` and `gate_up_proj_scale` | Stacked INT4 gate and up projections, groups of 128 |
| `mlp.experts.down_proj_packed` and `down_proj_scale` | Stacked INT4 down projections, groups of 128 |
| `self_attn.q_b_proj.weight` and `q_b_proj.weight_scale` | FP8 attention with 128 × 128 scale blocks |

The expert axis is shared by each packed tensor and its scale tensor. Preserve it when splitting gate and up rows. The configuration describes individual experts, but the index stores them together. Renaming a stacked tensor to `.weight_packed` still leaves three dimensions for a decoder that expects a matrix.

The DFly group also contains an FP8 private head and four INT4 logit correction projections. Each of those four projections has `.weight_packed`, `.weight_scale` and `.weight_shape` entries. An intact index alone does not verify packed value order, scale interpretation, activation quantization or generation. Check those separately before attempting a full load.
