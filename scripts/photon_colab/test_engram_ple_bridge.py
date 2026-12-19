#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from engram_ple_bridge import (  # noqa: E402
    ENGRAM_PRIME,
    ENGRAM_SEED,
    HAS_TORCH,
    PHOTONEngramPLEPyTorch,
    PHOTONEngramSpec,
    PHOTONEngramStepCacheNumPy,
    PHOTONEngramStepCachePyTorch,
    PHOTONLoopedAdapterPyTorch,
    PHOTONLoopedSpec,
    PVMACaQProtectedBridgeSpec,
    SWIFT_ENGRAM_DEFAULT_GATE_INIT,
    UINT32_MASK,
    block_attn_res_numpy,
    engram_table_lookup_numpy,
    expected_engram_weight_schema,
    expected_looped_weight_schema,
    extract_engram_spec,
    extract_looped_specs,
    hash_ngram_indices_numpy,
    hash_ngram_indices_torch,
    hash_ngram_scalar,
    inject_engram_config,
    inject_looped_config,
    loop_adaln_gates_numpy,
    looped_adapter_execute_numpy,
    project_engram_numpy,
    relative_residual_norm_numpy,
    save_mlx_bridge_checkpoint,
    validate_weight_schema,
)

if HAS_TORCH:
    import torch


class EngramAndLoopedConfigParityTests(unittest.TestCase):
    def test_engram_spec_round_trip_and_aliases(self) -> None:
        spec = PHOTONEngramSpec(
            ngram_orders=(2, 3),
            hash_head_count=4,
            table_slots=128,
            sub_dim=8,
            frozen_at_one_x=True,
            attach_to_encoder=True,
            attach_to_local_decoder=True,
        ).validate()
        self.assertEqual(spec.table_count, 8)
        self.assertEqual(spec.total_embedding_dim, 64)
        self.assertEqual(spec.max_order, 3)

        base_cfg = {"model_type": "photon", "vocab_size": 128, "levels": 2, "hidden_dim": 64}
        merged = inject_engram_config(base_cfg, spec)
        self.assertIn("engram_spec", merged)
        self.assertEqual(
            set(merged["engram_spec"].keys()),
            {
                "ngram_orders",
                "hash_head_count",
                "table_slots",
                "sub_dim",
                "frozen_at_one_x",
                "attach_to_encoder",
                "attach_to_local_decoder",
            },
        )
        round_tripped = extract_engram_spec(json.loads(json.dumps(merged)))
        self.assertEqual(round_tripped, spec)

        alias_cfg = {
            "model_type": "photon",
            "engram": {
                "ngram_orders": [2],
                "hash_head_count": 2,
                "table_slots": 32,
                "sub_dim": 4,
                "frozen_at_1x": False,
                "attach_to_encoder": False,
            },
        }
        alias_spec = extract_engram_spec(alias_cfg)
        self.assertIsNotNone(alias_spec)
        assert alias_spec is not None
        self.assertFalse(alias_spec.frozen_at_one_x)
        self.assertFalse(alias_spec.attach_to_encoder)
        self.assertTrue(alias_spec.attach_to_local_decoder)

    def test_engram_spec_validation_bounds(self) -> None:
        for bad_orders in [(), (0,), (2, 2), (17,)]:
            with self.assertRaises(ValueError):
                PHOTONEngramSpec(ngram_orders=bad_orders, hash_head_count=4, table_slots=64, sub_dim=8).validate()
        for kwargs in [
            {"hash_head_count": 0},
            {"hash_head_count": 65},
            {"table_slots": 0},
            {"table_slots": 16_777_217},
            {"sub_dim": 0},
        ]:
            with self.assertRaises(ValueError):
                PHOTONEngramSpec(**kwargs).validate()

    def test_looped_and_protection_specs_round_trip_and_bounds(self) -> None:
        loop_spec = PHOTONLoopedSpec(
            max_loops=3, early_exit_threshold=0.01, use_block_attn_res=False, adaln_rank=12
        ).validate()
        prot_spec = PVMACaQProtectedBridgeSpec(
            routed_expert_bits=3,
            trunk_bits=4,
            protected_bridge_bits=16,
            custom_protected_patterns=("factual_ple",),
        ).validate()
        cfg = inject_looped_config({"model_type": "photon", "hidden_dim": 32}, loop_spec, prot_spec)
        dec_loop, dec_prot = extract_looped_specs(json.loads(json.dumps(cfg)))
        self.assertEqual(dec_loop, loop_spec)
        self.assertEqual(dec_prot, prot_spec)

        for bad_loop in [
            PHOTONLoopedSpec(max_loops=0),
            PHOTONLoopedSpec(max_loops=5),
            PHOTONLoopedSpec(early_exit_threshold=-0.01),
            PHOTONLoopedSpec(early_exit_threshold=float("nan")),
            PHOTONLoopedSpec(early_exit_threshold=float("inf")),
            PHOTONLoopedSpec(adaln_rank=0),
        ]:
            with self.assertRaises(ValueError):
                bad_loop.validate()

        for bad_prot in [
            PVMACaQProtectedBridgeSpec(routed_expert_bits=2),
            PVMACaQProtectedBridgeSpec(trunk_bits=8),
            PVMACaQProtectedBridgeSpec(protected_bridge_bits=4),
        ]:
            with self.assertRaises(ValueError):
                bad_prot.validate()

        self.assertTrue(prot_spec.is_protected_tensor_key("engram_table.embedding"))
        self.assertTrue(prot_spec.is_protected_tensor_key("loop_adaln.e_loop.weight"))
        self.assertTrue(prot_spec.is_protected_tensor_key("block_attn_res.query"))
        self.assertTrue(prot_spec.is_protected_tensor_key("levels.0.factual_ple.table"))
        self.assertEqual(prot_spec.bit_width("levels.1.encoder.layers.0.mlp.experts.0.gate_proj.weight"), 3)
        self.assertEqual(prot_spec.bit_width("trunk.layers.0.self_attn.q_proj.weight"), 4)
        self.assertEqual(prot_spec.bit_width("loop_adaln.e_loop.weight"), 16)


class EngramHashAndNumPyParityTests(unittest.TestCase):
    def test_hash_matches_swift_uint32_golden_vectors(self) -> None:
        spec = PHOTONEngramSpec(ngram_orders=(2, 3), hash_head_count=2, table_slots=4093, sub_dim=4)
        tokens = np.array([[3, 5, 9, 151935, 0]], dtype=np.int64)
        indices = hash_ngram_indices_numpy(tokens, spec)
        self.assertEqual(indices.shape, (1, 5, 4))
        self.assertEqual(indices.dtype, np.int32)

        # Explicitly verify exact Swift UInt32 FNV-1a-style arithmetic at every position and table.
        for t in range(tokens.shape[1]):
            col = 0
            for order_idx, order in enumerate(spec.ngram_orders):
                recent_first = [int(tokens[0, t - off]) if t >= off else 0 for off in range(order)]
                for head in range(spec.hash_head_count):
                    expected = hash_ngram_scalar(
                        recent_first,
                        order_idx=order_idx,
                        head=head,
                        hash_head_count=spec.hash_head_count,
                        table_slots=spec.table_slots,
                    )
                    # Cross-check raw 32-bit math directly against Swift formula.
                    seed = (ENGRAM_SEED * (order_idx * spec.hash_head_count + head + 1)) & UINT32_MASK
                    acc = seed
                    for tok in recent_first:
                        acc = ((acc ^ (tok & UINT32_MASK)) * ENGRAM_PRIME) & UINT32_MASK
                    acc = (acc ^ (acc >> 15)) & UINT32_MASK
                    raw_expected = acc % spec.table_slots
                    self.assertEqual(expected, raw_expected)
                    self.assertEqual(int(indices[0, t, col]), expected)
                    col += 1

    def test_hash_1d_equals_2d_and_handles_negative_int32_bits(self) -> None:
        spec = PHOTONEngramSpec(ngram_orders=(1, 2, 4), hash_head_count=3, table_slots=257, sub_dim=4)
        seq = [42, -1, 2_147_483_647, 7, 13]
        idx_1d = hash_ngram_indices_numpy(seq, spec)
        idx_2d = hash_ngram_indices_numpy([seq], spec)
        np.testing.assert_array_equal(idx_1d, idx_2d)
        self.assertTrue(np.all((idx_1d >= 0) & (idx_1d < spec.table_slots)))

    def test_full_vs_step_and_mixed_cache_parity(self) -> None:
        rng = np.random.default_rng(1352)
        spec = PHOTONEngramSpec(
            ngram_orders=(2, 3), hash_head_count=4, table_slots=64, sub_dim=8, frozen_at_one_x=True
        )
        embedding = (rng.standard_normal((spec.table_count, spec.table_slots, spec.sub_dim)) * 0.02).astype(
            np.float32
        )
        batch = 2
        for prompt_len in (1, 5, 9, 17):
            ids = np.array([(i * 7 + 3) % 128 for i in range(batch * prompt_len)], dtype=np.int32).reshape(
                batch, prompt_len
            )
            full = engram_table_lookup_numpy(ids, embedding, spec, cache=None)
            self.assertEqual(full.shape, (batch, prompt_len, spec.total_embedding_dim))
            # Position 0 has no complete bigram or trigram -> strictly zeros.
            self.assertEqual(float(np.max(np.abs(full[:, :1, :]))), 0.0)

            step_cache = PHOTONEngramStepCacheNumPy(spec.max_order)
            stepped = []
            for t in range(prompt_len):
                out = engram_table_lookup_numpy(ids[:, t : t + 1], embedding, spec, cache=step_cache)
                self.assertEqual(step_cache.offset, t + 1)
                self.assertLessEqual(0 if step_cache.trailing_tokens is None else step_cache.trailing_tokens.shape[1], spec.max_order - 1)
                stepped.append(out)
            streamed = np.concatenate(stepped, axis=1)
            self.assertEqual(float(np.max(np.abs(full - streamed))), 0.0)

            if prompt_len > 2:
                mixed_cache = PHOTONEngramStepCacheNumPy(spec.max_order)
                parts = [engram_table_lookup_numpy(ids[:, :2], embedding, spec, cache=mixed_cache)]
                for t in range(2, prompt_len):
                    parts.append(engram_table_lookup_numpy(ids[:, t : t + 1], embedding, spec, cache=mixed_cache))
                mixed = np.concatenate(parts, axis=1)
                self.assertEqual(float(np.max(np.abs(full - mixed))), 0.0)

    def test_zero_init_step0_identity_and_schema_safetensors_export(self) -> None:
        rng = np.random.default_rng(77)
        spec = PHOTONEngramSpec(ngram_orders=(2, 3), hash_head_count=2, table_slots=32, sub_dim=4)
        enc_dim, hid_dim = 12, 24
        schema = expected_engram_weight_schema(spec, photon_encoder_dim=enc_dim, photon_hidden_dim=hid_dim)
        self.assertEqual(
            set(schema.keys()),
            {
                "engram_table.embedding",
                "encoder_engram_norm.weight",
                "encoder_engram_proj.weight",
                "encoder_engram_gate",
                "decoder_engram_norm.weight",
                "decoder_engram_proj.weight",
                "decoder_engram_gate",
            },
        )
        # Every exported Engram key must be protected from 3/4-bit quantization under PV-MACaQ.
        prot = PVMACaQProtectedBridgeSpec()
        for key in schema:
            self.assertTrue(prot.is_protected_tensor_key(key), f"Expected protected key: {key}")

        weights = {
            "engram_table.embedding": (rng.standard_normal(schema["engram_table.embedding"]) * 0.02).astype(np.float32),
            "encoder_engram_norm.weight": np.ones(schema["encoder_engram_norm.weight"], dtype=np.float32),
            "encoder_engram_proj.weight": (rng.standard_normal(schema["encoder_engram_proj.weight"]) * 0.05).astype(np.float32),
            "encoder_engram_gate": np.zeros(schema["encoder_engram_gate"], dtype=np.float32),
            "decoder_engram_norm.weight": np.ones(schema["decoder_engram_norm.weight"], dtype=np.float32),
            "decoder_engram_proj.weight": (rng.standard_normal(schema["decoder_engram_proj.weight"]) * 0.05).astype(np.float32),
            "decoder_engram_gate": np.zeros(schema["decoder_engram_gate"], dtype=np.float32),
        }
        validate_weight_schema(weights, schema)

        tokens = np.array([[1, 2, 3, 4, 5, 6]], dtype=np.int32)
        feats = engram_table_lookup_numpy(tokens, weights["engram_table.embedding"], spec)
        enc_hidden = rng.standard_normal((1, 6, enc_dim)).astype(np.float32)
        dec_hidden = rng.standard_normal((1, 6, hid_dim)).astype(np.float32)
        enc_out = project_engram_numpy(
            feats,
            weights["encoder_engram_norm.weight"],
            weights["encoder_engram_proj.weight"],
            weights["encoder_engram_gate"],
            hidden=enc_hidden,
        )
        dec_out = project_engram_numpy(
            feats,
            weights["decoder_engram_norm.weight"],
            weights["decoder_engram_proj.weight"],
            weights["decoder_engram_gate"],
            hidden=dec_hidden,
        )
        self.assertEqual(float(np.max(np.abs(enc_out - enc_hidden))), 0.0)
        self.assertEqual(float(np.max(np.abs(dec_out - dec_hidden))), 0.0)

        # Round-trip safetensors + config.json export.
        from safetensors.numpy import load_file

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path, wt_path = save_mlx_bridge_checkpoint(
                tmp,
                inject_engram_config({"model_type": "photon", "hidden_dim": hid_dim}, spec),
                weights,
            )
            loaded_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(extract_engram_spec(loaded_cfg), spec)
            loaded_weights = load_file(str(wt_path))
            validate_weight_schema(loaded_weights, schema)
            for k in schema:
                np.testing.assert_array_equal(loaded_weights[k], weights[k])

        # Decoder-only schema omits encoder_engram_* keys.
        dec_only = PHOTONEngramSpec(
            ngram_orders=(2, 3), hash_head_count=2, table_slots=32, sub_dim=4, attach_to_encoder=False
        )
        dec_only_schema = expected_engram_weight_schema(dec_only, enc_dim, hid_dim)
        self.assertNotIn("encoder_engram_proj.weight", dec_only_schema)
        self.assertIn("decoder_engram_proj.weight", dec_only_schema)

        # Prefixed schema and negative schema validation checks.
        prefixed = expected_engram_weight_schema(dec_only, enc_dim, hid_dim, prefix="engram_ple")
        self.assertIn("engram_ple.engram_table.embedding", prefixed)
        self.assertIn("engram_ple.decoder_engram_gate", prefixed)
        with self.assertRaises(ValueError):
            validate_weight_schema({}, schema)
        bad_shape = dict(weights)
        bad_shape["encoder_engram_gate"] = np.zeros((1, enc_dim), dtype=np.float32)
        with self.assertRaises(ValueError):
            validate_weight_schema(bad_shape, schema)


class LoopedAdapterNumPyParityTests(unittest.TestCase):
    def _make_weights(self, spec: PHOTONLoopedSpec, hidden_dim: int, seed: int = 1354) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        schema = expected_looped_weight_schema(spec, hidden_dim=hidden_dim)
        weights: dict[str, np.ndarray] = {
            "loop_adaln.e_loop.weight": (rng.standard_normal(schema["loop_adaln.e_loop.weight"]) * 0.1).astype(np.float32),
            "loop_adaln.down_proj.weight": (rng.standard_normal(schema["loop_adaln.down_proj.weight"]) * 0.1).astype(np.float32),
            "loop_adaln.up_proj.weight": (rng.standard_normal(schema["loop_adaln.up_proj.weight"]) * 0.1).astype(np.float32),
            "loop_adaln.up_proj.bias": np.zeros(schema["loop_adaln.up_proj.bias"], dtype=np.float32),
            "loop_adaln.norm.weight": np.ones(schema["loop_adaln.norm.weight"], dtype=np.float32),
        }
        if spec.use_block_attn_res:
            weights["block_attn_res.key_norm.weight"] = np.ones(schema["block_attn_res.key_norm.weight"], dtype=np.float32)
            weights["block_attn_res.query"] = (rng.standard_normal(schema["block_attn_res.query"]) * 0.02).astype(np.float32)
        validate_weight_schema(weights, schema)
        return weights

    def test_looped_schema_protection_and_fixed_four_loops(self) -> None:
        spec = PHOTONLoopedSpec(max_loops=4, early_exit_threshold=0.0, use_block_attn_res=True, adaln_rank=8)
        hidden_dim = 32
        schema = expected_looped_weight_schema(spec, hidden_dim=hidden_dim)
        self.assertEqual(
            set(schema.keys()),
            {
                "loop_adaln.e_loop.weight",
                "loop_adaln.down_proj.weight",
                "loop_adaln.up_proj.weight",
                "loop_adaln.up_proj.bias",
                "loop_adaln.norm.weight",
                "block_attn_res.key_norm.weight",
                "block_attn_res.query",
            },
        )
        prot = PVMACaQProtectedBridgeSpec()
        for key in schema:
            self.assertTrue(prot.is_protected_tensor_key(key), f"Expected protected key: {key}")

        weights = self._make_weights(spec, hidden_dim)
        latents = (np.random.default_rng(19).standard_normal((2, 3, hidden_dim)) * 0.25).astype(np.float32)
        res = looped_adapter_execute_numpy(
            latents,
            weights=weights,
            spec=spec,
            trunk_pass=lambda x, idx: x * np.float32(0.25 / (idx + 1)),
        )
        self.assertEqual(res.executed_loops, 4)
        self.assertFalse(res.stopped_early)
        self.assertEqual(len(res.stopping_residuals), 4)
        self.assertTrue(all(math.isfinite(r) and r >= 0.0 for r in res.stopping_residuals))
        self.assertEqual(res.hidden_states.shape, (2, 3, hidden_dim))
        self.assertTrue(np.all(np.isfinite(res.hidden_states)))

        empty = looped_adapter_execute_numpy(
            np.zeros((1, 0, hidden_dim), dtype=np.float32),
            weights=weights,
            spec=spec,
            trunk_pass=lambda x, _: x,
        )
        self.assertEqual(empty.executed_loops, 0)
        self.assertEqual(empty.stopping_residuals, [])
        self.assertFalse(empty.stopped_early)

    def test_stable_stop_early_halting_and_block_attn_res(self) -> None:
        spec = PHOTONLoopedSpec(max_loops=4, early_exit_threshold=0.05, use_block_attn_res=True, adaln_rank=8)
        hidden_dim = 32
        weights = self._make_weights(spec, hidden_dim, seed=2026)
        latents = np.ones((1, 2, hidden_dim), dtype=np.float32)

        def trunk_fn(x: np.ndarray, loop_idx: int) -> np.ndarray:
            if loop_idx == 0:
                return np.ones_like(x) * np.float32(2.0)
            return np.zeros_like(x)

        res = looped_adapter_execute_numpy(latents, weights=weights, spec=spec, trunk_pass=trunk_fn)
        self.assertTrue(res.stopped_early)
        self.assertEqual(res.executed_loops, 2)
        self.assertEqual(len(res.stopping_residuals), 2)
        self.assertGreater(res.stopping_residuals[0], 0.05)
        self.assertLess(res.stopping_residuals[1], 0.05)

        # Single-state BlockAttnRes is exact identity; multi-state differs from identity.
        single = block_attn_res_numpy(
            [latents], weights["block_attn_res.key_norm.weight"], weights["block_attn_res.query"]
        )
        np.testing.assert_array_equal(single, latents)
        multi = block_attn_res_numpy(
            [latents, latents * 1.4 + 0.1, latents * 0.6 - 0.2],
            weights["block_attn_res.key_norm.weight"],
            weights["block_attn_res.query"],
        )
        self.assertGreater(float(np.max(np.abs(multi - latents))), 1e-3)

        # Zero up_proj gives shift=0, scale=0, gate=0.5 (exact Swift formula 0.5 + 0.5*tanh(0)).
        zero_w = dict(weights)
        zero_w["loop_adaln.up_proj.weight"] = np.zeros_like(weights["loop_adaln.up_proj.weight"])
        zero_w["loop_adaln.up_proj.bias"] = np.zeros_like(weights["loop_adaln.up_proj.bias"])
        shift, scale, gate = loop_adaln_gates_numpy(zero_w, 0, spec.max_loops, hidden_dim, np.dtype(np.float32))
        self.assertEqual(float(np.max(np.abs(shift))), 0.0)
        self.assertEqual(float(np.max(np.abs(scale))), 0.0)
        self.assertAlmostEqual(float(np.max(np.abs(gate - 0.5))), 0.0, places=6)

        # Verify relative residual norm eps floor when current is zero.
        self.assertAlmostEqual(
            relative_residual_norm_numpy(np.zeros((1, 2), dtype=np.float32), np.zeros((1, 2), dtype=np.float32), eps=1e-6),
            0.0,
            places=6,
        )

        # Loop index clamping matches Swift max(0, min(maxLoops - 1, loopIndex)).
        g_neg = loop_adaln_gates_numpy(weights, -5, spec.max_loops, hidden_dim, np.dtype(np.float32))
        g_zero = loop_adaln_gates_numpy(weights, 0, spec.max_loops, hidden_dim, np.dtype(np.float32))
        g_hi = loop_adaln_gates_numpy(weights, 99, spec.max_loops, hidden_dim, np.dtype(np.float32))
        g_last = loop_adaln_gates_numpy(weights, spec.max_loops - 1, spec.max_loops, hidden_dim, np.dtype(np.float32))
        for a, b in zip(g_neg, g_zero):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(g_hi, g_last):
            np.testing.assert_array_equal(a, b)

        # Safetensors + config.json round-trip without block_attn_res.
        from safetensors.numpy import load_file

        no_attn_spec = PHOTONLoopedSpec(max_loops=2, early_exit_threshold=0.0, use_block_attn_res=False, adaln_rank=4)
        no_attn_schema = expected_looped_weight_schema(no_attn_spec, hidden_dim=hidden_dim)
        self.assertNotIn("block_attn_res.query", no_attn_schema)
        no_attn_weights = self._make_weights(no_attn_spec, hidden_dim=hidden_dim, seed=99)
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path, wt_path = save_mlx_bridge_checkpoint(
                tmp,
                inject_looped_config({"model_type": "photon", "hidden_dim": hidden_dim}, no_attn_spec),
                no_attn_weights,
            )
            dec_loop, _ = extract_looped_specs(json.loads(cfg_path.read_text(encoding="utf-8")))
            self.assertEqual(dec_loop, no_attn_spec)
            loaded = load_file(str(wt_path))
            validate_weight_schema(loaded, no_attn_schema)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local environment")
class PyTorchBridgeParityTests(unittest.TestCase):
    def test_engram_pytorch_matches_numpy_and_step0_identity_and_grads(self) -> None:
        torch.manual_seed(1352)
        spec = PHOTONEngramSpec(
            ngram_orders=(2, 3), hash_head_count=4, table_slots=64, sub_dim=8, frozen_at_one_x=True
        )
        enc_dim, hid_dim = 12, 24
        mod = PHOTONEngramPLEPyTorch(spec, photon_encoder_dim=enc_dim, photon_hidden_dim=hid_dim, gate_init=0.0)
        tokens = torch.tensor([[3, 5, 9, 11, 14, 17, 21, 25]], dtype=torch.int64)

        # Hash bit-for-bit parity against NumPy.
        np.testing.assert_array_equal(
            hash_ngram_indices_torch(tokens, spec).numpy(),
            hash_ngram_indices_numpy(tokens.numpy(), spec),
        )

        # Step-0 zero-init identity + non-zero gradient to gates + frozen embedding table.
        enc_hidden = torch.randn(1, 8, enc_dim)
        dec_hidden = torch.randn(1, 8, hid_dim)
        out = mod(tokens, encoder_hidden=enc_hidden, decoder_hidden=dec_hidden)
        self.assertEqual(float((out.encoder_states - enc_hidden).abs().max().item()), 0.0)
        self.assertEqual(float((out.decoder_states - dec_hidden).abs().max().item()), 0.0)

        loss = (out.encoder_states - 0.5).pow(2).mean() + (out.decoder_states + 0.25).pow(2).mean()
        loss.backward()
        self.assertIsNone(mod.engram_table.embedding.grad)
        assert mod.encoder_engram_gate is not None and mod.encoder_engram_gate.grad is not None
        assert mod.decoder_engram_gate is not None and mod.decoder_engram_gate.grad is not None
        self.assertGreater(float(mod.encoder_engram_gate.grad.abs().max().item()), 0.0)
        self.assertGreater(float(mod.decoder_engram_gate.grad.abs().max().item()), 0.0)

        # Non-zero gate matches NumPy reference & step cache parity.
        with torch.no_grad():
            mod.encoder_engram_gate.fill_(SWIFT_ENGRAM_DEFAULT_GATE_INIT)
            mod.decoder_engram_gate.fill_(SWIFT_ENGRAM_DEFAULT_GATE_INIT)
        full_out = mod(tokens, encoder_hidden=enc_hidden, decoder_hidden=dec_hidden)
        cache = PHOTONEngramStepCachePyTorch(spec.max_order)
        stepped_feats = [mod.lookup_one_x_engram(tokens[:, t : t + 1], cache=cache) for t in range(tokens.shape[1])]
        self.assertEqual(
            float((full_out.one_x_engram_features - torch.cat(stepped_feats, dim=1)).abs().max().item()), 0.0
        )

        exported = mod.export_mlx_state_dict()
        np_feats = engram_table_lookup_numpy(tokens.numpy(), exported["engram_table.embedding"].numpy(), spec)
        np_enc = project_engram_numpy(
            np_feats,
            exported["encoder_engram_norm.weight"].numpy(),
            exported["encoder_engram_proj.weight"].numpy(),
            exported["encoder_engram_gate"].numpy(),
            hidden=enc_hidden.numpy(),
        )
        self.assertLess(float(np.max(np.abs(full_out.encoder_states.detach().numpy() - np_enc))), 1e-5)

        # Unfrozen 1x table receives non-zero gradient.
        unfrozen_spec = PHOTONEngramSpec(
            ngram_orders=(2, 3), hash_head_count=2, table_slots=32, sub_dim=4, frozen_at_one_x=False
        )
        unfrozen_mod = PHOTONEngramPLEPyTorch(unfrozen_spec, photon_encoder_dim=8, photon_hidden_dim=16, gate_init=0.1)
        unfrozen_out = unfrozen_mod(tokens)
        unfrozen_out.decoder_states.pow(2).mean().backward()
        assert unfrozen_mod.engram_table.embedding.grad is not None
        self.assertGreater(float(unfrozen_mod.engram_table.embedding.grad.abs().max().item()), 0.0)

    def test_looped_adapter_pytorch_matches_numpy_and_trains(self) -> None:
        torch.manual_seed(1354)
        spec = PHOTONLoopedSpec(max_loops=4, early_exit_threshold=0.05, use_block_attn_res=True, adaln_rank=8)
        hidden_dim = 32
        adapter = PHOTONLoopedAdapterPyTorch(spec, hidden_dim=hidden_dim, zero_init_up_proj=False)
        exported = adapter.export_mlx_state_dict()
        np_weights = {k: v.numpy() for k, v in exported.items()}

        latents = torch.ones(1, 2, hidden_dim, dtype=torch.float32)

        def trunk_pt(x: torch.Tensor, idx: int) -> torch.Tensor:
            return torch.ones_like(x) * 2.0 if idx == 0 else torch.zeros_like(x)

        def trunk_np(x: np.ndarray, idx: int) -> np.ndarray:
            return np.ones_like(x) * np.float32(2.0) if idx == 0 else np.zeros_like(x)

        adapter.eval()
        res_pt = adapter.execute(latents, trunk_pt)
        res_np = looped_adapter_execute_numpy(latents.numpy(), np_weights, spec, trunk_np)
        self.assertTrue(res_pt.stopped_early)
        self.assertEqual(res_pt.executed_loops, res_np.executed_loops)
        self.assertLess(float(np.max(np.abs(res_pt.hidden_states.detach().numpy() - res_np.hidden_states))), 1e-5)

        # Training mode runs all max_loops and flows gradients to e_loop, AdaLN, and BlockAttnRes.
        adapter.train()
        res_train = adapter.execute(latents, lambda x, idx: x * (0.2 / (idx + 1)))
        self.assertEqual(res_train.executed_loops, spec.max_loops)
        self.assertFalse(res_train.stopped_early)
        res_train.hidden_states.pow(2).mean().backward()
        assert adapter.loop_adaln.e_loop.weight.grad is not None
        assert adapter.block_attn_res is not None and adapter.block_attn_res.query.grad is not None
        self.assertGreater(float(adapter.loop_adaln.e_loop.weight.grad.abs().max().item()), 0.0)
        self.assertGreater(float(adapter.block_attn_res.query.grad.abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
