import math
import unittest
from collections.abc import Sequence

import colab_pv_macaq_streamed as pv


class RoundedGridTests(unittest.TestCase):
    @staticmethod
    def weights(phase: int) -> list[float]:
        return [
            math.sin(i * 1.77 + phase) * 0.03 + math.cos(i * 0.137) * 0.021 + (i * 11 % 97 - 48) * 0.0005
            for i in range(8 * 128)
        ]

    def check_grid(
        self,
        weights: Sequence[float],
        q: bytes,
        scale: Sequence[float],
        bias: Sequence[float],
        pre: Sequence[float],
        *,
        before: float,
        after: float,
    ) -> None:
        self.assertEqual(len(q), len(weights))
        rotated = [code * scale[i // 64] + bias[i // 64] for i, code in enumerate(q)]
        recon = [v * pre[i % 128] for i, v in enumerate(pv.wht_blocks_py(rotated, 8, 128, 64))]
        measured = pv.sqnr_db_py(weights, recon)
        self.assertAlmostEqual(measured, after, delta=0.001)
        self.assertGreater(measured, 42.0)
        self.assertGreater(measured, before + 1.25)

    def test_packed_codes_use_exported_bf16_parameters(self) -> None:
        for phase in (1, 2):
            with self.subTest(phase=phase):
                weights = self.weights(phase)
                result = pv.quantize_pv_macaq_2d_py(weights, 8, 128, 8, 64, 64)
                params = [pv.bf16_bytes_to_f32_py(result[k].data) for k in ("scales", "biases", "pre_scale")]
                self.check_grid(
                    weights, result["weight"].data, *params,
                    before=result["sqnr_before_db"], after=result["sqnr_after_db"],
                )

    def test_numpy_codes_use_exported_bf16_parameters(self) -> None:
        if pv.np is None:
            self.skipTest("NumPy unavailable")
        for phase in (1, 2):
            with self.subTest(phase=phase):
                weights = pv.np.asarray(self.weights(phase), dtype=pv.np.float32).reshape(8, 128)
                result = pv.quantize_pv_macaq_2d_np(weights, 8, 64, 64)
                params = [result[k].ravel().tolist() for k in ("scales", "biases", "pre_scale")]
                q = pv.pack_uint32_bits_np(result["weight_q"], 8).astype("<u4").tobytes()
                self.check_grid(
                    weights.ravel().tolist(), q, *params,
                    before=result["sqnr_before_db"], after=result["sqnr_after_db"],
                )

    def test_zero_matrix_preserves_equal_score(self) -> None:
        weights = [0.0] * 128
        result = pv.quantize_pv_macaq_2d_py(weights, 1, 128, 8, 64, 64)
        self.assertEqual(result["weight"].data, bytes(128))
        self.assertEqual(result["recon"], weights)
        self.assertEqual(result["sqnr_after_db"], result["sqnr_before_db"])
