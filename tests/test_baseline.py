from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from caramel2_baseline.audio import guidance_schedule, master_audio, score_candidates
from caramel2_baseline.engine import CaramelEngine, CaramelTokenizer
from caramel2_baseline.model import (
    Attention,
    CaramelAcousticModel,
    FlowEstimator,
    PatchEncoder,
    RotaryTable,
    rename_and_fuse_checkpoint,
)
from caramel2_baseline.vocoder import CaramelVocoder


class TokenizerTests(unittest.TestCase):
    def test_pause_tokens_and_whitespace(self):
        tokenizer = CaramelTokenizer.__new__(CaramelTokenizer)
        tokenizer._tok = SimpleNamespace(
            encode=lambda text, add_special_tokens=False: SimpleNamespace(ids=[7])
        )
        self.assertEqual(
            tokenizer.encode("  Hello   <p:200> world <p:500> "),
            [1, 7, 73442, 7, 73443],
        )
        with self.assertRaises(ValueError):
            tokenizer.encode("   ")


class CheckpointTests(unittest.TestCase):
    def test_rename_and_fuse(self):
        raw = {
            "feat_decoder.estimator.block.self_attn.q_proj.weight": torch.tensor([[1.0], [2.0]]),
            "feat_decoder.estimator.block.self_attn.k_proj.weight": torch.tensor([[3.0]]),
            "feat_decoder.estimator.block.self_attn.v_proj.weight": torch.tensor([[4.0]]),
            "feat_decoder.estimator.block.mlp.gate_proj.weight": torch.tensor([[5.0]]),
            "feat_decoder.estimator.block.mlp.up_proj.weight": torch.tensor([[6.0]]),
            "feat_encoder.special_token": torch.tensor([7.0]),
        }
        fused = rename_and_fuse_checkpoint(raw, estimator_prefix="feat_decoder.")
        self.assertIn("estimator.block.self_attn.qkv_proj.weight", fused)
        self.assertIn("estimator.block.mlp.gate_up_proj.weight", fused)
        self.assertIn("feat_encoder.special_token", fused)
        self.assertNotIn("estimator.block.self_attn.k_proj.weight", fused)
        self.assertNotIn("estimator.block.mlp.up_proj.weight", fused)
        torch.testing.assert_close(
            fused["estimator.block.self_attn.qkv_proj.weight"].float(),
            torch.tensor([[1.0], [2.0], [3.0], [4.0]]),
        )
        torch.testing.assert_close(
            fused["estimator.block.mlp.gate_up_proj.weight"].float(),
            torch.tensor([[5.0], [6.0]]),
        )


class AttentionTests(unittest.TestCase):
    def test_full_and_stepped_causal_attention_match(self):
        torch.manual_seed(4)
        attention = Attention(8, 2, 1, 4)
        rope = RotaryTable(4, 10000, 16, 16, [1.0, 1.0], [1.0, 1.0], 16)
        x = torch.randn(1, 3, 8)
        with torch.no_grad():
            full, _ = attention(x, rope.slice(3), causal=True)
            kc = torch.zeros(1, 1, 16, 4)
            vc = torch.zeros(1, 1, 16, 4)
            stepped = []
            for i in range(3):
                mask = (torch.arange(16) <= i).view(1, 1, 1, -1)
                out, kc, vc = attention.step(
                    x[:, i : i + 1], rope.at(i), kc, vc, i, mask
                )
                stepped.append(out)
            stepped = torch.cat(stepped, dim=1)
        torch.testing.assert_close(full, stepped, rtol=1e-5, atol=1e-6)


def tiny_config():
    return {
        "patch_size": 2,
        "feat_dim": 3,
        "max_length": 64,
        "fsq_dim": 4,
        "fsq_scale": 3,
        "backbone": {
            "vocab_size": 32,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_layers": 1,
            "num_heads": 2,
            "num_kv_heads": 1,
            "head_dim": 4,
            "rms_eps": 1e-5,
            "rope_theta": 10000,
            "max_pos": 32,
            "rope_orig_max_pos": 32,
            "rope_short_factor": [1.0, 1.0],
            "rope_long_factor": [1.0, 1.0],
            "residual_layers": 1,
            "residual_no_rope": True,
        },
        "encoder": {
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_layers": 1,
            "num_heads": 2,
            "head_dim": 4,
        },
        "flow": {
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_layers": 1,
            "num_heads": 2,
            "head_dim": 4,
        },
        "vocoder_rates": [2],
    }


class ComponentTests(unittest.TestCase):
    def test_patch_encoder_and_flow_shapes(self):
        cfg = tiny_config()
        rope = RotaryTable(4, 10000, 32, 32, [1.0, 1.0], [1.0, 1.0], 64)
        patch = PatchEncoder(cfg["encoder"], 1, 1e-5, rope, cfg["feat_dim"])
        flow = FlowEstimator(cfg["flow"], 1, 1e-5, rope, cfg["feat_dim"])
        with torch.no_grad():
            encoded = patch(torch.randn(2, 3, 2, 3))
            self.assertEqual(encoded.shape, (2, 3, 8))
            table = flow.time_table(np.linspace(1.0, 0.0, 5, dtype=np.float32))
            self.assertEqual(table.shape, (4, 1, 1, 8))
            velocity = flow.velocity(
                torch.randn(2, 4, 3),
                torch.randn(4, 2, 8),
                table[0],
                torch.randn(4, 4, 8),
            )
            self.assertEqual(velocity.shape, (4, 4, 3))

    def test_autoregressive_stop_and_cache_step(self):
        torch.manual_seed(8)
        model = CaramelAcousticModel(tiny_config()).float()
        engine = CaramelEngine.__new__(CaramelEngine)
        engine.model = model
        caches = tuple(
            torch.zeros(1, 1, 16, 4) for _ in range(4)
        )
        with torch.no_grad():
            out = engine._ar_step(
                torch.randn(1, 8), torch.randn(1, 2, 3), 3, caches
            )
        self.assertEqual(out[0].shape, (1,))
        self.assertIn(int(out[0].item()), (0, 1))
        self.assertEqual(out[1].shape, (1, 8))
        self.assertEqual(out[2].shape, (1, 8))
        self.assertEqual(len(out[3:]), 4)
        for cache in out[3:]:
            self.assertEqual(cache.shape, (1, 1, 16, 4))
            self.assertTrue(torch.isfinite(cache).all())


class VocoderTests(unittest.TestCase):
    @staticmethod
    def _state():
        torch.manual_seed(11)

        def weight(out_channels, kernel, in_channels):
            return torch.randn(out_channels, kernel, in_channels) * 0.03

        state = {
            "in0.w": weight(2, 7, 1),
            "in0.b": torch.zeros(2),
            "in1.w": weight(4, 1, 2),
            "in1.b": torch.zeros(4),
            "b0.sr_scale": torch.ones(1, 1, 4),
            "b0.sr_bias": torch.zeros(1, 1, 4),
            "b0.up_a": torch.full((1, 1, 4), 0.1),
            "b0.up_w": weight(2, 4, 4),
            "b0.up_b": torch.zeros(2),
            "out.a": torch.full((1, 1, 2), 0.1),
            "out.w": weight(1, 7, 2),
            "out.b": torch.zeros(1),
        }
        for ri in range(3):
            prefix = f"b0.r{ri}"
            state.update(
                {
                    f"{prefix}.a0": torch.full((1, 1, 2), 0.1),
                    f"{prefix}.w1": weight(2, 7, 1),
                    f"{prefix}.b1": torch.zeros(2),
                    f"{prefix}.a2": torch.full((1, 1, 2), 0.1),
                    f"{prefix}.w3": weight(2, 1, 2),
                    f"{prefix}.b3": torch.zeros(2),
                }
            )
        return state

    def test_full_and_chunked_decode_match(self):
        vocoder = CaramelVocoder("unused", [2], state_dict=self._state())
        latents = torch.randn(1, 3, 2) * 0.1
        full = vocoder.decode(latents)
        state = {}
        first = vocoder.decode(latents[:, :1], state)
        second = vocoder.decode(latents[:, 1:], state)
        chunked = np.concatenate([first, second])
        self.assertEqual(full.shape, (6,))
        self.assertEqual(chunked.shape, full.shape)
        np.testing.assert_allclose(chunked, full, rtol=2e-4, atol=2e-5)


class AudioTests(unittest.TestCase):
    def test_schedule_and_single_candidate(self):
        t, weights, zero = guidance_schedule(16)
        self.assertEqual(len(t), 17)
        self.assertEqual(len(weights), 16)
        self.assertEqual(zero, 1)
        candidate = (np.zeros((1, 1, 2), dtype=np.float32), np.zeros(10), True)
        self.assertEqual(score_candidates([candidate], np.zeros(2)), 0)

    def test_mastering_is_finite_and_limited(self):
        rate = 48000
        t = np.arange(rate // 2, dtype=np.float64) / rate
        audio = 0.1 * np.sin(2 * np.pi * 440 * t)
        mastered = master_audio(audio, rate=rate, codec_condition=False)
        self.assertTrue(np.isfinite(mastered).all())
        self.assertLessEqual(float(np.max(np.abs(mastered))), 10 ** (-1.35 / 20) + 1e-6)


if __name__ == "__main__":
    unittest.main()
