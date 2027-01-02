"""Full PyTorch CPU validation suite for HaloFlash-2 (run by the operator inside training venv, GPU hidden).

Run:
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" \
    nice -n15 taskset -c 5 env OMP_NUM_THREADS=1 python3 -B -m unittest \
    discover -s haloflash2/tests -p "test_haloflash2_torch.py" -v
"""

from __future__ import annotations

import contextlib
import gc
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import torch

if torch.cuda.is_available():
    raise RuntimeError("CPU tests only: hide GPU devices before running test_haloflash2_torch.py")

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from haloflash2 import checkpoint as hf_ckpt
from haloflash2 import config as hf_cfg
from haloflash2 import guard_bridge as gb
from haloflash2 import model as hf_model
from haloflash2 import objective as hf_obj
from haloflash2 import ref_numpy as rnp
from haloflash2 import trainer as hf_tr


@contextlib.contextmanager
def private_temp_dir(prefix: str):
    with tempfile.TemporaryDirectory(prefix=prefix) as d:
        yield Path(d)


def small_cfg(**overrides) -> hf_cfg.HaloFlash2Config:
    base = dict(
        name="Small-Torch-Test",
        hidden_size=32,
        vocab_size=96,
        k_slots=10,
        d_model=32,
        n_layers=4,
        n_heads=4,
        d_ff=64,
        d_tap_bottleneck=8,
        kv_shared_dim=16,
        k_window=8,
        k_index_topk=16,
        conv_group_size=8,
        selector_rank=16,
        selector_topk=8,
        d_head=32,
        d_emb=32,
        vocab_mode="full_tp3",
        shortlist_size=0,
        tie_embeddings=True,
        allow_any_k=False,
    )
    base.update(overrides)
    return hf_cfg.HaloFlash2Config(**base)


class HaloFlash2TorchTests(unittest.TestCase):
    def test_exact_parameter_count_and_numpy_numerical_parity(self):
        for cfg in (
            small_cfg(vocab_mode="full_tp3", d_head=32, d_emb=32),
            small_cfg(vocab_mode="full_replicated", d_ff=48, d_head=16, d_emb=16),
            small_cfg(vocab_mode="shortlist32k", shortlist_size=48, tie_embeddings=False, d_head=24, d_emb=16),
        ):
            sl_np = np.arange(cfg.shortlist_size, dtype=np.int32) if cfg.vocab_mode == "shortlist32k" else None
            sl_pt = torch.from_numpy(sl_np) if sl_np is not None else None
            np_m = rnp.HaloFlash2NumPy(cfg, shortlist_ids=sl_np, seed=101)
            pt_m = hf_model.HaloFlash2(cfg, shortlist_ids=sl_pt, compute_dtype=torch.float32).eval()
            est = hf_cfg.estimate_haloflash2(cfg)
            self.assertEqual(pt_m.parameter_count(), est["total_params"])
            self.assertEqual(pt_m.parameter_count(), np_m.parameter_count())

            with torch.no_grad():
                for name, param in pt_m.named_parameters():
                    self.assertIn(name, np_m.params)
                    param.copy_(torch.from_numpy(np_m.params[name]))

            rng = np.random.default_rng(202)
            taps = rng.normal(0.0, 0.5, size=(2, 4, cfg.hidden_size)).astype(np.float32)
            atoks = np.array([5, 11], dtype=np.int64)
            skv = rng.normal(0.0, 0.5, size=(2, 4, cfg.k_shared_pos, cfg.kv_shared_dim)).astype(np.float32)
            smask = np.ones((2, 4, cfg.k_shared_pos), dtype=bool)
            smask[:, :, -3:] = False

            np_fwd, _ = np_m.forward_with_cache(taps, atoks, skv, smask)
            pt_fwd = pt_m(
                torch.from_numpy(taps),
                torch.from_numpy(atoks),
                torch.from_numpy(skv),
                torch.from_numpy(smask),
                return_aux=True,
                compute_dtype=torch.float32,
            )
            diff = float(np.max(np.abs(np_fwd["logits"] - pt_fwd["logits"].detach().numpy())))
            self.assertLess(diff, 1e-4, f"PyTorch vs NumPy logit drift {diff} for {cfg.vocab_mode}")

            np_prop = np_m.propose_deterministic(taps, atoks, skv, smask, use_selector=True)["proposals"]
            pt_prop = pt_m.propose_deterministic(
                torch.from_numpy(taps),
                torch.from_numpy(atoks),
                torch.from_numpy(skv),
                torch.from_numpy(smask),
                use_selector=True,
                compute_dtype=torch.float32,
            )["proposals"].numpy()
            self.assertTrue(np.array_equal(np_prop, pt_prop), f"proposals mismatch for {cfg.vocab_mode}")

    def test_guarded_two_stage_training_reload_and_zero_tensor_leak(self):
        lm = rnp.SyntheticYocoTargetLM(vocab_size=96, hidden_size=32, kv_shared_dim=16, k_window=8, k_index_topk=16, seed=303)
        train_traces = [
            lm.generate_trace(prompt_tokens=[3 + i * 2, 4 + i * 2, 5 + i * 2, 6 + i * 2, 7 + i * 2], gen_len=18, teacher_k=12, split="train", trace_id=f"tr-{i}")
            for i in range(6)
        ]
        val_traces = [
            lm.generate_trace(prompt_tokens=[50 + i * 3, 51 + i * 3, 52 + i * 3, 53 + i * 3, 54 + i * 3], gen_len=18, teacher_k=12, split="val", trace_id=f"va-{i}")
            for i in range(2)
        ]

        cfg = small_cfg(vocab_mode="full_tp3", k_slots=10)
        tcfg = hf_tr.HaloFlash2TrainConfig(
            stage1_epochs=1,
            stage2_epochs=1,
            stride=3,
            batch_blocks=2,
            grad_accum=2,
            stage1_lr=3e-3,
            stage2_lr=1e-3,
            teacher_mode="captured_kl_ce",
            init_mode="trace_svd",
            guard_every_updates=1,
            compute_dtype="fp32",
            export_dtype="bf16",
            log_every_updates=100,
        )

        seen_refs: dict[str, weakref.ref] = {}
        orig_opt = hf_tr._build_optimizer
        orig_rel = hf_tr._release_device_cache
        checked_release = [False]

        def track_opt(model, lr, cfg_t):
            seen_refs.update((n, weakref.ref(p)) for n, p in model.named_parameters() if p.requires_grad)
            return orig_opt(model, lr, cfg_t)

        def check_release(dev):
            orig_rel(dev)
            if seen_refs and not checked_release[0]:
                gc.collect()
                alive = [n for n, r in seen_refs.items() if r() is not None]
                checked_release[0] = True
                self.assertEqual(alive, [], f"training tensors leaked across reload boundary: {alive[:5]}")

        phases: set[str] = set()

        def strict_guard(stage, phase, *, device, needed_extra_bytes=0, metadata=None):
            p = gb.stage_phase(stage)
            phases.add(p)
            return {"ok": True, "phase": p}

        with private_temp_dir("hf2-torch-train-") as tmp:
            with patch.object(hf_tr, "_build_optimizer", track_opt), patch.object(hf_tr, "_release_device_cache", check_release):
                rep = hf_tr.run_haloflash2_training(
                    cfg,
                    tcfg,
                    train_traces,
                    val_traces,
                    tmp / "run",
                    device="cpu",
                    vram_guard=strict_guard,
                    verbose=False,
                )
            self.assertTrue(checked_release[0])
            self.assertFalse(rep["test_scored"])
            self.assertEqual(phases, {"init", "train", "eval", "reload"})
            reloaded, _ = hf_ckpt.load_checkpoint(rep["best_dir"], device="cpu", compute_dtype=torch.bfloat16)
            re_eval = hf_obj.evaluate_validation(reloaded, val_traces, device="cpu", compute_dtype=torch.bfloat16)
            self.assertEqual(re_eval["tau"], rep["best_val_tau"])


if __name__ == "__main__":
    unittest.main()
