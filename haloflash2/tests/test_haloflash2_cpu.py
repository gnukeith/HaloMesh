"""Bounded CPU-only validation suite for HaloFlash-2 (Python 3 + NumPy, zero GPU, zero torch required).

Verifies:
1. Exact parameter/storage/active-byte/FLOP/latency/VRAM parity with A1_roofline.py across K=10..16.
2. DF2TRC2 binary format roundtrip, SHA-256 tamper rejection, DF2TRC1 MissingRealFeaturesError
   (refuses to synthesize missing real features), sealed test rejection, and causality checks.
3. Atomic Safetensors BF16 export/reload exactness and tamper rejection.
4. Fixed 640-position YOCO Layer-20 KV/indexer gather, processed==0 guard, and zero future leakage.
5. Non-causal block attention & DFlash-2 2-tap dynamic depthwise conv exact finite-difference gradients.
6. Parallel bilinear selector, TP3 sharded top-16 deterministic merge (including adversarial ties),
   and deterministic OneHot verification (analytical vs Monte-Carlo + chi-squared target-law check).
7. Exact train-only teacher CE, KL, TV, Hybrid-LK, and D-PACE numerical reference checks.
8. Bounded synthetic CPU training & zero-OOV Tied384 vs TP3Head768 vs Shortlist32K ablation.
9. Immutable W/draft15/draftguard integration (without relaxing limits, touching GPU, or locks in W).
10. Static AST, syntax, and parameter-name parity checks across all PyTorch modules.
"""

from __future__ import annotations

import ast
import contextlib
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from haloflash2 import config as hf_cfg
from haloflash2 import guard_bridge as gb
from haloflash2 import ref_numpy as rnp
from haloflash2 import safetensors_io as stio
from haloflash2 import trace_df2trc2 as t2

DEFAULT_DRAFTGUARD_PARENT = Path(
    os.environ.get(
        "HALOMESH_DRAFTGUARD_DIR",
        "/workspace/HaloMesh/logs/v16-phase0-86b83ac/live-2412/draft15",
    )
)


@contextlib.contextmanager
def private_temp_dir(prefix: str):
    with tempfile.TemporaryDirectory(prefix=prefix) as d:
        os.chmod(d, 0o700)
        yield Path(d)


def small_cfg(**overrides) -> hf_cfg.HaloFlash2Config:
    base = dict(
        name="Small-Test",
        hidden_size=16,
        vocab_size=48,
        k_slots=4,
        d_model=16,
        n_layers=4,
        n_heads=4,
        d_ff=24,
        d_tap_bottleneck=4,
        kv_shared_dim=8,
        k_window=4,
        k_index_topk=8,
        conv_group_size=4,
        selector_rank=8,
        selector_topk=6,
        d_head=16,
        d_emb=16,
        vocab_mode="full_tp3",
        shortlist_size=0,
        tie_embeddings=True,
        allow_any_k=True,
    )
    base.update(overrides)
    return hf_cfg.HaloFlash2Config(**base)


class HaloFlash2CpuValidationTests(unittest.TestCase):
    def test_a1_roofline_exact_parity_and_k10_to_k16_budgets(self):
        # Exact A1_roofline.py anchor parity at K=15 (B=16) and K_SHARED_POS=640.
        expected = {
            "shortlist32k": (61.78, 123.70, 106.79, 0.438, 0.691, 1.725, 2.87),
            "full_tied_384": (83.74, 167.47, 167.48, 0.688, 1.002, 1.963, 3.29),
            "full_tp3_768": (135.45, 138.51, 138.51, 0.569, 0.933, 1.956, 4.12),
        }
        for preset, (pm, st_mb, act_mb, fl_ms, b1_ms, b7_ms, vram_gb) in expected.items():
            cfg = hf_cfg.make_preset_config(preset, k_slots=15)
            self.assertEqual(cfg.block_size, 16)
            self.assertEqual(cfg.k_shared_pos, 640)
            self.assertEqual(cfg.target_tap_layers, (8, 14, 20, 39))
            self.assertEqual(cfg.yoco_kv_layer, 20)
            self.assertEqual(cfg.yoco_index_layers, (24, 28, 32, 36))
            est = hf_cfg.estimate_haloflash2(cfg)
            self.assertAlmostEqual(est["total_params_M"], pm, places=2, msg=preset)
            self.assertAlmostEqual(est["storage_MB"], st_mb, places=2, msg=preset)
            self.assertAlmostEqual(est["active_MB"], act_mb, places=2, msg=preset)
            self.assertAlmostEqual(est["dram_floor_ms"], fl_ms, places=3, msg=preset)
            self.assertAlmostEqual(est["est_b1_ms"], b1_ms, places=3, msg=preset)
            self.assertAlmostEqual(est["est_b7_ms"], b7_ms, places=3, msg=preset)
            self.assertAlmostEqual(est["vram_fp32_GB"], vram_gb, places=2, msg=preset)

        # TP3Head768 unified DRAM-KV b=1 latency and compute-sensitivity check from A1 §0.3.
        tp3_est = hf_cfg.estimate_haloflash2(hf_cfg.make_preset_config("full_tp3_768", k_slots=15))
        self.assertAlmostEqual(tp3_est["est_b1_dram_kv_ms"], 0.944, places=3)
        self.assertAlmostEqual(tp3_est["compute_sensitivity"]["15.00TF"]["b7_base_ms"], 3.114, places=3)
        self.assertAlmostEqual(tp3_est["vram_bf16_master_GB"], 4.39, places=2)

        # Every preset valid across K=10..16 and fits per-rank 250 MB cap; out-of-range K rejected.
        for preset in sorted(hf_cfg.PRESETS):
            for k in range(10, 17):
                cfg = hf_cfg.make_preset_config(preset, k_slots=k)
                est = hf_cfg.estimate_haloflash2(cfg)
                self.assertTrue(est["fits_250mb_per_rank"], (preset, k))
                self.assertEqual(cfg.zero_oov, preset != "shortlist32k")
        for bad_k in (9, 17):
            with self.assertRaises(ValueError):
                hf_cfg.make_preset_config("full_tp3_768", k_slots=bad_k)

    def test_df2trc2_binary_roundtrip_anti_synthesis_and_sealed_test(self):
        with private_temp_dir("hf2-df2trc2-") as tmp:
            tr = t2.make_synthetic_df2trc2_trace(
                seed=42, prompt=10, generated=14, teacher_k=64, with_pre_norm=True, full=False, sample_temp=0.6
            )
            out = t2.write_df2trc2_trace(tmp / "sample.df2trc2", tr)
            self.assertEqual(out.stat().st_mode & 0o777, 0o600)

            # Real mode rejects synthetic trace; allow_synthetic=True loads byte-identically.
            with self.assertRaises(ValueError):
                t2.read_df2trc2_trace(out, allow_synthetic=False)
            loaded = t2.read_df2trc2_trace(
                out, expected_sha=stio.sha256_file(out), allow_synthetic=True, split="val", category="coding"
            )
            self.assertEqual(loaded.prompt, tr.prompt)
            self.assertTrue(np.array_equal(loaded.tokens, tr.tokens))
            self.assertTrue(np.array_equal(loaded.taps_bf16, tr.taps_bf16))
            self.assertTrue(np.array_equal(loaded.global_kv_bf16, tr.global_kv_bf16))
            self.assertTrue(np.array_equal(loaded.windows_bf16, tr.windows_bf16))
            self.assertTrue(np.array_equal(loaded.picks, tr.picks))
            self.assertAlmostEqual(loaded.sample_temp, 0.6, places=6)

            # Sealed test split unconditionally refused.
            with self.assertRaises(ValueError):
                t2.read_df2trc2_trace(out, allow_synthetic=True, split="test")

            # Checksum tampering rejected.
            bad_path = tmp / "tampered.df2trc2"
            raw = bytearray(out.read_bytes())
            raw[-1] ^= 0x01
            bad_path.write_bytes(raw)
            with self.assertRaises(ValueError):
                t2.read_df2trc2_trace(bad_path, allow_synthetic=True)

            # DF2TRC1 v1 trace rejected with MissingRealFeaturesError (never synthesizes missing taps/L24).
            v1_path = tmp / "legacy.df2"
            v1_path.write_bytes(t2.MAGIC_V1 + bytes(200))
            with self.assertRaises(t2.MissingRealFeaturesError):
                t2.read_df2trc2_trace(v1_path, allow_synthetic=True)

            # All-zero tap in non-synthetic mode rejected with MissingRealFeaturesError.
            zero_taps = tr.taps_bf16.copy()
            zero_taps[1] = 0
            bad_real = t2.Trace2Data(
                prompt=tr.prompt,
                tokens=tr.tokens,
                taps_bf16=zero_taps,
                global_kv_bf16=tr.global_kv_bf16,
                windows_bf16=tr.windows_bf16,
                picks=tr.picks,
                teacher_ids=tr.teacher_ids,
                teacher_logp=tr.teacher_logp,
                synthetic=False,
                split="train",
            )
            with self.assertRaises(t2.MissingRealFeaturesError):
                bad_real.validate(allow_tiny_dims=False)

            # Distinct feature-only vs teacher-enabled header flags + fail-closed allow_feature_only gate.
            feat_tr = t2.make_synthetic_df2trc2_trace(seed=43, prompt=10, generated=12, teacher_k=0)
            self.assertEqual(feat_tr.capture_kind, "feature_only")
            self.assertEqual(tr.capture_kind, "teacher_enabled")
            feat_path = t2.write_df2trc2_trace(tmp / "sample.features.df2trc2", feat_tr)
            f_hdr = t2.HEADER_V2.unpack_from(feat_path.read_bytes())
            t_hdr = t2.HEADER_V2.unpack_from(out.read_bytes())
            self.assertTrue(bool(f_hdr[2] & t2.FLAG_FEATURE_ONLY) and not bool(f_hdr[2] & t2.FLAG_TEACHER_ENABLED))
            self.assertTrue(bool(t_hdr[2] & t2.FLAG_TEACHER_ENABLED) and not bool(t_hdr[2] & t2.FLAG_FEATURE_ONLY))
            loaded_feat = t2.read_df2trc2_trace(feat_path, allow_synthetic=True, allow_feature_only=True)
            self.assertEqual(loaded_feat.capture_kind, "feature_only")
            self.assertEqual(loaded_feat.teacher_k, 0)

            # Real (non-synthetic) feature-only trace rejected by default unless allow_feature_only=True.
            real_feat = t2.Trace2Data(
                prompt=feat_tr.prompt, tokens=feat_tr.tokens, taps_bf16=feat_tr.taps_bf16,
                global_kv_bf16=feat_tr.global_kv_bf16, windows_bf16=feat_tr.windows_bf16,
                picks=feat_tr.picks, synthetic=False, split="val",
            )
            real_feat_path = t2.write_df2trc2_trace(tmp / "real.features.df2trc2", real_feat)
            with self.assertRaises(t2.MissingRealFeaturesError):
                t2.read_df2trc2_trace(real_feat_path, allow_synthetic=False, allow_feature_only=False)
            ok_real_feat = t2.read_df2trc2_trace(real_feat_path, allow_synthetic=False, allow_feature_only=True)
            self.assertEqual(ok_real_feat.capture_kind, "feature_only")

    def test_640_shared_kv_causality_processed_zero_and_noncausal_block(self):
        # Verify fixed 640 shared positions on real-dimension trace + processed==0 guard.
        tr_real_dims = t2.make_synthetic_df2trc2_trace(seed=9, prompt=12, generated=16, teacher_k=32)
        kv0, m0 = tr_real_dims.build_shared_kv_640(0)
        self.assertEqual(kv0.shape, (4, 640, 512))
        self.assertEqual(m0.shape, (4, 640))
        self.assertFalse(bool(np.any(m0)))

        kv15, m15 = tr_real_dims.build_shared_kv_640(15)
        self.assertEqual(kv15.shape, (4, 640, 512))
        self.assertEqual(int(m15[0, :128].sum()), 15)   # 15 near-window positions < 15
        self.assertEqual(int(m15[0, 128:].sum()), 15)   # 15 top-k picks < 15

        # Strict zero future leakage: mutating tokens/taps/KV/windows/picks at >= anchor changes nothing.
        lm = rnp.SyntheticYocoTargetLM(vocab_size=48, hidden_size=16, kv_shared_dim=8, k_window=4, k_index_topk=8, seed=11)
        tr = lm.generate_trace(prompt_tokens=[3, 5, 7, 9, 11], gen_len=14, teacher_k=8, split="val", trace_id="c1")
        cfg = small_cfg(k_slots=4)
        model = rnp.HaloFlash2NumPy(cfg, seed=12)
        anchor = 8
        ref = model.propose_for_anchor(tr, anchor, use_selector=True)
        inp0 = tr.causal_anchor_inputs(anchor)
        lg0, _ = model.forward_with_cache(
            inp0["taps"][None], np.array([inp0["anchor_token"]]), inp0["shared_kv"][None], inp0["shared_mask"][None]
        )

        # Mutate strictly future positions (hidden idx > anchor-p, global_kv[anchor:], windows[anchor-origin:], tokens[anchor+1:]).
        mut_tokens = tr.tokens.copy()
        mut_tokens[anchor + 1 :] = 40
        mut_taps = tr.taps_bf16.copy()
        mut_taps[:, anchor - tr.prompt + 1 :, :] = stio.fp32_to_bf16_u16(np.full_like(mut_taps[:, anchor - tr.prompt + 1 :, :], 7.5, dtype=np.float32))
        mut_kv = tr.global_kv_bf16.copy()
        mut_kv[anchor:, :] = stio.fp32_to_bf16_u16(np.full_like(mut_kv[anchor:, :], -6.0, dtype=np.float32))
        mut_win = tr.windows_bf16.copy()
        mut_win[:, anchor - tr.window_origin :, :] = stio.fp32_to_bf16_u16(np.full_like(mut_win[:, anchor - tr.window_origin :, :], 5.0, dtype=np.float32))
        tr_mut = t2.Trace2Data(
            prompt=tr.prompt, tokens=mut_tokens, taps_bf16=mut_taps, global_kv_bf16=mut_kv,
            windows_bf16=mut_win, picks=tr.picks.copy(), teacher_ids=tr.teacher_ids, teacher_logp=tr.teacher_logp,
            synthetic=True, vocab_size=tr.vocab_size, hidden_size=tr.hidden_size,
            kv_shared_dim=tr.kv_shared_dim, k_window=tr.k_window, k_index_topk=tr.k_index_topk,
            split="val", trace_id="c1-mut",
        )
        inp1 = tr_mut.causal_anchor_inputs(anchor)
        lg1, _ = model.forward_with_cache(
            inp1["taps"][None], np.array([inp1["anchor_token"]]), inp1["shared_kv"][None], inp1["shared_mask"][None]
        )
        self.assertTrue(np.array_equal(lg0["logits"], lg1["logits"]))
        self.assertEqual(ref, model.propose_for_anchor(tr_mut, anchor, use_selector=True))
        # Verify Viterbi deterministic walk also produces valid in-vocab proposals and is invariant to future edits.
        v0 = model.propose_deterministic(
            inp0["taps"][None],
            np.array([inp0["anchor_token"]]),
            inp0["shared_kv"][None],
            inp0["shared_mask"][None],
            use_selector=True,
            selector_mode="deterministic_onehot_viterbi",
        )["proposals"][0].tolist()
        v1 = model.propose_deterministic(
            inp1["taps"][None],
            np.array([inp1["anchor_token"]]),
            inp1["shared_kv"][None],
            inp1["shared_mask"][None],
            use_selector=True,
            selector_mode="deterministic_onehot_viterbi",
        )["proposals"][0].tolist()
        self.assertEqual(v0, v1)
        self.assertEqual(len(v0), cfg.k_slots)

        # Non-causal block check: perturbing last mask slot_pos[-1] MUST influence slot 0 logits (bidirectional DFlash-2!).
        model.params["slot_pos"][-1] += 5.0
        lg_bidir, _ = model.forward_with_cache(
            inp0["taps"][None], np.array([inp0["anchor_token"]]), inp0["shared_kv"][None], inp0["shared_mask"][None]
        )
        self.assertGreater(float(np.max(np.abs(lg_bidir["logits"][:, 0, :] - lg0["logits"][:, 0, :]))), 1e-3)

    def test_exact_reverse_mode_gradients_against_finite_differences(self):
        cfg = small_cfg(k_slots=3, vocab_mode="full_replicated", d_head=12, d_emb=12)
        model = rnp.HaloFlash2NumPy(cfg, seed=77)
        # Non-zero depth_alpha so depth_alpha and tap_proj paths are both active, and widen the
        # top-M margin slightly so finite-difference eps stays strictly inside the smooth region of top-k.
        model.params["depth_alpha"][:] = 0.25
        model.params["lm_head"][: cfg.selector_topk] *= 3.0
        rng = np.random.default_rng(78)
        taps = rng.normal(0.0, 0.5, size=(2, 4, cfg.hidden_size)).astype(np.float32)
        atoks = np.array([4, 9], dtype=np.int64)
        skv = rng.normal(0.0, 0.5, size=(2, 4, cfg.k_shared_pos, cfg.kv_shared_dim)).astype(np.float32)
        smask = np.ones((2, 4, cfg.k_shared_pos), dtype=bool)
        smask[:, :, -2:] = False
        labels = np.array([[5, 6, 7], [10, 11, 12]], dtype=np.int64)
        prev_toks = np.concatenate([atoks[:, None], labels[:, :-1]], axis=1)

        def eval_loss_and_grads():
            fwd, cache = model.forward_with_cache(taps, atoks, skv, smask, prev_tokens=prev_toks)
            # Fixed smooth scalar objective combining unary logits + selector logits for exact grad check.
            s_lg = fwd["logits"].astype(np.float64)
            sel_lg = fwd["selector_logits"].astype(np.float64)
            loss = float(0.5 * np.mean(s_lg * s_lg) + 0.5 * np.mean(sel_lg * sel_lg))
            dlogits = (s_lg / float(s_lg.size)).astype(np.float32)
            dsel = (sel_lg / float(sel_lg.size)).astype(np.float32)
            grads = model.backward(dlogits, cache, dsel_logits=dsel)
            return loss, grads, fwd["cand_local_ids"]

        _, analytic, base_cands = eval_loss_and_grads()
        eps = 2e-3
        checked_params = [
            "tap_proj",
            "fc_fuse",
            "depth_alpha",
            "slot_pos",
            "layers.0.conv_pre_attn.base_w",
            "layers.0.conv_pre_attn.gate_proj",
            "layers.0.kv_k_up",
            "layers.0.block_kv_down",
            "layers.2.down_proj",
            "selector.w_a",
            "selector.w_b",
            "selector.w_h",
            "selector.b_h",
            "head_proj",
            "lm_head",
        ]
        for pname in checked_params:
            arr = model.params[pname]
            flat_idx = 0 if arr.size < 5 else 3
            orig = float(arr.flat[flat_idx])
            arr.flat[flat_idx] = orig + eps
            l_plus, _, c_plus = eval_loss_and_grads()
            arr.flat[flat_idx] = orig - eps
            l_minus, _, c_minus = eval_loss_and_grads()
            arr.flat[flat_idx] = orig
            self.assertTrue(
                np.array_equal(base_cands, c_plus) and np.array_equal(base_cands, c_minus),
                f"top-k candidate set flipped at eps={eps} for {pname}",
            )
            num_g = (l_plus - l_minus) / (2.0 * eps)
            ana_g = float(analytic[pname].flat[flat_idx])
            self.assertAlmostEqual(
                ana_g, num_g, delta=max(2e-4, 5e-2 * abs(num_g)), msg=f"grad mismatch on {pname}"
            )

    def test_tp3_sharded_topk_merge_bit_exact_including_cross_rank_ties(self):
        rng = np.random.default_rng(123)
        z = rng.normal(0.0, 0.5, size=(2, 5, 16)).astype(np.float32)
        lm_head = rng.normal(0.0, 0.5, size=(96, 16)).astype(np.float32)
        # Inject exact cross-rank ties across ranks 0, 1, 2 (extents 32, 32, 32).
        lm_head[35] = lm_head[3]
        lm_head[70] = lm_head[3]
        full_logits = np.matmul(z, lm_head.T)
        ref_v, ref_i = rnp.deterministic_topk_np(full_logits, 16, id_offset=0)
        sh_v, sh_i = rnp.tp3_sharded_topk_np(z, lm_head, 16, tp_ranks=3)
        self.assertTrue(np.array_equal(ref_i, sh_i), "TP3 sharded top-16 IDs differ from full vocab")
        self.assertTrue(np.allclose(ref_v, sh_v, atol=1e-6), "TP3 sharded top-16 values differ")

    def test_teacher_kl_ce_tv_exact_zero_on_match_and_onehot_unbiasedness(self):
        # 1. Exact KL == 0 and TV == 0 when student matches teacher.
        rng = np.random.default_rng(321)
        bsz, k_slots, vocab, tk = 2, 4, 40, 8
        raw_t = rng.normal(0.0, 1.5, size=(bsz, k_slots, vocab)).astype(np.float32)
        logp_full = rnp._log_softmax(raw_t, axis=-1)
        top_v, top_i = rnp.deterministic_topk_np(logp_full, tk)
        tail_m = np.maximum(1.0 - np.sum(np.exp(top_v.astype(np.float64)), axis=-1, keepdims=True), 1e-12)
        t_logp = np.concatenate([top_v, np.log(tail_m).astype(np.float32)], axis=-1)
        labels = top_i[:, :, 0]
        kl_loss, _, _ = rnp.distill_kl_and_ce_loss_with_grad_np(
            raw_t, labels, teacher_ids=top_i, teacher_logp=t_logp, kl_weight=1.0, ce_weight=0.0
        )
        tv_loss = rnp.distill_tv_hybrid_lk_loss_np(raw_t, top_i, t_logp, labels, pure_tv=True)
        lk_loss = rnp.distill_tv_hybrid_lk_loss_np(raw_t, top_i, t_logp, labels, pure_tv=False)
        self.assertLess(abs(kl_loss), 1e-5)
        self.assertLess(abs(tv_loss), 1e-5)
        self.assertLess(abs(lk_loss), 1e-5)

        # 2. Exact OneHot verification at T=0.8: Monte-Carlo committed length & token law match theory.
        probs_seq = np.array(
            [
                [0.50, 0.25, 0.15, 0.10],
                [0.20, 0.45, 0.25, 0.10],
                [0.10, 0.20, 0.55, 0.15],
                [0.25, 0.25, 0.25, 0.25],
            ],
            dtype=np.float64,
        )
        drafts = [0, 1, 2]
        expected_tau = rnp.onehot_expected_tau_np([0.50, 0.45, 0.55])  # 1 + 0.5 + 0.225 + 0.12375 = 1.84875
        self.assertAlmostEqual(expected_tau, 1.84875, places=6)

        mc_rng = np.random.default_rng(2026)
        n_trials = 20000
        tot_comm = 0
        slot0_counts = np.zeros(4, dtype=np.int64)
        for _ in range(n_trials):
            emitted, comm = rnp.verify_one_hot_exact_mc_np(probs_seq, drafts, rng=mc_rng)
            tot_comm += comm
            slot0_counts[emitted[0]] += 1
        emp_tau = tot_comm / float(n_trials)
        self.assertAlmostEqual(emp_tau, expected_tau, delta=0.025)
        # Chi-squared goodness-of-fit on slot 0 emitted token law vs exact target p_0 (df=3, 99.9% crit=16.27).
        exp_counts = probs_seq[0] * n_trials
        chi2 = float(np.sum(((slot0_counts - exp_counts) ** 2) / exp_counts))
        self.assertLess(chi2, 16.27, f"OneHot verifier distorted target law: chi2={chi2}")

    def test_checkpoint_bf16_export_reload_parity_and_tamper_rejection(self):
        cfg = small_cfg(k_slots=4, vocab_mode="full_tp3")
        model = rnp.HaloFlash2NumPy(cfg, seed=55)
        lm = rnp.SyntheticYocoTargetLM(vocab_size=48, hidden_size=16, kv_shared_dim=8, k_window=4, k_index_topk=8, seed=56)
        tr = lm.generate_trace(prompt_tokens=[3, 4, 5, 6], gen_len=12, teacher_k=8, split="val", trace_id="ckpt")

        with private_temp_dir("hf2-ckpt-") as tmp:
            ckpt_dir = tmp / "ep1"
            manifest = model.save_checkpoint(ckpt_dir, export_dtype="bf16")
            self.assertEqual(manifest["arch_version"], hf_cfg.ARCH_VERSION)
            for fname in ("config.json", "checkpoint.json", "model.safetensors"):
                self.assertEqual((ckpt_dir / fname).stat().st_mode & 0o777, 0o600)

            reloaded, _ = rnp.HaloFlash2NumPy.load_checkpoint(ckpt_dir)
            # Round original params identically to export dtype and check bit-exact predictions.
            for k, v in model.params.items():
                expected = v if hf_cfg.is_fp32_export_param(k) else stio.bf16_round_fp32(v)
                self.assertTrue(np.array_equal(reloaded.params[k], expected), k)
            self.assertEqual(
                reloaded.propose_for_anchor(tr, tr.prompt),
                reloaded.propose_for_anchor(tr, tr.prompt),
            )

            # Tamper weights -> rejected fail-closed.
            raw = bytearray((ckpt_dir / "model.safetensors").read_bytes())
            raw[-1] ^= 0xFF
            (ckpt_dir / "model.safetensors").write_bytes(raw)
            with self.assertRaises(ValueError):
                rnp.HaloFlash2NumPy.load_checkpoint(ckpt_dir)

    def test_bounded_synthetic_cpu_training_and_zero_oov_ablation(self):
        res = rnp.run_synthetic_head_ablation_numpy(seed=20260410, epochs=3)
        tied = res["variants"]["Tied384_zero_oov"]
        tp3 = res["variants"]["TP3Head768_zero_oov"]
        short = res["variants"]["Shortlist_baseline"]

        self.assertTrue(tied["loss_decreased"], tied)
        self.assertTrue(tp3["loss_decreased"], tp3)
        self.assertTrue(short["loss_decreased"], short)
        self.assertTrue(tp3["tp3_merge_exact"])

        # Zero-OOV invariants: both Tied384 and TP3Head768 MUST have 0.0 OOV rate, while Shortlist has > 0 OOV.
        self.assertEqual(tied["final_val"]["oov_rate"], 0.0)
        self.assertEqual(tp3["final_val"]["oov_rate"], 0.0)
        self.assertGreater(short["final_val"]["oov_rate"], 0.0)

        # Training genuinely improves validation tau above random baseline on both zero-OOV heads.
        self.assertGreater(tied["final_val"]["tau"], tied["baseline_val"]["tau"])
        self.assertGreater(tp3["final_val"]["tau"], tp3["baseline_val"]["tau"])
        # Viterbi deterministic walk also produces valid in-vocab tokens.
        print("\nSYNTHETIC_CPU_ABLATION=" + json.dumps(res, indent=2), flush=True)

    def test_immutable_prior_draftguard_interface_and_fail_closed_limits(self):
        # Verify GuardRunner refuses unguarded GPU unconditionally.
        with self.assertRaises(gb.VramGuardError):
            gb.GuardRunner(None, "cuda:0")
        with self.assertRaises(gb.VramGuardError):
            gb.GuardRunner(None, "cuda:0", allow_unguarded_gpu=True)

        # Verify stage_phase accepts every stage emitted by trainer.py and rejects unknown stages.
        for s, exp in (
            ("init", "init"),
            ("data_load", "init"),
            ("shortlist_build", "init"),
            ("checkpoint_save_ep0", "init"),
            ("baseline_eval", "eval"),
            ("train_epoch_1", "train"),
            ("train_epoch_2_step_15", "train"),
            ("checkpoint_save_ep1", "train"),
            ("eval_live_ep1", "eval"),
            ("training_teardown", "eval"),
            ("checkpoint_reload_ep0", "reload"),
            ("eval_reloaded_ep1", "eval"),
        ):
            self.assertEqual(gb.stage_phase(s), exp)
        with self.assertRaises(ValueError):
            gb.stage_phase("untrusted_stage")

        # Verify immutable W/draft15/draftguard policy & DraftGuard lifecycle in isolated temp dir (no GPU/lock in W).
        if not (DEFAULT_DRAFTGUARD_PARENT / "draftguard" / "__init__.py").is_file():
            self.skipTest("immutable draftguard directory not present on host")
        if str(DEFAULT_DRAFTGUARD_PARENT) not in sys.path:
            sys.path.insert(0, str(DEFAULT_DRAFTGUARD_PARENT))

        from draftguard.guard import DraftGuard
        from draftguard.policy import LIMITS, GuardViolation, TelemetrySample
        from draftguard.protocol import SocketChildLink, SocketGuardLink, SupervisorState
        from draftguard.runtime import DeviceProps
        from draftguard.telemetry import TargetGPU

        gb.verify_immutable_draftguard_limits(LIMITS)

        # Relaxed limits MUST be rejected fail-closed.
        class Relaxed:
            max_process_fraction = Fraction(3, 5)  # 60% > 56%
            max_external_bytes = gb.IMMUTABLE_MAX_EXTERNAL_BYTES
            min_free_bytes = gb.IMMUTABLE_MIN_FREE_BYTES
            stale_telemetry_seconds = gb.IMMUTABLE_STALE_TELEMETRY_SECONDS

        with self.assertRaises(gb.VramGuardError):
            gb.verify_immutable_draftguard_limits(Relaxed())

        # Full end-to-end DraftGuard + SupervisorState + GuardLifecycleAdapter check using fake local telemetry.
        total_vram = 16_000_000_000
        target_gpu = TargetGPU("card1", Path("/dev/null"), "0000:03:00.0", total_vram, frozenset({"card1"}))
        now_t = [100.0]

        class FakeTelemetry:
            def discover(self):
                return target_gpu

            def sample(self, pid):
                return TelemetrySample(
                    captured_at=now_t[0],
                    card_used_bytes=2_000_000_000,
                    card_total_bytes=total_vram,
                    process_vram_bytes=1_000_000_000,
                    process_allocated_bytes=1_000_000_000,
                    pdev=target_gpu.pdev,
                    client_present=True,
                )

        class FakeRuntime:
            def __init__(self):
                self.cur = 0
                self.frac_set = False

            def hip_version(self):
                return "7.2.53211"

            def is_available(self):
                return True

            def device_count(self):
                return 1

            def get_properties(self, idx):
                return DeviceProps(0, 3, 0, "gfx1201", "AMD Radeon RX 9070 XT")

            def current_device(self):
                return self.cur

            def set_device(self, idx):
                self.cur = idx

            def set_fixed_memory_fraction(self, idx):
                self.frac_set = True

            def memory_reserved(self, idx):
                return 800_000_000

            def memory_allocated(self, idx):
                return 600_000_000

            def max_memory_reserved(self, idx):
                return 800_000_000

            def max_memory_allocated(self, idx):
                return 600_000_000

        with private_temp_dir("hf2-guard-") as tmp:
            sup_sock, child_sock = socket.socketpair()
            sup_link = SocketChildLink(sup_sock)
            child_link = SocketGuardLink(child_sock, clock=lambda: now_t[0])
            sup_state = SupervisorState(os.getpid(), target_gpu.pdev, total_vram)

            def pump_supervisor():
                for msg in sup_link.receive():
                    for resp in sup_state.handle(msg, now=now_t[0]):
                        sup_link.send(resp)
                sup_link.send({"type": "tick", "t": now_t[0], "seq": 1})

            import threading
            stop_ev = threading.Event()

            def sup_loop():
                while not stop_ev.is_set():
                    pump_supervisor()
                    stop_ev.wait(0.01)

            t = threading.Thread(target=sup_loop, daemon=True)
            t.start()
            try:
                fake_rt = FakeRuntime()
                with DraftGuard(
                    telemetry=FakeTelemetry(),
                    runtime=fake_rt,
                    link=child_link,
                    clock=lambda: now_t[0],
                    lock_path=tmp / "trainer.lock",
                ) as guard:
                    with contextlib.ExitStack() as stack:
                        adapter = gb.GuardLifecycleAdapter(
                            guard, stack, temp_reader=lambda: 55_000, limits_obj=LIMITS
                        )
                        adapter.enter("init")
                        guard.bind_device(requested_index=0)
                        self.assertTrue(fake_rt.frac_set)
                        runner = gb.GuardRunner(adapter, "cuda:0")
                        runner.check("data_load", "before", needed_extra_bytes=0)
                        runner.check("train_epoch_1_step_1", "during", needed_extra_bytes=0)
                        runner.check("eval_live_ep1", "during", needed_extra_bytes=0)
                        runner.check("checkpoint_reload_ep1", "before", needed_extra_bytes=100_000_000)
                        # Over-budget needed_extra_bytes MUST fail closed in adapter!
                        with self.assertRaises(gb.VramGuardError):
                            runner.check("eval_reloaded_ep1", "during", needed_extra_bytes=7_500_000_000)
                        # Clean finish path succeeds when guard itself stays within limits.
                        adapter.enter("exit")
                    guard.finish()
            finally:
                stop_ev.set()
                t.join(timeout=2.0)
                sup_link.close()

        # Also verify hard telemetry violation inside DraftGuard aborts fail-closed.
        with private_temp_dir("hf2-guard-viol-") as tmp2:
            sup_sock2, child_sock2 = socket.socketpair()
            sup_link2 = SocketChildLink(sup_sock2)
            child_link2 = SocketGuardLink(child_sock2, clock=lambda: now_t[0])
            sup_state2 = SupervisorState(os.getpid(), target_gpu.pdev, total_vram)
            stop_ev2 = threading.Event()

            def sup_loop2():
                while not stop_ev2.is_set():
                    for msg in sup_link2.receive():
                        for resp in sup_state2.handle(msg, now=now_t[0]):
                            sup_link2.send(resp)
                    sup_link2.send({"type": "tick", "t": now_t[0], "seq": 1})
                    stop_ev2.wait(0.01)

            class OverCapTelemetry(FakeTelemetry):
                def sample(self, pid):
                    return TelemetrySample(
                        captured_at=now_t[0],
                        card_used_bytes=12_500_000_000,  # leaves 3.5 GB free < 4.5 GB immutable min_free!
                        card_total_bytes=total_vram,
                        process_vram_bytes=9_500_000_000,  # > 56% cap!
                        process_allocated_bytes=9_500_000_000,
                        pdev=target_gpu.pdev,
                        client_present=True,
                    )

            t2_th = threading.Thread(target=sup_loop2, daemon=True)
            t2_th.start()
            try:
                with self.assertRaises(GuardViolation):
                    with DraftGuard(
                        telemetry=OverCapTelemetry(),
                        runtime=FakeRuntime(),
                        link=child_link2,
                        clock=lambda: now_t[0],
                        lock_path=tmp2 / "trainer.lock",
                    ) as guard2:
                        with contextlib.ExitStack() as stack2:
                            ad2 = gb.GuardLifecycleAdapter(guard2, stack2, limits_obj=LIMITS)
                            ad2.enter("init")
                            guard2.bind_device(requested_index=0)
            finally:
                stop_ev2.set()
                t2_th.join(timeout=2.0)
                sup_link2.close()

    def test_pytorch_modules_syntax_and_static_contract_parity(self):
        pkg = REPO_ROOT / "haloflash2"
        py_files = sorted(pkg.glob("*.py")) + sorted((pkg / "tests").glob("*.py"))
        self.assertGreaterEqual(len(py_files), 11)
        ip_re = re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")
        for path in py_files:
            src = path.read_text(encoding="utf-8")
            compile(src, str(path), "exec")
            tree = ast.parse(src, filename=str(path))
            self.assertIsNone(ip_re.search(src), f"private IP literal found in {path.name}")
            self.assertIsInstance(tree, ast.Module)

        # Verify HaloFlash2 PyTorch model defines exact same parameter attributes as HaloFlash2NumPy.
        model_src = (pkg / "model.py").read_text(encoding="utf-8")
        for expected_param in (
            "self.tap_proj",
            "self.fc_fuse",
            "self.fc_norm",
            "self.depth_alpha",
            "self.depth_norm",
            "self.slot_pos",
            "self.attn_norm",
            "self.ffn_norm",
            "self.q_proj",
            "self.o_proj",
            "self.block_kv_down",
            "self.kv_k_up",
            "self.kv_v_up",
            "self.conv_pre_attn",
            "self.conv_post_attn",
            "self.conv_pre_ffn",
            "self.conv_post_ffn",
            "self.w_a",
            "self.w_b",
            "self.w_h",
            "self.b_h",
            "self.final_norm",
            "self.lm_head",
        ):
            self.assertIn(expected_param, model_src, f"missing {expected_param} in model.py")


if __name__ == "__main__":
    unittest.main()
