import contextlib
import copy
import csv
import gc
import io
import json
import shutil
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from data_io.das_dataset import PairDataset
from scripts.inference import evaluate_das
from scripts.preparation import prepare_e005_regions as prep
from scripts.training import train_das as trainer
from test_e004_adaptation import _tiny_config
from test_e005_regions import _build_toy_v2a_package

ROOT = Path(__file__).resolve().parents[1]
V2A_DATA_DIR = Path(
    r"E:\VS project\261023_Yuqing_Resshift_expertiment\DAS-Data\das_semisynthetic_v2a\data"
)
REAL_REGIONS_V1 = ROOT / "outputs" / "experiments" / "E005" / "regions_v1"

B_REGION_CFG = {"mode": "main", "full_weight": 0.9, "body_weight": 0.1}
C_REGION_CFG = {
    "mode": "main_weak",
    "single_full_weight": 0.9,
    "single_body_weight": 0.1,
    "two_full_weight": 0.85,
    "two_body_weight": 0.1,
    "two_weak_weight": 0.05,
}


def _tiny_v2a_config(epochs: int = 2, with_validation: bool = False, region_loss=None) -> dict:
    cfg = _tiny_config(epochs=epochs)
    cfg["model"]["input_size"] = [16, 256]
    if with_validation:
        cfg["validation"] = {"interval_epochs": 1}
    if region_loss is not None:
        cfg["region_loss"] = copy.deepcopy(region_loss)
    return cfg


def _run_train(
    root: Path,
    data_dir: Path,
    name: str,
    steps: int,
    cfg: dict,
    region_label_dir: Path = None,
    resume: bool = False,
) -> Path:
    cfg_path = root / f"{name}_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    out_dir = root / name
    args = [
        "train_das",
        "--config",
        str(cfg_path),
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(out_dir),
        "--device",
        "cpu",
        "--smoke-test",
        str(steps),
    ]
    if region_label_dir is not None:
        args += ["--region-label-dir", str(region_label_dir)]
    if resume:
        args += ["--resume", str(out_dir / "checkpoints" / "last.pt")]
    with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
        trainer.main()
    return out_dir


class _SimpleXStartDiffusion:
    num_timesteps = 15

    def training_losses(self, model, x_start, y, t, first_stage_model=None, model_kwargs=None, noise=None):
        pred = model(y)
        mse = (pred.float() - x_start.float()).square().flatten(1).mean(1)
        return {"mse": mse, "loss": mse}, y, pred


def _ddp_region_worker(rank, store, data_dir, label_dir, output, tamper_rank1):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=Path(store).as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        torch.manual_seed(123)
        model = torch.nn.Conv2d(1, 1, 1)
        wrapped = DistributedDataParallel(model)
        cfg = _tiny_v2a_config(epochs=2, with_validation=False, region_loss=C_REGION_CFG)
        dataset = PairDataset(data_dir, "train", expected_hw=(16, 256))
        data_id = trainer.compute_data_identity(data_dir, dataset)
        use_dir = label_dir if not (tamper_rank1 and rank == 1) else str(Path(label_dir).parent / "missing_dir")
        reg_err = None
        reg_store = None
        reg_id = None
        try:
            reg_store, reg_id = trainer.load_and_verify_region_labels(
                use_dir, data_dir, dataset, (16, 256), data_id
            )
        except Exception as exc:
            reg_err = f"rank {rank}: {type(exc).__name__}: {exc}"
        errs = [None, None]
        dist.all_gather_object(errs, reg_err)
        if tamper_rank1:
            assert any(e is not None for e in errs), "Expected collective failure"
            (Path(output) / f"tamper_rank_{rank}.json").write_text(
                json.dumps({"failed_collectively": True}), encoding="utf-8"
            )
            return
        assert all(e is None for e in errs)
        sampler = DistributedSampler(dataset, num_replicas=2, rank=rank, seed=cfg["training"]["seed"])
        loader = DataLoader(dataset, sampler=sampler, batch_size=1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6)
        log_file = str(Path(output) / "training_log.jsonl") if rank == 0 else None
        trainer.run_training_loop(
            model,
            wrapped,
            _SimpleXStartDiffusion(),
            loader,
            sampler,
            optimizer,
            torch.device("cpu"),
            cfg["diffusion"],
            cfg["training"],
            2,
            2,
            1,
            2,
            True,
            rank,
            2,
            log_file=log_file,
            output_dir=output,
            data_identity=data_id,
            cfg=cfg,
            region_store=reg_store,
            region_label_identity=reg_id,
        )
        (Path(output) / f"ok_rank_{rank}.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
    finally:
        dist.destroy_process_group()


class E005RegionTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def assert_nested_equal(self, first, second):
        if isinstance(first, torch.Tensor):
            self.assertTrue(torch.equal(first, second))
        elif isinstance(first, dict):
            self.assertEqual(first.keys(), second.keys())
            for k in first:
                self.assert_nested_equal(first[k], second[k])
        elif isinstance(first, (list, tuple)):
            self.assertEqual(len(first), len(second))
            for a, b in zip(first, second):
                self.assert_nested_equal(a, b)
        elif isinstance(first, np.ndarray):
            np.testing.assert_array_equal(first, second)
        else:
            self.assertEqual(first, second)

    def test_hand_calculated_loss_and_gradients_for_mixed_single_and_two_packet_batch(self):
        # Construct 2 samples of shape [1, 2, 4] (8 pixels each) with unequal window lengths
        # and distinct pixel errors so pooling vs per-packet equal averaging gives different numbers.
        # Sample 0 (single-packet):
        #   mask0 has 2 pixels (row 0, cols 0..1) with errors (pred-clean) = 2.0 -> sq=4.0
        #   outside has 6 pixels with errors = 1.0 -> sq=1.0
        #   full_0 = (2*4 + 6*1) / 8 = 14 / 8 = 1.75
        #   body_0 = 4.0
        #   B_0 = C_0 = 0.90 * 1.75 + 0.10 * 4.0 = 1.575 + 0.4 = 1.975
        # Sample 1 (two-packet, weak_position=1):
        #   pkt0 (strong) has 3 pixels (row 0, cols 0..2) with error = 2.0 -> sq=4.0
        #   pkt1 (weak)   has 1 pixel  (row 1, col 3)     with error = 4.0 -> sq=16.0
        #   outside       has 4 pixels                    with error = 1.0 -> sq=1.0
        #   full_1 = (3*4 + 1*16 + 4*1) / 8 = 32 / 8 = 4.0
        #   pkt0_mean = 4.0, pkt1_mean = 16.0
        #   body_1 = 0.5 * (4.0 + 16.0) = 10.0   (NOTE: pooled mean would be (12+16)/4 = 7.0 != 10.0!)
        #   weak_1 = 16.0
        #   B_1 = 0.90 * 4.0 + 0.10 * 10.0 = 4.6
        #   C_1 = 0.85 * 4.0 + 0.10 * 10.0 + 0.05 * 16.0 = 3.4 + 1.0 + 0.8 = 5.2
        clean = torch.zeros((2, 1, 2, 4), dtype=torch.float32)
        base_pred = torch.ones((2, 1, 2, 4), dtype=torch.float32)
        base_pred[0, 0, 0, 0:2] = 2.0
        base_pred[1, 0, 0, 0:3] = 2.0
        base_pred[1, 0, 1, 3] = 4.0

        m0 = torch.zeros((1, 2, 4), dtype=torch.bool)
        m0[0, 0, 0:2] = True
        m1 = torch.zeros((2, 2, 4), dtype=torch.bool)
        m1[0, 0, 0:3] = True
        m1[1, 1, 3] = True
        masks = [m0, m1]
        weak_positions = [None, 1]

        # Group A (full MSE)
        pred_a = base_pred.clone().detach().requires_grad_(True)
        loss_a = (pred_a - clean).square().flatten(1).mean(1)
        self.assertAlmostEqual(loss_a[0].item(), 1.75, places=6)
        self.assertAlmostEqual(loss_a[1].item(), 4.0, places=6)
        loss_a.sum().backward()

        # Group B (main)
        pred_b = base_pred.clone().detach().requires_grad_(True)
        loss_b, stats_b = trainer.compute_region_weighted_loss(
            pred_b, clean, masks, weak_positions, B_REGION_CFG
        )
        self.assertAlmostEqual(loss_b[0].item(), 1.975, places=6)
        self.assertAlmostEqual(loss_b[1].item(), 4.6, places=6)
        self.assertEqual(stats_b["single_count"], 1)
        self.assertEqual(stats_b["two_count"], 1)
        self.assertEqual(stats_b["weak_count"], 0)
        self.assertAlmostEqual(stats_b["full_sum"], 1.75 + 4.0, places=6)
        self.assertAlmostEqual(stats_b["body_sum"], 4.0 + 10.0, places=6)
        loss_b.sum().backward()

        # Group C (main_weak)
        pred_c = base_pred.clone().detach().requires_grad_(True)
        loss_c, stats_c = trainer.compute_region_weighted_loss(
            pred_c, clean, masks, weak_positions, C_REGION_CFG
        )
        self.assertAlmostEqual(loss_c[0].item(), 1.975, places=6)
        self.assertAlmostEqual(loss_c[1].item(), 5.2, places=6)
        self.assertEqual(stats_c["single_count"], 1)
        self.assertEqual(stats_c["two_count"], 1)
        self.assertEqual(stats_c["weak_count"], 1)
        self.assertAlmostEqual(stats_c["weak_sum"], 16.0, places=6)
        loss_c.sum().backward()

        # Single-packet sample 0 in C must be identically equal in value AND gradient to B.
        self.assertEqual(loss_c[0].item(), loss_b[0].item())
        self.assertTrue(torch.equal(pred_c.grad[0], pred_b.grad[0]))

        # Exact gradient checks inside and outside masks:
        # d(err^2)/d(pred) = 2 * err
        # Sample 0 (B & C):
        #   outside pixel (err=1): 0.90 * (2*1 / 8) = 0.225
        #   inside mask0  (err=2): 0.90 * (2*2 / 8) + 0.10 * (2*2 / 2) = 0.45 + 0.20 = 0.65
        self.assertAlmostEqual(pred_b.grad[0, 0, 1, 0].item(), 0.225, places=6)
        self.assertAlmostEqual(pred_b.grad[0, 0, 0, 0].item(), 0.65, places=6)

        # Sample 1 (B):
        #   outside (err=1): 0.90 * (2*1 / 8) = 0.225
        #   strong  (err=2, count=3): 0.90 * (2*2 / 8) + 0.10 * 0.5 * (2*2 / 3) = 0.45 + 0.2/3
        #   weak    (err=4, count=1): 0.90 * (2*4 / 8) + 0.10 * 0.5 * (2*4 / 1) = 0.90 + 0.40 = 1.30
        self.assertAlmostEqual(pred_b.grad[1, 0, 1, 0].item(), 0.225, places=6)
        self.assertAlmostEqual(pred_b.grad[1, 0, 0, 0].item(), 0.45 + 0.2 / 3.0, places=6)
        self.assertAlmostEqual(pred_b.grad[1, 0, 1, 3].item(), 1.30, places=6)

        # Sample 1 (C):
        #   outside (err=1): 0.85 * (2*1 / 8) = 0.2125
        #   strong  (err=2, count=3): 0.85 * (2*2 / 8) + 0.10 * 0.5 * (2*2 / 3) = 0.425 + 0.2/3
        #   weak    (err=4, count=1): 0.85 * (2*4 / 8) + 0.10 * 0.5 * (2*4 / 1) + 0.05 * (2*4 / 1) = 0.85 + 0.40 + 0.40 = 1.65
        self.assertAlmostEqual(pred_c.grad[1, 0, 1, 0].item(), 0.2125, places=6)
        self.assertAlmostEqual(pred_c.grad[1, 0, 0, 0].item(), 0.425 + 0.2 / 3.0, places=6)
        self.assertAlmostEqual(pred_c.grad[1, 0, 1, 3].item(), 1.65, places=6)

    def test_rejects_empty_mask_non_finite_inputs_and_invalid_configs(self):
        clean = torch.zeros((1, 1, 2, 4), dtype=torch.float32)
        pred = torch.ones((1, 1, 2, 4), dtype=torch.float32)
        empty_mask = torch.zeros((1, 2, 4), dtype=torch.bool)
        valid_mask = torch.ones((1, 2, 4), dtype=torch.bool)

        # Reject empty mask on single-packet and on either packet of two-packet.
        with self.assertRaisesRegex(ValueError, "空主体"):
            trainer.compute_region_weighted_loss(pred, clean, [empty_mask], [None], B_REGION_CFG)
        two_empty_0 = torch.zeros((2, 2, 4), dtype=torch.bool)
        two_empty_0[1, 0, 0] = True
        with self.assertRaisesRegex(ValueError, "空主体"):
            trainer.compute_region_weighted_loss(pred, clean, [two_empty_0], [0], C_REGION_CFG)
        two_empty_1 = torch.zeros((2, 2, 4), dtype=torch.bool)
        two_empty_1[0, 0, 0] = True
        with self.assertRaisesRegex(ValueError, "空主体"):
            trainer.compute_region_weighted_loss(pred, clean, [two_empty_1], [1], C_REGION_CFG)

        # Reject non-finite values even when located OUTSIDE the main mask.
        partial_mask = torch.zeros((1, 2, 4), dtype=torch.bool)
        partial_mask[0, 0, 0:2] = True
        pred_nan = pred.clone()
        pred_nan[0, 0, 1, 3] = float("nan")
        with self.assertRaisesRegex(ValueError, "非有限"):
            trainer.compute_region_weighted_loss(pred_nan, clean, [partial_mask], [None], B_REGION_CFG)

        clean_inf = clean.clone()
        clean_inf[0, 0, 1, 3] = float("inf")
        with self.assertRaisesRegex(ValueError, "非有限"):
            trainer.compute_region_weighted_loss(pred, clean_inf, [partial_mask], [None], B_REGION_CFG)

        # BF16 pred_zstart casts cleanly to FP32 loss and produces finite gradients.
        pred_bf16 = torch.ones((1, 1, 2, 4), dtype=torch.bfloat16, requires_grad=True)
        loss_bf16, _ = trainer.compute_region_weighted_loss(
            pred_bf16, clean, [partial_mask], [None], B_REGION_CFG
        )
        self.assertEqual(loss_bf16.dtype, torch.float32)
        loss_bf16.sum().backward()
        self.assertTrue(torch.isfinite(pred_bf16.grad).all())

        # Validate formal E005 configs pass strict schema checks and Group A matches das_swin.json.
        base_cfg = json.loads((ROOT / "configs/das_swin.json").read_text(encoding="utf-8"))
        e005_a_cfg = json.loads((ROOT / "configs/das_swin_e005_a_full.json").read_text(encoding="utf-8"))
        self.assertEqual(e005_a_cfg, base_cfg)
        for cfg_name in (
            "configs/das_swin.json",
            "configs/das_swin_e005_a_full.json",
            "configs/das_swin_e005_b_main.json",
            "configs/das_swin_e005_c_main_weak.json",
        ):
            loaded = json.loads((ROOT / cfg_name).read_text(encoding="utf-8"))
            trainer.validate_and_resolve_config(loaded)

        # Reject incompatible diffusion/weight configurations.
        for mutate in (
            lambda c: c["diffusion"].update(weighted_mse=True),
            lambda c: c["diffusion"].update(predict_type="epsilon"),
            lambda c: c["diffusion"].update(latent_flag=True),
            lambda c: c["diffusion"].update(sf=2),
            lambda c: c["region_loss"].update(body_weight=0.2),  # sum != 1
            lambda c: c["region_loss"].update(mode="unknown"),
            lambda c: c["region_loss"].update(extra=1),
        ):
            bad = _tiny_v2a_config(region_loss=B_REGION_CFG)
            mutate(bad)
            with self.assertRaises(ValueError):
                trainer.validate_and_resolve_config(bad)

    def test_tiny_model_train_val_save_resume_infer_and_a_baseline_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "toy_v2a"
            _build_toy_v2a_package(pkg, n_ch=16, n_t=256, non_alpha_train_order=True)
            data_dir = pkg / "data"
            labels_dir = root / "regions_v1"
            prep.prepare_e005_regions(pkg, labels_dir)

            # 1. Group A with E005 A config matches baseline config identically (trajectory + RNG).
            cfg_a = _tiny_v2a_config(epochs=2, with_validation=True, region_loss=None)
            out_a1 = _run_train(root, data_dir, "run_a1", 4, cfg_a)
            out_a2 = _run_train(root, data_dir, "run_a2", 2, cfg_a)
            _run_train(root, data_dir, "run_a2", 4, cfg_a, resume=True)
            ck_a1 = trainer.load_checkpoint(str(out_a1 / "checkpoints/last.pt"))
            ck_a2 = trainer.load_checkpoint(str(out_a2 / "checkpoints/last.pt"))
            for key in ("model", "optimizer", "rng_states", "global_step"):
                self.assert_nested_equal(ck_a1[key], ck_a2[key])
            self.assertIsNone(ck_a1.get("region_label_identity"))

            # Reject passing --region-label-dir to Group A.
            with self.assertRaisesRegex(ValueError, "禁止传入 --region-label-dir"):
                _run_train(root, data_dir, "run_a_bad", 2, cfg_a, region_label_dir=labels_dir)

            # 2. Group B and Group C: uninterrupted 2-epoch run == 1-epoch + resume to 2-epoch!
            for label, rl_cfg in (("b", B_REGION_CFG), ("c", C_REGION_CFG)):
                cfg_r = _tiny_v2a_config(epochs=2, with_validation=True, region_loss=rl_cfg)
                out_full = _run_train(root, data_dir, f"run_{label}_full", 4, cfg_r, region_label_dir=labels_dir)
                out_res = _run_train(root, data_dir, f"run_{label}_res", 2, cfg_r, region_label_dir=labels_dir)
                # Copy label dir to a new path to verify resource path is decoupled from content identity!
                moved_labels = root / f"regions_moved_{label}"
                shutil.copytree(labels_dir, moved_labels)
                _run_train(
                    root,
                    data_dir,
                    f"run_{label}_res",
                    4,
                    cfg_r,
                    region_label_dir=moved_labels,
                    resume=True,
                )

                ck_full = trainer.load_checkpoint(str(out_full / "checkpoints/last.pt"))
                ck_res = trainer.load_checkpoint(str(out_res / "checkpoints/last.pt"))
                for key in ("model", "optimizer", "rng_states", "global_step", "region_label_identity"):
                    self.assert_nested_equal(ck_full[key], ck_res[key])
                self.assertEqual(ck_full["config"]["region_loss"], rl_cfg)
                self.assertEqual(ck_full["region_label_identity"]["protocol_version"], prep.REGION_PROTOCOL_VERSION)

                # Verify training log contains start/resume headers and finite unweighted stats.
                log_lines = [
                    json.loads(line)
                    for line in (out_res / "training_log.jsonl").read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(log_lines[0]["event"], "start")
                self.assertEqual(log_lines[0]["region_protocol_version"], prep.REGION_PROTOCOL_VERSION)
                step_rows = [r for r in log_lines if "global_step" in r]
                self.assertEqual(len(step_rows), 4)
                for row in step_rows:
                    self.assertTrue(np.isfinite(row["mean_full_mse"]))
                    self.assertTrue(np.isfinite(row["mean_body_mse"]))
                    self.assertEqual(row["body_samples"], row["group_samples"])
                    self.assertEqual(
                        row["single_packet_samples"] + row["two_packet_samples"],
                        row["group_samples"],
                    )
                    if rl_cfg["mode"] == "main":
                        self.assertEqual(row["weak_samples"], 0)
                        self.assertIsNone(row["mean_weak_mse"])
                    else:
                        self.assertEqual(row["weak_samples"], row["two_packet_samples"])
                        if row["weak_samples"] > 0:
                            self.assertTrue(np.isfinite(row["mean_weak_mse"]))
                        else:
                            self.assertIsNone(row["mean_weak_mse"])

                # Verify evaluate_das loads B/C best.pt & last.pt cleanly and runs inference.
                for ck_name in ("last.pt", "best.pt"):
                    model, diffusion, *_ = evaluate_das.load_trusted_model_and_diffusion(
                        str(out_res / "checkpoints" / ck_name), None, torch.device("cpu")
                    )
                    with torch.inference_mode():
                        _, pred = evaluate_das.run_single_sample_denoising(
                            model, diffusion, np.load(data_dir / "val_x.npy")[0], torch.device("cpu"), "fp32", False, ck_name
                        )
                    self.assertEqual(tuple(pred.shape), (1, 1, 16, 256))
                    self.assertTrue(torch.isfinite(pred).all())

            # Verify B and C actually diverged from A after updates (region loss took effect).
            ck_b = trainer.load_checkpoint(str(root / "run_b_full/checkpoints/last.pt"))
            ck_c = trainer.load_checkpoint(str(root / "run_c_full/checkpoints/last.pt"))
            b_diff = any(not torch.equal(ck_a1["model"][k], ck_b["model"][k]) for k in ck_a1["model"])
            c_diff = any(not torch.equal(ck_b["model"][k], ck_c["model"][k]) for k in ck_b["model"])
            self.assertTrue(b_diff)
            self.assertTrue(c_diff)
            gc.collect()

    def test_rejects_tampered_labels_and_cross_group_or_weight_changed_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "toy_v2a"
            _build_toy_v2a_package(pkg, n_ch=16, n_t=256, non_alpha_train_order=False)
            data_dir = pkg / "data"
            labels_dir = root / "regions_v1"
            prep.prepare_e005_regions(pkg, labels_dir)

            cfg_b = _tiny_v2a_config(epochs=3, with_validation=False, region_loss=B_REGION_CFG)
            cfg_c = _tiny_v2a_config(epochs=3, with_validation=False, region_loss=C_REGION_CFG)
            cfg_a = _tiny_v2a_config(epochs=3, with_validation=False, region_loss=None)

            # 1. Missing mask file fails before updates.
            bad_missing = root / "bad_missing"
            shutil.copytree(labels_dir, bad_missing)
            (bad_missing / "families" / "train_0000.npz").unlink()
            with self.assertRaisesRegex(ValueError, "缺失"):
                _run_train(root, data_dir, "fail_missing", 2, cfg_b, region_label_dir=bad_missing)
            self.assertFalse((root / "fail_missing" / "checkpoints" / "last.pt").exists())
            self.assertFalse((root / "fail_missing" / "training_log.jsonl").exists())

            # 2. Tampered mask array fails before updates.
            bad_tamper = root / "bad_tamper"
            shutil.copytree(labels_dir, bad_tamper)
            target_npz = bad_tamper / "families" / "train_0000.npz"
            with np.load(target_npz, allow_pickle=False) as z:
                arrs = {k: z[k].copy() for k in z.files}
            arrs["main"][0, 0, 0] = ~arrs["main"][0, 0, 0]
            np.savez_compressed(target_npz, **arrs)
            with self.assertRaisesRegex(ValueError, "哈希或字节数"):
                _run_train(root, data_dir, "fail_tamper", 2, cfg_b, region_label_dir=bad_tamper)
            self.assertFalse((root / "fail_tamper" / "checkpoints" / "last.pt").exists())
            self.assertFalse((root / "fail_tamper" / "training_log.jsonl").exists())

            # 3. Swapped mapping in index.csv (even with re-signed identity.json!) fails against manifest.csv!
            bad_swap = root / "bad_swap"
            shutil.copytree(labels_dir, bad_swap)
            idx_path = bad_swap / "index.csv"
            with idx_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            # Swap local_index 0 and 3 (both single-packet) in index.csv.
            rows[0]["local_index"], rows[3]["local_index"] = "3", "0"
            rows.sort(key=lambda r: int(r["local_index"]))
            with idx_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=prep.INDEX_FIELDNAMES, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            id_path = bad_swap / "identity.json"
            id_obj = json.loads(id_path.read_text(encoding="utf-8"))
            new_idx_sha = evaluate_das.sha256_file(idx_path)
            id_obj["files"]["index.csv"] = {"bytes": idx_path.stat().st_size, "sha256": new_idx_sha}
            id_obj["labels_digest_sha256"] = prep.compute_labels_digest(
                id_obj["protocol_version"],
                id_obj["dataset_id"],
                id_obj["shape"],
                new_idx_sha,
                [r["mask_sha256"] for r in rows],
            )
            id_path.write_text(json.dumps(id_obj, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "映射不一致"):
                _run_train(root, data_dir, "fail_swap", 2, cfg_b, region_label_dir=bad_swap)
            self.assertFalse((root / "fail_swap" / "checkpoints" / "last.pt").exists())
            self.assertFalse((root / "fail_swap" / "training_log.jsonl").exists())

            # 4. Resume guards: train B for 1 epoch, then verify cross-group, weight, & label-identity rejections.
            _run_train(root, data_dir, "b_run", 2, cfg_b, region_label_dir=labels_dir)
            # B -> C rejected
            with self.assertRaisesRegex(ValueError, "region_loss"):
                _run_train(root, data_dir, "b_run", 4, cfg_c, region_label_dir=labels_dir, resume=True)
            # B -> A rejected
            with self.assertRaisesRegex(ValueError, "region_loss"):
                _run_train(root, data_dir, "b_run", 4, cfg_a, resume=True)
            # B -> B with changed weights rejected
            cfg_b_alt = copy.deepcopy(cfg_b)
            cfg_b_alt["region_loss"] = {"mode": "main", "full_weight": 0.8, "body_weight": 0.2}
            with self.assertRaisesRegex(ValueError, "region_loss"):
                _run_train(root, data_dir, "b_run", 4, cfg_b_alt, region_label_dir=labels_dir, resume=True)
            # B -> B with corrupted label on disk rejected before resume updates
            with self.assertRaisesRegex(ValueError, "哈希或字节数"):
                _run_train(root, data_dir, "b_run", 4, cfg_b, region_label_dir=bad_tamper, resume=True)
            # B -> B with mismatched region_label_identity (different re-signed mask content) rejected
            b_ckpt = trainer.load_checkpoint(str(root / "b_run/checkpoints/last.pt"))
            ds_tmp = PairDataset(str(data_dir), split="train", expected_hw=(16, 256))
            try:
                data_id_tmp = trainer.compute_data_identity(str(data_dir), ds_tmp)
                _, reg_id_valid = trainer.load_and_verify_region_labels(
                    str(labels_dir), str(data_dir), ds_tmp, (16, 256), data_id_tmp
                )
            finally:
                evaluate_das._close_mmap(ds_tmp.x_mmap)
                evaluate_das._close_mmap(ds_tmp.y_mmap)
            reg_id_altered = copy.deepcopy(reg_id_valid)
            reg_id_altered["labels_digest_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "region_label_identity"):
                trainer.validate_resume_checkpoint(
                    b_ckpt, cfg_b, data_id_tmp, 1, "cpu", 4, False, region_label_identity=reg_id_altered
                )

            # Legacy E004 checkpoint (lacking region_label_identity key altogether) resumes with A config
            # and is rejected with B config.
            _run_train(root, data_dir, "a_run", 2, cfg_a)
            a_ckpt_path = root / "a_run/checkpoints/last.pt"
            a_ckpt = trainer.load_checkpoint(str(a_ckpt_path))
            a_ckpt.pop("region_label_identity", None)
            torch.save(a_ckpt, a_ckpt_path)
            with self.assertRaisesRegex(ValueError, "region_loss"):
                _run_train(root, data_dir, "a_run", 4, cfg_b, region_label_dir=labels_dir, resume=True)
            _run_train(root, data_dir, "a_run", 4, cfg_a, resume=True)
            self.assertEqual(
                trainer.load_checkpoint(str(a_ckpt_path))["global_step"],
                4,
            )
            gc.collect()

    @unittest.skipUnless(V2A_DATA_DIR.is_dir() and REAL_REGIONS_V1.is_dir(), "Real v2a or regions_v1 unavailable")
    def test_real_v2a_regions_v1_passes_full_training_loader_verification(self):
        ds = PairDataset(str(V2A_DATA_DIR), split="train", expected_hw=(128, 4096))
        try:
            data_id = trainer.compute_data_identity(str(V2A_DATA_DIR), ds)
            store, reg_id = trainer.load_and_verify_region_labels(
                str(REAL_REGIONS_V1), str(V2A_DATA_DIR), ds, (128, 4096), data_id
            )
            self.assertEqual(len(store), 240)
            self.assertEqual(reg_id["num_families"], 240)
            self.assertEqual(reg_id["num_packets"], 360)
            self.assertEqual(reg_id["num_single_packet"], 120)
            self.assertEqual(reg_id["num_two_packet"], 120)
            self.assertEqual(reg_id["protocol_version"], prep.REGION_PROTOCOL_VERSION)
            self.assertEqual(len(reg_id["mask_sha256_by_local_index"]), 240)
        finally:
            evaluate_das._close_mmap(ds.x_mmap)
            evaluate_das._close_mmap(ds.y_mmap)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo unavailable")
    def test_two_process_region_training_and_collective_failure(self):
        try:
            dist.ProcessGroupGloo.create_device(hostname="127.0.0.1")
        except RuntimeError as exc:
            if "unsupported gloo device" in str(exc):
                self.skipTest(f"当前 PyTorch 构建无法创建 Gloo 设备: {exc}")
            raise
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "toy_v2a"
            _build_toy_v2a_package(pkg, n_ch=16, n_t=256, non_alpha_train_order=False)
            labels_dir = root / "regions_v1"
            prep.prepare_e005_regions(pkg, labels_dir)
            out_ok = root / "ddp_ok"
            (out_ok / "checkpoints").mkdir(parents=True)
            mp.spawn(
                _ddp_region_worker,
                args=(str(root / "store_ok"), str(pkg / "data"), str(labels_dir), str(out_ok), False),
                nprocs=2,
                join=True,
            )
            for r in range(2):
                self.assertTrue(json.loads((out_ok / f"ok_rank_{r}.json").read_text())["passed"])
            out_fail = root / "ddp_fail"
            out_fail.mkdir(parents=True)
            mp.spawn(
                _ddp_region_worker,
                args=(str(root / "store_fail"), str(pkg / "data"), str(labels_dir), str(out_fail), True),
                nprocs=2,
                join=True,
            )
            for r in range(2):
                self.assertTrue(
                    json.loads((out_fail / f"tamper_rank_{r}.json").read_text())["failed_collectively"]
                )


if __name__ == "__main__":
    unittest.main()
