import contextlib
import gc
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from data_io.das_dataset import PairDataset
from models.unet import UNetModelSwin
from scripts.analysis import score_e004 as e004_scorer
from scripts.inference import evaluate_das as evaluation
from scripts.inference import predict_das as prediction_cli
from scripts.training import train_das as trainer

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tiny_config(epochs: int = 2) -> dict:
    cfg = json.loads((ROOT / "configs/das_swin.json").read_text(encoding="utf-8"))
    cfg.pop("validation", None)  # Existing cases exercise legacy train-only runs.
    cfg["model"].update(
        image_size=16,
        input_size=[16, 32],
        lq_size=16,
        model_channels=32,
        channel_mult=[1, 1],
        num_res_blocks=[1, 1],
        attention_resolutions=[16, 8],
        swin_embed_dim=32,
        num_head_channels=16,
        swin_depth=1,
        window_size=4,
        use_res_checkpoint=False,
        use_swin_checkpoint=False,
    )
    cfg["training"].update(
        micro_batch_size=1,
        accumulation_steps=2,
        epochs=epochs,
        warmup_epochs=1,
    )
    return cfg


class E004AdaptationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_pair_dataset_supports_float32_and_float16_and_rejects_invalid_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(11)
            raw_x = rng.normal(0.0, 0.4, (3, 16, 32)).astype(np.float32)
            raw_y = rng.normal(0.0, 0.2, (3, 16, 32)).astype(np.float32)

            # v2a float32
            f32_dir = root / "v2a_f32"
            f32_dir.mkdir()
            np.save(f32_dir / "train_x.npy", raw_x)
            np.save(f32_dir / "train_y.npy", raw_y)
            ds_f32 = PairDataset(str(f32_dir), split="train", expected_hw=(16, 32))
            self.assertEqual(len(ds_f32), 3)
            item_f32 = ds_f32[1]
            self.assertEqual(item_f32["noisy"].dtype, torch.float32)
            self.assertEqual(tuple(item_f32["noisy"].shape), (1, 16, 32))
            np.testing.assert_array_equal(item_f32["noisy"][0].numpy(), raw_x[1])
            np.testing.assert_array_equal(item_f32["clean"][0].numpy(), raw_y[1])
            del ds_f32

            # legacy float16
            f16_dir = root / "v1_f16"
            f16_dir.mkdir()
            x_f16 = raw_x.astype(np.float16)
            y_f16 = raw_y.astype(np.float16)
            np.save(f16_dir / "test_x.npy", x_f16)
            np.save(f16_dir / "test_y.npy", y_f16)
            ds_f16 = PairDataset(str(f16_dir), split="test", expected_hw=(16, 32))
            item_f16 = ds_f16[0]
            self.assertEqual(item_f16["noisy"].dtype, torch.float32)
            np.testing.assert_array_equal(item_f16["noisy"][0].numpy(), x_f16[0].astype(np.float32))
            np.testing.assert_array_equal(item_f16["clean"][0].numpy(), y_f16[0].astype(np.float32))
            del ds_f16

            # reject unsupported dtype
            f64_dir = root / "bad_f64"
            f64_dir.mkdir()
            np.save(f64_dir / "train_x.npy", raw_x.astype(np.float64))
            np.save(f64_dir / "train_y.npy", raw_y.astype(np.float64))
            with self.assertRaisesRegex(ValueError, "float16 or float32"):
                PairDataset(str(f64_dir), split="train", expected_hw=(16, 32))

            # reject NaN on fetch
            bad_val = raw_x.copy()
            bad_val[2, 0, 0] = np.nan
            np.save(f32_dir / "val_x.npy", bad_val)
            np.save(f32_dir / "val_y.npy", raw_y)
            ds_bad = PairDataset(str(f32_dir), split="val", expected_hw=(16, 32))
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                _ = ds_bad[2]
            del ds_bad
            gc.collect()

    def test_train_das_float32_parent_metadata_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "das_semisynthetic_v2a"
            data_dir = pkg / "data"
            data_dir.mkdir(parents=True)
            cfg_file = pkg / "config.json"
            manifest_file = pkg / "manifest.csv"
            cfg_file.write_text('{"dataset_id": "v2a_toy"}\n', encoding="utf-8")
            manifest_file.write_text("split,local_index\ntrain,0\n", encoding="utf-8")

            rng = np.random.default_rng(3)
            x = rng.normal(0.0, 0.3, (4, 16, 32)).astype(np.float32)
            y = rng.normal(0.0, 0.2, (4, 16, 32)).astype(np.float32)
            np.save(data_dir / "train_x.npy", x)
            np.save(data_dir / "train_y.npy", y)

            ds = PairDataset(str(data_dir), split="train", expected_hw=(16, 32))
            identity = trainer.compute_data_identity(str(data_dir), ds)
            del ds
            gc.collect()
            self.assertEqual(identity["source_x_dtype"], "float32")
            self.assertEqual(identity["source_y_dtype"], "float32")
            self.assertEqual(identity["config_json_sha256"], _sha256(cfg_file))
            self.assertEqual(identity["manifest_csv_sha256"], _sha256(manifest_file))

            train_cfg_path = root / "toy_cfg.json"
            train_cfg_path.write_text(json.dumps(_tiny_config(epochs=3)), encoding="utf-8")
            out_dir = root / "train_out"

            with patch.object(
                sys,
                "argv",
                [
                    "train_das.py",
                    "--config",
                    str(train_cfg_path),
                    "--data-dir",
                    str(data_dir),
                    "--output-dir",
                    str(out_dir),
                    "--device",
                    "cpu",
                    "--smoke-test",
                    "2",
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                trainer.main()

            ckpt_path = out_dir / "checkpoints" / "last.pt"
            self.assertTrue(ckpt_path.is_file())
            resolved = json.loads((out_dir / "resolved_config.json").read_text(encoding="utf-8"))
            self.assertEqual(resolved["initialization"], "random")
            self.assertEqual(resolved["data_identity"]["source_x_dtype"], "float32")
            self.assertEqual(resolved["data_identity"]["config_json_sha256"], _sha256(cfg_file))
            smoke_res = json.loads((out_dir / "smoke_result.json").read_text(encoding="utf-8"))
            self.assertEqual(smoke_res["status"], "completed")
            self.assertEqual(smoke_res["global_step"], 2)

            # Resume for epoch 2
            with patch.object(
                sys,
                "argv",
                [
                    "train_das.py",
                    "--config",
                    str(train_cfg_path),
                    "--data-dir",
                    str(data_dir),
                    "--output-dir",
                    str(out_dir),
                    "--device",
                    "cpu",
                    "--smoke-test",
                    "4",
                    "--resume",
                    str(ckpt_path),
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                trainer.main()

            resumed = json.loads((out_dir / "smoke_result.json").read_text(encoding="utf-8"))
            self.assertEqual(resumed["status"], "completed")
            self.assertEqual(resumed["initialization"], "resume")
            self.assertEqual(resumed["global_step"], 4)

            # Changing source array dtype on disk must fail resume identity check
            np.save(data_dir / "train_x.npy", x.astype(np.float16))
            ds_changed = PairDataset(str(data_dir), split="train", expected_hw=(16, 32))
            id_changed = trainer.compute_data_identity(str(data_dir), ds_changed)
            del ds_changed
            gc.collect()
            ckpt_loaded = trainer.load_checkpoint(str(ckpt_path))
            with self.assertRaisesRegex(ValueError, "source_x_dtype"):
                trainer.validate_resume_checkpoint(
                    ckpt_loaded, _tiny_config(epochs=3), id_changed, 1, "cpu", 6, False
                )

    def test_evaluate_das_supports_val_split_and_records_checkpoint_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _tiny_config(epochs=1)
            torch.manual_seed(5)
            model = UNetModelSwin(**cfg["model"])
            ckpt = root / "last.pt"
            torch.save({"config": cfg, "model": model.state_dict(), "epoch": 0, "global_step": 2}, ckpt)

            data_dir = root / "data"
            data_dir.mkdir()
            rng = np.random.default_rng(7)
            val_y = rng.normal(0, 0.25, (2, 16, 32)).astype(np.float32)
            val_x = (val_y + rng.normal(0, 0.1, val_y.shape)).astype(np.float32)
            np.save(data_dir / "val_x.npy", val_x)
            np.save(data_dir / "val_y.npy", val_y)

            out_json = root / "val_eval" / "evaluation_results.json"
            with patch.object(
                sys,
                "argv",
                [
                    "evaluate_das.py",
                    "--checkpoint",
                    str(ckpt),
                    "--data-dir",
                    str(data_dir),
                    "--split",
                    "val",
                    "--output",
                    str(out_json),
                    "--device",
                    "cpu",
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                evaluation.main()

            res = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["split"], "val")
            self.assertEqual(res["num_samples"], 2)
            self.assertEqual(res["checkpoint_sha256"], _sha256(ckpt))
            self.assertEqual(res["array_dtypes"]["inputs"], "float32")
            self.assertEqual(res["array_dtypes"]["targets"], "float32")
            preds = np.load(out_json.parent / res["predictions_path"])
            self.assertEqual(preds.shape, (2, 16, 32))
            self.assertEqual(preds.dtype, np.float32)
            self.assertTrue(np.isfinite(preds).all())

    def test_predict_das_unpaired_real_inputs_and_safety_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _tiny_config(epochs=1)
            torch.manual_seed(9)
            model = UNetModelSwin(**cfg["model"])
            ckpt = root / "last.pt"
            torch.save({"config": cfg, "model": model.state_dict(), "epoch": 0, "global_step": 2}, ckpt)

            in_dir = root / "real_inputs"
            in_dir.mkdir()
            rng = np.random.default_rng(13)
            ev = rng.normal(0, 0.3, (2, 16, 32)).astype(np.float32)
            bg = rng.normal(0, 0.2, (2, 16, 32)).astype(np.float32)
            ev_path = in_dir / "event_inputs.npy"
            bg_path = in_dir / "background_inputs.npy"
            np.save(ev_path, ev)
            np.save(bg_path, bg)

            out_dir = root / "real_preds"
            args = [
                "predict_das.py",
                "--checkpoint",
                str(ckpt),
                "--inputs",
                str(ev_path),
                str(bg_path),
                "--output-dir",
                str(out_dir),
                "--device",
                "cpu",
                "--seed",
                "20261027",
            ]
            with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
                prediction_cli.main()

            meta = json.loads((out_dir / "inference_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "completed")
            self.assertEqual(meta["checkpoint_sha256"], _sha256(ckpt))
            self.assertEqual(len(meta["records"]), 2)
            ev_pred = np.load(out_dir / "event_predictions.npy")
            bg_pred = np.load(out_dir / "background_predictions.npy")
            self.assertEqual(ev_pred.shape, (2, 16, 32))
            self.assertEqual(bg_pred.shape, (2, 16, 32))
            self.assertEqual(ev_pred.dtype, np.float32)
            self.assertTrue(np.isfinite(ev_pred).all() and np.isfinite(bg_pred).all())
            self.assertEqual(meta["records"][0]["input_sha256"], _sha256(ev_path))
            self.assertEqual(meta["records"][0]["prediction_sha256"], _sha256(out_dir / "event_predictions.npy"))

            # Deterministic repeat into new directory
            out_dir2 = root / "real_preds2"
            args2 = list(args)
            args2[args2.index(str(out_dir))] = str(out_dir2)
            with patch.object(sys, "argv", args2), contextlib.redirect_stdout(io.StringIO()):
                prediction_cli.main()
            np.testing.assert_array_equal(ev_pred, np.load(out_dir2 / "event_predictions.npy"))
            np.testing.assert_array_equal(bg_pred, np.load(out_dir2 / "background_predictions.npy"))

            # Refuse overwrite
            with patch.object(sys, "argv", args):
                with self.assertRaises(FileExistsError):
                    prediction_cli.main()

            # Refuse writing inside input directory
            inside_args = list(args)
            inside_args[inside_args.index(str(out_dir))] = str(in_dir / "nested")
            with patch.object(sys, "argv", inside_args):
                with self.assertRaises(ValueError):
                    prediction_cli.main()

    def test_p1_swapped_val_rows_rejected_and_verified_synthetic_scoring_preserves_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _tiny_config(epochs=1)
            torch.manual_seed(17)
            model = UNetModelSwin(**cfg["model"])
            ckpt = root / "last.pt"
            torch.save({"config": cfg, "model": model.state_dict(), "epoch": 0, "global_step": 2}, ckpt)

            pkg = root / "das_semisynthetic_v2a"
            data_dir = pkg / "data"
            fam_dir = pkg / "families"
            data_dir.mkdir(parents=True)
            fam_dir.mkdir(parents=True)

            rng = np.random.default_rng(21)
            y0 = rng.normal(0.0, 0.4, (16, 32)).astype(np.float32)
            n0_0 = rng.normal(0.0, 0.2, (16, 32)).astype(np.float32)
            y1 = rng.normal(0.0, 0.6, (16, 32)).astype(np.float32)
            n0_1 = rng.normal(0.0, 0.3, (16, 32)).astype(np.float32)
            np.savez(fam_dir / "val_0000.npz", y=y0, n0=n0_0)
            np.savez(fam_dir / "val_0001.npz", y=y1, n0=n0_1)

            q0, b0 = 2.0, 1.0
            q1, b1 = 3.0, 0.5
            vx = np.stack([
                ((y0 + (n0_0 * b0).astype(np.float32)).astype(np.float32) / q0).astype(np.float32),
                ((y1 + (n0_1 * b1).astype(np.float32)).astype(np.float32) / q1).astype(np.float32),
            ])
            vy = np.stack([(y0 / q0).astype(np.float32), (y1 / q1).astype(np.float32)])
            np.save(data_dir / "val_x.npy", vx)
            np.save(data_dir / "val_y.npy", vy)

            manifest_rows = [
                "split,local_index,pair_id,family_id,noise_bundle_id,phase_count,target_snr_db,noise_scale,normalization",
                f"val,0,val_0000_snr-03,val_0000,val_noise_00,1,-3,{b0},{q0}",
                f"val,1,val_0001_snr15,val_0001,val_noise_01,1,15,{b1},{q1}",
            ]
            (pkg / "manifest.csv").write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")
            (pkg / "config.json").write_text('{"dataset_id": "v2a_toy"}\n', encoding="utf-8")
            (pkg / "family_metadata.json").write_text(
                json.dumps([{"family_id": "val_0000", "phase_count": 1}, {"family_id": "val_0001", "phase_count": 1}]),
                encoding="utf-8",
            )
            (pkg / "metrics.py").write_text("def known_truth(p, y, m=None): return {}\n", encoding="utf-8")

            # Minimal portable package scorer stub that writes scores.jsonl in manifest order
            (pkg / "load_score_synthetic.py").write_text(
                "import argparse, csv, json\n"
                "from pathlib import Path\n"
                "import metrics\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--split'); p.add_argument('--predictions'); p.add_argument('--scale'); p.add_argument('--output')\n"
                "a = p.parse_args(); out = Path(a.output); out.mkdir(parents=True, exist_ok=False)\n"
                "rows = [r for r in csv.DictReader((Path(__file__).parent/'manifest.csv').open(encoding='utf-8-sig')) if r['split']==a.split]\n"
                "lines = [json.dumps({'pair_id': r['pair_id'], 'family_id': r['family_id'], 'noise_bundle_id': r['noise_bundle_id'], 'metrics': []}) for r in rows]\n"
                "(out/'scores.jsonl').write_text('\\n'.join(lines)+'\\n', encoding='utf-8')\n",
                encoding="utf-8",
            )

            sha_lines = ["file,bytes,sha256"]
            for rel in (
                "config.json",
                "manifest.csv",
                "family_metadata.json",
                "metrics.py",
                "load_score_synthetic.py",
                "data/val_x.npy",
                "data/val_y.npy",
                "families/val_0000.npz",
                "families/val_0001.npz",
            ):
                fp = pkg / rel
                sha_lines.append(f"{rel},{fp.stat().st_size},{_sha256(fp)}")
            (pkg / "SHA256SUMS.csv").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

            out_json = root / "eval_ok" / "evaluation_results.json"
            with patch.object(
                sys,
                "argv",
                [
                    "evaluate_das.py",
                    "--checkpoint",
                    str(ckpt),
                    "--data-dir",
                    str(data_dir),
                    "--split",
                    "val",
                    "--output",
                    str(out_json),
                    "--device",
                    "cpu",
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                evaluation.main()

            res = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(res["manifest_verified"])
            self.assertTrue(res["sha256sums_verified"])
            self.assertEqual(res["per_sample"][0]["pair_id"], "val_0000_snr-03")
            self.assertEqual(res["per_sample"][1]["family_id"], "val_0001")
            self.assertEqual(res["per_sample"][1]["target_snr_db"], 15)
            self.assertEqual([m["pair_id"] for m in res["sample_mapping"]], ["val_0000_snr-03", "val_0001_snr15"])

            score_dir = root / "scores_ok"
            with patch.object(
                sys,
                "argv",
                [
                    "score_e004.py",
                    "synthetic",
                    "--eval-json",
                    str(out_json),
                    "--package-dir",
                    str(pkg),
                    "--output-dir",
                    str(score_dir),
                ],
            ):
                e004_scorer.main()

            summary = json.loads((score_dir / "scoring_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "completed")
            scored_rows = [json.loads(line) for line in (score_dir / "verified_scores.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["target_snr_db"] for r in scored_rows], [-3, 15])
            self.assertEqual([r["family_id"] for r in scored_rows], ["val_0000", "val_0001"])

            # Modifying synthetic scorer dependencies without updating SHA256SUMS.csv must fail
            orig_metrics = (pkg / "metrics.py").read_text(encoding="utf-8")
            (pkg / "metrics.py").write_text("def known_truth(p, y, m=None): return {'tampered': 1}\n", encoding="utf-8")
            with patch.object(
                sys,
                "argv",
                [
                    "score_e004.py",
                    "synthetic",
                    "--eval-json",
                    str(out_json),
                    "--package-dir",
                    str(pkg),
                    "--output-dir",
                    str(root / "scores_tampered_metrics"),
                ],
            ):
                with self.assertRaisesRegex(ValueError, "metrics.py"):
                    e004_scorer.main()
            (pkg / "metrics.py").write_text(orig_metrics, encoding="utf-8")

            sums_path = pkg / "SHA256SUMS.csv"
            sums_content = sums_path.read_bytes()
            sums_path.unlink()
            missing_sums_dir = root / "scores_missing_sums"
            with patch.object(
                sys,
                "argv",
                [
                    "score_e004.py", "synthetic", "--eval-json", str(out_json),
                    "--package-dir", str(pkg), "--output-dir", str(missing_sums_dir),
                ],
            ), patch.object(e004_scorer.subprocess, "run") as run_scorer:
                with self.assertRaisesRegex(FileNotFoundError, "SHA256SUMS.csv"):
                    e004_scorer.main()
                run_scorer.assert_not_called()
            self.assertFalse(missing_sums_dir.exists())
            sums_path.write_bytes(sums_content)

            # Swap rows in val_x.npy and val_y.npy while leaving manifest.csv intact -> must fail
            np.save(data_dir / "val_x.npy", vx[::-1].copy())
            np.save(data_dir / "val_y.npy", vy[::-1].copy())
            bad_eval = root / "eval_swapped" / "evaluation_results.json"
            with patch.object(
                sys,
                "argv",
                [
                    "evaluate_das.py",
                    "--checkpoint",
                    str(ckpt),
                    "--data-dir",
                    str(data_dir),
                    "--split",
                    "val",
                    "--output",
                    str(bad_eval),
                    "--device",
                    "cpu",
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):
                    evaluation.main()
            self.assertFalse(bad_eval.exists())

            # Even without SHA256SUMS.csv, families/*.npz check must reject swapped val_x/val_y
            (pkg / "SHA256SUMS.csv").unlink()
            bad_eval2 = root / "eval_swapped_no_sums" / "evaluation_results.json"
            with patch.object(
                sys,
                "argv",
                [
                    "evaluate_das.py",
                    "--checkpoint",
                    str(ckpt),
                    "--data-dir",
                    str(data_dir),
                    "--split",
                    "val",
                    "--output",
                    str(bad_eval2),
                    "--device",
                    "cpu",
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "manifest/families"):
                    evaluation.main()

            # Scoring against swapped package arrays must also reject prior evaluation
            sums_path.write_bytes(sums_content)
            with patch.object(
                sys,
                "argv",
                [
                    "score_e004.py",
                    "synthetic",
                    "--eval-json",
                    str(out_json),
                    "--package-dir",
                    str(pkg),
                    "--output-dir",
                    str(root / "scores_swapped"),
                ],
            ):
                with self.assertRaises(ValueError):
                    e004_scorer.main()

    def test_p2_resume_rejects_single_value_array_mutation_and_legacy_float32_swap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "v2a_pkg"
            data_dir = pkg / "data"
            data_dir.mkdir(parents=True)
            (pkg / "config.json").write_text('{"dataset_id": "v2a_toy"}\n', encoding="utf-8")
            (pkg / "manifest.csv").write_text("split,local_index\ntrain,0\n", encoding="utf-8")

            rng = np.random.default_rng(31)
            x = rng.normal(0.0, 0.3, (4, 16, 32)).astype(np.float32)
            y = rng.normal(0.0, 0.2, (4, 16, 32)).astype(np.float32)
            np.save(data_dir / "train_x.npy", x)
            np.save(data_dir / "train_y.npy", y)

            cfg_path = root / "cfg.json"
            cfg_path.write_text(json.dumps(_tiny_config(epochs=2)), encoding="utf-8")
            out_dir = root / "run_out"
            with patch.object(
                sys,
                "argv",
                [
                    "train_das.py",
                    "--config",
                    str(cfg_path),
                    "--data-dir",
                    str(data_dir),
                    "--output-dir",
                    str(out_dir),
                    "--device",
                    "cpu",
                    "--smoke-test",
                    "2",
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                trainer.main()

            ckpt_path = out_dir / "checkpoints" / "last.pt"
            # Modify a single scalar in train_x.npy keeping shape, dtype, and manifest identical
            x_mut = x.copy()
            x_mut[0, 0, 0] += np.float32(0.05)
            np.save(data_dir / "train_x.npy", x_mut)
            with patch.object(
                sys,
                "argv",
                [
                    "train_das.py",
                    "--config",
                    str(cfg_path),
                    "--data-dir",
                    str(data_dir),
                    "--output-dir",
                    str(out_dir),
                    "--device",
                    "cpu",
                    "--smoke-test",
                    "4",
                    "--resume",
                    str(ckpt_path),
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "x_npy_sha256"):
                    trainer.main()

            # Legacy checkpoint missing source_x_dtype/source_y_dtype must enforce float16
            legacy_dir = root / "legacy_data"
            legacy_dir.mkdir()
            np.save(legacy_dir / "train_x.npy", x.astype(np.float16))
            np.save(legacy_dir / "train_y.npy", y.astype(np.float16))
            ds_leg_f16 = PairDataset(str(legacy_dir), split="train", expected_hw=(16, 32))
            id_leg_f16 = trainer.compute_data_identity(str(legacy_dir), ds_leg_f16)
            del ds_leg_f16
            gc.collect()

            legacy_ckpt = trainer.load_checkpoint(str(ckpt_path))
            legacy_ckpt["data_identity"] = {
                "data_dir_realpath": id_leg_f16["data_dir_realpath"],
                "num_samples": id_leg_f16["num_samples"],
                "sample_shape": id_leg_f16["sample_shape"],
                "sample_dtype": id_leg_f16["sample_dtype"],
                "config_json_sha256": None,
                "manifest_csv_sha256": None,
            }
            # Matches float16 legacy data
            trainer.validate_resume_checkpoint(
                legacy_ckpt, _tiny_config(epochs=2), id_leg_f16, 1, "cpu", 4, False
            )
            # Swapping same path from float16 to float32 must fail legacy float16 constraint
            np.save(legacy_dir / "train_x.npy", x)
            np.save(legacy_dir / "train_y.npy", y)
            ds_leg_f32 = PairDataset(str(legacy_dir), split="train", expected_hw=(16, 32))
            id_leg_f32 = trainer.compute_data_identity(str(legacy_dir), ds_leg_f32)
            del ds_leg_f32
            gc.collect()
            with self.assertRaisesRegex(ValueError, "float16"):
                trainer.validate_resume_checkpoint(
                    legacy_ckpt, _tiny_config(epochs=2), id_leg_f32, 1, "cpu", 4, False
                )

    def test_p2_predict_das_atomic_rollback_case_collision_and_real_scoring_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _tiny_config(epochs=1)
            torch.manual_seed(41)
            model = UNetModelSwin(**cfg["model"])
            ckpt = root / "last.pt"
            torch.save({"config": cfg, "model": model.state_dict(), "epoch": 0, "global_step": 2}, ckpt)

            # Build realistic raw cut_*.npz + prepared event/background inputs & input_index.json
            real_pkg = root / "real_pkg"
            (real_pkg / "data").mkdir(parents=True)
            rng = np.random.default_rng(43)
            ev_list, bg_list, index_records = [], [], []
            for arr_idx, cid in enumerate((706, 422)):
                raw_wave = rng.normal(0.0, 1.5, (16, 80)).astype(np.float32)
                ev_a, ev_b = 10, 42
                bg_a, bg_b = 45, 77
                ev_raw = raw_wave[:, ev_a:ev_b]
                bg_raw = raw_wave[:, bg_a:bg_b]
                q_ev = float(np.percentile(np.abs(ev_raw.astype(float)), 99.5))
                q_bg = float(np.percentile(np.abs(bg_raw.astype(float)), 99.5))
                ev_list.append((ev_raw / q_ev).astype(np.float32))
                bg_list.append((bg_raw / q_bg).astype(np.float32))
                np.savez(
                    real_pkg / "data" / f"cut_{cid}.npz",
                    x=raw_wave,
                    event_input_start_index=ev_a,
                    event_input_stop_index=ev_b,
                    background_input_start_index=bg_a,
                    background_input_stop_index=bg_b,
                )
                wavehash = hashlib.sha256(np.ascontiguousarray(raw_wave, dtype="<f4").tobytes()).hexdigest()
                index_records.append(
                    {
                        "array_index": arr_idx,
                        "cut_id": cid,
                        "waveform_f32le_sha256": wavehash,
                        "event_start": ev_a,
                        "event_stop": ev_b,
                        "event_scale": q_ev,
                        "background_start": bg_a,
                        "background_stop": bg_b,
                        "background_scale": q_bg,
                    }
                )

            in_dir = root / "real_inputs"
            in_dir.mkdir()
            ev = np.stack(ev_list)
            bg = np.stack(bg_list)
            ev_path = in_dir / "event_inputs.npy"
            bg_path = in_dir / "background_inputs.npy"
            np.save(ev_path, ev)
            np.save(bg_path, bg)
            idx_path = in_dir / "input_index.json"
            idx_path.write_text(json.dumps({"records": index_records}), encoding="utf-8")

            # 1. Inject failure on background sample #2 -> no published predictions or metadata
            real_denoise = prediction_cli.run_single_sample_denoising
            calls = {"count": 0}

            def fail_on_bg_second(*args, **kwargs):
                calls["count"] += 1
                if calls["count"] == 4:
                    raise RuntimeError("simulated interrupt on background sample 2")
                return real_denoise(*args, **kwargs)

            interrupted_dir = root / "interrupted_preds"
            with patch.object(prediction_cli, "run_single_sample_denoising", side_effect=fail_on_bg_second), \
                 patch.object(
                     sys,
                     "argv",
                     [
                         "predict_das.py",
                         "--checkpoint",
                         str(ckpt),
                         "--inputs",
                         str(ev_path),
                         str(bg_path),
                         "--output-dir",
                         str(interrupted_dir),
                         "--device",
                         "cpu",
                     ],
                 ), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "simulated interrupt"):
                    prediction_cli.main()
            self.assertFalse(interrupted_dir.exists())

            # 1b. Inject failure when publishing the 2nd prediction (both new-dir and existing-dir) -> rollback & retry succeeds
            orig_replace = os.replace
            for precreate in (False, True):
                pub_dir = root / f"publish_fail_{precreate}"
                if precreate:
                    pub_dir.mkdir()

                def fail_second_publish(src, dst):
                    if Path(dst).name == "background_predictions.npy":
                        raise OSError("simulated publish failure on background_predictions.npy")
                    return orig_replace(src, dst)

                pub_args = [
                    "predict_das.py",
                    "--checkpoint",
                    str(ckpt),
                    "--inputs",
                    str(ev_path),
                    str(bg_path),
                    "--output-dir",
                    str(pub_dir),
                    "--device",
                    "cpu",
                ]
                with patch("os.replace", side_effect=fail_second_publish), \
                     patch.object(sys, "argv", pub_args), \
                     contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(OSError, "simulated publish failure"):
                        prediction_cli.main()
                if precreate:
                    self.assertEqual(list(pub_dir.iterdir()), [])
                else:
                    self.assertFalse(pub_dir.exists())

                # Retrying exact same command into same output-dir must succeed cleanly
                with patch.object(sys, "argv", pub_args), contextlib.redirect_stdout(io.StringIO()):
                    prediction_cli.main()
                self.assertTrue((pub_dir / "event_predictions.npy").is_file())
                self.assertTrue((pub_dir / "background_predictions.npy").is_file())
                self.assertTrue((pub_dir / "inference_metadata.json").is_file())

            # 2. Case collision detection (Example_inputs.npy vs example.npy on case-insensitive FS)
            upper_in = in_dir / "Example_inputs.npy"
            lower_in = in_dir / "example.npy"
            np.save(upper_in, ev)
            np.save(lower_in, bg)
            with patch("os.path.normcase", lambda s: s.lower()), \
                 patch.object(
                     sys,
                     "argv",
                     [
                         "predict_das.py",
                         "--checkpoint",
                         str(ckpt),
                         "--inputs",
                         str(upper_in),
                         str(lower_in),
                         "--output-dir",
                         str(root / "collision_out"),
                         "--device",
                         "cpu",
                     ],
                 ):
                with self.assertRaisesRegex(ValueError, "重名冲突"):
                    prediction_cli.main()

            # 3. Verified real scoring accepts complete predictions & guards metrics.py, row order, and prediction hash
            ok_dir = root / "ok_preds"
            with patch.object(
                sys,
                "argv",
                [
                    "predict_das.py",
                    "--checkpoint",
                    str(ckpt),
                    "--inputs",
                    str(ev_path),
                    str(bg_path),
                    "--output-dir",
                    str(ok_dir),
                    "--device",
                    "cpu",
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                prediction_cli.main()

            (real_pkg / "attention_marks.json").write_text('{"records": []}\n', encoding="utf-8")
            (real_pkg / "records.csv").write_text("cut_id\n706\n422\n", encoding="utf-8")
            (real_pkg / "metrics.py").write_text("def observed(x, p, b): return {'C_wave': 0.9}\n", encoding="utf-8")
            (real_pkg / "load_score_real.py").write_text(
                "import argparse, json\n"
                "from pathlib import Path\n"
                "import metrics\n"
                "p = argparse.ArgumentParser(); sp = p.add_subparsers(dest='action', required=True)\n"
                "s = sp.add_parser('score')\n"
                "s.add_argument('--event'); s.add_argument('--background'); s.add_argument('--index'); s.add_argument('--scale'); s.add_argument('--output')\n"
                "a = p.parse_args(); out = Path(a.output); out.mkdir(parents=True, exist_ok=False)\n"
                "(out/'event_background.csv').write_text('cut_id\\n706\\n', encoding='utf-8')\n"
                "(out/'scoring_metadata.json').write_text(json.dumps({'prediction_scale': a.scale}), encoding='utf-8')\n",
                encoding="utf-8",
            )
            real_sums = ["file,bytes,sha256"]
            for rel in ("load_score_real.py", "metrics.py", "attention_marks.json", "records.csv", "data/cut_706.npz", "data/cut_422.npz"):
                fp = real_pkg / rel
                real_sums.append(f"{rel},{fp.stat().st_size},{_sha256(fp)}")
            (real_pkg / "SHA256SUMS.csv").write_text("\n".join(real_sums) + "\n", encoding="utf-8")

            score_real_out = root / "real_scores_ok"
            with patch.object(
                sys,
                "argv",
                [
                    "score_e004.py",
                    "real",
                    "--metadata",
                    str(ok_dir / "inference_metadata.json"),
                    "--index",
                    str(idx_path),
                    "--package-dir",
                    str(real_pkg),
                    "--output-dir",
                    str(score_real_out),
                ],
            ):
                e004_scorer.main()
            real_summary = json.loads((score_real_out / "verified_real_scoring.json").read_text(encoding="utf-8"))
            self.assertEqual(real_summary["status"], "completed")
            self.assertTrue(real_summary["context_rows_verified"])
            self.assertTrue(real_summary["sha256sums_verified"])

            # 3a. Tampering real metrics.py without updating SHA256SUMS.csv must fail before scoring
            orig_real_metrics = (real_pkg / "metrics.py").read_text(encoding="utf-8")
            (real_pkg / "metrics.py").write_text("def observed(x, p, b): return {'C_wave': 0.123}\n", encoding="utf-8")
            with patch.object(
                sys,
                "argv",
                [
                    "score_e004.py",
                    "real",
                    "--metadata",
                    str(ok_dir / "inference_metadata.json"),
                    "--index",
                    str(idx_path),
                    "--package-dir",
                    str(real_pkg),
                    "--output-dir",
                    str(root / "real_scores_tampered_metrics"),
                ],
            ):
                with self.assertRaisesRegex(ValueError, "metrics.py"):
                    e004_scorer.main()
            (real_pkg / "metrics.py").write_text(orig_real_metrics, encoding="utf-8")

            # 3b. Swapping rows 706 and 422 in event_inputs.npy while keeping input_index.json intact must fail
            np.save(ev_path, ev[::-1].copy())
            swapped_preds_dir = root / "swapped_real_preds"
            with patch.object(
                sys,
                "argv",
                [
                    "predict_das.py",
                    "--checkpoint",
                    str(ckpt),
                    "--inputs",
                    str(ev_path),
                    str(bg_path),
                    "--output-dir",
                    str(swapped_preds_dir),
                    "--device",
                    "cpu",
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                prediction_cli.main()
            with patch.object(
                sys,
                "argv",
                [
                    "score_e004.py",
                    "real",
                    "--metadata",
                    str(swapped_preds_dir / "inference_metadata.json"),
                    "--index",
                    str(idx_path),
                    "--package-dir",
                    str(real_pkg),
                    "--output-dir",
                    str(root / "real_scores_swapped_inputs"),
                ],
            ):
                with self.assertRaisesRegex(ValueError, "重建上下文不一致"):
                    e004_scorer.main()
            np.save(ev_path, ev)

            # 3c. Tamper background_predictions.npy (simulate truncated/zero-filled overwrite) -> must fail
            np.save(ok_dir / "background_predictions.npy", np.zeros_like(bg))
            with patch.object(
                sys,
                "argv",
                [
                    "score_e004.py",
                    "real",
                    "--metadata",
                    str(ok_dir / "inference_metadata.json"),
                    "--index",
                    str(idx_path),
                    "--package-dir",
                    str(real_pkg),
                    "--output-dir",
                    str(root / "real_scores_tampered"),
                ],
            ):
                with self.assertRaisesRegex(ValueError, "哈希与推理元数据不一致"):
                    e004_scorer.main()


if __name__ == "__main__":
    unittest.main()
