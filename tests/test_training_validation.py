import contextlib
import copy
import io
import json
import random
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
from scripts.training import train_das as trainer
from scripts.training import validation
from test_e004_adaptation import _tiny_config


def _data(root):
    data = root / "data"
    data.mkdir()
    rng = np.random.default_rng(42)
    for split, count in (("train", 4), ("val", 3)):
        y = rng.normal(0, 0.2, (count, 16, 32)).astype(np.float32)
        np.save(data / f"{split}_y.npy", y)
        np.save(data / f"{split}_x.npy", y + rng.normal(0, 0.1, y.shape).astype(np.float32))
    (data / "manifest.csv").write_text(
        "split,local_index,family_id,target_snr_db\n"
        + "".join(f"train,{i},train_{i},0\n" for i in range(4))
        + "val,0,val_0,-3\nval,1,val_1,0\nval,2,val_2,15\n", encoding="utf-8",
    )
    return data


def _run(root, data, name, steps, cfg, resume=False):
    config = root / f"{name}.json"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    output = root / name
    args = ["train_das", "--config", str(config), "--data-dir", str(data),
            "--output-dir", str(output), "--device", "cpu", "--smoke-test", str(steps)]
    if resume:
        args += ["--resume", str(output / "checkpoints/last.pt")]
    with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
        trainer.main()
    return output


class _Diffusion:
    num_timesteps = 15

    def __init__(self, fail=False):
        self.fail = fail

    def training_losses(self, model, x_start, y, **kwargs):
        return {"loss": (model(y) - x_start).square().flatten(1).mean(1)}, None, None

    def p_sample_loop(self, model, y, **kwargs):
        assert not model.training and not torch.is_grad_enabled()
        if self.fail:
            raise RuntimeError("injected sampling failure")
        for _ in range(self.num_timesteps):
            pred = model(y) + torch.randn_like(y) * 0.01
        return pred


def _distributed_worker(rank, store, data_dir, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=Path(store).as_uri(), rank=rank,
                            world_size=2, timeout=timedelta(seconds=45))
    try:
        torch.manual_seed(123)
        model = torch.nn.Conv2d(1, 1, 1)
        wrapped = DistributedDataParallel(model)
        cfg = _tiny_config(epochs=2)
        cfg["validation"] = {"interval_epochs": 1}
        dataset = PairDataset(data_dir, "train")
        sampler = DistributedSampler(dataset, num_replicas=2, rank=rank, seed=cfg["training"]["seed"])
        loader = DataLoader(dataset, sampler=sampler, batch_size=1)
        prepared = validation.prepare_validation(data_dir, (16, 32))
        state = {"data_identity": prepared[1], "best": None,
                 "best_checkpoint_sha256": None, "last_result": None}
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6)
        trainer.run_training_loop(
            model, wrapped, _Diffusion(), loader, sampler, optimizer, torch.device("cpu"),
            cfg["diffusion"], cfg["training"], 2, 2, 1, 2, True, rank, 2,
            output_dir=output, cfg=cfg, validation_data=prepared, validation_state=state,
        )
        serial = validation.run_validation(model, _Diffusion(), prepared[0], prepared[2],
                                           torch.device("cpu"), cfg["training"]["seed"])
        assert serial["per_sample"] == state["last_result"]["per_sample"]
        try:
            validation.run_validation(model, _Diffusion(fail=rank == 1), prepared[0],
                                      prepared[2], torch.device("cpu"), 123, rank, 2)
        except RuntimeError as exc:
            assert "rank 1" in str(exc) and "injected sampling failure" in str(exc)
        else:
            raise AssertionError("All ranks must fail on a validation error")
        assert model.training
        (Path(output) / f"rank_{rank}.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
    finally:
        dist.destroy_process_group()


class TrainingValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def assert_nested_equal(self, first, second):
        if isinstance(first, torch.Tensor):
            self.assertTrue(torch.equal(first, second))
        elif isinstance(first, dict):
            self.assertEqual(first.keys(), second.keys())
            for key in first:
                self.assert_nested_equal(first[key], second[key])
        elif isinstance(first, (list, tuple)):
            self.assertEqual(len(first), len(second))
            for a, b in zip(first, second):
                self.assert_nested_equal(a, b)
        elif isinstance(first, np.ndarray):
            np.testing.assert_array_equal(first, second)
        else:
            self.assertEqual(first, second)

    def test_validation_preserves_rng_mode_and_matches_independent_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = _data(Path(tmp))
            dataset, _, entries = validation.prepare_validation(data, (16, 32))
            model = torch.nn.Conv2d(1, 1, 1)
            before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
            result = validation.run_validation(model, _Diffusion(), dataset, entries, torch.device("cpu"), 17)
            self.assert_nested_equal(before, (random.getstate(), np.random.get_state(), torch.get_rng_state()))
            self.assertTrue(model.training)
            repeat = validation.run_validation(model, _Diffusion(), dataset, entries, torch.device("cpu"), 17)
            self.assertEqual(result["per_sample"], repeat["per_sample"])
            ratios, squared_error, energy = [], 0.0, 0.0
            for i in range(3):
                with torch.random.fork_rng(), torch.no_grad():
                    torch.manual_seed(17 + i)
                    x = torch.tensor(dataset.x_mmap[i].copy())[None, None]
                    pred = _Diffusion().p_sample_loop(model.eval(), x).numpy()[0, 0].astype(np.float64)
                y = dataset.y_mmap[i].astype(np.float64)
                err = np.sum((pred - y) ** 2)
                yy = np.sum(y ** 2)
                ratios.append(np.sqrt(err / yy))
                squared_error += err
                energy += yy
            self.assertAlmostEqual(result["metrics"][validation.SELECTION_METRIC], float(np.mean(ratios)), places=13)
            self.assertAlmostEqual(result["metrics"]["rmse_global"], np.sqrt(squared_error / (3 * 16 * 32)), places=13)
            self.assertAlmostEqual(result["metrics"]["relative_l2_global"], np.sqrt(squared_error / energy), places=13)
            self.assertEqual([r["target_snr_db"] for r in result["per_snr"]], [-3, 0, 15])
            model.train()
            with self.assertRaisesRegex(RuntimeError, "injected"):
                validation.run_validation(model, _Diffusion(True), dataset, entries, torch.device("cpu"), 17)
            self.assertTrue(model.training)
            self.assert_nested_equal(before, (random.getstate(), np.random.get_state(), torch.get_rng_state()))
            evaluate_das._close_mmap(dataset.x_mmap)
            evaluate_das._close_mmap(dataset.y_mmap)

    def test_full_sampling_training_resume_and_training_trajectory_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = _data(root)
            cfg = _tiny_config(epochs=3)
            cfg["validation"] = {"interval_epochs": 2}
            complete = _run(root, data, "complete", 6, cfg)
            resumed = _run(root, data, "resumed", 4, cfg)
            best_before = (resumed / "checkpoints/best.pt").read_bytes()
            _run(root, data, "resumed", 6, cfg, resume=True)
            train_only_cfg = copy.deepcopy(cfg)
            train_only_cfg.pop("validation")
            baseline = _run(root, data, "baseline", 6, train_only_cfg)
            a, b, c = [trainer.load_checkpoint(str(p / "checkpoints/last.pt")) for p in (complete, resumed, baseline)]
            for key in ("model", "optimizer", "rng_states", "global_step"):
                self.assert_nested_equal(a[key], b[key])
                self.assert_nested_equal(a[key], c[key])
            logs = [json.loads(line) for line in (resumed / "validation_log.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["epoch"] for r in logs], [1, 2])  # interval + mandatory final epoch
            best_row = min(logs, key=lambda r: r["metrics"][validation.SELECTION_METRIC])
            best = trainer.load_checkpoint(str(resumed / "checkpoints/best.pt"))
            self.assertEqual(best["global_step"], best_row["global_step"])
            self.assertEqual(b["validation_state"]["best"]["score"], best_row["metrics"][validation.SELECTION_METRIC])
            if best["global_step"] == 4:
                self.assertEqual(best_before, (resumed / "checkpoints/best.pt").read_bytes())
            model, diffusion, *_ = evaluate_das.load_trusted_model_and_diffusion(
                str(resumed / "checkpoints/best.pt"), None, torch.device("cpu"))
            with torch.inference_mode():
                _, pred = evaluate_das.run_single_sample_denoising(
                    model, diffusion, np.load(data / "val_x.npy")[0], torch.device("cpu"), "fp32", False, "best")
            self.assertEqual(tuple(pred.shape), (1, 1, 16, 32))
            self.assertTrue(torch.isfinite(pred).all())

    def test_best_ties_do_not_replace_and_interrupted_publication_repairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoints").mkdir()
            state = {"data_identity": {}, "best": None, "best_checkpoint_sha256": None, "last_result": None}
            def result(score):
                return {"metrics": {validation.SELECTION_METRIC: score}, "per_sample": [], "per_snr": []}
            for step, score in ((2, 0.3), (4, 0.4), (6, 0.3)):
                validation.update_selection(state, result(score), step // 2 - 1, step)
                (root / "checkpoints/last.pt").write_bytes(str(step).encode())
                validation.publish_selection(root, state, step)
                self.assertEqual((root / "checkpoints/best.pt").read_bytes(), b"2")
            validation.update_selection(state, result(0.2), 3, 8)
            (root / "checkpoints/last.pt").write_bytes(b"8")
            committed_state = copy.deepcopy(state)
            with patch.object(validation.shutil, "copyfile", side_effect=OSError("disk failure")):
                with self.assertRaisesRegex(OSError, "disk failure"):
                    validation.publish_selection(root, state, 8)
            self.assertEqual((root / "checkpoints/best.pt").read_bytes(), b"2")
            with (root / "validation_log.jsonl").open("ab") as handle:
                handle.write(b'{"partial"')
            validation.publish_selection(root, committed_state, 8)
            validation.publish_selection(root, committed_state, 8)
            self.assertEqual((root / "checkpoints/best.pt").read_bytes(), b"8")
            logs = [json.loads(line) for line in (root / "validation_log.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["global_step"] for r in logs], [2, 4, 6, 8])
            (root / "checkpoints/best.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "哈希"):
                validation.publish_selection(root, committed_state, 10)

    def test_final_publication_failure_can_resume_without_more_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = _data(root)
            cfg = _tiny_config(epochs=1)
            cfg["validation"] = {"interval_epochs": 20}
            with patch.object(validation.shutil, "copyfile", side_effect=OSError("disk failure")):
                with self.assertRaisesRegex(RuntimeError, "disk failure"):
                    _run(root, data, "run", 2, cfg)
            output = root / "run"
            before = trainer.load_checkpoint(str(output / "checkpoints/last.pt"))
            self.assertEqual(before["global_step"], before["total_steps"])
            self.assertFalse((output / "checkpoints/best.pt").exists())
            with patch.object(trainer, "run_validation", side_effect=AssertionError("must not rerun validation")):
                _run(root, data, "run", 2, cfg, resume=True)
            best = trainer.load_checkpoint(str(output / "checkpoints/best.pt"))
            for key in ("model", "optimizer", "rng_states", "global_step"):
                self.assert_nested_equal(before[key], best[key])
            status = json.loads((output / "smoke_result.json").read_text(encoding="utf-8"))
            self.assertEqual(status["status"], "completed")
            logs = (output / "validation_log.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(logs), 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_validation_preserves_cpu_and_device_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = _data(Path(tmp))
            dataset, _, entries = validation.prepare_validation(data, (16, 32))
            device = torch.device("cuda:0")
            model = torch.nn.Conv2d(1, 1, 1).to(device)
            before = (torch.get_rng_state(), torch.cuda.get_rng_state(device))
            for fail in (False, True):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "injected"):
                        validation.run_validation(model, _Diffusion(True), dataset, entries, device, 17)
                else:
                    result = validation.run_validation(model, _Diffusion(), dataset, entries, device, 17)
                    self.assertTrue(np.isfinite(result["metrics"][validation.SELECTION_METRIC]))
                self.assert_nested_equal(before, (torch.get_rng_state(), torch.cuda.get_rng_state(device)))
                self.assertTrue(model.training)
            evaluate_das._close_mmap(dataset.x_mmap)
            evaluate_das._close_mmap(dataset.y_mmap)

    def test_resume_rejects_changed_validation_data_protocol_and_missing_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = _data(root)
            cfg = _tiny_config(epochs=4)
            cfg["validation"] = {"interval_epochs": 2}
            output = _run(root, data, "run", 4, cfg)
            altered = copy.deepcopy(cfg)
            altered["validation"]["interval_epochs"] = 1
            with self.assertRaisesRegex(ValueError, "验证配置"):
                _run(root, data, "run", 6, altered, resume=True)
            y = np.load(data / "val_y.npy")
            y[0, 0, 0] += 0.1
            np.save(data / "val_y.npy", y)
            with self.assertRaisesRegex(ValueError, "验证集身份"):
                _run(root, data, "run", 6, cfg, resume=True)
            y[0, 0, 0] -= 0.1
            # Restore exact original bytes rather than invert a float32 operation.
            rng = np.random.default_rng(42)
            train_y = rng.normal(0, 0.2, (4, 16, 32)).astype(np.float32)
            rng.normal(0, 0.1, train_y.shape)
            np.save(data / "val_y.npy", rng.normal(0, 0.2, (3, 16, 32)).astype(np.float32))
            _run(root, data, "run", 6, cfg, resume=True)
            (output / "checkpoints/best.pt").unlink()
            with self.assertRaisesRegex(ValueError, "历史最佳模型"):
                _run(root, data, "run", 8, cfg, resume=True)

    def test_invalid_config_and_validation_targets_fail_before_updates(self):
        cfg = _tiny_config()
        for block in ({"interval_epochs": 0}, {"interval_epochs": True}, {"interval_epochs": 1, "extra": 1}, None):
            cfg["validation"] = block
            with self.assertRaises(ValueError):
                trainer.validate_and_resolve_config(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            data = _data(Path(tmp))
            values = np.load(data / "val_y.npy")
            values[0] = 0
            np.save(data / "val_y.npy", values)
            with self.assertRaisesRegex(ValueError, "能量为零"):
                validation.prepare_validation(data, (16, 32))
            values[0, 0, 0] = np.nan
            np.save(data / "val_y.npy", values)
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                validation.prepare_validation(data, (16, 32))

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo unavailable")
    def test_two_process_training_validation_and_collective_failure(self):
        try:
            dist.ProcessGroupGloo.create_device(hostname="127.0.0.1")
        except RuntimeError as exc:
            if "unsupported gloo device" in str(exc):
                self.skipTest(f"当前 PyTorch 构建无法创建 Gloo 设备: {exc}")
            raise
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = _data(root)
            output = root / "ddp"
            (output / "checkpoints").mkdir(parents=True)
            mp.spawn(_distributed_worker, args=(str(root / "store"), str(data), str(output)), nprocs=2, join=True)
            for rank in range(2):
                self.assertTrue(json.loads((output / f"rank_{rank}.json").read_text())["passed"])
            logs = [json.loads(s) for s in (output / "validation_log.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["metrics"]["num_samples"] for r in logs], [3, 3])


if __name__ == "__main__":
    unittest.main()
