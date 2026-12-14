"""Tests for scripts.inference.run_recovery_boundary covering V1, V3, and V4."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from scripts.inference.run_recovery_boundary import (
    format_alpha_folder,
    prepare_inputs,
    run_scheduler,
)
from scripts.preparation.prepare_control_inputs import digest


class TestRunRecoveryBoundary(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_root = Path(self.temp_dir.name).resolve()

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def _write_mock_eval_outputs(data_dir: Path, out_json_path: Path, pred_array: np.ndarray) -> None:
        """Write realistic evaluate_das artifacts matching the four-array contract."""
        out_folder = out_json_path.parent
        out_folder.mkdir(parents=True, exist_ok=True)
        inp = np.load(data_dir / "test_x.npy", allow_pickle=False)
        tar = np.load(data_dir / "test_y.npy", allow_pickle=False)
        abs_err = np.abs(pred_array.astype(np.float32) - tar.astype(np.float32))
        files = {
            "inputs_path": ("evaluation_results_inputs.npy", inp),
            "targets_path": ("evaluation_results_targets.npy", tar),
            "predictions_path": ("evaluation_results_predictions.npy", pred_array.astype(np.float32)),
            "absolute_errors_path": ("evaluation_results_absolute_errors.npy", abs_err),
        }
        record = {"status": "completed"}
        for key, (fname, arr) in files.items():
            np.save(out_folder / fname, arr)
            record[key] = fname
        out_json_path.write_text(json.dumps(record), encoding="utf-8")

    def _create_mini_dataset(self, shape=(2, 128, 4096)):
        data_dir = self.test_root / "dataset"
        data_dir.mkdir(parents=True, exist_ok=True)
        # Create float16 non-zero finite synthetic signals
        rng = np.random.default_rng(42)
        y = rng.standard_normal(shape).astype(np.float16)
        noise = 0.5 * rng.standard_normal(shape).astype(np.float16)
        x = (y + noise).astype(np.float16)

        np.save(data_dir / "test_x.npy", x)
        np.save(data_dir / "test_y.npy", y)
        return data_dir, x, y

    def test_v1_input_preparation_and_safety(self):
        """V1: Prepare inputs for 0.375 and 2.0; verify float32 formula, immutability, refusal to overwrite."""
        data_dir, x_orig, y_orig = self._create_mini_dataset(shape=(2, 128, 4096))
        src_hashes_before = {
            "test_x.npy": digest(data_dir / "test_x.npy"),
            "test_y.npy": digest(data_dir / "test_y.npy"),
        }

        config = {
            "experiment_id": "E001_TEST",
            "dataset": {
                "data_dir": str(data_dir.relative_to(self.test_root)),
                "test_x": str((data_dir / "test_x.npy").relative_to(self.test_root)),
                "test_y": str((data_dir / "test_y.npy").relative_to(self.test_root)),
                "num_samples": 2,
                "shape": [2, 128, 4096],
            },
            "queue": {
                "mandatory_alphas": [2.0, 0.375],
                "candidate_pool": [],
            },
        }
        cfg_path = self.test_root / "test_config.json"
        cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

        output_dir = self.test_root / "prepared_out"

        with patch("scripts.inference.run_recovery_boundary.ROOT", self.test_root):
            rec = prepare_inputs(cfg_path, output_dir)

        self.assertEqual(rec["status"], "completed")
        self.assertEqual(len(rec["cases"]), 2)

        # Verify source file hashes remain strictly untouched
        src_hashes_after = {
            "test_x.npy": digest(data_dir / "test_x.npy"),
            "test_y.npy": digest(data_dir / "test_y.npy"),
        }
        self.assertEqual(src_hashes_before, src_hashes_after)

        # Verify array content and formulas for both 2.0 and 0.375
        for alpha in (2.0, 0.375):
            folder_name = format_alpha_folder(alpha)
            c_dir = output_dir / folder_name
            self.assertTrue((c_dir / "test_x.npy").exists())
            self.assertTrue((c_dir / "test_y.npy").exists())

            tx = np.load(c_dir / "test_x.npy")
            ty = np.load(c_dir / "test_y.npy")

            self.assertEqual(tx.dtype, np.float32)
            self.assertEqual(ty.dtype, np.float32)
            self.assertEqual(tx.shape, (2, 128, 4096))
            self.assertEqual(ty.shape, (2, 128, 4096))

            for i in range(2):
                s_exp = y_orig[i].astype(np.float32)
                n_exp = x_orig[i].astype(np.float32) - s_exp
                np.testing.assert_array_equal(ty[i], s_exp)
                np.testing.assert_array_equal(tx[i], s_exp + np.float32(alpha) * n_exp)

        # Refusal to overwrite
        with patch("scripts.inference.run_recovery_boundary.ROOT", self.test_root):
            with self.assertRaises(FileExistsError):
                prepare_inputs(cfg_path, output_dir)

    def test_v3_scheduler_contract_order_and_budget(self):
        """V3: Verify module, cwd, JSON output path, mandatory order, and budget exhaustion with fake clock."""
        data_dir, x_orig, y_orig = self._create_mini_dataset(shape=(2, 128, 4096))
        ckpt_p = self.test_root / "checkpoint.pt"
        ckpt_p.write_bytes(b"dummy_checkpoint_data_v3")
        ckpt_h = digest(ckpt_p)

        hist_analysis_p = self.test_root / "hist_analysis.json"
        hist_analysis_p.write_text(json.dumps({"status": "completed", "conclusions_valid": True}), encoding="utf-8")

        hist_run_p = self.test_root / "hist_run.json"
        hist_run_p.write_text(json.dumps({
            "checkpoint_sha256": ckpt_h,
            "source_sha256": {
                "E:\\old_workspace\\dataset\\test_x.npy": digest(data_dir / "test_x.npy"),
                "E:\\old_workspace\\dataset\\test_y.npy": digest(data_dir / "test_y.npy"),
            },
        }), encoding="utf-8")

        config = {
            "experiment_id": "E001_TEST",
            "dataset": {
                "data_dir": str(data_dir.relative_to(self.test_root)),
                "num_samples": 2,
                "shape": [2, 128, 4096],
            },
            "checkpoint": {
                "path": str(ckpt_p.relative_to(self.test_root)),
                "sha256": ckpt_h,
            },
            "historical_results": {
                "run_json": str(hist_run_p.relative_to(self.test_root)),
                "analysis_json": str(hist_analysis_p.relative_to(self.test_root)),
                "conditions_csv": "none.csv",
                "historical_alphas": [0.0, 1.0],
            },
            "inference": {
                "module": "scripts.inference.evaluate_das",
                "device": "cuda",
                "precision": "bf16",
                "seed": 20261027,
            },
            "windows": {
                "full": {"start": 0, "end": 4096, "time_start_s": 0.0, "time_stop_s": 10.24},
                "tail": {"start": 2400, "end": 4096, "time_start_s": 6.0, "time_stop_s": 10.24},
                "last": {"start": 3584, "end": 4096, "time_start_s": 8.96, "time_stop_s": 10.24},
            },
            "queue": {
                "mandatory_alphas": [2.0, 0.625, 4.0, 0.375],
                "candidate_pool": [],
                "max_total_new_alphas": 8,
                "max_additional_alphas": 4,
            },
            "budget": {
                "total_budget_minutes": 240.0,
                "analysis_reserve_minutes": 45.0,
                "first_alpha_estimate_minutes": 22.0,
                "cycle_safety_multiplier": 1.25,
            },
        }
        cfg_p = self.test_root / "config.json"
        cfg_p.write_text(json.dumps(config, indent=2), encoding="utf-8")

        # Fake prepared directory with matching file hashes
        prep_dir = self.test_root / "prepared"
        prep_dir.mkdir(parents=True)
        cases = []
        for a in [2.0, 0.625, 4.0, 0.375]:
            folder = format_alpha_folder(a)
            cdir = prep_dir / folder
            cdir.mkdir()
            np.save(cdir / "test_x.npy", np.zeros((2, 128, 4096), dtype=np.float32))
            np.save(cdir / "test_y.npy", np.zeros((2, 128, 4096), dtype=np.float32))
            cases.append({
                "alpha": a,
                "folder": folder,
                "files": {
                    "test_x.npy": digest(cdir / "test_x.npy"),
                    "test_y.npy": digest(cdir / "test_y.npy"),
                },
            })

        prep_meta = {
            "status": "completed",
            "shape": [2, 128, 4096],
            "formula": "S=float32(Y); N=float32(X)-S; input=S+float32(alpha)*N; target=S",
            "source_sha256": {
                str(data_dir / "test_x.npy"): digest(data_dir / "test_x.npy"),
                str(data_dir / "test_y.npy"): digest(data_dir / "test_y.npy"),
            },
            "cases": cases,
            "ssim_data_range": 5.0,
        }
        (prep_dir / "preparation.json").write_text(json.dumps(prep_meta), encoding="utf-8")

        # Test Sub-scenario A: Full 4 alphas execution under ample budget
        out_dir = self.test_root / "run_out_a"
        executed_cmds = []

        def fake_subprocess_run(cmd, cwd, timeout, stdout, stderr, check):
            executed_cmds.append((cmd, cwd))
            # Verify --output receives a JSON file path, not a directory!
            out_arg = cmd[cmd.index("--output") + 1]
            self.assertTrue(out_arg.endswith("evaluation_results.json"), f"Expected JSON path, got {out_arg}")
            data_dir_arg = Path(cmd[cmd.index("--data-dir") + 1])
            self._write_mock_eval_outputs(
                data_dir_arg,
                Path(out_arg),
                np.ones((2, 128, 4096), dtype=np.float32),
            )
            return MagicMock(returncode=0)

        with patch("scripts.inference.run_recovery_boundary.ROOT", self.test_root), \
             patch("subprocess.run", side_effect=fake_subprocess_run), \
             patch("scripts.inference.run_recovery_boundary.run_analysis") as mock_analysis:

            res = run_scheduler(cfg_p, prep_dir, out_dir, budget_minutes=240.0)

        self.assertEqual(res["status"], "completed")
        self.assertIn(res["stop_reason"], ("completed", "no_candidates"))
        self.assertEqual(len(executed_cmds), 4)
        self.assertNotEqual(res["git_commit"], "unknown")
        self.assertIn("deadline_time", res)
        self.assertEqual(res["checkpoint_sha256"], ckpt_h)
        self.assertIn("analysis", res)
        self.assertEqual(res["analysis"]["status"], "completed")
        first_case = res["cases"][0]
        self.assertEqual(first_case["exit_code"], 0)
        self.assertEqual(first_case["command"], executed_cmds[0][0])
        for expected_file in (
            "evaluation_results_inputs.npy",
            "evaluation_results_targets.npy",
            "evaluation_results_predictions.npy",
            "evaluation_results_absolute_errors.npy",
            "evaluation_results.json",
            "metrics.csv",
        ):
            self.assertIn(expected_file, first_case["files"])

        # Check call sequence order matches mandatory queue [2.0, 0.625, 4.0, 0.375]
        expected_alphas = [2.0, 0.625, 4.0, 0.375]
        for idx, (cmd, cwd) in enumerate(executed_cmds):
            self.assertEqual(cwd, str(self.test_root))
            self.assertIn("-m", cmd)
            self.assertEqual(cmd[cmd.index("-m") + 1], "scripts.inference.evaluate_das")
            self.assertIn("--checkpoint", cmd)
            self.assertIn("--precision", cmd)
            self.assertEqual(cmd[cmd.index("--precision") + 1], "bf16")
            self.assertIn("--seed", cmd)
            self.assertEqual(cmd[cmd.index("--seed") + 1], "20261027")
            self.assertNotIn("--clip-denoised", cmd)
            exp_folder = format_alpha_folder(expected_alphas[idx])
            self.assertIn(exp_folder, cmd[cmd.index("--data-dir") + 1])
            self.assertIn(exp_folder, cmd[cmd.index("--output") + 1])

        mock_analysis.assert_called_once()

        # Test Sub-scenario B: Fake clock budget exhaustion
        # Total budget 240m, reserve 45m -> deadline is 195m (11700s).
        # We start at monotonic=0. After alpha 2.0 finishes, advance clock to 11000s (183.3m).
        # Next alpha estimate is >= 22m (1320s). 11000 + 1320 = 12320 > 11700 deadline.
        # It must exit with budget_exhausted after executing only 1 alpha!
        out_dir_b = self.test_root / "run_out_budget"
        fake_clock_time = 0.0

        def fake_monotonic():
            return fake_clock_time

        def fake_subprocess_run_b(cmd, cwd, timeout, stdout, stderr, check):
            nonlocal fake_clock_time
            out_arg = Path(cmd[cmd.index("--output") + 1])
            data_dir_arg = Path(cmd[cmd.index("--data-dir") + 1])
            self._write_mock_eval_outputs(
                data_dir_arg,
                out_arg,
                np.ones((2, 128, 4096), dtype=np.float32),
            )
            # Advance clock near deadline so next alpha cannot fit in budget!
            fake_clock_time += 11500.0
            return MagicMock(returncode=0)

        with patch("scripts.inference.run_recovery_boundary.ROOT", self.test_root), \
             patch("time.monotonic", side_effect=fake_monotonic), \
             patch("subprocess.run", side_effect=fake_subprocess_run_b), \
             patch("scripts.inference.run_recovery_boundary.run_analysis"):

            res_b = run_scheduler(cfg_p, prep_dir, out_dir_b, budget_minutes=240.0)

        self.assertEqual(res_b["status"], "completed")
        self.assertEqual(res_b["stop_reason"], "budget_exhausted")
        self.assertEqual(len(res_b["completed_alphas"]), 1)
        self.assertEqual(res_b["completed_alphas"][0], 2.0)
        self.assertIn(0.625, res_b["unexecuted_alphas"])

        # Test Sub-scenario C: Different source dataset re-prepared (matches prep, mismatches historical run.json)
        bad_hist_run_p = self.test_root / "bad_hist_run.json"
        bad_hist_run_p.write_text(json.dumps({
            "checkpoint_sha256": ckpt_h,
            "source_sha256": {
                "E:\\old_workspace\\dataset\\test_x.npy": "0" * 64,
                "E:\\old_workspace\\dataset\\test_y.npy": digest(data_dir / "test_y.npy"),
            },
        }), encoding="utf-8")
        bad_config = json.loads(cfg_p.read_text(encoding="utf-8"))
        bad_config["historical_results"]["run_json"] = str(bad_hist_run_p.relative_to(self.test_root))
        bad_cfg_p = self.test_root / "bad_config.json"
        bad_cfg_p.write_text(json.dumps(bad_config), encoding="utf-8")

        with patch("scripts.inference.run_recovery_boundary.ROOT", self.test_root), \
             patch("subprocess.run") as mock_sub_blocked:
            with self.assertRaisesRegex(ValueError, "historical run.json"):
                run_scheduler(bad_cfg_p, prep_dir, self.test_root / "run_out_blocked")
            mock_sub_blocked.assert_not_called()

    def test_v4_timeout_and_error_handling(self):
        """V4: Simulate both subprocess timeout and CalledProcessError; verify stopping at fault alpha, recording state."""
        data_dir, x_orig, y_orig = self._create_mini_dataset(shape=(1, 128, 4096))
        ckpt_p = self.test_root / "checkpoint.pt"
        ckpt_p.write_bytes(b"dummy_checkpoint_v4")
        ckpt_h = digest(ckpt_p)

        hist_analysis_p = self.test_root / "hist_analysis.json"
        hist_analysis_p.write_text(json.dumps({"status": "completed", "conclusions_valid": True}), encoding="utf-8")

        hist_run_p = self.test_root / "hist_run_v4.json"
        hist_run_p.write_text(json.dumps({
            "checkpoint_sha256": ckpt_h,
            "source_sha256": {
                "E:\\old_workspace\\dataset\\test_x.npy": digest(data_dir / "test_x.npy"),
                "E:\\old_workspace\\dataset\\test_y.npy": digest(data_dir / "test_y.npy"),
            },
        }), encoding="utf-8")

        config = {
            "experiment_id": "E001_TEST",
            "dataset": {
                "data_dir": str(data_dir.relative_to(self.test_root)),
                "num_samples": 1,
                "shape": [1, 128, 4096],
            },
            "checkpoint": {
                "path": str(ckpt_p.relative_to(self.test_root)),
                "sha256": ckpt_h,
            },
            "historical_results": {
                "run_json": str(hist_run_p.relative_to(self.test_root)),
                "analysis_json": str(hist_analysis_p.relative_to(self.test_root)),
                "conditions_csv": "none.csv",
                "historical_alphas": [0.0, 1.0],
            },
            "windows": {
                "full": {"start": 0, "end": 4096, "time_start_s": 0.0, "time_stop_s": 10.24},
                "tail": {"start": 2400, "end": 4096, "time_start_s": 6.0, "time_stop_s": 10.24},
                "last": {"start": 3584, "end": 4096, "time_start_s": 8.96, "time_stop_s": 10.24},
            },
            "queue": {
                "mandatory_alphas": [2.0, 0.625, 4.0],
                "candidate_pool": [],
            },
            "budget": {"total_budget_minutes": 240.0, "analysis_reserve_minutes": 45.0},
        }
        cfg_p = self.test_root / "config.json"
        cfg_p.write_text(json.dumps(config), encoding="utf-8")

        prep_dir = self.test_root / "prep"
        prep_dir.mkdir()
        cases = []
        for a in [2.0, 0.625, 4.0]:
            f = format_alpha_folder(a)
            cdir = prep_dir / f
            cdir.mkdir()
            np.save(cdir / "test_x.npy", np.zeros((1, 128, 4096), dtype=np.float32))
            np.save(cdir / "test_y.npy", np.zeros((1, 128, 4096), dtype=np.float32))
            cases.append({
                "alpha": a,
                "folder": f,
                "files": {
                    "test_x.npy": digest(cdir / "test_x.npy"),
                    "test_y.npy": digest(cdir / "test_y.npy"),
                },
            })
        prep_meta = {
            "status": "completed",
            "shape": [1, 128, 4096],
            "formula": "S=float32(Y); N=float32(X)-S; input=S+float32(alpha)*N; target=S",
            "source_sha256": {
                str(data_dir / "test_x.npy"): digest(data_dir / "test_x.npy"),
                str(data_dir / "test_y.npy"): digest(data_dir / "test_y.npy"),
            },
            "cases": cases,
            "ssim_data_range": 5.0,
        }
        (prep_dir / "preparation.json").write_text(json.dumps(prep_meta), encoding="utf-8")

        # Sub-scenario 1: Timeout on second alpha (0.625)
        out_dir_timeout = self.test_root / "out_timeout"
        call_count_1 = 0

        def timeout_subprocess_run(cmd, cwd, timeout, stdout, stderr, check):
            nonlocal call_count_1
            call_count_1 += 1
            out_arg = Path(cmd[cmd.index("--output") + 1])
            data_dir_arg = Path(cmd[cmd.index("--data-dir") + 1])
            if call_count_1 == 1:
                self._write_mock_eval_outputs(
                    data_dir_arg,
                    out_arg,
                    np.zeros((1, 128, 4096), dtype=np.float32),
                )
                return MagicMock(returncode=0)
            else:
                raise subprocess.TimeoutExpired(cmd, timeout)

        with patch("scripts.inference.run_recovery_boundary.ROOT", self.test_root), \
             patch("subprocess.run", side_effect=timeout_subprocess_run), \
             patch("scripts.inference.run_recovery_boundary.run_analysis"):

            res_timeout = run_scheduler(cfg_p, prep_dir, out_dir_timeout)

        self.assertEqual(res_timeout["status"], "failed")
        self.assertEqual(res_timeout["stop_reason"], "timed_out")
        self.assertEqual(len(res_timeout["completed_alphas"]), 1)
        self.assertEqual(res_timeout["completed_alphas"][0], 2.0)
        self.assertEqual(len(res_timeout["cases"]), 2)
        self.assertEqual(res_timeout["cases"][1]["status"], "timed_out")
        self.assertIn(4.0, res_timeout["unexecuted_alphas"])

        # Sub-scenario 2: CalledProcessError (non-zero exit code) on second alpha (0.625)
        out_dir_error = self.test_root / "out_error"
        call_count_2 = 0

        def error_subprocess_run(cmd, cwd, timeout, stdout, stderr, check):
            nonlocal call_count_2
            call_count_2 += 1
            out_arg = Path(cmd[cmd.index("--output") + 1])
            data_dir_arg = Path(cmd[cmd.index("--data-dir") + 1])
            if call_count_2 == 1:
                self._write_mock_eval_outputs(
                    data_dir_arg,
                    out_arg,
                    np.zeros((1, 128, 4096), dtype=np.float32),
                )
                return MagicMock(returncode=0)
            else:
                raise subprocess.CalledProcessError(returncode=2, cmd=cmd)

        with patch("scripts.inference.run_recovery_boundary.ROOT", self.test_root), \
             patch("subprocess.run", side_effect=error_subprocess_run), \
             patch("scripts.inference.run_recovery_boundary.run_analysis"):

            res_error = run_scheduler(cfg_p, prep_dir, out_dir_error)

        self.assertEqual(res_error["status"], "failed")
        self.assertEqual(res_error["stop_reason"], "subprocess_error")
        self.assertEqual(len(res_error["completed_alphas"]), 1)
        self.assertEqual(res_error["completed_alphas"][0], 2.0)
        self.assertEqual(len(res_error["cases"]), 2)
        self.assertEqual(res_error["cases"][1]["status"], "failed")
        self.assertIn("code 2", res_error["cases"][1]["error"])
        self.assertIn(4.0, res_error["unexecuted_alphas"])


if __name__ == "__main__":
    unittest.main()
