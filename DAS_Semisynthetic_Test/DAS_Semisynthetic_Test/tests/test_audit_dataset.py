"""Unit Regression Tests for Dataset Audit Logic (Task Specification Section 5.5).

Verifies failure paths, boundaries, metadata validations, and element counts
using isolated, small synthetic test fixtures in temporary directories.
Does not touch or modify the formal dataset.
"""

import csv
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Add scripts directory to path to import auditor
CURRENT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = CURRENT_DIR.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from audit_dataset import DatasetAuditor


class TestDatasetAuditorRegression(unittest.TestCase):
    """Test suite covering the 8 failure and boundary scenarios in Section 5.5."""

    def setUp(self):
        import gc
        gc.collect()
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.temp_dir.name)
        self.data_dir = self.root / "dataset"
        self.examples_dir = self.root / "examples"
        self.output_dir = self.root / "output"

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.examples_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Baseline small grid parameters
        self.channels = 8
        self.time_points = 32
        self.grid = [self.channels, self.time_points]
        self.counts = {"train": 4, "val": 2, "test": 2}

    def tearDown(self):
        import gc
        gc.collect()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def _create_minimal_valid_dataset(
        self,
        grid=None,
        counts=None,
        inject_nan_formal=False,
        inject_inf_formal=False,
        inject_nan_npz=False,
        mix_tolerance_error=False,
        shape_mismatch_formal=False,
        ndim_error_formal=False,
        grid_mismatch_formal=False,
        npz_shape_mismatch=False,
        manifest_cut_overlap=False,
        manifest_holdout_leak=False,
        manifest_invalid_norm=False,
        manifest_invalid_phase=False,
        manifest_missing_row=False,
        manifest_invalid_ps=False,
        manifest_missing_column=None,
        manifest_bad_snr=False,
        inject_nan_extra_npz_member=False,
        missing_mandatory_file=None,
        missing_npz_member=None,
        truncate_npy=False,
        corrupt_npz=False,
    ):
        """Helper to dynamically generate small mock packages with targeted defects."""
        grid = grid or self.grid
        counts = counts or self.counts

        # 1. config.json
        config_data = {
            "counts": counts,
            "shape": grid,
            "target_snrs_db": [-3.0, 0.0, 3.0, 6.0, 10.0, 15.0],
            "holdout_cut_ids": [901, 902],
            "noise_cut_ids_by_split": {
                "train": [101, 102],
                "val": [201],
                "test": [301],
            },
            "seed": 20261025,
        }
        with (self.data_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=2)

        # 2. manifest.csv
        manifest_rows = []
        glob_idx = 0
        splits = ["train", "val", "test"]
        for sp in splits:
            cnt = counts[sp]
            for loc in range(cnt):
                if manifest_missing_row and sp == "test" and loc == cnt - 1:
                    continue  # drop last row to test missing mapping

                pm = "single" if loc % 2 == 0 else "P-S"
                if manifest_invalid_phase and glob_idx == 0:
                    pm = "INVALID_PHASE"

                norm = 150.0
                if manifest_invalid_norm and glob_idx == 1:
                    norm = -10.0  # negative normalization

                ps_inv = ""
                if pm == "P-S":
                    ps_inv = "2.5" if not manifest_invalid_ps else "-1.5"
                elif manifest_invalid_ps and glob_idx == 2:
                    ps_inv = "1.2"  # single with non-empty p_s

                cuts = "101;102" if sp == "train" else ("201" if sp == "val" else "301")
                if manifest_cut_overlap and sp == "val":
                    cuts = "101;201"  # overlap with train
                if manifest_holdout_leak and sp == "test":
                    cuts = "901;301"  # uses holdout

                row_dict = {
                    "split": sp,
                    "local_index": str(loc),
                    "global_index": str(glob_idx),
                    "target_snr_db": "3.0" if not (manifest_bad_snr and glob_idx == 0) else "bad_snr",
                    "measured_snr_db": "2.99999",
                    "phase_mode": pm,
                    "p_s_interval_s": ps_inv,
                    "moveout_s_per_channel": "+0.003500" if pm != "P-S" else "-0.003500;+0.004500",
                    "frequency_hz": "10.5" if pm != "P-S" else "10.5;12.0",
                    "normalization": str(norm),
                    "noise_cut_ids": cuts,
                    "noise_seam_samples": "10;20",
                    "noise_boundary_difference_percentile": "0.85",
                    "noise_adjacent_corr_increase": "0.02",
                }
                if manifest_missing_column:
                    row_dict.pop(manifest_missing_column, None)
                manifest_rows.append(row_dict)
                glob_idx += 1

        with (self.data_dir / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)

        # 3. Formal NPY arrays
        for sp in splits:
            cnt = counts[sp]
            sh = (cnt, grid[0], grid[1])
            x_arr = np.ones(sh, dtype=np.float16) * 0.1
            y_arr = np.ones(sh, dtype=np.float16) * 0.05

            if shape_mismatch_formal and sp == "val":
                y_arr = np.ones((cnt, grid[0], grid[1] // 2), dtype=np.float16)
            if ndim_error_formal and sp == "test":
                x_arr = np.ones((cnt, grid[0]), dtype=np.float16)
            if grid_mismatch_formal and sp == "train":
                x_arr = np.ones((cnt, grid[0] + 2, grid[1]), dtype=np.float16)
                y_arr = np.ones((cnt, grid[0] + 2, grid[1]), dtype=np.float16)

            if inject_nan_formal and sp == "train":
                x_arr[0, 0, 0] = np.nan
            if inject_inf_formal and sp == "val":
                y_arr[0, 0, 1] = np.inf

            x_path = self.data_dir / f"{sp}_x.npy"
            y_path = self.data_dir / f"{sp}_y.npy"
            np.save(x_path, x_arr)
            np.save(y_path, y_arr)

            if truncate_npy and sp == "train":
                # Truncate train_x.npy
                with x_path.open("r+b") as f:
                    f.truncate(x_path.stat().st_size - 10)

        # 4. Examples NPZ
        for i in range(1, 3):
            sh = (grid[0], grid[1])
            y_ex = np.full(sh, 0.5, dtype=np.float32)
            n_ex = np.full(sh, 0.2, dtype=np.float32)
            x_ex = y_ex + n_ex

            if npz_shape_mismatch and i == 1:
                n_ex = np.full((grid[0], grid[1] // 2), 0.2, dtype=np.float32)
            if inject_nan_npz and i == 2:
                x_ex[0, 0] = np.nan
            if mix_tolerance_error and i == 1:
                x_ex[0, 0] += 0.5  # Large error > 1e-6

            meta_ex = json.dumps({"target_snr_db": 3.0, "achieved_snr_db": 3.0, "phase_mode": "single"})
            npz_dict = {"x": x_ex, "y": y_ex, "n": n_ex, "fs_hz": np.float64(400.0), "metadata_json": meta_ex}

            if inject_nan_extra_npz_member and i == 1:
                npz_dict["extra_z"] = np.full(sh, np.nan, dtype=np.float32)

            if missing_npz_member:
                npz_dict.pop(missing_npz_member, None)

            npz_path = self.examples_dir / f"sample_{i:02d}_arrays.npz"
            np.savez(npz_path, **npz_dict)

            if corrupt_npz and i == 1:
                with npz_path.open("r+b") as f:
                    f.seek(50)
                    f.write(b"CORRUPTED_BYTES_HERE")

        # 5. Handle missing file simulation
        if missing_mandatory_file:
            target = self.data_dir / missing_mandatory_file
            if target.exists():
                target.unlink()

    # -------------------------------------------------------------------------
    # Case 1: Minimal valid dataset
    # -------------------------------------------------------------------------
    def test_case1_valid_dataset(self):
        """Case 1: Normal small valid dataset parses accurately with true element counts."""
        self._create_minimal_valid_dataset()
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 0)
        self.assertEqual(len(auditor.hard_errors), 0)
        self.assertEqual(auditor.total_scanned_formal_samples, 8)
        # 8 pairs * 2 arrays * (8 * 32 = 256) = 4,096 formal elements
        # 2 examples * 3 arrays * 256 = 1,536 example elements
        # Total scanned elements = 4,096 + 1,536 = 5,632 elements (NOT 128*4096 hardcoded!)
        self.assertEqual(auditor.total_scanned_elements, 5632)

    # -------------------------------------------------------------------------
    # Case 2: Missing mandatory directory or files
    # -------------------------------------------------------------------------
    def test_case2_missing_mandatory_file(self):
        """Case 2: Missing mandatory file or NPZ member flags error without crash."""
        self._create_minimal_valid_dataset(missing_mandatory_file="train_y.npy")
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        self.assertTrue(any("train_y.npy" in err for err in auditor.hard_errors))

    def test_case2_missing_examples_dir(self):
        """Case 2b: Missing examples directory reports error and fails."""
        self._create_minimal_valid_dataset()
        shutil.rmtree(self.examples_dir)
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        self.assertTrue(any("examples directory missing" in err.lower() for err in auditor.hard_errors))

    # -------------------------------------------------------------------------
    # Case 3: Truncated file or corrupted archive
    # -------------------------------------------------------------------------
    def test_case3_truncated_npy(self):
        """Case 3: Truncated NPY header/payload mismatch detected and reported."""
        self._create_minimal_valid_dataset(truncate_npy=True)
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        self.assertTrue(any("Length mismatch" in err for err in auditor.hard_errors))
        self.assertTrue(any(rec.read_status == "ERROR_HEADER_MISMATCH" for rec in auditor.file_records))

    def test_case3_corrupted_npz(self):
        """Case 3b: Corrupted NPZ CRC failure detected."""
        self._create_minimal_valid_dataset(corrupt_npz=True)
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        self.assertTrue(any("CRC failure" in err or "ERROR_ZIP" in err for err in auditor.hard_errors))

    # -------------------------------------------------------------------------
    # Case 4: Shape, ndim, and grid mismatches
    # -------------------------------------------------------------------------
    def test_case4_shape_and_ndim_errors(self):
        """Case 4: x/y shape mismatch, ndim error, and config grid mismatch detected."""
        self._create_minimal_valid_dataset(shape_mismatch_formal=True, ndim_error_formal=True, grid_mismatch_formal=True)
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        self.assertTrue(any("shape mismatch" in err.lower() for err in auditor.hard_errors))
        self.assertTrue(any("ndim mismatch" in err.lower() for err in auditor.hard_errors))
        self.assertTrue(any("grid shape" in err.lower() for err in auditor.hard_errors))

    # -------------------------------------------------------------------------
    # Case 5: Manifest metadata validity and mapping errors
    # -------------------------------------------------------------------------
    def test_case5_metadata_validity(self):
        """Case 5: Invalid normalization, phase, p_s_interval, and unmapped samples detected."""
        self._create_minimal_valid_dataset(
            manifest_invalid_norm=True,
            manifest_invalid_phase=True,
            manifest_invalid_ps=True,
            manifest_missing_row=True,
        )
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        self.assertTrue(any("normalization" in err.lower() for err in auditor.hard_errors))
        self.assertTrue(any("phase_mode" in err.lower() for err in auditor.hard_errors))
        self.assertTrue(any("p_s_interval_s" in err.lower() for err in auditor.hard_errors))
        self.assertTrue(any("missing from manifest.csv" in err.lower() for err in auditor.hard_errors))

    # -------------------------------------------------------------------------
    # Case 6: Non-finite values (NaN / Inf) in formal NPY and NPZ
    # -------------------------------------------------------------------------
    def test_case6_non_finite_values(self):
        """Case 6: Formal NPY and NPZ containing NaN / Inf accurately counted and flagged."""
        self._create_minimal_valid_dataset(inject_nan_formal=True, inject_inf_formal=True, inject_nan_npz=True)
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        self.assertGreater(auditor.formal_nan_count, 0)
        self.assertGreater(auditor.formal_posinf_count, 0)
        self.assertGreater(auditor.npz_nan_count, 0)

    # -------------------------------------------------------------------------
    # Case 7a: NPZ shape mismatch
    # -------------------------------------------------------------------------
    def test_case7a_npz_shape_mismatch(self):
        """Case 7a: NPZ shape mismatch between x, y, and n detected."""
        self._create_minimal_valid_dataset(npz_shape_mismatch=True, mix_tolerance_error=False)
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        self.assertTrue(any("shape mismatch" in err.lower() for err in auditor.hard_errors))

    # -------------------------------------------------------------------------
    # Case 7b: NPZ mixture tolerance violation (independent of shape)
    # -------------------------------------------------------------------------
    def test_case7b_npz_mixture_tolerance(self):
        """Case 7b: NPZ mixture difference exceeding tolerance detected with matching shapes."""
        self._create_minimal_valid_dataset(npz_shape_mismatch=False, mix_tolerance_error=True)
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        self.assertTrue(any("tolerance" in err.lower() for err in auditor.hard_errors))
        self.assertFalse(any("shape mismatch" in err.lower() for err in auditor.hard_errors))

    # -------------------------------------------------------------------------
    # Case 8: Split mutual exclusivity & holdout cut collisions
    # -------------------------------------------------------------------------
    def test_case8_split_overlap_and_holdout_leakage(self):
        """Case 8: Split overlap and holdout cut collisions detected."""
        self._create_minimal_valid_dataset(manifest_cut_overlap=True, manifest_holdout_leak=True)
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        self.assertTrue(any("Split overlap detected" in err for err in auditor.hard_errors))
        self.assertTrue(any("Holdout leakage detected" in err for err in auditor.hard_errors))

    # -------------------------------------------------------------------------
    # Case 9: Missing required manifest column without KeyError crash
    # -------------------------------------------------------------------------
    def test_case9_missing_manifest_column(self):
        """Case 9: Missing frequency_hz column recorded as hard error without KeyError crash."""
        self._create_minimal_valid_dataset(manifest_missing_column="frequency_hz")
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        self.assertTrue(any("missing required column" in err.lower() and "frequency_hz" in err for err in auditor.hard_errors))

    # -------------------------------------------------------------------------
    # Case 10: Non-numeric bad SNR does not crash downstream plotting
    # -------------------------------------------------------------------------
    def test_case10_bad_snr_metadata(self):
        """Case 10: 'bad_snr' in target_snr_db is recorded as error and does not abort plotting/delivery."""
        self._create_minimal_valid_dataset(manifest_bad_snr=True)
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        self.assertTrue(any("target_snr_db non-finite/invalid 'bad_snr'" in err for err in auditor.hard_errors))
        # Ensure report.md was successfully written despite invalid metadata
        self.assertTrue((self.output_dir / "report.md").is_file())

    # -------------------------------------------------------------------------
    # Case 11: Single array scanning when partner array is missing
    # -------------------------------------------------------------------------
    def test_case11_single_array_scanning_when_partner_missing(self):
        """Case 11: When train_y.npy is missing, train_x.npy is still scanned and its NaN is detected."""
        self._create_minimal_valid_dataset(inject_nan_formal=True, missing_mandatory_file="train_y.npy")
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        # Verify train_y.npy missing error is recorded
        self.assertTrue(any("train_y.npy" in err for err in auditor.hard_errors))
        # Verify train_x.npy was still scanned and NaN was caught
        self.assertGreater(auditor.formal_nan_count, 0)
        self.assertTrue(any("train x sample [0] contains nan" in err.lower() for err in auditor.hard_errors))

    # -------------------------------------------------------------------------
    # Case 12: NPZ extra numerical member containing NaN is scanned and flagged
    # -------------------------------------------------------------------------
    def test_case12_npz_extra_numerical_member_nan(self):
        """Case 12: Extra numerical member added to NPZ is scanned and its NaN is detected."""
        self._create_minimal_valid_dataset(inject_nan_extra_npz_member=True)
        auditor = DatasetAuditor(self.root, self.data_dir, self.examples_dir, self.output_dir)
        code = auditor.run_full_audit()

        self.assertEqual(code, 1)
        self.assertGreater(auditor.npz_nan_count, 0)
        self.assertTrue(any("extra_z" in err and "nan" in err.lower() for err in auditor.hard_errors))


if __name__ == "__main__":
    unittest.main()
