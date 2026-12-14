"""Tests for scripts.analysis.analyze_recovery_boundary covering V2 and V5."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.analysis.analyze_recovery_boundary import (
    compute_crossing_intervals,
    compute_summary_table,
    compute_window_metrics_for_arrays,
    evaluate_candidate_alphas,
    load_metrics_csv,
    merge_metrics,
    render_figures,
    run_analysis,
    save_metrics_csv,
)
from scripts.preparation.prepare_control_inputs import digest


class TestAnalyzeRecoveryBoundary(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_root = Path(self.temp_dir.name).resolve()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_v2_candidate_scoring_tiebreaking_and_probe_trigger(self):
        """V2: Check candidate score calculation, tie-breaking, alpha=8 probe, and exclusion of baseline/fallback."""
        candidate_pool = [1.5, 3.0, 6.0, 8.0]
        candidate_intervals = {
            "1.5": [1.0, 2.0],
            "3.0": [2.0, 4.0],
            "6.0": [4.0, 8.0],
        }
        tested_alphas = [0.0, 0.5, 1.0, 2.0, 4.0]

        # Construct rows manually for 4 samples across full and tail
        rows = []
        # Sample 0: Normal crossing in [1.0, 2.0] on full (alpha=0: 0.1, alpha=1: 0.6, alpha=2: 1.2, alpha=4: 1.5)
        for a, l2 in [(0.0, 0.1), (0.5, 0.3), (1.0, 0.6), (2.0, 1.2), (4.0, 1.5)]:
            rows.append({
                "alpha": a, "region": "full", "sample_index": 0,
                "relative_l2": l2, "relative_l2_ge1": 1 if l2 >= 1.0 else 0,
            })
            rows.append({
                "alpha": a, "region": "tail", "sample_index": 0,
                "relative_l2": l2, "relative_l2_ge1": 1 if l2 >= 1.0 else 0,
            })

        # Sample 1: Baseline distortion on tail (alpha=0: 1.1 >= 1.0) -> must be excluded from scoring!
        for a, l2 in [(0.0, 1.1), (0.5, 1.2), (1.0, 0.8), (2.0, 1.3), (4.0, 1.6)]:
            rows.append({
                "alpha": a, "region": "tail", "sample_index": 1,
                "relative_l2": l2, "relative_l2_ge1": 1 if l2 >= 1.0 else 0,
            })

        # Sample 2: Non-monotonic fallback on full (alpha=0: 0.2, alpha=1: 1.1, alpha=2: 0.8) -> must be excluded!
        for a, l2 in [(0.0, 0.2), (0.5, 0.4), (1.0, 1.1), (2.0, 0.8), (4.0, 1.4)]:
            rows.append({
                "alpha": a, "region": "full", "sample_index": 2,
                "relative_l2": l2, "relative_l2_ge1": 1 if l2 >= 1.0 else 0,
            })

        # Sample 3: Normal crossing in [2.0, 4.0] on tail (alpha=0: 0.1, alpha=2: 0.5, alpha=4: 1.2)
        for a, l2 in [(0.0, 0.1), (0.5, 0.2), (1.0, 0.3), (2.0, 0.5), (4.0, 1.2)]:
            rows.append({
                "alpha": a, "region": "tail", "sample_index": 3,
                "relative_l2": l2, "relative_l2_ge1": 1 if l2 >= 1.0 else 0,
            })

        chosen, reason, scores = evaluate_candidate_alphas(
            merged_rows=rows,
            candidate_pool=candidate_pool,
            candidate_intervals=candidate_intervals,
            tested_alphas=tested_alphas,
        )

        # Sample 0 crossed in [1.0, 2.0] on full and tail -> score for 1.5 is 2
        # Sample 3 crossed in [2.0, 4.0] on tail -> score for 3.0 is 1
        # 6.0 cannot be tested because 8.0 is not in tested_alphas -> score 0
        self.assertEqual(scores[1.5], 2)
        self.assertEqual(scores[3.0], 1)
        self.assertEqual(chosen, 1.5)
        self.assertIn("score_2", reason)

        # Now test tie-breaking: modify Sample 0 so score for 1.5 is 1, matching 3.0's score of 1
        rows_tie = [r for r in rows if not (r["sample_index"] == 0 and r["region"] == "tail")]
        chosen_tie, reason_tie, scores_tie = evaluate_candidate_alphas(
            merged_rows=rows_tie,
            candidate_pool=candidate_pool,
            candidate_intervals=candidate_intervals,
            tested_alphas=tested_alphas,
        )
        self.assertEqual(scores_tie[1.5], 1)
        self.assertEqual(scores_tie[3.0], 1)
        # Tie-break: smaller alpha preferred (1.5 < 3.0)
        self.assertEqual(chosen_tie, 1.5)

        # Test upward probe 8.0:
        # If no positive scores exist, but alpha=4 has uncrossed sample (e.g. Sample 4 uncrossed at alpha=4)
        rows_uncrossed = []
        for a in [0.0, 1.0, 2.0, 4.0]:
            rows_uncrossed.append({
                "alpha": a, "region": "full", "sample_index": 4,
                "relative_l2": 0.2, "relative_l2_ge1": 0,
            })
        chosen_probe, reason_probe, _ = evaluate_candidate_alphas(
            merged_rows=rows_uncrossed,
            candidate_pool=candidate_pool,
            candidate_intervals=candidate_intervals,
            tested_alphas=[0.0, 1.0, 2.0, 4.0],
        )
        self.assertEqual(chosen_probe, 8.0)
        self.assertIn("upward_probe_8", reason_probe)

    def test_v5_metrics_merge_intervals_and_artifacts_closure(self):
        """V5: End-to-end test on small known waveforms: metric slices, merge, summary, crossing intervals, figures."""
        # 1. Test window metric computation
        num_samples = 2
        shape = (num_samples, 128, 4096)
        rng = np.random.default_rng(123)
        targets = rng.standard_normal(shape).astype(np.float32)
        # Predictions with exact 0.5 amplitude -> relative_l2 = 0.5, gain = 0.5, cc = 1.0
        predictions = 0.5 * targets
        inputs = targets + 0.1 * rng.standard_normal(shape).astype(np.float32)

        windows = {
            "full": {"start": 0, "end": 4096, "time_start_s": 0.0, "time_stop_s": 10.24},
            "tail": {"start": 2400, "end": 4096, "time_start_s": 6.0, "time_stop_s": 10.24},
            "last": {"start": 3584, "end": 4096, "time_start_s": 8.96, "time_stop_s": 10.24},
        }

        rows = compute_window_metrics_for_arrays(
            inputs=inputs, targets=targets, predictions=predictions,
            windows=windows, alpha=2.0
        )
        self.assertEqual(len(rows), 2 * 3)  # 2 samples * 3 windows
        for r in rows:
            self.assertAlmostEqual(r["relative_l2"], 0.5, places=4)
            self.assertAlmostEqual(r["projection_gain"], 0.5, places=4)
            self.assertAlmostEqual(r["zero_lag_cc_mean_trace"], 1.0, places=4)
            self.assertEqual(r["relative_l2_ge1"], 0)

        # 2. Test saving and reloading metrics.csv
        csv_path = self.test_root / "metrics.csv"
        save_metrics_csv(csv_path, rows)
        self.assertTrue(csv_path.exists())
        loaded_rows = load_metrics_csv(csv_path)
        self.assertEqual(len(loaded_rows), len(rows))

        # 3. Test merging and summary computation (complete 2 samples x 3 windows for alpha=0.0)
        dummy_hist = []
        for s_idx, (cc_v, gain_v, l2_v, ge1_v) in enumerate([
            (0.99, 1.0, 0.1, 0),
            (0.8, 0.9, 1.1, 1),  # baseline distortion
        ]):
            for reg_name, w_def in windows.items():
                dummy_hist.append({
                    "alpha": 0.0, "region": reg_name, "sample_index": s_idx,
                    "time_start_s": w_def["time_start_s"], "time_stop_s": w_def["time_stop_s"],
                    "input_snr_db": "+inf", "input_noise_rms": 0.0, "truth_rms": 0.1,
                    "zero_lag_cc_mean_trace": cc_v, "projection_gain": gain_v, "relative_l2": l2_v,
                    "relative_l2_ge1": ge1_v, "cc_valid_traces": 128,
                })
        merged = merge_metrics(dummy_hist, rows)
        summary = compute_summary_table(merged)
        self.assertTrue(len(summary) > 0)

        intervals = compute_crossing_intervals(merged)
        self.assertTrue(len(intervals) > 0)
        # Sample 1 on full should have baseline_distortion
        s1_full = next((it for it in intervals if it["sample_index"] == 1 and it["region"] == "full"), None)
        self.assertIsNotNone(s1_full)
        self.assertEqual(s1_full["status"], "baseline_distortion")

        # 4. Test render figures
        fig_paths = render_figures(summary, merged, self.test_root / "figs")
        self.assertEqual(len(fig_paths), 2)
        for p in fig_paths:
            self.assertTrue(p.exists())
            self.assertGreater(p.stat().st_size, 0)

        # 5. Full run_analysis CLI integration test
        sim_results_dir = self.test_root / "sim_results"
        sim_results_dir.mkdir(parents=True)
        alpha_folder = sim_results_dir / "alpha_2"
        alpha_folder.mkdir()
        save_metrics_csv(alpha_folder / "metrics.csv", rows)

        dummy_hist_analysis = self.test_root / "dummy_hist_analysis.json"
        dummy_hist_analysis.write_text(
            json.dumps({"status": "completed", "conclusions_valid": True}), encoding="utf-8"
        )
        test_config = {
            "dataset": {"num_samples": 2},
            "windows": windows,
            "historical_results": {
                "historical_alphas": [0.0],
                "conditions_csv": str(self.test_root / "dummy_hist.csv"),
                "analysis_json": str(dummy_hist_analysis),
            },
        }
        # Save dummy hist conditions
        hist_csv_path = self.test_root / "dummy_hist.csv"
        save_metrics_csv(hist_csv_path, dummy_hist)

        metrics_hash = digest(alpha_folder / "metrics.csv")
        run_meta = {
            "status": "completed",
            "stop_reason": "completed",
            "run_id": "test_run_01",
            "config": test_config,
            "historical_sources": {
                "analysis_json_path": str(dummy_hist_analysis),
                "analysis_json_sha256": digest(dummy_hist_analysis),
                "conditions_csv_path": str(hist_csv_path),
                "conditions_csv_sha256": digest(hist_csv_path),
            },
            "cases": [{
                "alpha": 2.0,
                "folder": "alpha_2",
                "status": "completed",
                "files": {"metrics.csv": metrics_hash},
            }],
        }
        (sim_results_dir / "run.json").write_text(json.dumps(run_meta), encoding="utf-8")

        # 5a: Verify missing metrics.csv raises FileNotFoundError and refuses valid conclusion
        sim_missing_dir = self.test_root / "sim_missing"
        sim_missing_dir.mkdir()
        (sim_missing_dir / "alpha_2").mkdir()
        (sim_missing_dir / "run.json").write_text(json.dumps(run_meta), encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            run_analysis(sim_missing_dir, self.test_root / "missing_out")

        # 5b: Verify tampered metrics.csv (same row count, modified content) raises ValueError on SHA-256 check
        sim_tampered_dir = self.test_root / "sim_tampered"
        sim_tampered_dir.mkdir()
        (sim_tampered_dir / "alpha_2").mkdir()
        tampered_rows = [dict(r) for r in rows]
        tampered_rows[0]["relative_l2"] = 0.999999
        save_metrics_csv(sim_tampered_dir / "alpha_2/metrics.csv", tampered_rows)
        (sim_tampered_dir / "run.json").write_text(json.dumps(run_meta), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            run_analysis(sim_tampered_dir, self.test_root / "tampered_out")

        # 5c: Verify corrupted row count raises ValueError (even with updated matching hash)
        sim_bad_rows_dir = self.test_root / "sim_bad_rows"
        sim_bad_rows_dir.mkdir()
        (sim_bad_rows_dir / "alpha_2").mkdir()
        bad_rows_csv = sim_bad_rows_dir / "alpha_2/metrics.csv"
        save_metrics_csv(bad_rows_csv, rows[:2])  # only 2 rows instead of 6
        bad_rows_meta = json.loads(json.dumps(run_meta))
        bad_rows_meta["cases"][0]["files"]["metrics.csv"] = digest(bad_rows_csv)
        (sim_bad_rows_dir / "run.json").write_text(json.dumps(bad_rows_meta), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "row count mismatch"):
            run_analysis(sim_bad_rows_dir, self.test_root / "bad_rows_out")

        # 5d: Normal valid execution
        analysis_out_dir = self.test_root / "analysis_out"
        rec = run_analysis(sim_results_dir, analysis_out_dir)

        self.assertEqual(rec["status"], "completed")
        self.assertTrue(rec["conclusions_valid"])
        self.assertEqual(rec["historical_sources"]["analysis_json_sha256"], digest(dummy_hist_analysis))
        self.assertEqual(rec["historical_sources"]["conditions_csv_sha256"], digest(self.test_root / "dummy_hist.csv"))
        self.assertTrue((analysis_out_dir / "per_sample.csv").exists())
        self.assertTrue((analysis_out_dir / "summary.csv").exists())
        self.assertTrue((analysis_out_dir / "crossing_intervals.csv").exists())
        self.assertTrue((analysis_out_dir / "analysis.json").exists())
        self.assertTrue((analysis_out_dir / "report.md").exists())
        self.assertTrue((analysis_out_dir / "metric_curves.png").exists())
        self.assertTrue((analysis_out_dir / "input_snr_curves.png").exists())

        # 5e: Historical conditions CSV modified after run.json recorded its SHA-256 must be rejected
        tampered_hist = [dict(r) for r in dummy_hist]
        tampered_hist[0]["relative_l2"] = 0.25
        save_metrics_csv(hist_csv_path, tampered_hist)
        tampered_hist_out = self.test_root / "tampered_hist_csv_out"
        with self.assertRaisesRegex(ValueError, "Historical conditions CSV SHA-256 mismatch"):
            run_analysis(sim_results_dir, tampered_hist_out)
        self.assertFalse(tampered_hist_out.exists())
        # Restore original hist_csv_path
        save_metrics_csv(hist_csv_path, dummy_hist)

        # 5f: Case metrics.csv with exact row count but duplicate/missing (alpha, region, sample_index) key must be rejected
        sim_dup_case_dir = self.test_root / "sim_dup_case"
        sim_dup_case_dir.mkdir()
        (sim_dup_case_dir / "alpha_2").mkdir()
        dup_case_rows = [dict(r) for r in rows]
        dup_case_rows[-1] = dict(rows[0])  # same total row count (6), duplicate (2.0, full, 0), missing last key
        dup_case_csv = sim_dup_case_dir / "alpha_2/metrics.csv"
        save_metrics_csv(dup_case_csv, dup_case_rows)
        dup_case_meta = json.loads(json.dumps(run_meta))
        dup_case_meta["cases"][0]["files"]["metrics.csv"] = digest(dup_case_csv)
        (sim_dup_case_dir / "run.json").write_text(json.dumps(dup_case_meta), encoding="utf-8")
        dup_case_out = self.test_root / "dup_case_out"
        with self.assertRaisesRegex(ValueError, "Primary key"):
            run_analysis(sim_dup_case_dir, dup_case_out)
        self.assertFalse(dup_case_out.exists())

        # 5g: Historical conditions CSV with exact row count but duplicate/missing primary key must be rejected
        dup_hist_rows = [dict(r) for r in dummy_hist]
        dup_hist_rows[-1] = dict(dummy_hist[0])  # same total row count (6), duplicate key + missing key
        dup_hist_csv = self.test_root / "dup_hist.csv"
        save_metrics_csv(dup_hist_csv, dup_hist_rows)
        sim_dup_hist_dir = self.test_root / "sim_dup_hist"
        sim_dup_hist_dir.mkdir()
        (sim_dup_hist_dir / "alpha_2").mkdir()
        save_metrics_csv(sim_dup_hist_dir / "alpha_2/metrics.csv", rows)
        dup_hist_meta = json.loads(json.dumps(run_meta))
        dup_hist_meta["config"]["historical_results"]["conditions_csv"] = str(dup_hist_csv)
        dup_hist_meta["historical_sources"]["conditions_csv_path"] = str(dup_hist_csv)
        dup_hist_meta["historical_sources"]["conditions_csv_sha256"] = digest(dup_hist_csv)
        (sim_dup_hist_dir / "run.json").write_text(json.dumps(dup_hist_meta), encoding="utf-8")
        dup_hist_out = self.test_root / "dup_hist_out"
        with self.assertRaisesRegex(ValueError, "Primary key"):
            run_analysis(sim_dup_hist_dir, dup_hist_out)
        self.assertFalse(dup_hist_out.exists())

        # 5h: Invalidated historical analysis must be rejected
        dummy_hist_analysis.write_text(
            json.dumps({"status": "invalidated", "conclusions_valid": False}), encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            run_analysis(sim_results_dir, self.test_root / "invalid_hist_out")


if __name__ == "__main__":
    unittest.main()
