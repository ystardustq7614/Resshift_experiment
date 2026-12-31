"""Regression and corruption-detection tests for E004 SNR & position controls."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.analysis import score_e004_controls as scorer
from scripts.analysis import verify_e004_controls as verifier
from scripts.inference.evaluate_das import sha256_file
from scripts.preparation import prepare_e004_controls as preparer
from visualization.e004_controls_20261206 import plot_controls as plotter


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_synthetic_v2a_package(pkg_dir: Path, *, num_families: int = 96, h: int = 4, w: int = 640) -> None:
    """Create a self-consistent minimal v2a test package with SHA256SUMS.csv."""
    (pkg_dir / "data").mkdir(parents=True)
    (pkg_dir / "families").mkdir(parents=True)

    rng = np.random.default_rng(12345)
    t_idx = np.arange(w, dtype=np.float64)
    manifest_rows: list[dict[str, Any]] = []
    family_meta: list[dict[str, Any]] = []

    test_x_list: list[np.ndarray] = []
    test_y_list: list[np.ndarray] = []

    for i in range(num_families):
        fid = f"test_{i:04d}"
        # Localized wavepacket in [60, 140) so right-shifting up to 480 keeps main/front inside [0, 640)
        # while a small tail extends past w - 480 = 160 so tail_clean_energy_fraction > 0 at d=480.
        center = 80.0 + (i % 7) * 2.0
        env = np.exp(-0.5 * ((t_idx - center) / 10.0) ** 2)
        coda = 0.08 * np.exp(-0.5 * ((t_idx - 220.0) / 30.0) ** 2)
        y_1d = (120.0 * env * np.sin(0.35 * t_idx) + 12.0 * coda * np.cos(0.2 * t_idx)).astype(np.float32)
        y_raw = np.broadcast_to(y_1d, (h, w)).copy()
        n0_raw = rng.normal(0.0, 20.0, size=(h, w)).astype(np.float32)

        sup_mask = np.zeros((w,), dtype=bool)
        sup_mask[50:150] = True
        main_mask = np.zeros((1, h, w), dtype=bool)
        main_mask[:, :, 60:110] = True
        front_mask = np.zeros((1, h, w), dtype=bool)
        front_mask[:, :, 60:80] = True
        foll_mask = np.zeros((1, h, w), dtype=bool)
        foll_mask[:, :, 110:w] = True
        pkt_clean = y_raw[None, ...].copy()

        np.savez(
            pkg_dir / "families" / f"{fid}.npz",
            y=y_raw,
            n0=n0_raw,
            snr_support=sup_mask,
            main=main_mask,
            front=front_mask,
            following=foll_mask,
            packet_clean=pkt_clean,
        )

        # Solve exact b15 so SNR in snr_support == 15 dB
        sig_e = float(np.sum(y_raw.astype(np.float64)[:, sup_mask] ** 2))
        n0_e = float(np.sum(n0_raw.astype(np.float64)[:, sup_mask] ** 2))
        b15 = float(np.sqrt(sig_e / (n0_e * (10.0 ** (15.0 / 10.0)))))
        x_raw_15 = y_raw.astype(np.float64) + b15 * n0_raw.astype(np.float64)
        q15 = float(np.percentile(np.abs(x_raw_15), 99.5))
        x15 = (x_raw_15 / q15).astype(np.float32)
        y15 = (y_raw.astype(np.float64) / q15).astype(np.float32)

        local_index = len(test_x_list)
        test_x_list.append(x15)
        test_y_list.append(y15)
        manifest_rows.append(
            {
                "split": "test",
                "local_index": local_index,
                "pair_id": f"{fid}_snr+15",
                "family_id": fid,
                "noise_bundle_id": f"test_noise_{i % 3:02d}",
                "phase_count": 1,
                "target_snr_db": 15,
                "noise_scale": repr(b15),
                "normalization": repr(q15),
            }
        )
        family_meta.append({"family_id": fid, "split": "test"})

    np.save(pkg_dir / "data" / "test_x.npy", np.stack(test_x_list, axis=0))
    np.save(pkg_dir / "data" / "test_y.npy", np.stack(test_y_list, axis=0))
    (pkg_dir / "config.json").write_text(
        json.dumps({"dataset_id": "toy_v2a", "fs_hz": 400, "shape": [h, w], "dtype": "float32"}, indent=2),
        encoding="utf-8",
    )
    (pkg_dir / "family_metadata.json").write_text(json.dumps(family_meta, indent=2), encoding="utf-8")
    (pkg_dir / "source_groups.json").write_text(json.dumps({"test": []}, indent=2), encoding="utf-8")
    (pkg_dir / "metrics.py").write_text(
        '''import numpy as np
def rms(a): return float(np.sqrt(np.mean(np.asarray(a, dtype=float) ** 2))) if np.size(a) else None
def ratio(a, b): return float(a / b) if a is not None and b is not None and b > 0 else None
def corr(a, b):
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    if a.size < 2: return None
    a = a - a.mean(); b = b - b.mean(); d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / d) if d > 0 else None
def known_truth(pred, target, mask=None):
    p = np.asarray(pred, float); y = np.asarray(target, float)
    if mask is not None: p = p[mask]; y = y[mask]
    den = float(np.sum(y * y)); error = float(np.sum((p - y) ** 2))
    c = corr(p, y)
    return dict(valid_count=int(y.size), relative_l2=float(np.sqrt(error / den)) if den > 0 else None,
                gain=float(np.sum(p * y) / den) if den > 0 else None, correlation=c,
                rmse=float(np.sqrt(error / y.size)) if y.size else None,
                undefined_reason="zero" if den == 0 else None)
''',
        encoding="utf-8",
    )
    with (pkg_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Build SHA256SUMS.csv
    sum_rows = []
    for p in sorted(pkg_dir.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS.csv":
            continue
        rel = p.relative_to(pkg_dir).as_posix()
        data = p.read_bytes()
        sum_rows.append({"file": rel, "bytes": len(data), "sha256": _sha256_bytes(data)})
    with (pkg_dir / "SHA256SUMS.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(sum_rows)


class E004ControlsPreparationAndVerificationTests(unittest.TestCase):
    def test_text_clearance_rejects_colorbar_label_over_heatmap(self):
        fig, ax = plotter.plt.subplots()
        try:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.imshow(np.ones((4, 4)))
            colorbar_label = fig.text(0.5, 0.5, "Amplitude")
            with self.assertRaisesRegex(ValueError, "文字遮挡波场"):
                plotter._verify_text_clearance(fig, [ax])
            colorbar_label.set_position((0.05, 0.5))
            self.assertTrue(plotter._verify_text_clearance(fig, [ax])["passed"])
            fig.text(0.05, 0.5, "Overlap")
            with self.assertRaisesRegex(ValueError, "文字相互重叠"):
                plotter._verify_text_clearance(fig, [ax])
        finally:
            plotter.plt.close(fig)

    def test_shift_right_and_make_condition_rules(self):
        arr = np.arange(12, dtype=np.float32).reshape(1, 12)
        s0 = preparer.shift_right(arr, 0)
        np.testing.assert_array_equal(s0, arr)
        s4 = preparer.shift_right(arr, 4)
        np.testing.assert_array_equal(s4[:, :4], np.zeros((1, 4), dtype=np.float32))
        np.testing.assert_array_equal(s4[:, 4:], arr[:, :8])
        # No circular wrap-around
        self.assertTrue(np.all(s4[:, :4] == 0.0))

        with self.assertRaises(ValueError):
            preparer.shift_right(arr, 12)

        x15 = np.full((2, 10), 2.5, dtype=np.float32)
        y15 = np.arange(20, dtype=np.float32).reshape(2, 10)
        n0 = np.ones((2, 10), dtype=np.float32) * 4.0

        # Baseline 15dB d=0 exact copy of x15
        x_b, y_b = preparer.make_condition(x15, y15, n0, 2.0, 8.0, "snr15", 0)
        np.testing.assert_array_equal(x_b, x15)
        np.testing.assert_array_equal(y_b, y15)

        # Clean-only input==target, no wrap
        x_c, y_c = preparer.make_condition(x15, y15, n0, 2.0, 8.0, "clean_only", 3)
        np.testing.assert_array_equal(x_c, y_c)
        np.testing.assert_array_equal(y_c[:, :3], 0.0)

        # Noise-only target==0, unshifted noise
        x_n, y_n = preparer.make_condition(x15, y15, n0, 2.0, 8.0, "noise_only", 3)
        np.testing.assert_array_equal(y_n, np.zeros_like(y15))
        np.testing.assert_allclose(x_n, 1.0, rtol=1e-6, atol=1e-6)

        # Zero target SNR handling
        sup = np.ones((10,), dtype=bool)
        self.assertIsNone(preparer.measured_snr_db(x_n, y_n, sup))
        self.assertIsNone(preparer.measured_snr_db(x_c, y_c, sup))

    def test_prepare_verify_refusal_and_corruption_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg_dir = root / "toy_v2a"
            _build_synthetic_v2a_package(pkg_dir)

            ckpt = root / "dummy.pt"
            ckpt.write_bytes(b"toy-ckpt")
            ckpt_sha = _sha256_bytes(b"toy-ckpt")

            out_dir = root / "controls_out"
            report = preparer.prepare_controls(
                pkg_dir,
                out_dir,
                checkpoint_path=ckpt,
                expected_checkpoint_sha256=ckpt_sha,
            )
            self.assertTrue(report["passed"])
            self.assertEqual(report["counts"]["families"], 96)
            self.assertEqual(report["counts"]["logical_records"], 1728)
            self.assertEqual(report["counts"]["selected_families"], ["test_0024", "test_0036", "test_0072", "test_0080"])

            status = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["data"], "completed")
            self.assertEqual(status["inference"], "pending")

            # Refuse overwrite and refuse output inside package
            with self.assertRaises(FileExistsError):
                preparer.prepare_controls(pkg_dir, out_dir, checkpoint_path=ckpt, expected_checkpoint_sha256=ckpt_sha)
            with self.assertRaises(ValueError):
                preparer.prepare_controls(pkg_dir, pkg_dir / "nested_out", checkpoint_path=ckpt, expected_checkpoint_sha256=ckpt_sha)

            # Controllable corruption 1: modify one pixel beyond tolerance
            bad1 = root / "corrupt_pixel"
            shutil.copytree(out_dir, bad1)
            arr_p = bad1 / "inputs" / "snr20_delay0000_inputs.npy"
            arr = np.load(arr_p)
            arr[0, 0, 10] += 0.05
            np.save(arr_p, arr)
            r1 = verifier.verify_controls_run(
                pkg_dir, bad1, checkpoint_path=ckpt, expected_checkpoint_sha256=ckpt_sha, write_reports=False
            )
            self.assertFalse(r1["passed"])

            # Controllable corruption 2: swap two families in one input file
            bad2 = root / "corrupt_swap"
            shutil.copytree(out_dir, bad2)
            arr_p2 = bad2 / "inputs" / "snr25_delay0800_inputs.npy"
            arr2 = np.load(arr_p2)
            arr2[[0, 1]] = arr2[[1, 0]]
            np.save(arr_p2, arr2)
            r2 = verifier.verify_controls_run(
                pkg_dir, bad2, checkpoint_path=ckpt, expected_checkpoint_sha256=ckpt_sha, write_reports=False
            )
            self.assertFalse(r2["passed"])

            # Controllable corruption 3: shift noise together with signal
            bad3 = root / "corrupt_shifted_noise"
            shutil.copytree(out_dir, bad3)
            arr_p3 = bad3 / "inputs" / "snr20_delay0800_inputs.npy"
            arr3 = np.load(arr_p3)
            tgt3 = np.load(bad3 / "targets" / "clean_delay0800.npy")
            noise3 = arr3 - tgt3
            shifted_noise = preparer.shift_right(noise3, 320)
            np.save(arr_p3, tgt3 + shifted_noise)
            r3 = verifier.verify_controls_run(
                pkg_dir, bad3, checkpoint_path=ckpt, expected_checkpoint_sha256=ckpt_sha, write_reports=False
            )
            self.assertFalse(r3["passed"])

            # Controllable corruption 4: shift evaluation window by 1 sample in manifest SNR / truncation
            bad4 = root / "corrupt_window_shift"
            shutil.copytree(out_dir, bad4)
            man_path = bad4 / "manifest.csv"
            with man_path.open("r", encoding="utf-8-sig", newline="") as f:
                m_rows = list(csv.DictReader(f))
            # Recompute snr_support shifted by 1 extra sample on row 0 (snr15 delay0000)
            with np.load(pkg_dir / "families" / "test_0000.npz", allow_pickle=False) as z:
                sup_1pt = preparer.shift_right(z["snr_support"], 1)
            x0 = np.load(bad4 / "inputs" / "snr15_delay0000_inputs.npy")[0]
            y0 = np.load(bad4 / "targets" / "clean_delay0000.npy")[0]
            bad_snr = preparer.measured_snr_db(x0, y0, sup_1pt)
            for row in m_rows:
                if row["sample_id"] == "test_0000__snr15__delay0000":
                    row["actual_snr_db"] = f"{bad_snr:.10f}"
                    break
            with man_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(m_rows[0].keys()))
                w.writeheader()
                w.writerows(m_rows)
            r4 = verifier.verify_controls_run(
                pkg_dir, bad4, checkpoint_path=ckpt, expected_checkpoint_sha256=ckpt_sha, write_reports=False
            )
            self.assertFalse(r4["passed"])

    def test_reject_missing_or_duplicate_family_in_source_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg_dir = root / "bad_v2a"
            _build_synthetic_v2a_package(pkg_dir)
            ckpt = root / "dummy.pt"
            ckpt.write_bytes(b"toy-ckpt")
            ckpt_sha = _sha256_bytes(b"toy-ckpt")

            # Duplicate row 0 over row 1 and refresh SHA256SUMS.csv
            man_path = pkg_dir / "manifest.csv"
            with man_path.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            rows[1]["family_id"] = rows[0]["family_id"]
            with man_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            sum_path = pkg_dir / "SHA256SUMS.csv"
            with sum_path.open("r", encoding="utf-8-sig", newline="") as f:
                srows = list(csv.DictReader(f))
            m_bytes = man_path.read_bytes()
            for sr in srows:
                if sr["file"] == "manifest.csv":
                    sr["bytes"] = str(len(m_bytes))
                    sr["sha256"] = _sha256_bytes(m_bytes)
            with sum_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["file", "bytes", "sha256"])
                w.writeheader()
                w.writerows(srows)

            with self.assertRaisesRegex(ValueError, "重复 family_id"):
                preparer.prepare_controls(
                    pkg_dir, root / "out_dup", checkpoint_path=ckpt, expected_checkpoint_sha256=ckpt_sha
                )

            # Missing one family (95 rows)
            rows_95 = [rows[0]] + rows[2:]
            with man_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows_95[0].keys()))
                w.writeheader()
                w.writerows(rows_95)
            m_bytes2 = man_path.read_bytes()
            for sr in srows:
                if sr["file"] == "manifest.csv":
                    sr["bytes"] = str(len(m_bytes2))
                    sr["sha256"] = _sha256_bytes(m_bytes2)
            with sum_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["file", "bytes", "sha256"])
                w.writeheader()
                w.writerows(srows)

            with self.assertRaisesRegex(ValueError, "期望 96"):
                preparer.prepare_controls(
                    pkg_dir, root / "out_miss", checkpoint_path=ckpt, expected_checkpoint_sha256=ckpt_sha
                )

    def test_prediction_verification_scoring_and_24_figures_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg_dir = root / "toy_v2a"
            _build_synthetic_v2a_package(pkg_dir)

            ckpt = root / "dummy.pt"
            ckpt.write_bytes(b"toy-ckpt")
            ckpt_sha = _sha256_bytes(b"toy-ckpt")

            out_dir = root / "controls_out"
            preparer.prepare_controls(
                pkg_dir,
                out_dir,
                checkpoint_path=ckpt,
                expected_checkpoint_sha256=ckpt_sha,
            )

            # Create valid synthetic predictions matching preview_inputs/*_inputs.npy
            pred_dir = out_dir / "predictions"
            pred_dir.mkdir()
            records = []
            for in_path in sorted((out_dir / "preview_inputs").glob("*_inputs.npy")):
                arr = np.load(in_path)
                # Predict scaled version of input so Input - prediction is non-zero
                pred = (arr * 0.75).astype(np.float32)
                pred_name = in_path.name.replace("_inputs.npy", "_predictions.npy")
                pred_path = pred_dir / pred_name
                np.save(pred_path, pred)
                records.append(
                    {
                        "input_name": in_path.name,
                        "input_path": str(in_path),
                        "input_sha256": sha256_file(in_path),
                        "input_dtype": "float32",
                        "prediction_path": pred_name,
                        "prediction_sha256": sha256_file(pred_path),
                        "shape": list(arr.shape),
                        "num_samples": int(arr.shape[0]),
                        "prediction_dtype": "float32",
                    }
                )
            meta = {
                "status": "completed",
                "checkpoint": str(ckpt),
                "checkpoint_sha256": ckpt_sha,
                "precision": "fp32",
                "diffusion_steps": 15,
                "seed": 20261027,
                "clip_denoised": False,
                "prediction_method": "diffusion.p_sample_loop",
                "records": records,
            }
            (pred_dir / "inference_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

            # Score & verify predictions
            score_res = scorer.score_controls(
                out_dir,
                package_dir=pkg_dir,
                expected_checkpoint_sha256=ckpt_sha,
            )
            self.assertEqual(score_res["prediction_acceptance"]["total_independent_predictions"], 64)
            self.assertTrue((out_dir / "metrics" / "per_sample.csv").is_file())
            self.assertTrue((out_dir / "metrics" / "paired_comparisons.csv").is_file())

            # Refuse silent overwrite of metrics
            with self.assertRaises(FileExistsError):
                scorer.score_controls(out_dir, package_dir=pkg_dir, expected_checkpoint_sha256=ckpt_sha)

            # Verify noise_only handling in per_sample.csv
            with (out_dir / "metrics" / "per_sample.csv").open("r", encoding="utf-8", newline="") as f:
                prows = list(csv.DictReader(f))
            noise_rows = [r for r in prows if r["condition_id"] == "noise_only"]
            self.assertTrue(len(noise_rows) > 0)
            for nr in noise_rows:
                self.assertEqual(nr["pred_relative_l2"], "")
                self.assertEqual(nr["undefined_reason"], "zero_target_noise_only")
                self.assertAlmostEqual(float(nr["output_input_rms_ratio"]), 0.75, places=5)

            # Generate & verify 24 figures
            fig_dir = root / "viz" / "figures"
            fig_acc = plotter.generate_control_figures(
                out_dir,
                fig_dir,
                expected_checkpoint_sha256=ckpt_sha,
            )
            self.assertTrue(fig_acc["passed"])
            self.assertEqual(fig_acc["num_figures"], 24)
            self.assertEqual(fig_acc["group1_count"], 4)
            self.assertEqual(fig_acc["group2_count"], 20)
            self.assertTrue((fig_dir / "index.html").is_file())
            self.assertTrue((fig_dir / "captions.md").is_file())

            # Refuse silent overwrite of figures
            with self.assertRaises(FileExistsError):
                plotter.generate_control_figures(out_dir, fig_dir, expected_checkpoint_sha256=ckpt_sha)

            # Bad precision must fail prediction verification
            bad_meta = dict(meta)
            bad_meta["precision"] = "bf16"
            (pred_dir / "inference_metadata.json").write_text(json.dumps(bad_meta, indent=2), encoding="utf-8")
            bad_acc = scorer.verify_predictions(out_dir, expected_checkpoint_sha256=ckpt_sha, write_report=False)
            self.assertFalse(bad_acc["passed"])
            # Restore valid metadata before further corruption checks
            (pred_dir / "inference_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

            # Corruption check 5: tampering selected_indices [24,36,72,80] -> [0,1,2,3]
            bad_sel_dir = root / "bad_selected_indices"
            shutil.copytree(out_dir, bad_sel_dir)
            rs_path = bad_sel_dir / "random_selection.json"
            rs_data = json.loads(rs_path.read_text(encoding="utf-8"))
            rs_data["selected_indices"] = [0, 1, 2, 3]
            rs_path.write_text(json.dumps(rs_data, indent=2), encoding="utf-8")
            r_sel = verifier.verify_controls_run(
                pkg_dir, bad_sel_dir, checkpoint_path=ckpt, expected_checkpoint_sha256=ckpt_sha, write_reports=False
            )
            self.assertFalse(r_sel["passed"])
            with self.assertRaisesRegex(ValueError, "selected_indices"):
                scorer.verify_predictions(bad_sel_dir, expected_checkpoint_sha256=ckpt_sha, write_report=False)
            with self.assertRaisesRegex(ValueError, "selected_indices"):
                scorer.score_controls(
                    bad_sel_dir, package_dir=pkg_dir, expected_checkpoint_sha256=ckpt_sha, overwrite=True
                )
            bad_sel_fig_acc = plotter.verify_figures(bad_sel_dir, fig_dir)
            self.assertFalse(bad_sel_fig_acc["passed"])

            # Corruption check 6: PNG replaced by plain text must fail verify_figures
            bad_png_viz = root / "viz_bad_png"
            shutil.copytree(root / "viz", bad_png_viz)
            for p in (bad_png_viz / "figures").rglob("*.png"):
                p.write_text("not a real png image", encoding="utf-8")
            acc_bad_png = plotter.verify_figures(out_dir, bad_png_viz / "figures")
            self.assertFalse(acc_bad_png["passed"])
            self.assertEqual(json.loads((out_dir / "status.json").read_text(encoding="utf-8"))["figures"], "failed")

            # Corruption check 7: broken link in index.html must fail verify_figures
            bad_html_viz = root / "viz_bad_html"
            shutil.copytree(root / "viz", bad_html_viz)
            idx_html = bad_html_viz / "figures" / "index.html"
            idx_html.write_text(
                idx_html.read_text(encoding="utf-8").replace("</body>", '<img src="group1/missing_file.png"></body>'),
                encoding="utf-8",
            )
            acc_bad_html = plotter.verify_figures(out_dir, bad_html_viz / "figures")
            self.assertFalse(acc_bad_html["passed"])

            # Corruption check 8: broken link in captions.md must fail verify_figures
            bad_cap_viz = root / "viz_bad_cap"
            shutil.copytree(root / "viz", bad_cap_viz)
            cap_md = bad_cap_viz / "figures" / "captions.md"
            cap_md.write_text(cap_md.read_text(encoding="utf-8") + "\n- [broken](missing_cap.png)\n", encoding="utf-8")
            acc_bad_cap = plotter.verify_figures(out_dir, bad_cap_viz / "figures")
            self.assertFalse(acc_bad_cap["passed"])

            # Corruption check 9: duplicate/missing condition coverage in manifest.json must fail verify_figures
            bad_cov_viz = root / "viz_bad_cov"
            shutil.copytree(root / "viz", bad_cov_viz)
            fman_path = bad_cov_viz / "figures" / "manifest.json"
            fman = json.loads(fman_path.read_text(encoding="utf-8"))
            fman["items"][-1] = dict(fman["items"][-2])
            fman_path.write_text(json.dumps(fman, indent=2), encoding="utf-8")
            acc_bad_cov = plotter.verify_figures(out_dir, bad_cov_viz / "figures")
            self.assertFalse(acc_bad_cov["passed"])

            # Re-verify clean viz restores figures=completed
            pngs = sorted(fig_dir.rglob("*.png"))
            first_bytes, other_bytes = pngs[0].read_bytes(), pngs[-1].read_bytes()
            try:
                pngs[0].write_bytes(other_bytes)
                pngs[-1].write_bytes(first_bytes)
                swapped = plotter.verify_figures(out_dir, fig_dir)
                self.assertFalse(swapped["passed"])
                self.assertTrue(any("PNG SHA-256" in f for f in swapped["failures"]))
            finally:
                pngs[0].write_bytes(first_bytes)
                pngs[-1].write_bytes(other_bytes)
            try:
                with plotter.Image.open(pngs[0]) as im:
                    changed = im.convert("RGB")
                changed.putpixel((0, 0), (0, 0, 0))
                changed.save(pngs[0])
                self.assertFalse(plotter.verify_figures(out_dir, fig_dir)["passed"])
            finally:
                pngs[0].write_bytes(first_bytes)

            acc_clean = plotter.verify_figures(out_dir, fig_dir)
            self.assertTrue(acc_clean["passed"])


if __name__ == "__main__":
    unittest.main()
