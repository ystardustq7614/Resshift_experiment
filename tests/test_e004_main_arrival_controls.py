"""Arrival plots must follow the same waveform, retain time, and reject wrong identities."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from test_e004_controls import _build_synthetic_v2a_package
from scripts.preparation.prepare_e004_controls import prepare_controls
from scripts.inference.evaluate_das import sha256_file
from visualization.e004_controls_20261206 import plot_main_arrival_controls as plotter


class MainArrivalTests(unittest.TestCase):
    def test_followed_crop_bounds_and_mapping(self):
        meta = {"columns": [{"delay_id": d, "panel_f64_sha256": [f"{d}:{r}" for r in range(3)]}
                            for d, _, _ in plotter.DELAY_SPECS]}
        mapping = plotter.display_panels(meta)
        self.assertEqual([p["panel_label"] for p in mapping], list("abcdefghi"))
        self.assertEqual([p["quantity"] for p in mapping], ["Clean"] * 3 + ["Prediction"] * 3 + ["Clean−Prediction"] * 3)
        self.assertEqual([p["delay_id"] for p in mapping[:3]], [d for d, _, _ in plotter.DELAY_SPECS])
        self.assertEqual(mapping[7]["panel_f64_sha256"], "delay0800:2")

    def test_sources_render_verify_and_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "package"
            _build_synthetic_v2a_package(package)
            for fid in ("test_0072", "test_0080"):
                path = package / "families" / f"{fid}.npz"
                with np.load(path) as z:
                    data = {k: z[k].copy() for k in z.files}
                masks = np.zeros((2, 4, 640), dtype=bool)
                masks[0, :, 60:80] = True
                masks[1, :, 90:110] = True
                data.update(main=masks, front=masks.copy(), following=np.zeros_like(masks),
                            packet_clean=np.stack([data["y"] * .5, data["y"] * .5]))
                np.savez(path, **data)
            manifest = package / "manifest.csv"
            with manifest.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                if row["family_id"] in ("test_0072", "test_0080"):
                    row["phase_count"] = "2"
            with manifest.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            with (package / "SHA256SUMS.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["file", "bytes", "sha256"])
                writer.writeheader()
                for p in sorted(package.rglob("*")):
                    if p.is_file() and p.name != "SHA256SUMS.csv":
                        writer.writerow({"file": p.relative_to(package).as_posix(), "bytes": p.stat().st_size,
                                         "sha256": sha256_file(p)})
            checkpoint = root / "dummy.pt"
            checkpoint.write_bytes(b"test-arrival-checkpoint")
            expected = sha256_file(checkpoint)
            run = root / "run"
            prepare_controls(package, run, checkpoint_path=checkpoint, expected_checkpoint_sha256=expected)
            pred = run / "predictions"
            pred.mkdir()
            records = []
            for path in sorted((run / "preview_inputs").glob("*.npy")):
                name = path.name.replace("_inputs.npy", "_predictions.npy")
                np.save(pred / name, (np.load(path) * .75).astype(np.float32))
                records.append({"input_name": path.name, "input_sha256": sha256_file(path),
                    "prediction_path": name, "prediction_sha256": sha256_file(pred / name)})
            (pred / "inference_metadata.json").write_text(json.dumps({"status": "completed",
                "checkpoint_sha256": expected, "precision": "fp32", "diffusion_steps": 15,
                "seed": 20261027, "clip_denoised": False, "prediction_method": "diffusion.p_sample_loop",
                "records": records}), encoding="utf-8")
            protected = {str(p): sha256_file(p) for p in run.rglob("*") if p.is_file()}
            kwargs = {"expected_checkpoint_sha256": expected}
            _, specs = plotter.load_specs(run, expected)
            self.assertEqual(len(specs), 30)
            for group in range(0, 30, 5):
                limits = {(s["metadata"]["amplitude_limit"], s["metadata"]["residual_limit"]) for s in specs[group:group+5]}
                self.assertEqual(len(limits), 1)
                residuals = [a[2] for s in specs[group:group+5] for a in s["arrays"]]
                self.assertEqual(specs[group]["metadata"]["residual_limit"], plotter.common.symmetric_limit(*residuals))
            for spec in specs:
                for c, (_, shift, _) in enumerate(plotter.DELAY_SPECS):
                    col = spec["metadata"]["columns"][c]
                    first = spec["metadata"]["columns"][0]["crop"]
                    self.assertEqual(col["crop"]["start_sample"], first["start_sample"] + shift)
                    self.assertEqual(col["crop"]["stop_sample"], first["stop_sample"] + shift)
                    self.assertEqual(col["extent"][2:], [(col["crop"]["stop_sample"]-.5)/400,
                                                          (col["crop"]["start_sample"]-.5)/400])
                    np.testing.assert_array_equal(spec["arrays"][0][0], spec["arrays"][c][0])
                    np.testing.assert_array_equal(spec["arrays"][c][2], spec["arrays"][c][0] - spec["arrays"][c][1])
                    self.assertEqual(spec["arrays"][c][2].dtype, np.float64)
            output = root / "figures"
            result = plotter.generate_figures(run, output, **kwargs)
            self.assertEqual((result["num_figures"], result["panel_count"]), (30, 270))
            self.assertTrue(result["passed"])
            self.assertEqual(protected, {str(p): sha256_file(p) for p in run.rglob("*") if p.is_file()})
            with self.assertRaises(FileExistsError):
                plotter.generate_figures(run, output, **kwargs)
            for invalid in (run / "figs", package / "figs", plotter.base.HORIZONTAL_OUTPUT / "figs"):
                with self.assertRaises(ValueError):
                    plotter.check_output(run, invalid.resolve())
            manifest = output / "manifest.json"
            original = manifest.read_bytes()
            for change in ("delay", "crop", "mask", "mapping", "missing", "duplicate"):
                bad = json.loads(original)
                item = bad["items"][0]
                if change == "delay": item["columns"][1]["delay_id"] = "delay0000"
                if change == "crop": item["columns"][1]["crop"]["start_sample"] -= 1
                if change == "mask": item["columns"][1]["main_mask_f64_sha256"] = "wrong"
                if change == "mapping": item["display_panels"][0]["delay_id"] = "delay1200"
                if change == "missing": bad["items"].pop()
                if change == "duplicate": bad["items"][-1] = item
                manifest.write_text(json.dumps(bad), encoding="utf-8")
                self.assertFalse(plotter.verify_figures(run, output, **kwargs)["passed"], change)
            manifest.write_bytes(original)
            item = json.loads(original)["items"][0]
            png = output / item["png_relpath"]
            png_bytes = png.read_bytes()
            with Image.open(png) as im:
                altered = im.copy()
            altered.putpixel((20, 20), (1, 2, 3, 255))
            altered.save(png, dpi=(300, 300))
            self.assertFalse(plotter.verify_figures(run, output, **kwargs)["passed"])
            png.write_bytes(png_bytes)
            target = run / "targets/clean_delay0800.npy"
            target_bytes = target.read_bytes()
            array = np.load(target)
            array[24, 0, 380] += .25
            np.save(target, array)
            with self.assertRaisesRegex(ValueError, "目标不等于"):
                plotter.load_specs(run, expected)
            target.write_bytes(target_bytes)
            self.assertTrue(plotter.verify_figures(run, output, **kwargs)["passed"])


if __name__ == "__main__":
    unittest.main()
