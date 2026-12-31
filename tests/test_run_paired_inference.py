import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from scripts.inference import run_paired_inference as rpi


class TestRunPairedInference(unittest.TestCase):
    def test_seed_output_name(self):
        self.assertEqual(rpi._seed_output_name("seed_1"), "predictions_seed01.npy")
        self.assertEqual(rpi._seed_output_name("seed_3"), "predictions_seed03.npy")
        with self.assertRaises(ValueError):
            rpi._seed_output_name("bad_col")

    def test_per_row_seed_reuse_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "inputs"
            out_dir = root / "out"
            in_dir.mkdir()
            ckpt = root / "dummy.pt"
            ckpt.write_bytes(b"fake-ckpt")

            arr = np.zeros((3, 4, 8), dtype="<f4")
            arr[1] = 1.0
            arr[2] = 2.0
            np.save(in_dir / "inputs.npy", arr)

            rows = [
                ("0", "c0_A", "c0", "A", "2.0", "101", "102", "103"),
                ("1", "c0_B", "c0", "B", "2.0", "101", "102", "103"),
                ("2", "c1_A", "c1", "A", "3.0", "202", "203", "204"),
            ]
            with (in_dir / "input_index.csv").open("w", encoding="utf-8", newline="") as f:
                wr = csv.writer(f, lineterminator="\n")
                wr.writerow(["input_row", "sample_id", "case_id", "arm", "normalization", "seed_1", "seed_2", "seed_3", "input_sha256"])
                for i, r in enumerate(rows):
                    h = hashlib.sha256(arr[i].tobytes()).hexdigest()
                    wr.writerow([*r, h])
            (in_dir / "receipt.json").write_text(json.dumps({"stage": "pilot"}), encoding="utf-8")

            drawn = []

            def fake_denoise(model, diffusion, sample_array, device, precision, clip_denoised, sample_label):
                noise = torch.randn(1, 1, *sample_array.shape, dtype=torch.float32)
                drawn.append(noise.clone())
                return None, noise

            fake_loaded = (
                None,
                None,
                {"input_size": [4, 8]},
                {"steps": 15},
                {},
                {"epoch": 159, "global_step": 4800},
            )
            argv = [
                "run_paired_inference.py",
                "--checkpoint", str(ckpt),
                "--inputs-dir", str(in_dir),
                "--output-dir", str(out_dir),
                "--device", "cpu",
                "--precision", "fp32",
                "--scale", "normalized",
            ]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(rpi, "load_trusted_model_and_diffusion", return_value=fake_loaded), \
                 mock.patch.object(rpi, "run_single_sample_denoising", side_effect=fake_denoise):
                rpi.main()

            self.assertTrue(torch.equal(drawn[0], drawn[1]))
            self.assertFalse(torch.equal(drawn[0], drawn[2]))

            pred = np.load(out_dir / "predictions_seed01.npy")
            self.assertEqual(pred.shape, (3, 4, 8))
            self.assertEqual(pred.dtype, np.float32)
            self.assertTrue(np.array_equal(pred[0], pred[1]))

            run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(run_meta["status"], "completed")
            self.assertEqual(run_meta["seed_column"], "seed_1")
            self.assertEqual(run_meta["prediction_scale"], "normalized")
            self.assertTrue((out_dir / "input_index.csv").is_file())
            self.assertTrue((out_dir / "receipt.json").is_file())


if __name__ == "__main__":
    unittest.main()
