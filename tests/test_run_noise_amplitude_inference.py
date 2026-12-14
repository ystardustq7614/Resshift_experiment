import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.preparation.prepare_noise_amplitude_inputs import prepare
from scripts.inference.run_noise_amplitude_inference import run, ROOT, SEED


class SweepInferenceTests(unittest.TestCase):
    def test_corrupt_input_is_rejected_before_launch_and_failed_run_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            signal = np.full((1, 128, 4096), .25, dtype=np.float16)
            signal[0, 0, 0] = -.25
            np.save(source / "test_y.npy", signal)
            np.save(source / "test_x.npy", signal + np.float16(.125))
            data = root / "data"
            prepare(source, data)
            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"test checkpoint; never loaded")
            damaged = data / "alpha_1/test_x.npy"
            original = damaged.read_bytes()
            damaged.write_bytes(original + b"corruption")
            output = root / "output"
            with patch("scripts.inference.run_noise_amplitude_inference.subprocess.run") as launch:
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    run(data, output, checkpoint)
                launch.assert_not_called()
            self.assertFalse(output.exists())
            damaged.write_bytes(original)
            with patch("scripts.inference.run_noise_amplitude_inference.subprocess.run",
                       side_effect=subprocess.CalledProcessError(1, "test")) as launch:
                with self.assertRaises(subprocess.CalledProcessError):
                    run(data, output, checkpoint)
                self.assertEqual(launch.call_count, 1)
            self.assertEqual(launch.call_args.args[0], [
                sys.executable, "-X", "utf8", "-B", "-u", "-m", "scripts.inference.evaluate_das",
                "--checkpoint", str(checkpoint), "--data-dir", str(data / "alpha_0"),
                "--output", str(output / "alpha_0/evaluation_results.json"),
                "--device", "cuda", "--precision", "bf16", "--seed", str(SEED),
                "--ssim-data-range", str(float(json.loads((data / "preparation.json").read_text())["ssim_data_range"])),
            ])
            self.assertEqual(launch.call_args.kwargs["cwd"], ROOT)
            self.assertTrue(launch.call_args.kwargs["check"])
            state = json.loads((output / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["cases"][0]["status"], "failed")
            self.assertEqual(len(state["cases"]), 1)
            self.assertFalse((output / "alpha_0p125").exists())
            previous = (output / "run.json").read_bytes()
            with self.assertRaises(FileExistsError):
                run(data, output, checkpoint)
            self.assertEqual((output / "run.json").read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
