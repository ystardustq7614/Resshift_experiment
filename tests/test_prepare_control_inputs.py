import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.preparation.prepare_control_inputs import prepare


class ControlInputTests(unittest.TestCase):
    def test_controls_preserve_scale_precision_and_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            x = np.array([[[0.001, 1.001], [-2., .125]]], dtype=np.float16)
            y = np.array([[[1., .001], [-.333, .5]]], dtype=np.float16)
            np.save(source / "test_x.npy", x)
            np.save(source / "test_y.npy", y)
            metadata = prepare(source, root / "controls")
            for kind in ("x", "y"):
                np.testing.assert_array_equal(np.load(root / "controls/clean_only" / f"test_{kind}.npy"), y)
            noise = np.load(root / "controls/noise_only/test_x.npy")
            self.assertEqual(noise.dtype, np.float32)
            np.testing.assert_array_equal(noise, x.astype(np.float32) - y.astype(np.float32))
            np.testing.assert_array_equal(np.load(root / "controls/noise_only/test_y.npy"), np.zeros_like(noise))
            np.testing.assert_array_equal(np.load(source / "test_x.npy"), x)
            self.assertEqual(metadata["status"], "completed")
            with self.assertRaises(FileExistsError):
                prepare(source, root / "controls")
            with self.assertRaises(ValueError):
                prepare(source, source / "controls")
