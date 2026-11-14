"""Check signed errors, row ordering, shared scales and original crop coordinates."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plot_noise_sweep_triptychs import ALPHAS, sweep_figure, plt


class NoiseSweepFigureTests(unittest.TestCase):
    def test_rows_signed_error_and_shared_scales(self):
        truth = np.arange(24, dtype=np.float32).reshape(4, 6) / 10 - 1
        predictions = [truth + (alpha - 0.5) for alpha in ALPHAS]
        before = [a.copy() for a in (truth, *predictions)]
        fig, limits = sweep_figure(truth, predictions, channel_start=32, time_samples=(800, 806))
        try:
            images = [ax.images[0] for ax in fig.axes if ax.images]
            self.assertEqual(len(images), 18)
            for row, prediction in enumerate(predictions):
                error = prediction.astype(np.float64) - truth.astype(np.float64)
                for col, expected in enumerate((prediction, truth, error)):
                    im = images[row * 3 + col]
                    np.testing.assert_array_equal(im.get_array(), expected.T)
                    self.assertEqual(tuple(im.get_extent()), (31.5, 35.5, 805.5 / 400, 799.5 / 400))
                    self.assertEqual(im.get_cmap().name, "RdBu_r" if col == 2 else "preview_seismic")
                    self.assertEqual(im.get_interpolation(), "nearest")
                    self.assertEqual(im.norm.vcenter, 0)
                    self.assertIs(im.norm, images[2 if col == 2 else 0].norm)
                self.assertEqual(fig.axes[row * 3].texts[0].get_text(), f"α = {ALPHAS[row]:g}")
            self.assertFalse(np.shares_memory(images[0].get_array(), truth))
            for original, saved in zip((truth, *predictions), before):
                np.testing.assert_array_equal(original, saved)
            self.assertAlmostEqual(limits["error"], 0.5)
            self.assertEqual(len(fig.axes), 20)
        finally:
            plt.close(fig)

    def test_all_zero_region_has_valid_symmetric_scales(self):
        truth = np.zeros((2, 2))
        fig, limits = sweep_figure(truth, [truth] * 6, channel_start=0, time_samples=(0, 2))
        try:
            self.assertEqual(limits, {"amplitude": 1.0, "error": 1.0})
        finally:
            plt.close(fig)

    def test_invalid_fields_are_rejected(self):
        truth = np.zeros((2, 2))
        for predictions in ([truth] * 5, [truth] * 5 + [np.full((2, 2), np.nan)],
                            [truth] * 5 + [np.zeros((2, 3))]):
            with self.assertRaises(ValueError):
                sweep_figure(truth, predictions, channel_start=0, time_samples=(0, 2))


if __name__ == "__main__":
    unittest.main()
