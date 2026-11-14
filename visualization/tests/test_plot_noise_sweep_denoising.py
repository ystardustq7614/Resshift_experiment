"""Check paired fields, common amplitude scale and signed SNR gains."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plot_noise_sweep_denoising import ALPHAS, denoising_figure, plt


class DenoisingFigureTests(unittest.TestCase):
    def test_fields_shared_scale_coordinates_and_snr_gains(self):
        truth = np.arange(24, dtype=np.float32).reshape(4, 6)
        noise = np.ones_like(truth)
        inputs = [truth + alpha * noise for alpha in ALPHAS]
        predictions = [truth + 0.5 * noise for _ in ALPHAS]
        saved = [a.copy() for a in (truth, *inputs, *predictions)]
        fig, limit, gains = denoising_figure(truth, inputs, predictions, time_start_sample=800)
        try:
            images = [ax.images[0] for ax in fig.axes if ax.images]
            self.assertEqual(len(images), 12)
            for row, (noisy, prediction) in enumerate(zip(inputs, predictions)):
                for col, expected in enumerate((noisy, prediction)):
                    im = images[row * 2 + col]
                    np.testing.assert_array_equal(im.get_array(), expected.T)
                    self.assertEqual(tuple(im.get_extent()), (-0.5, 3.5, 805.5 / 400, 799.5 / 400))
                    self.assertIs(im.norm, images[0].norm)
                    self.assertEqual(im.get_cmap().name, "preview_seismic")
            self.assertIsNone(gains[0])
            self.assertEqual(fig.axes[0].get_yticks()[0], 2.0)
            np.testing.assert_allclose(gains[1:], 20 * np.log10(2 * np.array(ALPHAS[1:])))
            self.assertLess(gains[1], 0)
            self.assertAlmostEqual(limit, np.percentile(np.abs(np.stack(inputs + predictions)), 99.5))
            for original, before in zip((truth, *inputs, *predictions), saved):
                np.testing.assert_array_equal(original, before)
        finally:
            plt.close(fig)

    def test_zero_error_and_zero_noise_policies(self):
        truth = np.zeros((2, 2))
        fig, limit, gains = denoising_figure(truth, [truth] + [truth + 1] * 5, [truth] * 6)
        try:
            self.assertEqual(limit, 1)
            self.assertIsNone(gains[0])
            self.assertTrue(np.isposinf(gains[1:]).all())
        finally:
            plt.close(fig)

    def test_invalid_pairs_are_rejected(self):
        truth = np.zeros((2, 2))
        for inputs in ([truth] * 5, [truth] * 5 + [np.full((2, 2), np.nan)],
                       [truth] * 5 + [np.zeros((3, 2))]):
            with self.assertRaises(ValueError):
                denoising_figure(truth, inputs, [truth] * 6)


if __name__ == "__main__":
    unittest.main()
