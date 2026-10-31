"""Check that example wording does not change the dev rendering contract."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from visualize_examples import comparison_figure, waveform_figure, plt


class ExampleFigureTests(unittest.TestCase):
    def test_waveform_uses_center_channel_exact_amplitude_and_original_time(self):
        clean = np.arange(128 * 1000, dtype=np.float32).reshape(128, 1000) / 10
        noisy = clean + 2
        before = (noisy.copy(), clean.copy())
        fig = waveform_figure(noisy, clean, sample_rate=400, time_samples=(400, 800))
        try:
            ax = fig.axes[0]
            x, y = noisy[64, 400:800].astype(np.float64), clean[64, 400:800].astype(np.float64)
            for line, expected in zip(ax.lines, (x - y, x, y)):
                np.testing.assert_array_equal(line.get_xdata(), np.arange(400, 800) / 400)
                np.testing.assert_array_equal(line.get_ydata(), expected)
            np.testing.assert_array_equal(noisy, before[0])
            np.testing.assert_array_equal(clean, before[1])
            self.assertEqual(ax.get_xlim(), (1, 799 / 400))
        finally:
            plt.close(fig)

    def test_preview_keeps_arrays_colorbars_and_dev_scales(self):
        clean = np.arange(32, dtype=np.float32).reshape(4, 8) / 10
        noisy = clean - 0.8
        before = (clean.copy(), noisy.copy())
        fig, limits = comparison_figure(noisy, clean, None, sample_rate=400)
        try:
            images = [ax.images[0] for ax in fig.axes if ax.images]
            self.assertEqual(len(images), 3)
            residual = noisy.astype(np.float64) - clean.astype(np.float64)
            for image, expected in zip(images, (clean, noisy, residual)):
                np.testing.assert_array_equal(image.get_array(), expected.astype(np.float64).T)
                self.assertEqual(image.get_cmap().name, "RdBu_r")
                self.assertEqual(image.get_interpolation(), "nearest")
                self.assertEqual(image.norm.vcenter, 0)
            self.assertIs(images[0].norm, images[1].norm)
            self.assertAlmostEqual(limits["main"], np.percentile(np.abs(np.concatenate([
                clean.astype(np.float64).ravel(), noisy.astype(np.float64).ravel()])), 99.5))
            self.assertEqual(len(fig.axes), 5)
            self.assertEqual(fig.axes[0].get_ylabel(), "Time (s)")
            np.testing.assert_array_equal(clean, before[0])
            np.testing.assert_array_equal(noisy, before[1])
        finally:
            plt.close(fig)

    def test_one_to_two_seconds_keeps_all_128_channels_and_original_time(self):
        clean = np.arange(128 * 1000, dtype=np.float32).reshape(128, 1000)
        noisy = clean + 2
        fig, _ = comparison_figure(noisy, clean, None, sample_rate=400,
                                  time_samples=(400, 800))
        try:
            images = [ax.images[0] for ax in fig.axes if ax.images]
            self.assertEqual(len(images), 3)
            np.testing.assert_array_equal(images[0].get_array(), clean[:, 400:800].T)
            for image in images:
                self.assertEqual(image.get_array().shape, (400, 128))
                self.assertEqual(tuple(image.get_extent()), (-0.5, 127.5, 799.5 / 400, 399.5 / 400))
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
