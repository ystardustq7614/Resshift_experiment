import unittest

import numpy as np

from visualization.scripts.plot_fk_spectrum import fk_amplitude, fk_figure, plt


class FKSpectrumTests(unittest.TestCase):
    def test_traveling_wave_has_correct_frequency_signed_wavenumber_and_scale(self):
        channel = np.arange(32)[:, None]
        time = np.arange(256)[None, :] / 128
        wave = np.cos(2 * np.pi * (16 * time - 0.125 * channel))
        before = wave.copy()
        k, frequency, amplitude = fk_amplitude(wave, 128)
        ik, jf = np.unravel_index(amplitude.argmax(), amplitude.shape)
        self.assertAlmostEqual(k[ik], -0.125)
        self.assertAlmostEqual(frequency[jf], 16)
        np.testing.assert_allclose(fk_amplitude(2 * wave, 128)[2], 2 * amplitude)
        np.testing.assert_array_equal(wave, before)

    def test_common_db_reference_preserves_amplitude_ratio_and_zero_is_finite(self):
        c = np.arange(16)[:, None]
        t = np.arange(128)[None, :] / 64
        clean = np.cos(2 * np.pi * (8 * t - c / 4))
        for truth, noisy in ((clean, clean * 2), (clean * 0, clean * 0)):
            fig, meta = fk_figure(noisy, truth, sample_rate=64, max_frequency=20)
            try:
                images = [ax.images[0] for ax in fig.axes if ax.images]
                self.assertIs(images[0].norm, images[1].norm)
                self.assertEqual(images[0].get_clim(), (-60, 0))
                self.assertTrue(all(np.isfinite(im.get_array()).all() for im in images))
                if np.any(truth):
                    self.assertAlmostEqual(float(images[1].get_array().max()), 0)
                    self.assertAlmostEqual(float(images[0].get_array().max()), -20 * np.log10(2))
                else:
                    self.assertTrue(meta["all_spectra_zero"])
            finally:
                plt.close(fig)

    def test_invalid_inputs_are_rejected(self):
        for bad in (np.zeros((2, 8)), np.full((4, 8), np.nan), np.ones((4, 8), complex)):
            with self.assertRaises(ValueError):
                fk_amplitude(bad, 400)
        with self.assertRaises(ValueError):
            fk_amplitude(np.zeros((4, 8)), 0)
        with self.assertRaises(ValueError):
            fk_figure(np.zeros((4, 8)), np.zeros((4, 8)), sample_rate=400, max_frequency=201)


if __name__ == "__main__":
    unittest.main()
