import unittest

import numpy as np

from scripts.analysis.analyze_noise_amplitude_sweep import measure, snr_improvement


class SweepMetricTests(unittest.TestCase):
    def test_scaled_and_orthogonal_waveforms_and_zero_cases(self):
        truth = np.array([[[1., -1., 1., -1.]]])
        half = measure(truth * .5, truth)
        np.testing.assert_allclose([half['zero_lag_cc_mean_trace'], half['projection_gain'],
                                    half['rms_ratio'], half['relative_l2'],
                                    half['mean_peak_amplitude_error_percent']], [1, .5, .5, .5, 50])
        self.assertAlmostEqual(half['reconstruction_snr_db'], 10 * np.log10(4))
        self.assertEqual(measure(truth, truth)['reconstruction_snr_db'], '+inf')
        zero = measure(truth * 0, truth)
        self.assertEqual(zero['cc_undefined_traces'], 1)
        self.assertEqual(zero['zero_output_nonzero_truth_traces'], 1)
        self.assertEqual(zero['relative_l2'], 1)
        self.assertIsNone(zero['zero_lag_cc_mean_trace'])
        self.assertEqual(zero['reconstruction_snr_db'], 0)
        orthogonal = measure(np.ones_like(truth), truth)
        np.testing.assert_allclose([orthogonal['zero_lag_cc_mean_trace'], orthogonal['projection_gain'],
                                    orthogonal['rms_ratio'], orthogonal['relative_l2']], [0, 0, 1, np.sqrt(2)])
        self.assertIsNone(measure(truth, truth * 0)['relative_l2'])
        self.assertIsNone(snr_improvement(0, 1))
        self.assertEqual(snr_improvement(1, 0), '+inf')
        self.assertAlmostEqual(snr_improvement(10, 1), 10)
        with self.assertRaises(ValueError):
            measure(truth * np.nan, truth)


if __name__ == '__main__':
    unittest.main()
