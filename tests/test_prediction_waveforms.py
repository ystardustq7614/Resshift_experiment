import unittest

import numpy as np

from visualization.scripts.plot_prediction_waveforms import waveform_figure, plt


class PredictionWaveformTests(unittest.TestCase):
    def test_exact_traces_absolute_error_and_original_time_in_both_windows(self):
        truth = np.sin(np.arange(4096) / 20).astype(np.float16)
        prediction = truth.astype(np.float32) + np.linspace(-0.3, 0.3, 4096, dtype=np.float32)
        before = (prediction.copy(), truth.copy())
        for start, stop in ((0, 4096), (400, 800)):
            fig = waveform_figure(prediction, truth, sample_index=3, time_samples=(start, stop))
            try:
                ax = fig.axes[0]
                pred, target = prediction[start:stop].astype(np.float64), truth[start:stop].astype(np.float64)
                self.assertEqual(len(ax.lines), 3)
                for line, values in zip(ax.lines, (pred, target, np.abs(pred - target))):
                    np.testing.assert_array_equal(line.get_xdata(), np.arange(start, stop) / 400)
                    np.testing.assert_array_equal(line.get_ydata(), values)
                self.assertTrue((ax.lines[2].get_ydata() >= 0).all())
                np.testing.assert_array_equal(prediction, before[0])
                np.testing.assert_array_equal(truth, before[1])
            finally:
                plt.close(fig)

    def test_invalid_trace_and_window_are_rejected(self):
        trace = np.zeros(4096)
        for window in ((-1, 400), (400, 400), (400, 5000)):
            with self.assertRaises(ValueError):
                waveform_figure(trace, trace, sample_index=0, time_samples=window)
        trace[1] = np.nan
        with self.assertRaises(ValueError):
            waveform_figure(trace, trace, sample_index=0, time_samples=(0, 400))

    def test_selected_channel_is_labeled_correctly(self):
        trace = np.zeros(4096)
        fig = waveform_figure(trace, trace, sample_index=6,
                              time_samples=(1100, 1300), channel_index=28)
        try:
            self.assertIn("Channel 28", fig.axes[0].get_title())
            np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(),
                                          np.arange(1100, 1300) / 400)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
