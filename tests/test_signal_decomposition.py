import unittest

import numpy as np

from visualization.scripts.plot_signal_decomposition import (
    decomposition_figure, neighbors_figure, plt,
)


class SignalDecompositionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.x = rng.normal(size=(128, 4096)).astype(np.float16)
        self.y = rng.normal(size=(128, 4096)).astype(np.float16)
        self.p = rng.normal(size=(128, 4096)).astype(np.float32)

    def check_panel(self, ax, expected, start, stop):
        # Ignore only the separately drawn horizontal zero reference line.
        self.assertEqual(len(ax.lines), 3)
        for line, values in zip(ax.lines[:2], expected):
            np.testing.assert_array_equal(line.get_xdata(), np.arange(start, stop) / 400)
            np.testing.assert_array_equal(line.get_ydata(), values)
        np.testing.assert_array_equal(ax.lines[2].get_ydata(), [0, 0])

    def test_decomposition_uses_signed_residual_and_exact_source_samples(self):
        before = [a.copy() for a in (self.x, self.y, self.p)]
        fig = decomposition_figure(self.x, self.y, self.p, sample=6, channel=28,
                                   start=1000, stop=1400, figure_id="A1")
        try:
            x, y, p = (a[28, 1000:1400].astype(np.float64) for a in before)
            self.assertEqual(len(fig.axes), 3)
            for ax, values in zip(fig.axes, ((x, y), (p, y), (x - y, p - y))):
                self.check_panel(ax, values, 1000, 1400)
            residual = fig.axes[2].lines[1].get_ydata()
            self.assertTrue((residual < 0).any() and (residual > 0).any())
            self.assertNotEqual(fig.axes[2].lines[0].get_linestyle(),
                                fig.axes[2].lines[1].get_linestyle())
            for actual, original in zip((self.x, self.y, self.p), before):
                np.testing.assert_array_equal(actual, original)
        finally:
            plt.close(fig)

    def test_neighbors_have_correct_channel_order_and_column_shared_limits(self):
        channels = [88, 89, 90, 91, 92]
        fig = neighbors_figure(self.x, self.y, self.p, sample=12, channels=channels,
                               start=700, stop=1100, figure_id="B2")
        try:
            self.assertEqual(len(fig.axes), 10)
            for row, channel in enumerate(channels):
                x, y, p = (a[channel, 700:1100].astype(np.float64) for a in (self.x, self.y, self.p))
                for col, values in enumerate(((p, y), (x - y, p - y))):
                    ax = fig.axes[2 * row + col]
                    self.check_panel(ax, values, 700, 1100)
                    self.assertEqual(ax.get_ylim(), fig.axes[col].get_ylim())
                    self.assertIn(str(channel), ax.get_title(loc="left"))
            x, y, p = (a[channels, 700:1100].astype(np.float64) for a in (self.x, self.y, self.p))
            for col, values in enumerate(((p, y), (x - y, p - y))):
                expected = max(float(np.abs(a).max()) for a in values) * 1.08
                self.assertEqual(fig.axes[col].get_ylim(), (-expected, expected))
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
