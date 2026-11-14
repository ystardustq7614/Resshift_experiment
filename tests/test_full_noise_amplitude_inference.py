import tempfile
import unittest
from pathlib import Path

import numpy as np

from prepare_control_inputs import digest
from run_full_noise_amplitude_inference import prepare, MIDDLE_ALPHAS


class FullPreparationTests(unittest.TestCase):
    def test_all_samples_preserve_order_scale_source_and_existing_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            source.mkdir()
            truth = np.full((2, 128, 4096), .25, dtype=np.float16)
            truth[1] = -.125
            noisy = truth + np.float16(.0625)
            np.save(source / 'test_x.npy', noisy)
            np.save(source / 'test_y.npy', truth)
            before = [digest(p) for p in sorted(source.glob('*.npy'))]
            output = root / 'prepared'
            record = prepare(source, output)
            self.assertEqual(record['original_sample_indices'], [0, 1])
            self.assertEqual([c['alpha'] for c in record['cases']], list(MIDDLE_ALPHAS))
            for case in record['cases']:
                folder = output / case['folder']
                actual = np.load(folder / 'test_x.npy')
                target = np.load(folder / 'test_y.npy')
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_array_equal(target, truth.astype(np.float32))
                np.testing.assert_array_equal(actual, truth.astype(np.float32) + np.float32(case['alpha']) * (noisy.astype(np.float32) - truth.astype(np.float32)))
            self.assertEqual(before, [digest(p) for p in sorted(source.glob('*.npy'))])
            with self.assertRaises(FileExistsError):
                prepare(source, output)
            with self.assertRaises(ValueError):
                prepare(source, source / 'bad')


if __name__ == '__main__':
    unittest.main()
