import unittest
import numpy as np
from scripts.analysis.analyze_full_noise_amplitude_sweep import aggregate, METRICS


class AggregationTests(unittest.TestCase):
    def test_sample_mean_sd_and_infinite_snr(self):
        rows=[{k:v for k in METRICS} for v in (1.,3.,5.)]
        for r in rows:
            r['input_snr_db']='+inf'
            r['snr_improvement_db']=None
        result=aggregate(rows)
        self.assertEqual(result['relative_l2']['mean'],3)
        self.assertEqual(result['relative_l2']['sd'],2)
        self.assertEqual(result['relative_l2']['finite_count'],3)
        self.assertEqual(result['input_snr_db']['mean'],'+inf')
        self.assertEqual(result['input_snr_db']['finite_count'],0)
        self.assertIsNone(result['snr_improvement_db']['mean'])
        self.assertIsNone(result['snr_improvement_db']['sd'])


if __name__=='__main__':
    unittest.main()
