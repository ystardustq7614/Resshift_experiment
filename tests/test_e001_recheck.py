"""V5 recheck: real scheduler/analysis handoff and complete source rows."""
import json
import unittest
from unittest.mock import patch

import test_e001_acceptance as acceptance
from scripts.inference import run_recovery_boundary as runner
from scripts.analysis import analyze_recovery_boundary as analysis
from scripts.preparation.prepare_control_inputs import digest


class E001Recheck(unittest.TestCase):
    def setUp(self):
        self.case = acceptance.E001Acceptance()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        # One completed new alpha is enough to exercise the actual final analysis.
        self.case.config['queue']['mandatory_alphas'] = [2.0]
        self.case.config['queue']['candidate_pool'] = []
        self.case.write_json(self.case.cfg, self.case.config)

    def run_real_analysis(self):
        case = self.case
        output = case.root / 'output'
        with patch.object(runner, 'ROOT', case.root), \
                patch.object(runner.subprocess, 'run', side_effect=case.evaluator):
            record = runner.run_scheduler(case.cfg, case.prepared, output)
        self.assertEqual(record['analysis']['status'], 'completed')
        self.assertTrue(record['analysis']['conclusions_valid'])
        self.assertEqual(record['analysis']['analysis_json_sha256'], digest(output / 'analysis/analysis.json'))
        self.assertEqual(len(analysis.load_metrics_csv(output / 'analysis/per_sample.csv')), 27)
        return output

    def test_real_scheduler_analysis_handoff(self):
        self.run_real_analysis()

    def test_analysis_rejects_changed_historical_metrics(self):
        output = self.run_real_analysis()
        history = self.case.root / 'history.csv'
        rows = analysis.load_metrics_csv(history)
        rows[0]['projection_gain'] += 0.25
        analysis.save_metrics_csv(history, rows)
        # run.json still records the original historical CSV SHA-256.
        with self.assertRaises(ValueError):
            analysis.run_analysis(output, self.case.root / 'changed_history_analysis')

    def test_analysis_requires_complete_unique_sample_keys(self):
        output = self.run_real_analysis()
        run_path = output / 'run.json'
        record = json.loads(run_path.read_text(encoding='utf-8'))
        metrics = output / record['cases'][0]['folder'] / 'metrics.csv'
        rows = analysis.load_metrics_csv(metrics)
        rows[1] = dict(rows[0])  # Same row count; one sample/window key is now missing.
        analysis.save_metrics_csv(metrics, rows)
        record['cases'][0]['files']['metrics.csv'] = digest(metrics)
        self.case.write_json(run_path, record)
        with self.assertRaises(ValueError):
            analysis.run_analysis(output, self.case.root / 'duplicate_key_analysis')


if __name__ == '__main__':
    unittest.main()
