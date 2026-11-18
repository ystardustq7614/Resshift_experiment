"""Independent E001 acceptance; production failures remain failing assertions."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.inference import run_recovery_boundary as runner
from scripts.analysis import analyze_recovery_boundary as analysis
from scripts.preparation.prepare_control_inputs import digest


class E001Acceptance(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.shape = (3, 2, 8)
        self.y = np.linspace(-1, 1, np.prod(self.shape)).reshape(self.shape).astype(np.float16)
        self.x = (self.y + np.float16(0.1)).astype(np.float16)
        self.thresholds = np.array([1.25, 2.5, 5.0])[:, None, None]
        source = self.root / 'source'
        source.mkdir()
        for name, array in [('test_x.npy', self.x), ('test_y.npy', self.y)]:
            np.save(source / name, array)
        ckpt = self.root / 'dummy.pt'
        ckpt.write_bytes(b'test fixture, never loaded')
        source_hashes = {str(p): digest(p) for p in source.glob('*.npy')}
        self.hist_analysis = self.root / 'historical_analysis.json'
        self.write_json(self.hist_analysis, {'status': 'completed', 'conclusions_valid': True})
        hist_run = self.root / 'historical_run.json'
        self.write_json(hist_run, {'checkpoint_sha256': digest(ckpt), 'source_sha256': source_hashes})
        windows = {name: {'start': start, 'end': 8, 'time_start_s': start / 400,
                          'time_stop_s': 8 / 400}
                   for name, start in [('full', 0), ('tail', 4), ('last', 6)]}
        self.config = {
            'experiment_id': 'E001_TEST',
            'dataset': {'data_dir': str(source), 'shape': list(self.shape), 'num_samples': 3},
            'checkpoint': {'path': str(ckpt), 'sha256': digest(ckpt)},
            'inference': {'module': 'scripts.inference.evaluate_das', 'device': 'cuda',
                          'precision': 'bf16', 'seed': 20261027},
            'historical_results': {'run_json': str(hist_run), 'analysis_json': str(self.hist_analysis),
                                   'conditions_csv': str(self.root / 'history.csv'),
                                   'historical_alphas': [0.0, 1.0]},
            'windows': windows,
            'queue': {'mandatory_alphas': [2.0, 0.625, 4.0, 0.375],
                      'candidate_pool': [1.5, 3.0, 6.0, 8.0],
                      'candidate_intervals': {'1.5': [1, 2], '3.0': [2, 4], '6.0': [4, 8]},
                      'max_total_new_alphas': 8, 'max_additional_alphas': 4,
                      'probe_alpha': 8.0, 'probe_trigger_alpha': 4.0},
            'budget': {'total_budget_minutes': 240, 'analysis_reserve_minutes': 45,
                       'first_alpha_estimate_minutes': 22, 'cycle_safety_multiplier': 1.25},
        }
        self.cfg = self.root / 'config.json'
        self.prepared = self.root / 'prepared'
        self.prepared.mkdir()
        self.case_alphas = {}
        cases = []
        for alpha in self.config['queue']['mandatory_alphas'] + self.config['queue']['candidate_pool']:
            folder = runner.format_alpha_folder(alpha)
            case = self.prepared / folder
            case.mkdir()
            self.case_alphas[folder] = alpha
            np.save(case / 'test_x.npy', self.input_at(alpha))
            np.save(case / 'test_y.npy', self.y.astype(np.float32))
            cases.append({'alpha': alpha, 'folder': folder,
                          'files': {p.name: digest(p) for p in case.glob('*.npy')}})
        self.write_json(self.prepared / 'preparation.json', {
            'status': 'completed', 'shape': list(self.shape), 'source_sha256': source_hashes,
            'formula': 'S=float32(Y); N=float32(X)-S; input=S+float32(alpha)*N; target=S',
            'ssim_data_range': 2.0, 'cases': cases})
        history = []
        for alpha in [0.0, 1.0]:
            history.extend(analysis.compute_window_metrics_for_arrays(
                self.input_at(alpha), self.y, self.prediction_at(alpha), windows, alpha))
        analysis.save_metrics_csv(self.root / 'history.csv', history)
        self.executed = []
        self.write_json(self.cfg, self.config)

    @staticmethod
    def write_json(path, data):
        path.write_text(json.dumps(data), encoding='utf-8')

    def input_at(self, alpha):
        y = self.y.astype(np.float32)
        return y + np.float32(alpha) * (self.x.astype(np.float32) - y)

    def prediction_at(self, alpha):
        return (self.y * (1 - alpha / self.thresholds)).astype(np.float32)

    def evaluator(self, cmd, **kwargs):
        case = Path(cmd[cmd.index('--data-dir') + 1])
        alpha = self.case_alphas[case.name]
        self.executed.append(alpha)
        output = Path(cmd[cmd.index('--output') + 1])
        arrays = {'inputs_path': self.input_at(alpha), 'targets_path': self.y.astype(np.float32),
                  'predictions_path': self.prediction_at(alpha)}
        arrays['absolute_errors_path'] = np.abs(arrays['predictions_path'] - arrays['targets_path'])
        record = {'status': 'completed'}
        for key, array in arrays.items():
            filename = key.replace('_path', '.npy')
            np.save(output.parent / filename, array)
            record[key] = filename
        self.write_json(output, record)

    def run_fixture(self, evaluator=None, **kwargs):
        self.write_json(self.cfg, self.config)
        with patch.object(runner, 'ROOT', self.root), \
                patch.object(runner.subprocess, 'run', side_effect=evaluator or self.evaluator), \
                patch.object(runner, 'run_analysis') as final_analysis:
            result = runner.run_scheduler(self.cfg, self.prepared, self.root / 'output', **kwargs)
        return result, final_analysis

    def test_v3_eight_unique_alphas(self):
        result, _ = self.run_fixture()
        self.assertEqual(self.executed[:4], [2.0, 0.625, 4.0, 0.375])
        self.assertEqual(len(self.executed), 8)
        self.assertEqual(len(set(self.executed)), 8)
        self.assertEqual(set(result['completed_alphas']), set(self.case_alphas.values()))

    def test_v3_full_cycle_budget(self):
        self.config['budget'].update(total_budget_minutes=46, first_alpha_estimate_minutes=0.1)
        clock = [0.0]
        compute = runner.compute_window_metrics_for_arrays

        def evaluator(*args, **kwargs):
            self.evaluator(*args, **kwargs)
            clock[0] += 10

        def metrics(*args, **kwargs):
            rows = compute(*args, **kwargs)
            clock[0] += 30
            return rows

        with patch.object(runner.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(runner, 'compute_window_metrics_for_arrays', side_effect=metrics):
            result, _ = self.run_fixture(evaluator)
        self.assertEqual(self.executed, [2.0])
        self.assertEqual(result['stop_reason'], 'budget_exhausted')

    def test_v3_budget_override_recorded(self):
        result, _ = self.run_fixture(budget_minutes=200)
        self.assertEqual(result['config']['budget']['total_budget_minutes'], 200)

    def test_v4_invalid_prediction_records_failure_and_finalizes(self):
        def evaluator(cmd, **kwargs):
            self.evaluator(cmd, **kwargs)
            output = Path(cmd[cmd.index('--output') + 1])
            np.save(output.parent / 'predictions.npy', np.zeros((3, 2, 7)))

        result, final_analysis = self.run_fixture(evaluator)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(self.executed, [2.0])
        self.assertEqual(result['completed_alphas'], [])
        self.assertTrue((self.root / 'output/run.json').is_file())
        final_analysis.assert_not_called()

    def test_v3_saved_target_must_match_prepared(self):
        def evaluator(cmd, **kwargs):
            self.evaluator(cmd, **kwargs)
            output = Path(cmd[cmd.index('--output') + 1])
            np.save(output.parent / 'targets.npy', self.y.astype(np.float32) + 1)

        result, _ = self.run_fixture(evaluator)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(self.executed, [2.0])

    def test_v5_independent_analysis_rejects_invalid_history(self):
        self.write_json(self.hist_analysis, {'status': 'invalidated', 'conclusions_valid': False})
        results = self.root / 'results'
        results.mkdir()
        self.write_json(results / 'run.json', {'status': 'completed', 'config': self.config, 'cases': []})
        with self.assertRaises(ValueError):
            analysis.run_analysis(results, self.root / 'analysis')

    def test_v5_distinct_windows_zero_energy_and_transitions(self):
        y = np.tile(np.array([1, -1, 2, -2, 3, -3, 4, -4]), (2, 1))[None].astype(float)
        pred = y.copy()
        pred[:, :, 4:6] = 0
        pred[:, :, 6:] *= -1
        rows = analysis.compute_window_metrics_for_arrays(y, y, pred, self.config['windows'], 0)
        by_region = {r['region']: r for r in rows}
        self.assertAlmostEqual(by_region['last']['relative_l2'], 2)
        self.assertAlmostEqual(by_region['tail']['relative_l2'], np.sqrt(73 / 25))
        self.assertAlmostEqual(by_region['full']['relative_l2'], np.sqrt(73 / 30))
        zeros = analysis.compute_window_metrics_for_arrays(y, np.zeros_like(y), pred,
                                                          self.config['windows'], 1)
        self.assertTrue(all(r['relative_l2'] is None for r in zeros))
        transitions = []
        for alpha, l2 in [(0, .1), (1, 1.2), (2, .5)]:
            transitions.append(dict(rows[0], alpha=alpha, relative_l2=l2,
                                    relative_l2_ge1=int(l2 >= 1), input_snr_db=10 - alpha))
        intervals = analysis.compute_crossing_intervals(transitions)
        self.assertEqual([(r['transition_type'], r['alpha_left'], r['alpha_right']) for r in intervals],
                         [('crossing', 0, 1), ('fallback', 1, 2)])
        self.assertTrue(all(r['is_monotonic'] == 0 for r in intervals))


if __name__ == '__main__':
    unittest.main()
