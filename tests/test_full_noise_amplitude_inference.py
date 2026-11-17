import tempfile
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.preparation.prepare_control_inputs import digest
from scripts.inference import run_full_noise_amplitude_inference as runner
from scripts.inference.run_full_noise_amplitude_inference import prepare, MIDDLE_ALPHAS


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

    def test_run_uses_module_and_repository_cwd_and_stops_without_overwriting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / 'prepared'
            data.mkdir()
            checkpoint = root / 'toy.pt'
            checkpoint.write_bytes(b'toy checkpoint; never loaded')
            evaluator = root / 'scripts/inference/evaluate_das.py'
            evaluator.parent.mkdir(parents=True)
            evaluator.write_bytes(b'toy evaluator; never executed')
            source_hashes = {}
            for kind in ('x', 'y'):
                path = root / f'test_{kind}.npy'
                path.write_bytes(kind.encode())
                source_hashes[str(path)] = digest(path)
            cases = []
            for alpha in MIDDLE_ALPHAS:
                folder = data / ('alpha_' + str(alpha).replace('.', 'p'))
                folder.mkdir()
                for kind in ('x', 'y'):
                    (folder / f'test_{kind}.npy').write_bytes(kind.encode())
                cases.append({'alpha': alpha, 'folder': folder.name,
                              'files': {p.name: digest(p) for p in folder.iterdir()}})
            (data / 'preparation.json').write_text(json.dumps({
                'status': 'completed', 'original_sample_indices': list(range(36)),
                'shape': [36, 128, 4096], 'source_sha256': source_hashes,
                'cases': cases, 'ssim_data_range': 0.25,
            }))
            outputs = root / 'outputs'
            outputs.mkdir()
            (outputs / 'checkpoint_validation_20261112.json').write_text(
                json.dumps({'sha256': digest(checkpoint)}))
            ledger = {}
            arrays = {}
            for name, input_value in (('clean_only', .25), ('noisy_baseline', .5)):
                folder = outputs / 'weak_signal_controls_20261112' / name
                folder.mkdir(parents=True)
                meta = {'status': 'completed', 'num_samples': 36,
                        'checkpoint_progress': {'epoch': 107, 'global_step': 1620},
                        'seed': runner.SEED, 'precision': 'bf16', 'diffusion_steps': 15,
                        'clip_denoised': False, 'checkpoint': str(checkpoint),
                        'model_config': {'toy': True}, 'diffusion_config': {'toy': True}}
                for kind, value in (('inputs', input_value), ('targets', .25),
                                    ('predictions', .25), ('absolute_errors', 0)):
                    path = folder / (kind + '.npy')
                    path.write_bytes(kind.encode())
                    meta[kind + '_path'] = path.name
                    ledger[str(path.relative_to(root))] = digest(path)
                    # Broadcast toy values satisfy the fixed shape without allocating formal arrays.
                    arrays[path] = np.broadcast_to(np.float32(value), (36, 128, 4096))
                path = folder / 'evaluation_results.json'
                path.write_text(json.dumps(meta))
                ledger[str(path.relative_to(root))] = digest(path)
            (outputs / 'weak_signal_controls_20261112/analysis_20261112.json').write_text(
                json.dumps({'source_sha256': ledger}))
            arrays[root / 'test_x.npy'] = np.broadcast_to(np.float32(.5), (36, 128, 4096))
            arrays[root / 'test_y.npy'] = np.broadcast_to(np.float32(.25), (36, 128, 4096))
            output = root / 'result'
            damaged = data / cases[0]['folder'] / 'test_x.npy'
            with patch.object(runner, 'ROOT', root), \
                 patch.object(runner.np, 'load', side_effect=lambda path, **kwargs: arrays[Path(path)]), \
                 patch.object(runner.subprocess, 'run',
                              side_effect=subprocess.CalledProcessError(1, 'toy')) as launch:
                damaged.write_bytes(b'changed input')
                with self.assertRaises(AssertionError):
                    runner.run(data, output, checkpoint)
                launch.assert_not_called()
                self.assertFalse(output.exists())
                damaged.write_bytes(b'x')
                with self.assertRaises(subprocess.CalledProcessError):
                    runner.run(data, output, checkpoint)
                self.assertEqual(launch.call_count, 1)
                self.assertEqual(launch.call_args.args[0], [
                    sys.executable, '-X', 'utf8', '-B', '-u', '-m', 'scripts.inference.evaluate_das',
                    '--checkpoint', str(checkpoint), '--data-dir', str(data / cases[0]['folder']),
                    '--output', str(output / cases[0]['folder'] / 'evaluation_results.json'),
                    '--device', 'cuda', '--precision', 'bf16', '--seed', str(runner.SEED),
                    '--ssim-data-range', '0.25',
                ])
                self.assertEqual(launch.call_args.kwargs['cwd'], root)
                self.assertTrue(launch.call_args.kwargs['check'])
                manifest = output / 'run.json'
                before = manifest.read_bytes()
                state = json.loads(before)
                self.assertEqual(state['status'], 'failed')
                self.assertEqual([c['status'] for c in state['cases']], ['completed', 'completed', 'failed'])
                self.assertFalse((output / cases[1]['folder']).exists())
                with self.assertRaises(FileExistsError):
                    runner.run(data, output, checkpoint)
                self.assertEqual(manifest.read_bytes(), before)
                self.assertEqual(launch.call_count, 1)


if __name__ == '__main__':
    unittest.main()
