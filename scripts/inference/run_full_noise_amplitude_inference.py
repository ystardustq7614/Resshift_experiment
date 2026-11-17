"""Complete the four intermediate noise amplitudes for the original 36 samples."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from scripts.preparation.prepare_control_inputs import digest
from scripts.inference.run_noise_amplitude_inference import SEED
from visualization.scripts.result_paths import saved_path

ROOT = Path(__file__).resolve().parents[2]
MIDDLE_ALPHAS = (0.125, 0.25, 0.5, 0.75)


def save_record(path, record):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def prepare(data_dir, output_dir):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    if output_dir.is_relative_to(data_dir):
        raise ValueError('Output must be outside the original source directory.')
    if output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite: {output_dir}')
    paths = [data_dir / f'test_{kind}.npy' for kind in ('x', 'y')]
    x, y = (np.load(p, mmap_mode='r', allow_pickle=False) for p in paths)
    if x.shape != y.shape or y.ndim != 3 or y.shape[0] == 0 or y.shape[1:] != (128, 4096):
        raise ValueError('Expected matching nonempty [sample,128,4096] source arrays.')
    if x.dtype != np.float16 or y.dtype != np.float16 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Expected finite original float16 arrays.')
    hashes = {str(p): digest(p) for p in paths}
    output_dir.mkdir(parents=True)
    cases = []
    for alpha in MIDDLE_ALPHAS:
        folder = output_dir / ('alpha_' + str(alpha).replace('.', 'p'))
        folder.mkdir()
        inputs = np.lib.format.open_memmap(folder / 'test_x.npy', mode='w+', dtype=np.float32, shape=y.shape)
        targets = np.lib.format.open_memmap(folder / 'test_y.npy', mode='w+', dtype=np.float32, shape=y.shape)
        for i in range(len(y)):
            signal = y[i].astype(np.float32)
            noise = x[i].astype(np.float32) - signal
            inputs[i] = signal + np.float32(alpha) * noise
            targets[i] = signal
        inputs.flush()
        targets.flush()
        del inputs, targets
        inputs, targets = (np.load(folder / f'test_{k}.npy', mmap_mode='r', allow_pickle=False) for k in ('x', 'y'))
        for i in range(len(y)):
            signal = y[i].astype(np.float32)
            noise = x[i].astype(np.float32) - signal
            np.testing.assert_array_equal(targets[i], signal)
            np.testing.assert_array_equal(inputs[i], signal + np.float32(alpha) * noise)
            assert np.isfinite(inputs[i]).all()
        cases.append({'alpha': alpha, 'folder': folder.name,
                      'files': {f'test_{k}.npy': digest(folder / f'test_{k}.npy') for k in ('x', 'y')}})
        print(f'Prepared alpha={alpha}: {len(y)} samples', flush=True)
    assert hashes == {str(p): digest(p) for p in paths}
    record = {'status': 'completed', 'original_sample_indices': list(range(len(y))),
              'shape': list(y.shape), 'dtype': 'float32', 'source_sha256': hashes,
              'formula': 'S=float32(Y); N=float32(X)-S; input=S+float32(alpha)*N; target=S',
              'normalization': 'original paired scale; no rescaling or clipping',
              'ssim_data_range': float(y.max()) - float(y.min()), 'cases': cases}
    save_record(output_dir / 'preparation.json', record)
    return record


def run(data_dir, output_dir, checkpoint):
    data_dir, output_dir, checkpoint = (Path(p).resolve() for p in (data_dir, output_dir, checkpoint))
    if output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite: {output_dir}')
    if output_dir.is_relative_to(data_dir):
        raise ValueError('Results must be outside the input directory.')
    prep_path = data_dir / 'preparation.json'
    prep = json.loads(prep_path.read_text(encoding='utf-8'))
    assert prep['status'] == 'completed' and prep['original_sample_indices'] == list(range(36))
    assert prep['shape'] == [36, 128, 4096]
    assert [c['alpha'] for c in prep['cases']] == list(MIDDLE_ALPHAS)
    prep['source_sha256'] = {str(saved_path(p)): h for p, h in prep['source_sha256'].items()}
    for path, checksum in prep['source_sha256'].items():
        assert digest(Path(path)) == checksum
    for case in prep['cases']:
        for name, checksum in case['files'].items():
            assert name in ('test_x.npy', 'test_y.npy')
            assert digest(data_dir / case['folder'] / name) == checksum
    validation = json.loads((ROOT / 'outputs/checkpoint_validation_20261112.json').read_text())
    checkpoint_hash = digest(checkpoint)
    assert checkpoint_hash == validation['sha256']
    endpoint_paths, endpoints = [], []
    config = None
    for alpha, name in ((0, 'clean_only'), (1, 'noisy_baseline')):
        folder = ROOT / 'outputs/weak_signal_controls_20261112' / name
        path = folder / 'evaluation_results.json'
        meta = json.loads(path.read_text(encoding='utf-8'))
        assert meta['status'] == 'completed' and meta['num_samples'] == 36
        assert meta['checkpoint_progress'] == {'epoch': 107, 'global_step': 1620}
        assert meta['seed'] == SEED and meta['precision'] == 'bf16'
        assert meta['diffusion_steps'] == 15 and meta['clip_denoised'] is False
        assert saved_path(meta['checkpoint']).resolve() == checkpoint
        current = (meta['model_config'], meta['diffusion_config'])
        if config is not None:
            assert current == config
        config = current
        endpoint_paths.append(path)
        for kind in ('inputs', 'targets', 'predictions', 'absolute_errors'):
            array_path = folder / meta[kind + '_path']
            array = np.load(array_path, mmap_mode='r', allow_pickle=False)
            assert array.shape == (36, 128, 4096) and np.isfinite(array).all()
            if kind == 'targets' or (kind == 'inputs' and alpha == 0):
                original = np.load(next(p for p in prep['source_sha256'] if Path(p).name == 'test_y.npy'), mmap_mode='r')
                np.testing.assert_array_equal(array, original)
            if kind == 'inputs' and alpha == 1:
                original = np.load(next(p for p in prep['source_sha256'] if Path(p).name == 'test_x.npy'), mmap_mode='r')
                np.testing.assert_array_equal(array, original)
            if kind == 'absolute_errors':
                prediction = np.load(folder / meta['predictions_path'], mmap_mode='r')
                target = np.load(folder / meta['targets_path'], mmap_mode='r')
                for i in range(36):
                    np.testing.assert_array_equal(array[i], np.abs(prediction[i] - target[i].astype(np.float32)))
            endpoint_paths.append(array_path)
        endpoints.append({'alpha': alpha, 'status': 'completed', 'reused': True, 'result': str(path)})
    ledger = json.loads((ROOT / 'outputs/weak_signal_controls_20261112/analysis_20261112.json').read_text(encoding='utf-8'))['source_sha256']
    for path in endpoint_paths:
        key = str(path.relative_to(ROOT))
        if key in ledger:
            assert digest(path) == ledger[key]
        else:
            # Older ledgers omit absolute-error arrays, verified directly above.
            assert path.name.endswith('_absolute_errors.npy')
    source_hashes = {str(p): digest(p) for p in endpoint_paths}
    source_hashes.update(prep['source_sha256'])
    source_hashes[str(prep_path)] = digest(prep_path)
    evaluator = ROOT / 'scripts/inference/evaluate_das.py'
    source_hashes[str(evaluator)] = digest(evaluator)
    source_hashes[str(Path(__file__).resolve())] = digest(Path(__file__))
    output_dir.mkdir(parents=True)
    manifest = output_dir / 'run.json'
    state = {'status': 'running', 'conclusions_valid': False,
             'analysis_status': 'awaiting_all_inference_and_new_analysis',
             'original_sample_indices': list(range(36)), 'seed': SEED, 'precision': 'bf16',
             'diffusion_steps': 15, 'clip_denoised': False, 'checkpoint': str(checkpoint),
             'checkpoint_sha256': checkpoint_hash, 'preparation': str(prep_path),
             'seed_scheme': 'same sequential RNG stream in original sample 0-35 order for every alpha',
             'cases': endpoints, 'source_sha256': source_hashes}
    save_record(manifest, state)
    started = time.perf_counter()
    try:
        for prepared in prep['cases']:
            alpha, name = prepared['alpha'], prepared['folder']
            folder = output_dir / name
            folder.mkdir()
            result = folder / 'evaluation_results.json'
            command = [sys.executable, '-X', 'utf8', '-B', '-u',
                       '-m', 'scripts.inference.evaluate_das',
                       '--checkpoint', str(checkpoint), '--data-dir', str(data_dir / name),
                       '--output', str(result), '--device', 'cuda', '--precision', 'bf16',
                       '--seed', str(SEED), '--ssim-data-range', str(prep['ssim_data_range'])]
            case = {'alpha': alpha, 'status': 'running', 'reused': False, 'result': str(result),
                    'command': command, 'log': str(folder / 'inference.log')}
            state['cases'].append(case)
            save_record(manifest, state)
            print(f'Starting alpha={alpha}; 36 samples; log={case["log"]}', flush=True)
            with (folder / 'inference.log').open('xb') as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, 'PYTHONUTF8': '1'}, check=True)
            meta = json.loads(result.read_text(encoding='utf-8'))
            assert meta['status'] == 'completed' and meta['num_samples'] == 36
            assert meta['seed'] == SEED and meta['precision'] == 'bf16'
            assert meta['diffusion_steps'] == 15 and meta['clip_denoised'] is False
            assert (meta['model_config'], meta['diffusion_config']) == config
            for kind in ('inputs', 'targets', 'predictions', 'absolute_errors'):
                array = np.load(folder / meta[kind + '_path'], mmap_mode='r', allow_pickle=False)
                assert array.shape == (36, 128, 4096) and array.dtype == np.float32 and np.isfinite(array).all()
                if kind in ('inputs', 'targets'):
                    source = data_dir / name / ('test_x.npy' if kind == 'inputs' else 'test_y.npy')
                    np.testing.assert_array_equal(array, np.load(source, mmap_mode='r'))
            previous_folder = ROOT / 'outputs/noise_amplitude_sweep_20261113' / name
            previous = json.loads((previous_folder / 'evaluation_results.json').read_text())
            prediction = np.load(folder / meta['predictions_path'], mmap_mode='r')
            target = np.load(folder / meta['targets_path'], mmap_mode='r')
            absolute_error = np.load(folder / meta['absolute_errors_path'], mmap_mode='r')
            for i in range(36):
                np.testing.assert_array_equal(absolute_error[i], np.abs(prediction[i] - target[i]))
            np.testing.assert_array_equal(prediction[0:1], np.load(previous_folder / previous['predictions_path'], mmap_mode='r'))
            case.update(status='completed', elapsed_seconds=meta['elapsed_seconds'],
                        sample0_matches_previous=True,
                        output_sha256={kind: digest(folder / meta[kind + '_path']) for kind in ('inputs', 'targets', 'predictions', 'absolute_errors')})
            save_record(manifest, state)
            print(f'Completed alpha={alpha}; 36/36; sample0 matches previous.', flush=True)
        assert len(state['cases']) == 6 and all(c['status'] == 'completed' for c in state['cases'])
        assert source_hashes == {p: digest(Path(p)) for p in source_hashes}
        assert digest(checkpoint) == checkpoint_hash
        for prepared in prep['cases']:
            for name, checksum in prepared['files'].items():
                assert digest(data_dir / prepared['folder'] / name) == checksum
        state['status'] = 'completed'
        state['inference_integrity_checks'] = 'passed'
    except (Exception, KeyboardInterrupt) as error:
        state.update(status='failed', error=f'{type(error).__name__}: {error}')
        if state['cases'][-1]['status'] == 'running':
            state['cases'][-1]['status'] = 'failed'
        raise
    finally:
        state['elapsed_seconds'] = time.perf_counter() - started
        save_record(manifest, state)
    print(f'All 36 samples x six conditions available; fresh analysis pending: {manifest}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/dataset')
    parser.add_argument('--prepared-dir', type=Path, default=ROOT / 'data/noise_amplitude_sweep_all36')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/noise_amplitude_sweep_all36_20261113')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'runs/das_4gpu/checkpoints/last.pt')
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite: {args.output_dir}')
    if not args.prepared_dir.exists():
        prepare(args.data_dir, args.prepared_dir)
    run(args.prepared_dir, args.output_dir, args.checkpoint)
