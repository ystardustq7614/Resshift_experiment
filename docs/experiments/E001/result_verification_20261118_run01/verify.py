"""Read-only full-array and independent metric verification for this E001 run."""
import csv
import datetime
import json
from pathlib import Path

import numpy as np

from scripts.preparation.prepare_control_inputs import digest
from scripts.analysis.analyze_recovery_boundary import (
    load_metrics_csv, validate_metrics_primary_keys, compute_crossing_intervals,
)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def equal(actual, expected, label):
    if expected is None or expected == '':
        assert actual is None or actual == '', (label, actual, expected)
    elif isinstance(expected, str):
        assert actual == expected, (label, actual, expected)
    else:
        assert np.isclose(float(actual), expected, rtol=1e-11, atol=1e-12), (label, actual, expected)


def main():
    root = Path.cwd()
    evidence = Path(__file__).resolve().parent
    result_dir = root / 'outputs/experiments/E001/20261118_run01'
    run_path = result_dir / 'run.json'
    run_hash = digest(run_path)
    run = read_json(run_path)
    cfg = run['config']
    preflight = read_json(root / 'docs/experiments/E001/run_preparation_20261118/preflight.json')
    assert run['status'] == 'completed' and run['unexecuted_alphas'] == []
    assert len(run['cases']) == 8 and len(set(run['completed_alphas'])) == 8
    assert run['completed_alphas'][:4] == [2, .625, 4, .375]
    assert set(run['completed_alphas']) == {2, .625, 4, .375, 1.5, 3, 6, 8}
    assert datetime.datetime.fromisoformat(run['end_time']) < datetime.datetime.fromisoformat(run['deadline_time'])
    assert digest(Path(run['config_path'])) == preflight['config_sha256']
    assert read_json(Path(run['config_path'])) == cfg
    for name, expected in preflight['code_sha256'].items():
        assert digest(root / name) == expected, name
    assert digest(Path(run['checkpoint_path'])) == run['checkpoint_sha256'] == preflight['checkpoint_sha256']
    source = root / cfg['dataset']['data_dir']
    for name, expected in run['source_sha256'].items():
        assert digest(source / name) == expected == preflight['source_sha256'][name]
    prep_dir = Path(run['prepared_dir'])
    assert digest(prep_dir / 'preparation.json') == run['preparation_json_sha256'] == preflight['preparation_json_sha256']
    prep = read_json(prep_dir / 'preparation.json')
    prep_cases = {c['alpha']: c for c in prep['cases']}
    for name in ['run_json', 'analysis_json', 'conditions_csv']:
        assert digest(Path(run['historical_sources'][name + '_path'])) == run['historical_sources'][name + '_sha256']
    hist_analysis = read_json(Path(run['historical_sources']['analysis_json_path']))
    assert hist_analysis['status'] == 'completed' and hist_analysis['conclusions_valid'] is True
    x = np.load(source / 'test_x.npy', mmap_mode='r', allow_pickle=False)
    y = np.load(source / 'test_y.npy', mmap_mode='r', allow_pickle=False)
    all_new = []
    file_hashes = {}
    verified_cases = []
    config_pair = None
    for case in run['cases']:
        alpha = case['alpha']
        folder = result_dir / case['folder']
        assert case['status'] == 'completed' and case['exit_code'] == 0
        for name, expected in case['files'].items():
            path = folder / name
            actual = digest(path)
            assert actual == expected, str(path)
            file_hashes[str(path.relative_to(root))] = actual
        meta = read_json(folder / 'evaluation_results.json')
        assert meta['status'] == 'completed' and meta['num_samples'] == 36
        assert meta['checkpoint_progress'] == {'epoch': 107, 'global_step': 1620}
        assert meta['precision'] == 'bf16' and meta['diffusion_steps'] == 15
        assert meta['seed'] == 20261027 and meta['clip_denoised'] is False
        assert [r['sample_index'] for r in meta['per_sample']] == list(range(36))
        assert meta['ssim_data_range'] == prep['ssim_data_range']
        pair = (meta['model_config'], meta['diffusion_config'])
        if config_pair is None:
            config_pair = pair
        assert pair == config_pair
        arrays = {k: np.load(folder / meta[k + '_path'], mmap_mode='r', allow_pickle=False)
                  for k in ['inputs', 'targets', 'predictions', 'absolute_errors']}
        for array in arrays.values():
            assert array.shape == (36, 128, 4096) and array.dtype == np.float32
            assert np.isfinite(array).all()
        for name, h in prep_cases[alpha]['files'].items():
            assert digest(prep_dir / case['folder'] / name) == h
        metric_rows = load_metrics_csv(folder / 'metrics.csv')
        validate_metrics_primary_keys(metric_rows, [alpha], list(cfg['windows']), list(range(36)), str(folder))
        lookup = {(r['sample_index'], r['region']): r for r in metric_rows}
        rmse_rows, total_error, total_signal = [], 0., 0.
        for i in range(36):
            truth = y[i].astype(np.float32)
            expected_input = truth + np.float32(alpha) * (x[i].astype(np.float32) - truth)
            np.testing.assert_array_equal(arrays['inputs'][i], expected_input)
            np.testing.assert_array_equal(arrays['targets'][i], truth)
            np.testing.assert_array_equal(arrays['absolute_errors'][i], np.abs(arrays['predictions'][i] - truth))
            for region, w in cfg['windows'].items():
                target = arrays['targets'][i, :, w['start']:w['end']].astype(np.float64)
                pred = arrays['predictions'][i, :, w['start']:w['end']].astype(np.float64)
                inp = arrays['inputs'][i, :, w['start']:w['end']].astype(np.float64)
                signal_ss = np.sum(target * target)
                error_ss = np.sum((pred - target)**2)
                noise_ss = np.sum((inp - target)**2)
                trace_product = np.sum(pred * target, axis=1)
                trace_energy = np.sum(pred * pred, axis=1) * np.sum(target * target, axis=1)
                valid = trace_energy > 0
                l2 = float(np.sqrt(error_ss / signal_ss)) if signal_ss else None
                expected = {'relative_l2': l2,
                            'projection_gain': float(np.sum(pred * target) / signal_ss) if signal_ss else None,
                            'zero_lag_cc_mean_trace': float(np.mean(trace_product[valid] / np.sqrt(trace_energy[valid]))) if valid.any() else None,
                            'cc_valid_traces': int(valid.sum()),
                            'input_snr_db': float(10 * np.log10(signal_ss / noise_ss)) if noise_ss else '+inf',
                            'input_noise_rms': float(np.sqrt(noise_ss / target.size)),
                            'truth_rms': float(np.sqrt(signal_ss / target.size)),
                            'relative_l2_ge1': int(l2 >= 1) if l2 is not None else None}
                row = lookup[(i, region)]
                for key, value in expected.items():
                    equal(row[key], value, (alpha, i, region, key))
                if region == 'full':
                    total_error += error_ss
                    total_signal += signal_ss
                    rmse = float(np.sqrt(error_ss / target.size))
                    rmse_rows.append(rmse)
                    equal(meta['per_sample'][i]['rmse'], rmse, (alpha, i, 'evaluator RMSE'))
                    equal(meta['per_sample'][i]['relative_l2'], l2, (alpha, i, 'evaluator L2'))
        equal(meta['metrics']['relative_l2_global'], float(np.sqrt(total_error / total_signal)), (alpha, 'global L2'))
        equal(meta['metrics']['rmse_global'], float(np.sqrt(total_error / arrays['targets'].size)), (alpha, 'global RMSE'))
        all_new.extend(metric_rows)
        verified_cases.append({'alpha': alpha, 'array_samples_checked': 36, 'metric_rows_recomputed': len(metric_rows)})
        del arrays
        print(f'alpha={alpha}: 7 hashes, 36 complete arrays/formulas, 108 independently recomputed metric rows passed', flush=True)
    analysis_dir = result_dir / 'analysis'
    assert digest(analysis_dir / 'analysis.json') == run['analysis']['analysis_json_sha256']
    meta_analysis = read_json(analysis_dir / 'analysis.json')
    assert meta_analysis['status'] == 'completed' and meta_analysis['conclusions_valid'] is True
    historical = load_metrics_csv(Path(run['historical_sources']['conditions_csv_path']))
    merged = historical + all_new
    actual = load_metrics_csv(analysis_dir / 'per_sample.csv')
    alphas = sorted(set(cfg['historical_results']['historical_alphas'] + run['completed_alphas']))
    validate_metrics_primary_keys(actual, alphas, list(cfg['windows']), list(range(36)), 'final per_sample')
    key = lambda r: (r['alpha'], r['region'], r['sample_index'])
    assert sorted(merged, key=key) == sorted(actual, key=key)
    assert len(actual) == 1512
    summary = read_csv(analysis_dir / 'summary.csv')
    assert len(summary) == 42
    baseline = {(r['region'], r['sample_index']) for r in actual if r['alpha'] == 0 and r['relative_l2_ge1'] == 1}
    for row in summary:
        group = [r for r in actual if r['alpha'] == float(row['alpha']) and r['region'] == row['region']]
        assert int(row['total_samples']) == 36
        for field, src in [('median_cc', 'zero_lag_cc_mean_trace'), ('median_gain', 'projection_gain'), ('median_relative_l2', 'relative_l2')]:
            equal(row[field], float(np.median([r[src] for r in group if r[src] is not None])), (row['alpha'], row['region'], field))
        equal(row['median_input_snr_db'], '+inf' if float(row['alpha']) == 0 else float(np.median([r['input_snr_db'] for r in group])), 'summary SNR')
        assert int(row['valid_samples']) == sum(r['relative_l2'] is not None for r in group)
        assert int(row['crossing_count']) == sum(r['relative_l2_ge1'] == 1 for r in group)
        assert int(row['net_crossing_count']) == sum(r['relative_l2_ge1'] == 1 and (r['region'], r['sample_index']) not in baseline for r in group)
    crossings = read_csv(analysis_dir / 'crossing_intervals.csv')
    expected_crossings = compute_crossing_intervals(actual)
    assert len(crossings) == len(expected_crossings) == 108
    assert {(int(r['sample_index']), r['region']) for r in crossings} == {(i, region) for i in range(36) for region in cfg['windows']}
    for a, b in zip(crossings, expected_crossings):
        for col, value in b.items():
            if col in a:
                equal(a[col], value, ('crossing', col))
    artifact_hashes = {}
    for name in ['per_sample.csv', 'summary.csv', 'crossing_intervals.csv', 'metric_curves.png', 'input_snr_curves.png', 'analysis.json', 'report.md']:
        path = analysis_dir / name
        assert path.is_file() and path.stat().st_size > 0
        artifact_hashes[name] = digest(path)
    assert digest(run_path) == run_hash, 'Run metadata changed during verification'
    assert all(digest(root / p) == h for p, h in preflight['code_sha256'].items())
    result = {'status': 'passed', 'run_id': run['run_id'], 'run_json_sha256': run_hash,
              'run_duration_minutes': run['total_duration_seconds'] / 60,
              'completed_alphas': run['completed_alphas'], 'cases_verified': verified_cases,
              'output_files_hashed': len(file_hashes), 'output_sha256': file_hashes,
              'independent_metric_rows': len(all_new), 'merged_rows': len(actual),
              'summary_rows': len(summary), 'crossing_rows': len(crossings),
              'analysis_artifact_sha256': artifact_hashes,
              'alpha8_summary': [r for r in summary if float(r['alpha']) == 8],
              'limits': ['No GPU inference rerun', 'SSIM values not recomputed', 'No full visual QA', 'Historical six-alpha predictions not rescanned'],
              'verification_script_sha256': digest(Path(__file__))}
    (evidence / 'verification.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print('PASS: all output arrays, independent window metrics, summary and crossing tables are consistent.', flush=True)


if __name__ == '__main__':
    main()
