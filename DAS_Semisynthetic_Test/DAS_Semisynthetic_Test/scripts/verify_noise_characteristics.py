"""Independently verify a completed full noise-characteristics result directory."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

SPLITS = {'train': 240, 'val': 36, 'test': 36}
WIDTHS = (256, 512)


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def number(s):
    return float(s) if s else np.nan


def check(actual, expected, label, rtol=1e-10, atol=1e-12):
    if not np.allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True):
        raise AssertionError(f'{label}: actual={actual}, expected={expected}')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def unique(rows, fields, expected):
    keys = {tuple(r[k] for k in fields) for r in rows}
    if len(keys) != len(rows) or len(keys) != expected:
        raise AssertionError(f'Unexpected duplicate or missing {fields}: {len(keys)}/{expected}')
    return keys


def independent_local(x):
    width = x.shape[1]
    hann = .5 - .5 * np.cos(2 * np.pi * np.arange(width) / width)
    fft = np.fft.rfft(x * hann, axis=-1)
    psd = np.abs(fft) ** 2 / (400 * np.sum(hann ** 2))
    psd[:, 1:-1] *= 2
    return psd.mean(axis=0)


def verify(root, output):
    result = json.loads((output / 'results.json').read_text(encoding='utf-8'))
    if result['run_mode'] != 'full':
        raise ValueError('Acceptance requires a full run')
    for name, value in result['source_sha256'].items():
        if digest(root / 'dataset' / name) != value:
            raise AssertionError(f'Source hash mismatch: {name}')
    names = {'config.json', 'manifest.csv'} | {f'{sp}_{k}.npy' for sp in SPLITS for k in ('x', 'y')}
    if set(result['source_sha256']) != names:
        raise AssertionError('Source hash list incomplete')
    arrays = {}
    for sp, count in SPLITS.items():
        arrays[sp] = [np.load(root / 'dataset' / f'{sp}_{k}.npy', mmap_mode='r', allow_pickle=False) for k in ('x', 'y')]
        if any(a.shape != (count, 128, 4096) or a.dtype != np.float16 for a in arrays[sp]):
            raise AssertionError(f'Unexpected source shape/dtype: {sp}')
    samples = read_rows(output / 'sample_metrics.csv')
    channels = read_rows(output / 'channel_metrics.csv')
    windows = read_rows(output / 'window_metrics.csv')
    spectra = read_rows(output / 'spectral_metrics.csv')
    spatial = read_rows(output / 'spatial_metrics.csv')
    expected_samples = {(sp, str(i)) for sp, count in SPLITS.items() for i in range(count)}
    if unique(samples, ('split', 'local_index'), 312) != expected_samples:
        raise AssertionError('Sample identities differ')
    if unique(channels, ('split', 'local_index', 'channel'), 312 * 128) != {(sp, i, str(c)) for sp, i in expected_samples for c in range(128)}:
        raise AssertionError('Channel identities differ')
    expected_windows = {(sp, i, str(w), str(c), str(t)) for sp, i in expected_samples for w in WIDTHS for c in range(0, 128, 8) for t in range(0, 4096, w)}
    fields = ('split', 'local_index', 'window_samples', 'channel_start', 'time_start_sample')
    if unique(windows, fields, 119808) != expected_windows:
        raise AssertionError('Window identities differ')
    baseline = read_rows(root / 'outputs' / 'local_snr_sources_20261112' / 'windows.csv')
    if unique(baseline, fields, 119808) != expected_windows:
        raise AssertionError('Baseline window identities differ')
    original = {tuple(r[k] for k in fields): r for r in baseline}
    baseline_power_error = baseline_snr_error = 0.0
    for row in windows:
        old = original[tuple(row[k] for k in fields)]
        for field in ('signal_power', 'noise_power', 'full_signal_power', 'full_noise_power'):
            actual, expected = number(row[field]), number(old[field])
            check(actual, expected, 'baseline ' + field, rtol=1e-12, atol=0)
            if expected:
                baseline_power_error = max(baseline_power_error, abs(actual-expected)/abs(expected))
        for field in ('local_snr_db', 'delta_signal_db', 'delta_noise_db', 'delta_snr_db'):
            actual, expected = number(row[field]), number(old[field])
            check(actual, expected, 'baseline ' + field, rtol=0, atol=1e-10)
            if np.isfinite(actual) and np.isfinite(expected):
                baseline_snr_error = max(baseline_snr_error, abs(actual-expected))
        py, pn = number(row['signal_power']), number(row['noise_power'])
        dy, dn = number(row['delta_signal_db']), number(row['delta_noise_db'])
        low = py < number(row['full_signal_power'])
        if row['low_truth_power'].lower() != str(low).lower():
            raise AssertionError('Incorrect low_truth_power')
        if py == 0:
            category = 'zero_both' if pn == 0 else 'zero_signal'
        elif pn == 0:
            category = 'zero_noise'
        elif dy - dn < -1e-10:
            category = 'both' if dy < 0 and dn > 0 else 'signal_lower' if dy < 0 else 'noise_higher'
        else:
            category = 'not_worse'
        if row['category'] != category or row['category'] != old['category']:
            raise AssertionError('Incorrect SNR decomposition category')
    spectrum_keys = unique(spectra, ('split', 'local_index', 'scope', 'channel'), 312 * 129)
    if spectrum_keys != {(sp, i, scope, channel) for sp, i in expected_samples for scope, channel in [('sample', '')] + [('channel', str(c)) for c in range(128)]}:
        raise AssertionError('Spectral row identities differ')
    spatial_keys = unique(spatial, ('split', 'local_index', 'row_type', 'separation', 'channel_a', 'channel_b'), 312 * (7 + sum(128-s for s in (1, 2, 4, 8, 16))))
    expected_spatial = {(sp, i, 'zero_lag', str(sep), '', '') for sp, i in expected_samples for sep in (1, 2, 4, 8, 16, 32, 64)}
    expected_spatial.update((sp, i, 'lag_pair', str(sep), str(c), str(c+sep)) for sp, i in expected_samples for sep in (1, 2, 4, 8, 16) for c in range(128-sep))
    if spatial_keys != expected_spatial:
        raise AssertionError('Spatial row identities differ')
    archive_paths = {p.name for p in (output / 'arrays').glob('*.npz')}
    if archive_paths != {f'{sp}_{int(i):03d}.npz' for sp, i in expected_samples}:
        raise AssertionError('Array archive identities differ')
    shapes = {'psd_frequencies_hz': (513,), 'channel_psd': (128, 513), 'sample_psd': (513,),
              'correlation': (128, 128), 'fk_frequencies_hz': (2049,), 'fk_wavenumbers_cycles_per_channel': (128,),
              'fk_power': (128, 2049), 'sliding_start_sample': (31,), 'sliding_stop_sample': (31,),
              'sliding_center_s': (31,), 'sliding_rms': (128, 31), 'time_frequencies_hz': (129,),
              'time_psd': (128, 31, 129), 'time_psd_channel_median': (31, 129),
              **{f'time_power_channel_{q}': (31,) for q in ('p05', 'p25', 'p75', 'p95')},
              **{f'local_psd_{w}': (16, 4096 // w, w // 2 + 1) for w in WIDTHS},
              **{f'local_frequencies_{w}_hz': (w // 2 + 1,) for w in WIDTHS},
              **{f'{name}_{w}': (16, 4096 // w) for w in WIDTHS for name in ('block_noise_rms', 'block_truth_power', 'block_snr_db')},
              **{name: (7,) for name in ('spatial_separations', 'correlation_median', 'correlation_p25', 'correlation_p75', 'correlation_p05', 'correlation_p95', 'abs_correlation_median')}}
    for filename in sorted(archive_paths):
        with np.load(output / 'arrays' / filename, allow_pickle=False) as archive:
            if set(archive.files) != set(shapes):
                raise AssertionError(f'Array fields differ: {filename}')
            for key, shape in shapes.items():
                if archive[key].shape != shape or archive[key].dtype.hasobject or np.isinf(archive[key]).any():
                    raise AssertionError(f'Invalid array {filename}:{key}')
    rng = np.random.default_rng(20261114)
    checked = []
    errors = {key: 0.0 for key in ('mean', 'rms', 'min', 'max', 'abs_peak', 'std', 'kurtosis', 'quantile', 'snr_db', 'local_psd')}
    def record(actual, expected, name):
        check(actual, expected, 'independent ' + name, rtol=0 if name == 'snr_db' else 1e-10,
              atol=1e-10 if name == 'snr_db' else 1e-12)
        a, b = np.asarray(actual), np.asarray(expected)
        finite = np.isfinite(a) & np.isfinite(b)
        if finite.any():
            errors[name] = max(errors[name], float(np.max(np.abs(a[finite] - b[finite]))))
    for sp in SPLITS:
        for width in WIDTHS:
            group = [r for r in windows if r['split'] == sp and int(r['window_samples']) == width]
            for index in rng.choice(len(group), 8, replace=False):
                row = group[index]
                i, c, t = (int(row[k]) for k in ('local_index', 'channel_start', 'time_start_sample'))
                x, y = (a[i, c:c+8, t:t+width].astype(np.float64) for a in arrays[sp])
                n = x - y
                for field, value in (('mean', np.mean(n)), ('rms', np.linalg.norm(n)/np.sqrt(n.size)),
                                     ('min', np.min(n)), ('max', np.max(n)), ('abs_peak', np.max(np.abs(n)))):
                    record(number(row['noise_' + field]), value, field)
                for q, field in ((.5, 'p50'), (.95, 'p95'), (.99, 'p99'), (.995, 'p99_5'), (.999, 'p99_9')):
                    record(number(row['noise_abs_' + field]), np.quantile(np.abs(n), q, method='linear'), 'quantile')
                record(number(row['noise_std']), np.std(n), 'std')
                record(number(row['noise_excess_kurtosis']), stats.kurtosis(n.ravel(), fisher=True, bias=True), 'kurtosis')
                with np.errstate(divide='ignore', invalid='ignore'):
                    snr = 20*np.log10(np.linalg.norm(y)/np.linalg.norm(n))
                record(number(row['local_snr_db']), snr, 'snr_db')
                with np.load(output / 'arrays' / f'{sp}_{i:03d}.npz', allow_pickle=False) as archive:
                    psd = independent_local(n)
                    record(archive[f'local_psd_{width}'][c//8, t//width], psd, 'local_psd')
                check(number(row['psd_power']), psd.sum() * 400 / width, 'local PSD power')
                checked.append([sp, i, width, c, t])
    grouped = defaultdict(list)
    for r in windows:
        truth = 'low_truth' if r['low_truth_power'].lower() == 'true' else 'other_truth'
        for sp in (r['split'], 'all'):
            for group in (truth, 'all'):
                for category in (r['category'], 'all'):
                    grouped[sp, r['window_samples'], group, category].append(r)
    summary = read_rows(output / 'group_summary.csv')
    unique(summary, ('split', 'window_samples', 'truth_group', 'category'), len(grouped))
    for row in summary:
        key = tuple(row[k] for k in ('split', 'window_samples', 'truth_group', 'category'))
        group = grouped[key]
        below0 = sum(number(r['local_snr_db']) < 0 for r in group)
        below10 = sum(number(r['local_snr_db']) < -10 for r in group)
        for key2, value in (('n_windows', len(group)), ('n_samples', len({(r['split'], r['local_index']) for r in group})), ('n_below0', below0), ('n_below_minus10', below10)):
            check(int(row[key2]), value, 'group ' + key2, rtol=0, atol=0)
        for field, count in (('below0_fraction', below0), ('below_minus10_fraction', below10)):
            check(number(row[field]), count / len(group), field)
        sample_keys = [(sp, i) for sp, i in expected_samples if row['split'] in (sp, 'all')]
        counts = defaultdict(int)
        for r in group:
            counts[r['split'], r['local_index']] += 1
        proportions = [counts[k] / (16 * (4096 // int(row['window_samples']))) for k in sample_keys]
        check(int(row['n_total_samples_processed']), len(sample_keys), 'group sample denominator', rtol=0, atol=0)
        check(int(row['sample_area_fraction_n_finite']), len(sample_keys), 'group fraction count', rtol=0, atol=0)
        check(number(row['sample_area_fraction_p50']), np.median(proportions), 'group fraction median')
        for field in ('noise_rms', 'noise_std', 'noise_mean', 'noise_excess_kurtosis', 'noise_abs_p50', 'noise_abs_p95', 'noise_abs_p99', 'noise_abs_p99_5', 'noise_abs_p99_9', 'signal_power', 'noise_power', 'local_snr_db', 'delta_noise_db', 'spectral_centroid_hz', 'band_5_20_fraction', 'band_20_40_fraction'):
            vals = np.array([number(r[field]) for r in group]); vals = vals[np.isfinite(vals)]
            check(int(row[field + '_n_finite']), len(vals), field + ' finite', rtol=0, atol=0)
            check(number(row[field + '_p50']), np.median(vals) if len(vals) else np.nan, field + ' median')
    region_rows = read_rows(output / 'sample_region_summary.csv')
    region_keys = unique(region_rows, ('split', 'local_index', 'window_samples', 'truth_group'), 312 * 2 * 3)
    expected_regions = {(sp, i, str(w), truth) for sp, i in expected_samples for w in WIDTHS for truth in ('low_truth', 'other_truth', 'all')}
    if region_keys != expected_regions:
        raise AssertionError('Sample region identities differ')
    by_sample_region = defaultdict(list)
    for r in windows:
        truth = 'low_truth' if r['low_truth_power'].lower() == 'true' else 'other_truth'
        for group in (truth, 'all'):
            by_sample_region[r['split'], r['local_index'], r['window_samples'], group].append(r)
    for row in region_rows:
        key = tuple(row[k] for k in ('split', 'local_index', 'window_samples', 'truth_group'))
        group = by_sample_region[key]
        for field, value in (('n_windows', len(group)), ('n_below0', sum(number(r['local_snr_db']) < 0 for r in group)),
                             ('n_below_minus10', sum(number(r['local_snr_db']) < -10 for r in group))):
            check(int(row[field]), value, 'region ' + field, rtol=0, atol=0)
        check(number(row['area_fraction']), len(group) / (16 * (4096 // int(row['window_samples']))), 'region area')
        check(number(row['noise_rms_median']), np.median([number(r['noise_rms']) for r in group]) if group else np.nan, 'region median')
    sample_summaries = read_rows(output / 'sample_summary.csv')
    for row in sample_summaries:
        group = [r for r in samples if row['split'] == 'all' or r['split'] == row['split']]
        vals = np.array([number(r[row['metric']]) for r in group]); vals = vals[np.isfinite(vals)]
        check(int(row['n_samples']), len(group), 'sample count', rtol=0, atol=0)
        check(int(row['value_n_finite']), len(vals), 'sample finite count', rtol=0, atol=0)
        check(number(row['value_p50']), np.median(vals) if len(vals) else np.nan, 'sample median')
    for sp, i in (('train', 132), ('val', 33), ('test', 5)):
        x, y = (a[i].astype(np.float64) for a in arrays[sp]); n = x-y
        with np.load(output / 'arrays' / f'{sp}_{i:03d}.npz', allow_pickle=False) as archive:
            win = .5 - .5*np.cos(2*np.pi*np.arange(1024)/1024)
            segments = np.stack([n[:, t:t+1024] for t in range(0, 3073, 512)], axis=1)
            energy = np.mean(np.sum((segments*win)**2, axis=-1)/np.sum(win**2), axis=1)
            check(archive['channel_psd'].sum(axis=-1)*400/1024, energy, 'Welch energy')
            centered = n-n.mean(axis=1, keepdims=True)
            sw = .5-.5*np.cos(2*np.pi*np.arange(128)/128)
            tw = .5-.5*np.cos(2*np.pi*np.arange(4096)/4096)
            energy2 = np.sum((centered*sw[:, None]*tw[None, :])**2)
            fk = archive['fk_power']
            fft_energy = (fk[:, 0].sum()+fk[:, -1].sum()+2*fk[:, 1:-1].sum())/(128*4096)
            check(fft_energy, energy2, 'FK Parseval')
    return {'status': 'passed', 'samples': len(samples), 'channels': len(channels), 'windows': len(windows),
            'archives': len(archive_paths), 'groups': len(summary), 'sample_summary_rows': len(sample_summaries),
            'source_hashes': 'matched', 'spot_check_seed': 20261114, 'spot_checked_windows': checked,
            'baseline_power_max_relative_error': baseline_power_error, 'baseline_snr_max_abs_error_db': baseline_snr_error,
            'spot_check_max_abs_errors': errors,
            'independent_energy_samples': ['train[132]', 'val[33]', 'test[5]']}


def self_check():
    signal = np.cos(2*np.pi*8*np.arange(256)/256)
    psd = independent_local(np.tile(signal, (8, 1)))
    check(psd.sum()*400/256, .5, 'self-check power')
    assert np.argmax(psd) == 8
    assert np.isclose(number(''), np.nan, equal_nan=True)
    try:
        unique([{'x': 'a'}, {'x': 'a'}], ('x',), 2)
    except AssertionError:
        pass
    else:
        raise AssertionError('Duplicates accepted')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--results-dir', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print('Independent acceptance self-check passed')
        return
    if args.results_dir is None or args.output_json is None:
        parser.error('--results-dir and --output-json are required')
    if args.output_json.exists():
        raise FileExistsError(args.output_json)
    result = verify(args.root.resolve(), args.results_dir.resolve())
    with args.output_json.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(f'Acceptance passed: {args.output_json}')


if __name__ == '__main__':
    main()
