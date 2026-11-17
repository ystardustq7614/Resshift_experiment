"""Read-only array verification of the integrated recovery-boundary evidence."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'visualization/scripts'))
from scripts.analysis.analyze_control_results import digest, signal_metrics
from plot_noise_sweep_triptychs import ALPHAS, load_region
from result_paths import saved_path, saved_source_path

OUT = Path(__file__).resolve().parent
RESULTS = ROOT / 'outputs/noise_amplitude_sweep_all36_20261113'
LOCAL = ROOT / 'docs/report_materials_20261114/recovery_locations_20261115'
FIELDS = ('zero_lag_cc_mean_trace', 'projection_gain', 'relative_l2')
REGIONS = {'full': (0, 4096), 'tail': (2400, 4096), 'last': (3584, 4096)}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    run = json.loads((RESULTS / 'run.json').read_text(encoding='utf-8'))
    analysis = json.loads((RESULTS / 'analysis_20261113/analysis.json').read_text(encoding='utf-8'))
    assert run['status'] == 'completed' and run['inference_integrity_checks'] == 'passed'
    assert analysis['status'] == 'completed' and analysis['conclusions_valid'] is True
    assert run['original_sample_indices'] == list(range(36))
    protected = {saved_source_path(p, h): h for p, h in run['source_sha256'].items()}
    protected[saved_path(run['checkpoint'])] = run['checkpoint_sha256']
    assert all(p.is_relative_to(ROOT) and digest(p) == h for p, h in protected.items())
    old = {(float(r['alpha']), r['region'], int(r['sample_index'])): r
           for r in read_csv(RESULTS / 'analysis_20261113/per_sample.csv') if r['stage'] == 'output'}
    last = {(float(r['alpha']), int(r['sample_index'])): r
            for r in read_csv(LOCAL / 'time_per_sample.csv')
            if int(r['window_samples']) == 512 and float(r['time_start']) == 8.96}
    assert len(old) == 432 and len(last) == 216
    cases = sorted(run['cases'], key=lambda c: c['alpha'])
    inputs, source_files = [], []
    for case in cases:
        path = saved_path(case['result'])
        meta = json.loads(path.read_text(encoding='utf-8'))
        array_path = path.parent / meta['inputs_path']
        assert path.is_relative_to(ROOT) and array_path.is_relative_to(ROOT)
        inputs.append(np.load(array_path, mmap_mode='r', allow_pickle=False))
        source_files.append(str(path.relative_to(ROOT)))
    records = []
    for sample in range(36):
        truth, predictions, sources = load_region(RESULTS, sample, (0, 128), (0, 4096))
        assert all(Path(s[k]).is_relative_to(ROOT) for s in sources
                   for k in ('evaluation', 'targets', 'predictions'))
        for index, alpha in enumerate(ALPHAS):
            for region, (start, stop) in REGIONS.items():
                y = truth[:, start:stop]
                p = predictions[index][:, start:stop]
                x = inputs[index][sample, :, start:stop].astype(np.float64)
                metrics = signal_metrics(p, y)
                expected = last[(alpha, sample)] if region == 'last' else old[(alpha, region, sample)]
                np.testing.assert_allclose([metrics[k] for k in FIELDS],
                                           [float(expected[k]) for k in FIELDS], rtol=1e-11, atol=1e-13)
                signal_energy, noise_energy = float(np.sum(y*y)), float(np.sum((x-y)**2))
                assert signal_energy > 0
                snr = '+inf' if noise_energy == 0 else float(10*np.log10(signal_energy/noise_energy))
                if region != 'last' and noise_energy:
                    np.testing.assert_allclose(snr, float(expected['input_snr_db']), rtol=1e-11)
                records.append({'alpha': alpha, 'region': region, 'sample_index': sample,
                                'time_start_s': start/400, 'time_stop_s': stop/400,
                                'input_snr_db': snr, 'input_noise_rms': float(np.sqrt(noise_energy/y.size)),
                                'truth_rms': float(np.sqrt(signal_energy/y.size)),
                                **{k: metrics[k] for k in FIELDS},
                                'relative_l2_ge1': int(metrics['relative_l2'] >= 1)})
    assert len(records) == 648
    summaries = []
    expected_counts = {'full': [0]*6, 'tail': [0,0,0,0,1,1], 'last': [2,4,7,15,21,23]}
    for region in REGIONS:
        baseline = {r['sample_index'] for r in records if r['region'] == region
                    and r['alpha'] == 0 and r['relative_l2_ge1']}
        for index, alpha in enumerate(ALPHAS):
            selected = [r for r in records if r['region'] == region and r['alpha'] == alpha]
            failed = {r['sample_index'] for r in selected if r['relative_l2_ge1']}
            assert len(selected) == 36 and len(failed) == expected_counts[region][index]
            summary = {'alpha': alpha, 'region': region, 'sample_count': 36,
                       'relative_l2_ge1_count': len(failed), 'alpha0_baseline_count': len(baseline),
                       'new_vs_alpha0_count': len(failed-baseline)}
            for field in ('input_snr_db', 'input_noise_rms', 'truth_rms', *FIELDS):
                values = [r[field] for r in selected]
                summary[field+'_median'] = '+inf' if values == ['+inf']*36 else float(np.median(values))
            summaries.append(summary)
    assert next(r for r in summaries if r['region']=='last' and r['alpha']==1)['new_vs_alpha0_count'] == 21
    assert all(digest(p) == h for p, h in protected.items())
    write_csv(OUT / 'recovery_window_conditions.csv', records)
    write_csv(OUT / 'recovery_boundary_evidence.csv', summaries)
    result = {'status': 'passed', 'formal_inference_rerun': False, 'arrays_read_only': True,
              'normalization': 'stored amplitudes; no rescaling', 'protected_hash_checks': len(protected),
              'sample_window_conditions_checked': len(records), 'summary_rows': len(summaries),
              'existing_full_tail_last_metrics_match': True, 'all_operational_inputs_inside_primary_workspace': True,
              'mathematical_reference': 'relative_l2 >= 1; not a user-approved application threshold',
              'sources': source_files, 'reference_counts': expected_counts,
              'evidence_sha256': {name: digest(OUT/name) for name in
                                 ('recovery_window_conditions.csv','recovery_boundary_evidence.csv')}}
    (OUT / 'recovery_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
