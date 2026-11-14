"""Spatial and FK characteristics for one 128 by 4096 noise record."""
import numpy as np

FS = 400.0
SHAPE = (128, 4096)
SEPARATIONS = (1, 2, 4, 8, 16, 32, 64)
LAG_SEPARATIONS = (1, 2, 4, 8, 16)
MAX_LAG = 128
FK_METADATA = {
    'window': 'periodic Hann in space and time after per-channel temporal demeaning',
    'fft_normalization': 'numpy backward: unnormalized forward transform',
    'power': 'absolute FFT squared; positive temporal frequencies are not doubled',
    'frequency_bands_hz': 'all: 0 < f < 200; 5_20: 5 <= f < 20',
    'fractions': 'positive, negative, zero and spatial Nyquist fractions use band total; directional balance uses positive plus negative',
    'wavenumber': 'numpy fftshift(fftfreq(128, d=1)); spatial Nyquist excluded from directions',
}


def _input(noise):
    x = np.asarray(noise, dtype=np.float64)
    if x.shape != SHAPE or not np.isfinite(x).all():
        raise ValueError('noise must be a finite array of shape (128, 4096)')
    return x


def _center(x):
    centered = x - x.mean(axis=1, keepdims=True)
    centered[np.ptp(x, axis=1) == 0] = 0
    return centered


def _peak(correlation, lags):
    absolute = np.abs(correlation)
    candidates = np.flatnonzero(absolute == np.max(absolute))
    chosen = min(candidates, key=lambda i: (abs(lags[i]), lags[i]))
    return chosen, len(candidates)


def spatial_analysis(noise):
    x = _center(_input(noise))
    norms = np.linalg.norm(x, axis=1)
    valid_channels = norms > 0
    denom = norms[:, None] * norms[None, :]
    corr = np.full((128, 128), np.nan)
    np.divide(x @ x.T, denom, out=corr, where=denom > 0)
    values = {key: [] for key in ('correlation_median', 'correlation_p25', 'correlation_p75', 'correlation_p05', 'correlation_p95', 'abs_correlation_median')}
    rows = []
    for sep in SEPARATIONS:
        c = np.diag(corr, sep)
        c = c[np.isfinite(c)]
        q = np.percentile(c, [50, 25, 75, 5, 95]) if c.size else [np.nan] * 5
        stats = dict(zip(('correlation_median', 'correlation_p25', 'correlation_p75', 'correlation_p05', 'correlation_p95'), map(float, q)))
        stats['abs_correlation_median'] = float(np.median(np.abs(c))) if c.size else np.nan
        for key in values:
            values[key].append(stats[key])
        rows.append({'row_type': 'zero_lag', 'separation': sep, 'valid_count': int(c.size), 'total_count': 128 - sep, 'status': 'ok' if c.size else 'no_valid_pairs', **stats})
    # Zero-padding to at least 2*N-1 makes these linear, not circular correlations.
    nfft = 8192
    transforms = np.fft.rfft(x, n=nfft, axis=1)
    lags = np.arange(-MAX_LAG, MAX_LAG + 1)
    indices = lags % nfft
    max_direct_error = 0.0
    tested = 0
    for sep in LAG_SEPARATIONS:
        raw = np.fft.irfft(np.conj(transforms[:-sep]) * transforms[sep:], n=nfft, axis=1)[:, indices]
        for a in range(128 - sep):
            b = a + sep
            d = norms[a] * norms[b]
            if not d:
                rows.append({'row_type': 'lag_pair', 'channel_a': a, 'channel_b': b, 'separation': sep, 'signed_peak': np.nan, 'lag_samples': np.nan, 'lag_s': np.nan, 'tie_count': 0, 'at_search_boundary': False, 'status': 'constant_channel', 'valid': False})
                continue
            correlation = raw[a] / d
            chosen, tie_count = _peak(correlation, lags)
            lag = int(lags[chosen])
            rows.append({'row_type': 'lag_pair', 'channel_a': a, 'channel_b': b, 'separation': sep, 'signed_peak': float(correlation[chosen]), 'lag_samples': lag, 'lag_s': lag / FS, 'tie_count': tie_count, 'at_search_boundary': abs(lag) == MAX_LAG, 'status': 'ok', 'valid': True})
            if a in (0, 37, 91):
                for offset in (-128, -17, 0, 23, 128):
                    direct = np.dot(x[a, :4096-offset], x[b, offset:]) if offset >= 0 else np.dot(x[a, -offset:], x[b, :4096+offset])
                    max_direct_error = max(max_direct_error, abs(raw[a, offset + MAX_LAG] - direct) / d)
                    tested += 1
    finite = np.isfinite(corr)
    diagonal = np.diag(corr)[valid_channels]
    return {
        'sample': {'spatial_adjacent_abs_corr_median': values['abs_correlation_median'][0], 'spatial_constant_channels': int((~valid_channels).sum())},
        'rows': rows,
        'arrays': {'correlation': corr, 'spatial_separations': np.array(SEPARATIONS), **{k: np.array(v) for k, v in values.items()}},
        'checks': {'correlation_symmetry_max_abs_error': float(np.max(np.abs(corr - corr.T)[finite])) if finite.any() else 0.0, 'correlation_diagonal_max_abs_error': float(np.max(np.abs(diagonal - 1))) if diagonal.size else 0.0, 'correlation_range_excess': float(max(0, np.max(np.abs(corr[finite])) - 1)) if finite.any() else 0.0, 'lag_direct_max_abs_error': max_direct_error, 'lag_direct_comparisons': tested, 'constant_channels': int((~valid_channels).sum())},
    }


def fk_analysis(noise):
    x = _center(_input(noise))
    window = np.hanning(129)[:-1, None] * np.hanning(4097)[None, :-1]
    x *= window
    spectrum = np.fft.rfft2(x)
    power = np.fft.fftshift(np.abs(spectrum) ** 2, axes=0)
    freqs = np.fft.rfftfreq(4096, 1 / FS)
    wavenumbers = np.fft.fftshift(np.fft.fftfreq(128))
    # Parseval uses both frequency halves; DC and temporal Nyquist are unique.
    full_sum = power[:, 0].sum() + power[:, -1].sum() + 2 * power[:, 1:-1].sum()
    time_energy = np.sum(x*x)
    parseval_energy = full_sum / x.size
    sample = {}
    for name, mask in (('all', (freqs > 0) & (freqs < 200)), ('5_20', (freqs >= 5) & (freqs < 20))):
        band = power[:, mask]
        total = float(band.sum())
        if total:
            p = band.ravel() / total
            nonzero = p[p > 0]
            count = int(np.ceil(p.size * .01))
            positive = float(band[wavenumbers > 0].sum())
            negative = float(band[(wavenumbers < 0) & (wavenumbers != -0.5)].sum())
            zero = float(band[wavenumbers == 0].sum())
            nyquist = float(band[wavenumbers == -0.5].sum())
            metrics = {'entropy': float(-np.dot(nonzero, np.log(nonzero)) / np.log(p.size)), 'top1pct_fraction': float(np.partition(p, -count)[-count:].sum()), 'positive_fraction': positive / total, 'negative_fraction': negative / total, 'zero_fraction': zero / total, 'nyquist_fraction': nyquist / total, 'directional_balance': (positive - negative) / (positive + negative) if positive + negative else np.nan}
        else:
            metrics = dict.fromkeys(('entropy', 'top1pct_fraction', 'positive_fraction', 'negative_fraction', 'zero_fraction', 'nyquist_fraction', 'directional_balance'), np.nan)
        sample.update({f'fk_{name}_{k}': v for k, v in metrics.items()})
        sample[f'fk_{name}_status'] = 'ok' if total else 'zero_power'
        sample[f'fk_{name}_direction_status'] = 'ok' if total and positive + negative else 'undefined'
    return {'sample': sample, 'arrays': {'fk_frequencies_hz': freqs, 'fk_wavenumbers_cycles_per_channel': wavenumbers, 'fk_power': power}, 'checks': {'fk_parseval_abs_error': float(abs(parseval_energy-time_energy)), 'fk_parseval_relative_error': float(abs(parseval_energy-time_energy)/time_energy) if time_energy else 0.0}}


def self_check():
    rng = np.random.default_rng(20261114)
    lags = np.arange(-MAX_LAG, MAX_LAG + 1)
    peaks = np.zeros(lags.size)
    peaks[np.isin(lags, [-9, -3, 3, 9])] = [1, -1, 1, -1]
    choice, ties = _peak(peaks, lags)
    assert lags[choice] == -3 and ties == 4
    x = np.zeros(SHAPE)
    x[0, :4] = [1, -1, 1, -1]
    x[1] = -x[0]
    x[2, 7:] = x[0, :-7]
    result = spatial_analysis(x)
    assert np.isclose(result['arrays']['correlation'][0, 1], -1)
    assert np.isnan(result['arrays']['correlation'][4, 4])
    assert result['sample']['spatial_constant_channels'] == 125
    pair = {(r['channel_a'], r['channel_b']): r for r in result['rows'] if r['row_type'] == 'lag_pair'}
    assert pair[0, 2]['lag_samples'] == 7 and pair[1, 2]['lag_samples'] == 7
    # Independent random signals establish the delay sign without periodic ambiguities.
    x = np.zeros(SHAPE)
    x[0] = rng.standard_normal(4096)
    x[1, 13:] = x[0, :-13]
    x[2, :-19] = x[0, 19:]
    result = spatial_analysis(x)
    pair = {(r['channel_a'], r['channel_b']): r for r in result['rows'] if r['row_type'] == 'lag_pair'}
    assert pair[0, 1]['lag_samples'] == 13 and pair[0, 2]['lag_samples'] == -19
    assert result['checks']['lag_direct_max_abs_error'] < 1e-12
    x = np.zeros(SHAPE)
    x[0, -1], x[1, 0] = 1, 1
    pair = next(r for r in spatial_analysis(x)['rows'] if r['row_type'] == 'lag_pair' and r['channel_a'] == 0 and r['channel_b'] == 1)
    assert abs(pair['signed_peak']) < .01
    x = np.zeros(SHAPE)
    x[0, 2048], x[1, 2176] = 1, 1
    pair = next(r for r in spatial_analysis(x)['rows'] if r['row_type'] == 'lag_pair' and r['channel_a'] == 0 and r['channel_b'] == 1)
    assert pair['lag_samples'] == 128 and pair['at_search_boundary'] and pair['tie_count'] == 1
    channels = np.arange(128)[:, None]
    times = np.arange(4096)[None, :]
    for sign in (-1, 1):
        wave = np.cos(2*np.pi*(sign * 8 * channels / 128 + 128 * times / 4096))
        fk = fk_analysis(wave)
        assert sign * fk['sample']['fk_all_directional_balance'] > .99
        assert fk['checks']['fk_parseval_relative_error'] < 1e-12
    zero = fk_analysis(np.zeros(SHAPE))
    assert zero['sample']['fk_all_status'] == 'zero_power'
    for f in (spatial_analysis, fk_analysis):
        for bad in (np.zeros((2, 2)), np.full(SHAPE, np.nan)):
            try:
                f(bad)
            except ValueError:
                pass
            else:
                raise AssertionError('invalid input accepted')
    return {'status': 'ok'}

