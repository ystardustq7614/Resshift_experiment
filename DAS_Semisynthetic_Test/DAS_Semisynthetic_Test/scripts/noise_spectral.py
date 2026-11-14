"""Time-domain and spectral noise statistics for the fixed dataset geometry."""

import numpy as np
from scipy import signal, stats

FS = 400.0
BANDS = ((0, 1), (1, 5), (5, 20), (20, 40), (40, 100), (100, 200))


def _finite(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite values")
    return values


def _noise(values):
    values = _finite(values)
    if values.shape != (128, 4096):
        raise ValueError("Expected noise shape [128, 4096]")
    return values


def describe(values, axis=-1):
    values = _finite(values)
    if values.ndim == 0 or not isinstance(axis, (int, np.integer)) or not -values.ndim <= axis < values.ndim:
        raise ValueError("Expected a valid integer axis on a non-scalar array")
    mean = values.mean(axis=axis)
    centered = values - np.expand_dims(mean, axis)
    variance = np.mean(centered ** 2, axis=axis)
    constant = variance == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        kurtosis = np.where(constant, np.nan, np.mean(centered ** 4, axis=axis) / variance ** 2 - 3)
    abs_values = np.abs(values)
    result = {"noise_mean": mean, "noise_std": np.sqrt(variance),
              "noise_rms": np.sqrt(np.mean(values ** 2, axis=axis)),
              "noise_min": values.min(axis=axis), "noise_max": values.max(axis=axis),
              "noise_abs_peak": abs_values.max(axis=axis),
              "noise_excess_kurtosis": kurtosis, "noise_constant": constant}
    quantiles = np.quantile(abs_values, [.5, .95, .99, .995, .999], axis=axis, method="linear")
    for label, value in zip(("p50", "p95", "p99", "p99_5", "p99_9"), quantiles):
        result["noise_abs_" + label] = value
    return result


def _metrics(psd, frequencies):
    df = frequencies[1] - frequencies[0]
    total = psd.sum(axis=-1) * df
    positive = psd[..., 1:].sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        centroid = np.divide((psd[..., 1:] * frequencies[1:]).sum(axis=-1), positive,
                             out=np.full_like(positive, np.nan), where=positive > 0)
        dc_fraction = np.divide(psd[..., 0] * df, total,
                                out=np.full_like(total, np.nan), where=total > 0)
    result = {"psd_power": total, "spectral_centroid_hz": centroid,
              "psd_dc_fraction": dc_fraction, "psd_zero_power": total == 0,
              "psd_no_positive_frequency_power": positive == 0}
    for lo, hi in BANDS:
        mask = (frequencies >= lo) & ((frequencies <= hi) if hi == 200 else (frequencies < hi))
        power = psd[..., mask].sum(axis=-1) * df
        name = f"band_{lo}_{hi}"
        result[name + "_power"] = power
        result[name + "_fraction"] = np.divide(power, total, out=np.full_like(total, np.nan), where=total > 0)
    return result


def _band_error(metrics):
    return float(np.max(np.abs(sum(metrics[f"band_{lo}_{hi}_power"] for lo, hi in BANDS) - metrics["psd_power"])))


def _periodograms(segments):
    width = segments.shape[-1]
    window = signal.windows.hann(width, sym=False)
    frequencies, psd = signal.periodogram(segments, fs=FS, window=window, nfft=width,
                                         detrend=False, return_onesided=True, scaling="density", axis=-1)
    weighted = np.sum((segments * window) ** 2, axis=-1) / np.sum(window ** 2)
    return frequencies, psd, weighted


def full_spectrum(noise):
    noise = _noise(noise)
    window = signal.windows.hann(1024, sym=False)
    frequencies, psd = signal.welch(noise, fs=FS, window=window, nperseg=1024, noverlap=512,
                                    nfft=1024, detrend=False, return_onesided=True,
                                    scaling="density", axis=-1, average="mean")
    segments = np.lib.stride_tricks.sliding_window_view(noise, 1024, axis=-1)[:, ::512, :]
    weighted = np.mean(np.sum((segments * window) ** 2, axis=-1) / np.sum(window ** 2), axis=-1)
    channel = _metrics(psd, frequencies)
    sample_psd = psd.mean(axis=0)
    sample = _metrics(sample_psd, frequencies)
    raw = np.mean(noise ** 2, axis=-1)
    channel["psd_weighted_time_power"] = weighted
    channel["psd_minus_raw_power"] = channel["psd_power"] - raw
    sample["psd_weighted_time_power"] = weighted.mean()
    sample["psd_minus_raw_power"] = sample["psd_power"] - raw.mean()
    return {"arrays": {"psd_frequencies_hz": frequencies, "channel_psd": psd, "sample_psd": sample_psd},
            "sample": sample, "channels": channel,
            "checks": {"psd_weighted_time_max_abs_error": float(np.max(np.abs(channel["psd_power"] - weighted))),
                       "psd_band_partition_max_abs_error": _band_error(channel)}}


def local_spectrum(noise, width):
    noise = _noise(noise)
    if width not in (256, 512) or not isinstance(width, (int, np.integer)):
        raise ValueError("width must be 256 or 512")
    blocks = noise.reshape(16, 8, 4096 // width, width).transpose(0, 2, 1, 3)
    frequencies, channel_psd, weighted = _periodograms(blocks)
    psd = channel_psd.mean(axis=2)
    metrics = _metrics(psd, frequencies)
    weighted = weighted.mean(axis=2)
    metrics["psd_weighted_time_power"] = weighted
    metrics["psd_minus_raw_power"] = metrics["psd_power"] - np.mean(blocks ** 2, axis=(2, 3))
    return {"arrays": {f"local_psd_{width}": psd, f"local_frequencies_{width}_hz": frequencies},
            "metrics": metrics,
            "checks": {"psd_weighted_time_max_abs_error": float(np.max(np.abs(metrics["psd_power"] - weighted))),
                       "psd_band_partition_max_abs_error": _band_error(metrics)}}


def temporal_spectrum(noise):
    noise = _noise(noise)
    starts = np.arange(0, 4096 - 256 + 1, 128)
    segments = np.lib.stride_tricks.sliding_window_view(noise, 256, axis=-1)[:, ::128, :]
    frequencies, psd, weighted = _periodograms(segments)
    power = psd.sum(axis=-1) * (FS / 256)
    p05, p25, p75, p95 = np.quantile(power, [.05, .25, .75, .95], axis=0, method="linear")
    return {"arrays": {"sliding_start_sample": starts, "sliding_stop_sample": starts + 256,
                       "sliding_center_s": (starts + 128) / FS,
                       "sliding_rms": np.sqrt(np.mean(segments ** 2, axis=-1)),
                       "time_frequencies_hz": frequencies, "time_psd": psd,
                       "time_psd_channel_median": np.median(psd, axis=0),
                       "time_power_channel_p25": p25, "time_power_channel_p75": p75,
                       "time_power_channel_p05": p05, "time_power_channel_p95": p95},
            "checks": {"psd_weighted_time_max_abs_error": float(np.max(np.abs(power - weighted)))}}


def self_check():
    d = describe(np.array([1., 2., 3., 4.]))
    assert np.isclose(d["noise_mean"], 2.5) and np.isclose(d["noise_std"], np.sqrt(1.25))
    assert np.isclose(d["noise_rms"], np.sqrt(7.5)) and np.isclose(d["noise_excess_kurtosis"], -1.36)
    assert np.isclose(d["noise_abs_p50"], 2.5)
    c = describe(np.ones((2, 4)))
    assert np.all(c["noise_constant"]) and np.isnan(c["noise_excess_kurtosis"]).all()
    random = np.random.default_rng(20261114).normal(size=(3, 4, 17))
    multidimensional = describe(random, axis=1)
    assert np.allclose(multidimensional["noise_std"], np.std(random, axis=1, ddof=0))
    assert np.allclose(multidimensional["noise_excess_kurtosis"], stats.kurtosis(random, axis=1, fisher=True, bias=True))
    assert np.allclose(multidimensional["noise_abs_p95"], np.quantile(np.abs(random), .95, axis=1, method="linear"))
    t = np.arange(4096) / FS
    noise = np.broadcast_to(np.sin(2 * np.pi * 12.5 * t), (128, 4096)).copy()
    full = full_spectrum(noise)
    assert np.isclose(full["sample"]["psd_power"], .5)
    assert np.isclose(full["sample"]["spectral_centroid_hz"], 12.5)
    assert np.isclose(full["sample"]["band_5_20_fraction"], 1)
    local = local_spectrum(noise, 256)
    local512 = local_spectrum(noise, 512)
    temporal = temporal_spectrum(noise)
    assert np.allclose(local["metrics"]["psd_power"], .5)
    assert local512["arrays"]["local_psd_512"].shape == (16, 8, 257)
    assert np.allclose(local512["metrics"]["psd_power"], .5)
    assert np.allclose(temporal["arrays"]["sliding_rms"], np.sqrt(.5))
    assert all(max(x["checks"].values()) < 1e-12 for x in (full, local, local512, temporal))
    scaled = full_spectrum(noise * 2)
    assert np.isclose(scaled["sample"]["psd_power"], 4 * full["sample"]["psd_power"])
    zero = full_spectrum(np.zeros_like(noise))["sample"]
    assert zero["psd_zero_power"] and zero["psd_no_positive_frequency_power"]
    assert np.isnan(zero["psd_dc_fraction"]) and np.isnan(zero["spectral_centroid_hz"])
    for bad in (np.zeros((128, 4095)), np.full((128, 4096), np.nan)):
        try:
            full_spectrum(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid input accepted")


if __name__ == "__main__":
    self_check()
    print("noise_spectral self-check passed")
