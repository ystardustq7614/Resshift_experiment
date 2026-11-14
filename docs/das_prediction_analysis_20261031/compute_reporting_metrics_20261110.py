"""Summarize saved DAS predictions for the reporting table; never rerun the model."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from reproduce_statistics import metrics


def trace_metrics(prediction, truth):
    truth_ss = np.sum(truth * truth, axis=-1)
    pred_ss = np.sum(prediction * prediction, axis=-1)
    valid_cc = (truth_ss > 0) & (pred_ss > 0)
    cc = np.sum(prediction * truth, axis=-1)[valid_cc] / np.sqrt(
        truth_ss[valid_cc] * pred_ss[valid_cc])
    truth_peak = np.max(np.abs(truth), axis=-1)
    pred_peak = np.max(np.abs(prediction), axis=-1)
    valid_peak = truth_peak > 0
    peak_error = np.abs(pred_peak[valid_peak] / truth_peak[valid_peak] - 1) * 100
    return {
        "zero_lag_cc": float(cc.mean()) if cc.size else None,
        "cc_valid_channels": int(cc.size),
        "relative_peak_amplitude_error_percent": float(peak_error.mean()) if peak_error.size else None,
        "peak_valid_channels": int(peak_error.size),
    }


def summary(values):
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    assert np.isfinite(values).all()
    return {"mean": float(values.mean()) if values.size else None,
            "std_ddof1": float(values.std(ddof=1)) if values.size > 1 else None,
            "valid_samples": int(values.size)}


def self_check():
    truth = np.array([[1., -2., 3.], [2., -4., 6.]])
    result = trace_metrics(truth * .5, truth)
    np.testing.assert_allclose(result["zero_lag_cc"], 1)
    np.testing.assert_allclose(result["relative_peak_amplitude_error_percent"], 50)
    assert result["cc_valid_channels"] == result["peak_valid_channels"] == 2
    np.testing.assert_allclose(trace_metrics(-truth, truth)["zero_lag_cc"], -1)
    assert trace_metrics(np.zeros_like(truth), truth)["zero_lag_cc"] is None
    assert trace_metrics(truth, np.zeros_like(truth))["relative_peak_amplitude_error_percent"] is None
    assert summary([1., 3., None]) == {"mean": 2., "std_ddof1": np.sqrt(2), "valid_samples": 2}
    q = metrics(truth * 2, truth, truth * .5)
    assert q["relative_l2"] == .5
    np.testing.assert_allclose(10 * np.log10(q["noise_rms"]**2 / q["rmse"]**2), 20 * np.log10(2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("reporting_metrics_20261110.json"))
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("self-check passed")
        return
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    root = Path(__file__).resolve().parents[2]
    source = root / "outputs/das_4gpu_test_gpu7"
    metadata_path = source / "evaluation_results.json"
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert meta["status"] == "completed" and meta["split"] == "test"
    assert meta["ssim_data_range"] == 5.70703125
    arrays, paths = [], [metadata_path]
    for key, dtype in [("inputs_path", "float16"), ("targets_path", "float16"), ("predictions_path", "float32")]:
        path = source / meta[key]
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        assert array.shape == (36, 128, 4096) and array.dtype == np.dtype(dtype)
        assert np.isfinite(array).all()
        arrays.append(array)
        paths.append(path)
    hashes = {str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for key, metric_key in [("per_sample", "metrics"), ("baseline_per_sample", "baseline_metrics")]:
        assert [r["sample_index"] for r in meta[key]] == list(range(36))
        np.testing.assert_allclose(np.mean([r["ssim"] for r in meta[key]]),
                                   meta[metric_key]["ssim_mean_per_sample"], rtol=1e-12)
    rows = []
    for i in range(36):
        x, y, p = (a[i].astype(np.float64) for a in arrays)
        noise_ss = float(np.sum((x - y)**2))
        row = {"sample_index": i}
        for label, candidate, metadata_key in [("noisy", x, "baseline_per_sample"), ("prediction", p, "per_sample")]:
            q = metrics(x, y, candidate)
            np.testing.assert_allclose(q["rmse"], meta[metadata_key][i]["rmse"], rtol=1e-12)
            np.testing.assert_allclose(q["relative_l2"], meta[metadata_key][i]["relative_l2"], rtol=1e-12)
            row[label] = {
                "snr_improvement_db": float(10 * np.log10(noise_ss / q["error_ss"]))
                    if noise_ss > 0 and q["error_ss"] > 0 else None,
                "relative_l2": q["relative_l2"],
                "ssim": meta[metadata_key][i]["ssim"],
                **trace_metrics(candidate, y),
            }
        rows.append(row)
    keys = ["snr_improvement_db", "relative_l2", "zero_lag_cc", "ssim", "relative_peak_amplitude_error_percent"]
    result = {
        "date": "2026-11-10", "checkpoint_progress": meta["checkpoint_progress"],
        "shape": [36, 128, 4096], "calculation_dtype": "float64",
        "window_samples": [0, 4096], "sample_rate_hz_project_declared": 400,
        "window_reason": "No signal window was predefined; use the full record for main-peak evaluation, not weak-signal amplitude preservation.",
        "aggregation": "SNR/L2 per sample; CC/peak per channel then mean within sample; SSIM from evaluation JSON; mean and sample std(ddof=1) across 36 samples.",
        "definitions": {
            "snr_improvement_db": "10*log10(sum((X-Y)^2)/sum((P-Y)^2)); full-sample sums",
            "relative_l2": "sqrt(sum((P-Y)^2)/sum(Y^2)); full-sample sums",
            "zero_lag_cc": "sum_t(P*Y)/sqrt(sum_t(P^2)*sum_t(Y^2)); no demeaning, shift, or absolute value",
            "relative_peak_amplitude_error_percent": "100*abs(max_t(abs(P))/max_t(abs(Y))-1); full record",
            "ssim": "Copied per-sample values; signed 2D Gaussian11 sigma1.5, population covariance, reflect padding, mean including boundary; data_range=5.70703125; not recomputed here",
            "invalid_policy": "Zero denominator yields null and is excluded with valid counts; zero prediction CC undefined; zero target peak error undefined; zero noise/error SNR undefined or infinite is stored as null, never epsilon-clipped.",
        },
        "arrival_time_mae": {"status": "not_computed", "reason": "No verified per-channel P/S onset labels for this formal test set and no validated fixed picker/matching rule; example sample metadata is not a substitute."},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        "summary": {label: {key: summary([r[label][key] for r in rows]) for key in keys} for label in ("noisy", "prediction")},
        "per_sample": rows, "source_sha256": hashes,
        "reproduction_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    assert hashes == {str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["summary"], indent=2))
    print(f"Saved {args.output}; source hashes unchanged")


if __name__ == "__main__":
    main()
