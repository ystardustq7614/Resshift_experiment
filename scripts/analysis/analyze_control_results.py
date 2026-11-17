"""Compare completed clean/noise/noisy controls without rerunning inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signal_metrics(prediction, truth):
    signal_ss = np.sum(truth**2)
    pred_ss = np.sum(prediction**2)
    a = np.sum(prediction**2, axis=-1)
    b = np.sum(truth**2, axis=-1)
    valid = (a > 0) & (b > 0)
    cc = np.sum(prediction * truth, axis=-1)[valid] / np.sqrt(a[valid] * b[valid])
    truth_peak = np.max(np.abs(truth), axis=-1)
    peak_valid = truth_peak > 0
    peak_error = 100 * np.abs(np.max(np.abs(prediction), axis=-1)[peak_valid] / truth_peak[peak_valid] - 1)
    return {
        "rmse": float(np.sqrt(np.mean((prediction - truth)**2))),
        "relative_l2": float(np.sqrt(np.sum((prediction - truth)**2) / signal_ss)) if signal_ss > 0 else None,
        "zero_lag_cc_mean_trace": float(cc.mean()) if cc.size else None,
        "cc_valid_traces": int(cc.size),
        "projection_gain": float(np.sum(prediction * truth) / signal_ss) if signal_ss > 0 else None,
        "rms_ratio": float(np.sqrt(pred_ss / signal_ss)) if signal_ss > 0 else None,
        "mean_peak_amplitude_error_percent": float(peak_error.mean()) if peak_error.size else None,
        "truth_rms": float(np.sqrt(np.mean(truth**2))),
        "output_rms": float(np.sqrt(np.mean(prediction**2))),
    }


def noise_metrics(prediction, noise):
    input_ss, output_ss = np.sum(noise**2), np.sum(prediction**2)
    ratio = float(output_ss / input_ss) if input_ss > 0 else None
    return {"input_rms": float(np.sqrt(np.mean(noise**2))),
            "output_rms": float(np.sqrt(np.mean(prediction**2))),
            "residual_energy_percent": 100 * ratio if ratio is not None else None,
            "removed_energy_percent": 100 * (1 - ratio) if ratio is not None else None,
            "relative_l2": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("outputs/weak_signal_controls_20261112"))
    parser.add_argument("--output", type=Path, default=Path("outputs/weak_signal_controls_20261112/analysis_20261112.json"))
    args = parser.parse_args()
    # Exact scaling separates waveform agreement from amplitude recovery.
    test = np.array([[[1., -2., 3.]]])
    q = signal_metrics(.5 * test, test)
    np.testing.assert_allclose([q["zero_lag_cc_mean_trace"], q["rms_ratio"], q["relative_l2"], q["mean_peak_amplitude_error_percent"]], [1, .5, .5, 50])
    np.testing.assert_allclose(noise_metrics(.5 * test, test)["residual_energy_percent"], 25)
    assert signal_metrics(test * 0, test)["zero_lag_cc_mean_trace"] is None
    assert not args.output.exists(), f"Refusing to overwrite {args.output}"
    arrays, metadata, paths = {}, {}, []
    for case in ("clean_only", "noise_only", "noisy_baseline"):
        folder = args.results / case
        path = folder / "evaluation_results.json"
        m = json.loads(path.read_text(encoding="utf-8"))
        assert m["status"] == "completed" and m["num_samples"] == 36
        assert m["checkpoint_progress"] == {"epoch": 107, "global_step": 1620}
        assert m["seed"] == 20261027 and m["precision"] == "bf16" and m["diffusion_steps"] == 15 and m["clip_denoised"] is False
        metadata[case] = m
        paths.append(path)
        arrays[case] = {}
        for name in ("inputs", "targets", "predictions"):
            p = folder / m[name + "_path"]
            a = np.load(p, mmap_mode="r", allow_pickle=False)
            assert a.shape == (36, 128, 4096) and np.isfinite(a).all()
            arrays[case][name] = a
            paths.append(p)
    y = arrays["clean_only"]["targets"]
    np.testing.assert_array_equal(arrays["clean_only"]["inputs"], y)
    np.testing.assert_array_equal(arrays["noisy_baseline"]["targets"], y)
    for i in range(36):
        np.testing.assert_array_equal(arrays["noise_only"]["inputs"][i], arrays["noisy_baseline"]["inputs"][i].astype(np.float32) - y[i].astype(np.float32))
    assert not np.any(arrays["noise_only"]["targets"])
    for m in metadata.values():
        assert m["model_config"] == metadata["clean_only"]["model_config"]
        assert m["diffusion_config"] == metadata["clean_only"]["diffusion_config"]
    regions = {}
    windows = {"full": (slice(None), slice(None), slice(None)),
               "tail_6_10.24s": (slice(None), slice(None), slice(2400, 4096)),
               "sample0_ch64_8_9s": (slice(0, 1), slice(64, 65), slice(3200, 3600))}
    for region, selection in windows.items():
        truth = y[selection].astype(np.float64)
        rows = {}
        for case in ("clean_only", "noisy_baseline"):
            pred = arrays[case]["predictions"][selection].astype(np.float64)
            rows[case] = signal_metrics(pred, truth)
            if region == "full":
                np.testing.assert_allclose(rows[case]["relative_l2"], metadata[case]["metrics"]["relative_l2_global"], rtol=1e-12)
                np.testing.assert_allclose(rows[case]["rmse"], metadata[case]["metrics"]["rmse_global"], rtol=1e-12)
        rows["noise_only"] = noise_metrics(arrays["noise_only"]["predictions"][selection].astype(np.float64), arrays["noise_only"]["inputs"][selection].astype(np.float64))
        regions[region] = rows
    result = {"status": "completed", "scope": "36 completed samples per condition; float64 postprocessing", "sample_rate_hz": 400,
              "definitions": {"signal_metrics": "Full/tail L2, gain and RMS ratio pool all selected samples/channels/time; CC and peak error are unweighted per-trace means; zero-lag CC is uncentered and signed.",
                              "noise_metrics": "Pure-noise control only: 100*sum(output^2)/sum(input^2). Relative L2 to the zero target is undefined.",
                              "tail": "Fixed [2400,4096) time segment used in previous analysis; sample0/ch64 case is [3200,3600)."},
              "checkpoint_progress": metadata["clean_only"]["checkpoint_progress"],
              "precision": "bf16", "seed": 20261027,
              "elapsed_seconds": {k: v["elapsed_seconds"] for k, v in metadata.items()},
              "ssim_full_from_evaluation": {k: v["metrics"]["ssim_mean_per_sample"] for k, v in metadata.items()},
              "regions": regions, "source_sha256": {str(p): digest(p) for p in paths},
              "script_sha256": digest(Path(__file__))}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(regions, indent=2))
    print("All input/configuration/metric checks passed; saved", args.output)


if __name__ == "__main__":
    main()
