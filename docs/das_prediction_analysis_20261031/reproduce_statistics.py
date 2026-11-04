"""Recompute the report from saved evaluation arrays; no model or GPU required."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def metrics(x, y, prediction):
    error = prediction - y
    signal_ss = float(np.sum(y * y))
    error_ss = float(np.sum(error * error))
    return {
        "elements": int(y.size),
        "signal_ss": signal_ss,
        "error_ss": error_ss,
        "rmse": (error_ss / y.size) ** 0.5,
        "relative_l2": (error_ss / signal_ss) ** 0.5 if signal_ss else None,
        "truth_rms": (signal_ss / y.size) ** 0.5,
        "noise_rms": float(np.sqrt(np.mean((x - y) ** 2))),
        "signal_projection_gain": float(np.sum(prediction * y) / signal_ss) if signal_ss else None,
    }


def tiles(array):
    n, channels, time = array.shape
    stop = time // 100 * 100
    return (array[:, :, :stop].reshape(n, channels // 8, 8, stop // 100, 100)
            .transpose(0, 1, 3, 2, 4).reshape(-1, 800))


def pearson(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def local_metrics(x, y, p):
    result = metrics(x, y, p)
    error, noise = p - y, x - y
    signal_ss, noise_ss = np.sum(y * y), np.sum(noise * noise)
    result.update(prediction_truth_pearson=pearson(p, y),
                  residual_noise_pearson=pearson(error, noise),
                  residual_negative_truth_pearson=pearson(error, -y),
                  prediction_rms_ratio=float(np.sqrt(np.sum(p * p) / signal_ss)),
                  snr_db=float(10 * np.log10(signal_ss / noise_ss)) if noise_ss > 0 else None)
    np.testing.assert_allclose(result["relative_l2"] ** 2,
        result["prediction_rms_ratio"] ** 2 + 1 - 2 * result["signal_projection_gain"], atol=1e-12)
    return result


def self_check():
    y = np.ones((1, 2, 2), dtype=np.float64)
    result = metrics(y * 2, y, y * 1.5)
    assert result["signal_ss"] == 4 and result["error_ss"] == 1
    assert result["rmse"] == result["relative_l2"] == 0.5
    a = np.arange(1 * 16 * 209).reshape(1, 16, 209)
    t = tiles(a)
    assert t.shape == (4, 800)
    np.testing.assert_array_equal(t[0], a[0, :8, :100].ravel())
    np.testing.assert_array_equal(t[1], a[0, :8, 100:200].ravel())
    # A pooled ratio differs from the arithmetic mean of tile ratios.
    assert np.isclose(np.sqrt((1 + 1) / (1 + 100)), np.sqrt(2 / 101))
    assert not np.isclose(np.sqrt(2 / 101), (1 + 0.1) / 2)
    assert pearson(np.ones(4), np.arange(4)) is None
    np.testing.assert_allclose(pearson(np.arange(4), -np.arange(4)), -1)
    a = np.array([-2., -1., 1., 2.])
    q = local_metrics(a + 1, a, a * 0.5)
    assert q["relative_l2"] == q["prediction_rms_ratio"] == 0.5
    np.testing.assert_allclose(q["residual_negative_truth_pearson"], 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("self-check passed")
        return
    root = args.repo_root.resolve()
    source = root / "outputs/das_4gpu_test_gpu7"
    metadata_path = source / "evaluation_results.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["status"] == "completed"
    arrays = []
    source_paths = [metadata_path]
    for key, dtype in [("inputs_path", "float16"), ("targets_path", "float16"),
                       ("predictions_path", "float32")]:
        path = source / metadata[key]
        a = np.load(path, allow_pickle=False)
        assert a.shape == (36, 128, 4096) and a.dtype == np.dtype(dtype)
        assert np.isfinite(a).all()
        arrays.append(a.astype(np.float64))
        source_paths.append(path)
    x, y, p = arrays
    error, noise = p - y, x - y
    result = {"sample_rate_hz_assumed_from_project": 400,
              "checkpoint_progress": metadata["checkpoint_progress"],
              "calculation_dtype": "float64", "shape": list(y.shape)}
    result["overall"] = metrics(x, y, p)
    np.testing.assert_allclose(result["overall"]["rmse"], metadata["metrics"]["rmse_global"], rtol=1e-12)
    np.testing.assert_allclose(result["overall"]["relative_l2"], metadata["metrics"]["relative_l2_global"], rtol=1e-12)
    result["time_segments"] = []
    for start, stop in [(0, 2400), (2400, 4096)]:
        q = metrics(x[:, :, start:stop], y[:, :, start:stop], p[:, :, start:stop])
        q.update(start=start, stop=stop,
                 signal_energy_share=q["signal_ss"] / result["overall"]["signal_ss"],
                 error_energy_share=q["error_ss"] / result["overall"]["error_ss"])
        result["time_segments"].append(q)
    for key in ("signal_ss", "error_ss", "elements"):
        np.testing.assert_allclose(sum(s[key] for s in result["time_segments"]), result["overall"][key], rtol=1e-12)
    result["per_second"] = []
    for start in range(0, 4096, 400):
        stop = min(start + 400, 4096)
        result["per_second"].append(dict(start=start, stop=stop,
            **metrics(x[:, :, start:stop], y[:, :, start:stop], p[:, :, start:stop])))
    truth_tiles, noise_tiles, error_tiles, pred_tiles = map(tiles, (y, noise, error, p))
    signal_energy = np.mean(truth_tiles ** 2, axis=1)
    noise_energy = np.mean(noise_tiles ** 2, axis=1)
    error_energy = np.mean(error_tiles ** 2, axis=1)
    snr = 10 * np.log10((signal_energy + 1e-20) / (noise_energy + 1e-20))
    result["snr_tile_method"] = dict(channel_size=8, time_size=100, stop=4000,
        tile_count=int(snr.size), epsilon=1e-20, min_snr=float(snr.min()), max_snr=float(snr.max()),
        zero_signal_tiles=int((signal_energy == 0).sum()), zero_noise_tiles=int((noise_energy == 0).sum()))
    bins = [(-np.inf, -10, "< -10"), (-10, 0, "[-10, 0)"), (0, 10, "[0, 10)"),
            (10, 20, "[10, 20)"), (20, np.inf, ">= 20")]
    result["snr_bins"] = []
    for lo, hi, label in bins:
        mask = (snr >= lo) & (snr < hi)
        den = float(signal_energy[mask].sum())
        result["snr_bins"].append(dict(label=label, count=int(mask.sum()),
            relative_l2=float(np.sqrt(error_energy[mask].sum() / den)),
            signal_projection_gain=float(np.sum(pred_tiles[mask] * truth_tiles[mask]) /
                                         np.sum(truth_tiles[mask] ** 2))))
    assert sum(b["count"] for b in result["snr_bins"]) == 23040
    result["channel_groups"] = [dict(start=a, stop=a + 16,
        **metrics(x[:, a:a+16], y[:, a:a+16], p[:, a:a+16])) for a in range(0, 128, 16)]
    result["residual_noise_pearson"] = float(np.corrcoef(error.ravel(), noise.ravel())[0, 1])
    result["lag_rmse"] = {}
    for lag in range(-3, 4):
        a = y[:, :, max(0, lag):4096 + min(0, lag)]
        b = p[:, :, max(0, -lag):4096 + min(0, -lag)]
        result["lag_rmse"][str(lag)] = float(np.sqrt(np.mean((a - b) ** 2)))
    result["periodic_squared_relative_error_cv"] = []
    for period in (8, 16, 32, 64):
        ch = np.array([np.sum(error[:, i::period] ** 2) / np.sum(y[:, i::period] ** 2) for i in range(period)])
        ti = np.array([np.sum(error[:, :, i::period] ** 2) / np.sum(y[:, :, i::period] ** 2) for i in range(period)])
        result["periodic_squared_relative_error_cv"].append(dict(period=period,
            channel=float(ch.std(ddof=0) / ch.mean()), time=float(ti.std(ddof=0) / ti.mean())))
    window = np.hanning(4096)
    fy, fp = np.fft.rfft(y * window, axis=-1), np.fft.rfft(p * window, axis=-1)
    frequencies = np.fft.rfftfreq(4096, d=1 / 400)
    spectral_error = np.abs(fp - fy) ** 2
    result["spectral_error_shares"] = []
    for lo, hi in [(0, 10), (10, 30), (30, 200.01)]:
        mask = (frequencies >= lo) & (frequencies < hi)
        result["spectral_error_shares"].append(dict(low_hz=lo, high_exclusive_hz=hi,
            share=float(spectral_error[:, :, mask].sum() / spectral_error.sum())))
    log_path = root / "runs/das_4gpu/training_log.jsonl"
    config_path = root / "runs/das_4gpu/resolved_config.json"
    source_paths.extend([log_path, config_path])
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    result["training_loss_windows"] = []
    for lo, hi in [(70, 80), (80, 90), (90, 100), (100, 108)]:
        group = [r for r in rows if "mean_loss" in r and lo <= r["epoch"] < hi]
        epochs = sorted({r["epoch"] for r in group})
        means = [np.mean([r["mean_loss"] for r in group if r["epoch"] == epoch]) for epoch in epochs]
        result["training_loss_windows"].append(dict(start_epoch=lo, stop_epoch=hi,
            updates=len(group), epoch_update_counts={str(ep):sum(r["epoch"] == ep for r in group) for ep in epochs},
            mean=float(np.mean([r["mean_loss"] for r in group])),
            epoch_mean_std=float(np.std(means, ddof=0)), last_lr=group[-1]["lr"]))
    result["loss_relative_drop_last_windows"] = 1 - result["training_loss_windows"][-1]["mean"] / result["training_loss_windows"][-2]["mean"]
    result["selected_waveform_cases"] = []
    first_dir = root / "visualization/das_4gpu_test_gpu7_selected_waveforms_6cases"
    second_dir = root / "visualization/das_4gpu_test_gpu7_signal_decomposition_and_neighbors_7cases"
    first_meta = json.loads((first_dir / "plot_metadata.json").read_text(encoding="utf-8"))
    second_meta = json.loads((second_dir / "plot_metadata.json").read_text(encoding="utf-8"))
    for row in first_meta["figures"]:
        i, c = row["sample_index"], row["channel_index"]
        a, b = row["time_samples"]
        q = local_metrics(x[i, c, a:b], y[i, c, a:b], p[i, c, a:b])
        losses = {d:float(np.sqrt(np.mean((p[i, c, a+d:b+d] - y[i, c, a:b]) ** 2))) for d in range(-20, 21)}
        best = min(losses, key=losses.get)
        q.update(priority=row["priority"], sample=i, channel=c, start=a, stop=b,
                 best_prediction_shift_samples=best,
                 best_shift_relative_l2=losses[best] / q["truth_rms"])
        result["selected_waveform_cases"].append(q)
    result["decomposition_cases"] = []
    for row in second_meta["figures"]:
        if row["figure_id"].startswith("B"):
            continue
        i, c = row["sample_index"], row["channels"][0]
        a, b = row["time_samples"]
        q = local_metrics(x[i, c, a:b], y[i, c, a:b], p[i, c, a:b])
        spectrum = np.fft.rfft(noise[i, c])
        spectrum[frequencies > 30] = 0
        low_noise = np.fft.irfft(spectrum, n=4096)[a:b]
        q.update(figure_id=row["figure_id"], sample=i, channel=c, start=a, stop=b,
                 residual_noise_lowpass_30hz_pearson=pearson(error[i, c, a:b], low_noise))
        result["decomposition_cases"].append(q)
    result["neighbor_cases"] = []
    for row in second_meta["figures"]:
        if not row["figure_id"].startswith("B"):
            continue
        i, cs = row["sample_index"], row["channels"]
        a, b = row["time_samples"]
        pairs = []
        for c, d in zip(cs[:-1], cs[1:]):
            pairs.append(dict(channels=[c, d],
                noise_pearson=pearson(noise[i, c, a:b], noise[i, d, a:b]),
                residual_pearson=pearson(error[i, c, a:b], error[i, d, a:b]),
                truth_pearson=pearson(y[i, c, a:b], y[i, d, a:b])))
        result["neighbor_cases"].append(dict(figure_id=row["figure_id"], sample=i, start=a, stop=b,
            adjacent_pairs=pairs, channels=[dict(channel=c, **local_metrics(x[i,c,a:b], y[i,c,a:b], p[i,c,a:b])) for c in cs]))
    result["a2_noise_contrast"] = [dict(start=a, stop=b,
        **local_metrics(x[12,90,a:b], y[12,90,a:b], p[12,90,a:b])) for a,b in [(800,1000),(1040,1100)]]
    result["snr_matched_window_contrast"] = dict(sample=12,
        method="Single channel, equal 60-point windows; early [940:1000], late [1040:1100]",
        channels=[dict(channel=c,
            early=dict(start=940, stop=1000,
                **local_metrics(x[12,c,940:1000], y[12,c,940:1000], p[12,c,940:1000])),
            late=dict(start=1040, stop=1100,
                **local_metrics(x[12,c,1040:1100], y[12,c,1040:1100], p[12,c,1040:1100])))
            for c in range(88, 93)])
    assert all(q["early"]["elements"] == q["late"]["elements"] == 60
               for q in result["snr_matched_window_contrast"]["channels"])
    result["supplementary_figure_sha256"] = {}
    for folder, meta in [(first_dir, first_meta), (second_dir, second_meta)]:
        source_paths.append(folder / "plot_metadata.json")
        for name, expected in meta["source_sha256"].items():
            actual_path = source / name.replace("\\", "/").rsplit("/", 1)[-1]
            assert hashlib.sha256(actual_path.read_bytes()).hexdigest() == expected
        for row in meta["figures"]:
            path = folder / row["file"]
            result["supplementary_figure_sha256"][str(path.relative_to(root)).replace("\\", "/")] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(result["selected_waveform_cases"]) == 6
    assert len(result["decomposition_cases"]) == 4 and len(result["neighbor_cases"]) == 3
    assert len(result["supplementary_figure_sha256"]) == 13
    dataset = root / "DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/dataset"
    result["local_dataset_inventory"] = []
    for split in ("train", "val", "test"):
        for kind in ("x", "y"):
            path = dataset / f"{split}_{kind}.npy"
            if path.exists():
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                result["local_dataset_inventory"].append(dict(path=str(path.relative_to(root)).replace("\\", "/"),
                    shape=list(array.shape), dtype=str(array.dtype)))
    result["source_sha256"] = {str(p.relative_to(root)).replace("\\", "/"):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    result["reproduction_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out = Path(__file__).with_name("statistics.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(out)
    print("all checks passed; source arrays were only read")


if __name__ == "__main__":
    main()
