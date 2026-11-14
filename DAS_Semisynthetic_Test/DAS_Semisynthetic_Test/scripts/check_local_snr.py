"""Decompose local SNR against each record's full-field mean powers, read-only."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

from check_snr_baseline import snr, write_csv

FS = 400.0  # Declared sampling rate; physical channel spacing is unavailable.
WIDTHS = (256, 512)
CATEGORIES = ("signal_lower", "noise_higher", "both", "not_worse",
              "zero_signal", "zero_noise", "zero_both")
LABELS = ("Signal lower", "Noise higher", "Both", "Not worse than full",
          "Zero signal", "Zero noise", "Zero both")
COLORS = ("#2878b5", "#ef8a32", "#ba425b", "#6c9c73", "#777777", "#bbbbbb", "#eeeeee")


def categories(dy, dn, py, pn):
    code = np.full(py.shape, 3, dtype=int)
    worse = np.zeros(py.shape, dtype=bool)
    positive = (py > 0) & (pn > 0)
    worse[positive] = dy[positive] - dn[positive] < -1e-10
    code[worse & (dy < 0)] = 0
    code[worse & (dy >= 0)] = 1
    code[worse & (dy < 0) & (dn > 0)] = 2
    code[(py == 0) & (pn > 0)] = 4
    code[(py > 0) & (pn == 0)] = 5
    code[(py == 0) & (pn == 0)] = 6
    return code


def window_metrics(x, y, length, channels=8):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or x.shape != y.shape or not np.isfinite([x, y]).all():
        raise ValueError("Expected finite matching [channel, time] arrays")
    h, w = y.shape
    if h % channels or w % length:
        raise ValueError("Non-overlapping windows must tile the entire record")
    sy, sn = y ** 2, (x - y) ** 2
    full_y, full_n = float(sy.mean()), float(sn.mean())
    if full_y <= 0 or full_n <= 0:
        raise ValueError("Zero full-record energy requires a separate reference definition")
    shape = (h // channels, channels, w // length, length)
    py, pn = [a.reshape(shape).mean(axis=(1, 3)) for a in (sy, sn)]
    local = snr(py, pn)
    dy, dn = snr(py, full_y), snr(pn, full_n)
    full_snr = float(snr(full_y, full_n))
    finite = np.isfinite(local) & np.isfinite(dy) & np.isfinite(dn)
    error = float(np.max(np.abs(local[finite] - full_snr - dy[finite] + dn[finite]), initial=0))
    if error > 1e-10 or not np.allclose([py.mean(), pn.mean()], [full_y, full_n], rtol=1e-12, atol=0):
        raise AssertionError("SNR decomposition or full-field energy conservation failed")
    return {"signal_power": py, "noise_power": pn,
            "signal_rms": np.sqrt(py), "noise_rms": np.sqrt(pn),
            "local_snr_db": local, "delta_signal_db": dy, "delta_noise_db": dn,
            "delta_snr_db": local - full_snr,
            "code": categories(dy, dn, py, pn),
            "full_signal_power": full_y, "full_noise_power": full_n,
            "full_snr_db": full_snr, "identity_max_error_db": error}


def self_check():
    y = np.array([[1, 1, 3, 3], [1, 1, 3, 3]], dtype=float)
    m = window_metrics(y + 1, y, 2, channels=1)
    assert np.allclose(m["local_snr_db"], [[0, 10 * np.log10(9)]] * 2)
    assert np.array_equal(m["code"], [[0, 3]] * 2)
    assert np.isclose(m["full_signal_power"], 5)
    scaled = window_metrics((y + 1) / 7, y / 7, 2, channels=1)
    for key in ("local_snr_db", "delta_signal_db", "delta_noise_db"):
        assert np.allclose(m[key], scaled[key])
    dy, dn = np.array([-3, 2, -3, -3, 0]), np.array([-1, 3, 2, -4, 0])
    assert np.array_equal(categories(dy, dn, np.ones(5), np.ones(5)), [0, 1, 2, 3, 3])
    yz, nz = np.array([[0, 0, 1, 1]]), np.array([[0, 1, 0, 1]])
    z = window_metrics(yz + nz, yz, 1, channels=1)
    assert np.array_equal(z["code"], [[6, 4, 5, 3]])
    assert np.isnan(z["local_snr_db"][0, 0])
    assert np.isneginf(z["local_snr_db"][0, 1])
    assert np.isposinf(z["local_snr_db"][0, 2])
    for bad_x, bad_y, length in [(y[:, :3], y[:, :3], 2),
                                 (y[:, :2], y, 2),
                                 (y * np.nan, y, 2)]:
        try:
            window_metrics(bad_x, bad_y, length, channels=1)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid input was accepted")


def number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def summarize(rows, threshold):
    low = [r for r in rows if r["category"] == "zero_signal" or
           (r["local_snr_db"] is not None and r["local_snr_db"] < threshold)]
    result = {"threshold_db": threshold, "n_windows": len(rows), "n_low": len(low),
              "low_fraction": len(low) / len(rows),
              "n_finite_snr": sum(r["local_snr_db"] is not None for r in rows)}
    for category in CATEGORIES:
        result[f"{category}_all_count"] = sum(r["category"] == category for r in rows)
        result[f"{category}_low_count"] = sum(r["category"] == category for r in low)
        result[f"{category}_low_fraction"] = (
            result[f"{category}_low_count"] / len(low) if low else None)
    for key in ("local_snr_db", "delta_signal_db", "delta_noise_db"):
        values = [r[key] for r in low if r[key] is not None]
        result[f"low_{key}_median"] = float(np.median(values)) if values else None
    return result


def category_summaries(rows):
    result = []
    for width in WIDTHS:
        for threshold in (0, -10):
            for category in CATEGORIES[:4]:
                group = [r for r in rows if r["window_samples"] == width and r["category"] == category
                         and r["local_snr_db"] is not None and r["local_snr_db"] < threshold]
                record = {"window_samples": width, "threshold_db": threshold, "category": category, "n": len(group)}
                for key in ("local_snr_db", "delta_signal_db", "delta_noise_db", "delta_snr_db"):
                    record[f"median_{key}"] = float(np.median([r[key] for r in group])) if group else None
                record["signal_loss_exceeds_noise_rise_count"] = sum(
                    max(0, -r["delta_signal_db"]) > max(0, r["delta_noise_db"]) for r in group)
                result.append(record)
    return result


def overview(rows, summaries, output):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), layout="constrained")
    for i, width in enumerate(WIDTHS):
        subset = [r for r in rows if r["window_samples"] == width and r["local_snr_db"] is not None]
        dy, dn = [np.array([r[key] for r in subset]) for key in ("delta_signal_db", "delta_noise_db")]
        ax = axes[i, 0]
        plot = ax.hist2d(dy, dn, bins=75, norm=LogNorm(), cmap="viridis")
        ax.axhline(0, color="white", lw=.8, ls="--")
        ax.axvline(0, color="white", lw=.8, ls="--")
        ax.set(xlabel="Signal power vs full record (dB)", ylabel="Noise power vs full record (dB)",
               title=f"8 x {width} ({width / FS:.2f} s): all windows")
        fig.colorbar(plot[3], ax=ax, label="Window count")
        ax = axes[i, 1]
        group = [r for r in summaries if r["window_samples"] == width and r["split"] == "all"]
        bottom = np.zeros(len(group))
        for code, category in enumerate(CATEGORIES[:4]):
            fractions = np.array([r[f"{category}_low_fraction"] or 0 for r in group]) * 100
            ax.bar(range(len(group)), fractions, bottom=bottom, color=COLORS[code], label=LABELS[code])
            for j, value in enumerate(fractions):
                if value >= 6:
                    ax.text(j, bottom[j] + value / 2, f"{value:.1f}%", ha="center", va="center", fontsize=9, color="white")
            bottom += fractions
        ax.set(xticks=range(len(group)), xticklabels=[f"SNR < {r['threshold_db']} dB\nn={r['n_low']:,}" for r in group],
               ylabel="Share within low-SNR windows (%)", ylim=(0, 100), title="Decomposition vs each full record")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.14), ncols=2)
        ax = axes[i, 2]
        values = [r["local_snr_db"] for r in subset]
        bins = np.linspace(min(values), max(values), 81)
        for split in ("train", "val", "test"):
            values = [r["local_snr_db"] for r in subset if r["split"] == split]
            ax.hist(values, bins=bins, density=True, histtype="step", lw=1.5, label=split)
        ax.axvline(0, color="gray", ls="--", lw=.8)
        ax.axvline(-10, color="gray", ls=":", lw=.8)
        ax.set(xlabel="Local SNR (dB)", ylabel="Density", title="Local SNR distribution (full range)")
        ax.legend()
    fig.suptitle("Local SNR: signal attenuation and noise enhancement relative to each record", fontsize=14)
    fig.savefig(output / "overview.png", dpi=170)
    plt.close(fig)


def select_cases(rows):
    selected = []
    for category in CATEGORIES[:4]:
        group = [r for r in rows if r["window_samples"] == 256 and r["category"] == category
                 and r["local_snr_db"] is not None and r["local_snr_db"] < 0]
        if not group:
            continue
        values = np.array([[r[k] for k in ("local_snr_db", "delta_signal_db", "delta_noise_db")] for r in group])
        spread = np.quantile(values, .75, axis=0) - np.quantile(values, .25, axis=0)
        spread[spread == 0] = 1
        distance = np.sum(((values - np.median(values, axis=0)) / spread) ** 2, axis=1)
        selected.append({**group[int(np.argmin(distance))], "selection": "nearest category median in SNR/deltaY/deltaN, IQR-scaled"})
    # Explicit follow-up of the strongest full-record discrepancy in the earlier baseline.
    group = [r for r in rows if r["window_samples"] == 256 and r["split"] == "train" and r["local_index"] == 132]
    if group:
        selected.append({**max(group, key=lambda r: r["noise_power"]), "selection": "train[132] maximum noise-power window"})
    return selected


def case_figures(case, data, folder, index):
    split, sample = case["split"], case["local_index"]
    x, y = [np.asarray(np.load(data / f"{split}_{kind}.npy", mmap_mode="r", allow_pickle=False)[sample], dtype=np.float64)
            for kind in ("x", "y")]
    n = x - y
    m = window_metrics(x, y, 256)
    stem = f"case_{index:02d}_{split}_{sample:03d}_{case['category']}"
    extent = (0, x.shape[1] / FS, x.shape[0] - .5, -.5)
    fig, axes = plt.subplots(2, 3, figsize=(17, 8), layout="constrained", sharex=True, sharey=True)
    positive = np.r_[m["signal_rms"].ravel(), m["noise_rms"].ravel()]
    positive = positive[positive > 0]
    rms_norm = LogNorm(vmin=float(positive.min()), vmax=float(positive.max()))
    delta_limit = max(np.max(np.abs(m["delta_signal_db"])), np.max(np.abs(m["delta_noise_db"])))
    specs = [("signal_rms", "Signal RMS", "viridis", {"norm": rms_norm}),
             ("noise_rms", "Noise RMS (same scale)", "viridis", {"norm": rms_norm}),
             ("local_snr_db", "Local SNR (dB)", "RdBu_r", {"norm": TwoSlopeNorm(vmin=-95, vcenter=0, vmax=45)}),
             ("delta_signal_db", "Signal power vs full record (dB)", "RdBu_r", {"vmin": -delta_limit, "vmax": delta_limit}),
             ("delta_noise_db", "Noise power vs full record (dB)", "RdBu_r", {"vmin": -delta_limit, "vmax": delta_limit}),
             ("code", "Category vs full record (all windows)", ListedColormap(COLORS), {"vmin": -.5, "vmax": 6.5})]
    for ax, (key, title, cmap, options) in zip(axes.ravel(), specs):
        im = ax.imshow(m[key], extent=extent, origin="upper", aspect="auto", interpolation="nearest", cmap=cmap, **options)
        ax.set(title=title, xlabel="Time (s)", ylabel="Channel index")
        ax.add_patch(Rectangle((case["time_start_sample"] / FS, case["channel_start"] - .5),
                               256 / FS, 8, fill=False, edgecolor="black", lw=1.6))
        bar = fig.colorbar(im, ax=ax, shrink=.85)
        if key == "code":
            bar.set_ticks(range(len(CATEGORIES)), labels=LABELS)
            bar.ax.tick_params(labelsize=8)
    fig.suptitle(f"{split}[{sample}] | full SNR {m['full_snr_db']:.2f} dB | black box = selected window\n"
                 "RMS scales shared within this record; delta scales shared; SNR display range [-95,45] dB", fontsize=12)
    fig.savefig(folder / f"{stem}_maps.png", dpi=160)
    plt.close(fig)
    c0, c1, t0, t1 = [case[k] for k in ("channel_start", "channel_stop", "time_start_sample", "time_stop_sample")]
    arrays = [a[c0:c1, t0:t1] for a in (y, n, x)]
    limit = max(float(np.abs(a).max()) for a in arrays)
    fig = plt.figure(figsize=(16, 8), layout="constrained")
    grid = fig.add_gridspec(2, 3)
    for i, (a, label) in enumerate(zip(arrays, ("Clean Y", "Noise X-Y", "Noisy X"))):
        ax = fig.add_subplot(grid[0, i])
        im = ax.imshow(a, extent=(t0 / FS, t1 / FS, c1 - .5, c0 - .5), aspect="auto", origin="upper",
                       interpolation="nearest", cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set(title=label, xlabel="Time (s)", ylabel="Channel index")
        fig.colorbar(im, ax=ax, label="Shared amplitude scale")
    ax = fig.add_subplot(grid[1, :])
    channel = (c0 + c1) // 2
    times = np.arange(t0, t1) / FS
    for a, label, color in [(x, "X", "#999999"), (n, "N=X-Y", "#ed8a32"), (y, "Y", "#2878b5")]:
        ax.plot(times, a[channel, t0:t1], label=label, color=color, lw=.9, alpha=.85)
    ax.set(xlabel="Time (s)", ylabel="Stored normalized amplitude", title=f"Channel {channel}: unfiltered, shared amplitude axis")
    ax.legend(ncols=3)
    ax.grid(alpha=.2)
    fig.suptitle(f"{split}[{sample}] ch[{c0},{c1}) t[{t0},{t1}) | {case['category']}\n"
                 f"local SNR {case['local_snr_db']:.2f} dB | deltaY {case['delta_signal_db']:.2f} dB | deltaN {case['delta_noise_db']:.2f} dB", fontsize=12)
    fig.savefig(folder / f"{stem}_detail.png", dpi=160)
    plt.close(fig)
    return {**case, "maps": f"figures/{stem}_maps.png", "detail": f"figures/{stem}_detail.png"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    self_check()
    root, output = args.root.resolve(), args.output_dir.resolve()
    data = root / "dataset"
    if output.is_relative_to(data):
        raise ValueError("Output must be outside the source dataset")
    output.mkdir(parents=True, exist_ok=False)
    (output / "figures").mkdir()
    (output / "source").mkdir()
    for filename in ("check_local_snr.py", "check_snr_baseline.py"):
        shutil.copy2(Path(__file__).with_name(filename), output / "source" / filename)
    config = json.loads((data / "config.json").read_text(encoding="utf-8"))
    with (data / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    mapping = {(r["split"], int(r["local_index"])): r for r in manifest}
    expected = {(sp, i) for sp, count in config["counts"].items() for i in range(count)}
    if len(manifest) != len(mapping) or set(mapping) != expected:
        raise ValueError("Manifest must map one-to-one onto the configured samples")
    files = [data / name for name in ("config.json", "manifest.csv")] + [
        data / f"{sp}_{kind}.npy" for sp in config["counts"] for kind in ("x", "y")]
    hashes = {}
    for path in files:
        with path.open("rb") as handle:
            hashes[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    rows, sample_summaries, checks = [], [], []
    for split, count in config["counts"].items():
        xx, yy = [np.load(data / f"{split}_{kind}.npy", mmap_mode="r", allow_pickle=False) for kind in ("x", "y")]
        if xx.shape != yy.shape or xx.shape != (count, *config["shape"]) or xx.dtype != np.float16 or yy.dtype != np.float16:
            raise ValueError(f"Unexpected delivered array shape or dtype: {split}")
        for i in range(count):
            meta = mapping[split, i]
            sample_rows = []
            for width in WIDTHS:
                m = window_metrics(xx[i], yy[i], width)
                checks.append(m["identity_max_error_db"])
                for ci, ti in np.ndindex(m["signal_power"].shape):
                    row = {"split": split, "local_index": i, "global_index": int(meta["global_index"]),
                           "phase_mode": meta["phase_mode"], "target_snr_db": float(meta["target_snr_db"]),
                           "window_channels": 8, "window_samples": width,
                           "channel_start": ci * 8, "channel_stop": (ci + 1) * 8,
                           "time_start_sample": ti * width, "time_stop_sample": (ti + 1) * width,
                           "time_start_s": ti * width / FS, "time_stop_s": (ti + 1) * width / FS,
                           "full_signal_power": m["full_signal_power"], "full_noise_power": m["full_noise_power"],
                           "full_snr_db": m["full_snr_db"],
                           **{key: number(m[key][ci, ti]) for key in (
                               "signal_power", "noise_power", "signal_rms", "noise_rms", "local_snr_db",
                               "delta_signal_db", "delta_noise_db", "delta_snr_db")},
                           "category": CATEGORIES[m["code"][ci, ti]]}
                    sample_rows.append(row)
                group = [r for r in sample_rows if r["window_samples"] == width]
                for threshold in (0, -10):
                    sample_summaries.append({"split": split, "local_index": i, "window_samples": width,
                                             **summarize(group, threshold)})
            rows.extend(sample_rows)
        print(f"Computed {split}: {count} records at both resolutions", flush=True)
    summaries = []
    for width in WIDTHS:
        for split in [*config["counts"], "all"]:
            group = [r for r in rows if r["window_samples"] == width and (split == "all" or r["split"] == split)]
            for threshold in (0, -10):
                summaries.append({"window_samples": width, "split": split, **summarize(group, threshold)})
    write_csv(output / "windows.csv", rows)
    write_csv(output / "summary_by_sample.csv", sample_summaries)
    write_csv(output / "summary_by_split.csv", summaries)
    by_category = category_summaries(rows)
    write_csv(output / "decomposition_by_category.csv", by_category)
    overview(rows, summaries, output)
    cases = [case_figures(case, data, output / "figures", i + 1) for i, case in enumerate(select_cases(rows))]
    write_csv(output / "selected_cases.csv", cases)
    # Independent direct slicing checks cover random windows at both resolutions.
    rng = np.random.default_rng(20261112)
    max_spot_error = 0.0
    for idx in rng.choice(len(rows), size=48, replace=False):
        row = rows[idx]
        c0, c1, t0, t1 = [row[k] for k in ("channel_start", "channel_stop", "time_start_sample", "time_stop_sample")]
        x, y = [np.asarray(np.load(data / f"{row['split']}_{k}.npy", mmap_mode="r", allow_pickle=False)[row["local_index"], c0:c1, t0:t1], dtype=np.float64)
                for k in ("x", "y")]
        reference = float(20 * np.log10(np.linalg.norm(y) / np.linalg.norm(x - y)))
        max_spot_error = max(max_spot_error, abs(reference - row["local_snr_db"]))
        if not np.allclose([np.mean(y * y), np.mean((x-y) ** 2)], [row["signal_power"], row["noise_power"]], rtol=1e-12, atol=0):
            raise AssertionError("Direct-slice power check failed")
    if max_spot_error > 1e-10:
        raise AssertionError("Independent norm-based SNR check failed")
    for path in files:
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != hashes[path.name]:
                raise RuntimeError(f"Source changed during analysis: {path}")
    result = {"date": "2026-11-12", "source_root": str(root), "source_sha256": hashes,
              "runtime": {"python": sys.version, "numpy": np.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform()},
              "method": {"windows": [[8, n] for n in WIDTHS], "stride_equals_window": True,
                         "full_coverage": True, "fs_hz_declared": FS, "dtype_calculation": "float64",
                         "reference": "Within-sample full-field mean signal/noise power",
                         "preprocessing": "None; noise=X-Y after float64 conversion; no epsilon",
                         "category_tolerance_db": 1e-10,
                         "zero_energy": "CSV nonfinite dB blank with explicit category; excluded from finite medians; zero_signal counted as low SNR",
                         "scope": "Energy decomposition, not causal attribution or weak-phase detection; no independent-window inference"},
              "validation": {"self_check": "passed", "identity_max_error_db": max(checks),
                             "independent_direct_slice_checks": 48, "independent_snr_max_error_db": max_spot_error,
                             "full_field_power_conservation": "passed for every sample and resolution",
                             "source_hashes_unchanged": True},
              "summary": summaries, "category_summary": by_category, "selected_cases": cases}
    (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(rows):,} windows and {len(cases)} cases to {output}", flush=True)


if __name__ == "__main__":
    main()
