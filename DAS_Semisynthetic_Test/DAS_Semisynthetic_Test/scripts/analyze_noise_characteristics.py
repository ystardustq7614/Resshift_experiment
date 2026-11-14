"""Read-only noise analysis; every run requires a new output directory."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time

import matplotlib
import numpy as np
import pandas
import scipy

from check_local_snr import CATEGORIES, WIDTHS, window_metrics
from check_snr_baseline import write_csv
import noise_spectral
import noise_spatial
from noise_report import render_report, update_validation_section, self_check as report_self_check

FS = 400.0
SPLITS = ("train", "val", "test")
PILOT = (("train", 132), ("val", 33), ("test", 5))
QUANTILES = (("min", 0), ("p05", .05), ("p25", .25), ("p50", .5),
             ("p75", .75), ("p95", .95), ("max", 1))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def write_table(path, rows):
    if not rows:
        raise ValueError(f"No rows for required table: {path.name}")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    normalized = []
    for row in rows:
        values = {k: clean(row.get(k)) for k in columns}
        normalized.append({k: str(v).lower() if isinstance(v, bool) else v
                           for k, v in values.items()})
    write_csv(path, normalized)


def blocks(values, width):
    return values.reshape(16, 8, 4096 // width, width).transpose(0, 2, 1, 3).reshape(16, 4096 // width, 8 * width)


def require_close(actual, expected, context, rtol=1e-10, atol=1e-12):
    if not np.allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True):
        raise AssertionError(f"Validation failed: {context}")


def preflight(root):
    data = root / "dataset"
    baseline_dir = root / "outputs" / "local_snr_sources_20261112"
    baseline = json.loads((baseline_dir / "results.json").read_text(encoding="utf-8"))
    config = json.loads((data / "config.json").read_text(encoding="utf-8"))
    if config["counts"] != {"train": 240, "val": 36, "test": 36} or config["shape"] != [128, 4096]:
        raise ValueError("Dataset config differs from the approved analysis plan")
    if baseline["method"]["fs_hz_declared"] != FS:
        raise ValueError("Baseline sampling declaration differs from the plan")
    manifest = read_csv(data / "manifest.csv")
    mapping = {(r["split"], int(r["local_index"])): r for r in manifest}
    expected = {(sp, i) for sp in SPLITS for i in range(config["counts"][sp])}
    if len(mapping) != len(manifest) or set(mapping) != expected:
        raise ValueError("Manifest must map exactly once onto all configured samples")
    if len({int(r["global_index"]) for r in manifest}) != len(manifest):
        raise ValueError("Manifest global indices are not unique")
    for meta in manifest:
        if not np.isfinite(float(meta["normalization"])) or float(meta["normalization"]) <= 0:
            raise ValueError("Manifest normalization must be finite and positive")
        if meta["phase_mode"] not in ("single", "P-S"):
            raise ValueError(f"Unknown phase mode: {meta['phase_mode']}")
        if not np.isfinite(float(meta["target_snr_db"])):
            raise ValueError("Non-finite target SNR")
        for seam in filter(None, meta["noise_seam_samples"].split(";")):
            if not 0 <= int(seam) < 4096:
                raise ValueError("Invalid declared seam index")
    names = ["config.json", "manifest.csv"] + [f"{sp}_{kind}.npy" for sp in SPLITS for kind in ("x", "y")]
    hashes = {name: sha256(data / name) for name in names}
    if hashes != baseline["source_sha256"]:
        raise ValueError("Input hashes differ from the existing local-SNR experiment")
    arrays = {}
    min_noise, max_noise = np.inf, -np.inf
    for sp in SPLITS:
        xx, yy = [np.load(data / f"{sp}_{kind}.npy", mmap_mode="r", allow_pickle=False)
                  for kind in ("x", "y")]
        if any(a.shape != (config["counts"][sp], 128, 4096) or a.dtype != np.float16 for a in (xx, yy)):
            raise ValueError(f"Unexpected array shape or dtype: {sp}")
        for i in range(len(xx)):
            x, y = xx[i].astype(np.float64), yy[i].astype(np.float64)
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Non-finite source input: {sp}[{i}]")
            n = x - y
            min_noise, max_noise = min(min_noise, n.min()), max(max_noise, n.max())
        arrays[sp] = (xx, yy)
    previous = defaultdict(list)
    window_keys = set()
    int_fields = ("local_index", "global_index", "window_channels", "window_samples", "channel_start",
                  "channel_stop", "time_start_sample", "time_stop_sample")
    for row in read_csv(baseline_dir / "windows.csv"):
        row = {k: int(v) if k in int_fields else v if k in ("split", "phase_mode", "category")
               else float(v) if v else np.nan for k, v in row.items()}
        sp, i, w, c, t = (row[k] for k in ("split", "local_index", "window_samples", "channel_start", "time_start_sample"))
        if (sp, i) not in expected or w not in WIDTHS or row["window_channels"] != 8:
            raise ValueError("Unexpected baseline window identity")
        if c not in range(0, 128, 8) or t not in range(0, 4096, w):
            raise ValueError("Misaligned baseline window")
        if row["channel_stop"] != c + 8 or row["time_stop_sample"] != t + w:
            raise ValueError("Incorrect baseline window endpoint")
        if row["time_start_s"] != t / FS or row["time_stop_s"] != (t + w) / FS:
            raise ValueError("Incorrect baseline time coordinates")
        meta = mapping[sp, i]
        if row["global_index"] != int(meta["global_index"]) or row["phase_mode"] != meta["phase_mode"] or row["target_snr_db"] != float(meta["target_snr_db"]):
            raise ValueError("Baseline window metadata does not match manifest")
        key = sp, i, w, c, t
        if key in window_keys:
            raise ValueError("Duplicate baseline window key")
        window_keys.add(key)
        previous[sp, i, w].append(row)
    for sp, i in expected:
        for w in WIDTHS:
            if len(previous[sp, i, w]) != 16 * (4096 // w):
                raise ValueError(f"Missing baseline windows: {sp}[{i}], width={w}")
            previous[sp, i, w].sort(key=lambda r: (r["channel_start"], r["time_start_sample"]))
    if len(window_keys) != 119808:
        raise ValueError("Baseline window coverage differs from the plan")
    return {"arrays": arrays, "mapping": mapping, "baseline": previous, "source_sha256": hashes,
            "source_bytes": {name: (data / name).stat().st_size for name in names},
            "baseline_sha256": {p.name: sha256(p) for p in (baseline_dir / "results.json", baseline_dir / "windows.csv")},
            "noise_min": float(min_noise), "noise_max": float(max_noise)}


def analyze_sample(sp, index, inputs):
    xx, yy = inputs["arrays"][sp]
    x, y = xx[index].astype(np.float64), yy[index].astype(np.float64)
    n = x - y
    meta = inputs["mapping"][sp, index]
    identity = {"split": sp, "local_index": index, "global_index": int(meta["global_index"])}
    scalar = noise_spectral.describe(n.ravel())
    channel = noise_spectral.describe(n)
    spectrum = noise_spectral.full_spectrum(n)
    spatial = noise_spatial.spatial_analysis(n)
    fk = noise_spatial.fk_analysis(n)
    temporal = noise_spectral.temporal_spectrum(n)
    arrays = {**spectrum["arrays"], **spatial["arrays"], **fk["arrays"], **temporal["arrays"]}
    sample = {**identity, "normalization": float(meta["normalization"]),
              "phase_mode": meta["phase_mode"], "target_snr_db": float(meta["target_snr_db"]),
              "noise_seam_samples": meta["noise_seam_samples"],
              "noise_cut_ids": meta["noise_cut_ids"], "elements": n.size,
              **scalar, **spectrum["sample"], **spatial["sample"], **fk["sample"]}
    channels = [{**identity, "channel": c, **{k: v[c] for k, v in channel.items()},
                 **{k: v[c] for k, v in spectrum["channels"].items()}} for c in range(128)]
    spectral_rows = [{**identity, "scope": "sample", "channel": None, **spectrum["sample"]}] + [
        {**identity, "scope": "channel", "channel": c,
         **{k: v[c] for k, v in spectrum["channels"].items()}} for c in range(128)]
    spatial_rows = [{**identity, **row} for row in spatial["rows"]]
    checks = {**spatial["checks"], **fk["checks"]}
    for name in ("correlation_symmetry_max_abs_error", "correlation_diagonal_max_abs_error",
                 "correlation_range_excess", "lag_direct_max_abs_error", "fk_parseval_relative_error"):
        require_close(checks[name], 0, name, rtol=0, atol=1e-10)
    require_close(spectrum["channels"]["psd_power"], spectrum["channels"]["psd_weighted_time_power"], "Welch weighted energy")
    metrics = (scalar, channel)
    for d in metrics:
        require_close(d["noise_rms"] ** 2, d["noise_std"] ** 2 + d["noise_mean"] ** 2, "RMS variance identity")
    windows = []
    fine = None
    baseline_power_error, baseline_snr_error, merge_error = 0., 0., 0.
    for w in WIDTHS:
        local = window_metrics(x, y, w)
        time_stats = noise_spectral.describe(blocks(n, w))
        local_psd = noise_spectral.local_spectrum(n, w)
        arrays.update(local_psd["arrays"])
        arrays[f"block_noise_rms_{w}"] = local["noise_rms"]
        arrays[f"block_truth_power_{w}"] = local["signal_power"]
        arrays[f"block_snr_db_{w}"] = local["local_snr_db"]
        require_close(local["noise_rms"], time_stats["noise_rms"], "window RMS", rtol=1e-12, atol=0)
        require_close(time_stats["noise_rms"] ** 2, time_stats["noise_std"] ** 2 + time_stats["noise_mean"] ** 2, "local RMS variance identity")
        if fine is None:
            fine = local
        else:
            for k in ("signal_power", "noise_power"):
                merged = (fine[k][:, ::2] + fine[k][:, 1::2]) / 2
                require_close(local[k], merged, "coarse/fine power", rtol=1e-12, atol=0)
                merge_error = max(merge_error, float(np.max(np.abs(local[k] - merged) / local[k])))
        for ci, ti in np.ndindex(local["signal_power"].shape):
            old = inputs["baseline"][sp, index, w][ci * (4096 // w) + ti]
            for k in ("signal_power", "noise_power", "full_signal_power", "full_noise_power"):
                value = local[k][ci, ti] if np.ndim(local[k]) else local[k]
                require_close(value, old[k], f"baseline {sp}[{index}] {w} {ci},{ti}: {k}", rtol=1e-12, atol=0)
                if value > 0:
                    baseline_power_error = max(baseline_power_error, abs(value - old[k]) / value)
            for k in ("local_snr_db", "delta_signal_db", "delta_noise_db", "delta_snr_db"):
                require_close(local[k][ci, ti], old[k], f"baseline {k}", rtol=0, atol=1e-10)
                if np.isfinite(local[k][ci, ti]):
                    baseline_snr_error = max(baseline_snr_error, abs(local[k][ci, ti] - old[k]))
            category = CATEGORIES[local["code"][ci, ti]]
            if category != old["category"]:
                raise AssertionError("Baseline category differs from recomputed result")
            row = {**old, "low_truth_power": bool(local["signal_power"][ci, ti] < local["full_signal_power"]),
                   **{k: v[ci, ti] for k, v in time_stats.items()},
                   **{k: v[ci, ti] for k, v in local_psd["metrics"].items()}}
            windows.append(row)
        for k, value in local_psd["checks"].items():
            checks[f"local_{w}_{k}"] = value
        checks[f"local_{w}_identity_max_error_db"] = local["identity_max_error_db"]
        require_close(local_psd["metrics"]["psd_power"], local_psd["metrics"]["psd_weighted_time_power"], "local PSD weighted energy")
        for k in ("full_signal_power", "full_noise_power", "full_snr_db"):
            sample[k] = local[k]
    for prefix, obj in (("full", spectrum), ("temporal", temporal)):
        for k, value in obj["checks"].items():
            checks[f"{prefix}_{k}"] = value
    for name, value in checks.items():
        if "psd_" in name and "error" in name:
            require_close(value, 0, name, rtol=0, atol=1e-12 + 1e-10 * float(np.max(n*n)))
    checks.update(baseline_power_max_relative_error=baseline_power_error,
                  baseline_snr_max_abs_error_db=baseline_snr_error,
                  coarse_fine_power_max_relative_error=merge_error)
    return {"sample": sample, "channels": channels, "windows": windows,
            "spectral": spectral_rows, "spatial": spatial_rows, "arrays": arrays,
            "checks": checks}


def distribution(values, prefix):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    result = {prefix + "_n_finite": len(values)}
    q = np.quantile(values, [v for _, v in QUANTILES], method="linear") if len(values) else [None] * len(QUANTILES)
    result.update({prefix + "_" + label: v for (label, _), v in zip(QUANTILES, q)})
    return result


def group_summaries(windows):
    rows, sample_rows = [], []
    grouped = defaultdict(list)
    sample_grouped = defaultdict(list)
    for row in windows:
        w, sp = row["window_samples"], row["split"]
        truth = "low_truth" if row["low_truth_power"] else "other_truth"
        for split in (sp, "all"):
            for group in (truth, "all"):
                for category in (row["category"], "all"):
                    grouped[split, w, group, category].append(row)
        for group in (truth, "all"):
            sample_grouped[sp, row["local_index"], w, group].append(row)
    for sp, i, w in {(r["split"], r["local_index"], r["window_samples"]) for r in windows}:
        for truth in ("low_truth", "other_truth", "all"):
            sample_grouped[sp, i, w, truth]
    for (sp, i, w, truth), group in sorted(sample_grouped.items()):
        sample_rows.append({"split": sp, "local_index": i, "window_samples": w,
                            "truth_group": truth, "n_windows": len(group),
                            "area_fraction": len(group) / (16 * (4096 // w)),
                            "n_below0": sum(r["local_snr_db"] < 0 for r in group),
                            "n_below_minus10": sum(r["local_snr_db"] < -10 for r in group),
                            "below0_fraction": sum(r["local_snr_db"] < 0 for r in group) / len(group) if group else None,
                            "below_minus10_fraction": sum(r["local_snr_db"] < -10 for r in group) / len(group) if group else None,
                            "noise_rms_median": float(np.median([r["noise_rms"] for r in group])) if group else None})
    metric_names = ("noise_rms", "noise_std", "noise_mean", "noise_excess_kurtosis",
                    "noise_abs_p50", "noise_abs_p95", "noise_abs_p99", "noise_abs_p99_5", "noise_abs_p99_9",
                    "signal_power", "noise_power", "local_snr_db", "delta_noise_db", "spectral_centroid_hz",
                    "band_5_20_fraction", "band_20_40_fraction")
    for (sp, w, truth, category), group in sorted(grouped.items()):
        n = len(group)
        below0 = sum(r["local_snr_db"] < 0 for r in group)
        below10 = sum(r["local_snr_db"] < -10 for r in group)
        row = {"split": sp, "window_samples": w, "truth_group": truth, "category": category,
               "n_windows": n, "n_samples": len({(r['split'], r['local_index']) for r in group}),
               "n_below0": below0, "n_below_minus10": below10,
               "below0_fraction": below0 / n, "below_minus10_fraction": below10 / n}
        for name in metric_names:
            row.update(distribution([r[name] for r in group], name))
        sample_keys = {(r["split"], r["local_index"]) for r in windows if sp == "all" or r["split"] == sp}
        counts = defaultdict(int)
        for r in group:
            counts[r["split"], r["local_index"]] += 1
        proportions = [counts[key] / (16 * (4096 // w)) for key in sorted(sample_keys)]
        row["n_total_samples_processed"] = len(sample_keys)
        row.update(distribution(proportions, "sample_area_fraction"))
        rows.append(row)
    return rows, sample_rows


def select_cases(samples):
    reasons = defaultdict(list)
    for key in PILOT:
        if any((s["split"], s["local_index"]) == key for s in samples):
            reasons[key].append("fixed verification case")
    for sp in SPLITS:
        group = sorted((s for s in samples if s["split"] == sp), key=lambda r: r["local_index"])
        rms = float(np.median([r["noise_rms"] for r in group]))
        rules = (("minimum noise RMS", min(group, key=lambda r: r["noise_rms"])),
                 ("nearest median noise RMS", min(group, key=lambda r: abs(r["noise_rms"] - rms))),
                 ("maximum noise RMS", max(group, key=lambda r: r["noise_rms"])),
                 ("maximum excess kurtosis", max(group, key=lambda r: r["noise_excess_kurtosis"] if np.isfinite(r["noise_excess_kurtosis"]) else -np.inf)))
        for reason, row in rules:
            reasons[sp, row["local_index"]].append(reason)
    return [{"split": sp, "local_index": i, "reasons": "; ".join(value),
             "array_file": f"arrays/{sp}_{i:03d}.npz"} for (sp, i), value in sorted(reasons.items())]


def spot_checks(windows, inputs):
    rng = np.random.default_rng(20261114)
    maxima = {"power_max_relative_error": 0., "rms_max_abs_error": 0., "snr_max_abs_error_db": 0.}
    records = []
    for sp in SPLITS:
        for w in WIDTHS:
            group = [r for r in windows if r["split"] == sp and r["window_samples"] == w]
            for idx in rng.choice(len(group), 8, replace=False):
                row = group[idx]
                c = slice(row["channel_start"], row["channel_stop"])
                t = slice(row["time_start_sample"], row["time_stop_sample"])
                x, y = [a[row["local_index"], c, t].astype(np.float64) for a in inputs["arrays"][sp]]
                power = float(np.sum((x-y)**2) / y.size)
                rms = float(np.linalg.norm(x-y) / np.sqrt(y.size))
                value = float(20*np.log10(np.linalg.norm(y) / np.linalg.norm(x-y)))
                require_close(power, row["noise_power"], "independent slice power", rtol=1e-12, atol=0)
                require_close(rms, row["noise_rms"], "independent slice RMS", rtol=1e-12, atol=0)
                require_close(value, row["local_snr_db"], "independent norm SNR", rtol=0, atol=1e-10)
                maxima["power_max_relative_error"] = max(maxima["power_max_relative_error"], abs(power-row["noise_power"])/power)
                maxima["rms_max_abs_error"] = max(maxima["rms_max_abs_error"], abs(rms-row["noise_rms"]))
                maxima["snr_max_abs_error_db"] = max(maxima["snr_max_abs_error_db"], abs(value-row["local_snr_db"]))
                records.append({k: row[k] for k in ("split", "local_index", "window_samples", "channel_start", "time_start_sample")})
    return {"seed": 20261114, "n_checks": len(records), **maxima, "windows": records}


def sample_summary(samples):
    rows = []
    for sp in (*SPLITS, "all"):
        group = [r for r in samples if sp == "all" or r["split"] == sp]
        for name in group[0]:
            if name in ("local_index", "global_index", "elements", "target_snr_db"):
                continue
            if isinstance(group[0][name], (int, float, np.number)) and not isinstance(group[0][name], (bool, np.bool_)):
                rows.append({"split": sp, "metric": name, "n_samples": len(group),
                             **distribution([r[name] for r in group], "value")})
    return rows


def validate_artifacts(output):
    from PIL import Image
    arrays_checked = 0
    for path in sorted((output / "arrays").glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            for name in archive.files:
                array = archive[name]
                if array.dtype.hasobject:
                    raise ValueError(f"Unexpected object array: {path.name}:{name}")
                if np.isinf(array).any():
                    raise ValueError(f"Infinite stored array: {path.name}:{name}")
            arrays_checked += 1
    pngs = sorted((output / "figures").glob("*.png"))
    for path in pngs:
        with Image.open(path) as im:
            im.verify()
    import re
    links = re.findall(r"\]\(([^)]+)\)", (output / "report.md").read_text(encoding="utf-8"))
    for link in links:
        if "://" not in link and not (output / link.split("#")[0]).exists():
            raise FileNotFoundError(f"Missing report link: {link}")
    return {"array_archives_read": arrays_checked, "pngs_decoded": len(pngs), "report_links_exist": True}


def run(args):
    started = time.perf_counter()
    root, output = args.root.resolve(), args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    protected = [root / name for name in ("dataset", "examples", "environment", "scripts", "tests")]
    protected.extend(p for p in (root / "outputs").iterdir() if p.is_dir())
    if any(output.is_relative_to(p.resolve()) for p in protected):
        raise ValueError("Output must not be nested inside source data, code or an existing result directory")
    inputs = preflight(root)
    noise_spectral.self_check()
    noise_spatial.self_check()
    report_self_check()
    self_check()
    selected = list(PILOT) if args.pilot else [(sp, i) for sp in SPLITS for i in range(len(inputs["arrays"][sp][0]))]
    output.mkdir(parents=True, exist_ok=False)
    for name in ("arrays", "figures", "source"):
        (output / name).mkdir()
    samples, channels, windows, spectral, spatial, check_records = [], [], [], [], [], []
    max_noise = max(abs(inputs["noise_min"]), abs(inputs["noise_max"]))
    if max_noise == 0:
        raise ValueError("All input noise is zero; this differs from the verified local-SNR baseline")
    signed_edges = np.linspace(-max_noise, max_noise, 513)
    absolute_edges = np.linspace(0, max_noise, 257)
    signed_counts = np.zeros((3, 512), dtype=np.int64)
    absolute_counts = np.zeros((3, 256), dtype=np.int64)
    for number, (sp, index) in enumerate(selected):
        result = analyze_sample(sp, index, inputs)
        np.savez_compressed(output / "arrays" / f"{sp}_{index:03d}.npz", **result["arrays"])
        samples.append(result["sample"])
        channels.extend(result["channels"])
        windows.extend(result["windows"])
        spectral.extend(result["spectral"])
        spatial.extend(result["spatial"])
        check_records.append({"split": sp, "local_index": index, **result["checks"]})
        xx, yy = inputs["arrays"][sp]
        n = xx[index].astype(np.float64) - yy[index].astype(np.float64)
        si = SPLITS.index(sp)
        signed_counts[si] += np.histogram(n, signed_edges)[0]
        absolute_counts[si] += np.histogram(np.abs(n), absolute_edges)[0]
        if number < 3 or (number + 1) % 12 == 0 or number + 1 == len(selected):
            print(f"Analyzed {number + 1}/{len(selected)}: {sp}[{index}], elapsed={time.perf_counter()-started:.1f}s", flush=True)
    for si, sp in enumerate(SPLITS):
        count = sum(s[0] == sp for s in selected) * 128 * 4096
        if signed_counts[si].sum() != count or absolute_counts[si].sum() != count:
            raise AssertionError("Histogram did not cover every noise element")
    np.savez_compressed(output / "histogram.npz", signed_edges=signed_edges, signed_counts=signed_counts.sum(axis=0),
                        absolute_edges=absolute_edges, absolute_counts=absolute_counts.sum(axis=0),
                        split_names=np.array(SPLITS), signed_counts_by_split=signed_counts, absolute_counts_by_split=absolute_counts)
    summaries, by_sample = group_summaries(windows)
    tables = {"sample_metrics.csv": samples, "channel_metrics.csv": channels,
              "window_metrics.csv": windows, "spectral_metrics.csv": spectral,
              "spatial_metrics.csv": spatial, "group_summary.csv": summaries,
              "sample_region_summary.csv": by_sample, "sample_summary.csv": sample_summary(samples),
              "selected_cases.csv": select_cases(samples), "sample_validation.csv": check_records}
    for name, rows in tables.items():
        write_table(output / name, rows)
    for name in ("analyze_noise_characteristics.py", "noise_spectral.py", "noise_spatial.py", "noise_report.py", "noise_metric_guide.md", "verify_noise_characteristics.py", "check_local_snr.py", "check_snr_baseline.py"):
        shutil.copy2(Path(__file__).with_name(name), output / "source" / name)
    plan = root.parents[1] / "docs" / "dataset_noise_analysis_plan_20261114.md"
    shutil.copy2(plan, output / "source" / plan.name)
    expected_windows = sum(16 * (4096 // w) for w in WIDTHS) * len(selected)
    if len(windows) != expected_windows or len(channels) != 128 * len(selected):
        raise AssertionError("Final sample/channel/window counts are inconsistent")
    maxima = {key: max(float(r[key]) for r in check_records) for key in check_records[0] if key not in ("split", "local_index")}
    validation = {"status": "numeric_passed_artifact_checks_pending", "self_checks": "passed",
                  "preflight": "passed; all 312 input pairs finite and original hashes match baseline",
                  "samples_processed": len(samples), "channels_processed": len(channels),
                  "unique_windows": len(windows), "windows_by_width": {str(w): sum(r["window_samples"] == w for r in windows) for w in WIDTHS},
                  "sample_resolution_groups": len(samples) * 2, "per_sample_check_maxima": maxima,
                  "lag_direct_comparisons": sum(r["lag_direct_comparisons"] for r in check_records),
                  "independent_slices": spot_checks(windows, inputs),
                  "histogram_elements": int(signed_counts.sum()),
                  "source_hashes_unchanged": False, "artifact_checks": "pending", "visual_review": "pending"}
    result = {"date": "2026-11-14", "run_mode": "pilot" if args.pilot else "full",
              "source_root": str(root), "source_sha256": inputs["source_sha256"], "source_bytes": inputs["source_bytes"],
              "baseline_sha256": inputs["baseline_sha256"], "plan_sha256": sha256(plan),
              "runtime": {"python_executable": sys.executable, "python": sys.version, "numpy": np.__version__,
                          "scipy": scipy.__version__, "pandas": pandas.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform()},
              "method": {"noise": "float64(X)-float64(Y); no filter, detrending or renormalization for amplitude/SNR",
                         "amplitude_unit": "dataset normalized amplitude; not a physical unit",
                         "fs_hz_declared": FS, "windows": [[8, w] for w in WIDTHS], "low_truth_power": "window mean(Y**2) < own full-record mean(Y**2)",
                         "kurtosis": "Fisher excess; empirical central moments; bias=True; constant variance undefined",
                         "quantiles": "linear", "welch": {"window": "periodic Hann explicit array", "nperseg": 1024, "noverlap": 512,
                                                                 "nfft": 1024, "detrend": False, "scaling": "density", "average": "mean"},
                         "bands_hz": [[lo, hi] for lo, hi in noise_spectral.BANDS],
                         "band_edges": "left-closed right-open except final band includes 200 Hz; bin centers; sum PSD * df",
                         "local_psd": "per-channel periodic Hann periodogram; average the same 8 channels; width256/512; no overlap or padding",
                         "sliding": {"length": 256, "hop": 128, "padding": False, "detrend": False, "psd": "periodic Hann one-sided density"},
                         "correlation": "per-channel temporal centering; signed Pearson",
                         "lag": {"definition": "sum(a[t]*b[t+lag])/(norm(a)*norm(b)); whole-record norms; linear boundaries",
                                 "separations": [1, 2, 4, 8, 16], "search_samples": [-128, 128],
                                 "tie_rule": "exact float maximum abs correlation; min(abs(lag)), then min(lag)"},
                         "fk": noise_spatial.FK_METADATA, "scope": "descriptive noise characteristics; no causal or model-performance inference"},
              "counts": {"samples": len(samples), "channels": len(channels), "windows": len(windows), "spectral_rows": len(spectral), "spatial_rows": len(spatial)},
              "summary": clean(summaries), "source_snapshot_sha256": {p.name: sha256(p) for p in (output / "source").iterdir()}}
    write_json(output / "results.json", result)
    write_json(output / "validation.json", validation)
    rendered = render_report(output, root)
    validation["artifact_checks"] = validate_artifacts(output)
    after = {name: sha256(root / "dataset" / name) for name in inputs["source_sha256"]}
    if after != inputs["source_sha256"]:
        raise RuntimeError("Input source hashes changed during the analysis")
    validation.update(status="numeric_and_artifact_checks_passed", source_hashes_unchanged=True,
                      rendered=rendered, elapsed_seconds=time.perf_counter() - started)
    write_json(output / "validation.json", validation)
    update_validation_section(output)
    write_table(output / "artifact_manifest.csv", [{"path": p.relative_to(output).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)}
                                                   for p in sorted(output.rglob("*")) if p.is_file() and p.name != "artifact_manifest.csv"])
    print(f"Saved {len(samples)} samples, {len(windows):,} windows to {output}", flush=True)
    print("Numeric and artifact checks passed; primary-agent visual acceptance remains required.", flush=True)


def self_check():
    cube = np.arange(128 * 4096).reshape(128, 4096)
    b = blocks(cube, 256)
    if not np.array_equal(b[3, 7], cube[24:32, 1792:2048].ravel()):
        raise AssertionError("Local time-domain reshape is not equivalent to direct slicing")
    require_close([1., 2.], [1., 2.], "self-check")
    try:
        require_close(1., 2., "must reject mismatch")
    except AssertionError:
        pass
    else:
        raise AssertionError("Validation accepted a mismatched metric")
    if clean({"nan": np.nan, "bool": np.bool_(True)}) != {"nan": None, "bool": True}:
        raise AssertionError("Serialization boundary did not preserve undefined states")
    if distribution([1., 2., 3.], "x")["x_p50"] != 2.:
        raise AssertionError("Summary quantile self-check failed")
    fixture = {k: 1. for k in ("noise_rms", "noise_std", "noise_mean", "noise_excess_kurtosis", "noise_abs_p50",
                                "noise_abs_p95", "noise_abs_p99", "noise_abs_p99_5", "noise_abs_p99_9", "signal_power",
                                "noise_power", "local_snr_db", "delta_noise_db", "spectral_centroid_hz",
                                "band_5_20_fraction", "band_20_40_fraction")}
    fixture.update(split="train", window_samples=256, local_index=0, category="both", low_truth_power=True)
    other = {**fixture, "local_index": 1, "category": "not_worse", "low_truth_power": False}
    summaries, regions = group_summaries([fixture, other])
    group = next(r for r in summaries if r["split"] == "train" and r["truth_group"] == "low_truth" and r["category"] == "both")
    if group["n_samples"] != 1 or group["n_total_samples_processed"] != 2 or group["sample_area_fraction_p50"] != 1 / 512:
        raise AssertionError("Group summaries omitted zero-area samples or used the wrong category denominator")
    missing = next(r for r in regions if r["local_index"] == 1 and r["truth_group"] == "low_truth")
    if missing["area_fraction"] != 0 or missing["below0_fraction"] is not None:
        raise AssertionError("Empty region must retain zero area and undefined within-region fraction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--pilot", action="store_true", help="Analyze only train[132], val[33], test[5]; label output as pilot")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        noise_spectral.self_check()
        noise_spatial.self_check()
        report_self_check()
        print("All noise-analysis self-checks passed")
        return
    if args.output_dir is None:
        parser.error("--output-dir is required unless --self-check is used")
    run(args)


if __name__ == "__main__":
    main()
