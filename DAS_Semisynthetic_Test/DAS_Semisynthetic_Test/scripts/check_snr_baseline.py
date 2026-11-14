"""Read-only SNR baseline; does not choose two-dimensional local windows."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def snr(signal_energy, noise_energy):
    signal_energy = np.asarray(signal_energy, dtype=np.float64)
    noise_energy = np.asarray(noise_energy, dtype=np.float64)
    # Zero-energy cases must remain visible rather than being hidden by epsilon.
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(signal_energy / noise_energy)


def measure(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or x.shape != y.shape or not np.isfinite([x, y]).all():
        raise ValueError("Expected equally shaped finite [channel, time] arrays")
    sy, sn = y * y, (x - y) ** 2
    time_y, time_n = sy.sum(axis=0), sn.sum(axis=0)
    ey, en = float(time_y.sum()), float(time_n.sum())
    channel_snr = snr(sy.sum(axis=1), sn.sum(axis=1))
    if ey <= 0 or en <= 0 or not np.isfinite(channel_snr).all():
        raise ValueError("Zero signal/noise energy: requires separate treatment")
    order = np.argsort(time_y, kind="stable")
    low = order[: y.shape[1] // 2]
    top = order[-int(np.ceil(y.shape[1] * 0.1)) :]
    low_y, low_n = float(time_y[low].sum()), float(time_n[low].sum())
    values = {
        "full_snr_db": float(snr(ey, en)),
        "signal_energy": ey,
        "noise_energy": en,
        "channel_snr_min_db": float(channel_snr.min()),
        "channel_snr_median_db": float(np.median(channel_snr)),
        "channel_snr_max_db": float(channel_snr.max()),
        "channels_below_0db": int((channel_snr < 0).sum()),
        "channels_below_minus10db": int((channel_snr < -10).sum()),
        "top10pct_time_signal_energy_fraction": float(time_y[top].sum() / ey),
        "low50pct_time_signal_energy_fraction": low_y / ey,
        "low50pct_time_noise_energy_fraction": low_n / en,
        "low50pct_time_signal_energy": low_y,
        "low50pct_time_noise_energy": low_n,
        "low50pct_time_snr_db": float(snr(low_y, low_n)),
        "zero_clean_elements": int((y == 0).sum()),
    }
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("Undefined baseline metric: inspect zero-energy subsets separately")
    return values, channel_snr


def self_check():
    y = np.array([[1, 1, 3, 3], [1, 1, 3, 3]], dtype=float)
    values, channels = measure(y + 1, y)
    assert np.isclose(values["full_snr_db"], 10 * np.log10(5))
    assert np.allclose(channels, values["full_snr_db"])
    assert values["low50pct_time_snr_db"] == 0
    assert np.isclose(values["low50pct_time_signal_energy_fraction"], 0.1)
    scaled, _ = measure((y + 1) / 7, y / 7)
    assert np.isclose(scaled["full_snr_db"], values["full_snr_db"])
    assert np.isneginf(snr(0, 1)) and np.isposinf(snr(1, 0))
    assert np.isnan(snr(0, 0))
    try:
        measure(np.zeros((2, 4)), np.zeros((2, 4)))
    except ValueError:
        pass
    else:
        raise AssertionError("Zero-energy input must not silently produce finite SNR")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    self_check()
    data = args.root / "dataset"
    config = json.loads((data / "config.json").read_text(encoding="utf-8"))
    with (data / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    mapping = {(row["split"], int(row["local_index"])): row for row in manifest}
    expected = {(split, i) for split, n in config["counts"].items() for i in range(n)}
    if len(mapping) != len(manifest) or set(mapping) != expected:
        raise ValueError("Manifest keys must map exactly once to each configured sample")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    samples, channels, sources = [], [], {}
    for filename in ["config.json", "manifest.csv"] + [
        f"{split}_{kind}.npy" for split in config["counts"] for kind in ("x", "y")
    ]:
        with (data / filename).open("rb") as handle:
            sources[filename] = hashlib.file_digest(handle, "sha256").hexdigest()
    for split, count in config["counts"].items():
        x, y = [np.load(data / f"{split}_{kind}.npy", mmap_mode="r", allow_pickle=False)
                for kind in ("x", "y")]
        if x.shape != y.shape or x.shape != (count, *config["shape"]):
            raise ValueError(f"Unexpected array shape in {split}")
        if x.dtype != np.float16 or y.dtype != np.float16:
            raise ValueError(f"Expected delivered float16 arrays in {split}")
        for i in range(count):
            row = mapping[split, i]
            values, per_channel = measure(x[i], y[i])
            target, declared = float(row["target_snr_db"]), float(row["measured_snr_db"])
            if not np.isfinite([target, declared]).all():
                raise ValueError(f"Non-finite SNR label: {split}[{i}]")
            samples.append({"split": split, "local_index": i,
                            "global_index": int(row["global_index"]),
                            "phase_mode": row["phase_mode"], "target_snr_db": target,
                            "declared_measured_snr_db": declared,
                            "full_minus_declared_db": values["full_snr_db"] - declared,
                            **values})
            channels.extend({"split": split, "local_index": i, "channel": ch,
                             "full_trace_snr_db": float(value)}
                            for ch, value in enumerate(per_channel))
        print(f"Checked {split}: {count} samples", flush=True)
    write_csv(args.output_dir / "samples.csv", samples)
    write_csv(args.output_dir / "channels.csv", channels)
    summary = {
        "source_sha256": sources, "self_check": "passed",
        "method": {
            "snr": "10*log10(sum(y**2)/sum((x-y)**2)); float64; no demeaning/filtering/epsilon",
            "channels": "Each channel uses all 4096 time samples",
            "low50pct_time": "Rank time columns by sum_channel(y**2); take bottom 2048 per sample",
            "top10pct_time": "Take top ceil(0.1*4096)=410 time columns per sample",
            "scope": "Energy-ranked columns can be noncontiguous and include quiet background; no 2D windows chosen",
        },
        "groups": {},
    }
    for split in [*config["counts"], "all"]:
        rows = [r for r in samples if split == "all" or r["split"] == split]
        summary["groups"][split] = {
            "count": len(rows),
            "pooled_full_snr_db": float(snr(sum(r["signal_energy"] for r in rows),
                                            sum(r["noise_energy"] for r in rows))),
            "pooled_low50pct_time_snr_db": float(snr(
                sum(r["low50pct_time_signal_energy"] for r in rows),
                sum(r["low50pct_time_noise_energy"] for r in rows))),
            "quantiles_min_p25_p50_p75_max": {
                key: np.quantile([r[key] for r in rows], [0, .25, .5, .75, 1]).tolist()
                for key in ["full_snr_db", "full_minus_declared_db",
                            "top10pct_time_signal_energy_fraction",
                            "low50pct_time_signal_energy_fraction",
                            "low50pct_time_noise_energy_fraction", "low50pct_time_snr_db"]},
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
