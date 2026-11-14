"""Local noise-only comparisons using the existing waveform drawing helpers."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from visualization.scripts.plot_signal_decomposition import FS, overlay, plt, selected_traces


CASES = (
    ("W1", 0, 64, 600, 800),
    ("W2", 6, 28, 1100, 1300),
    ("W3", 12, 90, 800, 1000),
    ("W4", 7, 100, 500, 700),
    ("W5", 0, 64, 3200, 3600),
    ("W6", 5, 64, 900, 1100),
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def comparison(x, truth, prediction, channel, start, stop):
    time, traces = selected_traces(x, truth, prediction, channel, start, stop)
    if np.any(traces["Y"]):
        raise ValueError("Noise-only ground truth must be zero.")
    fig, axes = plt.subplots(2, 1, figsize=(16, 5.8), sharex=True, layout="constrained")
    for ax, first, title in zip(axes, ("X", "P"), ("Noise input", "Model prediction")):
        overlay(ax, time, traces, first, "Y")
        ax.lines[0].set_label("Noise input N" if first == "X" else "Model prediction")
        if first == "X":
            ax.lines[0].set_color("0.45")
        ax.lines[1].set_label("Ground truth (zero)")
        ax.lines[1].set_linewidth(1.2)
        ax.set_ylabel("Amplitude")
        ax.set_title(title, loc="left", fontsize=11)
        ax.legend(loc="upper right", bbox_to_anchor=(1, 1.18), ncol=2, frameon=False, fontsize=9)
    axes[-1].set_xlabel("Time (s)")
    return fig, traces


def self_check():
    x = np.ones((2, 16))
    y = np.zeros_like(x)
    p = x * .1
    fig, traces = comparison(x, y, p, 1, 2, 14)
    try:
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_ydata(), p[1, 2:14])
        np.testing.assert_array_equal(fig.axes[1].lines[1].get_ydata(), 0)
        np.testing.assert_allclose(fig.axes[1].lines[0].get_xdata(), np.arange(2, 14) / FS)
        assert traces["Y"].size == 12
    finally:
        plt.close(fig)
    try:
        comparison(x, x, p, 1, 2, 14)
    except ValueError:
        pass
    else:
        raise AssertionError("Nonzero noise-only target was accepted.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "outputs/weak_signal_controls_20261112/noise_only/evaluation_results.json")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("Self-check passed")
        return
    output = Path(__file__).resolve().parent
    jobs = [(case, sample, channel, start, stop,
             f"{case}_test{sample:04d}_ch{channel:03d}_samples{start}-{stop}")
            for case, sample, channel, start, stop in CASES]
    targets = [output / name for name in ("plot_metadata.json", "index.html")]
    targets += [output / (job[-1] + ext) for job in jobs for ext in (".png", ".pdf")]
    for target in targets:
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite: {target}")
    source = args.results.resolve()
    meta = json.loads(source.read_text(encoding="utf-8"))
    if meta.get("status") != "completed" or meta.get("split") != "test":
        raise ValueError("A completed test evaluation is required.")
    paths = [source]
    arrays = []
    for name in ("inputs", "targets", "predictions"):
        path = source.parent / meta[name + "_path"]
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != (meta["num_samples"], 128, 4096) or not np.isfinite(array).all():
            raise ValueError(f"Invalid array: {path}")
        paths.append(path)
        arrays.append(array)
    x, truth, prediction = arrays
    if np.any(truth):
        raise ValueError("Expected zero truth throughout the noise-only evaluation.")
    old_scripts = sorted((ROOT / "visualization/scripts").glob("*.py"))
    hashes = {str(p): digest(p) for p in paths + old_scripts}
    records, cards = [], []
    for case, sample, channel, start, stop, stem in jobs:
        fig, traces = comparison(x[sample], truth[sample], prediction[sample], channel, start, stop)
        fig.suptitle(f"Noise-only | Test sample {sample} | Channel {channel} | {start / FS:g}-{stop / FS:g} s", fontsize=13)
        try:
            fig.savefig(output / (stem + ".png"), dpi=320)
            fig.savefig(output / (stem + ".pdf"))
            limits = [list(ax.get_ylim()) for ax in fig.axes]
        finally:
            plt.close(fig)
        input_ss = np.sum(traces["X"]**2)
        records.append({"case": case, "sample_index": sample, "channel_index": channel,
                        "time_samples": [start, stop], "time_seconds": [start / FS, stop / FS],
                        "panel_ylim": limits, "input_rms": float(np.sqrt(np.mean(traces["X"]**2))),
                        "prediction_rms": float(np.sqrt(np.mean(traces["P"]**2))),
                        "residual_energy_percent": float(100 * np.sum(traces["P"]**2) / input_ss) if input_ss > 0 else None,
                        "png": stem + ".png", "pdf": stem + ".pdf"})
        cards.append(f'<h2>{case}: sample {sample}, channel {channel}, {start / FS:g}-{stop / FS:g} s</h2>'
                     f'<a href="{stem}.pdf">PDF</a><a href="{stem}.png"><img src="{stem}.png" style="width:100%" loading="lazy"></a>')
        print("Rendered", stem, flush=True)
    assert hashes == {str(p): digest(p) for p in paths + old_scripts}
    record = {"results": str(source), "checkpoint_progress": meta["checkpoint_progress"],
              "precision": meta["precision"], "sample_rate_hz": FS,
              "truth": "zero target from noise-only evaluation", "cases": "same six diagnostic windows as earlier W1-W6",
              "panels": "top: noise input/zero truth; bottom: prediction/zero truth; independent amplitude axes, shared time axis",
              "array_processing": "float64 extraction; original amplitudes, no filtering, smoothing or normalization",
              "source_and_existing_script_sha256": hashes, "hashes_unchanged": True,
              "plot_script_sha256": digest(Path(__file__)), "figures": records}
    (output / "plot_metadata.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Noise-only local comparisons</title>'
        '<body style="max-width:1500px;margin:24px auto;font-family:system-ui">'
        '<h1>Noise-only input: local comparisons</h1>'
        '<p>Top: noise input. Bottom: prediction. Red: zero ground truth. Each row uses its own amplitude scale.</p>'
        + ''.join(cards) + '</body>', encoding="utf-8")
    print("Saved six PNG/PDF pairs, gallery and metadata alongside this script.")


if __name__ == "__main__":
    main()
