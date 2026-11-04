"""Seven requested DAS signal decomposition and neighboring-channel comparisons."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FS = 400.0
CASES = (
    ("A1", 6, [28], 1000, 1400),
    ("A2", 12, [90], 700, 1100),
    ("A3", 7, [100], 400, 800),
    ("B1", 6, [26, 27, 28, 29, 30], 1000, 1400),
    ("B2", 12, [88, 89, 90, 91, 92], 700, 1100),
    ("B3", 7, [98, 99, 100, 101, 102], 400, 800),
    ("C1", 0, [64], 3200, 3600),
)


def selected_traces(x, y, p, channel, start, stop):
    if x.ndim != 2 or y.shape != x.shape or p.shape != x.shape:
        raise ValueError("Expected matching [channel,time] arrays.")
    if not (0 <= channel < x.shape[0] and 0 <= start < stop <= x.shape[1]
            and stop - start >= 2):
        raise ValueError("Invalid channel or time window.")
    x, y, p = (a[channel, start:stop].astype(np.float64) for a in (x, y, p))
    if not all(np.isfinite(a).all() for a in (x, y, p)):
        raise ValueError("Selected traces contain NaN/Inf.")
    return np.arange(start, stop) / FS, {"X": x, "Y": y, "P": p, "N": x - y, "E": p - y}


def overlay(ax, time, traces, first, second):
    labels = {"X": "Input X", "Y": "Ground truth Y", "P": "Model prediction P",
              "N": "Actual input noise N = X - Y", "E": "Signed residual E = P - Y"}
    colors = {"X": "#4995ce", "Y": "#ed4848", "P": "#4995ce",
              "N": "#6b6b6b", "E": "#8c3aab"}
    for key in (first, second):
        ax.plot(time, traces[key], color=colors[key], lw=0.9,
                ls="--" if key == "E" else "-", label=labels[key])
    ax.axhline(0, color="black", lw=0.65, alpha=0.65, zorder=0)
    limit = max(float(np.abs(traces[k]).max()) for k in (first, second)) * 1.08 or 1.0
    ax.set_ylim(-limit, limit)
    ax.set_xlim(time[0], time[-1])
    ax.grid(ls=":", lw=0.5, alpha=0.5)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylabel("Amplitude")


def decomposition_figure(x, y, p, *, sample, channel, start, stop, figure_id):
    time, traces = selected_traces(x, y, p, channel, start, stop)
    fig, axes = plt.subplots(3, 1, figsize=(16, 8), sharex=True, layout="constrained")
    for ax, pair in zip(axes, (("X", "Y"), ("P", "Y"), ("N", "E"))):
        overlay(ax, time, traces, *pair)
    axes[-1].set_xlabel("Time (s) [sampling interval = 2.5 ms]")
    fig.suptitle(f"{figure_id} | Test sample {sample} | Channel {channel} | "
                 f"{start / FS:g}-{stop / FS:g} s | Signal decomposition", fontsize=13)
    return fig


def neighbors_figure(x, y, p, *, sample, channels, start, stop, figure_id):
    if len(channels) != 5 or len(set(channels)) != 5:
        raise ValueError("Five distinct neighboring channels are required.")
    selected = [selected_traces(x, y, p, ch, start, stop) for ch in channels]
    fig, axes = plt.subplots(5, 2, figsize=(18, 12), sharex=True, sharey="col",
                             layout="constrained")
    for row, (channel, (time, traces)) in enumerate(zip(channels, selected)):
        for col, pair in enumerate((("P", "Y"), ("N", "E"))):
            overlay(axes[row, col], time, traces, *pair)
            axes[row, col].set_title(f"Channel {channel}", loc="left", fontsize=10)
    for col, keys in enumerate((("P", "Y"), ("N", "E"))):
        limit = max(float(np.abs(traces[key]).max())
                    for _, traces in selected for key in keys) * 1.08 or 1.0
        axes[0, col].set_ylim(-limit, limit)
        axes[-1, col].set_xlabel("Time (s) [sampling interval = 2.5 ms]")
    fig.suptitle(f"{figure_id} | Test sample {sample} | Channels {channels[0]}-{channels[-1]} | "
                 f"{start / FS:g}-{stop / FS:g} s | Left: P / Y; right: N / signed E", fontsize=13)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.results.resolve(), args.output_dir.resolve()
    meta = json.loads(source.read_text(encoding="utf-8"))
    if meta.get("status") != "completed" or meta.get("split") != "test":
        raise ValueError("A completed test evaluation is required.")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if output.is_relative_to(source.parent):
        raise ValueError("Output must be outside the source evaluation directory.")
    paths, arrays = [source], []
    for key in ("inputs_path", "targets_path", "predictions_path"):
        path = Path(meta[key])
        path = path if path.is_absolute() else source.parent / path
        paths.append(path)
        arrays.append(np.load(path, mmap_mode="r", allow_pickle=False))
    expected = (meta["num_samples"], 128, 4096)
    if meta["prediction_shape"] != list(expected) or any(a.shape != expected for a in arrays):
        raise ValueError("Expected matching [N,128,4096] evaluation arrays.")
    if any(not 0 <= sample < expected[0] for _, sample, *_ in CASES):
        raise ValueError("Requested sample is absent from this evaluation.")
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    records, cards = [], []
    for figure_id, sample, channels, start, stop in CASES:
        selected = [a[sample] for a in arrays]
        options = dict(sample=sample, start=start, stop=stop, figure_id=figure_id)
        if figure_id.startswith("B"):
            fig = neighbors_figure(*selected, channels=channels, **options)
            kind = "neighbor_channels_P-Y_N-signedE"
        else:
            fig = decomposition_figure(*selected, channel=channels[0], **options)
            kind = "decomposition_X-Y_P-Y_N-signedE"
        channel_label = "-".join(str(ch) for ch in channels)
        stem = f"{figure_id}_test{sample:04d}_ch{channel_label}_samples{start}-{stop}_{kind}"
        try:
            if not records:
                output.mkdir(parents=True, exist_ok=False)
            fig.savefig(output / f"{stem}.png", dpi=320)
            fig.savefig(output / f"{stem}.pdf")
            limits = [list(ax.get_ylim()) for ax in fig.axes]
        finally:
            plt.close(fig)
        records.append({"figure_id": figure_id, "sample_index": sample, "channels": channels,
                        "time_samples": [start, stop], "time_seconds": [start / FS, stop / FS],
                        "panel_ylim_row_major": limits, "file": f"{stem}.png"})
        cards.append(f'<h2>{figure_id}: sample {sample}, channels {channel_label}, '
                     f'{start / FS:g}-{stop / FS:g} s</h2><a href="{stem}.png">'
                     f'<img src="{stem}.png" style="width:100%" loading="lazy"></a>')
        print(f"Rendered {figure_id}: {stem}", flush=True)
    if hashes != {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}:
        raise RuntimeError("Source evaluation files changed while plotting.")
    metadata = {"results": str(source), "checkpoint_progress": meta.get("checkpoint_progress"),
                "sample_rate_hz": FS, "noise": "N = X - Y", "residual": "E = P - Y (signed)",
                "computation_dtype": "float64", "normalization_filtering_smoothing": "none",
                "source_sha256": hashes, "source_sha256_unchanged": True, "figures": records}
    (output / "plot_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Signal decomposition and neighboring channels</title>'
        '<body style="max-width:1700px;margin:24px auto;font-family:system-ui">'
        '<h1>A1-A3 / B1-B3 / C1: signal decomposition and neighboring channels</h1>'
        '<p>N = X - Y; E = P - Y (signed). Original evaluation amplitudes, no normalization or filtering.</p>'
        + "".join(cards) + '</body>', encoding="utf-8")


if __name__ == "__main__":
    main()
