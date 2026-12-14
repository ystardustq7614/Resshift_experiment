"""Plot prediction, truth and absolute error at center channel 64 for every test sample."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SAMPLE_RATE = 400.0  # Declared DAS dataset sampling rate, in Hz.
CHANNEL = 64  # Zero-based center-channel index for the 128-channel dataset.
FULL = "full_0-10.24s_prediction_truth_absolute_error"
ZOOM = "zoom_1-2s_prediction_truth_absolute_error"


def waveform_figure(prediction, truth, *, sample_index, time_samples, channel_index=CHANNEL):
    """Render exact samples without normalizing, filtering or clipping amplitudes."""
    if (prediction.ndim != 1 or truth.shape != prediction.shape
            or not np.isfinite(prediction).all() or not np.isfinite(truth).all()):
        raise ValueError("Expected finite, matching single-channel traces.")
    start, stop = time_samples
    if not 0 <= start < stop <= len(truth) or stop - start < 2:
        raise ValueError("Invalid time sample window.")
    prediction = prediction[start:stop].astype(np.float64)
    truth = truth[start:stop].astype(np.float64)
    error = np.abs(prediction - truth)
    time = np.arange(start, stop) / SAMPLE_RATE
    fig, ax = plt.subplots(figsize=(16, 3.6), layout="constrained")
    ax.plot(time, prediction, color="#4995ce", lw=0.8, label="Model prediction", zorder=2)
    ax.plot(time, truth, color="#ed4848", lw=0.8, label="Ground truth", zorder=3)
    ax.plot(time, error, color="0.4", lw=0.8, ls=":", label="Error |prediction - truth|", zorder=4)
    ax.set_title(f"Test sample {sample_index:04d} | Channel {channel_index} | "
                 f"{start / SAMPLE_RATE:g}-{stop / SAMPLE_RATE:g} s", fontsize=12)
    ax.set_xlabel("Time (s) [sampling interval dt = 2.5 ms]")
    ax.set_ylabel("Amplitude (evaluation data scale)")
    ax.set_xlim(time[0], time[-1])
    limit = max(float(np.abs(a).max()) for a in (prediction, truth, error)) * 1.08 or 1.0
    ax.set_ylim(-limit, limit)
    ax.grid(ls=":", lw=0.5, alpha=0.5)
    ax.legend(loc="upper right", fontsize=9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Must be a new directory.")
    args = parser.parse_args()
    results, output = args.results.resolve(), args.output_dir.resolve()
    meta = json.loads(results.read_text(encoding="utf-8"))
    if meta.get("status") != "completed" or meta.get("split") != "test":
        raise ValueError("A completed test-set evaluation is required.")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if output.is_relative_to(results.parent):
        raise ValueError("Output must be outside the source evaluation directory.")
    source_paths = [results]
    arrays = []
    for key in ("predictions_path", "targets_path"):
        path = Path(meta[key])
        path = path if path.is_absolute() else results.parent / path
        source_paths.append(path)
        arrays.append(np.load(path, mmap_mode="r", allow_pickle=False))
    prediction, truth = arrays
    expected = (meta["num_samples"], 128, 4096)
    if (prediction.shape != expected or truth.shape != expected
            or list(expected) != meta["prediction_shape"]):
        raise ValueError("Expected matching [N,128,4096] arrays from this evaluation.")
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    windows = ((FULL, (0, 4096)), (ZOOM, (400, 800)))
    records = []
    for index in range(len(prediction)):
        for name, window in windows:
            fig = waveform_figure(prediction[index, CHANNEL], truth[index, CHANNEL],
                                  sample_index=index, time_samples=window)
            try:
                if not records:
                    output.mkdir(parents=True, exist_ok=False)
                    for folder, _ in windows:
                        (output / folder).mkdir()
                stem = output / name / f"test_{index:04d}"
                fig.savefig(stem.with_suffix(".png"), dpi=320)
                fig.savefig(stem.with_suffix(".pdf"))
            finally:
                plt.close(fig)
            records.append({"sample_index": index, "time_samples": list(window),
                            "file": f"{name}/test_{index:04d}.png"})
        print(f"Rendered test[{index}]: full + 1-2 s, channel {CHANNEL}", flush=True)
    if hashes != {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}:
        raise RuntimeError("Source evaluation files changed while plotting.")
    metadata = {"results": str(results), "checkpoint_progress": meta.get("checkpoint_progress"),
                "num_samples": len(prediction), "channel_index": CHANNEL,
                "sample_rate_hz": SAMPLE_RATE, "error_definition": "abs(prediction - truth), float64",
                "data_scale": "unchanged evaluation scale; no renormalization",
                "source_sha256": hashes, "source_sha256_unchanged": True, "figures": records}
    (output / "plot_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    links = []
    for name, _ in windows:
        cards = "".join(f'<h2>Test sample {i:04d}</h2><a href="test_{i:04d}.png">'
                        f'<img src="test_{i:04d}.png" style="width:100%" loading="lazy"></a>'
                        for i in range(len(prediction)))
        (output / name / "index.html").write_text(
            '<!doctype html><meta charset="utf-8"><title>Prediction waveforms</title>'
            '<body style="max-width:1500px;margin:24px auto;font-family:system-ui">'
            f'<h1>Channel 64: {name}</h1>' + cards + '</body>', encoding="utf-8")
        links.append(f'<li><a href="{name}/index.html">{name}</a></li>')
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Prediction waveforms</title>'
        '<h1>Model prediction / Ground truth / Absolute error: channel 64</h1><ul>'
        + "".join(links) + '</ul>', encoding="utf-8")


if __name__ == "__main__":
    main()
