"""Compare six saved noise levels: prediction, ground truth, prediction - truth."""

import argparse
import json
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
from visualize_examples import plt, symmetric_limit, TwoSlopeNorm, FormatStrFormatter
from result_paths import saved_path
import numpy as np


ALPHAS = (0, 0.125, 0.25, 0.5, 0.75, 1)
SAMPLE_RATE = 400
COLORMAP = LinearSegmentedColormap.from_list(
    "preview_seismic", ["#00004d", "#0000ff", "#f2f2f2", "#ff0000", "#800000"]
)


def load_region(results_dir, sample_index, channels, time_samples):
    run_path = results_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    cases = sorted(run["cases"], key=lambda case: case["alpha"])
    if (run["status"] != "completed" or run["inference_integrity_checks"] != "passed"
            or run["original_sample_indices"] != list(range(36))
            or tuple(case["alpha"] for case in cases) != ALPHAS):
        raise ValueError("Expected the completed six-level, 36-sample noise sweep.")
    c0, c1 = channels
    t0, t1 = time_samples
    if not (0 <= sample_index < 36 and 0 <= c0 < c1 <= 128 and c1 - c0 >= 2
            and 0 <= t0 < t1 <= 4096 and t1 - t0 >= 2):
        raise ValueError("Invalid sample, channel range or time window (minimum 2 x 2).")
    truth, reference = None, None
    predictions, sources = [], []
    for case in cases:
        path = saved_path(case["result"])
        if not path.is_absolute():
            path = results_dir / path
        meta = json.loads(path.read_text(encoding="utf-8"))
        settings = {key: meta[key] for key in (
            "checkpoint_progress", "precision", "seed", "diffusion_steps", "clip_denoised"
        )}
        if reference is None:
            reference = settings
        if (case["status"] != "completed" or meta["status"] != "completed"
                or meta["split"] != "test" or meta["prediction_shape"] != [36, 128, 4096]
                or settings != reference):
            raise ValueError(f"Incomplete or incompatible evaluation: {path}")
        arrays = {}
        for key in ("targets", "predictions"):
            array_path = path.parent / meta[key + "_path"]
            array = np.load(array_path, mmap_mode="r", allow_pickle=False)
            if array.shape != (36, 128, 4096):
                raise ValueError(f"Unexpected array shape: {array_path}")
            arrays[key] = array[sample_index, c0:c1, t0:t1].astype(np.float64)
            if not np.isfinite(arrays[key]).all():
                raise ValueError(f"Selected region contains NaN/Inf: {array_path}")
        if truth is None:
            truth = arrays["targets"]
        elif not np.array_equal(truth, arrays["targets"]):
            raise ValueError(f"Ground truth differs across noise levels: {path}")
        predictions.append(arrays["predictions"])
        sources.append({"alpha": case["alpha"], "evaluation": str(path.resolve()),
                        "targets": str((path.parent / meta["targets_path"]).resolve()),
                        "predictions": str((path.parent / meta["predictions_path"]).resolve())})
    return truth, predictions, sources


def sweep_figure(truth, predictions, *, channel_start, time_samples):
    if (len(predictions) != len(ALPHAS) or truth.ndim != 2 or min(truth.shape) < 2
            or any(p.shape != truth.shape for p in predictions)
            or not all(np.isfinite(a).all() for a in (truth, *predictions))
            or truth.shape[1] != time_samples[1] - time_samples[0]):
        raise ValueError("Expected six finite predictions matching the truth and time window.")
    truth = truth.astype(np.float64)
    errors = [prediction.astype(np.float64) - truth for prediction in predictions]
    limits = {"amplitude": symmetric_limit((truth, *predictions), 99.5),
              "error": symmetric_limit(errors, 99.5)}
    norms = {key: TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
             for key, limit in limits.items()}
    start, stop = time_samples
    extent = (channel_start - 0.5, channel_start + truth.shape[0] - 0.5,
              (stop - 0.5) / SAMPLE_RATE, (start - 0.5) / SAMPLE_RATE)
    fig = plt.figure(figsize=(12, 14), layout="constrained")
    grid = fig.add_gridspec(7, 3, height_ratios=[1] * 6 + [0.10],
                           hspace=0.07, wspace=0.05)
    titles = ("Prediction", "Ground truth", "Error = Prediction − Ground truth")
    first_ax, images = None, {}
    for row, (alpha, prediction, error) in enumerate(zip(ALPHAS, predictions, errors)):
        for col, field in enumerate((prediction, truth, error)):
            ax = fig.add_subplot(grid[row, col], sharex=first_ax, sharey=first_ax)
            if first_ax is None:
                first_ax = ax
            group = "error" if col == 2 else "amplitude"
            images[group] = ax.imshow(field.T, cmap="RdBu_r" if group == "error" else COLORMAP, norm=norms[group],
                                      origin="upper", extent=extent, aspect="auto",
                                      interpolation="nearest", interpolation_stage="data")
            if row == 0:
                ax.set_title(titles[col], fontsize=11, pad=9, color="black", fontweight="bold")
            ax.tick_params(labelleft=col == 0, labelbottom=row == 5, labelsize=9, length=3)
            ax.set_xticks(np.arange(channel_start, channel_start + truth.shape[0], 20))
            ax.set_yticks(np.linspace(start / SAMPLE_RATE, stop / SAMPLE_RATE, 4, endpoint=False))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.spines[:].set_linewidth(0.6)
            if col == 0:
                ax.set_ylabel("Time (s)", fontsize=10)
                ax.text(-0.30, 0.5, f"α = {alpha:g}", transform=ax.transAxes,
                        ha="right", va="center", fontsize=11, color="black", fontweight="bold")
            if row == 5:
                ax.set_xlabel("DAS channel", fontsize=11)
    for group, slot, label in (
        ("amplitude", grid[6, :2], "Amplitude"),
        ("error", grid[6, 2], "Signed error"),
    ):
        limit = limits[group]
        bar = fig.colorbar(images[group], cax=fig.add_subplot(slot), orientation="horizontal",
                           ticks=[-limit, 0, limit], format=FormatStrFormatter("%.3g"))
        bar.set_label(label, fontsize=9)
        bar.ax.tick_params(labelsize=9, length=3)
        bar.outline.set_linewidth(0.6)
    return fig, limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True, help="Noise sweep directory containing run.json.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory.")
    parser.add_argument("--sample-index", type=int, default=5, help="Original test index, starting at zero.")
    parser.add_argument("--time-seconds", type=float, nargs=2, default=(2, 3), metavar=("START", "STOP"))
    parser.add_argument("--channels", type=int, nargs=2, default=(0, 128), metavar=("START", "STOP"))
    args = parser.parse_args()
    results, output = args.results_dir.resolve(), args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if not (np.isfinite(args.time_seconds).all()
            and 0 <= args.time_seconds[0] < args.time_seconds[1] <= 4096 / SAMPLE_RATE):
        parser.error("Time range must be within [0, 10.24] seconds.")
    window = tuple(round(t * SAMPLE_RATE) for t in args.time_seconds)
    truth, predictions, sources = load_region(results, args.sample_index, args.channels, window)
    fig, limits = sweep_figure(truth, predictions, channel_start=args.channels[0], time_samples=window)
    stem = f"test_{args.sample_index:04d}_noise_sweep_triptychs"
    try:
        output.mkdir(parents=True, exist_ok=False)
        fig.savefig(output / f"{stem}.png", dpi=320, facecolor="white")
        fig.savefig(output / f"{stem}.pdf", facecolor="white")
    finally:
        plt.close(fig)
    metadata = {
        "script": str(Path(__file__).resolve()),
        "style_source": "visualization/scripts/visualize_examples.py",
        "run": str(results / "run.json"), "sample_index": args.sample_index,
        "channel_range": args.channels, "time_samples": window,
        "time_seconds": [t / SAMPLE_RATE for t in window], "sample_rate_hz": SAMPLE_RATE,
        "display_shape": list(truth.shape), "row_alphas": ALPHAS,
        "columns": ["prediction", "ground_truth", "prediction - ground_truth"],
        "colormap": {"amplitude": COLORMAP.name, "error": "RdBu_r"},
        "palette_source": "draft/scripts/plot_test_0005_wavefields.py",
        "normalization": "TwoSlopeNorm", "percentile": 99.5,
        "scale_pooling": "truth once plus all predictions; all signed errors separately",
        "group_vmax": limits, "interpolation": "nearest", "dpi": 320,
        "data_scale": "stored dataset scale; no filtering or renormalization",
        "checks": {"matching_inference_settings": "passed", "same_truth_all_levels": "passed",
                   "selected_regions_finite": "passed"},
        "outside_color_limits": {
            "truth": int(np.count_nonzero(np.abs(truth) > limits["amplitude"])),
            "predictions": [int(np.count_nonzero(np.abs(p) > limits["amplitude"])) for p in predictions],
            "errors": [int(np.count_nonzero(np.abs(p - truth) > limits["error"])) for p in predictions],
        },
        "sources": sources,
    }
    (output / "plot_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Rendered {output / (stem + '.png')}")


if __name__ == "__main__":
    main()
