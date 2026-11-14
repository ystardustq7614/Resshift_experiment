"""Show paired noisy inputs and predictions with SNR gains in the displayed window."""

import argparse
import json
from pathlib import Path

import numpy as np

from plot_noise_sweep_triptychs import ALPHAS, COLORMAP, SAMPLE_RATE, load_region
from visualize_examples import plt, symmetric_limit, TwoSlopeNorm, FormatStrFormatter


def denoising_figure(truth, inputs, predictions, *, time_start_sample=0):
    if (truth.ndim != 2 or min(truth.shape) < 2
            or len(inputs) != len(ALPHAS) or len(predictions) != len(ALPHAS)
            or any(a.shape != truth.shape for a in (*inputs, *predictions))
            or not all(np.isfinite(a).all() for a in (truth, *inputs, *predictions))):
        raise ValueError("Expected six finite paired input/prediction fields matching the truth.")
    truth = truth.astype(np.float64)
    limit = symmetric_limit((*inputs, *predictions), 99.5)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    gains = []
    for noisy, prediction in zip(inputs, predictions):
        input_error = float(np.sum((noisy.astype(np.float64) - truth)**2))
        output_error = float(np.sum((prediction.astype(np.float64) - truth)**2))
        gain = (None if input_error == 0 else float("inf") if output_error == 0
                else float(10 * np.log10(input_error / output_error)))
        gains.append(gain)
    fig = plt.figure(figsize=(10.5, 14), layout="constrained")
    grid = fig.add_gridspec(7, 3, width_ratios=(1, 1, 0.26),
                           height_ratios=[1] * 6 + [0.10], hspace=0.07, wspace=0.05)
    channels, samples = truth.shape
    extent = (-0.5, channels - 0.5, (time_start_sample + samples - 0.5) / SAMPLE_RATE,
              (time_start_sample - 0.5) / SAMPLE_RATE)
    first_ax = None
    for row, (alpha, noisy, prediction, gain) in enumerate(zip(ALPHAS, inputs, predictions, gains)):
        for col, field in enumerate((noisy, prediction)):
            ax = fig.add_subplot(grid[row, col], sharex=first_ax, sharey=first_ax)
            if first_ax is None:
                first_ax = ax
            im = ax.imshow(field.T, cmap=COLORMAP, norm=norm, origin="upper", extent=extent,
                           aspect="auto", interpolation="nearest", interpolation_stage="data")
            if row == 0:
                ax.set_title(("Noisy input", "Prediction")[col], fontsize=11, pad=9,
                             color="black", fontweight="bold")
            ax.tick_params(labelleft=col == 0, labelbottom=row == 5, labelsize=9, length=3)
            ax.set_xticks(np.arange(0, channels, 20))
            ax.set_yticks(np.linspace(time_start_sample / SAMPLE_RATE,
                                     (time_start_sample + samples) / SAMPLE_RATE, 4, endpoint=False))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.spines[:].set_linewidth(0.6)
            if col == 0:
                ax.set_ylabel("Time (s)", fontsize=10)
                ax.text(-0.30, 0.5, f"α = {alpha:g}", transform=ax.transAxes,
                        ha="right", va="center", fontsize=11, color="black", fontweight="bold")
            if row == 5:
                ax.set_xlabel("DAS channel", fontsize=11)
        note = fig.add_subplot(grid[row, 2])
        note.set_axis_off()
        if row == 0:
            note.set_title("ΔSNR (dB)", fontsize=11, pad=9, color="black", fontweight="bold")
        note.text(0.5, 0.5, "—\nClean input" if gain is None else f"{gain:+.2f}",
                  transform=note.transAxes, ha="center", va="center", fontsize=10, color="black")
    bar = fig.colorbar(im, cax=fig.add_subplot(grid[6, :2]), orientation="horizontal",
                       ticks=[-limit, 0, limit], format=FormatStrFormatter("%.3g"))
    bar.set_label("Amplitude", fontsize=9)
    bar.ax.tick_params(labelsize=9, length=3)
    bar.outline.set_linewidth(0.6)
    return fig, limit, gains


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory.")
    parser.add_argument("--sample-index", type=int, default=5, help="Original test index, starting at zero.")
    parser.add_argument("--time-seconds", type=float, nargs=2, default=(0, 10.24),
                        metavar=("START", "STOP"), help="Display [START, STOP) seconds; recompute regional SNR gain.")
    args = parser.parse_args()
    results, output = args.results_dir.resolve(), args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if not (np.isfinite(args.time_seconds).all()
            and 0 <= args.time_seconds[0] < args.time_seconds[1] <= 4096 / SAMPLE_RATE):
        parser.error("Time range must be within [0, 10.24] seconds.")
    start, stop = (round(t * SAMPLE_RATE) for t in args.time_seconds)
    truth, predictions, sources = load_region(results, args.sample_index, (0, 128), (start, stop))
    inputs = []
    for source in sources:
        path = Path(source["evaluation"])
        meta = json.loads(path.read_text(encoding="utf-8"))
        input_path = path.parent / meta["inputs_path"]
        array = np.load(input_path, mmap_mode="r", allow_pickle=False)
        if array.shape != (36, 128, 4096):
            raise ValueError(f"Unexpected input array shape: {input_path}")
        inputs.append(array[args.sample_index, :, start:stop].astype(np.float64))
        source["inputs"] = str(input_path.resolve())
    if not np.array_equal(inputs[0], truth):
        raise ValueError("The alpha=0 input must equal the ground truth.")
    fig, limit, gains = denoising_figure(truth, inputs, predictions, time_start_sample=start)
    stem = f"test_{args.sample_index:04d}_noise_sweep_denoising"
    try:
        output.mkdir(parents=True, exist_ok=False)
        fig.savefig(output / f"{stem}.png", dpi=320, facecolor="white")
        fig.savefig(output / f"{stem}.pdf", facecolor="white")
    finally:
        plt.close(fig)
    metadata = {
        "script": str(Path(__file__).resolve()), "run": str(results / "run.json"),
        "sample_index": args.sample_index, "channel_range": [0, 128],
        "time_samples": [start, stop], "time_seconds": [start / SAMPLE_RATE, stop / SAMPLE_RATE],
        "sample_rate_hz": SAMPLE_RATE,
        "display_shape": list(truth.shape), "row_alphas": ALPHAS,
        "columns": ["noisy_input", "prediction"], "colormap": COLORMAP.name,
        "normalization": "TwoSlopeNorm", "percentile": 99.5, "amplitude_vmax": limit,
        "scale_pooling": "all six inputs and predictions; one shared scale",
        "snr_improvement_db": ["+inf" if g == float("inf") else g for g in gains],
        "snr_improvement_definition": "10*log10(sum((input-truth)^2)/sum((prediction-truth)^2)); displayed region, float64",
        "interpretation": "Net reconstruction-error benefit relative to input; not isolated noise removal or signal recovery accuracy.",
        "alpha0_policy": "No input noise; SNR improvement undefined, stored as null.",
        "data_scale": "stored dataset scale; no filtering or renormalization",
        "interpolation": "nearest", "dpi": 320,
        "checks": {"matching_inference_settings": "passed", "same_truth_all_levels": "passed",
                   "selected_regions_finite": "passed", "alpha0_input_equals_truth": "passed"},
        "outside_color_limits": {
            "inputs": [int(np.count_nonzero(np.abs(a) > limit)) for a in inputs],
            "predictions": [int(np.count_nonzero(np.abs(a) > limit)) for a in predictions],
        },
        "sources": sources,
    }
    (output / "plot_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Rendered {output / (stem + '.png')}")


if __name__ == "__main__":
    main()
