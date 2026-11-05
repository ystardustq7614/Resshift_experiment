"""Render test sample 0 with the archived preview color palette."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FormatStrFormatter
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new PNG path.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("Output must have a .png extension.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    root = Path(__file__).resolve().parents[2]
    data = root / "DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/dataset"
    evaluation = root / "outputs/das_4gpu_test"
    original = root / "visualization/das_4gpu_test_full_denoising_comparison"
    result = json.loads((evaluation / "evaluation_results.json").read_text(encoding="utf-8"))
    metadata = json.loads((original / "plot_metadata.json").read_text(encoding="utf-8"))
    paths = (data / "test_x.npy", data / "test_y.npy", evaluation / "evaluation_results_predictions.npy")
    arrays = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths]
    if (result["status"] != "completed" or result["checkpoint_progress"]["global_step"] != 1620
            or any(list(array.shape) != result["prediction_shape"] for array in arrays)):
        raise ValueError("Expected the completed step-1620 evaluation and its matching DAS arrays.")
    noisy, clean, prediction = (array[0].astype(np.float64) for array in arrays)
    if not all(np.isfinite(field).all() for field in (noisy, clean, prediction)):
        raise ValueError("The selected DAS fields contain NaN or infinity.")

    error = np.abs(prediction - clean)
    baseline, denoised = result["baseline_per_sample"][0], result["per_sample"][0]
    np.testing.assert_allclose(
        [np.sqrt(np.mean((noisy - clean)**2)), np.sqrt(np.mean(error**2))],
        [baseline["rmse"], denoised["rmse"]], rtol=1e-6,
    )
    scale = metadata["figures"][0]["group_vmax"]
    np.testing.assert_allclose(
        [np.percentile(np.abs(clean), 99.5), np.percentile(error, 99.5)],
        [scale["main"], scale["error"]], rtol=1e-12,
    )

    sample_rate = 400
    n_channel, n_time = clean.shape
    extent = (-0.5, n_channel - 0.5, (n_time - 0.5) / sample_rate, -0.5 / sample_rate)
    panels = (
        ("A. Clean", clean), ("B. Noisy", noisy),
        ("C. Denoised", prediction), ("D. Absolute error", error),
    )
    # The reference preview uses seismic-like colors with a light-gray midpoint.
    signal_cmap = LinearSegmentedColormap.from_list(
        "preview_seismic", ["#00004d", "#0000ff", "#f2f2f2", "#ff0000", "#800000"]
    )
    signal_norm = Normalize(-scale["main"], scale["main"])
    error_norm = Normalize(0, scale["error"])
    fig = plt.figure(figsize=(9.5, 7.8), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, 0.035), wspace=0.06, hspace=0.07)
    first_ax = None
    images = []
    for i, (title, field) in enumerate(panels):
        row, col = divmod(i, 2)
        ax = fig.add_subplot(grid[row, col], sharex=first_ax, sharey=first_ax)
        if first_ax is None:
            first_ax = ax
        is_error = i == 3
        images.append(ax.imshow(field.T, cmap="magma" if is_error else signal_cmap,
                                norm=error_norm if is_error else signal_norm, aspect="auto",
                                origin="upper", extent=extent, interpolation="nearest"))
        ax.set_title(title, loc="left", fontsize=13, fontweight="semibold", pad=7)
        ax.set_xticks(np.arange(0, n_channel, 20))
        ax.set_yticks(np.arange(0, n_time / sample_rate, 2))
        ax.tick_params(labelleft=col == 0, labelbottom=row == 1, labelsize=9, length=3)
        ax.set_ylim(n_time / sample_rate, 0)
        ax.spines[:].set_linewidth(0.6)
    fig.supylabel("Time (s)", fontsize=11)
    fig.supxlabel("DAS channel", fontsize=11)
    for row, (image, ticks, label) in enumerate((
        (images[0], [-scale["main"], 0, scale["main"]], "Amplitude (A-C)"),
        (images[-1], [0, scale["error"] / 2, scale["error"]], "Absolute error"),
    )):
        bar = fig.colorbar(image, cax=fig.add_subplot(grid[row, 2]),
                           ticks=ticks, format=FormatStrFormatter("%.3f"))
        bar.set_label(label, fontsize=10, labelpad=7)
        bar.ax.tick_params(labelsize=9, length=3)
        bar.outline.set_linewidth(0.6)

    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as file:
            fig.savefig(file, format="png", dpi=260, facecolor="white")
    finally:
        plt.close(fig)
    print(f"Rendered {args.output}")


if __name__ == "__main__":
    main()
