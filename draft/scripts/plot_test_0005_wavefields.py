"""Render the full comparison and 2–3 s signed residual for DAS test sample 5."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FormatStrFormatter
import numpy as np


def render(panels, bars, start, stop, output):
    local = len(panels) == 3
    fs = 400
    fig = plt.figure(figsize=(13.3, 4.7) if local else (9.5, 7.8), layout="constrained")
    grid = fig.add_gridspec(2, 4 if local else 3,
                           width_ratios=(1, 1, 1, 0.035) if local else (1, 1, 0.035),
                           wspace=0.06, hspace=0.08)
    channels = panels[0][1].shape[0]
    extent = (-0.5, channels - 0.5, (stop - 0.5) / fs, (start - 0.5) / fs)
    first_ax = None
    images = []
    for i, (title, field, cmap, norm) in enumerate(panels):
        row, col = (0, i) if local else divmod(i, 2)
        slot = grid[:, col] if local else grid[row, col]
        ax = fig.add_subplot(slot, sharex=first_ax, sharey=first_ax)
        if first_ax is None:
            first_ax = ax
        images.append(ax.imshow(field.T, cmap=cmap, norm=norm, origin="upper", extent=extent,
                                aspect="auto", interpolation="nearest", interpolation_stage="data"))
        ax.set_title(title, loc="left", fontsize=13, fontweight="semibold", pad=7)
        ax.set_xticks(np.arange(0, channels, 20))
        ax.set_yticks(np.linspace(2, 3, 5, endpoint=False) if local else np.arange(0, stop / fs, 2))
        ax.tick_params(labelleft=col == 0, labelbottom=local or row == 1, labelsize=9, length=3)
        ax.spines[:].set_linewidth(0.6)
    fig.supylabel("Time (s)", fontsize=11)
    fig.supxlabel("DAS channel", fontsize=11)
    for row, (index, label) in enumerate(bars):
        low, high = images[index].get_clim()
        bar = fig.colorbar(images[index], cax=fig.add_subplot(grid[row, -1]),
                           ticks=[low, (low + high) / 2, high], format=FormatStrFormatter("%.3f"))
        bar.set_label(label, fontsize=10, labelpad=7)
        bar.ax.tick_params(labelsize=9, length=3)
        bar.outline.set_linewidth(0.6)
    try:
        with output.open("xb") as file:
            fig.savefig(file, format="png", dpi=260, facecolor="white")
    finally:
        plt.close(fig)
    print(f"Rendered {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory for both PNGs. Existing files are preserved.")
    args = parser.parse_args()
    full = args.output_dir / "test_0005_four_panel_full.png"
    local = args.output_dir / "test_0005_triptych_2-3s.png"
    if full.exists() or local.exists():
        parser.error("The output directory already contains one of the figures.")

    root = Path(__file__).resolve().parents[2]
    evaluation = root / "outputs/das_4gpu_test_gpu7"
    meta = json.loads((evaluation / "evaluation_results.json").read_text(encoding="utf-8"))
    arrays = [np.load(evaluation / meta[key], mmap_mode="r", allow_pickle=False)
              for key in ("inputs_path", "targets_path", "predictions_path")]
    if (meta["status"] != "completed" or meta["split"] != "test"
            or meta["checkpoint_progress"]["global_step"] != 1620
            or meta["prediction_shape"] != [36, 128, 4096]
            or any(list(array.shape) != meta["prediction_shape"] for array in arrays)):
        raise ValueError("Expected the completed step-1620 test evaluation and paired arrays.")
    noisy, clean, prediction = (array[5].astype(np.float64) for array in arrays)
    if not all(np.isfinite(field).all() for field in (noisy, clean, prediction)):
        raise ValueError("The selected sample contains NaN or infinity.")
    noise = noisy - clean
    error = np.abs(prediction - clean)
    np.testing.assert_allclose(
        [np.sqrt(np.mean(noise**2)), np.sqrt(np.mean(error**2))],
        [meta["baseline_per_sample"][5]["rmse"], meta["per_sample"][5]["rmse"]], rtol=1e-6,
    )
    cmap = LinearSegmentedColormap.from_list(
        "preview_seismic", ["#00004d", "#0000ff", "#f2f2f2", "#ff0000", "#800000"]
    )
    full_limit = float(np.percentile(np.abs(clean), 99.5))
    full_norm = Normalize(-full_limit, full_limit)
    error_norm = Normalize(0, float(np.percentile(error, 99.5)))
    start, stop = 800, 1200
    clean_zoom, prediction_zoom = (field[:, start:stop] for field in (clean, prediction))
    residual = clean_zoom - prediction_zoom
    local_limit = float(np.percentile(np.abs(np.stack((clean_zoom, prediction_zoom))), 99.5))
    local_norm = Normalize(-local_limit, local_limit)
    residual_limit = float(np.percentile(np.abs(residual), 99.5))
    residual_norm = Normalize(-residual_limit, residual_limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    render((("A. Clean", clean, cmap, full_norm), ("B. Noisy", noisy, cmap, full_norm),
            ("C. Denoised", prediction, cmap, full_norm), ("D. Absolute error", error, "magma", error_norm)),
           ((0, "Amplitude (A-C)"), (3, "Absolute error")), 0, clean.shape[1], full)
    render((("A. Clean", clean_zoom, cmap, local_norm), ("B. Prediction", prediction_zoom, cmap, local_norm),
            ("C. Clean − Prediction", residual, cmap, residual_norm)),
           ((0, "Amplitude (A-B)"), (2, "Signed residual (C)")), start, stop, local)


if __name__ == "__main__":
    main()
