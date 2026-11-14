"""Render the 1–2 s triptych of DAS example 01 on its original mixing scale."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new PNG path.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Output must be a new .png path.")

    root = Path(__file__).resolve().parents[2]
    source = root / "DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/examples/sample_01_arrays.npz"
    with np.load(source, allow_pickle=False) as data:
        fs = float(data["fs_hz"].item())
        noisy, clean, stored_noise = (data[key] for key in ("x", "y", "n"))
    if fs != 400 or any(field.shape != (128, 4096) for field in (noisy, clean, stored_noise)):
        raise ValueError("Expected the 128-channel, 400 Hz DAS example.")
    start, stop = int(fs), int(2 * fs)
    noisy, clean, stored_noise = (
        field[:, start:stop].astype(np.float64) for field in (noisy, clean, stored_noise)
    )
    if not all(np.isfinite(field).all() for field in (noisy, clean, stored_noise)):
        raise ValueError("The display window contains NaN or infinity.")
    np.testing.assert_allclose(noisy, (clean + stored_noise).astype(np.float32), rtol=1e-6, atol=1e-6)
    noise = noisy - clean
    amplitude_limit = float(np.percentile(np.abs(np.stack((clean, noisy))), 99.5))
    noise_limit = float(np.percentile(np.abs(noise), 99.5))
    signal_norm = TwoSlopeNorm(vmin=-amplitude_limit, vcenter=0, vmax=amplitude_limit)
    noise_norm = TwoSlopeNorm(vmin=-noise_limit, vcenter=0, vmax=noise_limit)
    cmap = LinearSegmentedColormap.from_list(
        "preview_seismic", ["#00004d", "#0000ff", "#f2f2f2", "#ff0000", "#800000"]
    )

    fig = plt.figure(figsize=(13.3, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1, 0.035), wspace=0.06, hspace=0.08)
    extent = (-0.5, clean.shape[0] - 0.5, (stop - 0.5) / fs, (start - 0.5) / fs)
    panels = (("A. Clean", clean, signal_norm), ("B. Noisy", noisy, signal_norm),
              ("C. Background noise", noise, noise_norm))
    first_ax = None
    images = []
    for i, (title, field, norm) in enumerate(panels):
        ax = fig.add_subplot(grid[:, i], sharex=first_ax, sharey=first_ax)
        if first_ax is None:
            first_ax = ax
        images.append(ax.imshow(field.T, cmap=cmap, norm=norm, origin="upper", extent=extent,
                                aspect="auto", interpolation="nearest", interpolation_stage="data"))
        ax.set_title(title, loc="left", fontsize=13, fontweight="semibold", pad=7)
        ax.set_xticks(np.arange(0, clean.shape[0], 20))
        ax.set_yticks([1, 1.2, 1.4, 1.6, 1.8])
        ax.tick_params(labelleft=i == 0, labelsize=9, length=3)
        ax.spines[:].set_linewidth(0.6)
    first_ax.set_ylabel("Time (s)", fontsize=11)
    fig.supxlabel("DAS channel", fontsize=11)
    for row, (image, limit, label) in enumerate((
        (images[0], amplitude_limit, "Amplitude (A-B)"), (images[2], noise_limit, "Noise (C)"),
    )):
        bar = fig.colorbar(image, cax=fig.add_subplot(grid[row, 3]),
                           ticks=[-limit, 0, limit], format=FormatStrFormatter("%.3g"))
        bar.set_label(label, fontsize=10, labelpad=7)
        bar.ax.tick_params(labelsize=9, length=3)
        bar.outline.set_linewidth(0.6)

    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as file:
            fig.savefig(file, format="png", dpi=260, facecolor="white")
    finally:
        plt.close(fig)
    print(f"Rendered {args.output}; amplitude limits: ±{amplitude_limit:g}, ±{noise_limit:g}")


if __name__ == "__main__":
    main()
