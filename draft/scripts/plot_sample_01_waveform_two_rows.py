"""Render the full center-channel waveform of DAS example 01 in two rows."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
        fields = [data[key] for key in ("x", "y", "n")]
    if fs != 400 or any(field.shape != (128, 4096) for field in fields):
        raise ValueError("Expected the 128-channel, 400 Hz DAS example.")
    noisy, clean, stored_noise = (field[64].astype(np.float64) for field in fields)
    if not all(np.isfinite(trace).all() for trace in (noisy, clean, stored_noise)):
        raise ValueError("The center-channel traces contain NaN or infinity.")
    np.testing.assert_allclose(noisy, (clean + stored_noise).astype(np.float32), rtol=1e-6, atol=1e-6)
    noise = noisy - clean
    time = np.arange(noisy.size) / fs
    limit = max(float(np.abs(trace).max()) for trace in (noisy, clean, noise)) * 1.08 or 1.0

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(13.3, 5), sharex=True, sharey=True,
                                     layout="constrained")
    top.plot(time, noisy, color="#4995ce", lw=0.8, alpha=0.8, label="Noisy")
    top.plot(time, clean, color="#cf403b", lw=1.0, label="Clean")
    top.set_title("A. Noisy and clean", loc="left", fontsize=13, fontweight="semibold")
    top.legend(loc="lower right", bbox_to_anchor=(1, 1.015), ncol=2, frameon=False,
               fontsize=10, borderaxespad=0)
    bottom.plot(time, noise, color="#4d4d4d", lw=0.75)
    bottom.set_title("B. Background noise", loc="left", fontsize=13, fontweight="semibold")
    bottom.set_xlabel("Time (s)", fontsize=11)
    bottom.set_xlim(0, noisy.size / fs)
    bottom.set_ylim(-limit, limit)
    fig.supylabel("Amplitude", fontsize=11)
    for ax in (top, bottom):
        ax.axhline(0, color="0.8", lw=0.6, zorder=0)
        ax.tick_params(labelsize=9, length=3)
        ax.spines[:].set_linewidth(0.6)

    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as file:
            fig.savefig(file, format="png", dpi=260, facecolor="white")
    finally:
        plt.close(fig)
    print(f"Rendered {args.output}")


if __name__ == "__main__":
    main()
