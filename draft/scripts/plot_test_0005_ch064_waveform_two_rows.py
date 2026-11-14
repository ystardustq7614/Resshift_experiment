"""Render the local or full test[5], channel 64 waveform comparison."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new PNG path.")
    parser.add_argument("--full", action="store_true", help="Show all time samples.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Output must be a new .png path.")

    root = Path(__file__).resolve().parents[2]
    evaluation = root / "outputs/das_4gpu_test_gpu7"
    meta = json.loads((evaluation / "evaluation_results.json").read_text(encoding="utf-8"))
    arrays = [np.load(evaluation / meta[key], mmap_mode="r", allow_pickle=False)
              for key in ("predictions_path", "targets_path")]
    if (meta["status"] != "completed" or meta["split"] != "test"
            or meta["checkpoint_progress"]["global_step"] != 1620
            or meta["prediction_shape"] != [36, 128, 4096]
            or any(list(array.shape) != meta["prediction_shape"] for array in arrays)):
        raise ValueError("Expected the completed step-1620 test evaluation and paired arrays.")

    fs = 400
    start, stop = (0, arrays[0].shape[-1]) if args.full else (900, 1100)
    prediction, truth = (array[5, 64, start:stop].astype(np.float64) for array in arrays)
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError("The selected waveform contains NaN or infinity.")
    error = np.abs(prediction - truth)
    time = np.arange(start, stop) / fs
    limit = max(float(np.abs(prediction).max()), float(np.abs(truth).max())) * 1.08 or 1.0

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(13.3, 4.8), sharex=True,
                                     height_ratios=(1, 0.6), layout="constrained")
    top.plot(time, prediction, color="#4995ce", lw=1.25, label="Prediction")
    top.plot(time, truth, color="#cf403b", lw=1.0, label="Ground truth")
    top.set_title("A. Prediction and ground truth", loc="left", fontsize=13, fontweight="semibold")
    top.legend(loc="lower right", bbox_to_anchor=(1, 1.015), ncol=2, frameon=False,
               fontsize=10, borderaxespad=0)
    top.set_ylabel("Amplitude", fontsize=11)
    top.set_ylim(-limit, limit)
    top.axhline(0, color="0.8", lw=0.6, zorder=0)
    bottom.plot(time, error, color="#4d4d4d", lw=1.0)
    bottom.set_title("B. Absolute error", loc="left", fontsize=13, fontweight="semibold")
    bottom.set_ylabel(r"$|P-Y|$", fontsize=11)
    bottom.set_xlabel("Time (s)", fontsize=11)
    bottom.set_xlim(start / fs, stop / fs)
    bottom.set_ylim(0, float(error.max()) * 1.12 or 1.0)
    for ax in (top, bottom):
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
