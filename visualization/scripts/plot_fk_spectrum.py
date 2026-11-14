"""Plot comparable F-K amplitude spectra of paired DAS data, one sample at a time."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


def fk_amplitude(field, sample_rate):
    """[channel,time] -> signed cycles/channel, nonnegative Hz, Fourier amplitude."""
    field = np.asarray(field)
    if (field.ndim != 2 or min(field.shape) < 3
            or field.dtype.kind not in "fiu" or not np.isfinite(field).all()):
        raise ValueError("Expected a finite real [channel,time] array, at least 3x3.")
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Sample rate must be finite and positive (Hz).")
    values = field.astype(np.float64)
    values -= values.mean(axis=1, keepdims=True)
    # Taper both finite apertures to reduce edge leakage; preserve the source array.
    window = np.hanning(values.shape[0])[:, None] * np.hanning(values.shape[1])[None, :]
    amplitude = np.abs(np.fft.fftshift(np.fft.rfft2(values * window), axes=0)) / window.sum()
    if not np.isfinite(amplitude).all():
        raise ValueError("Fourier amplitude overflowed.")
    k = np.fft.fftshift(np.fft.fftfreq(values.shape[0], d=1.0))
    frequency = np.fft.rfftfreq(values.shape[1], d=1.0 / sample_rate)
    return k, frequency, amplitude


def fk_figure(noisy, clean, *, sample_rate, max_frequency=None, dynamic_range_db=60):
    """Three panels share one peak reference from the full spectra, without per-panel scaling."""
    if np.shape(noisy) != np.shape(clean):
        raise ValueError("Noisy and clean arrays must have matching shapes.")
    k, frequency, clean_amplitude = fk_amplitude(clean, sample_rate)
    _, _, noisy_amplitude = fk_amplitude(noisy, sample_rate)
    residual = np.asarray(noisy, dtype=np.float64) - np.asarray(clean, dtype=np.float64)
    _, _, noise_amplitude = fk_amplitude(residual, sample_rate)
    if max_frequency is None:
        max_frequency = float(frequency[-1])
    if (not np.isfinite(max_frequency) or not frequency[1] <= max_frequency <= sample_rate / 2
            or not np.isfinite(dynamic_range_db) or dynamic_range_db <= 0):
        raise ValueError("Invalid frequency limit or dynamic range.")
    amplitudes = (clean_amplitude, noisy_amplitude, noise_amplitude)
    peak = max(float(a.max()) for a in amplitudes)
    reference = peak or 1.0
    norm = Normalize(vmin=-dynamic_range_db, vmax=0)
    dk, df = k[1] - k[0], frequency[1] - frequency[0]
    visible = frequency <= max_frequency
    extent = (k[0] - dk / 2, k[-1] + dk / 2, -df / 2, frequency[visible][-1] + df / 2)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharex=True, sharey=True,
                             layout="constrained")
    for ax, amplitude, title in zip(axes, amplitudes,
                                    ("(a) Clean truth", "(b) Noisy input", "(c) True noise: x - y")):
        db = 20 * np.log10(np.maximum(amplitude[:, visible] / reference, np.finfo(float).tiny))
        image = ax.imshow(db.T, origin="lower", extent=extent, aspect="auto",
                          interpolation="nearest", cmap="magma", norm=norm)
        ax.set_title(title, fontsize=13, pad=9)
        ax.set_xlabel("Spatial frequency k (cycles/channel)", fontsize=11)
        ax.set_ylim(0, max_frequency)
        ax.tick_params(labelsize=10)
    axes[0].set_ylabel("Frequency f (Hz)", fontsize=11)
    bar = fig.colorbar(image, ax=axes, orientation="horizontal", fraction=0.07, pad=0.12)
    bar.set_label("Fourier amplitude (dB relative to shared peak)", fontsize=11)
    metadata = {
        "sample_rate_hz": sample_rate, "channel_spacing": "unknown; index spacing = 1 channel",
        "input_shape": list(np.shape(clean)), "frequency_display_hz": [0, max_frequency],
        "frequency_resolution_hz": float(df), "wavenumber_resolution_cycles_per_channel": float(dk),
        "preprocessing": "subtract each channel's time mean; separable symmetric Hann window",
        "transform": "abs(fftshift(rfft2(windowed_field), axes=0)) / sum(window); no zero padding",
        "k_sign_convention": "NumPy forward FFT: cos(2*pi*(f*t-k*c)) peaks at (-k,+f)",
        "spectrum": "Fourier amplitude, not calibrated PSD; nonnegative temporal frequencies",
        "db_definition": "20*log10(amplitude/reference); shared full-spectrum peak over all 3 panels",
        "reference_amplitude": reference, "all_spectra_zero": peak == 0,
        "color_limits_db": [-dynamic_range_db, 0], "colormap": "magma", "dpi": 320,
        "data_scale": "original paired data scale; source arrays unchanged",
    }
    return fig, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--index", type=int, default=0, help="Zero-based sample index; only one figure is drawn.")
    parser.add_argument("--sample-rate", type=float, required=True, help="Declared sampling rate in Hz.")
    parser.add_argument("--max-frequency", type=float, help="Display limit only; default is Nyquist.")
    parser.add_argument("--dynamic-range-db", type=float, default=60)
    parser.add_argument("--output-dir", type=Path, required=True, help="Must be a new directory.")
    args = parser.parse_args()
    data_dir, output = args.data_dir.resolve(), args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if output.is_relative_to(data_dir):
        raise ValueError("Output must be outside the source data directory.")
    paths = [data_dir / f"{args.split}_{suffix}.npy" for suffix in ("x", "y")]
    arrays = [np.load(p, mmap_mode="r", allow_pickle=False) for p in paths]
    noisy, clean = arrays
    if noisy.ndim != 3 or noisy.shape != clean.shape or not 0 <= args.index < len(clean):
        raise ValueError("Expected matching [N,channel,time] arrays and a valid sample index.")
    samples = [np.array(a[args.index], copy=True) for a in arrays]
    fig, metadata = fk_figure(*samples, sample_rate=args.sample_rate,
                              max_frequency=args.max_frequency, dynamic_range_db=args.dynamic_range_db)
    stem = f"{args.split}_{args.index:04d}_fk"
    try:
        output.mkdir(parents=True, exist_ok=False)
        fig.savefig(output / f"{stem}.png", dpi=320)
        fig.savefig(output / f"{stem}.pdf")
    finally:
        plt.close(fig)
    metadata.update({"split": args.split, "sample_index": args.index,
                     "sources": [{"path": str(p), "dtype": str(a.dtype),
                                  "selected_sample_sha256": hashlib.sha256(s.tobytes()).hexdigest()}
                                 for p, a, s in zip(paths, arrays, samples)],
                     "figures": [f"{stem}.png", f"{stem}.pdf"]})
    (output / "plot_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Rendered {args.split}[{args.index}]: {output / (stem + '.png')}")


if __name__ == "__main__":
    main()
