"""Preview the six DAS example NPZ files using the dev DAS figure style."""
# Rendering reused from dev f659525; only preview panel wording is adjusted.

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter
import numpy as np

def symmetric_limit(arrays, percentile, manual=None, scale=1.0):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("--vmax-scale 必须是有限正数。")
    if manual is not None:
        if not np.isfinite(manual) or manual <= 0:
            raise ValueError("手动色阶上限必须是有限正数。")
        return float(manual)
    amplitudes = np.concatenate([np.abs(a).ravel() for a in arrays])
    limit = float(np.percentile(amplitudes, percentile))
    # 稀疏波场的分位数可能为零；全零组也需要合法且对称的显示范围。
    limit = (limit if limit > 0 else float(amplitudes.max())) * scale
    if not np.isfinite(limit):
        raise ValueError("色阶上限溢出，请减小 --vmax-scale。")
    return limit or 1.0


def comparison_figure(noisy, clean, prediction, *, title=None, sample_rate=None,
                      time_samples=None, vmax=None, noise_vmax=None, error_vmax=None,
                      percentile=99.5, vmax_scale=1.0, footer=""):
    """[channel,time]；prediction=None 时只预览真实配对数据，不伪造预测。"""
    arrays = (noisy, clean) if prediction is None else (noisy, clean, prediction)
    if clean.ndim != 2 or any(a.shape != clean.shape for a in arrays):
        raise ValueError("三组波场必须具有相同的 [channel, time] 形状。")
    if min(clean.shape) < 2 or not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("波场尺寸至少为 2×2，且不能包含 NaN/Inf。")
    if sample_rate is not None and (not np.isfinite(sample_rate) or sample_rate <= 0):
        raise ValueError("--sample-rate 必须是有限正数（Hz）。")
    if not np.isfinite(percentile) or not 0 < percentile <= 100:
        raise ValueError("--percentile 必须在 (0,100] 内。")
    start, stop = time_samples if time_samples is not None else (0, clean.shape[1])
    if not 0 <= start < stop <= clean.shape[1] or stop - start < 2:
        raise ValueError("时间窗口必须是有效的 [START, STOP) 采样点范围，至少包含两点。")
    cropped = tuple(a[:, start:stop].astype(np.float64) for a in arrays)
    noisy, clean = cropped[:2]
    true_noise = noisy - clean
    limits = {"main": symmetric_limit(cropped, percentile, vmax, vmax_scale)}
    if prediction is None:
        limits["noise"] = symmetric_limit((true_noise,), percentile, noise_vmax, vmax_scale)
        panels = ((clean, "(a) Synthetic clean signal", "main"),
                  (noisy, "(b) Noisy observation", "main"),
                  (true_noise, "(c) Background noise: x - y", "noise"))
    else:
        prediction = cropped[2]
        error = np.abs(prediction - clean)
        limits["error"] = symmetric_limit((error,), percentile, error_vmax, vmax_scale)
        panels = ((noisy, "(a) Input", "main"),
                  (prediction, "(b) Model prediction", "main"),
                  (clean, "(c) Ground truth", "main"),
                  (error, "(d) Error: |prediction - truth|", "error"))
    dt = 1.0 / sample_rate if sample_rate is not None else 1.0
    extent = (-0.5, clean.shape[0] - 0.5, (stop - 0.5) * dt, (start - 0.5) * dt)
    fig = plt.figure(figsize=(18 if prediction is not None else 16, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, len(panels), height_ratios=[1, 0.055],
                           hspace=0.08, wspace=0.05)
    first_ax, images = None, {}
    norms = {group: (Normalize(vmin=0.0, vmax=limit) if group == "error"
                     else TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit))
             for group, limit in limits.items()}
    for index, (array, label, group) in enumerate(panels):
        ax = fig.add_subplot(grid[0, index], sharex=first_ax, sharey=first_ax)
        if first_ax is None:
            first_ax = ax
        images[group] = ax.imshow(array.T, cmap="magma" if group == "error" else "RdBu_r", norm=norms[group],
                                 origin="upper", extent=extent, aspect="auto",
                                 interpolation="nearest", interpolation_stage="data")
        ax.set_title(label, fontsize=13, pad=9)
        ax.tick_params(labelsize=10, labelleft=(index == 0))
        if index == 0:
            ax.set_ylabel("Time (s)" if sample_rate is not None else "Time sample", fontsize=11)
        ax.set_xlabel("Relative channel", fontsize=11)
    colorbar_slots = ({"main": grid[1, :3], "error": grid[1, 3]} if prediction is not None
                      else {"main": grid[1, :2], "noise": grid[1, 2]})
    for group, slot in colorbar_slots.items():
        label = "Absolute error (independent scale)" if group == "error" else f"{group.capitalize()} amplitude (shared scale)"
        if group == "noise" and prediction is None:
            label = "Noise amplitude (separate scale)"
        bar = fig.colorbar(images[group], cax=fig.add_subplot(slot), orientation="horizontal",
                           ticks=([0, limits[group] / 2, limits[group]] if group == "error"
                                  else [-limits[group], 0, limits[group]]),
                           format=FormatStrFormatter("%.3g"))
        bar.set_label(label, fontsize=10)
        bar.ax.tick_params(labelsize=9)
    # title/footer 保留以兼容旧调用；图中仅显示面板标题、坐标轴和色条说明。
    return fig, limits


def waveform_figure(noisy, clean, *, sample_rate, time_samples=None):
    """Overlay the center channel without filtering, clipping or rescaling."""
    if (clean.ndim != 2 or noisy.shape != clean.shape or min(clean.shape) < 2
            or not np.isfinite(noisy).all() or not np.isfinite(clean).all()):
        raise ValueError("Expected finite, matching [channel, time] arrays.")
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Sampling rate must be finite and positive.")
    start, stop = time_samples if time_samples is not None else (0, clean.shape[1])
    if not 0 <= start < stop <= clean.shape[1] or stop - start < 2:
        raise ValueError("Invalid time sample window.")
    channel = clean.shape[0] // 2
    x = noisy[channel, start:stop].astype(np.float64)
    y = clean[channel, start:stop].astype(np.float64)
    time = np.arange(start, stop) / sample_rate
    fig, ax = plt.subplots(figsize=(16, 3.6), layout="constrained")
    ax.plot(time, x - y, color="0.65", lw=0.65, ls=":", alpha=0.7,
            label=f"Residual x - y (ch {channel})", zorder=1)
    ax.plot(time, x, color="#4995ce", lw=0.65, alpha=0.8,
            label=f"Noisy input x (ch {channel})", zorder=2)
    ax.plot(time, y, color="#ed4848", lw=0.8,
            label=f"Synthetic target y (ch {channel})", zorder=3)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([handles[i] for i in (1, 2, 0)], [labels[i] for i in (1, 2, 0)],
              loc="upper right", fontsize=9)
    ax.set_title(f"Waveform cross-section at center channel {channel} "
                 "(physical channel spacing unknown)", fontsize=11)
    ax.set_xlabel(f"Time (s) [sampling interval dt = {1000 / sample_rate:g} ms]")
    ax.set_ylabel("Amplitude (original mixing scale)")
    ax.set_xlim(time[0], time[-1])
    limit = max(float(np.abs(a).max()) for a in (x, y, x - y)) * 1.08 or 1.0
    ax.set_ylim(-limit, limit)
    ax.grid(ls=":", lw=0.5, alpha=0.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] /
                        "DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/examples")
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory.")
    parser.add_argument("--time-seconds", type=float, nargs=2, metavar=("START", "STOP"),
                        help="Display [START, STOP) seconds, keeping every channel.")
    parser.add_argument("--waveform", action="store_true",
                        help="Plot the center-channel waveform instead of 128-channel heatmaps.")
    args = parser.parse_args()
    examples, output = args.examples_dir.resolve(), args.output_dir.resolve()
    if output.is_relative_to(examples):
        raise ValueError("Output must be outside the source examples directory.")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    paths = sorted(examples.glob("sample_*_arrays.npz"))
    if not paths:
        raise ValueError(f"No sample NPZ files in {examples}")
    records = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            noisy, clean, noise = (data[key] for key in ("x", "y", "n"))
            fs = float(data["fs_hz"].item())
            info = json.loads(str(data["metadata_json"].item()))
        if noise.shape != noisy.shape or not np.isfinite(noise).all():
            raise ValueError(f"Invalid noise array in {path}")
        if not np.allclose(noisy, clean + noise, rtol=1e-6, atol=1e-6):
            raise ValueError(f"x does not match y + n in {path}")
        window = None
        if args.time_seconds is not None:
            start, stop = args.time_seconds
            if not (np.isfinite([start, stop, fs]).all() and fs > 0
                    and 0 <= start < stop <= clean.shape[1] / fs):
                raise ValueError("Invalid time range or sampling rate.")
            window = [round(start * fs), round(stop * fs)]
        if args.waveform:
            fig = waveform_figure(noisy, clean, sample_rate=fs, time_samples=window)
            limits = None
        else:
            fig, limits = comparison_figure(noisy, clean, None, sample_rate=fs,
                                            time_samples=window)
        title = (f"Sample {int(info['sample_id']):02d} | "
                 f"Target SNR {float(info['target_snr_db']):+g} dB | {info['phase_mode']}")
        if window is not None:
            title += f" | {window[0] / fs:g}-{window[1] / fs:g} s"
            if not args.waveform:
                title += f" | {noisy.shape[0]} channels"
        fig.suptitle(title, fontsize=14)
        stem = path.stem.removesuffix("_arrays")
        try:
            if not records:
                output.mkdir(parents=True, exist_ok=False)
            fig.savefig(output / f"{stem}.png", dpi=320)
            fig.savefig(output / f"{stem}.pdf")
        finally:
            plt.close(fig)
        records.append({"source": str(path), "file": f"{stem}.png", "title": title,
                        "fs_hz": fs, "shape": list(noisy.shape), "group_vmax": limits,
                        "channel_index": noisy.shape[0] // 2 if args.waveform else None,
                        "time_samples": window or [0, clean.shape[1]],
                        "display_shape": [1 if args.waveform else noisy.shape[0], window[1] - window[0]
                                          if window is not None else clean.shape[1]]})
        print(f"Rendered {stem}: {title}", flush=True)
    (output / "plot_metadata.json").write_text(json.dumps({
        "rendering_source": "dev f659525:261023_Leizheng_resshift/visualize_das.py",
        "plot_type": "center_channel_waveform" if args.waveform else "128_channel_heatmaps",
        "colormap": None if args.waveform else "RdBu_r",
        "normalization": None if args.waveform else "TwoSlopeNorm",
        "percentile": None if args.waveform else 99.5,
        "vmax_scale": None if args.waveform else 1.0,
        "interpolation": None if args.waveform else "nearest", "dpi": 320,
        "time_seconds": args.time_seconds,
        "data_scale": "original example mixing scale; no renormalization",
        "noise_definition": "x - y", "samples": records,
    }, indent=2, allow_nan=False), encoding="utf-8")
    cards = "".join(f'<h2>{r["title"]}</h2><a href="{r["file"]}"><img src="{r["file"]}" style="width:100%"></a>' for r in records)
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>DAS examples</title>'
        '<body style="max-width:1400px;margin:24px auto;font-family:system-ui">'
        '<h1>DAS dataset examples</h1>' + cards + '</body>', encoding="utf-8")


if __name__ == "__main__":
    main()
