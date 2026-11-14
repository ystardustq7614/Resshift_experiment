"""Locate population-wide recovery loss using saved predictions and fixed windows."""

import csv
import json
from pathlib import Path
import sys

import matplotlib.patheffects as path_effects
import numpy as np

from plot_noise_sweep_triptychs import ALPHAS, load_region, plt


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT.parent / "261023_Yuqing_Resshift_weak_signal/outputs/noise_amplitude_sweep_all36_20261113"
OUTPUT = ROOT / "docs/report_materials_20261114/recovery_locations_20261115"
FIELDS = ("zero_lag_cc_mean_trace", "projection_gain", "relative_l2")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(values, clean):
    result = {}
    for col, field in enumerate(FIELDS):
        x = values[:, col]
        result[field + "_median"] = float(np.median(x))
        result[field + "_mean"] = float(x.mean())
        result[field + "_q25"] = float(np.quantile(x, .25))
        result[field + "_q75"] = float(np.quantile(x, .75))
    result["cc_lower_than_clean_count"] = int(np.sum(values[:, 0] < clean[:, 0]))
    result["gain_lower_than_clean_count"] = int(np.sum(values[:, 1] < clean[:, 1]))
    result["l2_higher_than_clean_count"] = int(np.sum(values[:, 2] > clean[:, 2]))
    result["cc_lower_and_l2_higher_count"] = int(np.sum((values[:, 0] < clean[:, 0]) & (values[:, 2] > clean[:, 2])))
    result["relative_l2_ge1_count"] = int(np.sum(values[:, 2] >= 1))
    return result


def time_profile_plot(values, rms, output):
    with plt.rc_context({"font.family": "SimHei", "font.size": 11, "axes.titlesize": 14,
                         "axes.titleweight": "bold", "axes.labelweight": "bold",
                         "axes.unicode_minus": False, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 2, figsize=(15, 8), layout="constrained")
        times = (np.arange(8) + .5) * 1.28
        axes[0, 0].plot(times, np.median(rms, axis=0), "-o", color="#303030")
        axes[0, 0].fill_between(times, np.quantile(rms, .25, axis=0), np.quantile(rms, .75, axis=0), color="gray", alpha=.2)
        axes[0, 0].set(ylabel="相对 RMS", title="信号强度")
        colors = plt.cm.viridis(np.linspace(.05, .9, 6))
        for col, ax, title, ylabel in zip(range(3), (axes[0, 1], axes[1, 0], axes[1, 1]),
                                          ("波形相关", "投影增益", "相对误差"), ("CC", "增益", "相对 L2")):
            for a, alpha in enumerate(ALPHAS):
                ax.plot(times, np.median(values[a, :, :, col], axis=0), "-o", color=colors[a], label=f"α={alpha:g}")
            ax.set(ylabel=ylabel, title=title)
            if col == 2:
                ax.axhline(1, color="#c34f44", linestyle=":", label="零输出基准")
            ax.legend(fontsize=9, ncol=2)
        for ax in axes.flat:
            ax.set(xlabel="时间 / s", xticks=times,
                   xticklabels=[f"{i*1.28:.2f}-{(i+1)*1.28:.2f}" for i in range(8)])
            ax.tick_params(axis="x", rotation=35)
            ax.grid(alpha=.18)
            # SimHei has no bold face; a thin stroke supplies the requested weight.
            for label in (ax.title, ax.xaxis.label, ax.yaxis.label):
                label.set_path_effects([path_effects.withStroke(linewidth=.35, foreground="black")])
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"global_time_profile.{suffix}", dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def noise_level_plot(time_values, old, output):
    scopes = (("full", "全场 0至10.24 s", "#2878a8"),
              ("tail", "原尾段 6至10.24 s", "#35a076"),
              ("last", "末段 8.96至10.24 s", "#dd6b20"))
    records = []
    with plt.rc_context({"font.family": "SimHei", "font.size": 11, "axes.titlesize": 14,
                         "axes.titleweight": "bold", "axes.labelweight": "bold",
                         "axes.unicode_minus": False, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 2, figsize=(15, 8), layout="constrained")
        for region, label, color in scopes:
            values = (time_values[:, :, -1, :] if region == "last" else
                      np.array([[[float(old[(a, region, i)][k]) for k in FIELDS]
                                 for i in range(36)] for a in ALPHAS]))
            assert values.shape == (6, 36, 3) and np.isfinite(values).all()
            medians = np.median(values, axis=1)
            counts = np.sum(values[:, :, 2] >= 1, axis=1)
            for k, ax in enumerate(axes.flat):
                y = medians[:, k] if k < 3 else counts
                line, = ax.plot(ALPHAS, y, "-o", color=color, label=label, linewidth=2)
                np.testing.assert_array_equal(line.get_xdata(), ALPHAS)
                np.testing.assert_array_equal(line.get_ydata(), y)
            for a, alpha in enumerate(ALPHAS):
                records.append({"alpha": alpha, "region": region, "sample_count": 36,
                                **{k + "_median": float(medians[a, j]) for j, k in enumerate(FIELDS)},
                                "relative_l2_ge1_count": int(counts[a])})
                if region == "last":
                    axes[1, 1].annotate(f"{counts[a]}/36", (alpha, counts[a]),
                                        xytext=(0, 9), textcoords="offset points", ha="center")
        for ax, label in zip(axes.flat, ("波形一致性 CC", "投影增益", "相对 L2", "达到相对 L2≥1的样本数")):
            ax.set(xlabel="噪声幅值倍数 α", ylabel=label, xticks=ALPHAS)
            ax.grid(alpha=.18)
            ax.legend(fontsize=9, loc="best")
            for item in (ax.xaxis.label, ax.yaxis.label):
                item.set_path_effects([path_effects.withStroke(linewidth=.35, foreground="black")])
        axes[1, 0].axhline(1, color="#b34343", linestyle=":")
        axes[1, 1].axhline(18, color="#777777", linestyle=":")
        axes[1, 1].set(ylim=(-1, 38), yticks=[0, 9, 18, 27, 36])
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"noise_level_recovery.{suffix}", dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    assert [r["relative_l2_ge1_count"] for r in records if r["region"] == "full"] == [0] * 6
    assert [r["relative_l2_ge1_count"] for r in records if r["region"] == "last"] == [2, 4, 7, 15, 21, 23]
    return records


def spatial_plot(block_values, output):
    medians = np.median(block_values[-1], axis=0)
    fig, axes = plt.subplots(1, 3, figsize=(16, 7), layout="constrained")
    for k, (ax, label) in enumerate(zip(axes, ("Waveform CC", "Projection gain", "Relative L2 error"))):
        upper = max(1., float(medians[:, :, k].max()))
        im = ax.imshow(medians[:, :, k], aspect="auto", origin="upper", interpolation="nearest",
                       cmap="viridis", vmin=min(0., float(medians[:, :, k].min())), vmax=upper)
        ax.set(xticks=range(8), xticklabels=[f"{i*1.28:.2f}-{(i+1)*1.28:.2f}" for i in range(8)],
               yticks=range(16), yticklabels=[f"{i*8}-{i*8+7}" for i in range(16)],
               xlabel="Time (s)", ylabel="Channel block (inclusive, zero-based)", title=f"alpha=1; median {label}")
        ax.tick_params(axis="x", rotation=45)
        fig.colorbar(im, ax=ax, label=label)
        np.testing.assert_array_equal(im.get_array(), medians[:, :, k])
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"channel_time_medians.{suffix}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    sys.path.insert(0, str(RESULTS.parents[1]))
    from analyze_control_results import digest, signal_metrics

    truth_test = np.array([[1., -2., 3., 1.], [-1., 2., -3., -1.]])
    check = signal_metrics(truth_test * .5, truth_test)
    np.testing.assert_allclose([check[k] for k in FIELDS], [1, .5, .5])
    dummy = np.array([[.9, .8, .5], [.8, .7, 1.2]])
    assert summarize(dummy, dummy)["relative_l2_ge1_count"] == 1
    assert summarize(dummy, dummy)["cc_lower_and_l2_higher_count"] == 0

    time_values = {width: np.empty((6, 36, 4096 // width, 3)) for width in (256, 512)}
    time_rms = {width: np.empty((36, 4096 // width)) for width in (256, 512)}
    block_values = np.empty((6, 36, 16, 8, 3))
    block_rms = np.empty((36, 16, 8))
    reference = RESULTS / "analysis_20261113/per_sample.csv"
    with reference.open(encoding="utf-8-sig", newline="") as stream:
        old = {(float(r["alpha"]), r["region"], int(r["sample_index"])): r
               for r in csv.DictReader(stream) if r["stage"] == "output"}
    sources = None
    for sample in range(36):
        truth, predictions, selected_sources = load_region(RESULTS, sample, (0, 128), (0, 4096))
        sources = selected_sources
        full_rms = np.sqrt(np.mean(truth ** 2))
        for width in (256, 512):
            for t in range(4096 // width):
                y = truth[:, t * width:(t + 1) * width]
                time_rms[width][sample, t] = np.sqrt(np.mean(y ** 2)) / full_rms
                for a, prediction in enumerate(predictions):
                    p = prediction[:, t * width:(t + 1) * width]
                    metrics = signal_metrics(p, y)
                    time_values[width][a, sample, t] = [metrics[k] for k in FIELDS]
                    if width == 512:
                        for c in range(16):
                            yc, pc = y[c * 8:(c + 1) * 8], p[c * 8:(c + 1) * 8]
                            metrics = signal_metrics(pc, yc)
                            block_values[a, sample, c, t] = [metrics[k] for k in FIELDS]
                            block_rms[sample, c, t] = np.sqrt(np.mean(yc ** 2)) / full_rms
        for a, prediction in enumerate(predictions):
            for region, start in (("full", 0), ("tail", 2400)):
                metrics = signal_metrics(prediction[:, start:], truth[:, start:])
                np.testing.assert_allclose([metrics[k] for k in FIELDS],
                                           [float(old[(ALPHAS[a], region, sample)][k]) for k in FIELDS], rtol=1e-12)
    assert all(np.isfinite(v).all() for v in (*time_values.values(), *time_rms.values(), block_values, block_rms))
    assert np.all(time_rms[512] > 0)
    weights = block_rms ** 2
    np.testing.assert_allclose(block_values[:, :, :, :, 0].mean(axis=2), time_values[512][:, :, :, 0], rtol=1e-12)
    for k in (1, 2):
        values = block_values[:, :, :, :, k] ** (2 if k == 2 else 1)
        pooled = (values * weights[None]).sum(axis=2) / weights.sum(axis=1)[None]
        expected = time_values[512][:, :, :, k] ** (2 if k == 2 else 1)
        np.testing.assert_allclose(pooled, expected, rtol=1e-12, atol=1e-12)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    summary = []
    per_sample = []
    for width, values in time_values.items():
        for a, alpha in enumerate(ALPHAS):
            for t in range(4096 // width):
                row = {"alpha": alpha, "window_samples": width, "time_start": t * width / 400,
                       "time_stop": (t + 1) * width / 400, "sample_count": 36,
                       "truth_rms_over_full_median": float(np.median(time_rms[width][:, t])),
                       **summarize(values[a, :, t], values[0, :, t])}
                summary.append(row)
                for sample in range(36):
                    per_sample.append({"alpha": alpha, "window_samples": width, "sample_index": sample,
                                       "time_start": row["time_start"], "time_stop": row["time_stop"],
                                       "truth_rms_over_full": float(time_rms[width][sample, t]),
                                       **{key: float(values[a, sample, t, k]) for k, key in enumerate(FIELDS)}})
    block_summary = []
    for a, alpha in enumerate(ALPHAS):
        for c in range(16):
            for t in range(8):
                block_summary.append({"alpha": alpha, "channel_start": c * 8, "channel_stop": (c + 1) * 8,
                                      "time_start": t * 1.28, "time_stop": (t + 1) * 1.28, "sample_count": 36,
                                      **summarize(block_values[a, :, c, t], block_values[0, :, c, t])})
    write_csv(OUTPUT / "time_summary.csv", summary)
    write_csv(OUTPUT / "time_per_sample.csv", per_sample)
    write_csv(OUTPUT / "channel_time_summary.csv", block_summary)
    np.savez_compressed(OUTPUT / "window_metrics.npz", **{f"time_{w}": v for w, v in time_values.items()},
                        block_values=block_values, block_truth_rms_over_full=block_rms)

    plt.rcParams.update({"font.size": 11})
    time_profile_plot(time_values[512], time_rms[512], OUTPUT)
    noise_rows = noise_level_plot(time_values[512], old, OUTPUT)
    write_csv(OUTPUT / "noise_level_recovery_summary.csv", noise_rows)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    for col, (ax, title) in enumerate(zip(axes, ("Waveform CC", "Projection gain", "Relative L2 error"))):
        clean, noisy = time_values[512][0, :, -1, col], time_values[512][-1, :, -1, col]
        for c, n in zip(clean, noisy):
            ax.plot([0, 1], [c, n], color="#9dabb7", alpha=.45, linewidth=.8)
        ax.scatter(np.zeros(36), clean, color="#2878a8", alpha=.65, s=20)
        ax.scatter(np.ones(36), noisy, color="#dd6b20", alpha=.65, s=20)
        ax.plot([0, 1], [np.median(clean), np.median(noisy)], "-s", color="black", linewidth=2, label="Median")
        ax.set(xticks=[0, 1], xticklabels=["Clean input", "Original noise"], ylabel=title, xlim=(-.2, 1.2))
        if col == 2:
            ax.axhline(1, color="#c34f44", linestyle=":")
        ax.grid(alpha=.18)
        ax.legend(fontsize=9)
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT / f"last_window_all36.{suffix}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    spatial_plot(block_values, OUTPUT)
    last = [r for r in summary if r["window_samples"] == 512 and r["time_start"] == 8.96]
    spatial_last = [r for r in block_summary if r["alpha"] == 1 and r["time_start"] == 8.96]
    report = {"scope": "36 existing test samples; no inference; full 128 channels and fixed channel blocks",
              "time_windows": [256, 512], "channel_block_size": 8,
              "statistics": "one metric per sample/window, followed by sample medians/means; CC is mean trace cosine",
              "last_1p28s": last, "last_channel_blocks_at_alpha1": spatial_last,
              "last_1p28s_new_crossings_at_alpha1": int(np.sum((time_values[512][0, :, -1, 2] < 1) & (time_values[512][-1, :, -1, 2] >= 1))),
              "last_1p28s_all_three_worse_than_clean_count": int(np.sum(
                  (time_values[512][-1, :, -1, 0] < time_values[512][0, :, -1, 0]) &
                  (time_values[512][-1, :, -1, 1] < time_values[512][0, :, -1, 1]) &
                  (time_values[512][-1, :, -1, 2] > time_values[512][0, :, -1, 2]))),
              "window_selection": "Complete tiling at 512 samples, sensitivity at 256; reported times are observed intervals.",
              "checks": {"scaling_self_check": "passed", "summary_self_check": "passed",
                         "all36_six_levels_match_existing_full_tail_metrics": "passed", "all_windows_finite": "passed",
                         "channel_block_reaggregation_cc_gain_l2": "passed", "spatial_plot_arrays_match_medians": "passed"},
              "source_sha256": {str(p.resolve()): digest(p) for p in (Path(__file__), RESULTS / "run.json", reference)},
              "inference_sources": sources}
    (OUTPUT / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "last_1p28s": last,
                      "late_channel_block_cc_median_range": [min(r["zero_lag_cc_mean_trace_median"] for r in spatial_last), max(r["zero_lag_cc_mean_trace_median"] for r in spatial_last)],
                      "late_channel_block_l2_ge1_count_range": [min(r["relative_l2_ge1_count"] for r in spatial_last), max(r["relative_l2_ge1_count"] for r in spatial_last)]}, indent=2))


if __name__ == "__main__":
    main()
