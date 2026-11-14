"""Prepare the report's seven figures from saved inference; never run the model."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from plot_noise_sweep_triptychs import (
    ALPHAS, COLORMAP, SAMPLE_RATE, TwoSlopeNorm, load_region, plt, symmetric_limit,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT.parent / "261023_Yuqing_Resshift_weak_signal/outputs/noise_amplitude_sweep_all36_20261113"
SELECTED_ROWS = (0, 3, 4, 5)


def wavefield_figure(truth, predictions, time_samples):
    if (truth.ndim != 2 or len(predictions) != 6
            or truth.shape[1] != time_samples[1] - time_samples[0]
            or any(p.shape != truth.shape for p in predictions)
            or not all(np.isfinite(a).all() for a in (truth, *predictions))):
        raise ValueError("Expected one finite truth and six matching predictions.")
    errors = [p - truth for p in predictions]
    limits = {"amplitude": symmetric_limit((truth, *predictions), 99.5),
              "error": symmetric_limit(errors, 99.5)}
    norms = {key: TwoSlopeNorm(vmin=-v, vcenter=0, vmax=v) for key, v in limits.items()}
    start, stop = time_samples
    extent = (-.5, truth.shape[0] - .5, (stop - .5) / SAMPLE_RATE, (start - .5) / SAMPLE_RATE)
    fig = plt.figure(figsize=(16, 8.5), layout="constrained")
    grid = fig.add_gridspec(5, 3, height_ratios=[1, 1, 1, 1, .10])
    images = {}
    for row, index in enumerate(SELECTED_ROWS):
        for col, data in enumerate((predictions[index], truth, errors[index])):
            ax = fig.add_subplot(grid[row, col])
            group = "error" if col == 2 else "amplitude"
            images[group] = ax.imshow(data.T, origin="upper", extent=extent, aspect="auto",
                                      cmap="RdBu_r" if col == 2 else COLORMAP,
                                      norm=norms[group], interpolation="nearest")
            if row == 0:
                ax.set_title(("Prediction", "Ground truth", "Signed error: prediction - truth")[col], fontsize=13)
            ax.set_xticks(np.unique(np.linspace(0, truth.shape[0] - 1, 5, dtype=int)))
            ax.set_yticks(np.linspace(start / SAMPLE_RATE, stop / SAMPLE_RATE, 3, endpoint=False))
            ax.tick_params(labelleft=col == 0, labelbottom=row == 3, labelsize=10)
            if col == 0:
                ax.set_ylabel("Time (s)")
                ax.text(-.24, .5, f"α = {ALPHAS[index]:g}", transform=ax.transAxes,
                        va="center", ha="right", fontsize=13)
            if row == 3:
                ax.set_xlabel("DAS channel (zero-based)")
    for key, slot in (("amplitude", grid[4, :2]), ("error", grid[4, 2])):
        bar = fig.colorbar(images[key], cax=fig.add_subplot(slot), orientation="horizontal",
                           ticks=[-limits[key], 0, limits[key]])
        bar.set_label("Stored amplitude" if key == "amplitude" else "Signed error (independent scale)")
        bar.ax.tick_params(labelsize=10)
    clipping = {
        "truth": int(np.count_nonzero(np.abs(truth) > limits["amplitude"])),
        "prediction": [int(np.count_nonzero(np.abs(p) > limits["amplitude"])) for p in predictions],
        "error": [int(np.count_nonzero(np.abs(e) > limits["error"])) for e in errors],
    }
    return fig, {"limits": limits, "outside_color_limits": clipping}


def save_figure(fig, output, stem):
    try:
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"{stem}.{suffix}", dpi=240, facecolor="white", bbox_inches="tight")
    finally:
        plt.close(fig)


def self_check(signal_metrics):
    truth = np.arange(24, dtype=float).reshape(3, 8) / 10 - 1
    predictions = [truth + a for a in ALPHAS]
    before = truth.copy()
    fig, _ = wavefield_figure(truth, predictions, (800, 808))
    try:
        images = [ax.images[0] for ax in fig.axes if ax.images]
        assert len(images) == 12
        for row, index in enumerate(SELECTED_ROWS):
            for col, expected in enumerate((predictions[index], truth, predictions[index] - truth)):
                np.testing.assert_array_equal(images[row * 3 + col].get_array(), expected.T)
                assert images[row * 3 + col].norm is images[2 if col == 2 else 0].norm
        np.testing.assert_array_equal(truth, before)
    finally:
        plt.close(fig)
    metrics = signal_metrics(.5 * truth, truth)
    np.testing.assert_allclose([metrics["zero_lag_cc_mean_trace"], metrics["projection_gain"],
                               metrics["relative_l2"]], [1, .5, .5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "docs/report_materials_20261114/figures_recovery_20261115")
    args = parser.parse_args()
    results, output = args.results_dir.resolve(), args.output_dir.resolve()
    sys.path.insert(0, str(results.parents[1]))
    from analyze_control_results import digest, signal_metrics

    self_check(signal_metrics)
    analysis = results / "analysis_20261113"
    with (analysis / "per_sample.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["stage"] == "output"]
    lookup = {(float(r["alpha"]), r["region"], int(r["sample_index"])): r for r in rows}
    assert len(rows) == 432 and len(lookup) == 432
    fields = ("zero_lag_cc_mean_trace", "projection_gain", "relative_l2")
    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11})
    manifest = {"run": str(results / "run.json"), "selected_alphas": [ALPHAS[i] for i in SELECTED_ROWS],
                "all_alphas": ALPHAS, "normalization": "stored amplitudes; no filtering or rescaling",
                "field_scale": "P99.5 across truth once and all six predictions; errors separately",
                "region_metrics_checks": [], "figures": {}, "sources": {}}
    field_data = {}
    for sample, window, stem in ((6, (2400, 4096), "01_sample6_tail_wavefields"),
                                  (5, (800, 1200), "05_test5_good_recovery_wavefields")):
        truth, predictions, sources = load_region(results, sample, (0, 128), window)
        field_data[sample] = truth, predictions
        if sample == 6:
            expected = [lookup[(a, "tail", 6)] for a in ALPHAS]
        else:
            with (ROOT / "docs/report_materials_20261114/figure_region_metrics.csv").open(
                    encoding="utf-8-sig", newline="") as stream:
                expected = list(csv.DictReader(stream))
            assert [float(r["alpha"]) for r in expected] == list(ALPHAS)
        for prediction, row in zip(predictions, expected):
            actual = signal_metrics(prediction, truth)
            np.testing.assert_allclose([actual[k] for k in fields], [float(row[k]) for k in fields], rtol=1e-12)
        fig, details = wavefield_figure(truth, predictions, window)
        save_figure(fig, output, stem)
        manifest["figures"][stem] = {"sample": sample, "channels": [0, 128], "time_samples": window, **details}
        manifest["sources"][str(sample)] = sources
        manifest["region_metrics_checks"].append({"sample": sample, "levels_checked": 6, "status": "passed"})

    truth, predictions = field_data[6]
    trace_metrics = []
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True, sharey=True, layout="constrained")
    time = np.arange(2400, 4096) / SAMPLE_RATE
    limit = max(float(np.max(np.abs(a[64]))) for a in (truth, *predictions)) * 1.08
    for ax, alpha, prediction in zip(axes.flat, ALPHAS, predictions):
        metrics = signal_metrics(prediction[64:65], truth[64:65])
        trace_metrics.append({"alpha": alpha, "sample_index": 6, "channel_index": 64,
                              "time_start": 6, "time_stop": 10.24, **metrics})
        ax.plot(time, truth[64], color="#202020", linewidth=1.25, label="Ground truth")
        ax.plot(time, prediction[64], color="#dd6b20", linewidth=1, label="Prediction")
        ax.set(title=f"α = {alpha:g}; trace CC = {metrics['zero_lag_cc_mean_trace']:.3f}; trace L2 = {metrics['relative_l2']:.3f}",
               ylim=(-limit, limit), xlim=(6, 10.24), xlabel="Time (s)")
        ax.grid(alpha=.18)
        ax.legend(fontsize=9, loc="upper right")
    for ax in axes[:, 0]:
        ax.set_ylabel("Stored amplitude")
    save_figure(fig, output, "02_sample6_ch64_waveforms")
    with (output / "sample6_ch64_metrics.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trace_metrics[0]))
        writer.writeheader()
        writer.writerows(trace_metrics)
    manifest["figures"]["02_sample6_ch64_waveforms"] = {"sample": 6, "channel_index": 64,
        "time_samples": [2400, 4096], "shared_y_limits": [-limit, limit], "metric_scope": "single trace only"}

    for source, target in (("core_trends.png", "03_all36_recovery_trends.png"),
                           ("sample_error_heatmap.png", "04_all36_error_heatmap.png")):
        shutil.copyfile(analysis / source, output / target)
        assert digest(analysis / source) == digest(output / target)
        manifest["figures"][target[:-4]] = {"copied_from": str(analysis / source), "sha256": digest(output / target)}

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    clean_stats = {}
    for ax, key, label in zip(axes, fields, ("Waveform CC", "Projection gain", "Relative L2 error")):
        values = [np.array([float(lookup[(0, region, i)][key]) for i in range(36)]) for region in ("full", "tail")]
        means, sds = [float(v.mean()) for v in values], [float(v.std(ddof=1)) for v in values]
        clean_stats[key] = {"mean": means, "sample_sd": sds}
        ax.errorbar([0, 1], means, yerr=sds, fmt="o", color="#2878a8", capsize=7, markersize=8)
        ax.axhline(0 if key == "relative_l2" else 1, color="#666666", linestyle=":", linewidth=1, label="Ideal")
        for x, mean in enumerate(means):
            ax.annotate(f"{mean:.4f}", (x, mean), xytext=(12, 0), textcoords="offset points", va="center")
        ax.set(xticks=[0, 1], xticklabels=["Full record", "Tail (6-10.24 s)"], xlim=(-.5, 1.65), ylabel=label)
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=9)
    save_figure(fig, output, "06_clean_input_distortion")
    manifest["figures"]["06_clean_input_distortion"] = {"alpha": 0, "n": 36, "statistics": clean_stats,
        "error_bars": "sample SD, ddof=1; not confidence intervals"}

    fig, ax = plt.subplots(figsize=(14, 5.5), layout="constrained")
    counts = {}
    for offset, region, color, label in ((-.18, "full", "#2878a8", "Full record"),
                                         (.18, "tail", "#dd6b20", "Tail (6-10.24 s)")):
        seq = [sum(float(lookup[(a, region, i)]["error_energy"]) <
                   float(lookup[(a, region, i)]["input_error_energy"]) for i in range(36)) for a in ALPHAS[1:]]
        counts[region] = seq
        bars = ax.bar(np.arange(5) + offset, seq, .34, color=color, label=label)
        ax.bar_label(bars, labels=[f"{n}/36" for n in seq], padding=4, fontsize=11)
    assert counts == {"full": [22, 31, 36, 36, 36], "tail": [30, 36, 36, 36, 36]}
    ax.set(xticks=np.arange(5), xticklabels=[f"{a:g}" for a in ALPHAS[1:]], ylim=(0, 41),
           xlabel="Noise multiplier alpha", ylabel="Samples with lower error than input")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    save_figure(fig, output, "07_recovery_benefit_counts")
    manifest["figures"]["07_recovery_benefit_counts"] = {"n": 36, "counts": counts}
    source_paths = [Path(__file__), results / "run.json", analysis / "per_sample.csv",
                    ROOT / "docs/report_materials_20261114/figure_region_metrics.csv"]
    manifest["source_sha256"] = {str(p.resolve()): digest(p) for p in source_paths}
    manifest["checks"] = {"synthetic_plot_and_metric_self_check": "passed", "all_region_metrics_match_existing_csv": "passed",
                          "copied_figures_byte_identical": "passed", "benefit_counts": "passed"}
    assert len(list(output.glob("*.png"))) == 7 and len(list(output.glob("*.pdf"))) == 5
    (output / "figure_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Prepared 7 PNGs, 5 PDFs and source/metric checks in {output}")


if __name__ == "__main__":
    main()
