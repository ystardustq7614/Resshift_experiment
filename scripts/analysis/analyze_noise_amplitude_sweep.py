"""Evaluate existing sample-0 inference; write tables, figures and a Chinese report."""
import argparse
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.analysis.analyze_control_results import signal_metrics
from scripts.inference.evaluate_das import calculate_ssim, make_gaussian_window
from scripts.preparation.prepare_control_inputs import digest
from scripts.inference.run_noise_amplitude_inference import ALPHAS, SEED
from visualization.scripts.result_paths import saved_path, saved_source_path

ROOT = Path(__file__).resolve().parents[2]
REGIONS = {"full": (0, 128, 0, 4096), "tail_6_10p24s": (0, 128, 2400, 4096),
           "weak_ch64_8_9s": (64, 65, 3200, 3600)}
LABELS = {"full": "全场", "tail_6_10p24s": "尾段 6–10.24 s", "weak_ch64_8_9s": "通道索引64，8–9 s"}


def measure(prediction, truth):
    prediction, truth = (np.asarray(a, dtype=np.float64) for a in (prediction, truth))
    if prediction.shape != truth.shape or truth.ndim != 3 or min(truth.shape) == 0:
        raise ValueError("Expected matching nonempty [sample,channel,time] arrays.")
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError("Metric input contains NaN/Inf.")
    values = signal_metrics(prediction, truth)
    truth_energy = float(np.sum(truth**2))
    error_energy = float(np.sum((prediction - truth)**2))
    values.update(error_energy=error_energy, truth_energy=truth_energy,
                  cc_total_traces=int(np.prod(truth.shape[:-1])),
                  cc_undefined_traces=int(np.prod(truth.shape[:-1])) - values["cc_valid_traces"],
                  peak_valid_traces=int(np.count_nonzero(np.max(np.abs(truth), axis=-1) > 0)),
                  zero_output_nonzero_truth_traces=int(np.count_nonzero(
                      (np.sum(prediction**2, axis=-1) == 0) & (np.sum(truth**2, axis=-1) > 0))),
                  reconstruction_snr_db=("+inf" if error_energy == 0 else
                      float(10 * np.log10(truth_energy / error_energy))) if truth_energy > 0 else None)
    return values


def snr_improvement(input_error, output_error):
    if input_error == 0:
        return None
    return "+inf" if output_error == 0 else float(10 * np.log10(input_error / output_error))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_reports(output, rows, arrays):
    figures = []
    for filename, metrics in (
        ("core_metrics.png", [("zero_lag_cc_mean_trace", "Signed zero-lag CC", 1),
                              ("projection_gain", "Projection gain", 1),
                              ("relative_l2", "Relative L2 error", 0)]),
        ("amplitude_metrics.png", [("mean_peak_amplitude_error_percent", "Peak amplitude error (%)", 0),
                                   ("rms_ratio", "RMS / truth RMS", 1)]),
    ):
        fig, axes = plt.subplots(len(metrics), 3, figsize=(15, 3 * len(metrics)), squeeze=False, layout="constrained")
        for col, region in enumerate(REGIONS):
            for row, (key, label, ideal) in enumerate(metrics):
                ax = axes[row, col]
                for stage, style in (("input", "--o"), ("output", "-o")):
                    selected = [r for r in rows if r["region"] == region and r["stage"] == stage]
                    ax.plot(ALPHAS, [r[key] for r in selected], style, label=stage)
                ax.axhline(ideal, color="0.5", linewidth=.7)
                if key == "relative_l2":
                    ax.axhline(1, color="tab:red", linestyle=":", linewidth=.8)
                ax.set(xlabel="Noise multiplier alpha", ylabel=label, title=region)
                ax.grid(alpha=.2)
                if row == 0:
                    ax.legend()
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)
        figures.append(filename)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), layout="constrained")
    for col, region in enumerate(REGIONS):
        for stage in ("input", "output"):
            selected = [r for r in rows if r["region"] == region and r["stage"] == stage and r["alpha"] > 0]
            axes[0, col].plot([r["alpha"] for r in selected], [r["reconstruction_snr_db"] for r in selected], "-o", label=stage)
        selected = [r for r in rows if r["region"] == region and r["stage"] == "output" and r["alpha"] > 0]
        axes[1, col].plot([r["alpha"] for r in selected], [r["snr_improvement_db"] for r in selected], "-o")
        axes[0, col].set(title=region, ylabel="Reconstruction SNR (dB)")
        axes[0, col].legend()
        axes[1, col].set(xlabel="Noise multiplier alpha", ylabel="SNR improvement (dB)")
        for row in range(2):
            axes[row, col].grid(alpha=.2)
            axes[row, col].axhline(0, color="0.5", linewidth=.7)
    fig.savefig(output / "snr_metrics.png", dpi=180)
    plt.close(fig)
    figures.append("snr_metrics.png")
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex=True, sharey=True, layout="constrained")
    limit = max(float(np.max(np.abs(a[k][0, 64, 3200:3600]))) for a in arrays for k in ("targets", "predictions")) * 1.08
    for ax, alpha, a in zip(axes.flat, ALPHAS, arrays):
        t = np.arange(3200, 3600) / 400
        ax.plot(t, a["targets"][0, 64, 3200:3600], color="black", linewidth=1.2, label="truth")
        ax.plot(t, a["predictions"][0, 64, 3200:3600], color="tab:orange", linewidth=1, label="prediction")
        ax.set(title=f"alpha={alpha}", xlabel="Time (s)", ylabel="Original amplitude", ylim=(-limit, limit))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(output / "weak_waveforms.png", dpi=200)
    plt.close(fig)
    figures.append("weak_waveforms.png")
    fig, axes = plt.subplots(2, 4, figsize=(14, 8), layout="constrained")
    fields = [arrays[0]["targets"][0, :, 2400:4096]] + [a["predictions"][0, :, 2400:4096] for a in arrays]
    limit = max(float(np.max(np.abs(a))) for a in fields)
    for ax, field, title in zip(axes.flat, fields, ["Truth"] + [f"alpha={a}" for a in ALPHAS]):
        im = ax.imshow(field.T, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest",
                       extent=(-.5, 127.5, 4095.5 / 400, 2399.5 / 400))
        ax.set(title=title, xlabel="Channel index", ylabel="Time (s)")
    axes.flat[-1].axis("off")
    fig.colorbar(im, ax=list(axes.flat[:-1]), label="Original amplitude (shared scale; no clipping)", shrink=.75)
    fig.savefig(output / "tail_wavefields.png", dpi=180)
    plt.close(fig)
    figures.append("tail_wavefields.png")
    return figures


def build_report(rows, figures):
    def number(value):
        return "—" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)
    lines = ["# 模型在什么噪声程度上恢复不了真实信号？——sample 0扫描", "", "数据日期：2026-11-13。仅分析原测试集 sample 0；通道编号均为从0开始的数组索引。", "",
             "唯一主线是界定真实信号恢复边界。相对L2≥1仅为数学诊断参照，应用失败阈值与群体达标率尚待用户确定；ΔSNR增长不能定义恢复极限。该单样本报告保留作局部案例，整体证据以全36样本及固定时空窗口分析为准。", "",
             "## 主要发现", "",
             "目标弱信号窗口随噪声增大出现波形失配和与真值一致分量的衰减。α=0 已有恢复失真，因此所有档位同时参照真值与无噪声输出；不把退化全部归因于加噪。", "",
             "α=0.5 时局部峰值误差很小，但波形相关与投影增益已显著下降，表明峰值匹配不能单独证明恢复成功。α=0.75、1 时该窗口相对L2大于1，按平方误差已不优于输出零，但不等于已证明所有可恢复信息消失。", "",
             "尚未设定人为的成功/失败阈值。若按相对L2=1这一明确警戒线加密，可优先补点 (0.5, 0.75)；若关注波形保真开始明显退化，则应关注更早的 (0.125, 0.25)。这两者回答不同问题，不是同一个恢复极限。", "",
             "## 实验设置", "", "输入 S=float32(Y[0:1])，N=float32(X[0:1])-S，Xα=S+float32(α)N；α=0、0.125、0.25、0.5、0.75、1。目标固定为S。保持原始归一化尺度，不滤波、不重新归一化、不裁幅。", "",
             "checkpoint epoch107/step1620；seed=20261027；BF16；完整15步；clip_denoised=False；每档独立重置相同seed。统计使用float64。", "",
             "## 指标与统计口径", "",
             "- CC：逐道有符号零延迟归一化点积，不减均值、不搜索时移，再对有效道等权平均；不称为Pearson相关。保存每道数值、有效/无定义数量以及真值非零但输出为零的道数。", 
             "- 投影增益 g=<P,Y>/||Y||²；RMS比=||P||/||Y||；相对L2 E=||P−Y||/||Y||；这三项在所选区域合并能量计算。RMS比接近1不证明信号保留。",
             "- 峰值误差：每道100×abs(max(abs(P))/max(abs(Y))−1)，再等权平均。真值峰值为0的道不定义，保留有效数量；峰值时刻不要求一致，必须结合波形检查。",
             "- RMSE=sqrt(mean((P−Y)²))；输出/真值RMS另行保存。RMSE=E×truth_RMS。",
             "- 重建SNR=10log10(sum(Y²)/sum((P−Y)²))；输入以Xα代替P。改善量=10log10(sum((Xα−Y)²)/sum((P−Y)²))。使用实际保存输入计算，包含float32舍入。α=0不报改善量；无误差且真值非零的SNR记为+inf，JSON使用字符串。",
             "- 同窗口重建SNR=−20log10(E)，二者不是独立证据。跨噪声档位改善量更高不代表输出更准确。",
             "- SSIM：复用既有二维实现，11×11 Gaussian、sigma=1.5、reflect边界、固定data_range=5.70703125；全场和尾段分别计算，尾段reflect边界在裁剪窗口内定义。单道窗口不计算二维SSIM，记为空。", "",
             "## 六档输出结果", "", "输入对应的全部指标见 summary.csv（stage=input）；下表为输出。cc_invalid表示未定义的相关道数，不能把这些道静默当作恢复成功。", ""]
    for region in REGIONS:
        lines += [f"### {LABELS[region]}", "", "| α | 输入SNR/dB | 输出SNR/dB | 改善/dB | CC | 增益g | 相对L2 | 峰值误差/% | RMS比 | RMSE | SSIM | cc_invalid |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in (r for r in rows if r["region"] == region and r["stage"] == "output"):
            keys = ["alpha", "input_snr_db", "reconstruction_snr_db", "snr_improvement_db", "zero_lag_cc_mean_trace", "projection_gain", "relative_l2", "mean_peak_amplitude_error_percent", "rms_ratio", "rmse", "ssim", "cc_undefined_traces"]
            lines.append("| " + " | ".join(number(r[k]) for k in keys) + " |")
        lines.append("")
    lines += ["## 对照图", "", "核心与振幅指标图中虚线为含噪输入，实线为模型输出；相对L2图的红色点线为E=1警戒线。SNR图按图例区分输入与输出，省略α=0。局部波形图六档共用同一振幅纵轴，尾段波场所有面板共用对称色标且不裁幅。图内使用英文标签便于跨环境显示。", ""]
    for figure in figures:
        lines += [f"![{figure}]({figure})", ""]
    lines += ["## 限制与后续", "", "仅有一个信号—噪声配对、一个采样seed，不报告跨样本置信区间，也不把128道当成128个独立事件。结果只描述当前模型与该固定噪声实现的敏感性。", "",
              "本报告不补跑推理，不增加拾取和初动极性评价，不把混合输入的预测误差称为纯噪声残余。纯噪声多档抑制率尚未计算。需要研究总体鲁棒性时，再增加预先选定的配对与临界区间采样seed。", "",
              "summary.csv 是区域汇总，per_trace.csv 保留各道值；analysis.json 保存精确数值、窗口、输入/代码哈希及校验状态。report.html 提供表格与图片浏览。", ""]
    return "\n".join(lines)


def analyze(results, output):
    results, output = Path(results).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    run_path = results / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    assert run["status"] == "completed" and run["original_sample_indices"] == [0]
    assert [c["alpha"] for c in run["cases"]] == ALPHAS
    assert run["seed"] == SEED and run["precision"] == "bf16" and run["diffusion_steps"] == 15
    evaluator_source = saved_source_path(ROOT / "evaluate_das.py", run["evaluator_sha256"])
    paths = [run_path, Path(__file__), ROOT / "scripts/analysis/analyze_control_results.py",
             ROOT / "scripts/inference/evaluate_das.py", evaluator_source]
    assert digest(evaluator_source) == run["evaluator_sha256"]
    preparation_path = saved_path(run["preparation"])
    assert digest(preparation_path) == run["preparation_sha256"]
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    paths.append(preparation_path)
    arrays, records, rows, traces = [], [], [], []
    torch.set_num_threads(1)
    window = make_gaussian_window("cpu")
    reference = None
    for case in run["cases"]:
        assert case["status"] == "completed"
        path = results / case["result"]
        record = json.loads(path.read_text(encoding="utf-8"))
        paths.append(path)
        assert record["status"] == "completed" and record["num_samples"] == 1
        assert record["seed"] == SEED and record["precision"] == "bf16"
        assert record["diffusion_steps"] == 15 and record["clip_denoised"] is False
        assert record["checkpoint_progress"] == {"epoch": 107, "global_step": 1620}
        assert record["ssim_data_range"] == preparation["ssim_data_range"]
        config = (record["model_config"], record["diffusion_config"], record["checkpoint"])
        if reference is not None:
            assert config == reference
        reference = config
        a = {}
        for name in ("inputs", "targets", "predictions", "absolute_errors"):
            p = path.parent / record[name + "_path"]
            a[name] = np.load(p, allow_pickle=False)
            assert a[name].shape == (1, 128, 4096) and a[name].dtype == np.float32
            assert np.isfinite(a[name]).all()
            paths.append(p)
        assert digest(path.parent / record["predictions_path"]) == case["prediction_sha256"]
        prep_case = preparation["cases"][len(arrays)]
        for name, entry in zip(("inputs", "targets"), prep_case["files"]):
            original = preparation_path.parent / entry["path"]
            assert digest(original) == entry["sha256"]
            np.testing.assert_array_equal(a[name], np.load(original, allow_pickle=False))
            paths.append(original)
        if arrays:
            np.testing.assert_array_equal(a["targets"], arrays[0]["targets"])
        np.testing.assert_array_equal(a["absolute_errors"], np.abs(a["predictions"] - a["targets"]))
        arrays.append(a)
        records.append(record)
    noise = arrays[-1]["inputs"].astype(np.float64) - arrays[0]["targets"].astype(np.float64)
    for alpha, a, record in zip(ALPHAS, arrays, records):
        np.testing.assert_allclose(a["inputs"].astype(np.float64) - a["targets"], alpha * noise,
                                   rtol=0, atol=preparation["noise_scaling_absolute_tolerance"])
        for region, (c0, c1, t0, t1) in REGIONS.items():
            truth = a["targets"][:, c0:c1, t0:t1].astype(np.float64)
            input_values = measure(a["inputs"][:, c0:c1, t0:t1], truth)
            for stage, name in (("input", "inputs"), ("output", "predictions")):
                pred = a[name][:, c0:c1, t0:t1].astype(np.float64)
                values = measure(pred, truth)
                ssim = calculate_ssim(torch.from_numpy(pred).unsqueeze(1), torch.from_numpy(truth).unsqueeze(1),
                                      preparation["ssim_data_range"], window) if c1 - c0 >= 11 else None
                row = {"alpha": alpha, "region": region, "stage": stage, **values, "ssim": ssim,
                       "input_snr_db": input_values["reconstruction_snr_db"],
                       "snr_improvement_db": snr_improvement(input_values["error_energy"], values["error_energy"]) if stage == "output" else None}
                rows.append(row)
                if region == "full":
                    existing = record["metrics" if stage == "output" else "baseline_metrics"]
                    np.testing.assert_allclose([values["rmse"], values["relative_l2"]],
                                               [existing["rmse_global"], existing["relative_l2_global"]], rtol=1e-10)
                    np.testing.assert_allclose(ssim, existing["ssim_mean_per_sample"], rtol=0, atol=1e-8)
                for ch in range(c1 - c0):
                    per_trace = measure(pred[:, ch:ch+1], truth[:, ch:ch+1])
                    traces.append({"alpha": alpha, "region": region, "stage": stage, "channel_index": c0 + ch, **per_trace})
    hashes = {str(p): digest(p) for p in dict.fromkeys(paths)}
    output.mkdir(parents=True)
    write_csv(output / "summary.csv", rows)
    write_csv(output / "per_trace.csv", traces)
    figures = plot_reports(output, rows, arrays)
    report = build_report(rows, figures)
    (output / "report.md").write_text(report, encoding="utf-8")
    table_html = []
    for region in REGIONS:
        columns = ["alpha", "stage", "zero_lag_cc_mean_trace", "projection_gain", "relative_l2", "mean_peak_amplitude_error_percent", "rms_ratio", "rmse", "ssim", "reconstruction_snr_db", "snr_improvement_db"]
        table_html.append(f"<h2>{LABELS[region]}</h2><div style='overflow:auto'><table><tr>" + "".join(f"<th>{c}</th>" for c in columns) + "</tr>")
        for row in (r for r in rows if r["region"] == region):
            table_html.append("<tr>" + "".join(f"<td>{html.escape('—' if row[c] is None else format(row[c], '.5g') if isinstance(row[c], float) else str(row[c]))}</td>" for c in columns) + "</tr>")
        table_html.append("</table></div>")
    (output / "report.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>噪声幅值扫描评估</title>'
        '<style>body{max-width:1250px;margin:30px auto;font:16px/1.7 system-ui;padding:0 20px}pre{white-space:pre-wrap}img{width:100%}table{border-collapse:collapse;font-size:13px}th,td{padding:7px;border:1px solid #ddd}th{background:#eee}</style>'
        '<h1>噪声幅值扫描评估</h1><a href="report.md">完整Markdown报告</a> · <a href="summary.csv">区域汇总CSV</a> · <a href="per_trace.csv">逐道CSV</a>'
        + "".join(table_html) + "".join(f'<h2>{f}</h2><img src="{f}" alt="{f}">' for f in figures)
        + '<h2>完整报告文字与口径</h2><pre>' + html.escape(report) + '</pre></html>', encoding="utf-8")
    assert hashes == {str(p): digest(Path(p)) for p in hashes}
    result = {"status": "completed", "original_sample_indices": [0], "statistics_precision": "float64",
              "regions": {k: {"channel_slice": list(v[:2]), "time_sample_slice": list(v[2:]), "sample_rate_hz": 400} for k, v in REGIONS.items()},
              "summary_rows": len(rows), "per_trace_rows": len(traces), "source_and_code_sha256": hashes,
              "hashes_unchanged": True, "ssim_full_matches_inference": True,
              "snr_nonfinite_encoding": "+inf string; zero-truth SNR and alpha0 improvement are null",
              "rows": rows, "figures": figures,
              "artifact_sha256": {p.name: digest(p) for p in output.iterdir() if p.is_file()}}
    (output / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"PASS: {len(rows)} region rows; {len(traces)} trace rows; full metrics match inference; source hashes unchanged. Report: {output / 'report.html'}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "outputs/noise_amplitude_sweep_20261113")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/noise_amplitude_sweep_20261113/analysis_20261113")
    args = parser.parse_args()
    analyze(args.results, args.output_dir)
