"""Render the six requested test-sample/channel/time waveform close-ups."""

import argparse
import hashlib
import html
import json
from pathlib import Path

import numpy as np

from plot_prediction_waveforms import SAMPLE_RATE, waveform_figure, plt


# Sample/channel indices are zero-based; time windows are half-open sample ranges.
CASES = (
    (0, 64, 600, 800, "主体保留较好时，小波峰是否出现幅度、相位或形状偏差"),
    (6, 28, 1100, 1300, "解释通道28的误差尖峰"),
    (12, 90, 800, 1000, "检查80–110通道宽峰中的严重错误"),
    (7, 100, 500, 700, "判断宽峰是否在另一个样本中表现为相同失真"),
    (0, 64, 3200, 3600, "判断后半段弱信号被压掉，还是恢复成了错误波形"),
    (5, 64, 900, 1100, "高信噪比、恢复良好的参照"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Must be a new directory.")
    args = parser.parse_args()
    source, output = args.results.resolve(), args.output_dir.resolve()
    meta = json.loads(source.read_text(encoding="utf-8"))
    if meta.get("status") != "completed" or meta.get("split") != "test":
        raise ValueError("A completed test evaluation is required.")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if output.is_relative_to(source.parent):
        raise ValueError("Output must be outside the source evaluation directory.")
    paths, arrays = [source], []
    for key in ("predictions_path", "targets_path"):
        path = Path(meta[key])
        path = path if path.is_absolute() else source.parent / path
        paths.append(path)
        arrays.append(np.load(path, mmap_mode="r", allow_pickle=False))
    prediction, truth = arrays
    expected = (meta["num_samples"], 128, 4096)
    if (prediction.shape != expected or truth.shape != expected
            or meta["prediction_shape"] != list(expected)):
        raise ValueError("Expected paired [N,128,4096] evaluation arrays.")
    if any(not 0 <= sample < len(prediction) for sample, *_ in CASES):
        raise ValueError("Requested sample is absent from this evaluation.")
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    records, cards = [], []
    for priority, (sample, channel, start, stop, purpose) in enumerate(CASES, 1):
        fig = waveform_figure(prediction[sample, channel], truth[sample, channel],
                              sample_index=sample, channel_index=channel,
                              time_samples=(start, stop))
        stem = f"priority{priority:02d}_test{sample:04d}_ch{channel:03d}_samples{start}-{stop}"
        try:
            if not records:
                output.mkdir(parents=True, exist_ok=False)
            fig.savefig(output / f"{stem}.png", dpi=320)
            fig.savefig(output / f"{stem}.pdf")
        finally:
            plt.close(fig)
        row = {"priority": priority, "sample_index": sample, "channel_index": channel,
               "time_samples": [start, stop], "time_seconds": [start / SAMPLE_RATE, stop / SAMPLE_RATE],
               "purpose": purpose, "file": f"{stem}.png"}
        records.append(row)
        label = f"优先级 {priority} · 测试样本 {sample} · 通道 {channel} · {start / SAMPLE_RATE:g}–{stop / SAMPLE_RATE:g} 秒"
        cards.append(f'<h2>{label}</h2><p>{html.escape(purpose)}</p><a href="{stem}.png">'
                     f'<img src="{stem}.png" style="width:100%"></a>')
        print(stem, flush=True)
    if hashes != {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}:
        raise RuntimeError("Source evaluation changed while plotting.")
    metadata = {"results": str(source), "sample_rate_hz": SAMPLE_RATE,
                "checkpoint_progress": meta.get("checkpoint_progress"),
                "source_sha256": hashes, "source_sha256_unchanged": True,
                "error_definition": "abs(prediction - truth), float64",
                "data_scale": "unchanged evaluation scale; no filtering or renormalization",
                "figures": records}
    (output / "plot_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>六组指定局部波形</title>'
        '<body style="max-width:1500px;margin:24px auto;font-family:system-ui">'
        '<h1>模型预测 / 真值 / 绝对误差：六组指定局部波形</h1>'
        + "".join(cards) + '</body>', encoding="utf-8")


if __name__ == "__main__":
    main()
