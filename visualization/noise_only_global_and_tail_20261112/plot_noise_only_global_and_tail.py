"""Plot six additional noise-only samples: full records and one-second tail windows."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from visualization.scripts.visualize_das import comparison_figure, plt

FS = 400
SAMPLES = (3, 9, 15, 21, 27, 33)
WINDOWS = ((0, 4096), (2400, 2800), (2800, 3200), (3200, 3600), (3600, 4000))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def wavefield(x, truth, prediction, window):
    if x.shape != (128, 4096) or np.any(truth):
        raise ValueError("Expected a noise-only [128,4096] field with zero truth.")
    fig, limits = comparison_figure(x, truth, prediction, sample_rate=FS,
                                   time_samples=window, percentile=99.5)
    panels = [ax for ax in fig.axes if ax.images]
    panels[0].set_title("(a) Noise input")
    panels[2].set_title("(c) Ground truth (zero)")
    return fig, limits


def self_check():
    x = np.arange(128 * 4096, dtype=float).reshape(128, 4096) / 10000
    for window in (WINDOWS[0], WINDOWS[-1]):
        fig, _ = wavefield(x, np.zeros_like(x), x * .1, window)
        try:
            images = [ax.images[0] for ax in fig.axes if ax.images]
            assert len(images) == 4
            assert all(im.get_array().shape == (window[1] - window[0], 128) for im in images)
            np.testing.assert_array_equal(images[0].get_array(), x[:, window[0]:window[1]].T)
            np.testing.assert_allclose(images[1].get_array(), images[0].get_array() * .1)
            assert images[0].norm is images[1].norm is images[2].norm
            assert images[2].norm(0) == .5
        finally:
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("PASS: full record and one-second crop; 128 channels; shared amplitude scale.")
        return
    output = Path(__file__).resolve().parent
    source = ROOT / "outputs/weak_signal_controls_20261112/noise_only/evaluation_results.json"
    meta = json.loads(source.read_text(encoding="utf-8"))
    if meta.get("status") != "completed" or meta.get("split") != "test":
        raise ValueError("A completed test evaluation is required.")
    jobs = [(sample, window, f"test{sample:04d}_{'global' if window[0] == 0 else 'tail'}_samples{window[0]}-{window[1]}")
            for sample in SAMPLES for window in WINDOWS]
    for name in ["plot_metadata.json", "index.html"] + [stem + ext for _, _, stem in jobs for ext in (".png", ".pdf")]:
        if (output / name).exists():
            raise FileExistsError(f"Refusing to overwrite: {output / name}")
    arrays, paths = [], [source]
    for name in ("inputs", "targets", "predictions"):
        path = source.parent / meta[name + "_path"]
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != (meta["num_samples"], 128, 4096) or not np.isfinite(array).all():
            raise ValueError(f"Invalid evaluation array: {path}")
        arrays.append(array)
        paths.append(path)
    if np.any(arrays[1]) or max(SAMPLES) >= len(arrays[0]):
        raise ValueError("Expected zero truth and valid sample indices.")
    paths += sorted((ROOT / "visualization").rglob("*.py"))
    hashes = {str(path): digest(path) for path in paths}
    records, cards = [], []
    for sample, window, stem in jobs:
        start, stop = window
        fig, limits = wavefield(*(a[sample] for a in arrays), window)
        fig.suptitle(f"Noise-only | Test sample {sample} | Channels 0-127 | {start / FS:g}-{stop / FS:g} s", fontsize=14)
        try:
            saturation = {ax.get_title(): float(np.mean(np.abs(ax.images[0].get_array()) > ax.images[0].get_clim()[1]))
                          for ax in fig.axes if ax.images}
            fig.savefig(output / (stem + ".png"), dpi=320)
            fig.savefig(output / (stem + ".pdf"))
        finally:
            plt.close(fig)
        records.append({"sample_index": sample, "view": "global" if start == 0 else "tail",
                        "channel_range_inclusive": [0, 127], "time_samples": list(window),
                        "time_seconds": [start / FS, stop / FS], "field_shape_channel_time": [128, stop - start],
                        "color_limits": limits, "display_saturation_fraction": saturation,
                        "png": stem + ".png", "pdf": stem + ".pdf"})
        if start == 0:
            cards.append(f'<h2 id="sample{sample}">样本 {sample}</h2>')
        cards.append(f'<h3>{start / FS:g}–{stop / FS:g}秒</h3><a href="{stem}.pdf">PDF</a>'
                     f'<a href="{stem}.png"><img src="{stem}.png" style="width:100%" loading="lazy"></a>')
        print("Rendered", stem, flush=True)
    assert hashes == {str(path): digest(path) for path in paths}
    record = {"results": str(source), "sample_rate_hz": FS, "sample_indices": list(SAMPLES),
              "selection": "fixed additional indices; no selection by prediction quality",
              "truth": "zero target of noise-only inference", "layout": "input / prediction / zero truth / absolute error",
              "color_scale": "per figure: input, prediction and truth share symmetric pooled P99.5; absolute error uses independent magma P99.5",
              "processing": "original samples and all 128 channels; no filtering or renormalization",
              "source_and_script_sha256": hashes, "hashes_unchanged": True, "figures": records}
    (output / "plot_metadata.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "index.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>纯噪声：全局与6秒后局部对比</title>'
        '<body style="max-width:1800px;margin:24px auto;font-family:system-ui">'
        '<h1>纯噪声推理：全局与6秒后局部对比</h1>'
        '<p>6个样本，每个样本包含0–10.24秒全时长图和6–7、7–8、8–9、9–10秒局部图，均保留128道。'
        '每张图的输入、预测和零真值共用色阶，绝对误差使用独立色阶；不同图的色阶分别计算，请结合色条读数比较振幅。</p>'
        + '<nav>' + ' | '.join(f'<a href="#sample{i}">样本{i}</a>' for i in SAMPLES) + '</nav>'
        + ''.join(cards) + '</body></html>', encoding="utf-8")


if __name__ == "__main__":
    main()
