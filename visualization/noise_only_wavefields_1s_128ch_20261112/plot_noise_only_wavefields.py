"""Render one-second, all-channel noise-only fields from saved predictions."""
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
CASES = (
    ("W1", 0, 400),
    ("W2", 6, 1000),
    ("W3", 12, 700),
    ("W4", 7, 400),
    ("W5", 0, 3200),
    ("W6", 5, 800),
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def wavefield(x, truth, prediction, start):
    if x.shape != (128, 4096) or np.any(truth):
        raise ValueError("Expected a noise-only [128,4096] field with zero truth.")
    fig, limits = comparison_figure(x, truth, prediction, sample_rate=FS,
                                   time_samples=(start, start + FS), percentile=99.5)
    panels = [ax for ax in fig.axes if ax.images]
    panels[2].remove()
    fig.set_size_inches(13.5, 6.5)
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 0.055], hspace=0.08, wspace=0.05)
    for column, (ax, title) in enumerate(zip(
            (panels[0], panels[1], panels[3]),
            ("(a) Input", "(b) Prediction", "(c) |Prediction|"))):
        ax.set_subplotspec(grid[0, column])
        ax.set_title(title)
    for ax, slot, label in zip(fig.axes[-2:], (grid[1, :2], grid[1, 2]),
                               ("Amplitude", "|Prediction|")):
        ax.set_subplotspec(slot)
        ax.set_xlabel(label)
    return fig, limits


def self_check():
    x = np.arange(128 * 4096, dtype=np.float64).reshape(128, 4096) / 10000 - 25
    truth = np.zeros_like(x)
    fig, limits = wavefield(x, truth, x * .1, 400)
    try:
        panels = [ax for ax in fig.axes if ax.images]
        assert len(panels) == 3 and len(fig.axes) == 5
        assert [ax.get_title() for ax in panels] == ["(a) Input", "(b) Prediction", "(c) |Prediction|"]
        for ax in panels:
            assert ax.images[0].get_array().shape == (400, 128)
        np.testing.assert_array_equal(panels[0].images[0].get_array(), x[:, 400:800].T)
        np.testing.assert_allclose(panels[1].images[0].get_array(), x[:, 400:800].T * .1)
        np.testing.assert_array_equal(panels[2].images[0].get_array(), np.abs(panels[1].images[0].get_array()))
        assert panels[0].images[0].norm is panels[1].images[0].norm
        assert panels[0].images[0].norm(0) == .5 and limits["main"] > 0
        assert panels[2].images[0].norm is not panels[0].images[0].norm
        assert fig.axes[3].get_subplotspec().colspan.stop == 2
        assert fig.axes[4].get_subplotspec().colspan.start == 2
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "outputs/weak_signal_controls_20261112/noise_only/evaluation_results.json")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("Self-check passed: 128 channels, 400 samples, shared signal color scale.")
        return
    source = args.results.resolve()
    meta = json.loads(source.read_text(encoding="utf-8"))
    if meta.get("status") != "completed" or meta.get("split") != "test":
        raise ValueError("A completed test evaluation is required.")
    output = Path(__file__).resolve().parent
    jobs = [(case, sample, start, f"{case}_test{sample:04d}_channels000-127_samples{start}-{start + FS}")
            for case, sample, start in CASES]
    for name in ["plot_metadata.json", "index.html"] + [job[-1] + ext for job in jobs for ext in (".png", ".pdf")]:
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
    if np.any(arrays[1]):
        raise ValueError("Expected zero noise-only truth.")
    paths += sorted((ROOT / "visualization/scripts").glob("*.py"))
    hashes = {str(path): digest(path) for path in paths}
    records, cards = [], []
    for case, sample, start, stem in jobs:
        fig, limits = wavefield(*(a[sample] for a in arrays), start)
        try:
            saturation = {ax.get_title(): float(np.mean(np.abs(ax.images[0].get_array()) > ax.images[0].get_clim()[1]))
                          for ax in fig.axes if ax.images}
            fig.savefig(output / (stem + ".png"), dpi=320)
            fig.savefig(output / (stem + ".pdf"))
        finally:
            plt.close(fig)
        records.append({"case": case, "sample_index": sample, "channel_range_inclusive": [0, 127],
                        "time_samples": [start, start + FS], "time_seconds": [start / FS, start / FS + 1],
                        "field_shape_channel_time": [128, 400], "color_limits": limits,
                        "display_saturation_fraction": saturation, "png": stem + ".png", "pdf": stem + ".pdf"})
        cards.append(f'<h2>{case}: sample {sample}, {start / FS:g}-{start / FS + 1:g} s</h2>'
                     f'<a href="{stem}.pdf">PDF</a><a href="{stem}.png"><img src="{stem}.png" style="width:100%" loading="lazy"></a>')
        print("Rendered", stem, flush=True)
    assert hashes == {str(path): digest(path) for path in paths}
    record = {"results": str(source), "sample_rate_hz": FS, "truth": "zero target of noise-only inference",
              "layout": "input / prediction / absolute prediction", "signal_colormap": "RdBu_r",
              "color_scale": "input and prediction retain the original symmetric pooled P99.5 including zero truth; absolute prediction uses independent magma P99.5",
              "processing": "all 128 channels and 400 original samples; float64 display copy; no filtering, interpolation or renormalization",
              "source_and_existing_script_sha256": hashes, "hashes_unchanged": True,
              "plot_script_sha256": digest(Path(__file__)), "figures": records}
    (output / "plot_metadata.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Noise-only wavefields: 1 s / 128 channels</title>'
        '<body style="max-width:1800px;margin:24px auto;font-family:system-ui">'
        '<h1>Noise-only wavefields: one second, 128 channels</h1>'
        '<p>Input and prediction share one amplitude scale. Absolute prediction has a separate scale. Time increases downward.</p>'
        + ''.join(cards) + '</body>', encoding="utf-8")


if __name__ == "__main__":
    main()
