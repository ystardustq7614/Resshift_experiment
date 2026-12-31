"""Render E004 local SNR (6 figs) and test-arrival (36 figs) galleries with a distinct residual colormap."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.inference import run_e004_test_arrival as arrival_job
from visualization.e004_controls_20261206 import plot_body_controls as body_plotter
from visualization.e004_controls_20261206 import plot_main_arrival_controls as arrival_template
from visualization.e004_test_arrival_20261209 import plot_test_arrival as arrival_plotter

common = body_plotter.common
existing = body_plotter.existing

DEFAULT_SNR_RUN = ROOT / "outputs/experiments/E004/control_snr_position_20261206"
DEFAULT_SNR_OUTPUT = ROOT / "visualization/e004_controls_20261206/main_figures_horizontal_no_boundary_diff_rdbu"
DEFAULT_ARRIVAL_RUN = arrival_job.DEFAULT_RUN
DEFAULT_ARRIVAL_OUTPUT = ROOT / "visualization/e004_test_arrival_20261209/figures_diff_rdbu"

SNR_DIFF_LABELS = frozenset("mnopqr")
ARRIVAL_DIFF_LABELS = frozenset("ghi")


@contextmanager
def _override_residual_cmap(diff_labels: frozenset[str], diff_cmap: str):
    """Route only residual-row wavefields (and thus their shared colorbar) to diff_cmap."""
    orig_draw = common.draw_wavefield
    seen: dict[str, str] = {}

    def wrapped(ax, array, norm, *, fs=common.FS_HZ, start_sample=0, ch_start=0, cmap=common.PREVIEW_SEISMIC):
        gid = ax.get_gid()
        chosen = diff_cmap if gid in diff_labels else cmap
        im = orig_draw(ax, array, norm, fs=fs, start_sample=start_sample, ch_start=ch_start, cmap=chosen)
        seen[str(gid)] = im.get_cmap().name
        return im

    common.draw_wavefield = wrapped
    try:
        yield seen
    finally:
        common.draw_wavefield = orig_draw


def _assert_cmaps(seen: dict[str, str], diff_labels: frozenset[str], all_labels: str, diff_cmap: str) -> None:
    if set(seen) != set(all_labels):
        raise RuntimeError(f"面板着色记录不完整：got {sorted(seen)}, expected {sorted(all_labels)}")
    for gid, name in seen.items():
        expected = diff_cmap if gid in diff_labels else common.PREVIEW_SEISMIC.name
        if name != expected:
            raise RuntimeError(f"面板 {gid} 色阶错误：got {name}, expected {expected}")


def _annotate_gallery_text(output: Path, diff_cmap: str) -> None:
    note = f"色阶区分：Clean 与 Prediction 使用 `{common.PREVIEW_SEISMIC.name}`，Clean−Prediction 差值行使用 `{diff_cmap}`。"
    captions = output / "captions.md"
    captions.write_text(captions.read_text(encoding="utf-8").replace("\n\n", f"\n\n{note}\n\n", 1), encoding="utf-8")
    index = output / "index.html"
    index.write_text(
        index.read_text(encoding="utf-8").replace(
            "</h1>",
            f"</h1><p><strong>色阶：</strong>Clean / Prediction 使用 {common.PREVIEW_SEISMIC.name}，"
            f"Clean−Prediction 使用 {diff_cmap}。</p>",
            1,
        ),
        encoding="utf-8",
    )


def _check_snr_output(run: Path, output: Path) -> None:
    body_plotter._check_output(run, output)
    for protected in ("body_figures", "main_figures_horizontal", "main_figures_horizontal_no_boundary",
                      "main_arrival_figures"):
        if output.is_relative_to((Path(__file__).parent / protected).resolve()):
            raise ValueError(f"拒绝写入已有旧图库目录：{output}")


def _check_arrival_output(run: Path, output: Path) -> None:
    arrival_plotter.check_output(run, output)
    if output.is_relative_to(arrival_plotter.DEFAULT_OUTPUT.resolve()):
        raise ValueError(f"拒绝写入已有旧到时图库目录：{output}")


def verify_snr(run_dir: Path, output_dir: Path, *, diff_cmap: str = "RdBu_r",
               expected_checkpoint_sha256: str = existing.EXPECTED_CHECKPOINT_SHA256) -> dict:
    output = Path(output_dir).resolve()
    _check_snr_output(Path(run_dir).resolve(), output)
    result = body_plotter.verify_body_figures(run_dir, output, expected_checkpoint_sha256=expected_checkpoint_sha256)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    expected_cmaps = {"amplitude": common.PREVIEW_SEISMIC.name, "difference": diff_cmap}
    if manifest.get("colormaps") != expected_cmaps:
        result["passed"] = False
        result["status"] = "failed"
        result["failures"].append(f"colormaps 不匹配：{manifest.get('colormaps')} != {expected_cmaps}")
        existing._write_json_atomic(output / "acceptance.json", result)
    return result


def generate_snr(run_dir: Path = DEFAULT_SNR_RUN, output_dir: Path = DEFAULT_SNR_OUTPUT, *,
                 diff_cmap: str = "RdBu_r",
                 expected_checkpoint_sha256: str = existing.EXPECTED_CHECKPOINT_SHA256) -> dict:
    run = Path(run_dir).resolve()
    output = Path(output_dir).resolve()
    _check_snr_output(run, output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"拒绝覆盖已有交付：{output}")
    sources, specs = body_plotter.load_specs(run, expected_checkpoint_sha256)
    output.mkdir(parents=True, exist_ok=True)
    items = []
    for spec in specs:
        with _override_residual_cmap(SNR_DIFF_LABELS, diff_cmap) as seen:
            item = body_plotter.render_body(spec, output, horizontal=True)
        _assert_cmaps(seen, SNR_DIFF_LABELS, "abcdefghijklmnopqr", diff_cmap)
        items.append(item)
        print(f"[snr {len(items)}/{len(specs)}] {item['png_relpath']}", flush=True)
    manifest = {
        "layout": "horizontal",
        "main_boundary_visible": False,
        "colormaps": {"amplitude": common.PREVIEW_SEISMIC.name, "difference": diff_cmap},
        "column_titles": [label for _, label in body_plotter.CONDITIONS],
        "row_titles": list(body_plotter.TITLES),
        "sources": sources,
        "script_sha256": existing.sha256_file(__file__),
        "items": items,
    }
    existing._write_json_atomic(output / "manifest.json", manifest)
    body_plotter._write_gallery(output, items, horizontal=True)
    _annotate_gallery_text(output, diff_cmap)
    result = verify_snr(run, output, diff_cmap=diff_cmap, expected_checkpoint_sha256=expected_checkpoint_sha256)
    if not result["passed"]:
        raise RuntimeError("SNR 图表复验失败：" + "; ".join(result["failures"]))
    return result


def verify_arrival(run_dir: Path, output_dir: Path, *, diff_cmap: str = "RdBu_r") -> dict:
    output = Path(output_dir).resolve()
    _check_arrival_output(Path(run_dir).resolve(), output)
    result = arrival_plotter.verify_figures(run_dir, output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    expected_cmaps = {"amplitude": common.PREVIEW_SEISMIC.name, "difference": diff_cmap}
    if manifest.get("colormaps") != expected_cmaps:
        raise ValueError(f"colormaps 不匹配：{manifest.get('colormaps')} != {expected_cmaps}")
    return result


def generate_arrival(run_dir: Path = DEFAULT_ARRIVAL_RUN, output_dir: Path = DEFAULT_ARRIVAL_OUTPUT, *,
                     diff_cmap: str = "RdBu_r") -> dict:
    run = Path(run_dir).resolve()
    output = Path(output_dir).resolve()
    _check_arrival_output(run, output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"拒绝覆盖已有交付：{output}")
    sources, specs = arrival_plotter.load_specs(run)
    output.mkdir(parents=True, exist_ok=True)
    items = []
    for spec in specs:
        with _override_residual_cmap(ARRIVAL_DIFF_LABELS, diff_cmap) as seen:
            item = arrival_template.render(spec, output)
        _assert_cmaps(seen, ARRIVAL_DIFF_LABELS, "abcdefghi", diff_cmap)
        items.append(item)
        print(f"[arrival {len(items)}/{len(specs)}] {item['png_relpath']}", flush=True)
    manifest = {
        "layout": "quantity_rows_delay_columns",
        "colormaps": {"amplitude": common.PREVIEW_SEISMIC.name, "difference": diff_cmap},
        "row_titles": list(arrival_template.TITLES),
        "column_titles": arrival_template.COLUMN_TITLES,
        "sources": sources,
        "wrapper_script_sha256": existing.sha256_file(__file__),
        "items": items,
    }
    arrival_job._write_json_atomic(output / "manifest.json", manifest)
    arrival_plotter.write_gallery(output, items)
    _annotate_gallery_text(output, diff_cmap)
    return verify_arrival(run, output, diff_cmap=diff_cmap)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=("snr", "arrival", "all"), default="all")
    parser.add_argument("--diff-cmap", default="RdBu_r")
    parser.add_argument("--snr-run-dir", type=Path, default=DEFAULT_SNR_RUN)
    parser.add_argument("--snr-output-dir", type=Path, default=DEFAULT_SNR_OUTPUT)
    parser.add_argument("--arrival-run-dir", type=Path, default=DEFAULT_ARRIVAL_RUN)
    parser.add_argument("--arrival-output-dir", type=Path, default=DEFAULT_ARRIVAL_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    summary: dict[str, dict] = {}
    if args.batch in ("snr", "all"):
        fn = verify_snr if args.verify_only else generate_snr
        summary["snr"] = fn(args.snr_run_dir, args.snr_output_dir, diff_cmap=args.diff_cmap)
    if args.batch in ("arrival", "all"):
        fn = verify_arrival if args.verify_only else generate_arrival
        summary["arrival"] = fn(args.arrival_run_dir, args.arrival_output_dir, diff_cmap=args.diff_cmap)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if any(not v["passed"] for v in summary.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
