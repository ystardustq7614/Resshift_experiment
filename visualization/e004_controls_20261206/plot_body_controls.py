"""Read-only main-region Clean/Prediction/Clean-Prediction plots in either layout."""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from visualization.e004_controls_20261206 import plot_controls as existing
from scripts.inference.evaluate_das import sha256_file, verify_sha256sums_entries
from scripts.inference.predict_das import _close_mmap

common = existing.common
CONDITIONS = (("noise_only", "Noise"), ("snr15", "15 dB"), ("snr20", "20 dB"),
              ("snr25", "25 dB"), ("snr30", "30 dB"), ("clean_only", "Clean input"))
TITLES = ("Clean", "Prediction", "Clean−Prediction")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "body_figures"
HORIZONTAL_OUTPUT = Path(__file__).resolve().parent / "main_figures_horizontal_no_boundary"


def body_crop(mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError("main 掩码必须是非空二维数组")
    times = np.flatnonzero(mask.any(axis=0))
    return int(times[0]), int(times[-1]) + 1


def panel_arrays(clean, prediction, condition):
    clean = np.asarray(clean, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if clean.shape != prediction.shape or not np.isfinite(clean).all() or not np.isfinite(prediction).all():
        raise ValueError("Clean/Prediction 形状不匹配或包含非有限数值")
    target = np.zeros_like(clean) if condition == "noise_only" else clean
    return target, prediction, target - prediction


def _fingerprint(array):
    return existing._array_f64_sha256(array)


def load_specs(run_dir, expected_checkpoint_sha256=existing.EXPECTED_CHECKPOINT_SHA256):
    """Validate disk sources, then materialize only the small body crops."""
    run = Path(run_dir).resolve()
    acceptance = existing.verify_predictions(run, expected_checkpoint_sha256=expected_checkpoint_sha256,
                                             write_report=False)
    if not acceptance["passed"]:
        raise ValueError("预测身份校验失败：" + "; ".join(acceptance["failures"]))
    families, indices = existing.resolve_verified_selection(run, verify_preview_arrays=False)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    package = Path(cfg["package_dir"]).resolve()
    source_rels = ["manifest.csv", "config.json", "data/test_y.npy"]
    source_rels += [f"families/{fid}.npz" for fid in families]
    if verify_sha256sums_entries(package, source_rels) is None:
        raise FileNotFoundError("源数据包缺少 SHA256SUMS.csv")
    with (package / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows15 = [r for r in csv.DictReader(f) if r["split"] == "test" and float(r["target_snr_db"]) == 15]
    lookup = {r["family_id"]: r for r in rows15}
    if len(lookup) != len(rows15):
        raise ValueError("源 manifest 的 15 dB 家族重复")
    order = json.loads((run / "family_order.json").read_text(encoding="utf-8"))["families"]
    sources = [run / n for n in ("config.json", "family_order.json", "random_selection.json", "manifest.csv")]
    sources += [run / "predictions/inference_metadata.json", run / "targets/clean_delay0000.npy"]
    sources += [package / r for r in source_rels] + [package / "SHA256SUMS.csv"]
    opened, specs = [], []
    try:
        target = np.load(run / "targets/clean_delay0000.npy", mmap_mode="r", allow_pickle=False)
        original = np.load(package / "data/test_y.npy", mmap_mode="r", allow_pickle=False)
        clean_input = np.load(run / "preview_inputs/clean_only_delay0000_inputs.npy", mmap_mode="r", allow_pickle=False)
        opened.extend([target, original, clean_input])
        expected_shape = (len(order), *cfg["shape"])
        if target.shape != expected_shape or target.dtype != np.float32:
            raise ValueError("干净目标形状或 dtype 错误")
        predictions = {}
        for condition, _ in CONDITIONS:
            path = run / "predictions" / existing._expected_pred_name(condition, "delay0000")
            predictions[condition] = np.load(path, mmap_mode="r", allow_pickle=False)
            opened.append(predictions[condition])
            sources.append(path)
        for k, (fid, full_index) in enumerate(zip(families, indices)):
            source = lookup[fid]
            if int(order[full_index]["source_local_index"]) != int(source["local_index"]):
                raise ValueError(f"{fid} 源家族索引不匹配")
            clean = np.array(target[full_index], dtype=np.float64, copy=True)
            if not np.array_equal(clean, original[int(source["local_index"])]):
                raise ValueError(f"{fid} 干净目标与源 15 dB 目标不一致")
            if not np.array_equal(clean, clean_input[k]):
                raise ValueError(f"{fid} 干净输入与目标不一致")
            family_path = package / f"families/{fid}.npz"
            with np.load(family_path, allow_pickle=False) as z:
                masks = np.array(z["main"], dtype=bool, copy=True)
                if not np.allclose(clean, z["y"].astype(np.float64) / float(source["normalization"]),
                                   rtol=1e-6, atol=1e-6):
                    raise ValueError(f"{fid} 家族真值与归一化尺度不匹配")
            if masks.ndim != 3 or masks.shape[1:] != clean.shape:
                raise ValueError(f"{fid} main 掩码形状错误")
            for packet_index, mask in enumerate(masks):
                start, stop = body_crop(mask)
                crop = clean[:, start:stop].copy()
                arrays = [panel_arrays(crop, predictions[c][k, :, start:stop], c) for c, _ in CONDITIONS]
                amplitude_limit = common.symmetric_limit(crop)
                residual_limit = common.symmetric_limit(*(a[2] for a in arrays))
                row_specs = []
                for (condition, label), panels in zip(CONDITIONS, arrays):
                    row_specs.append({
                        "condition_id": condition, "row_label": label, "delay_id": "delay0000",
                        "target_kind": "zero" if condition == "noise_only" else "total_clean",
                        "target_path": None if condition == "noise_only" else "targets/clean_delay0000.npy",
                        "target_index": None if condition == "noise_only" else full_index,
                        "prediction_path": "predictions/" + existing._expected_pred_name(condition, "delay0000"),
                        "prediction_index": k,
                        "panel_f64_sha256": [_fingerprint(a) for a in panels],
                        "saturation_fraction": [existing._sat_fraction(a, lim) for a, lim in
                                                zip(panels, (amplitude_limit, amplitude_limit, residual_limit))],
                    })
                metadata = {
                    "family_id": fid, "packet_index": packet_index, "family_array_index": full_index,
                    "crop": {"start_sample": start, "stop_sample": stop, "channel_start": 0,
                             "channel_stop": int(clean.shape[0])},
                    "extent": [-0.5, clean.shape[0] - 0.5, (stop - 0.5) / cfg["fs_hz"],
                               (start - 0.5) / cfg["fs_hz"]],
                    "main_mask_f64_sha256": _fingerprint(mask),
                    "amplitude_limit": amplitude_limit, "residual_limit": residual_limit,
                    "diff_definition": "float64(clean) - float64(prediction)",
                    "rows": row_specs,
                }
                specs.append({"metadata": metadata, "arrays": arrays, "mask": mask[:, start:stop],
                              "fs": float(cfg["fs_hz"])})
    finally:
        for array in opened:
            _close_mmap(array)
    sources += [run / "preview_inputs/clean_only_delay0000_inputs.npy"]
    provenance = {str(p): sha256_file(p) for p in sorted(set(sources))}
    return provenance, specs


def _draw_boundary(ax, mask, start, fs):
    # Padding exposes the mask boundary even where the crop touches its first/last sample.
    ax.contour(np.arange(-1, mask.shape[0] + 1), np.arange(start - 1, start + mask.shape[1] + 1) / fs,
               np.pad(mask, 1).T.astype(float), levels=[0.5], colors=[common.ORANGE], linewidths=0.6)


def display_panels(metadata, horizontal):
    n_rows, n_cols = (3, 6) if horizontal else (6, 3)
    panels = []
    for row in range(n_rows):
        for column in range(n_cols):
            condition_index, quantity_index = (column, row) if horizontal else (row, column)
            condition = metadata["rows"][condition_index]
            panels.append({"panel_label": existing.PANEL_LETTERS[len(panels)],
                           "display_row": row, "display_column": column,
                           "condition_id": condition["condition_id"], "quantity": TITLES[quantity_index],
                           "panel_f64_sha256": condition["panel_f64_sha256"][quantity_index]})
    return panels


def render_body(spec, output, *, horizontal=False):
    meta = spec["metadata"]
    stem = output / meta["family_id"] / f"packet{meta['packet_index']}" / "comparison"
    name = f"{meta['family_id']}_packet{meta['packet_index']}"
    qa_dir = output / "qa"
    stem.parent.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(exist_ok=True)
    norms = [TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim) for lim in
             (meta["amplitude_limit"], meta["residual_limit"])]
    mapping = display_panels(meta, horizontal)
    n_rows, n_cols = (3, 6) if horizontal else (6, 3)
    with plt.rc_context({**common.MINIMAL_STYLE, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(16.2, 7.2) if horizontal else (9, 10.8))
        try:
            grid = fig.add_gridspec(n_rows, n_cols, left=0.065 if horizontal else 0.105,
                                   right=0.845 if horizontal else 0.785,
                                   bottom=0.10 if horizontal else 0.06, top=0.925 if horizontal else 0.95,
                                   wspace=0.13 if horizontal else 0.11, hspace=0.24 if horizontal else 0.26)
            axes, references = [], {}
            for panel in mapping:
                r, c = panel["display_row"], panel["display_column"]
                i, j = (c, r) if horizontal else (r, c)
                values = spec["arrays"][i][j]
                ax = fig.add_subplot(grid[r, c])
                axes.append(ax)
                ax.set_gid(panel["panel_label"])
                im = common.draw_wavefield(ax, values, norms[int(j == 2)], fs=spec["fs"],
                                           start_sample=meta["crop"]["start_sample"])
                if j < 2 and not horizontal:
                    _draw_boundary(ax, spec["mask"], meta["crop"]["start_sample"], spec["fs"])
                # Contours may extend beyond the crop; retain the exact image sample bounds.
                ax.set_xlim(meta["extent"][:2])
                ax.set_ylim(meta["extent"][2:])
                ax.set_xticks([0, values.shape[0] // 2, values.shape[0] - 1])
                common.panel_label(ax, panel["panel_label"])
                references[j] = im
                if r == 0:
                    ax.set_title(CONDITIONS[i][1] if horizontal else TITLES[j],
                                 color="black", fontweight="bold", pad=6)
                if c == 0:
                    ax.set_ylabel((TITLES[j] if horizontal else meta["rows"][i]["row_label"]) + " | Time (s)")
                else:
                    ax.tick_params(left=False, labelleft=False)
                if r == n_rows - 1:
                    ax.set_xlabel("Channel")
                else:
                    ax.tick_params(bottom=False, labelbottom=False)
            top, bottom = axes[0].get_position().y1, axes[-1].get_position().y0
            for x, j, limit, label in ((0.870 if horizontal else 0.813, 0, meta["amplitude_limit"], "Amplitude"),
                                      (0.942 if horizontal else 0.909, 2, meta["residual_limit"], "Clean−Prediction")):
                cax = fig.add_axes([x, bottom, 0.009 if horizontal else 0.013, top - bottom], label=f"<colorbar{j}>")
                cb = fig.colorbar(references[j], cax=cax, ticks=[-limit, 0, limit], format=common.cb_fmt(limit))
                cb.set_label(label, fontsize=7.5, labelpad=3)
                cb.ax.tick_params(labelsize=6.5, pad=2)
            common.verify_minimal_text(fig)
            gate = common.load_alignment_gate()
            if gate is None:
                raise RuntimeError("缺少严格面板对齐检查器")
            alignment = gate(fig, tolerance_pt=1.5, gutter_tolerance_pt=1.5,
                             require_panel_labels=True, strict=True)
            alignment["text_clearance"] = existing._verify_text_clearance(fig, axes)
            png = stem.with_suffix(".png")
            pdf = qa_dir / f"{name}.pdf"
            fig.savefig(png, dpi=300)
            fig.savefig(pdf, dpi=300)
            panel_bounds = [list(ax.get_window_extent().bounds) for ax in axes]
        finally:
            plt.close(fig)
    collision_path = qa_dir / f"{name}.collision.json"
    collision_script = Path(gate.__code__.co_filename).with_name("audit_figure_collisions.py")
    proc = subprocess.run([os.environ.get("E004_QA_PYTHON", sys.executable), "-B", str(collision_script),
                           str(pdf), "--json-out", str(collision_path), "--strict"],
                          capture_output=True, text=True, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"严格遮挡检查失败 {name}: {proc.stdout}\n{proc.stderr}")
    identity = {"png_sha256": sha256_file(png), "png_size_px": list(existing._verify_png_readable(png)),
                "pdf_sha256": sha256_file(pdf)}
    collision = json.loads(collision_path.read_text(encoding="utf-8"))
    collision.update(identity)
    existing._write_json_atomic(collision_path, collision)
    alignment.update(identity)
    alignment_path = qa_dir / f"{name}.alignment.json"
    existing._write_json_atomic(alignment_path, alignment)
    return {**meta, **identity, "png_relpath": png.relative_to(output).as_posix(),
            "qa_pdf": pdf.relative_to(output).as_posix(),
            "alignment_report": alignment_path.relative_to(output).as_posix(),
            "collision_report": collision_path.relative_to(output).as_posix(),
            "panel_bounds_px_at_figure_dpi": panel_bounds, "display_panels": mapping}


def _write_gallery(output, items, horizontal=False):
    condition_axis, quantity_axis = ("列", "行") if horizontal else ("行", "列")
    lines = ["# E004 main 区域对照图", "",
             f"六{condition_axis}：Noise → 15 dB → 20 dB → 25 dB → 30 dB → Clean input。标签是模型输入条件。",
             f"三{quantity_axis}：Clean、Prediction、Clean−Prediction。Noise 条件目标为零，其差值为负的预测。",
             "main 按原掩码外接时间范围裁剪，保留全部通道；图中不叠加边界线，区域含义由图外文字说明。" if horizontal
             else "main 按原掩码外接时间范围裁剪，保留全部通道；橙线为真实 main 边界。",
             "双波包使用选区内总干净目标，不使用单独分量；Noise 沿用同一固定观察窗口。",
             "Clean/Prediction 共用干净裁剪区 q99.5 色阶；差值独立使用六条件合并 q99.5 色阶。",
             "每图色阶跨六条件固定；不同数据类型及不同波包的颜色深浅不代表相同幅值。分位数限幅仅影响显示。", ""]
    cards = []
    for item in items:
        title = f"{item['family_id']} / packet{item['packet_index']}"
        crop = item["crop"]
        sat = [max(r["saturation_fraction"][j] for r in item["rows"]) for j in range(3)]
        lines += [f"## {title}", "",
                  f"原样点 [{crop['start_sample']},{crop['stop_sample']})；全部 {crop['channel_stop']} 道。"
                  f"振幅色阶 ±{item['amplitude_limit']:.8g}；差值色阶 ±{item['residual_limit']:.8g}。"
                  f"Clean/Prediction/差值最大显示饱和比例分别为 {sat[0]:.6f}、{sat[1]:.6f}、{sat[2]:.6f}。",
                  f"[PNG]({item['png_relpath']}) · [对齐QA]({item['alignment_report']}) · "
                  f"[遮挡QA]({item['collision_report']})", ""]
        cards.append(f'<h2>{html.escape(title)}</h2><a href="{item["png_relpath"]}">'
                     f'<img src="{item["png_relpath"]}" alt="{html.escape(title)}" loading="lazy"></a>')
    (output / "captions.md").write_text("\n".join(lines), encoding="utf-8")
    (output / "index.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<title>E004 main 区域对照图</title><style>body{max-width:1600px;margin:24px auto;font-family:Arial}'
        'img{width:100%;height:auto}</style><h1>E004 main 区域对照图</h1>'
        f'<p>条件按{condition_axis}排列：Noise → 15 → 20 → 25 → 30 dB → Clean input；差值独立色阶。'
        '<a href="captions.md">完整图注</a> · <a href="manifest.json">条件清单</a></p>'
        + "".join(cards) + '</html>', encoding="utf-8")


def _check_output(run, output):
    package = Path(json.loads((run / "config.json").read_text(encoding="utf-8"))["package_dir"]).resolve()
    for protected in (run, package, Path(__file__).parent / "figures", Path(__file__).parent / "qa"):
        if output.is_relative_to(protected.resolve()):
            raise ValueError("输出不得写入原运行、源数据包或旧图目录")


def verify_body_figures(run_dir, output_dir, *, expected_checkpoint_sha256=existing.EXPECTED_CHECKPOINT_SHA256):
    output = Path(output_dir).resolve()
    _check_output(Path(run_dir).resolve(), output)
    if not (output / "manifest.json").is_file():
        raise FileNotFoundError("缺少待复验的 main 图表清单")
    failures = []
    try:
        provenance, specs = load_specs(run_dir, expected_checkpoint_sha256)
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        layout = manifest.get("layout", "vertical")
        if layout not in ("vertical", "horizontal"):
            raise ValueError("未知图表布局")
        horizontal = layout == "horizontal"
        if "main_boundary_visible" in manifest and manifest["main_boundary_visible"] is not (not horizontal):
            raise ValueError("main 边界显示设置与布局不一致")
        column_titles = [label for _, label in CONDITIONS] if horizontal else list(TITLES)
        row_titles = list(TITLES) if horizontal else [label for _, label in CONDITIONS]
        if manifest["sources"] != provenance or manifest["column_titles"] != column_titles:
            raise ValueError("来源哈希或列定义不一致")
        if (horizontal or "row_titles" in manifest) and manifest.get("row_titles") != row_titles:
            raise ValueError("行定义不一致")
        items = manifest["items"]
        expected = {(s["metadata"]["family_id"], s["metadata"]["packet_index"]): s for s in specs}
        keys = [(i["family_id"], i["packet_index"]) for i in items]
        if len(keys) != len(expected) or set(keys) != set(expected):
            raise ValueError("缺失、重复或多余的 main 图")
        for item in items:
            spec = expected[(item["family_id"], item["packet_index"])]
            if any(item.get(k) != v for k, v in spec["metadata"].items()):
                raise ValueError(f"{item['png_relpath']} 选区/条件/数组/色阶不匹配")
            if (horizontal or "display_panels" in item) and item.get("display_panels") != display_panels(spec["metadata"], horizontal):
                raise ValueError("面板显示行列/条件/数组映射不一致")
            canonical = f"{item['family_id']}/packet{item['packet_index']}/comparison.png"
            if item["png_relpath"] != canonical:
                raise ValueError("图像路径与家族/波包不匹配")
            png = output / canonical
            expected_size = (4860, 2160) if horizontal else (2700, 3240)
            if (sha256_file(png) != item["png_sha256"] or existing._verify_png_readable(png) != expected_size
                    or item["png_size_px"] != list(expected_size)):
                raise ValueError(f"PNG 身份或尺寸不一致：{canonical}")
            with Image.open(png) as im:
                if any(abs(v - 300) > 0.1 for v in im.info.get("dpi", (0, 0))):
                    raise ValueError("PNG DPI 不为 300")
            pdf = output / item["qa_pdf"]
            if sha256_file(pdf) != item["pdf_sha256"]:
                raise ValueError("QA PDF 身份不一致")
            for key in ("alignment_report", "collision_report"):
                qa = json.loads((output / item[key]).read_text(encoding="utf-8"))
                if qa["verdict"] != "PASS" or qa["summary"]["fail"] or qa["summary"]["warn"]:
                    raise ValueError("严格图面 QA 未通过")
                if any(qa[k] != item[k] for k in ("png_sha256", "png_size_px", "pdf_sha256")):
                    raise ValueError("QA 与图片身份不一致")
                if key == "alignment_report" and not qa["text_clearance"]["passed"]:
                    raise ValueError("文字边界检查未通过")
        parser = existing._HtmlLinkParser()
        parser.feed((output / "index.html").read_text(encoding="utf-8"))
        links = parser.targets + existing._extract_markdown_links((output / "captions.md").read_text(encoding="utf-8"))
        for link in links:
            path = (output / link).resolve()
            if not path.is_relative_to(output) or not path.is_file():
                raise ValueError(f"无效或越界链接：{link}")
        if set(output.rglob("comparison.png")) != {output / i["png_relpath"] for i in items}:
            raise ValueError("图像文件覆盖与清单不一致")
    except (ValueError, KeyError, TypeError, OSError, AssertionError) as exc:
        failures.append(str(exc))
    result = {"passed": not failures, "status": "passed" if not failures else "failed",
              "num_figures": len(specs) if not failures else None,
              "panel_count": len(specs) * 18 if not failures else None, "failures": failures}
    existing._write_json_atomic(output / "acceptance.json", result)
    return result


def generate_body_figures(run_dir, output_dir=DEFAULT_OUTPUT, *,
                          expected_checkpoint_sha256=existing.EXPECTED_CHECKPOINT_SHA256, horizontal=False):
    output = Path(output_dir).resolve()
    run = Path(run_dir).resolve()
    _check_output(run, output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"拒绝覆盖已有交付：{output}")
    sources, specs = load_specs(run, expected_checkpoint_sha256)
    output.mkdir(parents=True, exist_ok=True)
    items = [render_body(spec, output, horizontal=horizontal) for spec in specs]
    manifest = {"layout": "horizontal" if horizontal else "vertical", "main_boundary_visible": not horizontal,
                "column_titles": [label for _, label in CONDITIONS] if horizontal else list(TITLES),
                "row_titles": list(TITLES) if horizontal else [label for _, label in CONDITIONS], "sources": sources,
                "script_sha256": sha256_file(__file__), "items": items}
    existing._write_json_atomic(output / "manifest.json", manifest)
    _write_gallery(output, items, horizontal)
    result = verify_body_figures(run, output, expected_checkpoint_sha256=expected_checkpoint_sha256)
    if not result["passed"]:
        raise RuntimeError("图表复验失败：" + "; ".join(result["failures"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--horizontal", action="store_true", help="无边界线的三行六列布局；默认输出main_figures_horizontal_no_boundary。")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir if args.output_dir is not None else HORIZONTAL_OUTPUT if args.horizontal else DEFAULT_OUTPUT
    if args.verify_only:
        result = verify_body_figures(args.run_dir, output)
    else:
        result = generate_body_figures(args.run_dir, output, horizontal=args.horizontal)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
