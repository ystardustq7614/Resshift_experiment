"""Compare the same main waveform at three arrival positions using existing predictions."""

from __future__ import annotations

import argparse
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

from visualization.e004_controls_20261206 import plot_body_controls as base
from scripts.analysis.verify_e004_controls import DELAY_SPECS
from scripts.preparation.prepare_e004_controls import shift_right

existing = base.existing
common = base.common
CONDITIONS = base.CONDITIONS[1:]
TITLES = base.TITLES
COLUMN_TITLES = [f"Delay {seconds:.1f} s" for _, _, seconds in DELAY_SPECS]
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "main_arrival_figures"


def load_specs(run_dir, expected_checkpoint_sha256=existing.EXPECTED_CHECKPOINT_SHA256):
    run = Path(run_dir).resolve()
    sources, originals = base.load_specs(run, expected_checkpoint_sha256)
    opened, targets, predictions, specs = [], {}, {}, []
    try:
        for delay, _, _ in DELAY_SPECS:
            path = run / "targets" / f"clean_{delay}.npy"
            targets[delay] = np.load(path, mmap_mode="r", allow_pickle=False)
            opened.append(targets[delay])
            sources[str(path)] = existing.sha256_file(path)
            if targets[delay].shape != targets["delay0000"].shape or targets[delay].dtype != np.float32:
                raise ValueError("平移目标形状或 dtype 不一致")
            for condition, _ in CONDITIONS:
                path = run / "predictions" / existing._expected_pred_name(condition, delay)
                predictions[condition, delay] = np.load(path, mmap_mode="r", allow_pickle=False)
                opened.append(predictions[condition, delay])
                sources[str(path)] = existing.sha256_file(path)
        for original in originals:
            old = original["metadata"]
            fid, packet, index = old["family_id"], old["packet_index"], old["family_array_index"]
            prediction_index = old["rows"][1]["prediction_index"]
            start, stop = old["crop"]["start_sample"], old["crop"]["stop_sample"]
            reference = np.array(targets["delay0000"][index], copy=True)
            original_mask = np.zeros_like(reference, dtype=bool)
            original_mask[:, start:stop] = original["mask"]
            columns = []
            for delay, shift, seconds in DELAY_SPECS:
                if stop + shift > reference.shape[-1]:
                    raise ValueError(f"{fid}/packet{packet} main 区域平移后越界")
                actual = targets[delay][index]
                if not np.array_equal(actual, shift_right(reference, shift)):
                    raise ValueError(f"{fid}/{delay} 目标不等于原干净波场平移")
                mask = shift_right(original_mask, shift)
                a, b = base.body_crop(mask)
                if (a, b) != (start + shift, stop + shift) or mask.sum() != original_mask.sum():
                    raise ValueError("main 掩码未完整跟随波包移动")
                clean = np.array(actual[:, a:b], dtype=np.float64, copy=True)
                if not np.array_equal(clean, reference[:, start:stop]):
                    raise ValueError("对应 main 裁剪不是同一干净波形")
                columns.append({"delay_id": delay, "shift_samples": shift, "shift_seconds": seconds,
                    "crop": {"start_sample": a, "stop_sample": b, "channel_start": 0,
                             "channel_stop": int(reference.shape[0])},
                    "extent": [-0.5, reference.shape[0] - 0.5, (b - .5) / original["fs"],
                               (a - .5) / original["fs"]],
                    "main_mask_f64_sha256": base._fingerprint(mask),
                    "target_path": f"targets/clean_{delay}.npy", "target_index": index,
                    "clean": clean})
            all_arrays = []
            for condition, _ in CONDITIONS:
                all_arrays.append([base.panel_arrays(col["clean"],
                    predictions[condition, col["delay_id"]][prediction_index, :,
                        col["crop"]["start_sample"]:col["crop"]["stop_sample"]], condition)
                    for col in columns])
            amplitude_limit = common.symmetric_limit(columns[0]["clean"])
            residual_limit = common.symmetric_limit(*(panels[2] for arrays in all_arrays for panels in arrays))
            for (condition, label), arrays in zip(CONDITIONS, all_arrays):
                metadata_columns = []
                for col, panels in zip(columns, arrays):
                    metadata_columns.append({k: v for k, v in col.items() if k != "clean"} | {
                        "prediction_path": "predictions/" + existing._expected_pred_name(condition, col["delay_id"]),
                        "prediction_index": prediction_index,
                        "panel_f64_sha256": [base._fingerprint(a) for a in panels],
                        "saturation_fraction": [existing._sat_fraction(a, lim) for a, lim in
                            zip(panels, (amplitude_limit, amplitude_limit, residual_limit))]})
                metadata = {"family_id": fid, "packet_index": packet, "condition_id": condition,
                    "condition_label": label, "columns": metadata_columns,
                    "amplitude_limit": amplitude_limit, "residual_limit": residual_limit,
                    "diff_definition": "float64(clean) - float64(prediction)",
                    "main_boundary_visible": False, "window_rule": "follow_shifted_main",
                    "time_axis": "original_record_seconds", "target_kind": "total_clean"}
                specs.append({"metadata": metadata, "arrays": arrays, "fs": original["fs"]})
    finally:
        for array in opened:
            base._close_mmap(array)
    for path in (Path(__file__), Path(base.__file__), Path(existing.__file__), Path(common.__file__)):
        sources[str(path.resolve())] = existing.sha256_file(path)
    return sources, specs


def display_panels(meta):
    return [{"panel_label": existing.PANEL_LETTERS[r * 3 + c], "display_row": r,
             "display_column": c, "quantity": TITLES[r], "delay_id": meta["columns"][c]["delay_id"],
             "panel_f64_sha256": meta["columns"][c]["panel_f64_sha256"][r]}
            for r in range(3) for c in range(3)]


def figure_path(meta):
    return f"{meta['family_id']}/packet{meta['packet_index']}/{meta['condition_id']}/comparison.png"


def render(spec, output):
    meta = spec["metadata"]
    png = output / figure_path(meta)
    png.parent.mkdir(parents=True, exist_ok=True)
    name = f"{meta['family_id']}_packet{meta['packet_index']}_{meta['condition_id']}"
    qa_dir = output / "qa"
    qa_dir.mkdir(exist_ok=True)
    pdf = qa_dir / f"{name}.pdf"
    norms = [TwoSlopeNorm(vmin=-v, vcenter=0, vmax=v) for v in
             (meta["amplitude_limit"], meta["residual_limit"])]
    mapping = display_panels(meta)
    with plt.rc_context({**common.MINIMAL_STYLE, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(10.8, 7.2))
        try:
            grid = fig.add_gridspec(3, 3, left=.095, right=.80, bottom=.10, top=.925,
                                   wspace=.30, hspace=.24)
            axes, references = [], {}
            for panel in mapping:
                r, c = panel["display_row"], panel["display_column"]
                col, values = meta["columns"][c], spec["arrays"][c][r]
                ax = fig.add_subplot(grid[r, c])
                ax.set_gid(panel["panel_label"])
                axes.append(ax)
                references[r] = common.draw_wavefield(ax, values, norms[int(r == 2)], fs=spec["fs"],
                                                       start_sample=col["crop"]["start_sample"])
                ax.set_xlim(col["extent"][:2])
                ax.set_ylim(col["extent"][2:])
                ax.set_xticks([0, values.shape[0] // 2, values.shape[0] - 1])
                common.panel_label(ax, panel["panel_label"])
                if r == 0:
                    ax.set_title(COLUMN_TITLES[c], color="black", fontweight="bold", pad=6)
                if c == 0:
                    ax.set_ylabel(TITLES[r] + " | Time (s)")
                if r == 2:
                    ax.set_xlabel("Channel")
                else:
                    ax.tick_params(bottom=False, labelbottom=False)
            top, bottom = axes[0].get_position().y1, axes[-1].get_position().y0
            for x, row, label in ((.835, 0, "Amplitude"), (.935, 2, "Clean−Prediction")):
                limit = meta["amplitude_limit" if row == 0 else "residual_limit"]
                cax = fig.add_axes([x, bottom, .012, top - bottom], label=f"<colorbar{row}>")
                cb = fig.colorbar(references[row], cax=cax, ticks=[-limit, 0, limit], format=common.cb_fmt(limit))
                cb.set_label(label, fontsize=7.5, labelpad=3)
                cb.ax.tick_params(labelsize=6.5, pad=2)
            common.verify_minimal_text(fig)
            gate = common.load_alignment_gate()
            if gate is None:
                raise RuntimeError("缺少严格面板对齐检查器")
            alignment = gate(fig, tolerance_pt=1.5, gutter_tolerance_pt=1.5,
                             require_panel_labels=True, strict=True)
            alignment["text_clearance"] = existing._verify_text_clearance(fig, axes)
            fig.savefig(png, dpi=300)
            fig.savefig(pdf, dpi=300)
        finally:
            plt.close(fig)
    collision_path = qa_dir / f"{name}.collision.json"
    script = Path(gate.__code__.co_filename).with_name("audit_figure_collisions.py")
    proc = subprocess.run([os.environ.get("E004_QA_PYTHON", sys.executable), "-B", str(script),
                           str(pdf), "--json-out", str(collision_path), "--strict"],
                          capture_output=True, text=True, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"严格遮挡检查失败 {name}: {proc.stdout}\n{proc.stderr}")
    identity = {"png_sha256": existing.sha256_file(png), "png_size_px": list(existing._verify_png_readable(png)),
                "pdf_sha256": existing.sha256_file(pdf)}
    collision = json.loads(collision_path.read_text(encoding="utf-8"))
    collision.update(identity)
    alignment.update(identity)
    alignment_path = qa_dir / f"{name}.alignment.json"
    for path, report in ((collision_path, collision), (alignment_path, alignment)):
        existing._write_json_atomic(path, report)
    return meta | identity | {"png_relpath": png.relative_to(output).as_posix(),
        "qa_pdf": pdf.relative_to(output).as_posix(), "alignment_report": alignment_path.relative_to(output).as_posix(),
        "collision_report": collision_path.relative_to(output).as_posix(), "display_panels": mapping}


def write_gallery(output, items):
    lines = ["# 同一波包在不同到时的 main 局部恢复对比", "",
        "三列：Delay 0.0 s、Delay 0.8 s、Delay 1.2 s；三行：Clean、Prediction、Clean−Prediction。",
        "main 选区跟随波包平移，裁剪原始掩码的最小时间外接矩形，保留全部128道和各列实际记录时间。",
        "矩形包含 main 掩码外像素；图中不叠加边界线，沿用最新 SNR 横向图样式。双波包仍使用选区内总干净真值。",
        "同一波包的五条件、三到时共用振幅色阶和独立差值色阶；分别为干净裁剪区及15份差值合并绝对振幅q99.5。",
        "显示限幅不改变原数组；不同波包或不同色条的相同颜色不代表相同振幅。",
        "背景噪声固定，只移动信号，含噪恢复变化同时受局部噪声影响；Clean input 可辅助检查模型的位置响应。",
        "已有 main 指标在精确掩码内计算，本图展示其外接矩形，不在矩形内重新评分。", ""]
    cards = []
    for item in items:
        title = f"{item['family_id']} / packet{item['packet_index']} / {item['condition_label']}"
        windows = "；".join(f"{col['shift_seconds']:.1f}s: [{col['crop']['start_sample']},"
            f"{col['crop']['stop_sample']}) 点" for col in item["columns"])
        sat = [max(col["saturation_fraction"][r] for col in item["columns"]) for r in range(3)]
        lines += [f"## {title}", "", windows + "。",
            f"振幅限幅 ±{item['amplitude_limit']:.8g}；差值限幅 ±{item['residual_limit']:.8g}。"
            f"三行最大显示饱和比例：{sat[0]:.6f}、{sat[1]:.6f}、{sat[2]:.6f}。",
            f"[PNG]({item['png_relpath']}) · [对齐QA]({item['alignment_report']}) · "
            f"[遮挡QA]({item['collision_report']})", ""]
        cards.append(f'<h2>{html.escape(title)}</h2><a href="{item["png_relpath"]}">'
            f'<img src="{item["png_relpath"]}" alt="{html.escape(title)}" loading="lazy"></a>')
    (output / "captions.md").write_text("\n".join(lines), encoding="utf-8")
    (output / "index.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<title>E004 main 到时对比</title><style>body{max-width:1400px;margin:24px auto;font-family:Arial}'
        'img{width:100%;height:auto}</style><h1>同一波包在不同到时的 main 局部恢复对比</h1>'
        '<p>窗口跟随波包移动；各列保留实际时间。差值独立色阶，同波包五条件共享。'
        '<a href="captions.md">完整图注</a> · <a href="manifest.json">条件清单</a></p>'
        + "".join(cards) + '</html>', encoding="utf-8")


def check_output(run_dir, output):
    base._check_output(Path(run_dir).resolve(), output)
    for name in ("body_figures", "main_figures_horizontal", "main_figures_horizontal_no_boundary"):
        if output.is_relative_to((Path(__file__).parent / name).resolve()):
            raise ValueError("输出不得写入旧 main 图目录")


def verify_figures(run_dir, output_dir=DEFAULT_OUTPUT, *, expected_checkpoint_sha256=existing.EXPECTED_CHECKPOINT_SHA256):
    output = Path(output_dir).resolve()
    check_output(run_dir, output)
    sources, specs = load_specs(run_dir, expected_checkpoint_sha256)
    failures = []
    try:
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["sources"] != sources or manifest["column_titles"] != COLUMN_TITLES
                or manifest["row_titles"] != list(TITLES) or manifest["layout"] != "quantity_rows_delay_columns"):
            raise ValueError("来源或行列定义不一致")
        expected = {figure_path(s["metadata"]): s for s in specs}
        items = manifest["items"]
        if len(items) != len(expected) or {i["png_relpath"] for i in items} != set(expected):
            raise ValueError("缺失、重复或多余图表")
        for item in items:
            spec = expected[item["png_relpath"]]
            if any(item.get(k) != v for k, v in spec["metadata"].items()) or item["display_panels"] != display_panels(spec["metadata"]):
                raise ValueError("到时/选区/数组/色阶/面板映射不匹配")
            for key in ("qa_pdf", "alignment_report", "collision_report"):
                if not (output / item[key]).resolve().is_relative_to(output):
                    raise ValueError("QA 路径越界")
            png, pdf = output / item["png_relpath"], output / item["qa_pdf"]
            if (existing.sha256_file(png) != item["png_sha256"]
                    or existing._verify_png_readable(png) != (3240, 2160)
                    or item["png_size_px"] != [3240, 2160] or existing.sha256_file(pdf) != item["pdf_sha256"]):
                raise ValueError("PNG/PDF 身份或尺寸不一致")
            with Image.open(png) as im:
                if any(abs(v - 300) > .1 for v in im.info.get("dpi", (0, 0))):
                    raise ValueError("PNG DPI 不为300")
            for key in ("alignment_report", "collision_report"):
                qa = json.loads((output / item[key]).read_text(encoding="utf-8"))
                if qa["verdict"] != "PASS" or qa["summary"]["fail"] or qa["summary"]["warn"]:
                    raise ValueError("严格图面QA未通过")
                if any(qa[k] != item[k] for k in ("png_sha256", "png_size_px", "pdf_sha256")):
                    raise ValueError("QA与图片身份不一致")
                if key == "alignment_report" and not qa["text_clearance"]["passed"]:
                    raise ValueError("文字边界检查未通过")
        parser = existing._HtmlLinkParser()
        parser.feed((output / "index.html").read_text(encoding="utf-8"))
        links = parser.targets + existing._extract_markdown_links((output / "captions.md").read_text(encoding="utf-8"))
        for link in links:
            path = (output / link).resolve()
            if not path.is_relative_to(output) or not path.is_file():
                raise ValueError("图库链接缺失或越界")
        if set(output.rglob("*.png")) != {output / p for p in expected}:
            raise ValueError("PNG文件覆盖不一致")
    except (ValueError, KeyError, TypeError, OSError, AssertionError) as exc:
        failures.append(str(exc))
    result = {"passed": not failures, "num_figures": len(specs), "panel_count": len(specs) * 9, "failures": failures}
    existing._write_json_atomic(output / "acceptance.json", result)
    return result


def generate_figures(run_dir, output_dir=DEFAULT_OUTPUT, *, expected_checkpoint_sha256=existing.EXPECTED_CHECKPOINT_SHA256):
    output = Path(output_dir).resolve()
    check_output(run_dir, output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"拒绝覆盖已有交付：{output}")
    sources, specs = load_specs(run_dir, expected_checkpoint_sha256)
    output.mkdir(parents=True, exist_ok=True)
    items = []
    for spec in specs:
        items.append(render(spec, output))
        print(f"[{len(items)}/{len(specs)}] {items[-1]['png_relpath']}", flush=True)
    existing._write_json_atomic(output / "manifest.json", {"layout": "quantity_rows_delay_columns",
        "column_titles": COLUMN_TITLES, "row_titles": list(TITLES), "sources": sources, "items": items})
    write_gallery(output, items)
    result = verify_figures(run_dir, output, expected_checkpoint_sha256=expected_checkpoint_sha256)
    if not result["passed"]:
        raise RuntimeError("图表复验失败：" + "; ".join(result["failures"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT, type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = (verify_figures if args.verify_only else generate_figures)(args.run_dir, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
