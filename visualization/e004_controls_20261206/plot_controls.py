"""Render and verify the 24 minimalist control comparison PNGs for E004."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
from html.parser import HTMLParser
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

VIZ_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VIZ_ROOT.parents[1]
V2A_VIS_ROOT = REPO_ROOT / "visualization" / "v2a_dataset"
for _p in (REPO_ROOT, V2A_VIS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
from scripts.analysis.score_e004_controls import (  # noqa: E402
    _expected_input_name,
    _expected_pred_name,
    verify_predictions,
)
from scripts.analysis.verify_e004_controls import (  # noqa: E402
    DELAY_SPECS,
    EXPECTED_CHECKPOINT_SHA256,
    _write_json_atomic,
    resolve_verified_selection,
)
from scripts.inference.evaluate_das import sha256_file  # noqa: E402
from scripts.inference.predict_das import _close_mmap  # noqa: E402

GROUP1_CONDITIONS: tuple[tuple[str, str], ...] = (
    ("snr15", "15 dB"),
    ("snr20", "20 dB"),
    ("snr25", "25 dB"),
    ("snr30", "30 dB"),
    ("clean_only", "Clean"),
    ("noise_only", "Noise"),
)
GROUP2_CONDITIONS: tuple[tuple[str, str], ...] = (
    ("snr15", "15 dB"),
    ("snr20", "20 dB"),
    ("snr25", "25 dB"),
    ("snr30", "30 dB"),
    ("clean_only", "Clean"),
)
DELAY_LABELS: dict[str, str] = {
    "delay0000": "0.0 s",
    "delay0800": "0.8 s",
    "delay1200": "1.2 s",
}
COL_TITLES: tuple[str, str, str] = ("Input", "Prediction", "Difference")
PANEL_LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _compute_family_limit(arr_15_d0: np.ndarray) -> float:
    return common.symmetric_limit(arr_15_d0, percentile=99.5)


def _sat_fraction(arr: np.ndarray, limit: float) -> float:
    return float(np.mean(np.abs(np.asarray(arr, dtype=np.float64)) > limit))


def _array_f64_sha256(arr: np.ndarray) -> str:
    contig = np.ascontiguousarray(arr, dtype="<f8")
    return hashlib.sha256(contig.tobytes()).hexdigest()


def _verify_text_clearance(fig: Any, plot_axes: list[Any]) -> dict[str, Any]:
    """Reject text over heatmaps, clipped text, and overlapping visible labels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panels = [ax.get_window_extent(renderer) for ax in plot_axes]
    texts = []
    artists = list(fig.texts)
    for ax in fig.axes:
        artists.extend([ax.title, *ax.texts])
        for axis in (ax.xaxis, ax.yaxis):
            artists.extend([axis.label, axis.offsetText])
            # Matplotlib creates extra locator ticks outside the view that it never draws.
            for tick in axis._update_ticks():
                artists.extend([tick.label1, tick.label2])
    for artist in artists:
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        if box.width <= 0 or box.height <= 0:
            continue
        text = artist.get_text()
        if (box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.x1 or box.y1 > fig.bbox.y1):
            raise ValueError(f"文字越出画布：{text!r}")
        if any(box.overlaps(panel) for panel in panels):
            raise ValueError(f"文字遮挡波场：{text!r}")
        for prev_text, prev_box in texts:
            if box.overlaps(prev_box):
                raise ValueError(f"文字相互重叠：{prev_text!r} / {text!r}")
        texts.append((text, box))
    return {"passed": True, "text_count": len(texts), "panel_count": len(panels)}


def _render_grid_figure(
    rows: list[dict[str, Any]],
    *,
    limit_l: float,
    fs: float,
    figsize_in: tuple[float, float],
    stem_path: Path,
    qa_dir: Path,
    qa_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Render an N_rows x 3 wavefield comparison figure with shared family norm [-L, L]."""
    n_rows = len(rows)
    norm = TwoSlopeNorm(vmin=-limit_l, vcenter=0.0, vmax=limit_l)
    n_ch = rows[0]["input"].shape[0]
    x_ticks = [0, n_ch // 2, n_ch - 1]

    panel_records: list[dict[str, Any]] = []
    with plt.rc_context({**common.MINIMAL_STYLE, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig = plt.figure(figsize=figsize_in)
        gs = fig.add_gridspec(
            n_rows,
            3,
            left=0.105,
            right=0.860,
            top=0.945 if n_rows == 6 else 0.915,
            bottom=0.055 if n_rows == 6 else 0.095,
            wspace=0.09,
            hspace=0.20 if n_rows == 6 else 0.24,
        )
        axes_grid: list[list[plt.Axes]] = []
        im_ref = None

        for r_idx, row_spec in enumerate(rows):
            x_in = np.asarray(row_spec["input"], dtype=np.float64)
            p_out = np.asarray(row_spec["prediction"], dtype=np.float64)
            diff = x_in - p_out
            row_axes: list[plt.Axes] = []

            for c_idx, arr in enumerate((x_in, p_out, diff)):
                ax = fig.add_subplot(gs[r_idx, c_idx])
                row_axes.append(ax)
                letter = PANEL_LETTERS[r_idx * 3 + c_idx]
                ax.set_gid(letter)
                im = common.draw_wavefield(ax, arr, norm, fs=fs, start_sample=0, cmap=common.PREVIEW_SEISMIC)
                ax.set_xticks(x_ticks)
                common.panel_label(ax, letter)
                if r_idx == 0:
                    ax.set_title(COL_TITLES[c_idx], pad=6, color="black", fontweight="bold")
                    if c_idx == 0:
                        im_ref = im
                if r_idx < n_rows - 1:
                    ax.tick_params(bottom=False, labelbottom=False)
                else:
                    ax.set_xlabel("Channel")
                if c_idx == 0:
                    ax.set_ylabel(f"{row_spec['row_label']} | Time (s)")
                else:
                    ax.tick_params(left=False, labelleft=False)
            axes_grid.append(row_axes)

            panel_records.append(
                {
                    "row_index": r_idx,
                    "row_label": row_spec["row_label"],
                    "condition_id": row_spec["condition_id"],
                    "delay_id": row_spec["delay_id"],
                    "input_relpath": row_spec["input_relpath"],
                    "input_index": row_spec["input_index"],
                    "input_sha256": row_spec["input_sha256"],
                    "prediction_relpath": row_spec["prediction_relpath"],
                    "prediction_index": row_spec["prediction_index"],
                    "prediction_sha256": row_spec["prediction_sha256"],
                    "diff_definition": "float64(input) - float64(prediction)",
                    "diff_f64_sha256": _array_f64_sha256(diff),
                    "diff_rms": float(np.sqrt(np.mean(diff ** 2))),
                    "saturation_fraction": {
                        "input": _sat_fraction(x_in, limit_l),
                        "prediction": _sat_fraction(p_out, limit_l),
                        "diff": _sat_fraction(diff, limit_l),
                    },
                }
            )

        p_top = axes_grid[0][2].get_position()
        p_bot = axes_grid[-1][2].get_position()
        cax = fig.add_axes([0.880, p_bot.y0, 0.017, p_top.y1 - p_bot.y0], label="<colorbar>")
        cb = fig.colorbar(
            im_ref,
            cax=cax,
            orientation="vertical",
            ticks=[-limit_l, 0.0, limit_l],
            format=common.cb_fmt(limit_l),
        )
        cb.set_label("Amplitude", fontsize=7.5, labelpad=3.0)
        cb.ax.tick_params(labelsize=6.5, pad=2.0)

        # Require alignment gate explicitly (never skip silently)
        gate = common.load_alignment_gate()
        if gate is None:
            plt.close(fig)
            raise RuntimeError("未找到严格面板对齐门禁模块 audit_panel_alignment.py，拒绝跳过图面门禁。")

        common.verify_minimal_text(fig, max_title_len=36)
        stem_path.parent.mkdir(parents=True, exist_ok=True)
        qa_dir.mkdir(parents=True, exist_ok=True)
        qa_json = qa_dir / f"{qa_name}.alignment.json"
        qa_report = gate(
            fig,
            json_out=qa_json,
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=True,
            strict=True,
        )
        qa_report["text_clearance"] = _verify_text_clearance(fig, [ax for row in axes_grid for ax in row])
        png_path = stem_path.with_suffix(".png")
        fig.savefig(png_path, dpi=300)
        pdf_path = qa_dir / f"{qa_name}.pdf"
        fig.savefig(pdf_path, dpi=300)
        plt.close(fig)

        collision_script = Path(gate.__code__.co_filename).with_name("audit_figure_collisions.py")
        collision_path = qa_dir / f"{qa_name}.collision.json"
        proc = subprocess.run(
            [os.environ.get("E004_QA_PYTHON", sys.executable), "-B", str(collision_script), str(pdf_path),
             "--json-out", str(collision_path), "--strict"],
            capture_output=True, text=True, encoding="utf-8",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"文字/图形遮挡检查未通过：{qa_name}\n{proc.stdout}\n{proc.stderr}")
        image_identity = {
            "png_sha256": sha256_file(png_path),
            "png_size_px": list(_verify_png_readable(png_path)),
        }
        collision_report = json.loads(collision_path.read_text(encoding="utf-8"))
        collision_report.update(image_identity, pdf_sha256=sha256_file(pdf_path))
        _write_json_atomic(collision_path, collision_report)
        qa_report.update(image_identity, collision_report=collision_path.name, qa_pdf=pdf_path.name)
        _write_json_atomic(qa_json, qa_report)

    if qa_report is None or qa_report.get("verdict") != "PASS":
        raise AssertionError(f"图面严格对齐门禁未通过：{qa_name} -> {qa_report}")
    return qa_report, panel_records


def _write_captions_and_gallery(
    output_dir: Path,
    manifest: dict[str, Any],
) -> None:
    items = manifest["items"]
    g1_items = [it for it in items if it["group"] == "group1"]
    g2_items = [it for it in items if it["group"] == "group2"]

    lines = [
        "# E004 噪声强度与信号位置对照图注（24 张 PNG）",
        "",
        f"- 抽样家族：`{', '.join(manifest['selected_families'])}`（抽样种子 `20261206`）",
        "- 推理协议：`run_01/checkpoints/last.pt`、FP32、15 步、seed `20261027`、`clip_denoised=False`",
        "- 三列固定顺序：`Input`、`Prediction`、`Difference`；差值为 `float64(input) - float64(prediction)`。标题均为黑色加粗。",
        "- 同一家族全部 6 张图共用对称限幅 `[-L, L]`，`L = q99.5(|snr15_delay0000_input|)`，配色 `preview_seismic`。",
        "- 说明：纯噪声（`noise_only`）三个逻辑位置共用同一固定输入与预测，第一组展示一次，第二组不重复出图。",
        "",
        "## 第一组：噪声强度对照（每家族 1 张，共 4 张）",
        "",
    ]
    for it in g1_items:
        sat_max = max(max(r["saturation_fraction"].values()) for r in it["rows"])
        lines.append(
            f"- **{it['family_id']}**（[comparison.png]({it['png_relpath']})）：6 行依次为 `15 dB / 20 dB / 25 dB / 30 dB / Clean / Noise`（均位于 `0.0 s` 原位置；`Noise` 亦代表 `0.8 s / 1.2 s` 共用纯噪声对照），共 128 道、`0–10.24 s`；统一限幅 `±{it['limit_l']:.4f}`，最大面板超界比例 `{sat_max:.4f}`；对齐门禁 `{it['qa_verdict']}`（[QA]({it['qa_relpath']})）。"
        )
    lines.extend(["", "## 第二组：信号位置对照（每家族 5 张，共 20 张）", ""])
    for it in g2_items:
        sat_max = max(max(r["saturation_fraction"].values()) for r in it["rows"])
        lines.append(
            f"- **{it['family_id']} · {it['condition_id']}**（[comparison.png]({it['png_relpath']})）：3 行依次为 `0.0 s (delay0000) / 0.8 s (delay0800) / 1.2 s (delay1200)`；统一限幅 `±{it['limit_l']:.4f}`，最大面板超界比例 `{sat_max:.4f}`；对齐门禁 `{it['qa_verdict']}`（[QA]({it['qa_relpath']})）。"
        )
    (output_dir / "captions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build index.html
    def _card(it: dict[str, Any]) -> str:
        rel_png = html.escape(it["png_relpath"])
        qa_rel = html.escape(it["qa_relpath"])
        title = html.escape(f"{it['family_id']} | {it['group']}" + (f" | {it['condition_id']}" if it.get("condition_id") else ""))
        desc = html.escape(it["summary_text"])
        return (
            f'<div class="card">'
            f'<a href="{rel_png}" target="_blank"><img src="{rel_png}" loading="lazy" alt="{title}"></a>'
            f'<div class="t">{title}</div>'
            f'<div class="meta">L = ±{it["limit_l"]:.4f} | 300 dpi PNG | <a href="{qa_rel}" target="_blank">QA: {html.escape(it["qa_verdict"])}</a></div>'
            f'<div class="cap">{desc}</div>'
            f"</div>"
        )

    g1_html = "\n".join(_card(it) for it in g1_items)
    g2_html = "\n".join(_card(it) for it in g2_items)
    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>E004 噪声强度与信号位置对照图库（24 张）</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; margin: 24px auto; max-width: 1360px; padding: 0 20px; background: #f8fafc; color: #1e293b; }}
    h1 {{ font-size: 22px; margin-bottom: 6px; }}
    h2 {{ margin: 28px 0 10px; border-bottom: 2px solid #cbd5e1; padding-bottom: 6px; font-size: 17px; }}
    .meta-bar {{ color: #475569; font-size: 13.5px; margin-bottom: 16px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(480px, 1fr)); gap: 16px; }}
    .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px; }}
    .card img {{ max-width: 100%; height: auto; display: block; border: 1px solid #e2e8f0; border-radius: 4px; margin-bottom: 8px; }}
    .t {{ font-weight: 700; font-size: 14px; }}
    .meta {{ font-size: 12px; color: #475569; margin: 4px 0 6px; }}
    .cap {{ font-size: 12.5px; color: #334155; }}
  </style>
</head>
<body>
  <h1>E004 噪声强度与信号位置对照图库（24 张 PNG）</h1>
  <div class="meta-bar">
    抽样家族：<code>{html.escape(', '.join(manifest['selected_families']))}</code> &middot;
    统一色阶：每家族按完整 <code>snr15_delay0000</code> 输入 <code>q99.5(|x|)</code> 共享对称限幅 &middot;
    <a href="captions.md" target="_blank">captions.md</a> &middot;
    <a href="manifest.json" target="_blank">manifest.json</a>
  </div>
  <h2>第一组：噪声强度对照（4 张）</h2>
  <div class="grid">{g1_html}</div>
  <h2>第二组：信号位置对照（20 张）</h2>
  <div class="grid">{g2_html}</div>
</body>
</html>
"""
    (output_dir / "index.html").write_text(html_doc, encoding="utf-8")


class _HtmlLinkParser(HTMLParser):
    """Collect href/src attribute targets from gallery HTML."""

    def __init__(self) -> None:
        super().__init__()
        self.targets: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for attr, val in attrs:
            if attr in ("href", "src") and val is not None:
                self.targets.append(val.strip())


def _extract_markdown_links(text: str) -> list[str]:
    return [m.group(1).strip() for m in re.finditer(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", text)]


def _verify_png_readable(png_path: Path) -> tuple[int, int]:
    """Decode PNG structure and full raster pixels to ensure non-corrupt readable image."""
    with Image.open(png_path) as im:
        if im.format != "PNG":
            raise ValueError(f"非 PNG 格式：{im.format}")
        im.verify()
    with Image.open(png_path) as im:
        im.load()
        width, height = im.size
        arr = np.asarray(im)
    if width < 100 or height < 100 or arr.ndim < 2 or arr.size == 0 or float(arr.std()) <= 0.0:
        raise ValueError(f"PNG 像素内容异常：size=({width}, {height}), std={float(arr.std()):.3e}")
    return width, height


def verify_figures(run_dir: Path, figures_dir: Path) -> dict[str, Any]:
    """Independently verify 24 PNGs, pixel decoding, links, coverage, shared limits, diffs, and QA."""
    run_path = Path(run_dir).resolve()
    fig_root = Path(figures_dir).resolve()
    viz_boundary = fig_root.parent if fig_root.name == "figures" else fig_root
    manifest_path = fig_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少图表 manifest.json：{manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest.get("items", [])

    failures: list[str] = []

    def _fail(msg: str) -> None:
        failures.append(msg)

    selected_families: list[str] = []
    selected_indices: list[int] = []
    try:
        selected_families, selected_indices = resolve_verified_selection(run_path, verify_preview_arrays=True)
    except Exception as exc:
        _fail(f"抽样家族与索引映射核验失败：{exc}")
        rand_sel = json.loads((run_path / "random_selection.json").read_text(encoding="utf-8"))
        selected_families = list(rand_sel.get("selected_families", []))
        selected_indices = list(rand_sel.get("selected_indices", []))

    fam_to_full_idx = dict(zip(selected_families, selected_indices))
    fam_to_local_k = {fid: k for k, fid in enumerate(selected_families)}

    if manifest.get("selected_families") != selected_families:
        _fail(f"manifest selected_families={manifest.get('selected_families')} != {selected_families}")
    if len(items) != 24:
        _fail(f"图表总数应为 24，实际 {len(items)}")

    # Build expected condition/figure coverage map
    expected_specs: dict[tuple[str, str, str | None], dict[str, Any]] = {}
    g1_row_specs = [(cond_id, "delay0000") for cond_id, _ in GROUP1_CONDITIONS]
    for fid in selected_families:
        expected_specs[("group1", fid, None)] = {
            "png_relpath": f"group1/{fid}/comparison.png",
            "rows": g1_row_specs,
        }
        for cond_id, _ in GROUP2_CONDITIONS:
            expected_specs[("group2", fid, cond_id)] = {
                "png_relpath": f"group2/{fid}/{cond_id}/comparison.png",
                "rows": [(cond_id, delay_id) for delay_id, _, _ in DELAY_SPECS],
            }

    expected_png_rels = {spec["png_relpath"] for spec in expected_specs.values()}
    disk_png_rels: set[str] = set()
    for sub in ("group1", "group2"):
        sub_dir = fig_root / sub
        if not sub_dir.is_dir():
            _fail(f"缺少目录：{sub_dir}")
            continue
        for fpath in sub_dir.rglob("*"):
            if not fpath.is_file():
                continue
            if fpath.suffix.lower() != ".png":
                _fail(f"发现非 PNG 文件：{fpath}")
            else:
                disk_png_rels.add(fpath.relative_to(fig_root).as_posix())
    if disk_png_rels != expected_png_rels:
        missing_pngs = sorted(expected_png_rels - disk_png_rels)
        extra_pngs = sorted(disk_png_rels - expected_png_rels)
        if missing_pngs:
            _fail(f"磁盘缺少预期 PNG：{missing_pngs}")
        if extra_pngs:
            _fail(f"磁盘存在多余 PNG：{extra_pngs}")

    full_15_d0 = np.load(run_path / "inputs" / "snr15_delay0000_inputs.npy", mmap_mode="r", allow_pickle=False)
    opened_mmaps: list[Any] = [full_15_d0]
    array_cache: dict[Path, np.ndarray] = {}
    family_limits_seen: dict[str, set[float]] = {fid: set() for fid in selected_families}
    seen_keys: set[tuple[str, str, str | None]] = set()
    expected_qa_rels: set[str] = set()

    try:
        for it in items:
            key = (it.get("group"), it.get("family_id"), it.get("condition_id"))
            if key in seen_keys:
                _fail(f"manifest 存在重复图项：{key}")
                continue
            seen_keys.add(key)
            exp_spec = expected_specs.get(key)
            if exp_spec is None:
                _fail(f"manifest 包含非预期图项：{key}")
                continue
            if it.get("png_relpath") != exp_spec["png_relpath"]:
                _fail(f"{key} png_relpath={it.get('png_relpath')!r} != {exp_spec['png_relpath']!r}")

            fid = str(it["family_id"])
            png_path = (fig_root / exp_spec["png_relpath"]).resolve()
            if not png_path.is_file():
                _fail(f"缺少 PNG：{png_path}")
            else:
                siblings = [p for p in png_path.parent.iterdir() if p.is_file()]
                if len(siblings) != 1:
                    _fail(f"叶子目录非单图：{png_path.parent} ({len(siblings)} files)")
                try:
                    size_px = list(_verify_png_readable(png_path))
                    if sha256_file(png_path) != it.get("png_sha256"):
                        _fail(f"PNG SHA-256 与条件清单不一致：{exp_spec['png_relpath']}")
                    if size_px != it.get("png_size_px"):
                        _fail(f"PNG 像素尺寸与条件清单不一致：{exp_spec['png_relpath']}")
                except Exception as exc:
                    _fail(f"PNG 解码/可读性校验失败 ({exp_spec['png_relpath']})：{exc}")

            qa_rel = str(it.get("qa_relpath", ""))
            expected_qa_rels.add(qa_rel)
            qa_path = (fig_root / qa_rel).resolve()
            if not qa_rel or not qa_path.is_file():
                _fail(f"缺少 QA 报告：{qa_path}")
            else:
                qa = json.loads(qa_path.read_text(encoding="utf-8"))
                if qa.get("verdict") != "PASS" or int(qa.get("summary", {}).get("fail", -1)) != 0:
                    _fail(f"QA 门禁未通过：{qa_path}")
                if qa.get("text_clearance", {}).get("passed") is not True:
                    _fail(f"文字边界与面板遮挡检查未通过：{qa_path}")
                if any(qa.get(k) != it.get(k) for k in ("png_sha256", "png_size_px")):
                    _fail(f"QA 与 PNG 身份不一致：{qa_path}")
                collision_path = qa_path.parent / str(qa.get("collision_report", ""))
                pdf_path = qa_path.parent / str(qa.get("qa_pdf", ""))
                if not collision_path.is_file() or not pdf_path.is_file():
                    _fail(f"缺少遮挡检查报告或 QA PDF：{qa_path}")
                else:
                    collision = json.loads(collision_path.read_text(encoding="utf-8"))
                    if (collision.get("verdict") != "PASS"
                            or collision.get("summary", {}).get("fail") != 0
                            or collision.get("summary", {}).get("warn") != 0):
                        _fail(f"遮挡检查未通过：{collision_path}")
                    if (any(collision.get(k) != it.get(k) for k in ("png_sha256", "png_size_px"))
                            or collision.get("pdf_sha256") != sha256_file(pdf_path)):
                        _fail(f"遮挡检查与图像身份不一致：{collision_path}")

            if fid in fam_to_full_idx:
                exp_limit = _compute_family_limit(full_15_d0[fam_to_full_idx[fid]])
                got_limit = float(it["limit_l"])
                if abs(got_limit - exp_limit) > 1e-12:
                    _fail(f"{it['png_relpath']} 限幅 L ({got_limit}) != 家族完整 15dB q99.5 ({exp_limit})")
                family_limits_seen.setdefault(fid, set()).add(got_limit)

            got_rows = it.get("rows", [])
            exp_rows = exp_spec["rows"]
            if len(got_rows) != len(exp_rows):
                _fail(f"{exp_spec['png_relpath']} 行数 {len(got_rows)} != {len(exp_rows)}")
                continue

            local_k = fam_to_local_k.get(fid)
            for row, (exp_cond, exp_delay) in zip(got_rows, exp_rows):
                if row.get("condition_id") != exp_cond or row.get("delay_id") != exp_delay:
                    _fail(
                        f"{exp_spec['png_relpath']} row {row.get('row_index')} 条件 ({row.get('condition_id')}, {row.get('delay_id')}) != ({exp_cond}, {exp_delay})"
                    )
                exp_in_rel = f"preview_inputs/{_expected_input_name(exp_cond, exp_delay)}"
                exp_pr_rel = f"predictions/{_expected_pred_name(exp_cond, exp_delay)}"
                if row.get("input_relpath") != exp_in_rel or row.get("prediction_relpath") != exp_pr_rel:
                    _fail(f"{exp_spec['png_relpath']} row {row.get('row_index')} 输入/预测路径不匹配")
                    continue
                if local_k is not None and (row.get("input_index") != local_k or row.get("prediction_index") != local_k):
                    _fail(f"{exp_spec['png_relpath']} row {row.get('row_index')} 样本索引 != {local_k}")
                    continue

                in_p = (run_path / exp_in_rel).resolve()
                pr_p = (run_path / exp_pr_rel).resolve()
                if not in_p.is_file() or not pr_p.is_file():
                    _fail(f"缺少面板源文件：{in_p} / {pr_p}")
                    continue
                if sha256_file(in_p) != row.get("input_sha256"):
                    _fail(f"{exp_spec['png_relpath']} row {row.get('row_index')} input_sha256 不一致")
                if sha256_file(pr_p) != row.get("prediction_sha256"):
                    _fail(f"{exp_spec['png_relpath']} row {row.get('row_index')} prediction_sha256 不一致")

                if in_p not in array_cache:
                    arr = np.load(in_p, mmap_mode="r", allow_pickle=False)
                    opened_mmaps.append(arr)
                    array_cache[in_p] = arr
                if pr_p not in array_cache:
                    arr = np.load(pr_p, mmap_mode="r", allow_pickle=False)
                    opened_mmaps.append(arr)
                    array_cache[pr_p] = arr

                x_in = np.asarray(array_cache[in_p][row["input_index"]], dtype=np.float64)
                p_out = np.asarray(array_cache[pr_p][row["prediction_index"]], dtype=np.float64)
                recomp_diff = x_in - p_out
                if _array_f64_sha256(recomp_diff) != row["diff_f64_sha256"]:
                    _fail(f"{it['png_relpath']} row {row['row_index']} diff 哈希复算不匹配")

        missing_keys = set(expected_specs.keys()) - seen_keys
        if missing_keys:
            _fail(f"manifest 缺少预期图项：{sorted(str(k) for k in missing_keys)}")

        for fid, lims in family_limits_seen.items():
            if len(lims) != 1:
                _fail(f"{fid} 6 张图未统一色阶：{lims}")
    finally:
        for mm in opened_mmaps:
            _close_mmap(mm)

    # Verify captions.md and index.html links exist, stay within bounds, and cover all 24 PNGs & QA files
    def _check_doc_links(doc_name: str, raw_targets: list[str]) -> None:
        if not raw_targets:
            _fail(f"{doc_name} 未解析到任何链接")
            return
        resolved_rels: set[str] = set()
        for raw_t in raw_targets:
            clean_t = raw_t.split("#", 1)[0].strip()
            if not clean_t:
                _fail(f"{doc_name} 存在空链接：{raw_t!r}")
                continue
            if "://" in clean_t:
                _fail(f"{doc_name} 包含非本地链接：{raw_t!r}")
                continue
            resolved = (fig_root / clean_t).resolve()
            if not resolved.is_relative_to(viz_boundary.resolve()):
                _fail(f"{doc_name} 链接越出图库目录：{raw_t!r}")
                continue
            if not resolved.is_file():
                _fail(f"{doc_name} 失效链接：{raw_t!r}")
                continue
            resolved_rels.add(clean_t)
        for png_rel in expected_png_rels:
            if png_rel not in resolved_rels:
                _fail(f"{doc_name} 缺少图链接：{png_rel}")
        for qa_rel in expected_qa_rels:
            if qa_rel and qa_rel not in resolved_rels:
                _fail(f"{doc_name} 缺少 QA 链接：{qa_rel}")

    captions_path = fig_root / "captions.md"
    if not captions_path.is_file():
        _fail(f"缺少：{captions_path}")
    else:
        _check_doc_links("captions.md", _extract_markdown_links(captions_path.read_text(encoding="utf-8")))

    index_path = fig_root / "index.html"
    if not index_path.is_file():
        _fail(f"缺少：{index_path}")
    else:
        parser = _HtmlLinkParser()
        parser.feed(index_path.read_text(encoding="utf-8"))
        _check_doc_links("index.html", parser.targets)

    passed = len(failures) == 0
    acceptance = {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "verified_at": dt.datetime.now().astimezone().isoformat(),
        "run_dir": str(run_path),
        "figures_dir": str(fig_root),
        "num_figures": len(items),
        "group1_count": sum(1 for it in items if it.get("group") == "group1"),
        "group2_count": sum(1 for it in items if it.get("group") == "group2"),
        "family_limits": {fid: sorted(lims)[0] for fid, lims in family_limits_seen.items() if lims},
        "failures": failures,
    }
    _write_json_atomic(run_path / "verification" / "figure_acceptance.json", acceptance)
    status_path = run_path / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    status["figures"] = "completed" if passed else "failed"
    status["figures_updated_at"] = acceptance["verified_at"]
    status["figures_count"] = len(items)
    _write_json_atomic(status_path, status)
    return acceptance


def generate_control_figures(
    run_dir: Path,
    output_dir: Path,
    *,
    expected_checkpoint_sha256: str | None = EXPECTED_CHECKPOINT_SHA256,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate all 24 control comparison PNGs, QA reports, gallery, and verification."""
    run_path = Path(run_dir).resolve()
    fig_root = Path(output_dir).resolve()
    qa_dir = fig_root.parent / "qa" if fig_root.name == "figures" else fig_root / "qa"

    if not overwrite and ((fig_root / "manifest.json").exists() or (fig_root / "group1").exists() or (fig_root / "group2").exists()):
        raise FileExistsError(f"图像目录已存在内容，拒绝静默覆盖：{fig_root}")

    pred_acc = verify_predictions(
        run_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        write_report=True,
    )
    if not pred_acc["passed"]:
        raise RuntimeError("预测验收未通过，无法生成图像：" + "; ".join(pred_acc["failures"][:5]))

    run_cfg = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
    fs = float(run_cfg.get("fs_hz", 400.0))
    selected_families, selected_indices = resolve_verified_selection(run_path, verify_preview_arrays=True)

    full_15_d0 = np.load(run_path / "inputs" / "snr15_delay0000_inputs.npy", mmap_mode="r", allow_pickle=False)
    opened: list[Any] = [full_15_d0]
    in_mmaps: dict[str, np.ndarray] = {}
    pr_mmaps: dict[str, np.ndarray] = {}
    in_hashes: dict[str, str] = {}
    pr_hashes: dict[str, str] = {}
    items: list[dict[str, Any]] = []

    try:
        for rec in pred_acc["records"]:
            in_name = rec["input_name"]
            pr_name = rec["prediction_path"]
            in_p = run_path / "preview_inputs" / in_name
            pr_p = run_path / "predictions" / pr_name
            in_arr = np.load(in_p, mmap_mode="r", allow_pickle=False)
            pr_arr = np.load(pr_p, mmap_mode="r", allow_pickle=False)
            opened.extend([in_arr, pr_arr])
            in_mmaps[in_name] = in_arr
            pr_mmaps[pr_name] = pr_arr
            in_hashes[in_name] = sha256_file(in_p)
            pr_hashes[pr_name] = sha256_file(pr_p)

        common.apply_minimal_style()

        for local_k, (fid, full_idx) in enumerate(zip(selected_families, selected_indices)):
            limit_l = _compute_family_limit(full_15_d0[full_idx])

            # Group 1: 6 rows (15/20/25/30 dB, clean_only, noise_only) at delay0000
            g1_rows: list[dict[str, Any]] = []
            for cond_id, label in GROUP1_CONDITIONS:
                in_name = _expected_input_name(cond_id, "delay0000")
                pr_name = _expected_pred_name(cond_id, "delay0000")
                g1_rows.append(
                    {
                        "row_label": label,
                        "condition_id": cond_id,
                        "delay_id": "delay0000",
                        "input": in_mmaps[in_name][local_k],
                        "prediction": pr_mmaps[pr_name][local_k],
                        "input_relpath": f"preview_inputs/{in_name}",
                        "input_index": local_k,
                        "input_sha256": in_hashes[in_name],
                        "prediction_relpath": f"predictions/{pr_name}",
                        "prediction_index": local_k,
                        "prediction_sha256": pr_hashes[pr_name],
                    }
                )

            g1_stem = fig_root / "group1" / fid / "comparison"
            qa_name_g1 = f"group1_{fid}"
            qa_rep_g1, g1_panel_meta = _render_grid_figure(
                g1_rows,
                limit_l=limit_l,
                fs=fs,
                figsize_in=(7.4, 9.6),
                stem_path=g1_stem,
                qa_dir=qa_dir,
                qa_name=qa_name_g1,
            )
            items.append(
                {
                    "group": "group1",
                    "family_id": fid,
                    "condition_id": None,
                    "png_relpath": f"group1/{fid}/comparison.png",
                    "qa_relpath": f"../qa/{qa_name_g1}.alignment.json" if fig_root.name == "figures" else f"qa/{qa_name_g1}.alignment.json",
                    "qa_verdict": qa_rep_g1["verdict"],
                    "png_sha256": qa_rep_g1["png_sha256"],
                    "png_size_px": qa_rep_g1["png_size_px"],
                    "limit_l": limit_l,
                    "rows": g1_panel_meta,
                    "summary_text": "第一组噪声强度对照（0.0 s 原位置：15/20/25/30 dB、Clean、Noise；Noise 与 0.8/1.2 s 共用）。",
                }
            )

            # Group 2: 5 conditions x 3 delays
            for cond_id, label in GROUP2_CONDITIONS:
                g2_rows: list[dict[str, Any]] = []
                for delay_id, _, _ in DELAY_SPECS:
                    in_name = _expected_input_name(cond_id, delay_id)
                    pr_name = _expected_pred_name(cond_id, delay_id)
                    g2_rows.append(
                        {
                            "row_label": DELAY_LABELS[delay_id],
                            "condition_id": cond_id,
                            "delay_id": delay_id,
                            "input": in_mmaps[in_name][local_k],
                            "prediction": pr_mmaps[pr_name][local_k],
                            "input_relpath": f"preview_inputs/{in_name}",
                            "input_index": local_k,
                            "input_sha256": in_hashes[in_name],
                            "prediction_relpath": f"predictions/{pr_name}",
                            "prediction_index": local_k,
                            "prediction_sha256": pr_hashes[pr_name],
                        }
                    )

                g2_stem = fig_root / "group2" / fid / cond_id / "comparison"
                qa_name_g2 = f"group2_{fid}_{cond_id}"
                qa_rep_g2, g2_panel_meta = _render_grid_figure(
                    g2_rows,
                    limit_l=limit_l,
                    fs=fs,
                    figsize_in=(7.4, 5.2),
                    stem_path=g2_stem,
                    qa_dir=qa_dir,
                    qa_name=qa_name_g2,
                )
                items.append(
                    {
                        "group": "group2",
                        "family_id": fid,
                        "condition_id": cond_id,
                        "png_relpath": f"group2/{fid}/{cond_id}/comparison.png",
                        "qa_relpath": f"../qa/{qa_name_g2}.alignment.json" if fig_root.name == "figures" else f"qa/{qa_name_g2}.alignment.json",
                        "qa_verdict": qa_rep_g2["verdict"],
                        "png_sha256": qa_rep_g2["png_sha256"],
                        "png_size_px": qa_rep_g2["png_size_px"],
                        "limit_l": limit_l,
                        "rows": g2_panel_meta,
                        "summary_text": f"第二组信号位置对照（{label}：0.0 s、0.8 s、1.2 s；背景噪声不随信号移动）。",
                    }
                )
    finally:
        for mm in opened:
            _close_mmap(mm)

    manifest = {
        "script": "visualization/e004_controls_20261206/plot_controls.py",
        "generated_at": dt.datetime.now().astimezone().isoformat(),
        "run_dir": str(run_path),
        "selected_families": selected_families,
        "num_figures": len(items),
        "colorbar_rule": "per-family q99.5(abs(full snr15_delay0000 input)), shared across all 6 figures and all 3 columns [-L, L]",
        "cmap": "preview_seismic",
        "items": items,
    }
    _write_json_atomic(fig_root / "manifest.json", manifest)
    _write_captions_and_gallery(fig_root, manifest)

    fig_acc = verify_figures(run_path, fig_root)
    if not fig_acc["passed"]:
        raise RuntimeError("图像验收未通过：" + "; ".join(fig_acc["failures"][:5]))
    return fig_acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and verify 24 E004 control comparison PNGs.")
    parser.add_argument("--run-dir", required=True, help="对照运行根目录。")
    parser.add_argument("--output-dir", default=str(VIZ_ROOT / "figures"), help="图表输出根目录。")
    parser.add_argument(
        "--expected-checkpoint-sha256",
        default=EXPECTED_CHECKPOINT_SHA256,
        help="期望的 checkpoint SHA-256；传空字符串禁用外部哈希比对。",
    )
    parser.add_argument("--overwrite", action="store_true", help="显式允许重新覆盖已有图表。")
    parser.add_argument("--verify-only", action="store_true", help="仅重验已有图表、链接与条件覆盖。")
    args = parser.parse_args()

    if args.verify_only:
        acc = verify_figures(Path(args.run_dir), Path(args.output_dir))
        print(
            f"Verified {acc['num_figures']} figures ({acc['status']}), failures={len(acc['failures'])}",
            flush=True,
        )
        if not acc["passed"]:
            for err in acc["failures"][:20]:
                print(f"[FAIL] {err}", file=sys.stderr)
            raise SystemExit(1)
        return

    acc = generate_control_figures(
        Path(args.run_dir),
        Path(args.output_dir),
        expected_checkpoint_sha256=args.expected_checkpoint_sha256 or None,
        overwrite=args.overwrite,
    )
    print(
        f"Generated and verified {acc['num_figures']} figures "
        f"(group1={acc['group1_count']}, group2={acc['group2_count']}) at {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
