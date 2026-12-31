"""Prediction verification and metric scoring for E004 SNR & position controls."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from scripts.analysis.verify_e004_controls import (
    CONDITION_IDS,
    DEFAULT_PACKAGE_DIR,
    DELAY_SPECS,
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_SELECTION_COUNT,
    REPO_ROOT,
    _write_csv_atomic,
    _write_json_atomic,
    resolve_verified_selection,
)
from scripts.inference.evaluate_das import sha256_file, verify_sha256sums_entries
from scripts.inference.predict_das import _close_mmap

INFERENCE_SEED = 20261027
DIFFUSION_STEPS = 15


def _load_package_metrics(package_dir: Path) -> tuple[Any, str]:
    """Load audited metrics.py after verifying SHA256SUMS.csv."""
    verify_sha256sums_entries(package_dir, ["metrics.py"])
    metrics_path = package_dir / "metrics.py"
    metrics_sha = sha256_file(metrics_path)
    spec = importlib.util.spec_from_file_location("v2a_package_metrics", metrics_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载数据包指标模块：{metrics_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, metrics_sha


def _shift_right_bool(arr: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return np.array(arr, dtype=bool, copy=True)
    out = np.zeros_like(arr, dtype=bool)
    out[..., shift:] = arr[..., : arr.shape[-1] - shift]
    return out


def _expected_input_name(cond_id: str, delay_id: str) -> str:
    if cond_id == "noise_only":
        return "noise_only_inputs.npy"
    return f"{cond_id}_{delay_id}_inputs.npy"


def _expected_pred_name(cond_id: str, delay_id: str) -> str:
    if cond_id == "noise_only":
        return "noise_only_predictions.npy"
    return f"{cond_id}_{delay_id}_predictions.npy"


def _fmt_opt(val: float | None, fmt: str = ".8f") -> str:
    if val is None or not np.isfinite(val):
        return ""
    return format(val, fmt)


def verify_predictions(
    run_dir: Path,
    *,
    expected_checkpoint_sha256: str | None = EXPECTED_CHECKPOINT_SHA256,
    write_report: bool = True,
) -> dict[str, Any]:
    """Verify inference_metadata.json and all 16x4=64 FP32 predictions on disk."""
    run_path = Path(run_dir).resolve()
    run_cfg = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
    selected_families, _ = resolve_verified_selection(run_path, verify_preview_arrays=True)
    expected_hw = tuple(int(v) for v in run_cfg["shape"])

    pred_dir = run_path / "predictions"
    meta_path = pred_dir / "inference_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"缺少推理元数据：{meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    failures: list[str] = []

    def _fail(msg: str) -> None:
        failures.append(msg)

    if meta.get("status") != "completed":
        _fail(f"inference_metadata status={meta.get('status')!r} != 'completed'")

    ckpt_sha = meta.get("checkpoint_sha256")
    if not ckpt_sha:
        _fail("inference_metadata 缺少 checkpoint_sha256")
    elif expected_checkpoint_sha256 and ckpt_sha != expected_checkpoint_sha256:
        _fail(f"checkpoint_sha256 不匹配：{ckpt_sha} != {expected_checkpoint_sha256}")
    if run_cfg.get("checkpoint_sha256") and ckpt_sha != run_cfg["checkpoint_sha256"]:
        _fail(f"checkpoint_sha256 与 config.json 不一致：{ckpt_sha} != {run_cfg['checkpoint_sha256']}")

    if meta.get("precision") != "fp32":
        _fail(f"precision={meta.get('precision')!r} != 'fp32'")
    if int(meta.get("diffusion_steps", -1)) != DIFFUSION_STEPS:
        _fail(f"diffusion_steps={meta.get('diffusion_steps')} != {DIFFUSION_STEPS}")
    if int(meta.get("seed", -1)) != INFERENCE_SEED:
        _fail(f"seed={meta.get('seed')} != {INFERENCE_SEED}")
    if meta.get("clip_denoised") is not False:
        _fail(f"clip_denoised={meta.get('clip_denoised')!r} != False")
    if meta.get("prediction_method") != "diffusion.p_sample_loop":
        _fail(f"prediction_method={meta.get('prediction_method')!r} != 'diffusion.p_sample_loop'")

    expected_input_names = sorted(
        {_expected_input_name(c, d) for c in CONDITION_IDS for d, _, _ in DELAY_SPECS}
    )
    records = meta.get("records", [])
    by_input_name = {rec.get("input_name"): rec for rec in records}
    if len(records) != len(expected_input_names):
        _fail(f"预测记录数 {len(records)} != {len(expected_input_names)}")

    verified_records: list[dict[str, Any]] = []
    total_predictions = 0
    for in_name in expected_input_names:
        rec = by_input_name.get(in_name)
        if rec is None:
            _fail(f"inference_metadata 缺少输入记录：{in_name}")
            continue
        in_path = run_path / "preview_inputs" / in_name
        if not in_path.is_file():
            _fail(f"缺少 preview_inputs 文件：{in_path}")
            continue
        actual_in_sha = sha256_file(in_path)
        if rec.get("input_sha256") != actual_in_sha:
            _fail(f"{in_name} input_sha256 不一致：{rec.get('input_sha256')} != {actual_in_sha}")

        pred_rel = rec.get("prediction_path", "")
        pred_path = (pred_dir / pred_rel).resolve()
        if not pred_path.is_file():
            _fail(f"缺少预测文件：{pred_path}")
            continue
        actual_pred_sha = sha256_file(pred_path)
        if rec.get("prediction_sha256") != actual_pred_sha:
            _fail(f"{pred_rel} prediction_sha256 不一致：{rec.get('prediction_sha256')} != {actual_pred_sha}")

        arr = np.load(pred_path, mmap_mode="r", allow_pickle=False)
        try:
            if arr.shape != (EXPECTED_SELECTION_COUNT, *expected_hw) or arr.dtype != np.float32:
                _fail(f"{pred_rel} 形状/类型错误：shape={arr.shape}, dtype={arr.dtype}")
            if not np.isfinite(arr).all():
                _fail(f"{pred_rel} 包含 NaN/Inf")
            total_predictions += int(arr.shape[0])
        finally:
            _close_mmap(arr)

        verified_records.append(
            {
                "input_name": in_name,
                "input_sha256": actual_in_sha,
                "prediction_path": pred_rel,
                "prediction_sha256": actual_pred_sha,
                "shape": [EXPECTED_SELECTION_COUNT, *expected_hw],
                "num_samples": EXPECTED_SELECTION_COUNT,
            }
        )

    passed = len(failures) == 0
    acceptance = {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "verified_at": dt.datetime.now().astimezone().isoformat(),
        "run_dir": str(run_path),
        "inference_metadata_sha256": sha256_file(meta_path),
        "checkpoint_sha256": ckpt_sha,
        "precision": meta.get("precision"),
        "diffusion_steps": meta.get("diffusion_steps"),
        "seed": meta.get("seed"),
        "clip_denoised": meta.get("clip_denoised"),
        "selected_families": selected_families,
        "num_files": len(verified_records),
        "total_independent_predictions": total_predictions,
        "records": verified_records,
        "failures": failures,
    }

    if write_report:
        _write_json_atomic(run_path / "verification" / "prediction_acceptance.json", acceptance)
        status_path = run_path / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
        status["inference"] = "completed" if passed else "failed"
        status["inference_updated_at"] = acceptance["verified_at"]
        status["inference_predictions_count"] = total_predictions
        _write_json_atomic(status_path, status)

    return acceptance


def score_controls(
    run_dir: Path,
    *,
    package_dir: Path | None = None,
    expected_checkpoint_sha256: str | None = EXPECTED_CHECKPOINT_SHA256,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Verify predictions and compute per_sample + paired_comparisons CSVs for selected families."""
    run_path = Path(run_dir).resolve()
    run_cfg = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
    pkg_dir = Path(package_dir or run_cfg.get("package_dir") or DEFAULT_PACKAGE_DIR).resolve()

    metrics_dir = run_path / "metrics"
    per_sample_path = metrics_dir / "per_sample.csv"
    paired_path = metrics_dir / "paired_comparisons.csv"
    if not overwrite and (per_sample_path.exists() or paired_path.exists()):
        raise FileExistsError(f"指标输出已存在，拒绝静默覆盖：{metrics_dir}")

    pred_acc = verify_predictions(
        run_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        write_report=True,
    )
    if not pred_acc["passed"]:
        raise RuntimeError(
            "预测验收未通过，停止指标计算：" + "; ".join(pred_acc["failures"][:5])
        )

    metrics_mod, metrics_sha = _load_package_metrics(pkg_dir)
    known_truth = metrics_mod.known_truth
    rms_fn = metrics_mod.rms
    ratio_fn = metrics_mod.ratio

    selected_families, selected_indices = resolve_verified_selection(run_path, verify_preview_arrays=True)

    verify_sha256sums_entries(pkg_dir, [f"families/{fid}.npz" for fid in selected_families])

    # Load manifest rows for the 4 selected families
    manifest_lookup: dict[tuple[str, str, str], dict[str, str]] = {}
    with (run_path / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            fid = row["family_id"]
            if fid not in selected_families:
                continue
            d_sec = float(row["shift_seconds"])
            delay_id = next(d_id for d_id, _, sec in DELAY_SPECS if abs(sec - d_sec) < 1e-9)
            manifest_lookup[(fid, row["condition_id"], delay_id)] = row

    pred_rec_by_input = {r["input_name"]: r for r in pred_acc["records"]}

    # Open preview_inputs, predictions, and targets once
    opened: list[Any] = []
    preview_mmaps: dict[str, np.ndarray] = {}
    pred_mmaps: dict[str, np.ndarray] = {}
    target_mmaps: dict[str, np.ndarray] = {}
    per_sample_rows: list[dict[str, Any]] = []
    # Lookup for paired comparisons: (fid, cond_id, delay_id, region) -> row dict with numeric metrics
    numeric_index: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    try:
        for rec in pred_acc["records"]:
            in_name = rec["input_name"]
            in_arr = np.load(run_path / "preview_inputs" / in_name, mmap_mode="r", allow_pickle=False)
            pr_arr = np.load(run_path / "predictions" / rec["prediction_path"], mmap_mode="r", allow_pickle=False)
            opened.extend([in_arr, pr_arr])
            preview_mmaps[in_name] = in_arr
            pred_mmaps[rec["prediction_path"]] = pr_arr

        for delay_id, _, _ in DELAY_SPECS:
            tarr = np.load(run_path / "targets" / f"clean_{delay_id}.npy", mmap_mode="r", allow_pickle=False)
            opened.append(tarr)
            target_mmaps[delay_id] = tarr

        h, w = (int(v) for v in run_cfg["shape"])
        max_delay = max(d for _, d, _ in DELAY_SPECS)
        common_len = w - max_delay
        orig_common_mask = np.zeros((h, w), dtype=bool)
        orig_common_mask[:, :common_len] = True

        for local_k, (fid, full_idx) in enumerate(zip(selected_families, selected_indices)):
            with np.load(pkg_dir / "families" / f"{fid}.npz", allow_pickle=False) as z:
                main_raw = np.array(z["main"], dtype=bool, copy=True)
                front_raw = np.array(z["front"], dtype=bool, copy=True)
                foll_raw = np.array(z["following"], dtype=bool, copy=True)

            n_packets = int(main_raw.shape[0])

            for delay_id, d_samples, d_sec in DELAY_SPECS:
                y_tgt = np.array(target_mmaps[delay_id][full_idx], dtype=np.float64, copy=True)

                # Build independent evaluation masks for this delay
                regions: list[tuple[str, np.ndarray, bool]] = []
                main_shifted = _shift_right_bool(main_raw, d_samples)
                front_shifted = _shift_right_bool(front_raw, d_samples)
                foll_common_shifted = _shift_right_bool(foll_raw & orig_common_mask[None, :, :], d_samples)

                regions.append(("main", np.any(main_shifted, axis=0), False))
                regions.append(("front", np.any(front_shifted, axis=0), False))
                regions.append(("following_common", np.any(foll_common_shifted, axis=0), False))
                for p in range(n_packets):
                    regions.append((f"packet{p}_main", main_shifted[p], False))
                    regions.append((f"packet{p}_front", front_shifted[p], False))
                    regions.append((f"packet{p}_following_common", foll_common_shifted[p], False))

                common_mask = np.zeros((h, w), dtype=bool)
                common_mask[:, d_samples : d_samples + common_len] = True
                regions.append(("common_window", common_mask, False))

                full_mask = np.ones((h, w), dtype=bool)
                regions.append(("full_record", full_mask, True))

                for cond_id in CONDITION_IDS:
                    m_row = manifest_lookup[(fid, cond_id, delay_id)]
                    in_name = _expected_input_name(cond_id, delay_id)
                    pred_name = _expected_pred_name(cond_id, delay_id)
                    rec_meta = pred_rec_by_input[in_name]

                    x_in = np.array(preview_mmaps[in_name][local_k], dtype=np.float64, copy=True)
                    p_out = np.array(pred_mmaps[pred_name][local_k], dtype=np.float64, copy=True)

                    if cond_id == "noise_only":
                        # Zero target: evaluate full_record and common_window (fixed background region)
                        for reg_name, mask, is_aux in (("full_record", full_mask, False), ("common_window", common_mask, False)):
                            x_sel = x_in[mask]
                            p_sel = p_out[mask]
                            in_rms = rms_fn(x_sel)
                            pr_rms = rms_fn(p_sel)
                            out_in_ratio = ratio_fn(pr_rms, in_rms)
                            row_out = {
                                "sample_id": m_row["sample_id"],
                                "family_id": fid,
                                "noise_bundle_id": m_row["noise_bundle_id"],
                                "condition_id": cond_id,
                                "delay_id": delay_id,
                                "shift_seconds": m_row["shift_seconds"],
                                "shift_samples": d_samples,
                                "shared_prediction": delay_id != "delay0000",
                                "region": reg_name,
                                "is_auxiliary": is_aux,
                                "valid_count": int(mask.sum()),
                                "actual_snr_db": "",
                                "input_rms": _fmt_opt(in_rms),
                                "pred_rms": _fmt_opt(pr_rms),
                                "target_rms": "0.00000000",
                                "output_input_rms_ratio": _fmt_opt(out_in_ratio),
                                "input_relative_l2": "",
                                "pred_relative_l2": "",
                                "input_gain": "",
                                "pred_gain": "",
                                "input_correlation": "",
                                "pred_correlation": "",
                                "input_rmse": _fmt_opt(in_rms),
                                "pred_rmse": _fmt_opt(pr_rms),
                                "undefined_reason": "zero_target_noise_only",
                                "input_sha256": rec_meta["input_sha256"],
                                "prediction_sha256": rec_meta["prediction_sha256"],
                                "metrics_py_sha256": metrics_sha,
                            }
                            per_sample_rows.append(row_out)
                        continue

                    for reg_name, mask, is_aux in regions:
                        in_kt = known_truth(x_in, y_tgt, mask)
                        pr_kt = known_truth(p_out, y_tgt, mask)
                        in_rms = rms_fn(x_in[mask])
                        pr_rms = rms_fn(p_out[mask])
                        tg_rms = rms_fn(y_tgt[mask])
                        out_in_ratio = ratio_fn(pr_rms, in_rms)

                        row_out = {
                            "sample_id": m_row["sample_id"],
                            "family_id": fid,
                            "noise_bundle_id": m_row["noise_bundle_id"],
                            "condition_id": cond_id,
                            "delay_id": delay_id,
                            "shift_seconds": m_row["shift_seconds"],
                            "shift_samples": d_samples,
                            "shared_prediction": False,
                            "region": reg_name,
                            "is_auxiliary": is_aux,
                            "valid_count": pr_kt["valid_count"],
                            "actual_snr_db": m_row["actual_snr_db"],
                            "input_rms": _fmt_opt(in_rms),
                            "pred_rms": _fmt_opt(pr_rms),
                            "target_rms": _fmt_opt(tg_rms),
                            "output_input_rms_ratio": _fmt_opt(out_in_ratio),
                            "input_relative_l2": _fmt_opt(in_kt["relative_l2"]),
                            "pred_relative_l2": _fmt_opt(pr_kt["relative_l2"]),
                            "input_gain": _fmt_opt(in_kt["gain"]),
                            "pred_gain": _fmt_opt(pr_kt["gain"]),
                            "input_correlation": _fmt_opt(in_kt["correlation"]),
                            "pred_correlation": _fmt_opt(pr_kt["correlation"]),
                            "input_rmse": _fmt_opt(in_kt["rmse"]),
                            "pred_rmse": _fmt_opt(pr_kt["rmse"]),
                            "undefined_reason": pr_kt["undefined_reason"] or "",
                            "input_sha256": rec_meta["input_sha256"],
                            "prediction_sha256": rec_meta["prediction_sha256"],
                            "metrics_py_sha256": metrics_sha,
                        }
                        per_sample_rows.append(row_out)
                        numeric_index[(fid, cond_id, delay_id, reg_name)] = {
                            "in_l2": in_kt["relative_l2"],
                            "pr_l2": pr_kt["relative_l2"],
                            "pr_gain": pr_kt["gain"],
                            "pr_corr": pr_kt["correlation"],
                            "pr_rmse": pr_kt["rmse"],
                            "actual_snr": float(m_row["actual_snr_db"]) if m_row["actual_snr_db"] != "" else None,
                        }
    finally:
        for mm in opened:
            _close_mmap(mm)

    # Build paired_comparisons.csv
    paired_rows: list[dict[str, Any]] = []
    base_regions = ("main", "front", "following_common", "common_window", "full_record")

    def _diff(a: float | None, b: float | None) -> str:
        if a is None or b is None:
            return ""
        return _fmt_opt(a - b)

    # Group 1: SNR conditions relative to snr15 at delay0000
    for fid in selected_families:
        for reg_name in base_regions:
            base = numeric_index[(fid, "snr15", "delay0000", reg_name)]
            for cond_id in ("snr20", "snr25", "snr30", "clean_only"):
                cur = numeric_index[(fid, cond_id, "delay0000", reg_name)]
                paired_rows.append(
                    {
                        "comparison_group": "group1_vs_snr15",
                        "family_id": fid,
                        "condition_id": cond_id,
                        "delay_id": "delay0000",
                        "baseline_condition_id": "snr15",
                        "baseline_delay_id": "delay0000",
                        "region": reg_name,
                        "baseline_pred_relative_l2": _fmt_opt(base["pr_l2"]),
                        "target_pred_relative_l2": _fmt_opt(cur["pr_l2"]),
                        "delta_pred_relative_l2": _diff(cur["pr_l2"], base["pr_l2"]),
                        "delta_pred_gain": _diff(cur["pr_gain"], base["pr_gain"]),
                        "delta_pred_correlation": _diff(cur["pr_corr"], base["pr_corr"]),
                        "delta_pred_rmse": _diff(cur["pr_rmse"], base["pr_rmse"]),
                        "delta_input_relative_l2": _diff(cur["in_l2"], base["in_l2"]),
                        "delta_actual_snr_db": _diff(cur["actual_snr"], base["actual_snr"]),
                    }
                )

    # Group 2: Delayed positions relative to delay0000 within each condition
    for fid in selected_families:
        for cond_id in ("snr15", "snr20", "snr25", "snr30", "clean_only"):
            for reg_name in base_regions:
                base = numeric_index[(fid, cond_id, "delay0000", reg_name)]
                for delay_id in ("delay0800", "delay1200"):
                    cur = numeric_index[(fid, cond_id, delay_id, reg_name)]
                    paired_rows.append(
                        {
                            "comparison_group": "group2_vs_delay0000",
                            "family_id": fid,
                            "condition_id": cond_id,
                            "delay_id": delay_id,
                            "baseline_condition_id": cond_id,
                            "baseline_delay_id": "delay0000",
                            "region": reg_name,
                            "baseline_pred_relative_l2": _fmt_opt(base["pr_l2"]),
                            "target_pred_relative_l2": _fmt_opt(cur["pr_l2"]),
                            "delta_pred_relative_l2": _diff(cur["pr_l2"], base["pr_l2"]),
                            "delta_pred_gain": _diff(cur["pr_gain"], base["pr_gain"]),
                            "delta_pred_correlation": _diff(cur["pr_corr"], base["pr_corr"]),
                            "delta_pred_rmse": _diff(cur["pr_rmse"], base["pr_rmse"]),
                            "delta_input_relative_l2": _diff(cur["in_l2"], base["in_l2"]),
                            "delta_actual_snr_db": _diff(cur["actual_snr"], base["actual_snr"]),
                        }
                    )

    _write_csv_atomic(per_sample_path, list(per_sample_rows[0].keys()), per_sample_rows)
    _write_csv_atomic(paired_path, list(paired_rows[0].keys()), paired_rows)

    return {
        "status": "completed",
        "prediction_acceptance": pred_acc,
        "per_sample_rows": len(per_sample_rows),
        "paired_comparison_rows": len(paired_rows),
        "per_sample_sha256": sha256_file(per_sample_path),
        "paired_comparisons_sha256": sha256_file(paired_path),
        "metrics_py_sha256": metrics_sha,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify predictions and compute E004 control metrics for the 4 selected families."
    )
    parser.add_argument("--run-dir", required=True, help="对照运行根目录。")
    parser.add_argument("--package-dir", default=None, help="可选，覆盖原 v2a 数据包路径。")
    parser.add_argument(
        "--expected-checkpoint-sha256",
        default=EXPECTED_CHECKPOINT_SHA256,
        help="期望的 checkpoint SHA-256；传空字符串禁用外部哈希比对。",
    )
    parser.add_argument("--overwrite", action="store_true", help="显式允许重写已有 metrics CSV。")
    args = parser.parse_args()

    res = score_controls(
        Path(args.run_dir),
        package_dir=Path(args.package_dir) if args.package_dir else None,
        expected_checkpoint_sha256=args.expected_checkpoint_sha256 or None,
        overwrite=args.overwrite,
    )
    print(
        f"Scored E004 controls: per_sample={res['per_sample_rows']}, "
        f"paired={res['paired_comparison_rows']}, "
        f"predictions={res['prediction_acceptance']['total_independent_predictions']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
