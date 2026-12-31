"""Prepare E004 SNR-strength & signal-position control datasets and verified subsets."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.analysis.verify_e004_controls import (
    CONDITION_IDS,
    DEFAULT_CHECKPOINT,
    DEFAULT_PACKAGE_DIR,
    DELAY_SPECS,
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_FAMILY_COUNT,
    FS_HZ,
    REPO_ROOT,
    SELECTION_SEED,
    SNR_SPECS,
    _read_git_head,
    _write_csv_atomic,
    _write_json_atomic,
    verify_controls_run,
)
from scripts.inference.evaluate_das import sha256_file, verify_sha256sums_entries
from scripts.inference.predict_das import _close_mmap


def shift_right(a: np.ndarray, samples: int) -> np.ndarray:
    """Non-circular right shift along the last axis with zero/False left padding."""
    if not 0 <= samples < a.shape[-1]:
        raise ValueError("shift out of range")
    out = np.zeros_like(a)
    if samples == 0:
        out[...] = a
    else:
        out[..., samples:] = a[..., :-samples]
    return out


def make_condition(
    x15: np.ndarray,
    y15: np.ndarray,
    n0: np.ndarray,
    b15: float,
    q15: float,
    condition: str,
    shift_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct float32 normalized (input, target) under frozen E004 control rules."""
    if not (np.isfinite(b15) and np.isfinite(q15) and b15 > 0 and q15 > 0):
        raise ValueError("invalid source scale")
    factors = {
        "snr15": 1.0,
        "snr20": 10.0 ** (-5.0 / 20.0),
        "snr25": 10.0 ** (-10.0 / 20.0),
        "snr30": 10.0 ** (-15.0 / 20.0),
    }
    y_shift = shift_right(np.asarray(y15, dtype=np.float32), shift_samples)
    n15 = np.asarray(n0, dtype=np.float64) * float(b15) / float(q15)
    if condition == "noise_only":
        return n15.astype(np.float32), np.zeros_like(y_shift)
    if condition == "clean_only":
        return y_shift.copy(), y_shift
    factor = factors[condition]
    if condition == "snr15" and shift_samples == 0:
        return np.array(x15, dtype=np.float32, copy=True), y_shift
    x = (y_shift.astype(np.float64) + factor * n15).astype(np.float32)
    return x, y_shift


def measured_snr_db(x: np.ndarray, y: np.ndarray, support: np.ndarray) -> float | None:
    """Measure SNR (dB) on boolean support mask from float64 saved arrays."""
    x64, y64 = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    mask = np.asarray(support, dtype=bool)
    if mask.ndim != 1 or mask.size != y64.shape[-1] or not mask.any():
        raise ValueError("invalid SNR support")
    signal_energy = np.sum(y64[:, mask] ** 2, dtype=np.float64)
    noise_energy = np.sum((x64[:, mask] - y64[:, mask]) ** 2, dtype=np.float64)
    if signal_energy <= 0 or noise_energy <= 0:
        return None
    return float(10 * np.log10(signal_energy / noise_energy))


def choose_families(all_family_ids: list[str] | tuple[str, ...]) -> list[str]:
    """Deterministically sample 4 unique families without replacement using seed 20261206."""
    ids = sorted(all_family_ids)
    if len(ids) != EXPECTED_FAMILY_COUNT or len(set(ids)) != EXPECTED_FAMILY_COUNT:
        raise ValueError(f"expected {EXPECTED_FAMILY_COUNT} unique test families")
    rng = np.random.default_rng(SELECTION_SEED)
    indices = rng.choice(len(ids), size=4, replace=False)
    return sorted(ids[int(i)] for i in indices)


def _input_rel_path(cond_id: str, delay_id: str) -> str:
    if cond_id == "noise_only":
        return "inputs/noise_only_inputs.npy"
    return f"inputs/{cond_id}_{delay_id}_inputs.npy"


def prepare_controls(
    package_dir: Path,
    output_dir: Path,
    *,
    checkpoint_path: Path | None = DEFAULT_CHECKPOINT,
    expected_checkpoint_sha256: str | None = EXPECTED_CHECKPOINT_SHA256,
    min_free_bytes: int | None = None,
) -> dict[str, Any]:
    """Generate, independently verify, and atomically publish E004 control datasets."""
    pkg_dir = Path(package_dir).resolve()
    out_dir = Path(output_dir).resolve()

    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"原数据包目录不存在：{pkg_dir}")
    if out_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{out_dir}")
    if out_dir == pkg_dir or out_dir.is_relative_to(pkg_dir):
        raise ValueError(f"输出目录不能位于原数据包目录内部：{out_dir}")

    core_rels = [
        "manifest.csv",
        "config.json",
        "family_metadata.json",
        "source_groups.json",
        "data/test_x.npy",
        "data/test_y.npy",
    ]
    sums_sha = verify_sha256sums_entries(pkg_dir, core_rels)
    if sums_sha is None:
        raise FileNotFoundError(f"原数据包缺少 SHA256SUMS.csv：{pkg_dir / 'SHA256SUMS.csv'}")

    pkg_cfg = json.loads((pkg_dir / "config.json").read_text(encoding="utf-8"))
    expected_hw = tuple(int(v) for v in pkg_cfg["shape"])
    if len(expected_hw) != 2 or expected_hw[0] <= 0 or expected_hw[1] <= 0:
        raise ValueError(f"非法数据包 shape：{pkg_cfg['shape']}")
    if expected_hw[1] <= max(d for _, d, _ in DELAY_SPECS):
        raise ValueError(f"时间长度 {expected_hw[1]} 不足以支持最大延迟 {max(d for _, d, _ in DELAY_SPECS)}")

    ckpt_sha = None
    ckpt_resolved = None
    if checkpoint_path is not None:
        ckpt_resolved = Path(checkpoint_path).resolve()
        if not ckpt_resolved.is_file():
            raise FileNotFoundError(f"checkpoint 不存在：{ckpt_resolved}")
        ckpt_sha = sha256_file(ckpt_resolved)
        if expected_checkpoint_sha256 and ckpt_sha != expected_checkpoint_sha256:
            raise ValueError(f"checkpoint SHA-256 不匹配：期望 {expected_checkpoint_sha256}，实际 {ckpt_sha}")

    with (pkg_dir / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as f:
        rows_15 = []
        for r in csv.DictReader(f):
            if r.get("split") != "test":
                continue
            snr_val = float(r["target_snr_db"])
            if snr_val.is_integer() and int(snr_val) == 15:
                rows_15.append(r)

    if len(rows_15) != EXPECTED_FAMILY_COUNT:
        raise ValueError(f"期望 {EXPECTED_FAMILY_COUNT} 个 test 15 dB 家族，实际 {len(rows_15)}")
    if len({r["family_id"] for r in rows_15}) != EXPECTED_FAMILY_COUNT:
        raise ValueError("test 15 dB 行存在重复 family_id")
    rows_15.sort(key=lambda r: r["family_id"])

    family_ids = [r["family_id"] for r in rows_15]
    fam_rels = [f"families/{fid}.npz" for fid in family_ids]
    verify_sha256sums_entries(pkg_dir, fam_rels)

    src_x = np.load(pkg_dir / "data" / "test_x.npy", mmap_mode="r", allow_pickle=False)
    src_y = np.load(pkg_dir / "data" / "test_y.npy", mmap_mode="r", allow_pickle=False)
    try:
        if src_x.shape != src_y.shape or src_x.ndim != 3 or tuple(src_x.shape[1:]) != expected_hw:
            raise ValueError(f"test_x/test_y 形状异常：{src_x.shape} vs {src_y.shape}")
        if src_x.dtype != np.float32 or src_y.dtype != np.float32:
            raise ValueError(f"期望 float32 源数组，实际 {src_x.dtype} / {src_y.dtype}")
        for r in rows_15:
            li = int(r["local_index"])
            if not 0 <= li < len(src_x):
                raise ValueError(f"{r['family_id']} 非法 local_index={li}")
            b15 = float(r["noise_scale"])
            q15 = float(r["normalization"])
            if not (np.isfinite(b15) and np.isfinite(q15) and b15 > 0.0 and q15 > 0.0):
                raise ValueError(f"{r['family_id']} 非法尺度系数 b15={b15}, q15={q15}")
    finally:
        _close_mmap(src_x)
        _close_mmap(src_y)

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if min_free_bytes is not None:
        free_bytes = shutil.disk_usage(out_dir.parent).free
        if free_bytes < min_free_bytes:
            raise RuntimeError(f"可用磁盘空间不足：free={free_bytes} < required={min_free_bytes}")

    source_hashes_before = {rel: sha256_file(pkg_dir / rel) for rel in [*core_rels, *fam_rels]}
    source_hashes_before["SHA256SUMS.csv"] = sums_sha

    stage_dir = out_dir.parent / f".tmp_{os.getpid()}_{out_dir.name}"
    if stage_dir.exists():
        raise FileExistsError(f"临时目录已存在：{stage_dir}")
    stage_dir.mkdir(parents=True, exist_ok=False)
    (stage_dir / "inputs").mkdir()
    (stage_dir / "targets").mkdir()
    (stage_dir / "preview_inputs").mkdir()
    (stage_dir / "verification").mkdir()

    _write_json_atomic(
        stage_dir / "verification" / "source_identity.json",
        {
            "captured_at": dt.datetime.now().astimezone().isoformat(),
            "package_dir": str(pkg_dir),
            "sha256sums_sha256": sums_sha,
            "checkpoint": str(ckpt_resolved) if ckpt_resolved else None,
            "checkpoint_sha256": ckpt_sha,
            "source_sha256_before": source_hashes_before,
        },
    )

    _write_json_atomic(
        stage_dir / "status.json",
        {
            "data": "in_progress",
            "inference": "pending",
            "figures": "pending",
            "updated_at": dt.datetime.now().astimezone().isoformat(),
            "stage_dir": str(stage_dir),
        },
    )

    input_rels = sorted({_input_rel_path(c, d) for c in CONDITION_IDS for d, _, _ in DELAY_SPECS})
    target_rels = [f"targets/clean_{d}.npy" for d, _, _ in DELAY_SPECS]

    src_x = np.load(pkg_dir / "data" / "test_x.npy", mmap_mode="r", allow_pickle=False)
    src_y = np.load(pkg_dir / "data" / "test_y.npy", mmap_mode="r", allow_pickle=False)
    in_mmaps: dict[str, np.memmap] = {}
    tgt_mmaps: dict[str, np.memmap] = {}
    manifest_rows: list[dict[str, Any]] = []
    family_order_entries: list[dict[str, Any]] = []

    try:
        full_shape = (EXPECTED_FAMILY_COUNT, expected_hw[0], expected_hw[1])
        for rel in input_rels:
            in_mmaps[rel] = np.lib.format.open_memmap(stage_dir / rel, mode="w+", dtype=np.float32, shape=full_shape)
        for rel in target_rels:
            tgt_mmaps[rel] = np.lib.format.open_memmap(stage_dir / rel, mode="w+", dtype=np.float32, shape=full_shape)

        for fam_idx, row in enumerate(rows_15):
            fid = row["family_id"]
            local_idx = int(row["local_index"])
            b15 = float(row["noise_scale"])
            q15 = float(row["normalization"])

            x15 = np.array(src_x[local_idx], dtype=np.float32, copy=True)
            y15 = np.array(src_y[local_idx], dtype=np.float32, copy=True)
            if not (np.isfinite(x15).all() and np.isfinite(y15).all()):
                raise ValueError(f"源样本 {fid} (local_index={local_idx}) 含 NaN/Inf")

            with np.load(pkg_dir / "families" / f"{fid}.npz", allow_pickle=False) as z:
                y_raw = np.array(z["y"], dtype=np.float32, copy=True)
                n0_raw = np.array(z["n0"], dtype=np.float32, copy=True)
                sup_raw = np.array(z["snr_support"], dtype=bool, copy=True)
                main_raw = np.array(z["main"], dtype=bool, copy=True)
                front_raw = np.array(z["front"], dtype=bool, copy=True)
                foll_raw = np.array(z["following"], dtype=bool, copy=True)
                pkt_raw = np.array(z["packet_clean"], dtype=np.float32, copy=True)

            if y_raw.shape != expected_hw or n0_raw.shape != expected_hw:
                raise ValueError(f"{fid}.npz y/n0 形状异常：{y_raw.shape}, {n0_raw.shape}")
            if not (np.isfinite(y_raw).all() and np.isfinite(n0_raw).all() and np.isfinite(pkt_raw).all()):
                raise ValueError(f"{fid}.npz 存在非有限值")

            family_order_entries.append(
                {
                    "array_index": fam_idx,
                    "family_id": fid,
                    "source_pair_id": row["pair_id"],
                    "source_local_index": local_idx,
                    "noise_bundle_id": row["noise_bundle_id"],
                    "phase_count": int(row["phase_count"]),
                    "b15": b15,
                    "q15": q15,
                }
            )

            y_raw_64 = y_raw.astype(np.float64)
            total_y_raw_energy = float(np.sum(y_raw_64 ** 2, dtype=np.float64))
            main_count = int(main_raw.sum())
            front_count = int(front_raw.sum())
            foll_count = int(foll_raw.sum())

            for delay_id, d_samples, d_sec in DELAY_SPECS:
                trel = f"targets/clean_{delay_id}.npy"
                sup_shifted = shift_right(sup_raw, d_samples)
                main_lost = main_count - int(shift_right(main_raw, d_samples).sum())
                front_lost = front_count - int(shift_right(front_raw, d_samples).sum())
                foll_lost = foll_count - int(shift_right(foll_raw, d_samples).sum())
                if main_lost != 0 or front_lost != 0:
                    raise ValueError(f"{fid} {delay_id} 主体/前缘发生意外截断：main={main_lost}, front={front_lost}")

                tail_frac = (
                    0.0
                    if d_samples == 0
                    else (
                        float(np.sum(y_raw_64[:, -d_samples:] ** 2, dtype=np.float64)) / total_y_raw_energy
                        if total_y_raw_energy > 0.0
                        else 0.0
                    )
                )

                y_target_written = False
                for cond_id in CONDITION_IDS:
                    in_rel = _input_rel_path(cond_id, delay_id)
                    if cond_id == "noise_only" and d_samples > 0:
                        actual_snr = None
                        snr_status = "not_applicable_noise_only"
                        noise_factor = 1.0
                        ref_snr = ""
                        target_kind = "zero"
                        target_path = ""
                        target_index = ""
                    else:
                        x_cond, y_cond = make_condition(x15, y15, n0_raw, b15, q15, cond_id, d_samples)
                        in_mmaps[in_rel][fam_idx] = x_cond
                        if cond_id == "noise_only":
                            actual_snr = None
                            snr_status = "not_applicable_noise_only"
                            noise_factor = 1.0
                            ref_snr = ""
                            target_kind = "zero"
                            target_path = ""
                            target_index = ""
                        elif cond_id == "clean_only":
                            if not y_target_written:
                                tgt_mmaps[trel][fam_idx] = y_cond
                                y_target_written = True
                            actual_snr = None
                            snr_status = "not_applicable_clean_only"
                            noise_factor = 0.0
                            ref_snr = ""
                            target_kind = "npy"
                            target_path = trel
                            target_index = str(fam_idx)
                        else:
                            if not y_target_written:
                                tgt_mmaps[trel][fam_idx] = y_cond
                                y_target_written = True
                            ref_snr_int, noise_factor = SNR_SPECS[cond_id]
                            ref_snr = str(ref_snr_int)
                            actual_snr = measured_snr_db(x_cond, y_cond, sup_shifted)
                            snr_status = "measured" if actual_snr is not None else "undefined_zero_energy"
                            target_kind = "npy"
                            target_path = trel
                            target_index = str(fam_idx)

                    manifest_rows.append(
                        {
                            "sample_id": f"{fid}__{cond_id}__{delay_id}",
                            "family_id": fid,
                            "source_pair_id": row["pair_id"],
                            "source_local_index": local_idx,
                            "noise_bundle_id": row["noise_bundle_id"],
                            "condition_id": cond_id,
                            "reference_snr_db": ref_snr,
                            "shift_seconds": f"{d_sec:.1f}",
                            "shift_samples": d_samples,
                            "b15": repr(b15),
                            "noise_factor": repr(noise_factor),
                            "q15": repr(q15),
                            "input_path": in_rel,
                            "input_index": fam_idx,
                            "target_kind": target_kind,
                            "target_path": target_path,
                            "target_index": target_index,
                            "family_source_path": f"families/{fid}.npz",
                            "target_shift_samples": d_samples,
                            "mask_shift_samples": d_samples,
                            "noise_shift_samples": 0,
                            "actual_snr_db": f"{actual_snr:.10f}" if actual_snr is not None else "",
                            "snr_status": snr_status,
                            "tail_clean_energy_fraction": f"{tail_frac:.12e}",
                            "main_truncated_points": main_lost,
                            "front_truncated_points": front_lost,
                            "following_truncated_points": foll_lost,
                        }
                    )

        for mm in (*in_mmaps.values(), *tgt_mmaps.values()):
            mm.flush()
    finally:
        for mm in (*in_mmaps.values(), *tgt_mmaps.values(), src_x, src_y):
            _close_mmap(mm)
        in_mmaps.clear()
        tgt_mmaps.clear()

    selected_families = choose_families(family_ids)
    fam_to_idx = {fid: idx for idx, fid in enumerate(family_ids)}
    selected_indices = [fam_to_idx[fid] for fid in selected_families]

    # Extract preview_inputs directly from the closed full input files on disk.
    for rel in input_rels:
        full_arr = np.load(stage_dir / rel, mmap_mode="r", allow_pickle=False)
        try:
            subset = np.array(full_arr[selected_indices], dtype=np.float32, copy=True)
        finally:
            _close_mmap(full_arr)
        prev_path = stage_dir / "preview_inputs" / Path(rel).name
        np.save(prev_path, subset)

    _write_json_atomic(
        stage_dir / "family_order.json",
        {"count": len(family_order_entries), "families": family_order_entries},
    )
    _write_json_atomic(
        stage_dir / "random_selection.json",
        {
            "algorithm": "sorted(ids[int(i)] for i in np.random.default_rng(20261206).choice(len(ids), size=4, replace=False))",
            "seed": SELECTION_SEED,
            "numpy_version": np.__version__,
            "candidate_count": len(family_ids),
            "candidate_family_ids": family_ids,
            "selected_indices": selected_indices,
            "selected_families": selected_families,
        },
    )
    _write_csv_atomic(stage_dir / "manifest.csv", list(manifest_rows[0].keys()), manifest_rows)
    _write_json_atomic(
        stage_dir / "config.json",
        {
            "task": "E004_control_snr_position_20261206",
            "created_at": dt.datetime.now().astimezone().isoformat(),
            "package_dir": str(pkg_dir),
            "package_dataset_id": pkg_cfg.get("dataset_id"),
            "shape": list(expected_hw),
            "fs_hz": FS_HZ,
            "dtype": "float32",
            "checkpoint": str(ckpt_resolved) if ckpt_resolved else None,
            "checkpoint_sha256": ckpt_sha,
            "inference_protocol": {
                "precision": "fp32",
                "diffusion_steps": 15,
                "seed": 20261027,
                "clip_denoised": False,
                "single_process_per_sample": True,
            },
            "conditions": list(CONDITION_IDS),
            "delays": [{"delay_id": d_id, "shift_samples": d_s, "shift_seconds": d_sec} for d_id, d_s, d_sec in DELAY_SPECS],
            "selection_seed": SELECTION_SEED,
            "selected_families": selected_families,
            "git": _read_git_head(REPO_ROOT),
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "command": " ".join(sys.argv),
            "prepare_script_sha256": sha256_file(Path(__file__).resolve()),
            "verify_script_sha256": sha256_file((REPO_ROOT / "scripts/analysis/verify_e004_controls.py").resolve()),
        },
    )

    # Independent verification before atomic publish
    report = verify_controls_run(
        pkg_dir,
        stage_dir,
        checkpoint_path=ckpt_resolved,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        write_reports=True,
    )
    if not report["passed"]:
        _write_json_atomic(
            stage_dir / "status.json",
            {
                "data": "failed",
                "inference": "pending",
                "figures": "pending",
                "updated_at": dt.datetime.now().astimezone().isoformat(),
                "stage_dir": str(stage_dir),
                "failure_count": report["counts"]["failure_count"],
            },
        )
        raise RuntimeError(
            f"独立数据验收失败（保留临时目录以供排查：{stage_dir}），共 {report['counts']['failure_count']} 项失败："
            + "; ".join(report["failures"][:5])
        )

    _write_json_atomic(
        stage_dir / "status.json",
        {
            "data": "completed",
            "inference": "pending",
            "figures": "pending",
            "updated_at": dt.datetime.now().astimezone().isoformat(),
            "data_counts": {
                "families": EXPECTED_FAMILY_COUNT,
                "logical_records": len(manifest_rows),
                "input_files": len(input_rels),
                "target_files": len(target_rels),
                "preview_input_files": len(input_rels),
                "selected_families": selected_families,
            },
            "verify_command": (
                f"{sys.executable} -B -X utf8 -m scripts.analysis.verify_e004_controls "
                f"--package-dir \"{pkg_dir}\" --run-dir \"{out_dir}\""
            ),
        },
    )
    os.replace(stage_dir, out_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare E004 SNR-strength & signal-position control datasets and verify atomically."
    )
    parser.add_argument("--package-dir", default=str(DEFAULT_PACKAGE_DIR), help="只读 v2a 数据包根目录。")
    parser.add_argument("--output-dir", required=True, help="全新对照输出目录（拒绝覆盖已有目录）。")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="固定使用的 checkpoint 路径。")
    parser.add_argument(
        "--expected-checkpoint-sha256",
        default=EXPECTED_CHECKPOINT_SHA256,
        help="期望的 checkpoint SHA-256；传空字符串禁用外部哈希比对。",
    )
    args = parser.parse_args()

    exp_sha = args.expected_checkpoint_sha256 or None
    ckpt = Path(args.checkpoint) if args.checkpoint else None
    report = prepare_controls(
        Path(args.package_dir),
        Path(args.output_dir),
        checkpoint_path=ckpt,
        expected_checkpoint_sha256=exp_sha,
    )
    print(
        f"Prepared and verified {report['counts']['families']} families "
        f"({report['counts']['logical_records']} logical records) at {args.output_dir}; "
        f"selected={report['counts']['selected_families']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
