"""Independent full-dataset verifier for E004 SNR & signal-position controls.

Reads original read-only v2a source files and generated control arrays/manifests
from disk, recomputing expectations via direct array slicing and algebraic
formulas without importing production construction helpers.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.inference.evaluate_das import sha256_file, verify_sha256sums_entries
from scripts.inference.predict_das import _close_mmap

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACKAGE_DIR = (
    REPO_ROOT.parent / "261023_Yuqing_Resshift_expertiment" / "DAS-Data" / "das_semisynthetic_v2a"
)
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "outputs"
    / "experiments"
    / "E004"
    / "remote_run01_20261204"
    / "outputs"
    / "experiments"
    / "E004"
    / "run_01"
    / "checkpoints"
    / "last.pt"
)
EXPECTED_CHECKPOINT_SHA256 = "c260d61f93dfc66372f0c6fdc9fea3d0b90fbbde0d78f3e2ac82d9efd4577a1e"

EXPECTED_FAMILY_COUNT = 96
EXPECTED_SELECTION_COUNT = 4
SELECTION_SEED = 20261206
FS_HZ = 400.0

DELAY_SPECS: tuple[tuple[str, int, float], ...] = (
    ("delay0000", 0, 0.0),
    ("delay0800", 320, 0.8),
    ("delay1200", 480, 1.2),
)
SNR_SPECS: dict[str, tuple[int, float]] = {
    "snr15": (15, 1.0),
    "snr20": (20, 10.0 ** (-5.0 / 20.0)),
    "snr25": (25, 10.0 ** (-10.0 / 20.0)),
    "snr30": (30, 10.0 ** (-15.0 / 20.0)),
}
CONDITION_IDS: tuple[str, ...] = ("snr15", "snr20", "snr25", "snr30", "clean_only", "noise_only")
REQUIRED_MANIFEST_COLS: tuple[str, ...] = (
    "sample_id",
    "family_id",
    "source_pair_id",
    "source_local_index",
    "noise_bundle_id",
    "condition_id",
    "reference_snr_db",
    "shift_seconds",
    "shift_samples",
    "b15",
    "noise_factor",
    "q15",
    "input_path",
    "input_index",
    "target_kind",
    "target_path",
    "target_index",
    "family_source_path",
    "target_shift_samples",
    "mask_shift_samples",
    "noise_shift_samples",
    "actual_snr_db",
    "snr_status",
    "tail_clean_energy_fraction",
)

FLOAT_RTOL = 1e-6
FLOAT_ATOL = 1e-6
GROUP1_SNR_TOL_DB = 1e-4
GROUP2_SNR_RECOMPUTE_TOL_DB = 1e-6


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_csv_atomic(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _read_git_head(repo_root: Path) -> dict[str, Any]:
    head_path = repo_root / ".git" / "HEAD"
    if not head_path.is_file():
        return {"head": None, "ref": None}
    raw = head_path.read_text(encoding="utf-8").strip()
    if raw.startswith("ref: "):
        ref = raw[5:].strip()
        ref_file = repo_root / ".git" / ref
        commit = ref_file.read_text(encoding="utf-8").strip() if ref_file.is_file() else None
        return {"head": commit, "ref": ref}
    return {"head": raw, "ref": None}


def _direct_shift_slice_2d(src: np.ndarray, shift: int) -> np.ndarray:
    """Independent right-shift expectation without calling production shift_right."""
    if shift == 0:
        return np.array(src, copy=True)
    out = np.zeros_like(src)
    out[:, shift:] = src[:, : src.shape[1] - shift]
    return out


def _direct_shift_slice_1d(src: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return np.array(src, copy=True)
    out = np.zeros_like(src)
    out[shift:] = src[: src.shape[0] - shift]
    return out


def _direct_shift_slice_3d(src: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return np.array(src, copy=True)
    out = np.zeros_like(src)
    out[:, :, shift:] = src[:, :, : src.shape[2] - shift]
    return out


def _independent_snr_db(x_arr: np.ndarray, y_arr: np.ndarray, sup_mask: np.ndarray) -> float | None:
    x64 = np.asarray(x_arr, dtype=np.float64)
    y64 = np.asarray(y_arr, dtype=np.float64)
    mask = np.asarray(sup_mask, dtype=bool)
    if mask.ndim != 1 or mask.size != y64.shape[-1] or not mask.any():
        raise ValueError("Invalid snr_support mask")
    sig_e = float(np.sum(y64[:, mask] ** 2, dtype=np.float64))
    noise_e = float(np.sum((x64[:, mask] - y64[:, mask]) ** 2, dtype=np.float64))
    if sig_e <= 0.0 or noise_e <= 0.0:
        return None
    return float(10.0 * np.log10(sig_e / noise_e))


def _expected_input_rel(cond_id: str, delay_id: str) -> str:
    if cond_id == "noise_only":
        return "inputs/noise_only_inputs.npy"
    return f"inputs/{cond_id}_{delay_id}_inputs.npy"


def resolve_verified_selection(
    run_dir: Path,
    *,
    verify_preview_arrays: bool = True,
) -> tuple[list[str], list[int]]:
    """Verify family_order, random_selection, manifest indices, and preview slice alignment."""
    run_path = Path(run_dir).resolve()
    fam_order_path = run_path / "family_order.json"
    rand_path = run_path / "random_selection.json"
    manifest_path = run_path / "manifest.csv"
    if not fam_order_path.is_file():
        raise FileNotFoundError(f"缺少 family_order.json：{fam_order_path}")
    if not rand_path.is_file():
        raise FileNotFoundError(f"缺少 random_selection.json：{rand_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少 manifest.csv：{manifest_path}")

    fam_order = json.loads(fam_order_path.read_text(encoding="utf-8"))
    order_items = fam_order.get("families", [])
    if len(order_items) != EXPECTED_FAMILY_COUNT:
        raise ValueError(f"family_order.json 数量应为 {EXPECTED_FAMILY_COUNT}，实际 {len(order_items)}")

    family_ids: list[str] = []
    for idx, item in enumerate(order_items):
        if item.get("array_index") != idx:
            raise ValueError(f"family_order[{idx}] array_index={item.get('array_index')!r} != {idx}")
        fid = item.get("family_id")
        if not isinstance(fid, str) or not fid:
            raise ValueError(f"family_order[{idx}] 缺少有效 family_id：{fid!r}")
        family_ids.append(fid)

    if len(set(family_ids)) != EXPECTED_FAMILY_COUNT or family_ids != sorted(family_ids):
        raise ValueError("family_order.json family_id 未排序或存在重复")

    rand_sel = json.loads(rand_path.read_text(encoding="utf-8"))
    if rand_sel.get("seed") != SELECTION_SEED:
        raise ValueError(f"random_selection.json seed 错误：{rand_sel.get('seed')!r}")
    if rand_sel.get("candidate_count") != EXPECTED_FAMILY_COUNT:
        raise ValueError(f"random_selection.json candidate_count 错误：{rand_sel.get('candidate_count')!r}")
    if rand_sel.get("candidate_family_ids") != family_ids:
        raise ValueError("random_selection.json candidate_family_ids 与 family_order.json 不一致")

    rng = np.random.default_rng(SELECTION_SEED)
    exp_indices = sorted(int(i) for i in rng.choice(EXPECTED_FAMILY_COUNT, size=EXPECTED_SELECTION_COUNT, replace=False))
    exp_families = [family_ids[i] for i in exp_indices]

    got_indices = rand_sel.get("selected_indices")
    got_families = rand_sel.get("selected_families")
    if got_indices != exp_indices:
        raise ValueError(f"random_selection.json selected_indices={got_indices!r} != {exp_indices!r}")
    if got_families != exp_families:
        raise ValueError(f"random_selection.json selected_families={got_families!r} != {exp_families!r}")
    if [family_ids[i] for i in got_indices] != got_families:
        raise ValueError("selected_indices 与 selected_families 映射不一致")

    fam_to_idx = dict(zip(exp_families, exp_indices))
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            fid = row.get("family_id", "")
            if fid not in fam_to_idx:
                continue
            exp_idx = fam_to_idx[fid]
            if int(row["input_index"]) != exp_idx:
                raise ValueError(f"manifest {row.get('sample_id')} input_index={row['input_index']} != {exp_idx}")
            if row.get("target_kind") == "npy" and int(row["target_index"]) != exp_idx:
                raise ValueError(f"manifest {row.get('sample_id')} target_index={row['target_index']} != {exp_idx}")

    if verify_preview_arrays:
        expected_input_rels = sorted(
            {_expected_input_rel(cond_id, delay_id) for cond_id in CONDITION_IDS for delay_id, _, _ in DELAY_SPECS}
        )
        for rel in expected_input_rels:
            full_path = run_path / rel
            prev_path = run_path / "preview_inputs" / Path(rel).name
            if not full_path.is_file():
                raise FileNotFoundError(f"缺少完整输入文件：{full_path}")
            if not prev_path.is_file():
                raise FileNotFoundError(f"缺少子集输入文件：{prev_path}")
            full_arr = np.load(full_path, mmap_mode="r", allow_pickle=False)
            prev_arr = np.load(prev_path, mmap_mode="r", allow_pickle=False)
            try:
                if prev_arr.shape[0] != EXPECTED_SELECTION_COUNT or prev_arr.shape[1:] != full_arr.shape[1:]:
                    raise ValueError(f"{prev_path.name} 形状 {prev_arr.shape} 与 {full_path.name} {full_arr.shape} 不匹配")
                for k, fam_idx in enumerate(exp_indices):
                    if not np.array_equal(prev_arr[k], full_arr[fam_idx]):
                        raise ValueError(f"{prev_path.name}[{k}] 与 {full_path.name}[{fam_idx}] ({exp_families[k]}) 不一致")
            finally:
                _close_mmap(full_arr)
                _close_mmap(prev_arr)

    return exp_families, exp_indices


def verify_controls_run(
    package_dir: Path,
    run_dir: Path,
    *,
    checkpoint_path: Path | None = None,
    expected_checkpoint_sha256: str | None = EXPECTED_CHECKPOINT_SHA256,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Run full Section 5 independent verification on a generated control directory."""
    pkg_dir = Path(package_dir).resolve()
    run_path = Path(run_dir).resolve()
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"原数据包目录不存在：{pkg_dir}")
    if not run_path.is_dir():
        raise FileNotFoundError(f"运行目录不存在：{run_path}")

    failures: list[str] = []

    def _record_fail(msg: str) -> None:
        failures.append(msg)

    # 1. Verify source files via SHA256SUMS.csv
    core_source_rels = [
        "manifest.csv",
        "config.json",
        "family_metadata.json",
        "source_groups.json",
        "data/test_x.npy",
        "data/test_y.npy",
    ]
    sums_sha = verify_sha256sums_entries(pkg_dir, core_source_rels)
    if sums_sha is None:
        raise FileNotFoundError(f"数据包缺少 SHA256SUMS.csv：{pkg_dir / 'SHA256SUMS.csv'}")

    pkg_cfg = json.loads((pkg_dir / "config.json").read_text(encoding="utf-8"))
    expected_hw = tuple(int(v) for v in pkg_cfg["shape"])
    if len(expected_hw) != 2 or expected_hw[0] <= 0 or expected_hw[1] <= 0:
        raise ValueError(f"非法数据包 shape：{pkg_cfg['shape']}")

    # Read source manifest (test split, target_snr_db=15)
    with (pkg_dir / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as f:
        raw_rows = list(csv.DictReader(f))
    rows_15 = []
    for r in raw_rows:
        if r.get("split") != "test":
            continue
        snr_val = float(r["target_snr_db"])
        if snr_val.is_integer() and int(snr_val) == 15:
            rows_15.append(r)

    if len(rows_15) != EXPECTED_FAMILY_COUNT:
        raise ValueError(f"期望 {EXPECTED_FAMILY_COUNT} 条 test 15 dB 记录，实际 {len(rows_15)}")
    fam_ids_raw = [r["family_id"] for r in rows_15]
    if len(set(fam_ids_raw)) != EXPECTED_FAMILY_COUNT:
        raise ValueError("原 manifest 中 test 15 dB 存在重复 family_id")
    rows_15.sort(key=lambda r: r["family_id"])
    expected_family_ids = [r["family_id"] for r in rows_15]

    # Verify all 96 family NPZ files against SHA256SUMS.csv
    fam_rels = [f"families/{fid}.npz" for fid in expected_family_ids]
    verify_sha256sums_entries(pkg_dir, fam_rels)

    # Check checkpoint identity if provided or recorded in config.json
    run_cfg_path = run_path / "config.json"
    if not run_cfg_path.is_file():
        raise FileNotFoundError(f"缺少 config.json：{run_cfg_path}")
    run_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8"))

    ckpt_to_check = checkpoint_path
    if ckpt_to_check is None and run_cfg.get("checkpoint"):
        ckpt_candidate = Path(run_cfg["checkpoint"])
        if not ckpt_candidate.is_absolute():
            ckpt_candidate = (REPO_ROOT / ckpt_candidate).resolve()
        if ckpt_candidate.is_file():
            ckpt_to_check = ckpt_candidate

    actual_ckpt_sha = None
    if ckpt_to_check is not None:
        ckpt_resolved = Path(ckpt_to_check).resolve()
        if not ckpt_resolved.is_file():
            raise FileNotFoundError(f"checkpoint 不存在：{ckpt_resolved}")
        actual_ckpt_sha = sha256_file(ckpt_resolved)
        if expected_checkpoint_sha256 and actual_ckpt_sha != expected_checkpoint_sha256:
            raise ValueError(
                f"checkpoint SHA-256 不匹配：期望 {expected_checkpoint_sha256}，实际 {actual_ckpt_sha}"
            )
        if run_cfg.get("checkpoint_sha256") and run_cfg["checkpoint_sha256"] != actual_ckpt_sha:
            _record_fail(
                f"run config.json checkpoint_sha256 ({run_cfg['checkpoint_sha256']}) != actual ({actual_ckpt_sha})"
            )

    # Check pre-generation source identity if present
    src_id_path = run_path / "verification" / "source_identity.json"
    source_hashes_after = {rel: sha256_file(pkg_dir / rel) for rel in [*core_source_rels, *fam_rels]}
    source_hashes_after["SHA256SUMS.csv"] = sums_sha
    if src_id_path.is_file():
        prev_src = json.loads(src_id_path.read_text(encoding="utf-8"))
        prev_hashes = prev_src.get("source_sha256_before", {})
        for rel, h_after in source_hashes_after.items():
            if rel in prev_hashes and prev_hashes[rel] != h_after:
                _record_fail(f"源文件哈希在生成后发生变化：{rel} ({prev_hashes[rel]} -> {h_after})")

    # 2. Check family_order.json & random_selection.json
    fam_order_path = run_path / "family_order.json"
    if not fam_order_path.is_file():
        raise FileNotFoundError(f"缺少 family_order.json：{fam_order_path}")
    fam_order = json.loads(fam_order_path.read_text(encoding="utf-8"))
    order_items = fam_order.get("families", [])
    if len(order_items) != EXPECTED_FAMILY_COUNT:
        _record_fail(f"family_order.json 数量应为 {EXPECTED_FAMILY_COUNT}，实际 {len(order_items)}")
    for idx, (exp_row, got_item) in enumerate(zip(rows_15, order_items)):
        if got_item.get("array_index") != idx:
            _record_fail(f"family_order[{idx}] array_index={got_item.get('array_index')!r} != {idx}")
        if got_item.get("family_id") != exp_row["family_id"]:
            _record_fail(f"family_order[{idx}] family_id 不匹配：{got_item.get('family_id')} != {exp_row['family_id']}")
        if got_item.get("source_pair_id") != exp_row["pair_id"]:
            _record_fail(f"family_order[{idx}] source_pair_id 不匹配")
        if int(got_item.get("source_local_index", -1)) != int(exp_row["local_index"]):
            _record_fail(f"family_order[{idx}] source_local_index 不匹配")

    rand_path = run_path / "random_selection.json"
    if not rand_path.is_file():
        raise FileNotFoundError(f"缺少 random_selection.json：{rand_path}")
    rand_sel = json.loads(rand_path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(SELECTION_SEED)
    exp_sel_indices_raw = rng.choice(EXPECTED_FAMILY_COUNT, size=EXPECTED_SELECTION_COUNT, replace=False)
    exp_sel_indices = sorted(int(i) for i in exp_sel_indices_raw)
    exp_sel_families = [expected_family_ids[i] for i in exp_sel_indices]
    if rand_sel.get("seed") != SELECTION_SEED:
        _record_fail(f"random_selection.json seed 错误：{rand_sel.get('seed')}")
    if rand_sel.get("candidate_count") != EXPECTED_FAMILY_COUNT:
        _record_fail(f"random_selection.json candidate_count 错误：{rand_sel.get('candidate_count')}")
    if rand_sel.get("selected_indices") != exp_sel_indices:
        _record_fail(f"random_selection.json selected_indices={rand_sel.get('selected_indices')} != {exp_sel_indices}")
    if rand_sel.get("selected_families") != exp_sel_families:
        _record_fail(f"random_selection.json selected_families={rand_sel.get('selected_families')} != {exp_sel_families}")
    if rand_sel.get("candidate_family_ids") != expected_family_ids:
        _record_fail("random_selection.json candidate_family_ids 与排序后 96 家族不一致")

    # 3. Check RUN/manifest.csv
    run_manifest_path = run_path / "manifest.csv"
    if not run_manifest_path.is_file():
        raise FileNotFoundError(f"缺少 manifest.csv：{run_manifest_path}")
    with run_manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        manifest_cols = list(reader.fieldnames or [])
        manifest_rows = list(reader)
    missing_cols = [c for c in REQUIRED_MANIFEST_COLS if c not in manifest_cols]
    if missing_cols:
        _record_fail(f"manifest.csv 缺少必需字段：{missing_cols}")
    expected_logical_count = EXPECTED_FAMILY_COUNT * len(CONDITION_IDS) * len(DELAY_SPECS)
    if len(manifest_rows) != expected_logical_count:
        _record_fail(f"manifest.csv 行数应为 {expected_logical_count}，实际 {len(manifest_rows)}")

    manifest_by_key: dict[tuple[str, str, int], dict[str, str]] = {}
    seen_sample_ids: set[str] = set()
    for row in manifest_rows:
        sid = row["sample_id"]
        if sid in seen_sample_ids:
            _record_fail(f"manifest.csv 存在重复 sample_id：{sid}")
        seen_sample_ids.add(sid)
        key = (row["family_id"], row["condition_id"], int(row["shift_samples"]))
        if key in manifest_by_key:
            _record_fail(f"manifest.csv 存在重复逻辑键：{key}")
        manifest_by_key[key] = row

    # 4. Open source test_x / test_y and all output arrays
    src_x_arr = np.load(pkg_dir / "data" / "test_x.npy", mmap_mode="r", allow_pickle=False)
    src_y_arr = np.load(pkg_dir / "data" / "test_y.npy", mmap_mode="r", allow_pickle=False)
    opened_mmaps: list[Any] = [src_x_arr, src_y_arr]
    input_arrays: dict[str, np.ndarray] = {}
    target_arrays: dict[str, np.ndarray] = {}
    preview_arrays: dict[str, np.ndarray] = {}
    output_file_hashes: dict[str, str] = {}

    try:
        if src_x_arr.shape != src_y_arr.shape or src_x_arr.ndim != 3 or tuple(src_x_arr.shape[1:]) != expected_hw:
            raise ValueError(f"原数组形状异常：test_x={src_x_arr.shape}, test_y={src_y_arr.shape}, expected_hw={expected_hw}")

        expected_input_rels = sorted(
            {_expected_input_rel(cond_id, delay_id) for cond_id in CONDITION_IDS for delay_id, _, _ in DELAY_SPECS}
        )
        for rel in expected_input_rels:
            fpath = run_path / rel
            if not fpath.is_file():
                raise FileNotFoundError(f"缺少完整输入文件：{fpath}")
            arr = np.load(fpath, mmap_mode="r", allow_pickle=False)
            opened_mmaps.append(arr)
            if arr.shape != (EXPECTED_FAMILY_COUNT, *expected_hw) or arr.dtype != np.float32:
                _record_fail(f"{rel} 形状/类型错误：shape={arr.shape}, dtype={arr.dtype}")
            if not np.isfinite(arr).all():
                _record_fail(f"{rel} 存在非有限值 NaN/Inf")
            input_arrays[rel] = arr
            output_file_hashes[rel] = sha256_file(fpath)

            prev_rel = "preview_inputs/" + Path(rel).name
            prev_path = run_path / prev_rel
            if not prev_path.is_file():
                raise FileNotFoundError(f"缺少子集输入文件：{prev_path}")
            parr = np.load(prev_path, mmap_mode="r", allow_pickle=False)
            opened_mmaps.append(parr)
            if parr.shape != (EXPECTED_SELECTION_COUNT, *expected_hw) or parr.dtype != np.float32:
                _record_fail(f"{prev_rel} 形状/类型错误：shape={parr.shape}, dtype={parr.dtype}")
            if not np.isfinite(parr).all():
                _record_fail(f"{prev_rel} 存在非有限值 NaN/Inf")
            for k, fam_idx in enumerate(exp_sel_indices):
                if not np.array_equal(parr[k], arr[fam_idx]):
                    _record_fail(f"{prev_rel}[{k}] 与 {rel}[{fam_idx}] 不一致")
            preview_arrays[prev_rel] = parr
            output_file_hashes[prev_rel] = sha256_file(prev_path)

        for delay_id, _, _ in DELAY_SPECS:
            trel = f"targets/clean_{delay_id}.npy"
            tpath = run_path / trel
            if not tpath.is_file():
                raise FileNotFoundError(f"缺少干净目标文件：{tpath}")
            tarr = np.load(tpath, mmap_mode="r", allow_pickle=False)
            opened_mmaps.append(tarr)
            if tarr.shape != (EXPECTED_FAMILY_COUNT, *expected_hw) or tarr.dtype != np.float32:
                _record_fail(f"{trel} 形状/类型错误：shape={tarr.shape}, dtype={tarr.dtype}")
            if not np.isfinite(tarr).all():
                _record_fail(f"{trel} 存在非有限值 NaN/Inf")
            target_arrays[trel] = tarr
            output_file_hashes[trel] = sha256_file(tpath)

        for meta_rel in ("manifest.csv", "family_order.json", "random_selection.json", "config.json"):
            output_file_hashes[meta_rel] = sha256_file(run_path / meta_rel)

        # 5. Family-by-family, delay-by-delay, condition-by-condition independent verification
        sample_check_rows: list[dict[str, Any]] = []
        snr_check_rows: list[dict[str, Any]] = []

        max_mixture_abs_err = {"value": -1.0, "family_id": None, "condition_id": None, "delay_id": None}
        max_fixed_noise_abs_err = {"value": -1.0, "family_id": None, "condition_id": None, "delay_id": None}
        max_group1_snr_dev = {"value": -1.0, "family_id": None, "condition_id": None}
        max_group2_snr_recompute_dev = {"value": -1.0, "family_id": None, "condition_id": None, "delay_id": None}
        max_tail_energy_err = {"value": -1.0, "family_id": None, "delay_id": None}

        n_w = expected_hw[1]
        for fam_idx, src_row in enumerate(rows_15):
            fid = src_row["family_id"]
            local_idx = int(src_row["local_index"])
            if not 0 <= local_idx < len(src_x_arr):
                _record_fail(f"{fid} source_local_index 越界：{local_idx}")
                continue
            b15 = float(src_row["noise_scale"])
            q15 = float(src_row["normalization"])
            if not (np.isfinite(b15) and np.isfinite(q15) and b15 > 0.0 and q15 > 0.0):
                _record_fail(f"{fid} 存在非正或非有限 b15/q15：b15={b15}, q15={q15}")
                continue

            x15 = np.array(src_x_arr[local_idx], dtype=np.float32, copy=True)
            y15 = np.array(src_y_arr[local_idx], dtype=np.float32, copy=True)
            if not (np.isfinite(x15).all() and np.isfinite(y15).all()):
                _record_fail(f"源数组 {fid} (local_index={local_idx}) 含 NaN/Inf")
                continue

            with np.load(pkg_dir / "families" / f"{fid}.npz", allow_pickle=False) as z:
                y_raw = np.array(z["y"], dtype=np.float32, copy=True)
                n0_raw = np.array(z["n0"], dtype=np.float32, copy=True)
                sup_raw = np.array(z["snr_support"], dtype=bool, copy=True)
                main_raw = np.array(z["main"], dtype=bool, copy=True)
                front_raw = np.array(z["front"], dtype=bool, copy=True)
                foll_raw = np.array(z["following"], dtype=bool, copy=True)
                pkt_raw = np.array(z["packet_clean"], dtype=np.float32, copy=True)

            if y_raw.shape != expected_hw or n0_raw.shape != expected_hw:
                _record_fail(f"{fid}.npz y/n0 形状错误：{y_raw.shape}, {n0_raw.shape}")
                continue

            y_raw_64 = y_raw.astype(np.float64)
            n0_64 = n0_raw.astype(np.float64)
            total_y_raw_energy = float(np.sum(y_raw_64 ** 2, dtype=np.float64))
            main_orig_count = int(main_raw.sum())
            front_orig_count = int(front_raw.sum())
            foll_orig_count = int(foll_raw.sum())

            for delay_id, d_samples, d_sec in DELAY_SPECS:
                trel = f"targets/clean_{delay_id}.npy"
                y_saved = np.array(target_arrays[trel][fam_idx], dtype=np.float32, copy=True)
                y15_exp = _direct_shift_slice_2d(y15, d_samples)
                y_raw_shifted = _direct_shift_slice_2d(y_raw, d_samples)
                y_raw_norm_exp = (y_raw_shifted.astype(np.float64) / q15).astype(np.float32)

                target_exact_ok = bool(np.array_equal(y_saved, y15_exp))
                if d_samples > 0 and np.any(y_saved[:, :d_samples] != 0.0):
                    target_exact_ok = False
                if not target_exact_ok:
                    _record_fail(f"{fid} {delay_id} 目标与原 y15 独立切片不精确相等或前端非零")

                target_raw_ok = bool(np.allclose(y_saved, y_raw_norm_exp, rtol=FLOAT_RTOL, atol=FLOAT_ATOL))
                if not target_raw_ok:
                    _record_fail(f"{fid} {delay_id} 目标与原尺度 y/q15 浮点对应超差")

                if d_samples == 0:
                    exp_tail_frac = 0.0
                else:
                    exp_tail_frac = (
                        float(np.sum(y_raw_64[:, -d_samples:] ** 2, dtype=np.float64)) / total_y_raw_energy
                        if total_y_raw_energy > 0.0
                        else 0.0
                    )

                sup_shifted = _direct_shift_slice_1d(sup_raw, d_samples)
                main_shifted = _direct_shift_slice_3d(main_raw, d_samples)
                front_shifted = _direct_shift_slice_3d(front_raw, d_samples)
                foll_shifted = _direct_shift_slice_3d(foll_raw, d_samples)
                pkt_shifted = _direct_shift_slice_3d(pkt_raw, d_samples)

                main_lost = main_orig_count - int(main_shifted.sum())
                front_lost = front_orig_count - int(front_shifted.sum())
                foll_lost = foll_orig_count - int(foll_shifted.sum())
                pkt_slice_ok = (
                    (d_samples == 0 and np.array_equal(pkt_shifted, pkt_raw))
                    or (
                        d_samples > 0
                        and not np.any(pkt_shifted[:, :, :d_samples] != 0.0)
                        and np.array_equal(pkt_shifted[:, :, d_samples:], pkt_raw[:, :, : n_w - d_samples])
                    )
                )
                windows_ok = (main_lost == 0) and (front_lost == 0) and pkt_slice_ok
                if main_lost != 0:
                    _record_fail(f"{fid} {delay_id} main 窗口发生截断：丢失 {main_lost} 点")
                if front_lost != 0:
                    _record_fail(f"{fid} {delay_id} front 窗口发生截断：丢失 {front_lost} 点")
                if not pkt_slice_ok:
                    _record_fail(f"{fid} {delay_id} packet_clean 独立切片核对失败")

                for cond_id in CONDITION_IDS:
                    m_row = manifest_by_key.get((fid, cond_id, d_samples))
                    if m_row is None:
                        _record_fail(f"manifest 缺失逻辑记录：({fid}, {cond_id}, {d_samples})")
                        continue

                    # Metadata & index checks
                    exp_in_rel = _expected_input_rel(cond_id, delay_id)
                    if m_row["input_path"] != exp_in_rel or int(m_row["input_index"]) != fam_idx:
                        _record_fail(f"{m_row['sample_id']} input_path/index 错误：{m_row['input_path']}[{m_row['input_index']}]")
                    if int(m_row["noise_shift_samples"]) != 0:
                        _record_fail(f"{m_row['sample_id']} noise_shift_samples 必须为 0")
                    if int(m_row["target_shift_samples"]) != d_samples or int(m_row["mask_shift_samples"]) != d_samples:
                        _record_fail(f"{m_row['sample_id']} target/mask shift_samples 不一致")
                    if float(m_row["b15"]) != b15 or float(m_row["q15"]) != q15:
                        _record_fail(f"{m_row['sample_id']} b15/q15 与原 manifest 不一致")
                    if m_row["source_pair_id"] != src_row["pair_id"] or int(m_row["source_local_index"]) != local_idx:
                        _record_fail(f"{m_row['sample_id']} source_pair_id/local_index 不一致")
                    if m_row["noise_bundle_id"] != src_row["noise_bundle_id"]:
                        _record_fail(f"{m_row['sample_id']} noise_bundle_id 不一致")

                    # Check manifest tail_clean_energy_fraction & following_truncated_points
                    man_tail = float(m_row["tail_clean_energy_fraction"])
                    tail_err = abs(man_tail - exp_tail_frac)
                    if tail_err > max_tail_energy_err["value"]:
                        max_tail_energy_err = {"value": tail_err, "family_id": fid, "delay_id": delay_id}
                    if tail_err > 1e-12:
                        _record_fail(f"{m_row['sample_id']} tail_clean_energy_fraction 偏差 {tail_err}")
                    if "following_truncated_points" in m_row and m_row["following_truncated_points"] != "":
                        if int(m_row["following_truncated_points"]) != foll_lost:
                            _record_fail(
                                f"{m_row['sample_id']} following_truncated_points ({m_row['following_truncated_points']}) != {foll_lost}"
                            )
                    if "main_truncated_points" in m_row and m_row["main_truncated_points"] != "":
                        if int(m_row["main_truncated_points"]) != 0:
                            _record_fail(f"{m_row['sample_id']} main_truncated_points 非零")
                    if "front_truncated_points" in m_row and m_row["front_truncated_points"] != "":
                        if int(m_row["front_truncated_points"]) != 0:
                            _record_fail(f"{m_row['sample_id']} front_truncated_points 非零")

                    x_saved = np.array(input_arrays[exp_in_rel][fam_idx], dtype=np.float32, copy=True)
                    baseline_ok = True
                    mix_err = 0.0
                    noise_err = 0.0
                    cond_ok = True

                    if cond_id == "noise_only":
                        if m_row["target_kind"] != "zero" or m_row["target_path"] != "":
                            _record_fail(f"{m_row['sample_id']} noise_only target_kind/target_path 错误")
                        if m_row["reference_snr_db"] != "" or m_row["actual_snr_db"] != "":
                            _record_fail(f"{m_row['sample_id']} noise_only SNR 字段应为空")
                        exp_noise_32 = (n0_64 * b15 / q15).astype(np.float32)
                        mix_err = float(np.max(np.abs(x_saved.astype(np.float64) - exp_noise_32.astype(np.float64))))
                        noise_err = float(np.max(np.abs(x_saved.astype(np.float64) - (n0_64 * b15 / q15))))
                        cond_ok = bool(np.allclose(x_saved, exp_noise_32, rtol=FLOAT_RTOL, atol=FLOAT_ATOL))
                        if not cond_ok:
                            _record_fail(f"{m_row['sample_id']} noise_only 与 b15*n0/q15 超差 (max={mix_err})")
                        snr_check_rows.append(
                            {
                                "sample_id": m_row["sample_id"],
                                "family_id": fid,
                                "condition_id": cond_id,
                                "group": "noise_only",
                                "shift_samples": d_samples,
                                "target_snr_db": "",
                                "recorded_actual_snr_db": "",
                                "recomputed_snr_db": "",
                                "deviation_db": "",
                                "passed": cond_ok,
                                "status_reason": m_row["snr_status"] or "not_applicable_noise_only",
                            }
                        )
                    elif cond_id == "clean_only":
                        if m_row["target_kind"] != "npy" or m_row["target_path"] != trel or int(m_row["target_index"]) != fam_idx:
                            _record_fail(f"{m_row['sample_id']} clean_only target_path/index 错误")
                        if m_row["reference_snr_db"] != "" or m_row["actual_snr_db"] != "":
                            _record_fail(f"{m_row['sample_id']} clean_only SNR 字段应为空")
                        cond_ok = bool(np.array_equal(x_saved, y_saved))
                        mix_err = float(np.max(np.abs(x_saved.astype(np.float64) - y_saved.astype(np.float64))))
                        if not cond_ok:
                            _record_fail(f"{m_row['sample_id']} clean_only 输入与目标不精确相等 (max={mix_err})")
                        snr_check_rows.append(
                            {
                                "sample_id": m_row["sample_id"],
                                "family_id": fid,
                                "condition_id": cond_id,
                                "group": "clean_only",
                                "shift_samples": d_samples,
                                "target_snr_db": "",
                                "recorded_actual_snr_db": "",
                                "recomputed_snr_db": "",
                                "deviation_db": "",
                                "passed": cond_ok,
                                "status_reason": m_row["snr_status"] or "not_applicable_clean_only",
                            }
                        )
                    else:
                        if m_row["target_kind"] != "npy" or m_row["target_path"] != trel or int(m_row["target_index"]) != fam_idx:
                            _record_fail(f"{m_row['sample_id']} target_path/index 错误")
                        target_snr_db, exp_factor = SNR_SPECS[cond_id]
                        if int(float(m_row["reference_snr_db"])) != target_snr_db:
                            _record_fail(f"{m_row['sample_id']} reference_snr_db 错误")
                        if abs(float(m_row["noise_factor"]) - exp_factor) > 1e-12:
                            _record_fail(f"{m_row['sample_id']} noise_factor ({m_row['noise_factor']}) != {exp_factor}")

                        if cond_id == "snr15" and d_samples == 0:
                            baseline_ok = bool(np.array_equal(x_saved, x15) and np.array_equal(y_saved, y15))
                            if not baseline_ok:
                                _record_fail(f"{m_row['sample_id']} 15 dB 原位置基线与源 test_x/test_y 不精确相等")

                        exp_noise_64 = exp_factor * n0_64 * b15 / q15
                        exp_mix_32 = (y15_exp.astype(np.float64) + exp_noise_64).astype(np.float32)
                        mix_err = float(np.max(np.abs(x_saved.astype(np.float64) - exp_mix_32.astype(np.float64))))
                        mix_ok = bool(np.allclose(x_saved, exp_mix_32, rtol=FLOAT_RTOL, atol=FLOAT_ATOL))
                        if not mix_ok:
                            _record_fail(f"{m_row['sample_id']} 混合输入与独立期望超差 (max={mix_err})")

                        actual_noise_64 = x_saved.astype(np.float64) - y_saved.astype(np.float64)
                        noise_err = float(np.max(np.abs(actual_noise_64 - exp_noise_64)))
                        noise_ok = bool(np.allclose(actual_noise_64, exp_noise_64, rtol=FLOAT_RTOL, atol=FLOAT_ATOL))
                        if not noise_ok:
                            _record_fail(f"{m_row['sample_id']} 固定背景噪声检查超差 (max={noise_err})")

                        if mix_err > max_mixture_abs_err["value"]:
                            max_mixture_abs_err = {
                                "value": mix_err,
                                "family_id": fid,
                                "condition_id": cond_id,
                                "delay_id": delay_id,
                            }
                        if noise_err > max_fixed_noise_abs_err["value"]:
                            max_fixed_noise_abs_err = {
                                "value": noise_err,
                                "family_id": fid,
                                "condition_id": cond_id,
                                "delay_id": delay_id,
                            }

                        recomp_snr = _independent_snr_db(x_saved, y_saved, sup_shifted)
                        rec_snr_str = m_row["actual_snr_db"]
                        if recomp_snr is None or rec_snr_str == "":
                            snr_ok = False
                            dev_db = float("nan")
                            _record_fail(f"{m_row['sample_id']} SNR 复算或记录缺失")
                        else:
                            rec_snr = float(rec_snr_str)
                            recomp_dev = abs(recomp_snr - rec_snr)
                            if recomp_dev > max_group2_snr_recompute_dev["value"]:
                                max_group2_snr_recompute_dev = {
                                    "value": recomp_dev,
                                    "family_id": fid,
                                    "condition_id": cond_id,
                                    "delay_id": delay_id,
                                }
                            if d_samples == 0:
                                dev_db = abs(recomp_snr - float(target_snr_db))
                                if dev_db > max_group1_snr_dev["value"]:
                                    max_group1_snr_dev = {"value": dev_db, "family_id": fid, "condition_id": cond_id}
                                snr_ok = (dev_db <= GROUP1_SNR_TOL_DB) and (recomp_dev <= GROUP2_SNR_RECOMPUTE_TOL_DB)
                                if not snr_ok:
                                    _record_fail(
                                        f"{m_row['sample_id']} 第一组 SNR 偏差超限：target={target_snr_db}, recomp={recomp_snr:.8f}, dev={dev_db:.3e}"
                                    )
                            else:
                                dev_db = recomp_dev
                                snr_ok = recomp_dev <= GROUP2_SNR_RECOMPUTE_TOL_DB
                                if not snr_ok:
                                    _record_fail(
                                        f"{m_row['sample_id']} 第二组 SNR 与记录值不一致：recorded={rec_snr:.8f}, recomp={recomp_snr:.8f}"
                                    )

                        snr_check_rows.append(
                            {
                                "sample_id": m_row["sample_id"],
                                "family_id": fid,
                                "condition_id": cond_id,
                                "group": "group1_snr" if d_samples == 0 else "group2_shifted_snr",
                                "shift_samples": d_samples,
                                "target_snr_db": target_snr_db,
                                "recorded_actual_snr_db": rec_snr_str,
                                "recomputed_snr_db": f"{recomp_snr:.10f}" if recomp_snr is not None else "",
                                "deviation_db": f"{dev_db:.6e}" if np.isfinite(dev_db) else "",
                                "passed": snr_ok,
                                "status_reason": "within_tolerance" if snr_ok else "snr_tolerance_exceeded",
                            }
                        )
                        cond_ok = baseline_ok and mix_ok and noise_ok and snr_ok

                    row_ok = target_exact_ok and target_raw_ok and windows_ok and cond_ok
                    sample_check_rows.append(
                        {
                            "sample_id": m_row["sample_id"],
                            "family_id": fid,
                            "condition_id": cond_id,
                            "shift_samples": d_samples,
                            "baseline_exact_ok": baseline_ok,
                            "target_exact_ok": target_exact_ok,
                            "target_raw_ok": target_raw_ok,
                            "windows_ok": windows_ok,
                            "main_truncated_points": main_lost,
                            "front_truncated_points": front_lost,
                            "following_truncated_points": foll_lost,
                            "tail_clean_energy_fraction": f"{exp_tail_frac:.12e}",
                            "max_mixture_abs_err": f"{mix_err:.6e}",
                            "max_fixed_noise_abs_err": f"{noise_err:.6e}",
                            "passed": row_ok,
                        }
                    )
    finally:
        for mm in opened_mmaps:
            _close_mmap(mm)

    passed = len(failures) == 0
    acceptance = {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "verified_at": dt.datetime.now().astimezone().isoformat(),
        "package_dir": str(pkg_dir),
        "run_dir": str(run_path),
        "checkpoint_sha256": actual_ckpt_sha,
        "expected_checkpoint_sha256": expected_checkpoint_sha256,
        "source_sha256sums_sha256": sums_sha,
        "git": _read_git_head(REPO_ROOT),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "counts": {
            "families": EXPECTED_FAMILY_COUNT,
            "logical_records": len(manifest_rows),
            "sample_checks": len(sample_check_rows),
            "snr_checks": len(snr_check_rows),
            "group1_snr_checks": sum(1 for r in snr_check_rows if r["group"] == "group1_snr"),
            "input_files": len(input_arrays),
            "target_files": len(target_arrays),
            "preview_input_files": len(preview_arrays),
            "selected_families": exp_sel_families,
            "failure_count": len(failures),
        },
        "tolerances": {
            "float_rtol": FLOAT_RTOL,
            "float_atol": FLOAT_ATOL,
            "group1_snr_tol_db": GROUP1_SNR_TOL_DB,
            "group2_snr_recompute_tol_db": GROUP2_SNR_RECOMPUTE_TOL_DB,
        },
        "max_errors": {
            "mixture_abs_err": max_mixture_abs_err,
            "fixed_noise_abs_err": max_fixed_noise_abs_err,
            "group1_snr_dev_db": max_group1_snr_dev,
            "group2_snr_recompute_dev_db": max_group2_snr_recompute_dev,
            "tail_clean_energy_err": max_tail_energy_err,
        },
        "output_file_sha256": output_file_hashes,
        "failures": failures,
    }
    source_identity_payload = {
        "verified_at": acceptance["verified_at"],
        "package_dir": str(pkg_dir),
        "sha256sums_sha256": sums_sha,
        "checkpoint": str(ckpt_to_check) if ckpt_to_check is not None else run_cfg.get("checkpoint"),
        "checkpoint_sha256": actual_ckpt_sha,
        "source_unchanged": not any("源文件哈希" in f for f in failures),
        "source_sha256_before": (
            json.loads(src_id_path.read_text(encoding="utf-8")).get("source_sha256_before", source_hashes_after)
            if src_id_path.is_file()
            else source_hashes_after
        ),
        "source_sha256_after": source_hashes_after,
    }

    if write_reports:
        verif_dir = run_path / "verification"
        _write_csv_atomic(
            verif_dir / "sample_checks.csv",
            list(sample_check_rows[0].keys()) if sample_check_rows else ["sample_id", "passed"],
            sample_check_rows,
        )
        _write_csv_atomic(
            verif_dir / "snr_checks.csv",
            list(snr_check_rows[0].keys()) if snr_check_rows else ["sample_id", "passed"],
            snr_check_rows,
        )
        _write_json_atomic(verif_dir / "source_identity.json", source_identity_payload)
        _write_json_atomic(verif_dir / "data_acceptance.json", acceptance)

    return acceptance


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Independent full-dataset verification for E004 SNR & position controls."
    )
    parser.add_argument("--package-dir", default=str(DEFAULT_PACKAGE_DIR), help="只读 v2a 数据包根目录。")
    parser.add_argument("--run-dir", required=True, help="已生成的对照运行根目录。")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="固定使用的 checkpoint 路径。")
    parser.add_argument(
        "--expected-checkpoint-sha256",
        default=EXPECTED_CHECKPOINT_SHA256,
        help="期望的 checkpoint SHA-256；传空字符串禁用外部哈希比对。",
    )
    args = parser.parse_args()

    exp_sha = args.expected_checkpoint_sha256 or None
    report = verify_controls_run(
        Path(args.package_dir),
        Path(args.run_dir),
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        expected_checkpoint_sha256=exp_sha,
        write_reports=True,
    )
    print(
        f"Data verification {report['status']}: "
        f"families={report['counts']['families']}, "
        f"records={report['counts']['logical_records']}, "
        f"failures={report['counts']['failure_count']}, "
        f"max_mix_err={report['max_errors']['mixture_abs_err']['value']:.3e}, "
        f"max_noise_err={report['max_errors']['fixed_noise_abs_err']['value']:.3e}, "
        f"max_g1_snr_dev={report['max_errors']['group1_snr_dev_db']['value']:.3e} dB",
        flush=True,
    )
    if not report["passed"]:
        for err in report["failures"][:20]:
            print(f"[FAIL] {err}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
