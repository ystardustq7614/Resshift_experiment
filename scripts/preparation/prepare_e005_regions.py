"""Reconstruct and verify v2a DAS training packet region masks for E005."""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.inference.evaluate_das import (
    _close_mmap,
    sha256_file,
    verify_package_manifest_and_arrays,
    verify_sha256sums_entries,
)

REGION_PROTOCOL_VERSION = "e005_regions_v1"
INDEX_FIELDNAMES = (
    "local_index",
    "split",
    "pair_id",
    "family_id",
    "phase_count",
    "weak_position",
    "mask_path",
    "mask_sha256",
)
MASK_KEYS = ("main", "front", "following")


def compute_labels_digest(
    protocol_version: str,
    dataset_id: str,
    shape: Sequence[int],
    index_csv_sha256: str,
    mask_sha256_by_local_index: Sequence[str],
) -> str:
    """Compute a path-independent SHA-256 digest of the published label set."""
    canonical = json.dumps(
        {
            "protocol_version": protocol_version,
            "dataset_id": dataset_id,
            "shape": [int(v) for v in shape],
            "index_csv_sha256": index_csv_sha256,
            "mask_sha256_by_local_index": list(mask_sha256_by_local_index),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def reconstruct_packet_masks(
    center: float,
    slope: float,
    carrier_frequency: float,
    waveform_seed: int,
    n_channels: int = 128,
    n_time: int = 4096,
    fs_hz: float = 400.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Reconstruct exact (main, front, following) boolean masks for one packet.

    Preserves the exact float64 arrival formula and RNG consumption sequence
    used when synthesizing v2a.
    """
    if n_channels <= 0 or n_time <= 0 or fs_hz <= 0:
        raise ValueError(f"非法几何/采样参数: n_channels={n_channels}, n_time={n_time}, fs_hz={fs_hz}")
    if not np.isfinite(carrier_frequency) or carrier_frequency <= 0:
        raise ValueError(f"非法载频 carrier_frequency={carrier_frequency!r}")
    if not np.isfinite(center) or not np.isfinite(slope):
        raise ValueError(f"非法到时参数 center={center!r}, slope={slope!r}")

    rng = np.random.RandomState(int(waveform_seed))
    # Keep the exact three preceding RNG draws even though their values are unused here.
    rng.uniform(0.65, 1.35, 12)
    rng.rand()
    rng.normal(size=int(n_time))

    channel = np.arange(int(n_channels), dtype=np.float64)
    c = channel - 0.5 * float(n_channels - 1)
    jitter = np.interp(
        channel,
        np.linspace(0.0, float(n_channels - 1), 10),
        rng.normal(0.0, 0.010, 10),
    )
    curvature = float(rng.uniform(-2.5e-6, 2.5e-6))

    arrival = (float(center) + float(slope) * c + curvature * (c ** 2) + jitter)[:, None]
    t = np.arange(int(n_time), dtype=np.float64) / float(fs_hz)
    half_width = 3.0 / float(carrier_frequency)

    win_start = arrival - half_width
    win_end = arrival + half_width
    main = (t >= win_start) & (t <= win_end)
    front = main & (t <= arrival)
    following = t > win_end

    return (
        np.asarray(main, dtype=np.bool_),
        np.asarray(front, dtype=np.bool_),
        np.asarray(following, dtype=np.bool_),
        float(win_start.min()),
        float(win_end.max()),
    )


def reconstruct_family_masks(
    entry: Dict[str, Any],
    n_channels: int = 128,
    n_time: int = 4096,
    fs_hz: float = 400.0,
) -> Tuple[Dict[str, np.ndarray], float, float]:
    """Reconstruct stacked [packet, n_channels, n_time] masks for one family."""
    phase_count = int(entry["phase_count"])
    if phase_count not in (1, 2):
        raise ValueError(f"家族 {entry.get('family_id')} 的 phase_count 非法: {phase_count}")

    centers = entry["centers"]
    slopes = entry["slopes"]
    frequencies = entry["frequencies"]
    waveform_seeds = entry["waveform_seeds"]
    if not (len(centers) == len(slopes) == len(frequencies) == len(waveform_seeds) == phase_count):
        raise ValueError(
            f"家族 {entry.get('family_id')} 参数列表长度与 phase_count={phase_count} 不一致"
        )

    mains: List[np.ndarray] = []
    fronts: List[np.ndarray] = []
    followings: List[np.ndarray] = []
    min_start = float("inf")
    max_end = float("-inf")

    for p_idx in range(phase_count):
        m, f, fol, p_min, p_max = reconstruct_packet_masks(
            center=float(centers[p_idx]),
            slope=float(slopes[p_idx]),
            carrier_frequency=float(frequencies[p_idx]),
            waveform_seed=int(waveform_seeds[p_idx]),
            n_channels=n_channels,
            n_time=n_time,
            fs_hz=fs_hz,
        )
        mains.append(m)
        fronts.append(f)
        followings.append(fol)
        min_start = min(min_start, p_min)
        max_end = max(max_end, p_max)

    masks = {
        "main": np.stack(mains, axis=0),
        "front": np.stack(fronts, axis=0),
        "following": np.stack(followings, axis=0),
    }
    return masks, min_start, max_end


def validate_family_masks(
    family_id: str,
    phase_count: int,
    masks: Dict[str, np.ndarray],
    min_start_s: float,
    max_end_s: float,
    n_channels: int,
    n_time: int,
    fs_hz: float,
) -> Dict[str, Any]:
    """Validate geometric invariants for one family's three masks."""
    expected_shape = (phase_count, n_channels, n_time)
    for key in MASK_KEYS:
        arr = masks[key]
        if arr.dtype != np.bool_ or arr.shape != expected_shape:
            raise ValueError(
                f"家族 {family_id} 的 {key} 掩码规格错误: dtype={arr.dtype}, shape={arr.shape}, 期望 bool/{expected_shape}"
            )

    main = masks["main"]
    front = masks["front"]
    following = masks["following"]

    record_end_s = float(n_time - 1) / float(fs_hz)
    out_of_bounds = int(min_start_s < 0.0 or max_end_s > record_end_s)
    empty_channels = int(np.count_nonzero(~main.any(axis=-1)))
    front_violations = int(np.count_nonzero(front & ~main))

    overlap_elements = 0
    if phase_count == 2:
        overlap_elements = int(np.count_nonzero(main[0] & main[1]))

    following_mismatches = 0
    discontiguous_channels = 0
    for p_idx in range(phase_count):
        for ch_idx in range(n_channels):
            idx = np.flatnonzero(main[p_idx, ch_idx])
            if idx.size == 0:
                continue
            if int(idx[-1] - idx[0] + 1) != int(idx.size):
                discontiguous_channels += 1
            last_idx = int(idx[-1])
            if last_idx >= n_time - 1:
                following_mismatches += 1
                continue
            if np.any(following[p_idx, ch_idx, : last_idx + 1]) or not np.all(
                following[p_idx, ch_idx, last_idx + 1 :]
            ):
                following_mismatches += 1

    if (
        out_of_bounds
        or empty_channels
        or front_violations
        or overlap_elements
        or following_mismatches
        or discontiguous_channels
    ):
        raise ValueError(
            f"家族 {family_id} 掩码几何校验失败: "
            f"out_of_bounds={out_of_bounds} (min_start={min_start_s}, max_end={max_end_s}, record_end={record_end_s}), "
            f"empty_channels={empty_channels}, front_violations={front_violations}, "
            f"overlap_elements={overlap_elements}, following_mismatches={following_mismatches}, "
            f"discontiguous_channels={discontiguous_channels}"
        )

    return {
        "min_start_s": min_start_s,
        "max_end_s": max_end_s,
        "overlap_elements": overlap_elements,
        "empty_channels": empty_channels,
        "front_violations": front_violations,
        "following_mismatches": following_mismatches,
        "discontiguous_channels": discontiguous_channels,
    }


def _validate_output_path(package_dir: Path, output_dir: Path) -> None:
    norm_pkg = os.path.normcase(os.path.realpath(package_dir))
    norm_out = os.path.normcase(os.path.realpath(output_dir))
    if norm_out == norm_pkg:
        raise ValueError(f"输出目录不能等于数据包目录: {output_dir}")
    try:
        if os.path.commonpath([norm_out, norm_pkg]) == norm_pkg:
            raise ValueError(f"输出目录不能位于数据包目录内部: {output_dir} in {package_dir}")
    except ValueError:
        pass
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖: {output_dir}")


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _check_safe_rel_path(rel_path: str, label: str) -> str:
    norm = rel_path.replace("\\", "/")
    if not norm or norm.startswith("/") or ".." in Path(norm).parts or ":" in norm:
        raise ValueError(f"非法相对路径 ({label}): {rel_path!r}")
    return norm


def prepare_e005_regions(package_dir: Path, output_dir: Path) -> Dict[str, Any]:
    """Verify v2a inputs and val/test masks, then atomically publish train masks."""
    pkg_dir = Path(package_dir).resolve()
    out_dir = Path(output_dir).resolve()

    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"v2a 数据包目录不存在: {pkg_dir}")
    _validate_output_path(pkg_dir, out_dir)

    required_files = (
        "config.json",
        "family_metadata.json",
        "manifest.csv",
        "SHA256SUMS.csv",
        "data/train_x.npy",
        "data/train_y.npy",
    )
    for rel in required_files:
        if not (pkg_dir / rel).is_file():
            raise FileNotFoundError(f"v2a 数据包缺少必需文件: {pkg_dir / rel}")
    if not (pkg_dir / "families").is_dir():
        raise FileNotFoundError(f"v2a 数据包缺少 families 目录: {pkg_dir / 'families'}")

    # 1. Verify top-level metadata and train arrays against SHA256SUMS.csv.
    sha256sums_sha256 = verify_sha256sums_entries(
        pkg_dir,
        ["config.json", "family_metadata.json", "manifest.csv", "data/train_x.npy", "data/train_y.npy"],
    )
    if sha256sums_sha256 is None:
        raise FileNotFoundError(f"缺少 SHA256SUMS.csv: {pkg_dir / 'SHA256SUMS.csv'}")

    cfg = json.loads((pkg_dir / "config.json").read_text(encoding="utf-8"))
    dataset_id = str(cfg["dataset_id"])
    fs_hz = float(cfg["fs_hz"])
    shape = [int(v) for v in cfg["shape"]]
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"config.json 中 shape 非法: {shape!r}")
    n_channels, n_time = shape

    family_metadata = json.loads((pkg_dir / "family_metadata.json").read_text(encoding="utf-8"))
    if not isinstance(family_metadata, list) or not family_metadata:
        raise ValueError("family_metadata.json 必须为非空列表")

    meta_by_id: Dict[str, Dict[str, Any]] = {}
    val_test_entries: List[Dict[str, Any]] = []
    train_meta_entries: Dict[str, Dict[str, Any]] = {}
    all_family_rels: List[str] = []

    for entry in family_metadata:
        fid = str(entry["family_id"])
        if fid in meta_by_id:
            raise ValueError(f"family_metadata.json 中存在重复 family_id: {fid}")
        rel_path = _check_safe_rel_path(str(entry["path"]), f"family path for {fid}")
        meta_by_id[fid] = entry
        all_family_rels.append(rel_path)
        split = entry["split"]
        if split in ("val", "test"):
            val_test_entries.append(entry)
        elif split == "train":
            train_meta_entries[fid] = entry
        else:
            raise ValueError(f"未知 split: {split!r} (family_id={fid})")

    expected_family_counts = cfg.get("family_counts")
    if isinstance(expected_family_counts, dict):
        actual_counts = {
            "train": len(train_meta_entries),
            "val": sum(1 for e in val_test_entries if e["split"] == "val"),
            "test": sum(1 for e in val_test_entries if e["split"] == "test"),
        }
        for sp in ("train", "val", "test"):
            if sp in expected_family_counts and actual_counts[sp] != int(expected_family_counts[sp]):
                raise ValueError(
                    f"family_metadata.json 的 {sp} 家族数 ({actual_counts[sp]}) 与 config.json ({expected_family_counts[sp]}) 不一致"
                )
    if not val_test_entries:
        raise ValueError("缺少 val/test 家族，无法执行重建零差异复验")

    # Verify all referenced family npz files against SHA256SUMS.csv.
    verify_sha256sums_entries(pkg_dir, all_family_rels)

    # 2. Verify train_x/train_y against manifest.csv and families/train_*.npz.
    train_x_path = pkg_dir / "data" / "train_x.npy"
    train_y_path = pkg_dir / "data" / "train_y.npy"
    train_x = np.load(train_x_path, mmap_mode="r", allow_pickle=False)
    train_y = np.load(train_y_path, mmap_mode="r", allow_pickle=False)
    try:
        if train_x.shape != train_y.shape or train_x.ndim != 3 or tuple(train_x.shape[1:]) != (n_channels, n_time):
            raise ValueError(
                f"train_x/train_y 形状不匹配: x={train_x.shape}, y={train_y.shape}, 期望 [N, {n_channels}, {n_time}]"
            )
        num_train_samples = int(train_x.shape[0])
        train_pkg_info = verify_package_manifest_and_arrays(
            pkg_dir / "data", "train", train_x_path, train_y_path, train_x, train_y
        )
        if not train_pkg_info["manifest_verified"] or not train_pkg_info["sha256sums_verified"]:
            raise ValueError("训练集 manifest/families 或 SHA256SUMS 核验未通过")
    finally:
        _close_mmap(train_x)
        _close_mmap(train_y)

    # 3. Parse train rows from manifest.csv strictly by (split, local_index).
    train_manifest_by_index: Dict[int, Dict[str, str]] = {}
    seen_pair_ids = set()
    seen_family_ids = set()
    with (pkg_dir / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("split") != "train":
                continue
            local_index = int(row["local_index"])
            if local_index in train_manifest_by_index:
                raise ValueError(f"manifest.csv 中存在重复 train local_index={local_index}")
            pair_id = row["pair_id"].strip()
            family_id = row["family_id"].strip()
            if not pair_id or pair_id in seen_pair_ids:
                raise ValueError(f"manifest.csv 中 train pair_id 为空或重复: {pair_id!r}")
            if not family_id or family_id in seen_family_ids:
                raise ValueError(f"manifest.csv 中 train family_id 为空或重复: {family_id!r}")
            if family_id not in train_meta_entries:
                raise ValueError(f"manifest.csv 中的 train family_id={family_id!r} 未出现在 train 元数据中")
            meta_entry = train_meta_entries[family_id]
            if int(row["phase_count"]) != int(meta_entry["phase_count"]):
                raise ValueError(
                    f"manifest.csv 与 family_metadata.json 的 phase_count 不一致: {family_id}"
                )
            if "noise_bundle_id" in row and row["noise_bundle_id"] != meta_entry.get("noise_bundle_id"):
                raise ValueError(
                    f"manifest.csv 与 family_metadata.json 的 noise_bundle_id 不一致: {family_id}"
                )
            seen_pair_ids.add(pair_id)
            seen_family_ids.add(family_id)
            train_manifest_by_index[local_index] = row

    if set(train_manifest_by_index.keys()) != set(range(num_train_samples)):
        raise ValueError(
            f"train manifest local_index 未精确覆盖 0..{num_train_samples - 1}: "
            f"actual_count={len(train_manifest_by_index)}"
        )
    if seen_family_ids != set(train_meta_entries.keys()):
        raise ValueError("manifest.csv 中的训练家族集合与 family_metadata.json 不一致")

    # 4. Reconstruct and bitwise-verify ALL val and test masks (zero-diff gate).
    vt_diff_counts = {k: 0 for k in MASK_KEYS}
    vt_packets_checked = 0
    vt_val_families = 0
    vt_test_families = 0
    vt_mismatch_examples: List[Dict[str, Any]] = []

    for entry in val_test_entries:
        fid = str(entry["family_id"])
        phase_count = int(entry["phase_count"])
        reconstructed, _, _ = reconstruct_family_masks(entry, n_channels, n_time, fs_hz)
        fam_path = pkg_dir / _check_safe_rel_path(str(entry["path"]), fid)
        with np.load(fam_path, allow_pickle=False) as z:
            for key in MASK_KEYS:
                if key not in z.files:
                    raise ValueError(f"val/test 家族 {fid} 缺少原掩码键 {key!r}")
                orig = z[key]
                rec = reconstructed[key]
                if orig.shape != rec.shape or orig.dtype != np.bool_:
                    raise ValueError(
                        f"val/test 家族 {fid} 原掩码 {key} 规格异常: orig={orig.shape}/{orig.dtype}, rec={rec.shape}/{rec.dtype}"
                    )
                if not np.array_equal(rec, orig):
                    diff_n = int(np.count_nonzero(rec != orig))
                    vt_diff_counts[key] += diff_n
                    if len(vt_mismatch_examples) < 10:
                        vt_mismatch_examples.append(
                            {"family_id": fid, "mask": key, "diff_elements": diff_n}
                        )
        vt_packets_checked += phase_count
        if entry["split"] == "val":
            vt_val_families += 1
        else:
            vt_test_families += 1

    if any(v != 0 for v in vt_diff_counts.values()):
        raise RuntimeError(
            f"val/test 掩码复验未通过零差异门槛: diff_counts={vt_diff_counts}, "
            f"examples={vt_mismatch_examples}"
        )

    # 5. Reconstruct and geometrically validate ALL train masks in exact local_index order.
    train_records: List[Dict[str, Any]] = []
    train_masks_by_fid: Dict[str, Dict[str, np.ndarray]] = {}
    num_packets_train = 0
    num_single = 0
    num_two = 0
    global_min_start = float("inf")
    global_max_end = float("-inf")

    for local_index in range(num_train_samples):
        row = train_manifest_by_index[local_index]
        fid = row["family_id"].strip()
        pair_id = row["pair_id"].strip()
        entry = train_meta_entries[fid]
        phase_count = int(entry["phase_count"])
        weak_pos = entry.get("weak_position")
        if phase_count == 1:
            if weak_pos is not None:
                raise ValueError(f"单波包训练家族 {fid} 的 weak_position 应为空，实际为 {weak_pos!r}")
            weak_pos_str = ""
            num_single += 1
        elif phase_count == 2:
            if weak_pos not in (0, 1) or isinstance(weak_pos, bool):
                raise ValueError(f"双波包训练家族 {fid} 的 weak_position 应为 0 或 1，实际为 {weak_pos!r}")
            weak_pos_str = str(int(weak_pos))
            num_two += 1
        else:
            raise ValueError(f"训练家族 {fid} 的 phase_count 非法: {phase_count}")

        masks, min_start_s, max_end_s = reconstruct_family_masks(entry, n_channels, n_time, fs_hz)
        validate_family_masks(
            family_id=fid,
            phase_count=phase_count,
            masks=masks,
            min_start_s=min_start_s,
            max_end_s=max_end_s,
            n_channels=n_channels,
            n_time=n_time,
            fs_hz=fs_hz,
        )
        global_min_start = min(global_min_start, min_start_s)
        global_max_end = max(global_max_end, max_end_s)
        num_packets_train += phase_count

        mask_rel = f"families/{fid}.npz"
        train_masks_by_fid[fid] = masks
        train_records.append(
            {
                "local_index": local_index,
                "split": "train",
                "pair_id": pair_id,
                "family_id": fid,
                "phase_count": phase_count,
                "weak_position": weak_pos_str,
                "mask_path": mask_rel,
            }
        )

    # 6. Write to sibling temporary directory on the same drive, fully re-verify, then publish atomically.
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir.parent / f".tmp_{out_dir.name}_{os.getpid()}"
    if tmp_dir.exists():
        raise FileExistsError(f"临时发布目录已存在，可能残留部分产物，拒绝继续: {tmp_dir}")

    source_v2a = {
        "dataset_id": dataset_id,
        "config_json_sha256": sha256_file(pkg_dir / "config.json"),
        "family_metadata_json_sha256": sha256_file(pkg_dir / "family_metadata.json"),
        "manifest_csv_sha256": sha256_file(pkg_dir / "manifest.csv"),
        "sha256sums_csv_sha256": sha256sums_sha256,
        "train_x_npy_sha256": train_pkg_info["inputs_sha256"],
        "train_y_npy_sha256": train_pkg_info["targets_sha256"],
    }

    try:
        (tmp_dir / "families").mkdir(parents=True, exist_ok=False)
        files_meta: Dict[str, Dict[str, Any]] = {}
        mask_sha256_by_local_index: List[str] = []

        for rec in train_records:
            fid = rec["family_id"]
            mask_rel = rec["mask_path"]
            mask_file = tmp_dir / mask_rel
            masks = train_masks_by_fid[fid]
            np.savez_compressed(
                mask_file,
                main=masks["main"],
                front=masks["front"],
                following=masks["following"],
            )
            digest = sha256_file(mask_file)
            rec["mask_sha256"] = digest
            mask_sha256_by_local_index.append(digest)
            files_meta[mask_rel] = {
                "bytes": mask_file.stat().st_size,
                "sha256": digest,
            }

        index_path = tmp_dir / "index.csv"
        with index_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=INDEX_FIELDNAMES, lineterminator="\n")
            writer.writeheader()
            for rec in train_records:
                writer.writerow(rec)

        index_sha256 = sha256_file(index_path)
        files_meta["index.csv"] = {
            "bytes": index_path.stat().st_size,
            "sha256": index_sha256,
        }

        labels_digest = compute_labels_digest(
            protocol_version=REGION_PROTOCOL_VERSION,
            dataset_id=dataset_id,
            shape=shape,
            index_csv_sha256=index_sha256,
            mask_sha256_by_local_index=mask_sha256_by_local_index,
        )

        identity_payload = {
            "protocol_version": REGION_PROTOCOL_VERSION,
            "dataset_id": dataset_id,
            "split": "train",
            "shape": shape,
            "fs_hz": int(fs_hz) if fs_hz.is_integer() else fs_hz,
            "num_families": num_train_samples,
            "num_packets": num_packets_train,
            "num_single_packet": num_single,
            "num_two_packet": num_two,
            "source_v2a": source_v2a,
            "generator": {
                "script": "scripts/preparation/prepare_e005_regions.py",
                "script_sha256": sha256_file(__file__),
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
            },
            "files": files_meta,
            "labels_digest_sha256": labels_digest,
        }
        identity_path = tmp_dir / "identity.json"
        _write_json(identity_path, identity_payload)
        identity_sha256 = sha256_file(identity_path)

        # 7. Reload and re-verify every written file from disk before atomic publish.
        with index_path.open("r", encoding="utf-8", newline="") as f:
            reloaded_rows = list(csv.DictReader(f))
        if len(reloaded_rows) != num_train_samples:
            raise RuntimeError("写盘复核失败: index.csv 行数不匹配")
        for idx, row in enumerate(reloaded_rows):
            if int(row["local_index"]) != idx:
                raise RuntimeError(f"写盘复核失败: local_index 顺序错误 at {idx}")
            rel = row["mask_path"]
            target = tmp_dir / rel
            actual_hash = sha256_file(target)
            if actual_hash != row["mask_sha256"] or actual_hash != files_meta[rel]["sha256"]:
                raise RuntimeError(f"写盘复核失败: 掩码文件哈希不一致 ({rel})")
            fid = row["family_id"]
            expected_masks = train_masks_by_fid[fid]
            with np.load(target, allow_pickle=False) as z:
                if set(z.files) != set(MASK_KEYS):
                    raise RuntimeError(f"写盘复核失败: 掩码键集合异常 ({rel}: {z.files})")
                for key in MASK_KEYS:
                    if not np.array_equal(z[key], expected_masks[key]):
                        raise RuntimeError(f"写盘复核失败: 写盘数组与内存不一致 ({rel}:{key})")

        report_payload = {
            "status": "passed",
            "protocol_version": REGION_PROTOCOL_VERSION,
            "dataset_id": dataset_id,
            "identity_json_sha256": identity_sha256,
            "labels_digest_sha256": labels_digest,
            "source_v2a": source_v2a,
            "source_verification": {
                "sha256sums_verified": True,
                "train_manifest_and_arrays_verified": True,
                "verified_family_file_count": len(all_family_rels),
            },
            "val_test_reconstruction_check": {
                "families_checked": len(val_test_entries),
                "val_families_checked": vt_val_families,
                "test_families_checked": vt_test_families,
                "packets_checked": vt_packets_checked,
                "diff_counts": vt_diff_counts,
                "all_array_equal": True,
            },
            "train_generation_check": {
                "families_published": num_train_samples,
                "packets_published": num_packets_train,
                "single_packet_families": num_single,
                "two_packet_families": num_two,
                "two_packet_main_overlap_count": 0,
                "empty_channel_main_count": 0,
                "out_of_bounds_window_count": 0,
                "front_not_subset_of_main_count": 0,
                "following_mismatch_count": 0,
                "min_window_start_s": global_min_start,
                "max_window_end_s": global_max_end,
                "record_end_s": float(n_time - 1) / float(fs_hz),
                "index_coverage_exact": True,
            },
            "post_write_reload_check": {
                "files_reverified": len(files_meta),
                "all_hashes_matched": True,
                "all_arrays_matched": True,
            },
        }
        _write_json(tmp_dir / "validation_report.json", report_payload)

        # Atomic publish on the same filesystem.
        os.rename(tmp_dir, out_dir)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return report_payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="核验 v2a 数据包与 val/test 掩码，并发布 E005 训练集波包区域标注"
    )
    parser.add_argument(
        "--package-dir",
        type=str,
        required=True,
        help="v2a 数据包根目录（含 config.json、family_metadata.json、manifest.csv、SHA256SUMS.csv、families/ 与 data/）",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="新发布标注目录（不得已存在，不得位于数据包目录内）",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    report = prepare_e005_regions(Path(args.package_dir), Path(args.output_dir))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
