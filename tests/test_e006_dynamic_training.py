"""E006 方案 C 动态配噪与波包重组全面本地回归测试套件。"""

from __future__ import annotations

import contextlib
import copy
import csv
import gc
import hashlib
import io
import json
import math
import os
import random
import shutil
import sys
import tempfile
import threading
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from data_io import dynamic_das_dataset as dyn
from data_io.dynamic_das_dataset import (
    DEFAULT_DATA_SEED,
    DYNAMIC_SCHEMA_VERSION,
    HIGH_SNRS,
    MAX_ENERGY_LOSS,
    MAX_SUPPORT_LOSS,
    REGULAR_SNRS,
    DynamicDataIntegrityError,
    DynamicScheduleError,
    DynamicTrainDataset,
    audit_schedule_C,
    build_epoch_plan_C,
    build_schedule_C,
    synthesize_slot,
    validate_dynamic_config,
    verify_v2a_train_package,
)
from scripts.preparation import preflight_e006_dynamic as preflight_cli
from scripts.training import train_das as trainer
from scripts.training import validation as val_mod

ROOT = Path(__file__).resolve().parents[1]

# 合成 v2a 夹具参数：总时长严格保持 10.24 s（256 / 25.0 = 10.24 s）
FIXTURE_H = 8
FIXTURE_W = 256
FIXTURE_FS = 25.0
FIXTURE_VAL_COUNT = 4


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1048576)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _write_sha256sums(pkg_dir: Path, rel_paths: Sequence[str]) -> None:
    lines = ["file,bytes,sha256"]
    for rel in sorted(rel_paths):
        p = pkg_dir / rel
        lines.append(f"{rel},{p.stat().st_size},{_sha256_file(p)}")
    (pkg_dir / "SHA256SUMS.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_packet_wavefield(
    t_axis: np.ndarray,
    ch_offsets: np.ndarray,
    center_sec: float,
    slope: float,
    freq_hz: float,
    amp: float,
    phase: float,
    add_controlled_tail: bool = True,
) -> np.ndarray:
    """构造主脉冲在 center_sec + slope * ch_offsets 处的光滑局部波包。"""
    # 使用低于 Nyquist (12.5 Hz) 的有效载波频率避免欠采样相消，保留 meta 中真实物理频率
    f_wave = 3.0 + 0.2 * float(freq_hz)
    arr = center_sec + slope * ch_offsets[:, None]  # (H, 1)
    dt = t_axis[None, :] - arr  # (H, W)
    sigma = 0.08
    main_pulse = amp * np.exp(-0.5 * (dt / sigma) ** 2) * np.cos(2.0 * math.pi * f_wave * dt + phase)
    # 轻微衰减尾波，控制在 t <= 6.2 s，确保右移到 t2=5.0 s 时能量损失极小（< 0.002）
    coda_mask = (dt > 0.0) & (t_axis[None, :] <= 6.2)
    coda = np.where(
        coda_mask,
        0.05 * amp * np.exp(-dt / 0.9) * np.sin(2.0 * math.pi * (0.7 * f_wave) * dt + phase),
        0.0,
    )
    wave = main_pulse + coda
    if add_controlled_tail:
        # 在 col 166..169 (t = 6.64..6.76 s) 注入约 0.05% 的受控能量，使最大能量损失非零且远低于 0.005
        tail_cols = (t_axis >= 6.62) & (t_axis <= 6.78)
        wave[:, tail_cols] += 0.008 * amp * np.cos(
            2.0 * math.pi * 4.0 * t_axis[None, tail_cols] + phase + ch_offsets[:, None] * 0.2
        )
    return wave.astype(np.float32)


def _compute_manifest_noise_and_q(
    y_f32: np.ndarray,
    n0_f32: np.ndarray,
    sup: np.ndarray,
    target_snr_db: float,
) -> Tuple[float, float]:
    """严格按 float64 公式计算 manifest 的 noise_scale 与 q99.5 normalization。"""
    y64 = y_f32.astype(np.float64)
    n064 = n0_f32.astype(np.float64)
    rms_y = float(np.sqrt(np.mean((y64[:, sup]) ** 2, dtype=np.float64)))
    rms_n = float(np.sqrt(np.mean((n064[:, sup]) ** 2, dtype=np.float64)))
    b = rms_y / (rms_n * (10.0 ** (float(target_snr_db) / 20.0)))
    x64 = y64 + b * n064
    q = float(np.quantile(np.abs(x64), 0.995, method="linear"))
    return float(b), float(q)


def build_synthetic_v2a_package(pkg_dir: Path) -> Path:
    """构建完整、可通过 verify_v2a_train_package(..., verify_sha256=True) 与验证集校验的小型合成 v2a 包。"""
    pkg_dir.mkdir(parents=True, exist_ok=True)
    data_dir = pkg_dir / "data"
    fam_dir = pkg_dir / "families"
    data_dir.mkdir(parents=True, exist_ok=True)
    fam_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026121401)
    h, w, fs = FIXTURE_H, FIXTURE_W, FIXTURE_FS
    t_axis = np.arange(w, dtype=np.float64) / fs
    c_center = (h - 1) / 2.0
    ch_offsets = np.arange(h, dtype=np.float64) - c_center

    # 1. config.json
    pkg_config = {
        "dataset_id": "das_semisynthetic_v2a_synthetic_test",
        "shape": [h, w],
        "fs_hz": fs,
        "duration_sec": w / fs,
    }
    (pkg_dir / "config.json").write_text(
        json.dumps(pkg_config, indent=2) + "\n", encoding="utf-8"
    )

    # 2. source_groups.json（14 个 train 噪声束：2×18 + 12×17 = 240；与 val/test 严格隔离）
    train_bundle_ids = [f"train_bundle_{i:02d}" for i in range(14)]
    bundle_sizes = [18, 18] + [17] * 12
    assert sum(bundle_sizes) == 240
    bundle_assignment: List[str] = []
    for bid, sz in zip(train_bundle_ids, bundle_sizes):
        bundle_assignment.extend([bid] * sz)

    sources = []
    bundles = []
    for i, bid in enumerate(train_bundle_ids):
        sources.append(
            {
                "split": "train",
                "cut_id": 1000 + i,
                "source_group_id": f"sg_train_{i:02d}",
                "parent_files": [f"raw_train_{i:02d}.h5"],
            }
        )
        bundles.append(
            {
                "bundle_id": bid,
                "split": "train",
                "atomic_groups": [f"ag_train_{i:02d}"],
                "source_ids": [1000 + i],
            }
        )
    for sp, base_id, n_bnd in (("val", 2000, 3), ("test", 3000, 3)):
        for i in range(n_bnd):
            sources.append(
                {
                    "split": sp,
                    "cut_id": base_id + i,
                    "source_group_id": f"sg_{sp}_{i:02d}",
                    "parent_files": [f"raw_{sp}_{i:02d}.h5"],
                }
            )
            bundles.append(
                {
                    "bundle_id": f"{sp}_bundle_{i:02d}",
                    "split": sp,
                    "atomic_groups": [f"ag_{sp}_{i:02d}"],
                    "source_ids": [base_id + i],
                }
            )

    (pkg_dir / "source_groups.json").write_text(
        json.dumps({"sources": sources, "bundles": bundles}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 3. 构造 240 个 train 家族（120 单包 3 频带各 40 + 120 原双包）
    manifest_rows: List[Dict[str, Any]] = []
    family_metadata: List[Dict[str, Any]] = []
    train_x_list: List[np.ndarray] = []
    train_y_list: List[np.ndarray] = []
    sha_files: List[str] = [
        "config.json",
        "manifest.csv",
        "family_metadata.json",
        "source_groups.json",
        "data/train_x.npy",
        "data/train_y.npy",
        "data/val_x.npy",
        "data/val_y.npy",
    ]

    band_freq_ranges = {
        0: (9.2, 13.4),
        1: (14.5, 21.5),
        2: (22.5, 31.5),
    }

    for idx in range(240):
        fid = f"train_{idx:04d}"
        bid = bundle_assignment[idx]
        target_snr = REGULAR_SNRS[idx % len(REGULAR_SNRS)]
        n0 = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)

        if idx < 120:
            band = idx // 40
            in_band_i = idx % 40
            direction = 1 if (in_band_i % 2 == 0) else -1
            slope = direction * (0.003 + 0.004 * (in_band_i / 39.0))
            # 刻意安排前 2 个低频单包为 7.5 Hz（3/7.5 = 0.40 s > 0.35 s），用于验证低频左缘边界记录
            if band == 0 and in_band_i < 2:
                freq_hz = 7.5
            else:
                f_lo, f_hi = band_freq_ranges[band]
                freq_hz = float(f_lo + (f_hi - f_lo) * (in_band_i / 39.0))
            amp = float(0.8 + 0.4 * ((idx * 7) % 11) / 10.0)
            phase = float((idx % 13) * 0.25)
            y = _make_packet_wavefield(
                t_axis, ch_offsets, 1.4, slope, freq_hz, amp, phase, add_controlled_tail=True
            )
            arr0 = 1.4 + slope * ch_offsets
            # 原生左缘在到时前 0.35 s，右缘到 6.80 s（右移 3.6 s 仅丢失约 3.5% 支持点，远低于 25%）
            t_sup_start = float(np.min(arr0)) - 0.35
            sup = ((t_axis >= t_sup_start) & (t_axis <= 6.80)).astype(np.bool_)

            meta_rec: Dict[str, Any] = {
                "split": "train",
                "family_id": fid,
                "path": f"families/{fid}.npz",
                "noise_bundle_id": bid,
                "phase_count": 1,
                "directions": [direction],
                "frequency_bands": [band],
                "frequencies": [round(freq_hz, 4)],
                "slopes": [round(slope, 6)],
                "centers": [1.4],
            }
        else:
            d_i = idx - 120
            b0 = d_i % 3
            b1 = (d_i // 3) % 3
            dir0 = 1 if (d_i % 2 == 0) else -1
            dir1 = -dir0 if ((d_i // 2) % 2 == 0) else dir0
            slope0 = dir0 * 0.005
            slope1 = dir1 * 0.006
            f0 = float(sum(band_freq_ranges[b0]) / 2.0)
            f1 = float(sum(band_freq_ranges[b1]) / 2.0)
            weak_pos = d_i % 2
            weak_ratio_band = (d_i // 2) % 3
            weak_ratio = [0.08, 0.30, 0.75][weak_ratio_band]
            amp0 = weak_ratio if weak_pos == 0 else 1.0
            amp1 = 1.0 if weak_pos == 0 else weak_ratio
            y1 = _make_packet_wavefield(
                t_axis, ch_offsets, 1.4, slope0, f0, amp0, 0.2 * (d_i % 7), add_controlled_tail=False
            )
            y2 = _make_packet_wavefield(
                t_axis, ch_offsets, 3.2, slope1, f1, amp1, 0.3 * (d_i % 5), add_controlled_tail=False
            )
            y = (y1 + y2).astype(np.float32)
            arr0 = 1.4 + slope0 * ch_offsets
            t_sup_start = float(np.min(arr0)) - 0.35
            sup = ((t_axis >= t_sup_start) & (t_axis <= 5.20)).astype(np.bool_)

            meta_rec = {
                "split": "train",
                "family_id": fid,
                "path": f"families/{fid}.npz",
                "noise_bundle_id": bid,
                "phase_count": 2,
                "directions": [dir0, dir1],
                "frequency_bands": [b0, b1],
                "frequencies": [round(f0, 4), round(f1, 4)],
                "slopes": [round(slope0, 6), round(slope1, 6)],
                "centers": [1.4, 3.2],
                "weak_position": weak_pos,
                "weak_ratio_band": weak_ratio_band,
                "weak_ratio": weak_ratio,
            }

        rel_npz = f"families/{fid}.npz"
        np.savez(pkg_dir / rel_npz, y=y, n0=n0, snr_support=sup)
        sha_files.append(rel_npz)

        b_scale, q_norm = _compute_manifest_noise_and_q(y, n0, sup, target_snr)
        manifest_rows.append(
            {
                "split": "train",
                "local_index": idx,
                "pair_id": f"{fid}_snr{target_snr:+03d}",
                "family_id": fid,
                "noise_bundle_id": bid,
                "phase_count": meta_rec["phase_count"],
                "target_snr_db": target_snr,
                "noise_scale": f"{b_scale:.12g}",
                "normalization": f"{q_norm:.12g}",
            }
        )
        family_metadata.append(meta_rec)

        n_scaled = (n0 * b_scale).astype(np.float32)
        raw_x = (y + n_scaled).astype(np.float32)
        train_x_list.append((raw_x / q_norm).astype(np.float32))
        train_y_list.append((y / q_norm).astype(np.float32))

    # 4. 构造 4 条 val 样本（与 evaluate_das.verify_package_manifest_and_arrays 严格一致）
    val_x_list: List[np.ndarray] = []
    val_y_list: List[np.ndarray] = []
    val_snrs = (-3, 0, 6, 15)
    for v_i in range(FIXTURE_VAL_COUNT):
        fid = f"val_{v_i:04d}"
        bid = f"val_bundle_{v_i % 3:02d}"
        snr_v = val_snrs[v_i]
        y_v = _make_packet_wavefield(
            t_axis, ch_offsets, 1.4, 0.004, 12.0 + 3.0 * v_i, 1.0, 0.4 * v_i, add_controlled_tail=False
        )
        n0_v = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        sup_v = ((t_axis >= 1.0) & (t_axis <= 4.0)).astype(np.bool_)
        rel_npz = f"families/{fid}.npz"
        np.savez(pkg_dir / rel_npz, y=y_v, n0=n0_v, snr_support=sup_v)
        sha_files.append(rel_npz)

        b_v, q_v = _compute_manifest_noise_and_q(y_v, n0_v, sup_v, snr_v)
        # 与 evaluate_das.py 第 135-138 行构造口径严格一致
        n_v = (n0_v * b_v).astype(np.float32)
        raw_v = (y_v + n_v).astype(np.float32)
        val_x_list.append((raw_v / q_v).astype(np.float32))
        val_y_list.append((y_v / q_v).astype(np.float32))

        manifest_rows.append(
            {
                "split": "val",
                "local_index": v_i,
                "pair_id": f"{fid}_snr{snr_v:+03d}",
                "family_id": fid,
                "noise_bundle_id": bid,
                "phase_count": 1,
                "target_snr_db": snr_v,
                "noise_scale": f"{b_v:.12g}",
                "normalization": f"{q_v:.12g}",
            }
        )
        family_metadata.append(
            {
                "split": "val",
                "family_id": fid,
                "path": rel_npz,
                "noise_bundle_id": bid,
                "phase_count": 1,
                "directions": [1],
                "frequency_bands": [v_i % 3],
                "frequencies": [12.0 + 3.0 * v_i],
                "slopes": [0.004],
                "centers": [1.4],
            }
        )

    np.save(data_dir / "train_x.npy", np.stack(train_x_list, axis=0))
    np.save(data_dir / "train_y.npy", np.stack(train_y_list, axis=0))
    np.save(data_dir / "val_x.npy", np.stack(val_x_list, axis=0))
    np.save(data_dir / "val_y.npy", np.stack(val_y_list, axis=0))

    fieldnames = [
        "split",
        "local_index",
        "pair_id",
        "family_id",
        "noise_bundle_id",
        "phase_count",
        "target_snr_db",
        "noise_scale",
        "normalization",
    ]
    with (pkg_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    (pkg_dir / "family_metadata.json").write_text(
        json.dumps(family_metadata, indent=2) + "\n", encoding="utf-8"
    )

    _write_sha256sums(pkg_dir, sha_files)
    return pkg_dir


def _tiny_dynamic_config(
    epochs: int = 2,
    with_validation: bool = True,
    with_dynamic: bool = True,
    data_seed: int = DEFAULT_DATA_SEED,
    verify_sha256: bool = True,
    micro_batch_size: int = 30,
    accumulation_steps: int = 4,
) -> Dict[str, Any]:
    cfg = json.loads((ROOT / "configs/das_swin_dynamic_C_smoke.json").read_text(encoding="utf-8"))
    cfg["model"].update(
        image_size=FIXTURE_H,
        input_size=[FIXTURE_H, FIXTURE_W],
        lq_size=FIXTURE_H,
        model_channels=32,
        channel_mult=[1, 1],
        num_res_blocks=[1, 1],
        attention_resolutions=[FIXTURE_H // 2],
        swin_embed_dim=32,
        num_head_channels=16,
        swin_depth=1,
        window_size=4,
        use_res_checkpoint=False,
        use_swin_checkpoint=False,
    )
    cfg["training"].update(
        micro_batch_size=micro_batch_size,
        accumulation_steps=accumulation_steps,
        num_workers=0,
        epochs=epochs,
        warmup_epochs=min(1, epochs),
    )
    if with_validation:
        cfg["validation"] = {"interval_epochs": 1}
    else:
        cfg.pop("validation", None)

    if with_dynamic:
        cfg["dynamic"] = {
            "enabled": True,
            "mode": "C",
            "schema_version": DYNAMIC_SCHEMA_VERSION,
            "data_seed": data_seed,
            "verify_sha256": verify_sha256,
        }
    else:
        cfg.pop("dynamic", None)
    return cfg


def _update_single_tail_energy_and_manifest(
    pkg_dir: Path,
    family_ids: Sequence[str],
    tail_col: int = 205,
    energy_fraction: float = 0.025,
) -> None:
    """向指定单包的尾部单个列注入受控能量并同步更新 manifest.csv 与 SHA256SUMS.csv。"""
    fid_set = set(family_ids)
    manifest_path = pkg_dir / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    updated_rels: List[str] = ["manifest.csv"]
    for row in rows:
        if row.get("split") != "train" or row["family_id"] not in fid_set:
            continue
        fid = row["family_id"]
        rel_npz = f"families/{fid}.npz"
        npz_path = pkg_dir / rel_npz
        with np.load(npz_path, allow_pickle=False) as z:
            y = np.array(z["y"], copy=True)
            n0 = np.array(z["n0"], copy=True)
            sup = np.array(z["snr_support"], copy=True)
        orig_e = float(np.sum(y.astype(np.float64) ** 2))
        # 使 tail_col 能量占总能量约 energy_fraction (> 0.005)
        add_e = orig_e * (energy_fraction / (1.0 - energy_fraction))
        val = math.sqrt(add_e / y.shape[0])
        y[:, tail_col] = np.float32(val)
        np.savez(npz_path, y=y, n0=n0, snr_support=sup)
        updated_rels.append(rel_npz)

        b_new, q_new = _compute_manifest_noise_and_q(
            y, n0, sup, float(row["target_snr_db"])
        )
        row["noise_scale"] = f"{b_new:.12g}"
        row["normalization"] = f"{q_new:.12g}"

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # 更新 SHA256SUMS.csv 中对应条目
    sums_path = pkg_dir / "SHA256SUMS.csv"
    with sums_path.open("r", encoding="utf-8-sig", newline="") as f:
        s_rows = list(csv.DictReader(f))
    upd_set = set(updated_rels)
    for sr in s_rows:
        if sr["file"] in upd_set:
            p = pkg_dir / sr["file"]
            sr["bytes"] = str(p.stat().st_size)
            sr["sha256"] = _sha256_file(p)
    with sums_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(s_rows)


class _FastDiffusion:
    """用于进程内分布式同步契约测试的轻量扩散替身。"""

    num_timesteps = 15

    def __init__(self) -> None:
        self.training_losses_calls = 0

    def training_losses(self, model, x_start, y, **kwargs):
        self.training_losses_calls += 1
        out = model(y)
        return {"loss": (out - x_start).square().flatten(1).mean(1)}, None, None


class _InProcessCollective:
    """线程安全的进程内双 rank 集合通信模拟器。"""

    def __init__(self, world_size: int = 2) -> None:
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size, timeout=15.0)
        self._lock = threading.Lock()
        self._gather_buf: Dict[int, Any] = {}
        self._reduce_buf: Dict[int, torch.Tensor] = {}
        self._bcast_val: Optional[List[Any]] = None
        self._tls = threading.local()

    def set_rank(self, rank: int) -> None:
        self._tls.rank = rank

    def all_gather_object(self, object_list: List[Any], obj: Any) -> None:
        rank = self._tls.rank
        with self._lock:
            self._gather_buf[rank] = copy.deepcopy(obj)
        self._barrier.wait()
        for r in range(self.world_size):
            object_list[r] = copy.deepcopy(self._gather_buf[r])
        self._barrier.wait()

    def all_reduce(self, tensor: torch.Tensor, op: Any = None) -> None:
        rank = self._tls.rank
        with self._lock:
            self._reduce_buf[rank] = tensor.detach().clone()
        self._barrier.wait()
        total = sum(self._reduce_buf[r] for r in range(self.world_size))
        tensor.copy_(total)
        self._barrier.wait()

    def broadcast_object_list(self, object_list: List[Any], src: int = 0) -> None:
        rank = self._tls.rank
        if rank == src:
            with self._lock:
                self._bcast_val = copy.deepcopy(object_list)
        self._barrier.wait()
        assert self._bcast_val is not None
        for i, v in enumerate(self._bcast_val):
            object_list[i] = copy.deepcopy(v)
        self._barrier.wait()


class E006DynamicTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._orig_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls._tmp_ctx = tempfile.TemporaryDirectory(prefix="e006_dyn_suite_")
        cls.fixture_root = Path(cls._tmp_ctx.name)
        cls.pkg_dir = build_synthetic_v2a_package(cls.fixture_root / "v2a_pkg")
        cls.data_dir = cls.pkg_dir / "data"
        cls.verified_pkg = verify_v2a_train_package(
            str(cls.pkg_dir),
            expected_hw=(FIXTURE_H, FIXTURE_W),
            verify_sha256=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.verified_pkg = None
        gc.collect()
        cls._tmp_ctx.cleanup()
        torch.set_num_threads(cls._orig_threads)

    def _assert_nested_equal(self, first: Any, second: Any) -> None:
        if isinstance(first, torch.Tensor):
            self.assertTrue(torch.equal(first, second))
        elif isinstance(first, np.ndarray):
            np.testing.assert_array_equal(first, second)
        elif isinstance(first, dict):
            self.assertEqual(set(first.keys()), set(second.keys()))
            for k in first:
                self._assert_nested_equal(first[k], second[k])
        elif isinstance(first, (list, tuple)):
            self.assertEqual(len(first), len(second))
            for a, b in zip(first, second):
                self._assert_nested_equal(a, b)
        else:
            self.assertEqual(first, second)

    def _run_train_cli(
        self,
        work_dir: Path,
        name: str,
        data_dir: Path,
        cfg: Dict[str, Any],
        steps: int,
        resume: bool = False,
        out_dir_override: Optional[Path] = None,
    ) -> Path:
        cfg_path = work_dir / f"{name}.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        out_dir = out_dir_override if out_dir_override is not None else (work_dir / name)
        argv = [
            "train_das.py",
            "--config",
            str(cfg_path),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--smoke-test",
            str(steps),
        ]
        if resume:
            argv += ["--resume", str(out_dir / "checkpoints" / "last.pt")]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            trainer.main()
        return out_dir

    # -----------------------------------------------------------------------
    # 1. 配置文件校验
    # -----------------------------------------------------------------------
    def test_01_config_validation(self) -> None:
        base_cfg = json.loads((ROOT / "configs/das_swin.json").read_text(encoding="utf-8"))
        dyn_cfg = json.loads((ROOT / "configs/das_swin_dynamic_C.json").read_text(encoding="utf-8"))
        smoke_cfg = json.loads(
            (ROOT / "configs/das_swin_dynamic_C_smoke.json").read_text(encoding="utf-8")
        )

        # 两个方案 C 正式/试跑配置均通过严格校验，且 model/diffusion/training 与基线完全一致
        resolved_dyn = trainer.validate_and_resolve_config(copy.deepcopy(dyn_cfg))
        resolved_smoke = trainer.validate_and_resolve_config(copy.deepcopy(smoke_cfg))
        for sec in ("model", "diffusion", "training"):
            self.assertEqual(resolved_dyn[sec], base_cfg[sec])
            self.assertEqual(resolved_smoke[sec], base_cfg[sec])
        self.assertEqual(resolved_dyn["validation"]["interval_epochs"], 20)
        self.assertEqual(resolved_smoke["validation"]["interval_epochs"], 1)
        self.assertEqual(resolved_dyn["dynamic"]["mode"], "C")
        self.assertEqual(resolved_dyn["dynamic"]["schema_version"], DYNAMIC_SCHEMA_VERSION)

        # 缺键、多键、非法值全部抛 ValueError
        bad_dynamic_blocks = [
            # 缺键
            {
                "enabled": True,
                "mode": "C",
                "schema_version": DYNAMIC_SCHEMA_VERSION,
                "data_seed": DEFAULT_DATA_SEED,
            },
            # 多键
            {
                "enabled": True,
                "mode": "C",
                "schema_version": DYNAMIC_SCHEMA_VERSION,
                "data_seed": DEFAULT_DATA_SEED,
                "verify_sha256": True,
                "extra_key": 1,
            },
            # enabled=False
            {
                "enabled": False,
                "mode": "C",
                "schema_version": DYNAMIC_SCHEMA_VERSION,
                "data_seed": DEFAULT_DATA_SEED,
                "verify_sha256": True,
            },
            # mode="A"
            {
                "enabled": True,
                "mode": "A",
                "schema_version": DYNAMIC_SCHEMA_VERSION,
                "data_seed": DEFAULT_DATA_SEED,
                "verify_sha256": True,
            },
            # schema_version 错误
            {
                "enabled": True,
                "mode": "C",
                "schema_version": "e006_dynamic_v0",
                "data_seed": DEFAULT_DATA_SEED,
                "verify_sha256": True,
            },
            # data_seed 为 bool / 负数 / 越界 / 浮点
            {
                "enabled": True,
                "mode": "C",
                "schema_version": DYNAMIC_SCHEMA_VERSION,
                "data_seed": True,
                "verify_sha256": True,
            },
            {
                "enabled": True,
                "mode": "C",
                "schema_version": DYNAMIC_SCHEMA_VERSION,
                "data_seed": False,
                "verify_sha256": True,
            },
            {
                "enabled": True,
                "mode": "C",
                "schema_version": DYNAMIC_SCHEMA_VERSION,
                "data_seed": -1,
                "verify_sha256": True,
            },
            {
                "enabled": True,
                "mode": "C",
                "schema_version": DYNAMIC_SCHEMA_VERSION,
                "data_seed": 1 << 63,
                "verify_sha256": True,
            },
            {
                "enabled": True,
                "mode": "C",
                "schema_version": DYNAMIC_SCHEMA_VERSION,
                "data_seed": 12.5,
                "verify_sha256": True,
            },
            # verify_sha256 非 bool
            {
                "enabled": True,
                "mode": "C",
                "schema_version": DYNAMIC_SCHEMA_VERSION,
                "data_seed": DEFAULT_DATA_SEED,
                "verify_sha256": 1,
            },
            # dynamic 本身非 dict
            None,
        ]
        for bad_dyn in bad_dynamic_blocks:
            candidate = copy.deepcopy(dyn_cfg)
            candidate["dynamic"] = bad_dyn
            with self.assertRaises(ValueError, msg=f"应拒绝非法 dynamic 配置: {bad_dyn!r}"):
                trainer.validate_and_resolve_config(candidate)

        # 动态模式下 num_workers != 0 必须拒绝
        bad_workers = copy.deepcopy(dyn_cfg)
        bad_workers["training"]["num_workers"] = 2
        with self.assertRaisesRegex(ValueError, "num_workers"):
            trainer.validate_and_resolve_config(bad_workers)

    # -----------------------------------------------------------------------
    # 2. 数据包校验与篡改拦截
    # -----------------------------------------------------------------------
    def test_02_package_verification_and_tamper_rejection(self) -> None:
        # 正常包（传包根和传 data/ 均可）通过完整 SHA256 核验
        pkg_via_data = verify_v2a_train_package(
            str(self.data_dir), expected_hw=(FIXTURE_H, FIXTURE_W), verify_sha256=True
        )
        self.assertEqual(pkg_via_data.package_dir, self.pkg_dir.resolve())
        self.assertEqual(len(pkg_via_data.single_ids), 120)
        self.assertEqual(len(pkg_via_data.double_ids), 120)
        self.assertEqual(len(pkg_via_data.bundle_ids), 14)

        with tempfile.TemporaryDirectory() as tmp:
            work_pkg = Path(tmp) / "pkg"
            shutil.copytree(self.pkg_dir, work_pkg)

            # (a) 篡改 SHA256SUMS.csv
            sums_path = work_pkg / "SHA256SUMS.csv"
            orig_sums = sums_path.read_bytes()
            sums_text = orig_sums.decode("utf-8")
            tampered_sums = sums_text.replace("families/train_0000.npz,", "families/train_0000.npz,9", 1)
            sums_path.write_text(tampered_sums, encoding="utf-8")
            with self.assertRaisesRegex(DynamicDataIntegrityError, "SHA256"):
                verify_v2a_train_package(str(work_pkg), expected_hw=(FIXTURE_H, FIXTURE_W), verify_sha256=True)
            sums_path.write_bytes(orig_sums)

            # (b) 篡改单份 train_*.npz（未更新 SHA256SUMS.csv）
            npz0 = work_pkg / "families" / "train_0000.npz"
            orig_npz0 = npz0.read_bytes()
            with np.load(npz0, allow_pickle=False) as z:
                y0, n0, sup0 = np.array(z["y"], copy=True), np.array(z["n0"], copy=True), np.array(z["snr_support"], copy=True)
            y0_mod = y0.copy()
            y0_mod[0, 35] += np.float32(0.05)
            np.savez(npz0, y=y0_mod, n0=n0, snr_support=sup0)
            with self.assertRaisesRegex(DynamicDataIntegrityError, "SHA256"):
                verify_v2a_train_package(str(work_pkg), expected_hw=(FIXTURE_H, FIXTURE_W), verify_sha256=True)
            npz0.write_bytes(orig_npz0)

            # (c) manifest.csv SNR / q 偏差超限（verify_sha256=False 以直达数值回算检查）
            manifest_path = work_pkg / "manifest.csv"
            orig_manifest = manifest_path.read_bytes()
            with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
                r = csv.DictReader(f)
                cols = list(r.fieldnames or [])
                m_rows = list(r)

            # SNR 偏离 +0.05 dB (> 0.01 dB)
            bad_snr_rows = copy.deepcopy(m_rows)
            bad_snr_rows[0]["target_snr_db"] = str(float(bad_snr_rows[0]["target_snr_db"]) + 0.05)
            with manifest_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(bad_snr_rows)
            with self.assertRaisesRegex(DynamicDataIntegrityError, "SNR 回算偏差超限"):
                verify_v2a_train_package(str(work_pkg), expected_hw=(FIXTURE_H, FIXTURE_W), verify_sha256=False)

            # normalization q 相对偏离 +0.1% (> 1e-5)
            bad_q_rows = copy.deepcopy(m_rows)
            bad_q_rows[0]["normalization"] = str(float(bad_q_rows[0]["normalization"]) * 1.001)
            with manifest_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(bad_q_rows)
            with self.assertRaisesRegex(DynamicDataIntegrityError, "q99.5 回算相对偏差超限"):
                verify_v2a_train_package(str(work_pkg), expected_hw=(FIXTURE_H, FIXTURE_W), verify_sha256=False)
            manifest_path.write_bytes(orig_manifest)

            # (d) source_groups.json train/val 泄漏
            sg_path = work_pkg / "source_groups.json"
            orig_sg = sg_path.read_bytes()
            sg = json.loads(orig_sg.decode("utf-8"))
            sg_leak = copy.deepcopy(sg)
            val_src = next(s for s in sg_leak["sources"] if s["split"] == "val")
            train_src = next(s for s in sg_leak["sources"] if s["split"] == "train")
            val_src["cut_id"] = train_src["cut_id"]
            sg_path.write_text(json.dumps(sg_leak), encoding="utf-8")
            with self.assertRaisesRegex(DynamicDataIntegrityError, "泄漏"):
                verify_v2a_train_package(str(work_pkg), expected_hw=(FIXTURE_H, FIXTURE_W), verify_sha256=False)
            sg_path.write_bytes(orig_sg)

            # (e) 路径遍历 ../
            meta_path = work_pkg / "family_metadata.json"
            orig_meta = meta_path.read_bytes()
            meta_list = json.loads(orig_meta.decode("utf-8"))
            meta_trav = copy.deepcopy(meta_list)
            meta_trav[0]["path"] = "families/../families/train_0000.npz"
            meta_path.write_text(json.dumps(meta_trav), encoding="utf-8")
            with self.assertRaisesRegex(DynamicDataIntegrityError, "路径越界或非法"):
                verify_v2a_train_package(str(work_pkg), expected_hw=(FIXTURE_H, FIXTURE_W), verify_sha256=False)
            meta_path.write_bytes(orig_meta)

            # (f) NPZ 含 NaN 或零能量
            y_nan = y0.copy()
            y_nan[0, 0] = np.nan
            np.savez(npz0, y=y_nan, n0=n0, snr_support=sup0)
            with self.assertRaisesRegex(DynamicDataIntegrityError, "非有限值"):
                verify_v2a_train_package(str(work_pkg), expected_hw=(FIXTURE_H, FIXTURE_W), verify_sha256=False)

            np.savez(npz0, y=np.zeros_like(y0), n0=n0, snr_support=sup0)
            with self.assertRaisesRegex(DynamicDataIntegrityError, "能量非正"):
                verify_v2a_train_package(str(work_pkg), expected_hw=(FIXTURE_H, FIXTURE_W), verify_sha256=False)

            np.savez(npz0, y=y0, n0=np.zeros_like(n0), snr_support=sup0)
            with self.assertRaisesRegex(DynamicDataIntegrityError, "能量非正"):
                verify_v2a_train_package(str(work_pkg), expected_hw=(FIXTURE_H, FIXTURE_W), verify_sha256=False)
            npz0.write_bytes(orig_npz0)

    # -----------------------------------------------------------------------
    # 3. 排表硬配额、9 轮频带覆盖与 20 轮交叉表
    # -----------------------------------------------------------------------
    def test_03_schedule_hard_quotas_9epoch_and_20epoch(self) -> None:
        sched = build_schedule_C(self.verified_pkg, num_epochs=20, data_seed=DEFAULT_DATA_SEED)
        plans = sched["plans"]
        self.assertEqual(len(plans), 20)
        all_singles = set(self.verified_pkg.single_ids)
        all_doubles = set(self.verified_pkg.double_ids)

        prev_even_orig_s = None
        prev_even_orig_d = None
        prev_even_early = None
        prev_even_late = None

        for ep, plan in enumerate(plans):
            slots = plan["slots"]
            self.assertEqual(len(slots), 240)
            self.assertEqual([s["slot_index"] for s in slots], list(range(240)))

            kind_cnt = Counter(s["source_kind"] for s in slots)
            self.assertEqual(kind_cnt, {"orig_single": 60, "orig_double": 60, "recombined_double": 120})

            # SNR 配额：常规六档各 30、高 SNR 三档各 12、Clean 24
            clean_slots = [s for s in slots if s["is_clean"]]
            noisy_slots = [s for s in slots if not s["is_clean"]]
            self.assertEqual(len(clean_slots), 24)
            self.assertEqual(len(noisy_slots), 216)
            snr_cnt = Counter(s["target_snr_db"] for s in noisy_slots)
            for snr in REGULAR_SNRS:
                self.assertEqual(snr_cnt[snr], 30)
            for snr in HIGH_SNRS:
                self.assertEqual(snr_cnt[snr], 12)

            # 14 噪声束：6×16 + 8×15，束内无放回
            noisy_fids = [s["noise_family_id"] for s in noisy_slots]
            self.assertEqual(len(set(noisy_fids)), 216)
            bundle_cnt = Counter(s["noise_bundle_id"] for s in noisy_slots)
            self.assertEqual(len(bundle_cnt), 14)
            self.assertEqual(Counter(bundle_cnt.values()), {16: 6, 15: 8})
            for cs in clean_slots:
                self.assertIsNone(cs["noise_family_id"])
                self.assertIsNone(cs["noise_bundle_id"])

            # 重组中每个单包恰好 1 强 1 弱、两来源不同
            recomb = slots[120:240]
            strong_used = [s["strong_family_id"] for s in recomb]
            weak_used = [s["weak_family_id"] for s in recomb]
            self.assertEqual(set(strong_used), all_singles)
            self.assertEqual(set(weak_used), all_singles)
            self.assertEqual(len(strong_used), 120)
            self.assertEqual(len(weak_used), 120)
            for s in recomb:
                self.assertNotEqual(s["early_family_id"], s["late_family_id"])

            # 两轮互补覆盖
            orig_s_set = {s["signal_family_id"] for s in slots[0:60]}
            orig_d_set = {s["signal_family_id"] for s in slots[60:120]}
            early_set = {recomb[2 * i]["early_family_id"] for i in range(60)}
            late_set = {recomb[2 * i]["late_family_id"] for i in range(60)}
            if ep % 2 == 0:
                prev_even_orig_s = orig_s_set
                prev_even_orig_d = orig_d_set
                prev_even_early = early_set
                prev_even_late = late_set
            else:
                self.assertEqual(prev_even_orig_s | orig_s_set, all_singles)
                self.assertEqual(prev_even_orig_s & orig_s_set, set())
                self.assertEqual(prev_even_orig_d | orig_d_set, all_doubles)
                self.assertEqual(prev_even_orig_d & orig_d_set, set())
                self.assertEqual(prev_even_early, late_set)
                self.assertEqual(prev_even_late, early_set)

        # 完整 9 轮窗口 [0..8] 和 [9..17]：每时间×比例格（12格）见 9 种有序频带对各恰 5 对
        for win_start in (0, 9):
            cell_band = [Counter() for _ in range(12)]
            for ep in range(win_start, win_start + 9):
                recomb = plans[ep]["slots"][120:240]
                for p_i in range(60):
                    s = recomb[2 * p_i]
                    cell_band[s["cell_k"]][(s["early_band"], s["late_band"])] += 1
            for k in range(12):
                for eb in (0, 1, 2):
                    for lb in (0, 1, 2):
                        self.assertEqual(cell_band[k][(eb, lb)], 5)

        # 20 轮表 1 零空格
        w20 = sched["audit"]["window_20_crosstabs"]
        self.assertEqual(len(w20), 1)
        self.assertTrue(w20[0]["is_complete_20_window"])
        self.assertEqual(w20[0]["order_band_ratio_snrcat_empty_cells"], [])
        self.assertGreater(w20[0]["order_band_ratio_snrcat_min"], 0)
        self.assertEqual(len(w20[0]["order_band_ratio_snrcat_table"]), 54)

        # build_schedule_C(20) 与单轮独立生成 build_epoch_plan_C 同 seed 逐字段一致
        for check_ep in (0, 1, 5, 19):
            if check_ep == 0:
                prev_pairs = None
            else:
                prev_recomb = plans[check_ep - 1]["slots"][120:240]
                prev_pairs = {
                    tuple(sorted((prev_recomb[2 * i]["early_family_id"], prev_recomb[2 * i]["late_family_id"])))
                    for i in range(60)
                }
            single_ep_plan = build_epoch_plan_C(
                self.verified_pkg, epoch=check_ep, data_seed=DEFAULT_DATA_SEED, prev_pairs=prev_pairs
            )
            self.assertEqual(single_ep_plan["plan_sha256"], plans[check_ep]["plan_sha256"])
            self.assertEqual(single_ep_plan, plans[check_ep])

    # -----------------------------------------------------------------------
    # 4. 几何拒绝、能量/支持点超限、来源交换与 32 次失败停机
    # -----------------------------------------------------------------------
    def test_04_geometry_loss_rejection_swap_and_32_fail(self) -> None:
        s_a = self.verified_pkg.single_ids_by_band[0][0]
        s_b = self.verified_pkg.single_ids_by_band[1][0]

        # (a) 保护窗出界、相交、同源拒绝
        ok, reason, _ = dyn._check_recomb_pair(self.verified_pkg, s_a, s_a, 1.4, 3.6)
        self.assertFalse(ok)
        self.assertEqual(reason, "same_source")

        ok, reason, _ = dyn._check_recomb_pair(self.verified_pkg, s_a, s_b, 0.1, 3.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "early_guard_oob")

        ok, reason, _ = dyn._check_recomb_pair(self.verified_pkg, s_a, s_b, 1.4, 10.1)
        self.assertFalse(ok)
        self.assertEqual(reason, "late_guard_oob")

        ok, reason, _ = dyn._check_recomb_pair(self.verified_pkg, s_a, s_b, 1.4, 1.7)
        self.assertFalse(ok)
        self.assertEqual(reason, "guard_overlap")

        # (b) 能量损失 > 0.005 与支持点损失 > 0.25 拒绝
        pkg_mut = copy.deepcopy(self.verified_pkg)
        orig_sum = pkg_mut.single_summaries[s_b]
        # 构造一个能量集中在末尾（col 220）的 SingleSummary，右移 50 点即丢弃 > 5% 能量
        col_e = np.zeros(FIXTURE_W, dtype=np.float64)
        col_e[35] = 0.90
        col_e[220] = 0.10
        cum_e = np.concatenate([[0.0], np.cumsum(col_e)])
        pkg_mut.single_summaries[s_b] = dyn.SingleSummary(
            family_id=orig_sum.family_id,
            frequency_band=orig_sum.frequency_band,
            frequency_hz=orig_sum.frequency_hz,
            slope=orig_sum.slope,
            direction=orig_sum.direction,
            center_sec=orig_sum.center_sec,
            orig_energy=float(cum_e[-1]),
            cum_energy=cum_e,
            orig_support=orig_sum.orig_support,
            orig_support_count=orig_sum.orig_support_count,
            cum_support=orig_sum.cum_support,
            est_sup_min_col=orig_sum.est_sup_min_col,
            est_sup_max_col=orig_sum.est_sup_max_col,
        )
        ok, reason, _ = dyn._check_recomb_pair(pkg_mut, s_a, s_b, 1.4, 3.6)
        self.assertFalse(ok)
        self.assertEqual(reason, "late_energy_loss")

        # 构造支持点大量集中在尾部（移出 > 25%）的 SingleSummary
        sup_tail = orig_sum.orig_support.copy()
        sup_tail[180:255] = True  # 右移 90 点（t2=5.0）将裁剪 cols 166..255，损失远超 25%
        cum_s = np.concatenate([[0], np.cumsum(sup_tail.astype(np.int64))])
        pkg_mut.single_summaries[s_b] = dyn.SingleSummary(
            family_id=orig_sum.family_id,
            frequency_band=orig_sum.frequency_band,
            frequency_hz=orig_sum.frequency_hz,
            slope=orig_sum.slope,
            direction=orig_sum.direction,
            center_sec=orig_sum.center_sec,
            orig_energy=orig_sum.orig_energy,
            cum_energy=orig_sum.cum_energy,
            orig_support=sup_tail,
            orig_support_count=int(cum_s[-1]),
            cum_support=cum_s,
            est_sup_min_col=orig_sum.est_sup_min_col,
            est_sup_max_col=orig_sum.est_sup_max_col,
        )
        ok, reason, _ = dyn._check_recomb_pair(pkg_mut, s_a, s_b, 1.4, 4.96)
        self.assertFalse(ok)
        self.assertEqual(reason, "late_support_loss")

        # (c) 触发同频带同角色来源交换并保持全部硬配额
        with tempfile.TemporaryDirectory() as tmp:
            swap_pkg_dir = Path(tmp) / "swap_pkg"
            shutil.copytree(self.pkg_dir, swap_pkg_dir)
            # 在频带 0 的 4 个单包的 col=205 注入 2.5% 能量：
            # 在高 t2 格 (t1_bin=1, delta_bin=1 => t2>=3.6, d2>=55, keep_end<=201) 必触发 late_energy_loss，
            # 但在低 t2 格 (t1_bin=0, delta_bin=0 => t2 可 <=3.4, d2<=50, keep_end>=206) 合法。
            band0_subset = list(self.verified_pkg.single_ids_by_band[0][:4])
            _update_single_tail_energy_and_manifest(
                swap_pkg_dir, band0_subset, tail_col=205, energy_fraction=0.025
            )
            swap_pkg = verify_v2a_train_package(
                str(swap_pkg_dir), expected_hw=(FIXTURE_H, FIXTURE_W), verify_sha256=True
            )
            sched_swap = build_schedule_C(swap_pkg, num_epochs=6, data_seed=DEFAULT_DATA_SEED)
            self.assertGreater(sched_swap["audit"]["total_swap_count"], 0)
            self.assertIn("late_energy_loss", sched_swap["audit"]["rejection_reasons"])
            self.assertLessEqual(sched_swap["audit"]["max_energy_loss"], MAX_ENERGY_LOSS)
            self.assertLessEqual(sched_swap["audit"]["max_support_loss"], MAX_SUPPORT_LOSS)
            # 核验审计无报错（硬配额完全保持）
            audit_schedule_C(sched_swap["plans"], swap_pkg)

            # (d) 某频带全部 40 个单包在高 t2 格均超限 -> 32 次后抛 DynamicScheduleError 停机
            fail_pkg_dir = Path(tmp) / "fail_pkg"
            shutil.copytree(self.pkg_dir, fail_pkg_dir)
            all_band0 = list(self.verified_pkg.single_ids_by_band[0])
            _update_single_tail_energy_and_manifest(
                fail_pkg_dir, all_band0, tail_col=205, energy_fraction=0.025
            )
            fail_pkg = verify_v2a_train_package(
                str(fail_pkg_dir), expected_hw=(FIXTURE_H, FIXTURE_W), verify_sha256=True
            )
            with self.assertRaises(DynamicScheduleError) as ctx:
                build_schedule_C(fail_pkg, num_epochs=2, data_seed=DEFAULT_DATA_SEED)
            err_msg = str(ctx.exception)
            for token in ("32", "slots=", "early=", "late=", "data_seed=", "reasons=", "late_energy_loss"):
                self.assertIn(token, err_msg)

    # -----------------------------------------------------------------------
    # 5. 张量构造与独立回算核验
    # -----------------------------------------------------------------------
    def test_05_tensor_synthesis_and_independent_recomputation(self) -> None:
        # 非循环平移无回绕检验
        arr = np.arange(1, 1 + 2 * 8, dtype=np.float64).reshape(2, 8)
        sup = np.array([True, False, True, True, False, True, False, True], dtype=np.bool_)

        pos_arr = dyn._shift_wavefield(arr, 3)
        np.testing.assert_array_equal(pos_arr[:, :3], np.zeros((2, 3), dtype=np.float64))
        np.testing.assert_array_equal(pos_arr[:, 3:], arr[:, :5])

        neg_arr = dyn._shift_wavefield(arr, -2)
        np.testing.assert_array_equal(neg_arr[:, -2:], np.zeros((2, 2), dtype=np.float64))
        np.testing.assert_array_equal(neg_arr[:, :-2], arr[:, 2:])

        pos_sup = dyn._shift_support(sup, 3)
        np.testing.assert_array_equal(pos_sup[:3], np.array([False, False, False]))
        np.testing.assert_array_equal(pos_sup[3:], sup[:5])

        neg_sup = dyn._shift_support(sup, -2)
        np.testing.assert_array_equal(neg_sup[-2:], np.array([False, False]))
        np.testing.assert_array_equal(neg_sup[:-2], sup[2:])

        # 从 epoch 0 计划中抽取覆盖原单/原双/重组（weak_first True/False、regular/high_snr/clean）的槽位
        plan0 = build_epoch_plan_C(self.verified_pkg, epoch=0, data_seed=DEFAULT_DATA_SEED)
        slots = plan0["slots"]

        def _pick(pred):
            for s in slots:
                if pred(s):
                    return s
            raise AssertionError("未找到匹配槽位")

        selected = [
            _pick(lambda s: s["source_kind"] == "orig_single" and s["snr_category"] == "regular"),
            _pick(lambda s: s["source_kind"] == "orig_single" and s["snr_category"] == "high_snr"),
            _pick(lambda s: s["source_kind"] == "orig_single" and s["is_clean"]),
            _pick(lambda s: s["source_kind"] == "orig_double" and s["snr_category"] == "regular"),
            _pick(lambda s: s["source_kind"] == "orig_double" and s["snr_category"] == "high_snr"),
            _pick(lambda s: s["source_kind"] == "orig_double" and s["is_clean"]),
            _pick(lambda s: s["source_kind"] == "recombined_double" and s["weak_first"] and s["snr_category"] == "regular"),
            _pick(lambda s: s["source_kind"] == "recombined_double" and (not s["weak_first"]) and s["snr_category"] == "regular"),
            _pick(lambda s: s["source_kind"] == "recombined_double" and s["weak_first"] and s["snr_category"] == "high_snr"),
            _pick(lambda s: s["source_kind"] == "recombined_double" and (not s["weak_first"]) and s["snr_category"] == "high_snr"),
            _pick(lambda s: s["source_kind"] == "recombined_double" and s["weak_first"] and s["is_clean"]),
            _pick(lambda s: s["source_kind"] == "recombined_double" and (not s["weak_first"]) and s["is_clean"]),
        ]

        h, w, fs = self.verified_pkg.height, self.verified_pkg.width, self.verified_pkg.fs_hz
        ch_offsets = self.verified_pkg.ch_offsets
        t_axis = np.arange(w, dtype=np.float64) / fs

        for slot in selected:
            noisy_f32, clean_f32, info = synthesize_slot(
                self.verified_pkg, slot, include_diagnostics=True
            )
            self.assertEqual(noisy_f32.dtype, np.float32)
            self.assertEqual(clean_f32.dtype, np.float32)
            self.assertEqual(noisy_f32.shape, (h, w))
            self.assertEqual(clean_f32.shape, (h, w))

            # 独立 float64 路径构造
            kind = slot["source_kind"]
            if kind in ("orig_single", "orig_double"):
                y_raw, sup_raw = self.verified_pkg.load_signal(slot["signal_family_id"])
                Y_ref = y_raw.astype(np.float64)
                M_ref = sup_raw.astype(np.bool_)
            else:
                y1_raw, sup1_raw = self.verified_pkg.load_signal(slot["early_family_id"])
                y2_raw, sup2_raw = self.verified_pkg.load_signal(slot["late_family_id"])
                d1 = int(round(fs * (slot["t1_sec"] - 1.4)))
                d2 = int(round(fs * (slot["t2_sec"] - 1.4)))
                self.assertEqual(d1, slot["early_shift"])
                self.assertEqual(d2, slot["late_shift"])
                y1_s = dyn._shift_wavefield(y1_raw.astype(np.float64), d1)
                y2_s = dyn._shift_wavefield(y2_raw.astype(np.float64), d2)
                sup1_s = dyn._shift_support(sup1_raw, d1)
                sup2_s = dyn._shift_support(sup2_raw, d2)

                r = float(slot["target_weak_ratio"])
                if slot["weak_first"]:
                    S = y2_s
                    W = y1_s * (r * dyn._rms_full(y2_s) / dyn._rms_full(y1_s))
                    Y_early, Y_late = W, S
                else:
                    S = y1_s
                    W = y2_s * (r * dyn._rms_full(y1_s) / dyn._rms_full(y2_s))
                    Y_early, Y_late = S, W

                actual_r = dyn._rms_full(W) / dyn._rms_full(S)
                self.assertLessEqual(abs(actual_r - r), 1e-5)
                self.assertAlmostEqual(info["achieved_weak_ratio"], actual_r, places=10)
                Y_ref = S + W
                M_ref = np.logical_or(sup1_s, sup2_s)

            self.assertEqual(info["support_count"], int(M_ref.sum()))

            x_back = noisy_f32.astype(np.float64)
            y_back = clean_f32.astype(np.float64)
            q_back = float(np.quantile(np.abs(x_back), 0.995, method="linear"))
            self.assertLessEqual(abs(q_back - 1.0), 1e-5)

            diag = info["diagnostics"]
            if slot["is_clean"]:
                self.assertIsNone(slot["noise_family_id"])
                np.testing.assert_array_equal(noisy_f32, clean_f32)
                self.assertIsNone(diag["full_snr_db"])
                self.assertIsNone(diag["support_snr_db"])
                bn_ref = None
            else:
                n0_raw = self.verified_pkg.load_noise(slot["noise_family_id"]).astype(np.float64)
                rms_y_m = dyn._rms_on_mask_1d(Y_ref, M_ref)
                rms_n_m = dyn._rms_on_mask_1d(n0_raw, M_ref)
                b_ref = rms_y_m / (rms_n_m * (10.0 ** (float(slot["target_snr_db"]) / 20.0)))
                bn_ref = b_ref * n0_raw
                X_ref = Y_ref + bn_ref
                q_ref = float(np.quantile(np.abs(X_ref), 0.995, method="linear"))
                np.testing.assert_allclose(noisy_f32, (X_ref / q_ref).astype(np.float32), atol=1e-6, rtol=1e-6)
                np.testing.assert_allclose(clean_f32, (Y_ref / q_ref).astype(np.float32), atol=1e-6, rtol=1e-6)

                # 从最终 float32 张量独立回算支持区 SNR
                snr_back = 20.0 * math.log10(
                    dyn._rms_on_mask_1d(y_back, M_ref) / dyn._rms_on_mask_1d(x_back - y_back, M_ref)
                )
                self.assertLessEqual(abs(snr_back - float(slot["target_snr_db"])), 0.01)

                # 独立复算全幅 SNR 与支持区 SNR 诊断量
                exp_full_snr = 20.0 * math.log10(dyn._rms_full(Y_ref) / dyn._rms_full(bn_ref))
                exp_sup_snr = 20.0 * math.log10(
                    dyn._rms_on_mask_1d(Y_ref, M_ref) / dyn._rms_on_mask_1d(bn_ref, M_ref)
                )
                self.assertAlmostEqual(diag["full_snr_db"], exp_full_snr, places=6)
                self.assertAlmostEqual(diag["support_snr_db"], exp_sup_snr, places=6)

            # 独立复算局部 SNR 与 H_i
            if kind == "recombined_double":
                s1 = self.verified_pkg.single_summaries[slot["early_family_id"]]
                s2 = self.verified_pkg.single_summaries[slot["late_family_id"]]
                l1 = np.abs(t_axis[None, :] - (slot["t1_sec"] + s1.slope * ch_offsets)[:, None]) <= (3.0 / s1.frequency_hz)
                l2 = np.abs(t_axis[None, :] - (slot["t2_sec"] + s2.slope * ch_offsets)[:, None]) <= (3.0 / s2.frequency_hz)
                exp_h_early = float(np.sum(Y_late[l1] ** 2) / np.sum(Y_early[l1] ** 2))
                exp_h_late = float(np.sum(Y_early[l2] ** 2) / np.sum(Y_late[l2] ** 2))
                self.assertAlmostEqual(diag["early"]["other_component_energy_ratio"], exp_h_early, places=6)
                self.assertAlmostEqual(diag["late"]["other_component_energy_ratio"], exp_h_late, places=6)
                exp_h_weak = exp_h_early if slot["weak_first"] else exp_h_late
                self.assertAlmostEqual(diag["weak_other_component_energy_ratio"], exp_h_weak, places=6)
                if not slot["is_clean"]:
                    assert bn_ref is not None
                    exp_loc_e = 20.0 * math.log10(
                        dyn._rms_on_mask_2d(Y_early, l1) / dyn._rms_on_mask_2d(bn_ref, l1)
                    )
                    exp_loc_l = 20.0 * math.log10(
                        dyn._rms_on_mask_2d(Y_late, l2) / dyn._rms_on_mask_2d(bn_ref, l2)
                    )
                    self.assertAlmostEqual(diag["early"]["local_snr_db"], exp_loc_e, places=6)
                    self.assertAlmostEqual(diag["late"]["local_snr_db"], exp_loc_l, places=6)
                    self.assertAlmostEqual(
                        diag["weak_local_snr_db"],
                        exp_loc_e if slot["weak_first"] else exp_loc_l,
                        places=6,
                    )
                else:
                    self.assertIsNone(diag["weak_local_snr_db"])
                    self.assertIsNone(diag["strong_local_snr_db"])

    # -----------------------------------------------------------------------
    # 6. 随机流隔离与幂等性
    # -----------------------------------------------------------------------
    def test_06_rng_isolation_and_idempotency(self) -> None:
        random.seed(13579)
        np.random.seed(24680)
        torch.manual_seed(97531)

        rng_before_init = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        dyn_cfg = {
            "enabled": True,
            "mode": "C",
            "schema_version": DYNAMIC_SCHEMA_VERSION,
            "data_seed": DEFAULT_DATA_SEED,
            "verify_sha256": True,
        }
        ds = DynamicTrainDataset(
            data_dir=str(self.pkg_dir),
            dynamic_cfg=dyn_cfg,
            total_epochs=4,
            expected_hw=(FIXTURE_H, FIXTURE_W),
        )
        rng_after_init = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        self._assert_nested_equal(rng_before_init, rng_after_init)

        # 乱序与重复读取逐位一致且不改全局 RNG
        rng_before_get = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        s0_a = ds[0]
        s150_a = ds[150]
        s239_a = ds[239]
        s_neg1 = ds[-1]
        s150_b = ds[150]
        s0_b = ds[0]
        rng_after_get = (random.getstate(), np.random.get_state(), torch.get_rng_state())

        self._assert_nested_equal(rng_before_get, rng_after_get)
        self._assert_nested_equal(s0_a, s0_b)
        self._assert_nested_equal(s150_a, s150_b)
        self._assert_nested_equal(s239_a, s_neg1)
        self.assertEqual(s0_a["local_index"], 0)
        self.assertEqual(s150_a["local_index"], 150)

        # set_epoch 越界报错
        for bad_ep in (-1, 4, True, "1"):
            with self.assertRaises(ValueError):
                ds.set_epoch(bad_ep)  # type: ignore[arg-type]

        # 合法切换轮次后哈希一致且同索引切换到新轮计划
        h1 = ds.set_epoch(1)
        self.assertEqual(h1, ds.get_epoch_plan_hash())
        self.assertEqual(h1, ds.get_epoch_plan_hash(1))
        self.assertEqual(h1, ds.get_epoch_plan(1)["plan_sha256"])
        s150_ep1 = ds[150]
        self.assertFalse(torch.equal(s150_a["noisy"], s150_ep1["noisy"]))
        exp_n, exp_c, _ = synthesize_slot(ds.package, ds.get_epoch_plan(1)["slots"][150])
        np.testing.assert_array_equal(s150_ep1["noisy"][0].numpy(), exp_n)
        np.testing.assert_array_equal(s150_ep1["clean"][0].numpy(), exp_c)

    # -----------------------------------------------------------------------
    # 7. 端到端动态训练、断点恢复、验证不改轨迹、篡改拒绝与日志修复
    # -----------------------------------------------------------------------
    def test_07_e2e_dynamic_training_resume_validation_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_val = _tiny_dynamic_config(epochs=2, with_validation=True, with_dynamic=True)
            cfg_noval = _tiny_dynamic_config(epochs=2, with_validation=False, with_dynamic=True)

            # (a) 连续 2 轮 (4 步) vs 跑 1 轮 (2 步) 后 resume 到第 2 轮 (4 步)
            out_cont = self._run_train_cli(root, "cont", self.data_dir, cfg_val, steps=4, resume=False)
            out_res = self._run_train_cli(root, "resumed", self.data_dir, cfg_val, steps=2, resume=False)
            self._run_train_cli(root, "resumed", self.data_dir, cfg_val, steps=4, resume=True, out_dir_override=out_res)

            # (b) 不启用验证的连续 2 轮
            out_noval = self._run_train_cli(root, "noval", self.data_dir, cfg_noval, steps=4, resume=False)

            ckpt_cont = trainer.load_checkpoint(str(out_cont / "checkpoints" / "last.pt"))
            ckpt_res = trainer.load_checkpoint(str(out_res / "checkpoints" / "last.pt"))
            ckpt_noval = trainer.load_checkpoint(str(out_noval / "checkpoints" / "last.pt"))

            for key in ("model", "optimizer", "rng_states", "global_step", "total_samples_processed"):
                self._assert_nested_equal(ckpt_cont[key], ckpt_res[key])
                self._assert_nested_equal(ckpt_cont[key], ckpt_noval[key])

            # 验证选模结果与 best.pt 一致（剔除墙钟时间 elapsed_seconds 及包含该字段的 last.pt 拷贝哈希）
            def _strip_wall_clock(vstate: Dict[str, Any]) -> Dict[str, Any]:
                out = copy.deepcopy(vstate)
                out.pop("best_checkpoint_sha256", None)
                if isinstance(out.get("last_result"), dict):
                    out["last_result"].pop("elapsed_seconds", None)
                return out

            self._assert_nested_equal(
                _strip_wall_clock(ckpt_cont["validation_state"]),
                _strip_wall_clock(ckpt_res["validation_state"]),
            )
            best_cont = trainer.load_checkpoint(str(out_cont / "checkpoints" / "best.pt"))
            best_res = trainer.load_checkpoint(str(out_res / "checkpoints" / "best.pt"))
            self._assert_nested_equal(best_cont["model"], best_res["model"])
            self.assertEqual(best_cont["global_step"], best_res["global_step"])

            # 每步 lr / mean_loss / grad_norm 逐条严格一致
            def _step_rows(p: Path) -> List[Dict[str, Any]]:
                rows = [json.loads(line) for line in (p / "training_log.jsonl").read_text(encoding="utf-8").splitlines()]
                return [r for r in rows if "event" not in r]

            self.assertEqual(_step_rows(out_cont), _step_rows(out_res))
            self.assertEqual(_step_rows(out_cont), _step_rows(out_noval))
            self.assertEqual(len(_step_rows(out_cont)), 4)

            # dynamic_audit 产物完整且一致
            for fname in ("package_verification.json", "schedule_summary.json", "epoch_plans.jsonl"):
                p_c = out_cont / "dynamic_audit" / fname
                p_r = out_res / "dynamic_audit" / fname
                self.assertTrue(p_c.is_file())
                self.assertEqual(p_c.read_text(encoding="utf-8"), p_r.read_text(encoding="utf-8"))

            # (c) 恢复拒绝：静态配置续跑动态 checkpoint、动态配置续跑静态 checkpoint、改 data_seed、篡改 NPZ、篡改 train_das_sha256
            # c1. 静态配置续跑动态 checkpoint（先把 cont 准备一个 1 轮可续跑的 dynamic ckpt）
            out_dyn_1ep = self._run_train_cli(root, "dyn_1ep", self.data_dir, cfg_noval, steps=2, resume=False)
            cfg_static = _tiny_dynamic_config(epochs=2, with_validation=False, with_dynamic=False)
            with self.assertRaisesRegex(ValueError, "dynamic"):
                self._run_train_cli(
                    root, "static_on_dyn", self.data_dir, cfg_static, steps=4, resume=True, out_dir_override=out_dyn_1ep
                )

            # c2. 动态配置续跑静态 checkpoint
            out_static_1ep = self._run_train_cli(root, "static_1ep", self.data_dir, cfg_static, steps=2, resume=False)
            with self.assertRaisesRegex(ValueError, "dynamic"):
                self._run_train_cli(
                    root, "dyn_on_static", self.data_dir, cfg_noval, steps=4, resume=True, out_dir_override=out_static_1ep
                )

            # c3. 改动 data_seed 拒绝恢复
            cfg_diff_seed = _tiny_dynamic_config(
                epochs=2, with_validation=False, with_dynamic=True, data_seed=DEFAULT_DATA_SEED + 1
            )
            with self.assertRaisesRegex(ValueError, "dynamic"):
                self._run_train_cli(
                    root, "diff_seed", self.data_dir, cfg_diff_seed, steps=4, resume=True, out_dir_override=out_dyn_1ep
                )

            # c4. 篡改 train_*.npz 拒绝恢复（既测 verify_sha256=True 也测 verify_sha256=False 时的 train_npz_manifest_sha256 核对）
            tamper_pkg = root / "tamper_pkg"
            shutil.copytree(self.pkg_dir, tamper_pkg)
            cfg_nosha = _tiny_dynamic_config(
                epochs=2, with_validation=False, with_dynamic=True, verify_sha256=False
            )
            out_tamper = self._run_train_cli(
                root, "tamper_run", tamper_pkg / "data", cfg_nosha, steps=2, resume=False
            )
            npz0 = tamper_pkg / "families" / "train_0000.npz"
            with np.load(npz0, allow_pickle=False) as z:
                y0, n0, sup0 = np.array(z["y"], copy=True), np.array(z["n0"], copy=True), np.array(z["snr_support"], copy=True)
            # 轻微扰动保持 manifest SNR/q 偏差仍合法，确保触发 train_npz_manifest_sha256 差异
            y0[0, 0] += np.float32(1e-6)
            np.savez(npz0, y=y0, n0=n0, snr_support=sup0)
            with self.assertRaisesRegex(ValueError, "train_npz_manifest_sha256"):
                self._run_train_cli(
                    root, "tamper_resume", tamper_pkg / "data", cfg_nosha, steps=4, resume=True, out_dir_override=out_tamper
                )
            # 若开启 verify_sha256=True，在数据集初始化阶段即因 SHA256 不匹配抛出 ValueError (DynamicDataIntegrityError)
            with self.assertRaises(ValueError):
                verify_v2a_train_package(str(tamper_pkg), expected_hw=(FIXTURE_H, FIXTURE_W), verify_sha256=True)

            # c5. 篡改 train_das_sha256 拒绝恢复
            ckpt_bad_sha = trainer.load_checkpoint(str(out_dyn_1ep / "checkpoints" / "last.pt"))
            ckpt_bad_sha["train_das_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "train_das_sha256"):
                trainer.validate_resume_checkpoint(
                    checkpoint=ckpt_bad_sha,
                    cfg=cfg_noval,
                    data_identity=ckpt_bad_sha["data_identity"],
                    world_size=1,
                    device_str="cpu",
                    smoke_test_limit=4,
                    use_cuda_bf16=False,
                )

            # (d) _reconcile_training_log_on_resume 测试
            # d1. 尾部截断半行自动修复，保留历史行，未提交步数计数准确
            log_trunc = root / "trunc.jsonl"
            log_trunc.write_bytes(
                b'{"global_step": 0, "loss": 1.0}\n'
                b'{"global_step": 1, "loss": 0.9}\n'
                b'{"global_step": 2, "loss": 0.8}\n'
                b'{"global_step": 3, "loss": 0.7}\n'
                b'{"global_step": 4, "lo'
            )
            uncommitted = trainer._reconcile_training_log_on_resume(str(log_trunc), committed_global_step=2)
            self.assertEqual(uncommitted, 2)  # steps 2 and 3
            repaired_lines = log_trunc.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(repaired_lines), 4)
            self.assertEqual([json.loads(l)["global_step"] for l in repaired_lines], [0, 1, 2, 3])

            # d2. 末尾有效行缺少换行符时自动补齐
            log_nonl = root / "nonl.jsonl"
            log_nonl.write_bytes(b'{"global_step": 0}\n{"global_step": 1}')
            uncommitted_nonl = trainer._reconcile_training_log_on_resume(str(log_nonl), committed_global_step=1)
            self.assertEqual(uncommitted_nonl, 1)
            self.assertTrue(log_nonl.read_bytes().endswith(b"\n"))

            # d3. 中部损坏必须抛 ValueError
            log_mid = root / "mid_corrupt.jsonl"
            log_mid.write_bytes(
                b'{"global_step": 0}\n'
                b'{"corrupt_middle"\n'
                b'{"global_step": 1}\n'
            )
            with self.assertRaisesRegex(ValueError, "中部损坏"):
                trainer._reconcile_training_log_on_resume(str(log_mid), committed_global_step=1)

            # d4. 非 dict JSON 行抛 ValueError
            log_nondict = root / "nondict.jsonl"
            log_nondict.write_bytes(b'[1, 2, 3]\n')
            with self.assertRaisesRegex(ValueError, "非 JSON 对象"):
                trainer._reconcile_training_log_on_resume(str(log_nondict), committed_global_step=1)

    # -----------------------------------------------------------------------
    # 8. 双卡分片与跨卡同步契约
    # -----------------------------------------------------------------------
    def test_08_distributed_sharding_and_sync_contracts(self) -> None:
        dyn_cfg = {
            "enabled": True,
            "mode": "C",
            "schema_version": DYNAMIC_SCHEMA_VERSION,
            "data_seed": DEFAULT_DATA_SEED,
            "verify_sha256": True,
        }
        ds_base = DynamicTrainDataset(
            data_dir=str(self.pkg_dir),
            dynamic_cfg=dyn_cfg,
            total_epochs=10,
            expected_hw=(FIXTURE_H, FIXTURE_W),
        )

        # (1) DistributedSampler 跨 10 轮严格无交集且并集恰为 0..239
        s0 = DistributedSampler(ds_base, num_replicas=2, rank=0, shuffle=True, seed=20261027, drop_last=False)
        s1 = DistributedSampler(ds_base, num_replicas=2, rank=1, shuffle=True, seed=20261027, drop_last=False)
        for ep in range(10):
            s0.set_epoch(ep)
            s1.set_epoch(ep)
            i0 = list(s0)
            i1 = list(s1)
            self.assertEqual(len(i0), 120)
            self.assertEqual(len(i1), 120)
            self.assertEqual(set(i0) & set(i1), set())
            self.assertEqual(set(i0) | set(i1), set(range(240)))

        # (2) 进程内双线程 mock 分布式原语测试 run_training_loop 跨卡契约
        class _MiniDynamicDS:
            def __init__(self, n: int = 8, plan_hash: str = "hash_ok", fail_on_idx: Optional[int] = None) -> None:
                self.n = n
                self.plan_hash = plan_hash
                self.fail_on_idx = fail_on_idx
                self.current_epoch = 0

            def __len__(self) -> int:
                return self.n

            def set_epoch(self, epoch: int) -> str:
                self.current_epoch = epoch
                return f"{self.plan_hash}_ep{epoch}"

            def __getitem__(self, index: int) -> Dict[str, Any]:
                if self.fail_on_idx is not None and index == self.fail_on_idx:
                    raise DynamicDataIntegrityError(f"injected fetch error at index {index}")
                x = torch.full((1, 4, 4), float(index + 1) * 0.1, dtype=torch.float32)
                return {"noisy": x, "clean": x * 0.5, "local_index": index}

        class _StaticSampler:
            def __init__(self, indices: Sequence[int]) -> None:
                self.indices = list(indices)

            def set_epoch(self, epoch: int) -> None:
                pass

            def __iter__(self):
                return iter(self.indices)

            def __len__(self) -> int:
                return len(self.indices)

        class _MockDDP(torch.nn.Module):
            def __init__(self, mod: torch.nn.Module) -> None:
                super().__init__()
                self.module = mod

            def forward(self, *args, **kwargs):
                return self.module(*args, **kwargs)

            def no_sync(self):
                return contextlib.nullcontext()

        t_cfg = _tiny_dynamic_config(epochs=1, micro_batch_size=2, accumulation_steps=2)["training"]
        d_cfg = _tiny_dynamic_config(epochs=1)["diffusion"]

        def _run_two_ranks(ds_pair, sampler_pair):
            coll = _InProcessCollective(world_size=2)
            errors: Dict[int, Optional[Exception]] = {0: None, 1: None}
            diffusions = [_FastDiffusion(), _FastDiffusion()]
            results: Dict[int, Any] = {}

            def _worker(rank: int) -> None:
                coll.set_rank(rank)
                torch.manual_seed(100)
                raw_m = torch.nn.Conv2d(1, 1, 1)
                ddp_m = _MockDDP(raw_m)
                opt = torch.optim.AdamW(raw_m.parameters(), lr=1e-4)
                loader = DataLoader(ds_pair[rank], batch_size=2, sampler=sampler_pair[rank], num_workers=0)
                try:
                    results[rank] = trainer.run_training_loop(
                        raw_model=raw_m,
                        ddp_model=ddp_m,
                        diffusion=diffusions[rank],
                        dataloader=loader,
                        sampler=sampler_pair[rank],
                        optimizer=opt,
                        device=torch.device("cpu"),
                        diff_cfg=d_cfg,
                        training_cfg=t_cfg,
                        smoke_test_limit=1,
                        total_epochs=1,
                        warmup_steps=1,
                        total_steps=1,
                        is_distributed=True,
                        rank=rank,
                        world_size=2,
                    )
                except Exception as exc:
                    errors[rank] = exc

            with patch.object(dist, "all_gather_object", side_effect=coll.all_gather_object), \
                 patch.object(dist, "all_reduce", side_effect=coll.all_reduce), \
                 patch.object(dist, "broadcast_object_list", side_effect=coll.broadcast_object_list):
                threads = [threading.Thread(target=_worker, args=(r,)) for r in (0, 1)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=20.0)
                    self.assertFalse(th.is_alive(), "模拟分布式线程超时卡死")
            return results, errors, diffusions

        # (2.0) 正常两卡同步通过
        res_ok, err_ok, diff_ok = _run_two_ranks(
            (_MiniDynamicDS(8, "same"), _MiniDynamicDS(8, "same")),
            (_StaticSampler([0, 2, 4, 6]), _StaticSampler([1, 3, 5, 7])),
        )
        self.assertIsNone(err_ok[0])
        self.assertIsNone(err_ok[1])
        self.assertEqual(res_ok[0][0], 1)
        self.assertEqual(res_ok[1][0], 1)
        self.assertGreater(diff_ok[0].training_losses_calls, 0)

        # (2a) 两 rank plan_hash 不一致 -> 双卡均报错退出，且未进入前向/反传
        _, err_hash, diff_hash = _run_two_ranks(
            (_MiniDynamicDS(8, "hash_A"), _MiniDynamicDS(8, "hash_B")),
            (_StaticSampler([0, 2, 4, 6]), _StaticSampler([1, 3, 5, 7])),
        )
        for r in (0, 1):
            self.assertIsInstance(err_hash[r], RuntimeError)
            self.assertIn("计划哈希不一致", str(err_hash[r]))
            self.assertEqual(diff_hash[r].training_losses_calls, 0)

        # (2b) 单 rank 在取样窗口抛异常 -> 另一正常 rank 在进入 forward/backward 前同步收到错误一起退出
        _, err_fetch, diff_fetch = _run_two_ranks(
            (_MiniDynamicDS(8, "same"), _MiniDynamicDS(8, "same", fail_on_idx=3)),
            (_StaticSampler([0, 2, 4, 6]), _StaticSampler([1, 3, 5, 7])),
        )
        for r in (0, 1):
            self.assertIsInstance(err_fetch[r], RuntimeError)
            self.assertIn("数据取样异常", str(err_fetch[r]))
            self.assertIn("injected fetch error", str(err_fetch[r]))
            self.assertEqual(diff_fetch[r].training_losses_calls, 0)

        # (2c-1) 分片存在重叠 -> 双卡均报错退出
        _, err_overlap, diff_overlap = _run_two_ranks(
            (_MiniDynamicDS(8, "same"), _MiniDynamicDS(8, "same")),
            (_StaticSampler([0, 2, 4, 6]), _StaticSampler([0, 3, 5, 7])),
        )
        for r in (0, 1):
            self.assertIsInstance(err_overlap[r], RuntimeError)
            self.assertIn("重叠", str(err_overlap[r]))
            self.assertEqual(diff_overlap[r].training_losses_calls, 0)

        # (2c-2) 分片存在遗漏 -> 双卡均报错退出
        _, err_omit, diff_omit = _run_two_ranks(
            (_MiniDynamicDS(8, "same"), _MiniDynamicDS(8, "same")),
            (_StaticSampler([0, 2, 4]), _StaticSampler([1, 3, 5])),
        )
        for r in (0, 1):
            self.assertIsInstance(err_omit[r], RuntimeError)
            self.assertIn("并集", str(err_omit[r]))
            self.assertEqual(diff_omit[r].training_losses_calls, 0)

    # -----------------------------------------------------------------------
    # 9. CPU 预检 CLI 端到端测试
    # -----------------------------------------------------------------------
    def test_09_preflight_cli_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _tiny_dynamic_config(epochs=20, with_validation=True, with_dynamic=True)
            cfg["validation"]["interval_epochs"] = 20
            cfg_path = root / "preflight_cfg.json"
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

            out_dir = root / "preflight_out"
            argv = [
                "--config",
                str(cfg_path),
                "--data-dir",
                str(self.pkg_dir),
                "--output-dir",
                str(out_dir),
                "--max-epochs",
                "20",
                "--full-synthesis-epochs",
                "0,1,19",
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                rc = preflight_cli.main(argv)
            self.assertEqual(rc, 0)

            report_path = out_dir / "preflight_report.json"
            csv_path = out_dir / "schedule_epochs_summary.csv"
            crosstabs_path = out_dir / "crosstabs_20epoch.json"
            md_path = out_dir / "preflight_summary.md"
            for p in (report_path, csv_path, crosstabs_path, md_path):
                self.assertTrue(p.is_file(), f"缺少预检产物: {p}")

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["overall_passed"])
            self.assertTrue(report["config_validation"]["train_validator_native_dynamic"])
            self.assertTrue(all(report["checks"].values()))
            self.assertEqual(report["independent_verification"]["full_synthesis_checked_count"], 720)
            self.assertEqual(report["independent_verification"]["full_synthesis_failed_count"], 0)
            self.assertEqual(report["independent_verification"]["boundary_failed_count"], 0)
            self.assertEqual(len(report["low_freq_native_margin_singles"]), 2)

            with csv_path.open("r", encoding="utf-8", newline="") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 20)

            ct = json.loads(crosstabs_path.read_text(encoding="utf-8"))
            self.assertEqual(len(ct["blocks"]), 1)
            self.assertEqual(ct["blocks"][0]["order_x_weak_freq_x_ratio_x_snr_cat"]["zero_cells"], [])
            self.assertEqual(ct["blocks"][0]["order_x_weak_freq_x_ratio_x_snr_cat"]["num_cells"], 54)
            self.assertEqual(ct["blocks"][0]["t1_bin_x_delta_bin_x_noise_bundle"]["num_cells"], 56)
            self.assertIn("通过 (PASS)", md_path.read_text(encoding="utf-8"))

            # 输出目录已存在时拒绝覆盖
            with self.assertRaises(FileExistsError):
                preflight_cli.main(argv)

            # 输出目录位于数据目录内部或等于数据目录时拒绝
            for bad_out in (self.pkg_dir / "nested_preflight", self.pkg_dir):
                bad_argv = list(argv)
                bad_argv[bad_argv.index(str(out_dir))] = str(bad_out)
                with self.assertRaises(ValueError):
                    preflight_cli.main(bad_argv)


if __name__ == "__main__":
    unittest.main()
