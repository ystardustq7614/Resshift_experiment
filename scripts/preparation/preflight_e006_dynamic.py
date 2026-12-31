"""E006 方案 C 动态训练 CPU 数据预检 CLI。

在正式 GPU 训练前，对 v2a 训练数据包、全轮次方案 C 轻量排表、完整合成轮次与
全局边界样本执行独立 float64 复算核验，并原子写出结构化报告与可读摘要。
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import functools
import hashlib
import inspect
import json
import math
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_FULL_SYNTHESIS_EPOCHS: Tuple[int, ...] = (0, 1, 19, 299)
REGULAR_SNRS: Tuple[float, ...] = (-3.0, 0.0, 3.0, 6.0, 10.0, 15.0)
HIGH_SNRS: Tuple[float, ...] = (20.0, 25.0, 30.0)
LOW_FREQ_NATIVE_MARGIN_THRESHOLD_HZ: float = 3.0 / 0.35  # ~8.57142857 Hz
MAX_ENERGY_LOSS_LIMIT: float = 0.005
MAX_SUPPORT_LOSS_LIMIT: float = 0.25
Q995_TOL: float = 1e-5
RATIO_TOL: float = 1e-5
SNR_DB_TOL: float = 0.01
TENSOR_DIFF_TOL: float = 1e-5
LOSS_MATCH_TOL: float = 1e-7
GUARD_PAD_S: float = 0.05

_MISSING = object()


def _get_field(obj: Any, *names: str, default: Any = _MISSING) -> Any:
    """从对象属性或字典键按候选名顺序取值。"""
    for name in names:
        if isinstance(obj, dict):
            if name in obj:
                return obj[name]
        else:
            if hasattr(obj, name):
                return getattr(obj, name)
    if default is not _MISSING:
        return default
    raise KeyError(f"对象 {type(obj).__name__} 缺少必需字段之一: {names}")


def _to_jsonable(obj: Any) -> Any:
    """递归转换为严格有限的 JSON 可序列化对象。"""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"检测到非有限浮点数，禁止写入 JSON: {obj!r}")
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"检测到非有限 NumPy 浮点数，禁止写入 JSON: {obj!r}")
        return val
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, set):
        return [_to_jsonable(v) for v in sorted(obj, key=str)]
    if hasattr(obj, "__dict__"):
        return _to_jsonable(vars(obj))
    raise TypeError(f"无法将类型 {type(obj).__name__} 转换为 JSON 对象")


def _sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1048576)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_git_status(repo_root: Path) -> Dict[str, Any]:
    head = None
    dirty = None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        head = res.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = bool(st.stdout.strip())
    except Exception:
        pass
    return {"git_head": head, "git_dirty": dirty}


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _write_json_atomic(path: Path, payload: Any) -> None:
    clean_payload = _to_jsonable(payload)
    text = json.dumps(clean_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _write_text_atomic(path, text)


def _write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _ensure_output_dir_safe(output_dir: Path, forbidden_roots: Sequence[Path]) -> None:
    """拒绝覆盖已有输出目录，且禁止输出目录等于或位于任意数据目录内部。"""
    norm_out = os.path.normcase(os.path.realpath(str(output_dir)))
    for root in forbidden_roots:
        norm_root = os.path.normcase(os.path.realpath(str(root)))
        if norm_out == norm_root:
            raise ValueError(f"输出目录不能等于数据目录: {output_dir}")
        try:
            common = os.path.commonpath([norm_out, norm_root])
            is_inside = common == norm_root
        except ValueError:
            is_inside = False
        if is_inside:
            raise ValueError(f"输出目录不能位于数据目录内部: {output_dir} in {root}")
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖: {output_dir}")


def _resolve_full_synthesis_epochs(raw_arg: Optional[str], num_epochs: int) -> List[int]:
    """解析完整合成核查的 0-based epoch 列表。"""
    if num_epochs <= 0:
        raise ValueError(f"num_epochs 必须为正整数，当前为: {num_epochs}")
    if raw_arg is not None:
        parts = [p.strip() for p in raw_arg.split(",") if p.strip() != ""]
        if not parts:
            raise ValueError("--full-synthesis-epochs 不能为空")
        epochs: List[int] = []
        for token in parts:
            try:
                val = int(token)
            except ValueError as exc:
                raise ValueError(f"--full-synthesis-epochs 包含非法整数: {token!r}") from exc
            if val < 0 or val >= num_epochs:
                raise ValueError(
                    f"--full-synthesis-epochs 中的 epoch={val} 超出有效范围 [0, {num_epochs - 1}]"
                )
            if val not in epochs:
                epochs.append(val)
        return sorted(epochs)

    selected = [e for e in DEFAULT_FULL_SYNTHESIS_EPOCHS if 0 <= e < num_epochs]
    last_epoch = num_epochs - 1
    if last_epoch not in selected:
        selected.append(last_epoch)
    return sorted(set(selected))


def _load_and_validate_config(
    config_path: Path,
    validate_dynamic_config_fn: Any,
    train_validate_fn: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """读取并校验配置文件，返回 (cfg, validation_meta)。"""
    if not config_path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError("配置文件顶层必须为 JSON 对象")
    if "dynamic" not in cfg or not isinstance(cfg["dynamic"], dict):
        raise ValueError("E006 动态预检要求配置包含顶级 'dynamic' 对象")

    dyn_cfg = validate_dynamic_config_fn(cfg["dynamic"])
    if isinstance(dyn_cfg, dict):
        cfg["dynamic"] = dyn_cfg
    else:
        dyn_cfg = cfg["dynamic"]

    if not dyn_cfg.get("enabled", False):
        raise ValueError("dynamic.enabled 必须为 true")
    if dyn_cfg.get("mode") != "C":
        raise ValueError(f"本预检脚本仅针对方案 C，当前 dynamic.mode={dyn_cfg.get('mode')!r}")

    train_validator_native_dynamic = True
    try:
        train_validate_fn(cfg)
    except ValueError as exc:
        msg = str(exc)
        if "dynamic" in msg and ("未知" in msg or "顶级键" in msg):
            # train_das.validate_and_resolve_config 尚未接入 dynamic 键时，仍严格校验其余基础段
            base_cfg = {k: v for k, v in cfg.items() if k != "dynamic"}
            train_validate_fn(base_cfg)
            train_validator_native_dynamic = False
        else:
            raise

    meta = {
        "config_path": str(config_path.resolve()),
        "config_sha256": _sha256_file(config_path),
        "train_validator_native_dynamic": train_validator_native_dynamic,
        "dynamic_config": dict(dyn_cfg),
    }
    return cfg, meta


def _normalize_family_metadata(raw_meta: Any) -> Dict[str, Dict[str, Any]]:
    """将 family_metadata 统一为 {family_id: dict}。"""
    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_meta, dict):
        for fid, item in raw_meta.items():
            if dataclasses.is_dataclass(item) and not isinstance(item, type):
                d = dataclasses.asdict(item)
            elif isinstance(item, dict):
                d = dict(item)
            else:
                d = dict(vars(item))
            d.setdefault("family_id", str(fid))
            out[str(fid)] = d
    elif isinstance(raw_meta, (list, tuple)):
        for item in raw_meta:
            if dataclasses.is_dataclass(item) and not isinstance(item, type):
                d = dataclasses.asdict(item)
            elif isinstance(item, dict):
                d = dict(item)
            else:
                d = dict(vars(item))
            fid = str(d["family_id"])
            out[fid] = d
    else:
        raise TypeError(f"无法解析 family_metadata 类型: {type(raw_meta).__name__}")
    return out


def _shift_noncircular(arr: np.ndarray, shift_samples: int) -> np.ndarray:
    """沿最后一维做非循环平移，移出部分丢弃，空位补 0 或 False。"""
    w = arr.shape[-1]
    out = np.zeros_like(arr)
    if shift_samples == 0:
        out[...] = arr
    elif shift_samples > 0:
        if shift_samples < w:
            out[..., shift_samples:] = arr[..., :-shift_samples]
    else:
        k = -shift_samples
        if k < w:
            out[..., :-k] = arr[..., k:]
    return out


def _rms_full(z: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(z, dtype=np.float64), dtype=np.float64)))


def _rms_masked(z: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool)
    if m.ndim == 1:
        if not np.any(m):
            raise ValueError("一维支持区掩码为空")
        sub = z[:, m]
    elif m.ndim == 2:
        if not np.any(m):
            raise ValueError("二维局部窗掩码为空")
        sub = z[m]
    else:
        raise ValueError(f"不支持的掩码维度: {m.ndim}")
    return float(np.sqrt(np.mean(np.square(sub, dtype=np.float64), dtype=np.float64)))


def _estimate_packet_window(
    n_channels: int,
    n_samples: int,
    fs_hz: float,
    center_s: float,
    slope_s_per_ch: float,
    freq_hz: float,
    guard_s: float = 0.0,
) -> np.ndarray:
    """按方案 §3.2 构造二维局部估计窗 (guard_s=0) 或保护窗 (guard_s=0.05)。"""
    ch = np.arange(n_channels, dtype=np.float64)
    arr_c = float(center_s) + float(slope_s_per_ch) * (ch - (n_channels - 1) / 2.0)
    half_w = 3.0 / float(freq_hz) + float(guard_s)
    t_grid = np.arange(n_samples, dtype=np.float64) / float(fs_hz)
    return (t_grid[None, :] >= (arr_c[:, None] - half_w)) & (
        t_grid[None, :] <= (arr_c[:, None] + half_w)
    )


def _check_pair_guard_geometry(
    n_channels: int,
    n_samples: int,
    fs_hz: float,
    t1: float,
    slope1: float,
    f1: float,
    t2: float,
    slope2: float,
    f2: float,
) -> Dict[str, Any]:
    """独立检查双包保护窗是否越界或相交（方案 §3.2）。"""
    ch = np.arange(n_channels, dtype=np.float64)
    c_mid = (n_channels - 1) / 2.0
    arr1 = float(t1) + float(slope1) * (ch - c_mid)
    arr2 = float(t2) + float(slope2) * (ch - c_mid)
    hw1 = 3.0 / float(f1) + GUARD_PAD_S
    hw2 = 3.0 / float(f2) + GUARD_PAD_S
    left1 = arr1 - hw1
    right1 = arr1 + hw1
    left2 = arr2 - hw2
    right2 = arr2 + hw2
    min_left1 = float(np.min(left1))
    max_right1 = float(np.max(right1))
    min_left2 = float(np.min(left2))
    max_right2 = float(np.max(right2))
    min_gap = float(np.min(left2 - right1))
    t_max = float(n_samples - 1) / float(fs_hz)

    in_bounds = (
        min_left1 >= 0.0
        and max_right1 <= t_max
        and min_left2 >= 0.0
        and max_right2 <= t_max
    )
    disjoint = min_gap > 0.0
    return {
        "in_bounds": bool(in_bounds),
        "disjoint": bool(disjoint),
        "min_left1_s": min_left1,
        "max_right2_s": max_right2,
        "min_guard_gap_s": min_gap,
    }


class _RawFamilyStore:
    """独立只读加载原始训练 NPZ，并预计算 120 个单包的 O(1) 截断损失前缀表。"""

    def __init__(
        self,
        package_dir: Path,
        family_meta: Dict[str, Dict[str, Any]],
        shape_hw: Tuple[int, int],
        fs_hz: float,
    ) -> None:
        self.package_dir = Path(package_dir)
        self.family_meta = family_meta
        self.shape_hw = (int(shape_hw[0]), int(shape_hw[1]))
        self.fs_hz = float(fs_hz)
        self._load_cached = functools.lru_cache(maxsize=128)(self._load_uncached)

        self.single_prefix_energy: Dict[str, np.ndarray] = {}
        self.single_total_energy: Dict[str, float] = {}
        self.single_prefix_support: Dict[str, np.ndarray] = {}
        self.single_total_support: Dict[str, int] = {}
        self.native_margin_report: List[Dict[str, Any]] = []
        self._precompute_singles()

    def _resolve_npz_path(self, family_id: str) -> Path:
        meta = self.family_meta[family_id]
        rel = meta.get("path") or f"families/{family_id}.npz"
        path = self.package_dir / rel
        if not path.is_file():
            raise FileNotFoundError(f"找不到训练家族 NPZ 文件: {path}")
        return path

    def _load_uncached(self, family_id: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        path = self._resolve_npz_path(family_id)
        with np.load(path, allow_pickle=False) as z:
            y = np.array(z["y"], dtype=np.float64, copy=True)
            n0 = np.array(z["n0"], dtype=np.float64, copy=True)
            sup = np.array(z["snr_support"], dtype=bool, copy=True)
        if y.shape != self.shape_hw or n0.shape != self.shape_hw:
            raise ValueError(f"{family_id} 波形形状异常: y={y.shape}, n0={n0.shape}, 期望={self.shape_hw}")
        if sup.shape != (self.shape_hw[1],):
            raise ValueError(f"{family_id} snr_support 形状异常: {sup.shape}, 期望={(self.shape_hw[1],)}")
        return y, n0, sup

    def load(self, family_id: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._load_cached(family_id)

    def _precompute_singles(self) -> None:
        h, w = self.shape_hw
        for fid, meta in sorted(self.family_meta.items()):
            if int(meta.get("phase_count", 0)) != 1:
                continue
            y, _, sup = self.load(fid)
            col_e = np.sum(np.square(y, dtype=np.float64), axis=0, dtype=np.float64)
            pref_e = np.empty(w + 1, dtype=np.float64)
            pref_e[0] = 0.0
            np.cumsum(col_e, out=pref_e[1:])
            tot_e = float(pref_e[-1])
            if not (math.isfinite(tot_e) and tot_e > 0.0):
                raise ValueError(f"单包 {fid} 能量非正或非有限: {tot_e}")

            sup_i = sup.astype(np.int64)
            pref_s = np.empty(w + 1, dtype=np.int64)
            pref_s[0] = 0
            np.cumsum(sup_i, out=pref_s[1:])
            tot_s = int(pref_s[-1])
            if tot_s <= 0:
                raise ValueError(f"单包 {fid} 原 snr_support 为空")

            self.single_prefix_energy[fid] = pref_e
            self.single_total_energy[fid] = tot_e
            self.single_prefix_support[fid] = pref_s
            self.single_total_support[fid] = tot_s

            # 独立检查原生局部估计窗是否超出原生 snr_support 左缘（如 f < 8.57 Hz 的 6 个单包）
            freq_hz = float(meta["frequencies"][0])
            slope = float(meta["slopes"][0])
            center_s = float(meta["centers"][0])
            win = _estimate_packet_window(h, w, self.fs_hz, center_s, slope, freq_hz, guard_s=0.0)
            win_t = win.any(axis=0)
            uncovered_t = win_t & (~sup)
            uncovered_count = int(np.count_nonzero(uncovered_t))
            if freq_hz < LOW_FREQ_NATIVE_MARGIN_THRESHOLD_HZ or uncovered_count > 0:
                sup_indices = np.flatnonzero(sup)
                win_indices = np.flatnonzero(win_t)
                left_overhang = int(max(0, int(sup_indices[0]) - int(win_indices[0]))) if win_indices.size else 0
                right_overhang = int(max(0, int(win_indices[-1]) - int(sup_indices[-1]))) if win_indices.size else 0
                self.native_margin_report.append(
                    {
                        "family_id": fid,
                        "frequency_hz": freq_hz,
                        "half_window_s": 3.0 / freq_hz,
                        "slope_s_per_ch": slope,
                        "center_s": center_s,
                        "below_8p57_hz": bool(freq_hz < LOW_FREQ_NATIVE_MARGIN_THRESHOLD_HZ),
                        "native_uncovered_time_samples": uncovered_count,
                        "native_left_overhang_samples": left_overhang,
                        "native_left_overhang_s": left_overhang / self.fs_hz,
                        "native_right_overhang_samples": right_overhang,
                    }
                )

    def compute_shift_losses(self, family_id: str, shift_samples: int) -> Tuple[float, float]:
        w = self.shape_hw[1]
        pref_e = self.single_prefix_energy[family_id]
        tot_e = self.single_total_energy[family_id]
        pref_s = self.single_prefix_support[family_id]
        tot_s = self.single_total_support[family_id]

        if shift_samples == 0:
            return 0.0, 0.0
        if shift_samples > 0:
            if shift_samples >= w:
                return 1.0, 1.0
            kept_end = w - shift_samples
            e_loss = (tot_e - float(pref_e[kept_end])) / tot_e
            s_loss = (tot_s - int(pref_s[kept_end])) / float(tot_s)
            return max(0.0, float(e_loss)), max(0.0, float(s_loss))
        k = -shift_samples
        if k >= w:
            return 1.0, 1.0
        e_loss = float(pref_e[k]) / tot_e
        s_loss = int(pref_s[k]) / float(tot_s)
        return max(0.0, float(e_loss)), max(0.0, float(s_loss))


def _normalize_kind(raw_kind: Any) -> str:
    s = str(raw_kind).strip().lower()
    if s in ("orig_single", "single", "original_single"):
        return "orig_single"
    if s in ("orig_double", "double", "original_double"):
        return "orig_double"
    if s in ("recombined", "recombined_double", "recomb", "recomb_double"):
        return "recombined"
    raise ValueError(f"无法识别的槽位样本类型: {raw_kind!r}")


def _infer_ratio_band(r: float) -> int:
    if 0.05 - 1e-9 <= r <= 0.10 + 1e-9:
        return 0
    if 0.20 - 1e-9 <= r <= 0.40 + 1e-9:
        return 1
    if 0.60 - 1e-9 <= r <= 0.90 + 1e-9:
        return 2
    raise ValueError(f"弱强比 r={r} 不在任何合法档位内")


def _infer_t1_bin(t1: float) -> int:
    if 1.0 - 1e-9 <= t1 < 1.6 - 1e-12:
        return 0
    if 1.6 - 1e-9 <= t1 < 2.2 + 1e-9:
        return 1
    raise ValueError(f"首包中心 t1={t1} 不在合法区间 [1.0, 2.2) 内")


def _infer_delta_bin(delta: float) -> int:
    if 1.2 - 1e-9 <= delta < 2.0 - 1e-12:
        return 0
    if 2.0 - 1e-9 <= delta < 2.8 + 1e-9:
        return 1
    raise ValueError(f"中心间隔 delta={delta} 不在合法区间 [1.2, 2.8) 内")


def _parse_slot(
    slot: Any,
    epoch_fallback: int,
    slot_idx_fallback: int,
    family_meta: Dict[str, Dict[str, Any]],
    fs_hz: float,
) -> Dict[str, Any]:
    """将排表槽位规范化为统一字典，兼容常见冻结字段命名。"""
    epoch = int(_get_field(slot, "epoch", default=epoch_fallback))
    slot_index = int(_get_field(slot, "slot_index", "local_index", "index", default=slot_idx_fallback))
    kind = _normalize_kind(
        _get_field(slot, "kind", "source_kind", "signal_kind", "sample_kind", "source_type")
    )

    snr_raw = _get_field(slot, "snr_db", "target_snr_db", default=None)
    is_clean_raw = _get_field(slot, "is_clean", default=None)
    snr_cat_raw = _get_field(slot, "snr_category", "obs_category", "snr_regime", default=None)

    if snr_raw is None:
        is_clean = True if is_clean_raw is None else bool(is_clean_raw)
        snr_db: Optional[float] = None
    else:
        snr_db = float(snr_raw)
        is_clean = False if is_clean_raw is None else bool(is_clean_raw)

    if is_clean:
        snr_category = "clean"
        snr_db = None
    elif snr_cat_raw is not None:
        cat_s = str(snr_cat_raw).strip().lower()
        if cat_s in ("regular", "normal", "base"):
            snr_category = "regular"
        elif cat_s in ("high_snr", "high"):
            snr_category = "high_snr"
        elif cat_s == "clean":
            snr_category = "clean"
        else:
            raise ValueError(f"无法识别的 snr_category: {snr_cat_raw!r}")
    else:
        if snr_db in REGULAR_SNRS:
            snr_category = "regular"
        elif snr_db in HIGH_SNRS:
            snr_category = "high_snr"
        else:
            raise ValueError(f"无法将 snr_db={snr_db!r} 映射到常规/高 SNR 类别")

    noise_family_id = _get_field(
        slot, "noise_family_id", "noise_id", "bg_family_id", "noise_source_id", default=None
    )
    if noise_family_id is not None:
        noise_family_id = str(noise_family_id)
    noise_bundle_id = _get_field(slot, "noise_bundle_id", default=None)
    if noise_bundle_id is None and noise_family_id is not None:
        noise_bundle_id = family_meta[noise_family_id].get("noise_bundle_id")
    if noise_bundle_id is not None:
        noise_bundle_id = str(noise_bundle_id)

    rec: Dict[str, Any] = {
        "epoch": epoch,
        "slot_index": slot_index,
        "kind": kind,
        "is_clean": is_clean,
        "snr_category": snr_category,
        "snr_db": snr_db,
        "noise_family_id": noise_family_id,
        "noise_bundle_id": noise_bundle_id,
    }

    if kind in ("orig_single", "orig_double"):
        fid = str(
            _get_field(
                slot,
                "family_id",
                "signal_family_id",
                "source_family_id",
                "primary_family_id",
            )
        )
        rec["family_id"] = fid
        rec["frequency_bands"] = list(family_meta[fid]["frequency_bands"])
        return rec

    # recombined double
    early_id = _get_field(
        slot,
        "early_family_id",
        "first_family_id",
        "family_id_1",
        "source_1_id",
        "p1_family_id",
        default=None,
    )
    late_id = _get_field(
        slot,
        "late_family_id",
        "second_family_id",
        "family_id_2",
        "source_2_id",
        "p2_family_id",
        default=None,
    )
    if early_id is None or late_id is None:
        src_ids = _get_field(slot, "source_family_ids", "family_ids")
        early_id, late_id = src_ids[0], src_ids[1]
    early_id = str(early_id)
    late_id = str(late_id)

    weak_first_raw = _get_field(slot, "weak_first", default=None)
    if weak_first_raw is None:
        weak_pos = _get_field(slot, "weak_position", default=None)
        if weak_pos is not None:
            weak_first = int(weak_pos) == 0
        else:
            order_s = str(_get_field(slot, "order", "strength_order", "weak_role")).strip().lower()
            if order_s in ("weak_first", "early", "wf"):
                weak_first = True
            elif order_s in ("strong_first", "late", "sf", "weak_second"):
                weak_first = False
            else:
                raise ValueError(f"无法解析强弱顺序字段: {order_s!r}")
    else:
        weak_first = bool(weak_first_raw)

    t1 = float(_get_field(slot, "t1_sec", "t1", "t1_s", "early_center_s", "t_early"))
    t2 = float(_get_field(slot, "t2_sec", "t2", "t2_s", "late_center_s", "t_late"))
    delta_raw = _get_field(slot, "delta_sec", "delta", "delta_s", default=None)
    delta = float(t2 - t1) if delta_raw is None else float(delta_raw)
    r = float(_get_field(slot, "target_weak_ratio", "ratio", "weak_ratio", "r"))

    t0_1 = float(family_meta[early_id]["centers"][0])
    t0_2 = float(family_meta[late_id]["centers"][0])
    d1_raw = _get_field(slot, "early_shift", "shift_1", "shift_early", "d1", "shift_samples_1", default=None)
    d2_raw = _get_field(slot, "late_shift", "shift_2", "shift_late", "d2", "shift_samples_2", default=None)
    d1 = int(round(fs_hz * (t1 - t0_1))) if d1_raw is None else int(d1_raw)
    d2 = int(round(fs_hz * (t2 - t0_2))) if d2_raw is None else int(d2_raw)

    ratio_band_raw = _get_field(slot, "r_bin", "ratio_band", "weak_ratio_band", default=None)
    ratio_band = _infer_ratio_band(r) if ratio_band_raw is None else int(ratio_band_raw)
    t1_bin_raw = _get_field(slot, "t1_bin", "t1_band", default=None)
    t1_bin = _infer_t1_bin(t1) if t1_bin_raw is None else int(t1_bin_raw)
    delta_bin_raw = _get_field(slot, "delta_bin", "delta_band", default=None)
    delta_bin = _infer_delta_bin(delta) if delta_bin_raw is None else int(delta_bin_raw)

    early_fb = int(family_meta[early_id]["frequency_bands"][0])
    late_fb = int(family_meta[late_id]["frequency_bands"][0])
    weak_fb = early_fb if weak_first else late_fb
    strong_fb = late_fb if weak_first else early_fb

    rec.update(
        {
            "early_family_id": early_id,
            "late_family_id": late_id,
            "weak_first": weak_first,
            "t1": t1,
            "t2": t2,
            "delta": delta,
            "ratio": r,
            "shift_1": d1,
            "shift_2": d2,
            "ratio_band": ratio_band,
            "t1_bin": t1_bin,
            "delta_bin": delta_bin,
            "early_freq_band": early_fb,
            "late_freq_band": late_fb,
            "weak_freq_band": weak_fb,
            "strong_freq_band": strong_fb,
            "pair_index": _get_field(slot, "pair_idx", "pair_index", "pair_id", default=None),
            "retries": _get_field(slot, "retries", "retry_count", "pair_retries", default=None),
            "slot_energy_loss_1": _get_field(slot, "early_energy_loss", "energy_loss_1", default=None),
            "slot_energy_loss_2": _get_field(slot, "late_energy_loss", "energy_loss_2", default=None),
            "slot_support_loss_1": _get_field(slot, "early_support_loss", "support_loss_1", default=None),
            "slot_support_loss_2": _get_field(slot, "late_support_loss", "support_loss_2", default=None),
        }
    )
    return rec


def _extract_plan_slots(plan: Any) -> Sequence[Any]:
    if isinstance(plan, (list, tuple)):
        return plan
    return _get_field(plan, "slots")


def _summarize_quantiles(values: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "count": 0,
            "mean": None,
            "min": None,
            "p05": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p95": None,
            "max": None,
        }
    if not np.all(np.isfinite(arr)):
        raise ValueError("统计分位数时检测到非有限值")
    qs = np.quantile(arr, [0.05, 0.25, 0.50, 0.75, 0.95], method="linear")
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "p05": float(qs[0]),
        "p25": float(qs[1]),
        "p50": float(qs[2]),
        "p75": float(qs[3]),
        "p95": float(qs[4]),
        "max": float(np.max(arr)),
    }


def _summarize_h_ratio(values: Sequence[float]) -> Dict[str, Any]:
    stats = _summarize_quantiles(values)
    arr = np.asarray(values, dtype=np.float64)
    gt1_count = int(np.count_nonzero(arr > 1.0)) if arr.size else 0
    stats["gt_1_count"] = gt1_count
    stats["gt_1_fraction"] = float(gt1_count / arr.size) if arr.size else None
    return stats


def _bin_weak_local_snr(values: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    c_lt_m10 = int(np.count_nonzero(arr < -10.0))
    c_m10_0 = int(np.count_nonzero((arr >= -10.0) & (arr < 0.0)))
    c_0_10 = int(np.count_nonzero((arr >= 0.0) & (arr < 10.0)))
    c_ge_10 = int(np.count_nonzero(arr >= 10.0))
    return {
        "count": n,
        "counts": {
            "lt_-10": c_lt_m10,
            "-10_to_0": c_m10_0,
            "0_to_10": c_0_10,
            "ge_10": c_ge_10,
        },
        "fractions": {
            "lt_-10": float(c_lt_m10 / n) if n else None,
            "-10_to_0": float(c_m10_0 / n) if n else None,
            "0_to_10": float(c_0_10 / n) if n else None,
            "ge_10": float(c_ge_10 / n) if n else None,
        },
    }


def _verify_slot_independently(
    store: _RawFamilyStore,
    slot_norm: Dict[str, Any],
    noisy_f32: np.ndarray,
    clean_f32: np.ndarray,
    info: Any,
) -> Dict[str, Any]:
    """用独立 float64 路径复算平移、强弱比、支持区并集、配噪 SNR、q99.5 与局部诊断量。"""
    h, w = store.shape_hw
    fs_hz = store.fs_hz
    errors: List[str] = []

    noisy_arr = np.asarray(noisy_f32)
    clean_arr = np.asarray(clean_f32)
    if noisy_arr.shape == (h, w) and clean_arr.shape == (h, w):
        noisy_2d = noisy_arr
        clean_2d = clean_arr
    elif noisy_arr.shape == (1, h, w) and clean_arr.shape == (1, h, w):
        noisy_2d = noisy_arr[0]
        clean_2d = clean_arr[0]
    else:
        errors.append(
            f"张量形状异常: noisy={noisy_arr.shape}, clean={clean_arr.shape}, 期望={(h, w)} 或 {(1, h, w)}"
        )
        noisy_2d = noisy_arr
        clean_2d = clean_arr
    if noisy_arr.dtype != np.float32 or clean_arr.dtype != np.float32:
        errors.append(
            f"张量 dtype 异常: noisy={noisy_arr.dtype}, clean={clean_arr.dtype}, 期望=float32"
        )
    if not np.all(np.isfinite(noisy_arr)) or not np.all(np.isfinite(clean_arr)):
        errors.append("输出张量包含 NaN 或 Inf")

    if errors:
        return {
            "epoch": slot_norm["epoch"],
            "slot_index": slot_norm["slot_index"],
            "kind": slot_norm["kind"],
            "passed": False,
            "errors": errors,
        }

    x = noisy_2d.astype(np.float64)
    y = clean_2d.astype(np.float64)

    q_actual = float(np.quantile(np.abs(x), 0.995, method="linear"))
    q_err = abs(q_actual - 1.0)
    if not math.isfinite(q_actual) or q_err > Q995_TOL:
        errors.append(f"q99.5 偏差超限: q={q_actual:.9f}, |q-1|={q_err:.3e} > {Q995_TOL}")

    kind = slot_norm["kind"]
    is_clean = slot_norm["is_clean"]
    target_snr = slot_norm["snr_db"]

    ratio_err: Optional[float] = None
    snr_err_db: Optional[float] = None
    tensor_diff_noisy: Optional[float] = None
    tensor_diff_clean: Optional[float] = None
    e_loss_1: Optional[float] = None
    e_loss_2: Optional[float] = None
    s_loss_1: Optional[float] = None
    s_loss_2: Optional[float] = None
    guard_geom: Optional[Dict[str, Any]] = None

    diag: Dict[str, Any] = {
        "epoch": slot_norm["epoch"],
        "slot_index": slot_norm["slot_index"],
        "kind": kind,
        "is_clean": is_clean,
        "snr_category": slot_norm["snr_category"],
        "target_snr_db": target_snr,
    }

    if kind == "recombined":
        early_id = slot_norm["early_family_id"]
        late_id = slot_norm["late_family_id"]
        if early_id == late_id:
            errors.append(f"重组双包两个来源相同: {early_id}")

        y1_raw, _, sup1_raw = store.load(early_id)
        y2_raw, _, sup2_raw = store.load(late_id)
        meta1 = store.family_meta[early_id]
        meta2 = store.family_meta[late_id]

        t0_1 = float(meta1["centers"][0])
        t0_2 = float(meta2["centers"][0])
        t1 = float(slot_norm["t1"])
        t2 = float(slot_norm["t2"])
        d1_expected = int(round(fs_hz * (t1 - t0_1)))
        d2_expected = int(round(fs_hz * (t2 - t0_2)))
        d1 = int(slot_norm["shift_1"])
        d2 = int(slot_norm["shift_2"])
        if d1 != d1_expected or d2 != d2_expected:
            errors.append(f"平移点数不匹配: slot=({d1},{d2}) vs expected=({d1_expected},{d2_expected})")

        y1_s = _shift_noncircular(y1_raw, d1)
        y2_s = _shift_noncircular(y2_raw, d2)
        sup1_s = _shift_noncircular(sup1_raw, d1)
        sup2_s = _shift_noncircular(sup2_raw, d2)

        e1_orig = float(np.sum(np.square(y1_raw, dtype=np.float64)))
        e2_orig = float(np.sum(np.square(y2_raw, dtype=np.float64)))
        e1_sh = float(np.sum(np.square(y1_s, dtype=np.float64)))
        e2_sh = float(np.sum(np.square(y2_s, dtype=np.float64)))
        e_loss_1 = 1.0 - e1_sh / e1_orig
        e_loss_2 = 1.0 - e2_sh / e2_orig

        s1_orig = int(np.count_nonzero(sup1_raw))
        s2_orig = int(np.count_nonzero(sup2_raw))
        s1_sh = int(np.count_nonzero(sup1_s))
        s2_sh = int(np.count_nonzero(sup2_s))
        s_loss_1 = 1.0 - s1_sh / float(s1_orig)
        s_loss_2 = 1.0 - s2_sh / float(s2_orig)

        if s1_sh <= 0 or s2_sh <= 0:
            errors.append(f"移后支持区为空: s1={s1_sh}, s2={s2_sh}")
        if e_loss_1 > MAX_ENERGY_LOSS_LIMIT + 1e-12 or e_loss_2 > MAX_ENERGY_LOSS_LIMIT + 1e-12:
            errors.append(f"移后能量损失超限: ({e_loss_1:.6f}, {e_loss_2:.6f}) > {MAX_ENERGY_LOSS_LIMIT}")
        if s_loss_1 > MAX_SUPPORT_LOSS_LIMIT + 1e-12 or s_loss_2 > MAX_SUPPORT_LOSS_LIMIT + 1e-12:
            errors.append(f"移后支持点损失超限: ({s_loss_1:.6f}, {s_loss_2:.6f}) > {MAX_SUPPORT_LOSS_LIMIT}")

        guard_geom = _check_pair_guard_geometry(
            h,
            w,
            fs_hz,
            t1,
            float(meta1["slopes"][0]),
            float(meta1["frequencies"][0]),
            t2,
            float(meta2["slopes"][0]),
            float(meta2["frequencies"][0]),
        )
        if not guard_geom["in_bounds"] or not guard_geom["disjoint"]:
            errors.append(f"保护窗越界或相交: {guard_geom}")

        weak_first = bool(slot_norm["weak_first"])
        r_target = float(slot_norm["ratio"])
        if weak_first:
            strong_src, weak_src = y2_s, y1_s
        else:
            strong_src, weak_src = y1_s, y2_s

        r_strong_src = _rms_full(strong_src)
        r_weak_src = _rms_full(weak_src)
        if not (r_strong_src > 0.0 and r_weak_src > 0.0):
            errors.append(f"重组分量 RMS 非正: strong={r_strong_src}, weak={r_weak_src}")
            S = strong_src
            W = weak_src
        else:
            S = strong_src
            W = weak_src * (r_target * r_strong_src / r_weak_src)
            r_actual = _rms_full(W) / _rms_full(S)
            ratio_err = abs(r_actual - r_target)
            if ratio_err > RATIO_TOL:
                errors.append(f"弱强比复算偏差超限: actual={r_actual:.9f}, target={r_target:.9f}, err={ratio_err:.3e}")

        Y_ref = S + W
        M_ref = sup1_s | sup2_s
        if not np.any(M_ref):
            errors.append("重组支持区并集为空")

        Y_early = W if weak_first else S
        Y_late = S if weak_first else W

        L_early = _estimate_packet_window(
            h, w, fs_hz, t1, float(meta1["slopes"][0]), float(meta1["frequencies"][0]), guard_s=0.0
        )
        L_late = _estimate_packet_window(
            h, w, fs_hz, t2, float(meta2["slopes"][0]), float(meta2["frequencies"][0]), guard_s=0.0
        )
        e_early_in_early = float(np.sum(np.square(Y_early[L_early], dtype=np.float64)))
        e_late_in_early = float(np.sum(np.square(Y_late[L_early], dtype=np.float64)))
        e_late_in_late = float(np.sum(np.square(Y_late[L_late], dtype=np.float64)))
        e_early_in_late = float(np.sum(np.square(Y_early[L_late], dtype=np.float64)))
        if e_early_in_early <= 0.0 or e_late_in_late <= 0.0:
            errors.append("重组包各自局部估计窗内信号能量非正")
        else:
            h_early = e_late_in_early / e_early_in_early
            h_late = e_early_in_late / e_late_in_late
            diag["H_early"] = float(h_early)
            diag["H_late"] = float(h_late)
            diag["H_weak"] = float(h_early if weak_first else h_late)
            diag["H_strong"] = float(h_late if weak_first else h_early)
            diag["weak_first"] = weak_first
            diag["weak_freq_band"] = int(slot_norm["weak_freq_band"])
            diag["ratio_band"] = int(slot_norm["ratio_band"])
    else:
        fid = slot_norm["family_id"]
        y_raw, _, sup_raw = store.load(fid)
        Y_ref = y_raw
        M_ref = sup_raw
        if not np.any(M_ref):
            errors.append(f"原样本 {fid} 支持区为空")

    if is_clean:
        if not np.array_equal(noisy_arr, clean_arr):
            errors.append("Clean 样本 noisy 与 clean 未逐位相等")
        q_ref = float(np.quantile(np.abs(Y_ref), 0.995, method="linear"))
        if not (math.isfinite(q_ref) and q_ref > 0.0):
            errors.append(f"Clean 样本独立 q_ref 非正: {q_ref}")
        else:
            clean_ref = (Y_ref / q_ref).astype(np.float32)
            tensor_diff_clean = float(np.max(np.abs(clean_2d.astype(np.float64) - clean_ref.astype(np.float64))))
            tensor_diff_noisy = float(np.max(np.abs(noisy_2d.astype(np.float64) - clean_ref.astype(np.float64))))
            if tensor_diff_clean > TENSOR_DIFF_TOL:
                errors.append(f"Clean 样本与独立构造偏差超限: max_diff={tensor_diff_clean:.3e}")
    else:
        noise_fid = slot_norm["noise_family_id"]
        if noise_fid is None:
            errors.append("含噪样本缺少 noise_family_id")
        else:
            _, N_ref, _ = store.load(noise_fid)
            r_y_m = _rms_masked(Y_ref, M_ref)
            r_n_m = _rms_masked(N_ref, M_ref)
            if not (r_y_m > 0.0 and r_n_m > 0.0):
                errors.append(f"支持区 RMS 非正: R(Y,M)={r_y_m}, R(N,M)={r_n_m}")
            else:
                b_ref = r_y_m / (r_n_m * (10.0 ** (float(target_snr) / 20.0)))
                bN = b_ref * N_ref
                X_ref = Y_ref + bN
                q_ref = float(np.quantile(np.abs(X_ref), 0.995, method="linear"))
                if not (math.isfinite(q_ref) and q_ref > 0.0):
                    errors.append(f"含噪样本独立 q_ref 非正: {q_ref}")
                else:
                    noisy_ref = (X_ref / q_ref).astype(np.float32)
                    clean_ref = (Y_ref / q_ref).astype(np.float32)
                    tensor_diff_noisy = float(
                        np.max(np.abs(noisy_2d.astype(np.float64) - noisy_ref.astype(np.float64)))
                    )
                    tensor_diff_clean = float(
                        np.max(np.abs(clean_2d.astype(np.float64) - clean_ref.astype(np.float64)))
                    )
                    if tensor_diff_noisy > TENSOR_DIFF_TOL or tensor_diff_clean > TENSOR_DIFF_TOL:
                        errors.append(
                            f"含噪张量与独立构造偏差超限: noisy={tensor_diff_noisy:.3e}, clean={tensor_diff_clean:.3e}"
                        )

                # 从最终返回张量（float32 -> float64）直接回算支持区 SNR 与全幅 SNR（方案 §4 第 5 步）
                noise_from_tensor = x - y
                r_y_t_m = _rms_masked(y, M_ref)
                r_n_t_m = _rms_masked(noise_from_tensor, M_ref)
                r_y_t_full = _rms_full(y)
                r_n_t_full = _rms_full(noise_from_tensor)
                if not (r_y_t_m > 0.0 and r_n_t_m > 0.0 and r_y_t_full > 0.0 and r_n_t_full > 0.0):
                    errors.append("最终张量回算 RMS 非正")
                else:
                    snr_support_actual = 20.0 * math.log10(r_y_t_m / r_n_t_m)
                    snr_full_actual = 20.0 * math.log10(r_y_t_full / r_n_t_full)
                    snr_err_db = abs(snr_support_actual - float(target_snr))
                    if snr_err_db > SNR_DB_TOL:
                        errors.append(
                            f"支持区 SNR 回算偏差超限: actual={snr_support_actual:.6f} dB, "
                            f"target={target_snr} dB, err={snr_err_db:.6f} dB > {SNR_DB_TOL}"
                        )
                    diag["full_snr_db"] = float(snr_full_actual)
                    diag["support_snr_db"] = float(snr_support_actual)

                # 局部 SNR 诊断量（使用独立 float64 分量与 bN）
                if kind == "recombined":
                    r_n_early = _rms_masked(bN, L_early)
                    r_n_late = _rms_masked(bN, L_late)
                    r_y_early = _rms_masked(Y_early, L_early)
                    r_y_late = _rms_masked(Y_late, L_late)
                    if r_n_early <= 0.0 or r_n_late <= 0.0 or r_y_early <= 0.0 or r_y_late <= 0.0:
                        errors.append("重组局部窗 RMS 非正")
                    else:
                        ls_early = 20.0 * math.log10(r_y_early / r_n_early)
                        ls_late = 20.0 * math.log10(r_y_late / r_n_late)
                        diag["local_snr_early_db"] = float(ls_early)
                        diag["local_snr_late_db"] = float(ls_late)
                        diag["local_snr_weak_db"] = float(ls_early if slot_norm["weak_first"] else ls_late)
                        diag["local_snr_strong_db"] = float(ls_late if slot_norm["weak_first"] else ls_early)
                elif kind == "orig_single":
                    meta = store.family_meta[slot_norm["family_id"]]
                    L_single = _estimate_packet_window(
                        h,
                        w,
                        fs_hz,
                        float(meta["centers"][0]),
                        float(meta["slopes"][0]),
                        float(meta["frequencies"][0]),
                        guard_s=0.0,
                    )
                    r_y_l = _rms_masked(Y_ref, L_single)
                    r_n_l = _rms_masked(bN, L_single)
                    if r_y_l <= 0.0 or r_n_l <= 0.0:
                        errors.append("原单包局部窗 RMS 非正")
                    else:
                        diag["local_snr_single_db"] = float(20.0 * math.log10(r_y_l / r_n_l))
                elif kind == "orig_double":
                    meta = store.family_meta[slot_norm["family_id"]]
                    L_p1 = _estimate_packet_window(
                        h,
                        w,
                        fs_hz,
                        float(meta["centers"][0]),
                        float(meta["slopes"][0]),
                        float(meta["frequencies"][0]),
                        guard_s=0.0,
                    )
                    L_p2 = _estimate_packet_window(
                        h,
                        w,
                        fs_hz,
                        float(meta["centers"][1]),
                        float(meta["slopes"][1]),
                        float(meta["frequencies"][1]),
                        guard_s=0.0,
                    )
                    L_union = L_p1 | L_p2
                    r_y_u = _rms_masked(Y_ref, L_union)
                    r_n_u = _rms_masked(bN, L_union)
                    r_y_p1 = _rms_masked(Y_ref, L_p1)
                    r_n_p1 = _rms_masked(bN, L_p1)
                    r_y_p2 = _rms_masked(Y_ref, L_p2)
                    r_n_p2 = _rms_masked(bN, L_p2)
                    if min(r_y_u, r_n_u, r_y_p1, r_n_p1, r_y_p2, r_n_p2) <= 0.0:
                        errors.append("原双包局部窗 RMS 非正")
                    else:
                        diag["local_snr_orig_double_union_db"] = float(20.0 * math.log10(r_y_u / r_n_u))
                        diag["local_snr_orig_double_p1_db"] = float(20.0 * math.log10(r_y_p1 / r_n_p1))
                        diag["local_snr_orig_double_p2_db"] = float(20.0 * math.log10(r_y_p2 / r_n_p2))

    # 若 synthesize_slot 返回了 info 中的支持区或损失指标，顺带做交叉一致性检查
    if isinstance(info, dict):
        if "q995" in info and info["q995"] is not None:
            info_q = float(info["q995"])
            if not (math.isfinite(info_q) and info_q > 0.0):
                errors.append(f"info['q995'] 非正或非有限: {info_q}")

    return {
        "epoch": slot_norm["epoch"],
        "slot_index": slot_norm["slot_index"],
        "kind": kind,
        "is_clean": is_clean,
        "target_snr_db": target_snr,
        "passed": len(errors) == 0,
        "errors": errors,
        "q_err": q_err,
        "ratio_err": ratio_err,
        "snr_err_db": snr_err_db,
        "tensor_diff_noisy": tensor_diff_noisy,
        "tensor_diff_clean": tensor_diff_clean,
        "energy_loss_1": e_loss_1,
        "energy_loss_2": e_loss_2,
        "support_loss_1": s_loss_1,
        "support_loss_2": s_loss_2,
        "guard_geometry": guard_geom,
        "diagnostics": diag,
    }


def _audit_full_schedule(
    plans: Sequence[Any],
    epoch_plan_hashes: Sequence[str],
    schedule_audit: Any,
    store: _RawFamilyStore,
    low_freq_single_ids: Sequence[str],
) -> Dict[str, Any]:
    """扫描全部 num_epochs 轮轻量计划：核对硬配额、9 轮频带覆盖、20 轮交叉表并抽取边界样本。"""
    num_epochs = len(plans)
    family_meta = store.family_meta
    fs_hz = store.fs_hz

    all_single_ids = {fid for fid, m in family_meta.items() if int(m.get("phase_count", 0)) == 1}
    all_double_ids = {fid for fid, m in family_meta.items() if int(m.get("phase_count", 0)) == 2}
    all_noise_bundles = sorted({str(m["noise_bundle_id"]) for m in family_meta.values()})

    quota_errors: List[str] = []
    loss_consistency_errors: List[str] = []
    epoch_rows: List[Dict[str, Any]] = []

    prev_unordered_pairs: Optional[set[Tuple[str, str]]] = None
    prev_orig_single_ids: Optional[set[str]] = None
    prev_orig_double_ids: Optional[set[str]] = None
    prev_single_reg_counts: Optional[Dict[float, int]] = None

    # 9 轮完整块频带覆盖计数器：block_idx -> (ratio_band, t1_bin, delta_bin, early_fb, late_fb) -> pair count
    nine_block_counts: Dict[int, Counter[Tuple[int, int, int, int, int]]] = defaultdict(Counter)

    # 20 轮交叉表聚合：block_idx -> table1 & table2
    block20_table1: Dict[int, Counter[Tuple[str, int, int, str]]] = defaultdict(Counter)
    block20_table2: Dict[int, Counter[Tuple[int, int, str]]] = defaultdict(Counter)

    # 边界候选集合
    pair_energy_candidates: List[Tuple[float, int, int, Tuple[str, str, float, float], Dict[str, Any]]] = []
    pair_support_candidates: List[Tuple[float, int, int, Tuple[str, str, float, float], Dict[str, Any]]] = []

    extreme_slots: Dict[str, Optional[Tuple[float, int, int, int, Dict[str, Any]]]] = {
        "max_t2": None,
        "min_t1": None,
        "min_delta": None,
        "max_delta": None,
        "min_r": None,
        "max_r": None,
    }
    low_freq_early_best: Dict[str, Optional[Tuple[float, int, int, int, Dict[str, Any]]]] = {
        fid: None for fid in low_freq_single_ids
    }
    low_freq_late_best: Dict[str, Optional[Tuple[float, int, int, int, Dict[str, Any]]]] = {
        fid: None for fid in low_freq_single_ids
    }

    audit_per_epoch = None
    if schedule_audit is not None:
        audit_per_epoch = _get_field(schedule_audit, "per_epoch", "epoch_summaries", "epochs", default=None)

    def _update_extreme(key: str, score: float, is_noisy_pref: int, ep: int, si: int, rec: Dict[str, Any], maximize: bool) -> None:
        cur = extreme_slots[key]
        cand_key = (score if maximize else -score, is_noisy_pref, -ep, -si)
        if cur is None or cand_key > (cur[0] if maximize else -cur[0], cur[1], -cur[2], -cur[3]):
            extreme_slots[key] = (score, is_noisy_pref, ep, si, rec)

    total_retries_all = 0
    max_energy_loss_global = 0.0
    max_support_loss_global = 0.0

    for ep in range(num_epochs):
        plan = plans[ep]
        raw_slots = _extract_plan_slots(plan)
        if len(raw_slots) != 240:
            quota_errors.append(f"epoch {ep}: 槽位数量={len(raw_slots)} != 240")

        parsed_slots: List[Dict[str, Any]] = []
        seen_slot_indices: set[int] = set()
        for idx, raw_s in enumerate(raw_slots):
            rec = _parse_slot(raw_s, ep, idx, family_meta, fs_hz)
            parsed_slots.append(rec)
            seen_slot_indices.add(rec["slot_index"])

        if seen_slot_indices != set(range(240)):
            quota_errors.append(f"epoch {ep}: slot_index 未精确覆盖 0..239")

        kind_cat_counts: Counter[Tuple[str, str]] = Counter()
        kind_snr_counts: Counter[Tuple[str, Optional[float]]] = Counter()
        snr_total_counts: Counter[Optional[float]] = Counter()
        orig_single_ids: List[str] = []
        orig_double_ids: List[str] = []
        orig_single_fb_counts: Counter[int] = Counter()
        noise_family_ids: List[str] = []
        noise_bundle_counts: Counter[str] = Counter()

        recomb_slots: List[Dict[str, Any]] = []
        recomb_strong_ids: List[str] = []
        recomb_weak_ids: List[str] = []
        recomb_cell_order_counts: Counter[Tuple[int, int, int, bool]] = Counter()
        recomb_ratio_order_cat_counts: Counter[Tuple[int, bool, str]] = Counter()
        recomb_ratio_order_snr_counts: Counter[Tuple[int, bool, Optional[float]]] = Counter()
        seen_pairs_this_epoch: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
        unordered_pairs_this_epoch: set[Tuple[str, str]] = set()

        ep_max_e_loss = 0.0
        ep_max_s_loss = 0.0
        ep_retries_by_pair: Dict[Any, int] = {}

        block9 = ep // 9
        block20 = ep // 20

        for rec in parsed_slots:
            kind = rec["kind"]
            cat = rec["snr_category"]
            snr_db = rec["snr_db"]
            kind_cat_counts[(kind, cat)] += 1
            kind_snr_counts[(kind, snr_db)] += 1
            snr_total_counts[snr_db] += 1

            if rec["is_clean"]:
                if rec["noise_family_id"] is not None:
                    quota_errors.append(f"epoch {ep} slot {rec['slot_index']}: Clean 槽位不应绑定 noise_family_id")
            else:
                if rec["noise_family_id"] is None:
                    quota_errors.append(f"epoch {ep} slot {rec['slot_index']}: 含噪槽位缺少 noise_family_id")
                else:
                    noise_family_ids.append(rec["noise_family_id"])
                    noise_bundle_counts[str(rec["noise_bundle_id"])] += 1

            if kind == "orig_single":
                fid = rec["family_id"]
                orig_single_ids.append(fid)
                orig_single_fb_counts[int(family_meta[fid]["frequency_bands"][0])] += 1
            elif kind == "orig_double":
                orig_double_ids.append(rec["family_id"])
            else:
                recomb_slots.append(rec)
                early_id = rec["early_family_id"]
                late_id = rec["late_family_id"]
                if early_id == late_id:
                    quota_errors.append(f"epoch {ep} slot {rec['slot_index']}: 重组包同源 {early_id}")
                if rec["weak_first"]:
                    recomb_weak_ids.append(early_id)
                    recomb_strong_ids.append(late_id)
                else:
                    recomb_strong_ids.append(early_id)
                    recomb_weak_ids.append(late_id)

                recomb_cell_order_counts[(rec["ratio_band"], rec["t1_bin"], rec["delta_bin"], rec["weak_first"])] += 1
                recomb_ratio_order_cat_counts[(rec["ratio_band"], rec["weak_first"], cat)] += 1
                recomb_ratio_order_snr_counts[(rec["ratio_band"], rec["weak_first"], snr_db)] += 1

                # 20 轮交叉表
                order_label = "weak_first" if rec["weak_first"] else "strong_first"
                block20_table1[block20][(order_label, rec["weak_freq_band"], rec["ratio_band"], cat)] += 1
                if not rec["is_clean"] and rec["noise_bundle_id"] is not None:
                    block20_table2[block20][(rec["t1_bin"], rec["delta_bin"], rec["noise_bundle_id"])] += 1

                # 独立 O(1) 截断损失计算
                el1, sl1 = store.compute_shift_losses(early_id, rec["shift_1"])
                el2, sl2 = store.compute_shift_losses(late_id, rec["shift_2"])
                rec["computed_energy_loss_1"] = el1
                rec["computed_energy_loss_2"] = el2
                rec["computed_support_loss_1"] = sl1
                rec["computed_support_loss_2"] = sl2
                slot_max_e = max(el1, el2)
                slot_max_s = max(sl1, sl2)
                ep_max_e_loss = max(ep_max_e_loss, slot_max_e)
                ep_max_s_loss = max(ep_max_s_loss, slot_max_s)

                if slot_max_e > MAX_ENERGY_LOSS_LIMIT + 1e-12:
                    quota_errors.append(
                        f"epoch {ep} slot {rec['slot_index']}: 能量损失超限 ({el1:.6f}, {el2:.6f})"
                    )
                if slot_max_s > MAX_SUPPORT_LOSS_LIMIT + 1e-12:
                    quota_errors.append(
                        f"epoch {ep} slot {rec['slot_index']}: 支持点损失超限 ({sl1:.6f}, {sl2:.6f})"
                    )

                # 若槽位本身带了损失字段，检查一致性
                for name, slot_v, comp_v in (
                    ("energy_loss_1", rec["slot_energy_loss_1"], el1),
                    ("energy_loss_2", rec["slot_energy_loss_2"], el2),
                    ("support_loss_1", rec["slot_support_loss_1"], sl1),
                    ("support_loss_2", rec["slot_support_loss_2"], sl2),
                ):
                    if slot_v is not None and abs(float(slot_v) - comp_v) > LOSS_MATCH_TOL:
                        loss_consistency_errors.append(
                            f"epoch {ep} slot {rec['slot_index']} {name}: slot={slot_v} vs indep={comp_v}"
                        )

                pair_sig = (early_id, late_id, rec["shift_1"], rec["shift_2"])
                unordered_pairs_this_epoch.add((min(early_id, late_id), max(early_id, late_id)))
                is_noisy_pref = 0 if rec["is_clean"] else 1
                if pair_sig not in seen_pairs_this_epoch:
                    seen_pairs_this_epoch[pair_sig] = rec
                    if ep < (num_epochs // 9) * 9:
                        nine_block_counts[block9][
                            (
                                rec["ratio_band"],
                                rec["t1_bin"],
                                rec["delta_bin"],
                                rec["early_freq_band"],
                                rec["late_freq_band"],
                            )
                        ] += 1
                    pair_key_f = (early_id, late_id, rec["t1"], rec["t2"])
                    pair_energy_candidates.append((slot_max_e, is_noisy_pref, ep, pair_key_f, rec))
                    pair_support_candidates.append((slot_max_s, is_noisy_pref, ep, pair_key_f, rec))
                elif is_noisy_pref > (0 if seen_pairs_this_epoch[pair_sig]["is_clean"] else 1):
                    # 同一对若第二个槽位是含噪而第一个是 Clean，优先用含噪槽位作边界代表
                    seen_pairs_this_epoch[pair_sig] = rec
                    pair_key_f = (early_id, late_id, rec["t1"], rec["t2"])
                    pair_energy_candidates.append((slot_max_e, is_noisy_pref, ep, pair_key_f, rec))
                    pair_support_candidates.append((slot_max_s, is_noisy_pref, ep, pair_key_f, rec))

                if rec["retries"] is not None:
                    p_key = rec["pair_index"] if rec["pair_index"] is not None else pair_sig
                    ep_retries_by_pair[p_key] = max(ep_retries_by_pair.get(p_key, 0), int(rec["retries"]))

                # 极值边界候选
                _update_extreme("max_t2", rec["t2"], is_noisy_pref, ep, rec["slot_index"], rec, maximize=True)
                _update_extreme("min_t1", rec["t1"], is_noisy_pref, ep, rec["slot_index"], rec, maximize=False)
                _update_extreme("min_delta", rec["delta"], is_noisy_pref, ep, rec["slot_index"], rec, maximize=False)
                _update_extreme("max_delta", rec["delta"], is_noisy_pref, ep, rec["slot_index"], rec, maximize=True)
                _update_extreme("min_r", rec["ratio"], is_noisy_pref, ep, rec["slot_index"], rec, maximize=False)
                _update_extreme("max_r", rec["ratio"], is_noisy_pref, ep, rec["slot_index"], rec, maximize=True)

                # 低频单包代表：早包优先最小 t1（最紧左缘），晚包优先最大 t2（最紧右缘）
                if early_id in low_freq_early_best:
                    cur = low_freq_early_best[early_id]
                    cand = (-rec["t1"], is_noisy_pref, -ep, -rec["slot_index"])
                    if cur is None or cand > (-cur[0], cur[1], -cur[2], -cur[3]):
                        low_freq_early_best[early_id] = (rec["t1"], is_noisy_pref, ep, rec["slot_index"], rec)
                if late_id in low_freq_late_best:
                    cur = low_freq_late_best[late_id]
                    cand = (rec["t2"], is_noisy_pref, -ep, -rec["slot_index"])
                    if cur is None or cand > (cur[0], cur[1], -cur[2], -cur[3]):
                        low_freq_late_best[late_id] = (rec["t2"], is_noisy_pref, ep, rec["slot_index"], rec)

        # ---- 逐轮硬配额校验（方案 §3 & §3.1） ----
        expected_matrix = {
            ("orig_single", "regular"): 45,
            ("orig_single", "high_snr"): 9,
            ("orig_single", "clean"): 6,
            ("orig_double", "regular"): 45,
            ("orig_double", "high_snr"): 9,
            ("orig_double", "clean"): 6,
            ("recombined", "regular"): 90,
            ("recombined", "high_snr"): 18,
            ("recombined", "clean"): 12,
        }
        for key, exp_val in expected_matrix.items():
            got = kind_cat_counts[key]
            if got != exp_val:
                quota_errors.append(f"epoch {ep}: 配额 {key} = {got} != {exp_val}")

        for s in REGULAR_SNRS:
            if snr_total_counts[s] != 30:
                quota_errors.append(f"epoch {ep}: 常规档 {s} dB 总数={snr_total_counts[s]} != 30")
            c_s = kind_snr_counts[("orig_single", s)]
            c_d = kind_snr_counts[("orig_double", s)]
            c_r = kind_snr_counts[("recombined", s)]
            if c_s not in (7, 8) or c_d not in (7, 8) or (c_s + c_d) != 15:
                quota_errors.append(f"epoch {ep}: 常规档 {s} dB 原单/原双=({c_s},{c_d}) 不符合互补 7/8")
            if c_r != 15:
                quota_errors.append(f"epoch {ep}: 常规档 {s} dB 重组数={c_r} != 15")

        cur_single_reg = {s: kind_snr_counts[("orig_single", s)] for s in REGULAR_SNRS}
        if prev_single_reg_counts is not None and ep % 2 == 1:
            for s in REGULAR_SNRS:
                if cur_single_reg[s] + prev_single_reg_counts[s] != 15:
                    quota_errors.append(
                        f"epoch {ep - 1}/{ep}: 原单常规档 {s} dB 两轮和="
                        f"{prev_single_reg_counts[s] + cur_single_reg[s]} != 15"
                    )
        prev_single_reg_counts = cur_single_reg

        for s in HIGH_SNRS:
            if snr_total_counts[s] != 12:
                quota_errors.append(f"epoch {ep}: 高 SNR {s} dB 总数={snr_total_counts[s]} != 12")
            if kind_snr_counts[("orig_single", s)] != 3 or kind_snr_counts[("orig_double", s)] != 3:
                quota_errors.append(f"epoch {ep}: 高 SNR {s} dB 原单/原双不等于 3")
            if kind_snr_counts[("recombined", s)] != 6:
                quota_errors.append(f"epoch {ep}: 高 SNR {s} dB 重组不等于 6")

        if [orig_single_fb_counts[b] for b in (0, 1, 2)] != [20, 20, 20]:
            quota_errors.append(f"epoch {ep}: 原单频带分布={dict(orig_single_fb_counts)} != 20/20/20")

        if len(set(orig_single_ids)) != 60 or len(set(orig_double_ids)) != 60:
            quota_errors.append(f"epoch {ep}: 原单/原双存在轮内重复")
        if ep % 2 == 1 and prev_orig_single_ids is not None and prev_orig_double_ids is not None:
            if prev_orig_single_ids | set(orig_single_ids) != all_single_ids:
                quota_errors.append(f"epoch {ep - 1}/{ep}: 原单两轮未恰好覆盖 120 个单包")
            if prev_orig_double_ids | set(orig_double_ids) != all_double_ids:
                quota_errors.append(f"epoch {ep - 1}/{ep}: 原双两轮未恰好覆盖 120 个双包")
        prev_orig_single_ids = set(orig_single_ids)
        prev_orig_double_ids = set(orig_double_ids)

        if len(set(recomb_strong_ids)) != 120 or set(recomb_strong_ids) != all_single_ids:
            quota_errors.append(f"epoch {ep}: 重组强包未恰好覆盖全部 120 个单包")
        if len(set(recomb_weak_ids)) != 120 or set(recomb_weak_ids) != all_single_ids:
            quota_errors.append(f"epoch {ep}: 重组弱包未恰好覆盖全部 120 个单包")
        if len(seen_pairs_this_epoch) != 60:
            quota_errors.append(f"epoch {ep}: 重组唯一配对数={len(seen_pairs_this_epoch)} != 60")

        for rb in (0, 1, 2):
            for t1b in (0, 1):
                for db in (0, 1):
                    for wf in (True, False):
                        if recomb_cell_order_counts[(rb, t1b, db, wf)] != 5:
                            quota_errors.append(
                                f"epoch {ep}: 格(r={rb},t1={t1b},d={db},wf={wf})="
                                f"{recomb_cell_order_counts[(rb, t1b, db, wf)]} != 5"
                            )
            for wf in (True, False):
                if recomb_ratio_order_cat_counts[(rb, wf, "regular")] != 15:
                    quota_errors.append(f"epoch {ep}: (r={rb},wf={wf}) regular != 15")
                if recomb_ratio_order_cat_counts[(rb, wf, "high_snr")] != 3:
                    quota_errors.append(f"epoch {ep}: (r={rb},wf={wf}) high_snr != 3")
                if recomb_ratio_order_cat_counts[(rb, wf, "clean")] != 2:
                    quota_errors.append(f"epoch {ep}: (r={rb},wf={wf}) clean != 2")
                for hs in HIGH_SNRS:
                    if recomb_ratio_order_snr_counts[(rb, wf, hs)] != 1:
                        quota_errors.append(f"epoch {ep}: (r={rb},wf={wf}) high_snr {hs} dB != 1")
            for rs in REGULAR_SNRS:
                c_wf = recomb_ratio_order_snr_counts[(rb, True, rs)]
                c_sf = recomb_ratio_order_snr_counts[(rb, False, rs)]
                if c_wf not in (2, 3) or c_sf not in (2, 3) or (c_wf + c_sf) != 5:
                    quota_errors.append(f"epoch {ep}: (r={rb}, snr={rs}) wf/sf=({c_wf},{c_sf}) 不符合互补 2/3")

        # 噪声束与背景 ID 配额
        if len(noise_family_ids) != 216 or len(set(noise_family_ids)) != 216:
            quota_errors.append(
                f"epoch {ep}: 含噪背景 ID 数={len(noise_family_ids)}, 唯一数={len(set(noise_family_ids))} != 216"
            )
        bundle_sorted = sorted(noise_bundle_counts[b] for b in all_noise_bundles)
        if len(all_noise_bundles) == 14 and bundle_sorted != ([15] * 8 + [16] * 6):
            quota_errors.append(f"epoch {ep}: 14 噪声束配额={bundle_sorted} != 8x15 + 6x16")

        # repeat_pair_rate & retries & per-epoch summary row
        if prev_unordered_pairs is None:
            indep_repeat_rate = 0.0
        else:
            indep_repeat_rate = len(unordered_pairs_this_epoch & prev_unordered_pairs) / 60.0
        prev_unordered_pairs = unordered_pairs_this_epoch

        plan_hash = str(
            epoch_plan_hashes[ep]
            if ep < len(epoch_plan_hashes)
            else _get_field(plan, "plan_sha256", default="")
        )

        # 优先参考 plan / recomb_stats / audit 中记录的 total_retries 与 repeat_pair_rate，若无则用独立计算值
        ep_audit_entry = (
            audit_per_epoch[ep]
            if isinstance(audit_per_epoch, (list, tuple)) and ep < len(audit_per_epoch)
            else None
        )
        retries_val = _get_field(plan, "total_retries", default=None)
        if retries_val is None:
            rstats = _get_field(plan, "recomb_stats", default=None)
            if isinstance(rstats, dict) and "cell_rejections" in rstats:
                retries_val = sum(int(v) for v in rstats["cell_rejections"])
        if retries_val is None and ep_audit_entry is not None:
            retries_val = _get_field(ep_audit_entry, "total_retries", "retries", default=None)
        if retries_val is None:
            retries_val = sum(ep_retries_by_pair.values())
        retries_int = int(retries_val)

        repeat_rate_val = _get_field(plan, "repeat_pair_rate", default=None)
        if repeat_rate_val is None and ep_audit_entry is not None:
            repeat_rate_val = _get_field(ep_audit_entry, "repeat_pair_rate", default=None)
        repeat_rate = float(indep_repeat_rate if repeat_rate_val is None else repeat_rate_val)

        total_retries_all += retries_int
        max_energy_loss_global = max(max_energy_loss_global, ep_max_e_loss)
        max_support_loss_global = max(max_support_loss_global, ep_max_s_loss)

        epoch_rows.append(
            {
                "epoch": ep,
                "plan_sha256": plan_hash,
                "repeat_pair_rate": round(repeat_rate, 6),
                "max_energy_loss": round(ep_max_e_loss, 8),
                "max_support_loss": round(ep_max_s_loss, 8),
                "total_retries": retries_int,
                "clean_count": int(snr_total_counts[None]),
                "regular_count": int(sum(snr_total_counts[s] for s in REGULAR_SNRS)),
                "high_snr_count": int(sum(snr_total_counts[s] for s in HIGH_SNRS)),
            }
        )

    # ---- 9 轮完整块频带覆盖核对 ----
    complete_9_blocks = num_epochs // 9
    nine_epoch_errors: List[str] = []
    for b_idx in range(complete_9_blocks):
        cnt = nine_block_counts[b_idx]
        for rb in (0, 1, 2):
            for t1b in (0, 1):
                for db in (0, 1):
                    for fb1 in (0, 1, 2):
                        for fb2 in (0, 1, 2):
                            got = cnt[(rb, t1b, db, fb1, fb2)]
                            if got != 5:
                                nine_epoch_errors.append(
                                    f"9-epoch block {b_idx} (ep {b_idx*9}..{b_idx*9+8}) "
                                    f"cell(r={rb},t1={t1b},d={db},fb=({fb1},{fb2})): {got} != 5"
                                )

    # ---- 20 轮交叉表构建与非空核对 ----
    num_20_blocks = (num_epochs + 19) // 20
    crosstabs_20epoch: List[Dict[str, Any]] = []
    crosstab_errors: List[str] = []
    for b_idx in range(num_20_blocks):
        ep_start = b_idx * 20
        ep_end = min(num_epochs - 1, ep_start + 19)
        is_full_20 = (ep_end - ep_start + 1) == 20

        t1_cells: Dict[str, int] = {}
        t1_zero_cells: List[str] = []
        for order_label in ("weak_first", "strong_first"):
            for wfb in (0, 1, 2):
                for rb in (0, 1, 2):
                    for cat in ("regular", "high_snr", "clean"):
                        key_s = f"{order_label}|weak_fb{wfb}|ratio{rb}|{cat}"
                        val = int(block20_table1[b_idx][(order_label, wfb, rb, cat)])
                        t1_cells[key_s] = val
                        if val == 0:
                            t1_zero_cells.append(key_s)

        if is_full_20 and t1_zero_cells:
            crosstab_errors.append(
                f"20-epoch block {b_idx} (ep {ep_start}..{ep_end}): "
                f"表1存在 {len(t1_zero_cells)} 个零格，例如 {t1_zero_cells[:5]}"
            )

        t2_cells: Dict[str, int] = {}
        t2_zero_cells: List[str] = []
        for t1b in (0, 1):
            for db in (0, 1):
                for bundle in all_noise_bundles:
                    key_s = f"t1_{t1b}|delta_{db}|{bundle}"
                    val = int(block20_table2[b_idx][(t1b, db, bundle)])
                    t2_cells[key_s] = val
                    if val == 0:
                        t2_zero_cells.append(key_s)

        t1_vals = list(t1_cells.values())
        t2_vals = list(t2_cells.values())
        crosstabs_20epoch.append(
            {
                "block_index": b_idx,
                "epoch_start": ep_start,
                "epoch_end": ep_end,
                "num_epochs_in_block": ep_end - ep_start + 1,
                "is_full_20_block": is_full_20,
                "order_x_weak_freq_x_ratio_x_snr_cat": {
                    "num_cells": len(t1_cells),
                    "total_count": int(sum(t1_vals)),
                    "min_cell": int(min(t1_vals)) if t1_vals else 0,
                    "max_cell": int(max(t1_vals)) if t1_vals else 0,
                    "zero_cell_count": len(t1_zero_cells),
                    "zero_cells": t1_zero_cells,
                    "cells": t1_cells,
                },
                "t1_bin_x_delta_bin_x_noise_bundle": {
                    "num_cells": len(t2_cells),
                    "total_count": int(sum(t2_vals)),
                    "min_cell": int(min(t2_vals)) if t2_vals else 0,
                    "max_cell": int(max(t2_vals)) if t2_vals else 0,
                    "zero_cell_count": len(t2_zero_cells),
                    "zero_cells": t2_zero_cells,
                    "cells": t2_cells,
                },
            }
        )

    # ---- 汇总去重后的边界样本索引 ----
    boundary_reasons: Dict[Tuple[int, int], List[str]] = defaultdict(list)

    def _pick_top_k_pairs(candidates: List[Tuple[float, int, int, Tuple[str, str, float, float], Dict[str, Any]]], k: int, tag: str) -> None:
        sorted_cands = sorted(candidates, key=lambda x: (-x[0], -x[1], x[2], x[4]["slot_index"]))
        seen_pair_keys: set[Tuple[int, Tuple[str, str, float, float]]] = set()
        picked = 0
        for _, _, ep_i, p_key, rec in sorted_cands:
            if (ep_i, p_key) in seen_pair_keys:
                continue
            seen_pair_keys.add((ep_i, p_key))
            boundary_reasons[(rec["epoch"], rec["slot_index"])].append(tag)
            picked += 1
            if picked >= k:
                break

    _pick_top_k_pairs(pair_energy_candidates, 5, "top5_max_energy_loss")
    _pick_top_k_pairs(pair_support_candidates, 5, "top5_max_support_loss")

    for ext_name, entry in extreme_slots.items():
        if entry is not None:
            rec = entry[4]
            boundary_reasons[(rec["epoch"], rec["slot_index"])].append(f"extreme_{ext_name}")

    for fid in low_freq_single_ids:
        e_entry = low_freq_early_best.get(fid)
        l_entry = low_freq_late_best.get(fid)
        if e_entry is not None:
            rec = e_entry[4]
            boundary_reasons[(rec["epoch"], rec["slot_index"])].append(f"low_freq_early:{fid}")
        if l_entry is not None:
            rec = l_entry[4]
            boundary_reasons[(rec["epoch"], rec["slot_index"])].append(f"low_freq_late:{fid}")

    return {
        "hard_quota_check": {
            "passed": len(quota_errors) == 0 and len(loss_consistency_errors) == 0,
            "quota_error_count": len(quota_errors),
            "quota_errors_sample": quota_errors[:50],
            "loss_consistency_error_count": len(loss_consistency_errors),
            "loss_consistency_errors_sample": loss_consistency_errors[:20],
        },
        "nine_epoch_freq_coverage_check": {
            "complete_9_epoch_blocks": complete_9_blocks,
            "trailing_epochs_unchecked_for_9block": num_epochs - complete_9_blocks * 9,
            "passed": len(nine_epoch_errors) == 0,
            "error_count": len(nine_epoch_errors),
            "errors_sample": nine_epoch_errors[:30],
        },
        "twenty_epoch_crosstab_check": {
            "num_blocks": num_20_blocks,
            "passed": len(crosstab_errors) == 0,
            "error_count": len(crosstab_errors),
            "errors": crosstab_errors,
        },
        "rejection_summary": {
            "total_retries_all_epochs": total_retries_all,
            "mean_retries_per_epoch": float(total_retries_all / num_epochs) if num_epochs else 0.0,
            "max_retries_in_epoch": max((r["total_retries"] for r in epoch_rows), default=0),
            "max_energy_loss_all_epochs": max_energy_loss_global,
            "max_support_loss_all_epochs": max_support_loss_global,
        },
        "epoch_rows": epoch_rows,
        "crosstabs_20epoch": crosstabs_20epoch,
        "boundary_targets": [
            {"epoch": ep, "slot_index": si, "reasons": sorted(set(reasons))}
            for (ep, si), reasons in sorted(boundary_reasons.items())
        ],
    }


def _check_idempotency_and_dataset(
    package: Any,
    schedule: Any,
    plans: Sequence[Any],
    synthesize_slot_fn: Any,
    dataset_cls: Any,
    data_dir: Path,
    cfg: Dict[str, Any],
    num_epochs: int,
    verify_sha256_effective: bool,
) -> Dict[str, Any]:
    """检查 synthesize_slot 与 DynamicTrainDataset 的幂等性、RNG 隔离及 get_data_identity()。"""
    errors: List[str] = []

    # 1. synthesize_slot 幂等性 + 全局 random / np.random 状态隔离
    slots_ep0 = _extract_plan_slots(plans[0])
    sample_indices = sorted({0, min(60, len(slots_ep0) - 1), min(120, len(slots_ep0) - 1)})
    slot_checks: List[Dict[str, Any]] = []

    for si in sample_indices:
        py_before = random.getstate()
        np_before = np.random.get_state()
        n1, c1, _ = synthesize_slot_fn(package, slots_ep0[si], include_diagnostics=True)
        n2, c2, _ = synthesize_slot_fn(package, slots_ep0[si], include_diagnostics=True)
        py_after = random.getstate()
        np_after = np.random.get_state()

        eq_n = bool(np.array_equal(n1, n2))
        eq_c = bool(np.array_equal(c1, c2))
        py_unchanged = py_before == py_after
        np_unchanged = (
            np_before[0] == np_after[0]
            and bool(np.array_equal(np_before[1], np_after[1]))
            and np_before[2:] == np_after[2:]
        )
        if not (eq_n and eq_c):
            errors.append(f"synthesize_slot(epoch=0, slot={si}) 两次合成未逐位相等")
        if not py_unchanged:
            errors.append(f"synthesize_slot(epoch=0, slot={si}) 污染了全局 random 状态")
        if not np_unchanged:
            errors.append(f"synthesize_slot(epoch=0, slot={si}) 污染了全局 np.random 状态")
        slot_checks.append(
            {
                "epoch": 0,
                "slot_index": si,
                "bitwise_equal": eq_n and eq_c,
                "py_rng_unchanged": py_unchanged,
                "np_rng_unchanged": np_unchanged,
            }
        )

    # 2. DynamicTrainDataset 实例化、get_data_identity() 与 dataset[0] 幂等性
    data_identity: Optional[Dict[str, Any]] = None
    dataset_check: Dict[str, Any] = {"checked": False}
    try:
        sig = inspect.signature(dataset_cls.__init__)
        params = sig.parameters
        dyn_cfg = dict(cfg["dynamic"])
        dyn_cfg["verify_sha256"] = verify_sha256_effective
        expected_hw = tuple(cfg["model"]["input_size"])

        candidate_kwargs: Dict[str, Any] = {
            "data_dir": str(data_dir),
            "package": package,
            "schedule": schedule,
            "dynamic_cfg": dyn_cfg,
            "dynamic_config": dyn_cfg,
            "cfg": cfg,
            "config": cfg,
            "expected_hw": expected_hw,
            "total_epochs": num_epochs,
            "num_epochs": num_epochs,
            "epochs": num_epochs,
            "data_seed": dyn_cfg["data_seed"],
            "verify_sha256": verify_sha256_effective,
        }
        init_kwargs = {k: v for k, v in candidate_kwargs.items() if k in params}
        ds = dataset_cls(**init_kwargs)
        if hasattr(ds, "set_epoch"):
            ds.set_epoch(0)

        ds_len = len(ds)
        if ds_len != 240:
            errors.append(f"DynamicTrainDataset 长度={ds_len} != 240")

        if hasattr(ds, "get_data_identity"):
            data_identity = ds.get_data_identity()
            if not isinstance(data_identity, dict) or not data_identity:
                errors.append("DynamicTrainDataset.get_data_identity() 返回非字典或为空")
        else:
            errors.append("DynamicTrainDataset 缺少 get_data_identity() 方法")

        import torch

        py_b = random.getstate()
        np_b = np.random.get_state()
        th_b = torch.get_rng_state()
        item1 = ds[0]
        item2 = ds[0]
        py_a = random.getstate()
        np_a = np.random.get_state()
        th_a = torch.get_rng_state()

        def _to_np(t: Any) -> np.ndarray:
            if isinstance(t, torch.Tensor):
                return t.detach().cpu().numpy()
            return np.asarray(t)

        n1_np = _to_np(item1["noisy"])
        c1_np = _to_np(item1["clean"])
        ds_shape_ok = tuple(n1_np.shape) == (1, expected_hw[0], expected_hw[1]) and tuple(c1_np.shape) == (1, expected_hw[0], expected_hw[1])
        ds_eq_n = bool(np.array_equal(n1_np, _to_np(item2["noisy"])))
        ds_eq_c = bool(np.array_equal(c1_np, _to_np(item2["clean"])))
        ds_idx_ok = int(item1["local_index"]) == 0 and int(item2["local_index"]) == 0
        ds_py_ok = py_b == py_a
        ds_np_ok = np_b[0] == np_a[0] and bool(np.array_equal(np_b[1], np_a[1])) and np_b[2:] == np_a[2:]
        ds_th_ok = bool(torch.equal(th_b, th_a))

        if not ds_shape_ok:
            errors.append(f"DynamicTrainDataset[0] 张量形状异常: noisy={n1_np.shape}, clean={c1_np.shape}, 期望=(1, {expected_hw[0]}, {expected_hw[1]})")
        if not (ds_eq_n and ds_eq_c and ds_idx_ok):
            errors.append("DynamicTrainDataset[0] 两次读取未逐位相等或 local_index != 0")
        if not (ds_py_ok and ds_np_ok and ds_th_ok):
            errors.append("DynamicTrainDataset[0] 污染了全局 RNG 状态")

        dataset_check = {
            "checked": True,
            "len": ds_len,
            "shape_ok": ds_shape_ok,
            "bitwise_equal": ds_eq_n and ds_eq_c,
            "local_index_ok": ds_idx_ok,
            "py_rng_unchanged": ds_py_ok,
            "np_rng_unchanged": ds_np_ok,
            "torch_rng_unchanged": ds_th_ok,
            "has_data_identity": data_identity is not None,
        }
    except Exception as exc:
        errors.append(f"DynamicTrainDataset 校验失败: {type(exc).__name__}: {exc}")
        dataset_check = {"checked": False, "error": f"{type(exc).__name__}: {exc}"}

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "synthesize_slot_checks": slot_checks,
        "dataset_check": dataset_check,
        "data_identity": data_identity,
    }


def _aggregate_diagnostics(full_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """按方案 §4 要求汇总全幅/支持区/局部 SNR 分位数、弱包四区间交叉表及 H_i 分布。"""
    full_snrs: List[float] = []
    support_snrs: List[float] = []
    weak_snrs: List[float] = []
    strong_snrs: List[float] = []
    early_snrs: List[float] = []
    late_snrs: List[float] = []
    single_snrs: List[float] = []
    orig_double_union_snrs: List[float] = []
    orig_double_p1_snrs: List[float] = []
    orig_double_p2_snrs: List[float] = []

    weak_snr_by_order_fb: Dict[Tuple[str, int], List[float]] = defaultdict(list)
    weak_snr_by_order: Dict[str, List[float]] = defaultdict(list)
    weak_snr_by_fb: Dict[int, List[float]] = defaultdict(list)

    h_early: List[float] = []
    h_late: List[float] = []
    h_weak: List[float] = []
    h_strong: List[float] = []
    h_weak_when_early: List[float] = []
    h_weak_when_late: List[float] = []

    for res in full_results:
        d = res.get("diagnostics") or {}
        if "full_snr_db" in d:
            full_snrs.append(d["full_snr_db"])
        if "support_snr_db" in d:
            support_snrs.append(d["support_snr_db"])
        if "local_snr_single_db" in d:
            single_snrs.append(d["local_snr_single_db"])
        if "local_snr_orig_double_union_db" in d:
            orig_double_union_snrs.append(d["local_snr_orig_double_union_db"])
            orig_double_p1_snrs.append(d["local_snr_orig_double_p1_db"])
            orig_double_p2_snrs.append(d["local_snr_orig_double_p2_db"])
        if "local_snr_weak_db" in d:
            ws = d["local_snr_weak_db"]
            weak_snrs.append(ws)
            strong_snrs.append(d["local_snr_strong_db"])
            early_snrs.append(d["local_snr_early_db"])
            late_snrs.append(d["local_snr_late_db"])
            order_s = "weak_first" if d["weak_first"] else "strong_first"
            wfb = int(d["weak_freq_band"])
            weak_snr_by_order_fb[(order_s, wfb)].append(ws)
            weak_snr_by_order[order_s].append(ws)
            weak_snr_by_fb[wfb].append(ws)
        if "H_early" in d:
            h_early.append(d["H_early"])
            h_late.append(d["H_late"])
            h_weak.append(d["H_weak"])
            h_strong.append(d["H_strong"])
            if d["weak_first"]:
                h_weak_when_early.append(d["H_weak"])
            else:
                h_weak_when_late.append(d["H_weak"])

    weak_crosstab: Dict[str, Any] = {
        "overall": _bin_weak_local_snr(weak_snrs),
        "by_order": {
            order_s: _bin_weak_local_snr(weak_snr_by_order[order_s])
            for order_s in ("weak_first", "strong_first")
        },
        "by_weak_freq_band": {
            f"fb{fb}": _bin_weak_local_snr(weak_snr_by_fb[fb]) for fb in (0, 1, 2)
        },
        "by_order_x_weak_freq_band": {
            f"{order_s}|fb{fb}": _bin_weak_local_snr(weak_snr_by_order_fb[(order_s, fb)])
            for order_s in ("weak_first", "strong_first")
            for fb in (0, 1, 2)
        },
    }

    return {
        "snr_quantiles_db": {
            "full_frame_all_noisy": _summarize_quantiles(full_snrs),
            "support_region_all_noisy": _summarize_quantiles(support_snrs),
            "recombined_weak_local": _summarize_quantiles(weak_snrs),
            "recombined_strong_local": _summarize_quantiles(strong_snrs),
            "recombined_early_local": _summarize_quantiles(early_snrs),
            "recombined_late_local": _summarize_quantiles(late_snrs),
            "orig_single_local": _summarize_quantiles(single_snrs),
            "orig_double_total_union_local": _summarize_quantiles(orig_double_union_snrs),
            "orig_double_p1_total_local": _summarize_quantiles(orig_double_p1_snrs),
            "orig_double_p2_total_local": _summarize_quantiles(orig_double_p2_snrs),
        },
        "weak_local_snr_bins_db": weak_crosstab,
        "other_component_energy_ratio_H": {
            "early": _summarize_h_ratio(h_early),
            "late": _summarize_h_ratio(h_late),
            "weak": _summarize_h_ratio(h_weak),
            "strong": _summarize_h_ratio(h_strong),
            "weak_when_early": _summarize_h_ratio(h_weak_when_early),
            "weak_when_late": _summarize_h_ratio(h_weak_when_late),
        },
    }


def _fmt(val: Optional[float], digits: int = 4) -> str:
    if val is None:
        return "NA"
    return f"{val:.{digits}f}"


def _build_markdown_summary(report: Dict[str, Any]) -> str:
    """生成清晰的中文可读预检摘要报告 preflight_summary.md。"""
    status_str = "通过 (PASS)" if report["overall_passed"] else "失败 (FAIL)"
    checks = report["checks"]
    indep = report["independent_verification"]
    diag = report["diagnostics_summary"]
    snr_q = diag["snr_quantiles_db"]
    h_q = diag["other_component_energy_ratio_H"]
    weak_bins = diag["weak_local_snr_bins_db"]
    rej = report["rejection_summary"]
    native_low_f = report["low_freq_native_margin_singles"]

    lines: List[str] = [
        "# E006 方案 C 动态训练 CPU 预检报告",
        "",
        f"- **总状态**：{status_str}",
        f"- **生成时间 (UTC)**：{report['generated_at_utc']}",
        f"- **Git HEAD**：`{report['git']['git_head']}`（dirty={report['git']['git_dirty']}）",
        f"- **配置文件**：`{report['config_validation']['config_path']}`",
        f"- **数据目录**：`{report['cli_args']['data_dir']}`",
        f"- **包根目录**：`{report['package_info']['package_dir']}`",
        f"- **SHA-256 校验**：`verify_sha256_effective={report['cli_args']['verify_sha256_effective']}`（`--skip-sha256={report['cli_args']['skip_sha256']}`）",
        f"- **排表轮次**：`{report['cli_args']['effective_num_epochs']}` 轮，`schedule_sha256={report['schedule_fingerprints']['schedule_sha256']}`",
        f"- **完整合成核查轮次 (0-based)**：`{report['cli_args']['effective_full_synthesis_epochs']}`",
        "",
        "## 1. 核验项汇总",
        "",
        "| 核验项 | 状态 | 关键结果 |",
        "|---|---|---|",
        f"| 配置与方案 C 校验 | {'PASS' if checks['config_valid'] else 'FAIL'} | train_das 原生支持 dynamic={report['config_validation']['train_validator_native_dynamic']} |",
        f"| 数据包完整性核验 | {'PASS' if checks['package_verified'] else 'FAIL'} | shape={report['package_info']['shape']}, fs={report['package_info']['fs_hz']} Hz, train_npz_manifest_sha256=`{str(report['package_info']['train_npz_manifest_sha256'])[:16]}...` |",
        f"| 全轮硬配额校验 | {'PASS' if checks['hard_quotas_passed'] else 'FAIL'} | 报错={report['hard_quota_check']['quota_error_count']}, 损失一致误差={report['hard_quota_check']['loss_consistency_error_count']} |",
        f"| 9 轮频带组合全覆盖 | {'PASS' if checks['nine_epoch_coverage_passed'] else 'FAIL'} | 完整 9 轮块={report['nine_epoch_freq_coverage_check']['complete_9_epoch_blocks']}, 报错={report['nine_epoch_freq_coverage_check']['error_count']} |",
        f"| 20 轮交叉表无空格 | {'PASS' if checks['twenty_epoch_crosstabs_passed'] else 'FAIL'} | 块数={report['twenty_epoch_crosstab_check']['num_blocks']}, 报错={report['twenty_epoch_crosstab_check']['error_count']} |",
        f"| 完整轮次独立复算 | {'PASS' if checks['full_synthesis_passed'] else 'FAIL'} | 核查 {indep['full_synthesis_checked_count']} 条，失败 {indep['full_synthesis_failed_count']} 条 |",
        f"| 全局边界样本独立复算 | {'PASS' if checks['boundary_samples_passed'] else 'FAIL'} | 核查 {indep['boundary_checked_count']} 条，失败 {indep['boundary_failed_count']} 条 |",
        f"| 幂等性与 RNG 隔离 | {'PASS' if checks['idempotency_passed'] else 'FAIL'} | synthesize_slot 与 DynamicTrainDataset[0] 逐位一致且不污染全局 RNG |",
        "",
        "## 2. 排表拒绝率与独立复算最大误差",
        "",
        f"- 总重试次数（全部 {report['cli_args']['effective_num_epochs']} 轮）：**{rej['total_retries_all_epochs']}**（均轮 {_fmt(rej['mean_retries_per_epoch'], 3)}，单轮峰值 {rej['max_retries_in_epoch']}）",
        f"- 全轮最大移后能量损失：**{_fmt(rej['max_energy_loss_all_epochs'], 6)}**（上限 `{MAX_ENERGY_LOSS_LIMIT}`）",
        f"- 全轮最大移后支持点损失：**{_fmt(rej['max_support_loss_all_epochs'], 6)}**（上限 `{MAX_SUPPORT_LOSS_LIMIT}`）",
        f"- 独立复算最大 `|q99.5 - 1|`：**{_fmt(indep['max_abs_q_err'], 8)}**（上限 `{Q995_TOL}`）",
        f"- 独立复算最大 `|R(W)/R(S) - r|`：**{_fmt(indep['max_abs_ratio_err'], 8)}**（上限 `{RATIO_TOL}`）",
        f"- 独立复算最大支持区 SNR 偏差：**{_fmt(indep['max_abs_snr_err_db'], 6)} dB**（上限 `{SNR_DB_TOL} dB`）",
        f"- 与独立 float64 路径构造张量最大绝对差：noisy={_fmt(indep['max_abs_tensor_diff_noisy'], 8)}，clean={_fmt(indep['max_abs_tensor_diff_clean'], 8)}",
        "",
        "## 3. 完整合成核查样本 SNR 分布 (dB)",
        "",
        "| 指标 | 样本数 | min | p05 | p25 | p50 | p75 | p95 | max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    snr_rows = [
        ("全幅 SNR（全部含噪）", snr_q["full_frame_all_noisy"]),
        ("支持区 SNR（全部含噪）", snr_q["support_region_all_noisy"]),
        ("重组弱包局部 SNR", snr_q["recombined_weak_local"]),
        ("重组强包局部 SNR", snr_q["recombined_strong_local"]),
        ("重组早包局部 SNR", snr_q["recombined_early_local"]),
        ("重组晚包局部 SNR", snr_q["recombined_late_local"]),
        ("原单包局部 SNR", snr_q["orig_single_local"]),
        ("原双包总场并集局部 SNR", snr_q["orig_double_total_union_local"]),
    ]
    for label, st in snr_rows:
        lines.append(
            f"| {label} | {st['count']} | {_fmt(st['min'], 2)} | {_fmt(st['p05'], 2)} | "
            f"{_fmt(st['p25'], 2)} | {_fmt(st['p50'], 2)} | {_fmt(st['p75'], 2)} | "
            f"{_fmt(st['p95'], 2)} | {_fmt(st['max'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## 4. 重组弱包局部 SNR 四区间交叉表",
            "",
            "| 分组 | 样本数 | `< -10 dB` | `[-10, 0) dB` | `[0, 10) dB` | `>= 10 dB` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    def _fmt_bin_row(name: str, entry: Dict[str, Any]) -> str:
        c = entry["counts"]
        f = entry["fractions"]
        def _cell(k: str) -> str:
            if f[k] is None:
                return "0 (NA)"
            return f"{c[k]} ({f[k]*100:.1f}%)"
        return f"| {name} | {entry['count']} | {_cell('lt_-10')} | {_cell('-10_to_0')} | {_cell('0_to_10')} | {_cell('ge_10')} |"

    lines.append(_fmt_bin_row("全体弱包", weak_bins["overall"]))
    for order_s, label in (("weak_first", "弱先 (weak_first)"), ("strong_first", "强先 (strong_first)")):
        lines.append(_fmt_bin_row(label, weak_bins["by_order"][order_s]))
        for fb in (0, 1, 2):
            lines.append(_fmt_bin_row(f"{order_s} × fb{fb}", weak_bins["by_order_x_weak_freq_band"][f"{order_s}|fb{fb}"]))

    lines.extend(
        [
            "",
            "## 5. 重组双包其他成分能量比 $H_i$ 分布",
            "",
            "| 分组 | 样本数 | p05 | p25 | p50 | p75 | p95 | max | `H_i > 1` 占比 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    h_rows = [
        ("先到包 (early)", h_q["early"]),
        ("后到包 (late)", h_q["late"]),
        ("弱包 (weak)", h_q["weak"]),
        ("强包 (strong)", h_q["strong"]),
        ("先到弱包 (weak_first)", h_q["weak_when_early"]),
        ("后到弱包 (strong_first)", h_q["weak_when_late"]),
    ]
    for label, st in h_rows:
        gt1 = (
            f"{st['gt_1_count']} ({st['gt_1_fraction']*100:.1f}%)"
            if st["gt_1_fraction"] is not None
            else "NA"
        )
        lines.append(
            f"| {label} | {st['count']} | {_fmt(st['p05'], 4)} | {_fmt(st['p25'], 4)} | "
            f"{_fmt(st['p50'], 4)} | {_fmt(st['p75'], 4)} | {_fmt(st['p95'], 4)} | "
            f"{_fmt(st['max'], 4)} | {gt1} |"
        )

    lines.extend(
        [
            "",
            "## 6. 原生低频单包边界说明（$f < 8.57\\,\\text{Hz}$ 左缘覆盖）",
            "",
            f"v2a 原生 `snr_support` 的几何左缘起点为到时前 `0.35 s`，当单包载频低于 `3 / 0.35 ≈ 8.571 Hz` 时，估计窗半宽 `3 / f > 0.35 s`，可能存在原生左缘超出 `snr_support` 的现象。本数据包中共检出 **{len(native_low_f)}** 个此类单包，且每个均已抽取早包与晚包重组代表纳入边界样本独立复算：",
            "",
            "| family_id | 载频 (Hz) | `3/f` (s) | 斜率 (s/ch) | 原生未覆盖点数 | 原生左缘超出 (s) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in native_low_f:
        lines.append(
            f"| `{item['family_id']}` | {_fmt(item['frequency_hz'], 3)} | {_fmt(item['half_window_s'], 4)} | "
            f"{_fmt(item['slope_s_per_ch'], 5)} | {item['native_uncovered_time_samples']} | "
            f"{_fmt(item['native_left_overhang_s'], 4)} |"
        )

    if indep["failures"]:
        lines.extend(["", "## 7. 失败样本清单（前 20 条）", ""])
        for fail in indep["failures"][:20]:
            lines.append(
                f"- epoch={fail['epoch']}, slot={fail['slot_index']} ({fail['kind']}): {'; '.join(fail['errors'])}"
            )

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="E006 方案 C 动态训练 CPU 数据预检 CLI（只读校验 + 独立 float64 复算）"
    )
    parser.add_argument("--config", type=str, required=True, help="方案 C 配置文件路径，如 configs/das_swin_dynamic_C.json")
    parser.add_argument("--data-dir", type=str, required=True, help="v2a 数据包根目录或 data/ 目录")
    parser.add_argument("--output-dir", type=str, required=True, help="预检输出目录（必须不存在且不得在 data-dir 内）")
    parser.add_argument(
        "--full-synthesis-epochs",
        type=str,
        default=None,
        help="逗号分隔的 0-based epoch 列表，默认 0,1,19,299（自动适配 --max-epochs）",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="可选覆盖训练总轮数（默认读取配置 training.epochs）",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        default=False,
        help="跳过 SHA256SUMS.csv 全量哈希核验（仅限合成小包测试，生产默认按配置开启）",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    # 1. 输出路径第一道防线（在任何写操作前拒绝覆盖或污染 data-dir）
    _ensure_output_dir_safe(output_dir, [data_dir])

    # 延迟导入冻结模块，保证命令行参数/路径错误时第一时间失败
    from data_io import dynamic_das_dataset as dyn_mod
    from scripts.training import train_das as train_mod

    # 2. 读取并校验配置
    cfg, cfg_meta = _load_and_validate_config(
        config_path,
        dyn_mod.validate_dynamic_config,
        train_mod.validate_and_resolve_config,
    )
    dyn_cfg = cfg["dynamic"]
    expected_hw = tuple(int(v) for v in cfg["model"]["input_size"])
    num_epochs = int(cfg["training"]["epochs"]) if args.max_epochs is None else int(args.max_epochs)
    if num_epochs <= 0:
        raise ValueError(f"--max-epochs 必须为正整数，当前为: {num_epochs}")
    full_synth_epochs = _resolve_full_synthesis_epochs(args.full_synthesis_epochs, num_epochs)
    verify_sha256_effective = False if args.skip_sha256 else bool(dyn_cfg["verify_sha256"])

    # 3. 核验 v2a 训练数据包完整性
    package = dyn_mod.verify_v2a_train_package(
        str(data_dir),
        expected_hw=expected_hw,
        verify_sha256=verify_sha256_effective,
    )
    package_dir = Path(_get_field(package, "package_dir"))
    _ensure_output_dir_safe(output_dir, [data_dir, package_dir])

    fs_hz = float(_get_field(package, "fs_hz", default=400.0))
    raw_shape = _get_field(package, "shape", default=None)
    if raw_shape is not None:
        pkg_shape = tuple(int(v) for v in raw_shape)
    else:
        pkg_shape = (
            int(_get_field(package, "height", default=expected_hw[0])),
            int(_get_field(package, "width", default=expected_hw[1])),
        )
    family_meta = _normalize_family_metadata(_get_field(package, "family_metadata", "train_families"))
    verification_report = _get_field(package, "verification_report", default={})
    train_npz_manifest_sha256 = _get_field(package, "train_npz_manifest_sha256", default=None)
    if train_npz_manifest_sha256 is None:
        pkg_hashes = _get_field(package, "hashes", default=None)
        if isinstance(pkg_hashes, dict):
            train_npz_manifest_sha256 = pkg_hashes.get("train_npz_manifest_sha256")

    store = _RawFamilyStore(package_dir, family_meta, pkg_shape, fs_hz)

    # 合并包报告与独立扫描得到的低频原生边界单包清单
    pkg_low_freq = _get_field(package, "low_freq_native_margin_singles", default=None)
    if pkg_low_freq is None and isinstance(verification_report, dict):
        pkg_low_freq = verification_report.get("low_freq_native_margin_singles")
    low_freq_ids_set = {item["family_id"] for item in store.native_margin_report}
    if isinstance(pkg_low_freq, (list, tuple, set)):
        for entry in pkg_low_freq:
            if isinstance(entry, str):
                low_freq_ids_set.add(entry)
            elif isinstance(entry, dict) and "family_id" in entry:
                low_freq_ids_set.add(str(entry["family_id"]))
    low_freq_single_ids = sorted(low_freq_ids_set)

    # 4. 生成全轮次轻量排表（不落盘波场）并做全轮硬配额 / 覆盖 / 交叉表 / 边界抽取
    schedule = dyn_mod.build_schedule_C(
        package,
        num_epochs=num_epochs,
        data_seed=int(dyn_cfg["data_seed"]),
    )
    schedule_sha256 = str(_get_field(schedule, "schedule_sha256"))
    epoch_plan_hashes = list(_get_field(schedule, "epoch_plan_hashes"))
    plans = list(_get_field(schedule, "plans"))
    schedule_audit = _get_field(schedule, "audit", default={})

    if len(plans) != num_epochs:
        raise ValueError(f"排表轮数不匹配: len(plans)={len(plans)} != {num_epochs}")

    sched_audit_res = _audit_full_schedule(
        plans=plans,
        epoch_plan_hashes=epoch_plan_hashes,
        schedule_audit=schedule_audit,
        store=store,
        low_freq_single_ids=low_freq_single_ids,
    )

    # 5. 完整合成核查（指定轮次的全部 240 个槽位）
    full_synth_results: List[Dict[str, Any]] = []
    verified_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for ep in full_synth_epochs:
        raw_slots = _extract_plan_slots(plans[ep])
        for si, raw_slot in enumerate(raw_slots):
            slot_norm = _parse_slot(raw_slot, ep, si, family_meta, fs_hz)
            noisy_f32, clean_f32, info = dyn_mod.synthesize_slot(
                package, raw_slot, include_diagnostics=True
            )
            res = _verify_slot_independently(store, slot_norm, noisy_f32, clean_f32, info)
            full_synth_results.append(res)
            verified_cache[(ep, si)] = res

    # 6. 全局边界样本集合独立复算核查
    boundary_reports: List[Dict[str, Any]] = []
    for target in sched_audit_res["boundary_targets"]:
        ep = int(target["epoch"])
        si = int(target["slot_index"])
        reasons = target["reasons"]
        raw_slot = _extract_plan_slots(plans[ep])[si]
        slot_norm = _parse_slot(raw_slot, ep, si, family_meta, fs_hz)
        if (ep, si) in verified_cache:
            res = verified_cache[(ep, si)]
        else:
            noisy_f32, clean_f32, info = dyn_mod.synthesize_slot(
                package, raw_slot, include_diagnostics=True
            )
            res = _verify_slot_independently(store, slot_norm, noisy_f32, clean_f32, info)

        entry: Dict[str, Any] = {
            "epoch": ep,
            "slot_index": si,
            "reasons": reasons,
            "kind": slot_norm["kind"],
            "is_clean": slot_norm["is_clean"],
            "target_snr_db": slot_norm["snr_db"],
            "passed": res["passed"],
            "errors": res["errors"],
            "q_err": res.get("q_err"),
            "ratio_err": res.get("ratio_err"),
            "snr_err_db": res.get("snr_err_db"),
            "tensor_diff_noisy": res.get("tensor_diff_noisy"),
            "tensor_diff_clean": res.get("tensor_diff_clean"),
            "energy_loss_1": res.get("energy_loss_1"),
            "energy_loss_2": res.get("energy_loss_2"),
            "support_loss_1": res.get("support_loss_1"),
            "support_loss_2": res.get("support_loss_2"),
        }
        if slot_norm["kind"] == "recombined":
            entry.update(
                {
                    "early_family_id": slot_norm["early_family_id"],
                    "late_family_id": slot_norm["late_family_id"],
                    "weak_first": slot_norm["weak_first"],
                    "t1": slot_norm["t1"],
                    "t2": slot_norm["t2"],
                    "delta": slot_norm["delta"],
                    "ratio": slot_norm["ratio"],
                    "guard_geometry": res.get("guard_geometry"),
                }
            )
        boundary_reports.append(entry)

    # 7. 幂等性与 DynamicTrainDataset 身份核查
    idempotency_res = _check_idempotency_and_dataset(
        package=package,
        schedule=schedule,
        plans=plans,
        synthesize_slot_fn=dyn_mod.synthesize_slot,
        dataset_cls=dyn_mod.DynamicTrainDataset,
        data_dir=data_dir,
        cfg=cfg,
        num_epochs=num_epochs,
        verify_sha256_effective=verify_sha256_effective,
    )

    # 8. 汇总最大误差与统计分布
    all_checked_results = list(full_synth_results) + [
        r for r in boundary_reports if (r["epoch"], r["slot_index"]) not in verified_cache
    ]
    full_failures = [r for r in full_synth_results if not r["passed"]]
    boundary_failures = [r for r in boundary_reports if not r["passed"]]
    all_failures = full_failures + [
        r for r in boundary_failures if (r["epoch"], r["slot_index"]) not in verified_cache
    ]

    def _safe_max(items: Iterable[Optional[float]]) -> Optional[float]:
        vals = [float(v) for v in items if v is not None]
        return max(vals) if vals else None

    indep_summary = {
        "full_synthesis_checked_count": len(full_synth_results),
        "full_synthesis_failed_count": len(full_failures),
        "boundary_checked_count": len(boundary_reports),
        "boundary_failed_count": len(boundary_failures),
        "max_abs_q_err": _safe_max(r.get("q_err") for r in all_checked_results),
        "max_abs_ratio_err": _safe_max(r.get("ratio_err") for r in all_checked_results),
        "max_abs_snr_err_db": _safe_max(r.get("snr_err_db") for r in all_checked_results),
        "max_abs_tensor_diff_noisy": _safe_max(r.get("tensor_diff_noisy") for r in all_checked_results),
        "max_abs_tensor_diff_clean": _safe_max(r.get("tensor_diff_clean") for r in all_checked_results),
        "max_energy_loss_verified": _safe_max(
            v
            for r in all_checked_results
            for v in (r.get("energy_loss_1"), r.get("energy_loss_2"))
        ),
        "max_support_loss_verified": _safe_max(
            v
            for r in all_checked_results
            for v in (r.get("support_loss_1"), r.get("support_loss_2"))
        ),
        "idempotency_check": {
            "passed": idempotency_res["passed"],
            "errors": idempotency_res["errors"],
            "synthesize_slot_checks": idempotency_res["synthesize_slot_checks"],
            "dataset_check": idempotency_res["dataset_check"],
        },
        "failures": [
            {
                "epoch": f["epoch"],
                "slot_index": f["slot_index"],
                "kind": f["kind"],
                "errors": f["errors"],
            }
            for f in all_failures[:100]
        ],
    }

    diagnostics_summary = _aggregate_diagnostics(full_synth_results)

    checks = {
        "config_valid": True,
        "package_verified": True,
        "hard_quotas_passed": sched_audit_res["hard_quota_check"]["passed"],
        "nine_epoch_coverage_passed": sched_audit_res["nine_epoch_freq_coverage_check"]["passed"],
        "twenty_epoch_crosstabs_passed": sched_audit_res["twenty_epoch_crosstab_check"]["passed"],
        "full_synthesis_passed": len(full_failures) == 0,
        "boundary_samples_passed": len(boundary_failures) == 0,
        "idempotency_passed": idempotency_res["passed"],
    }
    overall_passed = all(checks.values())

    source_files_sha256 = {
        "preflight_e006_dynamic.py": _sha256_file(Path(__file__).resolve()),
        "dynamic_das_dataset.py": _sha256_file(Path(dyn_mod.__file__).resolve()),
        "train_das.py": _sha256_file(Path(train_mod.__file__).resolve()),
        "config_json": cfg_meta["config_sha256"],
    }

    report: Dict[str, Any] = {
        "schema_version": "e006_preflight_v1",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "overall_passed": overall_passed,
        "checks": checks,
        "git": _read_git_status(REPO_ROOT),
        "source_sha256": source_files_sha256,
        "cli_args": {
            "config": str(config_path),
            "data_dir": str(data_dir),
            "output_dir": str(output_dir),
            "full_synthesis_epochs_arg": args.full_synthesis_epochs,
            "max_epochs_arg": args.max_epochs,
            "skip_sha256": bool(args.skip_sha256),
            "verify_sha256_effective": verify_sha256_effective,
            "effective_num_epochs": num_epochs,
            "effective_full_synthesis_epochs": full_synth_epochs,
        },
        "config_validation": cfg_meta,
        "package_info": {
            "package_dir": str(package_dir),
            "shape": list(pkg_shape),
            "fs_hz": fs_hz,
            "train_family_count": len(family_meta),
            "train_npz_manifest_sha256": train_npz_manifest_sha256,
        },
        "package_verification": verification_report,
        "data_identity": idempotency_res["data_identity"],
        "low_freq_native_margin_singles": store.native_margin_report,
        "schedule_fingerprints": {
            "schedule_sha256": schedule_sha256,
            "epoch_plan_hashes_count": len(epoch_plan_hashes),
            "first_epoch_plan_sha256": epoch_plan_hashes[0] if epoch_plan_hashes else None,
            "last_epoch_plan_sha256": epoch_plan_hashes[-1] if epoch_plan_hashes else None,
        },
        "hard_quota_check": sched_audit_res["hard_quota_check"],
        "nine_epoch_freq_coverage_check": sched_audit_res["nine_epoch_freq_coverage_check"],
        "twenty_epoch_crosstab_check": sched_audit_res["twenty_epoch_crosstab_check"],
        "rejection_summary": sched_audit_res["rejection_summary"],
        "schedule_audit": schedule_audit,
        "independent_verification": indep_summary,
        "diagnostics_summary": diagnostics_summary,
        "boundary_samples": boundary_reports,
    }

    # 9. 原子写出全部 4 份产物
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_json_atomic(output_dir / "preflight_report.json", report)
    _write_csv_atomic(
        output_dir / "schedule_epochs_summary.csv",
        fieldnames=[
            "epoch",
            "plan_sha256",
            "repeat_pair_rate",
            "max_energy_loss",
            "max_support_loss",
            "total_retries",
            "clean_count",
            "regular_count",
            "high_snr_count",
        ],
        rows=sched_audit_res["epoch_rows"],
    )
    _write_json_atomic(
        output_dir / "crosstabs_20epoch.json",
        {
            "schema_version": "e006_crosstabs_20epoch_v1",
            "schedule_sha256": schedule_sha256,
            "num_epochs": num_epochs,
            "blocks": sched_audit_res["crosstabs_20epoch"],
        },
    )
    _write_text_atomic(output_dir / "preflight_summary.md", _build_markdown_summary(report))

    print(
        f"[E006 Preflight] overall_passed={overall_passed} | "
        f"epochs={num_epochs} | full_synth={full_synth_epochs} | "
        f"boundary={len(boundary_reports)} | output={output_dir}"
    )
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
