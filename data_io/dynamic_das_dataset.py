"""E006 方案 C 动态配噪与波包重组核心数据模块。

严格遵循 docs/E006_DYNAMIC_TRAINING_PLAN_ZH.md 第 2、3、3.1、3.2、4、6.2、9 节：
- 只读消费 v2a 训练集 240 份 families/train_*.npz 与元数据，不读取 val/test NPZ；
- 独立 NumPy PCG64 随机流，不触碰全局 random / np.random / torch RNG；
- 在 CPU 上完成全周期排表与配额/联合覆盖审计，再按需确定性合成 float32 张量。
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# 冻结常量与异常
# ---------------------------------------------------------------------------

DYNAMIC_SCHEMA_VERSION = "e006_dynamic_v1"
DEFAULT_DATA_SEED = 20261214

REGULAR_SNRS: Tuple[int, ...] = (-3, 0, 3, 6, 10, 15)
HIGH_SNRS: Tuple[int, ...] = (20, 25, 30)
T1_BINS: Tuple[Tuple[float, float], ...] = ((1.0, 1.6), (1.6, 2.2))
DELTA_BINS: Tuple[Tuple[float, float], ...] = ((1.2, 2.0), (2.0, 2.8))
RATIO_BINS: Tuple[Tuple[float, float], ...] = ((0.05, 0.10), (0.20, 0.40), (0.60, 0.90))

BASE_BAND_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 0),
    (1, 2),
    (2, 1),
    (0, 1),
    (1, 0),
)

MAX_ENERGY_LOSS = 0.005
MAX_SUPPORT_LOSS = 0.25
GUARD_MARGIN_SEC = 0.05
MAX_PAIR_ATTEMPTS = 32
MAX_RESAMPLE_ATTEMPTS = 16
EXPECTED_FIRST_CENTER_SEC = 1.4
EXPECTED_TRAIN_COUNT = 240
EXPECTED_SINGLE_COUNT = 120
EXPECTED_DOUBLE_COUNT = 120
EXPECTED_SINGLE_PER_BAND = 40
EXPECTED_TRAIN_BUNDLES = 14
NOISY_SLOTS_PER_EPOCH = 216
CLEAN_SLOTS_PER_EPOCH = 24

_VALID_DYNAMIC_CFG_KEYS = frozenset(
    {"enabled", "mode", "schema_version", "data_seed", "verify_sha256"}
)

# 独立随机流操作编号
_OP_ORIG_SINGLE_SPLIT = 10
_OP_ORIG_SINGLE_SHUFFLE = 11
_OP_ORIG_DOUBLE_SPLIT = 20
_OP_ORIG_DOUBLE_SHUFFLE = 21
_OP_RECOMB_ROLE_SPLIT = 30
_OP_RECOMB_PAIRING = 31
_OP_RECOMB_TIMING = 32
_OP_RECOMB_RATIO = 33
_OP_RECOMB_SWAP_CANDIDATE = 34
_OP_RECOMB_OBS_ASSIGN = 35
_OP_NOISE_BUNDLE_ORDER = 40
_OP_NOISE_WITHIN_BUNDLE = 41
_OP_NOISE_SLOT_SHUFFLE = 42


class DynamicScheduleError(RuntimeError):
    """动态排表或配额审计失败。"""


class DynamicDataIntegrityError(ValueError):
    """数据包核验或样本合成回算校验失败。"""


# ---------------------------------------------------------------------------
# 通用哈希、JSON 与随机流工具
# ---------------------------------------------------------------------------


def _sha256_file(path: Union[str, Path]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1048576)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_canonical_json(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def make_rng(
    data_seed: int,
    epoch: int,
    slot_or_pair: int,
    op_id: int,
    retry_id: int = 0,
) -> np.random.Generator:
    """按固定整数五元组派生独立 NumPy PCG64 随机流。"""
    vals = (data_seed, epoch, slot_or_pair, op_id, retry_id)
    for name, val in zip(
        ("data_seed", "epoch", "slot_or_pair", "op_id", "retry_id"), vals
    ):
        if not _is_strict_int(val) or val < 0:
            raise ValueError(f"{name} 必须为非负整数，实际为 {val!r}")
    seq = np.random.SeedSequence(
        [int(data_seed), int(epoch), int(slot_or_pair), int(op_id), int(retry_id)]
    )
    return np.random.Generator(np.random.PCG64(seq))


def validate_dynamic_config(dynamic_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """严格校验动态训练配置并返回规范化副本。"""
    if not isinstance(dynamic_cfg, dict):
        raise ValueError(f"dynamic_cfg 必须为 dict，实际为 {type(dynamic_cfg).__name__}")
    actual_keys = set(dynamic_cfg.keys())
    if actual_keys != _VALID_DYNAMIC_CFG_KEYS:
        missing = sorted(_VALID_DYNAMIC_CFG_KEYS - actual_keys)
        extra = sorted(actual_keys - _VALID_DYNAMIC_CFG_KEYS)
        raise ValueError(
            f"dynamic_cfg 键集不匹配：缺少 {missing}，多余 {extra}。"
        )

    enabled = dynamic_cfg["enabled"]
    if not isinstance(enabled, bool) or enabled is not True:
        raise ValueError(f"dynamic_cfg['enabled'] 必须为 True，实际为 {enabled!r}")

    mode = dynamic_cfg["mode"]
    if not isinstance(mode, str) or mode != "C":
        raise ValueError(f"dynamic_cfg['mode'] 必须为 'C'，实际为 {mode!r}")

    schema_version = dynamic_cfg["schema_version"]
    if not isinstance(schema_version, str) or schema_version != DYNAMIC_SCHEMA_VERSION:
        raise ValueError(
            f"dynamic_cfg['schema_version'] 必须为 {DYNAMIC_SCHEMA_VERSION!r}，实际为 {schema_version!r}"
        )

    data_seed = dynamic_cfg["data_seed"]
    if not _is_strict_int(data_seed) or not (0 <= data_seed < (1 << 63)):
        raise ValueError(
            f"dynamic_cfg['data_seed'] 必须为 [0, 2^63) 内的整数，实际为 {data_seed!r}"
        )

    verify_sha256 = dynamic_cfg["verify_sha256"]
    if not isinstance(verify_sha256, bool):
        raise ValueError(
            f"dynamic_cfg['verify_sha256'] 必须为 bool，实际为 {verify_sha256!r}"
        )

    return {
        "enabled": True,
        "mode": "C",
        "schema_version": DYNAMIC_SCHEMA_VERSION,
        "data_seed": int(data_seed),
        "verify_sha256": bool(verify_sha256),
    }


# ---------------------------------------------------------------------------
# 数据包结构与只读核验
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SingleSummary:
    """单包轻量 1D 预计算摘要（仅用于 O(1)/O(H) 排表裁剪检验，不驻留 2D 波场）。"""

    family_id: str
    frequency_band: int
    frequency_hz: float
    slope: float
    direction: int
    center_sec: float
    orig_energy: float
    cum_energy: np.ndarray  # (W + 1,) float64
    orig_support: np.ndarray  # (W,) bool
    orig_support_count: int
    cum_support: np.ndarray  # (W + 1,) int64
    est_sup_min_col: int
    est_sup_max_col: int


class VerifiedTrainPackage:
    """经完整性核验的 v2a 训练集只读包句柄。"""

    def __init__(
        self,
        package_dir: Path,
        config: Dict[str, Any],
        height: int,
        width: int,
        fs_hz: float,
        train_families: Dict[str, Dict[str, Any]],
        manifest_by_family: Dict[str, Dict[str, Any]],
        npz_paths: Dict[str, Path],
        single_ids_by_band: Dict[int, Tuple[str, ...]],
        single_summaries: Dict[str, SingleSummary],
        double_ids: Tuple[str, ...],
        bundle_ids: Tuple[str, ...],
        families_by_bundle: Dict[str, Tuple[str, ...]],
        hashes: Dict[str, Optional[str]],
        verification_report: Dict[str, Any],
    ) -> None:
        self.package_dir = package_dir
        self.config = config
        self.height = int(height)
        self.width = int(width)
        self.fs_hz = float(fs_hz)
        self.c_center = (self.height - 1) / 2.0
        self.ch_offsets = np.arange(self.height, dtype=np.float64) - self.c_center
        self.train_families = train_families
        self.manifest_by_family = manifest_by_family
        self.npz_paths = npz_paths
        self.single_ids_by_band = single_ids_by_band
        self.single_ids: Tuple[str, ...] = tuple(
            sorted(single_summaries.keys())
        )
        self.single_summaries = single_summaries
        self.double_ids = double_ids
        self.bundle_ids = bundle_ids
        self.families_by_bundle = families_by_bundle
        self.hashes = hashes
        self.verification_report = verification_report

    def load_signal(self, family_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """按需只读加载某 train 家族的原始 (y, snr_support)。"""
        if family_id not in self.npz_paths:
            raise DynamicDataIntegrityError(f"未知的 train 家族 ID：{family_id!r}")
        path = self.npz_paths[family_id]
        with np.load(path, allow_pickle=False) as z:
            y = np.array(z["y"], copy=True)
            sup = np.array(z["snr_support"], copy=True)
        if y.dtype != np.float32 or y.shape != (self.height, self.width):
            raise DynamicDataIntegrityError(
                f"{family_id} 的 y 形状或类型非法：{y.shape}, {y.dtype}"
            )
        if sup.dtype != np.bool_ or sup.shape != (self.width,):
            raise DynamicDataIntegrityError(
                f"{family_id} 的 snr_support 形状或类型非法：{sup.shape}, {sup.dtype}"
            )
        return y, sup

    def load_noise(self, family_id: str) -> np.ndarray:
        """按需只读加载某 train 家族的原始 n0。"""
        if family_id not in self.npz_paths:
            raise DynamicDataIntegrityError(f"未知的 train 噪声家族 ID：{family_id!r}")
        path = self.npz_paths[family_id]
        with np.load(path, allow_pickle=False) as z:
            n0 = np.array(z["n0"], copy=True)
        if n0.dtype != np.float32 or n0.shape != (self.height, self.width):
            raise DynamicDataIntegrityError(
                f"{family_id} 的 n0 形状或类型非法：{n0.shape}, {n0.dtype}"
            )
        return n0


def _resolve_package_root(data_dir: Union[str, Path]) -> Path:
    """定位数据包根目录（支持传入包根或其下 data/ 目录）。"""
    p = Path(data_dir).resolve()
    markers = ("manifest.csv", "family_metadata.json", "config.json")
    if all((p / m).is_file() for m in markers):
        return p
    if p.name == "data" and all((p.parent / m).is_file() for m in markers):
        return p.parent
    raise DynamicDataIntegrityError(
        f"无法从 {data_dir!r} 解析有效的 v2a 数据包根目录（缺少 manifest.csv / family_metadata.json / config.json）。"
    )


def _normalize_rel_path(rel_path: str) -> str:
    norm = str(rel_path).replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _safe_family_npz_path(package_dir: Path, rel_path: str, family_id: str) -> Tuple[str, Path]:
    """校验家族 NPZ 路径归属，禁止 ..、绝对路径或越界出 package_dir/families。"""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise DynamicDataIntegrityError(f"{family_id} 缺少合法 path 字段：{rel_path!r}")
    norm = _normalize_rel_path(rel_path)
    parts = norm.split("/")
    if (
        norm.startswith("/")
        or ":" in parts[0]
        or ".." in parts
        or len(parts) < 2
        or parts[0] != "families"
    ):
        raise DynamicDataIntegrityError(
            f"{family_id} 路径越界或非法：{rel_path!r}"
        )
    families_root = (package_dir / "families").resolve()
    resolved = (package_dir / norm).resolve()
    try:
        resolved.relative_to(families_root)
    except ValueError as exc:
        raise DynamicDataIntegrityError(
            f"{family_id} 解析路径越界出 families 目录：{resolved}"
        ) from exc
    if not resolved.is_file():
        raise DynamicDataIntegrityError(f"{family_id} 对应 NPZ 文件不存在：{resolved}")
    return norm, resolved


def _verify_sha256sums(
    package_dir: Path,
    rel_paths: Sequence[str],
) -> Tuple[str, Dict[str, Tuple[int, str]]]:
    """对照 SHA256SUMS.csv 核验所有指定文件的字节数与 SHA-256。"""
    sums_path = package_dir / "SHA256SUMS.csv"
    if not sums_path.is_file():
        raise DynamicDataIntegrityError(f"缺少 SHA256SUMS.csv：{sums_path}")
    expected: Dict[str, Tuple[int, str]] = {}
    with sums_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required_cols = {"file", "bytes", "sha256"}
        if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
            raise DynamicDataIntegrityError(
                f"SHA256SUMS.csv 缺少必需列 {sorted(required_cols)}，实际列：{reader.fieldnames}"
            )
        for row in reader:
            key = _normalize_rel_path(row["file"])
            expected[key] = (int(row["bytes"]), row["sha256"].strip().lower())

    verified: Dict[str, Tuple[int, str]] = {}
    for rel in rel_paths:
        key = _normalize_rel_path(rel)
        target = package_dir / key
        if not target.is_file():
            raise DynamicDataIntegrityError(f"数据包缺少待核验文件：{target}")
        if key not in expected:
            raise DynamicDataIntegrityError(f"SHA256SUMS.csv 缺少条目：{key}")
        exp_bytes, exp_hash = expected[key]
        act_bytes = int(target.stat().st_size)
        act_hash = _sha256_file(target)
        if act_bytes != exp_bytes or act_hash != exp_hash:
            raise DynamicDataIntegrityError(
                f"SHA256 校验失败 ({key})：期望 {exp_bytes}B/{exp_hash}，实际 {act_bytes}B/{act_hash}"
            )
        verified[key] = (act_bytes, act_hash)
    return _sha256_file(sums_path), verified


def _rms_full(arr: np.ndarray) -> float:
    return float(np.sqrt(np.mean(arr * arr, dtype=np.float64)))


def _rms_on_mask_1d(arr: np.ndarray, mask_1d: np.ndarray) -> float:
    sub = arr[:, mask_1d]
    return float(np.sqrt(np.mean(sub * sub, dtype=np.float64)))


def _rms_on_mask_2d(arr: np.ndarray, mask_2d: np.ndarray) -> float:
    sub = arr[mask_2d]
    return float(np.sqrt(np.mean(sub * sub, dtype=np.float64)))


def _build_est_window_mask(
    height: int,
    width: int,
    fs_hz: float,
    ch_offsets: np.ndarray,
    center_sec: float,
    slope: float,
    freq_hz: float,
) -> np.ndarray:
    """构造二维主体估计窗掩码：每道 [arr(c) - 3/f, arr(c) + 3/f]。"""
    t_axis = np.arange(width, dtype=np.float64) / fs_hz
    arr = center_sec + slope * ch_offsets  # (H,)
    half_w = 3.0 / float(freq_hz)
    return np.abs(t_axis[None, :] - arr[:, None]) <= half_w


def _check_source_groups_isolation(source_groups: Dict[str, Any]) -> Tuple[Tuple[str, ...], Dict[str, Any]]:
    """核验 source_groups.json 的划分隔离性与 14 个 train 噪声束。"""
    if not isinstance(source_groups, dict):
        raise DynamicDataIntegrityError("source_groups.json 顶层必须为对象。")
    sources = source_groups.get("sources")
    bundles = source_groups.get("bundles")
    if not isinstance(sources, list) or not isinstance(bundles, list):
        raise DynamicDataIntegrityError("source_groups.json 缺少 sources 或 bundles 列表。")

    valid_splits = ("train", "val", "test")
    cut_ids: Dict[str, Set[Any]] = {s: set() for s in valid_splits}
    group_ids: Dict[str, Set[str]] = {s: set() for s in valid_splits}
    parent_files: Dict[str, Set[str]] = {s: set() for s in valid_splits}

    for src in sources:
        sp = src.get("split")
        if sp not in valid_splits:
            raise DynamicDataIntegrityError(f"source_groups.json 中出现非法 split：{sp!r}")
        cut_ids[sp].add(src["cut_id"])
        group_ids[sp].add(str(src["source_group_id"]))
        for pf in src.get("parent_files", []):
            parent_files[sp].add(str(pf))

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if cut_ids[a] & cut_ids[b]:
            raise DynamicDataIntegrityError(
                f"source_groups cut_id 在 {a}/{b} 之间存在泄漏：{sorted(cut_ids[a] & cut_ids[b])[:5]}"
            )
        if group_ids[a] & group_ids[b]:
            raise DynamicDataIntegrityError(
                f"source_groups source_group_id 在 {a}/{b} 之间存在泄漏：{sorted(group_ids[a] & group_ids[b])[:5]}"
            )
        if parent_files[a] & parent_files[b]:
            raise DynamicDataIntegrityError(
                f"source_groups parent_files 在 {a}/{b} 之间存在泄漏：{sorted(parent_files[a] & parent_files[b])[:5]}"
            )

    bundle_atomic: Dict[str, Set[str]] = {s: set() for s in valid_splits}
    bundle_sources: Dict[str, Set[Any]] = {s: set() for s in valid_splits}
    train_bundles: List[str] = []
    seen_bundle_ids: Set[str] = set()
    for bnd in bundles:
        bid = str(bnd["bundle_id"])
        sp = bnd.get("split")
        if sp not in valid_splits:
            raise DynamicDataIntegrityError(f"bundles 中出现非法 split：{sp!r}")
        if bid in seen_bundle_ids:
            raise DynamicDataIntegrityError(f"bundles 中存在重复 bundle_id：{bid!r}")
        seen_bundle_ids.add(bid)
        for ag in bnd.get("atomic_groups", []):
            bundle_atomic[sp].add(str(ag))
        for sid in bnd.get("source_ids", []):
            bundle_sources[sp].add(sid)
        if sp == "train":
            train_bundles.append(bid)

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if bundle_atomic[a] & bundle_atomic[b]:
            raise DynamicDataIntegrityError(
                f"bundles atomic_groups 在 {a}/{b} 之间存在泄漏。"
            )
        if bundle_sources[a] & bundle_sources[b]:
            raise DynamicDataIntegrityError(
                f"bundles source_ids 在 {a}/{b} 之间存在泄漏。"
            )

    train_bundles_sorted = tuple(sorted(train_bundles))
    if len(train_bundles_sorted) != EXPECTED_TRAIN_BUNDLES:
        raise DynamicDataIntegrityError(
            f"train 噪声束数量必须为 {EXPECTED_TRAIN_BUNDLES}，实际为 {len(train_bundles_sorted)}"
        )

    summary = {
        "train_cut_count": len(cut_ids["train"]),
        "val_cut_count": len(cut_ids["val"]),
        "test_cut_count": len(cut_ids["test"]),
        "train_bundle_count": len(train_bundles_sorted),
        "train_bundles": list(train_bundles_sorted),
        "split_isolation_verified": True,
    }
    return train_bundles_sorted, summary


def verify_v2a_train_package(
    data_dir: str,
    expected_hw: Optional[Tuple[int, int]] = None,
    verify_sha256: bool = True,
) -> VerifiedTrainPackage:
    """只读核验 v2a 训练集元数据、哈希、划分隔离、全部 240 份 train NPZ 及 SNR/q 回算。"""
    package_dir = _resolve_package_root(data_dir)
    config_path = package_dir / "config.json"
    manifest_path = package_dir / "manifest.csv"
    metadata_path = package_dir / "family_metadata.json"
    source_groups_path = package_dir / "source_groups.json"

    for req in (config_path, manifest_path, metadata_path, source_groups_path):
        if not req.is_file():
            raise DynamicDataIntegrityError(f"数据包缺少核心文件：{req}")

    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    shape = config.get("shape")
    if not isinstance(shape, list) or len(shape) != 2:
        raise DynamicDataIntegrityError(f"config.json 缺少合法 shape：{shape!r}")
    height, width = int(shape[0]), int(shape[1])
    if height <= 0 or width <= 0:
        raise DynamicDataIntegrityError(f"config.json shape 非正：{(height, width)}")
    if expected_hw is not None and (height, width) != tuple(expected_hw):
        raise DynamicDataIntegrityError(
            f"包空间尺寸 {(height, width)} 与 expected_hw {tuple(expected_hw)} 不一致。"
        )
    fs_hz = float(config["fs_hz"])
    if not math.isfinite(fs_hz) or fs_hz <= 0:
        raise DynamicDataIntegrityError(f"config.json fs_hz 非法：{fs_hz!r}")

    with source_groups_path.open("r", encoding="utf-8") as f:
        source_groups = json.load(f)
    train_bundles, source_groups_summary = _check_source_groups_isolation(source_groups)
    train_bundle_set = set(train_bundles)

    # 仅读取 split == "train" 的 manifest 行
    train_manifest_rows: List[Dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        req_cols = {
            "split",
            "local_index",
            "pair_id",
            "family_id",
            "noise_bundle_id",
            "phase_count",
            "target_snr_db",
            "noise_scale",
            "normalization",
        }
        if reader.fieldnames is None or not req_cols.issubset(set(reader.fieldnames)):
            raise DynamicDataIntegrityError(
                f"manifest.csv 缺少必需列：{sorted(req_cols - set(reader.fieldnames or []))}"
            )
        for row in reader:
            if row.get("split") == "train":
                train_manifest_rows.append(row)

    if len(train_manifest_rows) != EXPECTED_TRAIN_COUNT:
        raise DynamicDataIntegrityError(
            f"manifest.csv 中 train 行数必须为 {EXPECTED_TRAIN_COUNT}，实际为 {len(train_manifest_rows)}"
        )

    manifest_by_family: Dict[str, Dict[str, Any]] = {}
    seen_pair_ids: Set[str] = set()
    seen_local_indices: List[int] = []
    for row in train_manifest_rows:
        fid = str(row["family_id"])
        pid = str(row["pair_id"])
        lidx = int(row["local_index"])
        if fid in manifest_by_family:
            raise DynamicDataIntegrityError(f"manifest.csv 存在重复 train family_id：{fid!r}")
        if pid in seen_pair_ids:
            raise DynamicDataIntegrityError(f"manifest.csv 存在重复 train pair_id：{pid!r}")
        seen_pair_ids.add(pid)
        seen_local_indices.append(lidx)
        manifest_by_family[fid] = {
            "split": "train",
            "local_index": lidx,
            "pair_id": pid,
            "family_id": fid,
            "noise_bundle_id": str(row["noise_bundle_id"]),
            "phase_count": int(row["phase_count"]),
            "target_snr_db": float(row["target_snr_db"]),
            "noise_scale": float(row["noise_scale"]),
            "normalization": float(row["normalization"]),
        }

    if sorted(seen_local_indices) != list(range(EXPECTED_TRAIN_COUNT)):
        raise DynamicDataIntegrityError("manifest.csv 中 train local_index 未覆盖 0..239。")

    # 仅读取 split == "train" 的 family_metadata 记录
    with metadata_path.open("r", encoding="utf-8") as f:
        all_metadata = json.load(f)
    if not isinstance(all_metadata, list):
        raise DynamicDataIntegrityError("family_metadata.json 必须为列表。")

    train_families: Dict[str, Dict[str, Any]] = {}
    for rec in all_metadata:
        if rec.get("split") != "train":
            continue
        fid = str(rec["family_id"])
        if fid in train_families:
            raise DynamicDataIntegrityError(f"family_metadata.json 存在重复 train family_id：{fid!r}")
        train_families[fid] = rec

    if set(train_families.keys()) != set(manifest_by_family.keys()):
        raise DynamicDataIntegrityError(
            "family_metadata.json 与 manifest.csv 的 train family_id 集合不一致。"
        )

    # 校验元数据字段、路径归属、120 单 + 120 双、频带、首包中心与噪声束
    npz_rel_by_fid: Dict[str, str] = {}
    npz_paths: Dict[str, Path] = {}
    singles_by_band_lists: Dict[int, List[str]] = {0: [], 1: [], 2: []}
    double_list: List[str] = []
    bundle_members: Dict[str, List[str]] = {bid: [] for bid in train_bundles}

    for fid in sorted(train_families.keys()):
        meta = train_families[fid]
        mrow = manifest_by_family[fid]
        pc = int(meta["phase_count"])
        if pc != mrow["phase_count"] or pc not in (1, 2):
            raise DynamicDataIntegrityError(
                f"{fid} 的 phase_count 不一致或非法：meta={pc}, manifest={mrow['phase_count']}"
            )
        bid = str(meta["noise_bundle_id"])
        if bid != mrow["noise_bundle_id"] or bid not in train_bundle_set:
            raise DynamicDataIntegrityError(
                f"{fid} 的 noise_bundle_id 非法或不一致：meta={bid!r}, manifest={mrow['noise_bundle_id']!r}"
            )
        bundle_members[bid].append(fid)

        for seq_field in ("directions", "frequency_bands", "frequencies", "slopes", "centers"):
            val = meta.get(seq_field)
            if not isinstance(val, list) or len(val) != pc:
                raise DynamicDataIntegrityError(
                    f"{fid} 字段 {seq_field} 长度应为 {pc}，实际为 {val!r}"
                )

        if abs(float(meta["centers"][0]) - EXPECTED_FIRST_CENTER_SEC) > 1e-9:
            raise DynamicDataIntegrityError(
                f"{fid} 首包中心 centers[0] 必须为 {EXPECTED_FIRST_CENTER_SEC}，实际为 {meta['centers'][0]}"
            )

        norm_rel, resolved_path = _safe_family_npz_path(package_dir, meta.get("path", ""), fid)
        npz_rel_by_fid[fid] = norm_rel
        npz_paths[fid] = resolved_path

        if pc == 1:
            band = int(meta["frequency_bands"][0])
            if band not in (0, 1, 2):
                raise DynamicDataIntegrityError(f"{fid} 单包频带非法：{band}")
            singles_by_band_lists[band].append(fid)
        else:
            double_list.append(fid)

    if sum(len(v) for v in singles_by_band_lists.values()) != EXPECTED_SINGLE_COUNT:
        raise DynamicDataIntegrityError(
            f"train 单包数必须为 {EXPECTED_SINGLE_COUNT}"
        )
    for b in (0, 1, 2):
        if len(singles_by_band_lists[b]) != EXPECTED_SINGLE_PER_BAND:
            raise DynamicDataIntegrityError(
                f"train 单包频带 {b} 数量必须为 {EXPECTED_SINGLE_PER_BAND}，实际为 {len(singles_by_band_lists[b])}"
            )
    if len(double_list) != EXPECTED_DOUBLE_COUNT:
        raise DynamicDataIntegrityError(
            f"train 原双包数必须为 {EXPECTED_DOUBLE_COUNT}，实际为 {len(double_list)}"
        )
    for bid, fids in bundle_members.items():
        if len(fids) < 16:
            raise DynamicDataIntegrityError(
                f"train 噪声束 {bid} 仅有 {len(fids)} 条样本，无法满足束内无放回 16 条配额。"
            )

    # 哈希核验（verify_sha256=True 时严格核对 SHA256SUMS.csv）
    meta_rel_files = [
        "config.json",
        "manifest.csv",
        "family_metadata.json",
        "source_groups.json",
    ]
    all_check_rels = meta_rel_files + [npz_rel_by_fid[fid] for fid in sorted(train_families.keys())]

    sha256sums_sha256: Optional[str] = None
    file_size_hash: Dict[str, Tuple[int, str]] = {}
    if verify_sha256:
        sha256sums_sha256, file_size_hash = _verify_sha256sums(package_dir, all_check_rels)
    else:
        sums_path = package_dir / "SHA256SUMS.csv"
        if sums_path.is_file():
            sha256sums_sha256 = _sha256_file(sums_path)
        for rel in all_check_rels:
            p = package_dir / rel
            file_size_hash[rel] = (int(p.stat().st_size), _sha256_file(p))

    npz_manifest_records = [
        {
            "family_id": fid,
            "rel_path": npz_rel_by_fid[fid],
            "bytes": file_size_hash[npz_rel_by_fid[fid]][0],
            "sha256": file_size_hash[npz_rel_by_fid[fid]][1],
        }
        for fid in sorted(train_families.keys())
    ]
    train_npz_manifest_sha256 = _sha256_canonical_json(npz_manifest_records)

    hashes: Dict[str, Optional[str]] = {
        "config_json_sha256": file_size_hash["config.json"][1],
        "manifest_csv_sha256": file_size_hash["manifest.csv"][1],
        "family_metadata_sha256": file_size_hash["family_metadata.json"][1],
        "source_groups_sha256": file_size_hash["source_groups.json"][1],
        "sha256sums_sha256": sha256sums_sha256,
        "train_npz_manifest_sha256": train_npz_manifest_sha256,
    }

    # 逐一以 allow_pickle=False 核验全部 240 份 train NPZ
    c_center = (height - 1) / 2.0
    ch_offsets = np.arange(height, dtype=np.float64) - c_center
    single_summaries: Dict[str, SingleSummary] = {}
    low_freq_native_margin_singles: List[Dict[str, Any]] = []
    max_manifest_snr_err = 0.0
    max_manifest_q_rel_err = 0.0

    for fid in sorted(train_families.keys()):
        meta = train_families[fid]
        mrow = manifest_by_family[fid]
        path = npz_paths[fid]
        with np.load(path, allow_pickle=False) as z:
            for key in ("y", "n0", "snr_support"):
                if key not in z.files:
                    raise DynamicDataIntegrityError(f"{fid} 的 NPZ 缺少数组 {key!r}")
            y_arr = z["y"]
            n0_arr = z["n0"]
            sup_arr = z["snr_support"]

            if y_arr.dtype != np.float32 or y_arr.shape != (height, width):
                raise DynamicDataIntegrityError(
                    f"{fid} 的 y 类型/形状非法：{y_arr.dtype}, {y_arr.shape}"
                )
            if n0_arr.dtype != np.float32 or n0_arr.shape != (height, width):
                raise DynamicDataIntegrityError(
                    f"{fid} 的 n0 类型/形状非法：{n0_arr.dtype}, {n0_arr.shape}"
                )
            if sup_arr.dtype != np.bool_ or sup_arr.shape != (width,):
                raise DynamicDataIntegrityError(
                    f"{fid} 的 snr_support 类型/形状非法：{sup_arr.dtype}, {sup_arr.shape}"
                )
            if not np.isfinite(y_arr).all():
                raise DynamicDataIntegrityError(f"{fid} 的 y 包含非有限值。")
            if not np.isfinite(n0_arr).all():
                raise DynamicDataIntegrityError(f"{fid} 的 n0 包含非有限值。")
            if not sup_arr.any():
                raise DynamicDataIntegrityError(f"{fid} 的 snr_support 为空。")

            y64 = y_arr.astype(np.float64)
            n064 = n0_arr.astype(np.float64)
            sup_bool = sup_arr.astype(np.bool_, copy=True)

        col_energy = np.sum(y64 * y64, axis=0)
        y_energy = float(np.sum(col_energy))
        n0_energy = float(np.sum(n064 * n064))
        if y_energy <= 0.0 or not math.isfinite(y_energy):
            raise DynamicDataIntegrityError(f"{fid} 的 y 能量非正。")
        if n0_energy <= 0.0 or not math.isfinite(n0_energy):
            raise DynamicDataIntegrityError(f"{fid} 的 n0 能量非正。")

        # 校验支持区覆盖首包全部通道参考到时
        arr0 = float(meta["centers"][0]) + float(meta["slopes"][0]) * ch_offsets
        arr0_idx = np.rint(arr0 * fs_hz).astype(np.int64)
        if np.any(arr0_idx < 0) or np.any(arr0_idx >= width):
            raise DynamicDataIntegrityError(f"{fid} 首包参考到时索引越界。")
        if not bool(sup_bool[arr0_idx].all()):
            raise DynamicDataIntegrityError(f"{fid} 原始 snr_support 未覆盖首包全部通道参考到时。")

        # 用原 noise_scale 与原 snr_support 在 float64 中重算 SNR 与 q99.5 对照 manifest
        b_orig = float(mrow["noise_scale"])
        q_manifest = float(mrow["normalization"])
        snr_target = float(mrow["target_snr_db"])
        if not (math.isfinite(b_orig) and b_orig > 0.0):
            raise DynamicDataIntegrityError(f"{fid} manifest noise_scale 非法：{b_orig}")
        if not (math.isfinite(q_manifest) and q_manifest > 0.0):
            raise DynamicDataIntegrityError(f"{fid} manifest normalization 非法：{q_manifest}")

        rms_y_sup = _rms_on_mask_1d(y64, sup_bool)
        rms_bn_sup = _rms_on_mask_1d(b_orig * n064, sup_bool)
        if rms_y_sup <= 0.0 or rms_bn_sup <= 0.0:
            raise DynamicDataIntegrityError(f"{fid} 在支持区上的信号或噪声 RMS 非正。")
        snr_calc = float(20.0 * math.log10(rms_y_sup / rms_bn_sup))
        snr_err = abs(snr_calc - snr_target)
        if snr_err > 0.01:
            raise DynamicDataIntegrityError(
                f"{fid} 原配 SNR 回算偏差超限：期望 {snr_target} dB，实算 {snr_calc:.6f} dB（差 {snr_err:.6f} dB）"
            )
        max_manifest_snr_err = max(max_manifest_snr_err, snr_err)

        x64_orig = y64 + b_orig * n064
        q_calc = float(np.quantile(np.abs(x64_orig), 0.995, method="linear"))
        q_rel_err = abs(q_calc - q_manifest) / q_manifest
        if q_rel_err > 1e-5:
            raise DynamicDataIntegrityError(
                f"{fid} 原配 q99.5 回算相对偏差超限：期望 {q_manifest}，实算 {q_calc}（相对差 {q_rel_err:.3e}）"
            )
        max_manifest_q_rel_err = max(max_manifest_q_rel_err, q_rel_err)

        # 为 120 个单包构建轻量 1D 摘要并记录原位低频边界单包
        if int(meta["phase_count"]) == 1:
            freq_hz = float(meta["frequencies"][0])
            slope = float(meta["slopes"][0])
            center_sec = float(meta["centers"][0])
            orig_est_mask = _build_est_window_mask(
                height, width, fs_hz, ch_offsets, center_sec, slope, freq_hz
            )
            uncovered_mask = orig_est_mask & (~sup_bool[None, :])
            uncovered_pixels = int(np.sum(uncovered_mask))
            if uncovered_pixels > 0:
                est_total_pixels = int(np.sum(orig_est_mask))
                uncovered_energy = float(np.sum(y64[uncovered_mask] ** 2))
                low_freq_native_margin_singles.append(
                    {
                        "family_id": fid,
                        "frequency_band": int(meta["frequency_bands"][0]),
                        "frequency_hz": freq_hz,
                        "slope": slope,
                        "uncovered_pixels": uncovered_pixels,
                        "est_window_pixels": est_total_pixels,
                        "uncovered_pixel_fraction": uncovered_pixels / max(est_total_pixels, 1),
                        "uncovered_energy_fraction": uncovered_energy / y_energy,
                    }
                )

            est_and_sup_cols = np.any(orig_est_mask, axis=0) & sup_bool
            valid_cols = np.flatnonzero(est_and_sup_cols)
            if valid_cols.size == 0:
                raise DynamicDataIntegrityError(
                    f"{fid} 的原始 snr_support 与主体估计窗交集为空。"
                )

            cum_energy = np.empty(width + 1, dtype=np.float64)
            cum_energy[0] = 0.0
            np.cumsum(col_energy, out=cum_energy[1:])

            cum_support = np.empty(width + 1, dtype=np.int64)
            cum_support[0] = 0
            np.cumsum(sup_bool.astype(np.int64), out=cum_support[1:])

            single_summaries[fid] = SingleSummary(
                family_id=fid,
                frequency_band=int(meta["frequency_bands"][0]),
                frequency_hz=freq_hz,
                slope=slope,
                direction=int(meta["directions"][0]),
                center_sec=center_sec,
                orig_energy=float(cum_energy[width]),
                cum_energy=cum_energy,
                orig_support=sup_bool,
                orig_support_count=int(cum_support[width]),
                cum_support=cum_support,
                est_sup_min_col=int(valid_cols[0]),
                est_sup_max_col=int(valid_cols[-1]),
            )

    single_ids_by_band = {b: tuple(sorted(singles_by_band_lists[b])) for b in (0, 1, 2)}
    double_ids = tuple(sorted(double_list))
    families_by_bundle = {bid: tuple(sorted(fids)) for bid, fids in bundle_members.items()}

    verification_report: Dict[str, Any] = {
        "schema_version": DYNAMIC_SCHEMA_VERSION,
        "package_dir": str(package_dir),
        "verify_sha256": bool(verify_sha256),
        "shape": [height, width],
        "fs_hz": fs_hz,
        "train_family_count": len(train_families),
        "single_count": len(single_summaries),
        "single_counts_by_band": {str(b): len(single_ids_by_band[b]) for b in (0, 1, 2)},
        "double_count": len(double_ids),
        "bundle_member_counts": {bid: len(fids) for bid, fids in families_by_bundle.items()},
        "source_groups": source_groups_summary,
        "max_manifest_snr_abs_err_db": max_manifest_snr_err,
        "max_manifest_q_rel_err": max_manifest_q_rel_err,
        "low_freq_native_margin_singles": low_freq_native_margin_singles,
        "hashes": dict(hashes),
    }

    return VerifiedTrainPackage(
        package_dir=package_dir,
        config=config,
        height=height,
        width=width,
        fs_hz=fs_hz,
        train_families=train_families,
        manifest_by_family=manifest_by_family,
        npz_paths=npz_paths,
        single_ids_by_band=single_ids_by_band,
        single_summaries=single_summaries,
        double_ids=double_ids,
        bundle_ids=train_bundles,
        families_by_bundle=families_by_bundle,
        hashes=hashes,
        verification_report=verification_report,
    )


# ---------------------------------------------------------------------------
# 非循环平移与几何/裁剪检查（方案第 3.2 节）
# ---------------------------------------------------------------------------


def _shift_wavefield(arr: np.ndarray, shift: int) -> np.ndarray:
    """沿时间轴整幅非循环平移，移出点丢弃、空位补零。"""
    out = np.zeros_like(arr)
    width = arr.shape[1]
    if shift == 0:
        out[...] = arr
    elif shift > 0:
        if shift < width:
            out[:, shift:] = arr[:, : width - shift]
    else:
        s = -shift
        if s < width:
            out[:, : width - s] = arr[:, s:]
    return out


def _shift_support(sup: np.ndarray, shift: int) -> np.ndarray:
    """同步非循环平移 1D 布尔支持区，空位补 False。"""
    out = np.zeros_like(sup, dtype=np.bool_)
    width = sup.shape[0]
    if shift == 0:
        out[...] = sup
    elif shift > 0:
        if shift < width:
            out[shift:] = sup[: width - shift]
    else:
        s = -shift
        if s < width:
            out[: width - s] = sup[s:]
    return out


def _compute_shift_losses_from_summary(
    summary: SingleSummary,
    shift: int,
    width: int,
) -> Tuple[float, float, int]:
    """用 1D 前缀和精确计算移位后的能量损失、支持点损失与保留支持点数。"""
    if shift == 0:
        return 0.0, 0.0, summary.orig_support_count
    if abs(shift) >= width:
        return 1.0, 1.0, 0
    if shift > 0:
        keep_end = width - shift
        kept_energy = float(summary.cum_energy[keep_end])
        kept_sup = int(summary.cum_support[keep_end])
    else:
        start = -shift
        kept_energy = float(summary.orig_energy - summary.cum_energy[start])
        kept_sup = int(summary.orig_support_count - summary.cum_support[start])
    energy_loss = max(0.0, 1.0 - kept_energy / summary.orig_energy)
    sup_loss = max(0.0, 1.0 - kept_sup / summary.orig_support_count)
    return energy_loss, sup_loss, kept_sup


def _check_recomb_pair(
    package: VerifiedTrainPackage,
    early_fid: str,
    late_fid: str,
    t1_sec: float,
    t2_sec: float,
) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """逐对检验保护窗不出界、两包保护窗不相交、能量/支持点损失及移后支持覆盖。"""
    if early_fid == late_fid:
        return False, "same_source", {}

    s1 = package.single_summaries[early_fid]
    s2 = package.single_summaries[late_fid]
    fs_hz = package.fs_hz
    width = package.width
    max_t = (width - 1) / fs_hz
    ch_offsets = package.ch_offsets

    d1 = int(round(fs_hz * (t1_sec - EXPECTED_FIRST_CENTER_SEC)))
    d2 = int(round(fs_hz * (t2_sec - EXPECTED_FIRST_CENTER_SEC)))

    arr1 = t1_sec + s1.slope * ch_offsets
    arr2 = t2_sec + s2.slope * ch_offsets
    hg1 = 3.0 / s1.frequency_hz + GUARD_MARGIN_SEC
    hg2 = 3.0 / s2.frequency_hz + GUARD_MARGIN_SEC

    g1_left = arr1 - hg1
    g1_right = arr1 + hg1
    g2_left = arr2 - hg2
    g2_right = arr2 + hg2

    if bool(np.any(g1_left < 0.0) or np.any(g1_right > max_t)):
        return False, "early_guard_oob", {}
    if bool(np.any(g2_left < 0.0) or np.any(g2_right > max_t)):
        return False, "late_guard_oob", {}
    if not bool(np.all(g1_right < g2_left)):
        return False, "guard_overlap", {}

    # 预留 1e-12 浮点求和顺序裕量，确保 synthesize_slot 完整 2D 复算严格 <= 0.005
    e_loss1, sup_loss1, kept_sup1 = _compute_shift_losses_from_summary(s1, d1, width)
    if e_loss1 > MAX_ENERGY_LOSS - 1e-12:
        return False, "early_energy_loss", {}
    e_loss2, sup_loss2, kept_sup2 = _compute_shift_losses_from_summary(s2, d2, width)
    if e_loss2 > MAX_ENERGY_LOSS - 1e-12:
        return False, "late_energy_loss", {}

    if kept_sup1 <= 0 or kept_sup2 <= 0:
        return False, "empty_shifted_support", {}
    if sup_loss1 > MAX_SUPPORT_LOSS:
        return False, "early_support_loss", {}
    if sup_loss2 > MAX_SUPPORT_LOSS:
        return False, "late_support_loss", {}

    # (b) 移后支持区覆盖全部通道参考到时
    arr1_idx = np.rint(arr1 * fs_hz).astype(np.int64)
    src1_idx = arr1_idx - d1
    if (
        bool(np.any(arr1_idx < 0) or np.any(arr1_idx >= width))
        or bool(np.any(src1_idx < 0) or np.any(src1_idx >= width))
        or not bool(s1.orig_support[src1_idx].all())
    ):
        return False, "early_arrival_not_covered", {}

    arr2_idx = np.rint(arr2 * fs_hz).astype(np.int64)
    src2_idx = arr2_idx - d2
    if (
        bool(np.any(arr2_idx < 0) or np.any(arr2_idx >= width))
        or bool(np.any(src2_idx < 0) or np.any(src2_idx >= width))
        or not bool(s2.orig_support[src2_idx].all())
    ):
        return False, "late_arrival_not_covered", {}

    # (c) 移后支持区 100% 保留原始 (orig_sup & orig_est_mask) 平移后的所有点
    if s1.est_sup_min_col + d1 < 0 or s1.est_sup_max_col + d1 >= width:
        return False, "early_est_support_clipped", {}
    if s2.est_sup_min_col + d2 < 0 or s2.est_sup_max_col + d2 >= width:
        return False, "late_est_support_clipped", {}

    return (
        True,
        None,
        {
            "early_shift": d1,
            "late_shift": d2,
            "early_energy_loss": e_loss1,
            "late_energy_loss": e_loss2,
            "early_support_loss": sup_loss1,
            "late_support_loss": sup_loss2,
        },
    )


def _sample_half_open_time(
    rng: np.random.Generator,
    lo_sec: float,
    hi_sec: float,
    fs_hz: float,
) -> Tuple[int, float]:
    """在半开区间 [lo_sec, hi_sec) 内均匀抽取整数采样点。"""
    idx_lo = int(math.ceil(lo_sec * fs_hz - 1e-12))
    idx_hi = int(math.ceil(hi_sec * fs_hz - 1e-12))
    while idx_lo / fs_hz < lo_sec - 1e-12:
        idx_lo += 1
    while idx_hi > idx_lo and (idx_hi - 1) / fs_hz >= hi_sec - 1e-12:
        idx_hi -= 1
    if idx_hi <= idx_lo:
        raise DynamicScheduleError(
            f"区间 [{lo_sec}, {hi_sec}) 在 fs={fs_hz} Hz 下没有可用整数采样点。"
        )
    idx = int(rng.integers(idx_lo, idx_hi))
    return idx, idx / fs_hz


# ---------------------------------------------------------------------------
# 方案 C 排表与审计（方案第 3、3.1、3.2 节）
# ---------------------------------------------------------------------------


def _rotated_regular_counts(epoch: int, is_double: bool) -> Tuple[int, ...]:
    """原单偶轮 (8,7,8,7,8,7) / 奇轮 (7,8,7,8,7,8)，原双取互补。"""
    use_even_pattern = (epoch % 2 == 0) ^ is_double
    return (8, 7, 8, 7, 8, 7) if use_even_pattern else (7, 8, 7, 8, 7, 8)


def _build_orig_single_slots(
    package: VerifiedTrainPackage,
    epoch: int,
    data_seed: int,
) -> List[Dict[str, Any]]:
    """构造 0..59 原单槽位：每频带 20 条，两轮互补覆盖 120 单包。"""
    pair_epoch = epoch // 2
    half_idx = epoch % 2
    rng_split = make_rng(data_seed, pair_epoch, 0, _OP_ORIG_SINGLE_SPLIT, 0)
    rng_shuf = make_rng(data_seed, epoch, 0, _OP_ORIG_SINGLE_SHUFFLE, 0)

    selected_by_band: Dict[int, List[str]] = {}
    for band in (0, 1, 2):
        pool = list(package.single_ids_by_band[band])
        perm = rng_split.permutation(len(pool))
        ordered = [pool[int(i)] for i in perm]
        chosen = ordered[:20] if half_idx == 0 else ordered[20:]
        sub_perm = rng_shuf.permutation(len(chosen))
        selected_by_band[band] = [chosen[int(i)] for i in sub_perm]

    # 分配观测条件：45 常规 + 9 高 SNR（各 3）+ 6 Clean，三频带各 15 常规 + 3 高 SNR + 2 Clean
    reg_counts = _rotated_regular_counts(epoch, is_double=False)
    reg_list: List[int] = []
    # 按档位交错展开，随两轮周期旋转起始偏移，使每频带各档均匀
    rot_pair = (epoch // 2) % len(REGULAR_SNRS)
    rem = list(reg_counts)
    cursor = rot_pair
    while sum(rem) > 0:
        if rem[cursor] > 0:
            reg_list.append(REGULAR_SNRS[cursor])
            rem[cursor] -= 1
        cursor = (cursor + 1) % len(REGULAR_SNRS)

    obs_by_band: Dict[int, List[Tuple[bool, Optional[int]]]] = {0: [], 1: [], 2: []}
    for i, snr in enumerate(reg_list):
        obs_by_band[(i + epoch) % 3].append((False, snr))
    for band in (0, 1, 2):
        for snr in HIGH_SNRS:
            obs_by_band[band].append((False, snr))
        obs_by_band[band].append((True, None))
        obs_by_band[band].append((True, None))
        perm = rng_shuf.permutation(len(obs_by_band[band]))
        obs_by_band[band] = [obs_by_band[band][int(i)] for i in perm]

    items: List[Dict[str, Any]] = []
    for band in (0, 1, 2):
        for fid, (is_clean, snr) in zip(selected_by_band[band], obs_by_band[band]):
            meta = package.train_families[fid]
            items.append(
                {
                    "slot_index": -1,
                    "source_kind": "orig_single",
                    "signal_family_id": fid,
                    "frequency_band": band,
                    "is_clean": is_clean,
                    "target_snr_db": snr,
                    "snr_category": "clean"
                    if is_clean
                    else ("high_snr" if snr in HIGH_SNRS else "regular"),
                    "noise_family_id": None,
                    "noise_bundle_id": None,
                    "orig_noise_bundle_id": str(meta["noise_bundle_id"]),
                }
            )

    order = rng_shuf.permutation(len(items))
    slots = [items[int(i)] for i in order]
    for idx, slot in enumerate(slots):
        slot["slot_index"] = idx
    return slots


def _build_orig_double_slots(
    package: VerifiedTrainPackage,
    epoch: int,
    data_seed: int,
) -> List[Dict[str, Any]]:
    """构造 60..119 原双槽位：按 (weak_position, weak_ratio_band, frequency_bands) 分层两轮互补覆盖。"""
    pair_epoch = epoch // 2
    half_idx = epoch % 2
    rng_split = make_rng(data_seed, pair_epoch, 0, _OP_ORIG_DOUBLE_SPLIT, 0)
    rng_shuf = make_rng(data_seed, epoch, 0, _OP_ORIG_DOUBLE_SHUFFLE, 0)

    strata: Dict[Tuple[int, int, Tuple[int, int]], List[str]] = defaultdict(list)
    for fid in package.double_ids:
        meta = package.train_families[fid]
        key = (
            int(meta["weak_position"]),
            int(meta["weak_ratio_band"]),
            (int(meta["frequency_bands"][0]), int(meta["frequency_bands"][1])),
        )
        strata[key].append(fid)

    half_a: List[str] = []
    half_b: List[str] = []
    leftovers: List[Tuple[Tuple[int, int], str]] = []
    for key in sorted(strata.keys()):
        members = list(strata[key])
        perm = rng_split.permutation(len(members))
        shuffled = [members[int(i)] for i in perm]
        n_pairs = len(shuffled) // 2
        for i in range(n_pairs):
            half_a.append(shuffled[2 * i])
            half_b.append(shuffled[2 * i + 1])
        if len(shuffled) % 2 == 1:
            leftovers.append(((key[0], key[1]), shuffled[-1]))

    # 对奇数层余数按大类分组后交替分入两半，保证两半严格各 60 条且高层属性均衡
    by_coarse: Dict[Tuple[int, int], List[str]] = defaultdict(list)
    for coarse_key, fid in leftovers:
        by_coarse[coarse_key].append(fid)
    flat_leftovers: List[str] = []
    for coarse_key in sorted(by_coarse.keys()):
        group = by_coarse[coarse_key]
        perm = rng_split.permutation(len(group))
        flat_leftovers.extend(group[int(i)] for i in perm)
    for idx, fid in enumerate(flat_leftovers):
        if idx % 2 == 0:
            half_a.append(fid)
        else:
            half_b.append(fid)

    chosen = half_a if half_idx == 0 else half_b
    if len(chosen) != 60:
        raise DynamicScheduleError(f"原双分层切分长度异常：{len(chosen)}")

    # 按 (weak_position, weak_ratio_band) 排序并在组内洗牌，与轮换的观测条件配对
    grouped: Dict[Tuple[int, int], List[str]] = defaultdict(list)
    for fid in chosen:
        meta = package.train_families[fid]
        grouped[(int(meta["weak_position"]), int(meta["weak_ratio_band"]))].append(fid)
    ordered_chosen: List[str] = []
    for gkey in sorted(grouped.keys()):
        glist = grouped[gkey]
        perm = rng_shuf.permutation(len(glist))
        ordered_chosen.extend(glist[int(i)] for i in perm)

    reg_counts = _rotated_regular_counts(epoch, is_double=True)
    obs_conditions: List[Tuple[bool, Optional[int]]] = []
    for snr, cnt in zip(REGULAR_SNRS, reg_counts):
        obs_conditions.extend([(False, snr)] * cnt)
    for snr in HIGH_SNRS:
        obs_conditions.extend([(False, snr)] * 3)
    obs_conditions.extend([(True, None)] * 6)
    obs_perm = rng_shuf.permutation(len(obs_conditions))
    obs_conditions = [obs_conditions[int(i)] for i in obs_perm]

    items: List[Dict[str, Any]] = []
    for fid, (is_clean, snr) in zip(ordered_chosen, obs_conditions):
        meta = package.train_families[fid]
        items.append(
            {
                "slot_index": -1,
                "source_kind": "orig_double",
                "signal_family_id": fid,
                "frequency_bands": [int(meta["frequency_bands"][0]), int(meta["frequency_bands"][1])],
                "nominal_weak_position": int(meta["weak_position"]),
                "nominal_weak_ratio_band": int(meta["weak_ratio_band"]),
                "nominal_weak_ratio": float(meta["weak_ratio"]),
                "is_clean": is_clean,
                "target_snr_db": snr,
                "snr_category": "clean"
                if is_clean
                else ("high_snr" if snr in HIGH_SNRS else "regular"),
                "noise_family_id": None,
                "noise_bundle_id": None,
                "orig_noise_bundle_id": str(meta["noise_bundle_id"]),
            }
        )

    order = rng_shuf.permutation(len(items))
    slots = [items[int(i)] for i in order]
    for idx, slot in enumerate(slots):
        slot["slot_index"] = 60 + idx
    return slots


def _interleave_by_direction(
    package: VerifiedTrainPackage,
    fids: List[str],
    rng: np.random.Generator,
) -> List[str]:
    """组内随机洗牌后尽量按传播方向 +1 / -1 交错排列，轮换方向组合。"""
    pos = [fid for fid in fids if package.single_summaries[fid].direction > 0]
    neg = [fid for fid in fids if package.single_summaries[fid].direction <= 0]
    pos = [pos[int(i)] for i in rng.permutation(len(pos))] if pos else []
    neg = [neg[int(i)] for i in rng.permutation(len(neg))] if neg else []
    start_pos = bool(rng.integers(0, 2))
    out: List[str] = []
    ip = ineg = 0
    take_pos = start_pos
    while ip < len(pos) or ineg < len(neg):
        if take_pos and ip < len(pos):
            out.append(pos[ip])
            ip += 1
        elif (not take_pos) and ineg < len(neg):
            out.append(neg[ineg])
            ineg += 1
        elif ip < len(pos):
            out.append(pos[ip])
            ip += 1
        else:
            out.append(neg[ineg])
            ineg += 1
        take_pos = not take_pos
    return out


def _build_recombined_slots(
    package: VerifiedTrainPackage,
    epoch: int,
    data_seed: int,
    prev_pairs: Optional[Set[Tuple[str, str]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Set[Tuple[str, str]]]:
    """构造 120..239 重组双包槽位（60 对 × 交换强弱各 1 条），含 32 次重试与交换。"""
    prev_set: Set[Tuple[str, str]] = set()
    if prev_pairs:
        for pair in prev_pairs:
            a, b = sorted(pair)
            prev_set.add((a, b))

    # 1. 每两轮将每频带 40 单包随机分为 20 早池 / 20 晚池，奇偶轮严格互换早晚角色
    pair_epoch = epoch // 2
    half_idx = epoch % 2
    early_pools: Dict[int, List[str]] = {}
    late_pools: Dict[int, List[str]] = {}
    for band in (0, 1, 2):
        rng_role = make_rng(data_seed, pair_epoch, band, _OP_RECOMB_ROLE_SPLIT, 0)
        fids = list(package.single_ids_by_band[band])
        perm = rng_role.permutation(len(fids))
        shuffled = [fids[int(i)] for i in perm]
        if half_idx == 0:
            early_pools[band] = shuffled[:20]
            late_pools[band] = shuffled[20:]
        else:
            early_pools[band] = shuffled[20:]
            late_pools[band] = shuffled[:20]

    # 2. 按 12 格 × 5 对公式生成 60 对骨架
    pairs: List[Dict[str, Any]] = []
    for k in range(12):
        r_bin = k // 4
        t1_bin = (k % 4) // 2
        delta_bin = k % 2
        for j, (b0, b1) in enumerate(BASE_BAND_PAIRS):
            early_band = (b0 + k + epoch) % 3
            late_band = (b1 + k + (k // 3) + (epoch // 3)) % 3
            pairs.append(
                {
                    "pair_idx": k * 5 + j,
                    "cell_k": k,
                    "r_bin": r_bin,
                    "t1_bin": t1_bin,
                    "delta_bin": delta_bin,
                    "early_band": early_band,
                    "late_band": late_band,
                    "early_family_id": "",
                    "late_family_id": "",
                }
            )

    # 3. 按频带无放回填入早/晚单包，轮换方向并尽量避开上轮配对
    for band in (0, 1, 2):
        rng_e = make_rng(data_seed, epoch, band, _OP_RECOMB_PAIRING, 0)
        e_ordered = _interleave_by_direction(package, early_pools[band], rng_e)
        e_indices = [p["pair_idx"] for p in pairs if p["early_band"] == band]
        e_idx_perm = [e_indices[int(i)] for i in rng_e.permutation(len(e_indices))]
        for pidx, fid in zip(e_idx_perm, e_ordered):
            pairs[pidx]["early_family_id"] = fid

    for band in (0, 1, 2):
        rng_l = make_rng(data_seed, epoch, 10 + band, _OP_RECOMB_PAIRING, 0)
        l_ordered = _interleave_by_direction(package, late_pools[band], rng_l)
        l_indices = [p["pair_idx"] for p in pairs if p["late_band"] == band]
        l_idx_perm = [l_indices[int(i)] for i in rng_l.permutation(len(l_indices))]
        for pidx, fid in zip(l_idx_perm, l_ordered):
            pairs[pidx]["late_family_id"] = fid

        # 同晚包频带内做一次确定性 2-opt 避重：避开上轮重复配对
        if prev_set:
            for pidx in l_idx_perm:
                key_cur = tuple(
                    sorted((pairs[pidx]["early_family_id"], pairs[pidx]["late_family_id"]))
                )
                if key_cur not in prev_set:
                    continue
                for other_idx in l_idx_perm:
                    if other_idx == pidx:
                        continue
                    cand_a = tuple(
                        sorted(
                            (pairs[pidx]["early_family_id"], pairs[other_idx]["late_family_id"])
                        )
                    )
                    cand_b = tuple(
                        sorted(
                            (pairs[other_idx]["early_family_id"], pairs[pidx]["late_family_id"])
                        )
                    )
                    if cand_a not in prev_set and cand_b not in prev_set:
                        pairs[pidx]["late_family_id"], pairs[other_idx]["late_family_id"] = (
                            pairs[other_idx]["late_family_id"],
                            pairs[pidx]["late_family_id"],
                        )
                        break

    # 4. 每对独立抽取弱强比 r（与时间流分离）
    for p in pairs:
        r_lo, r_hi = RATIO_BINS[p["r_bin"]]
        rng_r = make_rng(data_seed, epoch, p["pair_idx"], _OP_RECOMB_RATIO, 0)
        p["target_weak_ratio"] = float(rng_r.uniform(r_lo, r_hi))

    # 5. 逐对抽取 (t1, delta) 并按方案 3.2 执行 32 次重试（前 16 次原格重抽，后 16 次同频带同角色交换）
    cell_attempts = [0] * 12
    cell_rejections = [0] * 12
    reason_counts: Counter = Counter()
    pair_attempts_used = [0] * 60
    pair_resolved = [False] * 60
    swap_count = 0

    def _try_sample_pair_timing(
        pair_obj: Dict[str, Any],
        attempt_id: int,
    ) -> Tuple[bool, Optional[str], Dict[str, Any]]:
        t1_lo, t1_hi = T1_BINS[pair_obj["t1_bin"]]
        d_lo, d_hi = DELTA_BINS[pair_obj["delta_bin"]]
        rng_t = make_rng(
            data_seed, epoch, pair_obj["pair_idx"], _OP_RECOMB_TIMING, attempt_id
        )
        t1_idx, t1_sec = _sample_half_open_time(rng_t, t1_lo, t1_hi, package.fs_hz)
        d_idx, delta_sec = _sample_half_open_time(rng_t, d_lo, d_hi, package.fs_hz)
        t2_sec = (t1_idx + d_idx) / package.fs_hz
        ok, reason, metrics = _check_recomb_pair(
            package,
            pair_obj["early_family_id"],
            pair_obj["late_family_id"],
            t1_sec,
            t2_sec,
        )
        if ok:
            metrics["t1_sec"] = t1_sec
            metrics["delta_sec"] = delta_sec
            metrics["t2_sec"] = t2_sec
            metrics["t1_idx"] = t1_idx
            metrics["delta_idx"] = d_idx
        return ok, reason, metrics

    def _apply_timing(pair_obj: Dict[str, Any], metrics: Dict[str, Any]) -> None:
        pair_obj["t1_sec"] = metrics["t1_sec"]
        pair_obj["delta_sec"] = metrics["delta_sec"]
        pair_obj["t2_sec"] = metrics["t2_sec"]
        pair_obj["early_shift"] = metrics["early_shift"]
        pair_obj["late_shift"] = metrics["late_shift"]
        pair_obj["early_energy_loss"] = metrics["early_energy_loss"]
        pair_obj["late_energy_loss"] = metrics["late_energy_loss"]
        pair_obj["early_support_loss"] = metrics["early_support_loss"]
        pair_obj["late_support_loss"] = metrics["late_support_loss"]

    for pidx in range(60):
        p = pairs[pidx]
        cell_k = p["cell_k"]
        pair_fail_reasons: List[str] = []
        solved = False

        # 前 16 次：原时间格内重抽
        while pair_attempts_used[pidx] < MAX_RESAMPLE_ATTEMPTS:
            attempt_id = pair_attempts_used[pidx]
            pair_attempts_used[pidx] += 1
            cell_attempts[cell_k] += 1
            ok, reason, metrics = _try_sample_pair_timing(p, attempt_id)
            if ok:
                _apply_timing(p, metrics)
                pair_resolved[pidx] = True
                solved = True
                break
            cell_rejections[cell_k] += 1
            reason_str = reason or "unknown"
            reason_counts[reason_str] += 1
            pair_fail_reasons.append(reason_str)

        # 后 16 次：同一频带、同一角色内交换来源并重验受影响配对
        while not solved and pair_attempts_used[pidx] < MAX_PAIR_ATTEMPTS:
            attempt_id = pair_attempts_used[pidx]
            pair_attempts_used[pidx] += 1
            cell_attempts[cell_k] += 1

            # 根据主要失败原因决定优先交换的角色（早/晚）
            early_bias = sum(1 for r in pair_fail_reasons if r.startswith("early_"))
            late_bias = sum(1 for r in pair_fail_reasons if r.startswith("late_"))
            if late_bias > early_bias:
                roles_order = ("late", "early")
            elif early_bias > late_bias:
                roles_order = ("early", "late")
            else:
                roles_order = ("late", "early") if attempt_id % 2 == 0 else ("early", "late")

            rng_swap = make_rng(data_seed, epoch, pidx, _OP_RECOMB_SWAP_CANDIDATE, attempt_id)
            swapped_ok = False
            last_reason = "swap_no_feasible_candidate"

            for role in roles_order:
                band_key = "early_band" if role == "early" else "late_band"
                fid_key = "early_family_id" if role == "early" else "late_family_id"
                target_band = p[band_key]
                candidates = [
                    o
                    for o in range(60)
                    if o != pidx
                    and pairs[o][band_key] == target_band
                    and pairs[o][fid_key] != p[fid_key]
                ]
                if not candidates:
                    continue
                cand_perm = [candidates[int(i)] for i in rng_swap.permutation(len(candidates))]
                for oidx in cand_perm:
                    other = pairs[oidx]
                    orig_p_fid = p[fid_key]
                    orig_o_fid = other[fid_key]
                    p[fid_key], other[fid_key] = orig_o_fid, orig_p_fid

                    ok_p, reason_p, metrics_p = _try_sample_pair_timing(p, attempt_id)
                    if not ok_p:
                        last_reason = reason_p or "swap_current_rejected"
                        p[fid_key], other[fid_key] = orig_p_fid, orig_o_fid
                        continue

                    if pair_resolved[oidx]:
                        # 先用 other 既有时间重验
                        ok_o, _, metrics_o = _check_recomb_pair(
                            package,
                            other["early_family_id"],
                            other["late_family_id"],
                            other["t1_sec"],
                            other["t2_sec"],
                        )
                        if ok_o:
                            metrics_o["t1_sec"] = other["t1_sec"]
                            metrics_o["delta_sec"] = other["delta_sec"]
                            metrics_o["t2_sec"] = other["t2_sec"]
                            _apply_timing(other, metrics_o)
                            _apply_timing(p, metrics_p)
                            pair_resolved[pidx] = True
                            swap_count += 1
                            solved = True
                            swapped_ok = True
                            break

                        # 既有时间不合法时，在 other 的原时间格剩余预算内重抽验证
                        other_ok = False
                        other_saved_attempts = pair_attempts_used[oidx]
                        other_cell = other["cell_k"]
                        while pair_attempts_used[oidx] < MAX_PAIR_ATTEMPTS:
                            o_att = pair_attempts_used[oidx]
                            pair_attempts_used[oidx] += 1
                            cell_attempts[other_cell] += 1
                            ok_o2, reason_o2, metrics_o2 = _try_sample_pair_timing(other, o_att)
                            if ok_o2:
                                _apply_timing(other, metrics_o2)
                                other_ok = True
                                break
                            cell_rejections[other_cell] += 1
                            reason_counts[reason_o2 or "swap_other_rejected"] += 1
                        if other_ok:
                            _apply_timing(p, metrics_p)
                            pair_resolved[pidx] = True
                            swap_count += 1
                            solved = True
                            swapped_ok = True
                            break

                        # 回滚交换（保留已消耗的重试计数）
                        p[fid_key], other[fid_key] = orig_p_fid, orig_o_fid
                        pair_attempts_used[oidx] = other_saved_attempts
                        last_reason = "swap_other_reverify_failed"
                    else:
                        _apply_timing(p, metrics_p)
                        pair_resolved[pidx] = True
                        swap_count += 1
                        solved = True
                        swapped_ok = True
                        break

                if swapped_ok:
                    break

            if not swapped_ok:
                cell_rejections[cell_k] += 1
                reason_counts[last_reason] += 1
                pair_fail_reasons.append(last_reason)

        if not solved:
            cell_rates = {
                str(c): (cell_rejections[c] / cell_attempts[c] if cell_attempts[c] else 0.0)
                for c in range(12)
            }
            raise DynamicScheduleError(
                f"重组双包排表失败（已达 {MAX_PAIR_ATTEMPTS} 次上限）："
                f"epoch={epoch}, pair_idx={pidx}, slots=[{120 + 2 * pidx}, {120 + 2 * pidx + 1}], "
                f"cell_k={cell_k} (r_bin={p['r_bin']}, t1_bin={p['t1_bin']}, delta_bin={p['delta_bin']}), "
                f"early={p['early_family_id']}, late={p['late_family_id']}, "
                f"data_seed={data_seed}, reasons={dict(Counter(pair_fail_reasons))}, "
                f"cell_rejection_rates={cell_rates}"
            )

    # 6. 每对展开为 weak_first=True 与 weak_first=False 两条，并按方案 3.1 第 3 点分配观测档位
    recomb_items: List[Dict[str, Any]] = []
    for p in pairs:
        for weak_first in (True, False):
            weak_band = p["early_band"] if weak_first else p["late_band"]
            strong_band = p["late_band"] if weak_first else p["early_band"]
            weak_fid = p["early_family_id"] if weak_first else p["late_family_id"]
            strong_fid = p["late_family_id"] if weak_first else p["early_family_id"]
            recomb_items.append(
                {
                    "slot_index": -1,
                    "source_kind": "recombined_double",
                    "pair_idx": p["pair_idx"],
                    "cell_k": p["cell_k"],
                    "r_bin": p["r_bin"],
                    "t1_bin": p["t1_bin"],
                    "delta_bin": p["delta_bin"],
                    "early_family_id": p["early_family_id"],
                    "late_family_id": p["late_family_id"],
                    "early_band": p["early_band"],
                    "late_band": p["late_band"],
                    "weak_first": weak_first,
                    "weak_family_id": weak_fid,
                    "strong_family_id": strong_fid,
                    "weak_band": weak_band,
                    "strong_band": strong_band,
                    "t1_sec": p["t1_sec"],
                    "delta_sec": p["delta_sec"],
                    "t2_sec": p["t2_sec"],
                    "early_shift": p["early_shift"],
                    "late_shift": p["late_shift"],
                    "early_energy_loss": p["early_energy_loss"],
                    "late_energy_loss": p["late_energy_loss"],
                    "early_support_loss": p["early_support_loss"],
                    "late_support_loss": p["late_support_loss"],
                    "target_weak_ratio": p["target_weak_ratio"],
                    "is_clean": False,
                    "target_snr_db": None,
                    "snr_category": "",
                    "noise_family_id": None,
                    "noise_bundle_id": None,
                }
            )

    # 按 (r_bin, weak_first) 6 组（每组 20 条）分层轮换分配观测条件
    for r_bin in range(3):
        # 常规六档：3 个档取 3 条，另 3 个档取 2 条；两顺序互补为每档恰 5 条
        rot = (epoch + r_bin) % 6
        three_set = {(rot + 2 * i) % 6 for i in range(3)}
        reg_counts_wf_true = [3 if i in three_set else 2 for i in range(6)]
        reg_counts_wf_false = [2 if i in three_set else 3 for i in range(6)]

        for weak_first in (True, False):
            group = [
                item
                for item in recomb_items
                if item["r_bin"] == r_bin and item["weak_first"] == weak_first
            ]
            if len(group) != 20:
                raise DynamicScheduleError(
                    f"(r_bin={r_bin}, weak_first={weak_first}) 重组条数异常：{len(group)}"
                )

            rng_obs = make_rng(
                data_seed, epoch, r_bin * 2 + int(weak_first), _OP_RECOMB_OBS_ASSIGN, 0
            )

            # 按弱包频带分桶，桶内跨时间格交错洗牌
            buckets: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: []}
            for item in group:
                buckets[item["weak_band"]].append(item)
            for b in (0, 1, 2):
                # 先按时间格分亚组再轮转交错，打破时间格与观测档位的绑定
                by_tcell: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
                for item in buckets[b]:
                    by_tcell[item["t1_bin"] * 2 + item["delta_bin"]].append(item)
                tcell_order = [(t + epoch + b) % 4 for t in range(4)]
                interleaved: List[Dict[str, Any]] = []
                for tc in tcell_order:
                    sub = by_tcell[tc]
                    if sub:
                        perm = rng_obs.permutation(len(sub))
                        by_tcell[tc] = [sub[int(i)] for i in perm]
                while any(by_tcell[tc] for tc in tcell_order):
                    for tc in tcell_order:
                        if by_tcell[tc]:
                            interleaved.append(by_tcell[tc].pop())
                buckets[b] = interleaved

            # 1) 2 个 Clean 落在 2 个不同弱包频带，随 epoch 轮换轮空频带
            c_band0 = (epoch + r_bin + int(weak_first)) % 3
            c_band1 = (c_band0 + 1) % 3
            for cb in (c_band0, c_band1):
                item = buckets[cb].pop(0)
                item["is_clean"] = True
                item["target_snr_db"] = None
                item["snr_category"] = "clean"

            # 2) 3 个高 SNR（20, 25, 30）各 1 条，分别落在 3 个不同弱包频带并跨轮旋转
            for j, snr in enumerate(HIGH_SNRS):
                hb = (epoch + r_bin + int(weak_first) + j) % 3
                item = buckets[hb].pop(0)
                item["is_clean"] = False
                item["target_snr_db"] = snr
                item["snr_category"] = "high_snr"

            # 3) 剩余 15 条按弱包频带轮转取出，配旋转展开后的 15 个常规档
            rem_counts = list(reg_counts_wf_true if weak_first else reg_counts_wf_false)
            reg_seq: List[int] = []
            c_idx = (epoch + r_bin + int(weak_first)) % 6
            while sum(rem_counts) > 0:
                if rem_counts[c_idx] > 0:
                    reg_seq.append(REGULAR_SNRS[c_idx])
                    rem_counts[c_idx] -= 1
                c_idx = (c_idx + 1) % 6

            rem_items: List[Dict[str, Any]] = []
            b_start = (epoch + r_bin + int(weak_first)) % 3
            b_cycle = [(b_start + i) % 3 for i in range(3)]
            while any(buckets[b] for b in b_cycle):
                for b in b_cycle:
                    if buckets[b]:
                        rem_items.append(buckets[b].pop(0))

            if len(rem_items) != 15 or len(reg_seq) != 15:
                raise DynamicScheduleError("重组双包常规档分配数量异常。")
            for item, snr in zip(rem_items, reg_seq):
                item["is_clean"] = False
                item["target_snr_db"] = snr
                item["snr_category"] = "regular"

    for idx, item in enumerate(recomb_items):
        item["slot_index"] = 120 + idx

    curr_pairs = {
        tuple(sorted((p["early_family_id"], p["late_family_id"]))) for p in pairs
    }
    repeat_with_prev = len(curr_pairs & prev_set) if prev_set else 0

    max_e_loss = max(
        max(p["early_energy_loss"], p["late_energy_loss"]) for p in pairs
    )
    max_s_loss = max(
        max(p["early_support_loss"], p["late_support_loss"]) for p in pairs
    )
    recomb_stats = {
        "total_attempts": int(sum(cell_attempts)),
        "total_rejections": int(sum(cell_rejections)),
        "swap_count": int(swap_count),
        "cell_attempts": cell_attempts,
        "cell_rejections": cell_rejections,
        "rejection_reasons": dict(sorted(reason_counts.items())),
        "max_energy_loss": float(max_e_loss),
        "max_support_loss": float(max_s_loss),
        "repeat_pairs_with_prev_epoch": int(repeat_with_prev),
        "repeat_pair_rate_with_prev_epoch": float(repeat_with_prev / 60.0)
        if prev_set
        else 0.0,
    }
    return recomb_items, recomb_stats, curr_pairs


def _init_bundle_noise_state(package: VerifiedTrainPackage) -> Dict[str, Any]:
    return {
        "next_epoch": 0,
        "remaining": {bid: [] for bid in package.bundle_ids},
        "refill_id": {bid: 0 for bid in package.bundle_ids},
    }


def _step_bundle_noise_state(
    package: VerifiedTrainPackage,
    state: Dict[str, Any],
    epoch: int,
    data_seed: int,
) -> Dict[str, List[str]]:
    """按单轮推进 14 束噪声队列；要求 state['next_epoch'] == epoch。"""
    if state["next_epoch"] != epoch:
        raise DynamicScheduleError(
            f"噪声束状态轮次失步：期望 {state['next_epoch']}，收到 {epoch}"
        )
    bundle_ids = package.bundle_ids
    n_bundles = len(bundle_ids)
    rot = (epoch * 6) % n_bundles
    heavy_indices = {(rot + i) % n_bundles for i in range(6)}

    result: Dict[str, List[str]] = {}
    for b_idx, bid in enumerate(bundle_ids):
        members = list(package.families_by_bundle[bid])
        remaining: List[str] = state["remaining"][bid]
        refill_id: int = state["refill_id"][bid]
        need = 16 if b_idx in heavy_indices else 15

        picked: List[str] = []
        take_first = min(need, len(remaining))
        if take_first > 0:
            picked.extend(remaining[:take_first])
            remaining = remaining[take_first:]

        if len(picked) < need:
            still_need = need - len(picked)
            picked_set = set(picked)
            rng_b = make_rng(
                data_seed, refill_id, b_idx, _OP_NOISE_WITHIN_BUNDLE, 0
            )
            refill_id += 1
            available = [m for m in members if m not in picked_set]
            avail_perm = [available[int(i)] for i in rng_b.permutation(len(available))]
            picked.extend(avail_perm[:still_need])

            tail_from_skipped = [m for m in members if m in picked_set]
            if tail_from_skipped:
                rng_t = make_rng(
                    data_seed, refill_id, b_idx, _OP_NOISE_WITHIN_BUNDLE, 1
                )
                tail_from_skipped = [
                    tail_from_skipped[int(i)]
                    for i in rng_t.permutation(len(tail_from_skipped))
                ]
            remaining = avail_perm[still_need:] + tail_from_skipped

        state["remaining"][bid] = remaining
        state["refill_id"][bid] = refill_id
        result[bid] = picked

    state["next_epoch"] = epoch + 1
    return result


def _draw_bundle_noises_for_epoch(
    package: VerifiedTrainPackage,
    epoch: int,
    data_seed: int,
    noise_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[str]]:
    """为 14 个噪声束分配 216 份 n0（6 束各 16、8 束各 15），束内无放回且跨轮优先轮换未用 n0。"""
    if noise_state is not None:
        return _step_bundle_noise_state(package, noise_state, epoch, data_seed)
    local_state = _init_bundle_noise_state(package)
    drawn: Dict[str, List[str]] = {}
    for e in range(epoch + 1):
        drawn = _step_bundle_noise_state(package, local_state, e, data_seed)
    return drawn


def _assign_background_noise(
    package: VerifiedTrainPackage,
    slots: List[Dict[str, Any]],
    epoch: int,
    data_seed: int,
    noise_state: Optional[Dict[str, Any]] = None,
) -> None:
    """将 14 束抽取的 216 份 n0 按 SNR 档位轮换分配给 216 个含噪槽位。"""
    bundle_draws = _draw_bundle_noises_for_epoch(
        package, epoch, data_seed, noise_state=noise_state
    )
    rng_order = make_rng(data_seed, epoch, 0, _OP_NOISE_BUNDLE_ORDER, 0)
    rng_slot = make_rng(data_seed, epoch, 0, _OP_NOISE_SLOT_SHUFFLE, 0)

    # 生成 14 束轮转排列（按 round-robin 展平为 216 条，任意连续 14 条覆盖全部 14 束）
    base_bundles = list(package.bundle_ids)
    perm_b = [base_bundles[int(i)] for i in rng_order.permutation(len(base_bundles))]
    # 按 epoch 做循环旋转，确保每轮各档位对应束号持续轮换
    shift_b = epoch % len(perm_b)
    bundle_cycle = perm_b[shift_b:] + perm_b[:shift_b]

    noise_queue: List[Tuple[str, str]] = []
    # 最多每束 16 份
    for round_i in range(16):
        for bid in bundle_cycle:
            if round_i < len(bundle_draws[bid]):
                noise_queue.append((bid, bundle_draws[bid][round_i]))

    if len(noise_queue) != NOISY_SLOTS_PER_EPOCH:
        raise DynamicScheduleError(
            f"背景噪声池数量异常：期望 {NOISY_SLOTS_PER_EPOCH}，实际 {len(noise_queue)}"
        )

    noisy_slots = [s for s in slots if not s["is_clean"]]
    clean_slots = [s for s in slots if s["is_clean"]]
    if len(noisy_slots) != NOISY_SLOTS_PER_EPOCH or len(clean_slots) != CLEAN_SLOTS_PER_EPOCH:
        raise DynamicScheduleError(
            f"含噪/Clean 槽位数异常：noisy={len(noisy_slots)}, clean={len(clean_slots)}"
        )

    for cs in clean_slots:
        cs["noise_family_id"] = None
        cs["noise_bundle_id"] = None

    # 按 SNR 档位分组，档内优先让重组时间格均匀交错，再依次轮转分配 14 束
    all_noisy_snrs = REGULAR_SNRS + HIGH_SNRS
    ordered_noisy_slots: List[Dict[str, Any]] = []
    for snr in all_noisy_snrs:
        snr_group = [s for s in noisy_slots if s["target_snr_db"] == snr]
        recomb_g = [s for s in snr_group if s["source_kind"] == "recombined_double"]
        orig_g = [s for s in snr_group if s["source_kind"] != "recombined_double"]

        # 将重组按 4 个时间格交错排列，防止噪声束与时间格绑定
        by_tc: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for s in recomb_g:
            by_tc[s["t1_bin"] * 2 + s["delta_bin"]].append(s)
        for tc in range(4):
            if by_tc[tc]:
                p = rng_slot.permutation(len(by_tc[tc]))
                by_tc[tc] = [by_tc[tc][int(i)] for i in p]
        tc_order = [(t + epoch) % 4 for t in range(4)]
        interleaved_recomb: List[Dict[str, Any]] = []
        while any(by_tc[tc] for tc in tc_order):
            for tc in tc_order:
                if by_tc[tc]:
                    interleaved_recomb.append(by_tc[tc].pop())

        if orig_g:
            p_orig = rng_slot.permutation(len(orig_g))
            orig_g = [orig_g[int(i)] for i in p_orig]

        # 交替穿插重组与原样本
        ir = io = 0
        merged: List[Dict[str, Any]] = []
        while ir < len(interleaved_recomb) or io < len(orig_g):
            if ir < len(interleaved_recomb):
                merged.append(interleaved_recomb[ir])
                ir += 1
            if io < len(orig_g):
                merged.append(orig_g[io])
                io += 1
        ordered_noisy_slots.extend(merged)

    for slot, (bid, n_fid) in zip(ordered_noisy_slots, noise_queue):
        slot["noise_bundle_id"] = bid
        slot["noise_family_id"] = n_fid


def _build_epoch_plan_C_impl(
    package: VerifiedTrainPackage,
    epoch: int,
    data_seed: int = DEFAULT_DATA_SEED,
    prev_pairs: Optional[Set[Tuple[str, str]]] = None,
    noise_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not _is_strict_int(epoch) or epoch < 0:
        raise ValueError(f"epoch 必须为非负整数，实际为 {epoch!r}")
    if not _is_strict_int(data_seed) or not (0 <= data_seed < (1 << 63)):
        raise ValueError(f"data_seed 非法：{data_seed!r}")

    orig_single_slots = _build_orig_single_slots(package, epoch, data_seed)
    orig_double_slots = _build_orig_double_slots(package, epoch, data_seed)
    recomb_slots, recomb_stats, _ = _build_recombined_slots(
        package, epoch, data_seed, prev_pairs=prev_pairs
    )

    slots = orig_single_slots + orig_double_slots + recomb_slots
    _assign_background_noise(
        package, slots, epoch, data_seed, noise_state=noise_state
    )

    plan_body = {
        "schema_version": DYNAMIC_SCHEMA_VERSION,
        "mode": "C",
        "data_seed": int(data_seed),
        "epoch": int(epoch),
        "slots": slots,
        "recomb_stats": recomb_stats,
    }
    plan_sha256 = _sha256_canonical_json(plan_body)
    plan_body["plan_sha256"] = plan_sha256
    return plan_body


def build_epoch_plan_C(
    package: VerifiedTrainPackage,
    epoch: int,
    data_seed: int = DEFAULT_DATA_SEED,
    prev_pairs: Optional[Set[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """生成方案 C 单轮（240 槽位）完整计划并计算规范 plan_sha256。"""
    return _build_epoch_plan_C_impl(
        package=package,
        epoch=epoch,
        data_seed=data_seed,
        prev_pairs=prev_pairs,
        noise_state=None,
    )


def audit_schedule_C(
    plans: Sequence[Dict[str, Any]],
    package: VerifiedTrainPackage,
) -> Dict[str, Any]:
    """对方案 C 排表执行逐轮硬配额、两轮互补、9 轮频带覆盖与 20 轮交叉表审计。"""
    if not plans:
        raise DynamicScheduleError("plans 不能为空。")

    all_single_set = set(package.single_ids)
    all_double_set = set(package.double_ids)
    train_bundle_set = set(package.bundle_ids)

    total_cell_attempts = [0] * 12
    total_cell_rejections = [0] * 12
    total_reason_counts: Counter = Counter()
    total_swaps = 0
    global_max_energy_loss = 0.0
    global_max_support_loss = 0.0

    adj_repeat_rates: List[float] = []
    pair_global_counts: Counter = Counter()
    prev_pair_set: Optional[Set[Tuple[str, str]]] = None

    # 用于两轮互补检查
    even_orig_singles: Optional[Set[str]] = None
    even_orig_doubles: Optional[Set[str]] = None
    even_early_set: Optional[Set[str]] = None
    even_late_set: Optional[Set[str]] = None

    for idx, plan in enumerate(plans):
        epoch = int(plan["epoch"])
        if epoch != idx:
            raise DynamicScheduleError(f"plans 轮次不连续：位置 {idx} 的 epoch={epoch}")
        slots = plan["slots"]
        if len(slots) != EXPECTED_TRAIN_COUNT:
            raise DynamicScheduleError(f"epoch {epoch} 槽位数应为 240，实际为 {len(slots)}")

        for s_i, s in enumerate(slots):
            if s["slot_index"] != s_i:
                raise DynamicScheduleError(
                    f"epoch {epoch} 槽位号错位：位置 {s_i} 的 slot_index={s['slot_index']}"
                )

        orig_singles = slots[0:60]
        orig_doubles = slots[60:120]
        recombs = slots[120:240]

        if not all(s["source_kind"] == "orig_single" for s in orig_singles):
            raise DynamicScheduleError(f"epoch {epoch} 槽位 0..59 存在非 orig_single。")
        if not all(s["source_kind"] == "orig_double" for s in orig_doubles):
            raise DynamicScheduleError(f"epoch {epoch} 槽位 60..119 存在非 orig_double。")
        if not all(s["source_kind"] == "recombined_double" for s in recombs):
            raise DynamicScheduleError(f"epoch {epoch} 槽位 120..239 存在非 recombined_double。")

        # 原单三频带各 20 且互异
        os_fids = [s["signal_family_id"] for s in orig_singles]
        if len(set(os_fids)) != 60 or not set(os_fids).issubset(all_single_set):
            raise DynamicScheduleError(f"epoch {epoch} 原单来源重复或非法。")
        os_band_cnt = Counter(package.single_summaries[f].frequency_band for f in os_fids)
        if any(os_band_cnt[b] != 20 for b in (0, 1, 2)):
            raise DynamicScheduleError(f"epoch {epoch} 原单频带配额错误：{dict(os_band_cnt)}")

        # 原双 60 条互异
        od_fids = [s["signal_family_id"] for s in orig_doubles]
        if len(set(od_fids)) != 60 or not set(od_fids).issubset(all_double_set):
            raise DynamicScheduleError(f"epoch {epoch} 原双来源重复或非法。")

        # 观测档位总配额与分来源配额
        def _check_obs_counts(
            group: Sequence[Dict[str, Any]],
            exp_reg: Sequence[int],
            exp_high: int,
            exp_clean: int,
            label: str,
        ) -> None:
            clean_c = sum(1 for s in group if s["is_clean"])
            if clean_c != exp_clean:
                raise DynamicScheduleError(
                    f"epoch {epoch} {label} Clean 数错误：期望 {exp_clean}，实际 {clean_c}"
                )
            snr_c = Counter(s["target_snr_db"] for s in group if not s["is_clean"])
            for snr, exp_n in zip(REGULAR_SNRS, exp_reg):
                if snr_c[snr] != exp_n:
                    raise DynamicScheduleError(
                        f"epoch {epoch} {label} 常规 {snr} dB 数错误：期望 {exp_n}，实际 {snr_c[snr]}"
                    )
            for snr in HIGH_SNRS:
                if snr_c[snr] != exp_high:
                    raise DynamicScheduleError(
                        f"epoch {epoch} {label} 高 SNR {snr} dB 数错误：期望 {exp_high}，实际 {snr_c[snr]}"
                    )

        exp_os_reg = _rotated_regular_counts(epoch, is_double=False)
        exp_od_reg = _rotated_regular_counts(epoch, is_double=True)
        _check_obs_counts(orig_singles, exp_os_reg, 3, 6, "orig_single")
        _check_obs_counts(orig_doubles, exp_od_reg, 3, 6, "orig_double")
        _check_obs_counts(recombs, (15, 15, 15, 15, 15, 15), 6, 12, "recombined_double")
        _check_obs_counts(slots, (30, 30, 30, 30, 30, 30), 12, 24, "all_slots")

        # 重组 60 对结构与配额检查
        early_used: List[str] = []
        late_used: List[str] = []
        cell_pair_cnt: Counter = Counter()
        band_pair_cnt: Counter = Counter()
        epoch_pair_set: Set[Tuple[str, str]] = set()

        for p_i in range(60):
            s_a = recombs[2 * p_i]
            s_b = recombs[2 * p_i + 1]
            shared_keys = (
                "pair_idx",
                "cell_k",
                "r_bin",
                "t1_bin",
                "delta_bin",
                "early_family_id",
                "late_family_id",
                "early_band",
                "late_band",
                "t1_sec",
                "delta_sec",
                "t2_sec",
                "early_shift",
                "late_shift",
                "target_weak_ratio",
            )
            for k in shared_keys:
                if s_a[k] != s_b[k]:
                    raise DynamicScheduleError(
                        f"epoch {epoch} 重组对 {p_i} 两条样本字段 {k} 不一致。"
                    )
            if {s_a["weak_first"], s_b["weak_first"]} != {True, False}:
                raise DynamicScheduleError(
                    f"epoch {epoch} 重组对 {p_i} 未包含一弱先一弱后。"
                )
            efid = s_a["early_family_id"]
            lfid = s_a["late_family_id"]
            if efid == lfid:
                raise DynamicScheduleError(f"epoch {epoch} 重组对 {p_i} 早晚同源：{efid}")
            early_used.append(efid)
            late_used.append(lfid)
            cell_pair_cnt[s_a["cell_k"]] += 1
            band_pair_cnt[(s_a["early_band"], s_a["late_band"])] += 1
            unordered = tuple(sorted((efid, lfid)))
            epoch_pair_set.add(unordered)
            pair_global_counts[unordered] += 1

            for eloss in (s_a["early_energy_loss"], s_a["late_energy_loss"]):
                if eloss > MAX_ENERGY_LOSS:
                    raise DynamicScheduleError(
                        f"epoch {epoch} 重组对 {p_i} 能量损失超限：{eloss}"
                    )
                global_max_energy_loss = max(global_max_energy_loss, float(eloss))
            for sloss in (s_a["early_support_loss"], s_a["late_support_loss"]):
                if sloss > MAX_SUPPORT_LOSS:
                    raise DynamicScheduleError(
                        f"epoch {epoch} 重组对 {p_i} 支持点损失超限：{sloss}"
                    )
                global_max_support_loss = max(global_max_support_loss, float(sloss))

        if len(set(early_used)) != 60 or len(set(late_used)) != 60:
            raise DynamicScheduleError(f"epoch {epoch} 重组早/晚单包存在重复。")
        if set(early_used) & set(late_used):
            raise DynamicScheduleError(f"epoch {epoch} 重组早/晚单包池未互斥。")
        if (set(early_used) | set(late_used)) != all_single_set:
            raise DynamicScheduleError(f"epoch {epoch} 重组未恰好覆盖全部 120 单包。")
        if any(cell_pair_cnt[k] != 5 for k in range(12)):
            raise DynamicScheduleError(
                f"epoch {epoch} 重组 12 格每格应为 5 对，实际：{dict(cell_pair_cnt)}"
            )
        for eb in (0, 1, 2):
            for lb in (0, 1, 2):
                if band_pair_cnt[(eb, lb)] not in (6, 7):
                    raise DynamicScheduleError(
                        f"epoch {epoch} 有序频带对 ({eb},{lb}) 应为 6 或 7 对，实际 {band_pair_cnt[(eb, lb)]}"
                    )
        for b in (0, 1, 2):
            if sum(band_pair_cnt[(b, lb)] for lb in (0, 1, 2)) != 20:
                raise DynamicScheduleError(f"epoch {epoch} 早包频带 {b} 合计不为 20。")
            if sum(band_pair_cnt[(eb, b)] for eb in (0, 1, 2)) != 20:
                raise DynamicScheduleError(f"epoch {epoch} 晚包频带 {b} 合计不为 20。")

        # 每个 (r_bin, weak_first) 20 条内：15 常规(各2/3，同r两顺序互补为5) + 3 高(各1) + 2 Clean
        for r_bin in range(3):
            snr_sum_r: Counter = Counter()
            for wf in (True, False):
                sub = [s for s in recombs if s["r_bin"] == r_bin and s["weak_first"] == wf]
                if len(sub) != 20:
                    raise DynamicScheduleError(f"epoch {epoch} r_bin={r_bin}, wf={wf} 数量不为 20。")
                c_cnt = sum(1 for s in sub if s["is_clean"])
                if c_cnt != 2:
                    raise DynamicScheduleError(f"epoch {epoch} r_bin={r_bin}, wf={wf} Clean 不为 2。")
                sc = Counter(s["target_snr_db"] for s in sub if not s["is_clean"])
                for snr in HIGH_SNRS:
                    if sc[snr] != 1:
                        raise DynamicScheduleError(
                            f"epoch {epoch} r_bin={r_bin}, wf={wf} 高 SNR {snr} 不为 1。"
                        )
                for snr in REGULAR_SNRS:
                    if sc[snr] not in (2, 3):
                        raise DynamicScheduleError(
                            f"epoch {epoch} r_bin={r_bin}, wf={wf} 常规 {snr} 不在 {{2,3}}。"
                        )
                    snr_sum_r[snr] += sc[snr]
            for snr in REGULAR_SNRS:
                if snr_sum_r[snr] != 5:
                    raise DynamicScheduleError(
                        f"epoch {epoch} r_bin={r_bin} 两顺序合并常规 {snr} 不为 5。"
                    )

        # 背景 n0 与 14 束硬配额检查
        noisy_nfids: List[str] = []
        bundle_cnt: Counter = Counter()
        for s in slots:
            if s["is_clean"]:
                if (
                    s["target_snr_db"] is not None
                    or s["noise_family_id"] is not None
                    or s["noise_bundle_id"] is not None
                ):
                    raise DynamicScheduleError(f"epoch {epoch} Clean 槽位存在非空噪声或 SNR。")
            else:
                nfid = s["noise_family_id"]
                nbid = s["noise_bundle_id"]
                if nfid is None or nbid is None or nbid not in train_bundle_set:
                    raise DynamicScheduleError(f"epoch {epoch} 含噪槽位噪声来源非法。")
                if str(package.train_families[nfid]["noise_bundle_id"]) != nbid:
                    raise DynamicScheduleError(
                        f"epoch {epoch} 噪声家族 {nfid} 不属于记录束 {nbid}。"
                    )
                noisy_nfids.append(nfid)
                bundle_cnt[nbid] += 1

        if len(noisy_nfids) != NOISY_SLOTS_PER_EPOCH or len(set(noisy_nfids)) != NOISY_SLOTS_PER_EPOCH:
            raise DynamicScheduleError(f"epoch {epoch} 216 个含噪槽位存在重复 n0 来源。")
        cnt_hist = Counter(bundle_cnt.values())
        if len(bundle_cnt) != EXPECTED_TRAIN_BUNDLES or cnt_hist != {16: 6, 15: 8}:
            raise DynamicScheduleError(
                f"epoch {epoch} 14 束配额应为 6 束×16 + 8 束×15，实际：{dict(cnt_hist)}"
            )

        # 每两轮互补覆盖检查
        if epoch % 2 == 0:
            even_orig_singles = set(os_fids)
            even_orig_doubles = set(od_fids)
            even_early_set = set(early_used)
            even_late_set = set(late_used)
        else:
            if even_orig_singles is not None:
                if (even_orig_singles | set(os_fids)) != all_single_set:
                    raise DynamicScheduleError(
                        f"epoch {epoch-1}/{epoch} 原单未互补覆盖全部 120 单包。"
                    )
                if (even_orig_doubles | set(od_fids)) != all_double_set:
                    raise DynamicScheduleError(
                        f"epoch {epoch-1}/{epoch} 原双未互补覆盖全部 120 原双。"
                    )
                if even_early_set != set(late_used) or even_late_set != set(early_used):
                    raise DynamicScheduleError(
                        f"epoch {epoch-1}/{epoch} 重组早/晚角色未严格轮换。"
                    )

        # 统计相邻轮重复配对与拒绝情况
        if prev_pair_set is not None:
            adj_repeat_rates.append(len(epoch_pair_set & prev_pair_set) / 60.0)
        prev_pair_set = epoch_pair_set

        rstats = plan["recomb_stats"]
        for c in range(12):
            total_cell_attempts[c] += int(rstats["cell_attempts"][c])
            total_cell_rejections[c] += int(rstats["cell_rejections"][c])
        total_swaps += int(rstats["swap_count"])
        for reason, cnt in rstats["rejection_reasons"].items():
            total_reason_counts[reason] += int(cnt)

    # 每 9 轮完整窗口检查：12 个时间×比例格每格见到 9 种有序频带对各恰 5 对
    num_epochs = len(plans)
    complete_9_windows = num_epochs // 9
    for w in range(complete_9_windows):
        start_e = w * 9
        cell_band_9: List[Counter] = [Counter() for _ in range(12)]
        for e in range(start_e, start_e + 9):
            recombs = plans[e]["slots"][120:240]
            for p_i in range(60):
                s_a = recombs[2 * p_i]
                cell_band_9[s_a["cell_k"]][(s_a["early_band"], s_a["late_band"])] += 1
        for k in range(12):
            for eb in (0, 1, 2):
                for lb in (0, 1, 2):
                    if cell_band_9[k][(eb, lb)] != 5:
                        raise DynamicScheduleError(
                            f"9 轮窗口 [{start_e}, {start_e + 9}) 格 k={k} "
                            f"频带对 ({eb},{lb}) 计数应为 5，实际为 {cell_band_9[k][(eb, lb)]}"
                        )

    # 每 20 轮交叉表汇总（完整 20 轮窗口硬断言表 1 无空格）
    window_20_reports: List[Dict[str, Any]] = []
    n_20_blocks = math.ceil(num_epochs / 20)
    for b_idx in range(n_20_blocks):
        start_e = b_idx * 20
        end_e = min(num_epochs, start_e + 20)
        is_full_20 = (end_e - start_e) == 20

        # 表 1: weak_first(2) × weak_band(3) × r_bin(3) × snr_category(3) = 54 格
        t1_cat: Dict[str, int] = {}
        for wf in (True, False):
            for wb in (0, 1, 2):
                for rb in (0, 1, 2):
                    for cat in ("regular", "high_snr", "clean"):
                        t1_cat[f"wf{int(wf)}_wb{wb}_r{rb}_{cat}"] = 0

        # 表 2: t1_bin(2) × delta_bin(2) × noise_bundle_id(14) = 56 格（仅含噪重组）
        t2_bundle: Dict[str, int] = {}
        for t1b in (0, 1):
            for db in (0, 1):
                for bid in package.bundle_ids:
                    t2_bundle[f"t1_{t1b}_d{db}_{bid}"] = 0

        for e in range(start_e, end_e):
            for s in plans[e]["slots"][120:240]:
                key1 = f"wf{int(s['weak_first'])}_wb{s['weak_band']}_r{s['r_bin']}_{s['snr_category']}"
                t1_cat[key1] += 1
                if not s["is_clean"]:
                    key2 = f"t1_{s['t1_bin']}_d{s['delta_bin']}_{s['noise_bundle_id']}"
                    t2_bundle[key2] += 1

        empty_t1 = [k for k, v in t1_cat.items() if v == 0]
        empty_t2 = [k for k, v in t2_bundle.items() if v == 0]
        if is_full_20 and empty_t1:
            raise DynamicScheduleError(
                f"20 轮窗口 [{start_e}, {end_e}) 交叉表 (强弱顺序×弱包频带×比例×SNR类别) 出现空格：{empty_t1[:10]}"
            )

        window_20_reports.append(
            {
                "epoch_start": start_e,
                "epoch_end_exclusive": end_e,
                "is_complete_20_window": is_full_20,
                "order_band_ratio_snrcat_min": min(t1_cat.values()),
                "order_band_ratio_snrcat_max": max(t1_cat.values()),
                "order_band_ratio_snrcat_empty_cells": empty_t1,
                "order_band_ratio_snrcat_table": t1_cat,
                "timing_bundle_min": min(t2_bundle.values()),
                "timing_bundle_max": max(t2_bundle.values()),
                "timing_bundle_empty_cells": empty_t2,
                "timing_bundle_table": t2_bundle,
            }
        )

    cell_rejection_rates = {
        str(c): (
            total_cell_rejections[c] / total_cell_attempts[c]
            if total_cell_attempts[c] > 0
            else 0.0
        )
        for c in range(12)
    }

    return {
        "num_epochs": num_epochs,
        "complete_9_epoch_windows_verified": complete_9_windows,
        "trailing_epochs_after_9_windows": num_epochs % 9,
        "total_recomb_attempts": int(sum(total_cell_attempts)),
        "total_recomb_rejections": int(sum(total_cell_rejections)),
        "overall_rejection_rate": (
            sum(total_cell_rejections) / sum(total_cell_attempts)
            if sum(total_cell_attempts) > 0
            else 0.0
        ),
        "total_swap_count": int(total_swaps),
        "cell_rejection_rates": cell_rejection_rates,
        "rejection_reasons": dict(sorted(total_reason_counts.items())),
        "max_energy_loss": float(global_max_energy_loss),
        "max_support_loss": float(global_max_support_loss),
        "adjacent_epoch_repeat_pair_rate_mean": (
            float(sum(adj_repeat_rates) / len(adj_repeat_rates))
            if adj_repeat_rates
            else 0.0
        ),
        "adjacent_epoch_repeat_pair_rate_max": (
            float(max(adj_repeat_rates)) if adj_repeat_rates else 0.0
        ),
        "unique_recomb_pairs_seen": len(pair_global_counts),
        "max_pair_repeat_across_schedule": max(pair_global_counts.values())
        if pair_global_counts
        else 0,
        "window_20_crosstabs": window_20_reports,
    }


def build_schedule_C(
    package: VerifiedTrainPackage,
    num_epochs: int,
    data_seed: int = DEFAULT_DATA_SEED,
) -> Dict[str, Any]:
    """生成并审计方案 C 全周期排表。"""
    if not _is_strict_int(num_epochs) or num_epochs < 1:
        raise ValueError(f"num_epochs 必须为正整数，实际为 {num_epochs!r}")
    if not _is_strict_int(data_seed) or not (0 <= data_seed < (1 << 63)):
        raise ValueError(f"data_seed 非法：{data_seed!r}")

    plans: List[Dict[str, Any]] = []
    prev_pairs: Optional[Set[Tuple[str, str]]] = None
    noise_state = _init_bundle_noise_state(package)
    for epoch in range(num_epochs):
        plan = _build_epoch_plan_C_impl(
            package=package,
            epoch=epoch,
            data_seed=data_seed,
            prev_pairs=prev_pairs,
            noise_state=noise_state,
        )
        plans.append(plan)
        recombs = plan["slots"][120:240]
        prev_pairs = {
            tuple(sorted((recombs[2 * i]["early_family_id"], recombs[2 * i]["late_family_id"])))
            for i in range(60)
        }

    audit_result = audit_schedule_C(plans, package)
    epoch_plan_hashes = [p["plan_sha256"] for p in plans]
    schedule_sha256 = _sha256_canonical_json(
        {
            "schema_version": DYNAMIC_SCHEMA_VERSION,
            "mode": "C",
            "data_seed": int(data_seed),
            "num_epochs": int(num_epochs),
            "epoch_plan_hashes": epoch_plan_hashes,
        }
    )

    return {
        "schema_version": DYNAMIC_SCHEMA_VERSION,
        "mode": "C",
        "data_seed": int(data_seed),
        "num_epochs": int(num_epochs),
        "schedule_sha256": schedule_sha256,
        "epoch_plan_hashes": epoch_plan_hashes,
        "plans": plans,
        "audit": audit_result,
    }


# ---------------------------------------------------------------------------
# 槽位合成与诊断（方案第 4 节）
# ---------------------------------------------------------------------------


def synthesize_slot(
    package: VerifiedTrainPackage,
    slot: Dict[str, Any],
    include_diagnostics: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """按方案第 4 节全 float64 构造、共同 q99.5 归一化并在 float32 上独立回算校验。"""
    source_kind = slot.get("source_kind")
    is_clean = bool(slot.get("is_clean"))
    target_snr = slot.get("target_snr_db")

    y_early: Optional[np.ndarray] = None
    y_late: Optional[np.ndarray] = None
    achieved_weak_ratio: Optional[float] = None
    weak_scale: Optional[float] = None

    if source_kind in ("orig_single", "orig_double"):
        fid = str(slot["signal_family_id"])
        y_raw, sup_raw = package.load_signal(fid)
        if not np.isfinite(y_raw).all():
            raise DynamicDataIntegrityError(f"槽位 {slot.get('slot_index')} 信号 {fid} 含非有限值。")
        if not sup_raw.any():
            raise DynamicDataIntegrityError(f"槽位 {slot.get('slot_index')} 信号 {fid} 支持区为空。")
        y_clean = y_raw.astype(np.float64)
        support_mask = sup_raw.astype(np.bool_, copy=True)

    elif source_kind == "recombined_double":
        efid = str(slot["early_family_id"])
        lfid = str(slot["late_family_id"])
        if efid == lfid:
            raise DynamicDataIntegrityError(f"重组槽位早晚同源：{efid}")
        y1_raw, sup1_raw = package.load_signal(efid)
        y2_raw, sup2_raw = package.load_signal(lfid)
        if not np.isfinite(y1_raw).all() or not np.isfinite(y2_raw).all():
            raise DynamicDataIntegrityError("重组槽位原始单包包含非有限值。")

        t1_sec = float(slot["t1_sec"])
        t2_sec = float(slot["t2_sec"])
        d1 = int(slot["early_shift"])
        d2 = int(slot["late_shift"])
        if d1 != int(round(package.fs_hz * (t1_sec - EXPECTED_FIRST_CENTER_SEC))):
            raise DynamicDataIntegrityError("早包位移与 t1_sec 不一致。")
        if d2 != int(round(package.fs_hz * (t2_sec - EXPECTED_FIRST_CENTER_SEC))):
            raise DynamicDataIntegrityError("晚包位移与 t2_sec 不一致。")

        y1_orig = y1_raw.astype(np.float64)
        y2_orig = y2_raw.astype(np.float64)
        y1_s = _shift_wavefield(y1_orig, d1)
        y2_s = _shift_wavefield(y2_orig, d2)
        sup1_s = _shift_support(sup1_raw, d1)
        sup2_s = _shift_support(sup2_raw, d2)

        # 独立复核 2D 平移裁剪限值与支持非空
        e1_orig = float(np.sum(y1_orig * y1_orig))
        e2_orig = float(np.sum(y2_orig * y2_orig))
        e1_loss = 1.0 - float(np.sum(y1_s * y1_s)) / e1_orig
        e2_loss = 1.0 - float(np.sum(y2_s * y2_s)) / e2_orig
        if e1_loss > MAX_ENERGY_LOSS or e2_loss > MAX_ENERGY_LOSS:
            raise DynamicDataIntegrityError(
                f"重组槽位 2D 能量损失复算超限：early={e1_loss:.6f}, late={e2_loss:.6f}"
            )
        if not sup1_s.any() or not sup2_s.any():
            raise DynamicDataIntegrityError("重组槽位移后单分量支持区为空。")
        sup1_loss = 1.0 - int(sup1_s.sum()) / int(sup1_raw.sum())
        sup2_loss = 1.0 - int(sup2_s.sum()) / int(sup2_raw.sum())
        if sup1_loss > MAX_SUPPORT_LOSS or sup2_loss > MAX_SUPPORT_LOSS:
            raise DynamicDataIntegrityError(
                f"重组槽位支持点损失复算超限：early={sup1_loss:.6f}, late={sup2_loss:.6f}"
            )

        # 1. 先定实测强弱（全幅 RMS）
        weak_first = bool(slot["weak_first"])
        r_target = float(slot["target_weak_ratio"])
        if not (math.isfinite(r_target) and r_target > 0.0):
            raise DynamicDataIntegrityError(f"非法 target_weak_ratio：{r_target!r}")

        strong_src = y2_s if weak_first else y1_s
        weak_src = y1_s if weak_first else y2_s
        rms_a = _rms_full(strong_src)
        rms_b = _rms_full(weak_src)
        if not (math.isfinite(rms_a) and rms_a > 0.0 and math.isfinite(rms_b) and rms_b > 0.0):
            raise DynamicDataIntegrityError("重组分量全幅 RMS 非正或非有限。")

        weak_scale = r_target * rms_a / rms_b
        strong_comp = strong_src
        weak_comp = weak_src * weak_scale
        achieved_weak_ratio = _rms_full(weak_comp) / _rms_full(strong_comp)
        if abs(achieved_weak_ratio - r_target) > 1e-5:
            raise DynamicDataIntegrityError(
                f"实测弱强比偏差超限：期望 {r_target:.8f}，实测 {achieved_weak_ratio:.8f}"
            )

        y_clean = strong_comp + weak_comp
        y_early = weak_comp if weak_first else strong_comp
        y_late = strong_comp if weak_first else weak_comp

        # 2. 支持区：两移后支持区逻辑并集 M
        support_mask = np.logical_or(sup1_s, sup2_s)
        if not support_mask.any():
            raise DynamicDataIntegrityError("重组槽位并集支持区 M 为空。")
    else:
        raise DynamicDataIntegrityError(f"未知 source_kind：{source_kind!r}")

    # 3. 按实测 RMS 配噪（或 Clean 恒等）
    noise_scale = 0.0
    bn_scaled: Optional[np.ndarray] = None
    if is_clean:
        if target_snr is not None or slot.get("noise_family_id") is not None:
            raise DynamicDataIntegrityError("Clean 槽位不得携带非空 SNR 或噪声家族。")
        x_obs = y_clean.copy()
    else:
        if target_snr is None or slot.get("noise_family_id") is None:
            raise DynamicDataIntegrityError("含噪槽位缺少 target_snr_db 或 noise_family_id。")
        snr_db = float(target_snr)
        n0_raw = package.load_noise(str(slot["noise_family_id"]))
        if not np.isfinite(n0_raw).all():
            raise DynamicDataIntegrityError(f"背景噪声 {slot['noise_family_id']} 含非有限值。")
        n0_64 = n0_raw.astype(np.float64)
        rms_y_m = _rms_on_mask_1d(y_clean, support_mask)
        rms_n_m = _rms_on_mask_1d(n0_64, support_mask)
        if not (math.isfinite(rms_y_m) and rms_y_m > 0.0):
            raise DynamicDataIntegrityError("信号在支持区 M 上的 RMS 非正或非有限。")
        if not (math.isfinite(rms_n_m) and rms_n_m > 0.0):
            raise DynamicDataIntegrityError("背景噪声在支持区 M 上的 RMS 非正或非有限。")
        noise_scale = rms_y_m / (rms_n_m * (10.0 ** (snr_db / 20.0)))
        if not (math.isfinite(noise_scale) and noise_scale > 0.0):
            raise DynamicDataIntegrityError(f"计算得到的配噪系数 b 非法：{noise_scale!r}")
        bn_scaled = noise_scale * n0_64
        x_obs = y_clean + bn_scaled

    # 4. 共同 q99.5 线性分位数归一化，转 float32
    q995 = float(np.quantile(np.abs(x_obs), 0.995, method="linear"))
    if not (math.isfinite(q995) and q995 > 0.0):
        raise DynamicDataIntegrityError(f"归一化分位数 q99.5 非法：{q995!r}")

    noisy_f32 = (x_obs / q995).astype(np.float32)
    clean_f32 = (y_clean / q995).astype(np.float32)

    # 5. 从最终 float32 张量转回 float64 独立回算校验
    x_back = noisy_f32.astype(np.float64)
    y_back = clean_f32.astype(np.float64)
    if not np.isfinite(x_back).all() or not np.isfinite(y_back).all():
        raise DynamicDataIntegrityError("最终 float32 张量包含 NaN/Inf。")

    q_back = float(np.quantile(np.abs(x_back), 0.995, method="linear"))
    if not (math.isfinite(q_back) and q_back > 0.0) or abs(q_back - 1.0) > 1e-5:
        raise DynamicDataIntegrityError(
            f"最终张量 q99.5 回算偏差超限：q_back={q_back:.8f}"
        )

    y_rms_full_back = _rms_full(y_back)
    y_rms_m_back = _rms_on_mask_1d(y_back, support_mask)
    if not (math.isfinite(y_rms_full_back) and y_rms_full_back > 0.0 and y_rms_m_back > 0.0):
        raise DynamicDataIntegrityError("最终 clean 张量 RMS 非正。")

    snr_back_db: Optional[float] = None
    if is_clean:
        if not np.array_equal(noisy_f32, clean_f32):
            raise DynamicDataIntegrityError("Clean 样本 noisy 与 clean 张量未逐点相等。")
    else:
        diff_back = x_back - y_back
        diff_rms_m_back = _rms_on_mask_1d(diff_back, support_mask)
        if not (math.isfinite(diff_rms_m_back) and diff_rms_m_back > 0.0):
            raise DynamicDataIntegrityError("最终张量残差在支持区 M 上 RMS 非正。")
        snr_back_db = float(20.0 * math.log10(y_rms_m_back / diff_rms_m_back))
        if abs(snr_back_db - float(target_snr)) > 0.01:
            raise DynamicDataIntegrityError(
                f"最终张量 SNR 回算偏差超限：目标 {target_snr} dB，实算 {snr_back_db:.6f} dB"
            )

    info: Dict[str, Any] = {
        "slot_index": int(slot.get("slot_index", -1)),
        "source_kind": source_kind,
        "is_clean": is_clean,
        "target_snr_db": None if is_clean else float(target_snr),
        "noise_scale": float(noise_scale),
        "q995": float(q995),
        "snr_back_db": snr_back_db,
        "q_back": float(q_back),
        "weak_scale": weak_scale,
        "achieved_weak_ratio": achieved_weak_ratio,
        "support_count": int(support_mask.sum()),
    }

    if include_diagnostics:
        diag: Dict[str, Any] = {}
        if is_clean or bn_scaled is None:
            diag["full_snr_db"] = None
            diag["support_snr_db"] = None
        else:
            rms_y_all = _rms_full(y_clean)
            rms_bn_all = _rms_full(bn_scaled)
            diag["full_snr_db"] = float(20.0 * math.log10(rms_y_all / rms_bn_all))
            diag["support_snr_db"] = float(
                20.0
                * math.log10(
                    _rms_on_mask_1d(y_clean, support_mask)
                    / _rms_on_mask_1d(bn_scaled, support_mask)
                )
            )

        if source_kind == "recombined_double":
            assert y_early is not None and y_late is not None
            s1 = package.single_summaries[str(slot["early_family_id"])]
            s2 = package.single_summaries[str(slot["late_family_id"])]
            l1 = _build_est_window_mask(
                package.height,
                package.width,
                package.fs_hz,
                package.ch_offsets,
                float(slot["t1_sec"]),
                s1.slope,
                s1.frequency_hz,
            )
            l2 = _build_est_window_mask(
                package.height,
                package.width,
                package.fs_hz,
                package.ch_offsets,
                float(slot["t2_sec"]),
                s2.slope,
                s2.frequency_hz,
            )

            def _packet_diag(y_comp: np.ndarray, l_mask: np.ndarray) -> Dict[str, Optional[float]]:
                comp_e = float(np.sum(y_comp[l_mask] ** 2))
                other_e = float(np.sum((y_clean - y_comp)[l_mask] ** 2))
                h_ratio = (other_e / comp_e) if comp_e > 0.0 else None
                if is_clean or bn_scaled is None:
                    loc_snr = None
                else:
                    r_sig = _rms_on_mask_2d(y_comp, l_mask)
                    r_noi = _rms_on_mask_2d(bn_scaled, l_mask)
                    loc_snr = (
                        float(20.0 * math.log10(r_sig / r_noi))
                        if (r_sig > 0.0 and r_noi > 0.0)
                        else None
                    )
                return {
                    "local_snr_db": loc_snr,
                    "other_component_energy_ratio": h_ratio,
                }

            early_diag = _packet_diag(y_early, l1)
            late_diag = _packet_diag(y_late, l2)
            weak_first = bool(slot["weak_first"])
            weak_diag = early_diag if weak_first else late_diag
            strong_diag = late_diag if weak_first else early_diag
            diag["early"] = early_diag
            diag["late"] = late_diag
            diag["weak_local_snr_db"] = weak_diag["local_snr_db"]
            diag["weak_other_component_energy_ratio"] = weak_diag["other_component_energy_ratio"]
            diag["strong_local_snr_db"] = strong_diag["local_snr_db"]
            diag["strong_other_component_energy_ratio"] = strong_diag[
                "other_component_energy_ratio"
            ]

        elif source_kind == "orig_single":
            s1 = package.single_summaries[str(slot["signal_family_id"])]
            l1 = _build_est_window_mask(
                package.height,
                package.width,
                package.fs_hz,
                package.ch_offsets,
                s1.center_sec,
                s1.slope,
                s1.frequency_hz,
            )
            if is_clean or bn_scaled is None:
                diag["local_snr_db"] = None
            else:
                r_sig = _rms_on_mask_2d(y_clean, l1)
                r_noi = _rms_on_mask_2d(bn_scaled, l1)
                diag["local_snr_db"] = (
                    float(20.0 * math.log10(r_sig / r_noi))
                    if (r_sig > 0.0 and r_noi > 0.0)
                    else None
                )

        elif source_kind == "orig_double":
            meta = package.train_families[str(slot["signal_family_id"])]
            l1 = _build_est_window_mask(
                package.height,
                package.width,
                package.fs_hz,
                package.ch_offsets,
                float(meta["centers"][0]),
                float(meta["slopes"][0]),
                float(meta["frequencies"][0]),
            )
            l2 = _build_est_window_mask(
                package.height,
                package.width,
                package.fs_hz,
                package.ch_offsets,
                float(meta["centers"][1]),
                float(meta["slopes"][1]),
                float(meta["frequencies"][1]),
            )
            l_union = np.logical_or(l1, l2)
            if is_clean or bn_scaled is None:
                diag["local_snr_db"] = None
                diag["packet_window_total_local_snr_db"] = [None, None]
            else:
                def _total_loc(mask: np.ndarray) -> Optional[float]:
                    r_sig = _rms_on_mask_2d(y_clean, mask)
                    r_noi = _rms_on_mask_2d(bn_scaled, mask)
                    return (
                        float(20.0 * math.log10(r_sig / r_noi))
                        if (r_sig > 0.0 and r_noi > 0.0)
                        else None
                    )

                diag["local_snr_db"] = _total_loc(l_union)
                diag["packet_window_total_local_snr_db"] = [_total_loc(l1), _total_loc(l2)]

        info["diagnostics"] = diag

    return noisy_f32, clean_f32, info


# ---------------------------------------------------------------------------
# PyTorch 训练专用数据集
# ---------------------------------------------------------------------------


class DynamicTrainDataset(Dataset):
    """E006 方案 C 训练专用动态配噪与波包重组数据集。"""

    def __init__(
        self,
        data_dir: str,
        dynamic_cfg: Dict[str, Any],
        total_epochs: int,
        expected_hw: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__()
        self.dynamic_cfg = validate_dynamic_config(dynamic_cfg)
        if not _is_strict_int(total_epochs) or total_epochs < 1:
            raise ValueError(f"total_epochs 必须为正整数，实际为 {total_epochs!r}")

        self.data_dir = str(data_dir)
        self.expected_hw = tuple(expected_hw) if expected_hw is not None else None
        self.split = "train"
        self.total_epochs = int(total_epochs)
        self.current_epoch = 0

        self.package = verify_v2a_train_package(
            data_dir=self.data_dir,
            expected_hw=self.expected_hw,
            verify_sha256=self.dynamic_cfg["verify_sha256"],
        )
        self.schedule = build_schedule_C(
            package=self.package,
            num_epochs=self.total_epochs,
            data_seed=self.dynamic_cfg["data_seed"],
        )
        self._module_sha256 = _sha256_file(__file__)

    def _validate_epoch(self, epoch: int) -> int:
        if not _is_strict_int(epoch) or not (0 <= epoch < self.total_epochs):
            raise ValueError(
                f"epoch={epoch!r} 越界，合法范围为 [0, {self.total_epochs - 1}]。"
            )
        return int(epoch)

    def set_epoch(self, epoch: int) -> str:
        """切换当前训练轮次并返回该轮规范计划哈希 plan_sha256。"""
        e = self._validate_epoch(epoch)
        self.current_epoch = e
        return self.schedule["epoch_plan_hashes"][e]

    def get_epoch_plan(self, epoch: Optional[int] = None) -> Dict[str, Any]:
        e = self.current_epoch if epoch is None else self._validate_epoch(epoch)
        return copy.deepcopy(self.schedule["plans"][e])

    def get_epoch_plan_hash(self, epoch: Optional[int] = None) -> str:
        e = self.current_epoch if epoch is None else self._validate_epoch(epoch)
        return self.schedule["epoch_plan_hashes"][e]

    def get_data_identity(self) -> Dict[str, Any]:
        """返回完整的数据与计划身份，供训练入口及恢复校验绑定。"""
        return {
            "dataset_kind": "dynamic_v2a",
            "data_dir_realpath": os.path.realpath(self.data_dir),
            "package_dir_realpath": os.path.realpath(str(self.package.package_dir)),
            "num_samples": EXPECTED_TRAIN_COUNT,
            "sample_shape": [self.package.height, self.package.width],
            "sample_dtype": "float32",
            "mode": self.dynamic_cfg["mode"],
            "schema_version": self.dynamic_cfg["schema_version"],
            "data_seed": self.dynamic_cfg["data_seed"],
            "verify_sha256": self.dynamic_cfg["verify_sha256"],
            "total_epochs": self.total_epochs,
            "config_json_sha256": self.package.hashes["config_json_sha256"],
            "manifest_csv_sha256": self.package.hashes["manifest_csv_sha256"],
            "family_metadata_sha256": self.package.hashes["family_metadata_sha256"],
            "source_groups_sha256": self.package.hashes["source_groups_sha256"],
            "sha256sums_sha256": self.package.hashes["sha256sums_sha256"],
            "train_npz_manifest_sha256": self.package.hashes["train_npz_manifest_sha256"],
            "schedule_sha256": self.schedule["schedule_sha256"],
            "dynamic_module_sha256": self._module_sha256,
        }

    def export_schedule_audit(self, output_dir: str) -> Dict[str, str]:
        """在 output_dir/dynamic_audit/ 下原子写出核验报告、排表摘要与逐轮计划。"""
        audit_dir = Path(output_dir) / "dynamic_audit"
        audit_dir.mkdir(parents=True, exist_ok=True)

        pkg_path = audit_dir / "package_verification.json"
        summary_path = audit_dir / "schedule_summary.json"
        plans_path = audit_dir / "epoch_plans.jsonl"

        _atomic_write_text(
            pkg_path,
            json.dumps(self.package.verification_report, indent=2, ensure_ascii=False) + "\n",
        )
        schedule_summary = {
            "schema_version": self.schedule["schema_version"],
            "mode": self.schedule["mode"],
            "data_seed": self.schedule["data_seed"],
            "num_epochs": self.schedule["num_epochs"],
            "schedule_sha256": self.schedule["schedule_sha256"],
            "epoch_plan_hashes": self.schedule["epoch_plan_hashes"],
            "data_identity": self.get_data_identity(),
            "audit": self.schedule["audit"],
        }
        _atomic_write_text(
            summary_path,
            json.dumps(schedule_summary, indent=2, ensure_ascii=False) + "\n",
        )

        lines = [
            json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            for plan in self.schedule["plans"]
        ]
        _atomic_write_text(plans_path, "\n".join(lines) + "\n")

        return {
            "package_verification": str(pkg_path.resolve()),
            "schedule_summary": str(summary_path.resolve()),
            "epoch_plans": str(plans_path.resolve()),
        }

    def __len__(self) -> int:
        return EXPECTED_TRAIN_COUNT

    def __getitem__(self, index: int) -> Dict[str, Union[torch.Tensor, int]]:
        if not _is_strict_int(index):
            raise TypeError(f"index 必须为整数，实际为 {type(index).__name__}")
        if index < -EXPECTED_TRAIN_COUNT or index >= EXPECTED_TRAIN_COUNT:
            raise IndexError(
                f"Index {index} out of range for DynamicTrainDataset of size {EXPECTED_TRAIN_COUNT}"
            )
        if index < 0:
            index += EXPECTED_TRAIN_COUNT

        slot = self.schedule["plans"][self.current_epoch]["slots"][index]
        noisy_arr, clean_arr, _ = synthesize_slot(
            self.package, slot, include_diagnostics=False
        )
        noisy_tensor = torch.from_numpy(
            np.ascontiguousarray(noisy_arr, dtype=np.float32)
        ).unsqueeze(0)
        clean_tensor = torch.from_numpy(
            np.ascontiguousarray(clean_arr, dtype=np.float32)
        ).unsqueeze(0)

        if not torch.isfinite(noisy_tensor).all():
            raise DynamicDataIntegrityError(
                f"Non-finite values in noisy tensor at epoch={self.current_epoch}, index={index}"
            )
        if not torch.isfinite(clean_tensor).all():
            raise DynamicDataIntegrityError(
                f"Non-finite values in clean tensor at epoch={self.current_epoch}, index={index}"
            )

        return {
            "noisy": noisy_tensor,
            "clean": clean_tensor,
            "local_index": int(index),
        }
