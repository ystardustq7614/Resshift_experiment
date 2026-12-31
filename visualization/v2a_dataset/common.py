"""Shared read-only loaders, minimal-text style, and alignment QA for v2a dataset figures."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter
import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
DEFAULT_V2A_ROOT = (
    REPO_ROOT.parent
    / "261023_Yuqing_Resshift_expertiment"
    / "DAS-Data"
    / "das_semisynthetic_v2a"
)
V2A_ROOT = Path(os.environ.get("DAS_V2A_DATA_ROOT", str(DEFAULT_V2A_ROOT)))
FIGURES_ROOT = PACKAGE_ROOT / "figures"
QA_ROOT = PACKAGE_ROOT / "qa"

FS_HZ = 400.0
N_CHANNELS = 128
N_SAMPLES = 4096
SNR_LEVELS = (-3, 0, 3, 6, 10, 15)
FREQ_BANDS = {0: (7, 14), 1: (14, 22), 2: (22, 32)}
WEAK_RATIO_BANDS = {0: (0.05, 0.10), 1: (0.20, 0.40), 2: (0.60, 0.90)}

# Okabe-Ito inspired colorblind-safe palette.
BLUE = "#215D88"
ORANGE = "#D55E00"
TEAL = "#009E73"
PURPLE = "#7D3C98"
CRIMSON = "#C0392B"
SLATE = "#2C3E50"
GOLD = "#CC79A7"
GRAY = "#6C7A89"

PREVIEW_SEISMIC_STOPS = ["#00004d", "#0000ff", "#f2f2f2", "#ff0000", "#800000"]
PREVIEW_SEISMIC = LinearSegmentedColormap.from_list("preview_seismic", PREVIEW_SEISMIC_STOPS)

MINIMAL_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "axes.linewidth": 0.55,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 7.0,
    "legend.frameon": False,
}

# Disallowed verbose prefixes inside figure titles/annotations.
_FORBIDDEN_TEXT_TOKENS = (
    "RMS=",
    "SNR=",
    "L2=",
    "q99.5=",
    "norm=",
    "ratio=",
    "scale=",
    "bundle=",
)


def apply_minimal_style() -> None:
    """Apply consistent minimalist publication styling to Matplotlib."""
    plt.rcParams.update(MINIMAL_STYLE)


def load_config(data_root: Path = V2A_ROOT) -> dict[str, Any]:
    return json.loads((Path(data_root) / "config.json").read_text(encoding="utf-8"))


def load_family_metadata(data_root: Path = V2A_ROOT) -> list[dict[str, Any]]:
    return json.loads((Path(data_root) / "family_metadata.json").read_text(encoding="utf-8"))


def load_family_metadata_map(data_root: Path = V2A_ROOT) -> dict[str, dict[str, Any]]:
    return {item["family_id"]: item for item in load_family_metadata(data_root)}


def load_manifest(split: str | None = None, data_root: Path = V2A_ROOT) -> list[dict[str, str]]:
    with (Path(data_root) / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if split is None:
        return rows
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid split: {split}")
    return [row for row in rows if row["split"] == split]


def load_source_groups(data_root: Path = V2A_ROOT) -> dict[str, Any]:
    return json.loads((Path(data_root) / "source_groups.json").read_text(encoding="utf-8"))


def load_family_npz(family_id: str, data_root: Path = V2A_ROOT) -> dict[str, np.ndarray]:
    """Read a family NPZ file safely (read-only copy)."""
    if "/" in family_id or "\\" in family_id:
        raise ValueError(f"Invalid family_id: {family_id}")
    path = Path(data_root) / "families" / f"{family_id}.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.array(archive[key], copy=True) for key in archive.files}


def load_pair_arrays(
    split: str,
    local_index: int,
    *,
    scale: str = "conditional",
    data_root: Path = V2A_ROOT,
) -> dict[str, Any]:
    """Load one (x, y, noise) observation from v2a without mutating source files."""
    rows = load_manifest(split, data_root)
    row = rows[local_index]
    q = float(row["normalization"])
    b = float(row["noise_scale"])
    if scale == "conditional":
        x_arr = np.load(Path(data_root) / "data" / f"{split}_x.npy", mmap_mode="r", allow_pickle=False)
        y_arr = np.load(Path(data_root) / "data" / f"{split}_y.npy", mmap_mode="r", allow_pickle=False)
        x = np.array(x_arr[local_index], dtype=np.float64, copy=True)
        y = np.array(y_arr[local_index], dtype=np.float64, copy=True)
        n = x - y
        scale_to_raw = q
    elif scale == "raw":
        fam = load_family_npz(row["family_id"], data_root)
        y = fam["y"].astype(np.float64, copy=True)
        n = fam["n0"].astype(np.float64, copy=True) * b
        x = y + n
        scale_to_raw = 1.0
    else:
        raise ValueError(f"Unsupported scale: {scale}")
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(n).all()):
        raise ValueError(f"Non-finite values in {split}[{local_index}]")
    return {
        "x": x,
        "y": y,
        "n": n,
        "scale_to_raw": scale_to_raw,
        "noise_scale": b,
        "normalization": q,
        "manifest": row,
    }


def find_manifest_row(
    family_id: str,
    target_snr_db: int | None = None,
    data_root: Path = V2A_ROOT,
) -> dict[str, str]:
    """Locate the manifest row for a family_id (and optional SNR level)."""
    split = family_id.split("_")[0]
    for row in load_manifest(split, data_root):
        if row["family_id"] != family_id:
            continue
        if target_snr_db is None or int(row["target_snr_db"]) == int(target_snr_db):
            return row
    raise KeyError(f"No manifest row for {family_id} snr={target_snr_db}")


def symmetric_limit(*arrays: np.ndarray, percentile: float = 99.5) -> float:
    """Compute finite positive symmetric colorbar bound via pooled percentile."""
    amplitudes = np.concatenate([np.abs(np.asarray(a, dtype=np.float64)).ravel() for a in arrays])
    limit = float(np.percentile(amplitudes, percentile))
    if limit <= 0.0:
        limit = float(amplitudes.max())
    return limit if np.isfinite(limit) and limit > 0.0 else 1.0


def cb_fmt(limit: float) -> FormatStrFormatter:
    return FormatStrFormatter("%.0f") if limit >= 100 else FormatStrFormatter("%.2g")


def panel_label(ax: Any, letter: str) -> None:
    """Place a bold lowercase panel identifier at top-left outside the plot box."""
    ax.annotate(
        letter,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(0, 5),
        textcoords="offset points",
        fontweight="bold",
        fontsize=8.5,
        va="bottom",
        ha="left",
    )


def draw_wavefield(
    ax: Any,
    array: np.ndarray,
    norm: Normalize,
    *,
    fs: float = FS_HZ,
    start_sample: int = 0,
    ch_start: int = 0,
    cmap: Any = PREVIEW_SEISMIC,
) -> Any:
    """Render [channel, time] wavefield with channel on x-axis and time (s) downward on y-axis."""
    n_ch, n_t = array.shape
    stop_sample = start_sample + n_t
    extent = (
        ch_start - 0.5,
        ch_start + n_ch - 0.5,
        (stop_sample - 0.5) / fs,
        (start_sample - 0.5) / fs,
    )
    return ax.imshow(
        array.T,
        cmap=cmap,
        norm=norm,
        origin="upper",
        extent=extent,
        aspect="auto",
        interpolation="nearest",
        interpolation_stage="data",
    )


def leaf_stem(category: str, item_slug: str, figures_root: Path = FIGURES_ROOT) -> Path:
    """One PNG per leaf folder: figures/<category>/<item_slug>/<item_slug>."""
    return Path(figures_root) / category / item_slug / item_slug


def load_alignment_gate():
    """Load strict panel alignment auditor if installed in local skills."""
    candidates = (
        Path.home() / ".gemini/config/plugins/migrated-settings/skills/nature-figure/scripts/audit_panel_alignment.py",
        Path("C:/Users/Zyq/.codex/skills/nature-figure/scripts/audit_panel_alignment.py"),
    )
    for path in candidates:
        if path.exists():
            spec = importlib.util.spec_from_file_location("audit_panel_alignment", path)
            module = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(module)
            return module.require_matplotlib_panel_alignment
    return None


def verify_minimal_text(fig: Any, *, max_title_len: int = 36) -> None:
    """Enforce zero suptitle, short titles, and no inline metric/parameter dumps."""
    if getattr(fig, "_suptitle", None) is not None and fig._suptitle.get_text().strip():
        raise AssertionError(f"Figure must not contain fig.suptitle: {fig._suptitle.get_text()!r}")
    for text_artist in getattr(fig, "texts", []):
        txt = text_artist.get_text().strip()
        if txt:
            raise AssertionError(f"Figure must not contain figure-level text: {txt!r}")
    for ax in fig.axes:
        if str(ax.get_label() or "").startswith("<colorbar"):
            continue
        for title in (ax.get_title(), ax.get_title(loc="left"), ax.get_title(loc="right")):
            t = title.strip()
            if not t:
                continue
            if "\n" in t:
                raise AssertionError(f"Axis title must be single-line and minimal: {t!r}")
            if len(t) > max_title_len:
                raise AssertionError(f"Axis title too long ({len(t)}>{max_title_len}): {t!r}")
            for tok in _FORBIDDEN_TEXT_TOKENS:
                if tok in t:
                    raise AssertionError(f"Axis title contains inline metric/param token {tok!r}: {t!r}")


def save_png_with_gate(
    fig: Any,
    stem_path: Path,
    *,
    qa_dir: Path | None = None,
    require_panel_labels: bool = True,
    strict: bool = True,
    dpi: int = 300,
    max_title_len: int = 36,
    **alignment_kwargs: Any,
) -> dict[str, Any] | None:
    """Validate minimal text and panel alignment, then export PNG-only at 300 dpi."""
    verify_minimal_text(fig, max_title_len=max_title_len)
    stem_path = Path(stem_path)
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    gate = load_alignment_gate()
    report = None
    if gate is not None and qa_dir is not None:
        qa_dir = Path(qa_dir)
        qa_dir.mkdir(parents=True, exist_ok=True)
        report = gate(
            fig,
            json_out=qa_dir / f"{stem_path.name}.alignment.json",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=require_panel_labels,
            strict=strict,
            **alignment_kwargs,
        )
    png_path = stem_path.with_suffix(".png")
    fig.savefig(png_path, dpi=dpi)
    return report


def write_json(path: Path, payload: Mapping[str, Any] | Sequence[Any]) -> None:
    """Atomic JSON write with strict finite-number check."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
