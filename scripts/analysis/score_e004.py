"""E004 verified scoring wrapper for semi-synthetic v2a and real DAS packages."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts.inference.evaluate_das import (
    sha256_file,
    verify_package_manifest_and_arrays,
    verify_sha256sums_entries,
)
from scripts.inference.predict_das import _close_mmap


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _resolve_relative(base_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return (p if p.is_absolute() else base_dir / p).resolve()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def score_synthetic(args: argparse.Namespace) -> None:
    eval_path = Path(args.eval_json).resolve()
    pkg_dir = Path(args.package_dir).resolve()
    out_dir = Path(args.output_dir).resolve()

    if not eval_path.is_file():
        raise FileNotFoundError(f"评估 JSON 不存在：{eval_path}")
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"数据包目录不存在：{pkg_dir}")
    if out_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{out_dir}")
    for parent in (pkg_dir, eval_path.parent):
        if out_dir == parent or out_dir.is_relative_to(parent):
            raise ValueError(f"评分输出目录不能位于包目录或评估目录内部：{out_dir}")

    scorer = pkg_dir / "load_score_synthetic.py"
    metrics_py = pkg_dir / "metrics.py"
    family_meta = pkg_dir / "family_metadata.json"
    sums_csv = pkg_dir / "SHA256SUMS.csv"
    for req_file, label in (
        (scorer, "数据包评分脚本"),
        (metrics_py, "数据包指标模块"),
        (family_meta, "家族元数据"),
        (sums_csv, "数据包 SHA256SUMS.csv"),
    ):
        if not req_file.is_file():
            raise FileNotFoundError(f"缺少{label}：{req_file}")

    eval_data = _load_json(eval_path)
    if eval_data.get("status") != "completed":
        raise ValueError(f"评估状态未完成：{eval_data.get('status')!r}")
    split = eval_data.get("split")
    if split not in ("val", "test"):
        raise ValueError(f"半合成评分仅支持 val/test，当前为 {split!r}")
    if not eval_data.get("checkpoint_sha256"):
        raise ValueError("评估 JSON 缺少 checkpoint_sha256。")

    eval_dir = eval_path.parent
    required_paths = {}
    for name in ("inputs", "targets", "predictions", "absolute_errors"):
        path_key = f"{name}_path"
        hash_key = f"{name}_sha256"
        if path_key not in eval_data or hash_key not in eval_data:
            raise ValueError(f"评估 JSON 缺少 {path_key}/{hash_key}，无法校验完整性。")
        p = _resolve_relative(eval_dir, eval_data[path_key])
        if not p.is_file():
            raise FileNotFoundError(f"缺少评估数组：{p}")
        actual_hash = sha256_file(p)
        if actual_hash != eval_data[hash_key]:
            raise ValueError(
                f"评估数组 {p.name} 哈希与 JSON 记录不一致：{actual_hash} != {eval_data[hash_key]}"
            )
        required_paths[name] = p

    pkg_x_path = pkg_dir / "data" / f"{split}_x.npy"
    pkg_y_path = pkg_dir / "data" / f"{split}_y.npy"
    if not pkg_x_path.is_file() or not pkg_y_path.is_file():
        raise FileNotFoundError(f"数据包缺少 {split} 数组：{pkg_x_path}, {pkg_y_path}")

    pkg_x = np.load(pkg_x_path, mmap_mode="r", allow_pickle=False)
    pkg_y = np.load(pkg_y_path, mmap_mode="r", allow_pickle=False)
    try:
        pkg_check = verify_package_manifest_and_arrays(
            data_dir=pkg_dir / "data",
            split=split,
            x_path=pkg_x_path,
            y_path=pkg_y_path,
            x_arr=pkg_x,
            y_arr=pkg_y,
        )
    finally:
        _close_mmap(pkg_x)
        _close_mmap(pkg_y)

    if pkg_check["inputs_sha256"] != eval_data["inputs_sha256"]:
        raise ValueError("评估保存的 inputs_sha256 与数据包原始输入不一致。")
    if pkg_check["targets_sha256"] != eval_data["targets_sha256"]:
        raise ValueError("评估保存的 targets_sha256 与数据包原始真值不一致。")
    if not pkg_check["manifest_entries"]:
        raise ValueError(f"数据包 manifest.csv 中没有 {split} 条目。")

    manifest_entries = pkg_check["manifest_entries"]
    if eval_data.get("num_samples") != len(manifest_entries):
        raise ValueError(
            f"评估样本数 ({eval_data.get('num_samples')}) 与 manifest ({len(manifest_entries)}) 不一致。"
        )
    if eval_data.get("sample_mapping") is not None:
        expected_map = [{"sample_index": i, **entry} for i, entry in enumerate(manifest_entries)]
        if eval_data["sample_mapping"] != expected_map:
            raise ValueError("评估 JSON 的 sample_mapping 与数据包 manifest.csv 不一致。")

    dep_rels = ["load_score_synthetic.py", "metrics.py", "family_metadata.json"]
    if (pkg_dir / "source_groups.json").is_file():
        dep_rels.append("source_groups.json")
    verify_sha256sums_entries(pkg_dir, dep_rels)

    out_dir.mkdir(parents=True, exist_ok=False)
    pkg_scores_dir = out_dir / "package_scores"
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(scorer),
            "--split",
            split,
            "--predictions",
            str(required_paths["predictions"]),
            "--scale",
            "conditional",
            "--output",
            str(pkg_scores_dir),
        ],
        cwd=str(pkg_dir),
        check=True,
    )

    scores_jsonl = pkg_scores_dir / "scores.jsonl"
    raw_lines = scores_jsonl.read_text(encoding="utf-8").splitlines()
    if len(raw_lines) != len(manifest_entries):
        raise ValueError(f"评分行数 ({len(raw_lines)}) 与 manifest ({len(manifest_entries)}) 不一致。")

    verified_lines = []
    for i, (line, entry) in enumerate(zip(raw_lines, manifest_entries)):
        row = json.loads(line)
        if row.get("pair_id") != entry.get("pair_id") or row.get("family_id") != entry.get("family_id"):
            raise ValueError(f"第 {i} 行评分标识与 manifest 不一致：{row} vs {entry}")
        enriched = {
            "sample_index": i,
            "pair_id": entry["pair_id"],
            "family_id": entry["family_id"],
            "target_snr_db": entry.get("target_snr_db"),
            "noise_bundle_id": entry.get("noise_bundle_id"),
            "normalization": entry.get("normalization"),
            **row,
        }
        verified_lines.append(json.dumps(enriched, ensure_ascii=False, allow_nan=False))

    verified_path = out_dir / "verified_scores.jsonl"
    verified_path.write_text("\n".join(verified_lines) + "\n", encoding="utf-8")

    summary = {
        "status": "completed",
        "split": split,
        "num_samples": len(manifest_entries),
        "checkpoint": eval_data.get("checkpoint"),
        "checkpoint_sha256": eval_data["checkpoint_sha256"],
        "evaluation_json": str(eval_path),
        "evaluation_json_sha256": sha256_file(eval_path),
        "inputs_sha256": eval_data["inputs_sha256"],
        "targets_sha256": eval_data["targets_sha256"],
        "predictions_sha256": eval_data["predictions_sha256"],
        "manifest_sha256": pkg_check["manifest_sha256"],
        "sha256sums_sha256": pkg_check["sha256sums_sha256"],
        "scorer_sha256": sha256_file(scorer),
        "metrics_py_sha256": sha256_file(metrics_py),
        "family_metadata_sha256": sha256_file(family_meta),
        "manifest_verified": pkg_check["manifest_verified"],
        "sha256sums_verified": pkg_check["sha256sums_verified"],
        "package_scores_dir": "package_scores",
        "verified_scores_jsonl": "verified_scores.jsonl",
        "verified_scores_sha256": sha256_file(verified_path),
        "sample_mapping": [{"sample_index": i, **entry} for i, entry in enumerate(manifest_entries)],
    }
    _write_json_atomic(out_dir / "scoring_summary.json", summary)


def score_real(args: argparse.Namespace) -> None:
    meta_path = Path(args.metadata).resolve()
    index_path = Path(args.index).resolve()
    pkg_dir = Path(args.package_dir).resolve()
    out_dir = Path(args.output_dir).resolve()

    if not meta_path.is_file():
        raise FileNotFoundError(f"推理元数据不存在：{meta_path}")
    if not index_path.is_file():
        raise FileNotFoundError(f"真实数据输入索引不存在：{index_path}")
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"真实数据包目录不存在：{pkg_dir}")
    if out_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{out_dir}")
    for parent in (pkg_dir, meta_path.parent, index_path.parent):
        if out_dir == parent or out_dir.is_relative_to(parent):
            raise ValueError(f"评分输出目录不能位于输入/推理/包目录内部：{out_dir}")

    scorer = pkg_dir / "load_score_real.py"
    metrics_py = pkg_dir / "metrics.py"
    marks_json = pkg_dir / "attention_marks.json"
    sums_csv = pkg_dir / "SHA256SUMS.csv"
    for req_file, label in (
        (scorer, "真实数据包评分脚本"),
        (metrics_py, "真实数据包指标模块"),
        (marks_json, "结构关注标记文件"),
        (sums_csv, "数据包 SHA256SUMS.csv"),
    ):
        if not req_file.is_file():
            raise FileNotFoundError(f"缺少{label}：{req_file}")

    metadata = _load_json(meta_path)
    if metadata.get("status") != "completed":
        raise ValueError(f"真实推理尚未完成：{metadata.get('status')!r}")
    if not metadata.get("checkpoint_sha256"):
        raise ValueError("真实推理元数据缺少 checkpoint_sha256。")

    index_data = _load_json(index_path)
    index_records = index_data.get("records", [])
    if not index_records:
        raise ValueError("input_index.json 缺少 records。")

    sums_rels = ["load_score_real.py", "metrics.py", "attention_marks.json", "records.csv"]
    for opt_name in ("attention_masks.npz", "attention_segments.csv", "processing.json"):
        if (pkg_dir / opt_name).is_file():
            sums_rels.append(opt_name)
    sums_rels.extend(f"data/cut_{int(r['cut_id'])}.npz" for r in index_records)
    sha256sums_sha256 = verify_sha256sums_entries(pkg_dir, sums_rels)

    prep_dir = index_path.parent
    ev_in = (prep_dir / "event_inputs.npy").resolve()
    bg_in = (prep_dir / "background_inputs.npy").resolve()
    if not ev_in.is_file() or not bg_in.is_file():
        raise FileNotFoundError(f"准备目录缺少 event_inputs.npy 或 background_inputs.npy：{prep_dir}")
    ev_in_hash = sha256_file(ev_in)
    bg_in_hash = sha256_file(bg_in)

    records = metadata.get("records", [])
    by_input_hash = {rec.get("input_sha256"): rec for rec in records}
    if ev_in_hash not in by_input_hash or bg_in_hash not in by_input_hash:
        raise ValueError("推理元数据与 input_index 对应输入数组的 SHA-256 不匹配。")

    pred_dir = meta_path.parent
    matched = {}
    loaded_raw_cuts = {}
    for row_idx, idx_rec in enumerate(index_records):
        if int(idx_rec.get("array_index", -1)) != row_idx:
            raise ValueError(f"input_index.json 第 {row_idx} 行 array_index 不一致：{idx_rec}")
        cid = int(idx_rec["cut_id"])
        cut_path = pkg_dir / "data" / f"cut_{cid}.npz"
        with np.load(cut_path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        actual_wavehash = hashlib.sha256(
            np.ascontiguousarray(d["x"], dtype="<f4").tobytes()
        ).hexdigest()
        if actual_wavehash != idx_rec.get("waveform_f32le_sha256"):
            raise ValueError(f"cut_{cid}.npz 波形 SHA-256 与 input_index.json 不一致。")
        loaded_raw_cuts[row_idx] = (cid, d)

    for kind, in_path, in_hash in (("event", ev_in, ev_in_hash), ("background", bg_in, bg_in_hash)):
        rec = by_input_hash[in_hash]
        pred_path = _resolve_relative(pred_dir, rec["prediction_path"])
        if not pred_path.is_file():
            raise FileNotFoundError(f"缺少预测文件：{pred_path}")
        actual_pred_hash = sha256_file(pred_path)
        if actual_pred_hash != rec.get("prediction_sha256"):
            raise ValueError(
                f"预测文件 {pred_path.name} 哈希与推理元数据不一致：{actual_pred_hash} != {rec.get('prediction_sha256')}"
            )
        arr_in = np.load(in_path, mmap_mode="r", allow_pickle=False)
        arr_pred = np.load(pred_path, mmap_mode="r", allow_pickle=False)
        try:
            if arr_in.dtype not in (np.float16, np.float32) or not np.isfinite(arr_in).all():
                raise ValueError(f"{in_path.name} 数据类型或有限性无效。")
            if arr_pred.ndim != 3 or arr_pred.shape != arr_in.shape or len(arr_pred) != len(index_records):
                raise ValueError(f"{pred_path.name} 形状 {arr_pred.shape} 与输入/索引期望不一致。")
            if not np.isfinite(arr_pred).all():
                raise ValueError(f"{pred_path.name} 包含 NaN/Inf。")
            for row_idx, idx_rec in enumerate(index_records):
                cid, d = loaded_raw_cuts[row_idx]
                a = int(d[f"{kind}_input_start_index"])
                b = int(d[f"{kind}_input_stop_index"])
                if b - a != arr_in.shape[-1] or idx_rec.get(f"{kind}_start") != a or idx_rec.get(f"{kind}_stop") != b:
                    raise ValueError(f"cut_{cid} ({kind}) 上下文窗口与 input_index.json 不一致。")
                raw_ctx = d["x"][:, a:b]
                q = float(np.percentile(np.abs(raw_ctx.astype(float)), 99.5))
                if not np.isfinite(q) or q <= 0 or not np.isclose(idx_rec.get(f"{kind}_scale", -1.0), q, rtol=1e-12):
                    raise ValueError(f"cut_{cid} ({kind}) 归一化尺度与 input_index.json 不一致。")
                expected_ctx = (raw_ctx / q).astype(np.float32)
                if not np.allclose(arr_in[row_idx], expected_ctx, rtol=1e-6, atol=1e-6):
                    raise ValueError(
                        f"{in_path.name} 第 {row_idx} 行与 input_index.json 记录的 cut_{cid} ({kind}) 重建上下文不一致，可能存在样本错序或数组篡改。"
                    )
        finally:
            _close_mmap(arr_in)
            _close_mmap(arr_pred)
        matched[kind] = (pred_path, actual_pred_hash)

    out_dir.mkdir(parents=True, exist_ok=False)
    pkg_scores_dir = out_dir / "package_scores"
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(scorer),
            "score",
            "--event",
            str(matched["event"][0]),
            "--background",
            str(matched["background"][0]),
            "--index",
            str(index_path),
            "--scale",
            "normalized",
            "--output",
            str(pkg_scores_dir),
        ],
        cwd=str(pkg_dir),
        check=True,
    )

    pkg_meta_path = pkg_scores_dir / "scoring_metadata.json"
    if not pkg_meta_path.is_file():
        raise FileNotFoundError(f"真实评分输出缺少 scoring_metadata.json：{pkg_meta_path}")

    summary = {
        "status": "completed",
        "checkpoint": metadata.get("checkpoint"),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "inference_metadata": str(meta_path),
        "inference_metadata_sha256": sha256_file(meta_path),
        "input_index": str(index_path),
        "input_index_sha256": sha256_file(index_path),
        "event_inputs_sha256": ev_in_hash,
        "background_inputs_sha256": bg_in_hash,
        "event_predictions_sha256": matched["event"][1],
        "background_predictions_sha256": matched["background"][1],
        "sha256sums_sha256": sha256sums_sha256,
        "scorer_sha256": sha256_file(scorer),
        "metrics_py_sha256": sha256_file(metrics_py),
        "attention_marks_sha256": sha256_file(marks_json),
        "context_rows_verified": True,
        "sha256sums_verified": sha256sums_sha256 is not None,
        "package_scores_dir": "package_scores",
        "package_scoring_metadata_sha256": sha256_file(pkg_meta_path),
    }
    _write_json_atomic(out_dir / "verified_real_scoring.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verified E004 scoring wrapper for v2a semi-synthetic and real DAS evaluations."
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    syn = sub.add_parser("synthetic", help="核对清单/指纹后调用 v2a load_score_synthetic.py 评分。")
    syn.add_argument("--eval-json", required=True, help="evaluate_das.py 生成的 JSON 路径。")
    syn.add_argument("--package-dir", required=True, help="v2a 数据包根目录。")
    syn.add_argument("--output-dir", required=True, help="新的评分输出目录。")

    real = sub.add_parser("real", help="核对推理完成元数据与预测哈希后调用 load_score_real.py score。")
    real.add_argument("--metadata", required=True, help="predict_das.py 生成的 inference_metadata.json。")
    real.add_argument("--index", required=True, help="load_score_real.py prepare 生成的 input_index.json。")
    real.add_argument("--package-dir", required=True, help="真实数据包根目录。")
    real.add_argument("--output-dir", required=True, help="新的评分输出目录。")

    args = parser.parse_args()
    if args.mode == "synthetic":
        score_synthetic(args)
    else:
        score_real(args)


if __name__ == "__main__":
    main()
