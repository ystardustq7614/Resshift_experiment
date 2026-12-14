"""Full-sampling validation and checkpoint selection for DAS training."""

import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from data_io.das_dataset import PairDataset
from scripts.inference.evaluate_das import (
    run_single_sample_denoising,
    sha256_file,
    verify_package_manifest_and_arrays,
)

SELECTION_METRIC = "relative_l2_mean_per_sample"


def prepare_validation(data_dir, expected_hw):
    dataset = PairDataset(data_dir, split="val", expected_hw=expected_hw)
    # Fail before training rather than silently changing the selection population.
    for i in range(len(dataset)):
        item = dataset[i]
        if not item["clean"].double().square().sum().item() > 0:
            raise ValueError(f"验证样本 {i} 的干净目标能量为零，相对 L2 无定义。")
    package = verify_package_manifest_and_arrays(
        data_dir, "val", Path(data_dir) / "val_x.npy", Path(data_dir) / "val_y.npy",
        dataset.x_mmap, dataset.y_mmap,
    )
    entries = package.pop("manifest_entries")
    identity = {
        "data_dir_realpath": os.path.realpath(data_dir),
        "num_samples": len(dataset),
        "shape": list(dataset.x_mmap.shape),
        "validator_sha256": sha256_file(__file__),
        **package,
    }
    return dataset, identity, entries


def _summarize(rows):
    return {
        "num_samples": len(rows),
        SELECTION_METRIC: math.fsum(r["relative_l2"] for r in rows) / len(rows),
        "rmse_global": math.sqrt(math.fsum(r["squared_error"] for r in rows)
                                 / sum(r["num_elements"] for r in rows)),
        "relative_l2_global": math.sqrt(math.fsum(r["squared_error"] for r in rows)
                                        / math.fsum(r["target_squared"] for r in rows)),
    }


def run_validation(model, diffusion, dataset, entries, device, seed, rank=0, world_size=1):
    """Shard without padding; each observation has the same seed on every visit/rank."""
    started = time.perf_counter()
    rows, error = [], None
    was_training = model.training
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        model.eval()
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            for i in range(rank, len(dataset), world_size):
                sample_seed = (seed + i) % (2 ** 63)
                random.seed(sample_seed)
                np.random.seed(sample_seed % (2 ** 32))
                torch.random.default_generator.manual_seed(sample_seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed(sample_seed)
                _, pred = run_single_sample_denoising(
                    model, diffusion, dataset.x_mmap[i], device, "fp32", False, f"val[{i}]",
                )
                target = torch.from_numpy(np.array(dataset.y_mmap[i], dtype=np.float32, copy=True)).to(device)
                target_squared = target.double().square().sum().item()
                squared_error = (pred.double()[0, 0] - target.double()).square().sum().item()
                relative_l2 = math.sqrt(squared_error / target_squared)
                if not math.isfinite(relative_l2):
                    raise ValueError(f"验证样本 {i} 的相对 L2 非有限。")
                rows.append({
                    "sample_index": i, **(entries[i] if entries is not None else {}),
                    "relative_l2": relative_l2,
                    "rmse": math.sqrt(squared_error / target.numel()),
                    "squared_error": squared_error, "target_squared": target_squared,
                    "num_elements": target.numel(),
                })
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    finally:
        model.train(was_training)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)

    report = {"error": error, "rows": rows, "elapsed_seconds": time.perf_counter() - started}
    reports = [report]
    if world_size > 1:
        reports = [None] * world_size
        dist.all_gather_object(reports, report)
    errors = [r["error"] for r in reports if r["error"] is not None]
    if errors:
        raise RuntimeError("验证失败：" + "; ".join(errors))
    rows = sorted((row for r in reports for row in r["rows"]), key=lambda r: r["sample_index"])
    if [r["sample_index"] for r in rows] != list(range(len(dataset))):
        raise RuntimeError("验证样本存在重复或遗漏。")
    snrs = sorted({r["target_snr_db"] for r in rows if "target_snr_db" in r})
    return {
        "metrics": _summarize(rows),
        "per_snr": [{"target_snr_db": snr, **_summarize([r for r in rows if r.get("target_snr_db") == snr])} for snr in snrs],
        "per_sample": rows,
        "precision": "fp32", "diffusion_steps": diffusion.num_timesteps,
        "clip_denoised": False, "seed": seed,
        "seed_scheme": "(training.seed + val local_index) % 2**63; reset for each observation",
        "selection_metric": SELECTION_METRIC, "selection_mode": "min",
        "elapsed_seconds": max(r["elapsed_seconds"] for r in reports),
    }


def update_selection(state, result, epoch, global_step):
    score = result["metrics"][SELECTION_METRIC]
    if not math.isfinite(score):
        raise ValueError("验证选模分数必须为有限数值。")
    improved = state["best"] is None or score < state["best"]["score"]
    if improved:
        state["best"] = {"score": score, "epoch": epoch, "global_step": global_step}
        state["best_checkpoint_sha256"] = None
    state["last_result"] = {
        **result, "epoch": epoch, "global_step": global_step,
        "improved": improved, "best": dict(state["best"]),
    }


def _atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def publish_selection(output_dir, state, checkpoint_step):
    """Publish only from a committed last.pt; also repair an interrupted publication."""
    best = state["best"]
    if best is None:
        return
    ckpt_dir = Path(output_dir) / "checkpoints"
    best_path = ckpt_dir / "best.pt"
    if best["global_step"] == checkpoint_step:
        tmp = ckpt_dir / ".best.pt.tmp"
        try:
            shutil.copyfile(ckpt_dir / "last.pt", tmp)
            os.replace(tmp, best_path)
        finally:
            tmp.unlink(missing_ok=True)
        state["best_checkpoint_sha256"] = sha256_file(best_path)
    elif (not best_path.is_file() or not state.get("best_checkpoint_sha256")
          or sha256_file(best_path) != state["best_checkpoint_sha256"]):
        raise ValueError("best.pt 缺失或哈希不匹配，无法恢复历史最佳模型。")

    result = state["last_result"]
    validation_dir = Path(output_dir) / "validation"
    validation_dir.mkdir(exist_ok=True)
    report = validation_dir / f"epoch_{result['epoch'] + 1:04d}_step_{result['global_step']:06d}.json"
    _atomic_json(report, {**result, "data_identity": state["data_identity"]})
    summary = {k: v for k, v in result.items() if k != "per_sample"}
    summary["report_path"] = report.relative_to(output_dir).as_posix()
    log_path = Path(output_dir) / "validation_log.jsonl"
    last_step = -1
    if log_path.exists():
        # A crash may leave a partial final JSONL line; discard only that uncommitted tail.
        with log_path.open("r+b") as handle:
            while line := handle.readline():
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    if handle.read():
                        raise ValueError("validation_log.jsonl 中部损坏，拒绝恢复。")
                    handle.seek(-len(line), os.SEEK_CUR)
                    handle.truncate()
                    break
                if row["global_step"] <= last_step or row["global_step"] > checkpoint_step:
                    raise ValueError("验证日志步数与 last.pt 不一致。")
                last_step = row["global_step"]
                if not line.endswith(b"\n"):
                    handle.write(b"\n")
    if last_step < result["global_step"]:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(summary, ensure_ascii=False, allow_nan=False) + "\n")
