"""Per-row seeded paired inference for DAS_paired_inference kits."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from scripts.inference.evaluate_das import (
    load_trusted_model_and_diffusion,
    run_single_sample_denoising,
    sha256_file,
)


def _git_info(repo_root: Path) -> dict:
    def _run(cmd):
        try:
            return subprocess.check_output(cmd, cwd=repo_root, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    return {
        "git_head": _run(["git", "rev-parse", "HEAD"]),
        "git_branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "git_dirty": bool(_run(["git", "status", "--porcelain"])),
    }


def _seed_output_name(seed_column: str) -> str:
    if seed_column.startswith("seed_") and seed_column[5:].isdigit():
        return f"predictions_seed{int(seed_column[5:]):02d}.npy"
    raise ValueError(f"Unsupported --seed-column: {seed_column!r} (expected seed_1/seed_2/seed_3)")


def main():
    parser = argparse.ArgumentParser(description="Run per-row seeded ResShift inference for DAS_paired_inference.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--inputs-dir", required=True, help="Output folder from prepare_inputs.py")
    parser.add_argument("--output-dir", required=True, help="New folder for predictions and run.json")
    parser.add_argument("--seed-column", default="seed_1", choices=["seed_1", "seed_2", "seed_3"])
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--precision", default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--scale", default="normalized", choices=["normalized", "original"])
    parser.add_argument("--clip-denoised", action="store_true")
    args = parser.parse_args()

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Single-process inference only; do not use torchrun.")

    inputs_dir = Path(args.inputs_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    if output_dir == inputs_dir or output_dir.is_relative_to(inputs_dir):
        raise ValueError("Output directory must be outside --inputs-dir.")

    inputs_path = inputs_dir / "inputs.npy"
    index_path = inputs_dir / "input_index.csv"
    receipt_path = inputs_dir / "receipt.json"
    for p in (inputs_path, index_path, receipt_path, Path(args.checkpoint)):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")

    with index_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("input_index.csv is empty.")

    arr = np.load(inputs_path, mmap_mode="r", allow_pickle=False)
    if arr.ndim != 3 or arr.dtype != np.dtype("<f4") or arr.shape[0] != len(rows):
        raise ValueError(f"Unexpected inputs.npy shape/dtype {arr.shape}/{arr.dtype} vs {len(rows)} index rows.")

    for i, r in enumerate(rows):
        if int(r["input_row"]) != i:
            raise ValueError(f"Row {i} has non-sequential input_row={r['input_row']}")
        row_sha = hashlib.sha256(np.ascontiguousarray(arr[i], dtype="<f4").tobytes()).hexdigest()
        if row_sha != r["input_sha256"]:
            raise ValueError(f"Input SHA-256 mismatch at row {i} ({r['sample_id']})")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    if args.precision == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 requires a BF16-capable CUDA GPU.")

    ckpt_path = Path(args.checkpoint).resolve()
    ckpt_sha = sha256_file(ckpt_path)
    model, diffusion, model_cfg, diff_cfg, _, ckpt_progress = load_trusted_model_and_diffusion(
        str(ckpt_path), None, device
    )
    if tuple(arr.shape[1:]) != tuple(model_cfg["input_size"]):
        raise ValueError(f"Input spatial shape {arr.shape[1:]} != model {model_cfg['input_size']}")

    pred_name = _seed_output_name(args.seed_column)
    stage_dir = output_dir.parent / f".tmp_{os.getpid()}_{output_dir.name}"
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir.mkdir(parents=True, exist_ok=False)

    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    pred_path = stage_dir / pred_name
    out_mm = None
    try:
        out_mm = np.lib.format.open_memmap(pred_path, mode="w+", dtype="<f4", shape=arr.shape)
        with torch.inference_mode():
            for i, r in enumerate(rows):
                seed = int(r[args.seed_column])
                torch.manual_seed(seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed)
                _, pred = run_single_sample_denoising(
                    model=model,
                    diffusion=diffusion,
                    sample_array=arr[i],
                    device=device,
                    precision=args.precision,
                    clip_denoised=args.clip_denoised,
                    sample_label=f"row {i} ({r['sample_id']})",
                )
                pred_np = pred.cpu().numpy()[0, 0].astype(np.float32, copy=False)
                if args.scale == "original":
                    pred_np = (pred_np.astype(np.float64) * float(r["normalization"])).astype(np.float32)
                if not np.isfinite(pred_np).all():
                    raise ValueError(f"Non-finite prediction at row {i} ({r['sample_id']})")
                out_mm[i] = pred_np
                out_mm.flush()
                print(f"[{i + 1}/{len(rows)}] {r['sample_id']} seed={seed} done", flush=True)
        if getattr(out_mm, "_mmap", None) is not None:
            out_mm._mmap.close()
        del out_mm
        out_mm = None

        shutil.copy2(index_path, stage_dir / "input_index.csv")
        shutil.copy2(receipt_path, stage_dir / "receipt.json")

        pred_sha = sha256_file(pred_path)
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        run_meta = {
            "status": "completed",
            "stage": receipt.get("stage"),
            "checkpoint_name": ckpt_path.name,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "checkpoint_progress": ckpt_progress,
            "code_version": _git_info(Path(__file__).resolve().parents[2]),
            "runner_script": "scripts/inference/run_paired_inference.py",
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "model_config": model_cfg,
            "diffusion_config": diff_cfg,
            "sampler": "diffusion.p_sample_loop",
            "diffusion_steps": int(diff_cfg["steps"]),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "precision": args.precision,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "seed_column": args.seed_column,
            "rng_reuse_method": (
                "Reset torch.manual_seed(row_seed) and torch.cuda.manual_seed_all(row_seed) "
                "immediately before each single-sample diffusion.p_sample_loop call, so all rows "
                "sharing the same seed value draw identical initial prior noise and per-step sampling noise."
            ),
            "extra_encoding_or_preprocessing": "none (inputs fed directly without re-normalization, per-channel scaling, or filtering)",
            "clip_denoised": bool(args.clip_denoised),
            "prediction_scale": args.scale,
            "prediction_file": pred_name,
            "prediction_sha256": pred_sha,
            "prediction_shape": list(arr.shape),
            "prediction_dtype": "float32",
            "inputs_sha256": sha256_file(inputs_path),
            "input_index_sha256": sha256_file(index_path),
            "receipt_sha256": sha256_file(receipt_path),
            "elapsed_seconds": time.perf_counter() - started,
            "peak_cuda_allocated_mb": (
                torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else None
            ),
            "peak_cuda_reserved_mb": (
                torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else None
            ),
            "anomalies": [],
        }
        (stage_dir / "run.json").write_text(
            json.dumps(run_meta, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(stage_dir, output_dir)
        print(f"COMPLETED: {output_dir / pred_name} (sha256={pred_sha})", flush=True)
    except BaseException:
        if out_mm is not None and getattr(out_mm, "_mmap", None) is not None:
            out_mm._mmap.close()
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    finally:
        if getattr(arr, "_mmap", None) is not None:
            arr._mmap.close()


if __name__ == "__main__":
    main()
