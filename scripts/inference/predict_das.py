"""Target-free DAS ResShift inference entry for unpaired NPY inputs (e.g. real records)."""

import argparse
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from scripts.inference.evaluate_das import (
    load_trusted_model_and_diffusion,
    run_single_sample_denoising,
    sha256_file,
)


def _close_mmap(arr) -> None:
    mmap_obj = getattr(arr, "_mmap", None)
    if mmap_obj is not None:
        try:
            mmap_obj.close()
        except Exception:
            pass


def prediction_filename(input_path: Path) -> str:
    """将 *_inputs.npy 映射为 *_predictions.npy，其余映射为 <stem>_predictions.npy。"""
    stem = input_path.stem
    if stem.endswith("_inputs"):
        stem = stem[: -len("_inputs")]
    return f"{stem}_predictions.npy"


def main():
    parser = argparse.ArgumentParser(
        description="Run ResShift denoising inference on unpaired [N, H, W] DAS NPY inputs."
    )
    parser.add_argument("--checkpoint", required=True, help="可信训练 checkpoint 路径。")
    parser.add_argument(
        "--config",
        default=None,
        help="可选的训练配置或 resolved_config.json；默认使用 checkpoint 内配置。",
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="一个或多个 [N, H, W] float16/float32 输入 NPY 文件路径。",
    )
    parser.add_argument("--output-dir", required=True, help="预测结果输出目录（拒绝覆盖已有文件）。")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--seed", type=int, default=None, help="默认沿用训练 seed。")
    parser.add_argument(
        "--clip-denoised",
        action="store_true",
        help="显式将采样中预测的 x0 截到 [-1,1]；DAS 默认不截幅。",
    )
    args = parser.parse_args()

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("推理采用单进程逐样本模式，请使用 python，不要使用多进程 torchrun。")
    if args.seed is not None and not 0 <= args.seed < 2 ** 63:
        raise ValueError("--seed 必须在 [0, 2**63) 内。")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 无法使用 GPU。")

    device = torch.device(args.device)
    if args.precision == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 推理需要支持 BF16 的 CUDA GPU；CPU 请用 --precision fp32。")

    for path in (args.checkpoint, args.config) if args.config else (args.checkpoint,):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"文件不存在：{path}")

    input_paths = [Path(p).resolve() for p in args.inputs]
    for path in input_paths:
        if not path.is_file():
            raise FileNotFoundError(f"输入文件不存在：{path}")

    output_dir = Path(args.output_dir).resolve()
    for path in input_paths:
        if output_dir == path.parent or output_dir.is_relative_to(path.parent):
            raise ValueError(f"推理输出目录不能位于输入文件目录内部：{output_dir} in {path.parent}")

    pred_names = [prediction_filename(p) for p in input_paths]
    meta_path = output_dir / "inference_metadata.json"
    pred_paths = [output_dir / name for name in pred_names]
    norm_pred_paths = [os.path.normcase(os.path.abspath(str(p))) for p in pred_paths]
    if len(set(norm_pred_paths)) != len(norm_pred_paths):
        raise ValueError(f"输入文件对应的输出文件名在当前文件系统下存在重名冲突：{pred_names}")
    if os.path.normcase(os.path.abspath(str(meta_path))) in set(norm_pred_paths):
        raise ValueError(f"输出文件名不能与元数据文件名冲突：{pred_names}")
    for path in (meta_path, *pred_paths):
        if path.exists():
            raise FileExistsError(f"输出已存在，拒绝覆盖：{path}")

    checkpoint_sha256 = sha256_file(args.checkpoint)
    model, diffusion, model_cfg, diff_cfg, cfg, checkpoint_progress = (
        load_trusted_model_and_diffusion(args.checkpoint, args.config, device)
    )
    expected_hw = tuple(model_cfg["input_size"])

    loaded_inputs = []
    try:
        for path in input_paths:
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            if arr.ndim != 3:
                _close_mmap(arr)
                raise ValueError(f"期望输入为 [N, H, W]，{path} 实际形状为 {arr.shape}")
            if arr.dtype not in (np.float16, np.float32):
                _close_mmap(arr)
                raise ValueError(f"输入应为 float16 或 float32，{path} 实际为 {arr.dtype}")
            if arr.shape[0] <= 0 or tuple(arr.shape[1:]) != expected_hw:
                _close_mmap(arr)
                raise ValueError(
                    f"{path} 形状 {arr.shape} 与模型要求 [N>0, {expected_hw[0]}, {expected_hw[1]}] 不一致。"
                )
            if not np.isfinite(arr).all():
                _close_mmap(arr)
                raise ValueError(f"输入文件包含 NaN/Inf：{path}")
            loaded_inputs.append((path, arr))

        seed = args.seed if args.seed is not None else int(cfg.get("training", {}).get("seed", 20261027))
        output_dir_existed = output_dir.exists()
        if not output_dir_existed:
            output_dir.parent.mkdir(parents=True, exist_ok=True)
            stage_dir = output_dir.parent / f".tmp_{os.getpid()}_{output_dir.name}"
            stage_dir.mkdir(parents=True, exist_ok=False)
            target_dir = stage_dir
        else:
            stage_dir = None
            target_dir = output_dir

        started = time.perf_counter()
        records = []
        staged_pairs = []
        published_paths = []
        tmp_meta = target_dir / f".tmp_{os.getpid()}_inference_metadata.json"
        active_mmap = None

        try:
            with torch.inference_mode():
                for idx, ((in_path, arr), pred_path) in enumerate(zip(loaded_inputs, pred_paths)):
                    torch.manual_seed(seed)
                    if device.type == "cuda":
                        torch.cuda.manual_seed_all(seed)

                    final_target = (stage_dir / pred_path.name) if stage_dir is not None else pred_path
                    tmp_pred_path = target_dir / f".tmp_{os.getpid()}_{idx}_{pred_path.name}"
                    staged_pairs.append((tmp_pred_path, final_target))
                    active_mmap = np.lib.format.open_memmap(
                        tmp_pred_path, mode="w+", dtype=np.float32, shape=arr.shape
                    )
                    n_samples = len(arr)
                    for i in range(n_samples):
                        _, pred = run_single_sample_denoising(
                            model=model,
                            diffusion=diffusion,
                            sample_array=arr[i],
                            device=device,
                            precision=args.precision,
                            clip_denoised=args.clip_denoised,
                            sample_label=f"{in_path.name} 第 {i} 个样本",
                        )
                        active_mmap[i] = pred.cpu().numpy()[0, 0]
                        active_mmap.flush()
                    _close_mmap(active_mmap)
                    del active_mmap
                    active_mmap = None

                    records.append(
                        {
                            "input_name": in_path.name,
                            "input_path": str(in_path),
                            "input_sha256": sha256_file(in_path),
                            "input_dtype": str(arr.dtype),
                            "prediction_path": pred_path.name,
                            "prediction_sha256": sha256_file(tmp_pred_path),
                            "shape": list(arr.shape),
                            "num_samples": n_samples,
                            "prediction_dtype": "float32",
                        }
                    )
                    print(f"完成推理：{in_path.name} -> {pred_path.name} ({n_samples} samples)", flush=True)

            metadata = {
                "status": "completed",
                "checkpoint": os.path.abspath(args.checkpoint),
                "checkpoint_sha256": checkpoint_sha256,
                "config": os.path.abspath(args.config) if args.config else "checkpoint.config",
                "checkpoint_progress": checkpoint_progress,
                "model_config": model_cfg,
                "diffusion_config": diff_cfg,
                "device": str(device),
                "precision": args.precision,
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "elapsed_seconds": time.perf_counter() - started,
                "prediction_method": "diffusion.p_sample_loop",
                "diffusion_steps": int(diff_cfg["steps"]),
                "clip_denoised": args.clip_denoised,
                "seed": seed,
                "seed_scheme": "reset seed before each input array; single sequential RNG stream in array index order; one sample per batch",
                "scale_note": "Predictions keep input normalization scale; no per-sample rescaling or clipping unless --clip-denoised.",
                "records": records,
            }
            tmp_meta.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            if stage_dir is not None:
                for tmp_pred_path, final_target in staged_pairs:
                    os.replace(tmp_pred_path, final_target)
                    published_paths.append(final_target)
                stage_meta = stage_dir / meta_path.name
                os.replace(tmp_meta, stage_meta)
                published_paths.append(stage_meta)
                os.replace(stage_dir, output_dir)
            else:
                for tmp_pred_path, final_target in staged_pairs:
                    os.replace(tmp_pred_path, final_target)
                    published_paths.append(final_target)
                os.replace(tmp_meta, meta_path)
                published_paths.append(meta_path)
            print(f"推理元数据已保存：{meta_path}")
        except BaseException:
            if active_mmap is not None:
                _close_mmap(active_mmap)
                del active_mmap
            gc.collect()
            for p in (*published_paths, *(tp for tp, _ in staged_pairs), tmp_meta):
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
            if stage_dir is not None and stage_dir.exists():
                try:
                    if not any(stage_dir.iterdir()):
                        stage_dir.rmdir()
                except OSError:
                    pass
            raise
    finally:
        for _, arr in loaded_inputs:
            _close_mmap(arr)
        loaded_inputs.clear()


if __name__ == "__main__":
    main()
