import os
import csv
import json
import argparse
import hashlib
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from models.unet import UNetModelSwin
from models.script_util import create_gaussian_diffusion


def _close_mmap(arr):
    mmap_obj = getattr(arr, "_mmap", None)
    if mmap_obj is not None:
        try:
            mmap_obj.close()
        except Exception:
            pass


def sha256_file(path):
    """计算文件 SHA-256 摘要，避免一次性读入大文件。"""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1048576):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_package_root(data_dir):
    """定位数据目录所属的数据包根目录（兼容 data_dir 本身或 data/ 的上一级）。"""
    data_dir = Path(data_dir).resolve()
    markers = ("manifest.csv", "SHA256SUMS.csv")
    if any((data_dir / name).is_file() for name in markers):
        return data_dir
    if data_dir.name == "data" and any((data_dir.parent / name).is_file() for name in markers):
        return data_dir.parent
    return None


def verify_sha256sums_entries(package_dir, rel_paths):
    """对照数据包 SHA256SUMS.csv 核验指定相对路径的字节数与 SHA-256。"""
    sums_path = Path(package_dir) / "SHA256SUMS.csv"
    if not sums_path.is_file():
        return None
    expected = {}
    with sums_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["file"].replace("\\", "/").lstrip("./")
            expected[key] = (int(row["bytes"]), row["sha256"].strip().lower())
    for rel in rel_paths:
        rel_key = str(rel).replace("\\", "/").lstrip("./")
        target = Path(package_dir) / rel_key
        if not target.is_file():
            raise FileNotFoundError(f"数据包缺少文件：{target}")
        if rel_key not in expected:
            raise ValueError(f"SHA256SUMS.csv 中缺少条目：{rel_key}")
        exp_bytes, exp_hash = expected[rel_key]
        actual_bytes = target.stat().st_size
        actual_hash = sha256_file(target)
        if actual_bytes != exp_bytes or actual_hash != exp_hash:
            raise ValueError(
                f"数据包文件校验失败 ({rel_key})：期望 {exp_bytes}B/{exp_hash}，实际 {actual_bytes}B/{actual_hash}。"
            )
    return sha256_file(sums_path)


def verify_package_manifest_and_arrays(data_dir, split, x_path, y_path, x_arr, y_arr):
    """核对数组指纹、SHA256SUMS.csv 与 manifest.csv/families 真值一致性，并返回样本映射。"""
    x_path = Path(x_path).resolve()
    y_path = Path(y_path).resolve()
    inputs_sha256 = sha256_file(x_path)
    targets_sha256 = sha256_file(y_path)

    package_dir = resolve_package_root(data_dir)
    manifest_sha256 = None
    sha256sums_sha256 = None
    manifest_verified = False
    sha256sums_verified = False
    manifest_entries = None

    if package_dir is not None and (package_dir / "SHA256SUMS.csv").is_file():
        rel_to_check = [
            os.path.relpath(x_path, package_dir),
            os.path.relpath(y_path, package_dir),
        ]
        for meta_name in ("manifest.csv", "config.json"):
            if (package_dir / meta_name).is_file():
                rel_to_check.append(meta_name)
        sha256sums_sha256 = verify_sha256sums_entries(package_dir, rel_to_check)
        sha256sums_verified = True

    if package_dir is not None and (package_dir / "manifest.csv").is_file():
        manifest_path = package_dir / "manifest.csv"
        manifest_sha256 = sha256_file(manifest_path)
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
            manifest_rows = [r for r in csv.DictReader(f) if r.get("split") == split]
        if manifest_rows:
            if len(manifest_rows) != len(x_arr):
                raise ValueError(
                    f"{split} 数组样本数 ({len(x_arr)}) 与 manifest.csv 行数 ({len(manifest_rows)}) 不一致。"
                )
            indices = [int(r["local_index"]) for r in manifest_rows]
            if indices != list(range(len(x_arr))):
                raise ValueError(f"{split} 的 manifest.csv local_index 顺序与 0..N-1 不一致。")

            families_dir = package_dir / "families"
            has_family_cols = all(
                k in manifest_rows[0] for k in ("family_id", "noise_scale", "normalization")
            )
            if families_dir.is_dir() and has_family_cols:
                family_cache = {}
                family_rels = []
                tol = 1e-3 if x_arr.dtype == np.float16 or y_arr.dtype == np.float16 else 1e-6
                for idx, row in enumerate(manifest_rows):
                    fid = row["family_id"]
                    if "/" in fid or "\\" in fid or ".." in fid:
                        raise ValueError(f"非法 family_id：{fid!r}")
                    if fid not in family_cache:
                        fam_rel = f"families/{fid}.npz"
                        fam_path = package_dir / fam_rel
                        if not fam_path.is_file():
                            raise FileNotFoundError(f"缺少家族真值文件：{fam_path}")
                        family_rels.append(fam_rel)
                        with np.load(fam_path, allow_pickle=False) as z:
                            family_cache[fid] = (z["y"], z["n0"])
                    y_raw, n0 = family_cache[fid]
                    q = float(row["normalization"])
                    b = float(row["noise_scale"])
                    n = (n0 * b).astype(np.float32)
                    raw = (y_raw + n).astype(np.float32)
                    exp_y = (y_raw / q).astype(np.float32)
                    exp_x = (raw / q).astype(np.float32)
                    if not (
                        np.allclose(y_arr[idx], exp_y, rtol=tol, atol=tol)
                        and np.allclose(x_arr[idx], exp_x, rtol=tol, atol=tol)
                    ):
                        raise ValueError(
                            f"样本 {idx} ({row.get('pair_id', fid)}) 与 manifest/families 真值构造不匹配，拒绝继续评分或评估。"
                        )
                if sha256sums_verified and family_rels:
                    verify_sha256sums_entries(package_dir, family_rels)
                manifest_verified = True

            manifest_entries = []
            for row in manifest_rows:
                entry = {}
                for key in ("pair_id", "family_id", "noise_bundle_id"):
                    if key in row and row[key] != "":
                        entry[key] = row[key]
                for num_key in ("target_snr_db", "normalization"):
                    if num_key in row and row[num_key] != "":
                        val = float(row[num_key])
                        entry[num_key] = int(val) if num_key == "target_snr_db" and val.is_integer() else val
                manifest_entries.append(entry)

    return {
        "package_dir": str(package_dir) if package_dir is not None else None,
        "inputs_sha256": inputs_sha256,
        "targets_sha256": targets_sha256,
        "manifest_sha256": manifest_sha256,
        "sha256sums_sha256": sha256sums_sha256,
        "manifest_verified": manifest_verified,
        "sha256sums_verified": sha256sums_verified,
        "manifest_entries": manifest_entries,
    }


def load_trusted_model_and_diffusion(checkpoint_path, config_path, device):
    """加载自生成可信 checkpoint 并校验与 15 步 DAS 去噪配置的一致性。"""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model" not in checkpoint:
        raise KeyError(
            f"Checkpoint 中没有 model 字段，实际字段：{list(checkpoint.keys())}"
        )

    cfg = checkpoint["config"]
    if config_path:
        with open(config_path, "r", encoding="utf-8") as f:
            resolved = json.load(f)
        supplied = resolved.get("config", resolved)
        if any(supplied[key] != cfg[key] for key in ("model", "diffusion")):
            raise ValueError("提供的 model/diffusion 配置与 checkpoint 不一致。")

    model_cfg, diff_cfg = cfg["model"], cfg["diffusion"]
    if diff_cfg["steps"] != 15 or diff_cfg["timestep_respacing"] not in (None, 15):
        raise ValueError("测试评估要求完整原始 15 步扩散采样。")
    if diff_cfg["latent_flag"] or diff_cfg["sf"] != 1:
        raise ValueError("此入口用于 sf=1、latent_flag=False 的 DAS 波场去噪。")
    checkpoint_progress = {key: checkpoint.get(key) for key in ("epoch", "global_step")}

    model = UNetModelSwin(**model_cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint  # 不把训练用 AdamW 状态保留在推理内存中。
    model.to(device)
    model.eval()

    diffusion = create_gaussian_diffusion(
        steps=diff_cfg["steps"],
        schedule_name=diff_cfg["schedule_name"],
        min_noise_level=diff_cfg["min_noise_level"],
        kappa=diff_cfg["kappa"],
        etas_end=diff_cfg["etas_end"],
        schedule_kwargs=diff_cfg["schedule_kwargs"],
        predict_type=diff_cfg["predict_type"],
        weighted_mse=diff_cfg["weighted_mse"],
        sf=diff_cfg["sf"],
        latent_flag=diff_cfg["latent_flag"],
        normalize_input=diff_cfg["normalize_input"],
        timestep_respacing=diff_cfg["timestep_respacing"],
    )
    return model, diffusion, model_cfg, diff_cfg, cfg, checkpoint_progress


def run_single_sample_denoising(model, diffusion, sample_array, device, precision, clip_denoised, sample_label):
    """对单个 [H, W] 含噪样本执行 15 步 ResShift 推理，返回 float32 [1, 1, H, W]。"""
    noisy = torch.from_numpy(
        np.array(sample_array, dtype=np.float32, copy=True)
    ).unsqueeze(0).unsqueeze(0).to(device)

    if not torch.isfinite(noisy).all():
        raise ValueError(f"{sample_label} 包含 NaN/Inf。")

    amp = torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    with amp:
        pred = diffusion.p_sample_loop(
            y=noisy,
            model=model,
            model_kwargs={"lq": noisy},
            device=device,
            clip_denoised=clip_denoised,
            progress=False,
        )

    pred = pred.float()
    if pred.shape != noisy.shape:
        raise ValueError(
            f"{sample_label} 预测形状 {tuple(pred.shape)} 与输入形状 {tuple(noisy.shape)} 不一致。"
        )
    if not torch.isfinite(pred).all():
        raise ValueError(f"{sample_label} 的模型预测包含 NaN/Inf。")
    return noisy, pred


def make_gaussian_window(device, size=11, sigma=1.5):
    coords = torch.arange(size, dtype=torch.float64, device=device)
    coords = coords - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = torch.outer(g, g)
    return window.reshape(1, 1, size, size)


def calculate_ssim(pred, target, data_range, window):
    """对单个 [1, 1, H, W] 样本计算二维 SSIM。"""
    if pred.shape != target.shape or pred.ndim != 4 or pred.shape[:2] != (1, 1):
        raise ValueError("SSIM 输入必须为同形状的 [1, 1, H, W] 单通道样本。")
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("SSIM data_range 必须为有限正数。")
    if min(pred.shape[-2:]) < window.shape[-1]:
        raise ValueError("SSIM 要求空间尺寸至少为 11×11。")
    pred = pred.to(dtype=window.dtype)
    target = target.to(dtype=window.dtype)
    if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
        raise ValueError("SSIM 输入包含 NaN/Inf。")

    pad = window.shape[-1] // 2

    # 使用反射填充，减少边界零填充带来的影响
    pred_pad = F.pad(pred, (pad, pad, pad, pad), mode="reflect")
    target_pad = F.pad(target, (pad, pad, pad, pad), mode="reflect")

    mu_pred = F.conv2d(pred_pad, window)
    mu_target = F.conv2d(target_pad, window)

    mu_pred_sq = mu_pred.square()
    mu_target_sq = mu_target.square()
    mu_cross = mu_pred * mu_target

    var_pred = (F.conv2d(pred_pad.square(), window) - mu_pred_sq).clamp_min(0)
    var_target = (F.conv2d(target_pad.square(), window) - mu_target_sq).clamp_min(0)
    covar = F.conv2d(pred_pad * target_pad, window) - mu_cross

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2 * mu_cross + c1) * (2 * covar + c2)
    denominator = (
        (mu_pred_sq + mu_target_sq + c1)
        * (var_pred + var_target + c2)
    )

    ssim_map = numerator / denominator.clamp_min(torch.finfo(window.dtype).tiny)
    return float(ssim_map.mean().item())


def calculate_metrics(pred, target, data_range, window):
    """原始归一化振幅上的指标；零能量真值的相对 L2 无定义，记为 null。"""
    if pred.shape != target.shape:
        raise ValueError("预测与目标形状不一致。")
    if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
        raise ValueError("指标输入包含 NaN/Inf。")
    error = pred.double() - target.double()
    target_l2 = float(target.double().norm().item())
    return {
        "rmse": float(error.square().mean().sqrt().item()),
        "relative_l2": float(error.norm().item()) / target_l2 if target_l2 > 0 else None,
        "ssim": calculate_ssim(pred, target, data_range, window),
    }


def summarize_metrics(rows, total_target_squared, elements_per_sample):
    # PairDataset 的所有样本尺寸相同；全局 RMSE 不能直接取逐样本 RMSE 的均值。
    mse = float(np.mean([row["rmse"] ** 2 for row in rows]))
    relative = [row["relative_l2"] for row in rows if row["relative_l2"] is not None]
    return {
        "rmse_global": float(np.sqrt(mse)),
        "rmse_mean_per_sample": float(np.mean([row["rmse"] for row in rows])),
        "relative_l2_global": float(np.sqrt(mse * len(rows) * elements_per_sample / total_target_squared))
        if total_target_squared > 0 else None,
        "relative_l2_mean_per_sample": float(np.mean(relative)) if relative else None,
        "relative_l2_defined_samples": len(relative),
        "ssim_mean_per_sample": float(np.mean([row["ssim"] for row in rows])),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate DAS-ResShift using RMSE, relative L2, and SSIM."
    )
    parser.add_argument(
        "--checkpoint",
        default="runs/das_4gpu/checkpoints/last.pt",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="可选的训练配置或 resolved_config.json；默认使用 checkpoint 内配置。",
    )
    parser.add_argument(
        "--data-dir",
        default=os.path.expanduser("~/datasets/das-v1/dataset"),
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test",
        help="评估数据划分（默认 test，读取 <split>_x.npy 与 <split>_y.npy）。",
    )
    parser.add_argument(
        "--output",
        default="outputs/das_4gpu_test/evaluation_results.json",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
    )
    parser.add_argument(
        "--ssim-data-range",
        type=float,
        default=None,
        help="SSIM 的固定动态范围；默认使用整个测试集目标的 max-min。",
    )
    parser.add_argument("--seed", type=int, default=None, help="默认沿用训练 seed。")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--clip-denoised", action="store_true",
                        help="显式将采样中预测的 x0 截到 [-1,1]；DAS 默认不截幅。")
    args = parser.parse_args()

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("评估采用单进程逐样本推理，请使用 python，不要使用多进程 torchrun。")
    if args.seed is not None and not 0 <= args.seed < 2 ** 63:
        raise ValueError("--seed 必须在 [0, 2**63) 内。")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 无法使用 GPU。")

    device = torch.device(args.device)
    if args.precision == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 评估需要支持 BF16 的 CUDA GPU；CPU 请用 --precision fp32。")

    for path in (args.checkpoint, args.config) if args.config else (args.checkpoint,):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"文件不存在：{path}")

    output = Path(args.output).resolve()
    array_paths = {name: output.with_name(output.stem + f"_{name}.npy")
                   for name in ("inputs", "targets", "predictions", "absolute_errors")}
    data_dir = Path(args.data_dir).resolve()
    if output.is_relative_to(data_dir):
        raise ValueError("评估输出不能位于源数据目录内部。")
    for path in (output, *array_paths.values()):
        if path.exists():
            raise FileExistsError(f"输出已存在，拒绝覆盖：{path}；请指定新的 --output。")

    checkpoint_sha256 = sha256_file(args.checkpoint)
    model, diffusion, model_cfg, diff_cfg, cfg, checkpoint_progress = (
        load_trusted_model_and_diffusion(args.checkpoint, args.config, device)
    )

    # 只读内存映射，避免一次将整个测试集复制到内存
    x_path = os.path.join(args.data_dir, f"{args.split}_x.npy")
    y_path = os.path.join(args.data_dir, f"{args.split}_y.npy")

    if not os.path.isfile(x_path) or not os.path.isfile(y_path):
        raise FileNotFoundError(
            f"{args.split} 数据文件不存在：\n{x_path}\n{y_path}"
        )

    test_x = np.load(x_path, mmap_mode="r", allow_pickle=False)
    test_y = np.load(y_path, mmap_mode="r", allow_pickle=False)
    try:
        if test_x.shape != test_y.shape:
            raise ValueError(
                f"输入与目标形状不一致：{test_x.shape} vs {test_y.shape}"
            )

        if test_x.ndim != 3:
            raise ValueError(
                f"期望测试数据为 [N,H,W]，实际形状：{test_x.shape}"
            )

        if test_x.dtype not in (np.float16, np.float32) or test_y.dtype not in (np.float16, np.float32):
            raise ValueError(
                f"测试集应为 float16 或 float32，实际为 {test_x.dtype} 和 {test_y.dtype}"
            )

        expected_hw = tuple(model_cfg["input_size"])
        if tuple(test_x.shape[1:]) != expected_hw:
            raise ValueError(
                f"测试集空间尺寸 {test_x.shape[1:]} "
                f"与模型要求 {expected_hw} 不一致。"
            )

        n_samples = len(test_x)
        if n_samples == 0 or min(test_x.shape[1:]) < 11:
            raise ValueError("测试集不能为空，且空间尺寸至少为 11×11。")
        if not np.isfinite(test_y).all():
            raise ValueError("测试集真值包含 NaN/Inf。")
        pkg_check = verify_package_manifest_and_arrays(
            data_dir=data_dir,
            split=args.split,
            x_path=Path(x_path),
            y_path=Path(y_path),
            x_arr=test_x,
            y_arr=test_y,
        )
        manifest_entries = pkg_check["manifest_entries"]
        target_min = float(test_y.min())
        target_max = float(test_y.max())

        if args.ssim_data_range is None:
            data_range = target_max - target_min
            range_source = f"{args.split}_y 全局 max-min"
        else:
            data_range = args.ssim_data_range
            range_source = "命令行 --ssim-data-range"

        if not np.isfinite(data_range) or data_range <= 0:
            raise ValueError(f"无效的 SSIM data_range：{data_range}")

        # 采样策略由命令行固定，不根据测试集标签动态改变。
        clip_denoised = args.clip_denoised

        # 固定随机种子，尽量保证评估可复现
        seed = args.seed if args.seed is not None else int(cfg.get("training", {}).get("seed", 20261027))
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        window = make_gaussian_window(device)
        output.parent.mkdir(parents=True, exist_ok=True)
        saved_arrays = {
            name: np.lib.format.open_memmap(
                path, mode="w+", dtype={"inputs": test_x.dtype, "targets": test_y.dtype}.get(name, np.float32),
                shape=test_x.shape,
            ) for name, path in array_paths.items()
        }
        started = time.perf_counter()

        print(f"设备：{device}")
        if device.type == "cuda":
            print(f"GPU：{torch.cuda.get_device_name(device)}")
        print(f"Checkpoint：{args.checkpoint}")
        print(f"测试样本数：{n_samples}")
        print(f"测试数据形状：{test_x.shape}")
        print(f"目标值范围：[{target_min:.6g}, {target_max:.6g}]")
        print(f"SSIM data_range：{data_range:.6g}（{range_source}）")
        print(f"clip_denoised：{clip_denoised}")
        print("开始扩散采样与评估……", flush=True)

        total_target_squared = 0.0
        per_sample = []
        baseline_per_sample = []

        # 单样本推理，控制显存占用
        with torch.inference_mode():
            for i in range(n_samples):
                noisy, pred = run_single_sample_denoising(
                    model=model,
                    diffusion=diffusion,
                    sample_array=test_x[i],
                    device=device,
                    precision=args.precision,
                    clip_denoised=clip_denoised,
                    sample_label=f"{args.split}_x 第 {i} 个样本",
                )
                target = torch.from_numpy(
                    np.array(test_y[i], dtype=np.float32, copy=True)
                ).unsqueeze(0).unsqueeze(0).to(device)

                if not torch.isfinite(target).all():
                    raise ValueError(f"{args.split}_y 第 {i} 个样本包含 NaN/Inf。")

                target = target.float()

                if pred.shape != target.shape:
                    raise ValueError(
                        f"第 {i} 个样本预测形状 {tuple(pred.shape)} "
                        f"与目标形状 {tuple(target.shape)} 不一致。"
                    )

                # 指标在 autocast 外计算；RMSE/L2 累积和 SSIM 均使用 FP64。
                metrics_i = calculate_metrics(pred, target, data_range, window)
                baseline_i = calculate_metrics(noisy, target, data_range, window)
                total_target_squared += float(target.double().square().sum().item())
                prediction = pred.cpu().numpy()[0, 0]
                saved_arrays["inputs"][i] = test_x[i]
                saved_arrays["targets"][i] = test_y[i]
                saved_arrays["predictions"][i] = prediction
                saved_arrays["absolute_errors"][i] = np.abs(prediction - test_y[i].astype(np.float32))
                for array in saved_arrays.values():
                    array.flush()
                extra_meta = manifest_entries[i] if manifest_entries is not None else {}
                per_sample.append({"sample_index": i, **extra_meta, **metrics_i})
                baseline_per_sample.append({"sample_index": i, **extra_meta, **baseline_i})

                if (i + 1) % 5 == 0 or i + 1 == n_samples:
                    print(
                        f"进度：{i + 1}/{n_samples} | "
                        f"当前样本指标：{metrics_i}",
                        flush=True,
                    )

        for arr_obj in saved_arrays.values():
            _close_mmap(arr_obj)
        del array, saved_arrays
        input_dtype_str = str(test_x.dtype)
        target_dtype_str = str(test_y.dtype)
        output_shape = list(test_x.shape)
        elements_per_sample = int(np.prod(test_y.shape[1:]))
    finally:
        _close_mmap(test_x)
        _close_mmap(test_y)

    array_sha256 = {f"{name}_sha256": sha256_file(path) for name, path in array_paths.items()}
    metrics = summarize_metrics(per_sample, total_target_squared, elements_per_sample)
    baseline_metrics = summarize_metrics(baseline_per_sample, total_target_squared, elements_per_sample)

    sample_mapping = (
        [{"sample_index": i, **entry} for i, entry in enumerate(manifest_entries)]
        if manifest_entries is not None
        else None
    )

    result = {
        "status": "completed",
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "config": os.path.abspath(args.config) if args.config else "checkpoint.config",
        "checkpoint_progress": checkpoint_progress,
        "model_config": model_cfg,
        "diffusion_config": diff_cfg,
        "data_dir": os.path.abspath(args.data_dir),
        "package_dir": pkg_check["package_dir"],
        "source_inputs_sha256": pkg_check["inputs_sha256"],
        "source_targets_sha256": pkg_check["targets_sha256"],
        "manifest_sha256": pkg_check["manifest_sha256"],
        "sha256sums_sha256": pkg_check["sha256sums_sha256"],
        "manifest_verified": pkg_check["manifest_verified"],
        "sha256sums_verified": pkg_check["sha256sums_verified"],
        "device": str(device),
        "precision": args.precision,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "elapsed_seconds": time.perf_counter() - started,
        "split": args.split,
        "num_samples": n_samples,
        # 同目录相对路径，整目录同步后无需修改服务器绝对路径。
        **{f"{name}_path": path.name for name, path in array_paths.items()},
        **array_sha256,
        "sample_mapping": sample_mapping,
        "array_layout": "[sample, channel, time]; original test index order",
        "array_dtypes": {"inputs": input_dtype_str, "targets": target_dtype_str,
                         "predictions": "float32", "absolute_errors": "float32"},
        "absolute_error_definition": "abs(prediction - ground_truth), float32, no clipping or rescaling",
        "prediction_shape": output_shape,
        "prediction_dtype": "float32",
        "prediction_method": "diffusion.p_sample_loop",
        "diffusion_steps": int(diff_cfg["steps"]),
        "clip_denoised": clip_denoised,
        "seed": seed,
        "seed_scheme": "single sequential RNG stream in test index order; one sample per batch",
        "target_range": {
            "min": target_min,
            "max": target_max,
        },
        "ssim_data_range": data_range,
        "ssim_data_range_source": range_source,
        "ssim_definition": "2D signed amplitudes; Gaussian 11x11 sigma=1.5; population covariance; reflect padding; mean over all pixels",
        "metric_units": "original dataset normalized amplitudes; no per-image rescaling or display clipping",
        "metrics": metrics,
        "baseline_metrics": baseline_metrics,
        "per_sample": per_sample,
        "baseline_per_sample": baseline_per_sample,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    tmp_output = output.with_suffix(output.suffix + ".tmp")
    with open(tmp_output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp_output, output)

    print("\n===== 测试集评估结果 =====")
    print(f"RMSE（全体元素）：{metrics['rmse_global']:.8g}")
    print(f"RMSE（逐样本平均）：{metrics['rmse_mean_per_sample']:.8g}")
    print(f"相对 L2（全局）：{metrics['relative_l2_global']}")
    print(
        "相对 L2（逐样本平均）："
        f"{metrics['relative_l2_mean_per_sample']}"
    )
    print(f"SSIM（逐样本平均）：{metrics['ssim_mean_per_sample']:.8g}")
    print(f"Noisy 基线：{baseline_metrics}")
    print(f"\n详细结果已保存到：{os.path.abspath(args.output)}")
    print(f"同步整个结果目录即可本地处理和绘图：{output.parent}")


if __name__ == "__main__":
    main()
