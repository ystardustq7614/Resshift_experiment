import argparse
import hashlib
import json
import math
import os
import random
import sys
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from data_io.das_dataset import PairDataset
from models.script_util import create_gaussian_diffusion
from models.unet import UNetModelSwin
from scripts.training.validation import (
    prepare_validation,
    publish_selection,
    run_validation,
    update_selection,
)


def compute_buffer_digest(buf: torch.Tensor) -> str:
    """计算单个 buffer 原始字节的 SHA-256 摘要 (F6/P2)"""
    return hashlib.sha256(
        buf.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def _get_trainer_sha256() -> str:
    """计算当前训练入口脚本 train_das.py 的 SHA-256 摘要"""
    try:
        with open(__file__, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return "unknown"


def _reconcile_training_log_on_resume(log_file: str, committed_global_step: int) -> int:
    """修复中断导致的 training_log.jsonl 尾部半行，并统计未提交步数的保留记录数"""
    uncommitted_step_records = 0
    with open(log_file, "r+b") as handle:
        while True:
            line_start = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue
            try:
                row = json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                if handle.read():
                    raise ValueError("training_log.jsonl 中部损坏，拒绝恢复。")
                handle.seek(line_start)
                handle.truncate()
                break
            if not isinstance(row, dict):
                raise ValueError("training_log.jsonl 存在非 JSON 对象行，拒绝恢复。")
            if not line.endswith(b"\n"):
                handle.seek(0, os.SEEK_END)
                handle.write(b"\n")
            if "global_step" in row and "event" not in row:
                step_val = row["global_step"]
                if (
                    isinstance(step_val, int)
                    and not isinstance(step_val, bool)
                    and step_val >= committed_global_step
                ):
                    uncommitted_step_records += 1
    return uncommitted_step_records


def compute_data_identity(data_dir: str, dataset: Any) -> Dict[str, Any]:
    """计算数据集的轻量身份标识，用于跨 run/resume 严格核验 (R008)"""
    if hasattr(dataset, "get_data_identity"):
        return dataset.get_data_identity()

    norm_data_dir = os.path.realpath(data_dir)
    num_samples = len(dataset)
    sample_shape: List[int] = []
    sample_dtype = ""
    if num_samples > 0:
        sample_0 = dataset[0]
        if "noisy" in sample_0:
            sample_shape = list(sample_0["noisy"].shape)
            sample_dtype = str(sample_0["noisy"].dtype)

    def _file_hash(p: str) -> Optional[str]:
        if os.path.isfile(p):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while chunk := f.read(1048576):
                    h.update(chunk)
            return h.hexdigest()
        return None

    split = getattr(dataset, "split", "train")
    x_npy_path = os.path.join(data_dir, f"{split}_x.npy")
    y_npy_path = os.path.join(data_dir, f"{split}_y.npy")

    config_json_path = os.path.join(data_dir, "config.json")
    manifest_csv_path = os.path.join(data_dir, "manifest.csv")
    if (
        not os.path.isfile(config_json_path)
        and not os.path.isfile(manifest_csv_path)
        and os.path.basename(norm_data_dir) == "data"
    ):
        # v2a 等数据包将 config.json 与 manifest.csv 置于 data/ 的上一级目录。
        parent_dir = os.path.dirname(norm_data_dir)
        parent_cfg = os.path.join(parent_dir, "config.json")
        parent_manifest = os.path.join(parent_dir, "manifest.csv")
        if os.path.isfile(parent_cfg):
            config_json_path = parent_cfg
        if os.path.isfile(parent_manifest):
            manifest_csv_path = parent_manifest

    source_x_dtype = str(dataset.x_mmap.dtype) if hasattr(dataset, "x_mmap") else None
    source_y_dtype = str(dataset.y_mmap.dtype) if hasattr(dataset, "y_mmap") else None

    return {
        "data_dir_realpath": norm_data_dir,
        "num_samples": num_samples,
        "sample_shape": sample_shape,
        "sample_dtype": sample_dtype,
        "source_x_dtype": source_x_dtype,
        "source_y_dtype": source_y_dtype,
        "x_npy_sha256": _file_hash(x_npy_path),
        "y_npy_sha256": _file_hash(y_npy_path),
        "config_json_sha256": _file_hash(config_json_path),
        "manifest_csv_sha256": _file_hash(manifest_csv_path),
    }


def save_checkpoint(
    ckpt_path: str,
    raw_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    total_samples_processed: int,
    total_epochs: int,
    total_steps: int,
    warmup_steps: int,
    updates_per_epoch: int,
    cfg: Dict[str, Any],
    training_cfg: Dict[str, Any],
    world_size: int,
    device: torch.device,
    use_cuda_bf16: bool,
    data_identity: Optional[Dict[str, Any]],
    rng_states: Any,
    validation_state: Optional[Dict[str, Any]] = None,
) -> None:
    """原子保存完整 epoch checkpoint 到临时文件后原子替换 (checkpoints/last.pt, R008)"""
    ckpt_dir = os.path.dirname(os.path.abspath(ckpt_path))
    os.makedirs(ckpt_dir, exist_ok=True)
    tmp_path = os.path.join(ckpt_dir, f".tmp_{os.getpid()}_{epoch}_{global_step}.pt")

    model_state = {k: v.cpu().clone() for k, v in raw_model.state_dict().items()}

    trainer_sha256 = _get_trainer_sha256()

    payload = {
        "model": model_state,
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "next_epoch": epoch + 1,
        "global_step": global_step,
        "total_samples_processed": total_samples_processed,
        "total_epochs": total_epochs,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "updates_per_epoch": updates_per_epoch,
        "config": cfg,
        "training_cfg": training_cfg,
        "world_size": world_size,
        "device_type": device.type,
        "use_cuda_bf16": use_cuda_bf16,
        "data_identity": data_identity,
        "train_das_sha256": trainer_sha256,
        "rng_states": rng_states,
        "validation_state": validation_state,
        "version_info": {
            "python": sys.version,
            "torch": torch.__version__,
            "train_das_sha256": trainer_sha256,
        },
    }

    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def load_checkpoint(ckpt_path: str, device: torch.device = torch.device("cpu")) -> Dict[str, Any]:
    """使用显式安全协议在 CPU 加载自生成的完整 checkpoint (R008)"""
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint 文件未找到: {ckpt_path}")
    return torch.load(ckpt_path, map_location="cpu", weights_only=False)


def validate_resume_checkpoint(
    checkpoint: Dict[str, Any],
    cfg: Dict[str, Any],
    data_identity: Dict[str, Any],
    world_size: int,
    device_str: str,
    smoke_test_limit: int,
    use_cuda_bf16: Optional[bool] = None,
) -> None:
    """恢复前强校验配置、数据规格、硬件拓扑与步数上界一致性 (R008)"""
    ckpt_ws = checkpoint.get("world_size", 1)
    if ckpt_ws != world_size:
        raise ValueError(
            f"分布式 world_size 不匹配: checkpoint 为 {ckpt_ws}, 当前运行环境为 {world_size}！"
        )

    ckpt_device_type = checkpoint.get("device_type")
    if ckpt_device_type is not None and ckpt_device_type != device_str:
        raise ValueError(
            f"运行设备与 checkpoint 不一致: checkpoint 为 {ckpt_device_type}, 当前运行为 {device_str}！"
        )

    if use_cuda_bf16 is None:
        use_cuda_bf16 = (device_str == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    ckpt_bf16 = checkpoint.get("use_cuda_bf16")
    if ckpt_bf16 is not None and ckpt_bf16 != use_cuda_bf16:
        raise ValueError(
            f"BF16 精度配置与 checkpoint 不一致: checkpoint 为 {ckpt_bf16}, 当前运行为 {use_cuda_bf16}！"
        )

    # 首版恢复机制仅支持 num_workers=0
    training_cfg = cfg.get("training", {})
    num_workers = int(training_cfg.get("num_workers", 0))
    if num_workers != 0:
        raise ValueError(f"首版恢复机制仅支持 num_workers=0，当前配置为 {num_workers}，拒绝启动！")

    ckpt_training_cfg = checkpoint.get("training_cfg")
    if ckpt_training_cfg is not None and int(ckpt_training_cfg.get("num_workers", 0)) != 0:
        raise ValueError(
            f"Checkpoint 中记录的 num_workers ({ckpt_training_cfg.get('num_workers')}) 不为 0，首版恢复不支持多 worker 状态！"
        )

    # 完整配置比对（model, diffusion, training）
    ckpt_cfg = checkpoint.get("config", {})
    if ckpt_cfg.get("model") != cfg.get("model"):
        raise ValueError("模型配置与 checkpoint 不一致！")
    if ckpt_cfg.get("diffusion") != cfg.get("diffusion"):
        raise ValueError("扩散配置与 checkpoint 不一致！")
    if ckpt_cfg.get("training") is not None and ckpt_cfg.get("training") != cfg.get("training"):
        raise ValueError("训练配置 (training) 与 checkpoint 不一致！")
    if ckpt_training_cfg is not None and ckpt_training_cfg != cfg.get("training"):
        raise ValueError("训练配置 (training_cfg) 与 checkpoint 不一致！")
    if ckpt_cfg.get("validation") != cfg.get("validation"):
        raise ValueError("验证配置与 checkpoint 不一致；旧运行须沿用不含 validation 的原配置。")
    if ckpt_cfg.get("dynamic") != cfg.get("dynamic"):
        raise ValueError("动态训练配置 (dynamic) 与 checkpoint 不一致；禁止静态/动态混用或切换动态规则/种子！")

    # 完整轻量数据标识核对（包含目录真实路径与小文件哈希缺省/存在状态）
    ckpt_data_id = checkpoint.get("data_identity")
    if "dynamic" in cfg:
        if not isinstance(ckpt_data_id, dict):
            raise ValueError("动态训练恢复要求 checkpoint 包含完整的 data_identity，当前缺失或格式无效！")
        ckpt_keys = set(ckpt_data_id.keys())
        curr_keys = set(data_identity.keys())
        if ckpt_keys != curr_keys:
            raise ValueError(
                f"动态训练数据身份字段集合与 checkpoint 不匹配。"
                f"checkpoint 缺失: {sorted(curr_keys - ckpt_keys)}, 多出: {sorted(ckpt_keys - curr_keys)}！"
            )
        mismatched_fields: List[str] = []
        path_keys = {"data_dir_realpath", "package_dir_realpath"}
        for key in sorted(curr_keys):
            v_ckpt = ckpt_data_id[key]
            v_curr = data_identity[key]
            if key in path_keys and isinstance(v_ckpt, str) and isinstance(v_curr, str):
                same = os.path.normcase(os.path.realpath(v_ckpt)) == os.path.normcase(os.path.realpath(v_curr))
            else:
                same = (v_ckpt == v_curr) and ((type(v_ckpt) is bool) == (type(v_curr) is bool))
            if not same:
                mismatched_fields.append(f"{key} (checkpoint={v_ckpt!r} vs current={v_curr!r})")
        if mismatched_fields:
            raise ValueError(
                "动态训练数据身份与 checkpoint 不匹配，差异字段: " + "; ".join(mismatched_fields)
            )
        curr_trainer_sha = _get_trainer_sha256()
        ckpt_trainer_sha = checkpoint.get("train_das_sha256")
        if ckpt_trainer_sha != curr_trainer_sha:
            raise ValueError(
                f"训练入口代码摘要 (train_das_sha256) 与 checkpoint 不一致: "
                f"checkpoint 为 {ckpt_trainer_sha!r}, 当前为 {curr_trainer_sha!r}！"
            )
    elif ckpt_data_id is not None:
        if isinstance(ckpt_data_id, dict) and ckpt_data_id.get("dataset_kind") == "dynamic_v2a":
            raise ValueError("checkpoint 来自动态训练数据 (dynamic_v2a)，拒绝以静态模式恢复！")
        ckpt_dir = ckpt_data_id.get("data_dir_realpath")
        curr_dir = data_identity.get("data_dir_realpath")
        if ckpt_dir is not None and curr_dir is not None:
            if os.path.normcase(os.path.realpath(ckpt_dir)) != os.path.normcase(os.path.realpath(curr_dir)):
                raise ValueError(
                    f"数据集真实路径与 checkpoint 不匹配: {ckpt_dir} vs {curr_dir}！"
                )
        if (
            ckpt_data_id.get("num_samples") != data_identity.get("num_samples")
            or ckpt_data_id.get("sample_shape") != data_identity.get("sample_shape")
            or ckpt_data_id.get("sample_dtype") != data_identity.get("sample_dtype")
        ):
            raise ValueError(
                f"数据规格与 checkpoint 不匹配: {ckpt_data_id} vs {data_identity}！"
            )
        if ckpt_data_id.get("config_json_sha256") != data_identity.get("config_json_sha256"):
            raise ValueError(
                f"数据集 config.json 哈希/存在状态与 checkpoint 不匹配: "
                f"checkpoint 为 {ckpt_data_id.get('config_json_sha256')}, 当前为 {data_identity.get('config_json_sha256')}！"
            )
        if ckpt_data_id.get("manifest_csv_sha256") != data_identity.get("manifest_csv_sha256"):
            raise ValueError(
                f"数据集 manifest.csv 哈希/存在状态与 checkpoint 不匹配: "
                f"checkpoint 为 {ckpt_data_id.get('manifest_csv_sha256')}, 当前为 {data_identity.get('manifest_csv_sha256')}！"
            )
        for dtype_key in ("source_x_dtype", "source_y_dtype"):
            # 旧版 checkpoint 仅支持 float16；缺省该字段时按可确定的 float16 约束校验。
            expected_dtype = ckpt_data_id.get(dtype_key) or "float16"
            if expected_dtype != data_identity.get(dtype_key):
                raise ValueError(
                    f"源数组 {dtype_key} 与 checkpoint 不匹配: "
                    f"checkpoint 为 {expected_dtype}, 当前为 {data_identity.get(dtype_key)}！"
                )
        for npy_hash_key in ("x_npy_sha256", "y_npy_sha256"):
            if npy_hash_key in ckpt_data_id and ckpt_data_id.get(npy_hash_key) != data_identity.get(npy_hash_key):
                raise ValueError(
                    f"训练数组内容哈希 {npy_hash_key} 与 checkpoint 不匹配: "
                    f"checkpoint 为 {ckpt_data_id.get(npy_hash_key)}, 当前为 {data_identity.get(npy_hash_key)}！"
                )

    saved_global_step = checkpoint.get("global_step", 0)
    total_steps = checkpoint.get("total_steps", 0)
    repair_only = "validation" in cfg and saved_global_step == smoke_test_limit
    if not ((saved_global_step < smoke_test_limit or repair_only) and smoke_test_limit <= total_steps):
        raise ValueError(
            f"恢复目标 --smoke-test ({smoke_test_limit}) 必须大于已保存 global_step ({saved_global_step})"
            f"（启用验证时允许相等以修复发布产物） "
            f"且不超过总可用步数 ({total_steps})！"
        )


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ResShift 半合成 DAS 去噪有限步训练入口")
    parser.add_argument("--config", type=str, required=True, help="JSON 配置文件路径")
    parser.add_argument("--data-dir", type=str, required=True, help="DAS 配对数据集根目录")
    parser.add_argument("--output-dir", type=str, required=True, help="训练输出目录（必须为新目录）")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cpu", "cuda"],
        help="运行设备（cpu 或 cuda）",
    )
    parser.add_argument(
        "--smoke-test",
        type=int,
        required=True,
        help="显式有限步更新数（正整数），达到后安全退出",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="显式指定恢复使用的 checkpoint 路径（必须为当前 output_dir 下的 checkpoints/last.pt）",
    )
    return parser.parse_args(args)


def validate_paths(output_dir: str, data_dir: str, is_resume: bool = False) -> None:
    """严格校验输出路径，防止覆盖既有结果或污染原始数据目录 (F1/R008)"""
    norm_out = os.path.normcase(os.path.realpath(output_dir))
    norm_data = os.path.normcase(os.path.realpath(data_dir))

    if norm_out == norm_data:
        raise ValueError(f"输出目录不能等于数据目录: {output_dir}")

    try:
        common = os.path.commonpath([norm_out, norm_data])
        is_inside = (common == norm_data)
    except ValueError:
        # 跨盘符情况，路径绝对互斥
        is_inside = False

    if is_inside:
        raise ValueError(f"输出目录不能位于数据目录内部: {output_dir} in {data_dir}")

    if not is_resume:
        if os.path.exists(output_dir):
            raise FileExistsError(f"输出目录已存在，拒绝覆盖: {output_dir}")
    else:
        if not os.path.exists(output_dir):
            raise FileNotFoundError(f"恢复模式下输出目录不存在: {output_dir}")


def validate_and_resolve_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """严格校验配置字段的必需性、类型、数值范围及合法性，杜绝未知字段与随意配置 (F4)"""
    expected_top_keys = {"model", "diffusion", "training"}
    optional_top_keys = {"validation", "dynamic"}
    actual_top_keys = set(cfg.keys())
    if not expected_top_keys <= actual_top_keys or actual_top_keys - expected_top_keys - optional_top_keys:
        unexpected = actual_top_keys - expected_top_keys - optional_top_keys
        missing = expected_top_keys - actual_top_keys
        raise ValueError(
            f"配置顶级键不匹配。缺失: {missing}, 未知: {unexpected}"
        )

    # 1. 严格校验 model 配置白名单与类型
    m_cfg = cfg["model"]
    required_model_keys = {
        "image_size",
        "input_size",
        "lq_size",
        "in_channels",
        "out_channels",
        "cond_lq",
        "cond_mask",
        "model_channels",
        "channel_mult",
        "num_res_blocks",
        "attention_resolutions",
        "swin_embed_dim",
        "num_heads",
        "num_head_channels",
        "swin_depth",
        "window_size",
        "mlp_ratio",
        "dropout",
        "conv_resample",
        "dims",
        "use_scale_shift_norm",
        "resblock_updown",
        "use_fp16",
        "use_res_checkpoint",
        "use_swin_checkpoint",
    }
    actual_m_keys = set(m_cfg.keys())
    if actual_m_keys != required_model_keys:
        raise ValueError(
            f"model 配置字段不匹配。缺失: {required_model_keys - actual_m_keys}, "
            f"未知: {actual_m_keys - required_model_keys}"
        )
    for int_key in ("image_size", "lq_size", "in_channels", "out_channels", "model_channels", "swin_embed_dim", "num_head_channels", "swin_depth", "dims", "window_size"):
        val = m_cfg[int_key]
        if type(val) is not int or val <= 0:
            raise ValueError(f"model[{int_key!r}] 必须为正整数，当前为: {val!r}")
    if type(m_cfg["num_heads"]) is not int or (m_cfg["num_heads"] <= 0 and m_cfg["num_heads"] != -1):
        raise ValueError(f"model['num_heads'] 必须为正整数或 -1，当前为: {m_cfg['num_heads']!r}")
    mlp_val = m_cfg["mlp_ratio"]
    if not isinstance(mlp_val, (int, float)) or isinstance(mlp_val, bool) or not math.isfinite(mlp_val) or mlp_val <= 0:
        raise ValueError(f"model['mlp_ratio'] 必须为正有限数值，当前为: {mlp_val!r}")
    for bool_key in ("cond_lq", "cond_mask", "conv_resample", "use_scale_shift_norm", "resblock_updown", "use_fp16", "use_res_checkpoint", "use_swin_checkpoint"):
        val = m_cfg[bool_key]
        if type(val) is not bool:
            raise ValueError(f"model[{bool_key!r}] 必须为布尔值 (bool)，当前为: {val!r}")
    input_sz = m_cfg["input_size"]
    if not isinstance(input_sz, (list, tuple)) or len(input_sz) != 2 or not all(type(x) is int and x > 0 for x in input_sz):
        raise ValueError(f"model['input_size'] 必须为包含2个正整数的列表/元组 [H, W]，当前为: {input_sz!r}")
    for list_int_key in ("channel_mult", "attention_resolutions"):
        lst = m_cfg[list_int_key]
        if not isinstance(lst, (list, tuple)) or not all(type(x) is int and x > 0 for x in lst):
            raise ValueError(f"model[{list_int_key!r}] 必须为正整数列表，当前为: {lst!r}")
    num_res = m_cfg["num_res_blocks"]
    if type(num_res) is int:
        if num_res <= 0:
            raise ValueError(f"model['num_res_blocks'] 必须为正整数或正整数列表，当前为: {num_res!r}")
    elif isinstance(num_res, (list, tuple)):
        if not all(type(x) is int and x > 0 for x in num_res):
            raise ValueError(f"model['num_res_blocks'] 列表中必须全为正整数，当前为: {num_res!r}")
    else:
        raise ValueError(f"model['num_res_blocks'] 必须为整数或整数列表，当前为: {num_res!r}")
    dropout_val = m_cfg["dropout"]
    if not isinstance(dropout_val, (int, float)) or isinstance(dropout_val, bool) or not math.isfinite(dropout_val) or dropout_val < 0:
        raise ValueError(f"model['dropout'] 必须为非负有限数值，当前为: {dropout_val!r}")

    # 2. 严格校验 diffusion 配置白名单与类型
    d_cfg = cfg["diffusion"]
    required_diff_keys = {
        "normalize_input",
        "sf",
        "latent_flag",
        "schedule_name",
        "min_noise_level",
        "steps",
        "kappa",
        "etas_end",
        "schedule_kwargs",
        "predict_type",
        "weighted_mse",
        "timestep_respacing",
    }
    actual_d_keys = set(d_cfg.keys())
    if actual_d_keys != required_diff_keys:
        raise ValueError(
            f"diffusion 配置字段不匹配。缺失: {required_diff_keys - actual_d_keys}, "
            f"未知: {actual_d_keys - required_diff_keys}"
        )
    for bool_key in ("normalize_input", "latent_flag", "weighted_mse"):
        val = d_cfg[bool_key]
        if type(val) is not bool:
            raise ValueError(f"diffusion[{bool_key!r}] 必须为布尔值 (bool)，当前为: {val!r}")
    if type(d_cfg["sf"]) is not int or d_cfg["sf"] <= 0:
        raise ValueError(f"diffusion['sf'] 必须为正整数，当前为: {d_cfg['sf']!r}")
    if type(d_cfg["steps"]) is not int or d_cfg["steps"] < 2:
        raise ValueError(f"diffusion['steps'] 必须为大于等于2的正整数，当前为: {d_cfg['steps']!r}")
    if d_cfg["schedule_name"] != "exponential":
        raise ValueError(f"diffusion['schedule_name'] 必须为 'exponential'，当前为: {d_cfg['schedule_name']!r}")
    if d_cfg["predict_type"] not in ("xstart", "epsilon", "epsilon_scale", "residual"):
        raise ValueError(f"diffusion['predict_type'] 必须为 ('xstart', 'epsilon', 'epsilon_scale', 'residual') 之一，当前为: {d_cfg['predict_type']!r}")
    for flt_key in ("min_noise_level", "kappa"):
        val = d_cfg[flt_key]
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"diffusion[{flt_key!r}] 必须为正有限数值，当前为: {val!r}")
    etas_end = d_cfg["etas_end"]
    if not isinstance(etas_end, (int, float)) or isinstance(etas_end, bool) or not math.isfinite(etas_end) or not (0.0 < etas_end < 1.0):
        raise ValueError(f"diffusion['etas_end'] 必须在 (0, 1) 开区间内有限数值，当前为: {etas_end!r}")
    if not isinstance(d_cfg["schedule_kwargs"], dict) or set(d_cfg["schedule_kwargs"].keys()) != {"power"}:
        raise ValueError(f"diffusion['schedule_kwargs'] 必须为仅包含 'power' 键的字典，当前为: {d_cfg['schedule_kwargs']!r}")
    power_val = d_cfg["schedule_kwargs"]["power"]
    if not isinstance(power_val, (int, float)) or isinstance(power_val, bool) or not math.isfinite(power_val) or power_val <= 0:
        raise ValueError(f"diffusion['schedule_kwargs']['power'] 必须为正有限数值，当前为: {power_val!r}")
    ts_resp = d_cfg["timestep_respacing"]
    if ts_resp is not None and (
        type(ts_resp) is not int or ts_resp != d_cfg["steps"]
    ):
        raise ValueError(
            "当前训练入口仅支持完整扩散日程："
            "timestep_respacing 必须为 None 或等于 steps"
        )

    # 3. 严格校验 training 配置白名单与类型
    t_cfg = cfg["training"]
    required_training_keys = {
        "seed",
        "micro_batch_size",
        "accumulation_steps",
        "num_workers",
        "epochs",
        "warmup_epochs",
        "warmup_start_lr",
        "peak_lr",
        "min_lr",
        "optimizer",
        "betas",
        "eps",
        "weight_decay",
        "max_grad_norm",
    }
    actual_t_keys = set(t_cfg.keys())
    if actual_t_keys != required_training_keys:
        raise ValueError(
            f"training 配置字段不匹配。缺失: {required_training_keys - actual_t_keys}, "
            f"未知: {actual_t_keys - required_training_keys}"
        )

    # 严格校验优化器仅支持 AdamW
    opt_name = t_cfg.get("optimizer")
    if opt_name != "AdamW":
        raise ValueError(
            f"当前仅支持 'AdamW' 优化器，配置中提供的优化器为: {opt_name!r}"
        )

    # 严格类型检查：禁止 float (如 1.9), bool, str 等隐式转换 (F4/P1)
    if type(t_cfg["seed"]) is not int:
        raise ValueError(f"seed 必须为整数，当前为: {t_cfg['seed']!r}")
    if type(t_cfg["micro_batch_size"]) is not int or t_cfg["micro_batch_size"] <= 0:
        raise ValueError(f"micro_batch_size 必须为正整数，当前为: {t_cfg['micro_batch_size']!r}")
    if type(t_cfg["accumulation_steps"]) is not int or t_cfg["accumulation_steps"] <= 0:
        raise ValueError(f"accumulation_steps 必须为正整数，当前为: {t_cfg['accumulation_steps']!r}")
    if type(t_cfg["num_workers"]) is not int or t_cfg["num_workers"] < 0:
        raise ValueError(f"num_workers 必须为非负整数，当前为: {t_cfg['num_workers']!r}")
    if type(t_cfg["epochs"]) is not int or t_cfg["epochs"] <= 0:
        raise ValueError(f"epochs 必须为正整数，当前为: {t_cfg['epochs']!r}")
    if type(t_cfg["warmup_epochs"]) is not int or t_cfg["warmup_epochs"] < 0 or t_cfg["warmup_epochs"] > t_cfg["epochs"]:
        raise ValueError(f"warmup_epochs 必须为非负整数且不超过总 epochs，当前为: {t_cfg['warmup_epochs']!r}")

    for lr_key in ("warmup_start_lr", "peak_lr", "min_lr"):
        val = t_cfg[lr_key]
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"{lr_key} 必须为正有限浮点数，当前为: {val!r}")

    if t_cfg["warmup_start_lr"] > t_cfg["peak_lr"]:
        raise ValueError("warmup_start_lr 不能大于 peak_lr")
    if t_cfg["min_lr"] > t_cfg["peak_lr"]:
        raise ValueError("min_lr 不能大于 peak_lr")

    # betas 严格校验：必须为 2 元有限浮点数序列且位于 (0, 1)
    betas = t_cfg["betas"]
    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise ValueError(f"betas 必须为包含2个元素的列表或元组，当前为: {betas!r}")
    for b_idx, b_val in enumerate(betas):
        if not isinstance(b_val, (int, float)) or isinstance(b_val, bool) or not math.isfinite(b_val) or not (0.0 < b_val < 1.0):
            raise ValueError(f"betas[{b_idx}] 必须在 (0, 1) 开区间内有限数值，当前为: {b_val!r}")

    for flt_param, is_strictly_pos in (("eps", True), ("max_grad_norm", True), ("weight_decay", False)):
        val = t_cfg[flt_param]
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
            raise ValueError(f"{flt_param} 必须为有限数值，当前为: {val!r}")
        if is_strictly_pos and val <= 0:
            raise ValueError(f"{flt_param} 必须为正数，当前为: {val!r}")
        if not is_strictly_pos and val < 0:
            raise ValueError(f"{flt_param} 必须为非负数，当前为: {val!r}")

    if "validation" in cfg:
        val_cfg = cfg["validation"]
        if not isinstance(val_cfg, dict) or set(val_cfg) != {"interval_epochs"}:
            raise ValueError("validation 必须仅包含 interval_epochs。")
        interval = val_cfg["interval_epochs"]
        if type(interval) is not int or interval <= 0:
            raise ValueError("validation.interval_epochs 必须为正整数。")
        if not 0 <= t_cfg["seed"] < 2 ** 63:
            raise ValueError("启用验证时 training.seed 必须在 [0, 2**63) 内。")
        if d_cfg["steps"] != 15 or d_cfg["sf"] != 1 or d_cfg["latent_flag"]:
            raise ValueError("训练中验证要求完整15步、sf=1、latent_flag=False。")

    if "dynamic" in cfg:
        from data_io.dynamic_das_dataset import validate_dynamic_config

        cfg["dynamic"] = validate_dynamic_config(cfg["dynamic"])
        if t_cfg["num_workers"] != 0:
            raise ValueError(
                f"动态训练模式强制要求 training.num_workers == 0，当前为: {t_cfg['num_workers']!r}"
            )

    return cfg


def compute_schedule_lr(
    update_idx: int,
    warmup_steps: int,
    total_steps: int,
    warmup_start_lr: float,
    peak_lr: float,
    min_lr: float,
) -> float:
    """
    计算指定更新序数下的学习率（严格对齐更新序号，消除 Off-by-one 偏移，闭环 F3）。
    update_idx 从 1 开始计数（1 到 total_steps）：
    - update_idx = 1: 精确等于 warmup_start_lr；
    - update_idx = warmup_steps: 精确等于 peak_lr；
    - update_idx = total_steps: 精确等于 min_lr；
    - 预热阶段严格单调增，余弦退火阶段严格单调减。
    """
    if warmup_steps <= 1:
        # 无预热或单步预热边界
        if update_idx <= warmup_steps:
            return peak_lr
    else:
        if update_idx <= warmup_steps:
            ratio = (update_idx - 1) / float(warmup_steps - 1)
            return warmup_start_lr + (peak_lr - warmup_start_lr) * ratio

    if total_steps <= warmup_steps:
        return min_lr

    progress = (update_idx - warmup_steps) / float(total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def validate_buffers(model: torch.nn.Module) -> None:
    """核验模型 buffer 仅为确定性几何掩码与位置编码，杜绝未经审查的 running 统计"""
    allowed_buffers = ("attn_mask", "relative_position_index")
    for name, buf in model.named_buffers():
        basename = name.split(".")[-1]
        if basename not in allowed_buffers:
            raise RuntimeError(
                f"模型中检测到未经审查的非允许 buffer {name!r}。 "
                f"在使用 broadcast_buffers=False 时仅允许确定性几何 buffer {allowed_buffers}。"
            )


def run_training_loop(
    raw_model: torch.nn.Module,
    ddp_model: torch.nn.Module,
    diffusion: Any,
    dataloader: DataLoader,
    sampler: Optional[DistributedSampler],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    diff_cfg: Dict[str, Any],
    training_cfg: Dict[str, Any],
    smoke_test_limit: int,
    total_epochs: int,
    warmup_steps: int,
    total_steps: int,
    is_distributed: bool,
    rank: int,
    world_size: int,
    log_file: Optional[str] = None,
    rank_generator: Optional[torch.Generator] = None,
    start_epoch: int = 0,
    initial_global_step: int = 0,
    initial_samples_processed: int = 0,
    output_dir: Optional[str] = None,
    data_identity: Optional[Dict[str, Any]] = None,
    cfg: Optional[Dict[str, Any]] = None,
    updates_per_epoch: Optional[int] = None,
    validation_data: Optional[Tuple[Any, Any, Any]] = None,
    validation_state: Optional[Dict[str, Any]] = None,
) -> Tuple[int, int, bool]:
    """
    流式有限步训练循环核心函数（可被 CLI 与单元测试直接复用，彻底解决 F2/F5/F7/R008）。
    返回: (global_step, total_samples_processed, reached_target)
    """
    use_cuda_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    accumulation_steps = int(training_cfg["accumulation_steps"])
    micro_batch_size = int(training_cfg["micro_batch_size"])
    max_grad_norm = float(training_cfg["max_grad_norm"])
    warmup_start_lr = float(training_cfg["warmup_start_lr"])
    peak_lr = float(training_cfg["peak_lr"])
    min_lr = float(training_cfg["min_lr"])

    global_step = initial_global_step
    total_samples_processed = initial_samples_processed
    reached_smoke_target = global_step >= smoke_test_limit

    ddp_model.train()
    num_batches_per_epoch = len(dataloader)
    if updates_per_epoch is None:
        updates_per_epoch = math.ceil(num_batches_per_epoch / float(accumulation_steps))

    if rank_generator is None:
        rank_generator = torch.Generator(device="cpu").manual_seed(
            int(training_cfg.get("seed", 20261027)) + 1000 + rank
        )

    dataset_obj = dataloader.dataset
    is_dynamic_dataset = hasattr(dataset_obj, "set_epoch")

    for epoch in range(start_epoch, total_epochs):
        if reached_smoke_target:
            break

        if is_dynamic_dataset:
            epoch_err = None
            plan_hash = None
            try:
                plan_hash = dataset_obj.set_epoch(epoch)
            except Exception as exc:
                if not is_distributed:
                    raise
                epoch_err = f"rank {rank}: {type(exc).__name__}: {exc}"
            if is_distributed:
                plan_reports = [None] * world_size
                dist.all_gather_object(
                    plan_reports,
                    {"rank": rank, "epoch": epoch, "plan_hash": plan_hash, "error": epoch_err},
                )
                errors = [r["error"] for r in plan_reports if r["error"] is not None]
                if errors:
                    raise RuntimeError(f"Epoch {epoch} 动态数据集轮次同步失败: " + "; ".join(errors))
                ref_epoch = plan_reports[0]["epoch"]
                ref_hash = plan_reports[0]["plan_hash"]
                for r in plan_reports[1:]:
                    if r["epoch"] != ref_epoch or r["plan_hash"] != ref_hash:
                        raise RuntimeError(
                            f"Epoch {epoch} 跨卡动态计划哈希不一致: "
                            f"rank 0=({ref_epoch}, {ref_hash}) vs rank {r['rank']}=({r['epoch']}, {r['plan_hash']})"
                        )

        if sampler is not None:
            sampler.set_epoch(epoch)

        if is_distributed and is_dynamic_dataset and sampler is not None:
            local_indices = list(sampler)
            all_rank_indices = [None] * world_size
            dist.all_gather_object(all_rank_indices, local_indices)
            seen_indices = set()
            expected_len = len(dataset_obj)
            for r_idx, idx_list in enumerate(all_rank_indices):
                idx_set = set(idx_list)
                if len(idx_set) != len(idx_list):
                    raise RuntimeError(f"Epoch {epoch} Rank {r_idx} 分片槽位存在重复索引！")
                overlap = seen_indices & idx_set
                if overlap:
                    raise RuntimeError(
                        f"Epoch {epoch} 跨卡分片槽位存在重叠索引（如 {sorted(overlap)[:5]}）！"
                    )
                seen_indices.update(idx_set)
            if len(seen_indices) != expected_len or seen_indices != set(range(expected_len)):
                raise RuntimeError(
                    f"Epoch {epoch} 跨卡分片槽位并集不等于 0..{expected_len - 1} "
                    f"(实际覆盖 {len(seen_indices)} 个)！"
                )

        # 流式微批次遍历：按累积窗口按需迭代，严禁全轮预载为 list (F5)
        batch_iter = iter(dataloader)
        batch_idx = 0

        while batch_idx < num_batches_per_epoch:
            if reached_smoke_target:
                break

            # 计算当前累积窗口大小（处理尾部不足 accumulation_steps 的情况）
            window_batches = min(accumulation_steps, num_batches_per_epoch - batch_idx)
            # 预先获取本窗口的微批次（流式仅缓冲当前窗口的若干批次），数据异常在反传前跨卡同步退出
            fetch_err = None
            curr_window_data = None
            try:
                curr_window_data = [next(batch_iter) for _ in range(window_batches)]
            except Exception as exc:
                if not is_distributed:
                    raise
                fetch_err = f"rank {rank}: {type(exc).__name__}: {exc}"
            if is_distributed:
                fetch_errors = [None] * world_size
                dist.all_gather_object(fetch_errors, fetch_err)
                failed = [e for e in fetch_errors if e is not None]
                if failed:
                    raise RuntimeError(
                        f"Epoch {epoch}, batch_idx {batch_idx} 数据取样异常（已跨卡同步退出）: "
                        + "; ".join(failed)
                    )
            curr_group_local_samples = sum(b["noisy"].shape[0] for b in curr_window_data)

            optimizer.zero_grad(set_to_none=True)
            accum_unscaled_loss_sum = 0.0

            for micro_step_idx, batch in enumerate(curr_window_data):
                is_last_micro_step = (micro_step_idx == (window_batches - 1))

                noisy = batch["noisy"].to(device, dtype=torch.float32)
                clean = batch["clean"].to(device, dtype=torch.float32)
                b_size = noisy.shape[0]

                t = torch.randint(
                    0,
                    diff_cfg["steps"],
                    size=(b_size,),
                    generator=rank_generator,
                    dtype=torch.long,
                ).to(device)

                noise = torch.randn(
                    noisy.shape,
                    generator=rank_generator,
                    dtype=torch.float32,
                ).to(device)

                # DDP no_sync 守卫：仅在窗口最后一步触发反向梯度 AllReduce
                sync_context = (
                    ddp_model.no_sync()
                    if (is_distributed and not is_last_micro_step)
                    else torch.enable_grad()
                )

                with sync_context:
                    if use_cuda_bf16:
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            terms, _, _ = diffusion.training_losses(
                                ddp_model,
                                x_start=clean,
                                y=noisy,
                                t=t,
                                first_stage_model=None,
                                model_kwargs={"lq": noisy},
                                noise=noise,
                            )
                    else:
                        terms, _, _ = diffusion.training_losses(
                            ddp_model,
                            x_start=clean,
                            y=noisy,
                            t=t,
                            first_stage_model=None,
                            model_kwargs={"lq": noisy},
                            noise=noise,
                        )

                    batch_loss = terms["loss"]  # [B]
                    if not torch.isfinite(batch_loss).all():
                        raise RuntimeError(
                            f"Step {global_step}, epoch {epoch}: 检测到非有限 loss 标量值 (NaN/Inf)"
                        )

                    batch_loss_sum = batch_loss.sum()
                    accum_unscaled_loss_sum += batch_loss_sum.item()

                    # 严格按当前累积窗口内本地样本总数进行归一化反向传播
                    loss_for_backward = batch_loss_sum / float(curr_group_local_samples)
                    loss_for_backward.backward()

                total_samples_processed += b_size

            # 窗口累积结束：梯度全局裁剪
            grad_norm = torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(), max_norm=max_grad_norm
            )
            if not torch.isfinite(grad_norm):
                raise RuntimeError(
                    f"Step {global_step}: 梯度范数非有限 (grad_norm={grad_norm})"
                )

            # 更新学习率（按 1-based 更新序数计算，消除 F3 偏移）
            current_lr = compute_schedule_lr(
                update_idx=global_step + 1,
                warmup_steps=warmup_steps,
                total_steps=total_steps,
                warmup_start_lr=warmup_start_lr,
                peak_lr=peak_lr,
                min_lr=min_lr,
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            optimizer.step()

            # 步后参数有限性检查，杜绝 NaN 扩散污染 (F2)
            for p_name, param in raw_model.named_parameters():
                if not torch.isfinite(param).all():
                    raise RuntimeError(
                        f"Step {global_step}: 参数 {p_name} 在 optimizer.step() 更新后出现非有限数值 (NaN/Inf)！"
                    )

            optimizer.zero_grad(set_to_none=True)

            # 聚合多 rank 统计指标并记录
            if is_distributed:
                loss_stat = torch.tensor(
                    [accum_unscaled_loss_sum, float(curr_group_local_samples)],
                    device=device if device.type == "cuda" else torch.device("cpu"),
                    dtype=torch.float64,
                )
                dist.all_reduce(loss_stat, op=dist.ReduceOp.SUM)
                global_loss_sum = loss_stat[0].item()
                global_samples = int(loss_stat[1].item())
                avg_loss = global_loss_sum / max(global_samples, 1)
            else:
                avg_loss = accum_unscaled_loss_sum / max(curr_group_local_samples, 1)
                global_samples = curr_group_local_samples

            if rank == 0 and log_file is not None:
                log_entry = {
                    "global_step": global_step,
                    "update_idx": global_step + 1,
                    "epoch": epoch,
                    "batch_idx": batch_idx,
                    "lr": current_lr,
                    "grad_norm": float(grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm),
                    "mean_loss": avg_loss,
                    "group_samples": global_samples,
                }
                with open(log_file, "a", encoding="utf-8") as lf:
                    lf.write(json.dumps(log_entry) + "\n")

            global_step += 1
            batch_idx += window_batches

            if global_step >= smoke_test_limit:
                reached_smoke_target = True
                break

        # 完整 epoch 结束且梯度清理后保存 checkpoint (R008)
        if batch_idx == num_batches_per_epoch:
            if output_dir is not None:
                if validation_data is not None and (
                    (epoch + 1) % cfg["validation"]["interval_epochs"] == 0
                    or epoch + 1 == total_epochs
                ):
                    val_dataset, _, val_entries = validation_data
                    if rank == 0:
                        print(f"Validation epoch {epoch + 1}: {len(val_dataset)} observations, FP32, full 15-step sampling", flush=True)
                    result = run_validation(
                        raw_model, diffusion, val_dataset, val_entries, device,
                        int(training_cfg["seed"]), rank, world_size,
                    )
                    update_selection(validation_state, result, epoch, global_step)
                local_rng = {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch_cpu": torch.get_rng_state(),
                    "torch_cuda": (torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
                    "rank_generator": (rank_generator.get_state() if rank_generator is not None else None),
                }
                ckpt_target = os.path.join(output_dir, "checkpoints", "last.pt")
                if is_distributed:
                    all_rngs = [None] * world_size
                    dist.all_gather_object(all_rngs, local_rng)
                    save_err = None
                    if rank == 0:
                        try:
                            save_checkpoint(
                                ckpt_path=ckpt_target,
                                raw_model=raw_model,
                                optimizer=optimizer,
                                epoch=epoch,
                                global_step=global_step,
                                total_samples_processed=total_samples_processed,
                                total_epochs=total_epochs,
                                total_steps=total_steps,
                                warmup_steps=warmup_steps,
                                updates_per_epoch=updates_per_epoch,
                                cfg=cfg if cfg is not None else {},
                                training_cfg=training_cfg,
                                world_size=world_size,
                                device=device,
                                use_cuda_bf16=use_cuda_bf16,
                                data_identity=data_identity,
                                rng_states=all_rngs,
                                validation_state=validation_state,
                            )
                        except Exception as e:
                            save_err = str(e)
                    err_list = [save_err]
                    dist.broadcast_object_list(err_list, src=0)
                    if err_list[0] is not None:
                        raise RuntimeError(f"主进程保存 checkpoint 失败: {err_list[0]}")
                else:
                    if rank == 0:
                        save_checkpoint(
                            ckpt_path=ckpt_target,
                            raw_model=raw_model,
                            optimizer=optimizer,
                            epoch=epoch,
                            global_step=global_step,
                            total_samples_processed=total_samples_processed,
                            total_epochs=total_epochs,
                            total_steps=total_steps,
                            warmup_steps=warmup_steps,
                            updates_per_epoch=updates_per_epoch,
                            cfg=cfg if cfg is not None else {},
                            training_cfg=training_cfg,
                            world_size=world_size,
                            device=device,
                            use_cuda_bf16=use_cuda_bf16,
                            data_identity=data_identity,
                            rng_states={0: local_rng},
                            validation_state=validation_state,
                        )

                if validation_state is not None and validation_state["last_result"] is not None:
                    result = validation_state["last_result"]
                    if result["global_step"] == global_step:
                        publication = [None, validation_state.get("best_checkpoint_sha256")]
                        if rank == 0:
                            try:
                                publish_selection(output_dir, validation_state, global_step)
                                publication[1] = validation_state["best_checkpoint_sha256"]
                                print(f"Validation epoch {epoch + 1}: {result['metrics']} | best={validation_state['best']}", flush=True)
                            except Exception as exc:
                                publication[0] = str(exc)
                        if is_distributed:
                            dist.broadcast_object_list(publication, src=0)
                        if publication[0] is not None:
                            raise RuntimeError(f"发布验证与最佳模型失败: {publication[0]}")
                        validation_state["best_checkpoint_sha256"] = publication[1]

    return global_step, total_samples_processed, reached_smoke_target


def main() -> None:
    args = parse_args()
    is_resume = args.resume is not None

    # 1. 严格校验 CLI 参数与输出路径防御 (F1/R008)
    if args.smoke_test is None or args.smoke_test <= 0:
        raise ValueError(f"--smoke-test 必须为大于 0 的正整数，当前输入为: {args.smoke_test}")

    if not os.path.exists(args.config):
        raise FileNotFoundError(f"配置文件未找到: {args.config}")

    output_dir = os.path.abspath(args.output_dir)
    data_dir = os.path.abspath(args.data_dir)

    checkpoint: Optional[Dict[str, Any]] = None
    if is_resume:
        resume_path = os.path.abspath(args.resume)
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"--resume 文件未找到: {args.resume}")
        expected_last = os.path.abspath(os.path.join(output_dir, "checkpoints", "last.pt"))
        if os.path.normcase(os.path.realpath(resume_path)) != os.path.normcase(os.path.realpath(expected_last)):
            raise ValueError(
                f"--resume 路径 ({args.resume}) 必须指向匹配输出目录下的 checkpoints/last.pt ({expected_last})"
            )
        validate_paths(output_dir, data_dir, is_resume=True)
        checkpoint = load_checkpoint(resume_path, device=torch.device("cpu"))
    else:
        validate_paths(output_dir, data_dir, is_resume=False)

    # 2. 读取并严格校验配置 (F4)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg = validate_and_resolve_config(cfg)

    # 3. 分布式探测与硬件能力强校验（拒绝暗降，F4/F6）
    is_distributed = False
    world_size = 1
    rank = 0
    local_rank = 0

    if "WORLD_SIZE" in os.environ and "RANK" in os.environ:
        world_size = int(os.environ["WORLD_SIZE"])
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if world_size > 1:
            is_distributed = True

    device_str = args.device
    if device_str == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CLI 显式指定了 --device cuda，但当前系统没有可用的 CUDA 驱动或设备，拒绝隐式降级为 CPU！")
        if local_rank >= torch.cuda.device_count():
            raise RuntimeError(f"local_rank ({local_rank}) 超出可用 CUDA 设备总数 ({torch.cuda.device_count()})，拒绝启动！")
        torch.cuda.set_device(local_rank)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"CLI 显式指定了 --device cuda，但当前 GPU ({torch.cuda.get_device_name(local_rank)}) 不支持 BF16 原生加速，拒绝隐式降级！")

    if is_distributed:
        if device_str == "cuda":
            if not dist.is_nccl_available():
                raise RuntimeError("分布式 CUDA 训练要求 NCCL 通信后端，当前环境缺失 NCCL，拒绝隐式降级！")
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"

        # 设置显式超时，避免死锁无限挂起 (F6)
        timeout_seconds = 7200 if "validation" in cfg else 60
        dist.init_process_group(backend=backend, timeout=timedelta(seconds=timeout_seconds))
    else:
        if device_str == "cuda":
            device = torch.device("cuda:0")
        else:
            device = torch.device("cpu")

    try:
        # rank 0 创建输出目录，若失败则将错误广播给各 rank 统一安全退出，消除死锁 (F6/P1)
        dir_err = None
        if rank == 0:
            try:
                os.makedirs(output_dir, exist_ok=is_resume)
                os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)
            except Exception as e:
                dir_err = str(e)

        if is_distributed:
            err_list = [dir_err]
            dist.broadcast_object_list(err_list, src=0)
            if err_list[0] is not None:
                raise RuntimeError(f"主进程创建输出目录失败: {err_list[0]}")
        elif dir_err is not None:
            raise RuntimeError(f"创建输出目录失败: {dir_err}")

        # 4. 随机数种子初始化与 generator 准备 (R008: 仅非恢复时全量初始化种子)
        training_cfg = cfg["training"]
        base_seed = int(training_cfg["seed"])

        if not is_resume:
            random.seed(base_seed)
            np.random.seed(base_seed)
            torch.manual_seed(base_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(base_seed)
            rank_generator = torch.Generator(device="cpu").manual_seed(base_seed + 1000 + rank)
        else:
            rank_generator = torch.Generator(device="cpu")

        # 5. 构建数据集与数据规格校验 (在 DDP 构造前完成，修复 F6/P1 dataset.H/W 缺陷)
        model_cfg = cfg["model"]
        expected_hw = tuple(model_cfg["input_size"]) if model_cfg.get("input_size") is not None else None
        is_dynamic = "dynamic" in cfg
        if is_dynamic:
            ds_err = None
            dataset = None
            data_id = None
            try:
                from data_io.dynamic_das_dataset import DynamicTrainDataset

                dataset = DynamicTrainDataset(
                    data_dir=data_dir,
                    dynamic_cfg=cfg["dynamic"],
                    total_epochs=int(training_cfg["epochs"]),
                    expected_hw=expected_hw,
                )
                data_id = compute_data_identity(data_dir, dataset)
            except Exception as exc:
                if not is_distributed:
                    raise
                ds_err = f"rank {rank}: {type(exc).__name__}: {exc}"
            if is_distributed:
                ds_errors = [None] * world_size
                dist.all_gather_object(ds_errors, ds_err)
                failed = [e for e in ds_errors if e is not None]
                if failed:
                    raise RuntimeError("动态数据集初始化失败: " + "; ".join(failed))
            dataset_len = len(dataset)
        else:
            dataset = PairDataset(data_dir=data_dir, split="train", expected_hw=expected_hw)
            dataset_len = len(dataset)
            data_id = compute_data_identity(data_dir, dataset)

        if is_resume:
            assert checkpoint is not None
            use_cuda_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
            resume_err = None
            try:
                validate_resume_checkpoint(
                    checkpoint=checkpoint,
                    cfg=cfg,
                    data_identity=data_id,
                    world_size=world_size,
                    device_str=device_str,
                    smoke_test_limit=args.smoke_test,
                    use_cuda_bf16=use_cuda_bf16,
                )
            except Exception as exc:
                if not is_distributed:
                    raise
                resume_err = f"rank {rank}: {type(exc).__name__}: {exc}"
            if is_distributed:
                resume_errors = [None] * world_size
                dist.all_gather_object(resume_errors, resume_err)
                failed = [e for e in resume_errors if e is not None]
                if failed:
                    raise ValueError("恢复前校验失败: " + "; ".join(failed))

        validation_data = None
        validation_state = None
        val_error = None
        if "validation" in cfg:
            try:
                validation_data = prepare_validation(data_dir, expected_hw)
                val_identity = validation_data[1]
                if is_resume:
                    validation_state = checkpoint.get("validation_state")
                    if validation_state is None or validation_state.get("data_identity") != val_identity:
                        raise ValueError("验证集身份与 checkpoint 不一致或缺少选模状态。")
                    if rank == 0:
                        publish_selection(output_dir, validation_state, checkpoint["global_step"])
                else:
                    validation_state = {
                        "data_identity": val_identity, "best": None,
                        "best_checkpoint_sha256": None, "last_result": None,
                    }
            except Exception as exc:
                val_error = f"rank {rank}: {type(exc).__name__}: {exc}"
            errors = [val_error]
            if is_distributed:
                errors = [None] * world_size
                dist.all_gather_object(errors, val_error)
            if any(error is not None for error in errors):
                raise ValueError(f"验证初始化/恢复失败: {errors}")
            if is_distributed:
                states = [validation_state if rank == 0 else None]
                dist.broadcast_object_list(states, src=0)
                validation_state = states[0]

        if dataset_len % world_size != 0:
            raise ValueError(
                f"数据集样本数 ({dataset_len}) 无法被 world_size ({world_size}) 整除，"
                f"为保证严格无重叠无遗漏的等长窗口，请核实数据或卡数。"
            )
        if is_dynamic:
            probe_err = None
            sample_0 = None
            try:
                dataset.set_epoch(0)
                sample_0 = dataset[0]
            except Exception as exc:
                if not is_distributed:
                    raise
                probe_err = f"rank {rank}: {type(exc).__name__}: {exc}"
            if is_distributed:
                probe_errors = [None] * world_size
                dist.all_gather_object(probe_errors, probe_err)
                failed = [e for e in probe_errors if e is not None]
                if failed:
                    raise RuntimeError("动态样本探测失败: " + "; ".join(failed))
        else:
            sample_0 = dataset[0]
        data_hw = (sample_0["noisy"].shape[-2], sample_0["noisy"].shape[-1])

        # 6. 构建模型、核验 Buffer 并初始化扩散器
        model = UNetModelSwin(**model_cfg)
        model.to(device)

        # 严格核验 Buffer
        validate_buffers(model)
        buf_before = {b_name: b_val.clone() for b_name, b_val in model.named_buffers()}

        diff_cfg = cfg["diffusion"]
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

        if is_distributed:
            # 跨 rank 配置、数据规格及 buffer 严格一致性核对（在 DDP 构造前完成，F6/P1）
            local_rank_info = {
                "rank": rank,
                "model_cfg": model_cfg,
                "diffusion_cfg": diff_cfg,
                "training_cfg": training_cfg,
                "dynamic_cfg": cfg.get("dynamic"),
                "data_identity": data_id if is_dynamic else None,
                "dataset_len": dataset_len,
                "data_hw": data_hw,
                "validation_identity": validation_data[1] if validation_data is not None else None,
                "buffer_info": {
                    b_name: {
                        "dtype": str(buf.dtype),
                        "shape": list(buf.shape),
                        "digest": compute_buffer_digest(buf),
                    }
                    for b_name, buf in buf_before.items()
                },
            }
            all_rank_info = [None] * world_size
            dist.all_gather_object(all_rank_info, local_rank_info)
            for r_idx, r_info in enumerate(all_rank_info):
                if r_info["model_cfg"] != local_rank_info["model_cfg"]:
                    raise ValueError(f"Rank {r_idx} 与 Rank {rank} 的 model 配置不匹配！")
                if r_info["diffusion_cfg"] != local_rank_info["diffusion_cfg"]:
                    raise ValueError(f"Rank {r_idx} 与 Rank {rank} 的 diffusion 配置不匹配！")
                if r_info["training_cfg"] != local_rank_info["training_cfg"]:
                    raise ValueError(f"Rank {r_idx} 与 Rank {rank} 的 training 配置不匹配！")
                if r_info["dynamic_cfg"] != local_rank_info["dynamic_cfg"]:
                    raise ValueError(f"Rank {r_idx} 与 Rank {rank} 的 dynamic 配置不匹配！")
                if is_dynamic and r_info["data_identity"] != local_rank_info["data_identity"]:
                    raise ValueError(f"Rank {r_idx} 与 Rank {rank} 的动态数据身份不一致！")
                if r_info["dataset_len"] != local_rank_info["dataset_len"]:
                    raise ValueError(f"Rank {r_idx} 与 Rank {rank} 的样本总数不匹配: {r_info['dataset_len']} vs {local_rank_info['dataset_len']}！")
                if r_info["validation_identity"] != local_rank_info["validation_identity"]:
                    raise ValueError(f"Rank {r_idx} 的验证集身份与当前 rank 不一致！")
                if r_info["data_hw"] != local_rank_info["data_hw"]:
                    raise ValueError(f"Rank {r_idx} 与 Rank {rank} 的数据规格不一致: {r_info['data_hw']} vs {local_rank_info['data_hw']}！")
                if r_info["buffer_info"] != local_rank_info["buffer_info"]:
                    raise RuntimeError(f"Rank {r_idx} 与 Rank {rank} 的 Buffer 规格或内容摘要不一致！")

        raw_model = model
        if is_distributed:
            ddp_model = DDP(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                broadcast_buffers=False,
            )
        else:
            ddp_model = model

        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=base_seed,
            drop_last=False,
        )

        micro_batch_size = int(training_cfg["micro_batch_size"])
        accumulation_steps = int(training_cfg["accumulation_steps"])
        num_workers = int(training_cfg["num_workers"])

        dataloader = DataLoader(
            dataset,
            batch_size=micro_batch_size,
            sampler=sampler,
            num_workers=num_workers,
            drop_last=False,
        )

        # 7. 计算学习率预算与有效步数上界拦截 (F2)
        samples_per_rank = dataset_len // world_size
        samples_per_update = micro_batch_size * accumulation_steps
        updates_per_epoch = math.ceil(samples_per_rank / float(samples_per_update))

        total_epochs = int(training_cfg["epochs"])
        warmup_epochs = int(training_cfg["warmup_epochs"])

        total_steps = total_epochs * updates_per_epoch
        warmup_steps = warmup_epochs * updates_per_epoch

        # 显式步数上界拒绝 (F2)
        if not is_resume and args.smoke_test > total_steps:
            raise ValueError(
                f"--smoke-test 请求的更新步数 ({args.smoke_test}) 超过了当前配置在 {total_epochs} 个 epochs 下的总可用步数 ({total_steps})！"
            )

        optimizer = torch.optim.AdamW(
            raw_model.parameters(),
            lr=float(training_cfg["warmup_start_lr"]),
            betas=tuple(training_cfg["betas"]),
            eps=float(training_cfg["eps"]),
            weight_decay=float(training_cfg["weight_decay"]),
        )

        if is_resume:
            assert checkpoint is not None
            # 恢复模型权重
            raw_model.load_state_dict(checkpoint["model"])
            # 恢复优化器动量与状态，并将优化器张量放置到对应 device
            optimizer.load_state_dict(checkpoint["optimizer"])
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(device)

            # 恢复对应 rank 的 RNG 状态 (R008)
            all_rngs = checkpoint["rng_states"]
            if isinstance(all_rngs, dict):
                rank_rng = all_rngs.get(rank, all_rngs.get(str(rank)))
            elif isinstance(all_rngs, list):
                rank_rng = all_rngs[rank]
            else:
                rank_rng = all_rngs

            random.setstate(rank_rng["python"])
            np.random.set_state(rank_rng["numpy"])
            torch.set_rng_state(rank_rng["torch_cpu"])
            if device.type == "cuda" and rank_rng.get("torch_cuda") is not None:
                torch.cuda.set_rng_state(rank_rng["torch_cuda"], device)
            rank_generator.set_state(rank_rng["rank_generator"])

            start_epoch = int(checkpoint["next_epoch"])
            initial_global_step = int(checkpoint["global_step"])
            initial_samples_processed = int(checkpoint["total_samples_processed"])
        else:
            start_epoch = 0
            initial_global_step = 0
            initial_samples_processed = 0

        if not is_resume:
            setup_err = None
            if rank == 0:
                try:
                    resolved_payload = {
                        "cli": vars(args),
                        "initialization": "random",
                        "world_size": world_size,
                        "device": str(device),
                        "total_steps": total_steps,
                        "warmup_steps": warmup_steps,
                        "updates_per_epoch": updates_per_epoch,
                        "data_identity": data_id,
                        "validation_data_identity": validation_data[1] if validation_data is not None else None,
                        "config": cfg,
                    }
                    if is_dynamic:
                        audit_files = dataset.export_schedule_audit(output_dir)
                        resolved_payload["dynamic_audit_files"] = audit_files
                    resolved_cfg_path = os.path.join(output_dir, "resolved_config.json")
                    tmp_cfg_path = resolved_cfg_path + ".tmp"
                    with open(tmp_cfg_path, "w", encoding="utf-8") as f:
                        json.dump(resolved_payload, f, indent=2)
                    os.replace(tmp_cfg_path, resolved_cfg_path)
                except Exception as exc:
                    if not is_distributed:
                        raise
                    setup_err = f"{type(exc).__name__}: {exc}"
            if is_distributed:
                err_list = [setup_err]
                dist.broadcast_object_list(err_list, src=0)
                if err_list[0] is not None:
                    raise RuntimeError(f"主进程写入解析配置或导出动态排表审计失败: {err_list[0]}")

        log_file = os.path.join(output_dir, "training_log.jsonl") if rank == 0 else None
        if is_resume:
            log_err = None
            if rank == 0 and log_file is not None:
                try:
                    uncommitted_step_records = 0
                    if os.path.exists(log_file):
                        uncommitted_step_records = _reconcile_training_log_on_resume(
                            log_file, initial_global_step
                        )
                    resume_header = {
                        "event": "resume",
                        "parent_checkpoint": args.resume,
                        "start_epoch": start_epoch,
                        "start_global_step": initial_global_step,
                        "committed_global_step": initial_global_step,
                        "uncommitted_step_records_retained": uncommitted_step_records,
                        "target_smoke_steps": args.smoke_test,
                    }
                    with open(log_file, "a", encoding="utf-8") as lf:
                        lf.write(json.dumps(resume_header) + "\n")
                except Exception as exc:
                    if not is_distributed:
                        raise
                    log_err = f"{type(exc).__name__}: {exc}"
            if is_distributed:
                err_list = [log_err]
                dist.broadcast_object_list(err_list, src=0)
                if err_list[0] is not None:
                    raise RuntimeError(f"主进程校验或写入训练恢复日志失败: {err_list[0]}")

        # 8. 执行流式训练循环
        global_step, total_samples, reached_target = run_training_loop(
            raw_model=raw_model,
            ddp_model=ddp_model,
            diffusion=diffusion,
            dataloader=dataloader,
            sampler=sampler,
            optimizer=optimizer,
            device=device,
            diff_cfg=diff_cfg,
            training_cfg=training_cfg,
            smoke_test_limit=args.smoke_test,
            total_epochs=total_epochs,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            is_distributed=is_distributed,
            rank=rank,
            world_size=world_size,
            log_file=log_file,
            rank_generator=rank_generator,
            start_epoch=start_epoch,
            initial_global_step=initial_global_step,
            initial_samples_processed=initial_samples_processed,
            output_dir=output_dir,
            data_identity=data_id,
            cfg=cfg,
            updates_per_epoch=updates_per_epoch,
            validation_data=validation_data,
            validation_state=validation_state,
        )

        # 训练后 Buffer 不变性核验 (F6/P1)
        for b_name, b_val in raw_model.named_buffers():
            if b_name in buf_before:
                if not torch.equal(buf_before[b_name], b_val):
                    raise RuntimeError(f"Buffer {b_name} 在训练期间被修改，破坏了几何确定性不变性！")

        # 9. 记录 smoke_result.json（根据 reached_target 精确判定状态，区分本地与全局样本计数，F2/F6/R008）
        if is_distributed:
            rank_reports = [None] * world_size
            dist.all_gather_object(rank_reports, {
                "rank": rank,
                "samples_processed": total_samples,
                "reached_target": reached_target,
                "global_step": global_step,
            })
            global_total_samples = sum(item["samples_processed"] for item in rank_reports)
        else:
            rank_reports = [{
                "rank": 0,
                "samples_processed": total_samples,
                "reached_target": reached_target,
                "global_step": global_step,
            }]
            global_total_samples = total_samples

        if rank == 0:
            smoke_result_path = os.path.join(output_dir, "smoke_result.json")
            result_payload = {
                "status": "completed" if reached_target else "aborted",
                "global_step": global_step,
                "target_smoke_steps": args.smoke_test,
                "local_samples_processed": total_samples,
                "global_samples_processed": global_total_samples,
                "rank_states": rank_reports,
                "world_size": world_size,
                "device": str(device),
                "use_cuda_bf16": (device.type == "cuda" and torch.cuda.is_bf16_supported()),
                "initialization": "resume" if is_resume else "random",
                "is_resume": is_resume,
                "parent_checkpoint": args.resume if is_resume else None,
                "data_identity": data_id,
                "validation_state": validation_state,
            }
            tmp_smoke = smoke_result_path + ".tmp"
            with open(tmp_smoke, "w", encoding="utf-8") as f:
                json.dump(result_payload, f, indent=2)
            os.replace(tmp_smoke, smoke_result_path)

    finally:
        # 无论正常或异常，必定销毁进程组，绝不残留死锁 (F6)
        if is_distributed:
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    main()
