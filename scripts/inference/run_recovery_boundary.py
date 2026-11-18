"""E001 recovery boundary input preparation and scheduler runner.

Subcommands:
1. prepare: Prepares all 8 input alphas in float32 without modifying source arrays.
2. run: Executes evaluate_das per alpha, monitors time budget, computes metrics,
        dynamically adds candidate alphas, and triggers final analysis upon completion.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.analysis.analyze_recovery_boundary import (
    compute_window_metrics_for_arrays,
    evaluate_candidate_alphas,
    load_metrics_csv,
    merge_metrics,
    run_analysis,
    save_metrics_csv,
    validate_metrics_primary_keys,
)
from scripts.preparation.prepare_control_inputs import digest

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPO_ROOT


def save_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(path)


def get_git_head(repo_root: Path) -> str:
    """Resolve current git HEAD commit hash without spawning subprocesses."""
    git_entry = repo_root / ".git"
    if not git_entry.exists():
        return "unknown"

    git_dir: Path
    if git_entry.is_file():
        content = git_entry.read_text(encoding="utf-8").strip()
        if not content.startswith("gitdir:"):
            return "unknown"
        raw_git_dir = content.split(":", 1)[1].strip()
        git_dir = Path(raw_git_dir)
        if not git_dir.is_absolute():
            git_dir = (repo_root / git_dir).resolve()
    else:
        git_dir = git_entry

    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return "unknown"
    head_text = head_file.read_text(encoding="utf-8").strip()
    if not head_text.startswith("ref:"):
        return head_text if head_text else "unknown"

    ref_name = head_text.split(":", 1)[1].strip()
    ref_file = git_dir / ref_name
    if ref_file.is_file():
        return ref_file.read_text(encoding="utf-8").strip()

    common_dir = git_dir
    commondir_file = git_dir / "commondir"
    if commondir_file.is_file():
        raw_common = commondir_file.read_text(encoding="utf-8").strip()
        common_dir = Path(raw_common)
        if not common_dir.is_absolute():
            common_dir = (git_dir / common_dir).resolve()

    common_ref = common_dir / ref_name
    if common_ref.is_file():
        return common_ref.read_text(encoding="utf-8").strip()

    packed_refs = common_dir / "packed-refs"
    if packed_refs.is_file():
        for line in packed_refs.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("^"):
                continue
            parts = line.split(" ", 1)
            if len(parts) == 2 and parts[1].strip() == ref_name:
                return parts[0].strip()

    return "unknown"


def _resolve_eval_artifact_path(case_output_dir: Path, eval_res: Dict[str, Any], key: str) -> Path:
    raw = eval_res.get(key)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"evaluation_results.json missing required artifact key: {key}")
    p = Path(raw)
    if not p.is_absolute():
        p = case_output_dir / p
    return p


def _validate_and_load_case_outputs(
    case_input_dir: Path,
    case_output_dir: Path,
    eval_json_p: Path,
    expected_shape: Tuple[int, ...],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Path]]:
    """Validate evaluator JSON and all four saved arrays against prepared inputs/targets."""
    if not eval_json_p.exists():
        raise FileNotFoundError(f"Missing evaluation results JSON: {eval_json_p}")

    eval_res = json.loads(eval_json_p.read_text(encoding="utf-8"))
    if eval_res.get("status") != "completed":
        raise ValueError(f"Evaluator status is not completed: {eval_res.get('status')!r}")

    required_keys = ("inputs_path", "targets_path", "predictions_path", "absolute_errors_path")
    artifact_paths: Dict[str, Path] = {}
    for key in required_keys:
        art_path = _resolve_eval_artifact_path(case_output_dir, eval_res, key)
        if not art_path.is_file():
            raise FileNotFoundError(f"Missing evaluator output array for {key}: {art_path}")
        artifact_paths[key] = art_path

    prep_inputs = np.load(case_input_dir / "test_x.npy", allow_pickle=False)
    prep_targets = np.load(case_input_dir / "test_y.npy", allow_pickle=False)
    saved_inputs = np.load(artifact_paths["inputs_path"], allow_pickle=False)
    saved_targets = np.load(artifact_paths["targets_path"], allow_pickle=False)
    saved_preds = np.load(artifact_paths["predictions_path"], allow_pickle=False)
    saved_abs_err = np.load(artifact_paths["absolute_errors_path"], allow_pickle=False)

    for label, arr in (
        ("prepared inputs", prep_inputs),
        ("prepared targets", prep_targets),
        ("saved inputs", saved_inputs),
        ("saved targets", saved_targets),
        ("saved predictions", saved_preds),
        ("saved absolute_errors", saved_abs_err),
    ):
        if tuple(arr.shape) != expected_shape:
            raise ValueError(
                f"Shape mismatch for {label}: expected {expected_shape}, got {tuple(arr.shape)}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values (NaN or Inf) found in {label}.")

    if not np.array_equal(saved_inputs, prep_inputs):
        raise ValueError("Saved inputs array does not match prepared test_x.npy.")
    if not np.array_equal(saved_targets, prep_targets):
        raise ValueError("Saved targets array does not match prepared test_y.npy.")
    if np.any(saved_abs_err < 0):
        raise ValueError("Saved absolute_errors array contains negative values.")

    del prep_inputs, prep_targets, saved_abs_err
    return saved_inputs, saved_targets, saved_preds, artifact_paths


def format_alpha_folder(alpha: float) -> str:
    # 0.625 -> "alpha_0p625", 2.0 -> "alpha_2", 1.5 -> "alpha_1p5"
    s = f"{alpha:.6f}".rstrip("0").rstrip(".")
    return "alpha_" + s.replace(".", "p")


def prepare_inputs(config_path: Path, output_dir: Path) -> Dict[str, Any]:
    config_path = Path(config_path).resolve()
    output_dir = Path(output_dir).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    ds_cfg = config["dataset"]
    data_dir = (ROOT / ds_cfg["data_dir"]).resolve()

    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    if output_dir.is_relative_to(data_dir):
        raise ValueError("Output directory must be outside the source data directory.")

    src_paths = [data_dir / f"test_{k}.npy" for k in ("x", "y")]
    for p in src_paths:
        if not p.exists():
            raise FileNotFoundError(f"Source file not found: {p}")

    # Load arrays as read-only mmap
    x_raw, y_raw = (np.load(p, mmap_mode="r", allow_pickle=False) for p in src_paths)
    if x_raw.shape != y_raw.shape or y_raw.ndim != 3 or y_raw.shape[0] == 0:
        raise ValueError(f"Expected matching nonempty 3D arrays, got x={x_raw.shape}, y={y_raw.shape}")
    if y_raw.shape[1:] != (128, 4096):
        raise ValueError(f"Expected array shape (*, 128, 4096), got {y_raw.shape}")
    if x_raw.dtype != np.float16 or y_raw.dtype != np.float16:
        raise ValueError(f"Expected float16 source arrays, got x={x_raw.dtype}, y={y_raw.dtype}")
    if not np.isfinite(x_raw).all() or not np.isfinite(y_raw).all():
        raise ValueError("Source arrays contain NaN or Inf.")

    source_hashes = {str(p): digest(p) for p in src_paths}
    ssim_data_range = float(y_raw.max()) - float(y_raw.min())
    if ssim_data_range <= 0:
        raise ValueError("Clean source must have positive SSIM data range.")

    # Determine unique set of alphas to prepare (mandatory + candidates)
    q_cfg = config.get("queue", {})
    all_alphas: List[float] = sorted(
        list(set(q_cfg.get("mandatory_alphas", [2.0, 0.625, 4.0, 0.375]) + q_cfg.get("candidate_pool", [1.5, 3.0, 6.0, 8.0])))
    )

    output_dir.mkdir(parents=True)
    cases = []

    for alpha in all_alphas:
        folder_name = format_alpha_folder(alpha)
        case_dir = output_dir / folder_name
        case_dir.mkdir(parents=True)

        inputs_mmap = np.lib.format.open_memmap(
            case_dir / "test_x.npy", mode="w+", dtype=np.float32, shape=y_raw.shape
        )
        targets_mmap = np.lib.format.open_memmap(
            case_dir / "test_y.npy", mode="w+", dtype=np.float32, shape=y_raw.shape
        )

        for i in range(len(y_raw)):
            signal = y_raw[i].astype(np.float32)
            noise = x_raw[i].astype(np.float32) - signal
            inputs_mmap[i] = signal + np.float32(alpha) * noise
            targets_mmap[i] = signal

        inputs_mmap.flush()
        targets_mmap.flush()
        del inputs_mmap, targets_mmap

        # Verification of written arrays
        ver_x, ver_y = (np.load(case_dir / f"test_{k}.npy", mmap_mode="r", allow_pickle=False) for k in ("x", "y"))
        assert ver_x.shape == y_raw.shape and ver_y.shape == y_raw.shape
        assert ver_x.dtype == np.float32 and ver_y.dtype == np.float32
        assert np.isfinite(ver_x).all() and np.isfinite(ver_y).all()

        for i in range(len(y_raw)):
            s_exp = y_raw[i].astype(np.float32)
            n_exp = x_raw[i].astype(np.float32) - s_exp
            np.testing.assert_array_equal(ver_y[i], s_exp)
            np.testing.assert_array_equal(ver_x[i], s_exp + np.float32(alpha) * n_exp)

        cases.append({
            "alpha": float(alpha),
            "folder": folder_name,
            "files": {
                "test_x.npy": digest(case_dir / "test_x.npy"),
                "test_y.npy": digest(case_dir / "test_y.npy"),
            },
        })

    # Verify source array hashes unchanged
    assert source_hashes == {str(p): digest(p) for p in src_paths}

    prep_record = {
        "status": "completed",
        "created_at": datetime.datetime.now().isoformat(),
        "experiment_id": config.get("experiment_id", "E001"),
        "config_path": str(config_path),
        "config": config,
        "source_sha256": source_hashes,
        "preparation_code_sha256": digest(Path(__file__)),
        "shape": list(y_raw.shape),
        "dtype": "float32",
        "original_sample_indices": list(range(len(y_raw))),
        "formula": "S=float32(Y); N=float32(X)-S; input=S+float32(alpha)*N; target=S",
        "normalization": "original paired scale; no rescaling or clipping",
        "ssim_data_range": ssim_data_range,
        "cases": cases,
    }

    save_json_atomic(output_dir / "preparation.json", prep_record)
    return prep_record


def run_scheduler(
    config_path: Path,
    prepared_dir: Path,
    output_dir: Path,
    budget_minutes: Optional[float] = None,
) -> Dict[str, Any]:
    start_monotonic = time.monotonic()
    start_dt = datetime.datetime.now()
    start_iso = start_dt.isoformat()

    config_path = Path(config_path).resolve()
    prepared_dir = Path(prepared_dir).resolve()
    output_dir = Path(output_dir).resolve()

    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    if output_dir.is_relative_to(prepared_dir):
        raise ValueError("Output directory must be outside prepared data directory.")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    effective_config = copy.deepcopy(config)
    prep_json_path = prepared_dir / "preparation.json"
    prep_meta = json.loads(prep_json_path.read_text(encoding="utf-8"))
    prep_json_sha = digest(prep_json_path)

    # 1. Verify prep metadata and configuration consistency
    if prep_meta.get("status") != "completed":
        raise ValueError(f"Prepared data status is not completed: {prep_meta.get('status')}")
    if prep_meta.get("shape") != effective_config.get("dataset", {}).get("shape"):
        raise ValueError(
            f"Shape mismatch: prep={prep_meta.get('shape')} vs config={effective_config.get('dataset', {}).get('shape')}"
        )
    expected_shape = tuple(int(dim) for dim in prep_meta["shape"])
    expected_formula = "S=float32(Y); N=float32(X)-S; input=S+float32(alpha)*N; target=S"
    if prep_meta.get("formula") != expected_formula:
        raise ValueError(f"Formula mismatch: prep={prep_meta.get('formula')}")

    # Load historical run.json to enforce common source arrays & checkpoint alignment
    hist_cfg = effective_config.get("historical_results", {})
    hist_run_raw = hist_cfg.get("run_json", "outputs/noise_amplitude_sweep_all36_20261113/run.json")
    hist_run_p = Path(hist_run_raw)
    if not hist_run_p.is_absolute():
        hist_run_p = (ROOT / hist_run_p).resolve()
    if not hist_run_p.exists():
        raise FileNotFoundError(f"Historical run.json not found for source alignment: {hist_run_p}")
    hist_run = json.loads(hist_run_p.read_text(encoding="utf-8"))
    hist_run_sha = digest(hist_run_p)

    hist_src_hashes: Dict[str, str] = {}
    for k, v in hist_run.get("source_sha256", {}).items():
        fname = Path(k.replace("\\", "/")).name
        if fname in ("test_x.npy", "test_y.npy"):
            hist_src_hashes[fname] = v
    for name in ("test_x.npy", "test_y.npy"):
        if name not in hist_src_hashes:
            raise ValueError(f"Historical run.json {hist_run_p} missing source_sha256 entry for {name}")

    hist_ckpt_sha = hist_run.get("checkpoint_sha256")
    if not hist_ckpt_sha:
        raise ValueError(f"Historical run.json {hist_run_p} missing checkpoint_sha256")

    # 2. Verify source arrays integrity AND alignment with both preparation.json and historical run.json
    ds_cfg = effective_config.get("dataset", {})
    src_data_dir = (ROOT / ds_cfg.get("data_dir", "DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/dataset")).resolve()
    verified_source_hashes: Dict[str, str] = {}
    for name in ("test_x.npy", "test_y.npy"):
        p = src_data_dir / name
        if not p.exists():
            raise FileNotFoundError(f"Source array not found: {p}")
        actual_src_h = digest(p)

        p_str = str(p)
        expected_prep_h = prep_meta.get("source_sha256", {}).get(p_str)
        if not expected_prep_h:
            for k, v in prep_meta.get("source_sha256", {}).items():
                if Path(k.replace("\\", "/")).name == name:
                    expected_prep_h = v
                    break
        if not expected_prep_h:
            raise ValueError(f"preparation.json missing source_sha256 entry for {name}")
        if actual_src_h != expected_prep_h:
            raise ValueError(f"Source array SHA-256 mismatch with preparation.json for {p}: actual {actual_src_h} != {expected_prep_h}")
        if actual_src_h != hist_src_hashes[name]:
            raise ValueError(
                f"Source array SHA-256 mismatch with historical run.json ({hist_run_p}) for {name}: "
                f"current {actual_src_h} != historical {hist_src_hashes[name]}"
            )
        verified_source_hashes[name] = actual_src_h

    # 3. Verify all prepared cases files exist and match hashes
    for c in prep_meta.get("cases", []):
        c_folder = prepared_dir / c["folder"]
        for fname, expected_hash in c.get("files", {}).items():
            fpath = c_folder / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Prepared file missing: {fpath}")
            actual_f_hash = digest(fpath)
            if actual_f_hash != expected_hash:
                raise ValueError(f"Prepared file SHA-256 corrupted: {fpath}: actual {actual_f_hash} != {expected_hash}")

    # 4. Verify checkpoint existence and SHA-256 against config, validation record, and historical run.json
    ckpt_cfg = effective_config.get("checkpoint", {})
    ckpt_path = (ROOT / ckpt_cfg["path"]).resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    actual_ckpt_hash = digest(ckpt_path)
    if actual_ckpt_hash != hist_ckpt_sha:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch with historical run.json ({hist_run_p}): "
            f"actual {actual_ckpt_hash} != historical {hist_ckpt_sha}"
        )
    if "sha256" in ckpt_cfg:
        if actual_ckpt_hash != ckpt_cfg["sha256"]:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch: actual {actual_ckpt_hash} != expected {ckpt_cfg['sha256']}"
            )
    if "validation_record" in ckpt_cfg:
        val_rec_p = (ROOT / ckpt_cfg["validation_record"]).resolve()
        if val_rec_p.exists():
            val_meta = json.loads(val_rec_p.read_text(encoding="utf-8"))
            if "sha256" in val_meta and actual_ckpt_hash != val_meta["sha256"]:
                raise ValueError(f"Checkpoint SHA-256 mismatch with validation record {val_rec_p}")

    # Verify historical valid analysis
    hist_analysis_p = (ROOT / hist_cfg["analysis_json"]).resolve()
    if not hist_analysis_p.exists():
        raise FileNotFoundError(f"Historical analysis JSON not found: {hist_analysis_p}")
    hist_analysis = json.loads(hist_analysis_p.read_text(encoding="utf-8"))
    if not (hist_analysis.get("status") == "completed" and hist_analysis.get("conclusions_valid") is True):
        raise ValueError("Historical analysis is not marked as completed and conclusions_valid=true.")
    hist_analysis_sha = digest(hist_analysis_p)

    # Time budget calculations and effective snapshot recording (T01)
    budget_cfg = effective_config.setdefault("budget", {})
    total_budget_m = float(
        budget_minutes if budget_minutes is not None else budget_cfg.get("total_budget_minutes", 240.0)
    )
    if total_budget_m <= 0:
        raise ValueError(f"total_budget_minutes must be positive, got {total_budget_m}")
    if budget_minutes is not None:
        budget_cfg["total_budget_minutes"] = total_budget_m

    reserve_m = float(budget_cfg.get("analysis_reserve_minutes", 45.0))
    default_est_m = float(budget_cfg.get("first_alpha_estimate_minutes", 22.0))
    safety_mult = float(budget_cfg.get("cycle_safety_multiplier", 1.25))

    budget_seconds = total_budget_m * 60.0
    reserve_seconds = reserve_m * 60.0
    deadline_monotonic = start_monotonic + budget_seconds - reserve_seconds
    deadline_iso = (start_dt + datetime.timedelta(seconds=budget_seconds - reserve_seconds)).isoformat()

    # Queue rules
    queue_cfg = effective_config.get("queue", {})
    mandatory_queue = [float(a) for a in queue_cfg.get("mandatory_alphas", [2.0, 0.625, 4.0, 0.375])]
    candidate_pool = [float(a) for a in queue_cfg.get("candidate_pool", [1.5, 3.0, 6.0, 8.0])]
    candidate_intervals = queue_cfg.get("candidate_intervals", {})
    probe_alpha = float(queue_cfg.get("probe_alpha", 8.0))
    probe_trigger_alpha = float(queue_cfg.get("probe_trigger_alpha", 4.0))
    max_total_new = int(queue_cfg.get("max_total_new_alphas", 8))
    max_additional = int(queue_cfg.get("max_additional_alphas", 4))

    tested_alphas: List[float] = [float(a) for a in hist_cfg.get("historical_alphas", [0, 0.125, 0.25, 0.5, 0.75, 1.0])]
    completed_cases: List[Dict[str, Any]] = []
    executed_alphas: List[float] = []
    cycle_durations: List[float] = []
    addition_reasons: List[Dict[str, Any]] = []

    # Load historical rows for candidate evaluation
    cond_csv_p = (ROOT / hist_cfg["conditions_csv"]).resolve()
    cond_csv_sha = digest(cond_csv_p) if cond_csv_p.exists() else None
    current_merged_rows: List[Dict[str, Any]] = []
    if cond_csv_p.exists():
        current_merged_rows = load_metrics_csv(cond_csv_p)
        expected_sample_indices = list(range(int(expected_shape[0])))
        expected_regions = [str(k) for k in effective_config["windows"].keys()]
        validate_metrics_primary_keys(
            rows=current_merged_rows,
            expected_alphas=tested_alphas,
            expected_regions=expected_regions,
            expected_sample_indices=expected_sample_indices,
            source_label=f"historical conditions CSV ({cond_csv_p})",
        )

    historical_sources = {
        "run_json_path": str(hist_run_p),
        "run_json_sha256": hist_run_sha,
        "analysis_json_path": str(hist_analysis_p),
        "analysis_json_sha256": hist_analysis_sha,
        "conditions_csv_path": str(cond_csv_p),
        "conditions_csv_sha256": cond_csv_sha,
    }

    output_dir.mkdir(parents=True)
    run_status = "running"
    stop_reason = "completed"

    prep_case_map = {float(c["alpha"]): c for c in prep_meta["cases"]}
    git_commit = get_git_head(REPO_ROOT)

    # Main scheduler loop
    while True:
        # Check total new alphas limit
        if len(executed_alphas) >= max_total_new:
            stop_reason = "max_total_alphas_reached"
            break

        # Pick next alpha
        next_alpha: Optional[float] = None
        add_reason = "mandatory_queue"

        # 1. Try mandatory queue
        for m_alpha in mandatory_queue:
            if m_alpha not in executed_alphas:
                next_alpha = m_alpha
                add_reason = "mandatory_queue"
                break

        # 2. Try candidate pool
        if next_alpha is None:
            num_additional = len(executed_alphas) - len(mandatory_queue)
            if num_additional >= max_additional:
                stop_reason = "max_additional_alphas_reached"
                break

            cand_alpha, cand_reason, _ = evaluate_candidate_alphas(
                merged_rows=current_merged_rows,
                candidate_pool=candidate_pool,
                candidate_intervals=candidate_intervals,
                tested_alphas=tested_alphas,
                probe_alpha=probe_alpha,
                probe_trigger_alpha=probe_trigger_alpha,
            )
            if cand_alpha is None:
                stop_reason = "no_candidates"
                break
            next_alpha = cand_alpha
            add_reason = cand_reason

        # Time budget check
        if cycle_durations:
            est_seconds = max(default_est_m * 60.0, safety_mult * max(cycle_durations))
        else:
            est_seconds = default_est_m * 60.0

        if time.monotonic() + est_seconds > deadline_monotonic:
            stop_reason = "budget_exhausted"
            break

        # Execute the chosen alpha
        curr_alpha = float(next_alpha)
        executed_alphas.append(curr_alpha)
        addition_reasons.append({"alpha": curr_alpha, "reason": add_reason, "timestamp": datetime.datetime.now().isoformat()})

        cycle_start = time.monotonic()
        prep_case = prep_case_map.get(curr_alpha)
        if not prep_case:
            run_status = "failed"
            stop_reason = "missing_prepared_case"
            completed_cases.append({
                "alpha": curr_alpha,
                "folder": format_alpha_folder(curr_alpha),
                "status": "failed",
                "error": f"Alpha {curr_alpha} not found in prepared cases.",
            })
            break

        folder_name = prep_case["folder"]
        case_input_dir = prepared_dir / folder_name
        case_output_dir = output_dir / folder_name
        case_output_dir.mkdir(parents=True, exist_ok=True)

        log_path = case_output_dir / "inference.log"
        eval_module = effective_config.get("inference", {}).get("module", "scripts.inference.evaluate_das")
        dev = effective_config.get("inference", {}).get("device", "cuda")
        prec = effective_config.get("inference", {}).get("precision", "bf16")
        seed_val = effective_config.get("inference", {}).get("seed", 20261027)
        data_range = prep_meta.get("ssim_data_range", 5.70703125)

        eval_json_p = case_output_dir / "evaluation_results.json"
        if eval_json_p.exists():
            raise FileExistsError(f"Refusing to overwrite existing evaluation JSON: {eval_json_p}")

        cmd = [
            sys.executable,
            "-X", "utf8",
            "-B",
            "-u",
            "-m", eval_module,
            "--checkpoint", str(ckpt_path),
            "--data-dir", str(case_input_dir),
            "--output", str(eval_json_p),
            "--device", str(dev),
            "--precision", str(prec),
            "--seed", str(seed_val),
            "--ssim-data-range", str(data_range),
        ]

        remaining_seconds = max(1.0, deadline_monotonic - time.monotonic())
        stage = "subprocess"
        exit_code: Optional[int] = None

        try:
            with log_path.open("w", encoding="utf-8") as log_file:
                proc = subprocess.run(
                    cmd,
                    cwd=str(ROOT),
                    timeout=remaining_seconds,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            raw_rc = getattr(proc, "returncode", 0)
            exit_code = raw_rc if isinstance(raw_rc, int) else 0

            # Validate evaluator JSON and all four saved arrays against prepared arrays (T02)
            stage = "output_validation"
            saved_inputs, saved_targets, saved_preds, artifact_paths = _validate_and_load_case_outputs(
                case_input_dir=case_input_dir,
                case_output_dir=case_output_dir,
                eval_json_p=eval_json_p,
                expected_shape=expected_shape,
            )

            # Compute window metrics strictly from saved evaluator arrays (T02 & T03)
            stage = "metrics_computation"
            try:
                case_rows = compute_window_metrics_for_arrays(
                    inputs=saved_inputs,
                    targets=saved_targets,
                    predictions=saved_preds,
                    windows=effective_config["windows"],
                    alpha=curr_alpha,
                )
            finally:
                del saved_inputs, saved_targets, saved_preds

            metrics_csv_p = case_output_dir / "metrics.csv"
            save_metrics_csv(metrics_csv_p, case_rows)
        except subprocess.TimeoutExpired:
            run_status = "failed"
            stop_reason = "timed_out"
            completed_cases.append({
                "alpha": curr_alpha,
                "folder": folder_name,
                "status": "timed_out",
                "command": cmd,
                "cwd": str(ROOT),
                "exit_code": None,
                "cycle_duration_seconds": time.monotonic() - cycle_start,
                "error": f"Subprocess timed out after {remaining_seconds:.1f}s",
            })
            break
        except subprocess.CalledProcessError as exc:
            run_status = "failed"
            stop_reason = "subprocess_error"
            completed_cases.append({
                "alpha": curr_alpha,
                "folder": folder_name,
                "status": "failed",
                "command": cmd,
                "cwd": str(ROOT),
                "exit_code": exc.returncode,
                "cycle_duration_seconds": time.monotonic() - cycle_start,
                "error": f"Subprocess exited with code {exc.returncode}",
            })
            break
        except (ValueError, FileNotFoundError, KeyError, json.JSONDecodeError, OSError) as exc:
            run_status = "failed"
            stop_reason = f"{stage}_error"
            completed_cases.append({
                "alpha": curr_alpha,
                "folder": folder_name,
                "status": "failed",
                "command": cmd,
                "cwd": str(ROOT),
                "exit_code": exit_code,
                "cycle_duration_seconds": time.monotonic() - cycle_start,
                "error": f"{type(exc).__name__}: {exc}",
            })
            break

        cycle_dur = time.monotonic() - cycle_start
        cycle_durations.append(cycle_dur)

        case_files: Dict[str, str] = {
            art_path.name: digest(art_path) for art_path in artifact_paths.values()
        }
        case_files["evaluation_results.json"] = digest(eval_json_p)
        case_files["metrics.csv"] = digest(metrics_csv_p)
        if log_path.is_file():
            case_files["inference.log"] = digest(log_path)

        case_rec = {
            "alpha": curr_alpha,
            "folder": folder_name,
            "status": "completed",
            "command": cmd,
            "cwd": str(ROOT),
            "exit_code": exit_code,
            "cycle_duration_seconds": cycle_dur,
            "files": case_files,
        }
        completed_cases.append(case_rec)
        tested_alphas.append(curr_alpha)
        current_merged_rows = merge_metrics(current_merged_rows, case_rows)

        # Atomic intermediate update of run.json
        intermediate_run = {
            "status": "running",
            "experiment_id": effective_config.get("experiment_id", "E001"),
            "run_id": output_dir.name,
            "start_time": start_iso,
            "deadline_time": deadline_iso,
            "config_path": str(config_path),
            "config": effective_config,
            "historical_sources": historical_sources,
            "cases": completed_cases,
            "tested_alphas": tested_alphas,
            "git_commit": git_commit,
            "analysis": {
                "status": "not_started",
                "conclusions_valid": False,
                "output_dir": None,
            },
        }
        save_json_atomic(output_dir / "run.json", intermediate_run)

    if run_status != "failed":
        run_status = "completed"

    end_iso = datetime.datetime.now().isoformat()
    total_duration = time.monotonic() - start_monotonic
    has_completed_cases = any(c.get("status") == "completed" for c in completed_cases)
    analysis_dir = output_dir / "analysis"

    # Final run.json (written before triggering analysis so analysis can read it)
    final_record: Dict[str, Any] = {
        "status": run_status,
        "stop_reason": stop_reason,
        "experiment_id": effective_config.get("experiment_id", "E001"),
        "run_id": output_dir.name,
        "start_time": start_iso,
        "end_time": end_iso,
        "deadline_time": deadline_iso,
        "budget_seconds": budget_seconds,
        "reserve_seconds": reserve_seconds,
        "total_duration_seconds": total_duration,
        "config_path": str(config_path),
        "config": effective_config,
        "prepared_dir": str(prepared_dir),
        "preparation_json_sha256": prep_json_sha,
        "source_sha256": verified_source_hashes,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": actual_ckpt_hash,
        "historical_sources": historical_sources,
        "cases": completed_cases,
        "completed_alphas": [c["alpha"] for c in completed_cases if c.get("status") == "completed"],
        "unexecuted_alphas": [a for a in (mandatory_queue + candidate_pool) if a not in executed_alphas],
        "addition_reasons": addition_reasons,
        "git_commit": git_commit,
        "code_sha256": {
            "run_recovery_boundary.py": digest(Path(__file__)),
            "analyze_recovery_boundary.py": digest(Path(__file__).parent.parent / "analysis/analyze_recovery_boundary.py"),
        },
        "analysis": (
            {
                "status": "pending",
                "conclusions_valid": False,
                "output_dir": str(analysis_dir),
            }
            if has_completed_cases
            else {
                "status": "skipped",
                "reason": "no_completed_cases",
                "conclusions_valid": False,
                "output_dir": None,
            }
        ),
    }
    save_json_atomic(output_dir / "run.json", final_record)

    # Automatically trigger analysis only if at least one case completed
    if has_completed_cases:
        try:
            analysis_res = run_analysis(output_dir, analysis_dir, config_path)
            analysis_json_path = analysis_dir / "analysis.json"
            analysis_json_sha = digest(analysis_json_path) if analysis_json_path.is_file() else None
            if isinstance(analysis_res, dict):
                final_record["analysis"] = {
                    "status": str(analysis_res.get("status", "completed")),
                    "conclusions_valid": bool(analysis_res.get("conclusions_valid", False)),
                    "output_dir": str(analysis_dir),
                    "analysis_json": str(analysis_json_path),
                    "analysis_json_sha256": analysis_json_sha,
                }
            else:
                final_record["analysis"] = {
                    "status": "completed",
                    "conclusions_valid": None,
                    "output_dir": str(analysis_dir),
                    "analysis_json": str(analysis_json_path),
                    "analysis_json_sha256": analysis_json_sha,
                }
        except Exception as exc:
            final_record["analysis"] = {
                "status": "failed",
                "conclusions_valid": False,
                "output_dir": str(analysis_dir),
                "error": f"{type(exc).__name__}: {exc}",
            }
            save_json_atomic(output_dir / "run.json", final_record)
            raise
        save_json_atomic(output_dir / "run.json", final_record)

    return final_record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # prepare subcommand
    p_prep = subparsers.add_parser("prepare", help="Prepare 8 alpha input sets")
    p_prep.add_argument("--config", type=Path, default=ROOT / "configs/e001_recovery_boundary.json")
    p_prep.add_argument("--output-dir", type=Path, required=True, help="Directory to store prepared test sets")

    # run subcommand
    p_run = subparsers.add_parser("run", help="Run scheduled inference")
    p_run.add_argument("--config", type=Path, default=ROOT / "configs/e001_recovery_boundary.json")
    p_run.add_argument("--prepared-dir", type=Path, required=True, help="Directory containing prepared test sets")
    p_run.add_argument("--output-dir", type=Path, required=True, help="Directory to store inference results")
    p_run.add_argument("--budget-minutes", type=float, default=None, help="Override default total budget in minutes")

    args = parser.parse_args()

    if args.subcommand == "prepare":
        rec = prepare_inputs(args.config, args.output_dir)
        print(f"Preparation completed successfully. Cases: {len(rec['cases'])}")
    elif args.subcommand == "run":
        rec = run_scheduler(args.config, args.prepared_dir, args.output_dir, args.budget_minutes)
        print(f"Run completed with status '{rec['status']}', stop_reason '{rec['stop_reason']}'.")


if __name__ == "__main__":
    main()
