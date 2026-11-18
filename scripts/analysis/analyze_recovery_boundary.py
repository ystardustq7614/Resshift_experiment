"""E001 recovery boundary metrics, interval detection, and final analysis.

This module provides:
1. Fast per-alpha window metric computation and metrics.csv generation.
2. Historical 6-alpha merging and per_sample / summary / crossing_interval export.
3. Candidate scoring and selection logic based on relative_l2 boundary crossing.
4. Independent CLI to generate analysis reports and curve figures.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.analysis.analyze_control_results import signal_metrics
from scripts.preparation.prepare_control_inputs import digest

CORE_CSV_COLUMNS = [
    "alpha",
    "region",
    "sample_index",
    "time_start_s",
    "time_stop_s",
    "input_snr_db",
    "input_noise_rms",
    "truth_rms",
    "zero_lag_cc_mean_trace",
    "projection_gain",
    "relative_l2",
    "relative_l2_ge1",
    "cc_valid_traces",
]


def compute_window_metrics_for_arrays(
    inputs: np.ndarray,
    targets: np.ndarray,
    predictions: np.ndarray,
    windows: Dict[str, Dict[str, Any]],
    alpha: float,
) -> List[Dict[str, Any]]:
    """Compute CC, gain, relative_l2, input_snr for full/tail/last slices on float64 arrays.

    inputs, targets, predictions: [num_samples, 128, 4096]
    """
    if inputs.shape != targets.shape or inputs.shape != predictions.shape:
        raise ValueError(
            f"Shape mismatch: inputs={inputs.shape}, targets={targets.shape}, preds={predictions.shape}"
        )
    if not np.isfinite(inputs).all() or not np.isfinite(targets).all() or not np.isfinite(predictions).all():
        raise ValueError("Non-finite values (NaN or Inf) found in inputs, targets, or predictions.")
    num_samples = inputs.shape[0]
    rows: List[Dict[str, Any]] = []

    for s_idx in range(num_samples):
        for region_name, w_def in windows.items():
            start = int(w_def["start"])
            end = int(w_def["end"])
            t_start = float(w_def["time_start_s"])
            t_stop = float(w_def["time_stop_s"])

            y_sub = targets[s_idx, :, start:end].astype(np.float64, copy=False)
            p_sub = predictions[s_idx, :, start:end].astype(np.float64, copy=False)
            x_sub = inputs[s_idx, :, start:end].astype(np.float64, copy=False)
            n_sub = x_sub - y_sub

            sig_m = signal_metrics(p_sub, y_sub)

            signal_ss = float(np.sum(y_sub**2))
            noise_ss = float(np.sum(n_sub**2))
            truth_rms = float(np.sqrt(np.mean(y_sub**2)))

            if float(alpha) == 0.0 or noise_ss == 0.0:
                input_snr_db: Any = "+inf"
                input_noise_rms = 0.0
            else:
                input_noise_rms = float(np.sqrt(np.mean(n_sub**2)))
                if signal_ss > 0.0:
                    input_snr_db = float(10.0 * np.log10(signal_ss / noise_ss))
                else:
                    input_snr_db = "-inf"

            rel_l2 = sig_m["relative_l2"]
            if rel_l2 is not None and not math.isnan(rel_l2):
                rel_ge1: Optional[int] = 1 if rel_l2 >= 1.0 else 0
            else:
                rel_l2 = None
                rel_ge1 = None

            rows.append({
                "alpha": float(alpha),
                "region": str(region_name),
                "sample_index": int(s_idx),
                "time_start_s": t_start,
                "time_stop_s": t_stop,
                "input_snr_db": input_snr_db,
                "input_noise_rms": input_noise_rms,
                "truth_rms": truth_rms,
                "zero_lag_cc_mean_trace": sig_m["zero_lag_cc_mean_trace"],
                "projection_gain": sig_m["projection_gain"],
                "relative_l2": rel_l2,
                "relative_l2_ge1": rel_ge1,
                "cc_valid_traces": int(sig_m.get("cc_valid_traces", 0)),
            })

    return rows


def save_metrics_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CORE_CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            clean_row = {}
            for col in CORE_CSV_COLUMNS:
                val = r.get(col)
                if val is None:
                    clean_row[col] = ""
                else:
                    clean_row[col] = val
            writer.writerow(clean_row)


def load_metrics_csv(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            parsed: Dict[str, Any] = {}
            parsed["alpha"] = float(r["alpha"])
            parsed["region"] = str(r["region"])
            parsed["sample_index"] = int(r["sample_index"])
            parsed["time_start_s"] = float(r["time_start_s"])
            parsed["time_stop_s"] = float(r["time_stop_s"])

            snr_val = r["input_snr_db"]
            if snr_val in ("+inf", "inf"):
                parsed["input_snr_db"] = "+inf"
            elif snr_val in ("-inf",):
                parsed["input_snr_db"] = "-inf"
            elif snr_val == "":
                parsed["input_snr_db"] = None
            else:
                parsed["input_snr_db"] = float(snr_val)

            parsed["input_noise_rms"] = float(r["input_noise_rms"]) if r["input_noise_rms"] != "" else None
            parsed["truth_rms"] = float(r["truth_rms"]) if r["truth_rms"] != "" else None
            parsed["zero_lag_cc_mean_trace"] = (
                float(r["zero_lag_cc_mean_trace"]) if r["zero_lag_cc_mean_trace"] != "" else None
            )
            parsed["projection_gain"] = float(r["projection_gain"]) if r["projection_gain"] != "" else None

            l2_val = r["relative_l2"]
            if l2_val != "":
                parsed["relative_l2"] = float(l2_val)
                parsed["relative_l2_ge1"] = 1 if float(l2_val) >= 1.0 else 0
            else:
                parsed["relative_l2"] = None
                parsed["relative_l2_ge1"] = None

            if "cc_valid_traces" in r and r["cc_valid_traces"] != "":
                parsed["cc_valid_traces"] = int(r["cc_valid_traces"])
            else:
                parsed["cc_valid_traces"] = None

            rows.append(parsed)
    return rows


def validate_metrics_primary_keys(
    rows: Sequence[Dict[str, Any]],
    expected_alphas: Sequence[float],
    expected_regions: Sequence[str],
    expected_sample_indices: Sequence[int],
    source_label: str,
) -> None:
    """Validate that rows contain exact unique (alpha, region, sample_index) keys with no duplicates or gaps."""
    expected_keys = {
        (float(a), str(reg), int(s_idx))
        for a in expected_alphas
        for reg in expected_regions
        for s_idx in expected_sample_indices
    }
    seen_keys: set[Tuple[float, str, int]] = set()
    duplicates: List[Tuple[float, str, int]] = []

    for r in rows:
        key = (float(r["alpha"]), str(r["region"]), int(r["sample_index"]))
        if key in seen_keys:
            duplicates.append(key)
        else:
            seen_keys.add(key)

    missing = sorted(expected_keys - seen_keys)
    unexpected = sorted(seen_keys - expected_keys)
    if duplicates or missing or unexpected or len(rows) != len(expected_keys):
        problems: List[str] = []
        if duplicates:
            problems.append(f"duplicate keys ({len(duplicates)}), e.g. {duplicates[:3]}")
        if missing:
            problems.append(f"missing keys ({len(missing)}), e.g. {missing[:3]}")
        if unexpected:
            problems.append(f"unexpected keys ({len(unexpected)}), e.g. {unexpected[:3]}")
        if not problems:
            problems.append(f"row count {len(rows)} != expected {len(expected_keys)}")
        raise ValueError(
            f"Primary key (alpha, region, sample_index) integrity check failed for {source_label}: "
            + "; ".join(problems)
        )


def merge_metrics(
    historical_rows: Sequence[Dict[str, Any]],
    new_rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge historical and new rows. Key = (alpha, region, sample_index). Rejects duplicate keys."""
    merged_map: Dict[Tuple[float, str, int], Dict[str, Any]] = {}

    for r in historical_rows:
        key = (float(r["alpha"]), str(r["region"]), int(r["sample_index"]))
        if key in merged_map:
            raise ValueError(f"Duplicate primary key (alpha, region, sample_index) in historical rows: {key}")
        merged_map[key] = dict(r)

    for r in new_rows:
        key = (float(r["alpha"]), str(r["region"]), int(r["sample_index"]))
        if key in merged_map:
            raise ValueError(f"Duplicate primary key (alpha, region, sample_index) while merging rows: {key}")
        merged_map[key] = dict(r)

    merged_list = list(merged_map.values())
    merged_list.sort(key=lambda x: (float(x["alpha"]), str(x["region"]), int(x["sample_index"])))
    return merged_list


def compute_summary_table(merged_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group by (alpha, region). Compute median CC, gain, relative_l2, input_snr, crossing counts."""
    groups: Dict[Tuple[float, str], List[Dict[str, Any]]] = {}
    for r in merged_rows:
        key = (float(r["alpha"]), str(r["region"]))
        groups.setdefault(key, []).append(r)

    # First find baseline (alpha=0) crossing samples for each region
    baseline_ge1_set: Dict[str, set[int]] = {}
    for r in merged_rows:
        if float(r["alpha"]) == 0.0:
            if r.get("relative_l2_ge1") == 1:
                baseline_ge1_set.setdefault(str(r["region"]), set()).add(int(r["sample_index"]))

    summary_rows: List[Dict[str, Any]] = []
    sorted_keys = sorted(groups.keys(), key=lambda k: (k[0], k[1]))

    for alpha, region in sorted_keys:
        items = groups[(alpha, region)]
        valid_items = [it for it in items if it.get("relative_l2") is not None]
        total_valid = len(valid_items)

        cc_vals = [it["zero_lag_cc_mean_trace"] for it in items if it.get("zero_lag_cc_mean_trace") is not None]
        gain_vals = [it["projection_gain"] for it in items if it.get("projection_gain") is not None]
        l2_vals = [it["relative_l2"] for it in items if it.get("relative_l2") is not None]

        finite_snr_vals = [
            float(it["input_snr_db"])
            for it in items
            if it.get("input_snr_db") is not None and it["input_snr_db"] not in ("+inf", "-inf")
        ]

        crossing_count = sum(1 for it in items if it.get("relative_l2_ge1") == 1)
        base_set = baseline_ge1_set.get(region, set())
        baseline_crossing_count = len(base_set)

        # Net crossing: samples that crossed in this alpha that were NOT in baseline
        net_crossing_count = sum(
            1 for it in items if it.get("relative_l2_ge1") == 1 and int(it["sample_index"]) not in base_set
        )

        median_cc = float(np.median(cc_vals)) if cc_vals else None
        median_gain = float(np.median(gain_vals)) if gain_vals else None
        median_l2 = float(np.median(l2_vals)) if l2_vals else None
        median_snr: Any
        if float(alpha) == 0.0 or not finite_snr_vals:
            median_snr = "+inf" if float(alpha) == 0.0 else None
        else:
            median_snr = float(np.median(finite_snr_vals))

        summary_rows.append({
            "alpha": float(alpha),
            "region": region,
            "total_samples": len(items),
            "valid_samples": total_valid,
            "median_cc": median_cc,
            "median_gain": median_gain,
            "median_relative_l2": median_l2,
            "median_input_snr_db": median_snr,
            "crossing_count": crossing_count,
            "baseline_crossing_count": baseline_crossing_count,
            "net_crossing_count": net_crossing_count,
        })

    return summary_rows


def compute_crossing_intervals(merged_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Determine crossing intervals, baseline distortion, fallback, or uncrossed status per (sample_index, region)."""
    # Group by (sample_index, region)
    by_sample_region: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for r in merged_rows:
        key = (int(r["sample_index"]), str(r["region"]))
        by_sample_region.setdefault(key, []).append(r)

    crossing_rows: List[Dict[str, Any]] = []

    for (s_idx, region), items in sorted(by_sample_region.items(), key=lambda x: (x[0][0], x[0][1])):
        items.sort(key=lambda x: float(x["alpha"]))
        alpha_zero_item = next((it for it in items if float(it["alpha"]) == 0.0), None)

        if alpha_zero_item is None or alpha_zero_item.get("relative_l2") is None:
            crossing_rows.append({
                "sample_index": s_idx,
                "region": region,
                "status": "zero_energy_or_missing_baseline",
                "is_monotonic": 0,
                "alpha_left": None,
                "alpha_right": None,
                "input_snr_db_left": None,
                "input_snr_db_right": None,
                "relative_l2_left": None,
                "relative_l2_right": None,
            })
            continue

        if alpha_zero_item.get("relative_l2_ge1") == 1:
            crossing_rows.append({
                "sample_index": s_idx,
                "region": region,
                "status": "baseline_distortion",
                "is_monotonic": 1,
                "alpha_left": 0.0,
                "alpha_right": 0.0,
                "input_snr_db_left": "+inf",
                "input_snr_db_right": "+inf",
                "relative_l2_left": alpha_zero_item["relative_l2"],
                "relative_l2_right": alpha_zero_item["relative_l2"],
            })
            continue

        # Check for transitions across consecutive tested alphas
        transitions: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
        for i in range(len(items) - 1):
            prev_it = items[i]
            curr_it = items[i + 1]
            p_ge1 = prev_it.get("relative_l2_ge1")
            c_ge1 = curr_it.get("relative_l2_ge1")
            if p_ge1 is None or c_ge1 is None:
                continue

            if p_ge1 == 0 and c_ge1 == 1:
                transitions.append(("crossing", prev_it, curr_it))
            elif p_ge1 == 1 and c_ge1 == 0:
                transitions.append(("fallback", prev_it, curr_it))

        has_fallback = any(t[0] == "fallback" for t in transitions)
        is_monotonic = 0 if has_fallback else 1

        if not transitions:
            # Never crossed up to current maximum tested alpha
            max_item = items[-1]
            crossing_rows.append({
                "sample_index": s_idx,
                "region": region,
                "status": "uncrossed_up_to_max",
                "is_monotonic": 1,
                "alpha_left": None,
                "alpha_right": float(max_item["alpha"]),
                "input_snr_db_left": None,
                "input_snr_db_right": max_item["input_snr_db"],
                "relative_l2_left": None,
                "relative_l2_right": max_item["relative_l2"],
            })
        else:
            for t_type, p_it, c_it in transitions:
                crossing_rows.append({
                    "sample_index": s_idx,
                    "region": region,
                    "status": "nonmonotonic_transition" if has_fallback else "crossing",
                    "transition_type": t_type,
                    "is_monotonic": is_monotonic,
                    "alpha_left": float(p_it["alpha"]),
                    "alpha_right": float(c_it["alpha"]),
                    "input_snr_db_left": p_it["input_snr_db"],
                    "input_snr_db_right": c_it["input_snr_db"],
                    "relative_l2_left": p_it["relative_l2"],
                    "relative_l2_right": c_it["relative_l2"],
                })

    return crossing_rows


def evaluate_candidate_alphas(
    merged_rows: Sequence[Dict[str, Any]],
    candidate_pool: Sequence[float],
    candidate_intervals: Dict[str, Sequence[float]],
    tested_alphas: Sequence[float],
    probe_alpha: float = 8.0,
    probe_trigger_alpha: float = 4.0,
) -> Tuple[Optional[float], str, Dict[float, int]]:
    """Determine the next candidate alpha to run according to E001 CODE_PLAN section 6.

    Returns:
        (chosen_alpha, reason, score_dict)
    """
    tested_set = {float(a) for a in tested_alphas}

    # Group rows by (sample_index, region)
    by_sample_region: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for r in merged_rows:
        key = (int(r["sample_index"]), str(r["region"]))
        by_sample_region.setdefault(key, []).append(r)

    # Filter to full and tail only for candidate scoring
    focus_regions = {"full", "tail"}

    # Identify valid monotonic trajectories without baseline distortion
    # A trajectory is valid if alpha=0 exists, relative_l2 < 1.0, and has no fallback
    valid_sample_regions: set[Tuple[int, str]] = set()

    for (s_idx, region), items in by_sample_region.items():
        if region not in focus_regions:
            continue
        items.sort(key=lambda x: float(x["alpha"]))
        base_it = next((it for it in items if float(it["alpha"]) == 0.0), None)
        if base_it is None or base_it.get("relative_l2") is None:
            continue
        if base_it.get("relative_l2_ge1") == 1:
            continue  # baseline distortion

        # Check for fallback
        has_fallback = False
        for i in range(len(items) - 1):
            p_ge1 = items[i].get("relative_l2_ge1")
            c_ge1 = items[i + 1].get("relative_l2_ge1")
            if p_ge1 == 1 and c_ge1 == 0:
                has_fallback = True
                break
        if not has_fallback:
            valid_sample_regions.add((s_idx, region))

    # Evaluate midpoint candidates
    score_dict: Dict[float, int] = {}
    eligible_candidates: List[float] = []

    for cand in candidate_pool:
        cand_f = float(cand)
        if cand_f in tested_set:
            continue
        cand_str = str(cand).rstrip("0").rstrip(".") if "." in str(cand) else str(cand)
        # Try both "1.5" and "1.5" formatted keys
        interval = candidate_intervals.get(cand_str) or candidate_intervals.get(str(cand)) or candidate_intervals.get(f"{cand_f:.1f}")
        if not interval:
            continue
        left_bound, right_bound = float(interval[0]), float(interval[1])
        # Both endpoints must be tested
        if left_bound not in tested_set or right_bound not in tested_set:
            continue

        eligible_candidates.append(cand_f)
        score = 0
        for s_idx, region in valid_sample_regions:
            items = by_sample_region[(s_idx, region)]
            left_it = next((it for it in items if float(it["alpha"]) == left_bound), None)
            right_it = next((it for it in items if float(it["alpha"]) == right_bound), None)
            if left_it is None or right_it is None:
                continue
            if left_it.get("relative_l2_ge1") == 0 and right_it.get("relative_l2_ge1") == 1:
                score += 1

        score_dict[cand_f] = score

    # Select candidate with score > 0: highest score, tie-break smaller alpha
    positive_candidates = [c for c in eligible_candidates if score_dict.get(c, 0) > 0]
    if positive_candidates:
        positive_candidates.sort(key=lambda c: (-score_dict[c], c))
        chosen = positive_candidates[0]
        return chosen, f"midpoint_refinement_score_{score_dict[chosen]}", score_dict

    # If no positive score candidate, check if probe_alpha (8.0) can be triggered
    probe_f = float(probe_alpha)
    trigger_f = float(probe_trigger_alpha)
    if probe_f not in tested_set and trigger_f in tested_set:
        # Check if full or tail still has sample with alpha=4 relative_l2 < 1.0 (without baseline distortion or fallback)
        can_probe = False
        for s_idx, region in valid_sample_regions:
            items = by_sample_region[(s_idx, region)]
            trig_it = next((it for it in items if float(it["alpha"]) == trigger_f), None)
            if trig_it is not None and trig_it.get("relative_l2_ge1") == 0:
                can_probe = True
                break
        if can_probe:
            return probe_f, "upward_probe_8_since_alpha4_uncrossed", score_dict

    return None, "no_candidates", score_dict


def render_figures(
    summary_rows: Sequence[Dict[str, Any]],
    merged_rows: Sequence[Dict[str, Any]],
    output_dir: Path,
) -> List[Path]:
    """Generate metric_curves.png and input_snr_curves.png using matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    fig_paths = []

    # 1. Metric curves (CC, Gain, Relative L2)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    regions = ["full", "tail", "last"]
    colors = {"full": "#1f77b4", "tail": "#ff7f0e", "last": "#2ca02c"}

    # Sort summary rows by alpha
    sorted_sum = sorted(summary_rows, key=lambda x: float(x["alpha"]))

    for region in regions:
        reg_rows = [r for r in sorted_sum if r["region"] == region]
        alphas = [float(r["alpha"]) for r in reg_rows]
        cc_vals = [r["median_cc"] for r in reg_rows]
        gain_vals = [r["median_gain"] for r in reg_rows]
        l2_vals = [r["median_relative_l2"] for r in reg_rows]

        axes[0].plot(alphas, cc_vals, marker="o", label=f"{region} (median)", color=colors[region])
        axes[1].plot(alphas, gain_vals, marker="s", label=f"{region} (median)", color=colors[region])
        axes[2].plot(alphas, l2_vals, marker="^", label=f"{region} (median)", color=colors[region])

    axes[0].set_title("Waveform Agreement (CC)")
    axes[0].set_ylabel("Zero-lag CC")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend(loc="lower left")

    axes[1].set_title("Amplitude Scale (Projection Gain)")
    axes[1].set_ylabel("Projection Gain")
    axes[1].axhline(1.0, color="gray", linestyle=":", label="ideal (1.0)")
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend(loc="upper right")

    axes[2].set_title("Reconstruction Error (Relative L2)")
    axes[2].set_ylabel("Relative L2")
    axes[2].axhline(1.0, color="red", linestyle="--", label="reference (L2=1.0)")
    axes[2].grid(True, linestyle="--", alpha=0.6)
    axes[2].legend(loc="upper left")

    for ax in axes:
        ax.set_xlabel("Noise Amplitude Multiplier alpha")

    plt.tight_layout()
    metric_curves_path = output_dir / "metric_curves.png"
    fig.savefig(metric_curves_path, dpi=150)
    plt.close(fig)
    fig_paths.append(metric_curves_path)

    # 2. Input SNR curves
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    for region in regions:
        reg_rows = [r for r in sorted_sum if r["region"] == region]
        alphas_finite = []
        snr_vals = []
        for r in reg_rows:
            a = float(r["alpha"])
            s = r["median_input_snr_db"]
            if a > 0 and s is not None and s not in ("+inf", "-inf"):
                alphas_finite.append(a)
                snr_vals.append(float(s))

        ax2.plot(alphas_finite, snr_vals, marker="o", label=f"{region} (median finite SNR)", color=colors[region])

    ax2.set_title("Input SNR vs Noise Amplitude alpha")
    ax2.set_xlabel("Noise Amplitude Multiplier alpha")
    ax2.set_ylabel("Input SNR (dB)")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.text(0.02, 0.95, "Note: alpha=0 input SNR is +inf (clean)", transform=ax2.transAxes,
             fontsize=10, verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    ax2.legend(loc="upper right")

    plt.tight_layout()
    snr_curves_path = output_dir / "input_snr_curves.png"
    fig2.savefig(snr_curves_path, dpi=150)
    plt.close(fig2)
    fig_paths.append(snr_curves_path)

    return fig_paths


def run_analysis(
    results_dir: Path,
    output_dir: Path,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute full standalone analysis on completed experiment results."""
    results_dir = Path(results_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite analysis output dir: {output_dir}")

    run_json_path = results_dir / "run.json"
    if not run_json_path.exists():
        raise FileNotFoundError(f"Missing run.json in {results_dir}")

    run_meta = json.loads(run_json_path.read_text(encoding="utf-8"))

    # Load config
    cfg_data: Dict[str, Any] = {}
    if config_path and Path(config_path).exists():
        cfg_data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    elif "config" in run_meta:
        cfg_data = run_meta["config"]
    else:
        # Default fallback
        default_cfg = Path(__file__).resolve().parents[2] / "configs/e001_recovery_boundary.json"
        if default_cfg.exists():
            cfg_data = json.loads(default_cfg.read_text(encoding="utf-8"))

    hist_cfg = cfg_data.get("historical_results", {})
    root_dir = Path(__file__).resolve().parents[2]
    raw_cond = hist_cfg.get("conditions_csv", "docs/integration_20261115/recovery_window_conditions.csv")
    cond_csv_path = Path(raw_cond)
    if not cond_csv_path.is_absolute():
        cond_csv_path = (root_dir / cond_csv_path).resolve()

    raw_hist_analysis = hist_cfg.get("analysis_json", "outputs/noise_amplitude_sweep_all36_20261113/analysis_20261113/analysis.json")
    hist_analysis_path = Path(raw_hist_analysis)
    if not hist_analysis_path.is_absolute():
        hist_analysis_path = (root_dir / hist_analysis_path).resolve()

    if not hist_analysis_path.exists():
        raise FileNotFoundError(f"Historical analysis JSON not found: {hist_analysis_path}")
    hist_analysis_meta = json.loads(hist_analysis_path.read_text(encoding="utf-8"))
    if not (
        hist_analysis_meta.get("status") == "completed"
        and hist_analysis_meta.get("conclusions_valid") is True
    ):
        raise ValueError(
            f"Historical analysis is not valid (expected status='completed' and conclusions_valid=true): "
            f"{hist_analysis_path} (status={hist_analysis_meta.get('status')!r}, "
            f"conclusions_valid={hist_analysis_meta.get('conclusions_valid')!r})"
        )

    if not cond_csv_path.exists():
        raise FileNotFoundError(f"Historical conditions CSV not found: {cond_csv_path}")

    # Verify historical source fingerprints against run.json to ensure immutable historical provenance
    recorded_hist_sources = run_meta.get("historical_sources")
    if not isinstance(recorded_hist_sources, dict):
        raise ValueError(
            f"run.json ({run_json_path}) is missing required 'historical_sources' fingerprints."
        )

    hist_analysis_sha = digest(hist_analysis_path)
    recorded_hist_analysis_sha = recorded_hist_sources.get("analysis_json_sha256")
    if not recorded_hist_analysis_sha:
        raise ValueError(
            f"run.json ({run_json_path}) is missing recorded historical analysis_json_sha256."
        )
    if hist_analysis_sha != recorded_hist_analysis_sha:
        raise ValueError(
            f"Historical analysis JSON SHA-256 mismatch against run.json ({hist_analysis_path}): "
            f"actual {hist_analysis_sha} != recorded {recorded_hist_analysis_sha}"
        )

    cond_csv_sha = digest(cond_csv_path)
    recorded_cond_csv_sha = recorded_hist_sources.get("conditions_csv_sha256")
    if not recorded_cond_csv_sha:
        raise ValueError(
            f"run.json ({run_json_path}) is missing recorded historical conditions_csv_sha256."
        )
    if cond_csv_sha != recorded_cond_csv_sha:
        raise ValueError(
            f"Historical conditions CSV SHA-256 mismatch against run.json ({cond_csv_path}): "
            f"actual {cond_csv_sha} != recorded {recorded_cond_csv_sha}"
        )

    recorded_hist_run_sha = recorded_hist_sources.get("run_json_sha256")
    if recorded_hist_run_sha:
        raw_hist_run = hist_cfg.get("run_json") or recorded_hist_sources.get("run_json_path")
        if not raw_hist_run:
            raise ValueError(f"run.json ({run_json_path}) records run_json_sha256 without a path.")
        hist_run_path = Path(raw_hist_run)
        if not hist_run_path.is_absolute():
            hist_run_path = (root_dir / hist_run_path).resolve()
        if not hist_run_path.exists():
            raise FileNotFoundError(f"Historical run.json not found: {hist_run_path}")
        actual_hist_run_sha = digest(hist_run_path)
        if actual_hist_run_sha != recorded_hist_run_sha:
            raise ValueError(
                f"Historical run.json SHA-256 mismatch against run.json ({hist_run_path}): "
                f"actual {actual_hist_run_sha} != recorded {recorded_hist_run_sha}"
            )

    # Expected schema dimensions and primary-key domains
    num_samples = int(cfg_data.get("dataset", {}).get("num_samples", 36))
    raw_sample_indices = cfg_data.get("dataset", {}).get("original_sample_indices")
    expected_sample_indices = (
        [int(i) for i in raw_sample_indices] if raw_sample_indices is not None else list(range(num_samples))
    )
    windows_cfg = cfg_data.get("windows", {"full": 0, "tail": 0, "last": 0})
    expected_regions = [str(k) for k in windows_cfg.keys()]
    expected_hist_alphas = [float(a) for a in hist_cfg.get("historical_alphas", [0, 0.125, 0.25, 0.5, 0.75, 1.0])]
    expected_case_rows = len(expected_sample_indices) * len(expected_regions)

    hist_rows: List[Dict[str, Any]] = load_metrics_csv(cond_csv_path)
    validate_metrics_primary_keys(
        rows=hist_rows,
        expected_alphas=expected_hist_alphas,
        expected_regions=expected_regions,
        expected_sample_indices=expected_sample_indices,
        source_label=f"historical conditions CSV ({cond_csv_path})",
    )

    # Collect completed alpha cases from results_dir with strict validation
    completed_cases = [c for c in run_meta.get("cases", []) if c.get("status") == "completed"]
    new_rows: List[Dict[str, Any]] = []
    seen_completed_alphas: set[float] = set()
    hist_alpha_set = set(expected_hist_alphas)

    for c in completed_cases:
        case_alpha = float(c["alpha"])
        if case_alpha in seen_completed_alphas:
            raise ValueError(f"Duplicate completed case alpha={case_alpha} in run.json ({run_json_path})")
        if case_alpha in hist_alpha_set:
            raise ValueError(f"Completed case alpha={case_alpha} overlaps with historical_alphas")
        seen_completed_alphas.add(case_alpha)

        alpha_folder = results_dir / c["folder"]
        m_csv = alpha_folder / "metrics.csv"
        if not m_csv.exists():
            raise FileNotFoundError(
                f"Completed case alpha={c.get('alpha')} is missing required metrics file: {m_csv}"
            )
        recorded_hash = c.get("files", {}).get("metrics.csv")
        if not recorded_hash:
            raise ValueError(
                f"Completed case alpha={c.get('alpha')} is missing recorded metrics.csv SHA-256 in run.json"
            )
        actual_hash = digest(m_csv)
        if actual_hash != recorded_hash:
            raise ValueError(
                f"Metrics file SHA-256 mismatch for alpha={c.get('alpha')} ({m_csv}): "
                f"actual {actual_hash} != recorded {recorded_hash}"
            )
        c_rows = load_metrics_csv(m_csv)
        if len(c_rows) != expected_case_rows:
            raise ValueError(
                f"Metrics file {m_csv} row count mismatch: expected {expected_case_rows}, got {len(c_rows)}"
            )
        validate_metrics_primary_keys(
            rows=c_rows,
            expected_alphas=[case_alpha],
            expected_regions=expected_regions,
            expected_sample_indices=expected_sample_indices,
            source_label=f"case alpha={case_alpha} metrics ({m_csv})",
        )
        new_rows.extend(c_rows)

    # 1. Merge metrics and validate merged primary-key completeness BEFORE creating output_dir
    merged_rows = merge_metrics(hist_rows, new_rows)
    tested_alphas = sorted(list({float(r["alpha"]) for r in merged_rows}))
    completed_new_alphas = sorted([float(c["alpha"]) for c in completed_cases])

    expected_alphas_set = set(expected_hist_alphas) | set(completed_new_alphas)
    actual_alphas_set = set(tested_alphas)
    if expected_alphas_set != actual_alphas_set:
        raise ValueError(
            f"Merged alphas set mismatch: expected {expected_alphas_set}, got {actual_alphas_set}"
        )
    validate_metrics_primary_keys(
        rows=merged_rows,
        expected_alphas=sorted(expected_alphas_set),
        expected_regions=expected_regions,
        expected_sample_indices=expected_sample_indices,
        source_label="merged per_sample metrics",
    )

    output_dir.mkdir(parents=True)

    per_sample_path = output_dir / "per_sample.csv"
    save_metrics_csv(per_sample_path, merged_rows)

    # 2. Summary table
    summary_rows = compute_summary_table(merged_rows)
    summary_path = output_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        sum_cols = [
            "alpha", "region", "total_samples", "valid_samples",
            "median_cc", "median_gain", "median_relative_l2",
            "median_input_snr_db", "crossing_count",
            "baseline_crossing_count", "net_crossing_count"
        ]
        writer = csv.DictWriter(f, fieldnames=sum_cols)
        writer.writeheader()
        writer.writerows(summary_rows)

    # 3. Crossing intervals
    crossing_rows = compute_crossing_intervals(merged_rows)
    crossing_path = output_dir / "crossing_intervals.csv"
    with crossing_path.open("w", newline="", encoding="utf-8") as f:
        cross_cols = [
            "sample_index", "region", "status", "transition_type",
            "is_monotonic", "alpha_left", "alpha_right",
            "input_snr_db_left", "input_snr_db_right",
            "relative_l2_left", "relative_l2_right"
        ]
        writer = csv.DictWriter(f, fieldnames=cross_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(crossing_rows)

    # 4. Render figures
    fig_paths = render_figures(summary_rows, merged_rows, output_dir)

    # 5. Build analysis.json and report.md
    tested_alphas = sorted(list({float(r["alpha"]) for r in merged_rows}))
    completed_new_alphas = sorted([float(c["alpha"]) for c in completed_cases])

    code_hashes = {
        "analyze_recovery_boundary.py": digest(Path(__file__)),
        "run_recovery_boundary.py": digest(Path(__file__).parent.parent / "inference/run_recovery_boundary.py")
        if (Path(__file__).parent.parent / "inference/run_recovery_boundary.py").exists() else "not_yet_created",
        "historical_analysis.json": hist_analysis_sha,
        "historical_conditions.csv": cond_csv_sha,
    }

    analysis_record = {
        "status": "completed",
        "conclusions_valid": True,
        "experiment_id": "E001",
        "run_id": run_meta.get("run_id", "unknown"),
        "stop_reason": run_meta.get("stop_reason", "completed"),
        "historical_alphas": hist_cfg.get("historical_alphas", [0, 0.125, 0.25, 0.5, 0.75, 1.0]),
        "historical_sources": {
            "analysis_json_path": str(hist_analysis_path),
            "analysis_json_sha256": hist_analysis_sha,
            "analysis_status": hist_analysis_meta.get("status"),
            "analysis_conclusions_valid": hist_analysis_meta.get("conclusions_valid"),
            "conditions_csv_path": str(cond_csv_path),
            "conditions_csv_sha256": cond_csv_sha,
        },
        "completed_new_alphas": completed_new_alphas,
        "all_tested_alphas": tested_alphas,
        "num_per_sample_rows": len(merged_rows),
        "num_summary_rows": len(summary_rows),
        "num_crossing_rows": len(crossing_rows),
        "figures": [p.name for p in fig_paths],
        "source_and_code_sha256": code_hashes,
    }
    (output_dir / "analysis.json").write_text(
        json.dumps(analysis_record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )

    # Markdown report
    report_lines = [
        "# E001 恢复边界分析报告",
        "",
        f"- 运行编号: `{analysis_record['run_id']}`",
        f"- 停止原因: `{analysis_record['stop_reason']}`",
        f"- 已测全部档位: `{tested_alphas}`",
        f"- 新增完成档位: `{completed_new_alphas}`",
        "",
        "## 1. 区域汇总中位数",
        "",
        "| alpha | 区域 | 中位CC | 中位增益 | 中位相对L2 | 中位输入SNR(dB) | 越界样本数 | 净增越界数 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for sr in summary_rows:
        cc_str = f"{sr['median_cc']:.4f}" if sr['median_cc'] is not None else "-"
        gain_str = f"{sr['median_gain']:.4f}" if sr['median_gain'] is not None else "-"
        l2_str = f"{sr['median_relative_l2']:.4f}" if sr['median_relative_l2'] is not None else "-"
        snr_str = f"{sr['median_input_snr_db']:.2f}" if isinstance(sr['median_input_snr_db'], float) else str(sr['median_input_snr_db'])
        report_lines.append(
            f"| {sr['alpha']} | {sr['region']} | {cc_str} | {gain_str} | {l2_str} | {snr_str} | {sr['crossing_count']} | {sr['net_crossing_count']} |"
        )

    report_lines.extend([
        "",
        "## 2. 产物清单",
        f"- 逐样本表: `{per_sample_path.name}`",
        f"- 汇总表: `{summary_path.name}`",
        f"- 跨越区间表: `{crossing_path.name}`",
        f"- 指标曲线图: `metric_curves.png`",
        f"- 输入SNR曲线图: `input_snr_curves.png`",
        f"- 机器可读JSON: `analysis.json`",
    ])
    (output_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return analysis_record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Directory containing completed run.json and cases")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for analysis artifacts")
    parser.add_argument("--config", type=Path, default=None, help="Optional configuration path")
    args = parser.parse_args()

    record = run_analysis(args.results, args.output_dir, args.config)
    print(f"Analysis completed successfully. Tested alphas: {record['all_tested_alphas']}")


if __name__ == "__main__":
    main()
