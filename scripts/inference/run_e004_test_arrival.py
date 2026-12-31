"""Shift signals in existing E004 test pairs and run resumable local FP32 inference."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from scripts.analysis.verify_e004_controls import (
    DEFAULT_CHECKPOINT, DEFAULT_PACKAGE_DIR, DELAY_SPECS,
    EXPECTED_CHECKPOINT_SHA256, REPO_ROOT, _write_csv_atomic, _write_json_atomic,
)
from scripts.inference.evaluate_das import sha256_file, verify_sha256sums_entries
from scripts.inference.predict_das import prediction_filename
from scripts.preparation.prepare_e004_controls import measured_snr_db, shift_right

FAMILIES = ("test_0024", "test_0036", "test_0072", "test_0080")
SNRS = (-3, 0, 3, 6, 10, 15)
SEED = 20261027
DEFAULT_RUN = REPO_ROOT / "outputs/experiments/E004/test_arrival_local_20261209"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def batches():
    # The first completed batch is the full-size local preflight, included in the 72.
    return [(s, d, n, sec) for s in (15, -3, 0, 3, 6, 10) for d, n, sec in DELAY_SPECS]


def batch_id(snr, delay):
    return f"snr{snr}_{delay}"


def source_rows(package):
    with (package / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test" and r["family_id"] in FAMILIES]
    expected = {(fid, s) for fid in FAMILIES for s in SNRS}
    keys = [(r["family_id"], float(r["target_snr_db"])) for r in rows]
    if len(rows) != 24 or set(keys) != expected or len({r["pair_id"] for r in rows}) != 24:
        raise ValueError("测试来源必须恰好为四家族六档 SNR 的24个唯一配对")
    if len({int(r["local_index"]) for r in rows}) != 24:
        raise ValueError("测试来源索引重复")
    if any(not np.isfinite(float(r["normalization"])) or float(r["normalization"]) <= 0 for r in rows):
        raise ValueError("非法归一化尺度")
    return {(r["family_id"], int(float(r["target_snr_db"]))): r for r in rows}


def prepare(package, run, checkpoint):
    package, run, checkpoint = map(lambda p: Path(p).resolve(), (package, run, checkpoint))
    if run.exists():
        raise FileExistsError(f"拒绝覆盖已有运行：{run}")
    if run.is_relative_to(package):
        raise ValueError("输出不得位于源数据包内")
    resolved = checkpoint.parent.parent / "resolved_config.json"
    if sha256_file(checkpoint) != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("run_01 checkpoint身份不符")
    rels = ["manifest.csv", "config.json", "data/test_x.npy", "data/test_y.npy",
            *[f"families/{fid}.npz" for fid in FAMILIES]]
    if verify_sha256sums_entries(package, rels) is None:
        raise FileNotFoundError("缺少数据包 SHA256SUMS.csv")
    sources = {str(package / r): sha256_file(package / r) for r in rels}
    sources.update({str(package / "SHA256SUMS.csv"): sha256_file(package / "SHA256SUMS.csv"),
                    str(checkpoint): EXPECTED_CHECKPOINT_SHA256, str(resolved): sha256_file(resolved)})
    model_config = read_json(resolved)["config"]
    shape = tuple(read_json(package / "config.json")["shape"])
    x = np.load(package / "data/test_x.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(package / "data/test_y.npy", mmap_mode="r", allow_pickle=False)
    if x.shape != y.shape or x.ndim != 3 or tuple(x.shape[1:]) != shape or x.dtype != np.float32 or y.dtype != np.float32:
        raise ValueError("测试输入与目标的形状或float32类型不符")
    rows = source_rows(package)
    if any(not 0 <= int(r["local_index"]) < len(x) for r in rows.values()):
        raise ValueError("测试索引越界")
    stage = run.parent / f".tmp_{os.getpid()}_{run.name}"
    stage.mkdir(parents=True, exist_ok=False)
    (stage / "inputs").mkdir()
    (stage / "targets").mkdir()
    manifest = []
    for snr, delay, shift, seconds in batches():
        name = batch_id(snr, delay)
        inputs, targets = [], []
        for i, fid in enumerate(FAMILIES):
            row = rows[fid, snr]
            index = int(row["local_index"])
            xx, yy = np.array(x[index], copy=True), np.array(y[index], copy=True)
            if not np.isfinite(xx).all() or not np.isfinite(yy).all() or not np.sum(yy.astype(np.float64)**2) > 0:
                raise ValueError("源配对非有限或目标为零")
            target = shift_right(yy, shift)
            noise = xx.astype(np.float64) - yy.astype(np.float64)
            inp = xx.copy() if shift == 0 else (target.astype(np.float64) + noise).astype(np.float32)
            with np.load(package / f"families/{fid}.npz", allow_pickle=False) as z:
                for kind in ("main", "front"):
                    if np.count_nonzero(z[kind]) != np.count_nonzero(shift_right(z[kind], shift)):
                        raise ValueError(f"{fid}/{delay}/{kind}被截断")
                support = shift_right(z["snr_support"].astype(bool), shift)
            actual_snr = measured_snr_db(inp, target, support)
            tail = float(np.sum(yy[:, -shift:].astype(np.float64)**2) / np.sum(yy.astype(np.float64)**2)) if shift else 0.0
            manifest.append({"batch_id": name, "array_index": i, "family_id": fid,
                "source_pair_id": row["pair_id"], "source_local_index": index,
                "noise_bundle_id": row["noise_bundle_id"], "normalization": float(row["normalization"]),
                "reference_snr_db": snr, "actual_snr_db": actual_snr,
                "delay_id": delay, "shift_samples": shift, "shift_seconds": seconds,
                "tail_clean_energy_fraction": tail, "input_path": f"inputs/{name}_inputs.npy",
                "target_path": f"targets/{name}_targets.npy"})
            inputs.append(inp)
            targets.append(target)
        np.save(stage / f"inputs/{name}_inputs.npy", np.stack(inputs), allow_pickle=False)
        np.save(stage / f"targets/{name}_targets.npy", np.stack(targets), allow_pickle=False)
    _write_csv_atomic(stage / "manifest.csv", list(manifest[0]), manifest)
    files = {p.relative_to(stage).as_posix(): sha256_file(p) for p in stage.rglob("*") if p.is_file()}
    code_paths = [Path(__file__), REPO_ROOT / "scripts/inference/predict_das.py",
                  REPO_ROOT / "scripts/inference/evaluate_das.py",
                  REPO_ROOT / "scripts/preparation/prepare_e004_controls.py"]
    cfg = {"package_dir": str(package), "checkpoint": str(checkpoint), "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
           "families": list(FAMILIES), "snrs": list(SNRS), "shape": list(shape), "fs_hz": 400,
           "seed": SEED, "precision": "fp32", "device": "cuda", "steps": 15, "clip_denoised": False,
           "model_config": model_config["model"], "diffusion_config": model_config["diffusion"],
           "sources": sources, "files": files, "code_sha256": {str(p.resolve()): sha256_file(p) for p in code_paths},
           "construction": "float64 N=X-Y; X'=shift(Y)+N; float32 storage; delay0 exact source copy"}
    _write_json_atomic(stage / "config.json", cfg)
    _write_json_atomic(stage / "status.json", {"data": "pending", "inference": "pending", "metrics": "pending", "figures": "pending"})
    verify_data(stage)
    os.replace(stage, run)
    update_status(run, data="completed", observations=72)
    return run


def update_status(run, **fields):
    state = read_json(run / "status.json")
    state.update(fields)
    _write_json_atomic(run / "status.json", state)


def verify_data(run):
    """Rebuild expectations with direct slicing, independently of shift_right."""
    run = Path(run).resolve()
    cfg = read_json(run / "config.json")
    if (cfg["families"] != list(FAMILIES) or cfg["snrs"] != list(SNRS)
            or (cfg["precision"], cfg["device"], cfg["steps"], cfg["seed"], cfg["clip_denoised"])
            != ("fp32", "cuda", 15, SEED, False) or cfg["checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA256):
        raise ValueError("冻结的实验协议发生变化")
    for path, expected in {**cfg["sources"], **cfg["code_sha256"]}.items():
        if sha256_file(path) != expected:
            raise ValueError(f"来源或执行代码发生变化：{path}")
    for rel, expected in cfg["files"].items():
        if not (run / rel).resolve().is_relative_to(run) or sha256_file(run / rel) != expected:
            raise ValueError(f"准备产物发生变化：{rel}")
    pkg = Path(cfg["package_dir"])
    frozen = read_json(Path(cfg["checkpoint"]).parent.parent / "resolved_config.json")["config"]
    if cfg["model_config"] != frozen["model"] or cfg["diffusion_config"] != frozen["diffusion"]:
        raise ValueError("模型配置与run_01配置不一致")
    expected_sources = {str(pkg / p) for p in ("manifest.csv", "config.json", "SHA256SUMS.csv", "data/test_x.npy", "data/test_y.npy",
                        *[f"families/{fid}.npz" for fid in FAMILIES])}
    expected_sources.update((cfg["checkpoint"], str(Path(cfg["checkpoint"]).parent.parent / "resolved_config.json")))
    expected_files = {"manifest.csv"} | {f"{kind}/{batch_id(s,d)}_{suffix}.npy" for s,d,_,_ in batches()
                        for kind,suffix in (("inputs","inputs"),("targets","targets"))}
    if set(cfg["sources"]) != expected_sources or set(cfg["files"]) != expected_files:
        raise ValueError("来源或准备文件清单覆盖不完整")
    if cfg["shape"] != read_json(pkg / "config.json")["shape"]:
        raise ValueError("源数组形状协议不一致")
    rows = source_rows(pkg)
    x, y = [np.load(pkg / f"data/test_{kind}.npy", mmap_mode="r", allow_pickle=False) for kind in ("x", "y")]
    with (run / "manifest.csv").open(encoding="utf-8", newline="") as f:
        manifest = list(csv.DictReader(f))
    expected_keys = {(batch_id(s, d), fid) for s, d, _, _ in batches() for fid in FAMILIES}
    if len(manifest) != 72 or {(r["batch_id"], r["family_id"]) for r in manifest} != expected_keys:
        raise ValueError("运行清单缺失或重复条件")
    max_noise_error = 0.0
    for snr, delay, shift, seconds in batches():
        bid = batch_id(snr, delay)
        xx, yy = [np.load(run / kind / f"{bid}_{suffix}.npy", allow_pickle=False)
                  for kind, suffix in (("inputs", "inputs"), ("targets", "targets"))]
        if xx.dtype != np.float32 or yy.dtype != np.float32 or xx.shape != (4, *cfg["shape"]) or yy.shape != xx.shape:
            raise ValueError("准备数组形状或类型错误")
        for i, fid in enumerate(FAMILIES):
            row = rows[fid, snr]
            m = next(r for r in manifest if r["batch_id"] == bid and r["family_id"] == fid)
            if (int(m["array_index"]) != i or int(m["source_local_index"]) != int(row["local_index"])
                or m["source_pair_id"] != row["pair_id"] or float(m["normalization"]) != float(row["normalization"])
                or m["noise_bundle_id"] != row["noise_bundle_id"] or int(m["reference_snr_db"]) != snr
                or m["delay_id"] != delay or int(m["shift_samples"]) != shift or float(m["shift_seconds"]) != seconds
                or m["input_path"] != f"inputs/{bid}_inputs.npy" or m["target_path"] != f"targets/{bid}_targets.npy"):
                raise ValueError("原始配对、尺度或到时映射错误")
            index = int(row["local_index"])
            sx, sy = x[index].astype(np.float64), y[index].astype(np.float64)
            target = np.zeros_like(sy)
            target[:, shift:] = sy[:, :sy.shape[-1]-shift] if shift else sy
            noise = sx - sy
            expected = sx.astype(np.float32) if shift == 0 else (target + noise).astype(np.float32)
            if not np.array_equal(yy[i], target.astype(np.float32)) or not np.array_equal(xx[i], expected):
                raise ValueError("数组不符合直接切片与固定背景公式")
            err = np.max(np.abs(xx[i].astype(np.float64) - yy[i].astype(np.float64) - noise))
            if err > np.finfo(np.float32).eps * max(1.0, float(np.abs(target + noise).max())):
                raise ValueError("背景变化超出float32舍入误差")
            max_noise_error = max(max_noise_error, float(err))
            with np.load(pkg / f"families/{fid}.npz", allow_pickle=False) as z:
                for kind in ("main", "front"):
                    if shift and z[kind][..., -shift:].any():
                        raise ValueError("主体或前缘被截断")
                sup = np.zeros_like(z["snr_support"], dtype=bool)
                sup[shift:] = z["snr_support"][:len(sup)-shift] if shift else z["snr_support"]
            a = np.sum(target[:, sup]**2)
            b = np.sum((xx[i].astype(np.float64)-yy[i].astype(np.float64))[:, sup]**2)
            actual = float(10*np.log10(a/b)) if a > 0 and b > 0 else None
            if actual is None or abs(float(m["actual_snr_db"])-actual) > 1e-10:
                raise ValueError("实测SNR不符")
            tail = float(np.sum(sy[:, -shift:]**2)/np.sum(sy**2)) if shift else 0.0
            if abs(float(m["tail_clean_energy_fraction"])-tail) > 1e-15:
                raise ValueError("尾部截断能量记录不符")
    report = {"passed": True, "source_pairs": 24, "observations": 72, "batches": 18,
              "max_noise_rounding_error": max_noise_error}
    _write_json_atomic(run / "verification/data.json", report)
    return cfg, manifest


def verify_batch(run, cfg, bid):
    directory = run / "predictions" / bid
    meta = read_json(directory / "inference_metadata.json")
    expected = {"status": "completed", "checkpoint_sha256": cfg["checkpoint_sha256"], "precision": "fp32",
                "device": "cuda", "seed": SEED, "diffusion_steps": 15, "clip_denoised": False,
                "prediction_method": "diffusion.p_sample_loop", "model_config": cfg["model_config"],
                "diffusion_config": cfg["diffusion_config"],
                "seed_scheme": "reset seed before each input array; single sequential RNG stream in array index order; one sample per batch"}
    if any(meta.get(k) != v for k, v in expected.items()) or len(meta.get("records", [])) != 1:
        raise ValueError(f"{bid}推理协议不符")
    inp = run / f"inputs/{bid}_inputs.npy"
    pred = directory / prediction_filename(inp)
    rec = meta["records"][0]
    if (rec["input_name"] != inp.name or Path(rec["input_path"]).resolve() != inp.resolve()
        or rec["input_sha256"] != cfg["files"][f"inputs/{inp.name}"]
        or sha256_file(inp) != rec["input_sha256"] or rec["prediction_path"] != pred.name
        or sha256_file(pred) != rec["prediction_sha256"] or rec["num_samples"] != 4
        or rec["shape"] != [4, *cfg["shape"]] or rec["input_dtype"] != "float32" or rec["prediction_dtype"] != "float32"):
        raise ValueError(f"{bid}预测来源不符")
    array = np.load(pred, mmap_mode="r", allow_pickle=False)
    if array.dtype != np.float32 or array.shape != (4, *cfg["shape"]) or not np.isfinite(array).all():
        raise ValueError(f"{bid}预测数组无效")
    return pred, meta


def run_inference(run):
    run = Path(run).resolve()
    cfg, _ = verify_data(run)
    completed = []
    for snr, delay, _, _ in batches():
        bid = batch_id(snr, delay)
        directory = run / "predictions" / bid
        update_status(run, inference="running", active_batch=bid, completed_batches=completed)
        try:
            if not directory.exists():
                log = run / "logs" / f"{bid}.log"
                log.parent.mkdir(exist_ok=True)
                cmd = [sys.executable, "-u", "-B", "-X", "utf8", "-m", "scripts.inference.predict_das",
                       "--checkpoint", cfg["checkpoint"], "--inputs", str(run / f"inputs/{bid}_inputs.npy"),
                       "--output-dir", str(directory), "--device", "cuda", "--precision", "fp32", "--seed", str(SEED)]
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"command": cmd, "started_unix": time.time()}, ensure_ascii=False)+"\n")
                    f.flush()
                    subprocess.run(cmd, cwd=REPO_ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
            _, meta = verify_batch(run, cfg, bid)
            completed.append(bid)
            timing = {"first_batch_seconds": meta["elapsed_seconds"], "estimated_total_inference_seconds": meta["elapsed_seconds"]*18} if len(completed) == 1 else {}
            update_status(run, completed_batches=completed, completed_predictions=4*len(completed), **timing)
            print(f"[{len(completed)}/18] verified {bid}, {meta['elapsed_seconds']:.1f}s", flush=True)
        except BaseException as exc:
            update_status(run, inference="failed", error=repr(exc), completed_batches=completed)
            raise
    update_status(run, inference="completed", active_batch=None, error=None, completed_predictions=72)


def region_metrics(pred, target):
    p, y = np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
    error, energy = np.sum((p-y)**2), np.sum(y*y)
    pc, yc = p-p.mean(), y-y.mean()
    denom = np.linalg.norm(pc)*np.linalg.norm(yc)
    return {"rmse": float(np.sqrt(error/y.size)), "relative_l2": float(np.sqrt(error/energy)) if energy else None,
            "projection_gain": float(np.sum(p*y)/energy) if energy else None,
            "correlation": float(np.sum(pc*yc)/denom) if denom else None}


def score(run):
    run = Path(run).resolve()
    cfg, manifest = verify_data(run)
    rows, evidence = [], {}
    for snr, delay, shift, seconds in batches():
        bid = batch_id(snr, delay)
        path, meta = verify_batch(run, cfg, bid)
        evidence[bid] = {"metadata_sha256": sha256_file(path.parent / "inference_metadata.json"),
                         "prediction_sha256": sha256_file(path), "elapsed_seconds": meta["elapsed_seconds"],
                         "torch_version": meta["torch_version"], "numpy_version": meta["numpy_version"]}
        pred = np.load(path, allow_pickle=False)
        target = np.load(run / f"targets/{bid}_targets.npy", allow_pickle=False)
        for i, fid in enumerate(FAMILIES):
            with np.load(Path(cfg["package_dir"]) / f"families/{fid}.npz", allow_pickle=False) as z:
                masks = shift_right(z["main"].astype(bool), shift)
            origin = next(m for m in manifest if m["batch_id"] == bid and m["family_id"] == fid)
            for packet, mask in enumerate(masks):
                rows.append({"family_id": fid, "packet_index": packet, "reference_snr_db": snr,
                             "delay_id": delay, "shift_seconds": seconds, "actual_snr_db": float(origin["actual_snr_db"]),
                             **region_metrics(pred[i][mask], target[i][mask])})
    if len(rows) != 108:
        raise ValueError("应有108行main区域指标")
    paired = []
    for row in rows:
        base = next(b for b in rows if (b["family_id"], b["packet_index"], b["reference_snr_db"], b["shift_seconds"])
                    == (row["family_id"], row["packet_index"], row["reference_snr_db"], 0.0))
        if row["shift_seconds"]:
            paired.append({k: row[k] for k in ("family_id", "packet_index", "reference_snr_db", "shift_seconds")} |
                {f"{k}_minus_delay0": row[k]-base[k] if row[k] is not None and base[k] is not None else None
                 for k in ("rmse", "relative_l2", "projection_gain", "correlation", "actual_snr_db")})
    _write_csv_atomic(run / "metrics/per_main.csv", list(rows[0]), rows)
    _write_csv_atomic(run / "metrics/paired_comparisons.csv", list(paired[0]), paired)
    _write_json_atomic(run / "verification/predictions.json", {"passed": True, "predictions": 72, "batches": evidence,
        "inference_seconds": sum(x["elapsed_seconds"] for x in evidence.values()), "main_rows": len(rows), "paired_rows": len(paired)})
    update_status(run, inference="completed", metrics="completed", completed_predictions=72)
    return cfg, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify", "score", "all"))
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--package-dir", type=Path, default=DEFAULT_PACKAGE_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    if args.action in ("prepare", "all"):
        prepare(args.package_dir, args.run_dir, args.checkpoint)
    if args.action in ("run", "all"):
        run_inference(args.run_dir)
    if args.action == "verify":
        verify_data(args.run_dir)
    if args.action in ("score", "all"):
        score(args.run_dir)


if __name__ == "__main__":
    main()
