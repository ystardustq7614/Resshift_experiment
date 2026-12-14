"""Run the six sample-0 conditions through the existing 15-step evaluator."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from scripts.preparation.prepare_control_inputs import digest


ROOT = Path(__file__).resolve().parents[2]
ALPHAS = [0, 0.125, 0.25, 0.5, 0.75, 1]
SEED = 20261027


def run(data_dir, output_dir, checkpoint):
    data_dir, output_dir, checkpoint = (Path(p).resolve() for p in (data_dir, output_dir, checkpoint))
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    if output_dir.is_relative_to(data_dir):
        raise ValueError("Output must be outside the input data directory.")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    preparation = data_dir / "preparation.json"
    metadata = json.loads(preparation.read_text(encoding="utf-8"))
    if metadata["status"] != "completed" or metadata["original_sample_indices"] != [0]:
        raise ValueError("Expected completed sample-0 preparation.")
    if [case["alpha"] for case in metadata["cases"]] != ALPHAS:
        raise ValueError("Expected the six agreed noise amplitudes.")
    data_range = float(metadata["ssim_data_range"])
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("Invalid fixed SSIM data range.")
    reference = None
    for case in metadata["cases"]:
        folder = data_dir / ("alpha_" + str(case["alpha"]).replace(".", "p"))
        expected_paths = {folder / "test_x.npy", folder / "test_y.npy"}
        paths = {(data_dir / item["path"]).resolve() for item in case["files"]}
        if paths != expected_paths or len(case["files"]) != 2:
            raise ValueError("Unexpected input paths in preparation manifest.")
        for item in case["files"]:
            path = data_dir / item["path"]
            if digest(path) != item["sha256"]:
                raise ValueError(f"Input hash mismatch: {path}")
            array = np.load(path, allow_pickle=False)
            if array.dtype != np.float32 or array.shape != (1, 128, 4096) or not np.isfinite(array).all():
                raise ValueError(f"Invalid input array: {path}")
        target = np.load(folder / "test_y.npy", allow_pickle=False)
        if reference is not None:
            np.testing.assert_array_equal(target, reference)
        reference = target

    evaluator = ROOT / "scripts/inference/evaluate_das.py"
    state = {"status": "running", "original_sample_indices": [0], "seed": SEED,
             "precision": "bf16", "diffusion_steps": 15, "clip_denoised": False,
             "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
             "preparation": str(preparation), "preparation_sha256": digest(preparation),
             "evaluator_sha256": digest(evaluator), "runner_sha256": digest(Path(__file__)),
             "cases": []}
    output_dir.mkdir(parents=True)
    manifest = output_dir / "run.json"
    manifest.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    started = time.perf_counter()
    try:
        for alpha in ALPHAS:
            name = "alpha_" + str(alpha).replace(".", "p")
            folder = output_dir / name
            folder.mkdir()
            result_path = folder / "evaluation_results.json"
            command = [sys.executable, "-X", "utf8", "-B", "-u",
                       "-m", "scripts.inference.evaluate_das",
                       "--checkpoint", str(checkpoint), "--data-dir", str(data_dir / name),
                       "--output", str(result_path), "--device", "cuda", "--precision", "bf16",
                       "--seed", str(SEED), "--ssim-data-range", str(data_range)]
            case = {"alpha": alpha, "status": "running", "command": command,
                    "log": f"{name}/inference.log", "result": f"{name}/evaluation_results.json"}
            state["cases"].append(case)
            manifest.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            print(f"Starting alpha={alpha}; log: {folder / 'inference.log'}", flush=True)
            with (folder / "inference.log").open("xb") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONUTF8": "1"}, check=True)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            assert result["status"] == "completed" and result["num_samples"] == 1
            assert result["seed"] == SEED and result["precision"] == "bf16"
            assert result["diffusion_steps"] == 15 and result["clip_denoised"] is False
            for kind in ("inputs", "targets", "predictions", "absolute_errors"):
                saved = np.load(folder / result[kind + "_path"], allow_pickle=False)
                assert saved.shape == (1, 128, 4096) and saved.dtype == np.float32
                assert np.isfinite(saved).all()
                if kind in ("inputs", "targets"):
                    source = data_dir / name / ("test_x.npy" if kind == "inputs" else "test_y.npy")
                    np.testing.assert_array_equal(saved, np.load(source, allow_pickle=False))
            case.update(status="completed", elapsed_seconds=result["elapsed_seconds"],
                        prediction_sha256=digest(folder / result["predictions_path"]))
            manifest.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            print(f"Completed alpha={alpha}", flush=True)
        assert digest(checkpoint) == state["checkpoint_sha256"]
        assert digest(preparation) == state["preparation_sha256"]
        for condition in metadata["cases"]:
            for item in condition["files"]:
                assert digest(data_dir / item["path"]) == item["sha256"]
        state["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        if state["cases"] and state["cases"][-1]["status"] == "running":
            state["cases"][-1]["status"] = "failed"
        raise
    finally:
        state["elapsed_seconds"] = time.perf_counter() - started
        manifest.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print(f"All six conditions completed: {manifest}", flush=True)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/noise_amplitude_sweep")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/noise_amplitude_sweep_20261113")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/das_4gpu/checkpoints/last.pt")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.checkpoint)
