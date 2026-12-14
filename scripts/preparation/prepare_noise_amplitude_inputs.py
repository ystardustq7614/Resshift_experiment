"""Prepare the six agreed noise amplitudes for original test sample 0."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.preparation.prepare_control_inputs import digest


def prepare(data_dir, output_dir):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    if output_dir == data_dir or output_dir.is_relative_to(data_dir):
        raise ValueError("Output must be outside the source data directory.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    paths = [data_dir / f"test_{kind}.npy" for kind in ("x", "y")]
    original_x, original_y = (np.load(p, mmap_mode="r", allow_pickle=False) for p in paths)
    if original_x.shape != original_y.shape or original_y.ndim != 3 or original_y.shape[0] == 0:
        raise ValueError("Expected matching nonempty [sample,channel,time] arrays.")
    if original_y.shape[1:] != (128, 4096):
        raise ValueError("Expected the original model input size 128x4096.")
    if original_x.dtype != np.float16 or original_y.dtype != np.float16:
        raise ValueError("Expected original float16 source arrays.")
    signal = original_y[0:1].astype(np.float32)
    noisy = original_x[0:1].astype(np.float32)
    if not np.isfinite(signal).all() or not np.isfinite(noisy).all():
        raise ValueError("Selected source sample contains NaN/Inf.")
    noise = noisy - signal
    noise_energy = float(np.sum(noise.astype(np.float64)**2))
    if noise_energy <= 0:
        raise ValueError("Selected sample must contain nonzero noise.")
    data_range = float(original_y.max()) - float(original_y.min())
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("Clean source must have a finite positive SSIM data range.")
    source_hashes = {str(p): digest(p) for p in paths}
    tolerance = float(8 * np.finfo(np.float32).eps * (np.max(np.abs(signal)) + np.max(np.abs(noise))))
    output_dir.mkdir(parents=True)
    cases = []
    for alpha in (0, 0.125, 0.25, 0.5, 0.75, 1):
        folder = output_dir / ("alpha_" + str(alpha).replace(".", "p"))
        folder.mkdir()
        mixed = signal + np.float32(alpha) * noise
        files = []
        for kind, expected in (("x", mixed), ("y", signal)):
            path = folder / f"test_{kind}.npy"
            with path.open("xb") as stream:
                np.save(stream, expected, allow_pickle=False)
            saved = np.load(path, allow_pickle=False)
            assert saved.dtype == np.float32 and saved.shape == (1, 128, 4096)
            assert np.isfinite(saved).all()
            np.testing.assert_array_equal(saved, expected)
            files.append({"path": str(path.relative_to(output_dir)), "sha256": digest(path),
                          "shape": list(saved.shape), "dtype": str(saved.dtype)})
        actual = np.load(folder / "test_x.npy", allow_pickle=False)
        residual = actual.astype(np.float64) - signal.astype(np.float64)
        error = float(np.max(np.abs(residual - alpha * noise.astype(np.float64))))
        assert error <= tolerance
        energy_ratio = float(np.sum(residual**2) / noise_energy)
        np.testing.assert_allclose(energy_ratio, alpha**2, rtol=1e-5, atol=1e-12)
        if alpha == 0:
            np.testing.assert_array_equal(actual, signal)
        if alpha == 1:
            np.testing.assert_allclose(actual, noisy, rtol=0, atol=tolerance)
        cases.append({"alpha": alpha, "files": files, "checks_passed": True,
                      "max_noise_scaling_error": error, "noise_energy_ratio": energy_ratio,
                      "max_error_vs_original_input": float(np.max(np.abs(actual - noisy))) if alpha == 1 else None})
    assert source_hashes == {str(p): digest(p) for p in paths}
    record = {"status": "completed", "original_sample_indices": [0],
              "source_shape": list(original_y.shape), "source_sha256": source_hashes,
              "formula": "S=float32(Y[0:1]); N=float32(X[0:1])-S; input=S+float32(alpha)*N; target=S",
              "normalization": "original paired scale; no rescaling or clipping",
              "array_layout": "[sample,channel,time]", "ssim_data_range": data_range,
              "ssim_data_range_source": "full original test_y max-min",
              "source_unchanged": True, "noise_scaling_absolute_tolerance": tolerance,
              "generator_sha256": digest(Path(__file__)), "cases": cases}
    metadata = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with (output_dir / "preparation.json").open("x", encoding="utf-8") as stream:
        stream.write(metadata)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/noise_amplitude_sweep"))
    args = parser.parse_args()
    result = prepare(args.data_dir, args.output_dir)
    print(f"Prepared {len(result['cases'])} cases; all saved-array, endpoint, noise-scaling and source-integrity checks passed.")
    print(f"Output: {args.output_dir.resolve()}; SSIM data range: {result['ssim_data_range']}")
