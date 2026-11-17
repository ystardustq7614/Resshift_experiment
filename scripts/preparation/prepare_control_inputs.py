"""Build clean-only and noise-only test inputs without changing source arrays."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def prepare(data_dir, output_dir):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    if output_dir.is_relative_to(data_dir):
        raise ValueError("Output must be outside the source data directory.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    paths = [data_dir / f"test_{kind}.npy" for kind in ("x", "y")]
    x, y = (np.load(p, mmap_mode="r", allow_pickle=False) for p in paths)
    if x.shape != y.shape or x.ndim != 3 or min(x.shape) == 0:
        raise ValueError("Expected matching nonempty [sample,channel,time] arrays.")
    if x.dtype != np.float16 or y.dtype != np.float16:
        raise ValueError("Expected original float16 source arrays.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Source arrays contain NaN/Inf.")
    data_range = float(y.max()) - float(y.min())
    if data_range <= 0:
        raise ValueError("Clean source must have a positive SSIM data range.")
    hashes = {str(p): digest(p) for p in paths}
    output_dir.mkdir(parents=True)
    files = []
    for mode, dtype in (("clean_only", np.float16), ("noise_only", np.float32)):
        folder = output_dir / mode
        folder.mkdir()
        arrays = [np.lib.format.open_memmap(folder / f"test_{kind}.npy", mode="w+",
                  dtype=dtype, shape=y.shape) for kind in ("x", "y")]
        for i in range(len(y)):
            arrays[0][i] = y[i] if mode == "clean_only" else x[i].astype(np.float32) - y[i].astype(np.float32)
            arrays[1][i] = y[i] if mode == "clean_only" else 0
        for array in arrays:
            array.flush()
        del array, arrays
        for path in sorted(folder.glob("*.npy")):
            a = np.load(path, mmap_mode="r", allow_pickle=False)
            assert a.shape == y.shape and np.isfinite(a).all()
            for i in range(len(y)):
                expected = y[i] if mode == "clean_only" else (
                    x[i].astype(np.float32) - y[i].astype(np.float32) if path.stem == "test_x" else np.zeros_like(y[i]))
                np.testing.assert_array_equal(a[i], expected)
            files.append({"path": str(path.relative_to(output_dir)), "dtype": str(a.dtype),
                          "shape": list(a.shape), "sha256": digest(path)})
    assert hashes == {str(p): digest(p) for p in paths}
    metadata = {"status": "completed", "source_sha256": hashes, "files": files,
                "clean_only": "input=Y, target=Y", "noise_only": "input=float32(X)-float32(Y), target=0",
                "normalization": "original paired scale; no rescaling or clipping",
                "ssim_data_range": data_range,
                "inference": "python -m scripts.inference.evaluate_das --data-dir <mode folder> --checkpoint <trusted checkpoint> --ssim-data-range <ssim_data_range>; reset the same seed for each mode"}
    (output_dir / "preparation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/weak_signal_controls"))
    args = parser.parse_args()
    record = prepare(args.data_dir, args.output_dir)
    print(f"Prepared {len(record['files'])} arrays; SSIM data range: {record['ssim_data_range']}")
