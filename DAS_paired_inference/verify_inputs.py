"""Verify the five-file kit and the indexed, normalized paired inputs."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC_HASH = "a0e9afe855740ba6c564a8e2a74a1a89836a4877f0d85e36e8c0ff5bef6b8260"
SHAPE = (128, 4096)
SIZES = {"pilot": 16, "main": 576, "main-rest": 560, "extra": 480}
FILES = {"prepare_inputs.py", "verify_inputs.py", "README.md", "manifest.csv"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def check_kit():
    with (HERE / "SHA256SUMS.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(FILES) and {r["file"] for r in rows} == FILES,
            "Incomplete kit checksum list")
    for r in rows:
        path = HERE / r["file"]
        require(path.stat().st_size == int(r["bytes"]) and file_sha(path) == r["sha256"],
                "Kit file changed: " + path.name)


def cases(stage):
    data = (HERE / "manifest.csv").read_bytes()
    require(sha(data) == SPEC_HASH, "Use the unmodified manifest.csv from this kit")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    select = {
        "pilot": lambda x: x["pilot"] == "1",
        "main": lambda x: x["mode"] == "original",
        "main-rest": lambda x: x["mode"] == "original" and x["pilot"] == "0",
        "extra": lambda x: x["mode"] in ("local", "swap"),
    }[stage]
    batch = [r for r in rows if select(r)]
    require(len(batch) * 4 == SIZES[stage] and len(set(r["case_id"] for r in batch)) == len(batch),
            "Invalid or duplicate cases")
    return batch


def index_bytes(batch):
    buf = io.StringIO(newline="")
    fields = ["input_row", "sample_id", "case_id", "arm", "normalization",
              "seed_1", "seed_2", "seed_3", "input_sha256"]
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(fields)
    for k, r in enumerate(batch):
        for offset, arm in enumerate("ABCD"):
            seed = int(r["seed_1"])
            writer.writerow([4*k + offset, r["case_id"] + "_" + arm, r["case_id"],
                             arm, r["normalization"], seed, seed+1, seed+2, r[arm+"_sha256"]])
    return buf.getvalue().encode("utf-8")


def read_array(path, n):
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    require(isinstance(x, np.ndarray) and x.shape == (n,) + SHAPE and x.dtype == np.dtype("<f4"),
            f"{path.name}: expected float32 [{n},128,4096]")
    require(x.offset + x.nbytes == path.stat().st_size, "Unexpected trailing data")
    return x


def check_data(folder, stage):
    batch = cases(stage)
    index = (folder / "input_index.csv").read_bytes()
    require(index == index_bytes(batch), "Index changed or does not match stage")
    arr = read_array(folder / "inputs.npy", len(batch)*4)
    for k, r in enumerate(batch):
        for offset, arm in enumerate("ABCD"):
            a = arr[k*4 + offset]
            require(np.isfinite(a).all() and sha(a.tobytes(order="C")) == r[arm+"_sha256"],
                    "Unexpected input at " + r["case_id"] + " " + arm)
    del arr
    return {"status": "INPUTS_VERIFIED", "stage": stage, "shape": [len(batch)*4, *SHAPE],
            "scale": "normalized", "dtype": "float32", "fs_hz": 400,
            "manifest_sha256": SPEC_HASH, "index_sha256": sha(index),
            "inputs_sha256": file_sha(folder / "inputs.npy")}


def main():
    par = argparse.ArgumentParser(description=__doc__)
    par.add_argument("--inputs", type=Path, required=True, help="Output folder of prepare_inputs.py")
    par.add_argument("--predictions", type=Path, help="Optional single .npy, shape and finite values only")
    args = par.parse_args()
    check_kit()
    receipt = json.loads((args.inputs / "receipt.json").read_bytes())
    expected = check_data(args.inputs, receipt["stage"])
    require(receipt == expected, "Receipt mismatch")
    print("PASS inputs:", expected["stage"], expected["shape"], expected["inputs_sha256"])
    if args.predictions:
        pred = read_array(args.predictions, expected["shape"][0])
        for k, row in enumerate(pred):
            require(np.isfinite(row).all(), f"Non-finite prediction at row {k}")
        print("PASS shape and finite values only. Predictions SHA256:", file_sha(args.predictions))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit("FAIL: " + str(exc))
