"""Make paired validation inputs from the unchanged v2a ZIP or its extracted root."""
import argparse
import csv
import io
import json
import sys
import zipfile
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import numpy as np
import verify_inputs as vi

CONFIG_SHA = "1d37eb1c6e8de3267b3926ca309b315519103e3cf75b4e36f3a39d33f35cda48"
SOURCE_INDEX_SHA = "db9cbf607724a0e646db78a7df1bff86a3faa76f33dcc0bf9065480161ab03b6"


def read_member(source, key, expected):
    if isinstance(source, zipfile.ZipFile):
        vi.require(source.namelist().count(key) == 1, "Missing or duplicate: " + key)
        size = source.getinfo(key).file_size
    else:
        member = (source / key).resolve()
        vi.require(source in member.parents, "Unexpected source path")
        size = member.stat().st_size
    vi.require(0 < size <= 24 * 1024**2, "Unexpected size: " + key)
    data = source.read(key) if isinstance(source, zipfile.ZipFile) else member.read_bytes()
    vi.require(vi.sha(data) == expected, "Wrong v2a file: " + key)
    return data


def build(source, dest, stage):
    batch = vi.cases(stage)
    config = json.loads(read_member(source, "config.json", CONFIG_SHA))
    vi.require(config["fs_hz"] == 400 and tuple(config["shape"]) == vi.SHAPE,
               "Wrong sampling rate or shape")
    text = read_member(source, "manifest.csv", SOURCE_INDEX_SHA).decode("utf-8-sig")
    idx = {r["pair_id"]: r for r in csv.DictReader(io.StringIO(text))
           if r["split"] == "val" and r["phase_count"] == "2"}
    hashes = {r["family_id"]: r["family_sha256"] for r in batch}

    @lru_cache(maxsize=3)
    def family(fid):
        raw = read_member(source, "families/" + fid + ".npz", hashes[fid])
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            parts, noise = f["packet_clean"], f["n0"]
        vi.require(parts.shape == (2,) + vi.SHAPE and noise.shape == vi.SHAPE
                   and parts.dtype == noise.dtype == np.dtype("<f4"), "Unexpected family: " + fid)
        return parts, noise

    for r in batch:
        fid = r["family_id"]
        is_orig = r["mode"] == "original"
        ref = idx[r["case_id"] if is_orig else fid + "_snr+15"]
        vi.require(ref["family_id"] == fid and float(ref["normalization"]) == float(r["normalization"])
                   and (not is_orig or float(ref["noise_scale"]) == float(r["noise_scale"])),
                   "Wrong reference: " + r["case_id"])
    dest.mkdir(parents=True, exist_ok=False)
    matrix = np.lib.format.open_memmap(dest / "inputs.npy", mode="w+", dtype="<f4",
                                       shape=(4*len(batch),) + vi.SHAPE)
    for k, r in enumerate(batch):
        parts, _ = family(r["family_id"])
        _, n0 = family(r["noise_family"])
        pos = int(r["weak_position"])
        s = parts[1-pos].astype(np.float64)
        w = parts[pos].astype(np.float64)
        beta = np.float32(float(r["noise_scale"]))
        n = np.multiply(n0, beta, dtype=np.float32).astype(np.float64)
        q = float(r["normalization"])
        for offset, raw in enumerate(((s+w)+n, s+n, w+n, n)):
            a = np.ascontiguousarray(raw / q, dtype="<f4")
            arm = "ABCD"[offset]
            vi.require(vi.sha(a.tobytes()) == r[arm+"_sha256"],
                       "Input fingerprint mismatch: " + r["case_id"] + " " + arm)
            matrix[4*k+offset] = a
    matrix.flush()
    del matrix
    family.cache_clear()
    with (dest / "input_index.csv").open("xb") as f:
        f.write(vi.index_bytes(batch))
    receipt = vi.check_data(dest, stage)
    with (dest / "receipt.json").open("x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    print("PASS inputs:", stage, receipt["shape"], receipt["inputs_sha256"])


def main():
    par = argparse.ArgumentParser(description=__doc__)
    par.add_argument("--source", required=True, type=Path, help="Original v2a ZIP or extracted data root")
    par.add_argument("--out", required=True, type=Path, help="A NEW folder for the inputs")
    par.add_argument("--stage", choices=vi.SIZES, default="pilot")
    args = par.parse_args()
    vi.require(Path(vi.__file__).resolve() == Path(__file__).with_name("verify_inputs.py").resolve(),
               "Wrong verification module")
    vi.check_kit()
    src, dest = args.source.resolve(), args.out.resolve()
    vi.require(not dest.exists(), "Output already exists. Choose a new --out directory.")
    vi.require(src not in dest.parents, "Use an output directory outside the source dataset")
    manager = nullcontext(src) if src.is_dir() else zipfile.ZipFile(src)
    with manager as source:
        build(source, dest, args.stage)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit("FAIL: " + str(exc))
