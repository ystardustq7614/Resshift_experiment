import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.preparation import prepare_e005_regions as prep

V2A_ROOT = Path(r"E:\VS project\261023_Yuqing_Resshift_expertiment\DAS-Data\das_semisynthetic_v2a")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_sha256sums(pkg_dir: Path) -> None:
    rows = []
    for path in sorted(pkg_dir.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS.csv":
            continue
        rel = path.relative_to(pkg_dir).as_posix()
        rows.append((rel, path.stat().st_size, _sha256(path)))
    with (pkg_dir / "SHA256SUMS.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["file", "bytes", "sha256"])
        for row in rows:
            writer.writerow(row)


def _independent_packet_masks(center, slope, freq, seed, n_ch=16, n_t=256, fs=400.0):
    """Independent scalar-loop reference implementation of the arrival & window rules."""
    rng = np.random.RandomState(seed)
    _ = rng.uniform(0.65, 1.35, 12)
    _ = rng.rand()
    _ = rng.normal(size=n_t)
    ctrl_x = np.linspace(0.0, n_ch - 1, 10)
    ctrl_y = rng.normal(0.0, 0.010, 10)
    jitter = np.interp(np.arange(n_ch, dtype=np.float64), ctrl_x, ctrl_y)
    curvature = rng.uniform(-2.5e-6, 2.5e-6)
    half_w = 3.0 / freq

    main = np.zeros((n_ch, n_t), dtype=np.bool_)
    front = np.zeros((n_ch, n_t), dtype=np.bool_)
    following = np.zeros((n_ch, n_t), dtype=np.bool_)
    arrivals = np.zeros(n_ch, dtype=np.float64)
    for ch in range(n_ch):
        c = float(ch) - 0.5 * float(n_ch - 1)
        arr = float(center) + float(slope) * c + curvature * (c * c) + float(jitter[ch])
        arrivals[ch] = arr
        lo = arr - half_w
        hi = arr + half_w
        for k in range(n_t):
            tk = float(k) / float(fs)
            in_main = (tk >= lo) and (tk <= hi)
            main[ch, k] = in_main
            front[ch, k] = in_main and (tk <= arr)
            following[ch, k] = tk > hi
    return main, front, following, arrivals, half_w


def _build_toy_v2a_package(
    pkg_dir: Path,
    n_ch: int = 16,
    n_t: int = 256,
    fs_hz: int = 400,
    non_alpha_train_order: bool = True,
) -> None:
    """Build a self-consistent minimal v2a-like package with train/val/test."""
    (pkg_dir / "data").mkdir(parents=True, exist_ok=True)
    (pkg_dir / "families").mkdir(parents=True, exist_ok=True)

    # Deliberately map local_index=0 -> train_0010, local_index=1 -> train_0002, etc.
    # when non_alpha_train_order=True to prove manifest local_index (not filename sort) drives row order.
    if non_alpha_train_order:
        train_specs = [
            ("train_0010", 1, [0.22], [0.001], [24.0], None, [101]),
            ("train_0002", 2, [0.18, 0.44], [0.001, -0.001], [30.0, 30.0], 0, [102, 103]),
            ("train_0007", 2, [0.19, 0.45], [-0.001, 0.001], [28.0, 32.0], 1, [104, 105]),
            ("train_0001", 1, [0.30], [-0.0015], [26.0], None, [106]),
        ]
    else:
        train_specs = [
            ("train_0000", 1, [0.22], [0.001], [24.0], None, [101]),
            ("train_0001", 2, [0.18, 0.44], [0.001, -0.001], [30.0, 30.0], 0, [102, 103]),
            ("train_0002", 2, [0.19, 0.45], [-0.001, 0.001], [28.0, 32.0], 1, [104, 105]),
            ("train_0003", 1, [0.30], [-0.0015], [26.0], None, [106]),
        ]

    val_specs = [
        ("val_0000", 1, [0.25], [0.001], [25.0], None, [201]),
        ("val_0001", 2, [0.18, 0.44], [0.001, -0.001], [30.0, 28.0], 1, [202, 203]),
    ]
    test_specs = [
        ("test_0000", 2, [0.17, 0.43], [-0.001, 0.001], [32.0, 30.0], 0, [301, 302]),
    ]

    rng = np.random.default_rng(20261214)
    family_metadata = []
    manifest_rows = []
    split_arrays = {"train": ([], []), "val": ([], []), "test": ([], [])}

    for split, specs in (("train", train_specs), ("val", val_specs), ("test", test_specs)):
        for idx, (fid, phase_count, centers, slopes, freqs, weak_pos, seeds) in enumerate(specs):
            y_raw = rng.normal(0.0, 20.0, (n_ch, n_t)).astype(np.float32)
            n0 = rng.normal(0.0, 10.0, (n_ch, n_t)).astype(np.float32)
            snr_support = np.ones(n_t, dtype=np.bool_)

            entry = {
                "family_id": fid,
                "split": split,
                "phase_count": phase_count,
                "training_snr": 0 if split == "train" else None,
                "directions": [1 if s >= 0 else -1 for s in slopes],
                "frequency_bands": [1] * phase_count,
                "frequencies": freqs,
                "slopes": slopes,
                "centers": centers,
                "weak_position": weak_pos,
                "weak_ratio_band": None if phase_count == 1 else 1,
                "weak_ratio": None if phase_count == 1 else 0.3,
                "waveform_seeds": seeds,
                "noise_seed": 1000 + idx,
                "noise_bundle_id": f"{split}_noise_00",
                "coefficients": [1.0] if phase_count == 1 else ([0.3, 1.0] if weak_pos == 0 else [1.0, 0.3]),
                "clean_scale": 50.0,
                "path": f"families/{fid}.npz",
                "packet_truth_available": split != "train",
            }
            family_metadata.append(entry)

            fam_payload = {"y": y_raw, "n0": n0, "snr_support": snr_support}
            if split != "train":
                masks, _, _ = prep.reconstruct_family_masks(entry, n_ch, n_t, float(fs_hz))
                fam_payload["main"] = masks["main"]
                fam_payload["front"] = masks["front"]
                fam_payload["following"] = masks["following"]
                fam_payload["packet_clean"] = np.zeros((phase_count, n_ch, n_t), dtype=np.float32)
            np.savez(pkg_dir / "families" / f"{fid}.npz", **fam_payload)

            b = 1.0
            raw = (y_raw + (n0 * b).astype(np.float32)).astype(np.float32)
            q = float(np.percentile(np.abs(raw), 99.5))
            x_norm = (raw / q).astype(np.float32)
            y_norm = (y_raw / q).astype(np.float32)
            split_arrays[split][0].append(x_norm)
            split_arrays[split][1].append(y_norm)
            manifest_rows.append(
                {
                    "split": split,
                    "local_index": idx,
                    "pair_id": f"{fid}_snr+00",
                    "family_id": fid,
                    "noise_bundle_id": entry["noise_bundle_id"],
                    "phase_count": phase_count,
                    "target_snr_db": 0,
                    "noise_scale": b,
                    "normalization": q,
                }
            )

    for split in ("train", "val", "test"):
        np.save(pkg_dir / "data" / f"{split}_x.npy", np.stack(split_arrays[split][0], axis=0))
        np.save(pkg_dir / "data" / f"{split}_y.npy", np.stack(split_arrays[split][1], axis=0))

    cfg = {
        "dataset_id": "toy_v2a_e005",
        "fs_hz": fs_hz,
        "shape": [n_ch, n_t],
        "dtype": "float32",
        "family_counts": {"train": len(train_specs), "val": len(val_specs), "test": len(test_specs)},
        "pair_counts": {"train": len(train_specs), "val": len(val_specs), "test": len(test_specs)},
    }
    (pkg_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (pkg_dir / "family_metadata.json").write_text(json.dumps(family_metadata, indent=2), encoding="utf-8")
    with (pkg_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "local_index",
                "pair_id",
                "family_id",
                "noise_bundle_id",
                "phase_count",
                "target_snr_db",
                "noise_scale",
                "normalization",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    _write_sha256sums(pkg_dir)


class E005RegionPreparationTests(unittest.TestCase):
    def test_fixed_seed_and_inclusive_window_boundaries_match_independent_reference(self):
        # First verify general fixed-seed reconstruction matches independent scalar loop.
        m1, f1, fol1, min_s, max_e = prep.reconstruct_packet_masks(
            center=0.30, slope=0.0012, carrier_frequency=24.0, waveform_seed=20270000,
            n_channels=16, n_time=256, fs_hz=400.0,
        )
        ref_m, ref_f, ref_fol, arrivals, half_w = _independent_packet_masks(
            0.30, 0.0012, 24.0, 20270000, n_ch=16, n_t=256, fs=400.0
        )
        np.testing.assert_array_equal(m1, ref_m)
        np.testing.assert_array_equal(f1, ref_f)
        np.testing.assert_array_equal(fol1, ref_fol)
        self.assertAlmostEqual(min_s, float((arrivals - half_w).min()), places=15)
        self.assertAlmostEqual(max_e, float((arrivals + half_w).max()), places=15)

        # Construct a case where channel 0 hits exact sample grid boundaries:
        # half_width = 3 / 24.0 = 0.125 s = exactly 50 samples at 400 Hz.
        # Choose center so channel 0 arrival equals exactly 100 / 400 = 0.25 s.
        seed = 98765
        ref_only = _independent_packet_masks(0.0, 0.0, 24.0, seed, n_ch=16, n_t=256, fs=400.0)
        offset_ch0 = ref_only[3][0]  # curvature * c0^2 + jitter[0]
        target_arrival = 100.0 / 400.0  # 0.25 s
        center_exact = target_arrival - offset_ch0
        m_b, f_b, fol_b, _, _ = prep.reconstruct_packet_masks(
            center=center_exact, slope=0.0, carrier_frequency=24.0, waveform_seed=seed,
            n_channels=16, n_time=256, fs_hz=400.0,
        )
        # Re-check exact boundary value on channel 0 to verify inclusive endpoints when exact.
        actual_arr = center_exact + offset_ch0
        self.assertEqual(actual_arr, target_arrival)
        # Sample 50 (0.125s == arrival - half_width): main=True, front=True, following=False
        self.assertFalse(bool(m_b[0, 49]))
        self.assertTrue(bool(m_b[0, 50]))
        self.assertTrue(bool(f_b[0, 50]))
        self.assertFalse(bool(fol_b[0, 50]))
        # Sample 100 (0.250s == arrival): main=True, front=True, following=False
        self.assertTrue(bool(m_b[0, 100]))
        self.assertTrue(bool(f_b[0, 100]))
        self.assertFalse(bool(f_b[0, 101]))
        # Sample 150 (0.375s == arrival + half_width): main=True, front=False, following=False
        self.assertTrue(bool(m_b[0, 150]))
        self.assertFalse(bool(f_b[0, 150]))
        self.assertFalse(bool(fol_b[0, 150]))
        # Sample 151 (0.3775s > arrival + half_width): main=False, front=False, following=True
        self.assertFalse(bool(m_b[0, 151]))
        self.assertTrue(bool(fol_b[0, 151]))
        self.assertTrue(bool(fol_b[0, 151:].all()))

    def test_prepare_respects_manifest_local_index_order_and_single_two_packet_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "toy_v2a"
            out = root / "regions_v1"
            _build_toy_v2a_package(pkg, non_alpha_train_order=True)

            report = prep.prepare_e005_regions(pkg, out)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["val_test_reconstruction_check"]["families_checked"], 3)
            self.assertEqual(report["val_test_reconstruction_check"]["packets_checked"], 5)
            self.assertEqual(report["val_test_reconstruction_check"]["diff_counts"], {"main": 0, "front": 0, "following": 0})
            self.assertEqual(report["train_generation_check"]["families_published"], 4)
            self.assertEqual(report["train_generation_check"]["packets_published"], 6)

            with (out / "index.csv").open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["local_index"]) for r in rows], [0, 1, 2, 3])
            # Must follow manifest local_index order, NOT alphabetical family_id order!
            self.assertEqual([r["family_id"] for r in rows], ["train_0010", "train_0002", "train_0007", "train_0001"])
            self.assertEqual([r["weak_position"] for r in rows], ["", "0", "1", ""])

            identity = json.loads((out / "identity.json").read_text(encoding="utf-8"))
            self.assertEqual(identity["protocol_version"], prep.REGION_PROTOCOL_VERSION)
            self.assertEqual(identity["dataset_id"], "toy_v2a_e005")
            # Ensure no machine-specific paths leaked into content identity.
            self.assertNotIn(str(pkg), json.dumps(identity))
            self.assertNotIn(str(out), json.dumps(identity))

            # Every published npz contains only main/front/following bool masks (no clean target y).
            for row in rows:
                npz_path = out / row["mask_path"]
                self.assertEqual(_sha256(npz_path), row["mask_sha256"])
                with np.load(npz_path, allow_pickle=False) as z:
                    self.assertEqual(set(z.files), {"main", "front", "following"})
                    for key in ("main", "front", "following"):
                        self.assertEqual(z[key].dtype, np.bool_)
                        self.assertEqual(z[key].shape, (int(row["phase_count"]), 16, 256))

            # Refuses to overwrite existing target directory.
            with self.assertRaises(FileExistsError):
                prep.prepare_e005_regions(pkg, out)

    def test_rejects_swapped_manifest_index_and_val_mask_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Case 1: swapped family_id between local_index 0 and 1 in manifest.csv (even with updated SHA256SUMS).
            pkg1 = root / "swapped_pkg"
            _build_toy_v2a_package(pkg1, non_alpha_train_order=False)
            manifest_path = pkg1 / "manifest.csv"
            with manifest_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
                fieldnames = f.readline()
            rows[0]["family_id"], rows[1]["family_id"] = rows[1]["family_id"], rows[0]["family_id"]
            with manifest_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            _write_sha256sums(pkg1)
            out1 = root / "out1"
            with self.assertRaises(ValueError):
                prep.prepare_e005_regions(pkg1, out1)
            self.assertFalse(out1.exists())

            # Case 2: corrupted val mask triggers zero-diff rejection and leaves no output directory.
            pkg2 = root / "bad_val_pkg"
            _build_toy_v2a_package(pkg2, non_alpha_train_order=False)
            val_npz = pkg2 / "families" / "val_0000.npz"
            with np.load(val_npz, allow_pickle=False) as z:
                data = {k: z[k].copy() for k in z.files}
            data["main"][0, 0, 0] = ~data["main"][0, 0, 0]
            np.savez(val_npz, **data)
            _write_sha256sums(pkg2)
            out2 = root / "out2"
            with self.assertRaisesRegex(RuntimeError, "零差异"):
                prep.prepare_e005_regions(pkg2, out2)
            self.assertFalse(out2.exists())

    def test_rejects_overlapping_two_packet_train_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "overlap_pkg"
            _build_toy_v2a_package(pkg, non_alpha_train_order=False)
            meta_path = pkg / "family_metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for e in meta:
                if e["family_id"] == "train_0001":
                    e["centers"] = [0.25, 0.26]  # Force overlap in main windows.
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            _write_sha256sums(pkg)
            out = root / "out_overlap"
            with self.assertRaisesRegex(ValueError, "overlap_elements"):
                prep.prepare_e005_regions(pkg, out)
            self.assertFalse(out.exists())

    @unittest.skipUnless(V2A_ROOT.is_dir(), "Real v2a package not present")
    def test_real_v2a_val_test_exact_match_and_train_geometry_read_only(self):
        cfg = json.loads((V2A_ROOT / "config.json").read_text(encoding="utf-8"))
        n_ch, n_t = cfg["shape"]
        fs_hz = float(cfg["fs_hz"])
        meta = json.loads((V2A_ROOT / "family_metadata.json").read_text(encoding="utf-8"))

        vt_families = 0
        vt_packets = 0
        for entry in meta:
            masks, min_s, max_e = prep.reconstruct_family_masks(entry, n_ch, n_t, fs_hz)
            if entry["split"] in ("val", "test"):
                vt_families += 1
                vt_packets += int(entry["phase_count"])
                with np.load(V2A_ROOT / entry["path"], allow_pickle=False) as z:
                    for key in ("main", "front", "following"):
                        self.assertTrue(
                            np.array_equal(masks[key], z[key]),
                            f"Mismatch on {entry['family_id']}:{key}",
                        )
            else:
                prep.validate_family_masks(
                    entry["family_id"], int(entry["phase_count"]), masks, min_s, max_e, n_ch, n_t, fs_hz
                )
        self.assertEqual(vt_families, 144)
        self.assertEqual(vt_packets, 216)


if __name__ == "__main__":
    unittest.main()
