"""Tests for rendering E004 local SNR and test-arrival figures with a distinct residual colormap."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.inference import run_e004_test_arrival as arrival_job
from test_e004_test_arrival import fake_predict, fixture as arrival_fixture
from visualization.e004_controls_20261206 import plot_diff_cmap as plotter


class DiffCmapTests(unittest.TestCase):
    def test_residual_cmap_override_targets_only_diff_row_and_restores(self):
        orig = plotter.common.draw_wavefield
        recorded = []

        class DummyAx:
            def __init__(self, gid):
                self._gid = gid

            def get_gid(self):
                return self._gid

        class DummyIm:
            def __init__(self, name):
                self._name = name

            def get_cmap(self):
                return type("C", (), {"name": self._name})()

        def stub(ax, array, norm, *, fs=400, start_sample=0, ch_start=0, cmap=plotter.common.PREVIEW_SEISMIC):
            name = cmap if isinstance(cmap, str) else cmap.name
            recorded.append((ax.get_gid(), name))
            return DummyIm(name)

        with patch.object(plotter.common, "draw_wavefield", side_effect=stub):
            with plotter._override_residual_cmap(plotter.ARRIVAL_DIFF_LABELS, "RdBu_r") as seen:
                for ch in "abcdefghi":
                    plotter.common.draw_wavefield(DummyAx(ch), np.zeros((2, 2)), None)
            plotter._assert_cmaps(seen, plotter.ARRIVAL_DIFF_LABELS, "abcdefghi", "RdBu_r")
            self.assertEqual([n for g, n in recorded if g in "abcdef"], ["preview_seismic"] * 6)
            self.assertEqual([n for g, n in recorded if g in "ghi"], ["RdBu_r"] * 3)
        self.assertIs(plotter.common.draw_wavefield, orig)

    def test_arrival_diff_cmap_does_not_mutate_status_and_blocks_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg, ckpt = arrival_fixture(root)
            with patch.object(arrival_job, "EXPECTED_CHECKPOINT_SHA256", arrival_job.sha256_file(ckpt)):
                run = root / "run"
                arrival_job.prepare(pkg, run, ckpt)
                with patch.object(arrival_job.subprocess, "run", side_effect=fake_predict):
                    arrival_job.run_inference(run)
                status_before = (run / "status.json").read_bytes()
                out = root / "figures_diff_rdbu"
                result = plotter.generate_arrival(run, out, diff_cmap="RdBu_r")
                self.assertTrue(result["passed"])
                self.assertEqual(result["panel_count"], 324)
                self.assertEqual((run / "status.json").read_bytes(), status_before)
                manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["colormaps"], {"amplitude": "preview_seismic", "difference": "RdBu_r"})
                with self.assertRaises(FileExistsError):
                    plotter.generate_arrival(run, out, diff_cmap="RdBu_r")
                # Tampering colormaps metadata must fail verify_arrival
                manifest["colormaps"]["difference"] = "preview_seismic"
                (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "colormaps"):
                    plotter.verify_arrival(run, out, diff_cmap="RdBu_r")


if __name__ == "__main__":
    unittest.main()
