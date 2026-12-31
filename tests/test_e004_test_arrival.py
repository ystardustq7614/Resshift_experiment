"""Stored-pair arrival construction, resumable batch inference, metrics and plotting."""

import csv
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.inference import run_e004_test_arrival as job


def fixture(root):
    pkg = root / "package"
    (pkg / "data").mkdir(parents=True)
    (pkg / "families").mkdir()
    rows, xs, ys = [], [], []
    rng = np.random.default_rng(8)
    for f, fid in enumerate(job.FAMILIES):
        count = 1 if f < 2 else 2
        mask = np.zeros((count, 8, 1024), dtype=bool)
        signal = np.zeros((8, 1024), dtype=np.float32)
        for packet in range(count):
            start = 50+packet*100
            mask[packet, :, start:start+40] = True
            signal[:, start:start+40] = rng.normal(size=(8,40))
        sup = mask.any(axis=(0,1))
        np.savez(pkg / f"families/{fid}.npz", main=mask, front=mask.copy(), snr_support=sup)
        for snr in job.SNRS:
            norm = 2+(snr+3)/10
            yy = signal / norm
            xx = yy + rng.normal(0,.02,(8,1024)).astype(np.float32)
            rows.append({"split":"test", "local_index":len(xs), "pair_id":f"{fid}:{snr}", "family_id":fid,
                         "target_snr_db":snr,"normalization":norm,"noise_bundle_id":f"noise{f}"})
            xs.append(xx); ys.append(yy)
    job._write_csv_atomic(pkg / "manifest.csv", list(rows[0]), rows)
    np.save(pkg / "data/test_x.npy", np.stack(xs))
    np.save(pkg / "data/test_y.npy", np.stack(ys))
    job._write_json_atomic(pkg / "config.json", {"shape":[8,1024]})
    rels = sorted(p.relative_to(pkg).as_posix() for p in pkg.rglob("*") if p.is_file())
    job._write_csv_atomic(pkg / "SHA256SUMS.csv", ["file","bytes","sha256"],
        [{"file":r,"bytes":(pkg/r).stat().st_size,"sha256":job.sha256_file(pkg/r)} for r in rels])
    checkpoint = root / "training/checkpoints/last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"toy-checkpoint")
    job._write_json_atomic(checkpoint.parent.parent / "resolved_config.json",
        {"config":{"model":{"input_size":[8,1024]},"diffusion":{"steps":15}}})
    return pkg, checkpoint


def fake_predict(cmd, **kwargs):
    run = Path(cmd[cmd.index("--inputs")+1]).parent.parent
    inp = Path(cmd[cmd.index("--inputs")+1])
    directory = Path(cmd[cmd.index("--output-dir")+1])
    directory.mkdir(parents=True)
    cfg = job.read_json(run / "config.json")
    bid = inp.stem.removesuffix("_inputs")
    pred = directory / job.prediction_filename(inp)
    np.save(pred, np.load(run / f"targets/{bid}_targets.npy")*.9)
    job._write_json_atomic(directory / "inference_metadata.json", {
        "status":"completed", "checkpoint_sha256":cfg["checkpoint_sha256"], "precision":"fp32", "device":"cuda",
        "seed":job.SEED,"diffusion_steps":15,"clip_denoised":False,"prediction_method":"diffusion.p_sample_loop",
        "model_config":cfg["model_config"],"diffusion_config":cfg["diffusion_config"],
        "seed_scheme":"reset seed before each input array; single sequential RNG stream in array index order; one sample per batch",
        "elapsed_seconds":1.5,"torch_version":"fixture","numpy_version":np.__version__,
        "records":[{"input_name":inp.name,"input_path":str(inp),"input_sha256":job.sha256_file(inp),
                    "prediction_path":pred.name,"prediction_sha256":job.sha256_file(pred),"num_samples":4,
                    "shape":[4,8,1024],"input_dtype":"float32","prediction_dtype":"float32"}]})


class TestArrival(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pkg, self.ckpt = fixture(self.root)
        self.hash_patch = patch.object(job,"EXPECTED_CHECKPOINT_SHA256",job.sha256_file(self.ckpt))
        self.hash_patch.start(); self.addCleanup(self.hash_patch.stop)
        self.run = self.root / "run"
        job.prepare(self.pkg,self.run,self.ckpt)

    def test_exact_source_mapping_shift_and_corruption(self):
        cfg, rows = job.verify_data(self.run)
        self.assertEqual(len(rows),72)
        src_x=np.load(self.pkg/"data/test_x.npy"); src_y=np.load(self.pkg/"data/test_y.npy")
        for r in rows:
            i,j=int(r["array_index"]),int(r["source_local_index"])
            x=np.load(self.run/r["input_path"])[i]; y=np.load(self.run/r["target_path"])[i]
            d=int(r["shift_samples"])
            expected=np.zeros_like(src_y[j]); expected[:,d:]=src_y[j,:,:1024-d] if d else src_y[j]
            np.testing.assert_array_equal(y,expected)
            if not d: np.testing.assert_array_equal(x,src_x[j])
            np.testing.assert_allclose(x.astype(float)-y.astype(float),src_x[j].astype(float)-src_y[j].astype(float),atol=2e-7,rtol=0)
        with self.assertRaises(FileExistsError): job.prepare(self.pkg,self.run,self.ckpt)
        path=self.run/rows[0]["input_path"]; data=np.load(path); data[0,0,0]+=1; np.save(path,data)
        with self.assertRaisesRegex(ValueError,"准备产物"): job.verify_data(self.run)
        cfg["files"][rows[0]["input_path"]]=job.sha256_file(path)
        job._write_json_atomic(self.run/"config.json",cfg)
        with self.assertRaisesRegex(ValueError,"直接切片"):job.verify_data(self.run)

    def test_batch_failure_resume_and_metrics(self):
        calls=[]
        def fail_second(cmd,**kwargs):
            calls.append(cmd)
            if len(calls)==2: raise subprocess.CalledProcessError(1,cmd)
            fake_predict(cmd)
        with patch.object(job.subprocess,"run",side_effect=fail_second):
            with self.assertRaises(subprocess.CalledProcessError): job.run_inference(self.run)
        self.assertEqual(job.read_json(self.run/"status.json")["completed_predictions"],4)
        with patch.object(job.subprocess,"run",side_effect=fake_predict) as spawn:
            job.run_inference(self.run)
            self.assertEqual(spawn.call_count,17)
        with patch.object(job.subprocess,"run") as spawn:
            job.run_inference(self.run); spawn.assert_not_called()
        cfg,rows=job.score(self.run)
        self.assertEqual(len(rows),108)
        self.assertTrue(all(abs(r["relative_l2"]-.1)<1e-6 for r in rows))
        self.assertTrue(all(abs(r["projection_gain"]-.9)<1e-6 for r in rows))
        self.assertEqual(job.read_json(self.run/"verification/predictions.json")["paired_rows"],72)
        bid=job.batch_id(15,"delay0000")
        meta_path=self.run/"predictions"/bid/"inference_metadata.json"
        meta=job.read_json(meta_path);meta["precision"]="bf16";job._write_json_atomic(meta_path,meta)
        with self.assertRaisesRegex(ValueError,"协议"):job.verify_batch(self.run,cfg,bid)

    def test_metric_oracles(self):
        y=np.array([-2.,-1.,1.,2.]); m=job.region_metrics(.5*y,y)
        self.assertEqual(m["relative_l2"],.5)
        self.assertEqual(m["projection_gain"],.5)
        self.assertAlmostEqual(m["correlation"],1.)
        self.assertEqual(job.region_metrics(y,y)["rmse"],0.)
        self.assertIsNone(job.region_metrics(np.zeros(3),np.zeros(3))["relative_l2"])

    def test_plot_mapping_render_verify_and_tampering(self):
        from visualization.e004_test_arrival_20261209 import plot_test_arrival as plotter
        with patch.object(job.subprocess,"run",side_effect=fake_predict):
            job.run_inference(self.run)
        _,specs=plotter.load_specs(self.run)
        self.assertEqual(len(specs),36)
        for spec in specs:
            for c in range(3):
                np.testing.assert_array_equal(spec["arrays"][0][0],spec["arrays"][c][0])
                np.testing.assert_array_equal(spec["arrays"][c][2],spec["arrays"][c][0]-spec["arrays"][c][1])
                self.assertEqual(spec["arrays"][c][2].dtype,np.float64)
                col=spec["metadata"]["columns"][c]
                self.assertEqual(col["crop"]["start_sample"],spec["metadata"]["columns"][0]["crop"]["start_sample"]+col["shift_samples"])
        output=self.root/"figures"
        self.assertEqual(plotter.generate_figures(self.run,output)["panel_count"],324)
        with self.assertRaises(FileExistsError):plotter.generate_figures(self.run,output)
        manifest_path=output/"manifest.json"; manifest=job.read_json(manifest_path)
        original=manifest_path.read_bytes()
        manifest["items"][0]["columns"][1]["target_index"]=3
        job._write_json_atomic(manifest_path,manifest)
        with self.assertRaisesRegex(ValueError,"面板数据"):plotter.verify_figures(self.run,output)
        manifest_path.write_bytes(original)
        (output/"index.html").write_text('<a href="missing.png">missing</a>',encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"链接"):plotter.verify_figures(self.run,output)


if __name__ == "__main__":
    unittest.main()
