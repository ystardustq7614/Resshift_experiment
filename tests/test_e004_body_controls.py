"""Body figure source mapping, numerical contracts, and real render/QA regression."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from test_e004_controls import _build_synthetic_v2a_package
from scripts.preparation.prepare_e004_controls import prepare_controls
from scripts.inference.evaluate_das import sha256_file
from visualization.e004_controls_20261206 import plot_body_controls as plotter


class BodyControlsTests(unittest.TestCase):
    def test_crop_rows_and_difference(self):
        mask = np.zeros((4, 20), dtype=bool)
        for ch in range(4):
            mask[ch, 3 + ch:9 + ch] = True
        self.assertEqual(plotter.body_crop(mask), (3, 12))
        with self.assertRaises(ValueError):
            plotter.body_crop(np.zeros_like(mask))
        y = np.array([[1, -2]], dtype=np.float32)
        p = np.array([[0.75, -1.5]], dtype=np.float32)
        self.assertEqual([c for c, _ in plotter.CONDITIONS],
                         ['noise_only', 'snr15', 'snr20', 'snr25', 'snr30', 'clean_only'])
        for c, _ in plotter.CONDITIONS:
            target, prediction, diff = plotter.panel_arrays(y, p, c)
            np.testing.assert_array_equal(target, np.zeros_like(y) if c == 'noise_only' else y)
            np.testing.assert_array_equal(diff, target - p.astype(np.float64))
            self.assertEqual(diff.dtype, np.float64)
            self.assertEqual(prediction.dtype, np.float64)
        with self.assertRaises(ValueError):
            plotter.panel_arrays(y, np.array([[np.nan, 0]]), 'snr15')

    def test_shared_limits_and_zero_fallback(self):
        self.assertEqual(plotter.common.symmetric_limit(np.zeros((2, 3))), 1)
        sparse = np.zeros(1000)
        sparse[-1] = 2
        self.assertEqual(plotter.common.symmetric_limit(sparse), 2)
        arrays = [np.array([-i, i], dtype=float) for i in range(1, 7)]
        expected = np.percentile(np.abs(np.concatenate(arrays)), 99.5)
        self.assertEqual(plotter.common.symmetric_limit(*arrays), expected)

    def test_horizontal_panel_mapping(self):
        metadata = {'rows': [{'condition_id': condition,
                              'panel_f64_sha256': [f'{condition}:clean', f'{condition}:prediction', f'{condition}:difference']}
                             for condition, _ in plotter.CONDITIONS]}
        panels = plotter.display_panels(metadata, True)
        self.assertEqual([p['panel_label'] for p in panels], list('abcdefghijklmnopqr'))
        self.assertEqual([(p['display_row'], p['display_column']) for p in panels],
                         [(r, c) for r in range(3) for c in range(6)])
        self.assertEqual([p['condition_id'] for p in panels[:6]],
                         ['noise_only', 'snr15', 'snr20', 'snr25', 'snr30', 'clean_only'])
        self.assertEqual([p['quantity'] for p in panels],
                         ['Clean'] * 6 + ['Prediction'] * 6 + ['Clean−Prediction'] * 6)
        self.assertEqual(panels[0]['panel_f64_sha256'], 'noise_only:clean')
        self.assertEqual(panels[6]['panel_f64_sha256'], 'noise_only:prediction')
        self.assertEqual(panels[17]['panel_f64_sha256'], 'clean_only:difference')

    def test_render_verify_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / 'package'
            _build_synthetic_v2a_package(pkg)
            # Two selected families carry two separate masks; total clean remains unchanged.
            for fid in ('test_0072', 'test_0080'):
                path = pkg / 'families' / f'{fid}.npz'
                with np.load(path) as z:
                    data = {key: z[key].copy() for key in z.files}
                masks = np.zeros((2, 4, 640), dtype=bool)
                masks[0, :, 60:80] = True
                masks[1, :, 90:110] = True
                data['main'] = masks
                data['front'] = masks.copy()
                data['following'] = np.zeros_like(masks)
                data['following'][0, :, 80:] = True
                data['following'][1, :, 110:] = True
                data['packet_clean'] = np.stack([data['y'] * 0.5, data['y'] * 0.5])
                np.savez(path, **data)
            manifest_path = pkg / 'manifest.csv'
            with manifest_path.open(newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                if row['family_id'] in ('test_0072', 'test_0080'):
                    row['phase_count'] = '2'
            with manifest_path.open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            with (pkg / 'SHA256SUMS.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['file', 'bytes', 'sha256'])
                writer.writeheader()
                for p in sorted(pkg.rglob('*')):
                    if p.is_file() and p.name != 'SHA256SUMS.csv':
                        writer.writerow({'file': p.relative_to(pkg).as_posix(), 'bytes': p.stat().st_size,
                                         'sha256': sha256_file(p)})
            checkpoint = root / 'dummy.pt'
            checkpoint.write_bytes(b'toy-ckpt')
            checkpoint_sha = sha256_file(checkpoint)
            run = root / 'run'
            prepare_controls(pkg, run, checkpoint_path=checkpoint, expected_checkpoint_sha256=checkpoint_sha)
            pred_dir = run / 'predictions'
            pred_dir.mkdir()
            records = []
            for path in sorted((run / 'preview_inputs').glob('*_inputs.npy')):
                pred_name = path.name.replace('_inputs.npy', '_predictions.npy')
                np.save(pred_dir / pred_name, (np.load(path) * 0.75).astype(np.float32))
                records.append({'input_name': path.name, 'input_sha256': sha256_file(path),
                                'prediction_path': pred_name, 'prediction_sha256': sha256_file(pred_dir / pred_name)})
            (pred_dir / 'inference_metadata.json').write_text(json.dumps({
                'status': 'completed', 'checkpoint_sha256': checkpoint_sha, 'precision': 'fp32',
                'diffusion_steps': 15, 'seed': 20261027, 'clip_denoised': False,
                'prediction_method': 'diffusion.p_sample_loop', 'records': records}), encoding='utf-8')
            protected = {str(p): sha256_file(p) for p in run.rglob('*') if p.is_file()}
            kwargs = {'expected_checkpoint_sha256': checkpoint_sha}
            sources, specs = plotter.load_specs(run, **kwargs)
            self.assertEqual(len(specs), 6)
            targets = np.load(run / 'targets/clean_delay0000.npy')
            for spec in specs:
                meta = spec['metadata']
                start, stop = meta['crop']['start_sample'], meta['crop']['stop_sample']
                expected_clean = targets[meta['family_array_index'], :, start:stop].astype(np.float64)
                np.testing.assert_array_equal(spec['arrays'][1][0], expected_clean)
                self.assertEqual(meta['extent'], [-.5, 3.5, (stop - .5) / 400, (start - .5) / 400])
                self.assertEqual(meta['amplitude_limit'], plotter.common.symmetric_limit(expected_clean))
                self.assertEqual(meta['residual_limit'],
                                 plotter.common.symmetric_limit(*(a[2] for a in spec['arrays'])))
            output = root / 'figures'
            result = plotter.generate_body_figures(run, output, **kwargs)
            self.assertTrue(result['passed'])
            self.assertEqual((result['num_figures'], result['panel_count']), (6, 108))
            self.assertEqual(protected, {str(p): sha256_file(p) for p in run.rglob('*') if p.is_file()})
            vertical_manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
            horizontal_output = root / 'horizontal'
            with patch.object(plotter, '_draw_boundary', wraps=plotter._draw_boundary) as boundary:
                horizontal_result = plotter.generate_body_figures(run, horizontal_output, horizontal=True, **kwargs)
                boundary.assert_not_called()
            self.assertTrue(horizontal_result['passed'])
            horizontal_manifest_path = horizontal_output / 'manifest.json'
            horizontal_manifest_bytes = horizontal_manifest_path.read_bytes()
            horizontal_manifest = json.loads(horizontal_manifest_bytes)
            self.assertEqual(horizontal_manifest['layout'], 'horizontal')
            self.assertIs(horizontal_manifest['main_boundary_visible'], False)
            self.assertNotIn('橙线', (horizontal_output / 'captions.md').read_text(encoding='utf-8'))
            self.assertEqual(horizontal_manifest['row_titles'], ['Clean', 'Prediction', 'Clean−Prediction'])
            self.assertEqual(horizontal_manifest['column_titles'],
                             ['Noise', '15 dB', '20 dB', '25 dB', '30 dB', 'Clean input'])
            for vertical_item, horizontal_item in zip(vertical_manifest['items'], horizontal_manifest['items']):
                for key in specs[0]['metadata']:
                    self.assertEqual(vertical_item[key], horizontal_item[key])
                self.assertEqual(horizontal_item['png_size_px'], [4860, 2160])
                self.assertEqual(len(horizontal_item['display_panels']), 18)
                alignment = json.loads((horizontal_output / horizontal_item['alignment_report']).read_text(encoding='utf-8'))
                panels = alignment['layout']['panels']
                self.assertEqual(len(panels), 18)
                self.assertEqual([p['panel_label'] for p in horizontal_item['display_panels']], list('abcdefghijklmnopqr'))
            self.assertEqual(protected, {str(p): sha256_file(p) for p in run.rglob('*') if p.is_file()})
            with self.assertRaises(FileExistsError):
                plotter.generate_body_figures(run, horizontal_output, horizontal=True, **kwargs)
            bad_horizontal = json.loads(horizontal_manifest_bytes)
            bad_horizontal['items'][0]['display_panels'][0]['condition_id'] = 'snr30'
            horizontal_manifest_path.write_text(json.dumps(bad_horizontal), encoding='utf-8')
            self.assertFalse(plotter.verify_body_figures(run, horizontal_output, **kwargs)['passed'])
            horizontal_manifest_path.write_bytes(horizontal_manifest_bytes)
            self.assertTrue(plotter.verify_body_figures(run, horizontal_output, **kwargs)['passed'])
            # Existing vertical deliveries have no layout, row_titles, or display_panels fields.
            legacy = json.loads((output / 'manifest.json').read_bytes())
            del legacy['layout'], legacy['row_titles']
            for item in legacy['items']:
                del item['display_panels']
            (output / 'manifest.json').write_text(json.dumps(legacy), encoding='utf-8')
            self.assertTrue(plotter.verify_body_figures(run, output, **kwargs)['passed'])
            (output / 'manifest.json').write_text(json.dumps(vertical_manifest), encoding='utf-8')
            with self.assertRaises(FileExistsError):
                plotter.generate_body_figures(run, output, **kwargs)
            for bad in (run / 'new_figures', pkg / 'new_figures'):
                with self.assertRaises(ValueError):
                    plotter.generate_body_figures(run, bad, **kwargs)
                with self.assertRaises(ValueError):
                    plotter.verify_body_figures(run, bad, **kwargs)
            manifest = output / 'manifest.json'
            original_manifest = manifest.read_bytes()
            bad = json.loads(original_manifest)
            bad['items'][0]['rows'][0]['prediction_index'] = 3
            manifest.write_text(json.dumps(bad), encoding='utf-8')
            self.assertFalse(plotter.verify_body_figures(run, output, **kwargs)['passed'])
            manifest.write_bytes(original_manifest)
            png = next(output.rglob('comparison.png'))
            original_png = png.read_bytes()
            with Image.open(png) as im:
                altered = im.copy()
            altered.putpixel((20, 20), (1, 2, 3, 255))
            altered.save(png, dpi=(300, 300))
            self.assertFalse(plotter.verify_body_figures(run, output, **kwargs)['passed'])
            png.write_bytes(original_png)
            target_path = run / 'targets/clean_delay0000.npy'
            original_target = target_path.read_bytes()
            altered = targets.copy()
            altered[24, 0, 60] += 0.1
            np.save(target_path, altered)
            self.assertFalse(plotter.verify_body_figures(run, output, **kwargs)['passed'])
            target_path.write_bytes(original_target)
            order = run / 'random_selection.json'
            original_order = order.read_bytes()
            bad = json.loads(original_order)
            bad['selected_indices'] = [0, 1, 2, 3]
            order.write_text(json.dumps(bad), encoding='utf-8')
            self.assertFalse(plotter.verify_body_figures(run, output, **kwargs)['passed'])
            order.write_bytes(original_order)
            self.assertTrue(plotter.verify_body_figures(run, output, **kwargs)['passed'])


if __name__ == '__main__':
    unittest.main()
