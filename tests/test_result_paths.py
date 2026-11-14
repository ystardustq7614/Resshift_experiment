"""Historical metadata must read the integrated copy, even if legacy files exist."""
from pathlib import Path
import tempfile
import unittest

from prepare_control_inputs import digest
from visualization.scripts.result_paths import saved_path, saved_source_path


class SavedPathTests(unittest.TestCase):
    def test_both_worktrees_use_current_root_without_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('261023_Yuqing_Resshift_weak_signal',
                         '261023_Yuqing_Resshift_expertiment'):
                for separator in ('/', '\\'):
                    legacy = separator.join(('E:', 'VS project', name, 'outputs', 'run.json'))
                    self.assertEqual(saved_path(legacy, root=root), root / 'outputs/run.json')
                    self.assertFalse(saved_path(legacy, root=root).exists())

    def test_unrelated_and_relative_paths_keep_their_meaning(self):
        for name in ('outputs/run.json', '/server/results/run.json', 'E:/other/run.json'):
            self.assertEqual(saved_path(name), Path(name))

    def test_historical_hash_selects_preserved_code_and_current_hash_selects_current_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            current = root / 'runner.py'
            current.write_bytes(b'current implementation')
            archived = root / 'backups/integration_20261115/original_261023_Yuqing_Resshift_weak_signal/runner.py'
            archived.parent.mkdir(parents=True)
            archived.write_bytes(b'original implementation')
            legacy = 'E:/VS project/261023_Yuqing_Resshift_weak_signal/runner.py'
            self.assertEqual(saved_source_path(legacy, digest(archived), root=root), archived)
            self.assertEqual(saved_source_path(legacy, digest(current), root=root), current)

    def test_missing_or_changed_provenance_fails_instead_of_accepting_new_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                saved_source_path('E:/VS project/261023_Yuqing_Resshift_weak_signal/missing.py',
                                  '0'*64, root=Path(temporary))

    def test_archived_copy_cannot_hide_changed_input_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'input.npy').write_bytes(b'changed data')
            archived = root / 'backups/integration_20261115/original_261023_Yuqing_Resshift_weak_signal/input.npy'
            archived.parent.mkdir(parents=True)
            archived.write_bytes(b'original data')
            with self.assertRaises(ValueError):
                saved_source_path('E:/VS project/261023_Yuqing_Resshift_weak_signal/input.npy',
                                  digest(archived), root=root)


if __name__ == '__main__':
    unittest.main()
