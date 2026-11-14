"""Historical metadata must read the integrated copy, even if legacy files exist."""
from pathlib import Path
import tempfile
import unittest

from visualization.scripts.result_paths import saved_path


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


if __name__ == '__main__':
    unittest.main()
