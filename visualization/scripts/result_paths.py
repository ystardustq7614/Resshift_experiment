"""Resolve saved worktree paths without rewriting historical result metadata."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WORKTREES = {'261023_Yuqing_Resshift_weak_signal', '261023_Yuqing_Resshift_expertiment'}


def saved_path(value, *, root=ROOT):
    parts = Path(str(value).replace('\\', '/')).parts
    for index, part in enumerate(parts):
        if part in WORKTREES:
            return Path(root).joinpath(*parts[index + 1:])
    return Path(value)
