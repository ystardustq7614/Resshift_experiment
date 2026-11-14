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


def saved_source_path(value, checksum, *, root=ROOT):
    from prepare_control_inputs import digest

    path = saved_path(value, root=root)
    candidates = [path]
    if path.suffix == '.py' and path.is_relative_to(root):
        relative = path.relative_to(root)
        candidates.extend(Path(root) / 'backups/integration_20261115' /
                          ('original_' + name) / relative for name in WORKTREES)
    for candidate in candidates:
        if candidate.is_file() and digest(candidate) == checksum:
            return candidate
    raise ValueError(f'No preserved source matches the recorded SHA-256: {value}')
