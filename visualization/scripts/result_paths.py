"""Resolve saved worktree paths without rewriting historical result metadata."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WORKTREES = {'261023_Yuqing_Resshift_weak_signal', '261023_Yuqing_Resshift_expertiment'}
SOURCE_MOVES = {
    'train_das.py': 'scripts/training/train_das.py',
    'evaluate_das.py': 'scripts/inference/evaluate_das.py',
    'prepare_control_inputs.py': 'scripts/preparation/prepare_control_inputs.py',
    'prepare_noise_amplitude_inputs.py': 'scripts/preparation/prepare_noise_amplitude_inputs.py',
    'run_noise_amplitude_inference.py': 'scripts/inference/run_noise_amplitude_inference.py',
    'run_full_noise_amplitude_inference.py': 'scripts/inference/run_full_noise_amplitude_inference.py',
    'analyze_control_results.py': 'scripts/analysis/analyze_control_results.py',
    'analyze_noise_amplitude_sweep.py': 'scripts/analysis/analyze_noise_amplitude_sweep.py',
    'analyze_full_noise_amplitude_sweep.py': 'scripts/analysis/analyze_full_noise_amplitude_sweep.py',
    'das_dataset.py': 'data_io/das_dataset.py',
    '__init__.py': 'scripts/__init__.py',
}


def saved_path(value, *, root=ROOT):
    parts = Path(str(value).replace('\\', '/')).parts
    for index, part in enumerate(parts):
        if part in WORKTREES:
            return Path(root).joinpath(*parts[index + 1:])
    return Path(value)


def saved_source_path(value, checksum, *, root=ROOT):
    from scripts.preparation.prepare_control_inputs import digest

    path = saved_path(value, root=root)
    candidates = [path]
    if path.suffix == '.py' and path.is_relative_to(root):
        relative = path.relative_to(root)
        if relative.as_posix() in SOURCE_MOVES:
            candidates.append(Path(root) / SOURCE_MOVES[relative.as_posix()])
        original = next((Path(old) for old, new in SOURCE_MOVES.items()
                         if relative.as_posix() == new), relative)
        candidates.extend(Path(root) / 'backups/integration_20261115' /
                          ('original_' + name) / original for name in WORKTREES)
        archive = Path(root) / 'backups/workspace_refactor_20261117_execution'
        candidates.append(archive / original)
        if original == Path('evaluate_das.py'):
            candidates.append(archive / 'setup_manifest_evaluator/evaluate_das.py')
    for candidate in candidates:
        if candidate.is_file() and digest(candidate) == checksum:
            return candidate
    raise ValueError(f'No preserved source matches the recorded SHA-256: {value}')
