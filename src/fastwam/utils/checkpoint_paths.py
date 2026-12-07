"""Explicit training-state layout; no framework imports or filesystem writes."""
from pathlib import Path

KEY = 'training_state_subdir'
SUBDIRS = ('state', 'recovery')


def training_state_subdir(config=None):
    if config is not None and not callable(getattr(config, 'get', None)):
        raise ValueError('Training configuration must be a mapping')
    value = 'state' if config is None else config.get(KEY, 'state')
    if type(value) is not str or value not in SUBDIRS:
        raise ValueError('training_state_subdir must be state or recovery')
    return value


def training_state_root(output, config=None):
    return Path(output) / 'checkpoints' / training_state_subdir(config)


def validate_native_layout(output, config=None):
    """Check only this writer's direct layout; never scan payloads or ancestors."""
    output = Path(output).absolute()
    root = training_state_root(output, config)
    alternate = output / 'checkpoints' / ('recovery' if root.name == 'state' else 'state')
    for path in (output, output / 'checkpoints', root, alternate):
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError(f'Native training directory must be real: {path}')
    if alternate.exists() and next(alternate.iterdir(), None) is not None:
        raise ValueError(f'Conflicting training-state layouts: selected={root}; alternate={alternate}')
    return root
