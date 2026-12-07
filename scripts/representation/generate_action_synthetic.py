"""Create one immutable numeric corpus; normal prepare/encode performs the VAE pass."""

import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))
import argparse, json, hashlib, math
from pathlib import Path
import numpy as np
from uniwave.representation.action_synthetic import generate_windows, default_recipe

def ref(path):
    return {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--renderer', required=True)
    p.add_argument('--output', required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--windows', type=int)
    g.add_argument('--real-window-count', type=int)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--split', choices=['train', 'diagnostic'], required=True)
    p.add_argument('--recipe')
    a = p.parse_args()
    count = a.windows if a.windows is not None else math.ceil(a.real_window_count / 4)
    O = Path(a.output)
    O.mkdir(parents=True, exist_ok=False)
    renderer = Path(a.renderer).resolve()
    metadata = json.loads(renderer.read_text())
    recipe = json.loads(Path(a.recipe).read_text()) if a.recipe else default_recipe()
    r = generate_windows(metadata, count, a.seed, recipe, split=a.split)
    poses = np.concatenate([r['initial'][:, None], r['future']], 1)
    np.save(O / 'numerics.npy', poses)
    (O / 'sample_metadata.json').write_text(json.dumps(r['metadata'], indent=2) + '\n')
    source = {'schema': 'uniwave-synthetic-cnn-source-v1', 'count': count, 'renderer': ref(renderer), 'numerics': ref(O / 'numerics.npy'), 'sample_metadata': ref(O / 'sample_metadata.json'), 'identity': r['identity'], 'Policy_training_allowed': False, 'training_allowed': a.split == 'train'}
    (O / 'source.json').write_text(json.dumps(source, indent=2) + '\n')
    print(json.dumps({'source': str(O / 'source.json'), 'count': count, 'split': a.split}))
if __name__ == '__main__':
    main()
