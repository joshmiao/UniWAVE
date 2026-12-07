"""Bind newly encoded generic/Policy text to a fresh training configuration.

This does not migrate an existing model's checkpoint contract. Released model
inference uses its published, checkpoint-bound text artifacts instead.
"""
from pathlib import Path
import argparse
import hashlib
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from omegaconf import OmegaConf
from uniwave.data.mode_prompts import publish_policy_encoder_identity, load_generic_contexts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--policy-manifest', type=Path, required=True)
    parser.add_argument('--generic-directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; select a fresh config destination')
    cfg = OmegaConf.load(args.config)
    if cfg.get('resume') or not cfg.model.get('mode_prompt_contract'):
        parser.error('Expected a fresh training configuration with generic mode prompts')
    root = args.generic_directory.resolve()
    identity = root / ('policy_encoder_identity_' + args.policy_manifest.parent.parent.name + '.json')
    publish_policy_encoder_identity(args.policy_manifest, identity)
    bound = {'directory': str(root),
             'manifest_sha256': hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
             'policy_encoder_identity': str(identity),
             'policy_encoder_identity_sha256': hashlib.sha256(identity.read_bytes()).hexdigest()}
    load_generic_contexts(bound)
    cfg.model.mode_prompt_cache = OmegaConf.create(bound)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, args.output)


if __name__ == '__main__':
    main()
