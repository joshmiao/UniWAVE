"""Create a reproducible manifest for an existing native weight and config.

Weights remain byte-identical. This command hashes files, never loads tensors,
and does not upload anything. Required component manifests are referenced in
the configuration and should be published alongside the selected model.
"""
import argparse
import json
from pathlib import Path
from uniwave.assets import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--checkpoint-url", required=True)
    parser.add_argument("--config-url", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    files = []
    for source, name, url in ((args.checkpoint, "model.pt", args.checkpoint_url), (args.config, "config.yaml", args.config_url)):
        path = Path(source).expanduser().resolve(strict=True)
        if not path.is_file():
            parser.error(f"Expected a file: {path}")
        files.append({"path": f"models/{args.asset_id}/{name}", "url": url,
                      "sha256": sha256_file(path), "bytes": path.stat().st_size})
    manifest = {"schema": "uniwave-assets-v1", "assets": {
        args.asset_id: {"source_revision": args.source_revision,
                        "kind": "inference_weights", "resume_state_included": False, "files": files}}}
    target = Path(args.output).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
