"""Explicit local model assets and checksum-verified downloads.

This module does not import a model or access credentials. Download manifests
must contain immutable public file URLs and independently recorded SHA-256s.
"""
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.parse import urlparse, unquote
from urllib.request import urlopen


def configure_model_assets(config=None, *, model_root=None):
    config = config or {}
    assets = config.get("assets") or {}
    selected = (model_root or assets.get("model_root") or os.environ.get("UNIWAVE_MODEL_ROOT")
                or os.environ.get("DIFFSYNTH_MODEL_BASE_PATH"))
    if not selected:
        raise ValueError("Set assets.model_root or UNIWAVE_MODEL_ROOT to the downloaded Wan component root")
    root = Path(selected).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Model asset root must be a directory: {root}")
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(root)
    # Acquisition is a separate explicit operation. Model loading is read-only.
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    return root


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if not isinstance(manifest, dict) or manifest.get("schema") != "uniwave-assets-v1":
        raise ValueError("Expected a uniwave-assets-v1 manifest")
    if not isinstance(manifest.get("assets"), dict):
        raise ValueError("Asset manifest requires an assets mapping")
    return manifest


def resolve_asset_references(config, *, config_directory=None):
    """Resolve asset:// paths under an explicit root without rewriting identities.

    A file configuration may select a root relative to its own directory.
    Dictionary callers must provide an absolute assets.root when using refs.
    Ordinary strings, URLs, scientific contracts and hashes remain untouched.
    """
    result = deepcopy(config)
    assets = result.get("assets") or {}
    selected = assets.get("root")
    root = None
    if selected is not None:
        root = Path(selected).expanduser()
        if not root.is_absolute():
            if config_directory is None:
                raise ValueError("A config mapping needs absolute assets.root; file configs resolve relative to the file")
            root = Path(config_directory) / root
        root = root.resolve()
        result["assets"]["root"] = str(root)

    def visit(value):
        if isinstance(value, dict):
            return {key: visit(item) for key, item in value.items()}
        if isinstance(value, list):
            return [visit(item) for item in value]
        if isinstance(value, str) and value.startswith("asset://"):
            if root is None:
                raise ValueError("asset:// references require assets.root")
            relative = Path(value[len("asset://"):])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Asset reference escapes assets.root: {value}")
            target = (root / relative).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Asset reference escapes assets.root: {value}")
            return str(target)
        return value

    return visit(result)


def asset_files(manifest, asset_id):
    asset = manifest["assets"][asset_id]
    if not isinstance(asset, Mapping) or not isinstance(asset.get("files"), list) or not asset["files"]:
        raise ValueError("Selected asset needs an explicit nonempty file list")
    seen = set()
    for item in asset["files"]:
        if not isinstance(item, Mapping):
            raise ValueError("Each asset file must be a mapping")
        path = Path(item.get("path", ""))
        if not path.parts or path.is_absolute() or ".." in path.parts or str(path) in seen:
            raise ValueError(f"Unsafe or duplicate asset path: {path}")
        digest = item.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Asset file requires a recorded SHA-256: {path}")
        seen.add(str(path))
    return asset["files"]


def _huggingface_location(url):
    """Recognize model-repository resolve URLs on the exact trusted host."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "huggingface.co" or parsed.port not in (None, 443):
        return None
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Asset URLs must not contain credentials")
    parts = parsed.path.lstrip("/").split("/")
    if len(parts) < 5 or parts[2] != "resolve":
        raise ValueError("Hugging Face assets need /owner/repo/resolve/revision/file URLs")
    revision, filename = unquote(parts[3]), unquote("/".join(parts[4:]))
    if not revision or Path(filename).is_absolute() or ".." in Path(filename).parts:
        raise ValueError("Invalid Hugging Face revision/file path")
    return "/".join(parts[:2]), revision, filename


def _download_verified(item, target):
    url = item.get("url")
    if not isinstance(url, str) or urlparse(url).scheme != "https":
        raise ValueError(f"An HTTPS download URL is required: {target}")
    if urlparse(url).username is not None or urlparse(url).password is not None:
        raise ValueError("Asset URLs must not contain credentials")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="." + target.name + ".", dir=target.parent) as directory:
        hub = _huggingface_location(url)
        if hub is not None:
            from huggingface_hub import hf_hub_download
            repo_id, revision, filename = hub
            # Standard HF_TOKEN/login handling belongs to huggingface_hub.
            # Only this exact-host branch enables authentication. Do not attach
            # Hub credentials to arbitrary URLs or external redirect handlers.
            temporary = Path(hf_hub_download(repo_id=repo_id, revision=revision, filename=filename,
                local_dir=directory, endpoint="https://huggingface.co"))
        else:
            temporary = Path(directory) / "payload"
            with temporary.open("wb") as destination, urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, destination)
                destination.flush()
                os.fsync(destination.fileno())
        if sha256_file(temporary) != item["sha256"]:
            raise ValueError(f"Downloaded checksum differs: {target}")
        os.link(temporary, target)


def acquire_asset(manifest, asset_id, output_root, *, verify_only=False):
    """Acquire an asset and its declared dependencies; preserve existing files."""
    order, active, done = [], set(), set()

    def visit(selected):
        if selected in active:
            raise ValueError(f"Asset dependency cycle: {selected}")
        if selected in done:
            return
        active.add(selected)
        asset_files(manifest, selected)
        requirements = manifest["assets"][selected].get("requires", [])
        if not isinstance(requirements, list) or any(not isinstance(item, str) for item in requirements):
            raise ValueError("Asset requires must be a list of asset IDs")
        for requirement in requirements:
            visit(requirement)
        active.remove(selected)
        done.add(selected)
        order.append(selected)

    visit(asset_id)
    selected_files = {}
    for selected in order:
        for item in asset_files(manifest, selected):
            old = selected_files.get(item["path"])
            if old is not None and old["sha256"] != item["sha256"]:
                raise ValueError(f"Conflicting shared asset identities: {item['path']}")
            selected_files[item["path"]] = item
    files = list(selected_files.values())
    root = Path(output_root).expanduser().resolve()
    results = []
    for item in files:
        target = root / item["path"]
        if not target.resolve().is_relative_to(root):
            raise ValueError(f"Asset path escapes output root: {target}")
        if target.exists():
            if not target.is_file() or sha256_file(target) != item["sha256"]:
                raise ValueError(f"Existing asset differs from its checksum: {target}")
        elif verify_only:
            raise FileNotFoundError(target)
        else:
            _download_verified(item, target)
        results.append(str(target))
    return results
