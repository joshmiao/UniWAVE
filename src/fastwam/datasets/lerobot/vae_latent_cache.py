from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch



SCHEMA_VERSION = 1
DATASET_CONTRACT_VERSION = 1
DTYPE_NAME = "bfloat16"
BYTES_PER_ELEMENT = 2


class VaeLatentCacheError(RuntimeError):
    """Base error for an invalid or unreadable VAE latent cache."""


class VaeLatentCacheUnavailable(VaeLatentCacheError):
    """Raised when a complete cache is not available for optional fallback."""


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _episode_layout_identity(path: Path) -> dict[str, Any]:
    """Hash only episode ordering/length, not task text or normalization stats."""
    digest = hashlib.sha256()
    count = 0
    total_frames = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                episode = json.loads(line)
                identity = {
                    "episode_index": int(episode["episode_index"]),
                    "length": int(episode["length"]),
                }
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise VaeLatentCacheError(
                    f"invalid episode metadata at {path}:{line_number}"
                ) from exc
            digest.update(
                json.dumps(
                    identity,
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            digest.update(b"\n")
            count += 1
            total_frames += identity["length"]
    return {
        "count": count,
        "total_frames": total_frames,
        "layout_sha256": digest.hexdigest(),
    }


def metadata_identity(
    dataset_dirs: Sequence[str | os.PathLike[str]],
) -> list[dict[str, Any]]:
    if isinstance(dataset_dirs, (str, os.PathLike)):
        raise TypeError("dataset_dirs must be a sequence of dataset roots")
    identities = []
    for raw_root in dataset_dirs:
        root = Path(raw_root).expanduser().resolve(strict=True)
        info_path = root / "meta" / "info.json"
        episodes_path = root / "meta" / "episodes.jsonl"
        if not info_path.is_file() or not episodes_path.is_file():
            raise VaeLatentCacheError(
                f"dataset metadata is incomplete under {root / 'meta'}"
            )
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise VaeLatentCacheError(
                f"cannot read dataset info metadata: {info_path}"
            ) from exc

        # Action/state schemas, task strings, and normalization statistics do
        # not affect video pixels. Excluding them deliberately lets one cache
        # serve raw14 and pad16 action adapters.
        features = info.get("features", {})
        video_features = {
            key: value
            for key, value in features.items()
            if isinstance(value, dict) and value.get("dtype") == "video"
        }
        video_info = {
            key: info.get(key)
            for key in (
                "codebase_version",
                "total_episodes",
                "total_frames",
                "total_chunks",
                "chunks_size",
                "fps",
                "video_path",
            )
        }
        video_info["features"] = video_features
        identities.append(
            {
                "root": str(root),
                "video_info": video_info,
                "episode_layout": _episode_layout_identity(episodes_path),
            }
        )
    return identities


def build_dataset_contract(
    *,
    dataset_dirs: Sequence[str | os.PathLike[str]],
    shape_meta: Mapping[str, Any],
    num_frames: int,
    video_sample_indices: Sequence[int],
    video_size: Sequence[int],
    concat_multi_camera: str | None,
    val_set_proportion: float,
    is_training_set: bool,
    global_sample_stride: int,
    split_seed: int,
    processor_image_preprocessing: Mapping[str, Any] | None,
    preprocessing_sources: Sequence[str | os.PathLike[str]] = (),
) -> dict[str, Any]:
    source_hashes = {}
    for raw_path in preprocessing_sources:
        path = Path(raw_path).resolve(strict=True)
        source_hashes[str(path)] = sha256_file(path)
    # `shape_meta` is intentionally the image-only subset. Callers should not
    # include action/state schemas in a VAE cache identity.
    json_shape_meta = json.loads(
        json.dumps(shape_meta, ensure_ascii=True, sort_keys=True)
    )
    return {
        "contract_version": DATASET_CONTRACT_VERSION,
        "dataset": metadata_identity(dataset_dirs),
        "image_shape_meta": json_shape_meta,
        "num_frames": int(num_frames),
        "video_sample_indices": [int(index) for index in video_sample_indices],
        "video_size": [int(size) for size in video_size],
        "concat_multi_camera": concat_multi_camera,
        "val_set_proportion": float(val_set_proportion),
        "is_training_set": bool(is_training_set),
        "global_sample_stride": int(global_sample_stride),
        "split_seed": int(split_seed),
        "processor_image_preprocessing": processor_image_preprocessing,
        "preprocessing_sources": source_hashes,
    }


class VaeLatentCache:
    """Read fixed-shape BF16 Wan VAE latents from immutable raw shards."""

    def __init__(
        self,
        cache_dir: str | os.PathLike[str],
        *,
        expected_num_samples: int,
        expected_dataset_contract_sha256: str,
        expected_vae_sha256: str,
        expected_sample_shape: Sequence[int],
        max_open_shards: int = 32,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        manifest_path = self.cache_dir / "manifest.json"
        if not manifest_path.is_file():
            raise VaeLatentCacheUnavailable(
                f"complete VAE latent cache manifest is absent: {manifest_path}"
            )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise VaeLatentCacheError(
                f"cannot read VAE latent cache manifest: {manifest_path}"
            ) from exc

        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise VaeLatentCacheError(
                "VAE latent cache schema mismatch: "
                f"expected={SCHEMA_VERSION} actual={manifest.get('schema_version')!r}"
            )
        if manifest.get("complete") is not True:
            raise VaeLatentCacheUnavailable(
                f"VAE latent cache is not published as complete: {manifest_path}"
            )
        if manifest.get("dtype") != DTYPE_NAME:
            raise VaeLatentCacheError(
                f"VAE latent cache dtype must be {DTYPE_NAME}, got {manifest.get('dtype')!r}"
            )
        try:
            manifest_num_samples = int(manifest.get("num_samples", -1))
        except (TypeError, ValueError) as exc:
            raise VaeLatentCacheError(
                f"invalid VAE latent cache num_samples: {manifest.get('num_samples')!r}"
            ) from exc
        if manifest_num_samples != int(expected_num_samples):
            raise VaeLatentCacheError(
                "VAE latent cache sample count mismatch: "
                f"expected={expected_num_samples} actual={manifest.get('num_samples')!r}"
            )
        if (
            manifest.get("dataset_contract_sha256")
            != expected_dataset_contract_sha256
        ):
            raise VaeLatentCacheError(
                "VAE latent cache dataset/preprocessing contract does not match "
                "the active dataset configuration"
            )
        if manifest.get("vae_sha256") != expected_vae_sha256:
            raise VaeLatentCacheError(
                "VAE latent cache model hash mismatch: "
                f"expected={expected_vae_sha256} actual={manifest.get('vae_sha256')!r}"
            )
        embedded_contract = manifest.get("dataset_contract")
        if embedded_contract is not None:
            if not isinstance(embedded_contract, dict):
                raise VaeLatentCacheError(
                    "VAE latent cache dataset_contract must be a JSON object"
                )
            if canonical_json_sha256(embedded_contract) != expected_dataset_contract_sha256:
                raise VaeLatentCacheError(
                    "embedded VAE latent cache dataset contract has an invalid hash"
                )

        sample_shape = manifest.get("sample_shape")
        if (
            not isinstance(sample_shape, list)
            or len(sample_shape) != 4
            or any(not isinstance(dim, int) or dim <= 0 for dim in sample_shape)
        ):
            raise VaeLatentCacheError(
                f"invalid VAE latent sample_shape: {sample_shape!r}"
            )
        normalized_expected_shape = tuple(
            int(dim) for dim in expected_sample_shape
        )
        if tuple(sample_shape) != normalized_expected_shape:
            raise VaeLatentCacheError(
                "VAE latent cache sample shape mismatch: "
                f"expected={normalized_expected_shape} actual={tuple(sample_shape)}"
            )
        self.sample_shape = tuple(sample_shape)
        self.sample_numel = 1
        for dim in self.sample_shape:
            self.sample_numel *= dim
        self.sample_nbytes = self.sample_numel * BYTES_PER_ELEMENT
        try:
            manifest_sample_nbytes = int(
                manifest.get("sample_nbytes", self.sample_nbytes)
            )
        except (TypeError, ValueError) as exc:
            raise VaeLatentCacheError(
                f"invalid VAE latent cache sample_nbytes: {manifest.get('sample_nbytes')!r}"
            ) from exc
        if manifest_sample_nbytes != self.sample_nbytes:
            raise VaeLatentCacheError(
                "VAE latent cache sample_nbytes is incompatible with sample_shape"
            )
        self.num_samples = int(expected_num_samples)
        try:
            self.shard_size = int(manifest.get("shard_size", 0))
        except (TypeError, ValueError) as exc:
            raise VaeLatentCacheError(
                f"invalid VAE latent cache shard_size: {manifest.get('shard_size')!r}"
            ) from exc
        if self.shard_size <= 0:
            raise VaeLatentCacheError(
                f"invalid VAE latent cache shard_size: {self.shard_size}"
            )
        self.num_shards = (self.num_samples + self.shard_size - 1) // self.shard_size
        shards = manifest.get("shards")
        if not isinstance(shards, list) or len(shards) != self.num_shards:
            raise VaeLatentCacheError(
                "VAE latent cache shard manifest is incomplete: "
                f"expected={self.num_shards} actual={len(shards) if isinstance(shards, list) else None}"
            )
        self._shard_paths: list[Path] = []
        self._shard_sizes: list[int] = []
        for shard_id, shard in enumerate(shards):
            try:
                valid_id = (
                    isinstance(shard, dict)
                    and int(shard.get("id", -1)) == shard_id
                )
            except (TypeError, ValueError):
                valid_id = False
            if not valid_id:
                raise VaeLatentCacheError(
                    f"invalid VAE latent cache shard entry at id={shard_id}"
                )
            expected_relative_path = Path("shards") / f"shard-{shard_id:06d}.bf16"
            relative_path = Path(str(shard.get("file", "")))
            if relative_path != expected_relative_path:
                raise VaeLatentCacheError(
                    "unexpected VAE latent shard path: "
                    f"expected={expected_relative_path} actual={relative_path}"
                )
            path = self.cache_dir / relative_path
            shard_start = shard_id * self.shard_size
            shard_samples = min(self.shard_size, self.num_samples - shard_start)
            exact_size = shard_samples * self.sample_nbytes
            if (
                shard.get("start", shard_start) != shard_start
                or shard.get("end", shard_start + shard_samples)
                != shard_start + shard_samples
                or shard.get("num_samples", shard_samples) != shard_samples
            ):
                raise VaeLatentCacheError(
                    f"VAE latent cache shard range mismatch at id={shard_id}"
                )
            shard_sha256 = shard.get("sha256")
            if (
                not isinstance(shard_sha256, str)
                or len(shard_sha256) != 64
                or any(char not in "0123456789abcdef" for char in shard_sha256)
            ):
                raise VaeLatentCacheError(
                    f"invalid VAE latent cache shard SHA-256 at id={shard_id}"
                )
            try:
                expected_size = int(shard.get("size_bytes", -1))
            except (TypeError, ValueError) as exc:
                raise VaeLatentCacheError(
                    f"invalid VAE latent cache shard size at id={shard_id}"
                ) from exc
            if expected_size != exact_size:
                raise VaeLatentCacheError(
                    "VAE latent cache shard byte count is incompatible with "
                    f"its shape: shard={shard_id} expected={exact_size} "
                    f"manifest={expected_size}"
                )
            if not path.is_file() or path.is_symlink():
                raise VaeLatentCacheError(
                    f"VAE latent cache shard is missing or not a regular file: {path}"
                )
            if path.stat().st_size != expected_size:
                raise VaeLatentCacheError(
                    f"VAE latent cache shard size mismatch: {path}"
                )
            self._shard_paths.append(path)
            self._shard_sizes.append(expected_size)

        self.max_open_shards = max(1, int(max_open_shards))
        self._fds: OrderedDict[int, int] = OrderedDict()
        self.manifest = manifest

    def __len__(self) -> int:
        return self.num_samples

    def _fd_for_shard(self, shard_id: int) -> int:
        fd = self._fds.pop(shard_id, None)
        if fd is None:
            flags = os.O_RDONLY
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            fd = os.open(self._shard_paths[shard_id], flags)
            if os.fstat(fd).st_size != self._shard_sizes[shard_id]:
                os.close(fd)
                raise VaeLatentCacheError(
                    f"VAE latent cache shard changed while opening: {self._shard_paths[shard_id]}"
                )
        self._fds[shard_id] = fd
        while len(self._fds) > self.max_open_shards:
            _, old_fd = self._fds.popitem(last=False)
            os.close(old_fd)
        return fd

    def __getitem__(self, index: int) -> torch.Tensor:
        index = int(index)
        if index < 0 or index >= self.num_samples:
            raise IndexError(
                f"VAE latent cache index {index} is outside [0, {self.num_samples})"
            )
        shard_id, local_index = divmod(index, self.shard_size)
        fd = self._fd_for_shard(shard_id)
        raw = os.pread(
            fd,
            self.sample_nbytes,
            local_index * self.sample_nbytes,
        )
        if len(raw) != self.sample_nbytes:
            raise VaeLatentCacheError(
                "short read from VAE latent cache: "
                f"index={index} expected={self.sample_nbytes} actual={len(raw)}"
            )
        # bytearray provides writable, tensor-owned storage and avoids PyTorch's
        # warning for immutable bytes. clone() detaches the sample from that
        # transient buffer before DataLoader collation/pinning.
        return (
            torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
            .reshape(self.sample_shape)
            .clone()
        )

    def close(self) -> None:
        while self._fds:
            _, fd = self._fds.popitem(last=False)
            os.close(fd)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_fds"] = OrderedDict()
        return state

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
