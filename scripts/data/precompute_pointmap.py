#!/usr/bin/env python3
r"""Independently encode Point Map clips into resumable native Wan2.2 shards.

Example (after reserving eight GPUs):
  torchrun --standalone --nproc-per-node=8 scripts/data/precompute_pointmap.py encode \
    --pointmap-source-index SOURCE.json --pointmap-contract CONTRACT.json \
    --dataset-root DATASET --vae VAE.safetensors \
    --output artifacts/pointmap_train \
    --batch-size 4 --workers 4 --prefetch-factor 2 --shard-size 256

Alternatively launch one process per GPU with --rank 0..7 --world-size 8.
Rank/world size, batch size, workers and prefetch can change on resume. Shard IDs
are stable ranges of dataset indices. Every sample is a fresh nine-frame clip;
no latent window is sliced from an episode encoding. Bounds must be supplied in
the explicit Point Map domain contract; this program chooses no formal bounds.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from uniwave.data.robodojo.dataset import SOURCE_ROOT, TAIL_POLICY

DATA_ROOT = Path("artifacts")
VAE = Path(os.environ.get("UNIWAVE_MODEL_ROOT", "models")) / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors"
SCHEMA = "uniwave-v2-pointmap-latents-v1"
SAMPLE_SHAPE = (48, 3, 24, 20)
INPUT_SHAPE = (3, 9, 384, 320)
TEMP_PREFIX = ".pointmap-preencode."


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def emit(event, **fields):
    print(json.dumps({"event": event, "time": utc_now(), **fields}, sort_keys=True), flush=True)


def owned_output(path):
    path = Path(path).expanduser().resolve()
    return path


def regular_owned_file(path):
    owned_output(path)
    if path.is_symlink():
        raise ValueError(f"Refusing a symlink at an output file: {path}")
    if path.exists() and not path.is_file():
        raise ValueError(f"Expected a regular output file: {path}")


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def temporary_path(root, run_id):
    return root / f"{TEMP_PREFIX}{run_id}.{uuid.uuid4().hex}.tmp"


def publish_json(path, value, run_id="metadata"):
    regular_owned_file(path)
    temporary = temporary_path(path.parent, run_id)
    with temporary.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    sync_directory(path.parent)


@contextmanager
def locked(path, blocking=True):
    regular_owned_file(path)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def stat_identity(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns, "device": stat.st_dev, "inode": stat.st_ino}


def cached_file_fingerprint(path, root, verify_full=False):
    """Hash a large immutable weight file once per stat identity, across ranks."""
    identity = stat_identity(path)
    cache = root / "fingerprints"
    cache.mkdir(exist_ok=True)
    key = digest_json({"path": identity["path"]})
    receipt = cache / f"{key}.json"
    with locked(cache / f".{key}.lock"):
        saved = None
        if receipt.exists():
            try:
                saved = json.loads(receipt.read_text())
            except (ValueError, OSError):
                pass
        if (not verify_full and isinstance(saved, dict) and saved.get("stat") == identity
                and isinstance(saved.get("sha256"), str) and len(saved["sha256"]) == 64
                and all(character in "0123456789abcdef" for character in saved["sha256"])):
            return {"path": identity["path"], "bytes": identity["bytes"], "sha256": saved["sha256"]}
        digest = file_sha256(path)
        if stat_identity(path) != identity:
            raise ValueError(f"File changed while fingerprinting: {path}")
        publish_json(receipt, {"stat": identity, "sha256": digest, "hashed_at": utc_now()})
        return {"path": identity["path"], "bytes": identity["bytes"], "sha256": digest}


def shard_ranges(samples, shard_size):
    return [(shard_id, start, min(start + shard_size, samples))
            for shard_id, start in enumerate(range(0, samples, shard_size))]


def shard_paths(root, shard_id):
    name = f"shard-{shard_id:06d}"
    return root / f"{name}.npy", root / f"{name}.json", root / f".{name}.lock"


def inspect_shard(root, shard, contract, verify_full=False):
    """Cheap structural/stat validation by default; explicitly requested hash audit."""
    shard_id, start, stop = shard
    payload, receipt_path, _ = shard_paths(root, shard_id)
    if not receipt_path.exists():
        return None, "missing_receipt"
    try:
        regular_owned_file(payload)
        regular_owned_file(receipt_path)
        receipt = json.loads(receipt_path.read_text())
        if not isinstance(receipt, dict):
            return None, "invalid_receipt_object"
        if receipt.get("invalid_reason"):
            return None, f"invalidated:{receipt['invalid_reason']}"
        expected = {"path": payload.name, "shard_id": shard_id, "start": start, "stop": stop,
                    "shape": [stop - start, *SAMPLE_SHAPE], "dtype": "bfloat16_uint16",
                    "storage_dtype": "<u2", "contract_fingerprint": contract["contract_fingerprint"],
                    "pointmap_fingerprint": contract["pointmap_fingerprint"]}
        for key, value in expected.items():
            if receipt.get(key) != value:
                return None, f"receipt_mismatch:{key}"
        if len(receipt.get("sha256", "")) != 64:
            return None, "invalid_hash_receipt"
        stat = payload.stat()
        if (stat.st_size != receipt.get("bytes") or stat.st_mtime_ns != receipt.get("mtime_ns")
                or stat.st_ctime_ns != receipt.get("ctime_ns")):
            return None, "payload_stat_mismatch"
        array = np.load(payload, mmap_mode="r", allow_pickle=False)
        try:
            if not isinstance(array, np.memmap):
                if hasattr(array, "close"):
                    array.close()
                return None, "payload_is_not_npy_array"
            if array.shape != tuple(expected["shape"]) or array.dtype.str != "<u2" or not array.flags.c_contiguous:
                return None, "payload_header_mismatch"
            if array.offset + array.nbytes != stat.st_size:
                return None, "payload_length_mismatch"
        finally:
            del array
        if verify_full and file_sha256(payload) != receipt["sha256"]:
            return None, "payload_hash_mismatch"
        return receipt, None
    except (OSError, ValueError, TypeError, KeyError, EOFError) as error:
        return None, f"invalid_shard:{type(error).__name__}:{error}"


def build_dataset(args):
    from uniwave.data.pointmap_dataset import PointmapOnlyDataset
    pointmap_contract = json.loads(args.pointmap_contract.read_text())
    if not isinstance(pointmap_contract, dict):
        raise ValueError("Point Map contract must be a JSON object")
    kwargs = {"dataset_root": args.dataset_root, "split": args.split,
              "val_set_proportion": args.val_set_proportion, "split_seed": args.split_seed,
              "horizon": 32, "action_video_freq_ratio": 4, "sample_stride": args.sample_stride,
              "action_keyframe_stride": args.action_keyframe_stride,
              "tail_policy": args.tail_policy,
              "episode_ids": args.episodes, "max_samples": args.max_samples,
              "require_text": False, "boundary_policy": args.boundary_policy,
              "expected_episodes": args.expected_episodes,
              "source_identity_path": args.source_identity}
    return PointmapOnlyDataset(base_dataset_kwargs=kwargs,
                              pointmap_source_index=args.pointmap_source_index,
                              pointmap_contract=pointmap_contract,
                              pointmap_frame_cache_size=args.frame_cache_size,
                              pointmap_expected_episodes=args.expected_episodes,
                              pointmap_require_owned_sources=args.require_owned_sources)


def make_contract(args, dataset, root):
    source_index = args.pointmap_source_index.resolve(strict=True)
    source_fingerprint = file_sha256(source_index)
    vae_fingerprint = cached_file_fingerprint(args.vae, root, args.verify_full)
    source_dir = Path(__file__).resolve().parents[2] / 'src'
    implementations = {str(relative): file_sha256(source_dir / relative) for relative in (
        Path("fastwam/models/wan22/helpers/loader.py"), Path("fastwam/models/wan22/wan_video_vae.py"))}
    contract = {"schema": SCHEMA, "samples": len(dataset), "sample_shape": list(SAMPLE_SHAPE),
                "dtype": "bfloat16_uint16", "storage_dtype": "<u2",
                "pointmap_fingerprint": dataset.fingerprint,
                "sampling_fingerprint": dataset.sampling_fingerprint,
                "pointmap_contract": dataset.domain_contract, "dataset_contract": dataset.contract,
                "pointmap_source_index": str(source_index), "source_fingerprint": source_fingerprint,
                "vae_fingerprint": vae_fingerprint, "vae_path": vae_fingerprint["path"],
                "vae_sha256": vae_fingerprint["sha256"], "shard_size": args.shard_size,
                "input_shape": list(INPUT_SHAPE), "encode_dtype": "bfloat16",
                "encoding": "native_wan22_independent_9_frame_clips_to_3_latents",
                "vae_implementation_sha256": implementations,
                "precompute_sha256": file_sha256(__file__)}
    contract["contract_fingerprint"] = digest_json(contract)
    with locked(root / ".manifest.lock"):
        path = root / "contract.json"
        if path.exists():
            if json.loads(path.read_text()) != contract:
                raise ValueError("Existing Point Map precompute contract mismatch; choose a new output directory")
        elif args.mode == "verify":
            raise FileNotFoundError(path)
        else:
            publish_json(path, contract)
    return contract


def scan_shards(root, shards, contract, verify_full=False):
    complete, pending = [], []
    for shard in shards:
        receipt, reason = inspect_shard(root, shard, contract, verify_full)
        if receipt is not None:
            complete.append(receipt)
        else:
            shard_id, start, stop = shard
            pending.append({"shard_id": shard_id, "start": start, "stop": stop, "reason": reason})
    return complete, pending


def invalidate_receipt(root, shard, reason, run_id):
    """Keep known corruption fail-closed even if a replacement encode fails."""
    _, path, _ = shard_paths(root, shard[0])
    regular_owned_file(path)
    if not path.exists():
        return  # A missing receipt already prevents completion.
    receipt = {}
    if path.exists():
        try:
            previous = json.loads(path.read_text())
            if isinstance(previous, dict):
                receipt = previous
        except (ValueError, OSError):
            pass
    # Only repairs of previously published shards touch the global manifest.
    # New shards must not incur a full manifest rewrite on every publication.
    if "sha256" in receipt and not receipt.get("invalid_reason"):
        with locked(root / ".manifest.lock"):
            manifest_path = root / "manifest.json"
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text())
                invalidations = manifest.setdefault("invalidated_receipts", {})
                invalidations[str(shard[0])] = {"receipt_fingerprint": digest_json(receipt), "reason": reason}
                manifest["complete"] = False
                manifest["shards"] = [entry for entry in manifest["shards"] if entry["shard_id"] != shard[0]]
                manifest["completed_samples"] = sum(entry["stop"] - entry["start"] for entry in manifest["shards"])
                manifest["pending_shards"] = [entry for entry in manifest["pending_shards"] if entry["shard_id"] != shard[0]]
                manifest["pending_shards"].append({"shard_id": shard[0], "start": shard[1], "stop": shard[2], "reason": reason})
                # Publish the global invalidation first. Its receipt generation
                # prevents another rank from restoring completeness if this
                # process dies before publishing the per-shard marker below.
                publish_json(manifest_path, manifest, run_id)
            receipt.update(invalid_reason=reason, invalidated_at=utc_now(), invalidated_by=run_id)
            publish_json(path, receipt, run_id)
    else:
        receipt.update(invalid_reason=reason, invalidated_at=utc_now(), invalidated_by=run_id)
        publish_json(path, receipt, run_id)


def publish_manifests(root, shards, contract, run_id):
    with locked(root / ".manifest.lock"):
        complete, pending = scan_shards(root, shards, contract)
        invalidations = {}
        manifest_path = root / "manifest.json"
        if manifest_path.exists():
            invalidations = json.loads(manifest_path.read_text()).get("invalidated_receipts", {})
        retained = []
        for entry in complete:
            invalidation = invalidations.get(str(entry["shard_id"]))
            if invalidation and invalidation["receipt_fingerprint"] == digest_json(entry):
                pending.append({"shard_id": entry["shard_id"], "start": entry["start"],
                                "stop": entry["stop"], "reason": invalidation["reason"]})
            else:
                retained.append(entry)
                invalidations.pop(str(entry["shard_id"]), None)
        complete = retained
        pending.sort(key=lambda row: row["shard_id"])
        manifest = {**contract, "complete": not pending, "updated_at": utc_now(),
                    "completed_samples": sum(row["stop"] - row["start"] for row in complete),
                    "shards": complete, "pending_shards": pending, "invalidated_receipts": invalidations,
                    "validation": "receipt, bytes, mtime and NPY header; hash recorded on publication"}
        publish_json(root / "manifest.json", manifest, run_id)
        failures = []
        for row in pending:
            failure = root / "failures" / f"shard-{row['shard_id']:06d}.json"
            if failure.exists():
                failures.append({**row, "failure_receipt": str(failure.relative_to(root))})
        publish_json(root / "failure_manifest.json", {
            "schema": "uniwave-v2-pointmap-failures-v1", "updated_at": utc_now(),
            "contract_fingerprint": contract["contract_fingerprint"],
            "source_fingerprint": contract["source_fingerprint"],
            "vae_fingerprint": contract["vae_fingerprint"], "complete": not pending,
            "failed_shards": failures, "pending_shards": pending,
        }, run_id)
    return manifest


def worker_init(worker_id, threads):
    del worker_id
    torch.set_num_threads(threads)


def load_vae(args, device):
    from fastwam.models.wan22.helpers.loader import _load_registered_model
    return _load_registered_model(str(args.vae), "wan_video_vae", torch_dtype=torch.bfloat16,
                                 device=device, model_kwargs_override={"encode_batch_size": args.batch_size}
                                 ).eval().requires_grad_(False)


class ShardRangeSampler(Sampler):
    """Main-process indices change while worker datasets and frame caches persist."""
    def __init__(self):
        self.start = self.stop = 0

    def set_range(self, start, stop):
        self.start, self.stop = start, stop

    def __iter__(self):
        return iter(range(self.start, self.stop))

    def __len__(self):
        return self.stop - self.start


def make_loader(args, dataset, device):
    loader_kwargs = {"batch_size": args.batch_size, "num_workers": args.workers,
                     "sampler": ShardRangeSampler(), "pin_memory": device.startswith("cuda")}
    if args.workers:
        loader_kwargs.update(prefetch_factor=args.prefetch_factor,
                             worker_init_fn=partial(worker_init, threads=args.worker_threads),
                             multiprocessing_context="spawn", persistent_workers=True)
    return DataLoader(dataset, **loader_kwargs)


def encode_shard(args, dataset, vae, device, root, shard, contract, run_id, loader=None):
    shard_id, start, stop = shard
    destination, receipt_path, _ = shard_paths(root, shard_id)
    regular_owned_file(destination)
    temporary = temporary_path(root, run_id)
    shape = (stop - start, *SAMPLE_SHAPE)
    array = np.lib.format.open_memmap(temporary, mode="w+", dtype="<u2", shape=shape)
    digest = hashlib.sha256()
    with temporary.open("rb") as stream:
        digest.update(stream.read(array.offset))
    if loader is None:
        loader = make_loader(args, dataset, device)
    loader.sampler.set_range(start, stop)
    cursor, data_seconds, encode_seconds = 0, 0.0, 0.0
    begun = last = time.monotonic()
    try:
        with torch.inference_mode():
            for batch in loader:
                ready = time.monotonic()
                data_seconds += ready - last
                indices = torch.as_tensor(batch["idx"]).tolist()
                count = len(indices)
                if indices != list(range(start + cursor, start + cursor + count)):
                    raise ValueError("Dataset index ordering/coverage mismatch")
                video = batch["pointmap_video"]
                if tuple(video.shape) != (count, *INPUT_SHAPE):
                    raise ValueError(f"Expected independent [B,3,9,384,320] clips, got {tuple(video.shape)}")
                if not torch.isfinite(video).all() or video.min() < -1.00001 or video.max() > 1.00001:
                    raise ValueError("Point Map input must be finite and normalized to [-1,1]")
                values = vae.encode(video.to(device, dtype=torch.bfloat16, non_blocking=True), device=device)
                if tuple(values.shape) != (count, *SAMPLE_SHAPE) or not torch.isfinite(values).all():
                    raise ValueError(f"Invalid native Point Map VAE output: {tuple(values.shape)}")
                block = values.cpu().bfloat16().contiguous().view(torch.uint16).numpy()
                block = np.asarray(block, dtype="<u2", order="C")
                # Hash the same contiguous buffers being written. The checksum
                # covers the NPY header and all payload bytes without rereading
                # hundreds of GB of completed shards after publication.
                digest.update(memoryview(block).cast("B"))
                array[cursor:cursor + count] = block
                cursor += count
                last = time.monotonic()
                encode_seconds += last - ready
                if last - begun >= args.progress_interval:
                    emit("shard_progress", rank=args.rank, shard_id=shard_id, samples=cursor,
                         shard_samples=stop - start, data_seconds=data_seconds, encode_seconds=encode_seconds)
                    begun = last
        if cursor != stop - start:
            raise ValueError(f"Incomplete shard: wrote {cursor} of {stop - start} samples")
        array.flush()
    finally:
        del array
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, destination)
    sync_directory(root)
    stat = destination.stat()
    receipt = {"schema": "uniwave-v2-pointmap-shard-v1", "path": destination.name,
               "shard_id": shard_id, "start": start, "stop": stop, "shape": list(shape),
               "dtype": "bfloat16_uint16", "storage_dtype": "<u2", "bytes": stat.st_size,
               "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns, "sha256": digest.hexdigest(),
               "contract_fingerprint": contract["contract_fingerprint"],
               "pointmap_fingerprint": contract["pointmap_fingerprint"],
               "sampling_fingerprint": contract["sampling_fingerprint"],
               "source_fingerprint": contract["source_fingerprint"], "vae_sha256": contract["vae_sha256"],
               "run_id": run_id, "rank": args.rank, "published_at": utc_now(),
               "data_seconds": data_seconds, "encode_seconds": encode_seconds}
    publish_json(receipt_path, receipt, run_id)
    return receipt


def record_failure(root, shard, contract, run_id, args, error):
    directory = root / "failures"
    directory.mkdir(exist_ok=True)
    shard_id, start, stop = shard
    payload = {"schema": "uniwave-v2-pointmap-shard-failure-v1", "failed_at": utc_now(),
               "shard_id": shard_id, "start": start, "stop": stop, "run_id": run_id,
               "rank": args.rank, "world_size": args.world_size,
               "contract_fingerprint": contract["contract_fingerprint"],
               "pointmap_fingerprint": contract["pointmap_fingerprint"],
               "source_fingerprint": contract["source_fingerprint"],
               "vae_fingerprint": contract["vae_fingerprint"],
               "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(),
               "temporary_files_preserved": True}
    publish_json(directory / f"shard-{shard_id:06d}.json", payload, run_id)


def estimate(args, dataset, root):
    samples = len(dataset)
    shards = shard_ranges(samples, args.shard_size)
    sample_bytes = math.prod(SAMPLE_SHAPE) * 2
    ancestor = root
    while not ancestor.exists():
        ancestor = ancestor.parent
    free = shutil.disk_usage(ancestor).free
    raw_batch_bytes = args.batch_size * math.prod(INPUT_SHAPE) * 4
    report = {"samples": samples, "shards": len(shards), "sample_shape": list(SAMPLE_SHAPE),
              "latent_payload_bytes": samples * sample_bytes,
              "estimated_disk_bytes": samples * sample_bytes + len(shards) * 8192,
              "temporary_bytes_per_rank": min(samples, args.shard_size) * sample_bytes + 128,
              "free_disk_bytes": free, "workers_per_rank": args.workers,
              "estimated_prefetch_tensor_bytes_per_rank": raw_batch_bytes * (1 + args.workers * args.prefetch_factor),
              "prefetch_estimate_excludes": "decoded source frames, worker caches and process memory",
              "pointmap_fingerprint": dataset.fingerprint,
              "sampling_fingerprint": dataset.sampling_fingerprint,
              "rank": args.rank, "world_size": args.world_size,
              "assigned_shards": sum(shard[0] % args.world_size == args.rank for shard in shards)}
    if args.measured_samples_per_second:
        report["estimated_seconds_at_supplied_aggregate_rate"] = samples / args.measured_samples_per_second
    emit("estimate", **report)
    return shards


def run_encode(args, dataset, root, shards, contract):
    run_id = f"{time.time_ns()}-rank{args.rank}-{uuid.uuid4().hex[:8]}"
    device = args.device
    if "LOCAL_RANK" in os.environ:
        device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
    if not device.startswith("cuda"):
        raise ValueError("Formal Point Map encoding requires the native VAE on a claimed CUDA device")
    torch.cuda.set_device(torch.device(device))
    run_directory = root / "runs"
    run_directory.mkdir(exist_ok=True)
    runtime = {"run_id": run_id, "started_at": utc_now(), "rank": args.rank, "world_size": args.world_size,
               "device": device, "gpu_name": torch.cuda.get_device_name(device),
               "batch_size": args.batch_size, "workers": args.workers, "prefetch_factor": args.prefetch_factor,
               "worker_threads": args.worker_threads, "frame_cache_size": args.frame_cache_size,
               "contract_fingerprint": contract["contract_fingerprint"], "status": "running"}
    publish_json(run_directory / f"{run_id}.json", runtime, run_id)
    if args.defer_finalize:
        with locked(root / '.manifest.lock'):
            manifest_path = root / 'manifest.json'
            initial_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    else:
        initial_manifest = publish_manifests(root, shards, contract, run_id)
    assigned = [shard for shard in shards if shard[0] % args.world_size == args.rank]
    vae, loader, encoded, skipped, failed, attempted = None, None, 0, 0, 0, 0
    started = time.monotonic()
    try:
        for position, shard in enumerate(assigned):
            if args.max_shards is not None and attempted >= args.max_shards:
                break
            shard_id, start, stop = shard
            _, _, lock_path = shard_paths(root, shard_id)
            with locked(lock_path, blocking=False) as acquired:
                if not acquired:
                    emit("shard_busy", rank=args.rank, shard_id=shard_id)
                    continue
                receipt, reason = inspect_shard(root, shard, contract, args.verify_full)
                invalidation = initial_manifest.get("invalidated_receipts", {}).get(str(shard_id))
                if receipt is not None and invalidation and invalidation["receipt_fingerprint"] == digest_json(receipt):
                    receipt, reason = None, invalidation["reason"]
                if receipt is not None:
                    skipped += stop - start
                    emit("shard_reused", rank=args.rank, shard_id=shard_id, samples=stop - start)
                    continue
                attempted += 1
                emit("shard_encode", rank=args.rank, shard_id=shard_id, start=start, stop=stop, reason=reason)
                try:
                    invalidate_receipt(root, shard, reason, run_id)
                    required = (stop - start) * math.prod(SAMPLE_SHAPE) * 2 + (8 << 20)
                    if shutil.disk_usage(root).free < required:
                        raise OSError(f"Insufficient disk space for atomic shard publication: need {required} bytes")
                    if vae is None:
                        vae = load_vae(args, device)
                    if loader is None:
                        loader = make_loader(args, dataset, device)
                    receipt = encode_shard(args, dataset, vae, device, root, shard, contract, run_id, loader=loader)
                    encoded += stop - start
                except BaseException as error:
                    record_failure(root, shard, contract, run_id, args, error)
                    failed += 1
                    emit("shard_failure", rank=args.rank, shard_id=shard_id, error=str(error))
                    if not isinstance(error, Exception) or args.fail_fast:
                        raise
                    # Reload after a failed encode so no causal state can escape the failed clip.
                    vae = None
                    loader = None
                    torch.cuda.empty_cache()
                    continue
            elapsed = time.monotonic() - started
            rate = encoded / elapsed if encoded else 0
            remaining = sum(stop_ - start_ for _, start_, stop_ in assigned[position + 1:])
            emit("progress", rank=args.rank, encoded_samples=encoded, reused_samples=skipped,
                 failed_shards=failed, seconds=elapsed, samples_per_second=rate,
                 remaining_assigned_samples_upper_bound=remaining,
                 eta_seconds_upper_bound=remaining / rate if rate else None,
                 written_bytes=receipt["bytes"], disk_free_bytes=shutil.disk_usage(root).free)
    finally:
        # A multi-rank launcher can consolidate once after every rank exits.
        # Payload receipts remain atomic and resumable throughout encoding.
        manifest = None if args.defer_finalize else publish_manifests(root, shards, contract, run_id)
        runtime.update(finished_at=utc_now(), seconds=time.monotonic() - started,
                       encoded_samples=encoded, reused_samples=skipped, failed_shards=failed,
                       attempted_shards=attempted, complete=manifest["complete"] if manifest else None,
                       manifest_finalization_deferred=args.defer_finalize,
                       status="failed" if failed or sys.exc_info()[0] else "finished")
        publish_json(run_directory / f"{run_id}.json", runtime, run_id)
        emit("run_finished", **runtime)
    return int(bool(failed))


def cleanup_inventory(root):
    """Inventory only: cleanup never unlinks files or interprets source paths."""
    files = []
    if root.exists():
        for path in sorted(root.rglob(f"{TEMP_PREFIX}*.tmp")):
            if path.is_symlink() or not path.is_file() or root not in path.resolve().parents:
                continue
            stat = path.stat()
            files.append({"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    emit("cleanup_dry_run", output=str(root), files=files,
         total_bytes=sum(row["bytes"] for row in files), deleted_files=0,
         note="Inventory of encoder temporary files only. A temporary file may belong to an active writer.")
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("estimate", "encode", "verify", "cleanup-dry-run"))
    parser.add_argument("--pointmap-source-index", type=Path)
    parser.add_argument("--pointmap-contract", type=Path, help="Explicit JSON domain contract including selected normalization bounds")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--source-identity", type=Path,
                        help="Published canonical source identity; reuse numeric hashes after exact stat checks")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vae", type=Path, default=VAE)
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--val-set-proportion", type=float, default=0)
    parser.add_argument("--boundary-policy", choices=("error", "exclude"), default="error")
    parser.add_argument("--tail-policy", choices=(TAIL_POLICY,), default=TAIL_POLICY)
    parser.add_argument("--expected-episodes", type=int,
                        help="Require all expected episodes, split=all, val=0, no sample cap or exclusions")
    parser.add_argument("--require-owned-sources", type=Path,
                        help="Require corrected sources beneath this explicit allowed root")
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--action-keyframe-stride", type=int, default=1)
    parser.add_argument("--episodes", type=int, nargs="+")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--worker-threads", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--frame-cache-size", type=int, default=64)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify-full", action="store_true", help="Rehash VAE and shard payloads; default resume only reads receipts, stat and headers")
    parser.add_argument("--max-shards", type=int, help="Stop after this many attempted new shards on this rank, for interruption/resume validation")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--defer-finalize", action="store_true",
                        help="Encode atomic shards only; run verify once after every rank exits to publish completeness")
    parser.add_argument("--progress-interval", type=float, default=30.0)
    parser.add_argument("--measured-samples-per-second", type=float, help="Measured aggregate throughput for ETA; no assumed multi-GPU scaling")
    args = parser.parse_args(argv)
    args.rank = int(os.environ.get("RANK", args.rank))
    args.world_size = int(os.environ.get("WORLD_SIZE", args.world_size))
    for key in ("shard_size", "batch_size", "prefetch_factor", "worker_threads", "threads", "world_size"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.workers < 0 or args.frame_cache_size < 0 or not 0 <= args.rank < args.world_size:
        parser.error("workers/frame-cache-size must be nonnegative and 0 <= rank < world-size")
    if args.max_shards is not None and args.max_shards < 1:
        parser.error("--max-shards must be positive")
    if args.progress_interval <= 0 or (args.measured_samples_per_second is not None and args.measured_samples_per_second <= 0):
        parser.error("progress interval and measured throughput must be positive")
    if args.mode != "cleanup-dry-run" and (args.pointmap_source_index is None or args.pointmap_contract is None):
        parser.error("--pointmap-source-index and --pointmap-contract are required")
    if args.expected_episodes is not None:
        if (args.expected_episodes < 1 or args.split != "all" or args.val_set_proportion != 0
                or args.boundary_policy != "error" or args.episodes is not None or args.max_samples is not None):
            parser.error("--expected-episodes requires split=all, val=0, boundary-policy=error and no subset/sample cap")
    return args


def main(argv=None):
    args = parse_args(argv)
    root = owned_output(args.output)
    if args.mode == "cleanup-dry-run":
        return cleanup_inventory(root)
    torch.set_num_threads(args.threads)
    dataset = build_dataset(args)
    shards = estimate(args, dataset, root)
    if not len(dataset):
        raise ValueError("Point Map dataset contains no frame windows")
    if args.mode == "estimate":
        return 0
    root.mkdir(parents=True, exist_ok=True)
    contract = make_contract(args, dataset, root)
    if args.mode == "verify":
        complete, pending = scan_shards(root, shards, contract, args.verify_full)
        # Persist any observed corruption before publishing an updated completion
        # manifest. A later cheap resume must remember a failed full hash audit.
        verify_id = f"verify-{time.time_ns()}"
        for row in pending:
            shard = (row["shard_id"], row["start"], row["stop"])
            _, _, lock_path = shard_paths(root, row["shard_id"])
            with locked(lock_path, blocking=False) as acquired:
                if acquired:
                    current, reason = inspect_shard(root, shard, contract, args.verify_full)
                    if current is None:
                        invalidate_receipt(root, shard, reason, verify_id)
        manifest = publish_manifests(root, shards, contract, verify_id)
        pending = manifest["pending_shards"]
        report = {"schema": "uniwave-v2-pointmap-verification-v1", "verified_at": utc_now(),
                  "contract_fingerprint": contract["contract_fingerprint"],
                  "full_hash_verification": args.verify_full, "complete": not pending,
                  "valid_shards": len(manifest["shards"]), "pending_shards": pending}
        publish_json(root / "verification.json", report)
        emit("verification", **report)
        return int(bool(pending))
    return run_encode(args, dataset, root, shards, contract)


if __name__ == "__main__":
    raise SystemExit(main())
