"""Nine-frame conditional FVD with the StyleGAN-V authors' TFHub I3D port.

The official FVD reference uses Kinetics-400 logits, not probabilities or the
1024-dimensional pooling features. Its TFHub weights differ from the original
DeepMind GitHub I3D release. We load one pinned local TorchScript artifact and
never download at runtime. Spatial resizing matches the PyTorch port (bilinear,
align_corners=False), whose resize operation differs from the TF1 reference.

References:
https://github.com/google-research/google-research/tree/master/frechet_video_distance
https://github.com/universome/stylegan-v/blob/master/src/metrics/frechet_video_distance.py
https://github.com/universome/fvd-comparison
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np
import torch

from uniwave.evaluation.metrics.stage_metrics import split_camera_views


WEIGHT_SHA256 = 'bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2'
WEIGHT_URL = 'https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1'
SOURCE_COMMIT = '3fecd69c602e1cda204357201461c0fb0a634909'
VIEWS = ('head', 'left_wrist', 'right_wrist', 'packed')
FEATURE_DIM = 400


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _identity(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _owned(path):
    path = Path(path).expanduser().resolve()
    return path


def _features(value, name):
    value = np.asarray(value)
    if value.ndim != 2 or min(value.shape) < 1 or not np.issubdtype(value.dtype, np.floating):
        raise ValueError(f'{name} must be a nonempty floating [N,D] array')
    if not np.isfinite(value).all():
        raise ValueError(f'{name} contains nonfinite features')
    return value.astype(np.float64, copy=False)


def frechet_distance(real, generated):
    """Gaussian Frechet distance, using unbiased covariance and float64 SVD.

For centered feature factors A=X/sqrt(N-1), B=Y/sqrt(M-1),
tr(sqrt(C_real**.5 C_generated C_real**.5)) = ||A B.T||_*.
The nuclear norm avoids a nonsymmetric matrix square root and remains defined
for singular PSD covariances (in particular N=140, D=400). No ridge is added.
"""
    x, y = _features(real, 'real'), _features(generated, 'generated')
    if min(len(x), len(y)) < 2 or x.shape[1] != y.shape[1]:
        raise ValueError('FVD needs at least two samples and matching feature dimensions')
    mx, my = x.mean(0), y.mean(0)
    a = (x - mx) / np.sqrt(len(x) - 1)
    b = (y - my) / np.sqrt(len(y) - 1)
    mean_term = float(np.square(mx - my).sum())
    trace_term = float(np.square(a).sum() + np.square(b).sum())
    cross_term = float(np.linalg.svd(a @ b.T, compute_uv=False).sum())
    value = mean_term + trace_term - 2 * cross_term
    tolerance = 1e-10 * max(1., mean_term + trace_term + 2 * cross_term)
    if not np.isfinite(value) or value < -tolerance:
        raise ValueError(f'Invalid FVD value {value}; numerical tolerance {tolerance}')
    return max(0., float(value))


class I3DFVD:
    """Frozen local I3D, accepting RGB [B,3,9,384,320] in [-1,1]."""

    def __init__(self, weights_path, *, device='cpu', source_fps=None):
        if source_fps is not None and (isinstance(source_fps, bool) or not np.isfinite(source_fps) or source_fps <= 0):
            raise ValueError('Declared source_fps must be positive and finite')
        weights = _owned(weights_path)
        if not weights.is_file():
            raise FileNotFoundError(f'Explicit local I3D weights required: {weights}')
        actual = _sha256(weights)
        if actual != WEIGHT_SHA256:
            raise ValueError('I3D weight SHA256 differs from the verified author release')
        self.device = torch.device(device)
        self.model = torch.jit.load(str(weights), map_location=self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.protocol = {
            'schema': 'uniwave-fvd-i3d400-9f-v1',
            'weight_sha256': actual, 'weight_source_url': WEIGHT_URL,
            'author_repository': 'https://github.com/universome/stylegan-v',
            'author_commit': SOURCE_COMMIT,
            'reference_model': 'https://tfhub.dev/deepmind/i3d-kinetics-400/1',
            'weight_caveat': 'TFHub FVD weights; different from original DeepMind GitHub I3D release',
            'feature_layer': '400 Kinetics logits before softmax', 'feature_dimension': FEATURE_DIM,
            'raw_frames': 9, 'source_ticks': list(range(0, 33, 4)), 'source_fps': source_fps,
            'condition_frame': 'Replace frame0 with exact raw observed RGB for every comparison',
            'input': 'RGB floating [B,3,9,384,320], finite [-1,1]',
            'spatial_resize': 'TorchScript bilinear224x224, align_corners=False, no antialias; no crop',
            'resize_caveat': 'PyTorch resize differs from TF1 resize; all compared models use this protocol',
            'temporal_resize': 'none', 'views': list(VIEWS),
            'dtype': 'float32 extraction, float64 FVD; autocast disabled',
            'covariance': 'unbiased N-1, PSD factor nuclear norm, no ridge',
            'torch_version': torch.__version__, 'numpy_version': np.__version__,
        }
        self.provenance = dict(self.protocol, weights_path=str(weights), device=str(self.device))
        self.provenance['execution_backend'] = dict(
            i3d_forward='torch.jit.optimized_execution(False)',
            scope='I3D forward only; restores prior execution mode on exit',
            mathematical_protocol_changed=False)
        receipt = weights.with_name('download_receipt.json')
        if receipt.is_file():
            self.provenance['download_receipt'] = str(receipt)

    @staticmethod
    def validate_video(video, name='video'):
        if not isinstance(video, torch.Tensor) or not video.is_floating_point():
            raise TypeError(f'{name} must be a floating torch tensor')
        if video.ndim != 5 or tuple(video.shape[1:]) != (3, 9, 384, 320) or len(video) < 1:
            raise ValueError(f'{name} must have shape [B,3,9,384,320]')
        if not bool(torch.isfinite(video).all()) or bool((video.abs() > 1).any()):
            raise ValueError(f'{name} must be finite RGB in [-1,1]; no silent clipping')

    @torch.inference_mode()
    def extract(self, video, *, initial_frame):
        """Return four float32 CPU [B,400] arrays, preserving caller tensors."""
        self.validate_video(video)
        if (not isinstance(initial_frame, torch.Tensor) or not initial_frame.is_floating_point()
                or tuple(initial_frame.shape) != (len(video), 3, 384, 320)
                or not bool(torch.isfinite(initial_frame).all())
                or bool((initial_frame.abs() > 1).any())):
            raise ValueError('initial_frame must be finite raw RGB [B,3,384,320] in [-1,1]')
        video = video.to(device=self.device, dtype=torch.float32).clone()
        video[:, :, 0] = initial_frame.to(device=self.device, dtype=torch.float32)
        batch = len(video)
        frames = video.permute(0, 2, 1, 3, 4).reshape(batch * 9, 3, 384, 320)
        crops = split_camera_views(frames)
        crops['packed'] = frames
        result = {}
        with torch.autocast(device_type=self.device.type, enabled=False):
            for name in VIEWS:
                crop = crops[name]
                inputs = crop.reshape(batch, 9, 3, *crop.shape[-2:]).permute(0, 2, 1, 3, 4).contiguous()
                # Keep I3D math/weights unchanged; avoid unsupported CUDA JIT fusion.
                with torch.jit.optimized_execution(False):
                    logits = self.model(inputs, rescale=False, resize=True, return_features=True)
                if tuple(logits.shape) != (batch, FEATURE_DIM) or not bool(torch.isfinite(logits).all()):
                    raise ValueError(f'I3D {name} must produce finite [B,400] logits')
                result[name] = logits.float().cpu().numpy().copy()
        return result


class FVDFeatureCache:
    """Immutable feature bundles, keyed by exact manifest/protocol/provenance.

NPZ contains arrays plus its complete JSON identity; pickle is never enabled.
Publication is atomic and guarded by an owned per-key advisory lock, so parallel
evaluations can safely share complete reference bundles. Partial panels are never
    published. The cache key is returned for report provenance.
"""

    def __init__(self, root, *, manifest, manifest_sha256, protocol, expected_windows=140):
        self.root = _owned(root)
        windows = manifest.get('windows', [])
        ids = [(row['episode_index'], row['frame_index']) for row in windows]
        if (len(windows) != expected_windows or expected_windows < 2
                or len(set(ids)) != len(ids) or manifest.get('num_windows') != expected_windows):
            raise ValueError('FVD requires the complete unique ordered evaluation manifest')
        if (not isinstance(manifest_sha256, str) or len(manifest_sha256) != 64
                or any(c not in '0123456789abcdef' for c in manifest_sha256)):
            raise ValueError('An explicit manifest file SHA256 is required')
        self.count = expected_windows
        self.base = {'schema': 'uniwave-fvd-feature-cache-v1', 'manifest_sha256': manifest_sha256,
                     'manifest_content_sha256': _identity(manifest), 'window_ids': ids,
                     'protocol': protocol}

    def descriptor(self, role, identity):
        if role not in ('real', 'hold_current_rgb', 'gt_vae_roundtrip', 'prediction') or not identity:
            raise ValueError('A supported feature role and nonempty provenance identity are required')
        # Canonical JSON also normalizes tuples before comparing stored metadata.
        return json.loads(_json(dict(self.base, role=role, identity=identity)))

    def path(self, role, identity):
        return self.root / (_identity(self.descriptor(role, identity)) + '.npz')

    def validate(self, features):
        if set(features) != set(VIEWS):
            raise ValueError('Expected three camera feature arrays and packed features')
        for name, values in features.items():
            array = _features(values, name)
            if array.shape != (self.count, FEATURE_DIM) or np.asarray(values).dtype != np.float32:
                raise ValueError(f'{name}: expected float32 [{self.count},{FEATURE_DIM}]')

    def load(self, role, identity):
        path = self.path(role, identity)
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != set(VIEWS) | {'metadata'}:
                raise ValueError(f'Unexpected feature cache fields: {path}')
            if json.loads(str(data['metadata'].item())) != self.descriptor(role, identity):
                raise ValueError(f'Feature cache identity mismatch: {path}')
            result = {name: data[name].copy() for name in VIEWS}
        self.validate(result)
        return result

    def save(self, role, identity, features):
        self.validate(features)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.path(role, identity)
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            prior = self.load(role, identity)
            if prior is None:
                temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
                with temporary.open('xb') as stream:
                    np.savez_compressed(stream, metadata=np.array(_json(self.descriptor(role, identity))),
                                        **{k: np.asarray(v, dtype=np.float32) for k, v in features.items()})
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
            # An existing immutable bundle remains authoritative; never overwrite
            # numerically different CPU/GPU features under an identical key.
        return {'path': str(path), 'samples': self.count,
                'role': role, 'identity_sha256': _identity(self.descriptor(role, identity))}


class FVDPanel:
    """Collect one prediction per ordered window and reuse complete references.

``reference_identity`` must bind ``source_identity``, ``rgb_preprocess`` and
    ``vae_identity`` (reuse existing provenance; no new VAE hash is required).
    ``prediction_identity`` additionally identifies the checkpoint,
stage, generation seed and steps. Neither identity should include a device or
output path, allowing identical references to be reused across model runs.
"""

    def __init__(self, metric, *, manifest, manifest_sha256, cache_root,
                 reference_identity, prediction_identity, expected_windows=140):
        required = {'source_identity', 'rgb_preprocess', 'vae_identity'}
        if (not required <= reference_identity.keys()
                or any(not reference_identity[k] for k in required)
                or not prediction_identity):
            raise ValueError('Reference source/RGB/VAE and prediction provenance are required')
        if reference_identity['source_identity'] != manifest.get('source_identity'):
            raise ValueError('Reference source identity differs from the window manifest')
        self.metric = metric
        self.cache = FVDFeatureCache(cache_root, manifest=manifest, manifest_sha256=manifest_sha256,
                                     protocol=metric.protocol, expected_windows=expected_windows)
        source = {k: v for k, v in reference_identity.items() if k != 'vae_identity'}
        self.identities = {'real': source, 'hold_current_rgb': source,
                           'gt_vae_roundtrip': reference_identity,
                           'prediction': dict(reference=reference_identity, generation=prediction_identity)}
        self.features = {role: self.cache.load(role, identity)
                         for role, identity in self.identities.items() if role != 'prediction'}
        self.features['prediction'] = None
        self.pending = {role: [] for role, value in self.features.items() if value is None}
        self.next_index = 0
        self.finished = False
        self.episodes = len({w['episode_index'] for w in manifest['windows']})

    @property
    def needs_roundtrip(self):
        return self.features['gt_vae_roundtrip'] is None

    def update(self, index, *, prediction, real, roundtrip=None):
        if self.finished or index != self.next_index or index >= self.cache.count:
            raise ValueError('FVD windows must be added exactly once in manifest order')
        self.metric.validate_video(real, 'real')
        self.metric.validate_video(prediction, 'prediction')
        if len(real) != 1 or len(prediction) != 1:
            raise ValueError('FVDPanel.update expects one manifest window per call')
        if self.needs_roundtrip and roundtrip is None:
            raise ValueError('Uncached GT VAE roundtrip features require the roundtrip video')
        if roundtrip is not None:
            self.metric.validate_video(roundtrip, 'roundtrip')
            if len(roundtrip) != 1:
                raise ValueError('Roundtrip must contain one window')
        current = real[:, :, 0]
        videos = {'prediction': prediction, 'real': real,
                  'hold_current_rgb': current.unsqueeze(2).expand_as(real), 'gt_vae_roundtrip': roundtrip}
        # Commit this row only after all requested feature extractions succeed.
        row = {role: self.metric.extract(videos[role], initial_frame=current) for role in self.pending}
        for role, values in row.items():
            self.pending[role].append(values)
        self.next_index += 1

    def finish(self):
        if self.finished or self.next_index != self.cache.count:
            raise ValueError('Only a complete, previously unpublished FVD panel can finish')
        for role, rows in self.pending.items():
            self.features[role] = {name: np.concatenate([r[name] for r in rows]) for name in VIEWS}
        artifacts = {role: self.cache.save(role, self.identities[role], values)
                     for role, values in self.features.items()}
        # Read published bundles so concurrent writers and the numerical result
        # always refer to exactly the same retained immutable feature bytes.
        published = {role: self.cache.load(role, self.identities[role]) for role in self.features}
        scores = {}
        for role in ('prediction', 'hold_current_rgb', 'gt_vae_roundtrip'):
            views = {name: frechet_distance(published['real'][name], published[role][name]) for name in VIEWS}
            scores[role] = {'per_view': views,
                            'camera_macro': float(np.mean([views[k] for k in VIEWS[:3]]))}
        self.finished = True
        return {'schema': 'uniwave-fvd-panel-v1', 'status': 'COMPLETE', 'scores': scores,
                'num_windows': self.cache.count, 'num_episodes': self.episodes,
                'feature_dimension': FEATURE_DIM,
                'sample_covariance_rank_upper_bound': min(self.cache.count - 1, FEATURE_DIM),
                'aggregation': 'One distribution per view; equal mean of three camera FVDs; packed separate',
                'sample_caveat': 'Finite-sample FVD is biased; windows within episodes are correlated. Compare only identical manifests and N. No confidence interval or per-window FVD is claimed.',
                'codec_reference_caveat': 'GT VAE roundtrip is a distortion reference, not a mathematical lower bound',
                'protocol': self.metric.protocol, 'artifacts': artifacts}


def make_fvd_panel(model, manifest, manifest_sha256, prediction_identity,
                   weights_path, *, cache_root, expected_windows=140, metric=None, source_fps=None):
    """Share reference identities between ACWM and joint policy evaluation."""
    if manifest.get('dataset_adapter')=='robotwin_lerobot_v21_raw_v1' or manifest.get('schema')=='uniwave-public-fixed-benchmark-windows-v1':
        return RoboTwinCohortFVDPanel(model,manifest,manifest_sha256,prediction_identity,weights_path,cache_root=cache_root,metric=metric,source_fps=source_fps)
    vae = Path(model.model_paths['vae']).resolve(strict=True)
    stat = vae.stat()
    reference = {
        'source_identity': manifest['source_identity'],
        'rgb_preprocess': {
            'implementation': 'RoboDojoActionImageDataset.compose_rgb_frames-v1',
            'layout': 'head256x320,left_wrist128x160,right_wrist128x160',
            'source_ticks': list(range(0, 33, 4)),
            'normalization': 'RGB float [-1,1]',
        },
        'vae_identity': {'path': str(vae), 'size_bytes': stat.st_size,
                         'mtime_ns': stat.st_mtime_ns},
    }
    return FVDPanel(metric if metric is not None else I3DFVD(weights_path, device=model.device, source_fps=source_fps), manifest=manifest,
                    manifest_sha256=manifest_sha256,
                    cache_root=cache_root,
                    reference_identity=reference, prediction_identity=prediction_identity,
                    expected_windows=expected_windows)


class RoboTwinCohortFVDPanel:
    """Collect independently for each explicitly declared source cohort."""
    def __init__(self,model,manifest,manifest_sha256,prediction_identity,weights_path,*,cache_root,metric=None,source_fps=None):
        from uniwave.data.robodojo.dataset import digest_json
        metric=metric if metric is not None else I3DFVD(weights_path,device=model.device,source_fps=source_fps)
        vae=Path(model.model_paths['vae']).resolve(strict=True);stat=vae.stat()
        reference={'source_identity':manifest['source_identity'],
            'rgb_preprocess':{'implementation':'raw_identity_compose-v1',
                'camera_names':['head','left_wrist','right_wrist'],
                'layout':'head256x320,left_wrist128x160,right_wrist128x160',
                'source_ticks':list(range(0,33,4)),'normalization':'RGB float [-1,1]'},
            'vae_identity':{'path':str(vae),'size_bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,
                'device':str(model.device),'hardware':torch.cuda.get_device_name(model.device) if torch.device(model.device).type=='cuda' else 'cpu',
                'encode_decode_batch_size':1}}
        self.panels={};self.order={};self.next_index=0
        for cohort in manifest['cohort_windows']:
            members=[(i,w) for i,w in enumerate(manifest['windows']) if w['cohort']==cohort]
            count=len(members)
            if not count and not manifest['cohort_windows'].get(cohort,0):continue
            if count!=manifest['cohort_windows'][cohort] or count<140:
                raise ValueError('FVD requires the complete declared cohort with at least140 windows')
            subset={**manifest,'windows':[w for _,w in members],'num_windows':count,'cohort':cohort,
                'cohort_windows':{cohort:count},'parent_manifest_sha256':manifest_sha256}
            self.panels[cohort]=FVDPanel(metric,manifest=subset,manifest_sha256=digest_json(subset),
                cache_root=cache_root,reference_identity=reference,
                prediction_identity={**prediction_identity,'cohort':cohort},expected_windows=count)
            self.order.update({original:(cohort,local) for local,(original,_) in enumerate(members)})

    @property
    def needs_roundtrip(self):return any(panel.needs_roundtrip for panel in self.panels.values())

    def update(self,index,**kwargs):
        if index!=self.next_index:raise ValueError('Cohort FVD requires original global manifest order')
        cohort,local=self.order[index];self.panels[cohort].update(local,**kwargs);self.next_index+=1

    def finish(self):
        if self.next_index!=len(self.order):raise ValueError('Cohort FVD cannot publish an incomplete declared panel')
        return {'status':'COMPLETE','num_windows':len(self.order),'cohorts':{k:v.finish() for k,v in self.panels.items()},
                'aggregation':'Independent declared source-cohort distributions; no pooled substitute'}
