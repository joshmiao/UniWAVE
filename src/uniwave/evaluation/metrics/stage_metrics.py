"""Per-image RGB metrics for stage evaluation, using explicit offline weights.

Inputs are RGB floating-point tensors in [-1, 1]. Camera splitting accepts
[N, 3, 384, 320], where N may be the eight future frames of one window.
Metric outputs retain one value per image; aggregation belongs to the caller.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
from pathlib import Path
import threading
from unittest.mock import patch
from urllib.parse import urlparse

import torch


_CONSTRUCTION_LOCK = threading.Lock()
_LPIPS_VERSION = '0.1'
_LPIPS_SOURCE = 'https://github.com/richzhang/PerceptualSimilarity'
_SSIM_SOURCE = 'https://github.com/VainF/pytorch-msssim/blob/master/pytorch_msssim/ssim.py'


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def split_camera_views(video: torch.Tensor) -> dict[str, torch.Tensor]:
    """Crop [N,3,384,320] into head and wrist views, without resizing/copying.

    Returns ``head`` [N,3,256,320], ``left_wrist`` [N,3,128,160], and
    ``right_wrist`` [N,3,128,160]. N is an image/frame batch, not channels.
    This function only checks the layout; RGBMetrics validates pixel values.
    """
    if not isinstance(video, torch.Tensor):
        raise TypeError('video must be a torch.Tensor')
    if video.ndim != 4 or tuple(video.shape[1:]) != (3, 384, 320) or video.shape[0] < 1:
        raise ValueError('video must have nonempty shape [N,3,384,320]')
    return {
        'head': video[:, :, :256, :],
        'left_wrist': video[:, :, 256:384, :160],
        'right_wrist': video[:, :, 256:384, 160:320],
    }


class RGBMetrics:
    """Standard PSNR, SSIM and calibrated LPIPS-AlexNet, evaluated in FP32.

    ``alexnet_weights`` must be an existing torchvision checkpoint named
    alexnet-owt-7be5be79.pth in a ``checkpoints`` directory. The caller supplies
    installed official ``lpips`` and ``pytorch_msssim`` packages. Construction
    blocks torchvision downloads and temporarily selects only this local hub
    cache. No model or metric weights are trained.

    ``evaluate`` accepts equally shaped [N,3,H,W] floating tensors in [-1,1],
    with H,W >= 63. It returns FP32 [N] tensors on ``device``. Exact equality
    gives infinite PSNR; callers must handle that value when encoding JSON.
    """

    def __init__(self, alexnet_weights: str | Path, device: str | torch.device = 'cpu', *, allowed_weights_root: str | Path | None = None):
        weights_path = Path(alexnet_weights).expanduser().resolve()
        if not weights_path.is_file():
            raise FileNotFoundError(f'Local AlexNet weights are required: {weights_path}')
        weights_root = weights_path.parent if allowed_weights_root is None else Path(allowed_weights_root).expanduser().resolve()
        if weights_root not in weights_path.parents:
            raise ValueError(f'AlexNet weights must be under explicit data directory {weights_root}')
        if weights_path.parent.name != 'checkpoints':
            raise ValueError('AlexNet weights must be in an explicit torch hub checkpoints directory')

        # Import optional dependencies only after checking the explicit local file.
        import lpips
        import pytorch_msssim
        import torchvision

        weights_enum = torchvision.models.AlexNet_Weights.IMAGENET1K_V1
        source_url = weights_enum.url
        expected_name = Path(urlparse(source_url).path).name
        if weights_path.name != expected_name:
            raise ValueError(f'Expected official AlexNet filename {expected_name}, got {weights_path.name}')
        backbone_sha = _sha256(weights_path)
        expected_prefix = expected_name.rsplit('-', 1)[1].split('.', 1)[0]
        if not backbone_sha.startswith(expected_prefix):
            raise ValueError(f'AlexNet checkpoint SHA256 does not match official prefix {expected_prefix}')

        calibration_path = Path(lpips.__file__).resolve().parent / 'weights' / f'v{_LPIPS_VERSION}' / 'alex.pth'
        if not calibration_path.is_file():
            raise FileNotFoundError(f'Official LPIPS-AlexNet calibration weights are required: {calibration_path}')
        calibration_sha = _sha256(calibration_path)
        self.device = torch.device(device)

        def reject_download(*args, **kwargs):
            raise RuntimeError('RGBMetrics is offline; automatic weight downloads are forbidden')

        # LPIPS uses torchvision's legacy pretrained=True constructor. Its local
        # filename is checked above; patching get_dir is scoped and does not
        # change TORCH_HOME or the process-wide persistent hub configuration.
        with _CONSTRUCTION_LOCK:
            with patch.object(torch.hub, 'get_dir', return_value=str(weights_path.parent.parent)):
                with patch.object(torch.hub, 'download_url_to_file', side_effect=reject_download):
                    self.lpips_model = lpips.LPIPS(
                        pretrained=True, net='alex', version=_LPIPS_VERSION,
                        lpips=True, spatial=False, pnet_rand=False, pnet_tune=False,
                        use_dropout=True, model_path=str(calibration_path),
                        eval_mode=True, verbose=False,
                    )
        self.lpips_model = self.lpips_model.to(device=self.device, dtype=torch.float32)
        self.lpips_model.eval().requires_grad_(False)
        self.ssim_model = pytorch_msssim.SSIM(
            data_range=1.0, size_average=False, win_size=11, win_sigma=1.5,
            channel=3, spatial_dims=2, K=(0.01, 0.03), nonnegative_ssim=False,
        ).to(device=self.device, dtype=torch.float32)
        self.ssim_model.eval().requires_grad_(False)

        lpips_source_path = Path(inspect.getfile(lpips.LPIPS)).resolve()
        ssim_source_path = Path(inspect.getfile(pytorch_msssim.SSIM)).resolve()
        self.provenance = {
            'schema': 'uniwave-stage-rgb-metrics-v1',
            'device': str(self.device),
            'package_versions': {
                'torch': torch.__version__, 'torchvision': torchvision.__version__,
                **{name: importlib.metadata.version(name) for name in
                   ('lpips', 'pytorch-msssim', 'numpy', 'scipy')},
            },
            'alexnet_weights': {
                'path': str(weights_path), 'sha256': backbone_sha,
                'source_url': source_url, 'weights_enum': 'AlexNet_Weights.IMAGENET1K_V1',
            },
            'lpips_calibration': {
                'path': str(calibration_path), 'sha256': calibration_sha,
                'source_url': f'{_LPIPS_SOURCE}/blob/master/lpips/weights/v{_LPIPS_VERSION}/alex.pth',
            },
            'implementation': {
                'module_path': str(Path(__file__).resolve()),
                'module_sha256': _sha256(Path(__file__).resolve()),
                'lpips_source_sha256': _sha256(lpips_source_path),
                'lpips_source_url': f'{_LPIPS_SOURCE}/blob/master/lpips/lpips.py',
                'ssim_source_sha256': _sha256(ssim_source_path),
                'ssim_source_url': _SSIM_SOURCE,
            },
            'settings': {
                'input': 'RGB [N,3,H,W] in [-1,1]; finite/range checked, no clamping or resizing',
                'dtype': 'float32; autocast disabled',
                'mse': 'mean squared error over RGB,H,W after (x+1)/2 mapping to [0,1]',
                'psnr_db': '-10*log10(per-image MSE); MSE=0 gives +inf',
                'ssim': {
                    'data_range': 1.0, 'win_size': 11, 'win_sigma': 1.5,
                    'K': [0.01, 0.03], 'population_covariance': True,
                    'padding': 'valid', 'nonnegative_ssim': False,
                    'size_average': False,
                },
                'lpips': {
                    'net': 'alex', 'version': _LPIPS_VERSION, 'lpips': True,
                    'pnet_rand': False, 'pnet_tune': False, 'spatial': False,
                    'normalize': False, 'training': False, 'requires_grad': False,
                },
                'aggregation': 'none; one value per input image for every metric',
                'network_downloads': 'blocked during model construction',
            },
        }

    @staticmethod
    def _validate_image(image: torch.Tensor, name: str) -> None:
        if not isinstance(image, torch.Tensor):
            raise TypeError(f'{name} must be a torch.Tensor')
        if not image.is_floating_point():
            raise TypeError(f'{name} must have a floating-point dtype')
        if image.ndim != 4 or image.shape[0] < 1 or image.shape[1] != 3:
            raise ValueError(f'{name} must have nonempty shape [N,3,H,W]')
        if min(image.shape[-2:]) < 63:
            raise ValueError(f'{name} height and width must be at least 63 for AlexNet')
        if not bool(torch.isfinite(image).all()):
            raise ValueError(f'{name} must contain only finite values')
        if bool((image < -1).any()) or bool((image > 1).any()):
            raise ValueError(f'{name} values must be in [-1,1]; metrics do not clamp inputs')

    @torch.inference_mode()
    def evaluate(self, pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return per-image ``mse``, ``psnr_db``, ``ssim`` and ``lpips`` tensors."""
        self._validate_image(pred, 'pred')
        self._validate_image(target, 'target')
        if pred.shape != target.shape:
            raise ValueError(f'Prediction and target shapes must match: {pred.shape} != {target.shape}')
        pred = pred.to(device=self.device, dtype=torch.float32)
        target = target.to(device=self.device, dtype=torch.float32)
        with torch.autocast(device_type=self.device.type, enabled=False):
            pred01, target01 = (pred + 1) / 2, (target + 1) / 2
            mse = (pred01 - target01).square().mean(dim=(1, 2, 3))
            psnr = -10 * torch.log10(mse)
            ssim = self.ssim_model(pred01, target01).reshape(-1)
            perceptual = self.lpips_model(pred, target, normalize=False).reshape(-1)
        return {'mse': mse, 'psnr_db': psnr, 'ssim': ssim, 'lpips': perceptual}
