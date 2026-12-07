"""Shared three-marker geometric validity, independent of pixel-signal gates."""
import torch
import torch.nn.functional as F


def geometry_validity(codec, centres, grip=None):
    """Return [...,command,arm] mask before pose orthogonalization.

    Centre dimensions end in [arm=2,view=3,marker=3,xy=2]. This does not
    impose an image-signal gate on latent models or invent a replacement pose.
    """
    if centres.shape[-4:] != (2, 3, 3, 2):
        raise ValueError("expected centres [...,2,3,3,2]")
    valid = torch.isfinite(centres).all((-1, -2, -3))
    points = codec.points_from_centres(centres)
    vectors = points[..., 1:, :]-points[..., :1, :]
    length = vectors.norm(dim=-1)
    sine = torch.linalg.cross(F.normalize(vectors[..., 0, :], dim=-1),
                              F.normalize(vectors[..., 1, :], dim=-1), dim=-1).norm(dim=-1)
    valid = valid & torch.isfinite(points).all((-1, -2)) & (length > 1e-5).all(-1) & (sine > 1e-3)
    if grip is not None:
        if grip.shape != centres.shape[:-2]:
            raise ValueError("expected gripper [...,arm=2,view=3]")
        valid = valid & torch.isfinite(grip).all(-1)
    return valid
