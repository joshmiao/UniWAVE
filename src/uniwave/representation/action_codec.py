"""Camera-free RGB glyphs for absolute dual-arm EEF actions.

The action layout is [L xyz,wxyz,gripper, R xyz,wxyz,gripper]. Each
command has two rows (arms), three columns (XY, XZ, YZ). RGB Gaussian
centres are p, p + length * R[:,0], p + length * R[:,1]. A continuous
blue background carries gripper opening. Three non-collinear 3-D points
recover the complete rotation even when the gripper is closed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import torch
from torch import Tensor
import torch.nn.functional as F


def quaternion_to_matrix(q: Tensor) -> Tensor:
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(*q.shape[:-1],3,3)


def matrix_to_quaternion(m: Tensor) -> Tensor:
    """Numerically stable wxyz conversion, with gradients off branch boundaries."""
    m00,m01,m02,m10,m11,m12,m20,m21,m22 = m.flatten(-2).unbind(-1)
    a = torch.stack((1+m00+m11+m22, 1+m00-m11-m22,
                     1-m00+m11-m22, 1-m00-m11+m22), -1).clamp_min(1e-8).sqrt()
    candidates = torch.stack((torch.stack((a[...,0]**2,m21-m12,m02-m20,m10-m01),-1),
                              torch.stack((m21-m12,a[...,1]**2,m10+m01,m02+m20),-1),
                              torch.stack((m02-m20,m10+m01,a[...,2]**2,m12+m21),-1),
                              torch.stack((m10-m01,m20+m02,m21+m12,a[...,3]**2),-1)), -2)
    candidates = candidates / (2*a[...,None].clamp_min(0.1))
    idx = a.argmax(-1)[...,None,None].expand(*a.shape[:-1],1,4)
    q = F.normalize(candidates.gather(-2,idx).squeeze(-2),dim=-1)
    return torch.where(q[...,:1] < 0, -q, q)


@dataclass(frozen=True)
class ActionImageConfig:
    height: int = 384
    width: int = 320
    pack_size: int = 4
    marker_length: float = 0.14
    sigma_pixels: float = 3.0
    gripper_background: float = 0.25
    # Bounds include marker reach beyond observed world-space EEF positions.
    bounds_min: tuple = ((-0.75,-0.63,0.60),(-0.35,-0.63,0.60))
    bounds_max: tuple = ((0.35,0.31,1.53),(0.77,0.31,1.53))


class ActionImageCodec:
    projections = ((0,1),(0,2),(1,2))

    def __init__(self, config: ActionImageConfig | None = None, **kwargs):
        self.config = config or ActionImageConfig(**kwargs)
        c = self.config
        if c.pack_size not in (1,4) or c.height % (2*c.pack_size):
            raise ValueError("pack_size must be 1 or 4; height must divide by twice pack_size")
        if c.marker_length <= 0 or c.sigma_pixels <= 0 or not 0<c.gripper_background<1:
            raise ValueError("marker length/sigma must be positive and background between 0 and 1")
        if any(b<=a for lo,hi in zip(c.bounds_min,c.bounds_max) for a,b in zip(lo,hi)):
            raise ValueError("world bounds must be strictly increasing")
        self.pack_size, self.height, self.width = c.pack_size,c.height,c.width
        self.tile_height, self.tile_width = c.height//(2*c.pack_size), c.width//3

    def metadata(self):
        return {"version":1,"layout":"xyz,wxyz,g; left,right", **asdict(self.config)}

    def _bounds(self, like):
        return (like.new_tensor(self.config.bounds_min),like.new_tensor(self.config.bounds_max))

    def points_from_actions(self, actions: Tensor) -> Tensor:
        arms = actions.reshape(*actions.shape[:-1],2,8)
        r = quaternion_to_matrix(arms[...,3:7])
        p = arms[...,:3]
        return torch.stack((p,p+self.config.marker_length*r[...,0],p+self.config.marker_length*r[...,1]),-2)

    def project(self, actions: Tensor) -> Tensor:
        """Return pixel centres [..., pack, arm, projection, colour, xy]."""
        points = self.points_from_actions(actions)
        lo,hi = self._bounds(points)
        n = (points-lo[:,None,:])/(hi-lo)[:,None,:]
        size = points.new_tensor((self.tile_width-1,self.tile_height-1))
        return torch.stack([n[...,list(v)]*size for v in self.projections],-3)

    def render(self, actions: Tensor, *, normalized: bool = False, validate: bool = True) -> Tensor:
        """Render [..., pack_size, 16] into [..., 3, H, W]."""
        actions = torch.as_tensor(actions).float()
        if actions.shape[-2:] != (self.pack_size,16):
            raise ValueError(f"expected [...,{self.pack_size},16], got {tuple(actions.shape)}")
        centres = self.project(actions)
        if validate:
            grip = actions.reshape(*actions.shape[:-1],2,8)[...,7]
            lim = centres.new_tensor((self.tile_width-1,self.tile_height-1))
            if not bool(torch.isfinite(actions).all()) or bool((centres < 0).any() | (centres > lim).any()):
                raise ValueError("action or marker outside declared world bounds; do not clip silently")
            if bool((grip < -1e-4).any() | (grip > 1.0001).any()):
                raise ValueError("gripper must be normalized to [0,1]")
            if bool((actions.reshape(*actions.shape[:-1],2,8)[...,3:7].norm(dim=-1)<1e-6).any()):
                raise ValueError("zero quaternion does not define an EEF orientation")
        yy,xx = torch.meshgrid(torch.arange(self.tile_height,device=actions.device),
                               torch.arange(self.tile_width,device=actions.device),indexing="ij")
        grid = torch.stack((xx,yy),-1).float()
        d2 = (centres[...,None,None,:]-grid).square().sum(-1)
        patches = torch.exp(-0.5*d2/self.config.sigma_pixels**2)
        g = actions.reshape(*actions.shape[:-1],2,8)[...,7]
        bg = self.config.gripper_background*g[...,None,None,None]
        blue = patches[...,2,:,:]
        patches = torch.stack((patches[...,0,:,:], patches[...,1,:,:],bg+(1-bg)*blue),-3)
        image = self.join_patches(patches)
        return image*2-1 if normalized else image

    def split_patches(self, images: Tensor) -> Tensor:
        """[...,3,H,W] -> [...,pack,arm,projection,3,h,w]."""
        leading = images.shape[:-3]
        x = images[...,:,:,:self.tile_width*3]
        x = x.reshape(*leading,3,self.pack_size,2,self.tile_height,3,self.tile_width)
        n=len(leading)
        return x.permute(*range(n),n+1,n+2,n+4,n,n+3,n+5)

    def join_patches(self, patches: Tensor) -> Tensor:
        leading = patches.shape[:-6]
        n=len(leading)
        x = patches.permute(*range(n),n+3,n,n+1,n+4,n+2,n+5)
        x = x.reshape(*leading,3,self.height,self.tile_width*3)
        return F.pad(x,(0,self.width-self.tile_width*3))

    def points_from_centres(self, centres: Tensor) -> Tensor:
        """Average the two fixed-projection observations per 3-D coordinate."""
        lo,hi = self._bounds(centres)
        n=centres/centres.new_tensor((self.tile_width-1,self.tile_height-1))
        # Average both measurements of each world coordinate.
        xyz=torch.stack(((n[...,0,:,0]+n[...,1,:,0])/2,
                         (n[...,0,:,1]+n[...,2,:,0])/2,
                         (n[...,1,:,1]+n[...,2,:,1])/2),-1)
        return xyz*(hi-lo)[:,None,:]+lo[:,None,:]

    def actions_from_centres(self, centres: Tensor, gripper: Tensor) -> Tensor:
        """Differentiable fixed orthographic reconstruction; no camera metadata."""
        p=self.points_from_centres(centres)
        origin=p[...,0,:]
        x=F.normalize(p[...,1,:]-origin,dim=-1,eps=1e-8)
        y0=p[...,2,:]-origin
        y=F.normalize(y0-(x*y0).sum(-1,keepdim=True)*x,dim=-1,eps=1e-8)
        z=torch.linalg.cross(x,y,dim=-1)
        q=matrix_to_quaternion(torch.stack((x,y,z),-1))
        g=gripper.mean(-1).clamp(0,1)
        a=torch.cat((origin,q,g[...,None]),-1)
        return a.flatten(-2)

    def decode(self, images: Tensor, *, normalized: bool = False, return_diagnostics: bool = False) -> Tensor:
        """Rule decoder returning [...,pack_size,16]."""
        x=images.float()
        if normalized: x=(x+1)/2
        patches=self.split_patches(x)
        baseline=patches[...,2,:,:].flatten(-2).quantile(.2,dim=-1)
        grip=baseline/self.config.gripper_background
        bg=torch.stack((torch.zeros_like(baseline),torch.zeros_like(baseline),baseline),-1)
        signal=(patches-bg[...,None,None]).clamp_min(0)
        threshold=signal.flatten(-2).amax(-1)*.2
        weight=torch.where(signal >= threshold[...,None,None], signal, 0)
        yy,xx=torch.meshgrid(torch.arange(self.tile_height,device=x.device),torch.arange(self.tile_width,device=x.device),indexing="ij")
        denom=weight.sum((-2,-1)).clamp_min(1e-8)
        centres=torch.stack(((weight*xx).sum((-2,-1))/denom,(weight*yy).sum((-2,-1))/denom),-1)
        actions=self.actions_from_centres(centres,grip)
        valid=((signal.flatten(-2).amax(-1)>1e-4).all((-1,-2))
               & torch.isfinite(patches).all((-1,-2,-3,-4)))
        # A blank/monochrome glyph must not become a plausible executable pose.
        points=self.points_from_centres(centres)
        vectors=points[...,1:,:]-points[...,:1,:]
        lengths=vectors.norm(dim=-1)
        sine=torch.linalg.cross(F.normalize(vectors[...,0,:],dim=-1),F.normalize(vectors[...,1,:],dim=-1),dim=-1).norm(dim=-1)
        valid=valid & (lengths>1e-5).all(-1) & (sine>1e-3)
        if return_diagnostics:
            return actions,{"valid_arm":valid,"gripper_unclipped":grip.mean(-1)}
        if not bool(valid.all()):
            raise ValueError("invalid action glyph: absent/nonfinite/degenerate markers")
        return actions

    def encode_video(self, state: Tensor, actions: Tensor) -> Tensor:
        """[B,16], [B,T,16] -> [B,3,1+T/pack,H,W] in [-1,1]."""
        if actions.shape[1] % self.pack_size:
            raise ValueError("command count must divide exactly by pack_size")
        if state.shape != (actions.shape[0],16):
            raise ValueError("state must be [B,16]")
        initial=state[:,None,None,:].expand(-1,1,self.pack_size,-1)
        frames=torch.cat((initial,actions.reshape(actions.shape[0],-1,self.pack_size,16)),1)
        return self.render(frames,normalized=True).movedim(2,1)

    def decode_video(self, video: Tensor) -> Tensor:
        """[B,3,T,H,W] in [-1,1] -> [B,(T-1)*pack_size,16]."""
        decoded=self.decode(video.movedim(1,2),normalized=True)
        return decoded[:,1:].flatten(1,2)


def action_metrics(pred: Tensor, target: Tensor) -> dict:
    p=pred.float().reshape(-1,2,8); t=target.float().reshape(-1,2,8)
    pos=(p[...,:3]-t[...,:3]).norm(dim=-1)*1000
    dot=(F.normalize(p[...,3:7],dim=-1)*F.normalize(t[...,3:7],dim=-1)).sum(-1).abs().clamp(0,1)
    rot=2*torch.acos(dot)*180/torch.pi
    grip=(p[...,7]-t[...,7]).abs()
    result={}
    for name,value in (("translation_mm",pos),("rotation_deg",rot),("gripper_abs",grip)):
        result[name]={"mean":float(value.mean()),"median":float(value.median()),"p95":float(value.quantile(.95)),"max":float(value.max())}
    invalid=~torch.isfinite(pos)|~torch.isfinite(rot)|~torch.isfinite(grip)
    failed=(pos>10)|(rot>10)|(grip>.1)|invalid
    result["failure_rate_pos10mm_rot10deg_grip0.1"]=float(failed.float().mean())
    result["command_failure_rate_pos10mm_rot10deg_grip0.1"]=float(failed.any(-1).float().mean())
    result["num_commands"]=len(p);result["num_arm_poses"]=pos.numel();result["invalid_arm_count"]=int(invalid.sum())
    result["gripper_binary_accuracy"]=float(((p[...,7]>.5)==(t[...,7]>.5)).float().mean())
    result["per_arm"]={name:{key:{"mean":float(value[:,i].mean()),"p95":float(value[:,i].quantile(.95))} for key,value in (("translation_mm",pos),("rotation_deg",rot),("gripper_abs",grip))} for i,name in enumerate(("left","right"))}
    return result
