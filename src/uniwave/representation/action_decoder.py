"""ResNet-18 spatial decoder on decoded RGB action images.

The shared patch network refines marker likelihoods before differentiable
orthographic reconstruction. Keeping a spatial head avoids discarding the
absolute marker location through global average pooling.
"""
from __future__ import annotations
import json
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from uniwave.representation.action_codec import ActionImageCodec, quaternion_to_matrix


class ActionImageDecoder(nn.Module):
    def __init__(self, codec: ActionImageCodec | None = None):
        super().__init__()
        from torchvision.models import resnet18
        self.codec=codec or ActionImageCodec()
        base=resnet18(weights=None)
        self.stem=nn.Sequential(base.conv1,base.bn1,base.relu,base.maxpool)
        self.layer1,self.layer2,self.layer3,self.layer4=base.layer1,base.layer2,base.layer3,base.layer4
        self.lateral=nn.Conv2d(64,32,1)
        self.deep=nn.Conv2d(512,32,1)
        self.head=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,getattr(self.codec,'marker_count',3),1))
        self.grip_head=nn.Linear(512,1)
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.grip_head.weight); nn.init.zeros_(self.grip_head.bias)

    def predict_patches(self, patches: Tensor) -> tuple[Tensor,Tensor]:
        """[N,3,h,w] [0,1] -> [N,3,2] pixel centres and [N] opening."""
        x=patches.float()
        h,w=x.shape[-2:]
        reference=getattr(self.codec,'marker_count',3)==2
        baseline=x[:,2].flatten(1).amax(-1) if reference else x[:,2].flatten(1).quantile(.2,dim=-1)
        bg=torch.stack((torch.zeros_like(baseline),torch.zeros_like(baseline),baseline),1)
        signal=(x-bg[:,:,None,None]).clamp_min(0)
        if reference: signal=signal[:,:2]
        threshold=signal.flatten(2).amax(-1)*.2
        signal=torch.where(signal>=threshold[:,:,None,None],signal,0).clamp_min(1e-7)
        net_x=x.to(dtype=next(self.parameters()).dtype)
        f1=self.layer1(self.stem(net_x))
        f4=self.layer4(self.layer3(self.layer2(f1)))
        f=self.lateral(f1)+F.interpolate(self.deep(f4),size=f1.shape[-2:],mode="bilinear",align_corners=False)
        residual=F.interpolate(self.head(F.relu(f)),size=(h,w),mode="bilinear",align_corners=False)
        weight=(signal.log()+residual.float()).flatten(2).softmax(-1).reshape(-1,getattr(self.codec,'marker_count',3),h,w)
        yy,xx=torch.meshgrid(torch.arange(h,device=x.device),torch.arange(w,device=x.device),indexing="ij")
        centres=torch.stack(((weight*xx).sum((-2,-1)),(weight*yy).sum((-2,-1))),-1)
        grip=(baseline if reference else baseline/self.codec.config.gripper_background)+.2*torch.tanh(self.grip_head(f4.mean((-2,-1))).squeeze(-1).float())
        return centres,grip

    def loss(self, pred: Tensor, target: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        if getattr(self.codec,'marker_count',3)==2:
            raise ValueError('two-point reference uses explicit marker/binary training loss, not full16D pose loss')
        return action_decoder_loss(pred,target,valid_mask)

    def forward(self, raw_images: Tensor, *, normalized: bool = True) -> Tensor:
        x=(raw_images+1)/2 if normalized else raw_images
        patches=self.codec.split_patches(x)
        leading=patches.shape[:-3]
        centres,gripper=self.predict_patches(patches.reshape(-1,*patches.shape[-3:]))
        centres=centres.reshape(*leading,getattr(self.codec,'marker_count',3),2)
        gripper=gripper.reshape(*leading)
        return self.codec.actions_from_centres(centres,gripper)

    def decode_video(self, video: Tensor, *, frame_batch_size: int = 8) -> Tensor:
        # Exclude conditioning frame from both prediction and auxiliary loss.
        frames=video[:,:,1:].movedim(1,2)
        b,t=frames.shape[:2]
        flat=frames.flatten(0,1)
        decoded=torch.cat([self(x) for x in flat.split(frame_batch_size)],0)
        return decoded.reshape(b,t*self.codec.pack_size,getattr(self.codec,'action_dimension',16))


def action_decoder_loss(pred: Tensor, target: Tensor, valid_mask: Tensor | None = None) -> Tensor:
    """Translation in metres, rotation matrices, and normalized gripper loss.

    valid_mask [B,T] is True for real execution commands. The initial state
    frame must already be removed. Frozen VAE parameters still permit this
    loss to backpropagate through decoded predicted clean latents.
    """
    p=pred.float().reshape(*pred.shape[:-1],2,8)
    t=target.float().reshape(*target.shape[:-1],2,8)
    pos=(p[...,:3]-t[...,:3]).square().mean((-1,-2))*100
    rot=(quaternion_to_matrix(p[...,3:7])-quaternion_to_matrix(t[...,3:7])).square().mean((-1,-2,-3))
    grip=(p[...,7]-t[...,7]).square().mean(-1)
    loss=pos+rot+grip
    if valid_mask is None: return loss.mean()
    mask=valid_mask.to(loss)
    return (loss*mask).sum()/mask.sum().clamp_min(1)


def decode_vae_differentiably(vae: nn.Module, latents: Tensor) -> Tensor:
    """Decode clean Wan latents without detaching or disabling autograd."""
    return vae.model.decode(latents,vae.scale).clamp(-1,1)


def load_action_decoder(checkpoint, device='cpu', codec: ActionImageCodec | None = None) -> ActionImageDecoder:
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    from uniwave.representation.action_codec_factory import make_action_codec
    stored=make_action_codec(payload['codec'],require_metadata=True)
    # JSON containers normalize tuple/list storage; value comparison also treats
    # equivalent integer/float configuration values (for example sigma 3/3.0)
    # alike without relaxing actual geometry differences.
    normalized = lambda metadata: json.loads(json.dumps(metadata))
    if normalized(payload['codec']) != normalized(stored.metadata()):
        raise ValueError('checkpoint geometry metadata does not match the supported codec')
    if codec is not None and normalized(codec.metadata()) != normalized(stored.metadata()):
        raise ValueError("CNN checkpoint action image geometry differs from active codec")
    decoder=ActionImageDecoder(codec or stored)
    decoder.load_state_dict(payload['model'],strict=True)
    return decoder.to(device).eval()
