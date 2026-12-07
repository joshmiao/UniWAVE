"""Optional fused FP32 RMSNorm; dynamic shapes only in eval with gradients disabled.

CUDA BF16 reduction gradients differ between dynamic and static kernels, so
gradient-enabled training retains the original static compilation.
"""
import torch
from types import MethodType

def _rmsnorm(x, weight, eps):
    dtype = x.dtype
    value = x.float()
    return (value * torch.rsqrt(value.pow(2).mean(dim=-1, keepdim=True) + eps)).to(dtype) * weight

_compiled_rmsnorm = torch.compile(_rmsnorm, fullgraph=True, dynamic=False)
_compiled_rmsnorm_inference = torch.compile(_rmsnorm, fullgraph=True, dynamic=True)

def _forward_current_parameter(self, x):
    function = _compiled_rmsnorm if self.training or torch.is_grad_enabled() else _compiled_rmsnorm_inference
    return function(x, self.weight, self.eps)

def configure_compiled_rmsnorm(dit):
    # Parameters/modules/state_dict identities stay unchanged.
    for block in dit.blocks:
        for norm in (block.self_attn.norm_q, block.self_attn.norm_k):
            norm.forward = MethodType(_forward_current_parameter, norm)
