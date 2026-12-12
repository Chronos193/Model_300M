import torch
import torch.nn as nn
import torch.nn.functional as F

class ZeroCenteredRMSNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-6):
        super().__init__()
        self.rms_norm = nn.RMSNorm(normalized_shape, eps=eps, elementwise_affine=False)
        self.weight = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prev_dtype = x.dtype
        return (self.rms_norm(x.to(torch.float32)) * (1.0 + self.weight.to(torch.float32))).to(prev_dtype)

class L2Norm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prev_dtype = x.dtype
        return F.normalize(x.to(torch.float32), 2, dim=self.dim, eps=self.eps).to(prev_dtype)