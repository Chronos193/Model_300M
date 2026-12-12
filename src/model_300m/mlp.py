import torch
import torch.nn as nn
import torch.nn.functional as F
from .norm import ZeroCenteredRMSNorm

# BTD -> BTD
class SwiGLU(nn.Module):
    def __init__(self, d_model:int, ff_frac:float, enable_pre_norm:bool = True):
        super().__init__()
        self.enable_pre_norm = enable_pre_norm
        d_ff = (int(ff_frac*d_model)//64)*64 

        self.norm = ZeroCenteredRMSNorm(normalized_shape=d_model)
        
        self.W_up = nn.Linear(d_model, d_ff, bias=False)
        self.W_down = nn.Linear(d_ff, d_model, bias=False)
        self.W_gate = nn.Linear(d_model, d_ff, bias=False)

        self.swish = nn.SiLU()

    def forward(self, x):
        if self.enable_pre_norm:
            h = self.norm(x)
        else:
            h = x
        up = self.W_up(h)
        gate = self.swish(self.W_gate(h))
        temp = up * gate
        out = self.W_down(temp)

        return out

class ReLU_SQ(nn.Module):
    def __init__(self, d_model:int, ff_frac:float, enable_pre_norm:bool = True):
        super().__init__()
        self.enable_pre_norm = enable_pre_norm
        d_ff = (int(ff_frac*d_model)//64)*64 

        self.norm = ZeroCenteredRMSNorm(normalized_shape=d_model)
        
        self.W_up = nn.Linear(d_model, d_ff, bias=False)
        self.W_down = nn.Linear(d_ff, d_model, bias=False)

        self.relu = nn.ReLU()

    def forward(self, x):
        if self.enable_pre_norm:
            h = self.norm(x)
        else:
            h = x
        up = self.W_up(h)
        up_clamp = self.relu(up)
        temp = up_clamp*up_clamp
        out = self.W_down(temp)

        return out







