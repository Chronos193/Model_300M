import math

import torch


def precompute_angles(
    max_T: int,
    orig_max_T: int,
    max_d_head: int,
    yarn_scale: float = 1.0,
    alpha: float = 1.0,
    beta: float = 32.0,
    base=16384,
):

    i = torch.arange(0, max_d_head // 2, dtype=torch.float32)
    power = -2 * i / max_d_head
    theta = torch.pow(base, power)

    if yarn_scale > 1:
        wavelength = 2 * torch.pi / theta
        r = orig_max_T / wavelength

        gamma = ((r - alpha) / (beta - alpha)).clamp(0.0, 1.0)
        theta = (1.0 - gamma) * (theta / yarn_scale) + gamma * theta

    m = torch.arange(0, max_T, dtype=torch.float32)

    angle_mat = torch.outer(m, theta)

    cos = torch.cos(angle_mat)
    sin = torch.sin(angle_mat)

    mscale = 1.0 if yarn_scale <= 1.0 else (0.1 * math.log(yarn_scale) + 1.0)

    return cos, sin, mscale


# input -> B, num_heads, T, head_dim
def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start_pos: int,
    end_pos: int,
    fraction=1.0,
) -> torch.Tensor:

    end_dim = int(x.shape[-1] * fraction)
    assert end_dim % 2 == 0, (
        "The dimension can't be grouped in 2 check fraction in RoPE."
    )
    cos = cos[start_pos:end_pos, 0 : end_dim // 2]
    sin = sin[start_pos:end_pos, 0 : end_dim // 2]
    x_clipped = x[..., 0:end_dim]
    final_even = x_clipped[..., ::2] * cos - x_clipped[..., 1::2] * sin
    final_odd = x_clipped[..., ::2] * sin + x_clipped[..., 1::2] * cos
    final_clipped = torch.stack((final_even, final_odd), dim=-1).flatten(
        start_dim=-2, end_dim=-1
    )
    final = torch.cat((final_clipped, x[..., end_dim:]), dim=-1)
    return final.to(x.dtype)


if __name__ == "__main__":
    input = torch.rand((4, 2, 1024, 64), dtype=torch.bfloat16)
    cos, sin = precompute_angles(1024, 64)  # type:ignore
    final = apply_rope(input, cos, sin, 0, 1024, 0.75)
    print(final.shape)

    print(final.norm(2), input.norm(2))
