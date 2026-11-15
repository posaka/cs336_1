import torch
from einops import einsum, rearrange

class RoPE(torch.nn.Module):
    
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None
    ):
        super().__init__()
        w = torch.tensor([pow(theta, -(2 * k - 2) / d_k) for k in range(1, d_k // 2 + 1)], device=device)
        i = torch.arange(0, max_seq_len, device=device)
        angles = einsum(i, w, "sequence, npair -> sequence npair")
        sin_value = torch.sin(angles)
        cos_value = torch.cos(angles)
        self.register_buffer("sin_value", sin_value, persistent=False)
        self.register_buffer("cos_value", cos_value, persistent=False)
        


    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """ Process an input tensor of shape (..., seq_len, d_k) and return a tensor of the same shape."""
        x = rearrange(x, "... seq_len (npair pair) -> ... seq_len npair pair", pair=2)
        sin_value_local = self.sin_value[token_positions]
        cos_value_local = self.cos_value[token_positions]
        r = torch.stack([cos_value_local, - sin_value_local, sin_value_local, cos_value_local], dim=-1)
        r = r.unflatten(-1, (2, 2))
        output = einsum(x, r, "... seq_len npair d_in, ... seq_len npair d_out d_in -> ... seq_len npair d_out")
        output = rearrange(output, "... seq_len npair d_out -> ... seq_len (npair d_out)")
        return output
