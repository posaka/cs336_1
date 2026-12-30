import torch
from einops import rearrange

from cs336_basics.linear import Linear
from cs336_basics.rope import RoPE
from cs336_basics.function import scaled_dot_product_attention


class SelfAttention(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        use_rope: bool = True,
        max_seq_len : int | None = None,
        theta: float | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.use_rope = use_rope

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        self.num_heads = num_heads
        self.d_k = d_model / num_heads
        self.d_v = d_model / num_heads
        if use_rope:
            self.rope = RoPE(theta=theta, d_k=int(d_model / num_heads), max_seq_len=max_seq_len, device=device)
    

    def forward(self, in_features: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        # shape of in_features (..., sequence_length, d_model)
        Q = self.q_proj(in_features)
        K = self.k_proj(in_features)
        V = self.v_proj(in_features)
        Q = rearrange(Q, " ... seq_len (h d_k) -> ... h seq_len d_k", h = self.num_heads)
        K = rearrange(K, " ... seq_len (h d_k) -> ... h seq_len d_k", h = self.num_heads)
        V = rearrange(V, " ... seq_len (h d_v) -> ... h seq_len d_v", h = self.num_heads)
        if self.use_rope:
            if token_positions == None:
                token_positions = torch.arange(
                    in_features.size(-2),
                    device=in_features.device
                )
            Q = self.rope(Q, token_positions.unsqueeze(-2))
            K = self.rope(K, token_positions.unsqueeze(-2))

        seq_len = in_features.size(-2)
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=in_features.device))
        result = scaled_dot_product_attention(Q, K, V, mask=mask)
        result = rearrange(result, "... h seq_len d_v -> ... seq_len (h d_v)")
        result = self.output_proj(result)
        return result
