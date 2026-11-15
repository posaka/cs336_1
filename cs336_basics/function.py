from collections.abc import Iterable

import torch
from einops import einsum
import math


def softmax(in_features: torch.Tensor, dim: int) -> torch.Tensor:
    x = in_features - torch.amax(in_features, dim=dim, keepdim=True)
    return torch.exp(x) / torch.sum(torch.exp(x), dim=dim, keepdim=True)


def scaled_dot_product_attention(
    Q: torch.Tensor,  # shape (batch_size, ..., seq_len, d_k)
    K: torch.Tensor,  # shape (batch_size, ..., seq_len, d_k)
    V: torch.Tensor,  # shape (batch_size, ..., seq_len, d_v)
    mask: torch.Tensor | None = None,  # shape (q_len, k_len)
) -> torch.Tensor:  # shape (batch_size, ..., seq_len, d_v)
    d_k = Q.size(-1)
    attention_score = einsum(
        Q,
        K,
        "batch ... q_len d_k, batch ... k_len d_k -> batch ... q_len k_len",
    ) / (d_k ** 0.5)
    if attention_score is not None:
        attention_score = torch.where(mask, attention_score, float("-inf"))
    attention_weight = softmax(attention_score, dim=-1)
    return einsum(
        attention_weight,
        V,
        "batch ... q_len k_len, batch ... k_len d_v -> batch ... q_len d_v",
    )


def cross_entropy(
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Given a tensor of inputs and targets, compute the average cross-entropy
    loss across examples.

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] is the
            unnormalized logit of jth class for the ith example.
        targets (Int[Tensor, "batch_size"]): Tensor of shape (batch_size,) with the index of the correct class.
            Each value must be between 0 and `num_classes - 1`.

    Returns:
        Float[Tensor, ""]: The average cross-entropy loss across examples.
    """
    logits = inputs - torch.amax(inputs, dim=-1, keepdim=True)
    targets = targets.unsqueeze(-1)
    nll = - logits.gather(dim=-1, index=targets).squeeze(-1) + logits.exp().sum(-1).log()
    avg_nll = nll.mean()
    return avg_nll


def lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    if it < warmup_iters:
        return it / warmup_iters * max_learning_rate
    elif it <= cosine_cycle_iters:
        return min_learning_rate + 0.5 * (
            1
            + math.cos(
                (it - warmup_iters) / (cosine_cycle_iters - warmup_iters) * math.pi
            )
        ) * (max_learning_rate - min_learning_rate)
    else:
        return min_learning_rate



def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float):
    parameters = list(parameters)
    eps = 1e-6
    l2_norm = 0
    for p in parameters:
        if p.grad is not None:
            l2_norm += p.grad.square().sum()
    l2_norm = math.sqrt(l2_norm)
    if l2_norm >= max_l2_norm:
        factor = max_l2_norm / (l2_norm + eps)
        for p in parameters:
            if p.grad is not None:
                p.grad *= factor