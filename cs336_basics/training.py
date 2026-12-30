import numpy.typing as npt
import torch
import random
import os
from typing import BinaryIO, IO

def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    seqeunce_list = []
    next_tokens_list = []
    for _ in range(batch_size):
        start_index = random.randint(0, len(dataset) - context_length - 1)
        seqeunce = torch.tensor(dataset[start_index : start_index + context_length], dtype=torch.long, device=device)
        next_tokens = torch.tensor(dataset[start_index + 1 : start_index + context_length + 1], dtype=torch.long, device=device)
        seqeunce_list.append(seqeunce)
        next_tokens_list.append(next_tokens)
    seqeunce = torch.stack(seqeunce_list, dim=0)
    next_tokens = torch.stack(next_tokens_list, dim=0)
    return (seqeunce, next_tokens)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    
    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "iteration": iteration,
    }
    torch.save(checkpoint, out)

def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    chekcpoint = torch.load(src)
    model.load_state_dict(chekcpoint["model_state"])
    optimizer.load_state_dict(chekcpoint["optimizer_state"])
    return chekcpoint["iteration"]