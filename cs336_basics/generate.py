import torch

from cs336_basics.transformer import TransformerLM

@torch.inference_mode()
def generate(
    model: TransformerLM,
    prompt: list[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    eos_token_id: int = 256,
    device: torch.device = None,
) -> list[int]:
    prefix = prompt.copy()
    new_tokens = []
    while len(new_tokens) < max_new_tokens and len(prefix) < model.context_length:
        # forward propagation
        logits = model(torch.tensor(prefix, device=device))[-1, :]
        # temperature scaling
        if temperature < 0:
            raise ValueError
        elif temperature == 0:
            sample = torch.argmax(logits)
        else:
            scaled_logits = logits / temperature
            # get probability distribution
            probs = torch.softmax(scaled_logits, dim=0)
            # top-p sampling
            sorted_probs, indices = probs.sort(descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            idx = torch.searchsorted(cumulative, top_p)
            sorted_probs = sorted_probs[0 : idx + 1]
            sample = indices[torch.multinomial(sorted_probs, num_samples=1)]
        token_id = sample.item()

        new_tokens.append(token_id)
        prefix.append(token_id)

        if token_id == eos_token_id:
            break
    return new_tokens
