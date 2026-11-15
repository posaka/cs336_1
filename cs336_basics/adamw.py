import torch
import math


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: torch.nn.Parameter,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
    ):
        defaults = {
            "alpha": lr,
            "beta1": betas[0],
            "beta2": betas[1],
            "eps": eps,
            "lambda_": weight_decay,
        }
        super().__init__(params, defaults)

    def step(self):
        for group in self.param_groups:
            alpha = group["alpha"]
            beta1 = group["beta1"]
            beta2 = group["beta2"]
            eps = group["eps"]
            lambda_ = group["lambda_"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                t = state.get("t", 1)
                alpha_t = alpha * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)
                # p.data = p.data - alpha * lambda_ * p.data
                with torch.no_grad():
                    p *= (1 - alpha * lambda_ )
                grad = p.grad
                m = beta1 * state.get("m", 0) + (1 - beta1) * grad
                v = beta2 * state.get("v", 0) + (1 - beta2) * (grad ** 2)
                with torch.no_grad():
                    p -= alpha_t * m / (torch.sqrt(v) + eps)
                state["t"] = t + 1
                state["m"] = m
                state["v"] = v

    
                


