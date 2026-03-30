import math
from typing import IO, BinaryIO, Callable, Iterable
from jaxtyping import Float, Int
from torch import Tensor, nn, optim
import torch
from torch.optim.optimizer import ParamsT
import numpy.typing as npt
import os
from einops import rearrange


def cross_entropy(
    inputs: Float[Tensor, "batch seq vocab"],
    targets: Int[Tensor, "batch seq"],
) -> Float[Tensor, ""]:
    # - log(softmax(o_i)[x_{i+1}])
    # - log(exp(o_i[x_{i+1}]) / sum(exp(o_i[a])))
    # - (o_i[x_{i+1}] - o_i[max]) + log(sum(exp(o_i[a] - o_i[max])))

    inputs = rearrange(inputs, "b s v -> (b s) v")
    targets = rearrange(targets, "b s -> (b s)")
    max_prob = torch.max(inputs, dim=1, keepdim=True).values
    prob_sum = torch.log(torch.sum(torch.exp(inputs - max_prob), dim=1))
    target_prob = inputs.gather(1, targets.unsqueeze(1))
    return (prob_sum - (target_prob.squeeze(1) - max_prob.squeeze(1))).mean()


class AdamW(optim.Optimizer):
    def __init__(self, params: ParamsT, lr=1e-3, weight_decay=0.9, betas=(0.9, 0.999), eps=1e-8) -> None:
        super().__init__(params, defaults={"lr": lr, "betas": betas, "decay": weight_decay, "eps": eps})

    def step(self, closure: Callable | None = None):
        loss = None if closure is None else closure()
        eps = self.defaults["eps"]
        bm, bv = self.defaults["betas"]
        decay = self.defaults["decay"]
        # init v and m
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                if p.grad is None:
                    continue

                grad = p.grad.data
                t = state.get("t", 1)
                state["m"] = bm * state["m"] + (1 - bm) * grad
                state["v"] = bv * state["v"] + (1 - bv) * grad.pow(2)
                state["t"] = t + 1

                lr = self.defaults["lr"] * (math.sqrt(1 - bv**t) / (1 - bm**t))
                p.data -= lr * (state["m"] / (torch.sqrt(state["v"]) + eps))
                p.data -= self.defaults["lr"] * decay * p.data

        return loss


def learning_rate_schedule(t: int, alpha_max: float, alpha_min: float, T_w: int, T_c: int) -> float:
    if t < T_w:
        return (t * alpha_max) / T_w

    if t <= T_c:
        return alpha_min + 1 / 2 * (1 + math.cos(((t - T_w) * math.pi) / (T_c - T_w))) * (alpha_max - alpha_min)

    return alpha_min


def gradient_clipping(params: Iterable[nn.Parameter], max_norm: float, eps=1e-6) -> None:
    ps = list(params)
    total_norm = torch.sqrt(torch.stack([p.grad.norm(p=2) ** 2 for p in ps if p.grad is not None]).sum())
    if total_norm > max_norm:
        scale = max_norm / (total_norm + eps)
        for param in ps:
            if param.grad is not None:
                param.grad.data *= scale


def get_batch(tokens: npt.NDArray, batch_size: int, context_length: int, device: torch.device) -> tuple[Tensor, Tensor]:
    starts = torch.randint(low=0, high=len(tokens) - context_length, size=(batch_size,))

    return (
        torch.stack([torch.from_numpy(tokens[i : i + context_length].astype("int64")) for i in starts]).to(device),
        torch.stack([torch.from_numpy(tokens[i + 1 : i + context_length + 1].astype("int64")) for i in starts]).to(device),
    )


def save_checkpoint(
    model: nn.Module, optimizer: optim.Optimizer, iteration: int, out: str | os.PathLike | BinaryIO | IO[bytes]
):
    torch.save({"model": model.state_dict(), "optim": optimizer.state_dict(), "iteration": iteration}, out)


def load_checkpoint(src: str | os.PathLike | BinaryIO | IO[bytes], model: nn.Module, optimizer: optim.Optimizer):
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optim"])
    return checkpoint["iteration"]
