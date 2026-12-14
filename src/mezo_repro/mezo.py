"""MeZO: memory-efficient zeroth-order SGD (Malladi et al., 2023, Algorithm 1).

Gradient estimate (SPSA, Spall 1992), for one random direction z ~ N(0, I_d):

    projected_grad = [ L(theta + eps*z) - L(theta - eps*z) ] / (2*eps)   ~=  z . grad L(theta)
    g_hat          = projected_grad * z                                   (unbiased as eps -> 0 for
                                                                           E[z z^T] = I)
    theta         <- theta - lr * g_hat

The memory trick: z is never stored. It is regenerated from a single integer `seed` every time it
is needed (perturb +eps, perturb -2eps, restore +eps, update), by resetting the RNG with
torch.manual_seed(seed) and drawing the per-tensor noise in the same order. Peak memory is
therefore the memory of inference + the largest single parameter tensor's noise.

A second consequence (used in demo.py): the whole training run is fully described by the list of
(seed, projected_grad) pairs - two numbers per step - so a fine-tuned 355M-parameter model can be
rebuilt from the pre-trained weights plus a file of a few hundred KB.
"""
from __future__ import annotations

from typing import Callable, Iterable, List, Tuple

import numpy as np
import torch


class MeZO:
    def __init__(
        self,
        named_params: Iterable[Tuple[str, torch.nn.Parameter]],
        lr: float = 1e-6,
        eps: float = 1e-3,
        weight_decay: float = 0.0,
        seed: int = 0,
    ):
        self.params = [(n, p) for n, p in named_params if p.requires_grad]
        self.lr, self.eps, self.weight_decay = lr, eps, weight_decay
        self.rng = np.random.RandomState(seed)       # draws one perturbation seed per step
        self.trajectory: List[Tuple[int, float]] = []  # (seed, projected_grad) per step

    # -- Algorithm 1, subroutine PerturbParameters ------------------------------------------
    @torch.no_grad()
    def perturb(self, seed: int, scale: float) -> None:
        """theta <- theta + scale * eps * z(seed), in place, one tensor at a time."""
        torch.manual_seed(seed)
        for _, p in self.params:
            z = torch.normal(mean=0.0, std=1.0, size=p.shape, device=p.device, dtype=p.dtype)
            p.add_(z, alpha=scale * self.eps)

    @torch.no_grad()
    def update(self, seed: int, projected_grad: float) -> None:
        """theta <- theta - lr * (projected_grad * z(seed) + wd * theta)."""
        torch.manual_seed(seed)
        for name, p in self.params:
            z = torch.normal(mean=0.0, std=1.0, size=p.shape, device=p.device, dtype=p.dtype)
            if self.weight_decay and p.ndim > 1:  # no decay on biases / LayerNorm
                p.mul_(1.0 - self.lr * self.weight_decay)
            p.add_(z, alpha=-self.lr * projected_grad)

    # -- one MeZO step -------------------------------------------------------------------------
    @torch.no_grad()
    def step(self, loss_fn: Callable[[], torch.Tensor]) -> Tuple[float, float]:
        """`loss_fn()` must evaluate the loss on the SAME mini-batch each time it is called (and
        with dropout off), otherwise l_plus - l_minus would measure data noise, not the gradient.
        Returns (mean of the two losses, projected_grad)."""
        seed = int(self.rng.randint(1_000_000_000))
        self.perturb(seed, +1.0)
        l_plus = float(loss_fn())
        self.perturb(seed, -2.0)
        l_minus = float(loss_fn())
        self.perturb(seed, +1.0)  # back to theta (up to float rounding, which replay reproduces)
        projected_grad = (l_plus - l_minus) / (2.0 * self.eps)
        self.update(seed, projected_grad)
        self.trajectory.append((seed, projected_grad))
        return 0.5 * (l_plus + l_minus), projected_grad

    # -- rebuild a trained model from its trajectory -----------------------------------------
    @torch.no_grad()
    def replay(self, trajectory: Iterable[Tuple[int, float]], exact: bool = True) -> None:
        """Re-applies recorded steps to the (pre-trained) parameters in self.params.

        exact=True repeats the +eps/-2eps/+eps perturbations too, so float rounding is identical
        and the result is bit-for-bit the trained model (same device type & dtype required, since
        CUDA and CPU random generators differ)."""
        for seed, g in trajectory:
            seed = int(seed)
            if exact:
                self.perturb(seed, +1.0)
                self.perturb(seed, -2.0)
                self.perturb(seed, +1.0)
            self.update(seed, float(g))
