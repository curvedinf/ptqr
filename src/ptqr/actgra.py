# SPDX-License-Identifier: Apache-2.0
# Adapted from PocketRL's ActGRA optimizer, Copyright 2026 DualverseAI.
"""Activation-guided, low-rank Adam updates to PTQR rounding scores."""

import math
from collections.abc import Iterable

import torch
from torch import Tensor


class ActGRARounding:
    def __init__(self, scores: Tensor, rank: int, seed: int):
        self.shape = scores.shape
        self.base = scores.detach().flatten(1)
        rows, width = self.base.shape
        self.rank = min(rows, width, rank)
        self.generator = torch.Generator(device=scores.device).manual_seed(seed)
        self.basis: Tensor | None = None
        self.coordinates = self.base.new_zeros((rows, self.rank), requires_grad=True)
        self.momentum = self.base.new_zeros((rows, self.rank), dtype=torch.bfloat16)
        self.variance = self.base.new_zeros((rows, 1))

    @torch.no_grad()
    def refit(self, batches: Iterable[Tensor]):
        """Sketch training activations and transport the first moment to the new basis."""
        width = self.base.shape[1]
        sketch = self.base.new_zeros((self.rank, width))
        count = 0
        for rows in batches:
            count += len(rows)
            mixing = torch.randn(self.rank, len(rows), device=sketch.device,
                                 dtype=sketch.dtype, generator=self.generator)
            sketch.addmm_(mixing, rows)
        if count == 0:
            raise ValueError("ActGRA requires training activations")
        sketch.mul_(1 / math.sqrt(count))
        # A small isotropic perturbation also gives rank-deficient inputs a QR basis.
        signs = torch.randint(0, 2, sketch.shape, device=sketch.device,
                              dtype=torch.int8, generator=self.generator)
        jitter = sketch.norm(dim=1).mean().clamp_min_(1e-6) * (1e-3 / math.sqrt(width))
        sketch.add_(signs.to(sketch.dtype).mul_(2).sub_(1).mul_(jitter))
        basis, triangular = torch.linalg.qr(sketch.T.contiguous(), mode="reduced")
        signs = triangular.diagonal().sign()
        basis.mul_(signs.masked_fill_(signs == 0, 1))

        if self.basis is not None:
            # Preserve every score at the boundary before starting new coordinates at zero.
            self.base.addmm_(self.coordinates, self.basis.T)
            self.coordinates.zero_()
            transport = self.basis.T @ basis
            self.momentum.copy_(self.momentum.float() @ transport)
        self.basis = basis

    def scores(self) -> Tensor:
        # Autograd projects the full straight-through rounding derivative onto the basis.
        if self.basis is None:
            raise RuntimeError("Fit an activation basis before using the rounding scores")
        return torch.addmm(self.base, self.coordinates, self.basis.T).view(self.shape)

    @torch.no_grad()
    def step(self, step: int, lr: float):
        grad = self.coordinates.grad
        if grad is None:
            raise RuntimeError("Missing projected rounding gradient")
        beta1, beta2 = 0.9, 0.95
        momentum = self.momentum.float().mul_(beta1).add_(grad, alpha=1 - beta1)
        self.momentum.copy_(momentum)
        self.variance.lerp_(grad.square().mean(dim=1, keepdim=True), 1 - beta2)
        denominator = (self.variance / (1 - beta2**step)).sqrt_().add_(1e-8)
        rate = lr * math.sqrt(self.base.shape[1] / self.rank) / (1 - beta1**step)
        self.coordinates.addcdiv_(momentum, denominator, value=-rate)
        self.coordinates.grad = None
