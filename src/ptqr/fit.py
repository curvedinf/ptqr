# SPDX-License-Identifier: Apache-2.0
"""Projection reconstruction with a frozen source and two legal rounding choices."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .actgra import ActGRARounding


@dataclass(frozen=True)
class FitConfig:
    bits: int = 4
    group_size: int = 128
    mode: str = "strict"
    activation: str = "float"
    steps: int = 100
    batch_rows: int = 32
    tile_rows: int = 64
    seed: int = 42
    scale_lr: float = 0.001
    rounding_lr: float = 0.08
    scale_init: str = "absmax"
    dither: float = 1.0
    optimizer: str = "adam"
    actgra_rank: int = 128
    actgra_refresh: int = 8

    def __post_init__(self):
        if self.bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if self.mode not in ("rtn", "scales", "rounding", "strict"):
            raise ValueError("mode must be rtn, scales, rounding or strict")
        if self.activation not in ("float", "int8-group"):
            raise ValueError("activation must be float or int8-group")
        if self.scale_init not in ("absmax", "activation-mse"):
            raise ValueError("scale_init must be absmax or activation-mse")
        if self.optimizer not in ("adam", "actgra"):
            raise ValueError("optimizer must be adam or actgra")
        if self.optimizer == "actgra" and self.mode not in ("strict", "rounding"):
            raise ValueError("ActGRA needs trainable rounding decisions (mode strict or rounding)")
        if any(type(x) is not int or x < 1 for x in (self.actgra_rank, self.actgra_refresh)):
            raise ValueError("actgra_rank and actgra_refresh must be positive integers")
        if not math.isfinite(self.dither) or self.dither < 0:
            raise ValueError("dither must be finite and nonnegative")
        if min(self.steps, self.group_size, self.batch_rows, self.tile_rows) < 1:
            raise ValueError("steps and group, batch and tile sizes must be positive")
        if not all(math.isfinite(lr) and lr > 0 for lr in (self.scale_lr, self.rounding_lr)):
            raise ValueError("learning rates must be positive and finite")

    @property
    def bounds(self):
        return (-8, 7) if self.bits == 4 else (-127, 127)


@dataclass
class FitResult:
    codes: Tensor       # signed integers, [out, in]
    scales: Tensor      # serialized FP16, [out, in // group_size]
    group_size: int
    bits: int
    metrics: dict


def _stored_scale(scale):
    # Evaluate on the representable grid. Preserve the derivative of the cast.
    return scale.clamp(2**-24, 65504).to(torch.float16).float()


def _student_inputs(rows, config):
    if config.activation == "float":
        return rows
    grouped = rows.unflatten(-1, (-1, config.group_size))
    step = (grouped.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-30)
    return ((grouped / step).round().clamp(-127, 127) * step).reshape_as(rows)


def _endpoints(grouped, step, bounds):
    normalized = (grouped / step[..., None]).detach().clamp(*bounds)
    return normalized.floor(), normalized.ceil()


def _activation_weighted_scales(grouped, training, initial, bounds):
    # Port of the historical Inkling scale search, generalized to the configured group.
    moment = training.square().mean(0).reshape(1, -1, grouped.shape[-1])
    moment = moment + moment.mean(-1, keepdim=True)
    best, best_loss = initial, torch.full_like(initial, torch.inf)
    for fraction in (1.0, .96, .92, .88, .84, .80, .74):
        step = _stored_scale(initial * fraction)
        codes = (grouped / step[..., None]).round().clamp(*bounds)
        denominator = (codes.square() * moment).sum(-1)
        optimum = (grouped * codes * moment).sum(-1) / denominator.clamp_min(1e-30)
        step = _stored_scale(torch.where(denominator > 0, optimum, step))
        codes = (grouped / step[..., None]).round().clamp(*bounds)
        loss = ((grouped - codes * step[..., None]).square() * moment).sum(-1)
        best = torch.where(loss < best_loss, step, best)
        best_loss = torch.minimum(loss, best_loss)
    return best


def _dither_width(step, config):
    # Keep the historical geometric anneal and its deterministic final tenth.
    hard_start = int(config.steps * 0.9)
    if step >= hard_start:
        return 0.0
    return config.dither * (0.8 / 1.45) ** (step / max(1, hard_start - 1))


def _fit_tile(weight, training, validation, config, generator):
    grouped = weight.unflatten(1, (-1, config.group_size))
    lower, upper = config.bounds
    initial = _stored_scale(torch.maximum(grouped.amax(-1) / upper, grouped.amin(-1) / lower))
    start = (_activation_weighted_scales(grouped, training, initial, config.bounds)
             if config.scale_init == "activation-mse" else initial)
    relative_log_scale = torch.zeros_like(start)
    logits = None
    projected = None
    params = []
    if config.mode in ("strict", "scales"):
        params.append({"params": [relative_log_scale.requires_grad_()], "lr": config.scale_lr})
    if config.mode in ("strict", "rounding"):
        position = (grouped / start[..., None]).clamp(lower, upper)
        logits = torch.logit((position - position.floor()).clamp(0.01, 0.99))
        del position
        if config.optimizer == "actgra":
            projected = ActGRARounding(logits, min(config.actgra_rank, len(training)), config.seed)
        else:
            params.append({"params": [logits.requires_grad_()], "lr": config.rounding_lr})

    def project(dither=0.0):
        # Clamp in log space before exp so an overflow never reaches the FP16 cast.
        step = _stored_scale((start.log() + relative_log_scale).clamp(-17, 11.1).exp())
        if logits is None:
            codes = (grouped / step[..., None]).detach().round().clamp(lower, upper)
        else:
            lo, hi = _endpoints(grouped, step, config.bounds)
            soft = (projected.scores() if projected is not None else logits).sigmoid()
            decision = soft
            if dither:
                u = torch.rand(soft.shape, device=soft.device, generator=generator)
                decision = soft + (u - 0.5) * dither
            prefer_upper = (grouped / step[..., None]).round().clamp(lower, upper) == hi
            hard = ((decision > 0.5) | ((decision == 0.5) & prefer_upper)).to(soft.dtype)
            choice = hard + (soft - soft.detach())
            codes = lo + (hi - lo) * choice
        return codes, step, (codes * step[..., None]).reshape_as(weight)

    if params or projected is not None:
        optimizer = torch.optim.Adam(params) if params else None
        for iteration in range(config.steps):
            if projected is not None and iteration % config.actgra_refresh == 0:
                projected.refit(_student_inputs(rows, config)
                                for rows in training.split(config.batch_rows))
            indices = torch.randint(len(training), (min(len(training), config.batch_rows),),
                                    generator=generator, device=weight.device)
            batch = training[indices]
            teacher = F.linear(batch, weight)
            _, _, deployed = project(_dither_width(iteration, config))
            prediction = F.linear(_student_inputs(batch, config), deployed)
            loss = F.mse_loss(prediction, teacher) / teacher.square().mean().clamp_min(1e-12)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite reconstruction loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if optimizer is not None:
                optimizer.step()
            if projected is not None:
                projected.step(iteration + 1, config.rounding_lr)

    with torch.no_grad():
        codes, step, deployed = project()
        stored = step.half()
        exported = codes.to(torch.int8)
        lo, hi = _endpoints(grouped, stored.float(), config.bounds)
        if not torch.isfinite(deployed).all() or not ((exported == lo) | (exported == hi)).all():
            raise ValueError("Export violates the frozen-source floor/ceiling constraint")
        nearest = (grouped / initial[..., None]).round().clamp(lower, upper)
        rtn = (nearest * initial[..., None]).reshape_as(weight)
        sums = torch.zeros(3, dtype=torch.float64, device=weight.device)
        for batch in validation.split(config.batch_rows):
            teacher = F.linear(batch, weight)
            inputs = _student_inputs(batch, config)
            sums[0] += (F.linear(inputs, rtn) - teacher).double().square().sum()
            sums[1] += (F.linear(inputs, deployed) - teacher).double().square().sum()
            sums[2] += teacher.double().square().sum()
        return exported.reshape_as(weight).cpu(), stored.cpu(), sums.cpu()


def fit_matrix(weight: Tensor, training: Tensor, validation: Tensor, config: FitConfig,
               *, device="cpu") -> FitResult:
    """Fit one [out, in] projection against independent teacher-input splits."""
    if any(t.ndim != 2 or not t.is_floating_point() or not t.numel()
           for t in (weight, training, validation)):
        raise ValueError("weight, training and validation must be nonempty floating matrices")
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Decode the source weight to FP16, BF16 or FP32 before fitting")
    width = weight.shape[1]
    if width % config.group_size or training.shape[1] != width or validation.shape[1] != width:
        raise ValueError("input widths must agree and be divisible by group_size")
    train, valid = (t.detach().to(device=device, dtype=torch.float32) for t in (training, validation))
    if not torch.isfinite(train).all() or not torch.isfinite(valid).all():
        raise ValueError("Nonfinite calibration input")
    generator = torch.Generator(device=device).manual_seed(config.seed)
    codes, scales = [], []
    totals = torch.zeros(3, dtype=torch.float64)
    for rows in weight.detach().split(config.tile_rows):
        matrix = rows.to(device=device, dtype=torch.float32)
        if not torch.isfinite(matrix).all():
            raise ValueError("Nonfinite source weight")
        values, step, sums = _fit_tile(matrix, train, valid, config, generator)
        codes.append(values)
        scales.append(step)
        totals += sums
    baseline, fitted, energy = totals.tolist()
    if not all(math.isfinite(x) for x in (baseline, fitted, energy)):
        raise ValueError("Nonfinite held-out error")
    count = len(valid) * weight.shape[0]
    return FitResult(torch.cat(codes), torch.cat(scales), config.group_size, config.bits,
                     {"train_rows": len(train), "validation_rows": len(valid),
                      "rtn_mse": baseline / count, "fit_mse": fitted / count,
                      "teacher_mean_square": energy / count, "weights_audited": weight.numel()})
