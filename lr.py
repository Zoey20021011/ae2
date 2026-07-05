from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ae_config import AE_SCHEDULER_CONFIG


def cosine_scheduler(
    base_value: float,
    final_value: float,
    epochs: int,
    niter_per_ep: int,
    warmup_epochs: int = 0,
    start_warmup_value: float = 0,
    warmup_steps: int = -1,
    initial_ep_per_cycle: float = -1,
    cycle_decay: float = 1,
    cycle_mul: float = 1,
) -> np.ndarray:
    warmup_schedule = np.array([])
    warmup_iters = warmup_epochs * niter_per_ep
    if warmup_steps > 0:
        warmup_iters = warmup_steps
    if warmup_iters > 0:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

    iters_after_warmup = epochs * niter_per_ep - warmup_iters
    if initial_ep_per_cycle == -1:
        num_cycles = 1
        cycle_lengths = [iters_after_warmup]
    else:
        initial_cycle_iter = int(round(initial_ep_per_cycle * niter_per_ep))
        if cycle_mul == 1:
            num_cycles = int(
                math.ceil(iters_after_warmup / (initial_ep_per_cycle * niter_per_ep))
            )
            cycle_lengths = [initial_cycle_iter] * num_cycles
        else:
            num_cycles = 0
            cycle_lengths = []
            cycle_idx = 0
            while sum(cycle_lengths) < iters_after_warmup:
                num_cycles += 1
                cycle_lengths.append(int(initial_cycle_iter * cycle_mul**cycle_idx))
                cycle_idx += 1

    schedule_cycles = []
    for cycle_idx in range(num_cycles):
        cycle_base_value = base_value * cycle_decay**cycle_idx
        iters = np.arange(cycle_lengths[cycle_idx])
        schedule = final_value + 0.5 * (cycle_base_value - final_value) * (
            1 + np.cos(np.pi * iters / len(iters))
        )
        schedule_cycles.append(schedule)

    schedule = np.concatenate((warmup_schedule, *schedule_cycles))
    schedule = schedule[: epochs * niter_per_ep]

    if len(schedule) != epochs * niter_per_ep:
        raise ValueError("Cosine schedule length does not match total training steps")

    return schedule


class PrecomputedLRScheduler:
    def __init__(self, optimizer: Optimizer, schedule: Sequence[float]) -> None:
        if len(schedule) == 0:
            raise ValueError("Learning-rate schedule must not be empty")
        self.optimizer = optimizer
        self.schedule = [float(value) for value in schedule]
        self.step_index = 1
        self._apply_lr(self.schedule[0])

    def _apply_lr(self, lr_value: float) -> None:
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr_value

    def step(self) -> None:
        if self.step_index >= len(self.schedule):
            return
        self._apply_lr(self.schedule[self.step_index])
        self.step_index += 1

    def get_last_lr(self) -> list[float]:
        return [group["lr"] for group in self.optimizer.param_groups]


def build_scheduler(
    optimizer: Optimizer,
    scheduler_name: str,
    *,
    epochs: int,
    steps_per_epoch: int,
    base_lr: float,
    plateau_patience: int = AE_SCHEDULER_CONFIG.plateau_patience,
    plateau_factor: float = AE_SCHEDULER_CONFIG.plateau_factor,
    cosine_final_lr: float = AE_SCHEDULER_CONFIG.cosine_final_lr,
    cosine_warmup_epochs: int = AE_SCHEDULER_CONFIG.cosine_warmup_epochs,
    cosine_start_warmup_lr: float = AE_SCHEDULER_CONFIG.cosine_start_warmup_lr,
    cosine_warmup_steps: int = AE_SCHEDULER_CONFIG.cosine_warmup_steps,
    cosine_initial_ep_per_cycle: float = AE_SCHEDULER_CONFIG.cosine_initial_ep_per_cycle,
    cosine_cycle_decay: float = AE_SCHEDULER_CONFIG.cosine_cycle_decay,
    cosine_cycle_mul: float = AE_SCHEDULER_CONFIG.cosine_cycle_mul,
):
    scheduler_key = scheduler_name.lower()
    if scheduler_key == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            patience=plateau_patience,
            factor=plateau_factor,
        ), "epoch"

    if scheduler_key == "cosine":
        schedule = cosine_scheduler(
            base_value=base_lr,
            final_value=cosine_final_lr,
            epochs=epochs,
            niter_per_ep=steps_per_epoch,
            warmup_epochs=cosine_warmup_epochs,
            start_warmup_value=cosine_start_warmup_lr,
            warmup_steps=cosine_warmup_steps,
            initial_ep_per_cycle=cosine_initial_ep_per_cycle,
            cycle_decay=cosine_cycle_decay,
            cycle_mul=cosine_cycle_mul,
        )
        schedule_values = [float(value) for value in schedule.tolist()]
        return PrecomputedLRScheduler(optimizer, schedule_values), "step"

    raise ValueError(f"Unsupported scheduler: {scheduler_name}")
