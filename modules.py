from __future__ import annotations

import torch
from torch.autograd import Function
from torch import nn

from ae_config import AE_MODULE_CONFIG


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = AE_MODULE_CONFIG.se_reduction) -> None:
        super().__init__()
        hidden_channels = max(channels // reduction, AE_MODULE_CONFIG.se_min_channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_channels, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.pool(x).flatten(1)
        weights = self.fc(weights).view(-1, x.shape[1], 1, 1)
        return x * weights


class TimeFreqAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = AE_MODULE_CONFIG.se_reduction) -> None:
        super().__init__()
        hidden_channels = max(channels // reduction, AE_MODULE_CONFIG.se_min_channels)
        self.time_gate = nn.Sequential(
            nn.Conv1d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv1d(hidden_channels, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.freq_gate = nn.Sequential(
            nn.Conv1d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv1d(hidden_channels, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        time_summary = x.mean(dim=2)
        freq_summary = x.mean(dim=3)
        time_weights = self.time_gate(time_summary).unsqueeze(2)
        freq_weights = self.freq_gate(freq_summary).unsqueeze(3)
        attention_map = freq_weights * time_weights
        return x * attention_map


class _GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


class GradientReversal(nn.Module):
    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFunction.apply(x, self.alpha)


class UpsampleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)
