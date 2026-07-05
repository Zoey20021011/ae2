from __future__ import annotations

import torch
from torch import nn
from efficient_kan import KAN

from ae_config import AE_MODEL_CONFIG
from modules import GradientReversal, TimeFreqAttention
# from thirdparty.Lift2D import Lift2D


DEFAULT_LATENT_DIM = AE_MODEL_CONFIG.latent_dim
DEFAULT_FREQ_BINS = AE_MODEL_CONFIG.freq_bins
DEFAULT_TIME_BINS = AE_MODEL_CONFIG.time_bins


def _stride2_size(size: int, repeats: int = 1) -> int:
    for _ in range(repeats):
        size = (size + 1) // 2
    return size
# LIFT_LEVELS = 2
# def _downsample_size(size: int, levels: int) -> int:
#     for _ in range(levels):
#         size = math.ceil(size / 2)
#     return size


class CAE(nn.Module):
    def __init__(
        self,
        channels: int,
        freq_bins: int = DEFAULT_FREQ_BINS,
        time_bins: int = DEFAULT_TIME_BINS,
        latent_dim: int = DEFAULT_LATENT_DIM,
        num_subjects: int = 1,
        grl_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.freq_bins = freq_bins
        self.time_bins = time_bins
        self.reduced_freq_bins = _stride2_size(freq_bins, repeats=2)
        self.reduced_time_bins = _stride2_size(time_bins, repeats=2)
        self.sequence_length = self.reduced_freq_bins * self.reduced_time_bins
        self.latent_vector_dim = latent_dim
        self.num_subjects = num_subjects

        # self.lift_levels = LIFT_LEVELS
        # self.subband_channels = 4**self.lift_levels
        # self.latent_channels = channels * self.subband_channels
        # self.latent_freq_bins = _downsample_size(freq_bins, self.lift_levels)
        # self.latent_time_bins = _downsample_size(time_bins, self.lift_levels)
        # self.lift2d = Lift2D(levels=self.lift_levels)

        conv_channels = (32, 64, 128)
        conv_groups = 8
        branch_kernels = (3, 7, 11)
        self.branch_out_channels = conv_channels[2]
        self.branches = nn.ModuleList(
            [
                self._make_branch(channels, conv_channels, conv_groups, kernel_size)
                for kernel_size in branch_kernels
            ]
        )
        gru_input_dim = self.branch_out_channels * len(branch_kernels)
        gru_hidden_dim = self.latent_vector_dim // 2
        self.sequence_gru = nn.GRU(
            input_size=gru_input_dim,
            hidden_size=gru_hidden_dim,
            batch_first=True,
        )
        kan_input_dim = self.sequence_length * gru_hidden_dim
        self.pre_kan_projection = nn.Sequential(
            nn.Linear(kan_input_dim, self.latent_vector_dim),
            nn.SiLU(inplace=True),
        )
        self.kan_head = KAN(
            [self.latent_vector_dim, self.latent_vector_dim],
            grid_size=AE_MODEL_CONFIG.kan_grid_size,
            spline_order=AE_MODEL_CONFIG.kan_spline_order,
            base_activation=nn.SiLU,
        )
        self.feature_layer = nn.Sequential(
            nn.Linear(self.latent_vector_dim, self.latent_vector_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(p=AE_MODEL_CONFIG.dropout),
        )
        self.task_classifier = nn.Linear(
            self.latent_vector_dim,
            AE_MODEL_CONFIG.aux_num_classes,
        )
        self.subject_grl = GradientReversal(alpha=grl_alpha)
        self.subject_classifier = nn.Linear(self.latent_vector_dim, max(1, num_subjects))
        self.aux_classifier = self.task_classifier
        self._init_weights()

    def _make_branch(
        self,
        in_channels: int,
        conv_channels: tuple[int, int, int],
        conv_groups: int,
        kernel_size: int,
    ) -> nn.Sequential:
        padding = kernel_size // 2
        return nn.Sequential(
            nn.Conv2d(in_channels, conv_channels[0], kernel_size=kernel_size, padding=padding, bias=False),
            nn.GroupNorm(conv_groups, conv_channels[0]),
            nn.SiLU(inplace=True),
            TimeFreqAttention(conv_channels[0]),
            nn.Conv2d(
                conv_channels[0],
                conv_channels[1],
                kernel_size=kernel_size,
                stride=2,
                padding=padding,
                bias=False,
            ),
            nn.GroupNorm(conv_groups, conv_channels[1]),
            nn.SiLU(inplace=True),
            TimeFreqAttention(conv_channels[1]),
            nn.Conv2d(
                conv_channels[1],
                conv_channels[2],
                kernel_size=kernel_size,
                stride=2,
                padding=padding,
                bias=False,
            ),
            nn.GroupNorm(conv_groups, conv_channels[2]),
            nn.SiLU(inplace=True),
            TimeFreqAttention(conv_channels[2]),
        )

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.orthogonal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode_map(self, x: torch.Tensor) -> torch.Tensor:
        branch_maps = [branch(x) for branch in self.branches]
        return torch.cat(branch_maps, dim=1)
        # return self.lift2d(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        latent_map = self.encode_map(x)
        return self.project_features(latent_map)

    def project_features(self, latent_map: torch.Tensor) -> torch.Tensor:
        sequence = latent_map.flatten(start_dim=2).transpose(1, 2)
        sequence_output, _sequence_hidden = self.sequence_gru(sequence)
        projected = self.pre_kan_projection(sequence_output.flatten(start_dim=1))
        return self.feature_layer(self.kan_head(projected))

        # grouped = latent_map.view(
        #     latent_map.size(0),
        #     self.channels,
        #     self.subband_channels,
        #     self.latent_freq_bins,
        #     self.latent_time_bins,
        # )
        # pooled = grouped.mean(dim=1)
        # attended = self.feature_attention(pooled)
        # sequence = attended.flatten(2).transpose(1, 2)
        # _output, hidden = self.feature_layer(sequence)
        # return hidden[-1]

    def predict_task(self, latent_vec: torch.Tensor) -> torch.Tensor:
        return self.task_classifier(latent_vec)

    def predict_subject(self, latent_vec: torch.Tensor) -> torch.Tensor:
        return self.subject_classifier(self.subject_grl(latent_vec))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent_map = self.encode_map(x)
        return self.project_features(latent_map)
