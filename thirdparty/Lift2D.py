from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn


class Lift2DLevel(nn.Module):
    def __init__(self, hidden_channels: int = 16) -> None:
        super().__init__()
        if hidden_channels < 1:
            raise ValueError("hidden_channels must be >= 1")

        self.horizontal_predict = self._make_lift_block(hidden_channels)
        self.horizontal_update = self._make_lift_block(hidden_channels)
        self.vertical_predict = self._make_lift_block(hidden_channels)
        self.vertical_update = self._make_lift_block(hidden_channels)
        self._initialize_weights()

    def _make_lift_block(self, hidden_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1),
        )

    def _initialize_weights(self) -> None:
        for block in (
            self.horizontal_predict,
            self.horizontal_update,
            self.vertical_predict,
            self.vertical_update,
        ):
            for module in block:
                if isinstance(module, nn.Conv2d):
                    nn.init.orthogonal_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    def _pad_width(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(-1) % 2 != 0:
            x = torch.cat([x, x[..., -1:].clone()], dim=-1)
        return x

    def _pad_height(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(-2) % 2 != 0:
            x = torch.cat([x, x[..., -1:, :].clone()], dim=-2)
        return x

    def _apply_block(self, x: torch.Tensor, block: nn.Module) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        flattened = x.reshape(batch_size * channels, 1, height, width)
        transformed = block(flattened)
        return transformed.reshape(batch_size, channels, height, width)

    def _split_width(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        original_width = x.size(-1)
        x = self._pad_width(x)
        return x[..., 0::2], x[..., 1::2], original_width

    def _split_height(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        original_height = x.size(-2)
        x = self._pad_height(x)
        return x[..., 0::2, :], x[..., 1::2, :], original_height

    def _lift_width(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        even, odd, original_width = self._split_width(x)
        predict = self._apply_block(even, self.horizontal_predict)
        detail = odd - predict
        update = self._apply_block(detail, self.horizontal_update)
        approx = even + update
        return approx, detail, original_width

    def _inverse_width(
        self,
        approx: torch.Tensor,
        detail: torch.Tensor,
        original_width: int,
    ) -> torch.Tensor:
        even = approx - self._apply_block(detail, self.horizontal_update)
        odd = detail + self._apply_block(even, self.horizontal_predict)

        reconstructed = torch.zeros(
            approx.size(0),
            approx.size(1),
            approx.size(2),
            even.size(-1) + odd.size(-1),
            device=approx.device,
            dtype=approx.dtype,
        )
        reconstructed[..., 0::2] = even
        reconstructed[..., 1::2] = odd
        return reconstructed[..., :original_width]

    def _lift_height(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        even, odd, original_height = self._split_height(x)
        predict = self._apply_block(even, self.vertical_predict)
        detail = odd - predict
        update = self._apply_block(detail, self.vertical_update)
        approx = even + update
        return approx, detail, original_height

    def _inverse_height(
        self,
        approx: torch.Tensor,
        detail: torch.Tensor,
        original_height: int,
    ) -> torch.Tensor:
        even = approx - self._apply_block(detail, self.vertical_update)
        odd = detail + self._apply_block(even, self.vertical_predict)

        reconstructed = torch.zeros(
            approx.size(0),
            approx.size(1),
            even.size(-2) + odd.size(-2),
            approx.size(-1),
            device=approx.device,
            dtype=approx.dtype,
        )
        reconstructed[..., 0::2, :] = even
        reconstructed[..., 1::2, :] = odd
        return reconstructed[..., :original_height, :]

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        low_width, high_width, _ = self._lift_width(x)
        ll, lh, _ = self._lift_height(low_width)
        hl, hh, _ = self._lift_height(high_width)
        return ll, lh, hl, hh

    def decompose_with_metadata(
        self,
        x: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], tuple[int, int]]:
        low_width, high_width, original_width = self._lift_width(x)
        ll, lh, original_height = self._lift_height(low_width)
        hl, hh, _ = self._lift_height(high_width)
        return (ll, lh, hl, hh), (original_height, original_width)

    def reconstruct(
        self,
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        original_shape: tuple[int, int],
    ) -> torch.Tensor:
        original_height, original_width = original_shape
        low_width = self._inverse_height(ll, lh, original_height)
        high_width = self._inverse_height(hl, hh, original_height)
        return self._inverse_width(low_width, high_width, original_width)

    def orthogonal_regularization(self) -> torch.Tensor:
        penalties = []
        for block in (
            self.horizontal_predict,
            self.horizontal_update,
            self.vertical_predict,
            self.vertical_update,
        ):
            for module in block:
                if not isinstance(module, nn.Conv2d):
                    continue
                weight = module.weight.view(module.out_channels, -1)
                gram = weight @ weight.t()
                identity = torch.eye(module.out_channels, device=gram.device, dtype=gram.dtype)
                penalties.append(torch.mean((gram - identity) ** 2))

        if not penalties:
            reference = next(self.parameters(), None)
            if reference is None:
                return torch.tensor(0.0)
            return reference.new_tensor(0.0)
        return torch.stack(penalties).mean()


class Lift2D(nn.Module):
    def __init__(self, levels: int, hidden_channels: int = 16) -> None:
        super().__init__()
        if levels < 1:
            raise ValueError("levels must be >= 1")

        self.levels = levels
        self.decomposers = nn.ModuleList(
            [Lift2DLevel(hidden_channels=hidden_channels) for _ in range(levels)]
        )

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 4:
            raise ValueError(
                "Lift2D expects a 4D tensor shaped as (batch, channels, frequency, time)"
            )

    def _split_subbands(self, coeffs: torch.Tensor, channels: int) -> list[torch.Tensor]:
        expected_channels = channels * (4 ** self.levels)
        if coeffs.size(1) != expected_channels:
            raise ValueError(
                "Lift2D coefficient channel mismatch: "
                f"got {coeffs.size(1)}, expected {expected_channels}"
            )
        return list(torch.split(coeffs, channels, dim=1))

    def decompose_subbands(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[list[tuple[int, int]]]]:
        self._validate_input(x)

        subbands = [x]
        metadata_per_level: list[list[tuple[int, int]]] = []
        for decomposer in self.decomposers:
            next_subbands = []
            level_metadata = []
            typed_decomposer = cast(Lift2DLevel, decomposer)
            for subband in subbands:
                outputs, original_shape = typed_decomposer.decompose_with_metadata(subband)
                next_subbands.extend(outputs)
                level_metadata.append(original_shape)
            subbands = next_subbands
            metadata_per_level.append(level_metadata)
        return subbands, metadata_per_level

    def decompose(self, x: torch.Tensor) -> torch.Tensor:
        subbands, _ = self.decompose_subbands(x)
        return torch.cat(subbands, dim=1)

    def reconstruct(self, coeffs: torch.Tensor, original_shape: tuple[int, int, int, int]) -> torch.Tensor:
        batch_size, channels, frequency, time = original_shape
        self._validate_input(coeffs)
        if coeffs.size(0) != batch_size:
            raise ValueError(
                f"Lift2D batch mismatch: got {coeffs.size(0)}, expected {batch_size}"
            )

        subbands = self._split_subbands(coeffs, channels)

        level_shapes: list[list[tuple[int, int]]] = []
        current_shapes = [(frequency, time)]
        for _ in range(self.levels):
            level_shapes.append(current_shapes)
            next_shapes = []
            for shape_frequency, shape_time in current_shapes:
                reduced_shape = ((shape_frequency + 1) // 2, (shape_time + 1) // 2)
                next_shapes.extend([reduced_shape] * 4)
            current_shapes = next_shapes

        for level_index in range(self.levels - 1, -1, -1):
            decomposer = cast(Lift2DLevel, self.decomposers[level_index])
            parent_shapes = level_shapes[level_index]
            reconstructed_level = []
            for subband_index, parent_shape in enumerate(parent_shapes):
                offset = subband_index * 4
                reconstructed_level.append(
                    decomposer.reconstruct(
                        subbands[offset],
                        subbands[offset + 1],
                        subbands[offset + 2],
                        subbands[offset + 3],
                        parent_shape,
                    )
                )
            subbands = reconstructed_level

        reconstructed = subbands[0]
        if reconstructed.shape != original_shape:
            raise RuntimeError(
                "Lift2D reconstruction shape mismatch: "
                f"got {tuple(reconstructed.shape)}, expected {original_shape}"
            )
        return reconstructed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decompose(x)

    def orthogonal_regularization(self) -> torch.Tensor:
        penalties = []
        for decomposer in self.decomposers:
            penalties.append(cast(Lift2DLevel, decomposer).orthogonal_regularization())

        if not penalties:
            reference = next(self.parameters(), None)
            if reference is None:
                return torch.tensor(0.0)
            return reference.new_tensor(0.0)
        return torch.stack(penalties).mean()
