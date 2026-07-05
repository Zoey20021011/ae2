import torch
import torch.nn as nn
from typing import cast


class LiftKANLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_norm: bool = True,
        pu_hidden_channels: int = 16,
        edge_hidden_channels: int = 16,
    ) -> None:
        super().__init__()
        if pu_hidden_channels < 1:
            raise ValueError("pu_hidden_channels must be >= 1")
        if edge_hidden_channels < 1:
            raise ValueError("edge_hidden_channels must be >= 1")

        self.padded_len = in_features if in_features % 2 == 0 else in_features + 1
        self.level1_len = self.padded_len // 2

        self.pu1 = self._make_pu_block(pu_hidden_channels)
        self.pu2 = self._make_pu_block(pu_hidden_channels)
        self.fusion = nn.Sequential(
            nn.Conv1d(4, edge_hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(edge_hidden_channels, edge_hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.output_proj = nn.Conv1d(edge_hidden_channels, out_features, kernel_size=1)
        self.output_pool = nn.AdaptiveAvgPool1d(1)

        self.activation = nn.SiLU()
        self.norm = nn.LayerNorm(out_features) if use_norm else None
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for pu_block in (self.pu1, self.pu2):
            for module in pu_block:
                if isinstance(module, nn.Conv1d):
                    nn.init.orthogonal_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    def _pad_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(-1) % 2 != 0:
            x = torch.cat([x, x[..., -1:].clone()], dim=-1)
        return x

    def _make_pu_block(self, hidden_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv1d(2, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_channels, 2, kernel_size=3, padding=1),
        )

    def _split_pairs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._pad_input(x)
        return x[..., 0::2], x[..., 1::2]

    def _compute_dynamic_pu(self, even: torch.Tensor, odd: torch.Tensor, pu_block: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        pair = torch.stack([even, odd], dim=1)
        pu = pu_block(pair)
        predict = pu[:, 0]
        update = pu[:, 1]
        return predict, update

    def _lift_level(self, x: torch.Tensor, pu_block: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        even, odd = self._split_pairs(x)
        predict, update = self._compute_dynamic_pu(even, odd, pu_block)
        detail = odd - predict * even
        approx = even + update * detail
        return approx, detail

    def _zero_insert_to_length(self, x: torch.Tensor, stride: int, target_len: int) -> torch.Tensor:
        out = torch.zeros(x.size(0), target_len, device=x.device, dtype=x.dtype)
        usable = min(x.size(-1), (target_len + stride - 1) // stride)
        out[..., ::stride][:, :usable] = x[..., :usable]
        return out

    def lifting_transform(self, x: torch.Tensor) -> torch.Tensor:
        x = self._pad_input(x)

        s1, d1 = self._lift_level(x, self.pu1)
        s2, d2 = self._lift_level(s1, self.pu2)

        multiscale = torch.stack(
            [
                self._zero_insert_to_length(s1, stride=2, target_len=self.padded_len),
                self._zero_insert_to_length(d1, stride=2, target_len=self.padded_len),
                self._zero_insert_to_length(s2, stride=4, target_len=self.padded_len),
                self._zero_insert_to_length(d2, stride=4, target_len=self.padded_len),
            ],
            dim=1,
        )
        fused = self.fusion(multiscale)
        out = self.output_proj(fused)
        out = self.output_pool(out)
        return out.squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(self.lifting_transform(x))
        if self.norm is not None:
            out = self.norm(out)
        return out

    def orthogonal_regularization(self) -> torch.Tensor:
        penalties = []
        for pu_block in (self.pu1, self.pu2):
            for module in pu_block:
                if not isinstance(module, nn.Conv1d):
                    continue
                weight = module.weight.view(module.out_channels, -1)
                gram = weight @ weight.t()
                identity = torch.eye(module.out_channels, device=gram.device, dtype=gram.dtype)
                penalties.append(torch.mean((gram - identity) ** 2))

        if not penalties:
            reference = self.output_proj.weight
            return reference.new_tensor(0.0)
        return torch.stack(penalties).mean()


class LiftKAN(nn.Module):
    def __init__(
        self,
        layers_hidden: list[int],
        pu_hidden_channels: int = 16,
        edge_hidden_channels: int = 16,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()

        for idx, (in_features, out_features) in enumerate(
            zip(layers_hidden[:-1], layers_hidden[1:])
        ):
            use_norm = idx < len(layers_hidden) - 2
            self.layers.append(
                LiftKANLinear(
                    in_features,
                    out_features,
                    use_norm=use_norm,
                    pu_hidden_channels=pu_hidden_channels,
                    edge_hidden_channels=edge_hidden_channels,
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def orthogonal_regularization(self) -> torch.Tensor:
        penalties = []
        for layer in self.layers:
            penalties.append(cast(LiftKANLinear, layer).orthogonal_regularization())
        if not penalties:
            reference = next(self.parameters(), None)
            if reference is None:
                return torch.tensor(0.0)
            return reference.new_tensor(0.0)
        return torch.stack(penalties).mean()
