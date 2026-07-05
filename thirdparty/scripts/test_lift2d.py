from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from thirdparty.Lift2D import Lift2D


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a pseudo-input smoke test for thirdparty.Lift2D.",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--frequency", type=int, default=33)
    parser.add_argument("--time", type=int, default=65)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--hidden-channels", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def expected_output_shape(
    batch_size: int,
    channels: int,
    frequency: int,
    time: int,
    levels: int,
) -> tuple[int, int, int, int]:
    output_channels = channels * (4 ** levels)
    output_frequency = frequency
    output_time = time
    for _ in range(levels):
        output_frequency = (output_frequency + 1) // 2
        output_time = (output_time + 1) // 2
    return batch_size, output_channels, output_frequency, output_time


def main() -> None:
    args = parse_args()
    pseudo_input = torch.randn(
        args.batch_size,
        args.channels,
        args.frequency,
        args.time,
    )

    for level in args.levels:
        torch.manual_seed(args.seed)
        model = Lift2D(levels=level, hidden_channels=args.hidden_channels)

        output = model(pseudo_input)
        reconstructed = model.reconstruct(output, tuple(pseudo_input.shape))
        expected_shape = expected_output_shape(
            batch_size=args.batch_size,
            channels=args.channels,
            frequency=args.frequency,
            time=args.time,
            levels=level,
        )
        reconstruction_error = (reconstructed - pseudo_input).abs().max().item()

        print(f"level:          {level}")
        print(f"input shape:    {tuple(pseudo_input.shape)}")
        print(f"output shape:   {tuple(output.shape)}")
        print(f"expected shape: {expected_shape}")
        print(f"recon shape:    {tuple(reconstructed.shape)}")
        print(f"max abs error:  {reconstruction_error:.6e}")
        print(f"orth reg:       {model.orthogonal_regularization().item():.6f}")

        if tuple(output.shape) != expected_shape:
            raise RuntimeError(
                "Lift2D output shape mismatch: "
                f"got {tuple(output.shape)}, expected {expected_shape}"
            )

        if tuple(reconstructed.shape) != tuple(pseudo_input.shape):
            raise RuntimeError(
                "Lift2D reconstruction shape mismatch: "
                f"got {tuple(reconstructed.shape)}, expected {tuple(pseudo_input.shape)}"
            )

        if not torch.allclose(reconstructed, pseudo_input, atol=1e-5, rtol=1e-5):
            raise RuntimeError(
                "Lift2D round trip failed: "
                f"max absolute error {reconstruction_error:.6e} exceeds tolerance"
            )

        print("Lift2D pseudo-input round-trip smoke test passed.")
        print()


if __name__ == "__main__":
    main()
