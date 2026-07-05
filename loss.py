from __future__ import annotations

import torch
import torch.nn.functional as F

from ae_config import AE_LOSS_CONFIG


def cross_subject_alignment_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    subjects: torch.Tensor,
) -> torch.Tensor:
    normalized = F.normalize(features, dim=1)
    same_label = labels[:, None] == labels[None, :]
    different_subject = subjects[:, None] != subjects[None, :]
    upper_triangle = torch.ones_like(same_label, dtype=torch.bool)
    upper_triangle = upper_triangle.triu(diagonal=1)
    mask = same_label & different_subject & upper_triangle
    if mask.sum().item() == 0:
        return features.new_zeros(())

    similarities = normalized @ normalized.transpose(0, 1)
    return (1.0 - similarities[mask]).mean()


def conv_kernel_orthogonal_loss(
    weight: torch.Tensor,
    lam: float = AE_LOSS_CONFIG.orthogonal_weight,
) -> torch.Tensor:
    matrix = weight.reshape(weight.shape[0], -1)
    if matrix.shape[0] < matrix.shape[1]:
        matrix = matrix.transpose(0, 1)
    gram = matrix.transpose(0, 1) @ matrix
    identity = torch.eye(gram.shape[0], device=weight.device, dtype=weight.dtype)
    return lam * torch.norm(gram - identity, p="fro")


def contractive_loss(
    features: torch.Tensor,
    lam: float = AE_LOSS_CONFIG.contractive_lambda,
) -> torch.Tensor:
    return lam * (features**2).sum()


def l2_regular(parameters, lam: float = AE_LOSS_CONFIG.l2_lambda) -> torch.Tensor:
    penalties = [(parameter**2).sum() for parameter in parameters if parameter.requires_grad]
    if not penalties:
        raise ValueError("Expected at least one trainable parameter for L2 regularization")
    total = penalties[0]
    for penalty in penalties[1:]:
        total = total + penalty
    return lam * total
