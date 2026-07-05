from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _config_path() -> Path:
    return Path(__file__).resolve().with_name("config.ini")


def _load_config() -> configparser.ConfigParser:
    config = configparser.ConfigParser()
    config.read(_config_path())
    return config


CONFIG = _load_config()


@dataclass(frozen=True)
class AEModuleConfig:
    se_reduction: int
    se_min_channels: int


@dataclass(frozen=True)
class AEModelConfig:
    latent_dim: int
    freq_bins: int
    time_bins: int
    encoder_channel_threshold: int
    shallow_mid_dim: int
    deep_mid_dim: int
    dropout: float
    aux_num_classes: int
    kan_grid_size: int
    kan_spline_order: int


@dataclass(frozen=True)
class AELossConfig:
    theta_freq_start: int
    theta_freq_end: int
    theta_weight: float
    contractive_lambda: float
    l2_lambda: float
    orthogonal_weight: float


@dataclass(frozen=True)
class AETrainConfig:
    batch_size: int
    feature_batch_size: int
    learning_rate: float
    epochs: int
    aux_weight: float
    subject_adv_weight: float
    alignment_weight: float
    grl_alpha: float
    subject_samples_per_batch: int
    validation_size: float
    split_random_state: int
    adam_weight_decay: float
    early_stopping_patience: int
    validation_frequency: int
    num_workers: int
    preload_to_memory: bool
    use_amp: bool
    deterministic: bool
    selected_ae: str
    ae_types: list[str]


@dataclass(frozen=True)
class AESchedulerConfig:
    name: str
    plateau_patience: int
    plateau_factor: float
    cosine_final_lr: float
    cosine_warmup_epochs: int
    cosine_start_warmup_lr: float
    cosine_warmup_steps: int
    cosine_initial_ep_per_cycle: float
    cosine_cycle_decay: float
    cosine_cycle_mul: float


@dataclass(frozen=True)
class AECheckpointConfig:
    dir: str
    save_best_only: bool


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


AE_MODULE_CONFIG = AEModuleConfig(
    se_reduction=CONFIG.getint("ae_modules", "se_reduction"),
    se_min_channels=CONFIG.getint("ae_modules", "se_min_channels"),
)


AE_MODEL_CONFIG = AEModelConfig(
    latent_dim=CONFIG.getint("ae_model", "latent_dim"),
    freq_bins=CONFIG.getint("ae_model", "freq_bins"),
    time_bins=CONFIG.getint("ae_model", "time_bins"),
    encoder_channel_threshold=CONFIG.getint("ae_model", "encoder_channel_threshold"),
    shallow_mid_dim=CONFIG.getint("ae_model", "shallow_mid_dim"),
    deep_mid_dim=CONFIG.getint("ae_model", "deep_mid_dim"),
    dropout=CONFIG.getfloat("ae_model", "dropout"),
    aux_num_classes=CONFIG.getint("ae_model", "aux_num_classes"),
    kan_grid_size=CONFIG.getint("ae_model", "kan_grid_size"),
    kan_spline_order=CONFIG.getint("ae_model", "kan_spline_order"),
)


AE_LOSS_CONFIG = AELossConfig(
    theta_freq_start=CONFIG.getint("ae_loss", "theta_freq_start"),
    theta_freq_end=CONFIG.getint("ae_loss", "theta_freq_end"),
    theta_weight=CONFIG.getfloat("ae_loss", "theta_weight"),
    contractive_lambda=CONFIG.getfloat("ae_loss", "contractive_lambda"),
    l2_lambda=CONFIG.getfloat("ae_loss", "l2_lambda"),
    orthogonal_weight=CONFIG.getfloat("ae_loss", "orthogonal_weight"),
)


AE_TRAIN_CONFIG = AETrainConfig(
    batch_size=CONFIG.getint("ae_train", "batch_size"),
    feature_batch_size=CONFIG.getint("ae_train", "feature_batch_size"),
    learning_rate=CONFIG.getfloat("ae_train", "learning_rate"),
    epochs=CONFIG.getint("ae_train", "epochs"),
    aux_weight=CONFIG.getfloat("ae_train", "aux_weight"),
    subject_adv_weight=CONFIG.getfloat("ae_train", "subject_adv_weight"),
    alignment_weight=CONFIG.getfloat("ae_train", "alignment_weight"),
    grl_alpha=CONFIG.getfloat("ae_train", "grl_alpha"),
    subject_samples_per_batch=CONFIG.getint("ae_train", "subject_samples_per_batch"),
    validation_size=CONFIG.getfloat("ae_train", "validation_size"),
    split_random_state=CONFIG.getint("ae_train", "split_random_state"),
    adam_weight_decay=CONFIG.getfloat("ae_train", "adam_weight_decay"),
    early_stopping_patience=CONFIG.getint("ae_train", "early_stopping_patience"),
    validation_frequency=CONFIG.getint("ae_train", "validation_frequency"),
    num_workers=CONFIG.getint("ae_train", "num_workers"),
    preload_to_memory=CONFIG.getboolean("ae_train", "preload_to_memory"),
    use_amp=CONFIG.getboolean("ae_train", "use_amp"),
    deterministic=CONFIG.getboolean("ae_train", "deterministic"),
    selected_ae=CONFIG.get("ae_train", "selected_ae"),
    ae_types=_split_csv(CONFIG.get("ae_train", "ae_types")),
)


AE_SCHEDULER_CONFIG = AESchedulerConfig(
    name=CONFIG.get("ae_scheduler", "name"),
    plateau_patience=CONFIG.getint("ae_scheduler", "plateau_patience"),
    plateau_factor=CONFIG.getfloat("ae_scheduler", "plateau_factor"),
    cosine_final_lr=CONFIG.getfloat("ae_scheduler", "cosine_final_lr"),
    cosine_warmup_epochs=CONFIG.getint("ae_scheduler", "cosine_warmup_epochs"),
    cosine_start_warmup_lr=CONFIG.getfloat("ae_scheduler", "cosine_start_warmup_lr"),
    cosine_warmup_steps=CONFIG.getint("ae_scheduler", "cosine_warmup_steps"),
    cosine_initial_ep_per_cycle=CONFIG.getfloat("ae_scheduler", "cosine_initial_ep_per_cycle"),
    cosine_cycle_decay=CONFIG.getfloat("ae_scheduler", "cosine_cycle_decay"),
    cosine_cycle_mul=CONFIG.getfloat("ae_scheduler", "cosine_cycle_mul"),
)


AE_CHECKPOINT_CONFIG = AECheckpointConfig(
    dir=CONFIG.get("checkpoint", "dir"),
    save_best_only=CONFIG.getboolean("checkpoint", "save_best_only"),
)


def default_scheduler_kwargs() -> dict[str, Any]:
    return {
        "plateau_patience": AE_SCHEDULER_CONFIG.plateau_patience,
        "plateau_factor": AE_SCHEDULER_CONFIG.plateau_factor,
        "cosine_final_lr": AE_SCHEDULER_CONFIG.cosine_final_lr,
        "cosine_warmup_epochs": AE_SCHEDULER_CONFIG.cosine_warmup_epochs,
        "cosine_start_warmup_lr": AE_SCHEDULER_CONFIG.cosine_start_warmup_lr,
        "cosine_warmup_steps": AE_SCHEDULER_CONFIG.cosine_warmup_steps,
        "cosine_initial_ep_per_cycle": AE_SCHEDULER_CONFIG.cosine_initial_ep_per_cycle,
        "cosine_cycle_decay": AE_SCHEDULER_CONFIG.cosine_cycle_decay,
        "cosine_cycle_mul": AE_SCHEDULER_CONFIG.cosine_cycle_mul,
    }
