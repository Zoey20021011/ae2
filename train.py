from __future__ import annotations

import argparse
import copy
from datetime import datetime
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch import amp
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from loguru import logger
from torch.utils.data import BatchSampler, DataLoader, Dataset, Sampler, Subset
from tqdm.auto import tqdm

from ae_config import (
    AE_CHECKPOINT_CONFIG,
    AE_LOSS_CONFIG,
    AE_MODEL_CONFIG,
    AE_SCHEDULER_CONFIG,
    AE_TRAIN_CONFIG,
    default_scheduler_kwargs,
)
from dataPreprocess import RANDOM_SEED, prepare_processed_datasets
from loss import conv_kernel_orthogonal_loss, contractive_loss, cross_subject_alignment_loss, l2_regular
from lr import build_scheduler
from model import CAE
from processed_data import load_processed_dataset, load_subject_index, processed_file_path
from scripts.download_data import select_subjects


DEFAULT_AUX_WEIGHT = AE_TRAIN_CONFIG.aux_weight
DEFAULT_SUBJECT_ADV_WEIGHT = AE_TRAIN_CONFIG.subject_adv_weight
DEFAULT_ALIGNMENT_WEIGHT = AE_TRAIN_CONFIG.alignment_weight
DEFAULT_NUM_WORKERS = AE_TRAIN_CONFIG.num_workers


def configure_logger() -> None:
    logger.remove()
    logger.add(
        lambda message: print(message, end=""),
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )


def tqdm_log_prefix(log_prefix: str, ae_type: str) -> str:
    timestamp = datetime.now().strftime("%H:%M:%S")
    return f"{timestamp} | INFO     | {log_prefix}{ae_type}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EEG autoencoders from processed HDF5 data.")
    parser.add_argument(
        "--dataset",
        default="dataset1",
        choices=["dataset1", "dataset2", "dataset3"],
        help="Dataset to train on for single-run mode.",
    )
    parser.add_argument(
        "--ae-type",
        default=AE_TRAIN_CONFIG.selected_ae,
        choices=AE_TRAIN_CONFIG.ae_types,
        help="Autoencoder variant to train.",
    )
    parser.add_argument(
        "--mode",
        default="sloo",
        choices=["train", "train-all", "sloo"],
        help="Run a single train job, train all checkpoints, or generate true SLOO feature files.",
    )
    parser.add_argument("--epochs", type=int, default=AE_TRAIN_CONFIG.epochs)
    parser.add_argument("--batch-size", type=int, default=AE_TRAIN_CONFIG.batch_size)
    parser.add_argument("--lr", type=float, default=AE_TRAIN_CONFIG.learning_rate)
    parser.add_argument("--num-workers", type=int, default=AE_TRAIN_CONFIG.num_workers)
    parser.add_argument(
        "--preload-to-memory",
        action="store_true",
        default=AE_TRAIN_CONFIG.preload_to_memory,
        help="Load processed HDF5 arrays into RAM before training.",
    )
    parser.add_argument(
        "--no-preload-to-memory",
        action="store_false",
        dest="preload_to_memory",
        help="Read samples lazily from HDF5.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        default=AE_TRAIN_CONFIG.use_amp,
        help="Enable automatic mixed precision on CUDA.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_false",
        dest="amp",
        help="Disable automatic mixed precision.",
    )
    parser.add_argument(
        "--prepare-if-missing",
        action="store_true",
        default=True,
        help="Prepare processed HDF5 files from local raw data when missing.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore existing SLOO feature files and fold cache, then recompute from scratch.",
    )
    parser.add_argument(
        "--trial",
        action="store_true",
        help="Trial mode: force overwrite, run CAE only across all datasets, and write outputs under trial folders.",
    )
    return parser.parse_args()


def ensure_processed_inputs(dataset_names: list[str]) -> None:
    missing = [name for name in dataset_names if not processed_file_path(name).exists()]
    if not missing:
        return

    logger.info("Missing processed files for {}. Preparing from local raw data.", ", ".join(missing))
    repo_root = Path(__file__).resolve().parent
    dataset1_root = repo_root / "data" / "kaggle" / "eeg_during_arithmetic_task"
    d1_files = sorted(str(path) for path in dataset1_root.rglob("*.edf"))

    d2_dir_candidates = [
        repo_root / "data" / "kaggle" / "eeg_attention_state_detection" / "EEG Data",
        repo_root / "data" / "kaggle" / "eeg_attention_state_detection" / "eeg data" / "EEG Data",
    ]
    d2_dir = next((path for path in d2_dir_candidates if path.exists()), None)
    if d2_dir is None:
        raise FileNotFoundError("Could not locate Dataset2 EEG Data directory under data/kaggle")

    d3_dir = repo_root / "data" / "stew"
    if not d1_files:
        raise FileNotFoundError("Could not locate Dataset1 EDF files under data/kaggle")
    if not d3_dir.exists():
        raise FileNotFoundError("Could not locate Dataset3 directory under data/stew")

    selected_subjects_d1, selected_subjects_d2, selected_subjects_d3, selected_subjects_d1_str = select_subjects()
    prepare_processed_datasets(
        d1_files=d1_files,
        d2_dir=str(d2_dir),
        d3_dir=str(d3_dir),
        selected_subjects_d1_str=selected_subjects_d1_str,
        selected_subjects_d2=selected_subjects_d2,
        selected_subjects_d3=selected_subjects_d3,
        save=True,
    )
    logger.success("Prepared processed HDF5 files in data/processed")


def checkpoint_dir() -> Path:
    path = Path(AE_CHECKPOINT_CONFIG.dir)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def feature_dir(trial: bool = False) -> Path:
    configured = Path(__file__).resolve().parent / "data" / "features"
    if trial:
        configured = configured / "trial"
    configured.mkdir(parents=True, exist_ok=True)
    return configured


def feature_cache_dir(trial: bool = False) -> Path:
    configured = feature_dir(trial=trial) / "cache"
    configured.mkdir(parents=True, exist_ok=True)
    return configured


def clear_feature_cache(trial: bool = False) -> None:
    cache_dir = feature_cache_dir(trial=trial)
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)


def sloo_feature_path(dataset_name: str, ae_type: str, trial: bool = False) -> Path:
    return feature_dir(trial=trial) / f"{dataset_name}_{ae_type.lower()}_sloo.npy"


def checkpoint_path(dataset_name: str, ae_type: str) -> Path:
    return checkpoint_dir() / f"{dataset_name}_{ae_type.lower()}_best.pt"


def save_checkpoint(
    path: Path,
    model: CAE,
    *,
    dataset_name: str,
    ae_type: str,
    epochs: int,
    batch_size: int,
    lr: float,
    final_train_task_loss: float,
    final_val_loss: float,
) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "dataset": dataset_name,
        "ae_type": ae_type,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "latent_dim": AE_MODEL_CONFIG.latent_dim,
        "num_subjects": model.num_subjects,
        "freq_bins": AE_MODEL_CONFIG.freq_bins,
        "time_bins": AE_MODEL_CONFIG.time_bins,
        "train_task_loss": final_train_task_loss,
        "val_loss": final_val_loss,
        "random_seed": RANDOM_SEED,
    }
    torch.save(payload, path)


def save_sloo_features(path: Path, features: np.ndarray, *, dataset_name: str, ae_type: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, features.astype(np.float32))
    logger.success(
        "Saved true SLOO features  dataset={}  ae_type={}  shape={}  path={}",
        dataset_name,
        ae_type,
        features.shape,
        path,
    )


def sloo_fold_cache_path(dataset_name: str, ae_type: str, subject_id: int, trial: bool = False) -> Path:
    return feature_cache_dir(trial=trial) / f"{dataset_name}_{ae_type.lower()}_subject_{subject_id}.npz"


def save_sloo_fold_cache(
    path: Path,
    *,
    dataset_name: str,
    ae_type: str,
    subject_id: int,
    test_indices: np.ndarray,
    features: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        dataset=dataset_name,
        ae_type=ae_type,
        subject_id=int(subject_id),
        test_indices=test_indices.astype(np.int64),
        features=features.astype(np.float32),
    )


def load_sloo_fold_cache(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return data["test_indices"].astype(np.int64), data["features"].astype(np.float32)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = AE_TRAIN_CONFIG.deterministic
    torch.backends.cudnn.benchmark = not AE_TRAIN_CONFIG.deterministic
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def effective_num_workers(dataset_len: int, batch_size: int, requested_workers: int) -> int:
    if requested_workers <= 0:
        return 0
    if dataset_len <= batch_size * 2:
        return 0
    max_useful = max(1, dataset_len // batch_size)
    return min(requested_workers, max_useful)


class SubjectBalancedBatchSampler(BatchSampler):
    def __init__(
        self,
        subjects: np.ndarray,
        batch_size: int,
        subject_samples_per_batch: int,
        seed: int,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if subject_samples_per_batch < 1:
            raise ValueError("subject_samples_per_batch must be >= 1")

        self.subjects = np.asarray(subjects, dtype=np.int64)
        self.batch_size = batch_size
        self.subject_samples_per_batch = min(subject_samples_per_batch, batch_size)
        self.seed = seed
        self.epoch = 0
        self.unique_subjects = np.unique(self.subjects)
        self.subjects_per_batch = max(1, batch_size // self.subject_samples_per_batch)
        self.num_batches = max(1, math.ceil(len(self.subjects) / batch_size))
        self.positions_by_subject = {
            int(subject): np.flatnonzero(self.subjects == subject)
            for subject in self.unique_subjects
        }

    def __len__(self) -> int:
        return self.num_batches

    def _reshuffle_subject_positions(self, rng: np.random.RandomState) -> dict[int, list[int]]:
        return {
            subject: rng.permutation(positions).tolist()
            for subject, positions in self.positions_by_subject.items()
        }

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        subject_buffers = self._reshuffle_subject_positions(rng)
        all_positions = np.arange(len(self.subjects))

        for _ in range(self.num_batches):
            replace_subjects = len(self.unique_subjects) < self.subjects_per_batch
            chosen_subjects = rng.choice(
                self.unique_subjects,
                size=self.subjects_per_batch,
                replace=replace_subjects,
            )
            batch: list[int] = []
            for subject_value in chosen_subjects.tolist():
                subject = int(subject_value)
                buffer = subject_buffers[subject]
                while len(buffer) < self.subject_samples_per_batch:
                    buffer.extend(rng.permutation(self.positions_by_subject[subject]).tolist())

                batch.extend(buffer[: self.subject_samples_per_batch])
                del buffer[: self.subject_samples_per_batch]

            if len(batch) < self.batch_size:
                extra = rng.choice(all_positions, size=self.batch_size - len(batch), replace=True)
                batch.extend(extra.tolist())

            rng.shuffle(batch)
            yield batch[: self.batch_size]

        self.epoch += 1


def split_train_val_indices(
    indices: np.ndarray,
    validation_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(indices) < 2:
        raise ValueError("Need at least 2 samples to create train/val split")

    rng = np.random.RandomState(random_state)
    shuffled = np.array(indices, copy=True)
    rng.shuffle(shuffled)

    val_count = max(1, int(round(len(shuffled) * validation_size)))
    val_count = min(val_count, len(shuffled) - 1)

    idx_val = shuffled[:val_count]
    idx_train = shuffled[val_count:]
    return idx_train, idx_val


@dataclass(frozen=True)
class TrainingResult:
    model: CAE
    train_losses: list[float]
    val_losses: list[float]
    final_train_task_loss: float
    final_val_loss: float


class H5ProcessedEEGDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, dataset_name: str) -> None:
        self.dataset_name = dataset_name
        self.path = processed_file_path(dataset_name)
        if not self.path.exists():
            raise FileNotFoundError(f"Processed dataset not found: {self.path}")

        self._handle: h5py.File | None = None
        subject_index = load_subject_index(dataset_name)
        self.subject_ids = subject_index.subject_ids
        self.subject_offsets = subject_index.offsets
        self.subject_counts = subject_index.counts

        with h5py.File(self.path, "r") as handle:
            self.length = int(handle["X"].shape[0])
            self.sample_shape = tuple(int(dim) for dim in handle["X"].shape[1:])
            self.labels = handle["y"][:].astype(np.int64)
            self.subjects = handle["subjects"][:].astype(np.int64)
            self.freqs = handle["freqs"][:].astype(np.float32)
            self.times = handle["times"][:].astype(np.float32)

    def _file(self) -> h5py.File:
        if self._handle is None:
            self._handle = h5py.File(self.path, "r")
        return self._handle

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        handle = self._file()
        x_item = torch.from_numpy(handle["X"][index]).float()
        y_item = torch.tensor(self.labels[index], dtype=torch.long)
        subject_item = torch.tensor(self.subjects[index], dtype=torch.long)
        return x_item, y_item, subject_item

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __del__(self) -> None:
        self.close()


class CachedProcessedEEGDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, dataset_name: str) -> None:
        processed = load_processed_dataset(dataset_name)
        self.dataset_name = dataset_name
        self.X = torch.from_numpy(processed.X).float()
        self.y = torch.from_numpy(processed.y).long()
        self.subjects_tensor = torch.from_numpy(processed.subjects).long()
        self.subjects = processed.subjects.astype(np.int64)
        self.freqs = processed.freqs.astype(np.float32)
        self.times = processed.times.astype(np.float32)
        self.length = int(self.X.shape[0])
        self.sample_shape = tuple(int(dim) for dim in self.X.shape[1:])
        subject_index = load_subject_index(dataset_name)
        self.subject_ids = subject_index.subject_ids
        self.subject_offsets = subject_index.offsets
        self.subject_counts = subject_index.counts

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X[index], self.y[index], self.subjects_tensor[index]

    def close(self) -> None:
        return None


def load_processed_torch_dataset(
    dataset_name: str,
    preload_to_memory: bool = AE_TRAIN_CONFIG.preload_to_memory,
) -> Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    if preload_to_memory:
        return CachedProcessedEEGDataset(dataset_name)
    return H5ProcessedEEGDataset(dataset_name)


def build_processed_dataloader(
    dataset_name: str,
    batch_size: int = AE_TRAIN_CONFIG.batch_size,
    shuffle: bool = True,
    preload_to_memory: bool = AE_TRAIN_CONFIG.preload_to_memory,
    num_workers: int = AE_TRAIN_CONFIG.num_workers,
) -> DataLoader:
    dataset = load_processed_torch_dataset(dataset_name, preload_to_memory=preload_to_memory)
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)
    workers = effective_num_workers(len(dataset), batch_size, num_workers)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        worker_init_fn=seed_worker,
    )


class train:
    def __init__(
        self,
        model: CAE,
        dataset: Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        *,
        ae_type: str = "CAE",
        batch_size: int = AE_TRAIN_CONFIG.batch_size,
        lr: float = AE_TRAIN_CONFIG.learning_rate,
        epochs: int = AE_TRAIN_CONFIG.epochs,
        lam_c: float = AE_LOSS_CONFIG.contractive_lambda,
        lam_l2: float = AE_LOSS_CONFIG.l2_lambda,
        aux_weight: float = DEFAULT_AUX_WEIGHT,
        subject_adv_weight: float = DEFAULT_SUBJECT_ADV_WEIGHT,
        alignment_weight: float = DEFAULT_ALIGNMENT_WEIGHT,
        scheduler_name: str = AE_SCHEDULER_CONFIG.name,
        scheduler_kwargs: dict[str, Any] | None = None,
        early_stopping_patience: int = AE_TRAIN_CONFIG.early_stopping_patience,
        validation_frequency: int = AE_TRAIN_CONFIG.validation_frequency,
        use_aux_labels: bool = True,
        verbose: bool = True,
        num_workers: int = DEFAULT_NUM_WORKERS,
        subject_samples_per_batch: int = AE_TRAIN_CONFIG.subject_samples_per_batch,
        use_amp: bool = AE_TRAIN_CONFIG.use_amp,
        log_prefix: str = "",
    ) -> None:
        self.model = model
        self.dataset = dataset
        self.ae_type = ae_type
        self.batch_size = batch_size
        self.lr = lr
        self.epochs = epochs
        self.lam_c = lam_c
        self.lam_l2 = lam_l2
        self.aux_weight = aux_weight
        self.subject_adv_weight = subject_adv_weight
        self.alignment_weight = alignment_weight
        self.scheduler_name = scheduler_name
        self.scheduler_kwargs = scheduler_kwargs or default_scheduler_kwargs()
        self.early_stopping_patience = early_stopping_patience
        self.validation_frequency = max(1, validation_frequency)
        self.use_aux_labels = use_aux_labels
        self.verbose = verbose
        self.num_workers = num_workers
        self.subject_samples_per_batch = max(1, subject_samples_per_batch)
        self.use_amp = use_amp and torch.cuda.is_available()
        self.log_prefix = log_prefix
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        subject_ids = np.unique(np.asarray(getattr(self.dataset, "subjects"), dtype=np.int64))
        self.subject_to_index = {int(subject_id): index for index, subject_id in enumerate(subject_ids.tolist())}

    def _make_loader(
        self,
        dataset: Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        shuffle: bool,
    ) -> DataLoader:
        generator = torch.Generator()
        generator.manual_seed(RANDOM_SEED)
        dataset_len = len(dataset)
        workers = effective_num_workers(dataset_len, self.batch_size, self.num_workers)
        if shuffle and isinstance(dataset, Subset):
            subset_subjects = np.asarray(getattr(dataset.dataset, "subjects"), dtype=np.int64)[dataset.indices]
            if len(np.unique(subset_subjects)) > 1:
                batch_sampler: Sampler[list[int]] = SubjectBalancedBatchSampler(
                    subjects=subset_subjects,
                    batch_size=self.batch_size,
                    subject_samples_per_batch=self.subject_samples_per_batch,
                    seed=RANDOM_SEED,
                )
                return DataLoader(
                    dataset,
                    batch_sampler=batch_sampler,
                    num_workers=workers,
                    pin_memory=torch.cuda.is_available(),
                    persistent_workers=False,
                    worker_init_fn=seed_worker,
                )

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            generator=generator,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=False,
            worker_init_fn=seed_worker,
        )

    def _encode_subjects(self, subjects: torch.Tensor) -> torch.Tensor:
        mapped = [self.subject_to_index[int(subject)] for subject in subjects.detach().cpu().tolist()]
        return torch.tensor(mapped, dtype=torch.long, device=self.device)

    def _compute_losses(
        self,
        features: torch.Tensor,
        y_batch: torch.Tensor,
        subject_batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        task_loss = torch.zeros((), device=self.device)
        if self.use_aux_labels:
            task_logits = self.model.predict_task(features)
            task_loss = F.cross_entropy(task_logits, y_batch)

        subject_logits = self.model.predict_subject(features)
        subject_loss = F.cross_entropy(subject_logits, subject_batch)
        alignment_loss = cross_subject_alignment_loss(features, y_batch, subject_batch)
        orthogonal_loss = torch.zeros((), device=self.device)
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                orthogonal_loss = orthogonal_loss + conv_kernel_orthogonal_loss(module.weight)

        total_loss = self.aux_weight * task_loss
        total_loss = total_loss + self.subject_adv_weight * subject_loss
        total_loss = total_loss + self.alignment_weight * alignment_loss
        total_loss = total_loss + orthogonal_loss

        if self.ae_type == "CCAE":
            total_loss = total_loss + contractive_loss(features, self.lam_c)
        elif self.ae_type == "RCAE":
            total_loss = total_loss + l2_regular(self.model.parameters(), self.lam_l2)

        return total_loss, task_loss, subject_loss, alignment_loss, orthogonal_loss, subject_logits

    def _split_indices(
        self,
        indices: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if indices is None:
            indices = np.arange(len(self.dataset))

        idx_train, idx_val = split_train_val_indices(
            indices,
            validation_size=AE_TRAIN_CONFIG.validation_size,
            random_state=AE_TRAIN_CONFIG.split_random_state,
        )
        return idx_train, idx_val

    def train(self, indices: np.ndarray | None = None) -> TrainingResult:
        idx_train, idx_val = self._split_indices(indices)
        train_loader = self._make_loader(Subset(self.dataset, idx_train.tolist()), shuffle=True)
        val_loader = self._make_loader(Subset(self.dataset, idx_val.tolist()), shuffle=False)

        self.model.to(self.device)
        model_device = next(self.model.parameters()).device
        scaler = amp.GradScaler("cuda", enabled=self.use_amp)
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=AE_TRAIN_CONFIG.adam_weight_decay,
        )
        scheduler, scheduler_step_mode = build_scheduler(
            optimizer,
            self.scheduler_name,
            epochs=self.epochs,
            steps_per_epoch=len(train_loader),
            base_lr=self.lr,
            **self.scheduler_kwargs,
        )

        best_metric = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        patience_counter = 0
        train_losses: list[float] = []
        val_losses: list[float] = []
        train_task_losses: list[float] = []

        progress = tqdm(
            range(self.epochs),
            desc=tqdm_log_prefix(self.log_prefix, self.ae_type),
            leave=False,
            dynamic_ncols=True,
            disable=not self.verbose,
        )
        last_val_loss = float("nan")
        last_validated_epoch = 0
        for epoch in progress:
            self.model.train()
            epoch_loss = 0.0
            epoch_task = 0.0
            epoch_subject = 0.0
            epoch_align = 0.0
            epoch_orth = 0.0

            for x_batch, y_batch, subjects_batch in train_loader:
                x_batch = x_batch.to(self.device, non_blocking=True)
                y_batch = y_batch.to(self.device, non_blocking=True)
                subject_batch = self._encode_subjects(subjects_batch)

                optimizer.zero_grad(set_to_none=True)
                with amp.autocast(device_type="cuda", enabled=self.use_amp):
                    latent_map = self.model.encode_map(x_batch)
                    features = self.model.project_features(latent_map)
                    loss, task_loss_value, subject_loss_value, alignment_loss_value, orthogonal_loss_value, _subject_logits = (
                        self._compute_losses(features, y_batch, subject_batch)
                    )

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if scheduler_step_mode == "step":
                    scheduler.step()

                epoch_loss += float(loss.item())
                epoch_task += float(task_loss_value.item())
                epoch_subject += float(subject_loss_value.item())
                epoch_align += float(alignment_loss_value.item())
                epoch_orth += float(orthogonal_loss_value.item())

            epoch_loss /= len(train_loader)
            epoch_task /= len(train_loader)
            epoch_subject /= len(train_loader)
            epoch_align /= len(train_loader)
            epoch_orth /= len(train_loader)

            should_validate = (epoch + 1) % self.validation_frequency == 0 or epoch == self.epochs - 1
            val_loss = float("nan")
            val_task = float("nan")
            val_subject = float("nan")
            val_align = float("nan")
            val_orth = float("nan")
            if should_validate:
                self.model.eval()
                val_loss = 0.0
                val_task = 0.0
                val_subject = 0.0
                val_align = 0.0
                val_orth = 0.0
                with torch.no_grad():
                    for x_batch, y_batch, subjects_batch in val_loader:
                        x_batch = x_batch.to(self.device)
                        y_batch = y_batch.to(self.device, non_blocking=True)
                        subject_batch = self._encode_subjects(subjects_batch)
                        with amp.autocast(device_type="cuda", enabled=self.use_amp):
                            latent_map = self.model.encode_map(x_batch)
                            features = self.model.project_features(latent_map)
                            batch_val_loss, task_loss_value, subject_loss_value, alignment_loss_value, orthogonal_loss_value, _subject_logits = (
                                self._compute_losses(features, y_batch, subject_batch)
                            )
                            val_loss += float(batch_val_loss.item())
                            val_task += float(task_loss_value.item())
                            val_subject += float(subject_loss_value.item())
                            val_align += float(alignment_loss_value.item())
                            val_orth += float(orthogonal_loss_value.item())

                val_loss /= len(val_loader)
                val_task /= len(val_loader)
                val_subject /= len(val_loader)
                val_align /= len(val_loader)
                val_orth /= len(val_loader)
                last_val_loss = val_loss
                last_validated_epoch = epoch + 1
                if scheduler_step_mode == "epoch":
                    scheduler.step(val_task)

            current_lr = float(optimizer.param_groups[0]["lr"])
            progress.set_postfix(
                train=f"{epoch_loss:.4f}",
                val=(f"{last_val_loss:.4f}" if np.isfinite(last_val_loss) else "-"),
                best=(f"{best_metric:.4f}" if np.isfinite(best_metric) else "-"),
                task=f"{epoch_task:.4f}",
                subj=f"{epoch_subject:.4f}",
                align=f"{epoch_align:.4f}",
                orth=f"{epoch_orth:.4f}",
                lr=f"{current_lr:.2e}",
                refresh=True,
            )

            train_losses.append(epoch_loss)
            train_task_losses.append(epoch_task)
            val_losses.append(last_val_loss)

            if should_validate:
                current_metric = val_task
                if current_metric < best_metric:
                    best_metric = current_metric
                    best_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                    progress.set_postfix(
                        train=f"{epoch_loss:.4f}",
                        val=f"{last_val_loss:.4f}",
                        best=f"{best_metric:.4f}",
                        task=f"{val_task:.4f}",
                        subj=f"{val_subject:.4f}",
                        align=f"{val_align:.4f}",
                        orth=f"{val_orth:.4f}",
                        lr=f"{current_lr:.2e}",
                        refresh=True,
                    )
                else:
                    patience_counter += 1
                    if patience_counter >= self.early_stopping_patience:
                        if self.verbose:
                            logger.info("{}Early stop @ epoch {}", self.log_prefix, epoch + 1)
                        break

        progress.close()

        if best_state is None:
            raise RuntimeError("Training finished without producing a checkpoint")

        self.model.load_state_dict(best_state)
        if self.verbose:
            logger.info(
                "{}fold done  best_val={:.6f}  validated_until_epoch={}  final_task={:.6f}",
                self.log_prefix,
                best_metric,
                last_validated_epoch,
                train_task_losses[-1],
            )
        return TrainingResult(
            model=self.model,
            train_losses=train_losses,
            val_losses=val_losses,
            final_train_task_loss=train_task_losses[-1],
            final_val_loss=best_metric,
        )


def extract_features_from_indices(
    model: CAE,
    dataset: Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    indices: np.ndarray,
    batch_size: int = AE_TRAIN_CONFIG.feature_batch_size,
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    loader = DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=False,
    )
    features: list[np.ndarray] = []

    with torch.no_grad():
        for x_batch, _y_batch, _subjects in loader:
            encoded = model(x_batch.to(device))
            features.append(encoded.cpu().numpy())

    return np.vstack(features)


def sloo_ae_features(
    dataset_name: str,
    ae_type: str,
    latent_dim: int = AE_MODEL_CONFIG.latent_dim,
    freq_bins: int = AE_MODEL_CONFIG.freq_bins,
    time_bins: int = AE_MODEL_CONFIG.time_bins,
    epochs: int = AE_TRAIN_CONFIG.epochs,
    batch_size: int = AE_TRAIN_CONFIG.batch_size,
    lr: float = AE_TRAIN_CONFIG.learning_rate,
    scheduler_name: str = AE_SCHEDULER_CONFIG.name,
    scheduler_kwargs: dict[str, Any] | None = None,
    preload_to_memory: bool = AE_TRAIN_CONFIG.preload_to_memory,
    num_workers: int = AE_TRAIN_CONFIG.num_workers,
    use_amp: bool = AE_TRAIN_CONFIG.use_amp,
    overwrite: bool = False,
    trial: bool = False,
) -> np.ndarray:
    final_feature_path = sloo_feature_path(dataset_name, ae_type, trial=trial)
    if final_feature_path.exists() and not overwrite:
        logger.info(
            "[SLOO-AE] Reusing existing feature file  dataset={}  ae_type={}  path={}",
            dataset_name,
            ae_type,
            final_feature_path,
        )
        return np.load(final_feature_path).astype(np.float32)

    if overwrite and final_feature_path.exists():
        logger.info(
            "[SLOO-AE] Overwrite enabled, removing existing feature file  dataset={}  ae_type={}  path={}",
            dataset_name,
            ae_type,
            final_feature_path,
        )
        final_feature_path.unlink()

    dataset = load_processed_torch_dataset(dataset_name, preload_to_memory=preload_to_memory)
    unique_subjects = sorted(np.unique(dataset.subjects))
    features_out = np.zeros((len(dataset), latent_dim), dtype=np.float32)
    channels = dataset.sample_shape[0]

    logger.info(
        "[SLOO-AE] {} / {}  subjects={}  windows={}  channels={}",
        ae_type,
        dataset_name,
        len(unique_subjects),
        len(dataset),
        channels,
    )

    for fold_index, test_subject in enumerate(unique_subjects, start=1):
        train_indices = np.where(dataset.subjects != test_subject)[0]
        test_indices = np.where(dataset.subjects == test_subject)[0]
        fold_cache_path = sloo_fold_cache_path(dataset_name, ae_type, int(test_subject), trial=trial)

        if fold_cache_path.exists() and not overwrite:
            cached_indices, cached_features = load_sloo_fold_cache(fold_cache_path)
            if np.array_equal(cached_indices, test_indices):
                features_out[test_indices] = cached_features
                logger.info(
                    "[SLOO-AE] Cache hit  {} / {}  fold {}/{}  test_subj={}  path={}",
                    ae_type,
                    dataset_name,
                    fold_index,
                    len(unique_subjects),
                    int(test_subject),
                    fold_cache_path,
                )
                continue
            logger.warning(
                "[SLOO-AE] Cache mismatch, recomputing  {} / {}  test_subj={}  path={}",
                ae_type,
                dataset_name,
                int(test_subject),
                fold_cache_path,
            )
        elif overwrite and fold_cache_path.exists():
            fold_cache_path.unlink()

        set_global_seed(RANDOM_SEED)
        model = CAE(
            channels=channels,
            freq_bins=freq_bins,
            time_bins=time_bins,
            latent_dim=latent_dim,
            num_subjects=len(unique_subjects),
            grl_alpha=AE_TRAIN_CONFIG.grl_alpha,
        )
        trainer = train(
            model=model,
            dataset=dataset,
            ae_type=ae_type,
            batch_size=batch_size,
            lr=lr,
            epochs=epochs,
            scheduler_name=scheduler_name,
            scheduler_kwargs=scheduler_kwargs,
            validation_frequency=AE_TRAIN_CONFIG.validation_frequency,
            use_aux_labels=True,
            verbose=True,
            num_workers=num_workers,
            use_amp=use_amp,
            log_prefix=(
                f"[{dataset_name}/{ae_type} fold {fold_index}/{len(unique_subjects)} "
                f"subj {int(test_subject)}] "
            ),
        )
        result = trainer.train(indices=train_indices)

        features_out[test_indices] = extract_features_from_indices(
            result.model,
            dataset,
            test_indices,
        )
        save_sloo_fold_cache(
            fold_cache_path,
            dataset_name=dataset_name,
            ae_type=ae_type,
            subject_id=int(test_subject),
            test_indices=test_indices,
            features=features_out[test_indices],
        )
    dataset.close()
    return features_out


def build_feature_dict(
    dataset_names: list[str],
    ae_types: list[str],
    *,
    latent_dim: int = AE_MODEL_CONFIG.latent_dim,
    freq_bins: int = AE_MODEL_CONFIG.freq_bins,
    time_bins: int = AE_MODEL_CONFIG.time_bins,
    epochs: int = AE_TRAIN_CONFIG.epochs,
    batch_size: int = AE_TRAIN_CONFIG.batch_size,
    lr: float = AE_TRAIN_CONFIG.learning_rate,
    scheduler_name: str = AE_SCHEDULER_CONFIG.name,
    scheduler_kwargs: dict[str, Any] | None = None,
    preload_to_memory: bool = AE_TRAIN_CONFIG.preload_to_memory,
    num_workers: int = AE_TRAIN_CONFIG.num_workers,
    use_amp: bool = AE_TRAIN_CONFIG.use_amp,
    overwrite: bool = False,
    trial: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    features_dict = {dataset_name: {} for dataset_name in dataset_names}

    for dataset_name in dataset_names:
        dataset = load_processed_torch_dataset(dataset_name, preload_to_memory=preload_to_memory)
        logger.info("{}", "=" * 70)
        logger.info(
            "{}  channels={}  freq={}  time={}  windows={}",
            dataset_name,
            dataset.sample_shape[0],
            dataset.sample_shape[1],
            dataset.sample_shape[2],
            len(dataset),
        )
        logger.info("{}", "=" * 70)
        dataset.close()

        for ae_type in ae_types:
            logger.info("{}", "-" * 60)
            logger.info("SLOO-AE  {} / {}", ae_type, dataset_name)
            logger.info("{}", "-" * 60)

            features = sloo_ae_features(
                dataset_name=dataset_name,
                ae_type=ae_type,
                latent_dim=latent_dim,
                freq_bins=freq_bins,
                time_bins=time_bins,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                scheduler_name=scheduler_name,
                scheduler_kwargs=scheduler_kwargs,
                preload_to_memory=preload_to_memory,
                num_workers=num_workers,
                use_amp=use_amp,
                overwrite=overwrite,
                trial=trial,
            )
            features_dict[dataset_name][ae_type] = features
            save_sloo_features(
                sloo_feature_path(dataset_name, ae_type, trial=trial),
                features,
                dataset_name=dataset_name,
                ae_type=ae_type,
            )

    return features_dict


def main() -> None:
    configure_logger()
    args = parse_args()

    if args.trial:
        args.mode = "sloo"
        args.overwrite = True
        logger.info("Trial mode enabled: forcing SLOO + overwrite + CAE only across all datasets")

    dataset_names = [args.dataset] if args.mode == "train" and not args.trial else ["dataset1", "dataset2", "dataset3"]
    ae_types = ["CAE"] if args.trial else AE_TRAIN_CONFIG.ae_types
    if args.prepare_if_missing:
        ensure_processed_inputs(dataset_names)

    set_global_seed(RANDOM_SEED)

    if args.mode == "train":
        dataset = load_processed_torch_dataset(args.dataset, preload_to_memory=args.preload_to_memory)
        try:
            logger.info(
                "Starting train mode  dataset={}  ae_type={}  epochs={}  batch_size={}  lr={}",
                args.dataset,
                args.ae_type,
                args.epochs,
                args.batch_size,
                args.lr,
            )
            logger.info(
                "Input pipeline  preload_to_memory={}  num_workers={}  amp={}",
                args.preload_to_memory,
                args.num_workers,
                args.amp,
            )
            model = CAE(
                channels=dataset.sample_shape[0],
                freq_bins=dataset.sample_shape[1],
                time_bins=dataset.sample_shape[2],
                latent_dim=AE_MODEL_CONFIG.latent_dim,
                num_subjects=len(np.unique(dataset.subjects)),
                grl_alpha=AE_TRAIN_CONFIG.grl_alpha,
            )
            trainer = train(
                model=model,
                dataset=dataset,
                ae_type=args.ae_type,
                batch_size=args.batch_size,
                lr=args.lr,
                epochs=args.epochs,
                scheduler_name=AE_SCHEDULER_CONFIG.name,
                scheduler_kwargs=default_scheduler_kwargs(),
                validation_frequency=AE_TRAIN_CONFIG.validation_frequency,
                use_aux_labels=True,
                verbose=True,
                num_workers=args.num_workers,
                use_amp=args.amp,
            )
            result = trainer.train()
            ckpt_path = checkpoint_path(args.dataset, args.ae_type)
            save_checkpoint(
                ckpt_path,
                result.model,
                dataset_name=args.dataset,
                ae_type=args.ae_type,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                final_train_task_loss=result.final_train_task_loss,
                final_val_loss=result.final_val_loss,
            )
            logger.success(
                "Training finished  dataset={}  ae_type={}  task={:.6f}  val={:.6f}  checkpoint={}",
                args.dataset,
                args.ae_type,
                result.final_train_task_loss,
                result.final_val_loss,
                ckpt_path,
            )
        finally:
            dataset.close()
        return

    if args.mode == "train-all":
        logger.info(
            "Starting train-all mode  datasets={}  ae_types={}  epochs={}  batch_size={}  lr={}",
            ",".join(dataset_names),
            ",".join(ae_types),
            args.epochs,
            args.batch_size,
            args.lr,
        )
        logger.info(
            "Input pipeline  preload_to_memory={}  num_workers={}  amp={}",
            args.preload_to_memory,
            args.num_workers,
            args.amp,
        )
        for dataset_name in dataset_names:
            dataset = load_processed_torch_dataset(dataset_name, preload_to_memory=args.preload_to_memory)
            try:
                for ae_type in ae_types:
                    logger.info("{}", "=" * 75)
                    logger.info("Train-all job  dataset={}  ae_type={}", dataset_name, ae_type)
                    logger.info("{}", "=" * 75)
                    model = CAE(
                        channels=dataset.sample_shape[0],
                        freq_bins=dataset.sample_shape[1],
                        time_bins=dataset.sample_shape[2],
                        latent_dim=AE_MODEL_CONFIG.latent_dim,
                        num_subjects=len(np.unique(dataset.subjects)),
                        grl_alpha=AE_TRAIN_CONFIG.grl_alpha,
                    )
                    trainer = train(
                        model=model,
                        dataset=dataset,
                        ae_type=ae_type,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        epochs=args.epochs,
                        scheduler_name=AE_SCHEDULER_CONFIG.name,
                        scheduler_kwargs=default_scheduler_kwargs(),
                        validation_frequency=AE_TRAIN_CONFIG.validation_frequency,
                        use_aux_labels=True,
                        verbose=True,
                        num_workers=args.num_workers,
                        use_amp=args.amp,
                    )
                    result = trainer.train()
                    ckpt_path = checkpoint_path(dataset_name, ae_type)
                    save_checkpoint(
                        ckpt_path,
                        result.model,
                        dataset_name=dataset_name,
                        ae_type=ae_type,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        final_train_task_loss=result.final_train_task_loss,
                        final_val_loss=result.final_val_loss,
                    )
                    logger.success(
                        "Saved checkpoint  dataset={}  ae_type={}  task={:.6f}  val={:.6f}  checkpoint={}",
                        dataset_name,
                        ae_type,
                        result.final_train_task_loss,
                        result.final_val_loss,
                        ckpt_path,
                    )
            finally:
                dataset.close()
        logger.success("Train-all mode finished")
        return

    logger.info("Starting SLOO feature extraction for all datasets and AE types")
    build_feature_dict(
        dataset_names=dataset_names,
        ae_types=ae_types,
        latent_dim=AE_MODEL_CONFIG.latent_dim,
        freq_bins=AE_MODEL_CONFIG.freq_bins,
        time_bins=AE_MODEL_CONFIG.time_bins,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        scheduler_name=AE_SCHEDULER_CONFIG.name,
        scheduler_kwargs=default_scheduler_kwargs(),
        preload_to_memory=args.preload_to_memory,
        num_workers=args.num_workers,
        use_amp=args.amp,
        overwrite=args.overwrite,
        trial=args.trial,
    )
    clear_feature_cache(trial=args.trial)
    logger.success("SLOO feature extraction finished; cleared fold cache")


if __name__ == "__main__":
    main()
