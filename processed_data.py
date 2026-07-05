from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


def _config_path() -> Path:
    return Path(__file__).resolve().with_name("config.ini")


def _load_config() -> configparser.ConfigParser:
    config = configparser.ConfigParser()
    config.read(_config_path())
    return config


CONFIG = _load_config()
PROCESSED_ROOT = Path(CONFIG.get("processed", "root_dir"))
PROCESSED_FILES = {
    "dataset1": CONFIG.get("processed", "dataset1_file"),
    "dataset2": CONFIG.get("processed", "dataset2_file"),
    "dataset3": CONFIG.get("processed", "dataset3_file"),
}
X_CHUNK_WINDOWS = CONFIG.getint("processed", "x_chunk_windows")
Y_CHUNK_SIZE = CONFIG.getint("processed", "y_chunk_size")
COMPRESSION = CONFIG.get("processed", "compression")
COMPRESSION_LEVEL = CONFIG.getint("processed", "compression_level")


@dataclass(frozen=True)
class ProcessedDataset:
    X: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    freqs: np.ndarray
    times: np.ndarray


@dataclass(frozen=True)
class SubjectIndex:
    subject_ids: np.ndarray
    offsets: np.ndarray
    counts: np.ndarray


@dataclass(frozen=True)
class AllProcessedDatasets:
    dataset1: ProcessedDataset
    dataset2: ProcessedDataset
    dataset3: ProcessedDataset


def processed_root_dir() -> Path:
    if PROCESSED_ROOT.is_absolute():
        return PROCESSED_ROOT
    return Path(__file__).resolve().parent / PROCESSED_ROOT


def ensure_processed_dir() -> Path:
    root = processed_root_dir()
    root.mkdir(parents=True, exist_ok=True)
    return root


def processed_file_path(dataset_name: str) -> Path:
    dataset_key = dataset_name.lower()
    if dataset_key not in PROCESSED_FILES:
        raise ValueError(f"Unsupported dataset name: {dataset_name}")
    return ensure_processed_dir() / PROCESSED_FILES[dataset_key]


def save_processed_dataset(dataset_name: str, dataset: ProcessedDataset) -> Path:
    path = processed_file_path(dataset_name)
    n_windows, n_channels, n_freqs, n_times = dataset.X.shape
    x_chunk_windows = min(max(1, X_CHUNK_WINDOWS), n_windows)
    y_chunk_size = min(max(1, Y_CHUNK_SIZE), len(dataset.y))
    subject_ids, offsets, counts = build_subject_index(dataset.subjects)

    with h5py.File(path, "w") as handle:
        handle.attrs["dataset_name"] = dataset_name
        handle.create_dataset(
            "X",
            data=dataset.X,
            chunks=(x_chunk_windows, n_channels, n_freqs, n_times),
            compression=COMPRESSION,
            compression_opts=COMPRESSION_LEVEL,
        )
        handle.create_dataset(
            "y",
            data=dataset.y,
            chunks=(y_chunk_size,),
            compression=COMPRESSION,
            compression_opts=COMPRESSION_LEVEL,
        )
        handle.create_dataset(
            "subjects",
            data=dataset.subjects,
            chunks=(y_chunk_size,),
            compression=COMPRESSION,
            compression_opts=COMPRESSION_LEVEL,
        )
        handle.create_dataset("freqs", data=dataset.freqs)
        handle.create_dataset("times", data=dataset.times)
        handle.create_dataset("subject_ids", data=subject_ids)
        handle.create_dataset("subject_offsets", data=offsets)
        handle.create_dataset("subject_counts", data=counts)
    return path


def load_processed_dataset(dataset_name: str) -> ProcessedDataset:
    path = processed_file_path(dataset_name)
    if not path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {path}")

    with h5py.File(path, "r") as handle:
        return ProcessedDataset(
            X=handle["X"][:],
            y=handle["y"][:],
            subjects=handle["subjects"][:],
            freqs=handle["freqs"][:],
            times=handle["times"][:],
        )


def load_subject_index(dataset_name: str) -> SubjectIndex:
    path = processed_file_path(dataset_name)
    if not path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {path}")

    with h5py.File(path, "r") as handle:
        return SubjectIndex(
            subject_ids=handle["subject_ids"][:],
            offsets=handle["subject_offsets"][:],
            counts=handle["subject_counts"][:],
        )


def build_subject_index(subjects: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    subject_ids, offsets, counts = np.unique(subjects, return_index=True, return_counts=True)
    order = np.argsort(offsets)
    return subject_ids[order], offsets[order], counts[order]


def load_all_processed_datasets() -> AllProcessedDatasets:
    return AllProcessedDatasets(
        dataset1=load_processed_dataset("dataset1"),
        dataset2=load_processed_dataset("dataset2"),
        dataset3=load_processed_dataset("dataset3"),
    )
