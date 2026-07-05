from __future__ import annotations

import configparser
import os
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy.io import loadmat

from processed_data import AllProcessedDatasets, ProcessedDataset, save_processed_dataset


def _config_path() -> Path:
    return Path(__file__).resolve().with_name("config.ini")


def _load_config() -> configparser.ConfigParser:
    config = configparser.ConfigParser()
    config.read(_config_path())
    return config


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_band(value: str) -> tuple[int, int]:
    low, high = _split_csv(value)
    return int(low), int(high)


CONFIG = _load_config()

RANDOM_SEED = CONFIG.getint("general", "random_seed")

SR_TARGET = CONFIG.getint("window", "sampling_rate_hz")
WINDOW_SEC = CONFIG.getint("window", "window_seconds")
WINDOW_SAMPLES = SR_TARGET * WINDOW_SEC

FS = CONFIG.getint("stft", "fs")
NPERSEG = CONFIG.getint("stft", "nperseg")
NOVERLAP = CONFIG.getint("stft", "noverlap")
TIME_BINS = CONFIG.getint("stft", "time_bins")
N_STATS = CONFIG.getint("stft", "n_stats")

FREQ_BANDS = {
    name: _parse_band(value) for name, value in CONFIG.items("freq_bands")
}

D1_SR_ORIG = CONFIG.getint("dataset1", "original_sampling_rate_hz")
D1_DURATION_S = CONFIG.getint("dataset1", "duration_seconds")
D1_WINDOWS_PER_FILE = CONFIG.getint("dataset1", "windows_per_file")
D1_FOCUS_LABEL_SUFFIX = CONFIG.getint("dataset1", "focus_label_suffix")
D1_REST_LABEL_SUFFIX = CONFIG.getint("dataset1", "rest_label_suffix")
D1_CHANNELS = _split_csv(CONFIG.get("dataset1", "channels"))

D2_DURATION_MIN = CONFIG.getint("dataset2", "duration_minutes")
D2_FOCUS_MIN = CONFIG.getint("dataset2", "focus_minutes")
D2_EEG_CHANNELS = _split_csv(CONFIG.get("dataset2", "eeg_channels"))
D2_ALL_COLUMNS = _split_csv(CONFIG.get("dataset2", "all_columns"))

D3_HIGH_FOCUS_SUFFIX = CONFIG.get("dataset3", "high_focus_suffix")
D3_LOW_FOCUS_SUFFIX = CONFIG.get("dataset3", "low_focus_suffix")
D3_HIGH_FOCUS_LABEL = CONFIG.getint("dataset3", "high_focus_label")
D3_LOW_FOCUS_LABEL = CONFIG.getint("dataset3", "low_focus_label")
D3_CHANNELS = _split_csv(CONFIG.get("dataset3", "channels"))


@dataclass(frozen=True)
class WindowedDataset:
    X: np.ndarray
    y: np.ndarray
    subjects: np.ndarray


@dataclass(frozen=True)
class AllWindowedDatasets:
    dataset1: WindowedDataset
    dataset2: WindowedDataset
    dataset3: WindowedDataset


def load_d1(edf_files: list[str], target_subjects: list[str]) -> dict[str, np.ndarray]:
    """Load Dataset 1, select channels, and downsample from 500 Hz to 128 Hz."""
    sr_orig = D1_SR_ORIG
    duration_s = D1_DURATION_S
    target_len = sr_orig * duration_s + 1

    data_dict: dict[str, np.ndarray] = {}
    for file_path in edf_files:
        filename = os.path.basename(file_path)
        if not any(f"Subject{subject}_" in filename for subject in target_subjects):
            continue

        try:
            raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
            raw.pick([ch for ch in raw.ch_names for target in D1_CHANNELS if target in ch])

            data = np.asarray(raw.get_data()).T
            if data.shape[0] >= target_len:
                data = data[:target_len]
            else:
                pad_len = target_len - data.shape[0]
                data = np.vstack([data, np.tile(data[-1:], (pad_len, 1))])

            ratio = sr_orig / SR_TARGET
            indices = np.round(np.arange(duration_s * SR_TARGET) * ratio).astype(int)
            indices = np.clip(indices, 0, data.shape[0] - 1)
            data = data[indices]

            key = filename.replace("Subject", "record").replace(".edf", "")
            data_dict[key] = data
        except Exception as exc:
            print(f"  failed Dataset1 file {filename}: {exc}")

    return data_dict


def window_d1(data_dict: dict[str, np.ndarray]) -> WindowedDataset:
    """Window Dataset 1 so each 60-second file yields 8 windows."""
    total_samples = SR_TARGET * D1_DURATION_S
    stride = (total_samples - WINDOW_SAMPLES) // (D1_WINDOWS_PER_FILE - 1)

    X: list[np.ndarray] = []
    y: list[int] = []
    subjects: list[int] = []
    for key, data in data_dict.items():
        parts = key.split("_")
        subject_id = int(parts[0].replace("record", ""))
        label = 1 if int(parts[1]) == D1_FOCUS_LABEL_SUFFIX else 0
        for index in range(D1_WINDOWS_PER_FILE):
            start = index * stride
            stop = start + WINDOW_SAMPLES
            if stop <= data.shape[0]:
                X.append(data[start:stop])
                y.append(label)
                subjects.append(subject_id)

    return WindowedDataset(np.array(X), np.array(y), np.array(subjects))


def load_d2(data_dir: str, selected_subjects: list[int]) -> pd.DataFrame:
    """Load Dataset 2 from MAT files and derive 10min/10min labels."""
    max_samples = SR_TARGET * 60 * D2_DURATION_MIN
    focus_samples = SR_TARGET * 60 * D2_FOCUS_MIN

    rows: list[pd.DataFrame] = []
    for subject in selected_subjects:
        file_path = os.path.join(data_dir, f"eeg_record{subject}.mat")
        if not os.path.exists(file_path):
            print(f"  missing Dataset2 file, skipping: eeg_record{subject}.mat")
            continue

        try:
            mat = loadmat(file_path)
            arr = mat["o"][0, 0]["data"] if "o" in mat else mat.get("data")
            if arr is None:
                raise ValueError("missing data field")

            arr = arr[:max_samples]
            if arr.shape[1] <= len(D2_ALL_COLUMNS):
                columns = D2_ALL_COLUMNS[: arr.shape[1]]
            else:
                extra_cols = [f"EXTRA_{i}" for i in range(len(D2_ALL_COLUMNS), arr.shape[1])]
                columns = D2_ALL_COLUMNS + extra_cols

            df = pd.DataFrame(arr, columns=columns)
            df["subject_id"] = subject
            df["label"] = (df.index >= focus_samples).astype(int)
            rows.append(df)
        except Exception as exc:
            print(f"  failed Dataset2 file eeg_record{subject}.mat: {exc}")

    if not rows:
        raise ValueError("Dataset2 produced no rows; check local data files and selected subjects")

    df_all = pd.concat(rows, ignore_index=True)
    return pd.DataFrame(df_all[D2_EEG_CHANNELS + ["subject_id", "label"]])


def window_d2(df: pd.DataFrame) -> WindowedDataset:
    """Window Dataset 2 without overlap using majority-vote labels."""
    X: list[np.ndarray] = []
    y: list[int] = []
    subjects: list[int] = []
    for subject_id, group in df.groupby("subject_id"):
        subject_int = int(np.asarray(subject_id).item())
        data = group[D2_EEG_CHANNELS].to_numpy()
        labels = group["label"].to_numpy(dtype=int)
        for start in range(0, len(data) - WINDOW_SAMPLES + 1, WINDOW_SAMPLES):
            stop = start + WINDOW_SAMPLES
            window_labels = labels[start:stop]
            X.append(data[start:stop])
            y.append(int(window_labels[np.argmax(np.bincount(window_labels))]))
            subjects.append(subject_int)

    return WindowedDataset(np.array(X), np.array(y), np.array(subjects))


def load_d3(data_dir: str, selected_subjects: list[int]) -> list[dict[str, np.ndarray | int | str]]:
    """Load STEW text files with hi/lo labels."""
    records: list[dict[str, np.ndarray | int | str]] = []
    for subject in selected_subjects:
        for suffix, label in [
            (D3_HIGH_FOCUS_SUFFIX, D3_HIGH_FOCUS_LABEL),
            (D3_LOW_FOCUS_SUFFIX, D3_LOW_FOCUS_LABEL),
        ]:
            file_path = os.path.join(data_dir, f"sub{subject:02d}_{suffix}.txt")
            if not os.path.exists(file_path):
                print(f"  missing Dataset3 file, skipping: sub{subject:02d}_{suffix}.txt")
                continue

            try:
                data = np.loadtxt(file_path)
                if data.ndim == 1:
                    data = data.reshape(-1, 1)
                records.append(
                    {
                        "data": data,
                        "label": label,
                        "subject_id": subject,
                        "filename": f"sub{subject:02d}_{suffix}.txt",
                    }
                )
            except Exception as exc:
                print(f"  failed Dataset3 file sub{subject:02d}_{suffix}.txt: {exc}")

    return records


def window_d3(records: list[dict[str, np.ndarray | int | str]]) -> WindowedDataset:
    """Window Dataset 3 without overlap."""
    X: list[np.ndarray] = []
    y: list[int] = []
    subjects: list[int] = []
    for record in records:
        data = record["data"]
        if not isinstance(data, np.ndarray):
            raise TypeError("Dataset3 record data must be a NumPy array")

        label = int(record["label"])
        subject_id = int(record["subject_id"])
        for start in range(0, data.shape[0] - WINDOW_SAMPLES + 1, WINDOW_SAMPLES):
            stop = start + WINDOW_SAMPLES
            X.append(data[start:stop])
            y.append(label)
            subjects.append(subject_id)

    return WindowedDataset(np.array(X), np.array(y), np.array(subjects))


def prepare_windowed_datasets(
    d1_files: list[str],
    d2_dir: str,
    d3_dir: str,
    selected_subjects_d1_str: list[str],
    selected_subjects_d2: list[int],
    selected_subjects_d3: list[int],
) -> AllWindowedDatasets:
    dataset1 = window_d1(load_d1(d1_files, selected_subjects_d1_str))
    dataset2 = window_d2(load_d2(d2_dir, selected_subjects_d2))
    dataset3 = window_d3(load_d3(d3_dir, selected_subjects_d3))
    return AllWindowedDatasets(dataset1=dataset1, dataset2=dataset2, dataset3=dataset3)


def print_window_stats(dataset: WindowedDataset, label: str, channels: list[str]) -> None:
    print(f"\n-- {label} --")
    print(f"  Channels ({dataset.X.shape[2]}): {channels}")
    print(f"  Window size : {dataset.X.shape[1]} samples ({WINDOW_SEC}s @ {SR_TARGET}Hz)")
    print(f"  Label 0 : {(dataset.y == 0).sum()} windows")
    print(f"  Label 1 : {(dataset.y == 1).sum()} windows")
    print(f"  X shape : {dataset.X.shape}   y: {dataset.y.shape}")


def apply_stft(
    X: np.ndarray,
    fs: int = FS,
    nperseg: int = NPERSEG,
    noverlap: int = NOVERLAP,
    time_bins: int = TIME_BINS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert windowed EEG into magnitude STFT features."""
    n_windows, _, n_channels = X.shape
    results: list[np.ndarray] = []
    freqs = np.array([])
    times = np.array([])
    for window_index in range(n_windows):
        channel_stfts: list[np.ndarray] = []
        for channel_index in range(n_channels):
            freqs, times, zxx = signal.stft(
                X[window_index, :, channel_index],
                fs=fs,
                nperseg=nperseg,
                noverlap=noverlap,
            )
            channel_stfts.append(np.abs(zxx)[:, :time_bins])
        results.append(np.array(channel_stfts))

    return np.array(results), freqs, times[:time_bins]


def subject_wise_standardize(X_stft: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    """Apply z-score normalization independently per subject across windows."""
    X_norm = X_stft.copy().astype(np.float64)
    _, n_channels, n_freqs, n_times = X_stft.shape
    flat_size = n_channels * n_freqs * n_times

    for subject in np.unique(subjects):
        mask = subjects == subject
        flat = X_norm[mask].reshape(-1, flat_size)
        mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        std[std == 0] = 1.0
        standardized = (flat - mean) / std
        X_norm[mask] = standardized.reshape(-1, n_channels, n_freqs, n_times)

    return X_norm


def print_stft_stats(X_stft: np.ndarray, label: str, subjects: np.ndarray) -> None:
    first_subject = subjects[0]
    data = X_stft[subjects == first_subject]
    _, n_channels, n_freqs, n_times = X_stft.shape
    print(
        f"  [{label}] spectrogram shape per window: "
        f"(channels={n_channels}, freqs={n_freqs}, time_bins={n_times})"
    )
    print(
        f"  [{label}] subject {first_subject:02d} "
        f"min={data.min():.4f} max={data.max():.4f} "
        f"mean={data.mean():.4f} std={data.std():.4f}"
    )


def print_norm_stats(X_norm: np.ndarray, label: str, subjects: np.ndarray) -> None:
    first_subject = subjects[0]
    data = X_norm[subjects == first_subject]
    print(
        f"  [{label}] subject {first_subject:02d} "
        f"min={data.min():.4f} max={data.max():.4f} "
        f"mean={data.mean():.4f} std={data.std():.4f}"
    )


def build_processed_dataset(windowed: WindowedDataset) -> ProcessedDataset:
    X_stft, freqs, times = apply_stft(windowed.X)
    X_norm = subject_wise_standardize(X_stft, windowed.subjects).astype(np.float32)
    return ProcessedDataset(
        X=X_norm,
        y=windowed.y.astype(np.int64),
        subjects=windowed.subjects.astype(np.int64),
        freqs=freqs.astype(np.float32),
        times=times.astype(np.float32),
    )
def prepare_processed_datasets(
    d1_files: list[str],
    d2_dir: str,
    d3_dir: str,
    selected_subjects_d1_str: list[str],
    selected_subjects_d2: list[int],
    selected_subjects_d3: list[int],
    save: bool = True,
) -> AllProcessedDatasets:
    windowed = prepare_windowed_datasets(
        d1_files=d1_files,
        d2_dir=d2_dir,
        d3_dir=d3_dir,
        selected_subjects_d1_str=selected_subjects_d1_str,
        selected_subjects_d2=selected_subjects_d2,
        selected_subjects_d3=selected_subjects_d3,
    )

    processed = AllProcessedDatasets(
        dataset1=build_processed_dataset(windowed.dataset1),
        dataset2=build_processed_dataset(windowed.dataset2),
        dataset3=build_processed_dataset(windowed.dataset3),
    )

    if save:
        save_processed_dataset("dataset1", processed.dataset1)
        save_processed_dataset("dataset2", processed.dataset2)
        save_processed_dataset("dataset3", processed.dataset3)

    return processed
