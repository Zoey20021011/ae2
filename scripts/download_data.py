from __future__ import annotations

import argparse
import configparser
import glob
import shutil
from dataclasses import dataclass
from pathlib import Path

import gdown
import kagglehub
import numpy as np
import requests

DATASET1_HANDLE = "swapnilsafkat/eeg-during-arithmetic-task"
DATASET2_HANDLE = "inancigdem/eeg-data-for-mental-attention-state-detection"


def _config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "config.ini"


def _load_config() -> configparser.ConfigParser:
    config = configparser.ConfigParser()
    config.read(_config_path())
    return config


CONFIG = _load_config()
RANDOM_SEED = CONFIG.getint("general", "random_seed")
STEW_FOLDER_URL = CONFIG.get("dataset3", "folder_url", fallback="")


@dataclass(frozen=True)
class PreparedLocalData:
    dataset1_path: Path
    dataset2_path: Path
    dataset3_path: Path
    d1_files: list[str]
    d2_dir: Path
    d3_files: list[str]
    selected_subjects_d1: list[int]
    selected_subjects_d2: list[int]
    selected_subjects_d3: list[int]
    selected_subjects_d1_str: list[str]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def data_root(base_dir: str | Path | None = None) -> Path:
    if base_dir is None:
        return repo_root() / "data"
    return Path(base_dir).expanduser().resolve()


def _download_dataset(handle: str, output_dir: Path, force_download: bool = False) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded_path = kagglehub.dataset_download(
        handle,
        force_download=force_download,
        output_dir=str(output_dir),
    )
    return Path(downloaded_path).resolve()


def select_subjects(seed: int = RANDOM_SEED) -> tuple[list[int], list[int], list[int], list[str]]:
    rng = np.random.RandomState(seed)
    selected_subjects_d1 = sorted(rng.choice(range(0, 36), size=25, replace=False).tolist())
    selected_subjects_d2 = sorted(rng.choice(range(1, 35), size=10, replace=False).tolist())
    selected_subjects_d3 = sorted(rng.choice(range(1, 49), size=40, replace=False).tolist())
    selected_subjects_d1_str = [f"{subject:02d}" for subject in selected_subjects_d1]
    return (
        selected_subjects_d1,
        selected_subjects_d2,
        selected_subjects_d3,
        selected_subjects_d1_str,
    )


def sync_stew_data(source_dir: str | Path, target_dir: str | Path) -> list[str]:
    source_path = Path(source_dir).expanduser().resolve()
    target_path = Path(target_dir).expanduser().resolve()

    if not source_path.exists():
        raise FileNotFoundError(f"STEW source directory does not exist: {source_path}")
    if not source_path.is_dir():
        raise NotADirectoryError(f"STEW source path is not a directory: {source_path}")

    target_path.mkdir(parents=True, exist_ok=True)
    copied_files: list[str] = []
    for source_file in sorted(source_path.glob("*.txt")):
        destination = target_path / source_file.name
        shutil.copy2(source_file, destination)
        copied_files.append(str(destination))

    return copied_files


def download_stew_folder(folder_url: str, target_dir: str | Path) -> list[str]:
    target_path = Path(target_dir).expanduser().resolve()
    target_path.mkdir(parents=True, exist_ok=True)

    try:
        gdown.download_folder(
            url=folder_url,
            output=str(target_path),
            quiet=False,
            resume=True,
        )
    except Exception as exc:
        print(f"Partial gdown failure, falling back to direct file download: {exc}")

    folder_files = gdown.download_folder(
        url=folder_url,
        output=str(target_path),
        quiet=True,
        skip_download=True,
    )
    downloaded_files: list[str] = []
    for item in folder_files:
        output_path = Path(item.local_path)
        if not output_path.exists():
            url = f"https://drive.google.com/uc?id={item.id}"
            with requests.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                with output_path.open("wb") as file_handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            file_handle.write(chunk)
        downloaded_files.append(str(output_path))

    return downloaded_files


def prepare_local_data(
    base_dir: str | Path | None = None,
    force_download: bool = False,
    stew_source_dir: str | Path | None = None,
    stew_folder_url: str | None = None,
) -> PreparedLocalData:
    root = data_root(base_dir)
    kaggle_dir = root / "kaggle"
    dataset1_dir = kaggle_dir / "eeg_during_arithmetic_task"
    dataset2_dir = kaggle_dir / "eeg_attention_state_detection"
    dataset3_dir = root / "stew"
    dataset3_dir.mkdir(parents=True, exist_ok=True)

    dataset1_path = _download_dataset(DATASET1_HANDLE, dataset1_dir, force_download=force_download)
    dataset2_path = _download_dataset(DATASET2_HANDLE, dataset2_dir, force_download=force_download)
    if stew_source_dir is not None:
        sync_stew_data(stew_source_dir, dataset3_dir)
    elif stew_folder_url:
        download_stew_folder(stew_folder_url, dataset3_dir)

    d1_files = sorted(glob.glob(str(dataset1_path / "**/*.edf"), recursive=True))
    dataset2_eeg_dir = dataset2_path / "EEG Data"
    d2_dir = dataset2_eeg_dir if dataset2_eeg_dir.exists() else dataset2_path
    d3_files = sorted(glob.glob(str(dataset3_dir / "*.txt")))

    (
        selected_subjects_d1,
        selected_subjects_d2,
        selected_subjects_d3,
        selected_subjects_d1_str,
    ) = select_subjects()

    return PreparedLocalData(
        dataset1_path=dataset1_path,
        dataset2_path=dataset2_path,
        dataset3_path=dataset3_dir,
        d1_files=d1_files,
        d2_dir=d2_dir,
        d3_files=d3_files,
        selected_subjects_d1=selected_subjects_d1,
        selected_subjects_d2=selected_subjects_d2,
        selected_subjects_d3=selected_subjects_d3,
        selected_subjects_d1_str=selected_subjects_d1_str,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download notebook datasets into the local data directory.",
    )
    parser.add_argument(
        "--base-dir",
        default=None,
        help="Override the local data directory. Defaults to <repo>/data.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download Kaggle datasets even if they already exist locally.",
    )
    parser.add_argument(
        "--stew-source-dir",
        default=None,
        help="Optional local directory containing STEW `.txt` files to copy into <repo>/data/stew.",
    )
    parser.add_argument(
        "--stew-folder-url",
        default=STEW_FOLDER_URL or None,
        help="Optional Google Drive folder URL for downloading the STEW dataset.",
    )
    args = parser.parse_args()

    prepared_data = prepare_local_data(
        base_dir=args.base_dir,
        force_download=args.force_download,
        stew_source_dir=args.stew_source_dir,
        stew_folder_url=args.stew_folder_url,
    )

    print(f"Dataset1 path: {prepared_data.dataset1_path}")
    print(f"Dataset2 path: {prepared_data.dataset2_path}")
    print(f"Dataset3 path: {prepared_data.dataset3_path}")
    print(f"Dataset1 EDF files: {len(prepared_data.d1_files)}")
    print(f"Dataset2 EEG dir: {prepared_data.d2_dir}")
    print(f"Dataset3 TXT files: {len(prepared_data.d3_files)}")
    print(f"Dataset1 selected subjects: {prepared_data.selected_subjects_d1}")
    print(f"Dataset2 selected subjects: {prepared_data.selected_subjects_d2}")
    print(f"Dataset3 selected subjects: {prepared_data.selected_subjects_d3}")


if __name__ == "__main__":
    main()
