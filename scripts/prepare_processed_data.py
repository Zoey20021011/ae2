from __future__ import annotations

import argparse

from dataPreprocess import prepare_processed_datasets
from processed_data import processed_file_path
from scripts.download_data import STEW_FOLDER_URL, prepare_local_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare windowed, STFT, normalized EEG arrays into data/processed.",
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
        help="Optional local directory containing STEW .txt files.",
    )
    parser.add_argument(
        "--stew-folder-url",
        default=STEW_FOLDER_URL or None,
        help="Optional Google Drive folder URL for the STEW dataset.",
    )
    args = parser.parse_args()

    prepared = prepare_local_data(
        base_dir=args.base_dir,
        force_download=args.force_download,
        stew_source_dir=args.stew_source_dir,
        stew_folder_url=args.stew_folder_url,
    )

    processed = prepare_processed_datasets(
        d1_files=prepared.d1_files,
        d2_dir=str(prepared.d2_dir),
        d3_dir=str(prepared.dataset3_path),
        selected_subjects_d1_str=prepared.selected_subjects_d1_str,
        selected_subjects_d2=prepared.selected_subjects_d2,
        selected_subjects_d3=prepared.selected_subjects_d3,
        save=True,
    )

    for dataset_name, dataset in [
        ("dataset1", processed.dataset1),
        ("dataset2", processed.dataset2),
        ("dataset3", processed.dataset3),
    ]:
        print(f"Saved {dataset_name} -> {processed_file_path(dataset_name)}")
        print(
            f"  X: {dataset.X.shape}  y: {dataset.y.shape}  subjects: {dataset.subjects.shape}"
        )


if __name__ == "__main__":
    main()
