from __future__ import annotations

import argparse
import configparser
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader, TensorDataset

from model import CAE
from processed_data import load_processed_dataset


def config_path() -> Path:
    return Path(__file__).resolve().with_name("config.ini")


def load_config() -> configparser.ConfigParser:
    config = configparser.ConfigParser()
    config.read(config_path())
    return config


CONFIG = load_config()
CHECKPOINT_DIR = Path(CONFIG.get("checkpoint", "dir"))
FEATURE_DIR = Path(CONFIG.get("features", "dir"))
DEFAULT_BATCH_SIZE = CONFIG.getint("features", "infer_batch_size")
DATASET_CHOICES = ["dataset1", "dataset2", "dataset3"]
AE_CHOICES = [item.strip() for item in CONFIG.get("ae_train", "ae_types").split(",") if item.strip()]


def configure_logger() -> None:
    logger.remove()
    logger.add(
        lambda message: print(message, end=""),
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )


def repo_root() -> Path:
    return Path(__file__).resolve().parent


def resolve_dir(path_str: Path) -> Path:
    if path_str.is_absolute():
        return path_str
    return repo_root() / path_str


def checkpoint_dir() -> Path:
    return resolve_dir(CHECKPOINT_DIR)


def feature_dir() -> Path:
    path = resolve_dir(FEATURE_DIR)
    path.mkdir(parents=True, exist_ok=True)
    return path


def trial_feature_dir() -> Path:
    path = feature_dir() / "trial"
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_checkpoint_path(dataset_name: str, ae_type: str) -> Path:
    return checkpoint_dir() / f"{dataset_name}_{ae_type.lower()}_best.pt"


def default_feature_path(dataset_name: str, ae_type: str) -> Path:
    return feature_dir() / f"{dataset_name}_{ae_type.lower()}_global.npy"


def trial_feature_path(dataset_name: str, ae_type: str) -> Path:
    return trial_feature_dir() / f"{dataset_name}_{ae_type.lower()}_global.npy"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Infer AE latent features from processed EEG data and checkpoints.",
    )
    parser.add_argument(
        "--dataset",
        default="dataset1",
        choices=DATASET_CHOICES,
        help="Dataset to encode in single-dataset mode.",
    )
    parser.add_argument(
        "--ae-type",
        default=CONFIG.get("ae_train", "selected_ae"),
        choices=AE_CHOICES,
        help="Autoencoder variant checkpoint to load.",
    )
    parser.add_argument(
        "--all-datasets",
        action="store_true",
        default=True,
        help="Run inference for dataset1, dataset2, and dataset3.",
    )
    parser.add_argument(
        "--single-dataset",
        action="store_false",
        dest="all_datasets",
        help="Only run the dataset selected by --dataset.",
    )
    parser.add_argument(
        "--all-ae",
        action="store_true",
        default=True,
        help="Run inference for all AE checkpoint types.",
    )
    parser.add_argument(
        "--single-ae",
        action="store_false",
        dest="all_ae",
        help="Only run the AE type selected by --ae-type.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size used during latent extraction.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Override checkpoint path for single-dataset mode.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Override feature output .npy path for single-dataset mode.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device, e.g. cuda or cpu.",
    )
    parser.add_argument(
        "--trial",
        action="store_true",
        help="Trial mode: run CAE only across all datasets and save outputs under a separate trial folder.",
    )
    return parser.parse_args()


def load_checkpoint_model(
    checkpoint_path: Path,
    dataset_name: str,
    device: torch.device,
) -> CAE:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    processed = load_processed_dataset(dataset_name)
    model = CAE(
        channels=processed.X.shape[1],
        freq_bins=processed.X.shape[2],
        time_bins=processed.X.shape[3],
        latent_dim=int(checkpoint.get("latent_dim", CONFIG.getint("ae_model", "latent_dim"))),
        num_subjects=int(checkpoint.get("num_subjects", len(np.unique(processed.subjects)))),
        grl_alpha=CONFIG.getfloat("ae_train", "grl_alpha"),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def infer_features(
    dataset_name: str,
    ae_type: str,
    checkpoint_path: Path,
    output_path: Path,
    batch_size: int,
    device: torch.device,
) -> Path:
    processed = load_processed_dataset(dataset_name)
    model = load_checkpoint_model(checkpoint_path, dataset_name, device)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(processed.X).float()),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    features: list[np.ndarray] = []
    with torch.no_grad():
        for (x_batch,) in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            latent = model.encode(x_batch)
            features.append(latent.cpu().numpy())

    feature_array = np.vstack(features).astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, feature_array)

    logger.success(
        "Saved features  dataset={}  ae_type={}  shape={}  path={}",
        dataset_name,
        ae_type,
        feature_array.shape,
        output_path,
    )
    return output_path


def main() -> None:
    configure_logger()
    args = parse_args()
    device = torch.device(args.device)

    if args.trial:
        args.all_datasets = True
        args.all_ae = False
        args.ae_type = "CAE"
        logger.info("Trial mode enabled: forcing CAE only across all datasets")

    dataset_names = DATASET_CHOICES if args.all_datasets else [args.dataset]
    ae_types = AE_CHOICES if args.all_ae else [args.ae_type]
    generated_outputs: list[tuple[str, str, Path]] = []
    logger.info(
        "Starting feature inference  ae_types={}  datasets={}  batch_size={}  device={}",
        ",".join(ae_types),
        ",".join(dataset_names),
        args.batch_size,
        device,
    )

    for ae_type in ae_types:
        for dataset_name in dataset_names:
            ckpt_path = (
                Path(args.checkpoint).expanduser().resolve()
                if args.checkpoint and not args.all_datasets and not args.all_ae
                else default_checkpoint_path(dataset_name, ae_type)
            )
            output_path = (
                Path(args.output).expanduser().resolve()
                if args.output and not args.all_datasets and not args.all_ae and not args.trial
                else (trial_feature_path(dataset_name, ae_type) if args.trial else default_feature_path(dataset_name, ae_type))
            )
            logger.info(
                "Inferring global latent features  dataset={}  ae_type={}  checkpoint={}  output={}",
                dataset_name,
                ae_type,
                ckpt_path,
                output_path,
            )
            infer_features(
                dataset_name=dataset_name,
                ae_type=ae_type,
                checkpoint_path=ckpt_path,
                output_path=output_path,
                batch_size=args.batch_size,
                device=device,
            )
            generated_outputs.append((dataset_name, ae_type, output_path))

    logger.info("{}", "=" * 70)
    logger.info("Feature inference outputs")
    logger.info("{}", "=" * 70)
    for dataset_name, ae_type, output_path in generated_outputs:
        logger.success("{} / {} -> {}", dataset_name, ae_type, output_path)


if __name__ == "__main__":
    main()
