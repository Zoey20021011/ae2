from __future__ import annotations

import argparse
import configparser
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from processed_data import load_processed_dataset


CLASS_NAMES = ["Unfocus (0)", "Focus (1)"]
CM_FONT_SIZE = 14
MODEL_NAMES = ["SVM", "KNN", "RF", "MLP"]
DATASET_IDS = {"dataset1": 1, "dataset2": 2, "dataset3": 3}
SUBJECT_OFFSETS = {"dataset1": 0, "dataset2": 100, "dataset3": 200}


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    dataset_id: int
    X: np.ndarray
    y: np.ndarray
    subjects: np.ndarray


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    bundles: list[DatasetBundle]


def config_path() -> Path:
    return REPO_ROOT / "config.ini"


def load_config() -> configparser.ConfigParser:
    config = configparser.ConfigParser()
    config.read(config_path())
    return config


CONFIG = load_config()
FEATURE_DIR = Path(CONFIG.get("features", "dir"))
DEFAULT_AE_TYPES = [item.strip() for item in CONFIG.get("ae_train", "ae_types").split(",") if item.strip()]
DEFAULT_SELECTED_AE = CONFIG.get("ae_train", "selected_ae")


def repo_root() -> Path:
    return REPO_ROOT


def resolve_dir(path_str: Path) -> Path:
    if path_str.is_absolute():
        return path_str
    return repo_root() / path_str


def feature_dir() -> Path:
    return resolve_dir(FEATURE_DIR)


def trial_feature_dir() -> Path:
    return feature_dir() / "trial"


def results_root(trial: bool = False) -> Path:
    path = repo_root() / "ML" / "results" / "sloo_ml"
    if trial:
        path = path / "trial"
    path.mkdir(parents=True, exist_ok=True)
    return path


def configure_logger() -> None:
    logger.remove()
    logger.add(
        lambda message: print(message, end=""),
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Cell 5.1 Subject-LOOCV ML on precomputed AE latent features.",
    )
    parser.add_argument(
        "--ae-type",
        default=DEFAULT_SELECTED_AE,
        choices=DEFAULT_AE_TYPES,
        help="Single AE type to evaluate.",
    )
    parser.add_argument(
        "--all-ae",
        action="store_true",
        help="Evaluate CAE, CCAE, and RCAE together.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip confusion matrix PNG output.",
    )
    parser.add_argument(
        "--trial",
        action="store_true",
        help="Trial mode: evaluate CAE only using features from the separate trial folder.",
    )
    return parser.parse_args()


def feature_path(dataset_name: str, ae_type: str, trial: bool = False) -> Path:
    base_dir = trial_feature_dir() if trial else feature_dir()
    return base_dir / f"{dataset_name}_{ae_type.lower()}_sloo.npy"


def build_default_models(seed: int) -> dict[str, object]:
    return {
        "SVM": SVC(random_state=seed),
        "KNN": KNeighborsClassifier(),
        "RF": RandomForestClassifier(random_state=seed),
        "MLP": MLPClassifier(random_state=seed, max_iter=1000, early_stopping=True),
    }


def load_dataset_bundle(dataset_name: str, ae_type: str, trial: bool = False) -> DatasetBundle:
    features_path = feature_path(dataset_name, ae_type, trial=trial)
    if not features_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {features_path}. "
            f"Run `python infer4feature.py --dataset {dataset_name} --ae-type {ae_type}` first."
        )

    processed = load_processed_dataset(dataset_name)
    features = np.load(features_path).astype(np.float32)
    if len(features) != len(processed.y):
        raise ValueError(
            f"Feature/sample mismatch for {dataset_name}/{ae_type}: "
            f"features={len(features)} labels={len(processed.y)}"
        )

    return DatasetBundle(
        name=dataset_name,
        dataset_id=DATASET_IDS[dataset_name],
        X=features,
        y=processed.y.astype(np.int64),
        subjects=(processed.subjects + SUBJECT_OFFSETS[dataset_name]).astype(np.int64),
    )


def merge_datasets(bundles: list[DatasetBundle]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = np.vstack([bundle.X for bundle in bundles])
    y = np.hstack([bundle.y for bundle in bundles])
    subjects = np.hstack([bundle.subjects for bundle in bundles])
    src = np.hstack([
        np.full(len(bundle.y), bundle.dataset_id, dtype=np.int64)
        for bundle in bundles
    ])
    return X, y, subjects, src


def subject_loocv(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    src: np.ndarray,
    model,
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for test_subj in sorted(np.unique(subjects)):
        test_mask = subjects == test_subj
        train_mask = ~test_mask
        model.fit(X[train_mask], y[train_mask])
        y_pred = model.predict(X[test_mask])
        results.append(
            {
                "subject_id": int(test_subj),
                "dataset": int(src[test_mask][0]),
                "test_size": int(test_mask.sum()),
                "train_size": int(train_mask.sum()),
                "accuracy": float(accuracy_score(y[test_mask], y_pred)),
                "confusion_matrix": confusion_matrix(y[test_mask], y_pred, labels=[0, 1]),
            }
        )
    return results


def print_summary(results: list[dict[str, object]], model_name: str) -> tuple[float, float]:
    accs = [float(item["accuracy"]) for item in results]
    by_dataset: dict[int, list[float]] = {}
    for item in results:
        by_dataset.setdefault(int(item["dataset"]), []).append(float(item["accuracy"]))

    parts = [f"{model_name:4s} overall: {np.mean(accs):.4f}+-{np.std(accs):.4f}"]
    for dataset_id, ds_accs in sorted(by_dataset.items()):
        parts.append(f"D{dataset_id}: {np.mean(ds_accs):.4f}+-{np.std(ds_accs):.4f} (n={len(ds_accs)})")
    logger.info("{}", "  | ".join(parts))
    return float(np.mean(accs)), float(np.std(accs))


def build_per_subject_frame(all_results: dict[str, list[dict[str, object]]]) -> pd.DataFrame:
    rows = []
    svm_results = all_results["SVM"]
    for index, result in enumerate(svm_results):
        rows.append(
            {
                "Subject": int(result["subject_id"]),
                "Dataset": f"D{int(result['dataset'])}",
                "TestN": int(result["test_size"]),
                "TrainN": int(result["train_size"]),
                "SVM": f"{all_results['SVM'][index]['accuracy']:.4f}",
                "KNN": f"{all_results['KNN'][index]['accuracy']:.4f}",
                "RF": f"{all_results['RF'][index]['accuracy']:.4f}",
                "MLP": f"{all_results['MLP'][index]['accuracy']:.4f}",
            }
        )
    return pd.DataFrame(rows)


def aggregate_confusion_metrics(
    all_results: dict[str, list[dict[str, object]]],
) -> tuple[dict[str, tuple[np.ndarray, float]], pd.DataFrame]:
    cm_totals: dict[str, tuple[np.ndarray, float]] = {}
    rows = []
    for model_name, results in all_results.items():
        cm_total = sum((item["confusion_matrix"] for item in results), np.zeros((2, 2), dtype=np.int64))
        tn, fp = int(cm_total[0, 0]), int(cm_total[0, 1])
        fn, tp = int(cm_total[1, 0]), int(cm_total[1, 1])
        total = tp + fp + tn + fn
        acc = (tp + tn) / total if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        rows.append(
            {
                "Model": model_name,
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
                "Acc": acc,
                "Precision": precision,
                "Recall": recall,
            }
        )
        cm_totals[model_name] = (cm_total, acc)
    return cm_totals, pd.DataFrame(rows)


def plot_confusion_matrices(cm_totals: dict[str, tuple[np.ndarray, float]], title: str, output_path: Path) -> None:
    figure, axes = plt.subplots(1, len(cm_totals), figsize=(6 * len(cm_totals), 5))
    if len(cm_totals) == 1:
        axes = [axes]

    figure.suptitle(f"Aggregated Confusion Matrix - {title}", fontsize=13, fontweight="bold", y=1.02)
    for axis, (model_name, (cm_total, acc)) in zip(axes, cm_totals.items()):
        row_sums = cm_total.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_total.astype(float), row_sums, out=np.zeros_like(cm_total, dtype=float), where=row_sums != 0)
        image = axis.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        del image
        axis.set_xticks(range(2), CLASS_NAMES)
        axis.set_yticks(range(2), CLASS_NAMES)
        axis.set_title(f"{model_name}\nAcc={acc:.4f}", fontsize=11, fontweight="bold")
        axis.set_xlabel("Predicted", fontsize=9)
        axis.set_ylabel("Actual", fontsize=9)

        for i in range(2):
            for j in range(2):
                count = int(cm_total[i, j])
                pct = cm_norm[i, j] * 100
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                axis.text(
                    j,
                    i,
                    f"{count}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=CM_FONT_SIZE,
                    fontweight="bold",
                    color=color,
                )

    plt.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def make_experiments(ae_type: str, trial: bool = False) -> list[ExperimentSpec]:
    dataset1 = load_dataset_bundle("dataset1", ae_type, trial=trial)
    dataset2 = load_dataset_bundle("dataset2", ae_type, trial=trial)
    dataset3 = load_dataset_bundle("dataset3", ae_type, trial=trial)
    return [
        ExperimentSpec(name=f"{ae_type}_D1+D2", bundles=[dataset1, dataset2]),
        ExperimentSpec(name=f"{ae_type}_D1+D3", bundles=[dataset1, dataset3]),
        ExperimentSpec(name=f"{ae_type}_D2+D3", bundles=[dataset2, dataset3]),
        ExperimentSpec(name=f"{ae_type}_D1+D2+D3", bundles=[dataset1, dataset2, dataset3]),
    ]


def run_experiment(experiment: ExperimentSpec, seed: int, save_plots: bool, trial: bool = False) -> dict[str, str]:
    X_all, y_all, subjects_all, src_all = merge_datasets(experiment.bundles)
    n_subjects = len(np.unique(subjects_all))

    logger.info("{}", "=" * 75)
    logger.info("Experiment: {}  [SLOO-AE features]", experiment.name)
    logger.info("{}", "=" * 75)
    logger.info(
        "total windows={}  subjects={}  unfocus(0)={}  focus(1)={}",
        len(y_all),
        n_subjects,
        int((y_all == 0).sum()),
        int((y_all == 1).sum()),
    )
    logger.info("Subject Leave-One-Out CV")

    models = build_default_models(seed)
    means: dict[str, float] = {}
    all_results: dict[str, list[dict[str, object]]] = {}
    for model_name, model in models.items():
        result = subject_loocv(X_all, y_all, subjects_all, src_all, model)
        mean_acc, _std_acc = print_summary(result, model_name)
        means[model_name] = mean_acc
        all_results[model_name] = result

    per_subject = build_per_subject_frame(all_results)
    per_subject_path = results_root(trial=trial) / f"{experiment.name.lower()}_per_subject.csv"
    per_subject.to_csv(per_subject_path, index=False)
    logger.info("Saved per-subject table: {}", per_subject_path)

    cm_totals, cm_frame = aggregate_confusion_metrics(all_results)
    cm_path = results_root(trial=trial) / f"{experiment.name.lower()}_confusion.csv"
    cm_frame.to_csv(cm_path, index=False)
    logger.info("Saved confusion summary: {}", cm_path)

    if save_plots:
        plot_path = results_root(trial=trial) / f"{experiment.name.lower()}_cm.png"
        plot_confusion_matrices(cm_totals, experiment.name, plot_path)
        logger.info("Saved confusion plot: {}", plot_path)

    return {"Experiment": experiment.name, **{name: f"{means[name]:.4f}" for name in MODEL_NAMES}}


def main() -> None:
    configure_logger()
    args = parse_args()

    if args.trial:
        args.all_ae = False
        args.ae_type = "CAE"
        logger.info("Trial mode enabled: forcing CAE only and reading features from trial folder")

    ae_types = DEFAULT_AE_TYPES if args.all_ae else [args.ae_type]
    seed = CONFIG.getint("general", "random_seed")
    summary_rows: list[dict[str, str]] = []

    logger.info(
        "Starting SLOO ML  ae_types={}  feature_dir={}",
        ",".join(ae_types),
        trial_feature_dir() if args.trial else feature_dir(),
    )
    for ae_type in ae_types:
        for experiment in make_experiments(ae_type, trial=args.trial):
            summary_rows.append(run_experiment(experiment, seed=seed, save_plots=not args.skip_plots, trial=args.trial))

    summary_frame = pd.DataFrame(summary_rows).set_index("Experiment")
    summary_path = results_root(trial=args.trial) / "summary.csv"
    summary_frame.to_csv(summary_path)

    logger.info("{}", "=" * 75)
    logger.info("Final summary (Subject LOOCV Mean Accuracy, SLOO-AE features)")
    logger.info("{}", "=" * 75)
    logger.info("\n{}", summary_frame.to_string())
    logger.success("Saved final summary: {}", summary_path)


if __name__ == "__main__":
    main()
