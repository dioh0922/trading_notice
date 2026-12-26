from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.metrics import (
  accuracy_score,
  classification_report,
  confusion_matrix,
  f1_score,
  mean_absolute_error,
  roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder

from pipeline.config import AppConfig, load_config
from pipeline.train import build_train_eval_data

log = logging.getLogger("evaluate")


def load_ensemble_models(models_dir: Path) -> tuple[list, dict]:
  metadata_path = models_dir / "metadata.json"
  if not metadata_path.exists():
    raise FileNotFoundError(f"Metadata not found: {metadata_path}")

  with open(metadata_path, "r", encoding="utf-8") as f:
    metadata = json.load(f)

  n_folds = metadata["train_info"]["n_folds"]
  models = []
  for k in range(n_folds):
    model_path = models_dir / f"fold{k}.joblib"
    if not model_path.exists():
      raise FileNotFoundError(f"Model file not found: {model_path}")
    models.append(joblib.load(model_path))

  return models, metadata


def _build_task2_threshold_table(
  y_true: np.ndarray,
  probs: np.ndarray,
  classes: list[str],
  upper_barrier: float,
  lower_barrier: float,
) -> list[str]:
  if "upper" not in classes or "lower" not in classes:
    return []
  upper_idx = classes.index("upper")
  lower_idx = classes.index("lower")

  lines = [
    "",
    "### Upper Signal Threshold Analysis (Stock Holdout)",
    "| P(upper) >= | n_signals | coverage | upper_precision | lower_rate | expected_return |",
    "|---|---|---|---|---|---|",
  ]
  total = len(y_true)
  for thr in [0.35, 0.40, 0.45, 0.50, 0.60, 0.70]:
    mask = probs[:, upper_idx] >= thr
    n_sig = int(np.sum(mask))
    cov = n_sig / max(1, total)
    if n_sig == 0:
      lines.append(f"| {thr:.2f} | 0 | 0.0% | - | - | - |")
      continue
    sub_true = y_true[mask]
    up_prec = float(np.mean(sub_true == upper_idx))
    low_rate = float(np.mean(sub_true == lower_idx))
    exp_ret = up_prec * upper_barrier + low_rate * lower_barrier
    lines.append(
      f"| {thr:.2f} | {n_sig} | {cov * 100:.1f}% | {up_prec:.3f} | {low_rate:.3f} | {exp_ret * 100:+.2f}% |"
    )
  return lines


def generate_report_multiclass(
  task: str,
  y_true_time: np.ndarray,
  y_pred_time: np.ndarray,
  y_true_stock: np.ndarray,
  y_pred_stock: np.ndarray,
  y_prob_stock: np.ndarray,
  classes: list[str],
  config: AppConfig,
  output_path: Path,
) -> None:
  f1_time = f1_score(y_true_time, y_pred_time, average="macro", zero_division=0)
  f1_stock = f1_score(y_true_stock, y_pred_stock, average="macro", zero_division=0)
  acc_time = accuracy_score(y_true_time, y_pred_time)
  acc_stock = accuracy_score(y_true_stock, y_pred_stock)

  report_time = classification_report(
    y_true_time, y_pred_time, target_names=classes, zero_division=0
  )
  report_stock = classification_report(
    y_true_stock, y_pred_stock, target_names=classes, zero_division=0
  )
  cm_time = confusion_matrix(y_true_time, y_pred_time)
  cm_stock = confusion_matrix(y_true_stock, y_pred_stock)

  lines = [
    f"# Evaluation Report for {task}",
    "",
    "## Summary Metrics",
    "",
    "| Metric | Time Holdout | Stock Holdout | Difference (Time - Stock) |",
    "|---|---|---|---|",
    f"| Accuracy | {acc_time:.4f} | {acc_stock:.4f} | {acc_time - acc_stock:+.4f} |",
    f"| Macro F1 | {f1_time:.4f} | {f1_stock:.4f} | {f1_time - f1_stock:+.4f} |",
    "",
    "## Time Holdout",
    "### Classification Report",
    "```",
    report_time,
    "```",
    "### Confusion Matrix (Row: Actual, Col: Predicted)",
    "```",
    "          " + "".join(f"{c:>10s}" for c in classes),
  ]
  for lbl, row in zip(classes, cm_time):
    lines.append(f"{lbl:>10s}" + "".join(f"{v:10d}" for v in row))
  lines.append("```")
  lines.append("")

  lines.extend(
    [
      "## Stock Holdout",
      "### Classification Report",
      "```",
      report_stock,
      "```",
      "### Confusion Matrix (Row: Actual, Col: Predicted)",
      "```",
      "          " + "".join(f"{c:>10s}" for c in classes),
    ]
  )
  for lbl, row in zip(classes, cm_stock):
    lines.append(f"{lbl:>10s}" + "".join(f"{v:10d}" for v in row))
  lines.append("```")

  if task == "task2" and "upper" in classes and "lower" in classes:
    upper_idx = classes.index("upper")
    lower_idx = classes.index("lower")
    mistakes_time = cm_time[upper_idx, lower_idx]
    mistakes_stock = cm_stock[upper_idx, lower_idx]
    lines.extend(
      [
        "",
        "## Critical Exit Failure Analysis (Task 2)",
        "- **Time Holdout**: 利確すべき(upper)なのに損切り(lower)と誤判定した件数: "
        f"{mistakes_time} 件 / {np.sum(cm_time[upper_idx])} 件 ("
        f"{mistakes_time / max(1, np.sum(cm_time[upper_idx])) * 100:.1f}%)",
        "- **Stock Holdout**: 利確すべき(upper)なのに損切り(lower)と誤判定した件数: "
        f"{mistakes_stock} 件 / {np.sum(cm_stock[upper_idx])} 件 ("
        f"{mistakes_stock / max(1, np.sum(cm_stock[upper_idx])) * 100:.1f}%)",
      ]
    )
    lines.extend(
      _build_task2_threshold_table(
        y_true_stock,
        y_prob_stock,
        classes,
        config.labels.task2.upper_barrier,
        config.labels.task2.lower_barrier,
      )
    )

  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text("\n".join(lines), encoding="utf-8")
  log.info("Wrote evaluation report to %s", output_path)


def generate_report_binary(
  task: str,
  y_true_time: np.ndarray,
  y_prob_time: np.ndarray,
  y_true_stock: np.ndarray,
  y_prob_stock: np.ndarray,
  output_path: Path,
) -> None:
  auc_time = roc_auc_score(y_true_time, y_prob_time)
  auc_stock = roc_auc_score(y_true_stock, y_prob_stock)

  y_pred_time = (y_prob_time >= 0.5).astype(int)
  y_pred_stock = (y_prob_stock >= 0.5).astype(int)

  acc_time = accuracy_score(y_true_time, y_pred_time)
  acc_stock = accuracy_score(y_true_stock, y_pred_stock)

  classes = ["timeout", "upper"]
  report_time = classification_report(
    y_true_time, y_pred_time, target_names=classes, zero_division=0
  )
  report_stock = classification_report(
    y_true_stock, y_pred_stock, target_names=classes, zero_division=0
  )

  lines = [
    f"# Evaluation Report for {task}",
    "",
    "## Summary Metrics",
    "",
    "| Metric | Time Holdout | Stock Holdout | Difference (Time - Stock) |",
    "|---|---|---|---|",
    f"| Accuracy | {acc_time:.4f} | {acc_stock:.4f} | {acc_time - acc_stock:+.4f} |",
    f"| AUC | {auc_time:.4f} | {auc_stock:.4f} | {auc_time - auc_stock:+.4f} |",
    "",
    "## Time Holdout",
    "### Classification Report",
    "```",
    report_time,
    "```",
    "## Stock Holdout",
    "### Classification Report",
    "```",
    report_stock,
    "```",
  ]
  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text("\n".join(lines), encoding="utf-8")
  log.info("Wrote evaluation report to %s", output_path)


def generate_report_regression(
  task: str,
  y_true_time: np.ndarray,
  y_pred_time: np.ndarray,
  y_true_stock: np.ndarray,
  y_pred_stock: np.ndarray,
  output_path: Path,
) -> None:
  mae_time = mean_absolute_error(y_true_time, y_pred_time)
  mae_stock = mean_absolute_error(y_true_stock, y_pred_stock)

  lines = [
    f"# Evaluation Report for {task}",
    "",
    "## Summary Metrics",
    "",
    "| Metric | Time Holdout | Stock Holdout | Difference (Time - Stock) |",
    "|---|---|---|---|",
    f"| Mean Absolute Error (MAE) | {mae_time:.4f} | {mae_stock:.4f} | {mae_time - mae_stock:+.4f} |",
    "",
    "## Time Holdout Statistics",
    f"- Target mean: {np.mean(y_true_time):.2f} days",
    f"- Pred mean  : {np.mean(y_pred_time):.2f} days",
    f"- MAE        : {mae_time:.4f} days",
    "",
    "## Stock Holdout Statistics",
    f"- Target mean: {np.mean(y_true_stock):.2f} days",
    f"- Pred mean  : {np.mean(y_pred_stock):.2f} days",
    f"- MAE        : {mae_stock:.4f} days",
  ]
  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text("\n".join(lines), encoding="utf-8")
  log.info("Wrote evaluation report to %s", output_path)


def run_evaluation(config_path: Path, task: str) -> None:
  config = load_config(config_path)
  datasets_dir = Path(config.data.datasets_dir)
  models_dir = Path("models") / task
  reports_dir = Path("reports")
  reports_dir.mkdir(parents=True, exist_ok=True)

  models, metadata = load_ensemble_models(models_dir)
  feature_cols = metadata["feature_columns"]
  classes = metadata["label_classes"]

  dataset_name = "task3" if task in ("task3_hit", "task3_days") else task
  dataset_path = datasets_dir / f"{dataset_name}_dataset.parquet"
  if not dataset_path.exists():
    raise FileNotFoundError(f"Dataset not found: {dataset_path}")

  if dataset_path.is_file():
    df = pl.read_parquet(dataset_path)
    time_holdout_df = df.filter(pl.col("split_type") == "time_holdout")
    stock_holdout_df = df.filter(pl.col("split_type") == "stock_holdout")
  else:
    time_holdout_df = pl.read_parquet(dataset_path / "time_holdout.parquet")
    stock_holdout_df = pl.read_parquet(dataset_path / "stock_holdout.parquet")

  le = None
  if task in ("task1", "task2"):
    le = LabelEncoder()
    le.fit(classes)

  _, time_holdout_df, _ = build_train_eval_data(
    time_holdout_df, task, config, label_encoder=le
  )
  _, stock_holdout_df, _ = build_train_eval_data(
    stock_holdout_df, task, config, label_encoder=le
  )

  X_time = time_holdout_df.select(feature_cols).to_pandas()
  y_time = time_holdout_df["target"].to_numpy()
  X_stock = stock_holdout_df.select(feature_cols).to_pandas()
  y_stock = stock_holdout_df["target"].to_numpy()

  report_path = reports_dir / f"{task}_evaluation.md"

  if task in ("task1", "task2"):
    prob_time = np.mean([m.predict_proba(X_time) for m in models], axis=0)
    prob_stock = np.mean([m.predict_proba(X_stock) for m in models], axis=0)
    pred_time = np.argmax(prob_time, axis=1)
    pred_stock = np.argmax(prob_stock, axis=1)
    generate_report_multiclass(
      task,
      y_time,
      pred_time,
      y_stock,
      pred_stock,
      prob_stock,
      classes,
      config,
      report_path,
    )
  elif task == "task3_hit":
    prob_time = np.mean([m.predict_proba(X_time)[:, 1] for m in models], axis=0)
    prob_stock = np.mean([m.predict_proba(X_stock)[:, 1] for m in models], axis=0)
    generate_report_binary(task, y_time, prob_time, y_stock, prob_stock, report_path)
  else:
    pred_time = np.mean([m.predict(X_time) for m in models], axis=0)
    pred_stock = np.mean([m.predict(X_stock) for m in models], axis=0)
    generate_report_regression(task, y_time, pred_time, y_stock, pred_stock, report_path)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Phase 7: Holdout Evaluation")
  parser.add_argument(
    "--task",
    choices=["task1", "task2", "task3_hit", "task3_days"],
    required=True,
  )
  parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
  args = parser.parse_args()

  logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
  )
  run_evaluation(args.config, args.task)
