from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping, log_evaluation
from sklearn.preprocessing import LabelEncoder

from pipeline.config import AppConfig, load_config
from pipeline.features_cross import get_cross_feature_columns
from pipeline.features_single import get_single_feature_columns

log = logging.getLogger("train")


def get_allowed_feature_columns(
  config: AppConfig, task: str, available_cols: list[str]
) -> list[str]:
  """ホワイトリスト方式で学習・推論に使用する特徴量カラムを決定する。
  生価格(open/high/low/close/volume)や品質フラグ(is_flagged)は除外される。
  """
  allowed = set(get_single_feature_columns(config.features.windows))
  if config.features.use_cross_features:
    allowed.update(get_cross_feature_columns())
  if task in ("task3_hit", "task3_days"):
    allowed.add("target_return")

  feature_cols = sorted(c for c in available_cols if c in allowed)
  return feature_cols


def build_train_eval_data(
  dataset_df: pl.DataFrame,
  task: str,
  config: AppConfig,
  label_encoder: LabelEncoder | None = None,
) -> tuple[list[str], pl.DataFrame, LabelEncoder | None]:
  feature_cols = get_allowed_feature_columns(config, task, dataset_df.columns)
  log.info("Features (%d): %s", len(feature_cols), feature_cols)

  le = label_encoder
  if task in ("task1", "task2"):
    if le is None:
      le = LabelEncoder()
      encoded = le.fit_transform(dataset_df["label"].to_list())
    else:
      encoded = le.transform(dataset_df["label"].to_list())
    dataset_df = dataset_df.with_columns(pl.Series("target", encoded))
  elif task == "task3_hit":
    dataset_df = dataset_df.with_columns(
      pl.when(pl.col("label") == "upper").then(1).otherwise(0).alias("target")
    )
  elif task == "task3_days":
    dataset_df = dataset_df.filter(pl.col("label") == "upper")
    dataset_df = dataset_df.with_columns(pl.col("days_to_hit").alias("target"))
    dataset_df = dataset_df.filter(pl.col("target").is_not_null())
  else:
    raise ValueError(f"Unknown task: {task}")

  return feature_cols, dataset_df, le


def run_training(config_path: Path, task: str) -> None:
  config = load_config(config_path)
  datasets_dir = Path(config.data.datasets_dir)
  models_dir = Path("models") / task
  models_dir.mkdir(parents=True, exist_ok=True)

  dataset_name = "task3" if task in ("task3_hit", "task3_days") else task
  dataset_path = datasets_dir / f"{dataset_name}_dataset.parquet"
  if not dataset_path.exists():
    raise FileNotFoundError(f"Dataset not found: {dataset_path}")

  if dataset_path.is_file():
    df = pl.read_parquet(dataset_path)
    feature_cols, df, label_encoder = build_train_eval_data(df, task, config)
    has_weights = "sample_weight" in df.columns
    is_directory_split = False
  else:
    stock_holdout_path = dataset_path / "stock_holdout.parquet"
    time_holdout_path = dataset_path / "time_holdout.parquet"
    if not stock_holdout_path.exists() or not time_holdout_path.exists():
      raise FileNotFoundError(f"Dataset splits missing in {dataset_path}")

    sh_df = pl.read_parquet(stock_holdout_path)
    th_df = pl.read_parquet(time_holdout_path)

    feature_cols, _, _ = build_train_eval_data(sh_df, task, config)
    has_weights = "sample_weight" in sh_df.columns

    label_encoder = None
    if task in ("task1", "task2"):
      unique_labels = sorted(
        set(sh_df["label"].unique().to_list() + th_df["label"].unique().to_list())
      )
      label_encoder = LabelEncoder()
      label_encoder.fit(unique_labels)
      log.info("Fit LabelEncoder with classes: %s", label_encoder.classes_)
    is_directory_split = True
    del sh_df, th_df

  n_folds = config.split.n_folds
  lgb_config = config.model.lightgbm
  importances = []

  for k in range(n_folds):
    log.info("--- Fold %d / %d ---", k + 1, n_folds)
    if is_directory_split:
      train_path = dataset_path / f"fold_{k}_train.parquet"
      valid_path = dataset_path / f"fold_{k}_valid.parquet"
      if not train_path.exists():
        log.warning("Fold %d train data does not exist. Skipping.", k)
        continue
      train_df = pl.read_parquet(train_path)
      valid_df = pl.read_parquet(valid_path) if valid_path.exists() else pl.DataFrame()
      _, train_df, _ = build_train_eval_data(
        train_df, task, config, label_encoder=label_encoder
      )
    else:
      train_df = df.filter((pl.col("fold") == k) & (pl.col("split_type") == "train"))
      valid_df = df.filter((pl.col("fold") == k) & (pl.col("split_type") == "valid"))

    if len(train_df) == 0:
      log.warning("Fold %d train data is empty. Skipping.", k)
      continue

    X_train = train_df.select(feature_cols).to_pandas()
    y_train = train_df["target"].to_numpy()
    w_train = train_df["sample_weight"].to_numpy() if has_weights else None

    if task in ("task1", "task2"):
      model = LGBMClassifier(
        objective="multiclass",
        num_class=len(label_encoder.classes_),
        learning_rate=lgb_config.learning_rate,
        num_leaves=lgb_config.num_leaves,
        n_estimators=lgb_config.n_estimators,
        class_weight=lgb_config.class_weight,
        verbosity=-1,
        random_state=42 + k,
      )
    elif task == "task3_hit":
      model = LGBMClassifier(
        objective="binary",
        learning_rate=lgb_config.learning_rate,
        num_leaves=lgb_config.num_leaves,
        n_estimators=lgb_config.n_estimators,
        class_weight=lgb_config.class_weight,
        verbosity=-1,
        random_state=42 + k,
      )
    else:
      model = LGBMRegressor(
        objective="regression",
        learning_rate=lgb_config.learning_rate,
        num_leaves=lgb_config.num_leaves,
        n_estimators=lgb_config.n_estimators,
        verbosity=-1,
        random_state=42 + k,
      )

    callbacks = [log_evaluation(period=0)]
    if len(valid_df) > 0:
      _, valid_df, _ = build_train_eval_data(
        valid_df, task, config, label_encoder=label_encoder
      )
      X_val = valid_df.select(feature_cols).to_pandas()
      y_val = valid_df["target"].to_numpy()
      callbacks.append(
        early_stopping(stopping_rounds=lgb_config.early_stopping_rounds, verbose=False)
      )
      eval_set = [(X_val, y_val)]
    else:
      eval_set = None

    fit_params = {}
    if w_train is not None:
      fit_params["sample_weight"] = w_train

    model.fit(X_train, y_train, eval_set=eval_set, callbacks=callbacks, **fit_params)

    fold_model_path = models_dir / f"fold{k}.joblib"
    joblib.dump(model, fold_model_path)
    log.info("Saved model to %s", fold_model_path)
    importances.append(model.feature_importances_)

  if importances:
    mean_importance = np.mean(importances, axis=0)
    fi_df = pl.DataFrame(
      {"feature": feature_cols, "importance": mean_importance}
    ).sort("importance", descending=True)
    fi_df.write_csv(models_dir / "feature_importance.csv")

  barrier_config = {}
  if task == "task1":
    barrier_config = config.labels.task1.model_dump()
  elif task == "task2":
    barrier_config = config.labels.task2.model_dump()
  elif task in ("task3_hit", "task3_days"):
    barrier_config = config.labels.task3.model_dump()

  label_classes = None
  if label_encoder is not None:
    label_classes = list(label_encoder.classes_)
  elif task == "task3_hit":
    label_classes = ["timeout", "upper"]

  metadata = {
    "task": task,
    "feature_columns": feature_cols,
    "label_classes": label_classes,
    "barrier_config": barrier_config,
    "use_cross_features": config.features.use_cross_features,
    "class_weight": lgb_config.class_weight,
    "trained_at": datetime.now(timezone.utc).isoformat(),
    "train_info": {
      "n_folds": n_folds,
      "has_weights": has_weights,
    },
  }

  with open(models_dir / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)
  log.info("Saved metadata to %s", models_dir / "metadata.json")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Phase 6: Model Training")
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
  run_training(args.config, args.task)
