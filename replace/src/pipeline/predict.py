from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import polars as pl

from pipeline.config import load_config
from pipeline.features_single import compute_features_single
from pipeline.ingest import parse_single_csv

log = logging.getLogger("predict")


def load_ensemble_models(models_dir: Path) -> tuple[list, dict]:
  metadata_path = models_dir / "metadata.json"
  if not metadata_path.exists():
    raise FileNotFoundError(f"Metadata not found: {metadata_path}")

  with open(metadata_path, "r", encoding="utf-8") as f:
    metadata = json.load(f)

  n_folds = metadata["train_info"]["n_folds"]
  models = [joblib.load(models_dir / f"fold{k}.joblib") for k in range(n_folds)]
  return models, metadata


def get_latest_features(
  config,
  ticker: str,
  data_dir: Path | None = None,
  feature_cols: list[str] | None = None,
  use_cross_features: bool = True,
) -> pl.DataFrame:
  feature_cols = feature_cols or []

  # 1. クロス特徴量キャッシュが存在する場合は優先参照（学習時と完全一致）
  features_path = (
    (data_dir / "features_cross.parquet")
    if data_dir is not None
    else (Path(config.data.features_dir) / "features_cross.parquet")
  )
  if use_cross_features and features_path.exists():
    df = pl.scan_parquet(features_path).filter(pl.col("ticker") == ticker).collect()
    if len(df) > 0:
      return df.sort("date").tail(1)

  # 2. 単一銘柄CSVから動的計算（単一特徴量モデルの場合は完全一致）
  csv_dir = data_dir if data_dir is not None else Path(config.data.raw_dir)
  csv_path = csv_dir / f"{ticker}.csv"
  if not csv_path.exists():
    raise FileNotFoundError(f"No price CSV found at {csv_path}")

  prices_df = parse_single_csv(csv_path)
  feats_df = compute_features_single(
    prices_df,
    config.features.windows,
    config.features.rsi_period,
    config.features.atr_period,
  )
  latest = feats_df.tail(1)

  missing_cols = [c for c in feature_cols if c not in latest.columns and c != "target_return"]
  if missing_cols:
    log.warning(
      "Missing cross-sectional features in single-CSV mode (%s); filling neutral values. "
      "Set features.use_cross_features=false or update features_cross.parquet for exact match.",
      missing_cols,
    )
    for col in missing_cols:
      default_val = 0.5 if ("rank" in col or "pct" in col or "ratio" in col) else 0.0
      latest = latest.with_columns(pl.lit(default_val).alias(col))

  return latest


def predict_trend(config_path: Path, ticker: str, data_dir: Path | None = None) -> None:
  config = load_config(config_path)
  models, metadata = load_ensemble_models(Path("models") / "task1")
  feature_cols = metadata["feature_columns"]
  classes = metadata["label_classes"]
  use_cross = metadata.get("use_cross_features", True)

  latest_df = get_latest_features(config, ticker, data_dir, feature_cols, use_cross)
  X = latest_df.select(feature_cols).to_pandas()
  avg_proba = np.mean([m.predict_proba(X) for m in models], axis=0)[0]

  print(f"\n[トレンド予測 (Task 1)] 銘柄: {ticker} ({latest_df['date'][0]})")
  for cls, p in sorted(zip(classes, avg_proba), key=lambda x: -x[1]):
    print(f"  {cls:<10s}: {p * 100:5.1f}%")


def predict_exit(
  config_path: Path,
  ticker: str,
  entry_price: float | None,
  data_dir: Path | None = None,
) -> None:
  config = load_config(config_path)
  models, metadata = load_ensemble_models(Path("models") / "task2")
  feature_cols = metadata["feature_columns"]
  classes = metadata["label_classes"]
  use_cross = metadata.get("use_cross_features", True)

  latest_df = get_latest_features(config, ticker, data_dir, feature_cols, use_cross)
  X = latest_df.select(feature_cols).to_pandas()
  avg_proba = np.mean([m.predict_proba(X) for m in models], axis=0)[0]

  print(f"\n[利確/損切り判定 (Task 2)] 銘柄: {ticker} ({latest_df['date'][0]})")
  for cls, p in sorted(zip(classes, avg_proba), key=lambda x: -x[1]):
    print(f"  {cls:<10s}: {p * 100:5.1f}%")


def main() -> None:
  parser = argparse.ArgumentParser(description="Phase 8: Ensemble Inference CLI")
  parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
  subparsers = parser.add_subparsers(dest="command", required=True)

  trend_p = subparsers.add_parser("trend")
  trend_p.add_argument("--ticker", type=str, required=True)
  trend_p.add_argument("--data-dir", type=Path, default=None)

  exit_p = subparsers.add_parser("exit")
  exit_p.add_argument("--ticker", type=str, required=True)
  exit_p.add_argument("--entry-price", type=float, default=None)
  exit_p.add_argument("--data-dir", type=Path, default=None)

  args = parser.parse_args()
  if args.command == "trend":
    predict_trend(args.config, args.ticker, args.data_dir)
  elif args.command == "exit":
    predict_exit(args.config, args.ticker, args.entry_price, args.data_dir)


if __name__ == "__main__":
  main()
