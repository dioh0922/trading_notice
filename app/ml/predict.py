from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import polars as pl

from app.ml.config import MLConfig
from app.ml.features_single import compute_features_single
from app.ml.ingest import parse_single_csv

log = logging.getLogger(__name__)


def load_ensemble_models(models_dir: Path) -> tuple[list[Any], dict[str, Any]]:
    """指定ディレクトリから 5-fold アンサンブルモデルとメタデータを読み込む。"""
    metadata_path = models_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"モデルメタデータが見つかりません: {metadata_path} "
            "(models/ 配下に学習済みモデルを配置してください)"
        )

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    n_folds = metadata["train_info"]["n_folds"]
    models = []
    for k in range(n_folds):
        model_path = models_dir / f"fold{k}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"モデルファイルが見つかりません: {model_path}")
        models.append(joblib.load(model_path))

    return models, metadata


def get_latest_features(
    config: MLConfig,
    ticker: str,
    raw_data_dir: Path,
    feature_cols: list[str],
) -> pl.DataFrame:
    """日足CSVから最新行の特徴量を算出し、欠損している市場横断特徴量を中立値で補完する。"""
    csv_path = raw_data_dir / f"{ticker}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"株価CSVが見つかりません: {csv_path}")

    log.info("Loading latest price data from CSV: %s", csv_path)
    prices_df = parse_single_csv(csv_path)

    feats_df = compute_features_single(
        prices_df,
        windows=config.features.windows,
        rsi_period=config.features.rsi_period,
        atr_period=config.features.atr_period,
    )
    latest = feats_df.tail(1)

    for col in feature_cols:
        if col not in latest.columns:
            default_val = 0.5 if ("rank" in col or "pct" in col or col == "market_up_ratio") else 0.0
            latest = latest.with_columns(pl.lit(default_val).alias(col))

    return latest
