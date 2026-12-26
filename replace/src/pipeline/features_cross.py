from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

log = logging.getLogger(__name__)

CROSS_FEATURE_COLS = [
  "market_avg_return_20d",
  "market_relative_return",
  "market_up_ratio",
  "return_rank_pct",
  "volume_rank_pct",
]


def get_cross_feature_columns() -> list[str]:
  return list(CROSS_FEATURE_COLS)


def compute_cross_sectional(
  features_single: pl.DataFrame,
  prices_clean: pl.DataFrame,
) -> pl.DataFrame:
  daily = (
    prices_clean.group_by(["ticker", "date"])
    .agg(
      [
        pl.col("close").last(),
        pl.col("volume").last(),
      ]
    )
    .sort(["ticker", "date"])
    .with_columns(
      [
        pl.col("close").pct_change().over("ticker").alias("daily_return"),
        pl.col("close").pct_change(20).over("ticker").alias("_ret_20d"),
      ]
    )
  )

  ranked = daily.with_columns(
    [
      pl.col("daily_return")
      .rank(method="average", descending=True)
      .over("date")
      .alias("_ret_rank"),
      pl.col("volume")
      .rank(method="average", descending=True)
      .over("date")
      .alias("_vol_rank"),
      pl.len().over("date").alias("_count"),
    ]
  ).with_columns(
    [
      (pl.col("_ret_rank") / pl.col("_count")).alias("return_rank_pct"),
      (pl.col("_vol_rank") / pl.col("_count")).alias("volume_rank_pct"),
    ]
  )

  market_stats = daily.group_by("date").agg(
    [
      pl.col("daily_return").mean().alias("_market_avg_return"),
      pl.col("_ret_20d").mean().alias("market_avg_return_20d"),
      (pl.col("daily_return") > 0).mean().alias("market_up_ratio"),
    ]
  )

  ranked = ranked.join(market_stats, on="date", how="left").with_columns(
    [
      (pl.col("daily_return") - pl.col("_market_avg_return")).alias(
        "market_relative_return"
      ),
    ]
  )

  cross_features = ranked.select(
    [
      "ticker",
      "date",
      *CROSS_FEATURE_COLS,
    ]
  )

  features_cross = features_single.join(
    cross_features,
    on=["ticker", "date"],
    how="left",
  )

  log.info("cross-sectional features added: %d rows", len(features_cross))
  return features_cross


def build_features_cross(
  features_single_path: Path,
  prices_clean_path: Path,
  output_path: Path,
) -> pl.DataFrame:
  features_single = pl.read_parquet(features_single_path)
  prices_clean = pl.read_parquet(prices_clean_path)

  features = compute_cross_sectional(features_single, prices_clean)
  del features_single, prices_clean

  output_path.parent.mkdir(parents=True, exist_ok=True)
  features.write_parquet(output_path)
  log.info("wrote %s (%d rows)", output_path, len(features))
  return features
