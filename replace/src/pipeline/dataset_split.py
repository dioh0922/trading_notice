from __future__ import annotations

import datetime
import logging
from pathlib import Path
from typing import Generator

import numpy as np
import polars as pl

from pipeline.config import SplitConfig

log = logging.getLogger(__name__)


def get_time_holdout_start(max_date: datetime.date, months: int) -> datetime.date:
  y = max_date.year
  m = max_date.month - months
  while m <= 0:
    m += 12
    y -= 1
  d = min(max_date.day, 28)
  return datetime.date(y, m, d)


def _compute_split_meta(df: pl.DataFrame, config: SplitConfig) -> dict:
  tickers = df["ticker"].unique().to_list()
  tickers.sort()
  rng = np.random.default_rng(42)
  rng.shuffle(tickers)

  n_holdout = int(len(tickers) * config.stock_holdout_ratio)
  stock_holdout_tickers = list(tickers[:n_holdout])
  cv_tickers = list(tickers[n_holdout:])
  log.info(
    "Stock holdout: %d tickers, CV: %d tickers (Total: %d)",
    len(stock_holdout_tickers),
    len(cv_tickers),
    len(tickers),
  )

  max_date = df["date"].max()
  if isinstance(max_date, str):
    max_date = datetime.date.fromisoformat(max_date)
  time_holdout_start = get_time_holdout_start(max_date, config.time_holdout_months)
  log.info("Time holdout start date: %s (Max date: %s)", time_holdout_start, max_date)

  cv_dates = (
    df.filter(
      pl.col("ticker").is_in(cv_tickers) & (pl.col("date") < time_holdout_start)
    )["date"]
    .unique()
    .sort()
    .to_list()
  )

  fold_boundaries = []
  n_dates = len(cv_dates)
  if n_dates >= config.n_folds:
    step = n_dates // config.n_folds
    for k in range(config.n_folds):
      val_start_idx = k * step
      val_end_idx = (k + 1) * step - 1 if k < config.n_folds - 1 else n_dates - 1
      fold_boundaries.append(
        {
          "k": k,
          "val_start": cv_dates[val_start_idx],
          "val_end": cv_dates[val_end_idx],
        }
      )
  else:
    log.warning(
      "Too few unique dates (%d) for %d folds; skipping CV folds.",
      n_dates,
      config.n_folds,
    )

  return {
    "stock_holdout_tickers": stock_holdout_tickers,
    "cv_tickers": cv_tickers,
    "time_holdout_start": time_holdout_start,
    "fold_boundaries": fold_boundaries,
    "purge_days": config.purge_days,
    "embargo_days": config.embargo_days,
  }


def _iter_splits(
  df: pl.DataFrame | pl.LazyFrame,
  meta: dict,
) -> Generator[tuple[str, pl.DataFrame], None, None]:
  _collect = (lambda x: x.collect()) if isinstance(df, pl.LazyFrame) else (lambda x: x)

  stock_holdout_tickers = meta["stock_holdout_tickers"]
  cv_tickers = meta["cv_tickers"]
  time_holdout_start = meta["time_holdout_start"]

  chunk = _collect(
    df.filter(pl.col("ticker").is_in(stock_holdout_tickers)).with_columns(
      [pl.lit(-1).alias("fold"), pl.lit("stock_holdout").alias("split_type")]
    )
  )
  yield "stock_holdout", chunk
  del chunk

  chunk = _collect(
    df.filter(
      pl.col("ticker").is_in(cv_tickers) & (pl.col("date") >= time_holdout_start)
    ).with_columns(
      [pl.lit(-1).alias("fold"), pl.lit("time_holdout").alias("split_type")]
    )
  )
  yield "time_holdout", chunk
  del chunk

  for fold_info in meta["fold_boundaries"]:
    k = fold_info["k"]
    val_start = fold_info["val_start"]
    val_end = fold_info["val_end"]
    purge = meta["purge_days"]
    embargo = meta["embargo_days"]

    cv_base_filter = pl.col("ticker").is_in(cv_tickers) & (
      pl.col("date") < time_holdout_start
    )

    val_chunk = _collect(
      df.filter(
        cv_base_filter & (pl.col("date") >= val_start) & (pl.col("date") <= val_end)
      ).with_columns([pl.lit(k).alias("fold"), pl.lit("valid").alias("split_type")])
    )
    yield f"fold_{k}_valid", val_chunk
    del val_chunk

    train_before = val_start - datetime.timedelta(days=purge)
    train_after = val_end + datetime.timedelta(days=purge + embargo)
    train_chunk = _collect(
      df.filter(
        cv_base_filter
        & ((pl.col("date") < train_before) | (pl.col("date") > train_after))
      ).with_columns([pl.lit(k).alias("fold"), pl.lit("train").alias("split_type")])
    )
    yield f"fold_{k}_train", train_chunk
    del train_chunk


def build_dataset_split(
  features_path: Path,
  labels_path: Path,
  output_path: Path,
  config: SplitConfig,
) -> None:
  log.info("Loading features from %s (lazy)", features_path)
  features_lazy = pl.scan_parquet(features_path)
  if config.exclude_flagged:
    features_lazy = features_lazy.filter(~pl.col("is_flagged"))

  log.info("Loading labels from %s (lazy)", labels_path)
  labels_lazy = pl.scan_parquet(labels_path)

  joined_lazy = features_lazy.join(labels_lazy, on=["ticker", "date"], how="inner")

  meta_df = joined_lazy.select(["ticker", "date"]).collect()
  if len(meta_df) == 0:
    log.error("Joined dataset is empty. Aborting.")
    return

  meta = _compute_split_meta(meta_df, config)
  del meta_df

  if output_path.exists() and output_path.is_file():
    output_path.unlink()
  output_path.mkdir(parents=True, exist_ok=True)

  for name, split_df in _iter_splits(joined_lazy, meta):
    split_file = output_path / f"{name}.parquet"
    split_df.write_parquet(split_file)
    log.info("Saved split '%s' to %s (%d rows)", name, split_file, len(split_df))

  log.info("Saved split dataset directory to %s", output_path)
