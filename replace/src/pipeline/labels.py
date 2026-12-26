from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

log = logging.getLogger(__name__)


def triple_barrier_label(
  prices: pl.DataFrame,
  upper: float | None,
  lower: float | None,
  max_days: int,
) -> pl.DataFrame:
  close = prices["close"].to_numpy()
  n = len(close)

  labels = np.empty(n, dtype="U10")
  days_to_hit = np.full(n, np.nan)

  for i in range(n):
    entry_price = close[i]
    end_idx = min(i + max_days + 1, n)

    if i + 1 >= end_idx:
      labels[i] = "timeout"
      continue

    window = close[i + 1 : end_idx]

    first_upper = np.inf
    first_lower = np.inf

    if upper is not None:
      upper_price = entry_price * (1 + upper)
      hits = np.where(window >= upper_price)[0]
      if len(hits):
        first_upper = hits[0]

    if lower is not None:
      lower_price = entry_price * (1 + lower)
      hits = np.where(window <= lower_price)[0]
      if len(hits):
        first_lower = hits[0]

    if first_upper == np.inf and first_lower == np.inf:
      labels[i] = "timeout"
      days_to_hit[i] = np.nan
    elif first_upper <= first_lower:
      labels[i] = "upper"
      days_to_hit[i] = first_upper + 1
    else:
      labels[i] = "lower"
      days_to_hit[i] = first_lower + 1

  result = prices.select(["ticker", "date"]).clone()
  result = result.with_columns(
    [
      pl.Series("label", labels),
      pl.Series("days_to_hit", days_to_hit),
    ]
  )
  return result


def compute_sample_weights(labels_df: pl.DataFrame, max_days: int) -> pl.DataFrame:
  """ラベルの時間窓重複度に応じたサンプル重み付け (O(m log m))。"""
  tickers = labels_df["ticker"].to_numpy()
  dates = labels_df["date"].to_numpy().astype("datetime64[D]")

  weights = np.ones(len(labels_df))

  order = np.lexsort((dates, tickers))
  sorted_tickers = tickers[order]
  sorted_dates = dates[order]

  max_days_td = np.timedelta64(max_days, "D")
  sorted_weights = np.ones(len(labels_df))

  n = len(sorted_tickers)
  start = 0
  while start < n:
    end = start
    while end < n and sorted_tickers[end] == sorted_tickers[start]:
      end += 1

    t_dates = sorted_dates[start:end]
    left_idx = np.searchsorted(t_dates, t_dates - max_days_td, side="right")
    right_idx = np.searchsorted(t_dates, t_dates + max_days_td, side="left")
    overlap_count = (right_idx - left_idx) - 1
    overlap_count = np.clip(overlap_count, 0, None)

    sorted_weights[start:end] = 1.0 / (overlap_count + 1)
    start = end

  weights[order] = sorted_weights
  return labels_df.with_columns(pl.Series("sample_weight", weights))


def build_labels_task1(
  prices_path: Path,
  output_path: Path,
  horizon_days: int = 20,
  up_threshold: float = 0.03,
  down_threshold: float = -0.03,
) -> None:
  """未来 horizon_days 営業日後のリターンに基づくトレンドラベルを生成する（リーク修正版）。"""
  prices = pl.read_parquet(prices_path)
  log.info("task1: loaded %d rows", len(prices))

  output_path.parent.mkdir(parents=True, exist_ok=True)
  writer: pq.ParquetWriter | None = None
  total_rows = 0
  try:
    for _, group in prices.group_by("ticker"):
      g = group.sort("date")
      # 未来リターン: (close[t + horizon_days] / close[t]) - 1
      future_ret = (g["close"].shift(-horizon_days) / g["close"] - 1.0).to_numpy()
      n = len(future_ret)

      labels = np.empty(n, dtype="U10")
      for i in range(n):
        val = future_ret[i]
        if val is None or np.isnan(val):
          labels[i] = "unknown"
        elif val >= up_threshold:
          labels[i] = "up"
        elif val <= down_threshold:
          labels[i] = "down"
        else:
          labels[i] = "range"

      df = g.select(["ticker", "date"]).clone()
      df = df.with_columns(
        [
          pl.Series("label", labels),
          pl.lit(horizon_days).alias("horizon_days"),
        ]
      )
      df = df.filter(pl.col("label") != "unknown")
      if len(df) == 0:
        continue
      df = compute_sample_weights(df, horizon_days)
      arrow_table = df.to_arrow()
      if writer is None:
        writer = pq.ParquetWriter(str(output_path), arrow_table.schema)
      writer.write_table(arrow_table)
      total_rows += len(df)
  finally:
    if writer is not None:
      writer.close()

  log.info("task1: wrote %s (%d rows)", output_path, total_rows)


def build_labels_task2(
  prices_path: Path,
  output_path: Path,
  upper: float = 0.10,
  lower: float = -0.05,
  max_days: int = 60,
) -> None:
  prices = pl.read_parquet(prices_path)
  log.info("task2: loaded %d rows", len(prices))

  output_path.parent.mkdir(parents=True, exist_ok=True)
  writer: pq.ParquetWriter | None = None
  total_rows = 0
  try:
    for _, group in prices.group_by("ticker"):
      g = group.sort("date")
      lbl = triple_barrier_label(g, upper=upper, lower=lower, max_days=max_days)
      lbl = compute_sample_weights(lbl, max_days)
      arrow_table = lbl.to_arrow()
      if writer is None:
        writer = pq.ParquetWriter(str(output_path), arrow_table.schema)
      writer.write_table(arrow_table)
      total_rows += len(lbl)
  finally:
    if writer is not None:
      writer.close()

  log.info("task2: wrote %s (%d rows)", output_path, total_rows)


def build_labels_task3(
  prices_path: Path,
  output_path: Path,
  upper_pcts: list[float] | None = None,
  max_days: int = 60,
) -> None:
  if upper_pcts is None:
    upper_pcts = [0.05, 0.10, 0.15, 0.20, 0.30]

  prices = pl.read_parquet(prices_path)
  log.info("task3: loaded %d rows, upper_pcts=%s", len(prices), upper_pcts)

  output_path.parent.mkdir(parents=True, exist_ok=True)
  writer: pq.ParquetWriter | None = None
  total_rows = 0

  try:
    for pct in upper_pcts:
      for _, group in prices.group_by("ticker"):
        g = group.sort("date")
        lbl = triple_barrier_label(g, upper=pct, lower=None, max_days=max_days)
        lbl = lbl.with_columns(pl.lit(pct).alias("target_return"))
        lbl = compute_sample_weights(lbl, max_days)

        arrow_table = lbl.to_arrow()
        if writer is None:
          writer = pq.ParquetWriter(str(output_path), arrow_table.schema)
        writer.write_table(arrow_table)
        total_rows += len(lbl)

      log.info("task3: pct=%.2f done (%d rows)", pct, total_rows)
  finally:
    if writer is not None:
      writer.close()

  log.info("task3: wrote %s (%d rows)", output_path, total_rows)
