from __future__ import annotations

import logging
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

log = logging.getLogger(__name__)


def get_single_feature_columns(windows: list[int] | None = None) -> list[str]:
  """学習・推論で許可する単一銘柄特徴量（スケール不変）のホワイトリストを返す。"""
  if windows is None:
    windows = [5, 20, 60]
  cols: list[str] = []
  for w in windows:
    cols.extend([f"return_{w}d", f"ma_dev_{w}", f"volatility_{w}d"])
  cols.extend(
    [
      "natr_14",
      "rsi_14",
      "volume_ratio_20d",
      "range_position_60d",
      "bb_pct_b_20",
      "macd_norm",
      "macd_signal_diff",
      "body_ratio",
      "upper_shadow_ratio",
      "lower_shadow_ratio",
      "gap_ratio",
      "ma_cross_5_20",
    ]
  )
  return sorted(cols)


def compute_features_single(
  df: pl.DataFrame, windows: list[int], rsi_period: int = 14, atr_period: int = 14
) -> pl.DataFrame:
  out = df.sort("date")

  exprs: list[pl.Expr] = []
  for w in windows:
    ma_w = pl.col("close").rolling_mean(window_size=w)
    exprs.extend(
      [
        pl.col("close").pct_change(w).alias(f"return_{w}d"),
        (pl.col("close") / ma_w - 1.0).alias(f"ma_dev_{w}"),
        (pl.col("close").log() - pl.col("close").shift(1).log())
        .rolling_std(window_size=w)
        .alias(f"volatility_{w}d"),
      ]
    )

  # 正規化ATR (NATR = ATR / close)
  atr_high_low = pl.col("high") - pl.col("low")
  atr_high_close = (pl.col("high") - pl.col("close").shift(1)).abs()
  atr_low_close = (pl.col("low") - pl.col("close").shift(1)).abs()
  true_range = pl.max_horizontal(atr_high_low, atr_high_close, atr_low_close)
  natr = (true_range.rolling_mean(window_size=atr_period) / pl.col("close")).alias(
    "natr_14"
  )
  exprs.append(natr)

  out = out.with_columns(exprs)

  # RSI
  delta = pl.col("close").diff()
  gain = pl.when(delta > 0).then(delta).otherwise(0.0)
  loss = pl.when(delta < 0).then(-delta).otherwise(0.0)
  avg_gain = gain.rolling_mean(window_size=rsi_period)
  avg_loss = loss.rolling_mean(window_size=rsi_period)
  rs = avg_gain / avg_loss
  rsi_expr = (
    pl.when(avg_loss == 0).then(pl.lit(100.0)).otherwise(100.0 - (100.0 / (1.0 + rs)))
  )
  out = out.with_columns(rsi_expr.alias("rsi_14"))

  # ボリンジャーバンド %B (20日), MACD正規化, ローソク足形状, MAクロス
  ma_5 = pl.col("close").rolling_mean(window_size=5)
  ma_20 = pl.col("close").rolling_mean(window_size=20)
  std_20 = pl.col("close").rolling_std(window_size=20)
  bb_width = (4.0 * std_20).clip(lower_bound=1e-9)

  ema_12 = pl.col("close").ewm_mean(span=12, adjust=False)
  ema_26 = pl.col("close").ewm_mean(span=26, adjust=False)
  macd_raw = ema_12 - ema_26
  macd_sig_raw = macd_raw.ewm_mean(span=9, adjust=False)

  hl_range = (pl.col("high") - pl.col("low")).clip(lower_bound=1e-9)
  vol_ma20 = pl.col("volume").rolling_mean(window_size=20).clip(lower_bound=1e-9)
  range_hl_60 = (
    pl.col("high").rolling_max(window_size=60)
    - pl.col("low").rolling_min(window_size=60)
  ).clip(lower_bound=1e-9)

  out = out.with_columns(
    [
      (pl.col("volume") / vol_ma20).alias("volume_ratio_20d"),
      ((pl.col("close") - pl.col("low").rolling_min(window_size=60)) / range_hl_60).alias(
        "range_position_60d"
      ),
      ((pl.col("close") - (ma_20 - 2.0 * std_20)) / bb_width).alias("bb_pct_b_20"),
      (macd_raw / pl.col("close")).alias("macd_norm"),
      ((macd_raw - macd_sig_raw) / pl.col("close")).alias("macd_signal_diff"),
      ((pl.col("close") - pl.col("open")) / hl_range).alias("body_ratio"),
      (
        (pl.col("high") - pl.max_horizontal(pl.col("open"), pl.col("close"))) / hl_range
      ).alias("upper_shadow_ratio"),
      (
        (pl.min_horizontal(pl.col("open"), pl.col("close")) - pl.col("low")) / hl_range
      ).alias("lower_shadow_ratio"),
      (pl.col("open") / pl.col("close").shift(1) - 1.0).alias("gap_ratio"),
      (ma_5 / ma_20 - 1.0).alias("ma_cross_5_20"),
    ]
  )

  return out


def build_features_single(
  prices_path: Path,
  output_path: Path,
  windows: list[int] | None = None,
  rsi_period: int = 14,
  atr_period: int = 14,
  chunk_size: int = 200,
) -> None:
  if windows is None:
    windows = [5, 20, 60]

  tickers_all = (
    pl.scan_parquet(prices_path)
    .select("ticker")
    .collect()["ticker"]
    .unique()
    .sort()
    .to_list()
  )
  log.info("loaded ticker list: %d tickers from %s", len(tickers_all), prices_path)

  output_path.parent.mkdir(parents=True, exist_ok=True)
  writer: pq.ParquetWriter | None = None
  total_rows = 0

  try:
    for chunk_start in range(0, len(tickers_all), chunk_size):
      chunk_tickers = tickers_all[chunk_start : chunk_start + chunk_size]
      chunk_df = (
        pl.scan_parquet(prices_path)
        .filter(pl.col("ticker").is_in(chunk_tickers))
        .collect()
      )

      for ticker in chunk_tickers:
        group = chunk_df.filter(pl.col("ticker") == ticker)
        if len(group) == 0:
          continue
        feat = compute_features_single(group, windows, rsi_period, atr_period)
        arrow_table = feat.to_arrow()
        if writer is None:
          writer = pq.ParquetWriter(str(output_path), arrow_table.schema)
        writer.write_table(arrow_table)
        total_rows += len(feat)

      log.info(
        "features_single: processed %d/%d tickers (%d rows)",
        min(chunk_start + chunk_size, len(tickers_all)),
        len(tickers_all),
        total_rows,
      )
      del chunk_df
  finally:
    if writer is not None:
      writer.close()

  log.info("wrote %s (%d rows)", output_path, total_rows)
