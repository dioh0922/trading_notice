from __future__ import annotations

import polars as pl


def compute_features_single(
    df: pl.DataFrame,
    windows: list[int],
    rsi_period: int = 14,
    atr_period: int = 14,
) -> pl.DataFrame:
    """単一銘柄の日足 DataFrame からテクニカル特徴量を計算する。"""
    out = df.sort("date")

    exprs: list[pl.Expr] = []
    for w in windows:
        exprs.extend(
            [
                (pl.col("close").pct_change(w)).alias(f"return_{w}d"),
                (pl.col("close") / pl.col("close").rolling_mean(window_size=w) - 1).alias(
                    f"ma_dev_{w}"
                ),
                (pl.col("close").log() - pl.col("close").shift(1).log())
                .rolling_std(window_size=w)
                .alias(f"volatility_{w}d"),
            ]
        )

    atr_high_low = pl.col("high") - pl.col("low")
    atr_high_close = (pl.col("high") - pl.col("close").shift(1)).abs()
    atr_low_close = (pl.col("low") - pl.col("close").shift(1)).abs()
    true_range = pl.max_horizontal(atr_high_low, atr_high_close, atr_low_close)
    exprs.append(true_range.rolling_mean(window_size=atr_period).alias("atr_14"))

    out = out.with_columns(exprs)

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

    out = out.with_columns(
        [
            (pl.col("volume") / pl.col("volume").rolling_mean(window_size=20)).alias(
                "volume_ratio_20d"
            ),
            (
                (pl.col("close") - pl.col("low").rolling_min(window_size=60))
                / (
                    pl.col("high").rolling_max(window_size=60)
                    - pl.col("low").rolling_min(window_size=60)
                )
            ).alias("range_position_60d"),
        ]
    )

    return out
