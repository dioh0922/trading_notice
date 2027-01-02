from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from app.ml.config import MLConfig
from app.ml.features_single import compute_features_single
from app.ml.ingest import parse_single_csv

log = logging.getLogger(__name__)

CROSS_FEATURE_COLUMNS = [
    "return_rank_pct",
    "volume_rank_pct",
]

DEFAULT_MIN_CROSS_UNIVERSE = 5


def _cross_features_for_day(
    day_df: pl.DataFrame,
    *,
    min_universe: int = DEFAULT_MIN_CROSS_UNIVERSE,
) -> pl.DataFrame:
    """同一日の複数銘柄 DataFrame にクロスセクショナル特徴量を付与する。

    母集団が `min_universe` 未満の場合は、学習時との分布乖離を防ぐため中立値 (0.5) を設定する。
    """
    n = day_df.height
    if n == 0:
        return day_df
    if n < min_universe:
        return day_df.with_columns(
            pl.lit(0.5).alias("return_rank_pct"),
            pl.lit(0.5).alias("volume_rank_pct"),
        )

    return day_df.with_columns(
        (pl.col("return_20d").rank() / n).alias("return_rank_pct"),
        (pl.col("volume_ratio_20d").rank() / n).alias("volume_rank_pct"),
    )


def compute_features_cross(
    dfs: list[pl.DataFrame],
    *,
    min_universe: int = DEFAULT_MIN_CROSS_UNIVERSE,
) -> list[pl.DataFrame]:
    """複数銘柄の features_single 済み DataFrame にクロス特徴量を追加する。

    各 DataFrame の最新行を結合し、日付ごとに相対順位を計算して、
    元の各 DataFrame の全行に同じ値を付与する。
    """
    if not dfs:
        return dfs

    latest = pl.concat([df.tail(1) for df in dfs])
    enriched_rows: list[pl.DataFrame] = []
    for d in latest["date"].unique().to_list():
        day = latest.filter(pl.col("date") == d)
        enriched_rows.append(_cross_features_for_day(day, min_universe=min_universe))
    enriched = pl.concat(enriched_rows)

    out: list[pl.DataFrame] = []
    for df in dfs:
        ticker = df["ticker"][0]
        row = enriched.filter(pl.col("ticker") == ticker).tail(1)
        if row.height == 0:
            out.append(df)
            continue
        for col in CROSS_FEATURE_COLUMNS:
            df = df.with_columns(pl.lit(row[col][0]).alias(col))
        out.append(df)
    return out


def get_latest_features_for_all(
    tickers: list[str],
    raw_data_dir: Path,
    config: MLConfig,
) -> dict[str, pl.DataFrame]:
    """指定銘柄の最新行特徴量を計算し、銘柄コードをキーにして返す。

    `use_cross_features` が有効な場合は、対象銘柄間でクロスセクショナル特徴量も計算する。
    """
    dfs: list[pl.DataFrame] = []
    for ticker in tickers:
        csv_path = raw_data_dir / f"{ticker}.csv"
        if not csv_path.exists():
            log.warning("Price CSV not found for %s", ticker)
            continue
        try:
            prices = parse_single_csv(csv_path)
            feats = compute_features_single(
                prices,
                windows=config.features.windows,
                rsi_period=config.features.rsi_period,
                atr_period=config.features.atr_period,
            )
            dfs.append(feats)
        except Exception as e:  # noqa: BLE001
            log.warning("Failed to compute features for %s: %s", ticker, e)

    if not config.features.use_cross_features:
        return {df["ticker"][0]: df.tail(1) for df in dfs}

    # 母集団を増やすため raw_data_dir 内の他銘柄 CSV も参照する
    target_set = set(tickers)
    universe_dfs: list[pl.DataFrame] = list(dfs)
    loaded_tickers = {df["ticker"][0] for df in dfs if df.height > 0}
    if raw_data_dir.exists():
        for csv_path in sorted(raw_data_dir.glob("*.csv")):
            other_ticker = csv_path.stem
            if other_ticker in loaded_tickers:
                continue
            try:
                prices = parse_single_csv(csv_path)
                feats = compute_features_single(
                    prices,
                    windows=config.features.windows,
                    rsi_period=config.features.rsi_period,
                    atr_period=config.features.atr_period,
                )
                if feats.height > 0:
                    universe_dfs.append(feats)
                    loaded_tickers.add(other_ticker)
            except Exception:  # noqa: BLE001
                continue

    enriched = compute_features_cross(universe_dfs)
    return {
        df["ticker"][0]: df.tail(1)
        for df in enriched
        if df.height > 0 and df["ticker"][0] in target_set
    }
