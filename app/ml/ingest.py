from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

log = logging.getLogger(__name__)


def parse_single_csv(csv_path: Path) -> pl.DataFrame:
    """単一銘柄の日足CSVを読み込み、正規化された Polars DataFrame を返す。"""
    ticker = csv_path.stem
    raw = pl.read_csv(csv_path, has_header=True, infer_schema=False)

    date_col = raw.columns[0]
    raw = raw.rename({date_col: "date"})

    meta_rows = {"Ticker", "Date", "date"}
    raw = raw.filter(~pl.col("date").is_in(meta_rows))

    col_map: dict[str, str] = {}
    for c in raw.columns:
        cl = c.strip().lower()
        if cl in {"close", "high", "low", "open", "volume"}:
            col_map[c] = cl
    raw = raw.rename(col_map)

    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{csv_path.name}: missing columns {missing}")

    df = raw.select(["date", "open", "high", "low", "close", "volume"])
    df = df.with_columns(
        pl.col("date").str.to_date("%Y-%m-%d", strict=False).alias("date"),
        pl.col("close").cast(pl.Float64, strict=False),
        pl.col("high").cast(pl.Float64, strict=False),
        pl.col("low").cast(pl.Float64, strict=False),
        pl.col("open").cast(pl.Float64, strict=False),
        pl.col("volume").cast(pl.Int64, strict=False),
        pl.lit(ticker).alias("ticker"),
    )

    df = df.drop_nulls(subset=["close"])
    df = df.sort("date")

    n_dup = df.select("date").is_duplicated().sum()
    if n_dup > 0:
        log.warning("%s: %d duplicate dates found (keeping first)", csv_path.name, n_dup)
        df = df.unique(subset=["date", "ticker"], keep="first")

    return df
