from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from pipeline.config import AppConfig
from pipeline.features_single import compute_features_single, get_single_feature_columns
from pipeline.labels import build_labels_task1
from pipeline.train import get_allowed_feature_columns


def _make_sample_prices(n_days: int = 120) -> pl.DataFrame:
  start = datetime.date(2024, 1, 1)
  dates = [start + datetime.timedelta(days=i) for i in range(n_days)]
  close = np.linspace(1000.0, 1200.0, n_days)
  return pl.DataFrame(
    {
      "ticker": ["1001"] * n_days,
      "date": dates,
      "open": close - 5.0,
      "high": close + 10.0,
      "low": close - 10.0,
      "close": close,
      "volume": [100000] * n_days,
      "is_flagged": [False] * n_days,
    }
  )


def test_task1_label_uses_future_return_no_leak(tmp_path: Path) -> None:
  """Task 1のラベルが過去ではなく未来のリターンを参照していることを確認する。"""
  # 前半は上昇、後半は下落する系列を作成
  dates = [datetime.date(2024, 1, 1) + datetime.timedelta(days=i) for i in range(15)]
  close = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 100.0, 95.0, 90.0, 85.0, 80.0, 75.0, 70.0, 65.0, 60.0]
  df = pl.DataFrame({"ticker": ["9999"] * 15, "date": dates, "close": close})
  prices_path = tmp_path / "prices.parquet"
  out_path = tmp_path / "labels_task1.parquet"
  df.write_parquet(prices_path)

  build_labels_task1(prices_path, out_path, horizon_days=5, up_threshold=0.03, down_threshold=-0.03)
  res = pl.read_parquet(out_path).sort("date")

  # 15行 - 末尾5行 = 10行のみ残る（末尾5行は未来が未確定のため除外）
  assert len(res) == 10
  # index=0 (close=100) -> 5日後 (close=105) => +5% => "up"
  assert res["label"][0] == "up"
  # index=5 (close=105) -> 5日後 (close=80) => -23.8% => "down"
  assert res["label"][5] == "down"


def test_feature_whitelist_excludes_raw_prices_and_flags() -> None:
  """生の株価・出来高・is_flaggedが学習特徴量から除外されることを確認する。"""
  df = _make_sample_prices(100)
  feat_df = compute_features_single(df, windows=[5, 20, 60])
  config = AppConfig()
  allowed = get_allowed_feature_columns(config, "task2", feat_df.columns)

  forbidden = {"open", "high", "low", "close", "volume", "atr_14", "is_flagged", "ticker", "date"}
  assert forbidden.isdisjoint(set(allowed))
  assert set(get_single_feature_columns([5, 20, 60])).issubset(set(allowed))
  assert "natr_14" in allowed
