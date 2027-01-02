from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.ml.config import load_ml_config
from app.ml.features_cross import get_latest_features_for_all
from app.repositories.watchlist import WatchlistRecord, WatchlistRepository
from app.services.entry_analyzer import (
    EntryAnalysisResult,
    PredictionResult,
    analyze_watchlist,
)


@pytest.fixture
def ml_config_path(tmp_path: Path) -> Path:
    path = tmp_path / "ml_config.yaml"
    path.write_text(
        """
features:
  windows: [5, 20, 60]
  rsi_period: 14
  atr_period: 14
  use_cross_features: true
""",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def sample_raw_csv(tmp_path: Path) -> Path:
    """テスト用の日足CSVを作成する。"""
    dates = pd.date_range(end="2026-12-30", periods=100, freq="B")
    rng = np.random.default_rng(42)
    close = 1000 + rng.normal(0, 20, 100).cumsum()
    df = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": close - rng.uniform(5, 15, 100),
            "High": close + rng.uniform(5, 15, 100),
            "Low": close - rng.uniform(10, 20, 100),
            "Close": close,
            "Volume": rng.integers(1000, 10000, 100),
        }
    )
    path = tmp_path / "TEST.csv"
    df.to_csv(path, index=False)
    return path


class _FakeModel:
    """predict_proba を持つ擬似アンサンブルモデル。"""

    def __init__(self, label_idx: int = 1) -> None:
        self.label_idx = label_idx

    def predict_proba(self, X: Any) -> Any:
        n = X.shape[0]
        arr = np.zeros((n, 3))
        arr[:, self.label_idx] = 0.8
        arr[:, (self.label_idx + 1) % 3] = 0.1
        arr[:, (self.label_idx + 2) % 3] = 0.1
        return arr


@pytest.fixture
def fake_models(
    monkeypatch,
    tmp_path: Path,
    sample_raw_csv: Path,
    ml_config_path: Path,
):
    """entry_analyzer 内の load_ensemble_models をモックする。"""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    import shutil

    shutil.copy(sample_raw_csv, raw_dir / "TEST.csv")

    models_dir = tmp_path / "models"
    for task in ("task1", "task3_hit", "task3_days"):
        (models_dir / task).mkdir(parents=True)

    ml_config = load_ml_config(ml_config_path)
    latest_by_ticker = get_latest_features_for_all(["TEST"], raw_dir, ml_config)
    latest = latest_by_ticker["TEST"]
    feature_cols = [c for c in latest.columns if c not in ("date", "ticker")]

    metadata = {
        "feature_columns": feature_cols,
        "label_classes": ["down", "up", "range"],
        "train_info": {"n_folds": 1},
    }

    def fake_load(models_dir: Path) -> tuple[list[Any], dict[str, Any]]:
        return [_FakeModel(label_idx=1)], metadata

    monkeypatch.setattr("app.services.entry_analyzer.load_ensemble_models", fake_load)


def test_analyze_watchlist_empty(tmp_path: Path, ml_config_path: Path) -> None:
    result = analyze_watchlist(
        watchlist=[],
        model_dir=tmp_path / "models",
        ml_config_path=ml_config_path,
        raw_data_dir=tmp_path / "raw",
        entry_analysis_dir=tmp_path / "entry_analysis",
        skip_market_update=True,
    )
    assert isinstance(result, EntryAnalysisResult)
    assert result.total == 0
    assert result.success_count == 0
    assert result.error_count == 0


def test_skip_market_update_uses_local_csv(
    tmp_path: Path,
    sample_raw_csv: Path,
    ml_config_path: Path,
    fake_models,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(exist_ok=True)
    import shutil

    shutil.copy(sample_raw_csv, raw_dir / "TEST.csv")

    watchlist = [WatchlistRecord(code="TEST", watch_name="テスト銘柄")]
    entry_dir = tmp_path / "entry_analysis"

    result = analyze_watchlist(
        watchlist=watchlist,
        model_dir=tmp_path / "models",
        ml_config_path=ml_config_path,
        raw_data_dir=raw_dir,
        entry_analysis_dir=entry_dir,
        skip_market_update=True,
    )

    assert result.total == 1
    assert result.success_count == 1
    assert result.error_count == 0
    assert (entry_dir / "TEST.json").exists()


def test_one_ticker_predictions_schema(
    tmp_path: Path,
    sample_raw_csv: Path,
    ml_config_path: Path,
    fake_models,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(exist_ok=True)
    import shutil

    shutil.copy(sample_raw_csv, raw_dir / "TEST.csv")

    watchlist = [WatchlistRecord(code="TEST")]
    result = analyze_watchlist(
        watchlist=watchlist,
        model_dir=tmp_path / "models",
        ml_config_path=ml_config_path,
        raw_data_dir=raw_dir,
        entry_analysis_dir=tmp_path / "entry_analysis",
        skip_market_update=True,
    )

    signal = result.signals[0]
    assert signal.code == "TEST"
    assert signal.status == "success"
    assert signal.close is not None
    assert "task1" in signal.predictions
    pred = signal.predictions["task1"]
    assert isinstance(pred, PredictionResult)
    assert pred.label in ("up", "down", "range")
    assert 0.0 <= pred.confidence <= 1.0


def test_alert_signals_selects_strong_signals(
    tmp_path: Path,
    sample_raw_csv: Path,
    ml_config_path: Path,
    fake_models,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(exist_ok=True)
    import shutil

    shutil.copy(sample_raw_csv, raw_dir / "TEST.csv")

    watchlist = [WatchlistRecord(code="TEST")]
    result = analyze_watchlist(
        watchlist=watchlist,
        model_dir=tmp_path / "models",
        ml_config_path=ml_config_path,
        raw_data_dir=raw_dir,
        entry_analysis_dir=tmp_path / "entry_analysis",
        skip_market_update=True,
    )

    # FakeModel は up に 0.8 の確信度を返す
    assert len(result.alert_signals) == 1
    assert result.alert_signals[0].predictions["task1"].label == "up"


def test_watchlist_repository_roundtrip(tmp_path: Path) -> None:
    csv_path = tmp_path / "watchlist.csv"
    repo = WatchlistRepository(csv_path)

    assert repo.load_all() == []

    rec = repo.add("TEST", name="テスト")
    assert rec.code == "TEST"
    assert rec.watch_name == "テスト"
    assert rec.added_at is not None

    # 前後空白があっても重複登録されない
    dup = repo.add(" TEST ", name="別名")
    assert dup.code == "TEST"
    assert len(repo.load_all()) == 1

    loaded = repo.load_all()
    assert len(loaded) == 1
    assert loaded[0].code == "TEST"

    assert repo.remove("TEST") is True
    assert repo.load_all() == []
    assert repo.remove("TEST") is False


def test_missing_task1_model_marks_error(
    tmp_path: Path,
    sample_raw_csv: Path,
    ml_config_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    import shutil

    shutil.copy(sample_raw_csv, raw_dir / "TEST.csv")

    watchlist = [WatchlistRecord(code="TEST", watch_name="テスト")]
    result = analyze_watchlist(
        watchlist=watchlist,
        model_dir=tmp_path / "empty_models",
        ml_config_path=ml_config_path,
        raw_data_dir=raw_dir,
        entry_analysis_dir=tmp_path / "entry_analysis",
        skip_market_update=True,
    )

    assert result.total == 1
    assert result.success_count == 0
    assert result.error_count == 1
    assert result.signals[0].status == "error"


def test_regression_task3_days_prediction(
    monkeypatch,
    tmp_path: Path,
    sample_raw_csv: Path,
    ml_config_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    import shutil

    shutil.copy(sample_raw_csv, raw_dir / "TEST.csv")

    ml_config = load_ml_config(ml_config_path)
    latest = get_latest_features_for_all(["TEST"], raw_dir, ml_config)["TEST"]
    feature_cols = [c for c in latest.columns if c not in ("date", "ticker")]

    class _FakeRegressor:
        def predict(self, X: Any) -> Any:
            return np.array([15.4])

    models_dir = tmp_path / "models"
    (models_dir / "task1").mkdir(parents=True)
    (models_dir / "task3_days").mkdir(parents=True)

    def fake_load(task_dir: Path) -> tuple[list[Any], dict[str, Any]]:
        if task_dir.name == "task3_days":
            return [_FakeRegressor()], {
                "feature_columns": feature_cols,
                "label_classes": None,
                "train_info": {"n_folds": 1},
            }
        return [_FakeModel(label_idx=1)], {
            "feature_columns": feature_cols,
            "label_classes": ["down", "up", "range"],
            "train_info": {"n_folds": 1},
        }

    monkeypatch.setattr("app.services.entry_analyzer.load_ensemble_models", fake_load)

    result = analyze_watchlist(
        watchlist=[WatchlistRecord(code="TEST")],
        model_dir=models_dir,
        ml_config_path=ml_config_path,
        raw_data_dir=raw_dir,
        entry_analysis_dir=tmp_path / "entry_analysis",
        skip_market_update=True,
    )

    preds = result.signals[0].predictions
    assert preds["task3_days"].confidence is None
    assert preds["task3_days"].value == pytest.approx(15.4)
