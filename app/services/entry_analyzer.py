from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from pydantic import BaseModel, Field

from app.ml.config import load_ml_config
from app.ml.features_cross import get_latest_features_for_all
from app.ml.predict import load_ensemble_models
from app.repositories.watchlist import WatchlistRecord
from app.services.market_data import update_market_data

log = logging.getLogger(__name__)

ENTRY_MODEL_TASKS = ["task1", "task3_hit", "task3_days"]


class PredictionResult(BaseModel):
    """1タスク分の予測結果。"""

    label: str
    confidence: float | None = None
    value: float | None = None


class EntrySignal(BaseModel):
    """1銘柄分のエントリー分析結果。"""

    code: str
    name: str
    date: str
    close: float | None = None
    predictions: dict[str, PredictionResult] = Field(default_factory=dict)
    status: str = "success"
    error: str = ""


class EntryAnalysisResult(BaseModel):
    """エントリー分析全体の結果サマリー。"""

    run_at: str
    total: int
    success_count: int
    error_count: int
    signals: list[EntrySignal] = Field(default_factory=list)
    market_errors: dict[str, str] = Field(default_factory=dict)

    @property
    def alert_signals(self) -> list[EntrySignal]:
        """通知対象シグナル: task1 の up/down かつ信頼度 >= 0.70。"""
        alerts: list[EntrySignal] = []
        for signal in self.signals:
            pred = signal.predictions.get("task1")
            if (
                pred
                and pred.label in ("up", "down")
                and pred.confidence is not None
                and pred.confidence >= 0.70
            ):
                alerts.append(signal)
        return alerts


def _format_predictions(predictions: dict[str, PredictionResult]) -> str:
    parts: list[str] = []
    for task, pred in predictions.items():
        if pred.confidence is not None:
            parts.append(f"{task}={pred.label}({pred.confidence:.2f})")
        else:
            parts.append(f"{task}={pred.label}")
    return ", ".join(parts)


def _is_alert_signal(signal: EntrySignal) -> bool:
    pred = signal.predictions.get("task1")
    return (
        pred is not None
        and pred.label in ("up", "down")
        and pred.confidence is not None
        and pred.confidence >= 0.70
    )


def _ensure_feature_columns(latest_df: pl.DataFrame, feature_cols: list[str]) -> pl.DataFrame:
    """モデルが要求する特徴量列が不足している場合、デフォルト値で補完する。"""
    for col in feature_cols:
        if col not in latest_df.columns:
            default_val = 0.5 if ("rank_pct" in col or col == "market_up_ratio") else 0.0
            latest_df = latest_df.with_columns(pl.lit(default_val).alias(col))
    return latest_df


def _load_entry_models(model_dir: Path) -> dict[str, tuple[list[Any], dict[str, Any]]]:
    """task1 / task3_hit / task3_days モデルをロードする。存在しない場合は WARN ログ。"""
    models_by_task: dict[str, tuple[list[Any], dict[str, Any]]] = {}
    for task in ENTRY_MODEL_TASKS:
        task_dir = model_dir / task
        if not task_dir.exists():
            log.warning("Entry model directory not found: %s", task_dir)
            continue
        try:
            models, metadata = load_ensemble_models(task_dir)
            models_by_task[task] = (models, metadata)
        except FileNotFoundError as e:
            log.warning("Entry model for %s not available: %s", task, e)
    return models_by_task


def _predict_for_ticker(
    latest_df: pl.DataFrame,
    models_by_task: dict[str, tuple[list[Any], dict[str, Any]]],
) -> dict[str, PredictionResult]:
    """1銘柄の最新特徴量に対し、各タスクの予測を実行する。"""
    predictions: dict[str, PredictionResult] = {}
    for task, (models, metadata) in models_by_task.items():
        feature_cols: list[str] = metadata["feature_columns"]
        classes: list[str] | None = metadata.get("label_classes")

        latest_df = _ensure_feature_columns(latest_df, feature_cols)
        X = latest_df.select(feature_cols).to_pandas()

        if classes:
            probas = [m.predict_proba(X) for m in models]
            avg_proba = np.mean(probas, axis=0)[0]

            max_idx = int(np.argmax(avg_proba))
            label = str(classes[max_idx])
            confidence = float(avg_proba[max_idx])
            predictions[task] = PredictionResult(label=label, confidence=confidence)
        else:
            # label_classes が無い場合は回帰モデルとして扱う
            vals = [float(m.predict(X)[0]) for m in models]
            avg_val = float(np.mean(vals))
            predictions[task] = PredictionResult(
                label=f"{avg_val:.1f}d",
                confidence=None,
                value=avg_val,
            )
    return predictions


def _save_signal(signal: EntrySignal, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{signal.code}.json"
    path.write_text(signal.model_dump_json(indent=2), encoding="utf-8")
    return path


def analyze_watchlist(
    watchlist: list[WatchlistRecord],
    model_dir: Path,
    ml_config_path: Path,
    raw_data_dir: Path,
    entry_analysis_dir: Path,
    names: dict[str, str] | None = None,
    *,
    skip_market_update: bool = False,
) -> EntryAnalysisResult:
    """ウォッチリスト銘柄のエントリー分析を実行する。"""
    names = names or {}
    codes = [w.code for w in watchlist]

    market_errors: dict[str, str] = {}
    if not skip_market_update and codes:
        log.info("Updating market data for %d watchlist tickers", len(codes))
        mkt_res = update_market_data(codes, raw_data_dir)
        market_errors = mkt_res.failed_errors

    ml_config = load_ml_config(ml_config_path)
    models_by_task = _load_entry_models(model_dir)

    if "task1" not in models_by_task:
        log.warning("Required entry model 'task1' not available under %s; skipping inference.", model_dir)
        signals = [
            EntrySignal(
                code=rec.code,
                name=rec.watch_name or names.get(rec.code, rec.code),
                date="",
                status="error",
                error="Required entry model 'task1' not available",
            )
            for rec in watchlist
        ]
        return EntryAnalysisResult(
            run_at=datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(timespec="seconds"),
            total=len(signals),
            success_count=0,
            error_count=len(signals),
            signals=signals,
            market_errors=market_errors,
        )

    latest_by_ticker = get_latest_features_for_all(codes, raw_data_dir, ml_config)

    signals: list[EntrySignal] = []
    for rec in watchlist:
        try:
            latest = latest_by_ticker.get(rec.code)
            if latest is None or latest.height == 0:
                raise ValueError(f"Latest features not available for {rec.code}")

            date_str = str(latest["date"][0])
            close_val = float(latest["close"][0])
            preds = _predict_for_ticker(latest, models_by_task) if models_by_task else {}

            signal = EntrySignal(
                code=rec.code,
                name=rec.watch_name or names.get(rec.code, rec.code),
                date=date_str,
                close=close_val,
                predictions=preds,
                status="success",
            )
            _save_signal(signal, entry_analysis_dir)
            signals.append(signal)
            alert_mark = "ALERT" if _is_alert_signal(signal) else "-"
            log.info(
                "Entry result for %s %s: close=%s, predictions=%s [%s]",
                rec.code,
                signal.name,
                close_val,
                _format_predictions(preds),
                alert_mark,
            )
        except Exception as e:  # noqa: BLE001
            log.exception("Error analyzing watchlist ticker %s", rec.code)
            signals.append(
                EntrySignal(
                    code=rec.code,
                    name=rec.watch_name or names.get(rec.code, rec.code),
                    date="",
                    status="error",
                    error=str(e),
                )
            )

    success_count = sum(1 for s in signals if s.status == "success")
    error_count = sum(1 for s in signals if s.status == "error")

    result = EntryAnalysisResult(
        run_at=datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(timespec="seconds"),
        total=len(signals),
        success_count=success_count,
        error_count=error_count,
        signals=signals,
        market_errors=market_errors,
    )

    if result.alert_signals:
        log.info("Final entry alert signals (%d):", len(result.alert_signals))
        for s in result.alert_signals:
            pred = s.predictions["task1"]
            log.info(
                "  %s %s: close=%s, prediction=%s, confidence=%.2f",
                s.code,
                s.name,
                s.close,
                pred.label,
                pred.confidence,
            )
    else:
        log.info("No entry alert signals detected.")

    return result
