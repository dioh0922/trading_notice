from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from app.ml.config import load_ml_config
from app.ml.predict import get_latest_features, load_ensemble_models
from app.ml.reliability import load_reliability_table, lookup_reliability
from app.ml.rules import evaluate_position_rules
from app.repositories.position_csv import PositionRecord

log = logging.getLogger(__name__)


class PositionCheckItem(BaseModel):
    """1銘柄分のポジション評価・予測・アラート結果。"""

    code: str
    name: str
    entry_price: float
    count: int = 1
    entry_date: str | None = None
    holding_days: int | None = None
    latest_close: float | None = None
    date: str | None = None
    unrealized_return: float | None = None
    predicted_label: str | None = None
    confidence: float | None = None
    precision: float | None = None
    support: int = 0
    support_note: str = ""
    flags: list[str] = Field(default_factory=list)
    alert_level: str = "NONE"
    recommended_rule_action: str = ""
    status: str = "success"  # "success" | "error"
    error: str = ""

    @property
    def is_alert(self) -> bool:
        return self.status == "success" and len(self.flags) > 0

    @property
    def flag_summary(self) -> str:
        if self.status == "error":
            return "❌エラー"
        return " / ".join(self.flags) if self.flags else "正常"


class DailyCheckResult(BaseModel):
    """日次チェック全体の結果サマリー。"""

    run_at: str
    total_positions: int
    success_count: int
    alert_count: int
    error_count: int
    items: list[PositionCheckItem] = Field(default_factory=list)

    @property
    def alert_items(self) -> list[PositionCheckItem]:
        return [item for item in self.items if item.is_alert]

    @property
    def error_items(self) -> list[PositionCheckItem]:
        return [item for item in self.items if item.status == "error"]


def build_alert_flags(
    pos_status: Any,
    predicted_label: str,
    confidence: float,
) -> list[str]:
    """ルール判定とML予測に基づくアラートフラグを生成する。"""
    flags: list[str] = []
    unrealized_return = pos_status.unrealized_return

    # 1. ルールに基づくアラート（最優先）
    if pos_status.target_hit.stop_loss_hit:
        flags.append("🚨 損切りライン到達(-5%): 即時損切り対象")
    elif pos_status.target_hit.take_profit_hit:
        flags.append("🎯 利確ライン到達(+10%): 下降兆候監視")
    elif pos_status.time_rule_triggered:
        if unrealized_return >= 0:
            flags.append("⏱️ 30日ルール発動: 全清算検討")
        else:
            flags.append("⏱️ 30日ルール発動: 半数損切り検討")

    # 2. 予測に基づくアラート (閾値 0.65)
    if (
        predicted_label == "lower"
        and confidence >= 0.65
        and not pos_status.target_hit.stop_loss_hit
    ):
        flags.append("🚨 損切り警戒(予測下落)")
    elif (
        predicted_label == "upper"
        and confidence >= 0.65
        and not pos_status.target_hit.take_profit_hit
    ):
        flags.append("✨ 利確検討(予測上昇)")

    # 3. 予測と実損益の相反（矛盾）チェック
    if unrealized_return >= 0.08 and predicted_label == "lower":
        flags.append("⚠️ 含み益到達も予測は下落方向（反落リスクに留意）")
    elif unrealized_return <= -0.04 and predicted_label == "upper":
        flags.append("⚠️ 含み損到達も予測は上昇方向（回復の可能性）")

    return flags


def analyze_positions(
    positions: list[PositionRecord],
    model_dir: Path,
    reliability_path: Path,
    ml_config_path: Path,
    raw_data_dir: Path,
) -> DailyCheckResult:
    """保有ポジション一覧に対してルール判定とML推論を実行し、構造化結果を返す。"""
    models, metadata = load_ensemble_models(model_dir)
    feature_cols: list[str] = metadata["feature_columns"]
    classes: list[str] = metadata["label_classes"]
    reliability_table = load_reliability_table(reliability_path)
    ml_config = load_ml_config(ml_config_path)

    names_map: dict[str, str] = {}
    names_path = raw_data_dir / "names.json"
    if names_path.exists():
        with open(names_path, "r", encoding="utf-8") as f:
            names_map = json.load(f)

    items: list[PositionCheckItem] = []

    for pos in positions:
        ticker = pos.code
        name = names_map.get(ticker, ticker)
        try:
            latest_df = get_latest_features(ml_config, ticker, raw_data_dir, feature_cols)
            latest_date = str(latest_df["date"][0])
            latest_close = float(latest_df["close"][0])

            pos_status = evaluate_position_rules(
                code=ticker,
                entry_price=pos.entry_price,
                current_price=latest_close,
                entry_date=pos.entry_date,
            )

            X = latest_df.select(feature_cols).to_pandas()
            probas = [m.predict_proba(X) for m in models]
            avg_proba = np.mean(probas, axis=0)[0]

            max_idx = int(np.argmax(avg_proba))
            predicted_label = str(classes[max_idx])
            confidence = float(avg_proba[max_idx])

            precision, support = lookup_reliability(
                reliability_table, predicted_label, confidence
            )
            support_note = "※母数少" if support < 20 else ""
            flags = build_alert_flags(pos_status, predicted_label, confidence)

            items.append(
                PositionCheckItem(
                    code=ticker,
                    name=name,
                    entry_price=pos.entry_price,
                    count=pos.count,
                    entry_date=pos_status.entry_date,
                    holding_days=pos_status.holding_days,
                    latest_close=latest_close,
                    date=latest_date,
                    unrealized_return=pos_status.unrealized_return,
                    predicted_label=predicted_label,
                    confidence=confidence,
                    precision=precision,
                    support=support,
                    support_note=support_note,
                    flags=flags,
                    alert_level=pos_status.alert_level,
                    recommended_rule_action=pos_status.recommended_rule_action,
                    status="success",
                )
            )
        except Exception as e:
            log.exception("Error analyzing ticker %s", ticker)
            items.append(
                PositionCheckItem(
                    code=ticker,
                    name=name,
                    entry_price=pos.entry_price,
                    count=pos.count,
                    entry_date=pos.entry_date,
                    status="error",
                    error=str(e),
                )
            )

    success_count = sum(1 for i in items if i.status == "success")
    alert_count = sum(1 for i in items if i.is_alert)
    error_count = sum(1 for i in items if i.status == "error")

    return DailyCheckResult(
        run_at=datetime.now().isoformat(timespec="seconds"),
        total_positions=len(items),
        success_count=success_count,
        alert_count=alert_count,
        error_count=error_count,
        items=items,
    )
