from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.repositories.position_csv import PositionRecord
from app.services.analyzer import analyze_positions, build_alert_flags


@dataclass
class _TargetHit:
    take_profit_hit: bool = False
    stop_loss_hit: bool = False


@dataclass
class _PosStatus:
    unrealized_return: float
    target_hit: _TargetHit
    time_rule_triggered: bool = False


def test_build_alert_flags_stop_loss_and_prediction() -> None:
    status = _PosStatus(unrealized_return=-0.055, target_hit=_TargetHit(stop_loss_hit=True))
    flags = build_alert_flags(status, predicted_label="lower", confidence=0.80)
    assert flags == ["🚨 損切りライン到達(-5%): 即時損切り対象"]


def test_build_alert_flags_take_profit_and_contradiction() -> None:
    status = _PosStatus(unrealized_return=0.11, target_hit=_TargetHit(take_profit_hit=True))
    flags = build_alert_flags(status, predicted_label="lower", confidence=0.70)
    assert "🎯 利確ライン到達(+10%): 下降兆候監視" in flags
    assert "🚨 損切り警戒(予測下落)" in flags
    assert "⚠️ 含み益到達も予測は下落方向（反落リスクに留意）" in flags


def test_build_alert_flags_time_rule_and_normal() -> None:
    profit_status = _PosStatus(
        unrealized_return=0.02, target_hit=_TargetHit(), time_rule_triggered=True
    )
    assert build_alert_flags(profit_status, "neutral", 0.5) == ["⏱️ 30日ルール発動: 全清算検討"]

    loss_status = _PosStatus(
        unrealized_return=-0.02, target_hit=_TargetHit(), time_rule_triggered=True
    )
    assert build_alert_flags(loss_status, "neutral", 0.5) == ["⏱️ 30日ルール発動: 半数損切り検討"]

    normal_status = _PosStatus(unrealized_return=0.01, target_hit=_TargetHit())
    assert build_alert_flags(normal_status, "upper", 0.64) == []


def test_analyze_positions_self_contained_with_local_model(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parent.parent
    model_dir = project_root / "models" / "task2"
    reliability_path = project_root / "config" / "reliability_table.json"
    ml_config_path = project_root / "config" / "ml_config.yaml"

    if not model_dir.exists():
        return

    # 80日分のダミーOHLCV CSVを作成して推論パイプラインを単体検証
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    lines = ["Date,Open,High,Low,Close,Volume"]
    for i in range(80):
        day = f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}"
        price = 1400.0 + i * 2.0
        lines.append(f"{day},{price},{price + 10},{price - 10},{price},{10000 + i * 100}")
    (raw_dir / "2331.csv").write_text("\n".join(lines), encoding="utf-8")

    result = analyze_positions(
        positions=[PositionRecord(code="2331", entry_price=1475.0, count=4, entry_date="2026-12-17")],
        model_dir=model_dir,
        reliability_path=reliability_path,
        ml_config_path=ml_config_path,
        raw_data_dir=raw_dir,
    )
    assert result.total_positions == 1
    assert result.success_count == 1
    assert result.error_count == 0
    item = result.items[0]
    assert item.code == "2331"
    assert item.count == 4
    assert item.latest_close is not None
    assert item.predicted_label in {"upper", "lower", "timeout"}
