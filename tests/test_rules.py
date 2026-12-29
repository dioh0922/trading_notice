from __future__ import annotations

from app.ml.rules import evaluate_position_rules


def test_evaluate_position_rules_time_rule_30_days() -> None:
    # 29日経過ではタイムルールは発動しない
    status_29d = evaluate_position_rules(
        code="2331",
        entry_price=1000.0,
        current_price=1020.0,
        entry_date="2026-11-01",
        current_date="2026-11-30",
    )
    assert status_29d.holding_days == 29
    assert status_29d.time_rule_triggered is False
    assert status_29d.alert_level == "NONE"

    # 30日経過（含み益）で30日ルール発動
    status_30d_profit = evaluate_position_rules(
        code="2331",
        entry_price=1000.0,
        current_price=1020.0,
        entry_date="2026-11-01",
        current_date="2026-12-01",
    )
    assert status_30d_profit.holding_days == 30
    assert status_30d_profit.time_rule_triggered is True
    assert status_30d_profit.alert_level == "TIME_RULE"
    assert "30日横ばいルール" in status_30d_profit.alert_message

    # 30日経過（含み損）で30日ルール発動
    status_30d_loss = evaluate_position_rules(
        code="2331",
        entry_price=1000.0,
        current_price=980.0,
        entry_date="2026-11-01",
        current_date="2026-12-01",
    )
    assert status_30d_loss.holding_days == 30
    assert status_30d_loss.time_rule_triggered is True
    assert status_30d_loss.alert_level == "TIME_RULE"
    assert "30日横ばいルール" in status_30d_loss.alert_message
