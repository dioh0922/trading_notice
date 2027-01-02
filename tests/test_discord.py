from __future__ import annotations

import httpx

from app.services.analyzer import DailyCheckResult, PositionCheckItem
from app.services.discord import (
    COLOR_BLUE,
    COLOR_GRAY,
    COLOR_GREEN,
    COLOR_ORANGE,
    COLOR_RED,
    build_discord_payload,
    build_entry_payload,
    send_discord_notification,
    send_entry_signal,
)
from app.services.entry_analyzer import EntryAnalysisResult, EntrySignal, PredictionResult


def _sample_result(alert: bool = False, stop_loss: bool = False) -> DailyCheckResult:
    flags = []
    alert_level = "NONE"
    if stop_loss:
        flags = ["🚨 損切りライン到達(-5%): 即時損切り対象"]
        alert_level = "STOP_LOSS"
    elif alert:
        flags = ["✨ 利確検討(予測上昇)"]
        alert_level = "WATCH"

    item = PositionCheckItem(
        code="2331",
        name="Test Corp",
        entry_price=1475.0,
        count=4,
        entry_date="2026-12-17",
        holding_days=3,
        latest_close=1500.0,
        date="2026-12-20",
        unrealized_return=0.0169,
        predicted_label="upper",
        confidence=0.72,
        precision=0.68,
        support=40,
        flags=flags,
        alert_level=alert_level,
        recommended_rule_action="現状維持",
        status="success",
    )
    return DailyCheckResult(
        run_at="2026-12-20T15:45:00",
        total_positions=1,
        success_count=1,
        alert_count=1 if flags else 0,
        error_count=0,
        items=[item],
    )


def test_build_discord_payload_colors() -> None:
    normal_payload = build_discord_payload(_sample_result(alert=False))
    assert normal_payload["embeds"][0]["color"] == COLOR_GREEN
    assert normal_payload["embeds"][0]["fields"] == []

    watch_payload = build_discord_payload(_sample_result(alert=True))
    assert watch_payload["embeds"][0]["color"] == COLOR_ORANGE
    assert len(watch_payload["embeds"][0]["fields"]) == 1
    assert "4口" in watch_payload["embeds"][0]["fields"][0]["value"]

    stop_payload = build_discord_payload(_sample_result(stop_loss=True))
    assert stop_payload["embeds"][0]["color"] == COLOR_RED


def test_format_alert_field_spec() -> None:
    # 1. ルール未抵触 (alert_level="NONE") の場合: holding_days と 推奨 は出力されない
    none_rule_item = PositionCheckItem(
        code="7203",
        name="Toyota",
        entry_price=2900.0,
        count=100,
        holding_days=12,
        latest_close=2850.0,
        unrealized_return=-0.0172,
        predicted_label="lower",
        confidence=0.725,
        precision=0.68,
        support=30,
        flags=["🚨 損切り警戒(予測下落)", "⚠️ 含み損到達も予測は上昇方向（回復の可能性）"],
        alert_level="NONE",
        recommended_rule_action="ルール抵触なし。継続保有・監視。",
        status="success",
    )
    # 2. 30日ルール抵触 (alert_level="TIME_RULE") の場合: holding_days が出力され、推奨 は出力されない
    time_rule_item = PositionCheckItem(
        code="6758",
        name="Sony",
        entry_price=3000.0,
        count=10,
        holding_days=35,
        latest_close=3050.0,
        unrealized_return=0.0167,
        predicted_label="middle",
        confidence=0.55,
        precision=0.60,
        support=25,
        flags=["⏱️ 30日ルール発動: 全清算検討"],
        alert_level="TIME_RULE",
        recommended_rule_action="保有から35日経過。\n全清算を検討してください。",
        status="success",
    )
    result = DailyCheckResult(
        run_at="2026-12-29T15:45:00",
        total_positions=2,
        success_count=2,
        alert_count=2,
        error_count=0,
        items=[none_rule_item, time_rule_item],
    )
    payload = build_discord_payload(result)
    fields = payload["embeds"][0]["fields"]
    assert len(fields) == 2

    none_val = fields[0]["value"]
    assert "保有: 100口)" in none_val
    assert "12日" not in none_val
    assert "予測: `lower` (確信度: 72.5%)" in none_val
    assert "フラグ: 🚨 損切り警戒(予測下落)" in none_val
    flag_line = [line for line in none_val.splitlines() if line.startswith("フラグ:")][0]
    assert " / " not in flag_line
    assert "含み損到達" not in none_val
    assert "過去精度" not in none_val
    assert "推奨:" not in none_val

    time_val = fields[1]["value"]
    assert "保有: 10口・35日)" in time_val
    assert "予測: `middle` (確信度: 55.0%)" in time_val
    assert "推奨:" not in time_val


def test_send_discord_notification_behavior() -> None:
    normal = _sample_result(alert=False)
    assert send_discord_notification("", normal) is False
    assert send_discord_notification("https://example.com/hook", normal, notify_on_no_alert=False) is False

    called = {}

    def handler(request: httpx.Request) -> httpx.Response:
        called["url"] = str(request.url)
        return httpx.Response(204)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        sent = send_discord_notification(
            "https://discord.com/api/webhooks/test",
            _sample_result(alert=True),
            client=client,
        )
    assert sent is True
    assert called["url"] == "https://discord.com/api/webhooks/test"


def _sample_entry_result(alert_label: str = "up", confidence: float = 0.80) -> EntryAnalysisResult:
    return EntryAnalysisResult(
        run_at="2026-12-30T16:45:00",
        total=2,
        success_count=2,
        error_count=0,
        signals=[
            EntrySignal(
                code="TEST",
                name="Test Entry",
                date="2026-12-30",
                close=1500.0,
                predictions={
                    "task1": PredictionResult(label=alert_label, confidence=confidence),
                    "task3_hit": PredictionResult(label="hit", confidence=0.65),
                },
                status="success",
            ),
            EntrySignal(
                code="WEAK",
                name="Weak Signal",
                date="2026-12-30",
                close=2000.0,
                predictions={
                    "task1": PredictionResult(label="upper", confidence=0.50),
                },
                status="success",
            ),
        ],
    )


def test_build_entry_payload_colors() -> None:
    alert_payload = build_entry_payload(_sample_entry_result())
    assert alert_payload["embeds"][0]["color"] == COLOR_BLUE
    assert len(alert_payload["embeds"][0]["fields"]) == 1
    assert "TEST Test Entry" in alert_payload["embeds"][0]["fields"][0]["name"]

    no_alert = build_entry_payload(
        EntryAnalysisResult(
            run_at="2026-12-30T16:45:00",
            total=1,
            success_count=1,
            error_count=0,
            signals=[
                EntrySignal(
                    code="WEAK",
                    name="Weak",
                    date="2026-12-30",
                    close=1000.0,
                    predictions={"task1": PredictionResult(label="timeout", confidence=0.90)},
                    status="success",
                )
            ],
        )
    )
    assert no_alert["embeds"][0]["color"] == COLOR_GRAY
    assert no_alert["embeds"][0]["fields"] == []
    assert "強いシグナルなし" in no_alert["embeds"][0]["title"]


def test_send_entry_signal_behavior() -> None:
    alert = _sample_entry_result()
    assert send_entry_signal("", alert) is False

    called = {}

    def handler(request: httpx.Request) -> httpx.Response:
        called["url"] = str(request.url)
        return httpx.Response(204)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        sent = send_entry_signal(
            "https://discord.com/api/webhooks/test",
            alert,
            client=client,
        )
    assert sent is True
    assert called["url"] == "https://discord.com/api/webhooks/test"


def test_build_entry_payload_includes_task3_days_and_errors() -> None:
    result = EntryAnalysisResult(
        run_at="2026-12-30T16:45:00",
        total=2,
        success_count=1,
        error_count=1,
        signals=[
            EntrySignal(
                code="285A",
                name="キオクシア",
                date="2026-12-30",
                close=9081.0,
                predictions={
                    "task1": PredictionResult(label="up", confidence=0.82),
                    "task3_hit": PredictionResult(label="upper", confidence=0.71),
                    "task3_days": PredictionResult(label="14.5d", confidence=None, value=14.5),
                },
                status="success",
            ),
            EntrySignal(
                code="9999",
                name="Error Corp",
                date="",
                status="error",
                error="CSV not found",
            ),
        ],
    )
    payload = build_entry_payload(result)
    embed = payload["embeds"][0]
    assert embed["color"] == COLOR_RED
    field_values = "\n".join(f["value"] for f in embed["fields"])
    assert "到達: `upper` (71.0%)" in field_values
    assert "日数目安: 約14.5日" in field_values
    assert "9999" in field_values
    assert "CSV not found" in field_values

