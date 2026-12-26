from __future__ import annotations

import httpx

from app.services.analyzer import DailyCheckResult, PositionCheckItem
from app.services.discord import (
    COLOR_GREEN,
    COLOR_ORANGE,
    COLOR_RED,
    build_discord_payload,
    send_discord_notification,
)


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
