from __future__ import annotations

import logging
from typing import Any

import httpx

from app.services.analyzer import DailyCheckResult, PositionCheckItem

log = logging.getLogger(__name__)

COLOR_RED = 0xE74C3C
COLOR_ORANGE = 0xF39C12
COLOR_GREEN = 0x2ECC71

MAX_EMBED_FIELDS = 25
MAX_FIELD_VALUE_LEN = 1000


def _truncate(text: str, limit: int = MAX_FIELD_VALUE_LEN) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _format_alert_field(item: PositionCheckItem) -> dict[str, Any]:
    ret_str = f"{item.unrealized_return * 100:+.2f}%" if item.unrealized_return is not None else "-"
    close_str = f"{item.latest_close:,.1f}" if item.latest_close is not None else "-"
    conf_str = f"{item.confidence * 100:.1f}%" if item.confidence is not None else "-"
    prec_str = f"{item.precision * 100:.1f}%" if item.precision is not None else "校正なし"
    days_str = f"{item.holding_days}日" if item.holding_days is not None else "-"

    lines = [
        f"現在値: **{close_str}** (取得: {item.entry_price:,.1f} / 損益: **{ret_str}** / 保有: {item.count}口・{days_str})",
        f"予測: `{item.predicted_label or '-'}` (確信度: {conf_str}, 過去精度: {prec_str}{item.support_note})",
        f"フラグ: {' / '.join(item.flags)}",
    ]
    if item.recommended_rule_action:
        lines.append(f"推奨: {item.recommended_rule_action}")

    return {
        "name": f"{item.code} {item.name}",
        "value": _truncate("\n".join(lines)),
        "inline": False,
    }


def _select_embed_color(result: DailyCheckResult, has_market_errors: bool) -> int:
    has_stop_loss = any(item.alert_level == "STOP_LOSS" for item in result.alert_items)
    if has_stop_loss or result.error_count > 0 or has_market_errors:
        return COLOR_RED
    if result.alert_count > 0:
        return COLOR_ORANGE
    return COLOR_GREEN


def build_discord_payload(
    result: DailyCheckResult,
    market_errors: dict[str, str] | None = None,
) -> dict[str, Any]:
    """DailyCheckResult から Discord Webhook 用 JSON ペイロードを構築する。"""
    market_errors = market_errors or {}
    color = _select_embed_color(result, bool(market_errors))

    summary_lines = [
        f"実行日時: {result.run_at}",
        (
            f"総銘柄数: **{result.total_positions}** "
            f"(正常分析: {result.success_count}, 要注意: {result.alert_count}, エラー: {result.error_count})"
        ),
    ]

    fields: list[dict[str, Any]] = []

    for item in result.alert_items[:MAX_EMBED_FIELDS]:
        fields.append(_format_alert_field(item))

    if len(result.alert_items) > MAX_EMBED_FIELDS:
        omitted = len(result.alert_items) - MAX_EMBED_FIELDS
        summary_lines.append(f"※ 表示上限のため他 {omitted} 件の要注意銘柄を省略しました。")

    if result.error_items and len(fields) < MAX_EMBED_FIELDS:
        err_lines = [f"- `{e.code}`: {e.error}" for e in result.error_items]
        fields.append(
            {
                "name": "分析エラー銘柄",
                "value": _truncate("\n".join(err_lines)),
                "inline": False,
            }
        )

    if market_errors and len(fields) < MAX_EMBED_FIELDS:
        mkt_lines = [f"- `{code}`: {msg}" for code, msg in market_errors.items()]
        fields.append(
            {
                "name": "株価取得エラー",
                "value": _truncate("\n".join(mkt_lines)),
                "inline": False,
            }
        )

    if result.alert_count == 0 and result.error_count == 0 and not market_errors:
        title = "✅ 日次ポジションチェック: 異常なし"
    elif result.error_count > 0 or market_errors:
        title = "⚠️ 日次ポジションチェック: 要注意・エラーあり"
    else:
        title = f"🔔 日次ポジションチェック: 要注意 {result.alert_count}件"

    embed: dict[str, Any] = {
        "title": title,
        "description": "\n".join(summary_lines),
        "color": color,
        "fields": fields,
    }
    return {"embeds": [embed]}


def send_discord_notification(
    webhook_url: str,
    result: DailyCheckResult,
    notify_on_no_alert: bool = True,
    market_errors: dict[str, str] | None = None,
    client: httpx.Client | None = None,
) -> bool:
    """Discord Webhook へ日次チェック結果を送信する。送信した場合は True を返す。"""
    url = webhook_url.strip()
    if not url:
        log.info("DISCORD_WEBHOOK_URL is not configured; skipping Discord notification.")
        return False

    has_issues = result.alert_count > 0 or result.error_count > 0 or bool(market_errors)
    if not notify_on_no_alert and not has_issues:
        log.info("No alerts or errors detected and notify_on_no_alert=False; skipping notification.")
        return False

    payload = build_discord_payload(result, market_errors=market_errors)

    if client is not None:
        resp = client.post(url, json=payload, timeout=15.0)
        resp.raise_for_status()
    else:
        with httpx.Client(timeout=15.0) as c:
            resp = c.post(url, json=payload)
            resp.raise_for_status()

    log.info(
        "Discord notification sent successfully (alerts=%d, errors=%d).",
        result.alert_count,
        result.error_count,
    )
    return True
