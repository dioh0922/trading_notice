from __future__ import annotations

import logging
from typing import Any

import httpx

from app.services.analyzer import DailyCheckResult, PositionCheckItem
from app.services.entry_analyzer import EntryAnalysisResult, EntrySignal

log = logging.getLogger(__name__)

COLOR_RED = 0xE74C3C
COLOR_ORANGE = 0xF39C12
COLOR_GREEN = 0x2ECC71
COLOR_BLUE = 0x3498DB
COLOR_GRAY = 0x95A5A6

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

    holding_str = f"{item.count}口"
    if item.alert_level == "TIME_RULE" and item.holding_days is not None:
        holding_str = f"{item.count}口・{item.holding_days}日"

    flag_str = item.flags[0] if item.flags else "-"

    lines = [
        f"現在値: **{close_str}** (取得: {item.entry_price:,.1f} / 損益: **{ret_str}** / 保有: {holding_str})",
        f"予測: `{item.predicted_label or '-'}` (確信度: {conf_str})",
        f"フラグ: {flag_str}",
    ]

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


def _format_entry_signal_field(signal: EntrySignal) -> dict[str, Any]:
    task1 = signal.predictions.get("task1")
    conf_str = (
        f"{task1.confidence * 100:.1f}%"
        if task1 and task1.confidence is not None
        else "-"
    )
    if task1 and task1.label == "up":
        dir_label = "📈 上昇期待 (up)"
    elif task1 and task1.label == "down":
        dir_label = "📉 下落警戒 (down)"
    else:
        dir_label = f"`{task1.label}`" if task1 else "-"

    task3_parts: list[str] = []
    task3_hit = signal.predictions.get("task3_hit")
    if task3_hit:
        hit_conf = f" ({task3_hit.confidence * 100:.1f}%)" if task3_hit.confidence is not None else ""
        task3_parts.append(f"到達: `{task3_hit.label}`{hit_conf}")
    task3_days = signal.predictions.get("task3_days")
    if task3_days:
        days_str = (
            f"約{task3_days.value:.1f}日"
            if task3_days.value is not None
            else task3_days.label
        )
        task3_parts.append(f"日数目安: {days_str}")
    task3_str = " / ".join(task3_parts) if task3_parts else "-"

    close_str = f"{signal.close:,.1f}" if signal.close is not None else "-"
    lines = [
        f"現在値: **{close_str}** (取得日: {signal.date})",
        f"中期トレンド予測: {dir_label} (確信度: {conf_str})",
        f"task3 予測: {task3_str}",
    ]
    return {
        "name": f"{signal.code} {signal.name}",
        "value": _truncate("\n".join(lines)),
        "inline": False,
    }


def build_entry_payload(result: EntryAnalysisResult) -> dict[str, Any]:
    """EntryAnalysisResult からエントリー通知用 Discord JSON ペイロードを構築する。"""
    alert_signals = result.alert_signals
    error_signals = [s for s in result.signals if s.status == "error"]
    has_errors = bool(error_signals) or bool(result.market_errors)

    if has_errors:
        color = COLOR_RED
    elif alert_signals:
        color = COLOR_BLUE
    else:
        color = COLOR_GRAY

    summary_lines = [
        f"実行日時: {result.run_at}",
        f"総銘柄数: **{result.total}** (正常分析: {result.success_count}, エラー: {result.error_count})",
    ]

    fields: list[dict[str, Any]] = []
    for signal in alert_signals[:MAX_EMBED_FIELDS]:
        fields.append(_format_entry_signal_field(signal))

    if len(alert_signals) > MAX_EMBED_FIELDS:
        omitted = len(alert_signals) - MAX_EMBED_FIELDS
        summary_lines.append(f"※ 表示上限のため他 {omitted} 件のエントリー候補を省略しました。")

    if error_signals and len(fields) < MAX_EMBED_FIELDS:
        err_lines = [f"- `{s.code}`: {s.error}" for s in error_signals]
        fields.append(
            {
                "name": "分析エラー銘柄",
                "value": _truncate("\n".join(err_lines)),
                "inline": False,
            }
        )

    if result.market_errors and len(fields) < MAX_EMBED_FIELDS:
        mkt_lines = [f"- `{code}`: {msg}" for code, msg in result.market_errors.items()]
        fields.append(
            {
                "name": "株価取得エラー",
                "value": _truncate("\n".join(mkt_lines)),
                "inline": False,
            }
        )

    if has_errors and not alert_signals:
        title = "⚠️ エントリー分析: エラーあり"
    elif has_errors:
        title = f"⚠️ エントリー分析: 候補 {len(alert_signals)}件 (エラーあり)"
    elif not alert_signals:
        title = "✅ エントリー分析: 強いシグナルなし"
    else:
        title = f"🔔 エントリー分析: 候補 {len(alert_signals)}件"

    embed: dict[str, Any] = {
        "title": title,
        "description": "\n".join(summary_lines),
        "color": color,
        "fields": fields,
    }
    return {"embeds": [embed]}


def send_entry_signal(
    webhook_url: str,
    result: EntryAnalysisResult,
    client: httpx.Client | None = None,
) -> bool:
    """Discord Webhook へエントリー候補通知を送信する。送信した場合は True を返す。"""
    url = webhook_url.strip()
    if not url:
        log.info("DISCORD_WEBHOOK_URL is not configured; skipping entry signal notification.")
        return False

    has_errors = result.error_count > 0 or bool(result.market_errors)
    if not result.alert_signals and not has_errors:
        log.info("No entry alert signals detected; skipping entry notification.")
        return False

    payload = build_entry_payload(result)

    if client is not None:
        resp = client.post(url, json=payload, timeout=15.0)
        resp.raise_for_status()
    else:
        with httpx.Client(timeout=15.0) as c:
            resp = c.post(url, json=payload)
            resp.raise_for_status()

    log.info(
        "Entry signal Discord notification sent successfully (%d signals).",
        len(result.alert_signals),
    )
    return True
