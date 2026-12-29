from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

from app.repositories.history_store import HistoryStore
from app.repositories.position_csv import PositionRepository
from app.services.analyzer import DailyCheckResult, analyze_positions
from app.services.discord import send_discord_notification
from app.services.html_report import write_html_report
from app.services.market_data import MarketDataUpdateResult, update_market_data
from config.settings import Settings, get_settings

log = logging.getLogger(__name__)


@dataclass
class DailyCheckJobOutput:
    """日次チェックジョブの実行結果。"""

    check_result: DailyCheckResult
    history_path: Path
    discord_sent: bool
    market_update: MarketDataUpdateResult | None = None
    html_path: Path | None = None


def _fmt_price(val: float | None) -> str:
    return f"{val:,.1f}" if val is not None else "-"


def _fmt_pct(val: float | None, *, signed: bool = True) -> str:
    if val is None:
        return "-"
    return f"{val * 100:+.2f}%" if signed else f"{val * 100:.1f}%"


def _fmt_precision(precision: float | None, support: int, support_note: str) -> str:
    if precision is None:
        return "校正データなし"
    note = f" {support_note}" if support_note else ""
    return f"{precision * 100:.1f}% ({support}){note}"


def format_daily_summary(output: DailyCheckJobOutput) -> str:
    """DailyCheckJobOutput から trading_assistant 形式のコンソール用サマリを生成する。"""
    result = output.check_result
    date_str = result.run_at[:10] if len(result.run_at) >= 10 else result.run_at
    lines: list[str] = [
        f"# ポジション分析一括チェックレポート ({date_str})",
        f"実行日時: {result.run_at}",
        (
            f"総銘柄数: {result.total_positions} "
            f"(正常取得: {result.success_count}, 要注意: {result.alert_count}, エラー: {result.error_count})"
        ),
        "",
        "## 要注意銘柄 (アラート発生)",
    ]

    attention_items = [item for item in result.items if item.is_alert or item.status == "error"]
    if attention_items:
        lines.extend(
            [
                "| コード | 名称 | 取得単価 | 保有日数 | 最新終値 | 損益率 | 予測 | 確信度 | 過去精度 | フラグ / 推奨アクション |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for item in attention_items:
            if item.status == "success":
                days_str = f"{item.holding_days}日" if item.holding_days is not None else "-"
                prec_str = _fmt_precision(item.precision, item.support, item.support_note)
                action_str = f" / 推奨: {item.recommended_rule_action}" if item.recommended_rule_action else ""
                lines.append(
                    f"| {item.code} | {item.name} | {_fmt_price(item.entry_price)} | {days_str} "
                    f"| {_fmt_price(item.latest_close)} | {_fmt_pct(item.unrealized_return)} "
                    f"| {item.predicted_label or '-'} | {_fmt_pct(item.confidence, signed=False)} "
                    f"| {prec_str} | {item.flag_summary}{action_str} |"
                )
            else:
                lines.append(
                    f"| {item.code} | {item.name} | {_fmt_price(item.entry_price)} "
                    f"| - | - | - | - | - | - | {item.flag_summary} (エラー: {item.error}) |"
                )
    else:
        lines.append("現在、アラートが発生している銘柄はありません。")

    lines.extend(
        [
            "",
            "## 保有ポジション一覧",
            "| コード | 名称 | 取得単価 | 口数 | 買付日 | 保有日数 | 最新終値 | 損益率 | 予測 | 確信度 | 過去精度 (母数) | フラグ | 最新データ日 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )

    for item in result.items:
        entry_date = item.entry_date or "-"
        if item.status == "success":
            days_str = f"{item.holding_days}日" if item.holding_days is not None else "-"
            prec_str = _fmt_precision(item.precision, item.support, item.support_note)
            lines.append(
                f"| {item.code} | {item.name} | {_fmt_price(item.entry_price)} | {item.count} "
                f"| {entry_date} | {days_str} | {_fmt_price(item.latest_close)} "
                f"| {_fmt_pct(item.unrealized_return)} | {item.predicted_label or '-'} "
                f"| {_fmt_pct(item.confidence, signed=False)} | {prec_str} "
                f"| {item.flag_summary} | {item.date or '-'} |"
            )
        else:
            lines.append(
                f"| {item.code} | {item.name} | {_fmt_price(item.entry_price)} | {item.count} "
                f"| {entry_date} | - | - | - | - | - | - | {item.flag_summary} | - |"
            )

    lines.extend(
        [
            "",
            f"履歴保存: {output.history_path}",
            f"HTMLレポート: {output.html_path}" if output.html_path else "HTMLレポート: -",
            f"Discord通知: {'送信済み' if output.discord_sent else 'スキップ/未送信'}",
        ]
    )
    return "\n".join(lines)


def run_daily_check(
    settings: Settings | None = None,
    *,
    skip_market_update: bool = False,
    skip_discord: bool = False,
) -> DailyCheckJobOutput:
    """ポジション読込 → 株価更新 → 分析 → 履歴保存 → Discord通知 を実行する。"""
    cfg = settings or get_settings()

    repo = PositionRepository(cfg.positions_csv_path)
    positions = repo.load_all()
    log.info("Loaded %d positions from %s", len(positions), cfg.positions_csv_path)

    market_update: MarketDataUpdateResult | None = None
    market_errors: dict[str, str] = {}

    if not skip_market_update:
        codes = [p.code for p in positions]
        log.info("Updating market data for %d tickers into %s", len(codes), cfg.raw_data_dir)
        market_update = update_market_data(codes, cfg.raw_data_dir)
        market_errors = market_update.failed_errors
        log.info(
            "Market data updated: success=%d, failed=%d",
            market_update.success_count,
            market_update.failed_count,
        )

    check_result = analyze_positions(
        positions=positions,
        model_dir=cfg.model_dir,
        reliability_path=cfg.reliability_path,
        ml_config_path=cfg.ml_config_path,
        raw_data_dir=cfg.raw_data_dir,
    )

    history_path = HistoryStore(cfg.history_dir).save(check_result)
    log.info("Saved daily check history to %s", history_path)

    html_path = write_html_report(check_result, cfg.history_dir / "report.html")
    log.info("Saved HTML report to %s", html_path)

    discord_sent = False
    if not skip_discord:
        discord_sent = send_discord_notification(
            webhook_url=cfg.discord_webhook_url,
            result=check_result,
            notify_on_no_alert=cfg.discord_notify_on_no_alert,
            market_errors=market_errors,
        )

    return DailyCheckJobOutput(
        check_result=check_result,
        history_path=history_path,
        discord_sent=discord_sent,
        market_update=market_update,
        html_path=html_path,
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run daily position check job once.")
    parser.add_argument(
        "--skip-market-update",
        action="store_true",
        help="Skip yfinance download and use existing CSVs.",
    )
    parser.add_argument(
        "--skip-discord",
        action="store_true",
        help="Skip sending Discord notification.",
    )
    args = parser.parse_args()

    output = run_daily_check(
        skip_market_update=args.skip_market_update,
        skip_discord=args.skip_discord,
    )
    r = output.check_result
    log.info(
        "Done: total=%d, success=%d, alert=%d, error=%d, discord_sent=%s, history=%s",
        r.total_positions,
        r.success_count,
        r.alert_count,
        r.error_count,
        output.discord_sent,
        output.history_path,
    )
    print()
    print(format_daily_summary(output))


if __name__ == "__main__":
    main()
