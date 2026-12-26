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


if __name__ == "__main__":
    main()
