from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from app.services.daily_job import run_daily_check, run_entry_analysis_job
from config.settings import Settings, get_settings

log = logging.getLogger(__name__)


ENTRY_ANALYSIS_HOUR = 16
ENTRY_ANALYSIS_MINUTE = 45


def next_weekday_run(now: datetime, hour: int, minute: int) -> datetime:
    """現在時刻から次の平日 (月〜金) の指定時刻を返す。"""
    candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= now:
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:  # 5=Sat, 6=Sun
        candidate += timedelta(days=1)
    return candidate


def run_scheduler(
    settings: Settings | None = None,
    *,
    run_now: bool = False,
    run_entry_analysis: bool = False,
) -> None:
    """平日の指定時刻に日次チェックとエントリー分析を定期実行するループ。"""
    cfg = settings or get_settings()
    tz = ZoneInfo(cfg.schedule_timezone)

    if run_now:
        log.info("Running initial daily check (--run-now)...")
        run_daily_check(settings=cfg)
        if run_entry_analysis:
            log.info("Running initial entry analysis (--run-entry-analysis)...")
            run_entry_analysis_job(settings=cfg)

    log.info(
        "Starting scheduler: mon-fri daily %02d:%02d, entry %02d:%02d (%s)",
        cfg.schedule_hour,
        cfg.schedule_minute,
        ENTRY_ANALYSIS_HOUR,
        ENTRY_ANALYSIS_MINUTE,
        cfg.schedule_timezone,
    )
    try:
        while True:
            now = datetime.now(tz)
            daily_target = next_weekday_run(now, cfg.schedule_hour, cfg.schedule_minute)
            entry_target = next_weekday_run(now, ENTRY_ANALYSIS_HOUR, ENTRY_ANALYSIS_MINUTE)

            if daily_target <= entry_target:
                next_target = daily_target
                kind = "daily"
            else:
                next_target = entry_target
                kind = "entry"

            wait_seconds = max(0.0, (next_target - now).total_seconds())
            log.info(
                "Next scheduled run at %s (%s, in %.0f seconds)",
                next_target.isoformat(),
                kind,
                wait_seconds,
            )
            time.sleep(wait_seconds)

            try:
                if kind == "daily":
                    run_daily_check(settings=cfg)
                elif kind == "entry" and run_entry_analysis:
                    run_entry_analysis_job(settings=cfg)
            except Exception:
                log.exception("Scheduled %s job failed.", kind)
    except (KeyboardInterrupt, SystemExit):
        log.info("Scheduler stopped.")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run daily position check scheduler.")
    parser.add_argument(
        "--run-now",
        action="store_true",
        help="Run daily check immediately on startup before waiting for schedule.",
    )
    parser.add_argument(
        "--run-entry-analysis",
        action="store_true",
        help="Also schedule and run entry analysis at 16:45 JST on weekdays.",
    )
    args = parser.parse_args()
    run_scheduler(run_now=args.run_now, run_entry_analysis=args.run_entry_analysis)


if __name__ == "__main__":
    main()
