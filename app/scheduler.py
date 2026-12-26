from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from app.services.daily_job import run_daily_check
from config.settings import Settings, get_settings

log = logging.getLogger(__name__)


def next_weekday_run(now: datetime, hour: int, minute: int) -> datetime:
    """現在時刻から次の平日 (月〜金) の指定時刻を返す。"""
    candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= now:
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:  # 5=Sat, 6=Sun
        candidate += timedelta(days=1)
    return candidate


def run_scheduler(settings: Settings | None = None, *, run_now: bool = False) -> None:
    """平日の指定時刻に日次チェックを定期実行するループ。"""
    cfg = settings or get_settings()
    tz = ZoneInfo(cfg.schedule_timezone)

    if run_now:
        log.info("Running initial daily check (--run-now)...")
        run_daily_check(settings=cfg)

    log.info(
        "Starting scheduler: mon-fri %02d:%02d (%s)",
        cfg.schedule_hour,
        cfg.schedule_minute,
        cfg.schedule_timezone,
    )
    try:
        while True:
            now = datetime.now(tz)
            target = next_weekday_run(now, cfg.schedule_hour, cfg.schedule_minute)
            wait_seconds = max(0.0, (target - now).total_seconds())
            log.info("Next scheduled run at %s (in %.0f seconds)", target.isoformat(), wait_seconds)
            time.sleep(wait_seconds)
            try:
                run_daily_check(settings=cfg)
            except Exception:
                log.exception("Scheduled daily check failed.")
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
        help="Run the daily check immediately before starting the scheduler.",
    )
    args = parser.parse_args()
    run_scheduler(run_now=args.run_now)


if __name__ == "__main__":
    main()
