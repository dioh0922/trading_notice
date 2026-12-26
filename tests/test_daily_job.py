from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from app.repositories.history_store import HistoryStore
from app.repositories.position_csv import PositionRecord, PositionRepository
from app.scheduler import next_weekday_run
from app.services.analyzer import DailyCheckResult, PositionCheckItem
from app.services.daily_job import run_daily_check
from app.services.market_data import MarketDataUpdateResult
from config.settings import Settings


def test_daily_job_orchestration_and_history(tmp_path: Path, monkeypatch) -> None:
    positions_csv = tmp_path / "positions.csv"
    history_dir = tmp_path / "history"
    raw_dir = tmp_path / "raw"

    PositionRepository(positions_csv).save_all(
        [PositionRecord(code="2331", entry_price=1475.0, count=4, entry_date="2026-12-17")]
    )

    settings = Settings(
        positions_csv_path=positions_csv,
        history_dir=history_dir,
        raw_data_dir=raw_dir,
        discord_webhook_url="https://discord.com/api/webhooks/mock",
    )

    monkeypatch.setattr(
        "app.services.daily_job.update_market_data",
        lambda codes, output_dir: MarketDataUpdateResult(success_codes=list(codes), names={"2331": "ALSOK"}),
    )

    fake_result = DailyCheckResult(
        run_at="2026-12-20T15:45:00",
        total_positions=1,
        success_count=1,
        alert_count=0,
        error_count=0,
        items=[
            PositionCheckItem(
                code="2331",
                name="ALSOK",
                entry_price=1475.0,
                count=4,
                entry_date="2026-12-17",
                latest_close=1480.0,
                unrealized_return=0.0034,
                predicted_label="timeout",
                confidence=0.60,
                status="success",
            )
        ],
    )
    monkeypatch.setattr("app.services.daily_job.analyze_positions", lambda **kwargs: fake_result)
    monkeypatch.setattr("app.services.daily_job.send_discord_notification", lambda **kwargs: True)

    output = run_daily_check(settings=settings)
    assert output.discord_sent is True
    assert output.history_path.exists()

    loaded = HistoryStore(history_dir).load_latest()
    assert loaded is not None
    assert loaded.total_positions == 1
    assert loaded.items[0].code == "2331"
    assert loaded.items[0].count == 4


def test_next_weekday_run() -> None:
    tz = ZoneInfo("Asia/Tokyo")
    friday_before = datetime(2026, 12, 18, 15, 0, tzinfo=tz)
    assert next_weekday_run(friday_before, 15, 45) == datetime(2026, 12, 18, 15, 45, tzinfo=tz)

    friday_after = datetime(2026, 12, 18, 16, 0, tzinfo=tz)
    assert next_weekday_run(friday_after, 15, 45) == datetime(2026, 12, 21, 15, 45, tzinfo=tz)
