from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from app.repositories.history_store import HistoryStore
from app.repositories.position_csv import PositionRecord, PositionRepository
from app.scheduler import next_weekday_run
from app.services.analyzer import DailyCheckResult, PositionCheckItem
from app.services.daily_job import format_daily_summary, main, run_daily_check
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


def test_format_daily_summary_includes_alerts_and_positions(tmp_path: Path) -> None:
    from app.services.daily_job import DailyCheckJobOutput

    result = DailyCheckResult(
        run_at="2026-12-26T15:45:00",
        total_positions=2,
        success_count=1,
        alert_count=1,
        error_count=1,
        items=[
            PositionCheckItem(
                code="2331",
                name="ALSOK",
                entry_price=1475.0,
                count=4,
                entry_date="2026-12-17",
                holding_days=5,
                latest_close=1390.0,
                date="2026-12-26",
                unrealized_return=-0.0576,
                predicted_label="lower",
                confidence=0.72,
                precision=0.68,
                support=25,
                flags=["🚨 損切りライン到達(-5%): 即時損切り対象"],
                alert_level="STOP_LOSS",
                recommended_rule_action="即時損切り",
                status="success",
            ),
            PositionCheckItem(
                code="9999",
                name="テスト銘柄",
                entry_price=1000.0,
                count=1,
                entry_date="2026-12-20",
                status="error",
                error="CSV not found",
            ),
        ],
    )
    output = DailyCheckJobOutput(
        check_result=result,
        history_path=tmp_path / "latest.json",
        discord_sent=False,
        html_path=tmp_path / "report.html",
    )

    summary = format_daily_summary(output)
    assert "# ポジション分析一括チェックレポート (2026-12-26)" in summary
    assert "総銘柄数: 2 (正常取得: 1, 要注意: 1, エラー: 1)" in summary
    assert "## 要注意銘柄 (アラート発生)" in summary
    assert "2331" in summary
    assert "ALSOK" in summary
    assert "即時損切り" in summary
    assert "CSV not found" in summary
    assert "## 保有ポジション一覧" in summary
    assert "Discord通知: スキップ/未送信" in summary


def test_daily_job_main_prints_summary(tmp_path: Path, monkeypatch, capsys) -> None:
    from app.services.daily_job import DailyCheckJobOutput

    fake_output = DailyCheckJobOutput(
        check_result=DailyCheckResult(
            run_at="2026-12-26T15:45:00",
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
                    holding_days=5,
                    latest_close=1480.0,
                    date="2026-12-26",
                    unrealized_return=0.0034,
                    predicted_label="timeout",
                    confidence=0.60,
                    status="success",
                )
            ],
        ),
        history_path=tmp_path / "latest.json",
        discord_sent=False,
        html_path=tmp_path / "report.html",
    )
    monkeypatch.setattr("app.services.daily_job.run_daily_check", lambda **kwargs: fake_output)
    monkeypatch.setattr("sys.argv", ["daily_job.py", "--skip-market-update", "--skip-discord"])

    main()
    captured = capsys.readouterr()
    assert "# ポジション分析一括チェックレポート (2026-12-26)" in captured.out
    assert "現在、アラートが発生している銘柄はありません。" in captured.out
    assert "| 2331 | ALSOK |" in captured.out


def test_run_entry_analysis_job_uses_models_root_dir(tmp_path: Path, monkeypatch) -> None:
    from app.services.daily_job import run_entry_analysis_job
    from app.services.entry_analyzer import EntryAnalysisResult

    models_root = tmp_path / "models"
    settings = Settings(
        models_root_dir=models_root,
        model_dir=models_root / "task2",
        watchlist_csv_path=tmp_path / "watchlist.csv",
        raw_data_dir=tmp_path / "raw",
        entry_analysis_dir=tmp_path / "entry_analysis",
    )

    captured: dict[str, Path] = {}

    def fake_analyze_watchlist(**kwargs) -> EntryAnalysisResult:
        captured["model_dir"] = kwargs["model_dir"]
        return EntryAnalysisResult(
            run_at="2026-12-30T16:45:00",
            total=0,
            success_count=0,
            error_count=0,
            signals=[],
        )

    monkeypatch.setattr("app.services.daily_job.analyze_watchlist", fake_analyze_watchlist)
    run_entry_analysis_job(settings=settings, skip_market_update=True, skip_discord=True)
    assert captured["model_dir"] == models_root


def test_scheduler_main_accepts_run_now_and_entry_analysis(monkeypatch) -> None:
    from app import scheduler

    called: dict[str, bool] = {}

    def fake_run_scheduler(*, run_now: bool = False, run_entry_analysis: bool = False) -> None:
        called["run_now"] = run_now
        called["run_entry_analysis"] = run_entry_analysis

    monkeypatch.setattr(scheduler, "run_scheduler", fake_run_scheduler)
    monkeypatch.setattr("sys.argv", ["scheduler.py", "--run-now", "--run-entry-analysis"])

    scheduler.main()
    assert called == {"run_now": True, "run_entry_analysis": True}
