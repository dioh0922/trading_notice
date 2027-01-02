from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """アプリケーション設定。環境変数または .env から読み込む。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # パス設定 (すべて trading_notice 内で完結)
    project_root: Path = PROJECT_ROOT
    positions_csv_path: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "data" / "positions.csv"
    )
    raw_data_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "data" / "raw"
    )
    history_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "data" / "history"
    )
    models_root_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "models"
    )
    model_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "models" / "task2"
    )
    watchlist_csv_path: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "data" / "watchlist.csv"
    )
    entry_analysis_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "data" / "entry_analysis"
    )
    reliability_path: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "config" / "reliability_table.json"
    )
    ml_config_path: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "config" / "ml_config.yaml"
    )

    # Discord 通知設定
    discord_webhook_url: str = ""
    discord_notify_on_no_alert: bool = True
    discord_entry_alert: bool = False

    # スケジューラ設定 (JST)
    schedule_timezone: str = "Asia/Tokyo"
    schedule_hour: int = 15
    schedule_minute: int = 45


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
