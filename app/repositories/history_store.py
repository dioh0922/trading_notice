from __future__ import annotations

import os
import tempfile
from datetime import datetime
from pathlib import Path

from app.services.analyzer import DailyCheckResult


class HistoryStore:
    """日次チェック結果のJSON履歴を保存・取得するストア。"""

    def __init__(self, history_dir: Path) -> None:
        self.history_dir = history_dir

    def save(self, result: DailyCheckResult) -> Path:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_path = self.history_dir / f"daily_check_{ts}.json"
        latest_path = self.history_dir / "latest.json"

        payload = result.model_dump_json(indent=2)
        self._atomic_write(archive_path, payload)
        self._atomic_write(latest_path, payload)
        return archive_path

    def load_latest(self) -> DailyCheckResult | None:
        latest_path = self.history_dir / "latest.json"
        if not latest_path.exists():
            return None
        return DailyCheckResult.model_validate_json(latest_path.read_text(encoding="utf-8"))

    @staticmethod
    def _atomic_write(target_path: Path, content: str) -> None:
        fd, tmp_path = tempfile.mkstemp(
            dir=str(target_path.parent),
            prefix=f".{target_path.stem}_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(content)
            os.replace(tmp_path, target_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
