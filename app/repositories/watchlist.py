from __future__ import annotations

import csv
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import ClassVar
from zoneinfo import ZoneInfo

from pydantic import BaseModel, field_validator


class WatchlistRecord(BaseModel):
    """watchlist.csv の1行を表すウォッチリストデータモデル。"""

    code: str
    watch_name: str | None = None
    added_at: str | None = None

    @field_validator("code")
    @classmethod
    def validate_code(cls, v: str) -> str:
        cleaned = str(v).strip()
        if not cleaned:
            raise ValueError("銘柄コード (code) は空にできません。")
        return cleaned


class WatchlistRepository:
    """watchlist.csv を読み書きするリポジトリ。"""

    FIELDNAMES: ClassVar[list[str]] = ["code", "watch_name", "added_at"]

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path

    def load_all(self) -> list[WatchlistRecord]:
        if not self.csv_path.exists():
            return []

        records: list[WatchlistRecord] = []
        with open(self.csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return records

            for row in reader:
                code = (row.get("code") or "").strip()
                if not code:
                    continue
                records.append(
                    WatchlistRecord(
                        code=code,
                        watch_name=row.get("watch_name") or None,
                        added_at=row.get("added_at") or None,
                    )
                )
        return records

    def save_all(self, records: list[WatchlistRecord]) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self.csv_path.parent),
            prefix=".watchlist_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writeheader()
                for rec in records:
                    writer.writerow(
                        {
                            "code": rec.code,
                            "watch_name": rec.watch_name or "",
                            "added_at": rec.added_at or "",
                        }
                    )
            os.replace(tmp_path, self.csv_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def add(self, code: str, name: str | None = None) -> WatchlistRecord:
        """銘柄を追加する。既に存在する場合は既存レコードを返す。"""
        cleaned_code = str(code).strip()
        if not cleaned_code:
            raise ValueError("銘柄コード (code) は空にできません。")

        records = self.load_all()
        codes = [r.code for r in records]
        if cleaned_code in codes:
            return records[codes.index(cleaned_code)]

        rec = WatchlistRecord(
            code=cleaned_code,
            watch_name=name,
            added_at=datetime.now(ZoneInfo("Asia/Tokyo")).date().isoformat(),
        )
        records.append(rec)
        self.save_all(records)
        return rec

    def remove(self, code: str) -> bool:
        """指定銘柄を削除する。削除した場合は True を返す。"""
        cleaned_code = str(code).strip()
        records = self.load_all()
        original_len = len(records)
        records = [r for r in records if r.code != cleaned_code]
        if len(records) == original_len:
            return False
        self.save_all(records)
        return True
