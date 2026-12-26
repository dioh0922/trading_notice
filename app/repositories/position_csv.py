from __future__ import annotations

import csv
import os
import tempfile
from datetime import date
from pathlib import Path

from pydantic import BaseModel, field_validator


class PositionRecord(BaseModel):
    """positions.csv の1行を表すポジションデータモデル。"""

    code: str
    entry_price: float
    count: int = 1
    entry_date: str | None = None

    @field_validator("code")
    @classmethod
    def validate_code(cls, v: str) -> str:
        cleaned = str(v).strip()
        if not cleaned:
            raise ValueError("銘柄コード (code) は空にできません。")
        return cleaned

    @field_validator("entry_price")
    @classmethod
    def validate_entry_price(cls, v: float) -> float:
        price = float(v)
        if price <= 0:
            raise ValueError(f"取得単価 (entry_price) は正の数である必要があります: {price}")
        return price

    @field_validator("count", mode="before")
    @classmethod
    def validate_count(cls, v: object) -> int:
        if v is None or str(v).strip() == "":
            return 1
        cnt = int(v)
        if cnt <= 0:
            raise ValueError(f"保有数 (count) は1以上である必要があります: {cnt}")
        return cnt

    @field_validator("entry_date", mode="before")
    @classmethod
    def validate_entry_date(cls, v: object) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        if not s or s == "-":
            return None
        date.fromisoformat(s)
        return s


class PositionRepository:
    """positions.csv を正として読み書きするリポジトリ。"""

    FIELDNAMES = ["code", "entry_price", "count", "entry_date"]

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path

    def load_all(self) -> list[PositionRecord]:
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Positions file not found: {self.csv_path}")

        records: list[PositionRecord] = []
        with open(self.csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return records
            for col in ("code", "entry_price"):
                if col not in reader.fieldnames:
                    raise ValueError(f"Required column '{col}' is missing in {self.csv_path}")

            for row in reader:
                code = (row.get("code") or "").strip()
                if not code:
                    continue
                records.append(
                    PositionRecord(
                        code=code,
                        entry_price=float(row["entry_price"]),
                        count=row.get("count", 1),
                        entry_date=row.get("entry_date"),
                    )
                )
        return records

    def save_all(self, records: list[PositionRecord]) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self.csv_path.parent),
            prefix=".positions_",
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
                            "entry_price": rec.entry_price,
                            "count": rec.count,
                            "entry_date": rec.entry_date or "",
                        }
                    )
            os.replace(tmp_path, self.csv_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
