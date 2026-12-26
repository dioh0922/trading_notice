from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.repositories.position_csv import PositionRecord, PositionRepository


def test_load_and_save_positions(tmp_path: Path) -> None:
    csv_path = tmp_path / "positions.csv"
    repo = PositionRepository(csv_path)

    records = [
        PositionRecord(code="2331", entry_price=1475.0, count=4, entry_date="2026-12-17"),
        PositionRecord(code="9983", entry_price=77200.0, count=1, entry_date=None),
    ]
    repo.save_all(records)

    loaded = repo.load_all()
    assert len(loaded) == 2
    assert loaded[0].code == "2331"
    assert loaded[0].entry_price == 1475.0
    assert loaded[0].count == 4
    assert loaded[0].entry_date == "2026-12-17"
    assert loaded[1].code == "9983"
    assert loaded[1].count == 1
    assert loaded[1].entry_date is None


def test_load_legacy_csv_without_count(tmp_path: Path) -> None:
    csv_path = tmp_path / "legacy.csv"
    csv_path.write_text("code,entry_price,entry_date\n2331,1475.0,2026-12-17\n", encoding="utf-8")
    loaded = PositionRepository(csv_path).load_all()
    assert len(loaded) == 1
    assert loaded[0].count == 1


def test_position_record_validation() -> None:
    with pytest.raises(ValidationError):
        PositionRecord(code="  ", entry_price=1000.0)

    with pytest.raises(ValidationError):
        PositionRecord(code="2331", entry_price=0)

    with pytest.raises(ValidationError):
        PositionRecord(code="2331", entry_price=1000.0, count=0)

    with pytest.raises(ValidationError):
        PositionRecord(code="2331", entry_price=1000.0, entry_date="2026/99/99")

    rec = PositionRecord(code=" 2331 ", entry_price=1000.0, entry_date="-")
    assert rec.code == "2331"
    assert rec.count == 1
    assert rec.entry_date is None


def test_load_missing_required_column(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("code,price\n2331,1000\n", encoding="utf-8")
    repo = PositionRepository(csv_path)

    with pytest.raises(ValueError, match="entry_price"):
        repo.load_all()
