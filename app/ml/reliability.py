from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def load_reliability_table(path: Path) -> dict[str, Any]:
    if path.exists():
        log.info("Loading reliability table from %s", path)
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    log.warning("Reliability table not found at %s", path)
    return {}


def lookup_reliability(
    table: dict[str, Any],
    label: str,
    confidence: float,
) -> tuple[float | None, int]:
    """予測ラベルと確信度に対応する過去精度 (precision) と検証件数 (support) を引く。"""
    if label not in table:
        return None, 0

    label_data = table[label]
    applicable: list[tuple[float, dict[str, Any]]] = []
    for k, info in label_data.items():
        try:
            th = float(k)
            if th <= confidence and info.get("support", 0) > 0:
                applicable.append((th, info))
        except ValueError:
            continue

    if not applicable:
        return None, 0

    _, best_info = max(applicable, key=lambda x: x[0])
    return best_info.get("precision"), int(best_info.get("support", 0))
