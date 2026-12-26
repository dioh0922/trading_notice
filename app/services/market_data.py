from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yfinance as yf

log = logging.getLogger(__name__)


@dataclass
class MarketDataUpdateResult:
    """株価データ更新処理の結果。"""

    success_codes: list[str] = field(default_factory=list)
    failed_errors: dict[str, str] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)

    @property
    def success_count(self) -> int:
        return len(self.success_codes)

    @property
    def failed_count(self) -> int:
        return len(self.failed_errors)


def to_yf_ticker(code: str) -> str:
    """数字のみ、または末尾が 'A' で他が数字のコードを東証銘柄とみなし .T を付与する。"""
    cleaned = code.strip()
    is_jpx = cleaned.isdigit() or (
        len(cleaned) > 1 and cleaned[:-1].isdigit() and cleaned.upper().endswith("A")
    )
    return f"{cleaned}.T" if is_jpx else cleaned


def fetch_ticker_name(yf_ticker: str, fallback_code: str) -> str:
    """yfinance から銘柄名を取得する。取得できない場合はコードを返す。"""
    try:
        info = yf.Ticker(yf_ticker).info
        for key in ("shortName", "longName"):
            name = info.get(key)
            if name:
                return str(name).strip()
    except Exception as e:
        log.debug("Failed to fetch ticker name for %s: %s", yf_ticker, e)
    return fallback_code


def _download_with_fallback(yf_ticker: str):
    """10y で取得を試み、失敗または空の場合は 5y で再試行する。"""
    last_error = ""
    for period in ("10y", "5y"):
        try:
            df = yf.download(tickers=yf_ticker, period=period, interval="1d", progress=False)
            if df is not None and not df.empty:
                return df, ""
            last_error = f"データが取得できませんでした (period={period})。"
        except Exception as e:
            last_error = f"ダウンロード失敗 (period={period}): {e}"
    return None, last_error


def update_market_data(codes: list[str], output_dir: Path) -> MarketDataUpdateResult:
    """指定された銘柄コード一覧の最新日足CSVと names.json を更新する。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    names_path = output_dir / "names.json"
    error_log_path = output_dir / "error.log"

    names: dict[str, str] = {}
    if names_path.exists():
        with open(names_path, "r", encoding="utf-8") as f:
            names = json.load(f)

    result = MarketDataUpdateResult(names=names)
    unique_codes = list(dict.fromkeys(c.strip() for c in codes if c.strip()))

    for code in unique_codes:
        yf_ticker = to_yf_ticker(code)
        if code not in names:
            names[code] = fetch_ticker_name(yf_ticker, code)

        stock_data, error_msg = _download_with_fallback(yf_ticker)
        if stock_data is not None:
            stock_data.to_csv(output_dir / f"{code}.csv")
            result.success_codes.append(code)
        else:
            log.warning("Failed to download %s: %s", yf_ticker, error_msg)
            with open(error_log_path, "a", encoding="utf-8") as log_f:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                log_f.write(f"[{ts}] {yf_ticker}: {error_msg}\n")
            result.failed_errors[code] = error_msg

    with open(names_path, "w", encoding="utf-8") as f:
        json.dump(names, f, ensure_ascii=False, indent=2)

    return result
