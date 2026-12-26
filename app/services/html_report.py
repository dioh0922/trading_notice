from __future__ import annotations

import argparse
import html
import logging
from pathlib import Path

from app.services.analyzer import DailyCheckResult, PositionCheckItem
from config.settings import get_settings

log = logging.getLogger(__name__)


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val * 100:+.2f}%"


def _fmt_price(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val:,.1f}"


def _alert_badge(level: str) -> str:
    cls_map = {
        "STOP_LOSS": "badge-danger",
        "TAKE_PROFIT": "badge-success",
        "TIME_RULE": "badge-warn",
        "NONE": "badge-neutral",
    }
    cls = cls_map.get(level, "badge-neutral")
    return f'<span class="badge {cls}">{html.escape(level)}</span>'


def _pred_badge(label: str | None) -> str:
    if not label:
        return "-"
    cls_map = {
        "upper": "badge-success",
        "lower": "badge-danger",
        "timeout": "badge-neutral",
    }
    cls = cls_map.get(label, "badge-neutral")
    return f'<span class="badge {cls}">{html.escape(label)}</span>'


def _render_alert_cards(items: list[PositionCheckItem]) -> str:
    if not items:
        return '<p class="empty">現在アラートが発生している銘柄はありません。</p>'
    cards: list[str] = []
    for item in items:
        ret_cls = "good" if (item.unrealized_return or 0.0) >= 0 else "bad"
        flags_html = "".join(
            f'<div class="flag-item">{html.escape(f)}</div>' for f in item.flags
        )
        conf_str = f"{item.confidence * 100:.1f}%" if item.confidence is not None else "-"
        cards.append(
            f'<div class="alert-card level-{html.escape(item.alert_level.lower())}">'
            f'  <div class="alert-head">'
            f'    <div><strong>{html.escape(item.code)}</strong> ({html.escape(item.name)}) {_alert_badge(item.alert_level)}</div>'
            f'    <div class="{ret_cls}">{_fmt_pct(item.unrealized_return)} ({_fmt_price(item.latest_close)}円)</div>'
            f'  </div>'
            f'  <div class="alert-meta">取得: {_fmt_price(item.entry_price)}円 × {item.count} / 保有: {item.holding_days or "-"}日 / 予測: {_pred_badge(item.predicted_label)} ({conf_str})</div>'
            f'  <div class="alert-flags">{flags_html}</div>'
            f'  <div class="alert-action"><strong>推奨:</strong> {html.escape(item.recommended_rule_action)}</div>'
            f'</div>'
        )
    return "\n".join(cards)


def build_daily_html(result: DailyCheckResult) -> str:
    """DailyCheckResult から自己完結型の HTML レポート文字列を生成する。"""
    profit_count = sum(
        1 for it in result.items if it.status == "success" and (it.unrealized_return or 0.0) >= 0
    )
    loss_count = sum(
        1 for it in result.items if it.status == "success" and (it.unrealized_return or 0.0) < 0
    )

    rows_html: list[str] = []
    for item in result.items:
        ret_cls = "good" if (item.unrealized_return or 0.0) >= 0 else "bad"
        conf_str = f"{item.confidence * 100:.1f}%" if item.confidence is not None else "-"
        prec_str = (
            f"{item.precision * 100:.1f}% ({item.support})"
            if item.precision is not None
            else "-"
        )
        rows_html.append(
            f"<tr>"
            f"<td><strong>{html.escape(item.code)}</strong></td>"
            f"<td>{html.escape(item.name)}</td>"
            f"<td>{_fmt_price(item.entry_price)}</td>"
            f"<td>{item.count}</td>"
            f"<td>{html.escape(item.entry_date or '-')}</td>"
            f"<td>{item.holding_days if item.holding_days is not None else '-'}日</td>"
            f"<td>{_fmt_price(item.latest_close)}</td>"
            f'<td class="{ret_cls}">{_fmt_pct(item.unrealized_return)}</td>'
            f"<td>{_pred_badge(item.predicted_label)}</td>"
            f"<td>{conf_str}</td>"
            f"<td>{prec_str}</td>"
            f"<td>{html.escape(item.flag_summary)}</td>"
            f"<td>{html.escape(item.date or '-')}</td>"
            f"</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>trading_notice 日次チェックレポート</title>
  <style>
    :root {{
      --bg: #f6f8fa;
      --card: #ffffff;
      --border: #d0d7de;
      --text: #1f2328;
      --muted: #656d76;
      --good: #1a7f37;
      --bad: #cf222e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Hiragino Kaku Gothic ProN", Meiryo, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    header {{
      background: #24292f;
      color: #fff;
      padding: 18px 28px;
    }}
    header h1 {{ margin: 0 0 4px; font-size: 20px; }}
    header .sub {{ font-size: 13px; color: #afb8c1; }}
    .container {{ max-width: 1360px; margin: 0 auto; padding: 20px 24px 48px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 16px;
    }}
    .kpi .label {{ font-size: 12px; color: var(--muted); }}
    .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 2px; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 16px 18px;
      margin-bottom: 18px;
      overflow-x: auto;
    }}
    .card h2 {{ margin: 0 0 12px; font-size: 16px; }}
    .alert-card {{
      border: 1px solid var(--border);
      border-left-width: 4px;
      border-radius: 6px;
      padding: 12px 14px;
      margin-bottom: 10px;
      background: #fafbfc;
    }}
    .alert-card.level-stop_loss {{ border-left-color: #cf222e; background: #fff5f5; }}
    .alert-card.level-take_profit {{ border-left-color: #1a7f37; background: #f3fbf5; }}
    .alert-card.level-time_rule {{ border-left-color: #d4a72c; background: #fffdf0; }}
    .alert-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 4px;
      font-size: 14px;
    }}
    .alert-meta {{ font-size: 12px; color: var(--muted); margin-bottom: 6px; }}
    .alert-flags {{ font-size: 13px; margin-bottom: 6px; }}
    .alert-action {{ font-size: 13px; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      border: 1px solid var(--border);
      padding: 7px 10px;
      text-align: left;
      white-space: nowrap;
    }}
    th {{ background: #f3f4f6; font-weight: 600; }}
    .good {{ color: var(--good); font-weight: 700; }}
    .bad {{ color: var(--bad); font-weight: 700; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
    }}
    .badge-success {{ background: #dafbe1; color: #1a7f37; }}
    .badge-danger {{ background: #ffebe9; color: #cf222e; }}
    .badge-warn {{ background: #fff8c5; color: #9a6700; }}
    .badge-neutral {{ background: #eaeef2; color: #24292f; }}
    .empty {{ color: var(--muted); font-size: 13px; }}
  </style>
</head>
<body>
  <header>
    <h1>trading_notice 日次ポジションチェックレポート</h1>
    <div class="sub">実行日時: {html.escape(result.run_at)}</div>
  </header>
  <div class="container">
    <div class="kpi-grid">
      <div class="kpi"><div class="label">総銘柄数</div><div class="val">{result.total_positions}</div></div>
      <div class="kpi"><div class="label">要注意（アラート）</div><div class="val">{result.alert_count}</div></div>
      <div class="kpi"><div class="label">含み益 / 含み損</div><div class="val"><span class="good">{profit_count}</span> / <span class="bad">{loss_count}</span></div></div>
      <div class="kpi"><div class="label">エラー件数</div><div class="val">{result.error_count}</div></div>
    </div>

    <div class="card">
      <h2>要注意銘柄（アラート発生）</h2>
      {_render_alert_cards(result.alert_items)}
    </div>

    <div class="card">
      <h2>保有ポジション一覧</h2>
      <table>
        <thead>
          <tr>
            <th>コード</th>
            <th>名称</th>
            <th>取得単価</th>
            <th>数量</th>
            <th>買付日</th>
            <th>保有日数</th>
            <th>最新終値</th>
            <th>損益率</th>
            <th>予測</th>
            <th>確信度</th>
            <th>過去精度 (母数)</th>
            <th>フラグ</th>
            <th>最新データ日</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""


def write_html_report(result: DailyCheckResult, output_path: Path) -> Path:
    """DailyCheckResult を HTML ファイルとして書き出す。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_daily_html(result), encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HTML report from latest.json")
    parser.add_argument("--input", type=Path, default=None, help="Input JSON path (default: history/latest.json)")
    parser.add_argument("--output", type=Path, default=None, help="Output HTML path (default: history/report.html)")
    args = parser.parse_args()

    cfg = get_settings()
    in_path = args.input or (cfg.history_dir / "latest.json")
    out_path = args.output or (cfg.history_dir / "report.html")

    if not in_path.exists():
        raise FileNotFoundError(f"履歴JSONが見つかりません: {in_path}")

    result = DailyCheckResult.model_validate_json(in_path.read_text(encoding="utf-8"))
    write_html_report(result, out_path)
    print(f"Generated: {out_path}")


if __name__ == "__main__":
    main()
