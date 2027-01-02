# trading_notice

保有ポジションの日次チェック（ML予測＋取引ルール判定）と Discord Webhook 通知を行う自己完結型サービスです。

## Phase 1: セットアップと実行方法

### 1. 学習済みモデルの配置（別管理）
`models/` は `.gitignore` 対象です。ローカルの `models/task2/` に学習済みモデル（`fold0.joblib`〜`fold4.joblib`, `metadata.json`）を配置してください。

### 2. 環境変数設定
`.env.example` をコピーして `.env` を作成し、`DISCORD_WEBHOOK_URL` 等を設定してください。

```bash
cp .env.example .env
```

### 3. 日次チェックを1回実行（手動）

```bash
# 通常実行（yfinance 更新 + 分析 + 履歴保存 + Discord 通知）
python -m app.services.daily_job

# 既存の株価CSVを使い、Discord通知をスキップして動作確認
python -m app.services.daily_job --skip-market-update --skip-discord
```

### 4. スケジューラ起動（平日 15:45 JST 自動実行）

```bash
# スケジューラのみ起動
python -m app.scheduler

# 起動時に1回即時実行してからスケジュール待機
python -m app.scheduler --run-now
```

### 5. Docker で単体起動（スケジューラ常駐）

```bash
# ビルドしてバックグラウンド起動（平日 15:45 JST 自動実行）
docker compose up -d --build

# ログ確認
docker compose logs -f scheduler

# 手動で1回だけ即座にテスト実行（Discord通知スキップ例）
docker compose run --rm scheduler python -m app.services.daily_job --skip-discord

# 停止
docker compose down
```

### 6. テスト実行

```bash
python -m pytest -v
```

## Phase 3: エントリー分析（ウォッチリスト）

### ウォッチリストの用意

`data/watchlist.csv` に分析対象銘柄を登録します。

```csv
code,watch_name,added_at
2331,ALSOK,2026-12-30
6758,Sony,2026-12-30
```

### エントリー分析の実行

```bash
# 手動で1回実行（yfinance 更新 + 分析 + 個別JSON保存）
python -m app.services.daily_job --run-entry-analysis

# 既存CSVを使い、Discord通知をスキップして動作確認
python -m app.services.daily_job --run-entry-analysis --skip-market-update --skip-discord
```

### スケジューラで自動実行

`--run-entry-analysis` を付けると、平日 16:45 JST にもウォッチリスト分析が実行されます。
強いシグナル（`task1` の `up`/`down` かつ信頼度 >= 0.70）がある場合、
`DISCORD_ENTRY_ALERT=true` が設定されていれば Discord に通知されます。

```bash
python -m app.scheduler --run-entry-analysis
```

### 通知設定

`.env` で以下を設定します。

```bash
# エントリー分析の強いシグナルを Discord 通知する
DISCORD_ENTRY_ALERT=true
```
