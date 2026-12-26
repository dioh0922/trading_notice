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

### 5. テスト実行

```bash
python -m pytest -v
```
