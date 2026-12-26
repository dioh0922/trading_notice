# replace（モデル再構築版）

既存の `trading_assistant/train/` と同一のディレクトリ構造を保ちつつ、現状の課題（ラベルリーク・生価格混入・学習/推論不整合・確率歪み）を解消した再構築版です。

## 主な変更点（`trading_assistant/train/` との差分）

1. **Task 1 のラベルリーク修正 (`src/pipeline/labels.py`)**
   - `pct_change(horizon_days)`（過去リターン）から `close.shift(-horizon_days) / close - 1`（未来リターン）へ修正し、重複サンプル重み付けも適用。
2. **特徴量ホワイトリスト管理とスケール不変化 (`src/pipeline/features_single.py`, `src/pipeline/train.py`)**
   - 生値（`open`, `high`, `low`, `close`, `volume`, `atr_14`）および `is_flagged` を特徴量から除外。
   - `natr_14`, `bb_pct_b_20`, `macd_norm`, `macd_signal_diff`, ローソク足比率, `ma_cross_5_20` 等を追加。
3. **異常データ行の学習・評価からの除外 (`src/pipeline/dataset_split.py`)**
   - `split.exclude_flagged: true` により `is_flagged == True` の行を除外。
4. **市場レジーム特徴量の追加と推論の整合性 (`src/pipeline/features_cross.py`, `src/pipeline/predict.py`)**
   - `market_avg_return_20d`, `market_up_ratio`, `market_relative_return` を追加。
   - `features.use_cross_features` でクロス特徴量の有無を切り替え可能。
5. **確率キャリブレーション配慮と期待値評価 (`config/config.yaml`, `src/pipeline/evaluate.py`)**
   - `model.lightgbm.class_weight: null` をデフォルトに設定。
   - Task 2 の評価レポートに確信度閾値別のシグナル数・Precision・期待リターンを追加。

## 既存結果との比較実行方法

`config/config.yaml` の `data.raw_dir` は既存の `../../trading_assistant/train/data/raw` を参照するように設定済みです。

```bash
cd trading_notice/replace

# 少数銘柄で動作確認（例: 20銘柄）
python run_pipeline.py --sample-tickers 20 --force

# 全銘柄で再構築パイプラインを実行
python run_pipeline.py --force

# 既存結果との比較確認
# 既存: ../../trading_assistant/train/reports/task1_evaluation.md, task2_evaluation.md
# 再構築: reports/task1_evaluation.md, task2_evaluation.md
```
