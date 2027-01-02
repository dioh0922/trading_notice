# MODEL.md — 学習済みモデル仕様一覧 (`models/`)

`trading_notice` で利用する学習済みモデル（`task1` 〜 `task3`）の仕様まとめです。  
各モデルファイル（`fold0.joblib` 〜 `fold4.joblib`, `metadata.json`）は `.gitignore` 対象として `models/` 配下に配置されます。

---

## 1. モデル一覧

| タスク | 配置ディレクトリ | 利用箇所 | 問題種別 | 出力 / クラスラベル | 設定 / バリア条件 | 学習日時 (UTC) |
|---|---|---|---|---|---|---|
| **task1** | `models/task1/` | エントリー分析 (Phase 3) | 3値分類 (`LGBMClassifier`) | `["down", "range", "up"]` | 20営業日後の騰落 (`+3%` / `-3%`) | `2026-08-15` |
| **task2** | `models/task2/` | 日次ポジションチェック (Phase 1) | 3値分類 | `["lower", "timeout", "upper"]` | 利確 `+10%` / 損切り `-5%` / 最大 `60日` | `2026-12-26` |
| **task3_hit** | `models/task3_hit/` | エントリー分析 (Phase 3) | 2値分類 | `["timeout", "upper"]` | 最大 `60日` 以内の利確到達有無 | `2026-08-15` |
| **task3_days** | `models/task3_days/` | エントリー分析 (Phase 3) | 回帰 (`label_classes: null`) | 到達予想日数（数値） | 最大 `60日` 以内の到達日数 | `2026-08-15` |

> 全モデル共通で **5-fold アンサンブル**（`fold0.joblib` 〜 `fold4.joblib` の予測確率または予測値の平均）で推論を行います。

---

## 2. 各タスクの詳細

### 2.1 `task1`（中期トレンド予測）
- **目的**: 今後 20 営業日（`horizon_days: 20`）で株価が上昇（`+3%` 以上）・レンジ・下落（`-3%` 以下）のいずれになるかを予測。
- **ラベル**: `down`, `range`, `up`
- **利用サービス**: `app/services/entry_analyzer.py`
  - `task1` が `up` または `down` かつ確信度 `>= 0.70` の場合、エントリー分析の通知対象シグナル（`alert_signals`）として抽出されます。
- **サンプル重み (`has_weights`)**: `false`

### 2.2 `task2`（トリプルバリア到達予測）
- **目的**: 保有ポジションに対し、今後 60 営業日以内に `+10%` 利確ライン（`upper`）と `-5%` 損切りライン（`lower`）のどちらに先に到達するか、あるいは期限切れ（`timeout`）になるかを予測。
- **ラベル**: `lower`, `timeout`, `upper`
- **利用サービス**: `app/services/analyzer.py`
  - 取引ルール判定（`app/ml/rules.py`）と統合し、確信度 `>= 0.65` での警戒/利確検討アラートや、損益との矛盾チェックに使用。
  - `config/reliability_table.json` と照合して過去実績精度（Precision）と検証母数（Support）を付与します。
- **サンプル重み (`has_weights`)**: `true`

### 2.3 `task3_hit`（利確到達有無予測）
- **目的**: 今後 60 営業日以内に利確ラインへ到達（`upper`）するか期限切れ（`timeout`）になるかを 2 値分類で予測。
- **ラベル**: `timeout`, `upper`
- **利用サービス**: `app/services/entry_analyzer.py`（エントリー分析時の参考情報として推論・Discord 表示）
- **サンプル重み (`has_weights`)**: `true`

### 2.4 `task3_days`（到達日数予測）
- **目的**: 利確ラインに到達するまでの予想日数を回帰モデルで予測。
- **出力**: 連続値（日数）。`metadata.json` の `label_classes` は `null`。
- **利用サービス**: `app/services/entry_analyzer.py`（`PredictionResult.value` に予測日数を格納し、Discord 表示では `約 XX.X日` として表示）
- **サンプル重み (`has_weights`)**: `true`

---

## 3. 特徴量仕様の違いと推論時の補完

学習時期の違いにより、`task2` と `task1` / `task3_*` で要求する特徴量セット（`feature_columns`）が異なります。

### 3.1 `task2`（26特徴量・2026-12-26 学習）
スケール不変なテクニカル指標と市場横断特徴量のみで構成されています。
- **単一銘柄テクニカル**: `return_{5,20,60}d`, `ma_dev_{5,20,60}`, `volatility_{5,20,60}d`, `rsi_14`, `natr_14`, `volume_ratio_20d`, `range_position_60d`, `bb_pct_b_20`, `macd_norm`, `macd_signal_diff`, `body_ratio`, `upper_shadow_ratio`, `lower_shadow_ratio`, `gap_ratio`, `ma_cross_5_20`
- **クロスセクショナル**: `return_rank_pct`, `volume_rank_pct`, `market_avg_return_20d`, `market_relative_return`, `market_up_ratio`
- **推論時の扱い**: `app/ml/predict.py` の `get_latest_features` では単一銘柄推論のため、クロスセクショナル特徴量は中立値で補完されます。

### 3.2 `task1` / `task3_hit` / `task3_days`（22特徴量・2026-08-15 学習）
生価格列や旧クロス特徴量を含む構成です。
- **価格・出来高**: `open`, `high`, `low`, `close`, `volume`
- **テクニカル**: `atr_14`, `rsi_14`, `return_{5,20,60}d`, `ma_dev_{5,20,60}`, `volatility_{5,20,60}d`, `volume_ratio_20d`, `range_position_60d`
- **クロス・フラグ**: `return_rank_pct`, `volume_rank_pct`, `sector_relative_return`, `is_flagged`
- **推論時の扱い**: `app/ml/features_cross.py` で `return_rank_pct` / `volume_rank_pct` を計算し（母集団不足時は `0.5`）、`sector_relative_return` / `is_flagged` 等の未生成列は `app/services/entry_analyzer.py` の `_ensure_feature_columns` で `0.0` 補完されます。

### 3.3 欠損特徴量のデフォルト補完ルール
モデルが要求する列が推論時の DataFrame に存在しない場合、以下のルールで補完されます。
- 列名に `rank` / `pct` を含む、または `market_up_ratio`: **`0.5`**（中立値）
- 上記以外（`sector_relative_return`, `is_flagged`, `market_avg_return_20d` 等）: **`0.0`**
