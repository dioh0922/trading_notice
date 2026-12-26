from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from pipeline.config import load_config
from pipeline.dataset_split import build_dataset_split
from pipeline.evaluate import run_evaluation
from pipeline.features_cross import build_features_cross
from pipeline.features_single import build_features_single
from pipeline.ingest import ingest_all
from pipeline.labels import build_labels_task1, build_labels_task2, build_labels_task3
from pipeline.quality_check import run_quality_check
from pipeline.train import run_training

log = logging.getLogger("run_pipeline")


def run_pipeline(
  config_path: Path,
  sample_tickers: int | None = None,
  skip_existing: bool = False,
  force: bool = False,
  extract_ratio: float = 0.0,
  extract_seed: int = 42,
  extract_output: Path = Path("extract.txt"),
) -> None:
  config = load_config(config_path)

  raw_dir = Path(config.data.raw_dir)
  processed_dir = Path(config.data.processed_dir)
  features_dir = Path(config.data.features_dir)
  labels_dir = Path(config.data.labels_dir)

  prices_path = processed_dir / "prices.parquet"
  prices_clean_path = processed_dir / "prices_clean.parquet"
  flags_path = Path("reports") / "quality_check_flags.csv"
  features_single_path = features_dir / "features_single.parquet"
  features_cross_path = features_dir / "features_cross.parquet"
  labels_task1_path = labels_dir / "labels_task1.parquet"
  labels_task2_path = labels_dir / "labels_task2.parquet"
  labels_task3_path = labels_dir / "labels_task3.parquet"

  should_skip = skip_existing and not force

  # Phase 1: Ingest
  if should_skip and prices_path.exists():
    log.info("Phase 1 [ingest]: skip")
  else:
    _, extracted_tickers = ingest_all(
      raw_dir,
      prices_path,
      sample_tickers=sample_tickers,
      extract_ratio=extract_ratio,
      seed=extract_seed,
    )
    if extracted_tickers:
      extract_output.parent.mkdir(parents=True, exist_ok=True)
      extract_output.write_text("\n".join(extracted_tickers) + "\n", encoding="utf-8")

  # Phase 2: Quality Check
  if should_skip and prices_clean_path.exists():
    log.info("Phase 2 [quality_check]: skip")
  else:
    run_quality_check(prices_path, prices_clean_path, flags_path)

  # Phase 3a: Single Features
  if should_skip and features_single_path.exists():
    log.info("Phase 3a [features_single]: skip")
  else:
    build_features_single(
      prices_clean_path,
      features_single_path,
      windows=config.features.windows,
      rsi_period=config.features.rsi_period,
      atr_period=config.features.atr_period,
    )

  # Phase 3b: Cross Features
  active_features_path = features_single_path
  if config.features.use_cross_features:
    if should_skip and features_cross_path.exists():
      log.info("Phase 3b [features_cross]: skip")
    else:
      build_features_cross(features_single_path, prices_clean_path, features_cross_path)
    active_features_path = features_cross_path

  # Phase 4: Labels
  if not (should_skip and labels_task1_path.exists()):
    build_labels_task1(
      prices_clean_path,
      labels_task1_path,
      horizon_days=config.labels.task1.horizon_days,
      up_threshold=config.labels.task1.up_threshold,
      down_threshold=config.labels.task1.down_threshold,
    )
  if not (should_skip and labels_task2_path.exists()):
    build_labels_task2(
      prices_clean_path,
      labels_task2_path,
      upper=config.labels.task2.upper_barrier,
      lower=config.labels.task2.lower_barrier,
      max_days=config.labels.task2.time_barrier_days,
    )
  if not (should_skip and labels_task3_path.exists()):
    build_labels_task3(
      prices_clean_path,
      labels_task3_path,
      max_days=config.labels.task3.time_barrier_days,
    )

  # Phase 5: Dataset split
  datasets_dir = Path(config.data.datasets_dir)
  for t in ["task1", "task2", "task3"]:
    dataset_path = datasets_dir / f"{t}_dataset.parquet"
    if not (should_skip and dataset_path.exists()):
      build_dataset_split(
        features_path=active_features_path,
        labels_path=labels_dir / f"labels_{t}.parquet",
        output_path=dataset_path,
        config=config.split,
      )

  # Phase 6 & 7: Train & Evaluate
  train_tasks = ["task1", "task2", "task3_hit", "task3_days"]
  for t in train_tasks:
    if not (should_skip and (Path("models") / t / "metadata.json").exists()):
      run_training(config_path, t)
    if not (should_skip and (Path("reports") / f"{t}_evaluation.md").exists()):
      run_evaluation(config_path, t)

  log.info("Pipeline complete")


def main() -> None:
  parser = argparse.ArgumentParser(description="Run reconstructed stock-ml pipeline")
  parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
  parser.add_argument("--sample-tickers", type=int, default=None)
  parser.add_argument("--skip-existing", action="store_true", default=False)
  parser.add_argument("--force", action="store_true", default=False)
  parser.add_argument("--extract-ratio", type=float, default=0.0)
  parser.add_argument("--extract-seed", type=int, default=42)
  parser.add_argument("--extract-output", type=Path, default=Path("extract.txt"))
  args = parser.parse_args()

  logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
  )

  try:
    run_pipeline(
      config_path=args.config,
      sample_tickers=args.sample_tickers,
      skip_existing=args.skip_existing,
      force=args.force,
      extract_ratio=args.extract_ratio,
      extract_seed=args.extract_seed,
      extract_output=args.extract_output,
    )
  except Exception:
    log.exception("Pipeline failed")
    sys.exit(1)


if __name__ == "__main__":
  main()
