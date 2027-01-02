"""trading_notice 外部サーバ向けデプロイ資材を trading_notice/dist に生成するスクリプト。

サーバ上での学習を行わず、推論・日次チェック・Discord通知のみを実行するための
最小構成を出力する。
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIST_DIR = PROJECT_ROOT / "dist"

IGNORE_PATTERNS = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".ruff_cache",
    ".DS_Store",
)

POSITIONS_EXAMPLE_CONTENT = "code,entry_price,count,entry_date\n"
WATCHLIST_EXAMPLE_CONTENT = "code,watch_name,added_at\n"
MODEL_TASKS = ("task2", "task1", "task3_hit", "task3_days")


def build_dist(
    dist_dir: Path,
    *,
    include_models: bool = False,
    include_positions: bool = False,
    create_archive: bool = True,
) -> Path:
    """外部サーバ向けデプロイ資材一式を dist_dir に生成する。"""
    if dist_dir.exists():
        shutil.rmtree(dist_dir)
    dist_dir.mkdir(parents=True, exist_ok=True)

    # 1. アプリ本体・設定をコピー
    for dir_name in ("app", "config"):
        src = PROJECT_ROOT / dir_name
        if not src.exists():
            raise FileNotFoundError(f"必須ディレクトリが見つかりません: {src}")
        shutil.copytree(src, dist_dir / dir_name, ignore=IGNORE_PATTERNS)

    for file_name in ("pyproject.toml", ".env.example", "README.md", "Dockerfile", ".dockerignore", "docker-compose.yml"):
        src = PROJECT_ROOT / file_name
        if src.exists():
            shutil.copy2(src, dist_dir / file_name)

    # 2. モデル配置用ディレクトリ（オプションで実モデルを同梱）
    models_root = dist_dir / "models"
    (models_root / "task2").mkdir(parents=True, exist_ok=True)
    if include_models:
        copied_total = 0
        for task in MODEL_TASKS:
            model_src = PROJECT_ROOT / "models" / task
            if not model_src.exists():
                continue
            model_dest = models_root / task
            model_dest.mkdir(parents=True, exist_ok=True)
            for p in model_src.iterdir():
                if p.is_file() and (
                    p.name == "metadata.json"
                    or (p.name.startswith("fold") and p.suffix == ".joblib")
                ):
                    shutil.copy2(p, model_dest / p.name)
                    copied_total += 1
        if copied_total == 0:
            raise FileNotFoundError(f"コピー対象のモデルファイルが見つかりません: {PROJECT_ROOT / 'models'}")
    else:
        (models_root / "task2" / ".gitkeep").write_text("", encoding="utf-8")

    # 4. データ用ディレクトリ（raw, history, entry_analysis は空で作成）
    data_dest = dist_dir / "data"
    (data_dest / "raw").mkdir(parents=True, exist_ok=True)
    (data_dest / "history").mkdir(parents=True, exist_ok=True)
    (data_dest / "entry_analysis").mkdir(parents=True, exist_ok=True)
    (data_dest / "raw" / ".gitkeep").write_text("", encoding="utf-8")
    (data_dest / "history" / ".gitkeep").write_text("", encoding="utf-8")
    (data_dest / "entry_analysis" / ".gitkeep").write_text("", encoding="utf-8")
    (data_dest / "positions.csv.example").write_text(POSITIONS_EXAMPLE_CONTENT, encoding="utf-8")
    (data_dest / "watchlist.csv.example").write_text(WATCHLIST_EXAMPLE_CONTENT, encoding="utf-8")

    if include_positions:
        pos_src = PROJECT_ROOT / "data" / "positions.csv"
        if not pos_src.exists():
            raise FileNotFoundError(f"positions.csv が見つかりません: {pos_src}")
        shutil.copy2(pos_src, data_dest / "positions.csv")

    # 4.5. pip freeze の結果を保存
    freeze_res = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=True,
    )
    (dist_dir / "pip-freeze.txt").write_text(freeze_res.stdout, encoding="utf-8")

    # 5. 配布用 tar.gz アーカイブを作成
    if create_archive:
        archive_path = dist_dir / "trading_notice-deploy.tar.gz"
        with tarfile.open(archive_path, "w:gz") as tar:
            for item in sorted(dist_dir.iterdir()):
                if item == archive_path:
                    continue
                tar.add(item, arcname=f"trading_notice/{item.name}")

    return dist_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="trading_notice の外部サーバ向け資材を trading_notice/dist に生成します。"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DIST_DIR,
        help=f"出力先ディレクトリ (デフォルト: {DEFAULT_DIST_DIR})",
    )
    parser.add_argument(
        "--include-models",
        action="store_true",
        help="models/task2/ の fold*.joblib と metadata.json も資材に同梱する",
    )
    parser.add_argument(
        "--include-positions",
        action="store_true",
        help="data/positions.csv も資材に同梱する",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="trading_notice-deploy.tar.gz の作成をスキップする",
    )
    args = parser.parse_args()

    out = build_dist(
        args.output,
        include_models=args.include_models,
        include_positions=args.include_positions,
        create_archive=not args.no_archive,
    )
    print(f"Generated deployment artifacts in: {out}")


if __name__ == "__main__":
    main()
