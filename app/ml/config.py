from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class FeaturesConfig(BaseModel):
    windows: list[int] = Field(default_factory=lambda: [5, 20, 60])
    rsi_period: int = 14
    atr_period: int = 14
    use_cross_features: bool = True


class MLConfig(BaseModel):
    """推論・特徴量計算に必要な設定モデル。"""

    features: FeaturesConfig = Field(default_factory=FeaturesConfig)


def load_ml_config(config_path: Path) -> MLConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return MLConfig(**raw)
