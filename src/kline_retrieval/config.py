"""Project-wide defaults and environment-backed configuration."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping


def _positive_int(value: object, name: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{name} 必须大于 0")
    return parsed


def _non_negative_float(value: object, name: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise ValueError(f"{name} 不能小于 0")
    return parsed


def _positive_float(value: object, name: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise ValueError(f"{name} 必须大于 0")
    return parsed


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    """Stable defaults shared by data, chart, retrieval and API layers."""

    data_path: Path = Path("data/demo_market_data.csv")
    index_path: Path | None = None
    cnn_index_path: Path | None = None
    cnn_checkpoint_path: Path | None = None
    retrieval_cache_path: Path | None = None
    ann_index_path: Path | None = None
    cnn_ann_index_path: Path | None = None
    ann_candidate_k: int = 1_000
    cnn_ann_candidate_k: int = 200
    ann_nprobe: int = 64
    monthly_period: int = 20
    weekly_period: int = 5
    daily_window: int = 20
    future_chart_window: int = 20
    chart_width: int = 64
    chart_height: int = 64
    future_horizons: tuple[int, ...] = (1, 5, 10, 20)
    month_weight: float = 1.0
    week_weight: float = 1.0
    day_weight: float = 1.0
    similarity_temperature: float = 0.25
    default_top_k: int = 20
    active_symbols: tuple[str, ...] = ()
    price_basis: str = "active"
    stage17_config_path: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_path", Path(self.data_path))
        if self.stage17_config_path is not None:
            object.__setattr__(self, "stage17_config_path", Path(self.stage17_config_path))
        if self.index_path is not None:
            object.__setattr__(self, "index_path", Path(self.index_path))
        if self.cnn_index_path is not None:
            object.__setattr__(self, "cnn_index_path", Path(self.cnn_index_path))
        if self.cnn_checkpoint_path is not None:
            object.__setattr__(self, "cnn_checkpoint_path", Path(self.cnn_checkpoint_path))
        if self.retrieval_cache_path is not None:
            object.__setattr__(self, "retrieval_cache_path", Path(self.retrieval_cache_path))
        if self.ann_index_path is not None:
            object.__setattr__(self, "ann_index_path", Path(self.ann_index_path))
        if self.cnn_ann_index_path is not None:
            object.__setattr__(self, "cnn_ann_index_path", Path(self.cnn_ann_index_path))
        object.__setattr__(self, "active_symbols", tuple(self.active_symbols))
        if self.price_basis not in {"active", "raw", "reconstructed"}:
            raise ValueError("price_basis 必须是 active、raw 或 reconstructed")
        _positive_int(self.monthly_period, "monthly_period")
        _positive_int(self.weekly_period, "weekly_period")
        _positive_int(self.daily_window, "daily_window")
        _positive_int(self.future_chart_window, "future_chart_window")
        _positive_int(self.chart_width, "chart_width")
        _positive_int(self.chart_height, "chart_height")
        _positive_int(self.default_top_k, "default_top_k")
        _positive_int(self.ann_candidate_k, "ann_candidate_k")
        _positive_int(self.cnn_ann_candidate_k, "cnn_ann_candidate_k")
        _positive_int(self.ann_nprobe, "ann_nprobe")

        if not self.future_horizons or any(horizon <= 0 for horizon in self.future_horizons):
            raise ValueError("future_horizons 必须包含正整数")
        if tuple(sorted(set(self.future_horizons))) != self.future_horizons:
            raise ValueError("future_horizons 必须按升序排列且不能重复")

        _non_negative_float(self.month_weight, "month_weight")
        _non_negative_float(self.week_weight, "week_weight")
        _positive_float(self.similarity_temperature, "similarity_temperature")
        if self.day_weight != 1.0:
            raise ValueError("day_weight 在当前产品定义中必须固定为 1.0")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "ProjectConfig":
        """Build configuration from ``KLINE_*`` variables over project defaults."""

        env = os.environ if environ is None else environ
        defaults = cls()
        return cls(
            data_path=env.get("KLINE_DATA_PATH", str(defaults.data_path)),
            index_path=env.get("KLINE_INDEX_PATH") or defaults.index_path,
            cnn_index_path=env.get("KLINE_CNN_INDEX_PATH") or defaults.cnn_index_path,
            cnn_checkpoint_path=env.get("KLINE_CNN_CHECKPOINT_PATH") or defaults.cnn_checkpoint_path,
            retrieval_cache_path=env.get("KLINE_RETRIEVAL_CACHE_PATH") or defaults.retrieval_cache_path,
            ann_index_path=env.get("KLINE_ANN_INDEX_PATH") or defaults.ann_index_path,
            cnn_ann_index_path=env.get("KLINE_CNN_ANN_INDEX_PATH") or defaults.cnn_ann_index_path,
            ann_candidate_k=int(env.get("KLINE_ANN_CANDIDATE_K", defaults.ann_candidate_k)),
            cnn_ann_candidate_k=int(
                env.get("KLINE_CNN_ANN_CANDIDATE_K", defaults.cnn_ann_candidate_k)
            ),
            ann_nprobe=int(env.get("KLINE_ANN_NPROBE", defaults.ann_nprobe)),
            monthly_period=int(env.get("KLINE_MONTHLY_PERIOD", defaults.monthly_period)),
            weekly_period=int(env.get("KLINE_WEEKLY_PERIOD", defaults.weekly_period)),
            daily_window=int(env.get("KLINE_DAILY_WINDOW", defaults.daily_window)),
            future_chart_window=int(
                env.get("KLINE_FUTURE_CHART_WINDOW", defaults.future_chart_window)
            ),
            chart_width=int(env.get("KLINE_CHART_WIDTH", defaults.chart_width)),
            chart_height=int(env.get("KLINE_CHART_HEIGHT", defaults.chart_height)),
            future_horizons=tuple(
                int(item.strip())
                for item in env.get(
                    "KLINE_FUTURE_HORIZONS",
                    ",".join(str(item) for item in defaults.future_horizons),
                ).split(",")
                if item.strip()
            ),
            month_weight=float(env.get("KLINE_MONTH_WEIGHT", defaults.month_weight)),
            week_weight=float(env.get("KLINE_WEEK_WEIGHT", defaults.week_weight)),
            day_weight=float(env.get("KLINE_DAY_WEIGHT", defaults.day_weight)),
            similarity_temperature=float(
                env.get("KLINE_SIMILARITY_TEMPERATURE", defaults.similarity_temperature)
            ),
            default_top_k=int(env.get("KLINE_DEFAULT_TOP_K", defaults.default_top_k)),
            active_symbols=tuple(
                symbol.strip()
                for symbol in env.get("KLINE_ACTIVE_SYMBOLS", "").split(",")
                if symbol.strip()
            ),
            price_basis=env.get("KLINE_PRICE_BASIS", defaults.price_basis),
            stage17_config_path=env.get("KLINE_STAGE17_CONFIG_PATH") or None,
        )

    @property
    def chart_size(self) -> tuple[int, int]:
        return self.chart_width, self.chart_height

    def as_dict(self) -> dict[str, object]:
        values = asdict(self)
        values["data_path"] = str(self.data_path)
        values["stage17_config_path"] = str(self.stage17_config_path) if self.stage17_config_path else None
        values["index_path"] = str(self.index_path) if self.index_path else None
        values["cnn_index_path"] = str(self.cnn_index_path) if self.cnn_index_path else None
        values["cnn_checkpoint_path"] = (
            str(self.cnn_checkpoint_path) if self.cnn_checkpoint_path else None
        )
        values["retrieval_cache_path"] = (
            str(self.retrieval_cache_path) if self.retrieval_cache_path else None
        )
        values["ann_index_path"] = str(self.ann_index_path) if self.ann_index_path else None
        values["cnn_ann_index_path"] = (
            str(self.cnn_ann_index_path) if self.cnn_ann_index_path else None
        )
        return values


DEFAULT_CONFIG = ProjectConfig()
