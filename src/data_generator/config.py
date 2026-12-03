from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

CATEGORIES: tuple[str, ...] = (
    "Dairy & Eggs",
    "Fresh Produce",
    "Bakery",
    "Snacks & Beverages",
    "Staples",
    "Personal Care",
)

ZONE_ARCHETYPES: tuple[str, ...] = (
    "High-Density Residential",
    "Tech/Office Corridor",
    "Transit/Student Hub",
)

# Normalized diurnal multipliers across operating hours 06:00..21:00 (16 hrs)
_RAW_DIURNAL: dict[str, list[float]] = {
    "Dairy & Eggs": [
        1.65, 2.35, 2.50, 2.05, 1.45, 0.95, 0.72, 0.62,
        0.58, 0.62, 0.72, 0.85, 0.92, 0.85, 0.68, 0.50,
    ],
    "Fresh Produce": [
        1.20, 1.90, 2.25, 1.90, 1.40, 0.98, 0.78, 0.68,
        0.72, 0.85, 1.05, 1.25, 1.32, 1.15, 0.82, 0.55,
    ],
    "Bakery": [
        1.85, 2.45, 2.30, 1.75, 1.15, 0.78, 0.68, 0.68,
        0.85, 1.08, 1.28, 1.18, 0.92, 0.72, 0.52, 0.40,
    ],
    "Snacks & Beverages": [
        0.32, 0.38, 0.48, 0.62, 0.78, 0.95, 1.05, 1.05,
        1.15, 1.35, 1.58, 1.82, 2.15, 2.65, 2.85, 2.50,
    ],
    "Staples": [
        0.65, 0.85, 1.05, 1.15, 1.12, 1.02, 0.92, 0.88,
        0.95, 1.08, 1.25, 1.38, 1.45, 1.32, 1.08, 0.78,
    ],
    "Personal Care": [
        0.48, 0.65, 0.85, 0.95, 1.00, 1.05, 1.05, 1.05,
        1.10, 1.18, 1.25, 1.35, 1.42, 1.32, 1.08, 0.82,
    ],
}

DIURNAL_CURVES: dict[str, np.ndarray] = {
    cat: np.array(vals, dtype=np.float64) / float(np.mean(vals))
    for cat, vals in _RAW_DIURNAL.items()
}

# Day-of-week multipliers (Mon=0 .. Sun=6) by store archetype
ARCHETYPE_DOW_MULTIPLIERS: dict[str, np.ndarray] = {
    "High-Density Residential": np.array([0.92, 0.90, 0.92, 0.95, 1.05, 1.28, 1.32], dtype=np.float64),
    "Tech/Office Corridor": np.array([1.18, 1.22, 1.24, 1.18, 1.08, 0.58, 0.52], dtype=np.float64),
    "Transit/Student Hub": np.array([0.94, 0.92, 0.95, 0.98, 1.18, 1.28, 1.22], dtype=np.float64),
}

# Intra-category substitution propensity when primary SKU is OOS
CATEGORY_SUBSTITUTION_RATES: dict[str, float] = {
    "Dairy & Eggs": 0.42,
    "Fresh Produce": 0.36,
    "Bakery": 0.35,
    "Snacks & Beverages": 0.45,
    "Staples": 0.43,
    "Personal Care": 0.38,
}


@dataclass(frozen=True)
class SimulationConfig:
    mode: str
    seed: int
    start_ts: datetime
    num_days: int
    num_stores: int
    num_skus: int
    opening_hr: int
    closing_hr: int
    num_rain_days: int
    customer_pool_per_store: int

    @property
    def operating_hours_per_day(self) -> int:
        return self.closing_hr - self.opening_hr

    @property
    def total_operating_hours(self) -> int:
        return self.num_days * self.operating_hours_per_day


def get_simulation_config(mode: str = "full", seed: int = 42) -> SimulationConfig:
    normalized = mode.strip().lower()
    if normalized == "full":
        return SimulationConfig(
            mode="full",
            seed=seed,
            start_ts=datetime(2026, 1, 1, 6, 0, 0, tzinfo=UTC),
            num_days=180,
            num_stores=10,
            num_skus=150,
            opening_hr=6,
            closing_hr=22,
            num_rain_days=10,
            customer_pool_per_store=3000,
        )
    if normalized == "test":
        return SimulationConfig(
            mode="test",
            seed=seed,
            start_ts=datetime(2026, 1, 1, 6, 0, 0, tzinfo=UTC),
            num_days=14,
            num_stores=2,
            num_skus=20,
            opening_hr=6,
            closing_hr=22,
            num_rain_days=1,
            customer_pool_per_store=400,
        )
    raise ValueError(f"Unsupported simulation mode '{mode}'. Expected 'full' or 'test'.")
