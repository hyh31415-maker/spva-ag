from __future__ import annotations

from pathlib import Path

import pandas as pd


def _read_table(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def convert_split_metrics(path: str | Path) -> pd.DataFrame:
    return _read_table(path)


def convert_keyband_metrics(path: str | Path) -> pd.DataFrame:
    return _read_table(path)


def convert_slope_metrics(path: str | Path) -> pd.DataFrame:
    return _read_table(path)


def convert_map_qa_metrics(path: str | Path) -> pd.DataFrame:
    return _read_table(path)


def write_clean_metric_tables(tables: dict[str, pd.DataFrame], output_dir: str | Path) -> dict[str, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, frame in tables.items():
        path = root / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths[name] = path
    return paths


__all__ = [
    "convert_keyband_metrics",
    "convert_map_qa_metrics",
    "convert_slope_metrics",
    "convert_split_metrics",
    "write_clean_metric_tables",
]
