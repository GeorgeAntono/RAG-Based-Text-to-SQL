from pathlib import Path

import pandas as pd

from utils.gold_errors_expanded import gold_err_idx_dev, gold_err_idx_test


GOLD_ERROR_IDS = {
    "DEV": frozenset(gold_err_idx_dev),
    "TEST": frozenset(gold_err_idx_test),
}


def exclude_gold_errors(rows: pd.DataFrame, splits: str | pd.Series) -> pd.DataFrame:
    """Filter Spider rows by question ID within their split."""
    if "idx" not in rows.columns:
        return rows

    ids = pd.to_numeric(rows["idx"], errors="coerce")
    if isinstance(splits, str):
        return rows.loc[~ids.isin(GOLD_ERROR_IDS.get(splits, ()))].copy()

    excluded = pd.Series(False, index=rows.index)
    for split, gold_ids in GOLD_ERROR_IDS.items():
        excluded |= splits.eq(split).fillna(False) & ids.isin(gold_ids)

    return rows.loc[~excluded].copy()


def read_analysis_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Read an experiment or repair CSV, using its dataset and split directories."""
    rows = pd.read_csv(path, **kwargs)
    directories = [part.upper() for part in Path(path).parent.parts]
    for dataset, split in zip(directories, directories[1:]):
        if dataset == "SPIDER" and split in GOLD_ERROR_IDS:
            return exclude_gold_errors(rows, split)

    return rows
