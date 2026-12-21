"""Leakage-free splits for time-stamped data.

The rule everywhere: a model is trained only on events strictly before the evaluation window, and
every split function checks this before returning. Random splits of event logs leak the future
(a user's later taste predicts their earlier clicks), which inflates offline metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class LeakageError(AssertionError):
    pass


@dataclass(frozen=True)
class TimeSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    t_val: float
    t_test: float


def global_time_split(df: pd.DataFrame, time_col: str = "ts", val_frac: float = 0.1,
                      test_frac: float = 0.1) -> TimeSplit:
    """Split at two global time cut-offs chosen by event quantiles: train < t_val <= val < t_test <= test.

    Same cut-off for every user, so no event after t_val can inform the validation model and no
    event after t_test can inform the test model.
    """
    if not 0 < val_frac < 1 or not 0 < test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("fractions must be in (0, 1) and sum to < 1")
    t = df[time_col].to_numpy()
    t_val = float(np.quantile(t, 1 - val_frac - test_frac))
    t_test = float(np.quantile(t, 1 - test_frac))
    train = df[df[time_col] < t_val]
    val = df[(df[time_col] >= t_val) & (df[time_col] < t_test)]
    test = df[df[time_col] >= t_test]
    split = TimeSplit(train, val, test, t_val, t_test)
    check_no_leakage(split, time_col)
    return split


def check_no_leakage(split: TimeSplit, time_col: str = "ts") -> None:
    if len(split.train) and split.train[time_col].max() >= split.t_val:
        raise LeakageError("train contains events at or after the validation cut-off")
    if len(split.val) and (split.val[time_col].min() < split.t_val or split.val[time_col].max() >= split.t_test):
        raise LeakageError("validation events fall outside [t_val, t_test)")
    if len(split.test) and split.test[time_col].min() < split.t_test:
        raise LeakageError("test contains events before the test cut-off")


def history_before(df: pd.DataFrame, t: float, time_col: str = "ts") -> pd.DataFrame:
    """All events strictly before t: the only data a model scored at time t may see."""
    return df[df[time_col] < t]


def episode_split(seeds: list[int], train_frac: float = 0.7) -> tuple[list[int], list[int]]:
    """Disjoint train/test episode seeds for simulators (deterministic, sorted)."""
    s = sorted(set(seeds))
    k = int(round(train_frac * len(s)))
    train, test = s[:k], s[k:]
    if set(train) & set(test):
        raise LeakageError("episode seeds overlap")
    return train, test
