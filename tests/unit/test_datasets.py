from datetime import datetime, timedelta
from unittest import mock

import pandas as pd
import pytest
from pandas.tseries.frequencies import to_offset
import azalea.datasets as _datasets
from azalea.datasets import (
    Result,
    _get_load_intervals,
    _get_ts_dataset_tasks,
    _get_ts_dataset_tasks_v2,
    _load_ts_data,
    dp_batch_fn,
    linear_batch_fn,
)
from pytrade.graph import ExecutorType
from pytrade.utils.pandas import str_to_pandas, empty_df

spans_1 = str_to_pandas("""
               id  start_time  end_time  creation_time
                0           0         9             10
                1           7        19             20
      """, index_col="id")

spans_2 = str_to_pandas("""
               id  start_time  end_time  creation_time
                0           0         9             10
                1           7        19             20
                2           5        10             30
      """, index_col="id")


@pytest.mark.parametrize(
    ["spans", "load_time", "start_time", "end_time", "reload", "settling_period",
     "buffer_period", "expected"],
    [
        pytest.param(
            spans_1,
            20,
            0,
            19,
            False,
            None,
            None,
            empty_df(columns=["start", "end"]),
            id="no_reload_settling_period_or_buffer"
        ),
        pytest.param(
            spans_1,
            20,
            0,
            19,
            True,
            None,
            0,
            str_to_pandas("""
                start  end
                    0   19
            """),
            id="reload_with_zero_buffer"
        ),
        pytest.param(
            spans_1,
            20,
            0,
            19,
            True,
            None,
            None,
            str_to_pandas("""
                start  end
                    0   19
            """),
            id="reload_without_buffer"
        ),
        pytest.param(
            spans_1,
            20,
            0,
            19,
            True,
            None,
            1,
            str_to_pandas("""
                start  end
                    0    7
            """),
            id="reload_with_buffer"
        ),
        pytest.param(
            spans_1,
            20,
            0,
            19,
            False,
            3,
            None,
            str_to_pandas("""
                start  end
                   17   19
            """),
            id="settling_period_without_buffer"
        ),
        pytest.param(
            spans_1,
            20,
            0,
            19,
            False,
            3,
            1,
            empty_df(columns=["start", "end"]),
            id="settling_period_with_buffer"
        ),
        pytest.param(
            spans_1,
            22,
            0,
            21,
            False,
            3,
            None,
            str_to_pandas("""
                start  end
                   17   21
            """),
            id="new_data_with_settling_period"
        ),
        pytest.param(
            spans_1,
            22,
            0,
            21,
            False,
            3,
            3,
            str_to_pandas("""
                start  end
                   19   21
            """),
            id="new_data_with_settling_period_and_buffer"
        ),
        pytest.param(
            spans_2,
            31,
            0,
            19,
            True,
            3,
            2,
            str_to_pandas("""
                start  end
                    0    5
                   10   19
            """),
            id="reload_with_settling_period_and_buffer"
        ),
    ]
)
def test__get_load_intervals(spans, load_time, start_time, end_time, reload,
                             settling_period, buffer_period, expected):
    actual = _get_load_intervals(spans, load_time, start_time, end_time,
                                 reload=reload, settling_period=settling_period,
                                 buffer_period=buffer_period)
    return pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize(
    ["tasks", "batch_size", "expected"],
    [
        pytest.param(
            str_to_pandas("""
                key  start_time   end_time
                A    2020-01-01  2020-01-10
                B    2020-01-05  2020-01-15
                C    2020-02-01  2020-02-10
            """, parse_dates=["start_time", "end_time"]),
            1,
            [["A"], ["B"], ["C"]],
            id="batch_size_1_always_separate",
        ),
        pytest.param(
            str_to_pandas("""
                key  start_time   end_time
                A    2020-01-01  2020-01-05
                B    2020-02-01  2020-02-05
            """, parse_dates=["start_time", "end_time"]),
            2,
            [["A"], ["B"]],
            id="non_overlapping_separate_is_cheaper",
            # window(A)+window(B) = 4+4 = 8 days; window(A,B) = 35 days
        ),
        pytest.param(
            str_to_pandas("""
                key  start_time   end_time
                A    2020-01-01  2020-01-20
                B    2020-01-10  2020-01-30
            """, parse_dates=["start_time", "end_time"]),
            2,
            [["A", "B"]],
            id="overlapping_batch_is_cheaper",
            # window(A)+window(B) = 19+20 = 39 days; window(A,B) = 29 days
        ),
        pytest.param(
            str_to_pandas("""
                key  start_time   end_time
                A    2020-01-01  2020-01-10
                B    2020-01-05  2020-01-15
                C    2020-03-01  2020-03-10
            """, parse_dates=["start_time", "end_time"]),
            2,
            [["A", "B"], ["C"]],
            id="optimal_split_ab_together_c_separate",
            # {A,B}+{C} = 14+9 = 23 days; {A}+{B,C} = 9+64 = 73 days
        ),
        pytest.param(
            str_to_pandas("""
                key  start_time   end_time
                A    2020-01-01  2020-01-05
                A    2020-01-08  2020-01-15
                B    2020-01-03  2020-01-12
            """, parse_dates=["start_time", "end_time"]),
            2,
            [["A", "B"]],
            id="multiple_tasks_per_key_uses_min_start_max_end",
            # A aggregates to [Jan1, Jan15]; window(A,B) = 14 days < window(A)+window(B) = 14+9 = 23
        ),
        pytest.param(
            str_to_pandas("""
                key  start_time   end_time
                A    2020-01-01  2020-01-20
                B    2020-01-10  2020-01-30
            """, parse_dates=["start_time", "end_time"]),
            1,
            [["A"], ["B"]],
            id="batch_size_respected_even_when_batching_is_cheaper",
            # window(A,B) = 29 days < window(A)+window(B) = 19+20 = 39 days, but batch_size=1 forces split
        ),
    ]
)
def test_dp_batch_fn(tasks, batch_size, expected):
    assert dp_batch_fn(tasks, batch_size) == expected


@pytest.mark.parametrize(
    ["tasks", "batch_size", "tol", "expected"],
    [
        pytest.param(
            str_to_pandas("""
                key  start_time   end_time
                A    2020-01-01  2020-01-20
                B    2020-01-05  2020-01-10
            """, parse_dates=["start_time", "end_time"]),
            2, 0,
            [["A"], ["B"]],
            id="nested_key_still_separated_with_default_tol",
            # merged: |G|*width = 2*19 = 38; separate: 19 + 5 = 24
        ),
        pytest.param(
            str_to_pandas("""
                key  start_time   end_time
                A    2020-01-01  2020-01-20
                B    2020-01-05  2020-01-10
            """, parse_dates=["start_time", "end_time"]),
            2, 20,
            [["A", "B"]],
            id="large_enough_tol_forces_merge",
            # merged: 38 + 20 = 58; separate: 24 + 2*20 = 64
        ),
        pytest.param(
            str_to_pandas("""
                key  start_time   end_time
                A    2020-01-01  2020-01-20
                B    2020-01-05  2020-01-10
            """, parse_dates=["start_time", "end_time"]),
            1, 20,
            [["A"], ["B"]],
            id="batch_size_respected_even_when_merging_is_cheaper",
        ),
        pytest.param(
            str_to_pandas("""
                key  start_time   end_time
                A    2020-01-01  2020-01-03
                B    2020-01-07  2020-01-09
                C    2020-01-09  2020-01-11
            """, parse_dates=["start_time", "end_time"]),
            3, 15,
            [["A"], ["B", "C"]],
            id="B_prefers_merging_with_C_over_A",
            # {A}{B}{C}=51, {A,B}{C}=48, {A,C}{B}=52, {A}{B,C}=40, {A,B,C}=45
            # -- merging A,B alone would look cheap enough (12 < tol), but
            # B,C is an even cheaper merge (4 < tol), so B takes that deal
            # and A is left on its own. A doesn't then join {B,C} either:
            # once shared across all 3 members, that wider window costs
            # more than A saves (Delta_waste=20 > tol)
        ),
    ]
)
def test_linear_batch_fn(tasks, batch_size, tol, expected):
    assert linear_batch_fn(tasks, batch_size, tol) == expected


# ── Helpers for test_get_ts_dataset_tasks ─────────────────────────────────────

_T0 = datetime(2020, 1, 1)
_T2 = datetime(2022, 1, 1)
_T4 = datetime(2024, 1, 1)
_TD1D  = timedelta(days=1)
_TD3D  = timedelta(days=3)
_TD7D  = timedelta(days=7)
_TD10D = timedelta(days=10)


def _spans_df(*rows):
    """Build a spans DataFrame from (key, creation_time, start_time, end_time) tuples."""
    if not rows:
        return pd.DataFrame(
            columns=["key", "creation_time", "start_time", "end_time"])
    keys_, creations, starts, ends = zip(*rows)
    return pd.DataFrame({
        "key":           list(keys_),
        "creation_time": list(creations),
        "start_time":    list(starts),
        "end_time":      list(ends),
    })


def _tasks_df(*rows):
    """Build an expected tasks DataFrame from (key, start_time, end_time) tuples."""
    if not rows:
        return pd.DataFrame(columns=["key", "start_time", "end_time"])
    keys_, starts, ends = zip(*rows)
    return pd.DataFrame({
        "key":        list(keys_),
        "start_time": list(starts),
        "end_time":   list(ends),
    })


def _sort_tasks(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df[["key", "start_time", "end_time"]].reset_index(drop=True)
    return (df[["key", "start_time", "end_time"]]
            .sort_values(["key", "start_time", "end_time"])
            .reset_index(drop=True))


@pytest.mark.parametrize(
    ["spans", "keys", "load_time", "start_time", "end_time", "kwargs", "expected"],
    [
        # ── basic coverage cases ───────────────────────────────────────────────
        pytest.param(
            _spans_df(),
            ["k1"],
            _T4, _T0, _T4,
            {},
            _tasks_df(("k1", _T0, _T4)),
            id="no_spans_full_window",
            # No existing spans → one task covering the whole window.
        ),
        pytest.param(
            _spans_df(("k1", _T4, _T0 - _TD1D, _T4 + _TD1D)),
            ["k1"],
            _T4, _T0, _T4,
            {},
            _tasks_df(),
            id="all_covered",
            # Span covers entire window → nothing to load.
        ),
        pytest.param(
            _spans_df(("k1", _T4, _T0 - _TD1D, _T2)),
            ["k1"],
            _T4, _T0, _T4,
            {},
            _tasks_df(("k1", _T2, _T4)),
            id="trailing_gap",
            # Span ends at T2; trailing gap [T2, T4] must be loaded.
        ),
        # ── reload ────────────────────────────────────────────────────────────
        pytest.param(
            _spans_df(("k1", _T4, _T0, _T4)),
            ["k1"],
            _T4, _T0, _T4,
            {"reload": True},
            _tasks_df(("k1", _T0, _T4)),
            id="reload",
            # reload=True ignores existing coverage → full window task.
        ),
        pytest.param(
            _spans_df(("k1", _T4 - _TD1D, _T0, _T2)),
            ["k1"],
            _T4, _T0, _T4,
            {"reload": True, "buffer_period": _TD7D},
            _tasks_df(("k1", _T2, _T4)),
            # reload=True → full window [T0, T4].
            # Buffer: span [T0, T2] created 1 day ago (within 7-day window) →
            # suppress [T0, T2].  Remaining: [T2, T4].
            id="reload_with_buffer",
        ),
        # ── settling_period ───────────────────────────────────────────────────
        pytest.param(
            _spans_df(("k1", _T4 - timedelta(days=5), _T0, _T4)),
            ["k1"],
            _T4, _T0, _T4,
            {"settling_period": _TD3D},
            # Settled end = min((T4-5d) - 3d, T4) = T4-8d.
            # Gap [T4-8d, T4] must be reloaded.
            _tasks_df(("k1", _T4 - timedelta(days=8), _T4)),
            id="settling_period",
        ),
        pytest.param(
            _spans_df(("k1", _T4 - timedelta(days=5), _T0, _T4)),
            ["k1"],
            _T4, _T0, _T4,
            {"settling_period": _TD3D, "buffer_period": _TD10D},
            # Settling produces gap [T4-8d, T4].
            # Buffer: original span [T0, T4] created 5d ago (within 10d) covers
            # [T0, T4], which subsumes [T4-8d, T4] → nothing left to load.
            _tasks_df(),
            id="settling_period_with_buffer",
        ),
        # ── mixed spanned / unspanned keys ────────────────────────────────────
        pytest.param(
            _spans_df(("k1", _T4, _T0 - _TD1D, _T2)),
            ["k1", "k2"],
            _T4, _T0, _T4,
            {},
            _tasks_df(("k1", _T2, _T4), ("k2", _T0, _T4)),
            id="mixed_spanned_unspanned",
            # k1 has trailing gap [T2, T4]; k2 has no spans → full window.
        ),
        # ── span_size ─────────────────────────────────────────────────────────
        pytest.param(
            _spans_df(),
            ["k1"],
            _T4, _T0, _T4,
            # 2-year chunks over a 4-year window, as the offset the callers now pass
            {"span_size": to_offset(_T2 - _T0)},
            _tasks_df(("k1", _T0, _T2), ("k1", _T2, _T4)),
            id="span_size_splits_window",
        ),
    ],
)
def test_get_ts_dataset_tasks(spans, keys, load_time, start_time, end_time,
                              kwargs, expected):
    """Both _get_ts_dataset_tasks (v1) and _get_ts_dataset_tasks_v2 must produce
    the expected task set for every combination of arguments."""
    result_v1 = _get_ts_dataset_tasks(
        spans, keys, load_time, start_time, end_time, **kwargs)
    result_v2 = _get_ts_dataset_tasks_v2(
        spans, keys, load_time, start_time, end_time, **kwargs)

    pd.testing.assert_frame_equal(
        _sort_tasks(result_v1), _sort_tasks(expected), check_dtype=False,
        obj="v1")
    pd.testing.assert_frame_equal(
        _sort_tasks(result_v2), _sort_tasks(expected), check_dtype=False,
        obj="v2")