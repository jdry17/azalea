import fnmatch
import inspect
import warnings

from pandas.core.groupby import DataFrameGroupBy
from pandas.tseries.frequencies import to_offset
from pandas.tseries.offsets import BaseOffset, Tick
from pytrade.data.arctic import list_symbols, get_description
from pytrade.utils.typing import DatetimeOrFloat, TimedeltaOrFloat
from tqdm import tqdm

warnings.filterwarnings("ignore")

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta, datetime
from typing import Collection, Optional, Callable, Any, Dict, List, Iterable, Set, \
    Union, Tuple

import pandas as pd
import sqlalchemy as sa
from pytrade.data import read_data
from pytrade.data.processing import merge_overlapping_intervals, interval_difference
from pytrade.utils.pandas import empty_df
from pytrade.graph import ExecutorType, run_graph, Graph, set_active_graph, NodeRef, \
    add_node, set_ns
from pytrade.graph.active import add_edge
from pytrade.utils.functions import partial
from pytrade.utils.retry import retry
from pytrade.utils.time import get_equally_spaced_times, ISO_8601_FORMAT
from azalea.tables import dataset_keys_table, dataset_key_labels_table, datasets_table, dataset_spans_table
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection
from unidecode import unidecode
import numpy as np

logger = logging.getLogger(__name__)

_EMPTY_SPANS = empty_df(columns=["creation_time", "start_time", "end_time"])


# The datasets API is designed to load data from various data sources.
#
# Time Series Datasets
#
# If loading time series data, the data_fn must return a dataframe/ series indexed
# by time. The times don't have to represent the time each event was published,
# although it's convenient to stick to this rule where possible.
#
# There may be a time delay between an event occurring and being published. In
# these situations it's useful to specify a settling period. The data in each span
# between the creation time of the span and the creation time minus the settling
# period is ignored when load_data figures out what time periods to download data
# for.
#
# The settling period option is also useful if the data is restated for a number
# of days after first being published. Specifying a settling period will ensure that
# the latest data is redownloaded.
#
# Dataset spans should be considered an append-only log, and should only be deleted
# if the dataset is deleted. If you have downloaded bad data, rather than meddling
# with the dataset_spans table, you should simply redownload it.


@dataclass
class Result:
    """Data for a batch, and the keys the data actually covers.

    A data_fn may return one of these instead of the data on its own, to say that it
    got nothing back for some of the keys it was asked about. Only the keys listed
    here are written and given a span, so a key left out is one a later run picks up
    again rather than one recorded as having no data. Nothing distinguishes a key
    that failed from one that genuinely has no data unless data_fn says so, which is
    why the omission has to be deliberate.
    """
    data: Any
    keys: Set[str]


def get_dataset_id(conn, name: str, raise_if_missing: bool = True) -> Optional[int]:
    stmt = sa.select(datasets_table.c.id).where(datasets_table.c.name == name)
    if raise_if_missing:
        return conn.execute(stmt).scalar_one()
    return conn.execute(stmt).scalar_one_or_none()


def _get_dataset(conn: Connection, id: str) -> Dict:
    return conn.execute(
        sa.select(datasets_table).where(datasets_table.c.id == id)
    ).mappings().one()


def get_dataset(conn: Connection, name: str) -> Dict:
    return conn.execute(
        sa.select(datasets_table).where(datasets_table.c.name == name)
    ).mappings().one()


def get_dataset_names(conn: Connection, pattern: str):
    return conn.execute(
        sa.select(datasets_table.c.name).where(datasets_table.c.name.like(pattern))
    ).scalars().all()


def create_dataset(conn: Connection, name: str) -> int:
    res = conn.execute(
        sa.insert(datasets_table).values(
            name=name, creation_time=datetime.utcnow()))
    logger.info(f"Created dataset: {name}")
    return res.inserted_primary_key[0]


def delete_dataset(conn, name: str) -> None:
    # below deletes spans as well due to cascade deletion
    conn.execute(sa.delete(datasets_table).where(
        datasets_table.c.name == name))
    logger.info(f"Deleted dataset: {name}")


def delete_dataset_spans(conn, dataset_id: int,
                         keys: Optional[Iterable[str]] = None):
    message = "Deleted spans"
    conds = [dataset_spans_table.c.dataset_id == dataset_id]
    if keys is not None:
        message += f" for: {', '.join(keys)}"
        conds.append(dataset_spans_table.c.key.in_(keys))
    conn.execute(sa.delete(dataset_spans_table).where(*conds))
    logger.info(message)


def get_datasets(conn: Connection) -> List[Dict]:
    return conn.execute(sa.select(datasets_table)).mappings().all()


def _insert_dataset_span(conn, dataset_id: int, key: str, creation_time: datetime,
                         start_time: datetime, end_time: datetime,
                         row_count: int, data_start_time: Optional[datetime] = None,
                         data_end_time: Optional[datetime] = None) -> None:
    conn.execute(sa.insert(dataset_spans_table).values(
        dataset_id=dataset_id, creation_time=creation_time,
        key=key, start_time=start_time, end_time=end_time,
        row_count=row_count, data_start_time=data_start_time,
        data_end_time=data_end_time,
    ))


def _get_dataset_keys(conn, dataset_id: int, active_only: bool = False) -> Set[str]:
    stmt = sa.select(dataset_keys_table.c.key).where(
        dataset_keys_table.c.dataset_id == dataset_id)
    if active_only:
        stmt = stmt.where(dataset_keys_table.c.active.is_(True))
    return set(conn.execute(stmt).scalars().all())


def _get_key_labels(conn, dataset_id: int) -> Dict[
    str, Dict[str, Union[str, List[str]]]]:
    rows = conn.execute(
        sa.select(dataset_key_labels_table).where(
            dataset_key_labels_table.c.dataset_id == dataset_id
        )
    ).mappings().all()
    result: Dict[str, Dict] = {}
    for row in rows:
        key, name, value = row["key"], row["label_name"], row["label_value"]
        labels = result.setdefault(key, {})
        existing = labels.get(name)
        if existing is None:
            labels[name] = value
        elif isinstance(existing, list):
            existing.append(value)
        else:
            labels[name] = [existing, value]
    return result


def _normalize_labels(labels: Dict) -> Dict[str, frozenset]:
    return {
        k: frozenset(
            str(v) for v in ([val] if not isinstance(val, (list, set)) else val))
        for k, val in labels.items()
    }


def _get_dataset_spans(conn, dataset_id: int,
                       *,
                       keys: Optional[Collection[str]] = None,
                       start_time: Optional[datetime] = None,
                       end_time: Optional[datetime] = None) -> pd.DataFrame:
    """
    Gets all spans for a dataset for an optional set of keys. If start/ end times
    specified, spans will only be returned which overlap [start_time, end_time).
    """
    # start time of spans is inclusive, end time is exclusive
    params = {"dataset_id": dataset_id}
    select = "SELECT s.id, s.creation_time, s.key, s.start_time, s.end_time"
    frm = f" FROM {dataset_spans_table.name} s"
    where = " WHERE s.dataset_id = %(dataset_id)s"
    if keys is not None:
        # joined against unnest() rather than filtered with "key = ANY(array)" or
        # a literal "key in (v1, v2, ...)" tuple: dataset_spans is a timescale
        # hypertable (248 chunks currently), and key isn't its partitioning
        # column, so postgres can't exclude chunks on it -- a key predicate in
        # the WHERE clause gets planned into every chunk's own index condition
        # separately, embedding the whole array once per chunk. A 15k-key
        # ANY(array) query's EXPLAIN output alone ran to 22MB from that
        # duplication, and it ran the instance out of memory outright past
        # ~20-30k keys -- well under reddit/mentions' own key count (~57k).
        # Joining against unnest() instead lets postgres build the join side
        # once and reuse it across chunks: the same query drops to a 238KB plan,
        # and a full ~57k-key run completes in under a second. ::text[] is
        # needed for an empty list, which otherwise leaves unnest() unable to
        # tell text[] from every other array type
        frm += " JOIN (SELECT unnest(%(keys)s::text[]) AS key) k ON s.key = k.key"
        params["keys"] = list(keys)
    if start_time is not None:
        where += " AND s.end_time > %(interval_start_time)s"
        params["interval_start_time"] = start_time
    if end_time is not None:
        where += " AND s.start_time < %(interval_end_time)s"
        params["interval_end_time"] = end_time
    return pd.read_sql(select + frm + where, con=conn.connection, params=params,
                       index_col="id")


def get_dataset_spans(conn, dataset_name: str,
                      keys: Optional[Collection[str]] = None,
                      start_time: Optional[datetime] = None,
                      end_time: Optional[datetime] = None) -> pd.DataFrame:
    dataset_id = get_dataset_id(conn, dataset_name)
    return _get_dataset_spans(conn, dataset_id, keys=keys,
                              start_time=start_time, end_time=end_time)


def get_spanned_keys(conn, dataset_name: str) -> List[str]:
    dataset_id = get_dataset_id(conn, dataset_name)
    return conn.execute(
        sa.select(sa.distinct(dataset_spans_table.c.key)).where(
            dataset_spans_table.c.dataset_id == dataset_id)).scalars().all()


def get_dataset_lib(name: str) -> str:
    return f"data/{name}"


def _coverage_fn(spans, start_time, end_time):
    total_period = (end_time - start_time).total_seconds()

    coverage = 0
    spans = merge_overlapping_intervals(spans)
    spans = spans[(spans["start"] <= end_time) & (spans["end"] >= start_time)]
    spans = spans.clip(lower=start_time, upper=end_time)
    for i in range(len(spans)):
        span = spans.iloc[i]
        coverage += (span["end"] - span["start"]).total_seconds()

    return coverage / total_period


def _get_coverage_from_spans(spans: pd.DataFrame, start_time: datetime,
                             end_time: datetime,
                             keys: Optional[Iterable[str]] = None):
    if spans.empty:
        return pd.Series([], index=[])

    spans = spans.drop(columns=["creation_time"])
    spans = spans.rename(columns={"start_time": "start", "end_time": "end"})
    coverage = spans.groupby("key").apply(_coverage_fn, start_time=start_time,
                                          end_time=end_time)
    if keys is not None:
        coverage = coverage.reindex(index=keys).fillna(0)
    return coverage


def _get_key_groups(conn, dataset_id: int, by: List[str],
                    active_only: bool = False) -> pd.DataFrame:
    """Every key of the dataset (only active ones if active_only) against its value for
    each label in by.

    Inner joined, so a key carrying several values for a label gets a row for each of
    them and one carrying none at all drops out.
    """
    key_groups = pd.DataFrame(
        {"key": sorted(_get_dataset_keys(conn, dataset_id, active_only))})
    for label_name in by:
        values = conn.execute(sa.select(
            dataset_key_labels_table.c.key,
            dataset_key_labels_table.c.label_value).where(
            dataset_key_labels_table.c.dataset_id == dataset_id,
            dataset_key_labels_table.c.label_name == label_name)).all()
        key_groups = key_groups.merge(
            pd.DataFrame(values, columns=["key", label_name]), on="key")
    return key_groups


def get_key_counts(conn, dataset_name: Union[str, List[str]],
                   by: Optional[Collection[str]] = None,
                   active_only: bool = False) -> pd.Series:
    """Number of keys behind each group get_coverage reports on.

    The denominator get_coverage divides by, which doesn't vary by period and so isn't
    part of its output. Mostly for reading a coverage number in context: a group of two
    keys and one of two thousand say rather different things at 50%. Pass the same
    active_only as to get_coverage so the two agree.
    """
    by = list(by) if by else []
    names = [dataset_name] if isinstance(dataset_name, str) else list(dataset_name)

    counts = []
    for name in names:
        key_groups = _get_key_groups(conn, get_dataset_id(conn, name), by, active_only)
        key_groups.insert(0, "dataset", name)
        counts.append(key_groups.groupby(["dataset"] + by).size())
    counts = pd.concat(counts)
    if isinstance(dataset_name, str) and counts.index.nlevels > 1:
        counts = counts.droplevel("dataset")
    return counts.sort_index().rename("keys")


def get_coverage(conn, dataset_name: Union[str, List[str]],
                 by: Optional[Collection[str]] = None,
                 freq: str = "1D",
                 start_time: Optional[datetime] = None,
                 end_time: Optional[datetime] = None,
                 active_only: bool = False) -> pd.Series:
    """Proportion of each period the keys of each dataset are spanned for.

    Indexed by time, then dataset (only when asked for several), then one level per
    name in by.

    Coverage of a period is (seconds spanned, summed over the keys in the group) /
    (length of the period * number of keys in the group), so a group of 3 keys where
    2 are spanned for the whole day and one for half of it gets 2.5/3. Spans of the
    same key are merged first, so a period two spans both cover is only counted once.

    by names labels attached to the dataset's keys (e.g. "stock_country_iso"), each
    becoming an index level; a key carrying several values for a label counts towards
    each of them, and one carrying none is left out of the breakdown entirely.
    The window runs from the dataset's first span to now by default. A period the
    window only partly covers -- the month in progress, say -- is still measured
    against its whole length, so it reads low rather than being left out.

    active_only leaves out keys a loader no longer works on (active false), spans and
    all, so a group isn't dragged down by keys that were switched off for failing.
    """
    end_time = pd.Timestamp(datetime.utcnow() if end_time is None else end_time)
    start_time = None if start_time is None else pd.Timestamp(start_time)
    offset = to_offset(freq)
    by = list(by) if by else []
    names = [dataset_name] if isinstance(dataset_name, str) else list(dataset_name)
    group_cols = ["dataset"] + by

    parts = []
    for name in names:
        dataset_id = get_dataset_id(conn, name)
        spans = _get_dataset_spans(conn, dataset_id, start_time=start_time,
                                   end_time=end_time)

        # every key of the dataset, so one never spanned counts as zero coverage
        # rather than going missing
        key_groups = _get_key_groups(conn, dataset_id, by, active_only)
        key_groups.insert(0, "dataset", name)

        first = spans["start_time"].min() if start_time is None else start_time
        # a dataset with no spans has no period of its own to report on
        if pd.isna(first) or key_groups.empty:
            continue
        # a tick offset sits on every timestamp, so rolling back to one would leave the
        # grid anchored wherever the window starts -- 13:00 to 13:00 daily -- rather
        # than on the clock, and rolling back a longer offset keeps the time of day
        edges = pd.date_range(
            first.floor(offset) if isinstance(offset, Tick)
            else offset.rollback(first.normalize()), end_time, freq=freq)
        # a window ending part way through a period keeps that period whole, so the one
        # in progress is measured against its full length like any other
        if len(edges) and edges[-1] < end_time:
            edges = edges.append(pd.DatetimeIndex([edges[-1] + offset]))
        if len(edges) < 2:
            continue

        # clip to the grid and merge each key's overlapping spans, so a period two
        # of its spans both cover isn't counted twice below
        spans = spans[["key", "start_time", "end_time"]]
        spans = spans.assign(
            start_time=spans["start_time"].clip(lower=first),
            end_time=spans["end_time"].clip(upper=end_time))
        spans = spans[spans["start_time"] < spans["end_time"]].sort_values(
            ["key", "start_time"])
        merged = (spans["key"] != spans["key"].shift()) | (
                spans["start_time"] >
                spans.groupby("key")["end_time"].cummax().shift())
        spans = spans.groupby(merged.cumsum()).agg(
            key=("key", "first"), start_time=("start_time", "min"),
            end_time=("end_time", "max"))

        # the number of keys covered at a time is a step function: +1 where a span
        # starts, -1 where one ends. Adding the period boundaries as events of no
        # step splits it at each of them, leaving every segment inside a single
        # period, so summing n * segment length by period gives the seconds covered
        intervals = spans.merge(key_groups, on="key")
        events = [intervals.rename(columns={"start_time": "time"}).assign(delta=1),
                  intervals.rename(columns={"end_time": "time"}).assign(delta=-1),
                  key_groups[group_cols].drop_duplicates().merge(
                      pd.DataFrame({"time": edges}), how="cross").assign(delta=0)]
        events = pd.concat([x[group_cols + ["time", "delta"]]
                            for x in events if not x.empty])
        # a boundary has to see the steps at its own time, so is sorted after them
        events = events.sort_values(
            group_cols + ["time", "delta"],
            key=lambda x: x == 0 if x.name == "delta" else x)
        events["n"] = events.groupby(group_cols, sort=False)["delta"].cumsum()
        seconds = -events.groupby(group_cols, sort=False)["time"].diff(
            -1).dt.total_seconds().fillna(0)
        # the segment from each event runs into the period it starts in; the final
        # boundary has no segment, so where it clips to doesn't matter
        events["time"] = edges[np.clip(
            np.searchsorted(edges, events["time"], side="right") - 1,
            0, len(edges) - 2)]
        covered = (events["n"] * seconds).groupby(
            [events[col] for col in group_cols + ["time"]]).sum().unstack("time")

        period = pd.Series(edges[1:] - edges[:-1],
                           index=edges[:-1]).dt.total_seconds()
        parts.append(covered.div(key_groups.groupby(group_cols).size(),
                                 axis=0).div(period, axis=1).stack())

    if not parts:
        return pd.Series(dtype=float, name="coverage")
    coverage = pd.concat(parts).reorder_levels(["time"] + group_cols)
    if isinstance(dataset_name, str):
        coverage = coverage.droplevel("dataset")
    return coverage.sort_index().rename("coverage")


def plot_coverage(coverage: pd.Series, keys: Optional[pd.Series] = None, ax=None,
                  cmap=None):
    """Draws get_coverage's output as a status page: a bar per period, a row per group.

    Every combination of the index levels other than time gets its own row of bars,
    coloured from red at no coverage to green at full, with the row's mean coverage
    labelled on the right. Bars are evenly spaced whatever the period, so a month of
    28 days is as wide as one of 31, and a period no dataset reaches is left grey.

    Pass get_key_counts' output as keys to have each row say how many keys stand behind
    it, which is the context a coverage number is hard to read without.
    """
    import matplotlib.pyplot as plt

    # RdYlGn rather than pytrade's own RED_GREEN_CMAP, which interpolates straight from
    # red to green and so leaves everything around half covered a muddy brown
    cmap = plt.get_cmap("RdYlGn") if cmap is None else cmap
    levels = [name for name in coverage.index.names if name != "time"]
    data = (coverage.unstack(levels) if levels
            else coverage.to_frame(coverage.name or "coverage"))
    data = data.sort_index().sort_index(axis=1)
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 0.45 * len(data.columns) + 1.2))
    if data.empty:
        return ax

    rows = -np.arange(len(data.columns))
    for row, col in zip(rows, data.columns):
        ax.bar(np.arange(len(data)), 0.7, bottom=row - 0.35, width=0.85,
               color=["lightgrey" if pd.isna(x) else cmap(x) for x in data[col]])

    # a tick every period would be unreadable over a long history, and the periods are
    # evenly spaced rather than to scale, so the ticks label positions not dates
    ticks = np.unique(np.linspace(0, len(data) - 1, min(len(data), 8)).astype(int))
    ax.set_xticks(ticks)
    ax.set_xticklabels(data.index[ticks].strftime(
        "%Y-%m-%d" if (data.index.normalize() == data.index).all()
        else "%Y-%m-%d %H:%M"), rotation=45, ha="right")
    ax.set_xlim(-0.5, len(data) - 0.5)
    ax.set_ylim(rows[-1] - 0.5, 0.5)
    ax.set_yticks(rows)
    labels = [" / ".join(map(str, col)) if isinstance(col, tuple) else str(col)
              for col in data.columns]
    if keys is not None:
        # a series with nothing but a time index leaves a single row named after the
        # series, which no count matches by name -- there's one group either way
        counts = (pd.Series(keys.iloc[0], index=data.columns)
                  if not levels and len(keys) == 1 else keys.reindex(data.columns))
        labels = [label if pd.isna(count) else f"{label} ({count:,.0f} keys)"
                  for label, count in zip(labels, counts)]
    ax.set_yticklabels(labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    means = ax.twinx()
    means.set_ylim(ax.get_ylim())
    means.set_yticks(rows)
    means.set_yticklabels([f"{data[col].mean():.1%}" for col in data.columns])
    means.tick_params(length=0)
    for spine in means.spines.values():
        spine.set_visible(False)
    return ax


def get_status(conn, dataset_id: int,
               keys: Optional[Iterable[str]] = None,
               coverage_start_time: datetime = datetime(2010, 1, 1),
               coverage_end_time: Optional[datetime] = None) -> pd.DataFrame:
    if coverage_start_time is None:
        coverage_start_time = datetime(2010, 1, 1)

    if coverage_end_time is None:
        coverage_end_time = datetime.utcnow()

    spans = _get_dataset_spans(conn, dataset_id, keys=keys)
    updated_at = spans.groupby("key")["creation_time"].max().reindex(
        keys).fillna(pd.NaT)
    start_time = spans.groupby("key")["start_time"].min().reindex(
        keys).fillna(pd.NaT)
    end_time = spans.groupby("key")["end_time"].max().reindex(
        keys).fillna(pd.NaT)
    num_spans = spans.groupby("key")["creation_time"].count().reindex(
        keys).fillna(0)
    coverage = _get_coverage_from_spans(spans, start_time=coverage_start_time,
                                        end_time=coverage_end_time, keys=keys)

    status = pd.concat([num_spans.rename("spans"),
                        start_time.rename("start_time"),
                        end_time.rename("end_time"),
                        coverage.rename("coverage"),
                        updated_at.rename("updated_at")], axis=1)
    return status.sort_values(["updated_at", "coverage"], ascending=[True, True])


def fix_dataset(conn, dataset_name: str, keys: Optional[Collection[str]] = None,
                force: bool = False):
    # TODO: insert multiple spans if large gaps in data
    logger.info(f"Fixing dataset: {dataset_name}; {force=}")
    dataset = get_dataset(conn, dataset_name)
    library = get_dataset_lib(dataset["name"])

    if keys is None:
        keys = list_symbols(library)

    if force:
        delete_dataset_spans(conn, dataset["id"], keys)

    spans = _get_dataset_spans(conn, dataset["id"], keys=keys)
    num_spans = spans.groupby("key")["creation_time"].count().reindex(
        keys).fillna(0)

    keys_ = []
    for key in keys:
        if num_spans[key] == 0:
            keys_.append(key)

    if keys_:
        for key in tqdm(keys_, ncols=50):
            # just read description, head and tail for speed
            row_count = get_description(library, key).row_count
            head = read_data(library, key, end_index=5)
            tail = read_data(library, key, start_index=-5)
            data = pd.concat([head, tail])
            if not data.empty:
                times = data.index.get_level_values(0)
                start_time = times[0]
                end_time = times[-1]
                _insert_dataset_span(conn, dataset["id"], key,
                                     creation_time=datetime.utcnow(),
                                     start_time=start_time, end_time=end_time,
                                     row_count=row_count,
                                     data_start_time=start_time,
                                     data_end_time=end_time)


def merge_keys(keys: List[Union[str, Tuple[str, Dict[str, Any]]]]) -> List[
    Tuple[str, Dict[str, Any]]]:
    seen: Dict[str, None] = {}  # insertion-ordered dedup in O(1)
    labels: Dict[str, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for item in keys:
        key, labels_ = (item, {}) if isinstance(item, str) else item
        seen[key] = None
        for name, value in labels_.items():
            if isinstance(value, (set, list)):
                labels[key][name].update(value)
            else:
                labels[key][name].add(value)
    return [
        (k, {name: (list(vs)[0] if len(vs) == 1 else list(vs))
             for name, vs in labels[k].items()})
        for k in seen
    ]


def sync_keys_v2(
        conn,
        dataset_id: int,
        keys: List[Union[str, Tuple[str, Dict[str, Any]]]],
        *,
        replace: bool = False,
) -> None:
    keys_and_labels = merge_keys(keys)
    incoming_keys = {key for key, _ in keys_and_labels}

    existing_keys = _get_dataset_keys(conn, dataset_id)

    # Fetch all label rows with IDs for diff computation
    label_rows = conn.execute(
        sa.select(dataset_key_labels_table).where(
            dataset_key_labels_table.c.dataset_id == dataset_id
        )
    ).mappings().all()

    # Build normalized existing labels and a (key, name, value) -> id map
    existing_labels: Dict[str, Dict[str, frozenset]] = {}
    label_id_map: Dict[Tuple, int] = {}
    for row in label_rows:
        key, name, value, id_ = row["key"], row["label_name"], row["label_value"], row["id"]
        label_id_map[(key, name, value)] = id_
        existing_labels.setdefault(key, {}).setdefault(name, frozenset())
        existing_labels[key][name] = existing_labels[key][name] | {value}

    # 1. Bulk DELETE removed keys (cascade handles their labels)
    if replace:
        deleted_keys = existing_keys - incoming_keys
        if deleted_keys:
            conn.execute(sa.delete(dataset_keys_table).where(
                dataset_keys_table.c.dataset_id == dataset_id,
                dataset_keys_table.c.key.in_(deleted_keys),
            ))
            logger.info(f"Deleted {len(deleted_keys)} keys")

    # 2. Bulk INSERT new keys
    new_keys = [(key, labels) for key, labels in keys_and_labels
                if key not in existing_keys]
    if new_keys:
        conn.execute(
            insert(dataset_keys_table).on_conflict_do_nothing(
                index_elements=["dataset_id", "key"]),
            [{"dataset_id": dataset_id, "key": key} for key, _ in new_keys])
        logger.info(f"Created {len(new_keys)} new keys")

    # 3. Bulk INSERT labels for new keys
    new_label_rows = []
    for key, labels in new_keys:
        for name, value in labels.items():
            for v in (value if isinstance(value, list) else [value]):
                new_label_rows.append({"dataset_id": dataset_id, "key": key,
                                       "label_name": name, "label_value": str(v)})
    if new_label_rows:
        conn.execute(
            insert(dataset_key_labels_table).on_conflict_do_nothing(
                index_elements=["dataset_id", "key", "label_name", "label_value"]),
            new_label_rows)

    # 4 & 5. Compute label diffs for existing keys, bulk DELETE removed rows by ID,
    #         bulk INSERT added rows
    label_ids_to_delete = []
    label_rows_to_add = []
    for key, new_labels in keys_and_labels:
        if key not in existing_keys:
            continue
        old_normalized = existing_labels.get(key, {})
        new_normalized = _normalize_labels(new_labels)
        if old_normalized == new_normalized:
            continue
        for name, old_values in old_normalized.items():
            for v in old_values - new_normalized.get(name, frozenset()):
                id_ = label_id_map.get((key, name, v))
                if id_ is not None:
                    label_ids_to_delete.append(id_)
        for name, new_values in new_normalized.items():
            for v in new_values - old_normalized.get(name, frozenset()):
                label_rows_to_add.append({"dataset_id": dataset_id, "key": key,
                                          "label_name": name, "label_value": v})

    if label_ids_to_delete:
        conn.execute(sa.delete(dataset_key_labels_table).where(
            dataset_key_labels_table.c.id.in_(label_ids_to_delete)
        ))
        logger.info(f"Removed {len(label_ids_to_delete)} label rows")

    if label_rows_to_add:
        conn.execute(
            insert(dataset_key_labels_table).on_conflict_do_nothing(
                index_elements=["dataset_id", "key", "label_name", "label_value"]),
            label_rows_to_add)
        logger.info(f"Added {len(label_rows_to_add)} label rows")


def create_keys(conn, dataset_id: int, keys: Collection[str]):
    rows = [{"dataset_id": dataset_id, "key": x} for x in keys]
    conn.execute(insert(dataset_keys_table).on_conflict_do_nothing(
        index_elements=["dataset_id", "key"]
    ), rows)


def create_labels(conn, dataset_id: int, keys: Union[str, Collection[str]],
                  labels: Dict[str, Union[str, List[str]]]):
    if isinstance(keys, str):
        keys = [keys]
    rows = []
    for key in keys:
        for label_name, label_value in labels.items():
            values = label_value if isinstance(label_value, list) else [label_value]
            for v in values:
                rows.append({"dataset_id": dataset_id, "key": key,
                             "label_name": label_name, "label_value": str(v)})
    conn.execute(insert(dataset_key_labels_table).on_conflict_do_nothing(
        index_elements=["dataset_id", "key", "label_name", "label_value"]
    ), rows)


def _is_ts_data(data: Any) -> bool:
    """True if data is a DataFrame/Series with a [time, key] MultiIndex.

    data_fn implementations for tables with no natural time dimension may return a
    plain DataFrame instead. Returning False here causes _ts_data_fn to skip the
    time-range slice and _ts_write_fn to skip per-key span stats, both of which
    require a time index.
    """
    return (
            isinstance(data, (pd.DataFrame, pd.Series))
            and isinstance(data.index, pd.MultiIndex)
            and data.index.nlevels >= 2
    )


def _insert_dataset_spans(conn, rows) -> None:
    try:
        # execute() autobegins a transaction on `conn` (no txn is open right after a
        # prior commit()); commit() ends it, after which `conn` is transaction-free
        # until the next execute(). If connecting through a pgbouncer transaction-mode
        # pool, a backend is only attached for the execute()-to-commit() window and
        # released immediately after - idle time on `conn` between calls holds no
        # backend, though the client-side socket to the pooler can still be dropped
        # by something else in the path (LB/NAT/proxy idle timeout) while idle.
        conn.execute(sa.insert(dataset_spans_table), rows)
        conn.commit()
    except (sa.exc.DBAPIError, sa.exc.PendingRollbackError):
        # if client-side socket to pooler/ backend is dropped, you must call rollback
        # to clear any active transactions, otherwise connection is unable to re-connect
        # (by getting a new connection from the engine-owned connection pool)
        conn.rollback()
        raise


@dataclass
class Span:
    """One dataset_spans row: key is loaded for [start_time, end_time).

    For a data_fn that wants to manage its own writing and spanning
    directly -- returning Result(data, keys=set()) so azalea's normal
    write_fn/span-insertion never runs for those keys -- rather than
    going through write_fn at all. insert_spans (below) is the public,
    typed entry point for that; existing write_fn-based loaders don't
    need this and aren't affected by it.

    row_count/data_start_time/data_end_time are the same optional,
    purely-informational fields _ts_write_fn itself records when it
    spans a key -- default to None if not tracked."""
    dataset_id: int
    key: str
    start_time: datetime
    end_time: datetime
    row_count: Optional[int] = None
    data_start_time: Optional[datetime] = None
    data_end_time: Optional[datetime] = None


def insert_spans(conn, spans: List[Span]) -> None:
    """Marks every span in spans as loaded -- the public, typed
    counterpart to _insert_dataset_spans (dicts, no field-name or type
    checking) for a data_fn managing its own span creation (see Span's own
    docstring). creation_time is stamped once here, across the whole call,
    matching how _ts_write_fn stamps one creation_time per batch rather
    than one per key."""
    if not spans:
        return
    creation_time = datetime.utcnow()
    rows = [
        dict(dataset_id=s.dataset_id, key=s.key, creation_time=creation_time,
             start_time=s.start_time, end_time=s.end_time,
             row_count=s.row_count, data_start_time=s.data_start_time,
             data_end_time=s.data_end_time)
        for s in spans
    ]
    _insert_dataset_spans(conn, rows)


def _ts_write_fn(node: NodeRef, result: Result, conn: Connection, dataset_id: int,
                 metadata: Dict, write_fn: Callable) -> None:
    if node not in metadata:
        return
    metadata_ = metadata[node]
    start_time = metadata_["start_time"]
    end_time = metadata_["end_time"]
    data = result.data
    # a key the data doesn't cover is neither written nor spanned, leaving it looking
    # unloaded so the next run tries it again. Kept as a list in batch order rather
    # than a set, since write_fn is handed it and may index or slice it, and since a
    # set would shuffle the spans and the log below from one run to the next
    keys = [key for key in metadata_["keys"] if key in result.keys]
    missing = [key for key in metadata_["keys"] if key not in result.keys]
    if missing:
        logger.warning(f"No data returned for keys: {missing}")
    if not keys:
        return
    start_time_str = start_time.strftime(ISO_8601_FORMAT)
    end_time_str = end_time.strftime(ISO_8601_FORMAT)

    row_count = len(data)

    # TODO: what if data is dict or sth?? not sure we should do row_count check
    # data_fn returns a single DataFrame for all keys in the batch covering the full
    # span window. Data is NOT trimmed to per-key coverage; write_fn owns all storage.
    # Format keys for logging: show all if < 100, else show first 10 + count
    if len(keys) < 100:
        keys_str = str(keys)
    else:
        keys_str = f"{list(keys)[:10]} ... ({len(keys)} total)"

    if row_count > 0:
        logger.info(f"Writing data for {keys_str} for period {start_time_str}"
                    f" to {end_time_str}; {row_count=}")
        # Two write_fn signatures are supported: the original
        # write_fn(data, keys, start_time, end_time), and an opt-in
        # write_fn(data, tasks) -- detected by parameter name, so every
        # existing write_fn (none of which declare a tasks parameter)
        # keeps working unchanged. tasks gives each key's own
        # truncated-to-this-batch uncovered period(s) (rather than every
        # key sharing one outer start_time/end_time), so a write_fn using
        # it can choose to only overwrite genuinely stale data instead of
        # the blanket delete-then-insert over the whole
        # [start_time, end_time) window most current write_fns do, which
        # rewrites already-covered periods too whenever a batch's window
        # is wider than a given key's own real gap
        if "tasks" in inspect.signature(write_fn).parameters:
            tasks = metadata_["tasks"]
            write_fn(data, tasks[tasks["key"].isin(keys)])
        else:
            write_fn(data, keys, start_time, end_time)
    else:
        logger.info(f"Not writing data for {keys_str} for period"
                    f" {start_time_str} to {end_time_str}; no data in time range")

    creation_time = datetime.utcnow()
    rows = []
    groups: Optional[DataFrameGroupBy] = None
    if row_count > 0 and _is_ts_data(data):
        # key level must be level 1; cast to str since keys may be numeric
        data.index = data.index.set_levels(
            data.index.levels[1].astype(str), level=1)
        groups = data.groupby(level=1)
    for key in keys:
        key_row_count = 0
        key_data_start_time = None
        key_data_end_time = None
        if groups is not None and key in groups.groups:
            key_data = groups.get_group(key)
            key_row_count = len(key_data)
            times = key_data.index.get_level_values(0)
            key_data_start_time = times[0]
            key_data_end_time = times[-1]

        rows.append(dict(
            dataset_id=dataset_id, key=key, creation_time=creation_time,
            start_time=start_time, end_time=end_time,
            row_count=key_row_count, data_start_time=key_data_start_time,
            data_end_time=key_data_end_time,
        ))
    # retry is important below since raw connection to pooler may be dropped if idle
    # for a long time (e.g., 30 minutes)
    retry(_insert_dataset_spans, max_tries=3, initial_interval=10, args=(conn, rows))


def dp_batch_fn(tasks: pd.DataFrame, batch_size: int) -> List[List[str]]:
    ranges = (tasks.groupby("key")
              .agg(start=("start_time", "min"), end=("end_time", "max"))
              .sort_values(["start", "end"]))
    keys = ranges.index.tolist()
    starts = ranges["start"].to_numpy()
    ends = ranges["end"].to_numpy()
    n = len(keys)
    unit = np.timedelta64(1, 's')
    dp = np.full(n + 1, float("inf"))
    parent = np.zeros(n + 1, dtype=int)
    dp[0] = 0.0
    for i in range(1, n + 1):
        lo = max(0, i - batch_size)
        chunk = ends[lo:i]
        suffix_max = np.maximum.accumulate(chunk[::-1])[::-1]
        windows = (suffix_max - starts[lo:i]) / unit
        costs = dp[lo:i] + windows
        best = int(np.argmin(costs))
        dp[i] = costs[best]
        parent[i] = i - (lo + best)
    groups, i = [], n
    while i > 0:
        k = parent[i]
        groups.append(keys[i - k: i])
        i -= k
    groups.reverse()
    return groups


def linear_batch_fn(
        tasks: pd.DataFrame, batch_size: Optional[int] = None,
        tol: float = 0) -> List[List[str]]:
    """
    Cost of a grouping is B * |G| * width(G) summed over its groups, plus
    a flat cost K per group, so a key with a narrow range adds to a
    group's cost even when nested inside a wide-range key's window.

    Given two groupings H and Q of the same keys where H uses fewer
    groups than Q (N_h < N_q batches, W_h > W_q wasted days -- W being
    the grouping's total |G| * width(G) above the minimum achieved by
    giving every key its own singleton group), H is cheaper exactly when
    (W_h - W_q) * B < (N_q - N_h) * K. Larger, more-merged groupings are
    preferred on an exact cost tie.

    This is a reasonable stand-in for how most real data sources actually
    charge: a request's price, in whatever unit -- wall-clock time, a
    metered dollar cost, or both -- tends to scale with the number of
    entities and the number of days asked for, which is exactly what B
    prices per key-day. A source that serves many keys over long periods
    just as fast/cheaply as a single one has a B close to zero, at which
    point K alone (a source's genuine fixed per-request overhead) governs
    how groups should be sized.

    Parameters
    ----------
    tasks
        Tasks to group, with key/start_time/end_time columns.
    batch_size
        Maximum number of keys per group, or None for no cap, leaving tol
        alone to decide where groups end. Note that the cap is also what
        bounds the search: this is O(n * batch_size), so O(n^2) when None.
    tol
        K/B, in days. Intuitively, two groups merge if doing so increases
        total wasted days by less than tol.

    Returns
    -------
    Keys partitioned into groups.
    """
    ranges = (tasks.groupby("key")
              .agg(start=("start_time", "min"), end=("end_time", "max"))
              .sort_values(["start", "end"]))
    keys = ranges.index.tolist()
    starts = ranges["start"].to_numpy()
    ends = ranges["end"].to_numpy()
    n = len(keys)
    # no cap means a group may reach back over every key considered so far
    if batch_size is None:
        batch_size = n
    unit = np.timedelta64(1, 'D')
    dp = np.full(n + 1, float("inf"))
    parent = np.zeros(n + 1, dtype=int)
    dp[0] = 0.0
    for i in range(1, n + 1):
        lo = max(0, i - batch_size)
        chunk = ends[lo:i]
        suffix_max = np.maximum.accumulate(chunk[::-1])[::-1]
        windows = (suffix_max - starts[lo:i]) / unit
        group_sizes = i - lo - np.arange(i - lo)
        costs = dp[lo:i] + windows * group_sizes + tol
        best = int(np.argmin(costs))
        dp[i] = costs[best]
        parent[i] = i - (lo + best)
    groups, i = [], n
    while i > 0:
        k = parent[i]
        groups.append(keys[i - k: i])
        i -= k
    groups.reverse()
    return groups


def _get_load_intervals(
        spans: pd.DataFrame, load_time: DatetimeOrFloat, start_time: DatetimeOrFloat,
        end_time: DatetimeOrFloat, *, reload: bool = False,
        settling_period: Optional[TimedeltaOrFloat] = None,
        buffer_period: Optional[TimedeltaOrFloat] = None) -> pd.DataFrame:
    spans = spans.rename(
        columns={"creation_time": "created_at", "start_time": "start",
                 "end_time": "end"})

    if reload:
        intervals = pd.DataFrame([[start_time, end_time]], columns=["start", "end"])
    else:
        # must do shallow copy so end column of spans isn't modified
        loaded_intervals = spans.copy(deep=False)
        if settling_period is not None:
            loaded_intervals["end"] = np.minimum(
                loaded_intervals["created_at"] - settling_period,
                loaded_intervals["end"])
            loaded_intervals = loaded_intervals[
                loaded_intervals["end"] >= loaded_intervals["start"]]
        loaded_intervals = loaded_intervals.drop(columns=["created_at"])
        intervals = pd.DataFrame([[start_time, end_time]], columns=["start", "end"])
        intervals = interval_difference(intervals, loaded_intervals)

    if buffer_period is not None:
        # use less than below so buffer of 0 has same behaviour as one of none
        buffer = spans.loc[(load_time - spans["created_at"]) <
                           buffer_period][["start", "end"]]
        intervals = interval_difference(intervals, buffer)

    return intervals


def _intervals_to_tasks(intervals: pd.DataFrame,
                        span_size: Optional[BaseOffset]
                        ) -> List[Tuple[datetime, datetime]]:
    """Split each interval into span_size chunks, or leave it whole when None."""
    tasks = []
    for i in range(len(intervals)):
        interval_start = intervals.iloc[i]["start"]
        interval_end = intervals.iloc[i]["end"]
        # no span size means one span covering the interval, which is what the
        # callers used to say by passing the whole window as the span
        if span_size is None:
            tasks.append((interval_start, interval_end))
            continue
        span_times = get_equally_spaced_times(interval_start, interval_end,
                                              period=span_size)
        if interval_end not in span_times or interval_start == interval_end:
            span_times.append(interval_end)
        for j in range(len(span_times) - 1):
            tasks.append((span_times[j], span_times[j + 1]))
    return tasks


def _subtract_coverage(windows: pd.DataFrame, coverage: pd.DataFrame,
                       grp_cols: List[str]) -> pd.DataFrame:
    """Return the parts of each window not covered by any coverage interval.

    windows  : DataFrame with grp_cols + ['start_time', 'end_time'] columns.
    coverage : DataFrame with ['key', 'cov_start', 'cov_end'] columns;
               'key' must be present in grp_cols.
    grp_cols : columns that uniquely identify a window; must contain 'key'.
               Pass ['key'] for main gap-detection (one global window per key).
               Pass ['key', 'start_time', 'end_time'] for buffer subtraction
               (each task row is its own mini-window).
    """
    # Deduplicate so that when grp_cols already contains 'start_time'/'end_time'
    # (buffer case) we don't produce duplicate column names.
    output_cols = list(dict.fromkeys(grp_cols + ['start_time', 'end_time']))

    tb = windows.merge(coverage, on='key', how='inner')
    tb['cov_start'] = tb[['cov_start', 'start_time']].max(axis=1)
    tb['cov_end'] = tb[['cov_end', 'end_time']].min(axis=1)
    tb = tb[tb['cov_start'] < tb['cov_end']]  # drop non-overlapping pairs

    if tb.empty:
        return windows[output_cols].copy()

    tb = tb.sort_values(grp_cols + ['cov_start'])
    grp = tb.groupby(grp_cols)
    tb['cum_cov'] = grp['cov_end'].cummax()
    tb['prior_cov'] = grp['cum_cov'].shift(1).fillna(tb['start_time'])

    # Leading / mid gaps: coverage starts after prior cumulative coverage ends.
    gap_mask = tb['cov_start'] > tb['prior_cov']
    gaps = tb.loc[gap_mask, grp_cols].copy()
    gaps['start_time'] = tb.loc[gap_mask, 'prior_cov'].values
    gaps['end_time'] = tb.loc[gap_mask, 'cov_start'].values

    # Trailing gap: last coverage end < window end.
    tail = grp['cum_cov'].max().reset_index()
    if 'end_time' not in tail.columns:
        tail = tail.merge(
            windows[grp_cols + ['end_time']].drop_duplicates(), on=grp_cols)
    tail = tail[tail['cum_cov'] < tail['end_time']]
    trailing = tail[grp_cols].copy()
    trailing['start_time'] = tail['cum_cov'].values
    trailing['end_time'] = tail['end_time'].values

    # Windows whose key had coverage but none overlapped this specific window.
    covered_grps = tb[grp_cols].drop_duplicates()
    no_overlap = windows.merge(covered_grps, on=grp_cols, how='left', indicator=True)
    no_overlap = no_overlap.loc[no_overlap['_merge'] == 'left_only', output_cols]

    parts = [df for df in (no_overlap, gaps, trailing) if not df.empty]
    return pd.concat(parts, ignore_index=True) if parts else no_overlap.iloc[0:0]


def _get_ts_dataset_tasks(spans: pd.DataFrame,
                          keys: Collection[str], load_time: datetime,
                          start_time: datetime, end_time: datetime,
                          reload: bool = False,
                          span_size: Optional[BaseOffset] = None,
                          settling_period: Optional[timedelta] = None,
                          buffer_period: Optional[timedelta] = None) -> pd.DataFrame:
    """Per-key loop implementation.  Kept as reference / test baseline."""
    tasks = []
    spans_by_key = spans.groupby("key") if not spans.empty else None
    for key in keys:
        if spans_by_key is not None and key in spans_by_key.groups:
            spans_ = spans_by_key.get_group(key).drop(columns="key")
        else:
            spans_ = _EMPTY_SPANS
        intervals = _get_load_intervals(
            spans_, load_time, start_time, end_time, reload=reload,
            settling_period=settling_period, buffer_period=buffer_period)
        for span_start, span_end in _intervals_to_tasks(intervals, span_size):
            tasks.append({"key": key, "start_time": span_start, "end_time": span_end})
    return pd.DataFrame(tasks, columns=["key", "start_time", "end_time"])


def _get_ts_dataset_tasks_v2(spans: pd.DataFrame,
                             keys: Collection[str], load_time: datetime,
                             start_time: datetime, end_time: datetime,
                             reload: bool = False,
                             span_size: Optional[BaseOffset] = None,
                             settling_period: Optional[timedelta] = None,
                             buffer_period: Optional[timedelta] = None,
                             ) -> pd.DataFrame:
    """Vectorised replacement for _get_ts_dataset_tasks.

    Avoids per-key Python loops by using groupby + cummax for gap detection and
    _subtract_coverage for buffer-period subtraction.  Behaviour is identical to
    _get_ts_dataset_tasks.
    """

    # Fast path: reload with no buffer — skip span processing entirely.
    if reload and buffer_period is None:
        tasks = _intervals_to_tasks(
            pd.DataFrame([[start_time, end_time]], columns=['start', 'end']),
            span_size)
        return pd.DataFrame(
            [{'key': k, 'start_time': s, 'end_time': e}
             for k in keys for s, e in tasks],
            columns=['key', 'start_time', 'end_time'],
        )

    # Stash original spans before any settling mutation — buffer_period uses
    # original (non-settling-adjusted) bounds, mirroring _get_load_intervals.
    original_spans = spans

    if settling_period is not None:
        spans = spans.copy()
        spans['end_time'] = np.minimum(
            spans['creation_time'] - settling_period, spans['end_time'])
        spans = spans[spans['end_time'] >= spans['start_time']]

    if reload:
        # reload=True + buffer_period set: start from full window for all keys;
        # the buffer section below will suppress recently-loaded intervals.
        all_tasks = pd.DataFrame(
            {'key': list(keys), 'start_time': start_time, 'end_time': end_time})
    else:
        spanned_keys = set(spans['key']) if not spans.empty else set()

        unspanned = pd.Series(list(keys), name='key')
        unspanned = unspanned[~unspanned.isin(spanned_keys)]
        unspanned_tasks = pd.DataFrame(
            {'key': unspanned, 'start_time': start_time, 'end_time': end_time})

        if not spanned_keys:
            all_tasks = unspanned_tasks
        else:
            adj = spans[['key', 'start_time', 'end_time']].copy()
            adj['start_c'] = adj['start_time'].clip(lower=start_time)
            adj['end_c'] = adj['end_time'].clip(upper=end_time)
            adj_cov = adj[['key', 'start_c', 'end_c']].rename(
                columns={'start_c': 'cov_start', 'end_c': 'cov_end'})
            adj_cov = adj_cov[adj_cov['cov_start'] < adj_cov['cov_end']]

            spanned_windows = pd.DataFrame(
                {'key': list(spanned_keys),
                 'start_time': start_time, 'end_time': end_time})
            spanned_tasks = _subtract_coverage(
                spanned_windows, adj_cov, grp_cols=['key'])

            all_tasks = pd.concat([unspanned_tasks, spanned_tasks], ignore_index=True)

    # Buffer period: subtract recently-loaded spans (original bounds) from all_tasks.
    # Each task row is its own mini-window; group by (key, task_start, task_end).
    if buffer_period is not None:
        buf = original_spans.loc[
            (load_time - original_spans['creation_time']) < buffer_period,
            ['key', 'start_time', 'end_time'],
        ].rename(columns={'start_time': 'cov_start', 'end_time': 'cov_end'}).copy()
        buf['cov_start'] = buf['cov_start'].clip(lower=start_time)
        buf['cov_end'] = buf['cov_end'].clip(upper=end_time)
        buf = buf[buf['cov_start'] < buf['cov_end']]

        if not buf.empty:
            buf_key_set = set(buf['key'])
            unaffected = all_tasks[~all_tasks['key'].isin(buf_key_set)]
            affected = all_tasks[all_tasks['key'].isin(buf_key_set)]
            remaining = _subtract_coverage(
                affected, buf, grp_cols=['key', 'start_time', 'end_time'])
            all_tasks = pd.concat([unaffected, remaining], ignore_index=True)

    # No span size (the production default) means one span per gap, and every gap is
    # already its own task, so there is nothing to split.
    if span_size is None:
        return all_tasks[['key', 'start_time', 'end_time']].reset_index(drop=True)

    # span_size was set explicitly: split tasks wider than span_size into chunks.
    rows = []
    for _, row in all_tasks.iterrows():
        for s, e in _intervals_to_tasks(
                pd.DataFrame([[row['start_time'], row['end_time']]],
                             columns=['start', 'end']),
                span_size):
            rows.append({'key': row['key'], 'start_time': s, 'end_time': e})
    if rows:
        return pd.DataFrame(rows, columns=['key', 'start_time', 'end_time'])
    return pd.DataFrame(columns=['key', 'start_time', 'end_time'])


def _get_total_load_period_by_key(tasks: pd.DataFrame) -> pd.Series:
    tasks["period"] = tasks["end_time"] - tasks["start_time"]
    return tasks.groupby("key")["period"].sum()


def get_keys(conn, dataset_id: int,
             patterns: Optional[Collection[str]] = None,
             labels: Optional[Dict[str, Union[str, List[str]]]] = None) -> Set[str]:
    # The one place a loader decides what to work on, so the one place a loader reads
    # `active` (get_coverage can also filter on it, for reporting). An inactive key is skipped rather than removed: it keeps its labels,
    # its spans and its data, and update_keys carries on maintaining it -- so it
    # still goes when keys_fn stops returning it.
    stmt = sa.select(dataset_keys_table.c.key).where(
        dataset_keys_table.c.dataset_id == dataset_id,
        dataset_keys_table.c.active.is_(True),
    )
    if labels:
        # AND across label names; OR across values within a single label name
        for label_name, label_value in labels.items():
            value_cond = (
                dataset_key_labels_table.c.label_value.in_(
                    [str(v) for v in label_value])
                if isinstance(label_value, list)
                else dataset_key_labels_table.c.label_value == str(label_value)
            )
            subq = sa.select(dataset_key_labels_table.c.key).where(
                sa.and_(
                    dataset_key_labels_table.c.dataset_id == dataset_id,
                    dataset_key_labels_table.c.label_name == label_name,
                    value_cond,
                )
            )
            stmt = stmt.where(dataset_keys_table.c.key.in_(subq))
    keys = set(conn.execute(stmt).scalars().all())

    if patterns is None:
        return keys

    matches = set()
    for pattern in patterns:
        matches_ = fnmatch.filter(keys, pattern)
        if matches_:
            matches.update(matches_)
        else:
            logger.warning(f"No matches for key: {pattern}")
    return matches


def _ts_data_fn(keys: List[str], start_time: datetime, end_time: datetime,
                data_fn: Callable,
                allow_data_outside_span_period: bool = False) -> Result:
    logger.info(f"Getting data for {len(keys)} keys from"
                f" {start_time.strftime(ISO_8601_FORMAT)} to"
                f" {end_time.strftime(ISO_8601_FORMAT)}")
    # pass kwargs below so data_fn can easily be wrapped in retry
    data = data_fn(keys=keys, start_time=start_time, end_time=end_time)
    keys = set(keys)
    if isinstance(data, Result):
        # cut down to what was actually asked for, so a key data_fn invented, or one
        # carried over from a batch submitted for a different set of keys, can't be
        # written or spanned
        data, keys = data.data, set(data.keys) & keys
    if not allow_data_outside_span_period and _is_ts_data(data):
        data = data.loc[start_time:end_time - timedelta(milliseconds=1)]
    # TODO: need to always return new result?
    return Result(data, keys)


def _load_ts_data(conn, dataset_id: int, keys: Collection[str], data_fn, write_fn,
                  load_time, start_time, end_time, reload, span_size,
                  allow_achronological,
                  settling_period, buffer_period, batch_fn,
                  allow_data_outside_span_period,
                  raise_if_error, executor_type, max_workers, profile_mem):
    # Fetch spans for task planning; skip the DB call on the reload+no_buffer
    # fast path (v2 ignores spans in that case anyway).
    if reload and buffer_period is None:
        spans = pd.DataFrame(columns=["key", "creation_time", "start_time", "end_time"])
    else:
        spans = _get_dataset_spans(conn, dataset_id, keys=keys,
                                   start_time=start_time, end_time=end_time)
    key_tasks = _get_ts_dataset_tasks_v2(
        spans, keys=keys,
        load_time=load_time, start_time=start_time, end_time=end_time,
        reload=reload, span_size=None, settling_period=settling_period,
        buffer_period=buffer_period)
    if len(key_tasks) == 0:
        return

    # Split the whole requested window into span_size pieces up front, then
    # batch each span separately against only the keys/ranges that actually
    # fall in it -- rather than batching against every key's full, un-split
    # range first and only chunking by span_size afterwards (the old order
    # below), which forces every key in a batch along to every span_size
    # chunk of that batch's merged range, even spans where most of the
    # batch's keys have nothing to fetch.
    global_spans = _intervals_to_tasks(
        pd.DataFrame([[start_time, end_time]], columns=["start", "end"]), span_size)

    nodes = set()
    metadata = {}
    num_tasks = 0
    # Only tracked/used unless allow_achronological -- maps a key to the
    # clear_ref of the most recent span's batch it appeared in, so a later
    # span's data_ref can be made to depend on it (see allow_achronological's
    # own docstring). Batch composition isn't stable across spans (that's the
    # whole point of computing it per span above), so this has to chain per
    # key rather than per batch.
    clear_refs: Dict[str, NodeRef] = {}
    with set_active_graph(Graph()):
        for span_idx, (span_start, span_end) in enumerate(global_spans):
            span_tasks = key_tasks.copy()
            span_tasks["start_time"] = span_tasks["start_time"].clip(lower=span_start)
            span_tasks["end_time"] = span_tasks["end_time"].clip(upper=span_end)
            span_tasks = span_tasks.loc[span_tasks["start_time"] < span_tasks["end_time"]]
            if span_tasks.empty:
                continue

            for batch_idx, batch_keys in enumerate(batch_fn(span_tasks)):
                # the window batch_fn actually priced this group's cost on
                # (max(end) - min(start) across its members) -- not
                # necessarily the whole span, if every key in the batch
                # only needs part of it
                batch_rows = span_tasks[span_tasks["key"].isin(batch_keys)]
                batch_start = batch_rows["start_time"].min()
                batch_end = batch_rows["end_time"].max()

                # (span, batch) rather than a random uid: the pair is unique by
                # construction, where a 6-hex-char uid is only 3 bytes and a run
                # of a few thousand nodes collides often enough to be seen --
                # "Node already exists with ref" on an otherwise valid load
                with set_ns((re.sub(r"\W", "", unidecode(batch_keys[0])),
                             str(span_idx), str(batch_idx))):
                    # data_fn is called once per (span, batch). The returned
                    # DataFrame covers all keys in the batch for the full
                    # window and is NOT trimmed to per-key coverage before
                    # writing.
                    data_ref = add_node(
                        partial(_ts_data_fn, data_fn=data_fn,
                                allow_data_outside_span_period=allow_data_outside_span_period),
                        "data",
                        args=(batch_keys,), start_time=batch_start, end_time=batch_end)
                    metadata[data_ref] = {"keys": batch_keys,
                                          "start_time": batch_start,
                                          "end_time": batch_end,
                                          "tasks": batch_rows}
                    num_tasks += 1
                    if not allow_achronological:
                        predecessors = {clear_refs[key] for key in batch_keys
                                        if key in clear_refs}
                        for predecessor in predecessors:
                            add_edge(predecessor, data_ref)
                    clear_ref = add_node(None, "clear")
                    add_edge(data_ref, clear_ref)
                if not allow_achronological:
                    for key in batch_keys:
                        clear_refs[key] = clear_ref
                nodes.add(clear_ref)

        logger.info(f"Number of tasks: {num_tasks}")
        return run_graph(nodes, write_fn=partial(
            _ts_write_fn, conn=conn, dataset_id=dataset_id,
            metadata=metadata, write_fn=write_fn),
                         raise_if_error=raise_if_error, executor_type=executor_type,
                         max_workers=max_workers, profile_mem=profile_mem)


def load_data(
        conn,
        data_fn: Callable[[List[str], datetime, datetime], pd.DataFrame],
        dataset_name: str,
        start_time: datetime,
        write_fn: Callable[[pd.DataFrame, List[str], datetime, datetime], None],
        *,
        keys: Optional[Collection[str]] = None,
        labels: Optional[Dict[str, Union[str, List[str]]]] = None,
        end_time: Optional[datetime] = None,
        reload: bool = False,
        span_size: Optional[Union[BaseOffset, str]] = None,
        allow_achronological: bool = False,
        settling_period: Optional[timedelta] = None,
        raise_if_error: bool = False,
        buffer_period: Optional[timedelta] = None,
        allow_data_outside_span_period: bool = False,
        executor_type: ExecutorType = ExecutorType.SYNC,
        max_workers: Optional[int] = None,
        load_time: Optional[datetime] = None,
        batch_fn: Optional[Callable[[pd.DataFrame], List[List[str]]]] = None,
        profile_mem: bool = False,
):
    """
    Loads data.

    Parameters
    ----------
    conn
        SQLAlchemy connection.
    data_fn
        Fetches data for a number of keys between two times. Must have signature:
        data_fn(keys, start_time, end_time). Must return a pandas DataFrame or Series with multi-index
        where the first level represents time, and the second has dtype str and gives the key each row
        relates to. There are no other constraints regarding what data_fn can return.
        May instead return a Result, which pairs the data with the keys it covers;
        anything left out of Result.keys is not written and gets no span, so a later
        run sees the key as unloaded and asks for it again.
    dataset_name
        Dataset name.
    write_fn
        Persists data returned by data_fn. Must have signature: write_fn(data, keys, start_time, end_time).
        It's up to the user how to store the data, but the data passed should be considered the correct
        version at the time of write. So, in most cases, write_fn should effectively: 1) delete any existing
        data between start and end times for the keys, and 2) insert the new data.

        write_fn may instead have the newer signature write_fn(data, tasks), where
        tasks is a DataFrame of key/start_time/end_time rows giving each key's own
        actual uncovered period(s) within this call, rather than every key sharing
        one outer start_time/end_time. A write_fn using this can choose to only
        delete and overwrite each key's genuinely stale range, instead of
        blanket-deleting the whole window for every key regardless of whether that
        key's real gap is narrower -- which is what the older
        write_fn(data, keys, start_time, end_time) signature still does. Which
        signature to call is detected from write_fn's own parameter names, so both
        are fully supported.
    keys
        Data will be loaded for all keys which match at least one of the provided
        patterns in this list. If None, data is loaded for all keys.
    labels
        If provided, only keys whose labels match all entries are loaded.
        Each value may be a single string or a list of strings; a list matches keys with
        any of the given values for that label name (OR semantics within a label).
    start_time
        Start time to get data for.
    end_time
        End time to get data for.
    reload
        Whether to reload data for the specified period.
    span_size
        Span size to use for downloading data, as a pandas offset or the alias one
        parses from -- "MS" gives one span per calendar month, "730D" a fixed 730
        days. An alias is resolved to an offset on the way in, so the rest of the
        module only ever sees an offset. None means one span per gap, however wide.
    allow_achronological
        When span_size splits a key's own gap into multiple spans, False (the
        default) guarantees each span for that key only starts once the previous
        one has been written -- for a data_fn that reads back what an earlier span
        already wrote (e.g. a rolling rescale against previously-loaded data),
        rather than only guaranteeing spans are scheduled in order, which isn't the
        same thing. Set to True only once a data_fn/write_fn pair has actually been
        checked to have no such dependency, to relax the ordering constraint
        between what would otherwise be independent spans.
    settling_period
        Settling period to use.
    raise_if_error
        Whether to raise exception if node errors.
    buffer_period
        Minimum period of time between loads of the same data. Can be used with
        settling period to prevent recent data being re-downloaded every run.
    executor_type
        Executor type.
    max_workers
        Max workers to use to collect the data.
    load_time
        Load time.
    batch_fn
        Takes key_tasks DataFrame (columns: key, start_time, end_time) and returns a list of
        batches, where each batch is a list of keys. data_fn is called once per batch per span.
        Defaults to one key per batch. Use dp_batches to group keys with overlapping time ranges.
    profile_mem
        Track peak memory and leaked-allocation size per node via memray, logged
        alongside each node's time. Off by default: walking leaked allocations
        after a node processing very large volumes of data can take much longer
        than the node itself, for a figure nothing downstream consumes.
    allow_data_outside_span_period
    Notes
    -----
    Since when a graph is run with executor type SYNC the nodes will be computed in
    an order determined by a depth-first search, it's guaranteed that each node's data
    will be cleared before running another node; this ensures memory requirements
    are kept as minimal as possible. Running with executor type PROC doesn't currently
    offer this guarantee.

    span_size and batch_fn's own batch_size are the main levers for controlling how
    much memory a single load_data run uses, since together they bound how much data
    a single data_fn/write_fn call has to hold at once.
    """
    # TODO: allow executor_type PROC
    if batch_fn is None:
        batch_fn = lambda kt: [[k] for k in kt["key"].unique()]
    if load_time is None:
        load_time = datetime.utcnow()
    if end_time is None:
        end_time = load_time
    # resolved here so everything downstream holds an offset, never an alias to
    # interpret later
    if isinstance(span_size, str):
        span_size = to_offset(span_size)
    # merge_overlapping_intervals fails on mixed datetime precision, so pin to ns here
    load_time = pd.Timestamp(load_time).as_unit('ns')
    start_time = pd.Timestamp(start_time).as_unit('ns')
    end_time = pd.Timestamp(end_time).as_unit('ns')

    logger.info(f"Loading data: {dataset_name};"
                f" load_time={load_time.strftime(ISO_8601_FORMAT)},"
                f" start_time={start_time.strftime(ISO_8601_FORMAT)},"
                f" end_time={end_time.strftime(ISO_8601_FORMAT)},"
                f" {keys=}, {reload=}, {span_size=}, {settling_period=},"
                f" {buffer_period=}, {batch_fn=}")

    dataset = get_dataset(conn, dataset_name)

    keys = get_keys(conn, dataset_id=dataset["id"], patterns=keys, labels=labels)
    if not keys:
        logger.info("No keys found")
        return
    return _load_ts_data(
        conn=conn, dataset_id=dataset["id"], keys=keys,
        data_fn=data_fn, write_fn=write_fn, load_time=load_time,
        start_time=start_time, end_time=end_time, reload=reload,
        span_size=span_size, allow_achronological=allow_achronological,
        settling_period=settling_period,
        buffer_period=buffer_period, batch_fn=batch_fn,
        allow_data_outside_span_period=allow_data_outside_span_period,
        raise_if_error=raise_if_error, executor_type=executor_type,
        max_workers=max_workers, profile_mem=profile_mem)
