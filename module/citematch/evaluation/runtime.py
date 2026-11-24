"""Readers and formulas shared by the runtime measurement and plot tools.

``tools/evaluation/RuntimeLatency.py`` writes one JSONL record per measurement, and
``tools/plots/PlotRuntime.py`` reads the same files back. Both tools need the
same run-file reader, the same quantile and the same speedup formula, so that
the numbers in the summary and in the figures cannot drift apart.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import orjson


def percentile(values: Sequence[float], q: float) -> float:
    """Return the ``q`` quantile of ``values`` by linear interpolation.

    Raises
    ------
    ValueError:
        If ``values`` is empty or ``q`` lies outside 0 to 1.
    """
    if not values or not 0.0 <= q <= 1.0:
        raise ValueError("percentile needs values and a quantile between 0 and 1")
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def amdahl_speedup(serial_fraction: float, n_workers: float) -> float:
    """Return the speedup that Amdahl's law gives for a serial fraction."""
    return 1.0 / (serial_fraction + (1.0 - serial_fraction) / n_workers)


def _as_record(line: bytes) -> dict[str, object]:
    """Parse one JSONL line into an object."""
    value = orjson.loads(line)
    if not isinstance(value, dict):
        raise ValueError(f"a record must be an object, got {line[:60]!r}")
    return value


def read_run(path: Path) -> list[dict[str, object]]:
    """Read the records of one run file."""
    return [_as_record(line) for line in path.read_bytes().splitlines() if line]


def get_number(record: Mapping[str, object], key: str) -> float:
    """Return a numeric field of a record."""
    value = record[key]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"field {key} must be a number, got {value!r}")
    return float(value)
