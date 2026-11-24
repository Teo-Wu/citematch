"""Small helpers shared by the stage scripts (``stages/*.py``).

They cover what every script does around its job: create the parent
directory of the output, name the file a halted stage writes, and turn a
``CitematchError`` into one clear line on stderr and an exit code.

This is CLI glue. It lives in ``storage`` only because the scripts must not
import each other and the package must not import a script.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from citematch.core.contracts import CitematchError, StageHaltError


def prepare_output(out: Path) -> None:
    """Create the parent directory of an output file if it is missing."""
    out.parent.mkdir(parents=True, exist_ok=True)


def halted_path(out: Path) -> Path:
    """Return the file a halting stage writes: ``<out>.halted.jsonl``."""
    return out.with_name(out.name + ".halted.jsonl")


def typed_rows[R](rows: Sequence[object], kind: type[R]) -> list[R]:
    """Return ``rows`` checked to be all of type ``kind``.

    Raises
    ------
    TypeError:
        If any row has another type. This is a bug in the step that
        raised the halt, so nothing must be written from these rows.
    """
    wrong = [type(row).__name__ for row in rows if not isinstance(row, kind)]
    if wrong:
        raise TypeError(f"halted rows must be {kind.__name__}, got {wrong[0]}")
    return [row for row in rows if isinstance(row, kind)]


def write_halted[R](
    script_file: str,
    out: Path,
    halt: StageHaltError,
    kind: type[R],
    write: Callable[[Path, Sequence[R]], None],
) -> int:
    """Write the rows of a halted stage to ``<out>.halted.jsonl`` and report it.

    Parameters
    ----------
    script_file:
        The ``__file__`` of the script, whose stem prefixes the message.
    out:
        The regular output path of the stage.
    halt:
        The halt raised by the batch function; it carries the rows kept.
    kind:
        The row type the halt must carry.
    write:
        The writer of the record file for rows of type ``kind``.

    Returns
    -------
    int:
        Always 1, the exit code of a halted stage.
    """
    rows = typed_rows(halt.rows, kind)
    write(halted_path(out), rows)
    print(
        f"{Path(script_file).stem}: halted, {len(rows)} rows kept: {halt}",
        file=sys.stderr,
    )
    return 1


def run_stage(
    script_file: str,
    parser: argparse.ArgumentParser,
    job: Callable[[argparse.Namespace], int],
    argv: Sequence[str],
) -> int:
    """Parse ``argv`` and run ``job`` under :func:`run_guarded`.

    Parsing happens outside the guard, so a usage error exits through
    ``argparse`` as usual.

    Parameters
    ----------
    script_file:
        The ``__file__`` of the script, whose stem prefixes error messages.
    parser:
        The argument parser of the script.
    job:
        The work of the script, given the parsed arguments; returns the exit
        code.
    argv:
        The command-line arguments without the program name.

    Returns
    -------
    int:
        The process exit code.
    """
    args = parser.parse_args(argv)
    return run_guarded(Path(script_file).stem, lambda: job(args))


def run_guarded(script: str, job: Callable[[], int]) -> int:
    """Run ``job`` and report a ``CitematchError`` as one line on stderr.

    Any other exception is a bug and propagates with its traceback.

    Parameters
    ----------
    script:
        The script name used as the prefix of the message.
    job:
        The work of the script; returns the exit code.

    Returns
    -------
    int:
        The exit code of ``job``, or 1 if it raised a ``CitematchError``.
    """
    try:
        return job()
    except CitematchError as error:
        print(f"{script}: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
