"""Shared check that ``--out-dir`` is an alias of ``--out`` in a tool's parser."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from golden import load_script

ALIAS = "--out-dir"
OLD = "--out"


def collect_parsers(parser: argparse.ArgumentParser) -> list[argparse.ArgumentParser]:
    """Return the parser and the parsers of all its sub-commands."""
    found = [parser]
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                found.extend(collect_parsers(sub))
    return found


def fill_required(
    parser: argparse.ArgumentParser, skip: str, given: set[str]
) -> list[str]:
    """Build a command line that satisfies every required argument but ``skip``.

    Options named in ``given`` are left out because the caller supplies them.
    """
    argv: list[str] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            continue
        if skip in action.option_strings or given & set(action.option_strings):
            continue
        if action.option_strings and not action.required:
            continue
        if not action.option_strings and action.nargs == 0:
            continue
        value = "1" if action.type is int else "x"
        count = action.nargs if isinstance(action.nargs, int) else 1
        if action.option_strings:
            argv.append(action.option_strings[0])
        argv.extend([value] * count)
    return argv


def check_alias(name: str, extra: Sequence[str] = ()) -> None:
    """Assert that ``--out`` and ``--out-dir`` of tool ``name`` parse alike.

    ``extra`` holds arguments the generic filler cannot invent, such as an
    option with its own value syntax.
    """
    module = load_script("tools", name)
    root = module.build_parser()
    checked = 0
    given = {a for a in extra if a.startswith("--")}
    for parser in collect_parsers(root):
        if OLD not in parser._option_string_actions:
            continue
        assert parser._option_string_actions[ALIAS].dest == "out"
        prefix: list[str] = []
        if parser is not root:
            prefix = [parser.prog.split()[-1]]
        base = fill_required(parser, OLD, given) + list(extra)
        old = root.parse_args(prefix + base + [OLD, "somewhere"])
        new = root.parse_args(prefix + base + [ALIAS, "somewhere"])
        assert old.out == new.out == Path("somewhere")
        assert vars(old) == vars(new)
        checked += 1
    assert checked >= 1
