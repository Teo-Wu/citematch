"""Contract tests of the by-hand tool ``tools/dataset/BuildDuplicateClasses.py``.

The tool is loaded by path because nothing may import a tool by name. The
index is replaced by two dictionaries; no test needs a real index.
"""


from citematch.core.contracts import KeyScheme, OpenAlexId, Work
from citematch.core.text import normalise_title
from golden import load_script

tool = load_script("tools", "dataset/BuildDuplicateClasses")


def _work(
    work_id: str,
    title: str | None = "Deep Learning for Vision Tasks",
    author: str | None = "Goodfellow, Ian",
    year: int | None = 2016,
) -> Work:
    authors = (author, "Bengio, Yoshua") if author else None
    return Work(OpenAlexId(work_id), title=title, authors=authors, year=year)


def test_edition_decades_apart_with_same_title_and_author_is_a_duplicate() -> None:
    # expects: without a window the year is ignored (1976 vs 1985 and beyond)
    assert tool.is_duplicate(_work("W1", year=1976), _work("W2", year=1985))
    assert tool.is_duplicate(_work("W1", year=1976), _work("W2", year=None))


def test_year_beyond_an_explicit_window_is_no_duplicate() -> None:
    # expects: with window 2 a year 2 apart counts and 3 apart does not
    assert tool.is_duplicate(_work("W1"), _work("W2", year=2018), 2)
    assert not tool.is_duplicate(_work("W1"), _work("W2", year=2019), 2)
    assert not tool.is_duplicate(_work("W1"), _work("W2", year=None), 2)


def test_other_first_author_is_no_duplicate() -> None:
    # expects: the same title with a different first author does not count
    assert not tool.is_duplicate(_work("W1"), _work("W2", author="Smith, Jane"))


def test_title_is_compared_in_normalised_form() -> None:
    # expects: case and punctuation do not matter
    other = _work("W2", title="deep learning for vision tasks.")
    assert tool.is_duplicate(_work("W1"), other)


def test_missing_title_author_or_year_is_never_a_duplicate() -> None:
    # expects: the rule does not guess when a field is missing, on either side
    gold = _work("W1")
    assert not tool.is_duplicate(gold, _work("W2", author=None))
    assert not tool.is_duplicate(gold, _work("W2", title=None))


def test_the_gold_work_itself_is_no_duplicate() -> None:
    # expects: a record is not its own duplicate
    assert not tool.is_duplicate(_work("W1"), _work("W1"))


def test_build_classes_lists_only_duplicates_and_counts() -> None:
    # expects: one class per gold work with duplicates; members exclude the gold work
    works = {
        "W1": _work("W1"),
        "W2": _work("W2", year=2017),
        "W3": _work("W3", author="Smith, Jane"),
        "W4": _work("W4", title="Another unique title here", author="Doe, J"),
    }
    by_key: dict[str, list[Work]] = {}
    for w in works.values():
        by_key.setdefault(normalise_title(w.title or ""), []).append(w)
    classes, counts = tool.build_duplicate_classes(
        [OpenAlexId("W1"), OpenAlexId("W4"), OpenAlexId("W1"), OpenAlexId("W9")],
        works.get,
        lambda key: by_key.get(key, []),
    )
    assert len(classes) == 1
    assert classes[0].gold.scheme == KeyScheme.OPENALEX
    assert classes[0].gold.value == "W1"
    assert [m.value for m in classes[0].members] == ["W2"]
    assert counts == {
        "gold_works": 3,
        "missing_in_index": 1,
        "generic_title": 0,
        "class_too_large": 0,
        "with_duplicates": 1,
        "duplicates": 1,
    }


def test_generic_title_and_oversized_class_get_no_class() -> None:
    # expects: "Introduction" (too few content words) and a class above the cap
    # are skipped and counted, not written
    assert tool.is_generic_title("Introduction")
    assert tool.is_generic_title("The Theory of")
    assert not tool.is_generic_title("Deep Learning for Vision")
    works = {"W1": _work("W1", title="Introduction")}
    for i in range(2, 6):
        works[f"W{i}"] = _work(f"W{i}", title="A long enough title")
    by_key: dict[str, list[Work]] = {}
    for w in works.values():
        by_key.setdefault(normalise_title(w.title or ""), []).append(w)
    classes, counts = tool.build_duplicate_classes(
        [OpenAlexId("W1"), OpenAlexId("W2")],
        works.get,
        lambda key: by_key.get(key, []),
        max_class_size=2,
    )
    assert classes == []
    assert counts["generic_title"] == 1
    assert counts["class_too_large"] == 1
