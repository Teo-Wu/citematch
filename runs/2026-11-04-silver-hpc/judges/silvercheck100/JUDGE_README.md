# Instructions for a judge (silver label check, 100 items)

This check measures how often the automatically made silver label points to
the wrong work. You get `sheet.jsonl`: one JSON object per line with

- `item_id` and `raw`: the text of one bibliography entry of an arXiv paper
  (identifiers such as DOIs and arXiv ids are removed from it);
- `gold_*`: the metadata of the OpenAlex work that is claimed to be the cited
  work (`gold_work_id`, `gold_title`, `gold_authors`, `gold_year`,
  `gold_venue`, `gold_doi`).

For every item decide whether the claimed work is the work that the entry
cites. The sheet shows no output of any program that matches references.

## How to look

Compare the entry with the claimed work first. If they do not agree, or if you
doubt it, search for the right work with the local search tool. Do not read any
other file of this repository (in particular no `key`, `labelcheck` or
`results` file). Run from the repository root, with the default index:

    uv run --frozen python tools/dataset/SearchOpenAlex.py search "<title words>" [--year Y] [--author SURNAME] [-n 10]
    uv run --frozen python tools/dataset/SearchOpenAlex.py biblio --volume V --page P [--year Y]
    uv run --frozen python tools/dataset/SearchOpenAlex.py work W123456789
    uv run --frozen python tools/dataset/SearchOpenAlex.py doi 10.xxxx/yyyy

Do not let the claim lead you: a claimed work with the right first author and
year can still be another paper of the same authors, a different edition, or a
different chapter.

## What to answer

One JSON object per item, one per line, in a file of your own (for example
`judgeX.jsonl`), in the order of the sheet:

    {"item_id": "S001", "verdict": "correct", "better_id": "", "note": ""}

`verdict` is exactly one of:

- `correct`: the claimed work is the cited work itself.
- `version-of`: the claimed work is not the exact record the entry points to,
  but another version of the same work (the preprint of a journal article, the
  conference version of a journal article, a duplicate record, or a retitled
  version). Put the better record in `better_id` if you found it.
- `wrong`: the claimed work is a different work than the one cited. Put the
  OpenAlex id of the right work in `better_id` if you found it, or `ABSENT`
  if you searched at least three times (title, first author with year, venue
  words) and the right work is not in the index.
- `unsure`: you cannot decide (for example the string is too damaged or has no
  title, author or year to check); say why in `note`.

Answer every item. `note` is free text for anything else. Do not guess an id
that you have not opened.
