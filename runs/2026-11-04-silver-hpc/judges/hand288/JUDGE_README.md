# Instructions for a judge (judged stratum, 288 items)

You get `sheet.jsonl`: one JSON object per line with an `item_id` and the raw
text `raw` of one bibliography entry of an arXiv paper. For every item decide
which work in OpenAlex the entry cites.

## How to look

Use only the local search tool and your own reading. Do not read any other
file of this repository and do not look at the output of any program that
matches references. The public OpenAlex API is not used (it is rate limited).
Run from the repository root, with the default index:

    uv run --frozen python tools/dataset/SearchOpenAlex.py search "<title words>" [--year Y] [--author SURNAME] [-n 10]
    uv run --frozen python tools/dataset/SearchOpenAlex.py biblio --volume V --page P [--year Y]
    uv run --frozen python tools/dataset/SearchOpenAlex.py work W123456789
    uv run --frozen python tools/dataset/SearchOpenAlex.py doi 10.xxxx/yyyy

`search` is a title BM25 search that keeps works within one year of `--year`
and with an author of the given surname; `biblio` finds a work by volume and
first page; `work` and `doi` print the stored record. Each candidate is a text
block that starts with its work id.

## What to answer

One JSON object per item, one per line, in a file of your own (for example
`judgeX.jsonl`), in the order of the sheet:

    {"item_id": "H001", "verdict": "W2741809807"}

The verdict is exactly one of:

- the OpenAlex id `W...` of the work that the entry cites. If the entry cites
  a work that exists both as a preprint and as a journal article, give the
  version that the entry's venue and year name; if it names none, give the
  journal article.
- `ABSENT`: the work is not in the index. Answer it only after at least three
  different searches (the title, the first author with the year, the venue
  words) found no matching work. A thesis, report, book or web page can be
  in the index, so look for them as carefully as for an article. If the
  cited edition is missing, answer `ABSENT`; do not give another edition.
- `UNSURE`: two or more works fit equally well, or the string is too
  damaged to tell.

Answer every item. Do not guess an id you have not opened: a wrong id and a
correct one are treated alike, and a disagreement removes the item.
