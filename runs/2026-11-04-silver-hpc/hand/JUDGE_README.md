# Instructions for a judge

You get `sheet.jsonl`: one JSON object per line with an `item_id` and the raw
text `raw` of one bibliography entry of an arXiv paper. For every item decide
which work in OpenAlex the entry cites.

## How to look

Use only the public OpenAlex API and your own reading. Do not read any other
file of this repository and do not look at the output of any program that
matches references.

- Search by title words: `https://api.openalex.org/works?search=<words>&per-page=10`
- Search the title field: `https://api.openalex.org/works?filter=title.search:<words>`
- Narrow by year or author: add `,publication_year:<year>` to the filter, or
  open the author with `https://api.openalex.org/authors?search=<name>`.
- Open one work: `https://api.openalex.org/works/W<number>`

## What to answer

One JSON object per item, one per line, in a file of your own:

    {"item_id": "H001", "verdict": "W2741809807"}

The verdict is exactly one of:

- the OpenAlex id `W...` of the work that the entry cites. If the entry cites
  a work that exists both as a preprint and as a journal article, give the
  version that the entry's venue and year name; if it names none, give the
  journal article.
- `ABSENT`: the work is not in OpenAlex. Answer it only after at least three
  different searches (the title, the first author with the year, the venue
  words) found no matching work. A thesis, report, book or web page can be
  in OpenAlex, so look for them as carefully as for an article.
- `UNSURE`: two or more works fit equally well, or the string is too
  damaged to tell.

Answer every item. Do not guess an id you have not opened: a wrong id and a
correct one are treated alike, and a disagreement removes the item.
