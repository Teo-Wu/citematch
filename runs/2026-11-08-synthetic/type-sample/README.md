# Type sample of OpenAlex works, 2026-11-08

A seeded sample of OpenAlex works per work type, as targets for the synthetic
reference set. The local corpus carries no work type, so the sample was drawn
from the public OpenAlex API on 2026-11-08 and checked against the local index
(read-only). Producer: `tools/dataset/FetchTypeSample.py`. Seed 42.

## Command

```
CITEMATCH_INDEX_DIR=<index directory> \
uv run --frozen python tools/dataset/FetchTypeSample.py \
    --labels runs/2026-11-04-silver-hpc/silver/dev/gold/labels.jsonl \
    --labels runs/2026-11-04-silver-hpc/silver/test/gold/labels.jsonl \
    --out runs/2026-11-08-synthetic/type-sample
```

No OpenAlex key was set. The requests carried the generic User-Agent
`citematch-synthetic-sample` and no contact address. A rerun replays the cache
and sends no request (`--offline` makes a cache miss an error).

## Filters

Every class adds `cited_by_count:>0` and `primary_topic.field.id:<field>`.

| class | OpenAlex filter |
| --- | --- |
| journal | `type:article\|review\|letter`, `primary_location.source.type:journal` |
| conference | `type:article\|review\|letter`, `primary_location.source.type:conference` |
| arxiv_preprint | `type:preprint`, `primary_location.source.id:S4306400194` (arXiv) |
| book_chapter | `type:book\|book-chapter` |
| thesis | `type:dissertation` |
| report | `type:report\|standard` |
| software_data_web | `type:dataset\|software` |

Paratext, errata and retractions are never requested. An arXiv preprint is
dropped when it has a published twin inside OpenAlex: a location whose source
is a journal or a conference, or a DOI that is not an arXiv DOI. A twin that
OpenAlex keeps as a separate work is not detected.

## Field mix

300 silver gold works (chosen by a keyed hash with seed 42 from the dev and
test labels) were looked up by id; 298 have a main field. Shares: Physics and
Astronomy 67.4 %, Computer Science 14.4 %, Mathematics 9.7 %, Engineering
2.7 %, Materials Science 1.7 %, Social Sciences 1.3 %, six further fields
under 1 % each (`field_mix.json`). Each class was sampled per field at four
times its target times the field share, rounded up.

## Counts

| class | target | fetched | twin dropped | present locally | factor |
| --- | ---: | ---: | ---: | ---: | ---: |
| journal | 1042 | 4170 | 0 | 4169 | 4.00 |
| conference | 180 | 726 | 0 | 726 | 4.03 |
| arxiv_preprint | 178 | 718 | 56 | 661 | 3.71 |
| book_chapter | 150 | 610 | 0 | 610 | 4.07 |
| thesis | 150 | 610 | 0 | 610 | 4.07 |
| report | 150 | 610 | 0 | 610 | 4.07 |
| software_data_web | 150 | 610 | 0 | 571 | 3.81 |

Factor is present divided by target. Every class reached twice its target in
the first round (seed 42), so no further round was fetched and there is no
shortfall. Fetched counts exceed four times the target slightly because each
field quota is rounded up. 121 requests in total.

## Files

- `cache/<sha256 of URL>.json.gz`: the raw API responses (2.2 MB, 121 files).
  The responses carry a service notice of the API; it holds no personal data.
- `requests.jsonl`: the URL and cache key of every request, in order of use.
- `field_mix.json`: the field shares.
- `selected/<class>.jsonl`: the present works of each class with OpenAlex type,
  primary source type, field, citation count and seed.
- `counts.json`: counts, filters, seeds and factors per class.
