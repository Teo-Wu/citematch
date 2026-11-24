#!/bin/sh
# Count records per file: total, DataCite arXiv DOI, with arXiv id, id prefix W6/W7.
pigz -dc "$1" | awk -v f="$1" '
{ n++ }
index($0, "\"doi\": \"10.48550/arxiv.") { dc++ }
index($0, "\"arxiv_id\": null") == 0 { ax++ }
substr($0, 14, 2) == "W6" && length($0) > 0 { w6++ }
substr($0, 14, 2) == "W7" { w7++ }
END { printf "%s\t%d\t%d\t%d\t%d\t%d\n", f, n, dc, ax, w6, w7 }'
