"""Everything that touches files or the index on disk.

This package reads and writes the files that the steps exchange (one JSONL
file per record type, the configuration file, the metrics file), reads the
OpenAlex data, and opens and queries the search index. It depends only
on the core package. Steps import from here instead of from each other. The readers also
validate every record they load and fail with a ``RecordFormatError`` that
names the file and line, which is how a mismatch between two steps is found.
"""
