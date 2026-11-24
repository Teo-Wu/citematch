# OpenAlex download v6 (2026-10-17)

Refetch of the OpenAlex works release of 2026-10-14 into
`<openalex-root>/works-v6`, the directory the configs of dev207
and test89 now point to. The fetch used `tools/openalex/FetchOpenAlex.py`
at commit `a810088` (started 20:58:15 CEST); it was restarted at about 21:02 on
the same code. The command is in `run.sh`. This is a network run: it downloads the public
OpenAlex release from the S3 bucket; no key is used. `fetch.log` is the log of the
fetcher (the full run, both processes).

- Run 1 used 12 workers. It was CPU-bound at 47 to 65 MB/s. It was meant to be
  stopped but kept running alongside run 2.
- Run 2 used 32 workers, about 115 MB/s on the 1 Gbit/s link.
- Both runs skip existing chunks and write atomically (temp file and rename),
  so the output is complete.
- Finished 23:20:21. Final line: `1898 parts: 1817 fetched, 81 already present,
  0 failed`.

Release manifest `manifest_2026-10-14.json`: 1898 files, 464,765,485 records,
675,298,563,638 bytes compressed. The output is 50 GB on disk. All chunks pass
`gzip -t`. The directory was made read-only after the fetch.

Reproducibility: chunks written before commit `a9ab09d` carry a gzip header
time, so their bytes are not reproducible across refetches. The content is.
The corpus hash covers the stored bytes, so it differs from a refetch of the
same release.

Disk: the old index `6ce18246` was deleted at 23:22 to free space for the v7
build. The old works directory (release 2026-09-23) is kept read-only.
