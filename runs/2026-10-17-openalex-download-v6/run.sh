#!/bin/bash
# Code commit: a810088. NETWORK RUN: downloads the public OpenAlex release from
# the S3 bucket (no key used).
set -euo pipefail
# Refetch of the OpenAlex works release 2026-10-14 into works-v6 (2026-10-17).
# Two runs overlapped: a 12-worker run (kept running) and a 32-worker run.
# Both skip existing chunks and write atomically, so the output is complete.
tools/openalex/FetchOpenAlex.py --out-dir <openalex-root>/works-v6
