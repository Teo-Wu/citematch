"""Added time per step in the chain on dev207: the per-entry times of this
record summed over the entries each step sees in the chain (those the earlier
steps left undecided, from the stored alone decisions of the rerun record)."""
import glob, json, statistics, sys

out, pipe = sys.argv[1], sys.argv[2]
decided = {}
for step in ("exact_title", "title_bm25", "biblio"):
    decided[step] = {}
    for p in glob.glob(f"{pipe}/{step}/*/dev207/decisions.jsonl"):
        for l in open(p):
            d = json.loads(l)
            decided[step][d["entry_id"]] = d["status"] in ("ok", "error")
times = {}
for path in glob.glob(out + "/dev207-N1-*.jsonl"):
    rows = [json.loads(l) for l in open(path)]
    ms = [r for r in rows if r.get("kind") == "measurement"
          and r["layer"] == "compute_total" and r["status"] != "cold"]
    times[ms[0]["retriever"]] = {r["entry_id"]: r["seconds"] for r in ms}
ids = set(decided["exact_title"])
print("step,entries_in,added_s,mean_ms_per_entry_in,median_ms,p90_ms")
for step in ("exact_title", "title_bm25", "biblio"):
    v = [times[step][e] for e in ids]
    q = statistics.quantiles(sorted(v), n=10, method="inclusive")[8]
    print(f"{step},{len(ids)},{sum(v):.3f},{statistics.fmean(v)*1e3:.3f},"
          f"{statistics.median(v)*1e3:.3f},{q*1e3:.3f}")
    ids = {e for e in ids if not decided[step][e]}
