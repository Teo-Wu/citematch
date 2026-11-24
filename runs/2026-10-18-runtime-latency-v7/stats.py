"""Median, p90, mean and sum per step from the run files (layer retrieve and
compute_total, executed references only), written as CSV to stdout."""
import glob, json, statistics, sys

print("retriever,layer,n_executed,median_ms,p90_ms,mean_ms,sum_s,cold_s")
for path in sorted(glob.glob(sys.argv[1] + "/dev207-N1-*.jsonl")):
    rows = [json.loads(l) for l in open(path)]
    meas = [r for r in rows if r.get("kind") == "measurement"]
    retr = meas[0]["retriever"]
    cold = [r["seconds"] for r in meas if r["status"] == "cold"]
    for layer in ("retrieve", "compute_total"):
        v = sorted(r["seconds"] for r in meas
                   if r["layer"] == layer and r["status"] == "ok")
        q = statistics.quantiles(v, n=10, method="inclusive")[8]
        print(f"{retr},{layer},{len(v)},{statistics.median(v)*1e3:.3f},"
              f"{q*1e3:.3f},{statistics.fmean(v)*1e3:.3f},{sum(v):.3f},"
              f"{cold[0] if cold else float('nan'):.3f}")
