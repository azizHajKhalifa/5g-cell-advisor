import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
d = d[d.t_since_join >= 15].copy()
d["thr_pct"] = d.throughput_Bps / d.offered_Bps * 100
d["delay_gt1s"] = (d.delay_s > 1) * 100
d["degraded"] = ((d.thr_pct < 80) | (d.delay_s > 1)) * 100
order = ["baseline", "power_up", "sched_change", "load_reduce"]
for col, title in [("degraded", "degraded rows (%)"), ("thr_pct", "mean throughput (% of demand)"), ("delay_gt1s", "rows with delay > 1 s (%)")]:
    t = d.groupby(["config_id", "variant"])[col].mean().unstack()
    t = t[[c for c in order if c in t.columns]]
    print("\n" + title); print(t.round(1).to_string())
